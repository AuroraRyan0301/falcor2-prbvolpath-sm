# SPDX-License-Identifier: Apache-2.0
"""Topology adaptation of adaptive volumes during optimization (phase 3b).

During training the tree only **refines**: `adapt_topology` splits the highest-scoring leaves
(gradient EMA, see `BrickStatsTracker`) into 8 children until a brick budget is reached. At the
end, `compact` prunes almost-empty leaves and merges sibling leaves that a coarser brick
represents within tolerance. Both carry parameters, Adam moments and brick statistics over to the
new topology. Normative contract: "Phase 3a + 3b contract" in docs/adaptive_grid.md.

The tree manipulation (`refine_volume`, `compact_volume`, `select_refinements`,
`brick_stats_reference`, `map_bricks`) is pure NumPy; `BrickStatsTracker`, `adapt_topology`
and `compact` work on a `VolumeBundle` on the GPU.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .adaptive import (
    _FROM_DENSE_REL_SLACK,
    BRICK_RES,
    NODE_EMPTY,
    NODE_INTERIOR,
    NODE_LEAF,
    AdaptiveVolume,
    upsample_bricks,
)

# Reset sentinel for ema_g_sigma: the next stats update restarts both EMAs at the current norms.
STATS_SENTINEL = -1.0

# Brick sources (how a brick of the new topology is computed from the old one):
#   ("b", b)            old brick b, unchanged
#   ("c", b, o)         child octant o (0..7, (ox << 2) | (oy << 1) | oz) of old brick b
#   ("m", (s0, .., s7)) 2x block average of the 8 sibling sources s_o (octant order)
Source = tuple


# ============================================================================ policy


@dataclass
class TopologyPolicy:
    """When and how much `adapt_topology` refines.

    - start / every / stop: refinement rounds at iterations start, start + every, ... (<= stop
      when given). `start` is the warm-up: bricks must first develop internal structure, since
      flat (still constant) bricks are never refined.
    - max_bricks: brick budget; each refinement adds 7 bricks net.
    - max_refine_per_round: optional cap on refinements per round.
    - flat_tol_sigma (sigma units, after scale) / flat_tol_albedo: a brick is flat if
      (max - min) * scale <= flat_tol_sigma and albedo range <= flat_tol_albedo.
    - albedo_weight: weight of the albedo-gradient term in the score.
    - ema_beta: EMA factor of the brick gradient norms (used by `BrickStatsTracker`).
    - cooldown: number of stats updates a brick must have seen since it was created before it
      may be refined (its EMA restarts at creation).
    - min_score: only leaves with score > min_score are refined (0: any gradient at all).
    """

    start: int = 20
    every: int = 10
    stop: int | None = None
    max_bricks: int = 4096
    max_refine_per_round: int | None = None
    flat_tol_sigma: float = 0.02
    flat_tol_albedo: float = 0.02
    albedo_weight: float = 1.0
    ema_beta: float = 0.9
    cooldown: int = 5
    min_score: float = 0.0

    def is_due(self, iteration: int) -> bool:
        it = int(iteration)
        if it < self.start or (self.stop is not None and it > self.stop):
            return False
        return (it - self.start) % max(int(self.every), 1) == 0


# ============================================================================ brick statistics


def brick_stats_reference(
    bricks: np.ndarray,
    grad: np.ndarray,
    albedo_bricks: np.ndarray | None,
    albedo_grad: np.ndarray | None,
    prev_stats: np.ndarray,
    ema_beta: float,
) -> np.ndarray:
    """NumPy mirror of the `adaptive_brick_stats` kernel -> (n_bricks, 2, 4) float32.

    Row 0: (min, max, mean) of the raw (unscaled) sigma voxels over all channels, albedo range
    (max - min over all albedo voxels and channels; 0 without albedo). Row 1: (ema_g_sigma,
    ema_g_albedo, g_sigma, g_albedo) with g = L2 norm of the brick's current gradient and
    ema = beta * ema + (1 - beta) * g, or ema = g when the stored ema_g_sigma < 0 (sentinel).
    """
    n = int(bricks.shape[0])
    out = np.zeros((n, 2, 4), dtype=np.float32)
    if n == 0:
        return out
    b = np.asarray(bricks, dtype=np.float64).reshape(n, -1)
    g = np.asarray(grad, dtype=np.float64).reshape(n, -1)
    out[:, 0, 0] = b.min(axis=1)
    out[:, 0, 1] = b.max(axis=1)
    out[:, 0, 2] = b.mean(axis=1)
    gs = np.sqrt((g * g).sum(axis=1))
    ga = np.zeros(n)
    if albedo_bricks is not None:
        a = np.asarray(albedo_bricks, dtype=np.float64).reshape(n, -1)
        out[:, 0, 3] = a.max(axis=1) - a.min(axis=1)
        if albedo_grad is not None:
            gA = np.asarray(albedo_grad, dtype=np.float64).reshape(n, -1)
            ga = np.sqrt((gA * gA).sum(axis=1))
    prev = np.asarray(prev_stats, dtype=np.float64).reshape(n, 2, 4)
    beta = float(ema_beta)
    reset = prev[:, 1, 0] < 0.0
    out[:, 1, 0] = np.where(reset, gs, beta * prev[:, 1, 0] + (1.0 - beta) * gs)
    out[:, 1, 1] = np.where(reset, ga, beta * prev[:, 1, 1] + (1.0 - beta) * ga)
    out[:, 1, 2] = gs
    out[:, 1, 3] = ga
    return out


def _sentinel_rows(n: int) -> np.ndarray:
    s = np.zeros((n, 2, 4), dtype=np.float32)
    s[:, 1, 0] = STATS_SENTINEL
    s[:, 1, 1] = STATS_SENTINEL
    return s


class BrickStatsTracker:
    """Per-brick statistics of one adaptive volume, kept on the GPU (`adaptive_brick_stats`).

    Call `update()` once per iteration after the backward passes and before
    `GPUVolumeOptimizer.step()` (it reads the accumulated gradients). `read()` downloads the
    (n_bricks, 2, 4) stats (see `brick_stats_reference`). `adapt_topology` / `compact` remap
    the stats to the new topology (`remap`); new bricks restart their EMAs (sentinel).
    """

    def __init__(self, bundle, volume_index: int = 0, ema_beta: float = 0.9) -> None:
        self.bundle = bundle
        self.volume_index = int(volume_index)
        self.ema_beta = float(ema_beta)
        self.updates = 0
        vol = bundle._adaptive(self.volume_index)
        self._set_stats(_sentinel_rows(vol.num_bricks))
        self.birth = np.zeros(vol.num_bricks, dtype=np.int64)

    def _set_stats(self, stats: np.ndarray) -> None:
        import slangpy as spy

        stats = np.ascontiguousarray(stats, dtype=np.float32).reshape(-1, 2, 4)
        self.n_bricks = int(stats.shape[0])
        data = stats.reshape(-1) if self.n_bricks else np.zeros(8, dtype=np.float32)
        self._buffer = self.bundle.device.create_buffer(
            size=data.nbytes,
            struct_size=16,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
            data=data,
        )

    @property
    def stats_buffer(self):
        return self._buffer

    def update(self, command_encoder=None) -> None:
        """Record (or, without an encoder, submit) one stats update of every brick."""
        import slangpy as spy

        from .media_tools import get_media_tools_module

        bundle, i = self.bundle, self.volume_index
        vol = bundle._adaptive(i)
        if vol.num_bricks != self.n_bricks:
            raise RuntimeError(
                f"BrickStatsTracker: volume {i} has {vol.num_bricks} bricks but the tracker {self.n_bricks}; "
                "topology changes must go through adapt_topology / compact (or call remap)"
            )
        self.updates += 1
        if self.n_bricks == 0:
            return
        module = get_media_tools_module(bundle.device)
        own = command_encoder is None
        cmd = bundle.device.create_command_encoder() if own else command_encoder
        module.adaptive_brick_stats.dispatch(
            thread_count=spy.uint3(self.n_bricks * 64, 1, 1),
            grid_data=bundle.grid_data_buffer,
            grid_grad=bundle.grid_grad_buffer,
            albedo_data=bundle.albedo_data_buffer,
            albedo_grad=bundle.albedo_grad_buffer,
            stats=self._buffer,
            brick_offset=int(bundle.grid_offset(i)),
            albedo_offset=int(bundle.albedo_offset(i)),
            n_bricks=int(self.n_bricks),
            channels=int(vol.channels),
            has_albedo=1 if vol.has_albedo_grid else 0,
            ema_beta=float(self.ema_beta),
            command_encoder=cmd,
        )
        if own:
            bundle.device.submit_command_buffer(cmd.finish())

    def read(self) -> np.ndarray:
        """Current stats, (n_bricks, 2, 4) float32."""
        raw = self._buffer.to_numpy().view(np.float32)
        return raw[: self.n_bricks * 8].reshape(self.n_bricks, 2, 4).copy()

    def write(self, stats: np.ndarray) -> None:
        """Overwrite the stats (same brick count), e.g. to inject test values."""
        stats = np.asarray(stats, dtype=np.float32).reshape(-1, 2, 4)
        if stats.shape[0] != self.n_bricks:
            raise ValueError(f"expected {self.n_bricks} bricks, got {stats.shape[0]}")
        self._set_stats(stats)

    def ages(self) -> np.ndarray:
        """Stats updates seen by each brick since it was created."""
        return self.updates - self.birth

    def reset(self) -> None:
        """Restart all EMAs (sentinel) and ages."""
        self._set_stats(_sentinel_rows(self.n_bricks))
        self.birth = np.full(self.n_bricks, self.updates, dtype=np.int64)

    def remap(self, sources: Sequence[Source], old_stats: np.ndarray | None = None) -> None:
        """Move to a new topology: bricks with source ("b", b) keep their stats and age; new
        (refined / merged) bricks get the reset sentinel and age 0."""
        old = self.read() if old_stats is None else np.asarray(old_stats, dtype=np.float32)
        new = _sentinel_rows(len(sources))
        birth = np.full(len(sources), self.updates, dtype=np.int64)
        for k, src in enumerate(sources):
            if src[0] == "b":
                new[k] = old[src[1]]
                birth[k] = self.birth[src[1]]
        self._set_stats(new)
        self.birth = birth


# ============================================================================ tree rebuilding


def _volume_spec(vol: AdaptiveVolume, leaf_hook=None) -> list:
    """Nested topology spec of `vol`: ("E",) | ("L", source) | ("I", [8 specs]) per root.
    `leaf_hook(node, brick)` may return a replacement spec for a leaf."""
    types, idx = vol.node_types, vol.node_indices

    def build(n: int):
        t = int(types[n])
        if t == NODE_EMPTY:
            return ("E",)
        if t == NODE_LEAF:
            b = int(idx[n])
            if leaf_hook is not None:
                rep = leaf_hook(n, b)
                if rep is not None:
                    return rep
            return ("L", ("b", b))
        first = int(idx[n])
        return ("I", [build(first + k) for k in range(8)])

    return [build(r) for r in range(vol.num_roots)]


def _spec_arrays(roots: list) -> tuple[np.ndarray, np.ndarray, list]:
    """Canonical breadth-first serialization -> (node_types, node_indices, brick sources);
    bricks are numbered in breadth-first leaf order."""
    types: list[int] = []
    indices: list[int] = []
    sources: list = []
    level = roots
    level_end = len(roots)
    while level:
        nxt: list = []
        for spec in level:
            kind = spec[0]
            if kind == "E":
                types.append(NODE_EMPTY)
                indices.append(0)
            elif kind == "L":
                types.append(NODE_LEAF)
                indices.append(len(sources))
                sources.append(spec[1])
            else:
                types.append(NODE_INTERIOR)
                indices.append(level_end + len(nxt))
                nxt.extend(spec[1])
        level_end += len(nxt)
        level = nxt
    return np.asarray(types, dtype=np.uint8), np.asarray(indices, dtype=np.int64), sources


def _assemble16(kids: Sequence[np.ndarray]) -> np.ndarray:
    """8 sibling bricks (8, 8, 8, C) in octant order -> the (16, 16, 16, C) block they cover."""
    C = kids[0].shape[-1]
    out = np.empty((2 * BRICK_RES,) * 3 + (C,), dtype=np.float64)
    for o, kid in enumerate(kids):
        ox, oy, oz = (o >> 2) & 1, (o >> 1) & 1, o & 1
        out[
            ox * BRICK_RES : (ox + 1) * BRICK_RES,
            oy * BRICK_RES : (oy + 1) * BRICK_RES,
            oz * BRICK_RES : (oz + 1) * BRICK_RES,
        ] = kid
    return out


def _average2(block16: np.ndarray) -> np.ndarray:
    C = block16.shape[-1]
    return block16.reshape(BRICK_RES, 2, BRICK_RES, 2, BRICK_RES, 2, C).mean(axis=(1, 3, 5))


class _SourceEvaluator:
    """Evaluates brick sources against one old per-brick array (values or moments), memoized."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = np.asarray(arr)
        self._up: dict[int, np.ndarray] = {}
        self._memo: dict = {}

    def prefetch_children(self, parents: Sequence[int]) -> None:
        todo = sorted({int(b) for b in parents} - set(self._up))
        if todo:
            up = upsample_bricks(self.arr[todo], 2 * BRICK_RES)
            for k, b in enumerate(todo):
                self._up[b] = up[k]

    def value(self, src: Source) -> np.ndarray:
        """float64 (8, 8, 8, C) brick for `src`."""
        kind = src[0]
        if kind == "b":
            return self.arr[src[1]].astype(np.float64)
        hit = self._memo.get(src)
        if hit is not None:
            return hit
        if kind == "c":
            b, o = int(src[1]), int(src[2])
            self.prefetch_children([b])
            up = self._up[b]
            ox, oy, oz = (o >> 2) & 1, (o >> 1) & 1, o & 1
            val = up[
                ox * BRICK_RES : (ox + 1) * BRICK_RES,
                oy * BRICK_RES : (oy + 1) * BRICK_RES,
                oz * BRICK_RES : (oz + 1) * BRICK_RES,
            ]
        elif kind == "m":
            val = _average2(_assemble16([self.value(s) for s in src[1]]))
        else:
            raise ValueError(f"unknown brick source {src!r}")
        self._memo[src] = val
        return val


def map_bricks(sources: Sequence[Source], arr: np.ndarray) -> np.ndarray:
    """Per-brick array (values or Adam moments, (n_old, 8, 8, 8, C)) on the new topology given by
    `sources` -> (len(sources), 8, 8, 8, C) float32. Children sample the parent's clamp-trilinear
    field at their voxel centers; merged bricks are 2x block averages."""
    arr = np.asarray(arr)
    out = np.empty((len(sources),) + tuple(arr.shape[1:]), dtype=np.float32)
    if not len(sources):
        return out
    keep = [k for k, s in enumerate(sources) if s[0] == "b"]
    if keep:
        out[keep] = arr[[sources[k][1] for k in keep]]
    ev = _SourceEvaluator(arr)
    ev.prefetch_children([s[1] for s in sources if s[0] == "c"])
    for k, s in enumerate(sources):
        if s[0] != "b":
            out[k] = ev.value(s)
    return out


def _rebuilt(vol: AdaptiveVolume, types: np.ndarray, indices: np.ndarray, sources: list) -> AdaptiveVolume:
    bricks = map_bricks(sources, vol.bricks)
    albedo = None if vol.albedo_bricks is None else map_bricks(sources, vol.albedo_bricks)
    return dataclasses.replace(vol, node_types=types, node_indices=indices, bricks=bricks, albedo_bricks=albedo)


def refine_volume(vol: AdaptiveVolume, leaf_nodes: Sequence[int]) -> tuple[AdaptiveVolume, list]:
    """Split the given leaf nodes into 8 leaf children each -> (new volume, brick sources).

    Children's voxels (sigma and albedo alike, raw values) are the parent's clamp-trilinear
    field sampled at the children's voxel centers. Refinement is only approximately
    value-preserving (seams and kinks of the parent field move to the children's borders).
    """
    leaf_nodes = {int(n) for n in leaf_nodes}
    depths = vol.node_depths
    for n in leaf_nodes:
        if vol.node_types[n] != NODE_LEAF:
            raise ValueError(f"node {n} is not a leaf")
        if depths[n] >= vol.max_depth:
            raise ValueError(f"node {n} is at max_depth {vol.max_depth}")

    def hook(n: int, b: int):
        if n in leaf_nodes:
            return ("I", [("L", ("c", b, o)) for o in range(8)])
        return None

    types, indices, sources = _spec_arrays(_volume_spec(vol, hook))
    return _rebuilt(vol, types, indices, sources), sources


def compact_volume(
    vol: AdaptiveVolume,
    tol: float = 0.0,
    albedo_tol: float = 0.0,
    empty_eps: float = 0.0,
) -> tuple[AdaptiveVolume, list, dict[str, Any]]:
    """Prune and merge -> (new volume, brick sources, counts).

    1. Prune: leaves with max sigma (after scale) <= empty_eps become empty nodes.
    2. Merge, bottom-up (so merges cascade): 8 empty siblings become an empty parent; 8 leaf
       siblings become one leaf holding the 2x block average of their sigma and albedo if the
       candidate's field at the children's voxel centers is within `tol` (sigma units, after
       scale and clamping) and `albedo_tol` of the children's values there.
    """
    scale = float(np.float32(vol.scale))
    tol, albedo_tol, empty_eps = float(tol), float(albedo_tol), float(empty_eps)
    n = vol.num_bricks
    sig_max = np.maximum(vol.bricks.reshape(n, -1).max(axis=1).astype(np.float64) * scale, 0.0) if n else np.zeros(0)
    pruned = {int(b) for b in np.nonzero(sig_max <= empty_eps)[0]}
    counts = {"pruned": len(pruned), "merged": 0, "merged_empty": 0}
    ev_s = _SourceEvaluator(vol.bricks)
    ev_a = None if vol.albedo_bricks is None else _SourceEvaluator(vol.albedo_bricks)

    def hook(node: int, b: int):
        return ("E",) if b in pruned else None

    def merge(spec):
        if spec[0] != "I":
            return spec
        kids = [merge(k) for k in spec[1]]
        if all(k[0] == "E" for k in kids):
            counts["merged_empty"] += 1
            return ("E",)
        if not all(k[0] == "L" for k in kids):
            return ("I", kids)
        srcs = tuple(k[1] for k in kids)
        X = _assemble16([ev_s.value(s) for s in srcs])
        cand = _average2(X).astype(np.float32).astype(np.float64)
        up = upsample_bricks(cand[None], 2 * BRICK_RES)[0]
        sx = np.maximum(X * scale, 0.0)
        err = float(np.abs(np.maximum(up * scale, 0.0) - sx).max())
        if err > tol + _FROM_DENSE_REL_SLACK * float(sx.max()):
            return ("I", kids)
        if ev_a is not None:
            A = _assemble16([ev_a.value(s) for s in srcs])
            acand = _average2(A).astype(np.float32).astype(np.float64)
            aup = upsample_bricks(acand[None], 2 * BRICK_RES)[0]
            aerr = float(np.abs(aup - A).max())
            if aerr > albedo_tol + _FROM_DENSE_REL_SLACK * float(np.abs(A).max()):
                return ("I", kids)
        counts["merged"] += 1
        return ("L", ("m", srcs))

    roots = [merge(r) for r in _volume_spec(vol, hook)]
    types, indices, sources = _spec_arrays(roots)
    return _rebuilt(vol, types, indices, sources), sources, counts


# ============================================================================ refinement policy


def _robust_norm(x: np.ndarray) -> float:
    """Median over all leaves; if that is 0, the median of the positive entries; else 0."""
    if x.size == 0:
        return 0.0
    med = float(np.median(x))
    if med > 0.0:
        return med
    pos = x[x > 0.0]
    return float(np.median(pos)) if pos.size else 0.0


def refine_scores(vol: AdaptiveVolume, stats: np.ndarray, albedo_weight: float = 1.0) -> np.ndarray:
    """Per-brick score = ema_g_sigma / median(ema_g_sigma) + albedo_weight * ema_g_albedo /
    median(ema_g_albedo) (medians over all leaves; the albedo term only with albedo bricks)."""
    st = np.asarray(stats, dtype=np.float64).reshape(-1, 2, 4)
    es = np.maximum(st[:, 1, 0], 0.0)
    score = np.zeros(st.shape[0])
    ns = _robust_norm(es)
    if ns > 0.0:
        score += es / ns
    if vol.has_albedo_grid and albedo_weight != 0.0:
        ea = np.maximum(st[:, 1, 1], 0.0)
        na = _robust_norm(ea)
        if na > 0.0:
            score += float(albedo_weight) * ea / na
    return score


def select_refinements(
    vol: AdaptiveVolume,
    stats: np.ndarray,
    policy: TopologyPolicy,
    ages: np.ndarray | None = None,
) -> dict[str, Any]:
    """Pick the leaves to refine this round.

    Eligible leaves: depth < max_depth, not flat, age >= policy.cooldown (when `ages` is given)
    and score > policy.min_score. They are taken in descending score order (ties: lower brick
    index first) while the budget allows (+7 bricks each) and up to max_refine_per_round.
    Returns dict(nodes=[leaf node ids, in order], bricks=[their brick ids], scores (per brick),
    eligible (per-brick mask), flat (per-brick mask), budget_limited (bool)).
    """
    st = np.asarray(stats, dtype=np.float64).reshape(-1, 2, 4)
    n = vol.num_bricks
    if st.shape[0] != n:
        raise ValueError(f"stats has {st.shape[0]} bricks, volume {n}")
    leaf_nodes = np.nonzero(vol.node_types == NODE_LEAF)[0]
    node_of_brick = np.empty(n, dtype=np.int64)
    node_of_brick[vol.node_indices[leaf_nodes]] = leaf_nodes
    depth = vol.node_depths[node_of_brick] if n else np.zeros(0, dtype=np.int64)
    scale = float(vol.scale)
    sig_range = (st[:, 0, 1] - st[:, 0, 0]) * scale
    flat = (sig_range <= policy.flat_tol_sigma) & (st[:, 0, 3] <= policy.flat_tol_albedo)
    scores = refine_scores(vol, st, policy.albedo_weight)
    eligible = (depth < vol.max_depth) & ~flat & np.isfinite(scores) & (scores > policy.min_score)
    if ages is not None:
        eligible &= np.asarray(ages) >= int(policy.cooldown)
    cand = np.nonzero(eligible)[0]
    order = cand[np.lexsort((cand, -scores[cand]))]
    k_budget = max((int(policy.max_bricks) - n) // 7, 0)
    k = min(k_budget, order.size)
    if policy.max_refine_per_round is not None:
        k = min(k, int(policy.max_refine_per_round))
    chosen = order[:k]
    return dict(
        nodes=[int(node_of_brick[b]) for b in chosen],
        bricks=[int(b) for b in chosen],
        scores=scores,
        eligible=eligible,
        flat=flat,
        budget_limited=bool(k_budget < order.size),
    )


# ============================================================================ GPU drivers


def _counts(vol: AdaptiveVolume) -> dict[str, int]:
    st = vol.stats()
    return {"n_bricks": st["n_bricks"], "n_params": st["n_params"], "n_nodes": st["n_nodes"]}


def _apply_topology(bundle, volume_index: int, new_vol: AdaptiveVolume, sources: list, optimizer, tracker) -> None:
    """Swap in `new_vol`, re-upload (majorants refresh in upload) and carry the optimizer state
    and the brick stats over. The caller has already downloaded the parameters."""
    old_stats = tracker.read() if tracker is not None else None
    state = optimizer.export_state() if optimizer is not None else None
    if state is not None and volume_index in state:
        state[volume_index] = {
            f: (map_bricks(sources, m), map_bricks(sources, v)) for f, (m, v) in state[volume_index].items()
        }
    bundle.volumes[volume_index] = new_vol
    bundle.upload()
    if optimizer is not None:
        optimizer.import_state(state)
    if tracker is not None:
        tracker.remap(sources, old_stats)


def adapt_topology(bundle, volume_index: int, optimizer, tracker: BrickStatsTracker, policy: TopologyPolicy, iteration: int) -> dict[str, Any]:
    """One refinement round of adaptive volume `volume_index` when `policy.is_due(iteration)`.

    Reads the brick stats, picks leaves (`select_refinements`), downloads all GPU parameters
    (sigma and albedo: the host copies are stale after optimizer steps), refines, rebuilds the
    tree in canonical order, re-uploads (majorants refreshed) and remaps the Adam moments (no
    reset) and the stats (new bricks restart their EMAs). Call it after `optimizer.step()`.

    Returns a report: iteration, due, refined (count), refined_bricks (old brick ids),
    budget_limited, n_bricks / n_params / n_nodes before and after.
    """
    vol = bundle._adaptive(volume_index)
    before = _counts(vol)
    report: dict[str, Any] = {
        "iteration": int(iteration),
        "due": policy.is_due(iteration),
        "refined": 0,
        "refined_bricks": [],
        "budget_limited": False,
        **{f"{k}_before": v for k, v in before.items()},
        **{f"{k}_after": v for k, v in before.items()},
    }
    if not report["due"]:
        return report
    stats = tracker.read()
    sel = select_refinements(vol, stats, policy, ages=tracker.ages())
    report["budget_limited"] = sel["budget_limited"]
    if not sel["nodes"]:
        return report
    bundle.download_params()
    vol = bundle.volumes[volume_index]
    new_vol, sources = refine_volume(vol, sel["nodes"])
    _apply_topology(bundle, volume_index, new_vol, sources, optimizer, tracker)
    report["refined"] = len(sel["nodes"])
    report["refined_bricks"] = sel["bricks"]
    report.update({f"{k}_after": v for k, v in _counts(new_vol).items()})
    return report


def compact(
    bundle,
    volume_index: int,
    optimizer=None,
    tol: float = 0.0,
    albedo_tol: float = 0.0,
    empty_eps: float = 0.0,
    tracker: BrickStatsTracker | None = None,
) -> dict[str, Any]:
    """Final prune + merge pass (`compact_volume`) on the GPU parameters of volume
    `volume_index`: downloads them, rebuilds, re-uploads (majorants refreshed) and remaps the
    optimizer state (merged moments = block averages) and the tracker when given. Optional
    fine-tuning afterwards is up to the caller.

    Returns a report: pruned, merged, merged_empty, n_bricks / n_params / n_nodes before / after.
    """
    vol = bundle._adaptive(volume_index)
    before = _counts(vol)
    bundle.download_params()
    vol = bundle.volumes[volume_index]
    new_vol, sources, counts = compact_volume(vol, tol=tol, albedo_tol=albedo_tol, empty_eps=empty_eps)
    _apply_topology(bundle, volume_index, new_vol, sources, optimizer, tracker)
    return {
        **counts,
        **{f"{k}_before": v for k, v in before.items()},
        **{f"{k}_after": v for k, v in _counts(new_vol).items()},
    }
