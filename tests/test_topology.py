# SPDX-License-Identifier: Apache-2.0
"""Phase 3b: topology adaptation (docs/adaptive_grid.md, "Phase 3a + 3b contract").

6. adaptive_brick_stats == NumPy reference (min / max / mean / albedo range, gradient norms,
   EMA incl. the reset sentinel).
7. Refine through adapt_topology: valid tree, GPU eval == reference, bounded field and render
   change, parameters synced from the GPU, Adam moments and stats remapped.
8. Policy: budget, flat bricks and max-depth leaves never refined, descending score order.
9. compact: prune / merge rules, majorants, GPU eval, render change, parameter count, moments.
10. End to end: adaptive training from a coarse start vs dense, then compact().
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest
import slangpy as spy

from falcor2_volpath_sm import (
    AdaptiveVolume,
    BrickStatsTracker,
    GPUVolumeOptimizer,
    HeterogeneousVolume,
    PRBVolpathSMIntegrator,
    TopologyPolicy,
    VolumeBundle,
    adapt_topology,
    compact,
    make_mitsuba_pr1939_scene,
    make_multiview_scene,
    make_procedural_cloud_albedo,
    make_procedural_cloud_grid,
    media_tools,
)
from falcor2_volpath_sm.adaptive import BRICK_RES, NODE_EMPTY, NODE_INTERIOR, NODE_LEAF
from falcor2_volpath_sm.topology import (
    STATS_SENTINEL,
    brick_stats_reference,
    compact_volume,
    map_bricks,
    refine_scores,
    refine_volume,
    select_refinements,
)

from test_adaptive_grid import MIXED, make_mixed_grid, sample_points
from test_albedo_grid import smooth_albedo

MEDIUM_SCALE = 2.0


# ----------------------------------------------------------------------------- helpers


def gpu_volume(bundle: VolumeBundle, i: int) -> AdaptiveVolume:
    """Copy of adaptive volume i holding the parameters currently on the GPU."""
    vol = bundle.volumes[i]
    alb = bundle.read_params(i, "albedo") if vol.has_albedo_grid else None
    return dataclasses.replace(vol, bricks=bundle.read_params(i), albedo_bricks=alb)


def leaf_voxel_centers(vol: AdaptiveVolume) -> tuple[np.ndarray, np.ndarray]:
    """World positions of every brick voxel center, (n_bricks * 512, 3), and the brick of each."""
    lo, hi = vol.node_aabbs()
    leaves = np.nonzero(vol.node_types == NODE_LEAF)[0]
    order = np.argsort(vol.node_indices[leaves])
    leaves = leaves[order]  # brick order
    t = (np.arange(BRICK_RES) + 0.5) / BRICK_RES
    g = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    pts = lo[leaves][:, None, :] + g[None, :, :] * (hi[leaves] - lo[leaves])[:, None, :]
    return pts.reshape(-1, 3).astype(np.float32), np.repeat(np.arange(leaves.size), BRICK_RES**3)


def check_gpu_matches_reference(bundle: VolumeBundle, i: int, pts: np.ndarray) -> None:
    vol = bundle.volumes[i]
    np.testing.assert_allclose(media_tools.eval_points(bundle, i, pts), vol.eval_reference(pts), rtol=1e-5, atol=1e-5)
    if vol.has_albedo_grid:
        np.testing.assert_allclose(
            media_tools.eval_albedo_points(bundle, i, pts), vol.eval_albedo_reference(pts), rtol=1e-5, atol=1e-5
        )
    _, _, maj = bundle.read_nodes(i)
    np.testing.assert_allclose(maj, vol.majorants_reference(), rtol=1e-6, atol=0.0)
    node, _ = vol.locate_reference(pts)
    assert np.all(media_tools.eval_points(bundle, i, pts).max(axis=1) <= maj[node])


def inject_grads(bundle: VolumeBundle, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    g = rng.normal(0.0, 1.0, size=bundle.grid_grad_buffer.size // 4).astype(np.float32)
    a = rng.normal(0.0, 0.5, size=bundle.albedo_grad_buffer.size // 4).astype(np.float32)
    bundle.grid_grad_buffer.copy_from_numpy(g)
    bundle.albedo_grad_buffer.copy_from_numpy(a)
    return g, a


def mean_image(integ, vscene, seed: int, spp: int = 256) -> np.ndarray:
    return integ.render(vscene.scene, vscene.camera, vscene.volumes, spp=spp, seed=seed)


# ----------------------------------------------------------------------------- 6. Brick stats


@pytest.mark.parametrize("channels,albedo", [(1, True), (3, True), (1, False)])
def test_brick_stats_match_reference(device: spy.Device, channels: int, albedo: bool) -> None:
    rng = np.random.default_rng(31)
    grid = make_mixed_grid(channels)
    kw = dict(albedo_grid=smooth_albedo(grid.shape[:3], 3), albedo_tol=10.0) if albedo else {}
    vol = AdaptiveVolume.from_dense(grid, **MIXED, scale=MEDIUM_SCALE, **kw)
    # Some negative raw values (min / mean must use raw values, not sigma).
    vol.bricks[0] -= 0.5
    pad = HeterogeneousVolume(
        sigma_t_grid=rng.uniform(0.1, 1.0, (3, 3, 3, 1)).astype(np.float32),
        albedo_grid=rng.uniform(0.1, 0.9, (3, 3, 3, 3)).astype(np.float32),
        aabb_min=(5.0, 5.0, 5.0),
        aabb_max=(6.0, 6.0, 6.0),
    )
    bundle = VolumeBundle(device=device, volumes=[pad, vol])
    beta = 0.8
    tracker = BrickStatsTracker(bundle, 1, ema_beta=beta)
    n = vol.num_bricks
    np.testing.assert_array_equal(tracker.read()[:, 1, 0], STATS_SENTINEL)

    ref = tracker.read()
    sb, sc = bundle.param_range(1)
    ab, ac = bundle.param_range(1, "albedo")
    for step in range(4):
        g, a = inject_grads(bundle, 40 + step)
        if step == 2:
            # Reset sentinel on every third brick: their EMAs restart at the current norms.
            ref[::3, 1, 0] = STATS_SENTINEL
            tracker.write(ref)
        tracker.update()
        ref = brick_stats_reference(
            vol.bricks,
            g[sb : sb + sc].reshape(vol.bricks.shape),
            vol.albedo_bricks,
            a[ab : ab + ac].reshape(vol.albedo_bricks.shape) if albedo else None,
            ref,
            beta,
        )
        got = tracker.read()
        assert got.shape == (n, 2, 4)
        np.testing.assert_allclose(got[:, 0], ref[:, 0], rtol=1e-5, atol=1e-6, err_msg=f"value stats, step {step}")
        np.testing.assert_allclose(got[:, 1], ref[:, 1], rtol=2e-5, atol=1e-6, err_msg=f"gradient stats, step {step}")
    if albedo:
        assert np.all(got[:, 0, 3] > 0.0) and np.all(got[:, 1, 1] > 0.0)
    else:
        assert np.all(got[:, 0, 3] == 0.0) and np.all(got[:, 1, 1] == 0.0)
    assert tracker.updates == 4 and np.all(tracker.ages() == 4)


# ----------------------------------------------------------------------------- 8. Policy (NumPy)


def _synthetic_stats(vol: AdaptiveVolume, rng: np.random.Generator) -> np.ndarray:
    n = vol.num_bricks
    st = np.zeros((n, 2, 4), dtype=np.float32)
    st[:, 0, 0] = rng.uniform(0.0, 0.5, n)
    st[:, 0, 1] = st[:, 0, 0] + rng.uniform(0.0, 1.0, n)
    st[:, 0, 3] = rng.uniform(0.0, 0.3, n)
    st[:, 1, 0] = rng.lognormal(0.0, 1.0, n)
    st[:, 1, 1] = rng.lognormal(0.0, 1.0, n)
    flat = rng.uniform(size=n) < 0.3
    st[flat, 0, 1] = st[flat, 0, 0]  # constant sigma ...
    st[flat, 0, 3] = 0.0  # ... and albedo: flat
    st[:, 1, 0][np.argsort(st[:, 1, 0])[-3:]] *= 50.0  # a few large scores, some of them flat
    return st


def test_policy_selection_rules() -> None:
    rng = np.random.default_rng(5)
    grid = make_mixed_grid(1)
    vol = AdaptiveVolume.from_dense(grid, **MIXED, scale=MEDIUM_SCALE, albedo_grid=smooth_albedo(grid.shape[:3]), albedo_tol=10.0)
    n = vol.num_bricks
    leaf_nodes = np.nonzero(vol.node_types == NODE_LEAF)[0]
    depth_of_brick = np.empty(n, dtype=np.int64)
    depth_of_brick[vol.node_indices[leaf_nodes]] = vol.node_depths[leaf_nodes]
    assert (depth_of_brick == vol.max_depth).any() and (depth_of_brick < vol.max_depth).sum() >= 6

    for trial in range(20):
        st = _synthetic_stats(vol, rng)
        ages = rng.integers(0, 10, size=n)
        policy = TopologyPolicy(
            max_bricks=n + 7 * int(rng.integers(0, 8)) + int(rng.integers(0, 7)),
            max_refine_per_round=None if trial % 2 else int(rng.integers(1, 4)),
            flat_tol_sigma=0.01 * MEDIUM_SCALE,
            flat_tol_albedo=0.01,
            albedo_weight=float(rng.uniform(0.0, 2.0)),
            cooldown=3,
        )
        sel = select_refinements(vol, st, policy, ages=ages)
        chosen = np.asarray(sel["bricks"], dtype=np.int64)
        scores = sel["scores"]

        # Score formula: EMA over median EMA (over all leaves), albedo term weighted.
        expect = st[:, 1, 0] / np.median(st[:, 1, 0]) + policy.albedo_weight * st[:, 1, 1] / np.median(st[:, 1, 1])
        np.testing.assert_allclose(scores, expect, rtol=1e-6)

        flat = ((st[:, 0, 1] - st[:, 0, 0]) * MEDIUM_SCALE <= policy.flat_tol_sigma) & (st[:, 0, 3] <= policy.flat_tol_albedo)
        eligible = (depth_of_brick < vol.max_depth) & ~flat & (ages >= policy.cooldown) & (scores > 0.0)
        np.testing.assert_array_equal(sel["eligible"], eligible)
        assert not flat[chosen].any(), "flat brick refined"
        assert np.all(depth_of_brick[chosen] < vol.max_depth), "max-depth leaf refined"
        assert np.all(ages[chosen] >= policy.cooldown), "brick refined during its cooldown"
        # Budget and cap.
        k_budget = (policy.max_bricks - n) // 7
        k = min(k_budget, int(eligible.sum()))
        if policy.max_refine_per_round is not None:
            k = min(k, policy.max_refine_per_round)
        assert chosen.size == k and n + 7 * chosen.size <= policy.max_bricks
        # Descending score order, and nothing better was left out.
        assert np.all(np.diff(scores[chosen]) <= 0.0)
        rest = np.setdiff1d(np.nonzero(eligible)[0], chosen)
        if chosen.size and rest.size:
            assert scores[rest].max() <= scores[chosen].min()
        np.testing.assert_array_equal(sel["nodes"], [int(np.nonzero((vol.node_types == NODE_LEAF) & (vol.node_indices == b))[0][0]) for b in chosen])

    # No budget left: nothing refined.
    st = _synthetic_stats(vol, rng)
    assert select_refinements(vol, st, TopologyPolicy(max_bricks=n + 6))["bricks"] == []
    # Without albedo bricks the albedo term is ignored.
    plain = AdaptiveVolume.from_dense(grid, **MIXED, scale=MEDIUM_SCALE)
    np.testing.assert_allclose(refine_scores(plain, st, 1.0), st[:, 1, 0] / np.median(st[:, 1, 0]), rtol=1e-6)

    # Schedule.
    pol = TopologyPolicy(start=10, every=5, stop=30)
    assert [i for i in range(40) if pol.is_due(i)] == [10, 15, 20, 25, 30]


def test_refine_and_compact_numpy() -> None:
    """refine_volume / compact_volume / map_bricks on the NumPy side."""
    rng = np.random.default_rng(6)
    grid = make_procedural_cloud_grid(16)
    alb = make_procedural_cloud_albedo(16)
    vol = AdaptiveVolume.from_dense(grid, root_dims=(2, 2, 2), max_depth=2, albedo_grid=alb, scale=MEDIUM_SCALE)
    assert vol.stats()["leaves_per_depth"] == [8]
    new, src = refine_volume(vol, [0, 5])
    assert new.stats()["leaves_per_depth"] == [6, 16] and len(src) == 22
    # Children are the parent field at their voxel centers: exact at those points.
    pts, brick = leaf_voxel_centers(new)
    child = np.isin(brick, [b for b, s in enumerate(src) if s[0] == "c"])
    flat_vals = new.bricks.reshape(-1, 1)[: pts.shape[0]]
    np.testing.assert_allclose(vol.eval_reference(pts[child])[:, 0], MEDIUM_SCALE * np.maximum(flat_vals[child, 0], 0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(vol.eval_albedo_reference(pts[child]), new.albedo_bricks.reshape(-1, 3)[child], rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        refine_volume(new, [int(np.nonzero(new.node_types == NODE_INTERIOR)[0][0])])  # not a leaf
    deep, _ = refine_volume(new, [int(np.nonzero((new.node_types == NODE_LEAF) & (new.node_depths == 1))[0][0])])
    with pytest.raises(ValueError):
        refine_volume(deep, [int(np.nonzero(deep.node_depths == 2)[0][0])])  # at max_depth
    # map_bricks: kept bricks copy, a merge of 8 children of a constant brick is that constant.
    const = np.full((1, 8, 8, 8, 1), 0.7, np.float32)
    srcs = [("b", 0), ("c", 0, 3), ("m", tuple(("c", 0, o) for o in range(8)))]
    out = map_bricks(srcs, const)
    np.testing.assert_allclose(out, 0.7, rtol=1e-6)
    # Merging everything back with an infinite tolerance restores the coarse topology.
    back, _, counts = compact_volume(new, tol=np.inf, albedo_tol=np.inf, empty_eps=-1.0)
    assert counts["merged"] == 2 and back.stats()["leaves_per_depth"] == [8]


# ----------------------------------------------------------------------------- 7. Refine (GPU)


def test_adapt_topology_refine(device: spy.Device) -> None:
    grid = make_procedural_cloud_grid(16)
    vs = make_mitsuba_pr1939_scene(
        device,
        grid,
        medium_scale=MEDIUM_SCALE,
        adaptive=dict(root_dims=(2, 2, 2), max_depth=1, tol=-1.0, empty_eps=-1.0),
        albedo_grid=make_procedural_cloud_albedo(16),
        include_sphere=False,
    )
    bundle = vs.volumes
    assert bundle.volumes[0].stats()["leaves_per_depth"] == [8]
    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4)
    opt = GPUVolumeOptimizer(bundle, lr=0.05, albedo_lr=0.02)
    tracker = BrickStatsTracker(bundle, 0, ema_beta=0.5)
    host_before = bundle.volumes[0].bricks.copy()
    h, w = int(vs.camera.height), int(vs.camera.width)
    dL = np.full((h, w, 3), 1.0 / float(h * w * 3), dtype=np.float32)
    for it in range(3):
        bundle.zero_grad()
        integ.render_backward(vs.scene, vs.camera, bundle, dL, spp=64, seed=100 + it, alt_seed=200 + it, zero_grad=False)
        tracker.update()
        opt.step()

    old = gpu_volume(bundle, 0)
    assert not np.array_equal(old.bricks, host_before), "optimizer steps did not change the parameters"
    state_before = opt.export_state()
    stats_before = tracker.read()
    policy = TopologyPolicy(start=3, every=1, max_bricks=8 + 7 * 3, flat_tol_sigma=0.0, flat_tol_albedo=0.0, cooldown=3)
    expected = select_refinements(old, stats_before, policy, ages=tracker.ages())
    assert len(expected["nodes"]) == 3 and expected["budget_limited"]
    pts = sample_points(np.random.default_rng(1), old, 20000)
    img_before = [mean_image(integ, vs, s) for s in (7, 8)]
    t_before = opt.t

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert adapt_topology(bundle, 0, opt, tracker, policy, iteration=2)["refined"] == 0  # not due
        rep = adapt_topology(bundle, 0, opt, tracker, policy, iteration=3)
    new = bundle.volumes[0]
    assert rep["refined"] == 3 and rep["refined_bricks"] == expected["bricks"]
    assert (rep["n_bricks_before"], rep["n_bricks_after"]) == (8, 29)
    assert rep["n_params_after"] == 29 * 512 * (1 + 3)
    assert new.stats()["leaves_per_depth"] == [5, 24]

    # The tree is the refinement of the GPU parameters (no revert to the stale host copy).
    ref_vol, sources = refine_volume(old, expected["nodes"])
    np.testing.assert_array_equal(new.node_types, ref_vol.node_types)
    np.testing.assert_array_equal(new.bricks, ref_vol.bricks)
    np.testing.assert_array_equal(new.albedo_bricks, ref_vol.albedo_bricks)
    np.testing.assert_array_equal(bundle.read_params(0), ref_vol.bricks)
    check_gpu_matches_reference(bundle, 0, pts)

    # Field change: none outside the refined leaves, bounded inside (approximately value preserving).
    node_old, _ = old.locate_reference(pts)
    in_refined = np.isin(node_old, expected["nodes"])
    d_sigma = np.abs(new.eval_reference(pts) - old.eval_reference(pts)).max(axis=1)
    d_alb = np.abs(new.eval_albedo_reference(pts) - old.eval_albedo_reference(pts)).max(axis=1)
    assert np.all(d_sigma[~in_refined] == 0.0) and np.all(d_alb[~in_refined] == 0.0)
    b_old = old.node_indices[node_old[in_refined]]
    rng_sigma = (old.bricks.reshape(old.num_bricks, -1).max(1) - old.bricks.reshape(old.num_bricks, -1).min(1)) * MEDIUM_SCALE
    rng_alb = old.albedo_bricks.reshape(old.num_bricks, -1).max(1) - old.albedo_bricks.reshape(old.num_bricks, -1).min(1)
    assert np.all(d_sigma[in_refined] <= rng_sigma[b_old] + 1e-5)
    assert np.all(d_alb[in_refined] <= rng_alb[b_old] + 1e-5)
    smax = float(old.eval_reference(pts).max())
    print(f"refine: mean |d sigma| in refined leaves {d_sigma[in_refined].mean():.4f} (max sigma {smax:.2f})")
    assert d_sigma[in_refined].mean() < 0.02 * smax

    # Render change small: below the Monte Carlo noise between two seeds.
    img_after = mean_image(integ, vs, 7)
    noise = float(np.abs(img_before[0] - img_before[1]).mean())
    change = float(np.abs(img_after - img_before[0]).mean())
    print(f"refine: mean |image change| {change:.2e}, seed-to-seed noise {noise:.2e}")
    assert change < 1.5 * noise
    assert abs(float(img_after.mean() - img_before[0].mean())) < 0.005 * float(img_before[0].mean())

    # Adam moments mapped like the values; step counter kept; stats remapped.
    assert opt.t == t_before
    state_after = opt.export_state()
    for f in ("sigma_t", "albedo"):
        for k in range(2):
            np.testing.assert_array_equal(state_after[0][f][k], map_bricks(sources, state_before[0][f][k]))
    assert np.abs(state_after[0]["sigma_t"][0]).max() > 0.0
    stats_after = tracker.read()
    kept = [k for k, s in enumerate(sources) if s[0] == "b"]
    np.testing.assert_array_equal(stats_after[kept], stats_before[[sources[k][1] for k in kept]])
    new_b = [k for k, s in enumerate(sources) if s[0] == "c"]
    assert len(new_b) == 24 and np.all(stats_after[new_b, 1, 0] == STATS_SENTINEL)
    assert np.all(tracker.ages()[new_b] == 0) and np.all(tracker.ages()[kept] == 3)
    # Training continues without a reset warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bundle.zero_grad()
        integ.render_backward(vs.scene, vs.camera, bundle, dL, spp=16, seed=300, alt_seed=400, zero_grad=False)
        tracker.update()
        opt.step()
    assert opt.t == t_before + 1
    assert np.all(tracker.read()[:, 1, 0] >= 0.0)


# ----------------------------------------------------------------------------- 9. Compact (GPU)

COMPACT_TOL, COMPACT_ALBEDO_TOL, COMPACT_EMPTY_EPS = 0.05, 0.05, 1e-3


def make_compact_grids() -> tuple[np.ndarray, np.ndarray]:
    """(64, 16, 16) sigma / RGB albedo over 4 roots along x, each refined to depth 1 (8 leaves):

    - root 0: gentle ramps in sigma and albedo -> the 8 leaves merge,
    - root 1: noise, octant 0 almost empty (sigma 2e-4 <= empty_eps) -> 1 leaf pruned, no merge,
    - root 2: almost empty everywhere -> 8 leaves pruned, then one empty parent,
    - root 3: smooth sigma but noisy albedo -> no merge (albedo_tol).
    """
    rng = np.random.default_rng(12)
    sig = np.zeros((64, 16, 16), dtype=np.float32)
    alb = np.zeros((64, 16, 16, 3), dtype=np.float32)
    i = np.arange(16, dtype=np.float32)
    ramp = 0.6 + 0.01 * i[:, None, None] + 0.005 * i[None, :, None] + 0.003 * i[None, None, :]
    sig[0:16] = ramp
    alb[0:16] = np.stack([0.3 + 0.01 * i, 0.5 + 0.005 * i, 0.7 - 0.01 * i], axis=-1)[:, None, None, :]
    sig[16:32] = rng.uniform(0.3, 1.2, (16, 16, 16))
    sig[16:24, 0:8, 0:8] = 1e-4
    alb[16:32] = 0.6
    sig[32:48] = 2e-4
    alb[32:48] = 0.5
    sig[48:64] = 0.8
    alb[48:64] = rng.uniform(0.3, 0.7, (16, 16, 16, 3))
    return sig[..., None], alb


def test_compact(device: spy.Device) -> None:
    sig, alb = make_compact_grids()
    vol = AdaptiveVolume.from_dense(
        sig, root_dims=(4, 1, 1), max_depth=1, tol=-1.0, empty_eps=-1.0, albedo_grid=alb,
        scale=MEDIUM_SCALE, aabb_min=(-1.0, -0.25, -0.25), aabb_max=(1.0, 0.25, 0.25),
    )
    assert vol.stats()["leaves_per_depth"] == [0, 32]
    pad = HeterogeneousVolume(
        sigma_t_grid=np.full((2, 2, 2, 1), 0.4, np.float32), albedo_grid=np.full((2, 2, 2, 3), 0.5, np.float32),
        aabb_min=(5.0, 5.0, 5.0), aabb_max=(6.0, 6.0, 6.0),
    )
    vs = make_mitsuba_pr1939_scene(device, np.ones((2, 2, 2, 1), np.float32), include_sphere=False)
    vs.volumes = VolumeBundle(device=device, volumes=[pad, vol])
    bundle = vs.volumes
    # Optimizer with non-trivial moments (tiny lr: the parameters stay as designed).
    opt = GPUVolumeOptimizer(bundle, lr=1e-5, albedo_lr=1e-5)
    for s in range(2):
        inject_grads(bundle, 60 + s)
        opt.step()
    old = gpu_volume(bundle, 1)
    state_before = opt.export_state()
    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4)
    img_before = [mean_image(integ, vs, s) for s in (7, 8)]

    # tol = 0: the ramps do not merge (clamp-in-brick error), only pruning happens.
    _, _, c0 = compact_volume(old, tol=0.0, albedo_tol=COMPACT_ALBEDO_TOL, empty_eps=COMPACT_EMPTY_EPS)
    assert c0 == {"pruned": 9, "merged": 0, "merged_empty": 1}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = compact(bundle, 1, opt, tol=COMPACT_TOL, albedo_tol=COMPACT_ALBEDO_TOL, empty_eps=COMPACT_EMPTY_EPS)
    new = bundle.volumes[1]
    assert (rep["pruned"], rep["merged"], rep["merged_empty"]) == (9, 1, 1), rep
    st = new.stats()
    # root 0 -> one depth-0 leaf; root 1 -> 7 leaves + 1 empty; root 2 -> empty; root 3 -> 8 leaves.
    assert st["leaves_per_depth"] == [1, 15] and st["empty_per_depth"] == [1, 1] and st["interior_per_depth"] == [2, 0]
    assert rep["n_params_after"] < rep["n_params_before"] and rep["n_bricks_after"] == 16

    # Error bounds at all old voxel centers: kept leaves exact, merged within tol / albedo_tol,
    # pruned below empty_eps.
    pts, _ = leaf_voxel_centers(old)
    s_old, s_new = old.eval_reference(pts), new.eval_reference(pts)
    a_old, a_new = old.eval_albedo_reference(pts), new.eval_albedo_reference(pts)
    node_new, _ = new.locate_reference(pts)
    is_empty = new.node_types[node_new] == NODE_EMPTY
    merged = (new.node_depths[node_new] == 0) & ~is_empty
    kept = ~is_empty & ~merged
    assert np.all(s_new[is_empty] == 0.0) and np.all(s_old[is_empty] <= COMPACT_EMPTY_EPS)
    assert merged.sum() == 8 * 512 and is_empty.sum() == 9 * 512
    np.testing.assert_array_equal(s_new[kept], s_old[kept])
    np.testing.assert_array_equal(a_new[kept], a_old[kept])
    assert np.abs(s_new[merged] - s_old[merged]).max() <= COMPACT_TOL * (1 + 1e-5)
    assert np.abs(a_new[merged] - a_old[merged]).max() <= COMPACT_ALBEDO_TOL * (1 + 1e-5)

    rng = np.random.default_rng(3)
    check_gpu_matches_reference(bundle, 1, sample_points(rng, new, 20000) * np.float32([1.0, 0.25, 0.25]))
    np.testing.assert_array_equal(bundle.read_params(0), pad.sigma_t_grid)  # other volume untouched

    # Render change bounded.
    img_after = mean_image(integ, vs, 7)
    noise = float(np.abs(img_before[0] - img_before[1]).mean())
    change = float(np.abs(img_after - img_before[0]).mean())
    print(f"compact: mean |image change| {change:.2e}, seed-to-seed noise {noise:.2e}")
    assert change < 1.5 * noise

    # Moments: merged = block average (map_bricks of the compact sources), others moved.
    _, sources, _ = compact_volume(old, tol=COMPACT_TOL, albedo_tol=COMPACT_ALBEDO_TOL, empty_eps=COMPACT_EMPTY_EPS)
    state_after = opt.export_state()
    for f in ("sigma_t", "albedo"):
        for k in range(2):
            np.testing.assert_array_equal(state_after[1][f][k], map_bricks(sources, state_before[1][f][k]))
            np.testing.assert_array_equal(state_after[0][f][k], state_before[0][f][k])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt.step()


# ----------------------------------------------------------------------------- 10. End to end

# 64^3 colored cloud; the tree has 4^3 roots refinable to depth 1 (coarse 32^3, fine 64^3).
E2E = dict(res=64, roots=4, views=4, size=32, iters=60, spp=8, lr=0.1, albedo_lr=0.02, refinements=24,
           per_round=8, start=10, every=5, stop=40, tol=0.5, albedo_tol=0.15, empty_eps=0.25)


def _psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    return float(10.0 * np.log10(max(float(target.max()), 1.0) ** 2 / max(mse, 1e-12)))


def _n_params(vols: VolumeBundle) -> int:
    v = vols.volumes[0]
    return int(v.stats()["n_params"]) if isinstance(v, AdaptiveVolume) else int(v.num_floats + v.num_albedo_floats)


def test_end_to_end_adaptive_training(device: spy.Device) -> None:
    res = E2E["res"]
    target = make_procedural_cloud_grid(res)
    target_alb = make_procedural_cloud_albedo(res)
    scene, cams, target_vols = make_multiview_scene(
        device, target, albedo_grid=target_alb, num_views=E2E["views"] + 1, width=E2E["size"], height=E2E["size"]
    )
    train_cams, held_cam = cams[:-1], cams[-1]
    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4)
    targets = [integ.render(scene, c, target_vols, spp=128, seed=i) for i, c in enumerate(train_cams)]
    held_target = integ.render(scene, held_cam, target_vols, spp=256, seed=99)

    def psnr(vols) -> float:
        return float(np.mean([_psnr(integ.render(scene, c, vols, spp=128, seed=700 + i), t) for i, (c, t) in enumerate(zip(cams, targets + [held_target]))]))

    def train(vols, tracker=None, policy=None):
        opt = GPUVolumeOptimizer(vols, lr=E2E["lr"], min_value=0.0, max_value=5.0, albedo_lr=E2E["albedo_lr"])
        reports = []
        for it in range(E2E["iters"]):
            vols.zero_grad()
            for v, (c, t) in enumerate(zip(train_cams, targets)):
                pred = integ.render(scene, c, vols, spp=E2E["spp"], seed=it * 100 + v)
                dL = (2.0 / pred.size) * (pred - t) / len(train_cams)
                integ.render_backward(scene, c, vols, dL, spp=E2E["spp"], seed=50_000 + it * 100 + v, alt_seed=90_000 + it * 100 + v, zero_grad=False)
            if tracker is not None:
                tracker.update()
            opt.step()
            if tracker is not None:
                reports.append(adapt_topology(vols, 0, opt, tracker, policy, it))
        return opt, reports

    init = lambda r: (np.full((r, r, r, 1), 0.3, np.float32), np.full((r, r, r, 3), 0.5, np.float32))  # noqa: E731
    s0, a0 = init(res)
    dense = make_multiview_scene(device, s0, albedo_grid=a0, num_views=1)[2]
    train(dense)
    psnr_dense, params_dense = psnr(dense), _n_params(dense)

    # Coarse start: all roots are depth-0 leaves with constant values.
    R = E2E["roots"]
    s1, a1 = init(R * 8)
    adaptive = make_multiview_scene(
        device, s1, albedo_grid=a1, num_views=1,
        adaptive=dict(root_dims=(R, R, R), max_depth=1, tol=-1.0, empty_eps=-1.0),
    )[2]
    assert adaptive.volumes[0].stats()["leaves_per_depth"] == [R**3]
    policy = TopologyPolicy(
        start=E2E["start"], every=E2E["every"], stop=E2E["stop"], max_bricks=R**3 + 7 * E2E["refinements"],
        max_refine_per_round=E2E["per_round"], flat_tol_sigma=0.02, flat_tol_albedo=0.02,
    )
    tracker = BrickStatsTracker(adaptive, 0, ema_beta=policy.ema_beta)
    opt, reports = train(adaptive, tracker, policy)
    refined = sum(r["refined"] for r in reports)
    psnr_adaptive, params_adaptive = psnr(adaptive), _n_params(adaptive)

    rep = compact(adaptive, 0, opt, tol=E2E["tol"], albedo_tol=E2E["albedo_tol"], empty_eps=E2E["empty_eps"], tracker=tracker)
    psnr_compact, params_compact = psnr(adaptive), _n_params(adaptive)
    print(
        f"dense {psnr_dense:.2f} dB / {params_dense} params; adaptive {psnr_adaptive:.2f} dB / {params_adaptive} "
        f"({refined} refinements, leaves {adaptive.volumes[0].stats()['leaves_per_depth']}); "
        f"compact {psnr_compact:.2f} dB / {params_compact} ({rep})"
    )
    assert refined > 0 and reports[policy.start]["refined"] > 0
    assert params_adaptive < params_dense
    assert psnr_adaptive > psnr_dense - 1.0, f"adaptive {psnr_adaptive:.2f} dB vs dense {psnr_dense:.2f} dB"
    assert params_compact < params_adaptive
    assert abs(psnr_compact - psnr_adaptive) < 0.5, f"compact changed PSNR {psnr_adaptive:.2f} -> {psnr_compact:.2f}"
