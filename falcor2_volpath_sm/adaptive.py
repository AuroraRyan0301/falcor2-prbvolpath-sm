# SPDX-License-Identifier: Apache-2.0
"""Adaptive extinction grids: a forest of octrees over a root grid, with 8^3 bricks on the leaves.

Normative field definition: docs/adaptive_grid.md ("Field definition"). The NumPy reference in
this module (`eval_reference`, `accumulate_reference`, `majorants_reference`) mirrors the
shader (`MEDIUM_TYPE_ADAPTIVE` in slang/volpath_sm/volume.slang) step by step in float32, so
point location agrees with the GPU even on node boundaries.

This module depends only on NumPy; GPU packing lives in `VolumeBundle` (volume.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ._desc import _VOLUME_DESC_STRUCT, MEDIUM_TYPE_ADAPTIVE, _to_float3

BRICK_RES = 8
BRICK_VOXELS = BRICK_RES**3

NODE_EMPTY = 0
NODE_LEAF = 1
NODE_INTERIOR = 2

NODE_TYPE_SHIFT = 30
NODE_INDEX_MASK = (1 << NODE_TYPE_SHIFT) - 1

# Bytes per `AdaptiveNode { uint info; float majorant; }`.
ADAPTIVE_NODE_BYTES = 8

# Child octant offsets in storage order: child = first_child + ((ox << 2) | (oy << 1) | oz).
OCTANT_OFFSETS = np.array([[(o >> 2) & 1, (o >> 1) & 1, o & 1] for o in range(8)], dtype=np.int64)

# Relative float slack for from_dense comparisons (float rounding of averages/interpolation).
_FROM_DENSE_REL_SLACK = 4.0 * float(np.finfo(np.float32).eps)
# Bound on the floats touched per from_dense chunk (keeps memory modest for 512^3 inputs).
_FROM_DENSE_CHUNK_FLOATS = 1 << 24


def _as_dims3(val: int | Sequence[int]) -> tuple[int, int, int]:
    if isinstance(val, (int, np.integer)):
        v = int(val)
        return (v, v, v)
    t = tuple(int(x) for x in val)
    if len(t) != 3:
        raise ValueError(f"Expected an int or 3 ints, got {val!r}")
    return t  # type: ignore[return-value]


def _upsample_weights(size: int) -> np.ndarray:
    """(size, 8) matrix W with W[j, i] = weight of brick voxel i at the center of fine cell j
    when one brick spans `size` fine cells (one axis of step 5 of the field definition)."""
    j = np.arange(size, dtype=np.float64)
    coord = np.clip((j + 0.5) / size * BRICK_RES - 0.5, 0.0, BRICK_RES - 1.0)
    i0 = np.floor(coord).astype(np.int64)
    i1 = np.minimum(i0 + 1, BRICK_RES - 1)
    f = coord - i0
    w = np.zeros((size, BRICK_RES), dtype=np.float64)
    np.add.at(w, (np.arange(size), i0), 1.0 - f)
    np.add.at(w, (np.arange(size), i1), f)
    return w


def _trilinear_corners(l: np.ndarray):
    """Per-point corner indices and weights of step 5 for local coords `l` (n, 3) float32.

    Yields (ix, iy, iz, w) for the 8 corners in the shader's order (c000, c001, ..., c111).
    """
    coord = np.clip(l * np.float32(BRICK_RES) - np.float32(0.5), np.float32(0.0), np.float32(BRICK_RES - 1))
    i0 = np.floor(coord).astype(np.int64)
    i1 = np.minimum(i0 + 1, BRICK_RES - 1)
    f = (coord - i0.astype(np.float32)).astype(np.float32)
    omf = (np.float32(1.0) - f).astype(np.float32)
    ii = (i0, i1)
    ww = (omf, f)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (ww[a][:, 0] * ww[b][:, 1]) * ww[c][:, 2]
                yield ii[a][:, 0], ii[b][:, 1], ii[c][:, 2], w


@dataclass
class AdaptiveVolume:
    """Adaptive (brick-tree) heterogeneous medium.

    Topology is stored in canonical breadth-first order with volume-local indices:

    - `node_types[n]`: NODE_EMPTY (0), NODE_LEAF (1) or NODE_INTERIOR (2).
    - `node_indices[n]`: leaf -> brick index into `bricks`; interior -> local index of the first
      of its 8 consecutive children; empty -> 0.
    - Nodes 0 .. prod(root_dims)-1 are the roots, root (cx, cy, cz) at (cx * ry + cy) * rz + cz,
      followed by all depth-1 nodes, then depth-2 nodes, and so on.

    `bricks` has shape (n_bricks, 8, 8, 8, C) with C in {1, 3}. Values live only on leaves.
    """

    node_types: np.ndarray
    node_indices: np.ndarray
    bricks: np.ndarray
    aabb_min: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    aabb_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    root_dims: tuple[int, int, int] = (8, 8, 8)
    max_depth: int = 3
    albedo: float | tuple[float, float, float] = (0.8, 0.8, 0.8)
    scale: float = 1.0
    anisotropy: float = 0.0
    use_nee: bool = True
    majorant_scale: float = 1.05

    def __post_init__(self) -> None:
        self.root_dims = _as_dims3(self.root_dims)
        if min(self.root_dims) < 1:
            raise ValueError(f"root_dims must be positive, got {self.root_dims}")
        self.max_depth = int(self.max_depth)
        if self.max_depth < 0:
            raise ValueError("max_depth must be >= 0")

        bricks = np.asarray(self.bricks, dtype=np.float32)
        if bricks.ndim == 4:
            bricks = bricks[..., None]
        if bricks.ndim != 5 or bricks.shape[1:4] != (BRICK_RES,) * 3 or bricks.shape[4] not in (1, 3):
            raise ValueError(f"bricks must have shape (n, 8, 8, 8[, 1|3]), got {bricks.shape}")
        self.bricks = np.ascontiguousarray(bricks)

        types = np.asarray(self.node_types)
        idx = np.asarray(self.node_indices)
        if types.ndim != 1 or idx.shape != types.shape:
            raise ValueError("node_types and node_indices must be 1-D arrays of equal length")
        if types.size and (types.min() < 0 or types.max() > NODE_INTERIOR):
            raise ValueError("node_types entries must be 0 (empty), 1 (leaf) or 2 (interior)")
        if idx.size and (idx.min() < 0 or idx.max() > NODE_INDEX_MASK):
            raise ValueError("node_indices out of range")
        self.node_types = np.ascontiguousarray(types, dtype=np.uint8)
        self.node_indices = np.ascontiguousarray(idx, dtype=np.int64)
        self._validate_topology()

    # ------------------------------------------------------------------ topology

    def _validate_topology(self) -> None:
        types, idx = self.node_types, self.node_indices
        n = int(types.size)
        n_roots = self.num_roots
        if n < n_roots:
            raise ValueError(f"need at least {n_roots} root nodes, got {n}")
        depth = np.zeros(n, dtype=np.int32)
        offsets = [0]
        start, end, d = 0, n_roots, 0
        while start < end:
            if end > n:
                raise ValueError("children of the last level run past the end of the node array")
            if d > self.max_depth:
                raise ValueError(f"tree is deeper than max_depth={self.max_depth}")
            depth[start:end] = d
            lvl_types = types[start:end]
            interior = np.nonzero(lvl_types == NODE_INTERIOR)[0]
            expected = end + 8 * np.arange(interior.size, dtype=np.int64)
            if not np.array_equal(idx[start:end][interior], expected):
                raise ValueError(f"interior nodes at depth {d} are not in canonical breadth-first order")
            offsets.append(end)
            start, end, d = end, end + 8 * int(interior.size), d + 1
        if end != n:
            raise ValueError(f"node array has {n} nodes but the tree reaches only {end}")
        leaf = types == NODE_LEAF
        if leaf.any() and (idx[leaf].max() >= self.num_bricks):
            raise ValueError("leaf brick index out of range")
        self._node_depths = depth
        self._level_offsets = offsets

    @property
    def num_roots(self) -> int:
        rx, ry, rz = self.root_dims
        return int(rx * ry * rz)

    @property
    def num_nodes(self) -> int:
        return int(self.node_types.size)

    @property
    def num_bricks(self) -> int:
        return int(self.bricks.shape[0])

    @property
    def channels(self) -> int:
        return int(self.bricks.shape[4])

    @property
    def num_floats(self) -> int:
        return int(self.bricks.size)

    @property
    def node_depths(self) -> np.ndarray:
        """Depth of every node (roots are depth 0)."""
        return self._node_depths

    @property
    def level_offsets(self) -> list[int]:
        """Local node index where each depth level starts, plus the total node count at the end."""
        return list(self._level_offsets)

    @property
    def tree_depth(self) -> int:
        """Deepest level that holds nodes."""
        return len(self._level_offsets) - 2

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_dense(
        cls,
        grid: np.ndarray,
        root_dims: int | Sequence[int] = (8, 8, 8),
        max_depth: int = 3,
        tol: float = 0.0,
        empty_eps: float = 0.0,
        **kwargs: Any,
    ) -> "AdaptiveVolume":
        """Build a tree from a dense grid of shape (Nx, Ny, Nz[, C]).

        Requires N_a = R_a * 8 * 2^k for one common k <= max_depth. A region at depth d covers
        (8 * 2^(k-d))^3 dense voxels. `tol` and `empty_eps` are in sigma units, i.e. on
        sigma = max(scale * value, 0) with the medium `scale` from kwargs:

        - region sigma max <= empty_eps -> empty node (sigma = 0),
        - d == k -> leaf holding the dense block,
        - else candidate = block average by 2^(k-d); leaf if max |sigma(candidate) - sigma(dense)|
          over the region's dense cell centers <= tol (plus a 4-ulp relative float slack), otherwise
          interior and recurse.

        Negative `tol` and `empty_eps` force a uniform tree: every node is refined down to depth k
        and none is empty (e.g. a constant initial grid for optimization on a full tree).

        Remaining kwargs (aabb_min, aabb_max, albedo, scale, anisotropy, use_nee, majorant_scale)
        are passed to the constructor.
        """
        arr = np.asarray(grid, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., None]
        if arr.ndim != 4 or arr.shape[3] not in (1, 3):
            raise ValueError(f"grid must have shape (nx, ny, nz) or (nx, ny, nz, 1|3), got {arr.shape}")
        arr = np.ascontiguousarray(arr)
        R = np.array(_as_dims3(root_dims), dtype=np.int64)
        max_depth = int(max_depth)
        scale = float(kwargs.get("scale", 1.0))
        if scale < 0.0:
            raise ValueError("from_dense requires scale >= 0")

        k = None
        for a in range(3):
            n_a, base = int(arr.shape[a]), int(R[a]) * BRICK_RES
            ratio = n_a // base
            if n_a % base != 0 or ratio < 1 or (ratio & (ratio - 1)) != 0:
                raise ValueError(
                    f"grid axis {a} has {n_a} voxels; need root_dims[{a}] * 8 * 2^k = {base} * 2^k"
                )
            k_a = ratio.bit_length() - 1
            if k is None:
                k = k_a
            elif k_a != k:
                raise ValueError(f"grid shape {arr.shape[:3]} needs one common level k for root_dims {tuple(R)}")
        assert k is not None
        if k > max_depth:
            raise ValueError(f"grid needs depth k={k} > max_depth={max_depth}")

        C = int(arr.shape[3])
        s32 = np.float32(scale)
        tol = float(tol)
        empty_eps = float(empty_eps)

        coords = np.indices(tuple(R)).reshape(3, -1).T.astype(np.int64)  # roots, lexicographic
        types_levels: list[np.ndarray] = []
        idx_levels: list[np.ndarray] = []
        brick_chunks: list[np.ndarray] = []
        n_bricks = 0
        level_end = int(coords.shape[0])

        for d in range(k + 1):
            f = 1 << (k - d)
            S = BRICK_RES * f
            nreg = R << d
            view = arr.reshape(int(nreg[0]), S, int(nreg[1]), S, int(nreg[2]), S, C)
            m = int(coords.shape[0])
            lvl_types = np.empty(m, dtype=np.uint8)
            lvl_bricks: list[np.ndarray] = []
            W = _upsample_weights(S) if d < k else None
            chunk = max(1, _FROM_DENSE_CHUNK_FLOATS // (S**3 * C))
            for c0 in range(0, m, chunk):
                cc = coords[c0 : c0 + chunk]
                blocks = view[cc[:, 0], :, cc[:, 1], :, cc[:, 2], :, :]  # (mc, S, S, S, C)
                sig_max = np.maximum(blocks.reshape(blocks.shape[0], -1).max(axis=1).astype(np.float64) * scale, 0.0)
                empty = sig_max <= empty_eps
                if d == k:
                    leaf = ~empty
                    cand = blocks
                else:
                    cand = (
                        blocks.reshape(-1, BRICK_RES, f, BRICK_RES, f, BRICK_RES, f, C)
                        .mean(axis=(2, 4, 6), dtype=np.float64)
                        .astype(np.float32)
                    )
                    up = np.einsum("ia,nabcC->nibcC", W, cand.astype(np.float64))
                    up = np.einsum("jb,nibcC->nijcC", W, up)
                    up = np.einsum("kc,nijcC->nijkC", W, up)
                    sig_up = np.maximum(up * float(s32), 0.0)
                    sig_dense = np.maximum(blocks.astype(np.float64) * float(s32), 0.0)
                    err = np.abs(sig_up - sig_dense).reshape(blocks.shape[0], -1).max(axis=1)
                    leaf = (~empty) & (err <= tol + _FROM_DENSE_REL_SLACK * sig_max)
                t = np.full(blocks.shape[0], NODE_INTERIOR, dtype=np.uint8)
                t[empty] = NODE_EMPTY
                t[leaf] = NODE_LEAF
                lvl_types[c0 : c0 + chunk] = t
                if leaf.any():
                    lvl_bricks.append(np.ascontiguousarray(cand[leaf], dtype=np.float32))

            lvl_idx = np.zeros(m, dtype=np.int64)
            leaf_pos = np.nonzero(lvl_types == NODE_LEAF)[0]
            lvl_idx[leaf_pos] = n_bricks + np.arange(leaf_pos.size)
            n_bricks += int(leaf_pos.size)
            int_pos = np.nonzero(lvl_types == NODE_INTERIOR)[0]
            lvl_idx[int_pos] = level_end + 8 * np.arange(int_pos.size)
            level_end += 8 * int(int_pos.size)

            types_levels.append(lvl_types)
            idx_levels.append(lvl_idx)
            brick_chunks.extend(lvl_bricks)
            coords = (2 * coords[int_pos][:, None, :] + OCTANT_OFFSETS[None, :, :]).reshape(-1, 3)

        assert coords.shape[0] == 0
        bricks = (
            np.concatenate(brick_chunks, axis=0)
            if brick_chunks
            else np.zeros((0, BRICK_RES, BRICK_RES, BRICK_RES, C), dtype=np.float32)
        )
        return cls(
            node_types=np.concatenate(types_levels),
            node_indices=np.concatenate(idx_levels),
            bricks=bricks,
            root_dims=tuple(int(x) for x in R),
            max_depth=max_depth,
            **kwargs,
        )

    # ------------------------------------------------------------------ NumPy reference

    def locate_reference(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Steps 1-3 of the field definition: (local node index, local coords l in [0, 1]^3)
        of the empty or leaf node containing each point. Float32, mirroring the shader."""
        p = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        bmin = np.asarray(_to_float3(self.aabb_min), dtype=np.float32)
        bmax = np.asarray(_to_float3(self.aabb_max), dtype=np.float32)
        extent = np.maximum(bmax - bmin, np.float32(1e-12))
        u = np.clip((p - bmin) / extent, np.float32(0.0), np.float32(1.0)).astype(np.float32)
        Rf = np.asarray(self.root_dims, dtype=np.float32)
        c = np.minimum(np.floor(u * Rf), Rf - np.float32(1.0)).astype(np.float32)
        l = (u * Rf - c).astype(np.float32)
        ci = c.astype(np.int64)
        _, ry, rz = self.root_dims
        node = (ci[:, 0] * ry + ci[:, 1]) * rz + ci[:, 2]
        types, idx = self.node_types, self.node_indices
        for _ in range(self.max_depth + 1):
            m = types[node] == NODE_INTERIOR
            if not m.any():
                break
            lm = l[m]
            o = lm >= np.float32(0.5)
            oi = o.astype(np.int64)
            node[m] = idx[node[m]] + ((oi[:, 0] << 2) | (oi[:, 1] << 1) | oi[:, 2])
            l[m] = (lm * np.float32(2.0) - o.astype(np.float32)).astype(np.float32)
        return node, l

    def eval_reference(self, points: np.ndarray) -> np.ndarray:
        """sigma_t (scaled, clamped at 0, RGB) at world points (..., 3) -> (n, 3) float32."""
        node, l = self.locate_reference(points)
        n = node.size
        out = np.zeros((n, 3), dtype=np.float32)
        leaf = self.node_types[node] == NODE_LEAF
        if not leaf.any():
            return out
        b = self.node_indices[node[leaf]]
        val = np.zeros((b.size, self.channels), dtype=np.float32)
        for ix, iy, iz, w in _trilinear_corners(l[leaf]):
            val += w[:, None] * self.bricks[b, ix, iy, iz, :]
        val = np.maximum(val * np.float32(self.scale), np.float32(0.0))
        out[leaf] = val if self.channels == 3 else np.repeat(val, 3, axis=1)
        return out

    def accumulate_reference(
        self,
        points: np.ndarray,
        d_sigma_t: np.ndarray,
        d_sigma_s: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact adjoint of `eval_reference` (step 6): gradient w.r.t. `bricks` (float64, same shape)."""
        node, l = self.locate_reference(points)
        dst = np.asarray(d_sigma_t, dtype=np.float64).reshape(-1, 3)
        if dst.shape[0] != node.size:
            raise ValueError("points and d_sigma_t must have the same length")
        g = dst
        if d_sigma_s is not None:
            dss = np.asarray(d_sigma_s, dtype=np.float64).reshape(-1, 3)
            g = dst + np.asarray(_to_float3(self.albedo), dtype=np.float64) * dss
        g = g * float(np.float32(self.scale))
        C = self.channels
        grad = np.zeros((self.num_bricks * BRICK_VOXELS, C), dtype=np.float64)
        leaf = self.node_types[node] == NODE_LEAF
        if not leaf.any():
            return grad.reshape(self.bricks.shape)
        b = self.node_indices[node[leaf]]
        gl = g[leaf]
        gc = gl.sum(axis=1, keepdims=True) if C == 1 else gl
        flat_all, w_all = [], []
        for ix, iy, iz, w in _trilinear_corners(l[leaf]):
            flat_all.append(((b * BRICK_RES + ix) * BRICK_RES + iy) * BRICK_RES + iz)
            w_all.append(w.astype(np.float64))
        flat = np.concatenate(flat_all)
        w = np.concatenate(w_all)
        gc8 = np.tile(gc, (8, 1))
        for c in range(C):
            grad[:, c] += np.bincount(flat, weights=w * gc8[:, c], minlength=grad.shape[0])
        return grad.reshape(self.bricks.shape)

    def majorants_reference(self) -> np.ndarray:
        """Per-node majorants (float32): leaf = max(max(brick) * scale * majorant_scale, 0),
        empty = 0, interior = max of its 8 children."""
        maj = np.zeros(self.num_nodes, dtype=np.float32)
        leaf = np.nonzero(self.node_types == NODE_LEAF)[0]
        if leaf.size:
            bmax = self.bricks.reshape(self.num_bricks, -1).max(axis=1)
            factor = np.float32(float(self.scale) * float(self.majorant_scale))
            maj[leaf] = np.maximum(bmax[self.node_indices[leaf]] * factor, np.float32(0.0))
        offs = self._level_offsets
        for d in range(len(offs) - 3, -1, -1):
            lvl = np.arange(offs[d], offs[d + 1])
            inter = lvl[self.node_types[lvl] == NODE_INTERIOR]
            if inter.size:
                kids = self.node_indices[inter][:, None] + np.arange(8)[None, :]
                maj[inter] = maj[kids].max(axis=1)
        return maj

    def node_aabbs(self) -> tuple[np.ndarray, np.ndarray]:
        """World-space (bmin, bmax) of every node, shape (n_nodes, 3) each (float64)."""
        n = self.num_nodes
        lo = np.zeros((n, 3), dtype=np.float64)
        size = np.zeros((n, 3), dtype=np.float64)
        bmin = np.asarray(_to_float3(self.aabb_min), dtype=np.float64)
        bmax = np.asarray(_to_float3(self.aabb_max), dtype=np.float64)
        cell = (bmax - bmin) / np.asarray(self.root_dims, dtype=np.float64)
        roots = np.indices(self.root_dims).reshape(3, -1).T
        lo[: self.num_roots] = bmin + roots * cell
        size[: self.num_roots] = cell
        offs = self._level_offsets
        for d in range(len(offs) - 2):
            lvl = np.arange(offs[d], offs[d + 1])
            inter = lvl[self.node_types[lvl] == NODE_INTERIOR]
            if inter.size == 0:
                continue
            kids = (self.node_indices[inter][:, None] + np.arange(8)[None, :]).reshape(-1)
            half = np.repeat(size[inter] * 0.5, 8, axis=0)
            lo[kids] = np.repeat(lo[inter], 8, axis=0) + np.tile(OCTANT_OFFSETS, (inter.size, 1)) * half
            size[kids] = half
        return lo, lo + size

    def to_dense(self, res: int | Sequence[int]) -> np.ndarray:
        """Sample sigma_t (scaled, as `eval_reference`) at the cell centers of a res grid
        -> (rx, ry, rz, C) float32."""
        rx, ry, rz = _as_dims3(res)
        bmin = np.asarray(_to_float3(self.aabb_min), dtype=np.float64)
        bmax = np.asarray(_to_float3(self.aabb_max), dtype=np.float64)
        axes = [bmin[a] + (np.arange(n) + 0.5) / n * (bmax[a] - bmin[a]) for a, n in enumerate((rx, ry, rz))]
        out = np.empty((rx, ry, rz, self.channels), dtype=np.float32)
        yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), axis=-1).reshape(-1, 2)
        for i in range(rx):
            pts = np.concatenate([np.full((yz.shape[0], 1), axes[0][i]), yz], axis=1)
            vals = self.eval_reference(pts)[:, : self.channels]
            out[i] = vals.reshape(ry, rz, self.channels)
        return out

    def stats(self) -> dict[str, Any]:
        """Node and leaf counts per depth, parameter count and GPU bytes."""
        depths = self._node_depths
        n_levels = len(self._level_offsets) - 1
        per = {}
        for name, t in (("empty", NODE_EMPTY), ("leaf", NODE_LEAF), ("interior", NODE_INTERIOR)):
            per[name] = [int(np.count_nonzero((self.node_types == t) & (depths == d))) for d in range(n_levels)]
        brick_bytes = int(self.bricks.size) * 4
        node_bytes = self.num_nodes * ADAPTIVE_NODE_BYTES
        return {
            "root_dims": tuple(self.root_dims),
            "max_depth": self.max_depth,
            "tree_depth": self.tree_depth,
            "channels": self.channels,
            "n_nodes": self.num_nodes,
            "n_leaves": int(np.count_nonzero(self.node_types == NODE_LEAF)),
            "n_empty": int(np.count_nonzero(self.node_types == NODE_EMPTY)),
            "n_interior": int(np.count_nonzero(self.node_types == NODE_INTERIOR)),
            "nodes_per_depth": [int(self._level_offsets[d + 1] - self._level_offsets[d]) for d in range(n_levels)],
            "leaves_per_depth": per["leaf"],
            "empty_per_depth": per["empty"],
            "interior_per_depth": per["interior"],
            "n_bricks": self.num_bricks,
            "n_params": int(self.bricks.size),
            "brick_bytes": brick_bytes,
            "node_bytes": node_bytes,
            "bytes": brick_bytes + node_bytes,
        }

    # ------------------------------------------------------------------ GPU packing (pure NumPy)

    def pack_nodes(self, node_base: int, majorants: np.ndarray | None = None) -> np.ndarray:
        """`AdaptiveNode` records as a (n_nodes, 2) uint32 array: info, majorant bits.

        info = type << 30 | index; interior indices are made absolute by adding `node_base`.
        Majorants default to 0 (the GPU maintenance kernels fill them in).
        """
        types = self.node_types.astype(np.uint64)
        idx = self.node_indices.astype(np.uint64)
        interior = self.node_types == NODE_INTERIOR
        idx = np.where(interior, idx + np.uint64(node_base), idx)
        idx = np.where(self.node_types == NODE_EMPTY, np.uint64(0), idx)
        if idx.size and int(idx.max()) > NODE_INDEX_MASK:
            raise ValueError("node index does not fit in 30 bits")
        out = np.zeros((self.num_nodes, 2), dtype=np.uint32)
        out[:, 0] = ((types << np.uint64(NODE_TYPE_SHIFT)) | idx).astype(np.uint32)
        if majorants is not None:
            out[:, 1] = np.asarray(majorants, dtype=np.float32).reshape(self.num_nodes).view(np.uint32)
        return out

    def pack_desc(self, grid_offset: int, brick_offset: int = 0) -> bytes:
        """96-byte `VolumeDesc`: grid_offset = absolute first root node, brick_offset = float
        index of brick 0 in grid_data, majorant = global max node majorant (informational)."""
        bmin = _to_float3(self.aabb_min)
        bmax = _to_float3(self.aabb_max)
        alb = _to_float3(self.albedo)
        rx, ry, rz = self.root_dims
        maj = self.majorants_reference()
        majorant = float(maj.max()) if maj.size else 0.0
        return _VOLUME_DESC_STRUCT.pack(
            bmin[0], bmin[1], bmin[2], MEDIUM_TYPE_ADAPTIVE,
            bmax[0], bmax[1], bmax[2], float(self.scale),
            0.0, 0.0, 0.0, majorant,
            alb[0], alb[1], alb[2], float(self.anisotropy),
            rx, ry, rz, self.channels,
            int(grid_offset), 1 if self.use_nee else 0, int(brick_offset), int(self.max_depth),
        )
