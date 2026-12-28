# SPDX-License-Identifier: Apache-2.0
"""Phase 1 adaptive (brick-tree) grid tests; see docs/adaptive_grid.md, tests A-I.

A. NumPy reference (no GPU): single brick == dense, from_dense round trips, mixed trees.
B-E. GPU media kernels (media_tools.slang) against the NumPy reference.
F-I. Rendering: dense equivalence, unbiasedness vs PRB, finite differences, Beer-Lambert.
"""

from __future__ import annotations

import falcor2 as f2
import numpy as np
import pytest
import slangpy as spy

from falcor2_volpath_sm import (
    MEDIUM_TYPE_ADAPTIVE,
    MEDIUM_TYPE_HETEROGENEOUS,
    MEDIUM_TYPE_HOMOGENEOUS,
    AdaptiveVolume,
    HeterogeneousVolume,
    HomogeneousVolume,
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    VolumeScene,
    add_look_at_camera,
    make_mitsuba_pr1939_scene,
    media_tools,
)
from falcor2_volpath_sm._desc import _VOLUME_DESC_STRUCT
from falcor2_volpath_sm.adaptive import NODE_EMPTY, NODE_INTERIOR, NODE_LEAF
from falcor2_volpath_sm.volume import pack_media

from _grad_helpers import assert_gradients_agree, channel_gradient_sums

MEDIUM_SCALE = 2.0
# Mixed tree: root dims (2, 1, 2), depth 2 -> dense (64, 32, 64). tol / empty_eps in sigma units.
MIXED = dict(root_dims=(2, 1, 2), max_depth=2, tol=0.1, empty_eps=1e-3)
MIXED_EXPECTED_STATS = dict(
    leaves_per_depth=[1, 9, 47],
    empty_per_depth=[1, 1, 1],
    interior_per_depth=[2, 6, 0],
)
CHANNEL_FACTORS = np.array([1.0, 0.6, 1.4], dtype=np.float32)


# ----------------------------------------------------------------------------- helpers


def make_mixed_grid(channels: int = 1) -> np.ndarray:
    """(64, 32, 64, C) grid whose from_dense(**MIXED, scale=2) tree mixes depths and empty nodes.

    Root cells (x, z halves; y spans one root):
    - (0, 0): zero -> empty root.
    - (0, 1): 0.8 + small ripple -> one depth-0 leaf.
    - (1, 1): linear ramp along x -> eight depth-1 leaves (clamp error too big at depth 0).
    - (1, 0): interior; octant 0 zero (empty depth-1 node), octant 7 constant (depth-1 leaf),
      other octants noise (depth-2 leaves) except one zero depth-2 block (empty depth-2 node).
    All non-zero values are >= 0.24 so finite-difference steps of 0.04 never cross zero.
    """
    rng = np.random.default_rng(1)
    g = np.zeros((64, 32, 64), dtype=np.float32)
    i = np.arange(32, dtype=np.float32)
    ripple = 0.01 * np.sin(2.0 * np.pi * i / 32.0)
    g[0:32, :, 32:64] = 0.8 + ripple[:, None, None] + ripple[None, :, None] + ripple[None, None, :]
    g[32:64, :, 32:64] = (0.5 + 0.05 * i)[:, None, None]
    block = rng.uniform(0.4, 1.6, size=(32, 32, 32)).astype(np.float32)
    block[0:16, 0:16, 0:16] = 0.0  # octant 0 -> empty depth-1 node
    block[16:32, 16:32, 16:32] = 1.0  # octant 7 -> depth-1 leaf
    block[0:8, 0:8, 16:24] = 0.0  # octant 1, sub-octant 0 -> empty depth-2 node
    g[32:64, :, 0:32] = block
    g = g[..., None]
    if channels == 3:
        g = g * CHANNEL_FACTORS
    return np.ascontiguousarray(g, dtype=np.float32)


def make_mixed_volume(channels: int = 1, **kwargs) -> AdaptiveVolume:
    kwargs.setdefault("scale", MEDIUM_SCALE)
    return AdaptiveVolume.from_dense(make_mixed_grid(channels), **MIXED, **kwargs)


def dense_eval_reference(grid: np.ndarray, points: np.ndarray, bmin, bmax, scale: float) -> np.ndarray:
    """NumPy mirror of `dense_eval_sigma_t` (float32)."""
    g = grid if grid.ndim == 4 else grid[..., None]
    p = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    bmin = np.asarray(bmin, dtype=np.float32)
    extent = np.maximum(np.asarray(bmax, dtype=np.float32) - bmin, np.float32(1e-12))
    u = np.clip((p - bmin) / extent, 0.0, 1.0).astype(np.float32)
    dims = np.asarray(g.shape[:3], dtype=np.float32)
    coord = np.clip(u * dims - np.float32(0.5), np.float32(0.0), dims - np.float32(1.0)).astype(np.float32)
    i0 = np.floor(coord).astype(np.int64)
    i1 = np.minimum(i0 + 1, np.asarray(g.shape[:3]) - 1)
    f = (coord - i0).astype(np.float32)
    out = np.zeros((p.shape[0], g.shape[3]), dtype=np.float32)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                ix, iy, iz = (i0, i1)[a][:, 0], (i0, i1)[b][:, 1], (i0, i1)[c][:, 2]
                w = (
                    (f[:, 0] if a else 1 - f[:, 0])
                    * (f[:, 1] if b else 1 - f[:, 1])
                    * (f[:, 2] if c else 1 - f[:, 2])
                )
                out += w[:, None] * g[ix, iy, iz, :]
    out = np.maximum(out * np.float32(scale), 0.0)
    return np.repeat(out, 3, axis=1) if g.shape[3] == 1 else out


def node_boundary_points(vol: AdaptiveVolume) -> np.ndarray:
    """Corners, face centers and centers of every node (dyadic, exact in float32)."""
    lo, hi = vol.node_aabbs()
    mid = 0.5 * (lo + hi)
    pts = []
    for sel in np.ndindex(3, 3, 3):
        choice = [lo, mid, hi]
        pts.append(np.stack([choice[sel[a]][:, a] for a in range(3)], axis=1))
    return np.unique(np.concatenate(pts).astype(np.float32), axis=0)


def sample_points(rng: np.random.Generator, vol: AdaptiveVolume, n: int) -> np.ndarray:
    """Random points inside, slightly outside, and on node boundaries of `vol`."""
    inside = rng.uniform(-1.0, 1.0, size=(n, 3))
    outside = rng.uniform(-1.4, 1.4, size=(n // 4, 3))
    return np.concatenate([inside, outside, node_boundary_points(vol)]).astype(np.float32)


# ----------------------------------------------------------------------------- A. NumPy reference


@pytest.mark.parametrize("channels", [1, 3])
def test_a_single_brick_equals_dense_reference(channels: int) -> None:
    rng = np.random.default_rng(2)
    g8 = rng.uniform(0.4, 1.6, size=(8, 8, 8, channels)).astype(np.float32)
    vol = AdaptiveVolume.from_dense(g8, root_dims=(1, 1, 1), max_depth=0, scale=MEDIUM_SCALE)
    assert vol.num_nodes == 1 and vol.num_bricks == 1
    np.testing.assert_array_equal(vol.bricks[0], g8)
    pts = rng.uniform(-1.3, 1.3, size=(20000, 3)).astype(np.float32)
    ref = dense_eval_reference(g8, pts, (-1, -1, -1), (1, 1, 1), MEDIUM_SCALE)
    np.testing.assert_allclose(vol.eval_reference(pts), ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("channels", [1, 3])
def test_a_from_dense_tol0_reproduces_cell_centers(channels: int) -> None:
    rng = np.random.default_rng(3)
    g = rng.uniform(0.2, 1.5, size=(32, 16, 32, channels)).astype(np.float32)
    g[0:16, :, 0:16] = 0.7  # constant root -> merged at depth 0 even with tol = 0
    g[16:24, 0:8, 16:24] = 0.0  # empty depth-1 node
    vol = AdaptiveVolume.from_dense(g, root_dims=(2, 1, 2), max_depth=3, tol=0.0, scale=MEDIUM_SCALE)
    st = vol.stats()
    assert st["leaves_per_depth"][0] == 1 and st["empty_per_depth"][1] == 1
    dense = vol.to_dense(g.shape[:3])
    np.testing.assert_allclose(dense, np.maximum(MEDIUM_SCALE * g, 0.0), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("channels", [1, 3])
def test_a_mixed_tree_within_tol(channels: int) -> None:
    g = make_mixed_grid(channels)
    vol = make_mixed_volume(channels)
    st = vol.stats()
    for key, expected in MIXED_EXPECTED_STATS.items():
        assert st[key] == expected, (key, st)
    assert st["n_params"] == vol.num_bricks * 512 * channels
    assert st["bytes"] == st["n_params"] * 4 + st["n_nodes"] * 8
    dense = vol.to_dense(g.shape[:3])
    sigma = np.maximum(MEDIUM_SCALE * g, 0.0)
    err = float(np.abs(dense - sigma).max())
    assert err <= MIXED["tol"] * (1 + 1e-5), err
    # Empty regions evaluate to exactly zero.
    assert np.all(dense[sigma.max(axis=-1) == 0.0] == 0.0)


def test_a_from_dense_validation() -> None:
    with pytest.raises(ValueError):
        AdaptiveVolume.from_dense(np.zeros((24, 16, 16)), root_dims=(1, 1, 1))  # not 8 * 2^k
    with pytest.raises(ValueError):
        AdaptiveVolume.from_dense(np.zeros((16, 32, 16)), root_dims=(1, 1, 1))  # mixed k
    with pytest.raises(ValueError):
        AdaptiveVolume.from_dense(np.zeros((32, 32, 32)), root_dims=(1, 1, 1), max_depth=1)  # k=2
    vol = make_mixed_volume()
    bad = vol.node_indices.copy()
    bad[np.nonzero(vol.node_types == NODE_INTERIOR)[0][0]] += 8
    with pytest.raises(ValueError):
        AdaptiveVolume(node_types=vol.node_types, node_indices=bad, bricks=vol.bricks, root_dims=(2, 1, 2), max_depth=2)


@pytest.mark.parametrize("channels", [1, 3])
def test_a_reference_adjoint_and_majorants(channels: int) -> None:
    rng = np.random.default_rng(4)
    vol = make_mixed_volume(channels, albedo=(0.3, 0.6, 0.9))
    pts = sample_points(rng, vol, 4000)
    # Bricks are positive, so eval is linear in them: <d, eval(B)> == <adjoint(d), B>.
    d_t = rng.normal(size=(pts.shape[0], 3))
    d_s = rng.normal(size=(pts.shape[0], 3))
    lhs = float(np.sum((d_t + np.asarray((0.3, 0.6, 0.9)) * d_s) * vol.eval_reference(pts)))
    grad = vol.accumulate_reference(pts, d_t, d_s)
    assert grad.shape == vol.bricks.shape
    rhs = float(np.sum(grad * vol.bricks))
    assert abs(lhs - rhs) <= 1e-5 * max(abs(lhs), 1.0), (lhs, rhs)

    maj = vol.majorants_reference()
    assert np.all(maj[vol.node_types == NODE_EMPTY] == 0.0)
    leaf = vol.node_types == NODE_LEAF
    assert np.all(maj[leaf] > 0.0)
    for n in np.nonzero(vol.node_types == NODE_INTERIOR)[0]:
        first = vol.node_indices[n]
        assert maj[n] == maj[first : first + 8].max()
    node, _ = vol.locate_reference(pts)
    assert np.all(vol.eval_reference(pts).max(axis=1) <= maj[node])


def test_a_pack_media_layout() -> None:
    dense = HeterogeneousVolume(sigma_t_grid=np.full((4, 4, 4, 1), 0.5, np.float32))
    mixed = make_mixed_volume(1)
    homog = HomogeneousVolume(sigma_t=0.3)
    rng = np.random.default_rng(5)
    single = AdaptiveVolume.from_dense(rng.uniform(0.1, 1.0, (8, 8, 8, 3)), root_dims=1, max_depth=0)
    vols = [dense, mixed, homog, single]
    packed = pack_media(vols)

    descs = [_VOLUME_DESC_STRUCT.unpack_from(packed.desc_bytes, _VOLUME_DESC_STRUCT.size * i) for i in range(len(vols))]
    assert [d[3] for d in descs] == [
        MEDIUM_TYPE_HETEROGENEOUS,
        MEDIUM_TYPE_ADAPTIVE,
        MEDIUM_TYPE_HOMOGENEOUS,
        MEDIUM_TYPE_ADAPTIVE,
    ]
    # Last 4 uints: grid_offset, use_nee, brick_offset, max_depth; grid_dims / channels before.
    d_mixed, d_single = descs[1], descs[3]
    assert d_mixed[16:20] == (2, 1, 2, 1) and d_mixed[20:24] == (0, 1, 64, 2)
    assert descs[0][16:24] == (4, 4, 4, 1, 0, 1, 0, 0)
    single_brick_off = 64 + mixed.num_floats
    assert d_single[16:20] == (1, 1, 1, 3) and d_single[20:24] == (mixed.num_nodes, 1, single_brick_off, 0)
    assert d_mixed[8:11] == (0.0, 0.0, 0.0)
    assert d_mixed[11] == pytest.approx(float(mixed.majorants_reference().max()))

    np.testing.assert_array_equal(packed.grid_data[0:64], 0.5)
    np.testing.assert_array_equal(packed.grid_data[64 : 64 + mixed.num_floats], mixed.bricks.reshape(-1))
    np.testing.assert_array_equal(packed.grid_data[single_brick_off:], single.bricks.reshape(-1))
    assert packed.grid_offsets == [0, 64, single_brick_off, single_brick_off]
    assert packed.node_offsets == [0, 0, mixed.num_nodes, mixed.num_nodes]

    assert packed.nodes.shape == (mixed.num_nodes + 1, 2)
    info = packed.nodes[:, 0]
    types = info >> 30
    idx = (info & ((1 << 30) - 1)).astype(np.int64)
    np.testing.assert_array_equal(types[: mixed.num_nodes], mixed.node_types)
    inter = mixed.node_types == NODE_INTERIOR
    leaf = mixed.node_types == NODE_LEAF
    np.testing.assert_array_equal(idx[: mixed.num_nodes][inter], mixed.node_indices[inter])  # base 0
    np.testing.assert_array_equal(idx[: mixed.num_nodes][leaf], mixed.node_indices[leaf])
    assert types[-1] == NODE_LEAF and idx[-1] == 0
    np.testing.assert_array_equal(packed.nodes[:, 1], 0)

    # A second copy of the mixed tree after another adaptive volume gets absolute child indices.
    packed2 = pack_media([single, mixed])
    base = single.num_nodes
    idx2 = (packed2.nodes[base:, 0] & ((1 << 30) - 1)).astype(np.int64)
    np.testing.assert_array_equal(idx2[inter], mixed.node_indices[inter] + base)
    np.testing.assert_array_equal(idx2[leaf], mixed.node_indices[leaf])

    # Dense-only scenes still get a 1-node dummy pool.
    assert pack_media([dense, homog]).nodes.shape == (1, 2)


# ----------------------------------------------------------------------------- B-E. GPU media kernels


def make_bundle(device: spy.Device, channels: int) -> tuple[VolumeBundle, AdaptiveVolume, np.ndarray]:
    """Dense 4^3 grid first (non-zero offsets for the adaptive volume), then the mixed tree."""
    rng = np.random.default_rng(6)
    dense_grid = rng.uniform(0.4, 1.6, size=(4, 4, 4, channels)).astype(np.float32)
    dense = HeterogeneousVolume(sigma_t_grid=dense_grid, aabb_min=(-1.5, -1.0, -1.0), aabb_max=(0.5, 1.0, 1.0), scale=1.5)
    vol = make_mixed_volume(channels, albedo=(0.3, 0.6, 0.9))
    return VolumeBundle(device=device, volumes=[dense, vol]), vol, dense_grid


@pytest.mark.parametrize("channels", [1, 3])
def test_b_gpu_eval_matches_reference(device: spy.Device, channels: int) -> None:
    bundle, vol, dense_grid = make_bundle(device, channels)
    rng = np.random.default_rng(7)
    pts = sample_points(rng, vol, 20000)
    gpu = media_tools.eval_points(bundle, 1, pts)
    ref = vol.eval_reference(pts)
    bad = ~np.isclose(gpu, ref, rtol=1e-5, atol=1e-5).all(axis=1)
    assert not bad.any(), f"{int(bad.sum())} mismatches, e.g. p={pts[bad][:3]} gpu={gpu[bad][:3]} ref={ref[bad][:3]}"
    gpu_dense = media_tools.eval_points(bundle, 0, pts)
    ref_dense = dense_eval_reference(dense_grid, pts, (-1.5, -1.0, -1.0), (0.5, 1.0, 1.0), 1.5)
    np.testing.assert_allclose(gpu_dense, ref_dense, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("channels", [1, 3])
def test_c_gpu_accumulate_matches_reference(device: spy.Device, channels: int) -> None:
    bundle, vol, _ = make_bundle(device, channels)
    rng = np.random.default_rng(8)
    pts = sample_points(rng, vol, 20000)
    d_t = rng.normal(size=(pts.shape[0], 3)).astype(np.float32)
    gpu = media_tools.accumulate_points(bundle, 1, pts, d_t)
    ref = vol.accumulate_reference(pts, d_t)
    assert gpu.shape == vol.bricks.shape
    np.testing.assert_allclose(gpu, ref, rtol=1e-4, atol=1e-5 * float(np.abs(ref).max()))
    # Nothing leaks into the dense volume stored in front of the bricks.
    assert np.all(bundle.read_grad(0) == 0.0)


@pytest.mark.parametrize("channels", [1, 3])
def test_d_gpu_majorants(device: spy.Device, channels: int) -> None:
    bundle, vol, _ = make_bundle(device, channels)
    types, indices, maj = bundle.read_nodes(1)
    np.testing.assert_array_equal(types, vol.node_types)
    inter = vol.node_types == NODE_INTERIOR
    np.testing.assert_array_equal(indices[inter], vol.node_indices[inter] + bundle.node_offset(1))
    np.testing.assert_allclose(maj, vol.majorants_reference(), rtol=1e-6, atol=0.0)

    rng = np.random.default_rng(9)
    pts = sample_points(rng, vol, 20000)
    node, _ = vol.locate_reference(pts)
    sigma = media_tools.eval_points(bundle, 1, pts).max(axis=1)
    assert np.all(sigma <= maj[node]), float((sigma - maj[node]).max())

    # update_params refreshes bricks and majorants.
    new = (vol.bricks * rng.uniform(0.5, 2.0, size=(vol.num_bricks, 1, 1, 1, 1))).astype(np.float32)
    bundle.update_params(1, new)
    np.testing.assert_array_equal(bundle.read_params(1), new)
    _, _, maj2 = bundle.read_nodes(1)
    np.testing.assert_allclose(maj2, vol.majorants_reference(), rtol=1e-6, atol=0.0)
    assert not np.allclose(maj2, maj)


def _ray_aabb(o: np.ndarray, d: np.ndarray, bmin: float = -1.0, bmax: float = 1.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(np.abs(d) > 1e-12, 1.0 / d, np.where(d >= 0, 1e30, -1e30))
        t0 = (bmin - o) * inv
        t1 = (bmax - o) * inv
    return np.maximum(np.minimum(t0, t1).max(axis=1), 0.0), np.maximum(t0, t1).min(axis=1)


def test_e_trace_segments(device: spy.Device) -> None:
    bundle, vol, _ = make_bundle(device, 1)
    maj = vol.majorants_reference()
    rng = np.random.default_rng(10)
    n = 512
    # Rays from a sphere of radius 3 toward random interior points, plus axis-aligned rays
    # through node boundary planes and rays starting inside the volume.
    o = rng.normal(size=(n, 3))
    o = 3.0 * o / np.linalg.norm(o, axis=1, keepdims=True)
    target = rng.uniform(-1.0, 1.0, size=(n, 3))
    axis_o = np.array([[-3.0, 0.0, 0.0], [-3.0, 0.5, 0.0], [0.0, -3.0, -0.5], [0.5, 0.25, -3.0], [-3.0, 0.3, 0.7]])
    axis_d = np.array([[1.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0]])
    inner_o = rng.uniform(-0.9, 0.9, size=(64, 3))
    inner_d = rng.normal(size=(64, 3))
    origins = np.concatenate([o, axis_o, inner_o])
    dirs = np.concatenate([target - o, axis_d, inner_d])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    t_min, t_max = _ray_aabb(origins, dirs)
    # Some rays only cover a sub-interval of their AABB overlap.
    sub = rng.uniform(size=t_min.shape) < 0.25
    a, b = rng.uniform(0.0, 0.5, t_min.shape), rng.uniform(0.5, 1.0, t_min.shape)
    t_min, t_max = (
        np.where(sub, t_min + a * (t_max - t_min), t_min),
        np.where(sub, t_min + b * (t_max - t_min), t_max),
    )
    origins, dirs = origins.astype(np.float32), dirs.astype(np.float32)
    t_min, t_max = t_min.astype(np.float32), t_max.astype(np.float32)
    max_segments = 128
    segs, counts = media_tools.trace_segments(bundle, 1, origins, dirs, t_min, t_max, max_segments)

    eps = 1e-4
    n_checked = 0
    for r in range(origins.shape[0]):
        c = int(counts[r])
        assert c <= max_segments, f"ray {r}: {c} segments"
        if not t_max[r] > t_min[r]:
            assert c == 0
            continue
        s = segs[r, :c].astype(np.float64)
        if c:
            assert np.all(s[:, 2] > 0.0), f"ray {r}: kappa <= 0 in {s}"
            assert np.all(s[:, 1] > s[:, 0]), f"ray {r}: empty or reversed segment {s}"
            assert np.all(s[1:, 0] >= s[:-1, 1] - eps), f"ray {r}: overlapping segments {s}"
            assert s[0, 0] >= t_min[r] - eps and s[-1, 1] <= t_max[r] + eps, f"ray {r}: {s} vs [{t_min[r]}, {t_max[r]}]"
            # Inside segments: sigma <= kappa, and kappa is the majorant of the node there.
            u = rng.uniform(0.02, 0.98, size=(c, 8))
            ts = s[:, :1] + u * (s[:, 1:2] - s[:, :1])
            p = origins[r] + ts.reshape(-1, 1) * dirs[r]
            sig = vol.eval_reference(p).max(axis=1).reshape(c, 8)
            assert np.all(sig <= s[:, 2:3] * (1 + 1e-6)), f"ray {r}: sigma above kappa"
            mid = origins[r] + (0.5 * (s[:, 0] + s[:, 1]))[:, None] * dirs[r]
            node, _ = vol.locate_reference(mid)
            np.testing.assert_allclose(s[:, 2], maj[node], rtol=1e-6, err_msg=f"ray {r}")
        # Everything outside the segments (gaps) must have sigma == 0.
        ts = np.linspace(t_min[r], t_max[r], 257, dtype=np.float64)
        inside = np.zeros(ts.shape, dtype=bool)
        near = np.zeros(ts.shape, dtype=bool)
        for k in range(c):
            inside |= (ts >= s[k, 0]) & (ts <= s[k, 1])
            near |= np.abs(ts - s[k, 0]) < eps
            near |= np.abs(ts - s[k, 1]) < eps
        gap = ~inside & ~near
        if gap.any():
            p = origins[r] + ts[gap][:, None] * dirs[r]
            sig = vol.eval_reference(p).max(axis=1)
            assert np.all(sig == 0.0), f"ray {r}: sigma {sig.max():.3g} in a gap"
        n_checked += 1
    assert n_checked > 400
    # The empty root and empty sub-nodes must actually produce gaps on some rays.
    assert int((counts > 1).sum()) > 100


# ----------------------------------------------------------------------------- F-I. Rendering


def _integrators(device: spy.Device) -> dict:
    return {
        "linear": PRBVolpathSMIntegrator.linear(device, max_depth=4),
        "quad": PRBVolpathSMIntegrator.quad(device, max_depth=4),
        "prb": PRBVolpathIntegrator(device, max_depth=4),
    }


@pytest.mark.parametrize("channels", [1, 3])
def test_f_single_brick_rendering_matches_dense(device: spy.Device, channels: int) -> None:
    rng = np.random.default_rng(11)
    grid = rng.uniform(0.4, 1.6, size=(8, 8, 8, channels)).astype(np.float32)
    anis = 0.0 if channels == 1 else 0.6
    vs_dense = make_mitsuba_pr1939_scene(device, grid, anisotropy=anis)
    vs_adapt = make_mitsuba_pr1939_scene(
        device, grid, anisotropy=anis, adaptive=dict(root_dims=(1, 1, 1), max_depth=0)
    )
    assert vs_adapt.volumes.volumes[0].num_bricks == 1
    h, w = int(vs_dense.camera.height), int(vs_dense.camera.width)
    dL = np.full((h, w, 3), 1.0 / float(h * w * 3), dtype=np.float32)
    for name, integ in _integrators(device).items():
        imgs, grads = [], []
        for vs in (vs_dense, vs_adapt):
            imgs.append(integ.render(vs.scene, vs.camera, vs.volumes, spp=32, seed=3))
            integ.render_backward(vs.scene, vs.camera, vs.volumes, dL, spp=32, seed=100, alt_seed=200)
            grads.append(vs.volumes.read_grad(0).reshape(8, 8, 8, channels))
        np.testing.assert_allclose(imgs[1], imgs[0], rtol=1e-4, atol=1e-6, err_msg=f"{name} primal")
        scale = float(np.abs(grads[0]).max())
        np.testing.assert_allclose(grads[1], grads[0], rtol=1e-4, atol=1e-5 * scale, err_msg=f"{name} grad")


def _depth_group_reduce(vol: AdaptiveVolume):
    """Per-seed statistics: per-channel gradient sums over all bricks, then per leaf depth."""
    leaf_nodes = np.nonzero(vol.node_types == NODE_LEAF)[0]
    brick_depth = np.empty(vol.num_bricks, dtype=np.int64)
    brick_depth[vol.node_indices[leaf_nodes]] = vol.node_depths[leaf_nodes]
    depths = sorted(set(brick_depth.tolist()))

    def reduce(grad: np.ndarray) -> np.ndarray:
        per_brick = grad.reshape(vol.num_bricks, -1, vol.channels).sum(axis=1)
        stats = [per_brick.sum(axis=0)]
        stats += [per_brick[brick_depth == d].sum(axis=0) for d in depths]
        return np.concatenate(stats)

    return reduce


_PRB_REFERENCE: dict = {}


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize(
    "config",
    [pytest.param({"segment_slots": 1}, id="linear"), pytest.param({"segment_slots": 5}, id="quad")],
)
def test_g_unbiased_vs_prb(device: spy.Device, channels: int, config: dict) -> None:
    vscene = make_mitsuba_pr1939_scene(
        device, make_mixed_grid(channels), medium_scale=MEDIUM_SCALE, adaptive=MIXED
    )
    vol = vscene.volumes.volumes[0]
    assert vol.stats()["empty_per_depth"] == MIXED_EXPECTED_STATS["empty_per_depth"]
    reduce = _depth_group_reduce(vol)
    n_seeds, spp = 32, 64
    key = (id(device), channels)
    if key not in _PRB_REFERENCE:
        _PRB_REFERENCE[key] = channel_gradient_sums(
            PRBVolpathIntegrator(device, max_depth=4), vscene, n_seeds, spp, reduce=reduce
        )
    v_ref = _PRB_REFERENCE[key]
    v_sm = channel_gradient_sums(
        PRBVolpathSMIntegrator(device, max_depth=4, **config), vscene, n_seeds, spp, reduce=reduce
    )
    assert np.abs(v_ref[:, :channels].mean(axis=0)).min() > 0.0
    assert_gradients_agree(v_ref, v_sm, f"{config} C={channels} (columns: total, then per leaf depth)")


@pytest.mark.parametrize(
    "config",
    [pytest.param({"segment_slots": 5}, id="quad"), pytest.param({"segment_slots": 1}, id="linear")],
)
def test_h_finite_differences(device: spy.Device, config: dict) -> None:
    h = 0.04
    n_seeds = 8
    vscene = make_mitsuba_pr1939_scene(device, make_mixed_grid(1), medium_scale=MEDIUM_SCALE, adaptive=MIXED)
    bundle = vscene.volumes
    base = bundle.volumes[0].bricks.copy()
    assert float(base.min()) > h

    integ = PRBVolpathSMIntegrator(device, max_depth=4, **config)
    losses = {}
    for sign in (1.0, -1.0):
        bundle.update_params(0, base + sign * h)
        losses[sign] = [
            float(integ.render(vscene.scene, vscene.camera, bundle, spp=2048, seed=s).mean()) for s in range(n_seeds)
        ]
    bundle.update_params(0, base)
    fd = (np.asarray(losses[1.0]) - np.asarray(losses[-1.0])) / (2.0 * h)

    ad = channel_gradient_sums(integ, vscene, n_seeds, spp=128)[:, 0]
    se = float(np.sqrt(np.var(fd) / n_seeds + np.var(ad) / n_seeds))
    assert abs(float(np.mean(ad)) - float(np.mean(fd))) < 4.0 * se, (
        f"ad={np.mean(ad):.4e} fd={np.mean(fd):.4e} se={se:.1e} config={config}"
    )


def _orthographic_scene(device: spy.Device, volumes: list) -> VolumeScene:
    """Orthographic camera at z = 5 looking down -Z over [-0.3, 0.3]^2 (as make_colored_slab_scene)."""
    scene = f2.Scene.create(device)
    light = scene.create_entity().create_component(f2.ConstantLight)
    light.color = spy.float3(1.0, 1.0, 1.0)
    light.intensity = 1.0
    camera = add_look_at_camera(
        scene,
        eye=(0.0, 0.0, 5.0),
        target=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        fov_y=float(np.degrees(2.0 * np.arctan(0.3))),
        width=16,
        height=16,
    )
    scene.update()
    return VolumeScene(scene=scene, camera=camera, volumes=VolumeBundle(device=device, volumes=volumes), is_orthographic=True)


def test_i_beer_lambert_constant_block(device: spy.Device) -> None:
    sigma = np.array([0.1, 0.5, 1.0], dtype=np.float32)
    grid = np.zeros((32, 32, 32, 3), dtype=np.float32)
    grid[8:24, 8:24, 8:24] = sigma  # [-0.5, 0.5]^3: one depth-1 octant of each of the 8 roots
    vol = AdaptiveVolume.from_dense(grid, root_dims=(2, 2, 2), max_depth=1, albedo=0.0, scale=2.0)
    st = vol.stats()
    assert st["interior_per_depth"] == [8, 0]
    assert st["leaves_per_depth"] == [0, 8] and st["empty_per_depth"] == [0, 56]
    vscene = _orthographic_scene(device, [vol])

    expected = np.exp(-2.0 * sigma * 1.0)
    images = {}
    for name, integ in _integrators(device).items():
        images[name] = integ.render(
            vscene.scene, vscene.camera, vscene.volumes, spp=1024, seed=3, is_orthographic=True
        )
        np.testing.assert_allclose(images[name].mean(axis=(0, 1)), expected, rtol=0.03, err_msg=name)
    np.testing.assert_allclose(images["quad"].mean(axis=(0, 1)), images["prb"].mean(axis=(0, 1)), rtol=1e-4)


def test_kernels_switch_with_adaptive_media(device: spy.Device) -> None:
    """One integrator alternating between a dense-only and an adaptive bundle on the same scene
    must rebuild its kernels with HAS_ADAPTIVE_MEDIA each time (else the adaptive medium
    renders as empty, or the dense one keeps the slower adaptive-enabled kernels)."""
    rng = np.random.default_rng(12)
    grid = rng.uniform(0.4, 1.6, size=(8, 8, 8, 1)).astype(np.float32)
    vs = make_mitsuba_pr1939_scene(device, grid)
    dense_bundle = vs.volumes
    single = AdaptiveVolume.from_dense(grid, root_dims=(1, 1, 1), max_depth=0, albedo=0.8, scale=2.0)
    adaptive_bundle = VolumeBundle(device=device, volumes=[single])
    assert not dense_bundle.has_adaptive and adaptive_bundle.has_adaptive
    empty_bundle = VolumeBundle(device=device, volumes=[])

    h, w = int(vs.camera.height), int(vs.camera.width)
    dL = np.full((h, w, 3), 1.0 / float(h * w * 3), dtype=np.float32)
    integ = PRBVolpathSMIntegrator.linear(device, max_depth=4)
    background = integ.render(vs.scene, vs.camera, empty_bundle, spp=16, seed=3)
    images, grads = {}, {}
    for it, (label, bundle) in enumerate(
        [("dense", dense_bundle), ("adaptive", adaptive_bundle), ("dense", dense_bundle), ("adaptive", adaptive_bundle)]
    ):
        img = integ.render(vs.scene, vs.camera, bundle, spp=16, seed=3)
        integ.render_backward(vs.scene, vs.camera, bundle, dL, spp=16, seed=100, alt_seed=200)
        grad = bundle.read_grad(0).reshape(8, 8, 8, 1)
        if label in images:
            np.testing.assert_array_equal(img, images[label], err_msg=f"{label} render changed at step {it}")
            np.testing.assert_allclose(grad, grads[label], rtol=1e-5, atol=1e-6 * float(np.abs(grad).max()))
        images[label], grads[label] = img, grad
    assert float(np.abs(images["adaptive"] - background).mean()) > 1e-2, "adaptive medium rendered as empty"
    np.testing.assert_allclose(images["adaptive"], images["dense"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(
        grads["adaptive"], grads["dense"], rtol=1e-4, atol=1e-5 * float(np.abs(grads["dense"]).max())
    )


def test_zero_grad_clears_on_gpu(device: spy.Device) -> None:
    bundle, vol, _ = make_bundle(device, 1)
    rng = np.random.default_rng(13)
    pts = rng.uniform(-1.0, 1.0, size=(4096, 3)).astype(np.float32)
    d_t = rng.normal(size=(4096, 3)).astype(np.float32)
    first = media_tools.accumulate_points(bundle, 1, pts, d_t)
    assert np.abs(first).max() > 0.0
    second = media_tools.accumulate_points(bundle, 1, pts, d_t, zero_grad=False)
    np.testing.assert_allclose(second, 2.0 * first, rtol=1e-5, atol=1e-6 * float(np.abs(first).max()))
    bundle.zero_grad()
    assert np.all(bundle.grid_grad_buffer.to_numpy().view(np.float32) == 0.0)
    again = media_tools.accumulate_points(bundle, 1, pts, d_t)
    np.testing.assert_allclose(again, first, rtol=1e-5, atol=1e-6 * float(np.abs(first).max()))
