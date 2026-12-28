# SPDX-License-Identifier: Apache-2.0
"""Phase 3c addendum: coarse majorant grid for dense volumes (docs/adaptive_grid.md,
"Phase 3c addendum (user, 2026-12-28)").

1. GPU cell majorants (media_tools.slang dense_update_majorant_grid) == dense_majorant_grid_reference,
   on upload and after GPU refreshes, for non-divisible dims, RGB grids, negative / NaN voxels and
   several dense volumes at non-zero offsets in one bundle.
2. MajorantIterator over the cells: segments sorted and disjoint inside [t_min, t_max], sigma <= kappa
   at random points of every segment (conservative), sigma == 0 in every gap (only zero cells skipped).
3. F = 8 vs F = 0: primal images and SM quad / SM linear / PRB gradients agree statistically.
4. Central finite differences with F = 8 (SM quad and linear).
(F = 0 bit-identity is covered by tests/test_dense_regression.py.)
"""

from __future__ import annotations

import numpy as np
import pytest
import slangpy as spy

from falcor2_volpath_sm import (
    HeterogeneousVolume,
    HomogeneousVolume,
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    make_mitsuba_pr1939_scene,
    media_tools,
)
from falcor2_volpath_sm.scenes import VolumeScene
from falcor2_volpath_sm.volume import dense_majorant_grid_reference

from _grad_helpers import assert_gradients_agree, channel_gradient_sums


def sparse_grid(shape: tuple[int, int, int], channels: int, seed: int, negative: bool = False) -> np.ndarray:
    """Random positive voxels, an empty (zero) slab x < 0.6 n_x (wide enough to zero whole cells
    including their one-voxel halo), a dense hot block and a few spikes outside the slab."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.05, 1.0, size=shape + (channels,)).astype(np.float32)
    nx, ny, nz = shape
    x0 = int(0.6 * nx)
    g[:x0] = 0.0
    g[x0 : x0 + 3, ny // 3 : ny // 3 + 4, nz // 4 : nz // 4 + 5] = 4.0
    for _ in range(4):
        g[(int(rng.integers(x0, nx)),) + tuple(int(rng.integers(0, n)) for n in shape[1:])] = rng.uniform(6.0, 9.0)
    if negative:
        g[rng.uniform(size=g.shape) < 0.05] = -2.0
    return g


def make_bundle(device: spy.Device) -> VolumeBundle:
    """[homogeneous, dense F=4 (13x9x20), dense F=0, dense RGB F=3 with negatives (7x8x6x3),
    dense F=16 > dims (5x6x7, one cell), dense F=8 (16^3)]."""
    vols = [
        HomogeneousVolume(aabb_min=(4.0, 4.0, 4.0), aabb_max=(5.0, 5.0, 5.0), sigma_t=0.5),
        HeterogeneousVolume(sigma_t_grid=sparse_grid((13, 9, 20), 1, 1), scale=1.5, majorant_cell_factor=4),
        HeterogeneousVolume(sigma_t_grid=sparse_grid((6, 6, 6), 1, 2)),
        HeterogeneousVolume(
            sigma_t_grid=sparse_grid((7, 8, 6), 3, 3, negative=True),
            aabb_min=(-1.0, -0.5, -2.0), aabb_max=(1.5, 1.0, 0.5), scale=0.7, majorant_cell_factor=3,
        ),
        HeterogeneousVolume(sigma_t_grid=sparse_grid((5, 6, 7), 1, 4), majorant_cell_factor=16),
        HeterogeneousVolume(sigma_t_grid=sparse_grid((16, 16, 16), 1, 5), scale=2.0, majorant_cell_factor=8),
    ]
    return VolumeBundle(device=device, volumes=vols)


CELL_VOLUMES = (1, 3, 4, 5)


def test_gpu_majorant_grid_matches_reference(device: spy.Device) -> None:
    bundle = make_bundle(device)
    for i in CELL_VOLUMES:  # upload (host reference)
        np.testing.assert_array_equal(bundle.read_majorant_grid(i), dense_majorant_grid_reference(bundle.volumes[i]))
    for i in CELL_VOLUMES:  # GPU kernel via set_params -> refresh_majorants
        vol = bundle.volumes[i]
        new = sparse_grid(vol.dims, vol.channels, 100 + i, negative=(i == 3))
        if i == 1:
            new[2, 3, 4, 0] = np.nan  # NaN counts as 0
        bundle.set_params(i, new)
        ref = dense_majorant_grid_reference(vol)
        assert ref.shape == vol.majorant_cell_dims
        np.testing.assert_array_equal(bundle.read_majorant_grid(i), ref, err_msg=f"volume {i}")
        if i != 4:
            assert (ref == 0.0).any() and (ref > 0.0).any(), f"volume {i}: need zero and non-zero cells"
    # Full refresh after clobbering the buffer: every cell grid recomputed on the GPU.
    n = bundle.majorant_grid_buffer.size // 4
    bundle.majorant_grid_buffer.copy_from_numpy(np.full(n, -1.0, np.float32))
    bundle.refresh_majorants()
    for i in CELL_VOLUMES:
        np.testing.assert_array_equal(bundle.read_majorant_grid(i), dense_majorant_grid_reference(bundle.volumes[i]))


def _random_rays(rng: np.random.Generator, vol, n: int):
    bmin, bmax = np.asarray(vol.aabb_min, np.float64), np.asarray(vol.aabb_max, np.float64)
    c, ext = 0.5 * (bmin + bmax), bmax - bmin
    o = c + rng.uniform(-0.8, 0.8, size=(n, 3)) * ext
    d = rng.normal(size=(n, 3))
    # Axis-aligned rays, and rays inside a cell-face plane (exact cell boundaries).
    k = n // 8
    d[:k] = np.eye(3)[rng.integers(0, 3, size=k)] * rng.choice([-1.0, 1.0], size=(k, 1))
    f = min(vol.majorant_cell_factor, vol.dims[0])
    o[k : 2 * k, 0] = bmin[0] + (f / vol.dims[0]) * ext[0]
    d[k : 2 * k, 0] = 0.0
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t_min = rng.uniform(0.0, 0.3, size=n)
    t_max = t_min + rng.uniform(0.5, 2.0, size=n) * float(np.linalg.norm(ext))
    return o, d, t_min, t_max


@pytest.mark.parametrize("vi", CELL_VOLUMES)
def test_cell_segments_conservative_and_complete(device: spy.Device, vi: int) -> None:
    bundle = make_bundle(device)
    vol = bundle.volumes[vi]
    rng = np.random.default_rng(20 + vi)
    n, max_seg, per_seg = 512, 128, 16
    o, d, t_min, t_max = _random_rays(rng, vol, n)
    segs, counts = media_tools.trace_segments(bundle, vi, o, d, t_min, t_max, max_segments=max_seg)
    assert counts.max() < max_seg
    pts_in, kap, pts_gap = [], [], []
    for r in range(n):
        s = segs[r, : counts[r]].astype(np.float64)
        if len(s):
            assert np.all(s[:, 1] >= s[:, 0]) and np.all(s[:, 2] > 0.0)
            assert s[0, 0] >= t_min[r] - 1e-5 and s[-1, 1] <= t_max[r] + 1e-5
            assert np.all(s[1:, 0] >= s[:-1, 1] - 1e-6), f"ray {r}: overlapping / unsorted segments"
        ts = s[:, :1] + rng.uniform(size=(len(s), per_seg)) * (s[:, 1:2] - s[:, :1])
        pts_in.append(o[r] + ts.reshape(-1, 1) * d[r])
        kap.append(np.repeat(s[:, 2], per_seg))
        # Gaps between t_min, the segments and t_max (interior points only).
        edges = np.concatenate([[t_min[r]], s[:, :2].reshape(-1), [t_max[r]]]).reshape(-1, 2)
        for a, b in edges:
            if b - a > 1e-4:
                tg = a + (b - a) * rng.uniform(0.01, 0.99, size=4)
                pts_gap.append(o[r] + tg[:, None] * d[r])
    p = np.concatenate(pts_in).astype(np.float32)
    k = np.concatenate(kap)
    sigma = media_tools.eval_points(bundle, vi, p).max(axis=1)
    ratio = sigma / k
    assert not (sigma > k).any(), f"{int((sigma > k).sum())} points above kappa, worst sigma/kappa {float(ratio.max()):.4f}"
    assert float(ratio.max()) > 0.5, "majorants should be reasonably tight somewhere"
    if vi != 4:
        assert pts_gap, "expected skipped zero cells"
    if pts_gap:
        g = media_tools.eval_points(bundle, vi, np.concatenate(pts_gap).astype(np.float32))
        assert np.all(g == 0.0), f"skipped region with sigma > 0: max {float(g.max()):.3e}"


# ----------------------------------------------------------------------------- rendering


def _scene_with_factor(device: spy.Device, grid: np.ndarray, factor: int) -> VolumeScene:
    vs = make_mitsuba_pr1939_scene(device, grid, include_sphere=False, width=16, height=16)
    v0 = vs.volumes.volumes[0]
    vol = HeterogeneousVolume(
        sigma_t_grid=v0.sigma_t_grid, aabb_min=v0.aabb_min, aabb_max=v0.aabb_max, albedo=v0.albedo,
        scale=v0.scale, anisotropy=v0.anisotropy, majorant_cell_factor=factor,
    )
    return VolumeScene(scene=vs.scene, camera=vs.camera, volumes=VolumeBundle(device=device, volumes=[vol]))


def render_grid() -> np.ndarray:
    """32^3, strictly positive (PRB is unbiased): thin background, a dense block, a spike."""
    rng = np.random.default_rng(7)
    g = rng.uniform(0.05, 0.15, size=(32, 32, 32, 1)).astype(np.float32)
    g[6:14, 10:22, 4:20] = rng.uniform(1.5, 3.0, size=(8, 12, 16, 1))
    g[24, 20, 16] = 8.0
    return g


def _regions(grad: np.ndarray) -> np.ndarray:
    """Gradient sums over the dense block and over the thin background."""
    m = np.zeros(grad.shape[:3], bool)
    m[6:14, 10:22, 4:20] = True
    return np.array([grad[m].sum(), grad[~m].sum()])


def test_primal_matches_global_majorant(device: spy.Device) -> None:
    grid = render_grid()
    a, b = _scene_with_factor(device, grid, 0), _scene_with_factor(device, grid, 8)
    assert b.volumes.read_majorant_grid(0).shape == (4, 4, 4)
    integ = PRBVolpathSMIntegrator(device, max_depth=6)
    n = 8

    def stats(vs):
        return np.asarray([
            integ.render(vs.scene, vs.camera, vs.volumes, spp=512, seed=40 + s).reshape(4, 4, 4, 4, 3).mean(axis=(1, 3)).reshape(-1)
            for s in range(n)
        ], np.float64)

    sa, sb = stats(a), stats(b)
    se = np.sqrt((sa.var(axis=0) + sb.var(axis=0)) / n)
    diff = np.abs(sa.mean(axis=0) - sb.mean(axis=0))
    assert np.all(diff < 4.0 * se + 1e-6), f"max diff/se {float((diff / np.maximum(se, 1e-12)).max()):.2f}"


@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(dict(segment_slots=7), id="sm_quad"),
        pytest.param(dict(segment_slots=1), id="sm_linear"),
        pytest.param(dict(mode="prb"), id="prb"),
    ],
)
def test_gradients_match_global_majorant(device: spy.Device, cfg: dict) -> None:
    grid = render_grid()
    n_seeds, spp = 16, 32

    def integ():
        if cfg.get("mode") == "prb":
            return PRBVolpathIntegrator(device, max_depth=6)
        return PRBVolpathSMIntegrator(device, max_depth=6, **cfg)

    v0 = channel_gradient_sums(integ(), _scene_with_factor(device, grid, 0), n_seeds, spp, reduce=_regions)
    v8 = channel_gradient_sums(integ(), _scene_with_factor(device, grid, 8), n_seeds, spp, reduce=_regions)
    assert np.abs(v0.mean(axis=0)).min() > 0.0
    assert_gradients_agree(v0, v8, f"F=0 vs F=8 {cfg}")


@pytest.mark.parametrize(
    "cfg", [pytest.param(dict(segment_slots=7), id="sm_quad"), pytest.param(dict(segment_slots=1), id="sm_linear")]
)
def test_finite_differences_with_majorant_grid(device: spy.Device, cfg: dict) -> None:
    """d mean(img) / d(sigma + h) over all voxels with F = 8: AD sum vs central FD."""
    grid = render_grid()
    h, n_seeds = 0.04, 8
    vs = _scene_with_factor(device, grid, 8)
    integ = PRBVolpathSMIntegrator(device, max_depth=6, **cfg)
    losses = {}
    for sign in (1.0, -1.0):
        vs.volumes.set_params(0, grid + sign * h)
        losses[sign] = np.asarray(
            [float(integ.render(vs.scene, vs.camera, vs.volumes, spp=2048, seed=s).mean()) for s in range(n_seeds)]
        )
    vs.volumes.set_params(0, grid)
    fd = (losses[1.0] - losses[-1.0]) / (2.0 * h)
    ad = channel_gradient_sums(integ, vs, n_seeds, spp=128)[:, 0]
    se = float(np.sqrt(np.var(fd) / n_seeds + np.var(ad) / n_seeds))
    assert abs(float(ad.mean()) - float(fd.mean())) < 4.0 * se, f"ad={ad.mean():.4e} fd={fd.mean():.4e} se={se:.1e}"
    assert abs(float(fd.mean())) > 4.0 * se
