# SPDX-License-Identifier: Apache-2.0
"""Spatially varying RGB albedo grids (docs/adaptive_grid.md, "Albedo grids").

1. GPU albedo eval == NumPy reference (dense, adaptive mixed tree with empty nodes, constant).
2. GPU sigma and albedo adjoint (debug_accumulate_points_full) == NumPy reference.
3. Albedo gradient vs central finite differences through the renderer (sample matching quad and
   linear), and sample matching vs PRB on albedo gradient sums where sigma > 0.
4. Joint sigma + albedo reconstruction of a colored cloud: dense and uniform tree.
(The constant-albedo path is covered by the existing suite, including the dense regression.)
"""

from __future__ import annotations

import numpy as np
import pytest
import slangpy as spy

from falcor2_volpath_sm import (
    AdaptiveVolume,
    GPUVolumeOptimizer,
    HeterogeneousVolume,
    HomogeneousVolume,
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    make_mitsuba_pr1939_scene,
    make_multiview_scene,
    make_procedural_cloud_albedo,
    make_procedural_cloud_grid,
    media_tools,
)
from falcor2_volpath_sm._desc import _VOLUME_DESC_STRUCT
from falcor2_volpath_sm.volume import pack_media

from _grad_helpers import assert_gradients_agree, channel_gradient_sums
from test_adaptive_grid import MIXED, MIXED_EXPECTED_STATS, make_mixed_grid, sample_points

MEDIUM_SCALE = 2.0
CONST_ALBEDO = (0.3, 0.6, 0.9)


def smooth_albedo(shape: tuple[int, int, int], seed: int = 0) -> np.ndarray:
    """Smooth RGB albedo in [0.2, 0.9] with a little noise, shape (*shape, 3)."""
    rng = np.random.default_rng(seed)
    axes = [np.linspace(0.0, 1.0, n, dtype=np.float32) for n in shape]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    base = np.stack([0.55 + 0.3 * np.sin(3.0 * x + 1.0), 0.55 + 0.3 * np.cos(2.0 * y + z), 0.4 + 0.4 * x * z], axis=-1)
    noisy = base + rng.uniform(-0.03, 0.03, size=base.shape)
    return np.clip(noisy, 0.2, 0.9).astype(np.float32)


def make_albedo_bundle(device: spy.Device, channels: int):
    """[dense with albedo grid, homogeneous, dense without albedo grid, adaptive mixed tree with
    albedo bricks]: albedo blocks at non-zero offsets, constant-albedo volumes in between."""
    rng = np.random.default_rng(21)
    dense_grid = rng.uniform(0.4, 1.6, size=(5, 4, 6, channels)).astype(np.float32)
    dense = HeterogeneousVolume(
        sigma_t_grid=dense_grid,
        albedo_grid=smooth_albedo((5, 4, 6), seed=1),
        aabb_min=(-1.5, -1.0, -1.0),
        aabb_max=(0.5, 1.0, 1.0),
        scale=1.5,
        albedo=CONST_ALBEDO,
    )
    homog = HomogeneousVolume(aabb_min=(4.0, 4.0, 4.0), aabb_max=(5.0, 5.0, 5.0), sigma_t=0.5, albedo=(0.1, 0.2, 0.3))
    plain = HeterogeneousVolume(
        sigma_t_grid=rng.uniform(0.4, 1.6, size=(4, 4, 4, 1)).astype(np.float32),
        albedo=(0.7, 0.5, 0.2),
    )
    grid = make_mixed_grid(channels)
    # albedo_tol large: the albedo must not change the MIXED topology.
    vol = AdaptiveVolume.from_dense(
        grid,
        **MIXED,
        albedo_grid=smooth_albedo(grid.shape[:3], seed=2),
        albedo_tol=10.0,
        scale=MEDIUM_SCALE,
        albedo=CONST_ALBEDO,
    )
    st = vol.stats()
    for key, expected in MIXED_EXPECTED_STATS.items():
        assert st[key] == expected, (key, st)
    return VolumeBundle(device=device, volumes=[dense, homog, plain, vol])


# ----------------------------------------------------------------------------- packing (no GPU)


def test_albedo_packing_layout() -> None:
    rng = np.random.default_rng(3)
    plain = HeterogeneousVolume(sigma_t_grid=np.full((4, 4, 4, 1), 0.5, np.float32))
    alb_d = smooth_albedo((4, 4, 4))
    dense = HeterogeneousVolume(sigma_t_grid=np.full((4, 4, 4, 1), 0.5, np.float32), albedo_grid=alb_d)
    single = AdaptiveVolume.from_dense(
        rng.uniform(0.1, 1.0, (8, 8, 8, 1)), root_dims=1, max_depth=0, albedo_grid=smooth_albedo((8, 8, 8))
    )
    vols = [plain, dense, HomogeneousVolume(), single]
    packed = pack_media(vols)
    assert _VOLUME_DESC_STRUCT.size == 112 and len(packed.desc_bytes) == 112 * len(vols)
    descs = [_VOLUME_DESC_STRUCT.unpack_from(packed.desc_bytes, 112 * i) for i in range(len(vols))]
    # Last 4 uints: albedo_offset, has_albedo_grid, _pad2, _pad3.
    assert [d[24:28] for d in descs] == [(0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0), (alb_d.size, 1, 0, 0)]
    assert packed.albedo_offsets == [0, 0, alb_d.size, alb_d.size]
    np.testing.assert_array_equal(packed.albedo_data[: alb_d.size], alb_d.reshape(-1))
    np.testing.assert_array_equal(packed.albedo_data[alb_d.size :], single.albedo_bricks.reshape(-1))
    # Without albedo grids: a 1-float dummy.
    assert pack_media([plain]).albedo_data.shape == (1,)
    # A 1-channel albedo broadcasts to RGB.
    one = HeterogeneousVolume(sigma_t_grid=np.ones((2, 2, 2)), albedo_grid=np.full((2, 2, 2), 0.4))
    assert one.albedo_grid.shape == (2, 2, 2, 3)
    with pytest.raises(ValueError):
        HeterogeneousVolume(sigma_t_grid=np.ones((2, 2, 2)), albedo_grid=np.ones((3, 2, 2, 3)))


def test_albedo_reference_adjoint() -> None:
    """NumPy references: <d, eval> == <adjoint(d), params> for sigma (with albedo(p)) and albedo."""
    rng = np.random.default_rng(4)
    grid = make_mixed_grid(3)
    vol = AdaptiveVolume.from_dense(
        grid, **MIXED, albedo_grid=smooth_albedo(grid.shape[:3]), albedo_tol=10.0, scale=MEDIUM_SCALE
    )
    pts = sample_points(rng, vol, 4000)
    d_t = rng.normal(size=(pts.shape[0], 3))
    d_s = rng.normal(size=(pts.shape[0], 3))
    sigma = vol.eval_reference(pts).astype(np.float64)
    alb = vol.eval_albedo_reference(pts).astype(np.float64)
    g_s, g_a = vol.accumulate_reference_full(pts, d_t, d_s)
    # sigma is linear in the (positive) bricks; albedo is linear in the albedo bricks.
    lhs = float(np.sum((d_t + alb * d_s) * sigma))
    assert abs(lhs - float(np.sum(g_s * vol.bricks))) <= 1e-5 * max(abs(lhs), 1.0)
    lhs_a = float(np.sum(sigma * d_s * alb))
    assert abs(lhs_a - float(np.sum(g_a * vol.albedo_bricks))) <= 1e-5 * max(abs(lhs_a), 1.0)
    # Empty nodes return the constant albedo.
    node, _ = vol.locate_reference(pts)
    empty = vol.node_types[node] == 0
    assert empty.any()
    np.testing.assert_array_equal(alb[empty], np.tile(np.float32(0.8), (int(empty.sum()), 3)))


# ----------------------------------------------------------------------------- 2. GPU eval


@pytest.mark.parametrize("channels", [1, 3])
def test_gpu_albedo_eval_matches_reference(device: spy.Device, channels: int) -> None:
    bundle = make_albedo_bundle(device, channels)
    assert bundle.has_albedo_grid
    vol = bundle.volumes[3]
    rng = np.random.default_rng(7)
    pts = sample_points(rng, vol, 20000)
    for i in (0, 2, 3):
        v = bundle.volumes[i]
        gpu = media_tools.eval_albedo_points(bundle, i, pts)
        ref = v.eval_albedo_reference(pts)
        bad = ~np.isclose(gpu, ref, rtol=1e-5, atol=1e-5).all(axis=1)
        assert not bad.any(), f"volume {i}: {int(bad.sum())} mismatches, e.g. p={pts[bad][:3]} gpu={gpu[bad][:3]} ref={ref[bad][:3]}"
        # sigma is unaffected by the albedo grid.
        np.testing.assert_allclose(media_tools.eval_points(bundle, i, pts), v.eval_reference(pts), rtol=1e-5, atol=1e-5)
    # Homogeneous: the constant albedo.
    np.testing.assert_allclose(media_tools.eval_albedo_points(bundle, 1, pts[:64]), np.tile((0.1, 0.2, 0.3), (64, 1)), rtol=1e-6)
    # Empty adaptive nodes return the constant VolumeDesc.albedo.
    node, _ = vol.locate_reference(pts)
    empty = vol.node_types[node] == 0
    assert empty.any()
    np.testing.assert_allclose(
        media_tools.eval_albedo_points(bundle, 3, pts[empty]), np.tile(CONST_ALBEDO, (int(empty.sum()), 1)), rtol=1e-6
    )


# ----------------------------------------------------------------------------- 3. GPU adjoint


@pytest.mark.parametrize("channels", [1, 3])
def test_gpu_albedo_adjoint_matches_reference(device: spy.Device, channels: int) -> None:
    bundle = make_albedo_bundle(device, channels)
    rng = np.random.default_rng(8)
    pts = sample_points(rng, bundle.volumes[3], 20000)
    d_t = rng.normal(size=(pts.shape[0], 3)).astype(np.float32)
    d_s = rng.normal(size=(pts.shape[0], 3)).astype(np.float32)
    for i in (0, 2, 3):
        v = bundle.volumes[i]
        g_s, g_a = media_tools.accumulate_points_full(bundle, i, pts, d_t, d_s)
        r_s, r_a = v.accumulate_reference_full(pts, d_t, d_s)
        assert g_s.shape == r_s.shape
        np.testing.assert_allclose(g_s, r_s, rtol=1e-4, atol=1e-5 * float(np.abs(r_s).max()), err_msg=f"sigma {i}")
        if v.has_albedo_grid:
            assert g_a.shape == r_a.shape
            assert np.abs(r_a).max() > 0.0
            np.testing.assert_allclose(g_a, r_a, rtol=1e-4, atol=1e-5 * float(np.abs(r_a).max()), err_msg=f"albedo {i}")
        else:
            assert g_a is None and r_a is None
        # Only volume i received gradients.
        for j in (0, 2, 3):
            if j != i:
                assert np.all(bundle.read_grad(j) == 0.0)
                if bundle.volumes[j].has_albedo_grid:
                    assert np.all(bundle.read_grad(j, "albedo") == 0.0)
    bundle.zero_grad()
    assert np.all(bundle.albedo_grad_buffer.to_numpy().view(np.float32) == 0.0)


# ----------------------------------------------------------------------------- 4. Rendering gradients


def _albedo_scene(device: spy.Device, adaptive: bool):
    """make_mitsuba_pr1939_scene with an albedo grid: the mixed adaptive tree, or a dense 16^3."""
    if adaptive:
        grid = make_mixed_grid(1)
        alb = smooth_albedo(grid.shape[:3], seed=5)
        amix = dict(MIXED, albedo_tol=10.0)
        return make_mitsuba_pr1939_scene(device, grid, medium_scale=MEDIUM_SCALE, adaptive=amix, albedo_grid=alb)
    rng = np.random.default_rng(9)
    grid = rng.uniform(0.3, 1.2, size=(16, 16, 16, 1)).astype(np.float32)
    return make_mitsuba_pr1939_scene(device, grid, medium_scale=MEDIUM_SCALE, albedo_grid=smooth_albedo((16, 16, 16), 6))


@pytest.mark.parametrize(
    "config",
    [pytest.param({"segment_slots": 5}, id="quad"), pytest.param({"segment_slots": 1}, id="linear")],
)
def test_albedo_finite_differences(device: spy.Device, config: dict) -> None:
    """d mean(img) / d(albedo + h e_c) per channel c: AD sum of the albedo gradient vs central FD."""
    h = 0.04
    n_seeds = 8
    vscene = _albedo_scene(device, adaptive=True)
    bundle = vscene.volumes
    base = bundle.read_params(0, "albedo")
    assert float(base.min()) > h and float(base.max()) < 1.0 - h

    integ = PRBVolpathSMIntegrator(device, max_depth=4, **config)
    fd = np.zeros((n_seeds, 3))
    for c in range(3):
        e = np.zeros(3, dtype=np.float32)
        e[c] = h
        losses = {}
        for sign in (1.0, -1.0):
            bundle.set_params(0, base + sign * e, field="albedo")
            losses[sign] = np.asarray(
                [float(integ.render(vscene.scene, vscene.camera, bundle, spp=1024, seed=s).mean()) for s in range(n_seeds)]
            )
        fd[:, c] = (losses[1.0] - losses[-1.0]) / (2.0 * h)
    bundle.set_params(0, base, field="albedo")

    ad = channel_gradient_sums(integ, vscene, n_seeds, spp=128, field="albedo")
    for c in range(3):
        se = float(np.sqrt(np.var(fd[:, c]) / n_seeds + np.var(ad[:, c]) / n_seeds))
        assert abs(float(ad[:, c].mean()) - float(fd[:, c].mean())) < 4.0 * se, (
            f"channel {c}: ad={ad[:, c].mean():.4e} fd={fd[:, c].mean():.4e} se={se:.1e} config={config}"
        )
        assert abs(float(fd[:, c].mean())) > 4.0 * se, f"channel {c}: FD signal too weak to be a meaningful check"


_PRB_ALBEDO: dict = {}


@pytest.mark.parametrize(
    "config",
    [pytest.param({"segment_slots": 1}, id="linear"), pytest.param({"segment_slots": 5}, id="quad")],
)
def test_albedo_unbiased_vs_prb(device: spy.Device, config: dict) -> None:
    """Albedo and sigma gradient sums agree with PRB on a dense grid with sigma > 0 everywhere."""
    vscene = _albedo_scene(device, adaptive=False)
    assert float(vscene.volumes.volumes[0].sigma_t_grid.min()) > 0.0
    n_seeds, spp = 32, 64

    def both(integ):
        a = channel_gradient_sums(integ, vscene, n_seeds, spp, field="albedo")
        return a

    key = id(device)
    if key not in _PRB_ALBEDO:
        _PRB_ALBEDO[key] = both(PRBVolpathIntegrator(device, max_depth=4))
    v_ref = _PRB_ALBEDO[key]
    v_sm = both(PRBVolpathSMIntegrator(device, max_depth=4, **config))
    assert np.abs(v_ref.mean(axis=0)).min() > 0.0
    assert_gradients_agree(v_ref, v_sm, f"albedo {config}")


# ----------------------------------------------------------------------------- 5. Joint reconstruction

CONV_RES = 32
CONV_INIT, CONV_ALBEDO_INIT = 0.35, 0.5


def _joint_volumes(device: spy.Device, kind: str, target: np.ndarray):
    kw = dict(num_views=4, width=24, height=24)
    init = np.full_like(target, CONV_INIT)
    alb0 = np.full(target.shape[:3] + (3,), CONV_ALBEDO_INIT, dtype=np.float32)
    if kind == "dense":
        return make_multiview_scene(device, init, albedo_grid=alb0, **kw)[2]
    if kind == "uniform":
        adaptive = dict(root_dims=(2, 2, 2), max_depth=1, tol=-1.0, empty_eps=-1.0)
        vols = make_multiview_scene(device, init, albedo_grid=alb0, adaptive=adaptive, **kw)[2]
        assert vols.volumes[0].stats()["leaves_per_depth"] == [0, 64]
        return vols
    raise ValueError(kind)


def _cell_centers(res: int) -> np.ndarray:
    c = (np.arange(res) + 0.5) / res * 2.0 - 1.0
    return np.stack(np.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float32)


@pytest.mark.parametrize("kind", ["dense", "uniform"])
def test_joint_sigma_albedo_reconstruction(device: spy.Device, kind: str) -> None:
    target_grid = make_procedural_cloud_grid(resolution=CONV_RES, channels=1)
    target_albedo = make_procedural_cloud_albedo(CONV_RES)
    scene, cameras, target_vols = make_multiview_scene(
        device, target_grid, albedo_grid=target_albedo, num_views=4, width=24, height=24
    )
    opt_vols = _joint_volumes(device, kind, target_grid)
    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, gradient_samples_per_segment=4)
    targets = [integ.render(scene, cam, target_vols, spp=128, seed=10 + i) for i, cam in enumerate(cameras)]
    # Albedo is bounded to [0, 1]: a smaller step than for sigma (0.05 makes the albedo error
    # oscillate upward while sigma is still far off; 0.02 decreases it steadily).
    opt = GPUVolumeOptimizer(opt_vols, lr=0.12, min_value=0.0, max_value=5.0, albedo_lr=0.02)

    occupied = target_grid[..., 0].reshape(-1) > 0.2 * float(target_grid.max())
    pts = _cell_centers(CONV_RES)[occupied]
    target_alb = target_albedo.reshape(-1, 3)[occupied]

    def albedo_error() -> float:
        opt_vols.download_params()
        return float(np.abs(opt_vols.volumes[0].eval_albedo_reference(pts) - target_alb).mean())

    def eval_mse() -> float:
        errs = [
            float(np.mean((integ.render(scene, cam, opt_vols, spp=64, seed=999 + i) - tgt) ** 2))
            for i, (cam, tgt) in enumerate(zip(cameras, targets))
        ]
        return float(np.mean(errs))

    loss_before, alb_before = eval_mse(), albedo_error()
    for it in range(35):
        opt_vols.zero_grad()
        for v_idx, (cam, tgt) in enumerate(zip(cameras, targets)):
            pred = integ.render(scene, cam, opt_vols, spp=8, seed=it * 100 + v_idx)
            dL = (2.0 / pred.size) * (pred - tgt) / len(cameras)
            integ.render_backward(
                scene, cam, opt_vols, dL, spp=8,
                seed=50_000 + it * 100 + v_idx, alt_seed=90_000 + it * 100 + v_idx, zero_grad=False,
            )
        opt.step()
    loss_after, alb_after = eval_mse(), albedo_error()
    alb = opt_vols.read_params(0, "albedo")
    print(f"{kind}: loss {loss_before:.4e} -> {loss_after:.4e} ({loss_after / loss_before:.3f}); "
          f"albedo MAE {alb_before:.4f} -> {alb_after:.4f}")
    assert alb.min() >= 0.0 and alb.max() <= 1.0, "albedo left [0, 1]"
    assert loss_after < 0.35 * loss_before, f"{kind}: before={loss_before:.4e}, after={loss_after:.4e}"
    assert alb_after < 0.85 * alb_before, f"{kind}: albedo error did not decrease ({alb_before:.4f} -> {alb_after:.4f})"


# ----------------------------------------------------------------------------- HAS_ALBEDO_GRIDS guard


def _forced_albedo_build(integ: PRBVolpathSMIntegrator, has_albedo: bool) -> PRBVolpathSMIntegrator:
    """Compile `integ`'s kernels with HAS_ALBEDO_GRIDS forced to `has_albedo`."""
    orig = integ._prepare_kernels
    integ._prepare_kernels = lambda scene, has_adaptive, _has=False: orig(scene, has_adaptive, has_albedo)
    return integ


def _fixed_seed_grad(integ, vscene, volumes=None, spp: int = 32) -> tuple[np.ndarray, np.ndarray]:
    vols = vscene.volumes if volumes is None else volumes
    h, w = int(vscene.camera.height), int(vscene.camera.width)
    dL = np.full((h, w, 3), 1.0 / float(h * w * 3), dtype=np.float32)
    img = integ.render(vscene.scene, vscene.camera, vols, spp=spp, seed=3)
    integ.render_backward(vscene.scene, vscene.camera, vols, dL, spp=spp, seed=100, alt_seed=200)
    return img, vols.read_grad(0)


def test_has_albedo_grids_build_matches_constant_path(device: spy.Device) -> None:
    """Regression guard for a Slang miscompile (see medium_eval_sigma_t_albedo in volume.slang):
    with HAS_ALBEDO_GRIDS = true, a code-shape variant made adjoint_probes_sm return gradients up
    to 3.5x too small for reservoir / tail-slot records on adaptive trees with empty nodes (NEE
    on, gradient_samples_per_segment > 1). The shader only avoids the bug, so check on that tree:

    1. Without albedo grids, HAS_ALBEDO_GRIDS false and true builds give the same fixed-seed
       image and sigma gradient (float-atomic noise only), for 1, 2 and max_depth + 1 slots.
    2. A constant-0.8 albedo grid matches the constant 0.8 albedo (linear mode).
    """
    grid = make_mixed_grid(1)
    vscene = make_mitsuba_pr1939_scene(device, grid, medium_scale=MEDIUM_SCALE, adaptive=MIXED, albedo=0.8)
    assert not vscene.volumes.has_albedo_grid and vscene.volumes.volumes[0].stats()["n_empty"] > 0
    kw = dict(max_depth=4, gradient_samples_per_segment=4, use_nee=True)
    # segment_slots is a runtime setting: one build per HAS_ALBEDO_GRIDS value.
    builds = {h: _forced_albedo_build(PRBVolpathSMIntegrator(device, **kw), h) for h in (False, True)}
    for slots in (1, 2, 5):
        results = {}
        for has_albedo, integ in builds.items():
            integ.segment_slots = slots
            results[has_albedo] = _fixed_seed_grad(integ, vscene)
        (img_f, g_f), (img_t, g_t) = results[False], results[True]
        scale = float(np.abs(g_f).max())
        assert scale > 0.0
        np.testing.assert_allclose(img_t, img_f, rtol=1e-6, atol=1e-7, err_msg=f"image, segment_slots={slots}")
        diff = float(np.abs(g_t - g_f).max())
        assert diff <= 1e-5 * scale, (
            f"segment_slots={slots}: HAS_ALBEDO_GRIDS true vs false sigma gradients differ by {diff:.3e} "
            f"(max |grad| {scale:.3e}, sums {g_t.sum():.5f} vs {g_f.sum():.5f}): Slang miscompile is back?"
        )

    # Constant albedo grid == constant albedo, linear mode, same HAS_ALBEDO_GRIDS = true build.
    const_vol = AdaptiveVolume.from_dense(
        grid, **MIXED, scale=MEDIUM_SCALE, albedo=0.8, albedo_grid=np.full(grid.shape[:3] + (3,), 0.8, np.float32)
    )
    const_bundle = VolumeBundle(device=device, volumes=[const_vol])
    assert const_bundle.has_albedo_grid
    integ = builds[True]
    integ.segment_slots = 1
    img_ref, g_ref = _fixed_seed_grad(integ, vscene)
    img_c, g_c = _fixed_seed_grad(integ, vscene, const_bundle)
    np.testing.assert_allclose(img_c, img_ref, rtol=1e-5, atol=1e-6, err_msg="image, constant albedo grid")
    scale = float(np.abs(g_ref).max())
    diff = float(np.abs(g_c - g_ref).max())
    assert diff <= 1e-4 * scale, f"constant albedo grid vs constant albedo: sigma gradients differ by {diff:.3e} (max {scale:.3e})"
