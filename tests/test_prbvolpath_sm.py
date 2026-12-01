# SPDX-License-Identifier: Apache-2.0
"""Comprehensive pytest suite for `falcor2_volpath_sm`, ported from Mitsuba 3 PR #1939.

Validates:
1. Primal equivalence between `prbvolpath_sm` and `prbvolpath`
2. Unbiasedness of single-channel extinction gradients vs `prbvolpath` (all 4 SM configs)
3. Unbiasedness of three-channel RGB extinction gradients vs `prbvolpath` (all 4 SM configs)
4. Central finite-difference agreement on grids with thin/nearly-empty voxels (quad & linear)
5. Central finite-difference agreement on three-channel RGB extinction grids
6. Multi-medium coexistence: colored homogeneous slab + unseen heterogeneous cube (analytic Beer-Lambert)
7. Anisotropic Henyey-Greenstein phase function (g != 0) central finite-difference agreement
8. Significant gradient variance reduction of `prbvolpath_sm` over `prbvolpath` at equal spp
9. End-to-end inverse volume rendering convergence
10. Falcor2 `PRBVolpathSMNode` RenderNode interface
"""

from __future__ import annotations

import numpy as np
import pytest
import slangpy as spy

from falcor2_volpath_sm import (
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    PRBVolpathSMNode,
    VolumeAdamOptimizer,
    create_device,
    make_colored_slab_scene,
    make_mitsuba_pr1939_scene,
    make_multiview_scene,
    make_procedural_cloud_grid,
)


SM_CONFIGS = [
    pytest.param({"mode": "sample_matching"}, id="prbvolpath_sm"),
    pytest.param({"mode": "sample_matching", "gradient_samples_per_segment": 1}, id="sm_1probe"),
    pytest.param({"mode": "sample_matching", "segment_slots": 1}, id="prbvolpath_sm_linear"),
    pytest.param({"mode": "sample_matching", "segment_slots": 5}, id="prbvolpath_sm_quad"),
]


@pytest.fixture(scope="module")
def device() -> spy.Device:
    return create_device()


def make_grid() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.uniform(0.4, 1.6, size=(4, 4, 4, 1)).astype(np.float32)


def make_grid_rgb() -> np.ndarray:
    rng = np.random.default_rng(0)
    g = rng.uniform(0.4, 1.6, size=(4, 4, 4, 3)).astype(np.float32)
    g[..., 1] *= 0.6
    g[..., 2] *= 1.4
    return g


def make_grid_thin() -> np.ndarray:
    """Half of the voxels are nearly empty, staying above the finite difference step."""
    rng = np.random.default_rng(0)
    grid = rng.uniform(0.4, 1.6, size=(8, 8, 8, 1)).astype(np.float32)
    thin = rng.uniform(size=grid.shape) < 0.5
    grid[thin] = rng.uniform(0.05, 0.1, size=int(thin.sum())).astype(np.float32)
    return grid


def channel_gradient_sums(
    integrator: PRBVolpathSMIntegrator,
    vscene,
    n_seeds: int,
    spp: int,
) -> np.ndarray:
    """Compute sum of voxel extinction gradients per channel for `n_seeds` seeds.

    Matches `channel_gradient_sums` in Mitsuba PR #1939:
    loss = mean(img)  =>  dL/d(img[y, x, c]) = 1 / (H * W * 3).
    """
    h, w = int(vscene.camera.height), int(vscene.camera.width)
    dL_dimg = np.full((h, w, 3), 1.0 / float(h * w * 3), dtype=np.float32)
    channels = vscene.volumes.volumes[0].channels

    vals = []
    for s in range(n_seeds):
        integrator.render_backward(
            scene=vscene.scene,
            camera=vscene.camera,
            volumes=vscene.volumes,
            image_grad=dL_dimg,
            spp=spp,
            seed=1000 + s,
            alt_seed=20000 + s,
            is_orthographic=vscene.is_orthographic,
            zero_grad=True,
        )
        g = vscene.volumes.read_grad(0).reshape(-1, channels)
        assert np.isfinite(g).all(), "non-finite gradients encountered"
        vals.append(g.sum(axis=0))
    return np.asarray(vals, dtype=np.float64)


def assert_gradients_agree(v_ref: np.ndarray, v_sm: np.ndarray, label: str) -> None:
    """Per channel, the two sample means must agree within 4 standard errors."""
    n_seeds = v_ref.shape[0]
    for c in range(v_ref.shape[1]):
        m_ref = float(v_ref[:, c].mean())
        m_sm = float(v_sm[:, c].mean())
        se = float(((v_ref[:, c].var() + v_sm[:, c].var()) / n_seeds) ** 0.5)
        assert abs(m_sm - m_ref) < 4.0 * se, (
            f"gradient mismatch in channel {c}: sm={m_sm:.4e} ref={m_ref:.4e} "
            f"se={se:.1e} ({label})"
        )


def test01_primal_matches_prbvolpath(device: spy.Device) -> None:
    """Primal rendered image of `prbvolpath_sm` matches `prbvolpath`."""
    grid = make_grid()
    vscene = make_mitsuba_pr1939_scene(device, grid)

    integ_ref = PRBVolpathIntegrator(device, max_depth=4)
    integ_sm = PRBVolpathSMIntegrator(device, max_depth=4)

    img_ref = integ_ref.render(vscene.scene, vscene.camera, vscene.volumes, spp=32, seed=3)
    img_sm = integ_sm.render(vscene.scene, vscene.camera, vscene.volumes, spp=32, seed=3)

    assert np.isfinite(img_sm).all()
    assert np.allclose(img_sm, img_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("config", SM_CONFIGS)
def test02_gradients_single_channel_extinction(device: spy.Device, config: dict) -> None:
    """Single-channel extinction gradient matches `prbvolpath` across all SM configs."""
    grid = make_grid()
    vscene = make_mitsuba_pr1939_scene(device, grid)
    n_seeds, spp = 16, 32

    v_ref = channel_gradient_sums(PRBVolpathIntegrator(device, max_depth=4), vscene, n_seeds, spp)
    v_sm = channel_gradient_sums(
        PRBVolpathSMIntegrator(device, max_depth=4, **config), vscene, n_seeds, spp
    )
    assert_gradients_agree(v_ref, v_sm, str(config))


@pytest.mark.parametrize("config", SM_CONFIGS)
def test03_gradients_three_channel_extinction(device: spy.Device, config: dict) -> None:
    """Three-channel RGB extinction gradient matches `prbvolpath` in every channel."""
    grid = make_grid_rgb()
    vscene = make_mitsuba_pr1939_scene(device, grid)
    n_seeds, spp = 32, 64

    v_ref = channel_gradient_sums(PRBVolpathIntegrator(device, max_depth=4), vscene, n_seeds, spp)
    v_sm = channel_gradient_sums(
        PRBVolpathSMIntegrator(device, max_depth=4, **config), vscene, n_seeds, spp
    )
    assert_gradients_agree(v_ref, v_sm, str(config))


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"segment_slots": 5}, id="prbvolpath_sm_quad"),
        pytest.param({"segment_slots": 1}, id="prbvolpath_sm_linear"),
    ],
)
def test04_gradients_match_finite_differences(device: spy.Device, config: dict) -> None:
    """Gradient along all voxels matches central finite differences on thin-voxel grid."""
    grid = make_grid_thin()
    h = 0.04
    n_seeds = 8

    integ = PRBVolpathSMIntegrator(device, max_depth=4, **config)
    vscene_p = make_mitsuba_pr1939_scene(device, grid + h)
    vscene_m = make_mitsuba_pr1939_scene(device, grid - h)
    vscene_0 = make_mitsuba_pr1939_scene(device, grid)

    fd = []
    for s in range(n_seeds):
        lp = float(integ.render(vscene_p.scene, vscene_p.camera, vscene_p.volumes, spp=2048, seed=s).mean())
        lm = float(integ.render(vscene_m.scene, vscene_m.camera, vscene_m.volumes, spp=2048, seed=s).mean())
        fd.append((lp - lm) / (2.0 * h))

    ad = channel_gradient_sums(integ, vscene_0, n_seeds, spp=128)[:, 0]

    se = float(np.sqrt(np.var(fd) / n_seeds + np.var(ad) / n_seeds))
    assert abs(float(np.mean(ad)) - float(np.mean(fd))) < 4.0 * se, (
        f"ad={np.mean(ad):.4e} fd={np.mean(fd):.4e} se={se:.1e} config={config}"
    )


def test05_gradients_three_channel_finite_differences(device: spy.Device) -> None:
    """Three-channel RGB extinction gradient matches per-channel central finite differences."""
    grid = make_grid_rgb()
    h = 0.04
    n_seeds = 8

    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4)
    vscene_0 = make_mitsuba_pr1939_scene(device, grid)
    ad = channel_gradient_sums(integ, vscene_0, n_seeds, spp=128)

    for c in range(3):
        gp = grid.copy()
        gm = grid.copy()
        gp[..., c] += h
        gm[..., c] -= h
        vp = make_mitsuba_pr1939_scene(device, gp)
        vm = make_mitsuba_pr1939_scene(device, gm)
        fd_c = []
        for s in range(n_seeds):
            lp = float(integ.render(vp.scene, vp.camera, vp.volumes, spp=2048, seed=100 + s).mean())
            lm = float(integ.render(vm.scene, vm.camera, vm.volumes, spp=2048, seed=100 + s).mean())
            fd_c.append((lp - lm) / (2.0 * h))
        se = float(np.sqrt(np.var(fd_c) / n_seeds + np.var(ad[:, c]) / n_seeds))
        assert abs(float(np.mean(ad[:, c])) - float(np.mean(fd_c))) < 4.0 * se, (
            f"channel {c}: ad={np.mean(ad[:, c]):.4e} fd={np.mean(fd_c):.4e} se={se:.1e}"
        )


def test06_primal_colored_homogeneous(device: spy.Device) -> None:
    """Colored homogeneous slab transmittance matches exact Beer-Lambert exp(-scale*sigma_t*L)
    even when a heterogeneous medium is also present in the scene (Mitsuba PR #1939 test08)."""
    vscene = make_colored_slab_scene(device)
    integ_ref = PRBVolpathIntegrator(device, max_depth=4)
    integ_sm = PRBVolpathSMIntegrator(device, max_depth=4)

    img_ref = integ_ref.render(
        vscene.scene, vscene.camera, vscene.volumes, spp=1024, seed=3, is_orthographic=True
    )
    img_sm = integ_sm.render(
        vscene.scene, vscene.camera, vscene.volumes, spp=1024, seed=3, is_orthographic=True
    )

    expected = np.exp(-2.0 * np.array([0.1, 0.5, 1.0], dtype=np.float32))
    assert np.allclose(img_sm.mean(axis=(0, 1)), img_ref.mean(axis=(0, 1)), rtol=1e-4)
    assert np.allclose(img_sm.mean(axis=(0, 1)), expected, rtol=0.05)


def test07_anisotropic_hg_phase_finite_differences(device: spy.Device) -> None:
    """Sample matching extinction gradients match finite differences with Henyey-Greenstein g = 0.6."""
    grid = make_grid()
    h = 0.04
    n_seeds = 8

    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4)
    vscene_p = make_mitsuba_pr1939_scene(device, grid + h, anisotropy=0.6)
    vscene_m = make_mitsuba_pr1939_scene(device, grid - h, anisotropy=0.6)
    vscene_0 = make_mitsuba_pr1939_scene(device, grid, anisotropy=0.6)

    fd = []
    for s in range(n_seeds):
        lp = float(integ.render(vscene_p.scene, vscene_p.camera, vscene_p.volumes, spp=2048, seed=s).mean())
        lm = float(integ.render(vscene_m.scene, vscene_m.camera, vscene_m.volumes, spp=2048, seed=s).mean())
        fd.append((lp - lm) / (2.0 * h))

    ad = channel_gradient_sums(integ, vscene_0, n_seeds, spp=128)[:, 0]
    se = float(np.sqrt(np.var(fd) / n_seeds + np.var(ad) / n_seeds))
    assert abs(float(np.mean(ad)) - float(np.mean(fd))) < 4.0 * se, (
        f"HG g=0.6: ad={np.mean(ad):.4e} fd={np.mean(fd):.4e} se={se:.1e}"
    )


def test08_variance_reduction_over_prbvolpath(device: spy.Device) -> None:
    """Verify `prbvolpath_sm` achieves significantly lower gradient variance than `prbvolpath`."""
    grid = make_grid_thin()
    vscene = make_mitsuba_pr1939_scene(device, grid, include_sphere=False)
    h, w = int(vscene.camera.height), int(vscene.camera.width)
    dL_dimg = np.full((h, w, 3), 1.0 / float(h * w * 3), dtype=np.float32)

    integ_prb = PRBVolpathIntegrator(device, max_depth=5)
    integ_sm = PRBVolpathSMIntegrator.quad(device, max_depth=5, gradient_samples_per_segment=4)

    n_seeds = 24
    spp = 32
    grads_prb = []
    grads_sm = []
    for s in range(n_seeds):
        integ_prb.render_backward(
            vscene.scene, vscene.camera, vscene.volumes, dL_dimg, spp=spp, seed=500 + s
        )
        grads_prb.append(vscene.volumes.read_grad(0).copy())

        integ_sm.render_backward(
            vscene.scene,
            vscene.camera,
            vscene.volumes,
            dL_dimg,
            spp=spp,
            seed=500 + s,
            alt_seed=9000 + s,
        )
        grads_sm.append(vscene.volumes.read_grad(0).copy())

    var_prb = float(np.var(np.stack(grads_prb, axis=0), axis=0).mean())
    var_sm = float(np.var(np.stack(grads_sm, axis=0), axis=0).mean())
    assert var_sm < 0.6 * var_prb, f"Expected substantial variance reduction, got sm={var_sm:.3e} vs prb={var_prb:.3e}"


def test09_inverse_rendering_convergence(device: spy.Device) -> None:
    """Multi-view inverse optimization recovers a 3D heterogeneous cloud volume."""
    target_grid = make_procedural_cloud_grid(resolution=8, channels=1)
    init_grid = np.full_like(target_grid, 0.35)

    scene, cameras, target_vols = make_multiview_scene(
        device, target_grid, num_views=4, width=24, height=24
    )
    _, _, opt_vols = make_multiview_scene(device, init_grid, num_views=4, width=24, height=24)

    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, gradient_samples_per_segment=4)
    targets = [integ.render(scene, cam, target_vols, spp=128, seed=10 + i) for i, cam in enumerate(cameras)]

    params = init_grid.copy()
    opt = VolumeAdamOptimizer(params.shape, lr=0.12, min_value=0.0, max_value=5.0)

    def eval_mse() -> float:
        opt_vols.update_grid(0, params)
        errs = [
            float(np.mean((integ.render(scene, cam, opt_vols, spp=64, seed=999 + i) - tgt) ** 2))
            for i, (cam, tgt) in enumerate(zip(cameras, targets))
        ]
        return float(np.mean(errs))

    loss_before = eval_mse()

    for it in range(35):
        opt_vols.update_grid(0, params)
        grad_accum = np.zeros_like(params)
        for v_idx, (cam, tgt) in enumerate(zip(cameras, targets)):
            pred = integ.render(scene, cam, opt_vols, spp=8, seed=it * 100 + v_idx)
            dL = (2.0 / pred.size) * (pred - tgt) / len(cameras)
            integ.render_backward(
                scene,
                cam,
                opt_vols,
                dL,
                spp=8,
                seed=50_000 + it * 100 + v_idx,
                alt_seed=90_000 + it * 100 + v_idx,
            )
            grad_accum += opt_vols.read_grad(0)
        params = opt.step(params, grad_accum)

    loss_after = eval_mse()
    assert loss_after < 0.35 * loss_before, (
        f"Inverse optimization failed to converge: before={loss_before:.4e}, after={loss_after:.4e}"
    )


def test10_render_node_api(device: spy.Device) -> None:
    """Falcor2 `PRBVolpathSMNode` RenderNode renders valid RGBA tensors."""
    grid = make_grid()
    vscene = make_mitsuba_pr1939_scene(device, grid, width=24, height=24)

    node = PRBVolpathSMNode.create(device, max_depth=4, gradient_samples_per_segment=4)
    out = node(vscene.scene, vscene.camera, vscene.volumes, sample_count=16, seed=7)
    arr = out.to_numpy()
    assert arr.shape == (24, 24, 4)
    assert np.isfinite(arr).all()
    assert float(arr[..., :3].mean()) > 0.1
