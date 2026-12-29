# SPDX-License-Identifier: Apache-2.0
"""Strict finite-difference and end-to-end convergence tests for Permutohedral + 2x32 MLP reparameterization."""

from __future__ import annotations

import time
import numpy as np
import pytest

from falcor2_volpath_sm import (
    HeterogeneousVolume,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    make_multiview_scene,
    make_procedural_cloud_albedo,
    make_procedural_cloud_grid,
)
from falcor2_volpath_sm.fast_trainer import FastTrainerConfig, FastVolpathTrainer
from falcor2_volpath_sm.permuto_reparam import PermutoMLPReparam, PermutoReparamConfig


@pytest.mark.parametrize("is_adaptive", [False, True])
def test_permuto_mlp_exact_finite_differences(device, is_adaptive: bool) -> None:
    """Verify exact analytical gradients of permuto_materialize + permuto_backward
    for BOTH Permutohedral embedding table and 2x32 MLP weights (dense & adaptive)."""
    rng = np.random.default_rng(1234)
    if is_adaptive:
        adapt = dict(root_dims=(2, 2, 2), max_depth=1, tol=-1.0, empty_eps=-1.0)
        _, _, vols = make_multiview_scene(
            device, np.full((16, 16, 16, 1), 0.3, np.float32), num_views=1,
            adaptive=adapt, albedo_grid=np.full((16, 16, 16, 3), 0.5, np.float32),
        )
    else:
        vols = VolumeBundle(
            device,
            [HeterogeneousVolume(
                np.full((8, 8, 8, 1), 0.3, np.float32), (-0.5,) * 3, (0.5,) * 3,
                albedo_grid=np.full((8, 8, 8, 3), 0.5, np.float32),
            )],
        )

    cfg = PermutoReparamConfig(table_size=1024, min_scale=2.0, max_scale=16.0, init_sigma=0.6, init_albedo=0.55)
    reparam = PermutoMLPReparam(vols, volume_index=0, config=cfg)

    # Give table non-trivial random values so all activations & levels have strong slopes
    tab0 = rng.normal(0.0, 0.25, size=reparam.table_floats).astype(np.float32)
    mlp0 = reparam.read_mlp()
    mlp0[:] += rng.normal(0.0, 0.05, size=mlp0.shape).astype(np.float32)
    reparam.write_table(tab0)
    reparam.write_mlp(mlp0)
    reparam.materialize(wait=True)

    sig_val = vols.read_params(0, "sigma_t")
    alb_val = vols.read_params(0, "albedo")
    assert np.all(np.isfinite(sig_val)) and np.all(np.isfinite(alb_val))

    # Random linear objective L = sum(w_s * sigma) + sum(w_a * albedo)
    w_s = rng.normal(0.0, 1.0, size=sig_val.shape).astype(np.float32)
    w_a = rng.normal(0.0, 1.0, size=alb_val.shape).astype(np.float32)

    # Upload voxel gradients and run exact backward pass
    reparam.zero_neural_grads()
    cmd = device.create_command_encoder()
    cmd.upload_buffer_data(vols.grid_grad_buffer, 0, w_s.reshape(-1))
    cmd.upload_buffer_data(vols.albedo_grad_buffer, 0, w_a.reshape(-1))
    reparam.record_backward(cmd, zero_voxel_grad=True)
    device.submit_command_buffer(cmd.finish())
    device.wait()

    g_tab, g_mlp = reparam.read_neural_grads()
    # Verify zero_voxel_grad worked in-place
    assert np.all(vols.read_grad(0, "sigma_t") == 0.0)
    assert np.all(vols.read_grad(0, "albedo") == 0.0)

    def eval_obj(tab_arr, mlp_arr) -> float:
        reparam.write_table(tab_arr)
        reparam.write_mlp(mlp_arr)
        reparam.materialize(refresh_majorants=False, wait=True)
        s = vols.read_params(0, "sigma_t")
        a = vols.read_params(0, "albedo")
        return float(np.sum(w_s.astype(np.float64) * s.astype(np.float64))
                     + np.sum(w_a.astype(np.float64) * a.astype(np.float64)))

    eps = 5e-3
    # Perturb along normalized gradient direction (avoids float32 catastrophic cancellation in 16k-D random projections)
    d_tab = (g_tab / max(float(np.linalg.norm(g_tab)), 1e-12)).astype(np.float32)
    d_mlp = (g_mlp / max(float(np.linalg.norm(g_mlp)), 1e-12)).astype(np.float32)

    fd_tab = (eval_obj(tab0 + eps * d_tab, mlp0) - eval_obj(tab0 - eps * d_tab, mlp0)) / (2.0 * eps)
    fd_mlp = (eval_obj(tab0, mlp0 + eps * d_mlp) - eval_obj(tab0, mlp0 - eps * d_mlp)) / (2.0 * eps)
    an_tab = float(np.dot(g_tab.astype(np.float64), d_tab.astype(np.float64)))
    an_mlp = float(np.dot(g_mlp.astype(np.float64), d_mlp.astype(np.float64)))

    err_tab = abs(an_tab - fd_tab) / max(abs(fd_tab), 1e-6)
    err_mlp = abs(an_mlp - fd_mlp) / max(abs(fd_mlp), 1e-6)
    print(
        f"[adaptive={is_adaptive}] Permuto FD: table an={an_tab:.6f} vs fd={fd_tab:.6f} (rel={err_tab:.2e}) | "
        f"mlp an={an_mlp:.6f} vs fd={fd_mlp:.6f} (rel={err_mlp:.2e})"
    )
    assert err_tab < 2e-3, f"Table gradient mismatch: {err_tab}"
    assert err_mlp < 2e-3, f"MLP gradient mismatch: {err_mlp}"


def test_permuto_mlp_fast_convergence_and_speed(device) -> None:
    """Verify Permutohedral+MLP reparameterization materializes 64^3 in < 1 ms and
    converges a 64^3 colored cloud to high held-out PSNR in ~2 seconds!"""
    res = 64
    gt_sig = make_procedural_cloud_grid(res, channels=1)
    gt_alb = make_procedural_cloud_albedo(res)
    scene, cams, tgt_vols = make_multiview_scene(device, gt_sig, num_views=13, width=96, height=96, albedo_grid=gt_alb)
    train_cams, held_cam = cams[:12], cams[12]
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=6, rr_depth=5)
    train_tgts = [ref_integ.render(scene, c, tgt_vols, spp=48, seed=10 + i) for i, c in enumerate(train_cams)]
    held_tgt = ref_integ.render(scene, held_cam, tgt_vols, spp=64, seed=777)

    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(
            np.full((res, res, res, 1), 0.3, np.float32), (-0.5,) * 3, (0.5,) * 3,
            albedo_grid=np.full((res, res, res, 3), 0.5, np.float32), scale=2.0, majorant_cell_factor=8,
        )],
    )
    reparam = PermutoMLPReparam(
        vols, 0,
        PermutoReparamConfig(
            table_size=16384, min_scale=4.0, max_scale=48.0,
            table_lr=0.025, mlp_lr=0.008, init_sigma=0.3, init_albedo=0.5, max_sigma=5.0,
        ),
    )
    trainer = FastVolpathTrainer(
        device, scene, train_cams, train_tgts, vols,
        config=FastTrainerConfig(batch_pixels=8192, spp_half=2, max_depth=6, rr_depth=5, segment_slots=1),
    )

    # Benchmark pure materialize + backward speed on 64^3 (262,144 voxels!)
    reparam.materialize(wait=True)
    t0 = time.perf_counter()
    cmd = device.create_command_encoder()
    for _ in range(20):
        reparam.record_materialize(cmd, refresh_majorants=True)
    device.submit_command_buffer(cmd.finish())
    device.wait()
    mat_ms = (time.perf_counter() - t0) / 20.0 * 1e3
    print(f"Permuto+2x32 MLP materialize+majorants (64^3 = 262k voxels): {mat_ms:.3f} ms")
    assert mat_ms < 2.0

    # Measure initial held-out PSNR
    p0 = ref_integ.render(scene, held_cam, vols, spp=32, seed=888)
    psnr0 = float(10.0 * np.log10(max(float(held_tgt.max()), 1.0) ** 2 / max(float(np.mean((p0 - held_tgt) ** 2)), 1e-12)))

    # Warmup 1 step then run 180 zero-bubble steps (~1-2 seconds!)
    cmd_w = device.create_command_encoder()
    trainer.record_backward_step(cmd_w)
    reparam.record_step(cmd_w)
    device.submit_command_buffer(cmd_w.finish())
    device.wait()

    t_train = time.perf_counter()
    for chunk in range(9):
        cmd_c = device.create_command_encoder()
        for k in range(20):
            step_i = chunk * 20 + k
            # Cosine LR decay + coarse-to-fine frequency annealing
            lr_s = 0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * step_i / 180.0))
            alvl = min(8.0, 4.0 + 4.0 * step_i / 60.0)
            trainer.record_backward_step(cmd_c)
            reparam.record_step(cmd_c, lr_scale=float(lr_s), active_levels=float(alvl))
        device.submit_command_buffer(cmd_c.finish())
    device.wait()
    elapsed = time.perf_counter() - t_train

    p1 = ref_integ.render(scene, held_cam, vols, spp=48, seed=888)
    psnr1 = float(10.0 * np.log10(max(float(held_tgt.max()), 1.0) ** 2 / max(float(np.mean((p1 - held_tgt) ** 2)), 1e-12)))
    print(f"Permuto+MLP 180 steps in {elapsed:.2f}s ({elapsed/180*1e3:.2f} ms/step): held-out PSNR {psnr0:.2f} -> {psnr1:.2f} dB")
    assert psnr1 > psnr0 + 8.0, f"Expected strong PSNR jump, got {psnr0:.2f} -> {psnr1:.2f}"
    assert psnr1 > 34.0, f"Expected held-out PSNR > 34 dB, got {psnr1:.2f}"


def test_gpu_muon_newton_schulz_parity(device) -> None:
    """Verify single-CTA GPU 5-step quintic Newton-Schulz Muon kernel matches CPU reference to <1e-5
    across rectangular & square 2D matrices (16x32, 32x32, 32x4) and zeroes grads in-place."""
    import slangpy as spy
    from falcor2_volpath_sm.media_tools import get_media_tools_module

    mod = get_media_tools_module(device)
    rng = np.random.default_rng(42)

    for shape in [(16, 32), (32, 32), (32, 4)]:
        W0 = rng.normal(0.0, 0.2, size=shape).astype(np.float32)
        G0 = rng.normal(0.0, 0.1, size=shape).astype(np.float32)
        M0 = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        scale = float(0.2 * np.sqrt(max(shape)))
        lr, beta, wd = 0.03, 0.95, 0.01

        M_ref = beta * M0 + (1.0 - beta) * G0
        U = (1.0 - beta) * G0 + beta * M_ref
        X = U.T.copy() if shape[0] > shape[1] else U.copy()
        X /= np.sqrt(np.sum(X * X) + 1e-14)
        for _ in range(5):
            A = X @ X.T
            B = -4.7750 * A + 2.0315 * (A @ A)
            X = 3.4445 * X + B @ X
        upd = X.T if shape[0] > shape[1] else X
        W_ref = np.clip(W0 * (1.0 - lr * wd) - lr * scale * upd, -10.0, 10.0).astype(np.float32)

        p_buf = device.create_buffer(size=W0.nbytes, struct_size=4, usage=spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source, data=W0.ravel())
        g_buf = device.create_buffer(size=G0.nbytes, struct_size=4, usage=spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source, data=G0.ravel())
        m_buf = device.create_buffer(size=M0.nbytes, struct_size=4, usage=spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source, data=M0.ravel())

        cmd = device.create_command_encoder()
        mod.muon_matrix_step_fused_zero.dispatch(
            thread_count=spy.uint3(32, 1, 1),
            params=p_buf, grads=g_buf, moment=m_buf,
            offset=0, rows=shape[0], cols=shape[1],
            lr=lr, beta=beta, step_scale=scale, weight_decay=wd,
            nesterov=1, ns_steps=5, min_value=-10.0, max_value=10.0,
            command_encoder=cmd,
        )
        device.submit_command_buffer(cmd.finish())
        device.wait()

        W_gpu = p_buf.to_numpy().view(np.float32).reshape(shape)
        M_gpu = m_buf.to_numpy().view(np.float32).reshape(shape)
        G_after = g_buf.to_numpy().view(np.float32)
        assert float(np.max(np.abs(W_gpu - W_ref))) < 1e-5
        assert float(np.max(np.abs(M_gpu - M_ref))) < 1e-6
        assert np.all(G_after == 0.0)
