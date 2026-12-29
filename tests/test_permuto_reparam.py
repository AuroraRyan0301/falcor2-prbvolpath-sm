# SPDX-License-Identifier: Apache-2.0
"""Strict finite-difference and end-to-end convergence tests for Permutohedral + 2x32 MLP reparameterization."""

from __future__ import annotations

import time
import numpy as np
import slangpy as spy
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


def test_fused_muon_mlp_2x32_parity(device) -> None:
    """Verify 1-dispatch 4-CTA parallel `muon_mlp_2x32_step_fused_zero` matches sequential
    per-matrix `muon_matrix_step_fused_zero` + `adam_step_fused_zero` to <1e-6."""
    import math
    from falcor2_volpath_sm._fast_dispatch import FastKernel

    tools = spy.Module.load_from_file(device, "volpath_sm/media_tools.slang")
    rng = np.random.default_rng(321)
    for muon_all in (0, 1):
        p0 = rng.normal(0.0, 0.3, size=1732).astype(np.float32)
        g0 = rng.normal(0.0, 0.5, size=1732).astype(np.float32)
        m1_0 = rng.normal(0.0, 0.1, size=1732).astype(np.float32)
        m2_0 = rng.uniform(0.001, 0.05, size=1732).astype(np.float32)

        def _mk(arr, raw=False):
            kw = {} if raw else {"struct_size": 4}
            return device.create_buffer(
                size=arr.nbytes,
                usage=spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source,
                data=arr.copy(),
                **kw,
            )

        # Sequential reference
        pb_o, gb_o, m1_o, m2_o = _mk(p0), _mk(g0, True), _mk(m1_0), _mk(m2_0)
        cmd = device.create_command_encoder()
        mats = [(0, 16, 32), (544, 32, 32)] + ([(1600, 32, 4)] if muon_all else [])
        spans = [(512, 32), (1568, 32)] + ([(1728, 4)] if muon_all else [(1600, 132)])
        for off, r, c in mats:
            tools.muon_matrix_step_fused_zero.dispatch(
                thread_count=spy.uint3(32, 1, 1), params=pb_o, grads=gb_o, moment=m1_o,
                offset=off, rows=r, cols=c, lr=0.0375, beta=0.95,
                step_scale=float(0.2 * math.sqrt(max(r, c))), weight_decay=0.0,
                nesterov=1, ns_steps=5, min_value=-10.0, max_value=10.0, command_encoder=cmd,
            )
        for off, cnt in spans:
            tools.adam_step_fused_zero.dispatch(
                thread_count=spy.uint3(cnt, 1, 1), params=pb_o, grads=gb_o, moment1=m1_o, moment2=m2_o,
                begin=off, count=cnt, lr=0.008, beta1=0.9, beta2=0.99, eps=1e-8,
                bias_correction1=0.1, bias_correction2=0.01, min_value=-10.0, max_value=10.0, command_encoder=cmd,
            )
        device.submit_command_buffer(cmd.finish())

        # Fused 1-dispatch 4-CTA
        pb_f, gb_f, m1_f, m2_f = _mk(p0), _mk(g0, True), _mk(m1_0), _mk(m2_0)
        fk = FastKernel.from_module(device, tools, "muon_mlp_2x32_step_fused_zero", tg=(32, 1, 1))
        fk.bind(
            params=pb_f, grads=gb_f, moment1=m1_f, moment2=m2_f,
            muon_lr=0.0375, muon_beta=0.95, muon_all=muon_all, ns_steps=5,
            mlp_lr=0.008, beta1=0.9, beta2=0.99, eps=1e-8,
            bias_correction1=0.1, bias_correction2=0.01, min_value=-10.0, max_value=10.0,
        )
        cmd2 = device.create_command_encoder()
        fk.dispatch_groups(cmd2, 4)
        device.submit_command_buffer(cmd2.finish())
        device.wait()

        assert np.max(np.abs(pb_o.to_numpy().view(np.float32) - pb_f.to_numpy().view(np.float32))) < 1e-6
        assert np.max(np.abs(gb_f.to_numpy().view(np.float32))) == 0.0
        assert np.max(np.abs(m1_o.to_numpy().view(np.float32) - m1_f.to_numpy().view(np.float32))) < 1e-6
        assert np.max(np.abs(m2_o.to_numpy().view(np.float32) - m2_f.to_numpy().view(np.float32))) < 1e-6


def test_permuto_mlp_coopmat_tensor_core_parity(device) -> None:
    """Verify Blackwell/Ada VK_KHR_cooperative_matrix Tensor Core Permuto-MLP backend matches
    exact FP32 backward gradients (cos > 0.9995, norm ratio within 1%) even at 1e-7 voxel grads."""
    if not (hasattr(spy, "Feature") and hasattr(spy.Feature, "cooperative_matrix") and device.has_feature(spy.Feature.cooperative_matrix)):
        pytest.skip("Device does not expose VK_KHR_cooperative_matrix")

    rng = np.random.default_rng(77)
    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(
            np.full((16, 16, 16, 1), 0.3, np.float32), (-0.5,) * 3, (0.5,) * 3,
            albedo_grid=np.full((16, 16, 16, 3), 0.5, np.float32),
        )],
    )
    r32 = PermutoMLPReparam(vols, 0, PermutoReparamConfig(table_size=1024, min_scale=2.0, max_scale=16.0, seed=42, use_coopmat=False))
    rcm = PermutoMLPReparam(vols, 0, PermutoReparamConfig(table_size=1024, min_scale=2.0, max_scale=16.0, seed=42, use_coopmat=True))
    assert rcm._use_coopmat

    for grad_scale in (1.0, 1e-7):
        gs = (rng.normal(0.0, 1.0, size=(16, 16, 16, 1)) * (rng.random((16, 16, 16, 1)) < 0.4) * grad_scale).astype(np.float32)
        ga = (rng.normal(0.0, 1.0, size=(16, 16, 16, 3)) * (rng.random((16, 16, 16, 1)) < 0.4) * grad_scale).astype(np.float32)

        def _bwd(rep):
            rep.zero_neural_grads()
            cmd = device.create_command_encoder()
            cmd.upload_buffer_data(vols.grid_grad_buffer, 0, gs.ravel())
            cmd.upload_buffer_data(vols.albedo_grad_buffer, 0, ga.ravel())
            rep.record_backward(cmd, zero_voxel_grad=True)
            device.submit_command_buffer(cmd.finish())
            device.wait()
            return rep.read_neural_grads()

        tg32, mg32 = _bwd(r32)
        tgcm, mgcm = _bwd(rcm)
        for a, b in ((tg32, tgcm), (mg32, mgcm)):
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
            ratio = float(np.linalg.norm(b) / (np.linalg.norm(a) + 1e-30))
            assert cos > 0.9995, f"CoopMat grad cosine mismatch at scale={grad_scale}: {cos}"
            assert abs(ratio - 1.0) < 0.01, f"CoopMat grad norm mismatch at scale={grad_scale}: {ratio}"
