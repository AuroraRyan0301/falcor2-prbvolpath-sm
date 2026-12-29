# SPDX-License-Identifier: Apache-2.0
"""Finite-difference and variance-reduction verification of fused DiffVar-SM."""

from __future__ import annotations

import numpy as np

from falcor2_volpath_sm import (
    GPUVolumeOptimizer,
    HeterogeneousVolume,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    make_multiview_scene,
    make_procedural_cloud_albedo,
    make_procedural_cloud_grid,
)
from falcor2_volpath_sm.fast_trainer import FastTrainerConfig, FastVolpathTrainer


def test_diffvar_sm_finite_difference_sigma_and_albedo(device) -> None:
    """Verify fused DiffVar-SM gradient of J = MSE + lambda_var * Var(L) against
    exact central finite differences of both MSE and single-sample Var(L) at fixed majorant."""
    rng = np.random.default_rng(321)
    res = 4
    sig = rng.uniform(0.6, 1.6, size=(res, res, res, 1)).astype(np.float32)
    alb = rng.uniform(0.4, 0.85, size=(res, res, res, 3)).astype(np.float32)
    sig_tgt = make_procedural_cloud_grid(resolution=res, channels=1)
    alb_tgt = make_procedural_cloud_albedo(resolution=res)

    scene, cams, tgt_vols = make_multiview_scene(device, sig_tgt, num_views=2, width=12, height=12, albedo_grid=alb_tgt)
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, rr_depth=4)
    targets = [ref_integ.render(scene, c, tgt_vols, spp=128, seed=10 + i) for i, c in enumerate(cams)]

    eps = 0.04
    scale = 2.5
    # Hold majorant constant across FD perturbations (null-scattering variance depends on kappa!).
    fixed_maj = float((sig.max() + eps) * scale * 1.2)
    vol = HeterogeneousVolume(
        sig.copy(), (-0.5,) * 3, (0.5,) * 3,
        albedo_grid=alb.copy(), scale=scale,
        min_majorant=fixed_maj, majorant_cell_factor=0,
    )
    vols = VolumeBundle(device, [vol])
    lam = 0.25

    def avg_grad(lambda_var: float, trials: int = 96):
        cfg = FastTrainerConfig(
            batch_pixels=288,
            spp_half=4,
            max_depth=4,
            rr_depth=4,
            gradient_samples_per_segment=4,
            segment_slots=5,
            quad_probes=2,
            loss_type="l2",
            lambda_var=lambda_var,
            cull_background=True,
        )
        trainer = FastVolpathTrainer(device, scene, cams, targets, vols, config=cfg)
        vols.zero_grad()
        cmd = device.create_command_encoder()
        for t in range(trials):
            trainer.record_backward_step(cmd, seed=2000 + t * 23, alt_seed=9000 + t * 37, step_idx=t)
        device.submit_command_buffer(cmd.finish())
        device.wait()
        return vols.read_grad(0, "sigma_t") / trials, vols.read_grad(0, "albedo") / trials

    gs_mse, ga_mse = avg_grad(0.0, trials=96)
    gs_tot, ga_tot = avg_grad(lam, trials=128)
    gs_var = (gs_tot - gs_mse) / lam
    ga_var = (ga_tot - ga_mse) / lam

    def eval_mse_and_var(s_grid, a_grid, n_samples: int = 256) -> tuple[float, float]:
        vols.set_params(0, s_grid, "sigma_t")
        vols.set_params(0, a_grid, "albedo")
        mse_sum = 0.0
        var_sum = 0.0
        for vi, (cam, tgt) in enumerate(zip(cams, targets)):
            s1 = np.zeros_like(tgt, dtype=np.float64)
            s2 = np.zeros_like(tgt, dtype=np.float64)
            for k in range(n_samples):
                im = ref_integ.render(scene, cam, vols, spp=1, seed=50_000 + vi * 1000 + k).astype(np.float64)
                s1 += im
                s2 += im * im
            mean_im = s1 / n_samples
            var_im = (n_samples / (n_samples - 1.0)) * np.maximum(s2 / n_samples - mean_im * mean_im, 0.0)
            mse_sum += float(np.mean((mean_im - tgt) ** 2))
            var_sum += float(np.mean(var_im))
        return mse_sum / len(cams), var_sum / len(cams)

    # Test uniform global shift for sigma (strong variance signal) and gradient direction for albedo
    d_sig = np.ones_like(sig, dtype=np.float32)
    d_alb = (ga_var / max(float(np.linalg.norm(ga_var)), 1e-12)).astype(np.float32)

    m_p, v_p = eval_mse_and_var(sig + eps * d_sig, alb, n_samples=256)
    m_m, v_m = eval_mse_and_var(sig - eps * d_sig, alb, n_samples=256)
    fd_var_s = (v_p - v_m) / (2.0 * eps)
    fd_tot_s = ((m_p + lam * v_p) - (m_m + lam * v_m)) / (2.0 * eps)
    an_var_s = float(np.sum(gs_var * d_sig))
    an_tot_s = float(np.sum(gs_tot * d_sig))

    ma_p, va_p = eval_mse_and_var(sig, alb + eps * d_alb, n_samples=256)
    ma_m, va_m = eval_mse_and_var(sig, alb - eps * d_alb, n_samples=256)
    fd_var_a = (va_p - va_m) / (2.0 * eps)
    an_var_a = float(np.sum(ga_var * d_alb))

    print(
        f"DiffVar-SM FD check (fixed majorant={fixed_maj:.2f}):\n"
        f"  sigma var-only: FD={fd_var_s:.6f} vs SM={an_var_s:.6f}\n"
        f"  sigma total:    FD={fd_tot_s:.6f} vs SM={an_tot_s:.6f}\n"
        f"  albedo var:     FD={fd_var_a:.6f} vs SM={an_var_a:.6f}"
    )
    assert abs(an_var_s - fd_var_s) <= 0.15 * max(abs(fd_var_s), 5e-4)
    assert abs(an_tot_s - fd_tot_s) <= 0.12 * max(abs(fd_tot_s), 5e-4)
    assert abs(an_var_a - fd_var_a) <= 0.15 * max(abs(fd_var_a), 5e-4)


def test_diffvar_sm_variance_reduction_and_convergence(device) -> None:
    """Verify quad_probes=4 reduces DiffVar-SM gradient variance vs quad_probes=1,
    and DiffVar-SM training converges cleanly."""
    res = 16
    gt_sig = make_procedural_cloud_grid(resolution=res, channels=1)
    gt_alb = make_procedural_cloud_albedo(resolution=res)
    scene, cams, tgt_vols = make_multiview_scene(device, gt_sig, num_views=6, width=32, height=32, albedo_grid=gt_alb)
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=6)
    targets = [ref_integ.render(scene, c, tgt_vols, spp=64, seed=i) for i, c in enumerate(cams)]

    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(
            np.full((res, res, res, 1), 0.4, dtype=np.float32),
            (-0.5,) * 3, (0.5,) * 3,
            albedo_grid=np.full((res, res, res, 3), 0.6, dtype=np.float32),
            scale=2.5,
        )],
    )

    def sample_grad_var(q_probes: int, reps: int = 16) -> float:
        cfg = FastTrainerConfig(
            batch_pixels=512, spp_half=2, max_depth=6, rr_depth=5,
            gradient_samples_per_segment=4, segment_slots=5, quad_probes=q_probes,
            lambda_var=0.15,
        )
        tr = FastVolpathTrainer(device, scene, cams, targets, vols, config=cfg)
        gs = []
        for r in range(reps):
            vols.zero_grad()
            cmd = device.create_command_encoder()
            tr.record_backward_step(cmd, seed=700 + r * 19, alt_seed=3000 + r * 29, step_idx=r)
            device.submit_command_buffer(cmd.finish())
            device.wait()
            gs.append(vols.read_grad(0, "sigma_t").reshape(-1))
        return float(np.var(np.stack(gs, axis=0), axis=0).mean())

    v1 = sample_grad_var(1)
    v4 = sample_grad_var(4)
    print(f"DiffVar-SM grad var: q=1 -> {v1:.3e}, q=4 -> {v4:.3e} ({v1/max(v4,1e-30):.2f}x reduction)")
    assert v4 < v1

    cfg = FastTrainerConfig(
        batch_pixels=1024, spp_half=2, max_depth=6, rr_depth=5,
        gradient_samples_per_segment=4, segment_slots=1, quad_probes=1,
        lambda_var=0.05,
    )
    tr = FastVolpathTrainer(device, scene, cams, targets, vols, config=cfg)
    opt = GPUVolumeOptimizer(vols, lr=0.08, min_value=0.0, max_value=5.0, albedo_lr=0.03)
    p0 = ref_integ.render(scene, cams[0], vols, spp=32, seed=99)
    mse0 = float(np.mean((p0 - targets[0]) ** 2))
    tr.step_many(opt, 60, wait=True)
    p1 = ref_integ.render(scene, cams[0], vols, spp=32, seed=99)
    mse1 = float(np.mean((p1 - targets[0]) ** 2))
    print(f"DiffVar-SM 60 steps MSE: {mse0:.6f} -> {mse1:.6f}")
    assert mse1 < 0.25 * mse0
