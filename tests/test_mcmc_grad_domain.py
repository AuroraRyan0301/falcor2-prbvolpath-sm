# SPDX-License-Identifier: Apache-2.0
"""Verification of GPU MCMC pixel sampling, correlated gradient-domain loss, and 3D Laplacian preconditioning."""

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


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    return float(np.dot(fa, fb) / max(np.linalg.norm(fa) * np.linalg.norm(fb), 1e-12))


def test_mcmc_unbiased_and_edge_concentration(device) -> None:
    """GPU persistent MCMC chains must concentrate rays on high-error / edge regions while
    preserving unbiased full-image gradients via Horvitz-Thompson inverse-propensity weights."""
    res = 4
    gt_sig = make_procedural_cloud_grid(res, channels=1)
    gt_alb = make_procedural_cloud_albedo(res)
    scene, cams, tgt_vols = make_multiview_scene(device, gt_sig, num_views=2, width=16, height=16, albedo_grid=gt_alb)
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, rr_depth=4)
    targets = [ref_integ.render(scene, c, tgt_vols, spp=128, seed=10 + i) for i, c in enumerate(cams)]

    rng = np.random.default_rng(77)
    sig = rng.uniform(0.4, 1.4, size=(res, res, res, 1)).astype(np.float32)
    alb = rng.uniform(0.35, 0.85, size=(res, res, res, 3)).astype(np.float32)
    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(sig, (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb, scale=2.0)],
    )

    # Reference baseline gradient
    vols.zero_grad()
    for i, (cam, tgt) in enumerate(zip(cams, targets)):
        pred = ref_integ.render(scene, cam, vols, spp=256, seed=100 + i)
        dL = (2.0 / pred.size) * (pred - tgt) / len(cams)
        ref_integ.render_backward(scene, cam, vols, dL, spp=256, seed=500 + i, alt_seed=900 + i, zero_grad=False)
    ref_gs = vols.read_grad(0, "sigma_t")
    ref_ga = vols.read_grad(0, "albedo")

    cfg = FastTrainerConfig(
        batch_pixels=512,
        spp_half=4,
        max_depth=4,
        rr_depth=4,
        gradient_samples_per_segment=4,
        segment_slots=5,
        use_mcmc=True,
        mcmc_p_large=0.30,
        mcmc_err_weight=1.0,
        mcmc_edge_weight=0.5,
        mcmc_floor=1e-4,
    )
    trainer = FastVolpathTrainer(device, scene, cams, targets, vols, config=cfg)

    # Burn-in 25 steps so EMA error and MCMC chains reach stationary distribution
    cmd_b = device.create_command_encoder()
    for b in range(25):
        trainer.record_backward_step(cmd_b, seed=10 + b, alt_seed=50 + b, step_idx=b)
    device.submit_command_buffer(cmd_b.finish())
    device.wait()

    # Check concentration: mean energy of MCMC-sampled pixels vs uniform mean energy
    ema_all = trainer._pixel_ema_buf.to_numpy().view(np.float32)
    sampled_ids = trainer._explicit_active_idx_buf.to_numpy().view(np.uint32)[: cfg.batch_pixels]
    mean_u = float(np.mean(ema_all + cfg.mcmc_floor))
    mean_m = float(np.mean(ema_all[sampled_ids] + cfg.mcmc_floor))
    ratio = mean_m / max(mean_u, 1e-12)
    print(f"MCMC concentration ratio (sampled / uniform EMA error): {ratio:.2f}x")
    assert ratio > 1.25, f"MCMC did not concentrate on high-error pixels: {ratio:.2f}x"

    # Accumulate 96 steps of unbiased Horvitz-Thompson MCMC gradients
    n_trials = 96
    vols.zero_grad()
    cmd = device.create_command_encoder()
    for t in range(n_trials):
        trainer.record_backward_step(cmd, seed=2000 + t * 17, alt_seed=6000 + t * 29, step_idx=30 + t)
    device.submit_command_buffer(cmd.finish())
    device.wait()
    m_gs = vols.read_grad(0, "sigma_t") / n_trials
    m_ga = vols.read_grad(0, "albedo") / n_trials

    cos_s = _cos_sim(m_gs, ref_gs)
    cos_a = _cos_sim(m_ga, ref_ga)
    rel_s = float(np.linalg.norm(m_gs - ref_gs) / max(np.linalg.norm(ref_gs), 1e-12))
    rel_a = float(np.linalg.norm(m_ga - ref_ga) / max(np.linalg.norm(ref_ga), 1e-12))
    print(f"MCMC unbiased parity: sigma cos={cos_s:.4f} rel={rel_s:.4f} | albedo cos={cos_a:.4f} rel={rel_a:.4f}")
    assert cos_s > 0.990
    assert cos_a > 0.990
    assert rel_s < 0.14
    assert rel_a < 0.15


def test_correlated_gradient_domain_loss_fd(device) -> None:
    """Verify correlated shift-mapped image gradient-domain loss matches central finite differences
    of L_total = L_L2 + gamma_gd * 0.5 * (L_dx + L_dy)."""
    res = 4
    gt_sig = make_procedural_cloud_grid(res, channels=1)
    gt_alb = make_procedural_cloud_albedo(res)
    scene, cams, tgt_vols = make_multiview_scene(device, gt_sig, num_views=2, width=16, height=16, albedo_grid=gt_alb)
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, rr_depth=4)
    targets = [ref_integ.render(scene, c, tgt_vols, spp=128, seed=10 + i) for i, c in enumerate(cams)]

    rng = np.random.default_rng(101)
    sig = rng.uniform(0.5, 1.5, size=(res, res, res, 1)).astype(np.float32)
    alb = rng.uniform(0.4, 0.85, size=(res, res, res, 3)).astype(np.float32)
    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(sig.copy(), (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb.copy(), scale=2.0)],
    )

    gamma_gd = 0.5
    cfg = FastTrainerConfig(
        batch_pixels=512,
        spp_half=4,
        max_depth=4,
        rr_depth=4,
        gradient_samples_per_segment=4,
        segment_slots=5,
        cull_background=False,  # Full image so FD over all pixels matches exactly
        grad_domain_weight=gamma_gd,
    )
    trainer = FastVolpathTrainer(device, scene, cams, targets, vols, config=cfg)

    n_trials = 64  # Even count -> exact 50/50 split of horizontal and vertical axes
    vols.zero_grad()
    cmd = device.create_command_encoder()
    for t in range(n_trials):
        trainer.record_backward_step(cmd, seed=4000 + t * 19, alt_seed=8000 + t * 31, step_idx=t)
    device.submit_command_buffer(cmd.finish())
    device.wait()
    gd_gs = vols.read_grad(0, "sigma_t") / n_trials
    gd_ga = vols.read_grad(0, "albedo") / n_trials

    # Exact objective evaluated over all views & pixels matching shader boundary handling:
    # For each pixel p with mate_x (or mate_y):
    #   In the paired batch of B pixels (= B/2 pairs), each pixel has:
    #     L_pix(p) = ||I(p) - r(p)||^2, plus for each pair (p0, p1):
    #     L_pair = 0.5 * gamma_gd * ||(I(p0) - I(p1)) - (r(p0) - r(p1))||^2 (per pixel in pair -> 1/2 each)
    #   Wait: in shader, g_pix += 2 * gamma_gd * ((p0 - p1) - (r0 - r1)) on BOTH p0 and p1,
    #   which is d/d(p0) [gamma_gd * ||(p0 - p1) - (r0 - r1)||^2] and d/d(p1) [same], averaged over 2 pixels ->
    #   exact pair contribution per pixel = 0.5 * gamma_gd * ||diff||^2!
    def eval_gd_loss(s_grid, a_grid) -> float:
        vols.set_params(0, s_grid, "sigma_t")
        vols.set_params(0, a_grid, "albedo")
        tot = 0.0
        for vi, (cam, tgt) in enumerate(zip(cams, targets)):
            img = ref_integ.render(scene, cam, vols, spp=512, seed=9191 + vi)
            # Pixel L2 term (mean over all pixels and 3 channels)
            l2 = float(np.mean((img - tgt) ** 2))
            # Horizontal pair (p, mate_x) averaged over all pixels (x < W-1 -> x+1, x == W-1 -> x-1)
            mate_x = np.concatenate([img[:, 1:, :], img[:, -2:-1, :]], axis=1)
            ref_x = np.concatenate([tgt[:, 1:, :], tgt[:, -2:-1, :]], axis=1)
            dx_loss = float(np.mean(((img - mate_x) - (tgt - ref_x)) ** 2))
            # Vertical pair (p, mate_y)
            mate_y = np.concatenate([img[1:, :, :], img[-2:-1, :, :]], axis=0)
            ref_y = np.concatenate([tgt[1:, :, :], tgt[-2:-1, :, :]], axis=0)
            dy_loss = float(np.mean(((img - mate_y) - (tgt - ref_y)) ** 2))
            # Note: each sampled pair has 2 pixels: pixel 0 has L2(p0), pixel 1 has L2(p1),
            # and the pair shares 0.5 * (dx + dy) scaled by 0.5 * gamma_gd (average of 2 pixels)
            # Wait: pixel 0 gets 1/B * 2*(p0-r0) + 1/B * 2*gamma*((p0-p1)-(r0-r1)),
            # pixel 1 gets 1/B * 2*(p1-r1) + 1/B * 2*gamma*((p1-p0)-(r1-r0)),
            # so sum over the pair = (1/B) * d/dI [ ||p0-r0||^2 + ||p1-r1||^2 + gamma * ||(p0-p1)-(r0-r1)||^2 ].
            # Since there are B/2 pairs, expectation = E[L2] + 0.5 * gamma * E[||(p0-p1)-(r0-r1)||^2]!
            tot += l2 + 0.5 * gamma_gd * 0.5 * (dx_loss + dy_loss)
        return tot / len(cams)

    eps = 0.02
    d_sig = (gd_gs / max(float(np.linalg.norm(gd_gs)), 1e-12)).astype(np.float32)
    d_alb = (gd_ga / max(float(np.linalg.norm(gd_ga)), 1e-12)).astype(np.float32)
    fd_s = (eval_gd_loss(sig + eps * d_sig, alb) - eval_gd_loss(sig - eps * d_sig, alb)) / (2.0 * eps)
    fd_a = (eval_gd_loss(sig, alb + eps * d_alb) - eval_gd_loss(sig, alb - eps * d_alb)) / (2.0 * eps)
    an_s = float(np.sum(gd_gs * d_sig))
    an_a = float(np.sum(gd_ga * d_alb))
    print(f"Gradient-Domain Loss FD: sig FD={fd_s:.6f} vs an={an_s:.6f} | alb FD={fd_a:.6f} vs an={an_a:.6f}")
    assert abs(an_s - fd_s) <= 0.10 * max(abs(fd_s), 1e-4)
    assert abs(an_a - fd_a) <= 0.10 * max(abs(fd_a), 1e-4)


def test_laplace_preconditioner_parity_and_pd(device) -> None:
    """Verify 3D Screened-Laplacian preconditioner matches exact NumPy 6-neighbor formula
    and is strictly positive-definite (<g, P*g> > 0)."""
    rng = np.random.default_rng(17)
    res = 8
    sig = rng.uniform(0.3, 1.0, size=(res, res, res, 1)).astype(np.float32)
    alb = rng.uniform(0.3, 0.8, size=(res, res, res, 3)).astype(np.float32)
    scene, cams, _ = make_multiview_scene(device, sig, num_views=2, width=16, height=16, albedo_grid=alb)
    vols = VolumeBundle(device, [HeterogeneousVolume(sig, (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb)])
    targets = [np.zeros((16, 16, 3), dtype=np.float32) for _ in cams]

    alpha = 0.4
    trainer = FastVolpathTrainer(
        device, scene, cams, targets, vols,
        config=FastTrainerConfig(batch_pixels=64, spp_half=2, laplace_alpha=alpha),
    )

    g_in = rng.normal(0.0, 1.0, size=sig.shape).astype(np.float32)
    cmd = device.create_command_encoder()
    cmd.upload_buffer_data(vols.grid_grad_buffer, 0, g_in.reshape(-1))
    trainer.record_laplace_precond(cmd, alpha=alpha)
    device.submit_command_buffer(cmd.finish())
    device.wait()
    g_gpu = vols.read_grad(0, "sigma_t")

    # Exact NumPy reference
    xm = np.concatenate([g_in[:1], g_in[:-1]], axis=0)
    xp = np.concatenate([g_in[1:], g_in[-1:]], axis=0)
    ym = np.concatenate([g_in[:, :1], g_in[:, :-1]], axis=1)
    yp = np.concatenate([g_in[:, 1:], g_in[:, -1:]], axis=1)
    zm = np.concatenate([g_in[:, :, :1], g_in[:, :, :-1]], axis=2)
    zp = np.concatenate([g_in[:, :, 1:], g_in[:, :, -1:]], axis=2)
    g_ref = (1.0 - alpha) * g_in + (alpha / 6.0) * (xm + xp + ym + yp + zm + zp)

    np.testing.assert_allclose(g_gpu, g_ref, rtol=1e-5, atol=1e-6)
    inner = float(np.sum(g_in * g_gpu))
    assert inner > 0.0, f"Preconditioner not positive-definite: <g, Pg> = {inner}"
    print(f"3D Laplacian preconditioner exact match! max_err={np.abs(g_gpu-g_ref).max():.2e}, <g,Pg>={inner:.3f}")
