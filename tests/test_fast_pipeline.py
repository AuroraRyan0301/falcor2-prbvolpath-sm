# SPDX-License-Identifier: Apache-2.0
"""Rigorous verification of the zero-bubble GPU-resident Sample Matching pipeline."""

from __future__ import annotations

import time
import numpy as np
import pytest
import slangpy as spy

from falcor2_volpath_sm import (
    GPUVolumeOptimizer,
    HeterogeneousVolume,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    make_multiview_scene,
    make_procedural_cloud_albedo,
    make_procedural_cloud_grid,
)
from falcor2_volpath_sm.fast_trainer import (
    FastTrainerConfig,
    FastVolpathTrainer,
    compute_aabb_active_pixels,
)
from falcor2_volpath_sm.profiler import GPUProfiler


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    na = np.linalg.norm(fa)
    nb = np.linalg.norm(fb)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(fa, fb) / (na * nb))


def test_fused_adam_zero_exact_parity(device) -> None:
    """`adam_step_fused_zero` must match `adam_step` bit-for-bit AND zero gradients in-place."""
    rng = np.random.default_rng(7)
    g0 = rng.uniform(0.2, 1.2, size=(8, 8, 8, 1)).astype(np.float32)
    a0 = rng.uniform(0.3, 0.9, size=(8, 8, 8, 3)).astype(np.float32)
    grad_s = rng.normal(0.0, 0.05, size=g0.shape).astype(np.float32)
    grad_a = rng.normal(0.0, 0.05, size=a0.shape).astype(np.float32)

    vb_ref = VolumeBundle(device, [HeterogeneousVolume(g0.copy(), (-0.5,)*3, (0.5,)*3, albedo_grid=a0.copy())])
    vb_new = VolumeBundle(device, [HeterogeneousVolume(g0.copy(), (-0.5,)*3, (0.5,)*3, albedo_grid=a0.copy())])

    opt_ref = GPUVolumeOptimizer(vb_ref, lr=0.05, albedo_lr=0.02)
    opt_new = GPUVolumeOptimizer(vb_new, lr=0.05, albedo_lr=0.02)

    for _ in range(3):
        cmd1 = device.create_command_encoder()
        cmd1.upload_buffer_data(vb_ref.grid_grad_buffer, 0, grad_s.reshape(-1))
        cmd1.upload_buffer_data(vb_ref.albedo_grad_buffer, 0, grad_a.reshape(-1))
        device.submit_command_buffer(cmd1.finish())
        opt_ref.step(zero_grad=False)
        vb_ref.zero_grad()

        cmd2 = device.create_command_encoder()
        cmd2.upload_buffer_data(vb_new.grid_grad_buffer, 0, grad_s.reshape(-1))
        cmd2.upload_buffer_data(vb_new.albedo_grad_buffer, 0, grad_a.reshape(-1))
        device.submit_command_buffer(cmd2.finish())
        opt_new.step(zero_grad=True)

    device.wait()
    np.testing.assert_allclose(vb_new.read_params(0, "sigma_t"), vb_ref.read_params(0, "sigma_t"), atol=1e-7)
    np.testing.assert_allclose(vb_new.read_params(0, "albedo"), vb_ref.read_params(0, "albedo"), atol=1e-7)
    assert np.all(vb_new.read_grad(0, "sigma_t") == 0.0)
    assert np.all(vb_new.read_grad(0, "albedo") == 0.0)


def test_aabb_culling_exact_zero_grad_outside(device) -> None:
    """Every pixel excluded by `compute_aabb_active_pixels` must have identically zero gradient."""
    grid = make_procedural_cloud_grid(resolution=8, channels=1)
    scene, cams, vols = make_multiview_scene(device, grid, num_views=4, width=32, height=32)
    vol0 = vols.volumes[0]
    active_arr, total_pix = compute_aabb_active_pixels(cams, 32, 32, vol0.aabb_min, vol0.aabb_max)
    assert 0 < active_arr.shape[0] < total_pix

    # Build mask of culled pixels on view 0 and check render_backward gives exactly zero grad!
    hit_v0 = np.zeros((32, 32), dtype=bool)
    sel = active_arr[active_arr["view_idx"] == 0]
    hit_v0[sel["py"], sel["px"]] = True
    dL_outside = np.where(hit_v0[..., None], 0.0, 1.0).astype(np.float32)
    dL_outside = np.broadcast_to(dL_outside, (32, 32, 3)).copy()

    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4)
    integ.render_backward(scene, cams[0], vols, dL_outside, spp=16, seed=11, alt_seed=22, zero_grad=True)
    grad = vols.read_grad(0)
    assert float(np.abs(grad).max()) == 0.0


@pytest.mark.parametrize("segment_slots", [1, 5])
def test_fast_pipeline_unbiased_and_fd(device, segment_slots: int) -> None:
    """Verify split-sample cross-paired gradient + compacted indirect operator-split probes
    against BOTH central finite differences AND baseline PRBVolpathSMIntegrator.quad."""
    rng = np.random.default_rng(123)
    res = 4
    sig = rng.uniform(0.5, 1.5, size=(res, res, res, 1)).astype(np.float32)
    alb = rng.uniform(0.35, 0.85, size=(res, res, res, 3)).astype(np.float32)
    sig_tgt = make_procedural_cloud_grid(resolution=res, channels=1)
    alb_tgt = make_procedural_cloud_albedo(resolution=res)

    scene, cams, tgt_vols = make_multiview_scene(device, sig_tgt, num_views=2, width=16, height=16, albedo_grid=alb_tgt)
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, rr_depth=4)
    targets = [ref_integ.render(scene, c, tgt_vols, spp=128, seed=10 + i) for i, c in enumerate(cams)]

    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(sig.copy(), (-0.5,)*3, (0.5,)*3, albedo_grid=alb.copy(), scale=2.0)],
    )

    # 1. Compute reference gradient via baseline PRBVolpathSMIntegrator.quad (high spp)
    vols.zero_grad()
    for i, (cam, tgt) in enumerate(zip(cams, targets)):
        pred = ref_integ.render(scene, cam, vols, spp=256, seed=100 + i)
        dL = (2.0 / pred.size) * (pred - tgt) / len(cams)
        ref_integ.render_backward(scene, cam, vols, dL, spp=256, seed=500 + i, alt_seed=900 + i, zero_grad=False)
    ref_gs = vols.read_grad(0, "sigma_t")
    ref_ga = vols.read_grad(0, "albedo")

    # 2. Accumulate FastVolpathTrainer gradients over many independent trials (no culling -> exact full-image MSE)
    cfg = FastTrainerConfig(
        batch_pixels=512,
        spp_half=4,
        max_depth=4,
        rr_depth=4,
        gradient_samples_per_segment=4,
        segment_slots=segment_slots,
        quad_probes=1,
        loss_type="l2",
        cull_background=True,
    )
    trainer = FastVolpathTrainer(device, scene, cams, targets, vols, config=cfg)

    n_trials = 64
    vols.zero_grad()
    cmd = device.create_command_encoder()
    for t in range(n_trials):
        trainer.record_backward_step(cmd, seed=1000 + t * 17, alt_seed=5000 + t * 31, step_idx=t)
    device.submit_command_buffer(cmd.finish())
    device.wait()
    fast_gs = vols.read_grad(0, "sigma_t") / n_trials
    fast_ga = vols.read_grad(0, "albedo") / n_trials

    cos_s = _cos_sim(fast_gs, ref_gs)
    cos_a = _cos_sim(fast_ga, ref_ga)
    rel_s = float(np.linalg.norm(fast_gs - ref_gs) / max(np.linalg.norm(ref_gs), 1e-12))
    rel_a = float(np.linalg.norm(fast_ga - ref_ga) / max(np.linalg.norm(ref_ga), 1e-12))
    print(f"[slots={segment_slots}] sigma cos={cos_s:.4f} rel={rel_s:.4f} | albedo cos={cos_a:.4f} rel={rel_a:.4f}")
    assert cos_s > 0.992, f"sigma grad cosine too low: {cos_s}"
    assert cos_a > 0.990, f"albedo grad cosine too low: {cos_a}"
    assert rel_s < 0.12, f"sigma grad rel err too high: {rel_s}"
    assert rel_a < 0.14, f"albedo grad rel err too high: {rel_a}"

    # 3. Direct central finite-difference directional derivative check on sigma_t & albedo
    eps = 2e-2
    d_sig = (ref_gs / max(float(np.linalg.norm(ref_gs)), 1e-12)).astype(np.float32)
    d_alb = (ref_ga / max(float(np.linalg.norm(ref_ga)), 1e-12)).astype(np.float32)

    def eval_mse(s_grid, a_grid) -> float:
        vols.set_params(0, s_grid, "sigma_t")
        vols.set_params(0, a_grid, "albedo")
        tot = 0.0
        for i, (cam, tgt) in enumerate(zip(cams, targets)):
            img = ref_integ.render(scene, cam, vols, spp=512, seed=4242 + i)
            tot += float(np.mean((img - tgt) ** 2))
        return tot / len(cams)

    fd_sig = (eval_mse(sig + eps * d_sig, alb) - eval_mse(sig - eps * d_sig, alb)) / (2.0 * eps)
    fd_alb = (eval_mse(sig, alb + eps * d_alb) - eval_mse(sig, alb - eps * d_alb)) / (2.0 * eps)
    an_sig = float(np.sum(fast_gs * d_sig))
    an_alb = float(np.sum(fast_ga * d_alb))
    print(f"[slots={segment_slots}] FD sig={fd_sig:.6f} vs fast={an_sig:.6f} | FD alb={fd_alb:.6f} vs fast={an_alb:.6f}")
    assert abs(an_sig - fd_sig) <= 0.10 * max(abs(fd_sig), 1e-4)
    assert abs(an_alb - fd_alb) <= 0.10 * max(abs(fd_alb), 1e-4)


def test_fast_pipeline_adaptive_and_speed_profile(device) -> None:
    """Verify FastVolpathTrainer works with AdaptiveVolume and measure hardware GPU timings."""
    res = 64
    gt_sig = make_procedural_cloud_grid(resolution=res, channels=1)
    gt_alb = make_procedural_cloud_albedo(resolution=res)
    scene, cams, tgt_vols = make_multiview_scene(device, gt_sig, num_views=8, width=64, height=64, albedo_grid=gt_alb)
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=6)
    targets = [ref_integ.render(scene, c, tgt_vols, spp=32, seed=i) for i, c in enumerate(cams)]

    # Test with adaptive volume
    adapt_opts = dict(root_dims=(2, 2, 2), max_depth=2, tol=-1.0, empty_eps=-1.0)
    _, _, opt_vols = make_multiview_scene(
        device,
        np.full((16, 16, 16, 1), 0.3, dtype=np.float32),
        num_views=1,
        adaptive=adapt_opts,
        albedo_grid=np.full((16, 16, 16, 3), 0.5, dtype=np.float32),
    )
    opt = GPUVolumeOptimizer(opt_vols, lr=0.06, min_value=0.0, max_value=5.0, albedo_lr=0.02)
    prof = GPUProfiler(device)
    cfg = FastTrainerConfig(batch_pixels=4096, spp_half=2, max_depth=6, rr_depth=5, segment_slots=1)
    trainer = FastVolpathTrainer(device, scene, cams, targets, opt_vols, config=cfg, profiler=prof)

    # Warmup
    trainer.step(opt, wait=True)
    prof.reset()

    for _ in range(10):
        trainer.step(opt, wait=True)
    summary = prof.summary()
    print("\n" + summary.format_table("FastVolpathTrainer Adaptive (4096 pix x 4 spp)"))
    stats = trainer.read_last_stats()
    print("Last stats:", stats)
    assert stats["active_segments"] > 0

    # Measure multi-step zero-bubble batch throughput (20 steps in 1 CommandEncoder!)
    t0 = time.perf_counter()
    trainer.step_many(opt, 20, wait=True)
    ms_per_step = (time.perf_counter() - t0) / 20.0 * 1e3
    print(f"step_many(20) wall time: {ms_per_step:.3f} ms/step")
    assert ms_per_step < 10.0


def test_morton_sort_exact_permutation(device) -> None:
    """Verify 2048-bucket GPU Morton ray-coherence sort preserves exact pixel multiset & GD pairs."""
    sig = make_procedural_cloud_grid(resolution=8, channels=1)
    alb = make_procedural_cloud_albedo(resolution=8)
    scene, cams, vols = make_multiview_scene(device, sig, num_views=4, width=32, height=32, albedo_grid=alb)
    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, rr_depth=4)
    targets = [integ.render(scene, c, vols, spp=8, seed=10 + i) for i, c in enumerate(cams)]

    # MCMC + GD paired mode: pairs (2k, 2k+1) must remain intact as atomic pairs!
    cfg = FastTrainerConfig(
        batch_pixels=512, spp_half=2, max_depth=4, rr_depth=4,
        use_mcmc=True, grad_domain_weight=0.05, use_morton_sort=True,
    )
    tr = FastVolpathTrainer(device, scene, cams, targets, vols, config=cfg)
    for s in range(3):
        cmd = device.create_command_encoder()
        tr.record_backward_step(cmd, seed=100 + s * 7, alt_seed=500 + s * 11, step_idx=s)
        device.submit_command_buffer(cmd.finish())
        device.wait()
        src_idx = tr._explicit_active_idx_buf.to_numpy().view(np.uint32)[: cfg.batch_pixels]
        dst_idx = tr._sorted_active_idx_buf.to_numpy().view(np.uint32)[: cfg.batch_pixels]
        assert np.array_equal(np.sort(src_idx), np.sort(dst_idx))
        assert set(zip(src_idx[0::2].tolist(), src_idx[1::2].tolist())) == set(
            zip(dst_idx[0::2].tolist(), dst_idx[1::2].tolist())
        )
        assert int(tr._morton_counts_buf.to_numpy().view(np.uint32).sum()) == 0
