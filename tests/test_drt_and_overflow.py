# SPDX-License-Identifier: Apache-2.0
"""Rigorous GPU tests for:
  1. Overflow-proof compact segment buffer (eager budget + unbiased tail reservoir fallback).
  2. Official SIGGRAPH 2022 DRT (`estimator='drt'`) unbiasedness vs Sample Matching (`estimator='sm'`).
  3. 64-bounce `FastVolpath10s` end-to-end smoke test for both `SM_quad` and `DRT`.
"""
from __future__ import annotations

import numpy as np

from falcor2_volpath_sm import (
    HeterogeneousVolume,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    make_multiview_scene,
)
from falcor2_volpath_sm.fast10s_engine import Fast10sConfig, FastVolpath10s
from falcor2_volpath_sm.fast_trainer import FastTrainerConfig, FastVolpathTrainer


def _cos_and_slope(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(fa) * np.linalg.norm(fb)
    cos = float(np.dot(fa, fb) / max(denom, 1e-30))
    slope = float(np.dot(fa, fb) / max(np.dot(fb, fb), 1e-30))
    return cos, slope


def _make_dense_high_bounce_problem(device):
    """4x4x4 high-albedo dense heterogeneous volume generating deep 64-bounce multi-scattering."""
    rng = np.random.default_rng(123)
    gt_sig = rng.uniform(1.2, 4.0, size=(4, 4, 4, 1)).astype(np.float32)
    gt_alb = rng.uniform(0.65, 0.90, size=(4, 4, 4, 3)).astype(np.float32)
    init_sig = np.full((4, 4, 4, 1), 2.8, dtype=np.float32)
    init_alb = np.full((4, 4, 4, 3), 0.85, dtype=np.float32)

    sc, cams, gt_vols = make_multiview_scene(
        device, gt_sig, num_views=4, width=32, height=32, albedo_grid=gt_alb,
    )
    ref_integ = PRBVolpathSMIntegrator.linear(device, max_depth=64, rr_depth=64)
    targets = [ref_integ.render(sc, c, gt_vols, spp=32, seed=10 + i) for i, c in enumerate(cams)]

    def make_vols() -> VolumeBundle:
        return VolumeBundle(
            device,
            [HeterogeneousVolume(
                sigma_t_grid=init_sig.copy(),
                aabb_min=(-0.5, -0.5, -0.5),
                aabb_max=(0.5, 0.5, 0.5),
                albedo=(0.85, 0.85, 0.85),
                albedo_grid=init_alb.copy(),
                scale=2.0,
                anisotropy=0.0,
                majorant_cell_factor=2,
            )],
        )

    return sc, cams, targets, make_vols


def _accum_grads_gpu(device, tr: FastVolpathTrainer, vols: VolumeBundle, n_steps: int, seed_base: int, chunk: int = 20):
    """Accumulate `n_steps` backward passes directly on GPU without per-step host sync."""
    vols.zero_grad()
    total_fallbacks = 0
    done = 0
    while done < n_steps:
        m = min(chunk, n_steps - done)
        cmd = device.create_command_encoder()
        for j in range(m):
            k = done + j
            tr.record_backward_step(cmd, seed=seed_base + k * 17, alt_seed=seed_base * 3 + k * 31)
        device.submit_command_buffer(cmd.finish())
        st = tr.read_last_stats()
        assert st["overflow_dropped"] == 0, f"Segments dropped: {st}"
        assert st["raw_segments"] <= st["max_segments"], f"Counter overflow: {st}"
        total_fallbacks += st["overflow_fallbacks"]
        done += m
    return vols.read_grad(0, "sigma_t") / n_steps, vols.read_grad(0, "albedo") / n_steps, total_fallbacks


def test_overflow_proof_reservoir_fallback_zero_drops_and_unbiased(device) -> None:
    """Even when forcing a tiny `max_compact_records_factor=2` at `max_depth=64, segment_slots=65`,
    overflowing eager writes must fall back smoothly to the lane tail reservoir with:
      - `overflow_fallbacks > 0` (proving fallback path was exercised heavily),
      - `overflow_dropped == 0` and `raw_segments <= max_segments` (ZERO dropped segments!),
      - unbiased gradient expectation matching unconstrained `SM_quad` (`factor=32`).
    """
    sc, cams, targets, make_vols = _make_dense_high_bounce_problem(device)
    v_ref, v_cap = make_vols(), make_vols()

    tr_ref = FastVolpathTrainer(
        device, sc, cams, targets, v_ref,
        config=FastTrainerConfig(
            batch_pixels=4096, spp_half=2, max_depth=64, rr_depth=64,
            gradient_samples_per_segment=4, segment_slots=65, quad_probes=1,
            max_compact_records_factor=32, loss_type="l2",
        ),
    )
    tr_cap = FastVolpathTrainer(
        device, sc, cams, targets, v_cap,
        config=FastTrainerConfig(
            batch_pixels=4096, spp_half=2, max_depth=64, rr_depth=64,
            gradient_samples_per_segment=4, segment_slots=65, quad_probes=1,
            max_compact_records_factor=2, loss_type="l2",
        ),
    )

    gs_ref, ga_ref, fb_ref = _accum_grads_gpu(device, tr_ref, v_ref, n_steps=300, seed_base=1000)
    gs_cap, ga_cap, fb_cap = _accum_grads_gpu(device, tr_cap, v_cap, n_steps=300, seed_base=2000)

    assert fb_ref == 0, f"Unconstrained factor=32 should not overflow: fb_ref={fb_ref}"
    assert fb_cap > 0, "Expected constrained factor=2 buffer to trigger reservoir fallback"

    cos_s, slope_s = _cos_and_slope(gs_cap, gs_ref)
    cos_a, slope_a = _cos_and_slope(ga_cap, ga_ref)
    assert cos_s > 0.999 and 0.98 < slope_s < 1.02, f"Overflow fallback biased sigma_t: cos={cos_s:.5f}, slope={slope_s:.4f}"
    assert cos_a > 0.999 and 0.98 < slope_a < 1.02, f"Overflow fallback biased albedo: cos={cos_a:.5f}, slope={slope_a:.4f}"


def test_drt_estimator_unbiased_vs_sm(device) -> None:
    """Official SIGGRAPH 2022 DRT (`estimator='drt'`) must match Sample Matching (`estimator='sm'`)
    in expectation on both `sigma_t` and `albedo` at high multi-bounce depth (`max_depth=64`).
    """
    sc, cams, targets, make_vols = _make_dense_high_bounce_problem(device)
    v_sm, v_drt = make_vols(), make_vols()

    tr_sm = FastVolpathTrainer(
        device, sc, cams, targets, v_sm,
        config=FastTrainerConfig(
            batch_pixels=4096, spp_half=2, max_depth=64, rr_depth=64,
            gradient_samples_per_segment=4, segment_slots=65, quad_probes=1,
            max_compact_records_factor=16, estimator="sm", loss_type="l2",
        ),
    )
    tr_drt = FastVolpathTrainer(
        device, sc, cams, targets, v_drt,
        config=FastTrainerConfig(
            batch_pixels=4096, spp_half=2, max_depth=64, rr_depth=64,
            gradient_samples_per_segment=1, segment_slots=1, quad_probes=1,
            max_compact_records_factor=16, estimator="drt", loss_type="l2",
        ),
    )

    gs_sm, ga_sm, _ = _accum_grads_gpu(device, tr_sm, v_sm, n_steps=400, seed_base=3000)
    gs_drt, ga_drt, _ = _accum_grads_gpu(device, tr_drt, v_drt, n_steps=400, seed_base=4000)

    cos_s, slope_s = _cos_and_slope(gs_drt, gs_sm)
    cos_a, slope_a = _cos_and_slope(ga_drt, ga_sm)
    assert cos_s > 0.9985 and 0.98 < slope_s < 1.02, f"DRT sigma_t mismatch: cos={cos_s:.5f}, slope={slope_s:.4f}"
    assert cos_a > 0.9990 and 0.98 < slope_a < 1.02, f"DRT albedo mismatch: cos={cos_a:.5f}, slope={slope_a:.4f}"


def test_fast10s_engine_64b_drt_and_sm_quad_smoke(device) -> None:
    """End-to-end 64-bounce `FastVolpath10s` runs cleanly for both `SM_quad` and `DRT`."""
    sc, cams, targets, _ = _make_dense_high_bounce_problem(device)
    for est, slots, n_p in (("sm", 65, 4), ("drt", 1, 1)):
        cfg = Fast10sConfig(
            budget_s=0.4,
            target_res=16,
            coarse_res=16,
            batch_pixels=1024,
            spp_half=2,
            chunk_steps=5,
            max_depth=64,
            rr_depth=64,
            gradient_samples_per_segment=n_p,
            segment_slots=slots,
            quad_probes=1,
            max_compact_records_factor=16,
            estimator=est,
            use_permuto_mlp=True,
            permuto_fraction=0.75,
            use_progressive_quant=True,
            use_quant_grads=True,
            use_mcmc=True,
            scale=2.0,
            init_sigma=0.8,
            init_albedo=0.7,
            max_sigma=5.0,
            table_size=4096,
        )
        eng = FastVolpath10s(device, sc, cams, targets, (-0.5,) * 3, (0.5,) * 3, cfg)
        vols, rep = eng.run(checkpoints_s=(0.4,))
        assert rep["iters"] >= 5
        arr = vols.read_params(0, "sigma_t")
        assert np.all(np.isfinite(arr)) and float(arr.max()) > 0.0
