# SPDX-License-Identifier: Apache-2.0
"""Unbiasedness and variance-reduction verification for Differentiable Volumetric ReSTIR."""

from __future__ import annotations

from pathlib import Path
import falcor2 as f2
import numpy as np
import pytest
import slangpy as spy

from falcor2_volpath_sm import (
    HeterogeneousVolume,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    add_look_at_camera,
    make_procedural_cloud_albedo,
    make_procedural_cloud_grid,
)
from falcor2_volpath_sm.fast_trainer import FastTrainerConfig, FastVolpathTrainer
from falcor2_volpath_sm.scenes import add_mitsuba_envmap


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    return float(np.dot(fa, fb) / max(np.linalg.norm(fa) * np.linalg.norm(fb), 1e-12))


def _make_multilight_aniso_scene(device, res: int = 4, w: int = 16, h: int = 16):
    """High-contrast multi-light scene with anisotropic HG phase (g=0.72) and several
    distant lights of varying intensity/direction (ideal stress test for ReSTIR RIS)."""
    sc = f2.Scene.create(device)
    amb = sc.create_entity().create_component(f2.ConstantLight)
    amb.color = spy.float3(0.15, 0.18, 0.22)
    amb.intensity = 1.0

    # Add 6 distant lights with diverse directions & intensities (strong sun + rim + fills)
    lights = [
        ((-0.8, -0.5, -0.3), (1.0, 0.92, 0.78), 8.0),
        ((0.7, -0.6, 0.4), (0.5, 0.7, 1.0), 1.5),
        ((0.0, 0.9, -0.4), (0.9, 0.5, 0.4), 1.2),
        ((-0.4, 0.3, 0.85), (0.6, 0.9, 0.7), 0.8),
        ((0.9, 0.1, -0.3), (0.8, 0.8, 0.9), 0.7),
        ((0.1, -0.9, 0.2), (0.9, 0.7, 0.5), 0.9),
    ]
    for d, col, inten in lights:
        ent = sc.create_entity()
        tf = f2.Transform()
        dn = np.asarray(d, dtype=np.float32)
        dn /= np.linalg.norm(dn)
        tf.rotation = spy.math.quat_from_look_at(
            spy.float3(float(dn[0]), float(dn[1]), float(dn[2])),
            spy.float3(0.0, 1.0, 0.0),
        )
        ent.transform = tf
        dl = ent.create_component(f2.DistantLight)
        dl.color = spy.float3(*col)
        dl.intensity = float(inten)

    cams = [
        add_look_at_camera(sc, [0.0, 0.2, 2.2], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], fov_y=40.0, width=w, height=h),
        add_look_at_camera(sc, [2.1, 0.3, 0.5], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], fov_y=40.0, width=w, height=h),
    ]
    sc.update()

    gt_sig = make_procedural_cloud_grid(res, channels=1)
    gt_alb = make_procedural_cloud_albedo(res)
    gt_vols = VolumeBundle(
        device,
        [HeterogeneousVolume(gt_sig, (-0.5,) * 3, (0.5,) * 3, albedo_grid=gt_alb, scale=3.5, anisotropy=0.72)],
    )
    return sc, cams, gt_vols


@pytest.mark.parametrize("use_cache", [False, True])
def test_diff_restir_unbiased_gradients(device, use_cache: bool) -> None:
    """Differentiable Volumetric ReSTIR (RIS + optional world-space 3D reservoir reuse)
    must produce 100% unbiased sigma_t and albedo gradients matching PRBVolpathSMIntegrator."""
    sc, cams, gt_vols = _make_multilight_aniso_scene(device, res=4, w=16, h=16)
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, rr_depth=4)
    targets = [ref_integ.render(sc, c, gt_vols, spp=128, seed=10 + i) for i, c in enumerate(cams)]

    rng = np.random.default_rng(55)
    sig = rng.uniform(0.5, 1.5, size=(4, 4, 4, 1)).astype(np.float32)
    alb = rng.uniform(0.35, 0.85, size=(4, 4, 4, 3)).astype(np.float32)
    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(sig, (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb, scale=3.5, anisotropy=0.72)],
    )

    # Reference baseline gradient
    vols.zero_grad()
    for i, (cam, tgt) in enumerate(zip(cams, targets)):
        pred = ref_integ.render(sc, cam, vols, spp=256, seed=100 + i)
        dL = (2.0 / pred.size) * (pred - tgt) / len(cams)
        ref_integ.render_backward(sc, cam, vols, dL, spp=256, seed=500 + i, alt_seed=900 + i, zero_grad=False)
    ref_gs = vols.read_grad(0, "sigma_t")
    ref_ga = vols.read_grad(0, "albedo")

    cfg = FastTrainerConfig(
        batch_pixels=512,
        spp_half=4,
        max_depth=4,
        rr_depth=4,
        gradient_samples_per_segment=4,
        segment_slots=5,
        quad_probes=1,
        restir_candidates=8,
        restir_use_cache=use_cache,
        restir_grid_res=8,
    )
    trainer = FastVolpathTrainer(device, sc, cams, targets, vols, config=cfg)

    # Warm-up 1 step so world cache populates cleanly (if enabled)
    if use_cache:
        vols.zero_grad()
        cmd0 = device.create_command_encoder()
        trainer.record_backward_step(cmd0, seed=77, alt_seed=88, step_idx=0)
        device.submit_command_buffer(cmd0.finish())
        device.wait()

    n_trials = 64
    vols.zero_grad()
    cmd = device.create_command_encoder()
    for t in range(n_trials):
        trainer.record_backward_step(cmd, seed=3000 + t * 17, alt_seed=7000 + t * 29, step_idx=t + 1)
    device.submit_command_buffer(cmd.finish())
    device.wait()
    r_gs = vols.read_grad(0, "sigma_t") / n_trials
    r_ga = vols.read_grad(0, "albedo") / n_trials

    cos_s = _cos_sim(r_gs, ref_gs)
    cos_a = _cos_sim(r_ga, ref_ga)
    rel_s = float(np.linalg.norm(r_gs - ref_gs) / max(np.linalg.norm(ref_gs), 1e-12))
    rel_a = float(np.linalg.norm(r_ga - ref_ga) / max(np.linalg.norm(ref_ga), 1e-12))
    print(f"[Diff-ReSTIR cache={use_cache}] sigma cos={cos_s:.4f} rel={rel_s:.4f} | albedo cos={cos_a:.4f} rel={rel_a:.4f}")
    assert cos_s > 0.990, f"ReSTIR sigma cos too low: {cos_s}"
    assert cos_a > 0.990, f"ReSTIR albedo cos too low: {cos_a}"
    assert rel_s < 0.14, f"ReSTIR sigma rel err too high: {rel_s}"
    assert rel_a < 0.15, f"ReSTIR albedo rel err too high: {rel_a}"


def test_diff_restir_envmap_variance_reduction(device) -> None:
    """Verify Differentiable Volumetric ReSTIR reduces gradient variance on an anisotropic
    HDR envmap / multi-light volume scene."""
    sc, cams, gt_vols = _make_multilight_aniso_scene(device, res=8, w=24, h=24)
    # Also attach real HDR envmap if available on cluster
    env_path = Path("/workspace/INGP-RFL-DRT/data/sample_matching/scenes/common/textures/kloofendal_38d_partly_cloudy_4k.exr")
    if env_path.is_file():
        add_mitsuba_envmap(sc, env_path, scale=1.0)
        sc.update()

    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, rr_depth=4)
    targets = [ref_integ.render(sc, c, gt_vols, spp=64, seed=10 + i) for i, c in enumerate(cams)]

    rng = np.random.default_rng(99)
    sig = rng.uniform(0.6, 1.8, size=(8, 8, 8, 1)).astype(np.float32)
    alb = rng.uniform(0.4, 0.85, size=(8, 8, 8, 3)).astype(np.float32)
    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(sig, (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb, scale=3.5, anisotropy=0.72)],
    )

    def measure_var(restir_M: int, reps: int = 24) -> float:
        cfg = FastTrainerConfig(
            batch_pixels=512, spp_half=2, max_depth=4, rr_depth=4,
            gradient_samples_per_segment=4, segment_slots=5, quad_probes=1,
            restir_candidates=restir_M, restir_use_cache=False,
        )
        tr = FastVolpathTrainer(device, sc, cams, targets, vols, config=cfg)
        gs = []
        for r in range(reps):
            vols.zero_grad()
            cmd = device.create_command_encoder()
            tr.record_backward_step(cmd, seed=500 + r * 31, alt_seed=4000 + r * 47, step_idx=r)
            device.submit_command_buffer(cmd.finish())
            device.wait()
            gs.append(vols.read_grad(0, "sigma_t").reshape(-1))
        return float(np.var(np.stack(gs, axis=0), axis=0).mean())

    v_nee = measure_var(1)
    v_ris = measure_var(8)
    print(f"Diff-ReSTIR grad variance: M=1 -> {v_nee:.3e}, M=8 -> {v_ris:.3e} ({v_nee / max(v_ris, 1e-30):.2f}x reduction)")
    assert v_ris < v_nee


def test_diff_restir_high_contention_tear_free(device) -> None:
    """High-contention HDR envmap test ensuring atomic single-writer claims prevent multi-warp
    WorldLightReservoir struct tearing across consecutive steps."""
    exr_path = Path("/workspace/INGP-RFL-DRT/data/sample_matching/scenes/common/textures/kloofendal_38d_partly_cloudy_4k.exr")
    if not exr_path.is_file():
        pytest.skip("HDR envmap not available on this host")

    res = 8
    rng = np.random.default_rng(123)
    sig = rng.uniform(0.05, 0.25, size=(res, res, res, 1)).astype(np.float32)
    alb = rng.uniform(0.5, 0.85, size=(res, res, res, 3)).astype(np.float32)

    sc = f2.Scene.create(device)
    add_mitsuba_envmap(sc, exr_path, scale=1.0, y_rotation_deg=0.0)
    cams = [
        add_look_at_camera(sc, eye=(2.5, 0.5, 2.5), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_y=45.0, width=64, height=64),
        add_look_at_camera(sc, eye=(-2.5, 0.3, 2.5), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_y=45.0, width=64, height=64),
    ]
    sc.update()
    ref_vols = VolumeBundle(device, [HeterogeneousVolume(sig * 1.5, (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb, scale=20.0)])
    integ = PRBVolpathSMIntegrator.quad(device, max_depth=6, rr_depth=4)
    targets = [integ.render(sc, c, ref_vols, spp=32, seed=i) for i, c in enumerate(cams)]

    def _run(M: int, cache: bool) -> np.ndarray:
        vb = VolumeBundle(device, [HeterogeneousVolume(sig.copy(), (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb.copy(), scale=20.0)])
        tr = FastVolpathTrainer(
            device, sc, cams, targets, vb,
            config=FastTrainerConfig(
                batch_pixels=4096, spp_half=4, max_depth=6, rr_depth=4,
                gradient_samples_per_segment=4, segment_slots=1, quad_probes=1,
                loss_type="clamped_half_l2", loss_clamp=2.0,
                restir_candidates=M, restir_use_cache=cache, restir_grid_res=4,
            ),
        )
        vb.zero_grad()
        cmd = device.create_command_encoder()
        for step in range(64):
            tr.record_backward_step(cmd, seed=100 + step * 7, alt_seed=900 + step * 11, step_idx=step)
        device.submit_command_buffer(cmd.finish())
        device.wait()
        return vb.read_grad(0) / 64.0

    g_ref = _run(1, False)
    g_cached = _run(4, True)
    cos = float(np.dot(g_ref.ravel(), g_cached.ravel()) / (np.linalg.norm(g_ref) * np.linalg.norm(g_cached) + 1e-30))
    ratio = float(np.linalg.norm(g_cached) / (np.linalg.norm(g_ref) + 1e-30))
    print(f"High-contention HDR ReSTIR cache: cos={cos:.5f}, norm_ratio={ratio:.4f}")
    assert cos > 0.95, f"ReSTIR cache gradient biased/torn: cos={cos:.5f}"
    assert 0.85 <= ratio <= 1.15, f"ReSTIR cache norm exploded (tearing?): ratio={ratio:.4f}"


@pytest.mark.parametrize("inside_backface", [False, True])
def test_diff_restir_rectlight_pss_gris_unbiased(device, inside_backface: bool) -> None:
    """Adversarial PSS-GRIS unbiasedness tests:
      - inside_backface=False: close RectLight next to volume (strong 1/r^2 solid-angle Jacobian variation
        within a single 1x1x1 reservoir cell). Solid-angle reuse gives ~18% bias; PSS-GRIS must be unbiased!
      - inside_backface=True: one-sided RectLight at the volume center (50% of volume is behind backface).
        Conditional claiming / constant MIS gives severe support bias; unconditional PSS-GRIS balance MIS
        must match M=1 NEE / M=4 nocache!
    """
    sc = f2.Scene.create(device)
    ent = sc.create_entity()
    tf = f2.Transform()
    if inside_backface:
        tf.translation = spy.float3(0.0, 0.0, 0.0)
        tf.rotation = spy.math.quat_from_look_at(spy.float3(1.0, 0.0, 0.0), spy.float3(0.0, 1.0, 0.0))
    else:
        tf.translation = spy.float3(0.70, 0.0, 0.0)
        tf.rotation = spy.math.quat_from_look_at(spy.float3(-1.0, 0.0, 0.0), spy.float3(0.0, 1.0, 0.0))
    ent.transform = tf
    rl = ent.create_component(f2.RectLight)
    rl.color = spy.float3(1.0, 0.9, 0.8)
    rl.intensity = 40.0

    cams = [
        add_look_at_camera(sc, eye=(0.0, 0.0, 2.8), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_y=45.0, width=32, height=32),
        add_look_at_camera(sc, eye=(2.8, 0.0, 0.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_y=45.0, width=32, height=32),
    ]
    sc.update()

    rng = np.random.default_rng(19)
    sig = rng.uniform(0.3, 1.0, size=(8, 8, 8, 1)).astype(np.float32)
    alb = rng.uniform(0.5, 0.9, size=(8, 8, 8, 3)).astype(np.float32)
    tgt_vb = VolumeBundle(device, [HeterogeneousVolume(sig * 1.4, (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb, scale=2.0)])
    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, rr_depth=4)
    targets = [integ.render(sc, c, tgt_vb, spp=64, seed=i) for i, c in enumerate(cams)]

    steps = 160
    def _run(M: int, cache: bool) -> tuple[np.ndarray, np.ndarray]:
        vb = VolumeBundle(device, [HeterogeneousVolume(sig.copy(), (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb.copy(), scale=2.0)])
        tr = FastVolpathTrainer(
            device, sc, cams, targets, vb,
            config=FastTrainerConfig(
                batch_pixels=1024, spp_half=4, max_depth=4, rr_depth=4,
                gradient_samples_per_segment=4, segment_slots=5, quad_probes=1,
                restir_candidates=M, restir_use_cache=cache, restir_grid_res=1,
            ),
        )
        vb.zero_grad()
        cmd = device.create_command_encoder()
        for s in range(steps):
            tr.record_backward_step(cmd, seed=10 + s * 17, alt_seed=500 + s * 31, step_idx=s)
        device.submit_command_buffer(cmd.finish())
        device.wait()
        return vb.read_grad(0, "sigma_t") / steps, vb.read_grad(0, "albedo") / steps

    ref_s, ref_a = _run(1, False)
    gs, ga = _run(4, True)
    cos_a = float(np.dot(ga.ravel(), ref_a.ravel()) / (np.linalg.norm(ga) * np.linalg.norm(ref_a) + 1e-30))
    slope_a = float(np.dot(ga.ravel(), ref_a.ravel()) / (np.dot(ref_a.ravel(), ref_a.ravel()) + 1e-30))
    cos_s = float(np.dot(gs.ravel(), ref_s.ravel()) / (np.linalg.norm(gs) * np.linalg.norm(ref_s) + 1e-30))
    slope_s = float(np.dot(gs.ravel(), ref_s.ravel()) / (np.dot(ref_s.ravel(), ref_s.ravel()) + 1e-30))
    print(f"[PSS-GRIS RectLight backface={inside_backface}] cos_s={cos_s:.5f} slope_s={slope_s:.4f} | cos_a={cos_a:.5f} slope_a={slope_a:.4f}")
    assert cos_a > (0.985 if inside_backface else 0.998)
    assert 0.94 <= slope_a <= 1.06, f"Albedo gradient biased: slope_a={slope_a:.4f}"
    assert cos_s > (0.95 if inside_backface else 0.99)
    assert 0.92 <= slope_s <= 1.08, f"Sigma gradient biased: slope_s={slope_s:.4f}"
