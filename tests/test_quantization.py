# SPDX-License-Identifier: Apache-2.0
"""Verification of INT2/INT4 bit-packed 2x2x2 volume storage, unbiased stochastic rounding,
block-scaled low-bit gradient compression, direct quantized tracing, and progressive precision."""

from __future__ import annotations

import time
import numpy as np
import pytest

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
from falcor2_volpath_sm.permuto_reparam import PermutoMLPReparam, PermutoReparamConfig
from falcor2_volpath_sm.quantization import (
    ProgressivePrecisionSchedule,
    QuantizedGradCompressor,
    QuantizedVolumeCache,
)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    return float(np.dot(fa, fb) / max(np.linalg.norm(fa) * np.linalg.norm(fb), 1e-12))


@pytest.mark.parametrize("bits", [4, 2])
def test_quantized_volume_pack_unpack_and_sr_unbiased(device, bits: int) -> None:
    """Verify real 2x2x2 bit-packed INT4 (~7.1x) and INT2 (~12.8x) compression,
    deterministic accuracy, and unbiasedness of stochastic rounding E[Q_SR(x)] == x."""
    res = 32
    sig = make_procedural_cloud_grid(res, channels=1) * 1.5 + 0.05
    alb = make_procedural_cloud_albedo(res)
    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(sig, (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb, scale=2.0)],
    )
    qcache = QuantizedVolumeCache(vols, 0, bits=bits)
    expected_ratio = 7.0 if bits == 4 else 12.0
    print(
        f"INT{bits} volume compression: FP32={qcache.fp32_bytes/1024:.1f} KB -> "
        f"INT{bits}={qcache.quantized_bytes/1024:.1f} KB ({qcache.compression_ratio:.2f}x)"
    )
    assert qcache.compression_ratio >= expected_ratio

    # 1. Deterministic nearest rounding error check
    qcache.pack(stochastic=False, wait=True)
    s_det, a_det = qcache.unpack_to_numpy()
    assert a_det is not None
    mae_s = float(np.mean(np.abs(s_det - sig)))
    mae_a = float(np.mean(np.abs(a_det - alb)))
    print(f"INT{bits} deterministic MAE: sigma={mae_s:.5f}, albedo={mae_a:.5f}")
    assert mae_s < (0.015 if bits == 4 else 0.08)
    assert mae_a < (0.015 if bits == 4 else 0.08)

    # 2. Unbiased stochastic rounding: E[Q_SR(x)] == x across 128 independent random seeds
    n_sr = 128
    s_acc = np.zeros_like(sig, dtype=np.float64)
    a_acc = np.zeros_like(alb, dtype=np.float64)
    for k in range(n_sr):
        qcache.pack(stochastic=True, rng_seed=100 + k * 7919, wait=True)
        sk, ak = qcache.unpack_to_numpy()
        s_acc += sk
        a_acc += ak
    s_mean = s_acc / n_sr
    a_mean = a_acc / n_sr
    sr_err_s = float(np.mean(np.abs(s_mean - sig)))
    sr_err_a = float(np.mean(np.abs(a_mean - alb)))
    print(f"INT{bits} stochastic-rounding mean MAE over {n_sr} trials: sigma={sr_err_s:.5f}, albedo={sr_err_a:.5f}")
    assert sr_err_s < (0.004 if bits == 4 else 0.015)
    assert sr_err_a < (0.004 if bits == 4 else 0.015)


@pytest.mark.parametrize("bits", [4, 2])
def test_quantized_grad_compressor_sr_unbiased(device, bits: int) -> None:
    """Verify block-scaled INT4/INT2 gradient compression achieves ~7x-13x VRAM savings
    and unbiased stochastic rounding E[Q_SR(g)] == g (cosine > 0.998)."""
    rng = np.random.default_rng(2026)
    res = 16
    sig = np.full((res, res, res, 1), 0.5, dtype=np.float32)
    alb = np.full((res, res, res, 3), 0.5, dtype=np.float32)
    vols = VolumeBundle(device, [HeterogeneousVolume(sig, (-0.5,) * 3, (0.5,) * 3, albedo_grid=alb)])
    g_true_s = rng.normal(0.0, 0.05, size=sig.shape).astype(np.float32)
    g_true_a = rng.normal(0.0, 0.05, size=alb.shape).astype(np.float32)

    comp = QuantizedGradCompressor(vols, 0, bits=bits)
    print(f"INT{bits} grad compression ratio: {comp.grad_compression_ratio:.2f}x")
    assert comp.grad_compression_ratio >= (7.0 if bits == 4 else 12.0)

    n_sr = 128
    acc_s = np.zeros_like(g_true_s, dtype=np.float64)
    acc_a = np.zeros_like(g_true_a, dtype=np.float64)
    for k in range(n_sr):
        cmd = device.create_command_encoder()
        cmd.upload_buffer_data(vols.grid_grad_buffer, 0, g_true_s.reshape(-1))
        cmd.upload_buffer_data(vols.albedo_grad_buffer, 0, g_true_a.reshape(-1))
        comp.record_compress(cmd, rng_seed=500 + k * 1009, zero_raw=True)
        comp.record_decompress(cmd)
        device.submit_command_buffer(cmd.finish())
        device.wait()
        acc_s += vols.read_grad(0, "sigma_t")
        acc_a += vols.read_grad(0, "albedo")
    mean_s = acc_s / n_sr
    mean_a = acc_a / n_sr
    cos_s = _cos_sim(mean_s, g_true_s)
    cos_a = _cos_sim(mean_a, g_true_a)
    print(f"INT{bits} SR grad mean cosine over {n_sr} trials: sigma={cos_s:.5f}, albedo={cos_a:.5f}")
    assert cos_s > (0.999 if bits == 4 else 0.992)
    assert cos_a > (0.999 if bits == 4 else 0.992)


def test_direct_quantized_tracing_and_progressive_schedule(device) -> None:
    """Verify direct bit-packed INT4 & INT2 path tracing inside `volume.slang` (`VOLUME_QUANT_MODE`),
    gradient parity vs FP32, and end-to-end Progressive Precision (INT2 -> INT4 -> FP32) convergence."""
    res = 32
    gt_sig = make_procedural_cloud_grid(res, channels=1)
    gt_alb = make_procedural_cloud_albedo(res)
    scene, cams, tgt_vols = make_multiview_scene(device, gt_sig, num_views=7, width=48, height=48, albedo_grid=gt_alb)
    train_cams, held_cam = cams[:6], cams[6]
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=6, rr_depth=5)
    train_tgts = [ref_integ.render(scene, c, tgt_vols, spp=48, seed=10 + i) for i, c in enumerate(train_cams)]
    held_tgt = ref_integ.render(scene, held_cam, tgt_vols, spp=64, seed=777)

    # 1. Compare gradients traced on FP32 vs direct bit-packed INT4 vs direct bit-packed INT2!
    init_s = np.clip(gt_sig * 0.6 + 0.25, 0.05, 3.0).astype(np.float32)
    init_a = np.clip(gt_alb * 0.7 + 0.15, 0.1, 0.9).astype(np.float32)
    vols = VolumeBundle(
        device,
        [HeterogeneousVolume(init_s.copy(), (-0.5,) * 3, (0.5,) * 3, albedo_grid=init_a.copy(), scale=2.0)],
    )
    trainer = FastVolpathTrainer(
        device, scene, train_cams, train_tgts, vols,
        config=FastTrainerConfig(batch_pixels=2048, spp_half=2, max_depth=6, rr_depth=5, segment_slots=1),
    )

    grads_by_bits = {}
    for bits in (0, 4, 2):
        trainer.set_volume_quant_bits(bits)
        vols.zero_grad()
        cmd = device.create_command_encoder()
        if bits != 0:
            trainer.record_pack_quant(cmd, stochastic=False)
        for t in range(16):
            trainer.record_backward_step(cmd, seed=100 + t * 17, alt_seed=500 + t * 29, step_idx=t)
        device.submit_command_buffer(cmd.finish())
        device.wait()
        grads_by_bits[bits] = (vols.read_grad(0, "sigma_t") / 16.0, vols.read_grad(0, "albedo") / 16.0)

    cos_4_s = _cos_sim(grads_by_bits[4][0], grads_by_bits[0][0])
    cos_4_a = _cos_sim(grads_by_bits[4][1], grads_by_bits[0][1])
    cos_2_s = _cos_sim(grads_by_bits[2][0], grads_by_bits[0][0])
    cos_2_a = _cos_sim(grads_by_bits[2][1], grads_by_bits[0][1])
    print(f"Direct quantized tracing grad cos vs FP32: INT4=({cos_4_s:.4f}, {cos_4_a:.4f}) | INT2=({cos_2_s:.4f}, {cos_2_a:.4f})")
    assert cos_4_s > 0.97 and cos_4_a > 0.97
    assert cos_2_s > 0.85 and cos_2_a > 0.85

    # 2. End-to-end Progressive Precision Schedule (INT2 -> INT4 -> FP32) + Permuto-MLP + Quantized Grads!
    vols.set_params(0, np.full((res, res, res, 1), 0.3, np.float32))
    vols.set_params(0, np.full((res, res, res, 3), 0.5, np.float32), field="albedo")
    reparam = PermutoMLPReparam(
        vols, 0,
        PermutoReparamConfig(table_size=8192, min_scale=4.0, max_scale=32.0, table_lr=0.025, mlp_lr=0.008),
    )
    grad_comp4 = QuantizedGradCompressor(vols, 0, bits=4)
    sched = ProgressivePrecisionSchedule()

    # Hard white-box verification: zeroing packed INT2 buffers MUST change traced radiance to empty sky!
    trainer.set_volume_quant_bits(2)
    qc2 = trainer._active_quant_cache
    cmd_z = device.create_command_encoder()
    cmd_z.clear_buffer(qc2._sigma_words)
    cmd_z.clear_buffer(qc2._sigma_scales)
    device.submit_command_buffer(cmd_z.finish())
    device.wait()
    cmd_q0 = device.create_command_encoder()
    trainer.record_backward_step(cmd_q0, seed=1, alt_seed=2, step_idx=0)
    device.submit_command_buffer(cmd_q0.finish())
    device.wait()
    rad_empty = float(trainer._lane_radiance_buf.to_numpy().view(np.float32).reshape(-1, 4)[:, :3].mean())

    trainer.set_volume_quant_bits(0)
    cmd_f0 = device.create_command_encoder()
    trainer.record_backward_step(cmd_f0, seed=1, alt_seed=2, step_idx=0)
    device.submit_command_buffer(cmd_f0.finish())
    device.wait()
    rad_full = float(trainer._lane_radiance_buf.to_numpy().view(np.float32).reshape(-1, 4)[:, :3].mean())
    print(f"White-box INT2 read proof: cleared INT2 rad={rad_empty:.5f} vs FP32 rad={rad_full:.5f}")
    assert abs(rad_empty - rad_full) > 0.02, "Shader did not read packed INT2 buffer!"

    # Pre-compile & warm up all 3 precision pipelines once (excluded from timed training loop)
    trainer.warmup_precisions((2, 4, 0))

    p0 = ref_integ.render(scene, held_cam, vols, spp=32, seed=888)
    psnr0 = float(10.0 * np.log10(max(float(held_tgt.max()), 1.0) ** 2 / max(float(np.mean((p0 - held_tgt) ** 2)), 1e-12)))

    n_steps = 120
    t0 = time.perf_counter()
    for step_i in range(n_steps):
        st = sched.query(step_i / float(n_steps))
        trainer.set_volume_quant_bits(st.volume_bits)
        cmd = device.create_command_encoder()
        if st.volume_bits != 0:
            trainer.record_pack_quant(cmd, stochastic=True, rng_seed=step_i + 1)
        trainer.record_backward_step(cmd)
        if st.grad_bits == 4:
            grad_comp4.record_compress(cmd, rng_seed=step_i + 17, zero_raw=True)
            grad_comp4.record_decompress(cmd)
        reparam.record_step(
            cmd, active_levels=st.active_levels,
            quant_bits=st.table_bits, quant_scale=0.05, rng_seed=step_i + 31,
        )
        device.submit_command_buffer(cmd.finish())
    device.wait()
    dt = time.perf_counter() - t0

    p1 = ref_integ.render(scene, held_cam, vols, spp=48, seed=888)
    psnr1 = float(10.0 * np.log10(max(float(held_tgt.max()), 1.0) ** 2 / max(float(np.mean((p1 - held_tgt) ** 2)), 1e-12)))
    print(f"Progressive INT2->INT4->FP32 + Permuto-MLP ({n_steps} steps in {dt:.2f}s): held-out PSNR {psnr0:.2f} -> {psnr1:.2f} dB")
    assert psnr1 > psnr0 + 8.0 and psnr1 > 34.0
