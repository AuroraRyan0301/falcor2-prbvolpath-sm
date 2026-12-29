# SPDX-License-Identifier: Apache-2.0
"""INT2 / INT4 bit-packed volume storage, stochastic-rounded low-bit gradient compression,
and progressive precision schedule (INT2 -> INT4 -> FP32) for Falcor2 inverse volume rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import slangpy as spy

from ._fast_dispatch import FastKernel
from .optim import GPUVolumeOptimizer
from .volume import HeterogeneousVolume, VolumeBundle


@dataclass
class PrecisionStage:
    """Active precision configuration at a point along the optimization schedule."""

    volume_bits: int      # 2 (INT2), 4 (INT4), or 0 (FP32)
    table_bits: int       # 2 (INT2 STE), 4 (INT4 STE), or 0 (FP32)
    grad_bits: int        # 2 (INT2 SR), 4 (INT4 SR), or 0 (FP32)
    active_levels: float  # Permutohedral frequency annealing level count (1..8)


class ProgressivePrecisionSchedule:
    """Wall-clock / progress-driven progressive precision schedule:
      - Early (0%..25%):   INT2 bit-packed tracing volume + INT4 Permuto table STE + INT4 SR grads
      - Mid   (25%..60%):  INT4 bit-packed tracing volume + FP32 Permuto table + FP32 grads
      - Late  (60%..100%): Full FP32 precision polish
    """

    def __init__(
        self,
        int2_end: float = 0.25,
        int4_end: float = 0.60,
        start_levels: float = 4.0,
        max_levels: float = 8.0,
        level_ramp_end: float = 0.25,
    ) -> None:
        self.int2_end = float(int2_end)
        self.int4_end = float(int4_end)
        self.start_levels = float(start_levels)
        self.max_levels = float(max_levels)
        self.level_ramp_end = max(float(level_ramp_end), 1e-3)

    def query(self, progress: float) -> PrecisionStage:
        p = min(max(float(progress), 0.0), 1.0)
        alvl = min(self.max_levels, self.start_levels + (self.max_levels - self.start_levels) * min(p / self.level_ramp_end, 1.0))
        if p < self.int2_end:
            return PrecisionStage(volume_bits=2, table_bits=4, grad_bits=4, active_levels=alvl)
        if p < self.int4_end:
            return PrecisionStage(volume_bits=4, table_bits=0, grad_bits=0, active_levels=alvl)
        return PrecisionStage(volume_bits=0, table_bits=0, grad_bits=0, active_levels=self.max_levels)


class QuantizedVolumeCache:
    """GPU bit-packed INT4 / INT2 shadow representation of a dense `HeterogeneousVolume`.

    Packs every 2x2x2 spatial micro-block into 1 uint32 (INT4, ~7.1x compression) or
    half a uint32 (INT2, ~12.8x compression) with per-4^3-block packed half2 (min, scale).
    Consumed directly by `volume.slang` during delta tracking & sample matching when
    `VOLUME_QUANT_MODE` is 4 or 2!
    """

    def __init__(self, bundle: VolumeBundle, volume_index: int = 0, bits: int = 4) -> None:
        if bits not in (2, 4):
            raise ValueError(f"QuantizedVolumeCache supports bits in (2, 4), got {bits}")
        vol = bundle.volumes[volume_index]
        if not isinstance(vol, HeterogeneousVolume):
            raise TypeError("QuantizedVolumeCache requires a dense HeterogeneousVolume")
        if vol.channels != 1:
            raise ValueError("QuantizedVolumeCache requires 1-channel sigma_t")
        if any(d % 4 != 0 for d in vol.dims):
            raise ValueError(f"Volume dims {vol.dims} must be multiples of 4 for 4^3/2^3 bit-packing")

        self.bundle = bundle
        self.volume_index = int(volume_index)
        self.bits = int(bits)
        self._device = bundle.device
        self._mod = spy.Module.load_from_file(self._device, "volpath_sm/quantized_volume.slang")

        nx, ny, nz = vol.dims
        self.dims = (nx, ny, nz)
        self.sdims = ((nx + 3) // 4, (ny + 3) // 4, (nz + 3) // 4)
        self.mdims = ((nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2)
        self.num_scale_blocks = self.sdims[0] * self.sdims[1] * self.sdims[2]
        self.num_micro_blocks = self.mdims[0] * self.mdims[1] * self.mdims[2]

        words_per_ch = self.num_micro_blocks if bits == 4 else (self.num_micro_blocks + 1) // 2
        self._sigma_words = self._device.create_buffer(
            size=max(words_per_ch, 1) * 4,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
            data=np.zeros(max(words_per_ch, 1), dtype=np.uint32),
        )
        self._sigma_scales = self._device.create_buffer(
            size=max(self.num_scale_blocks, 1) * 4,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
            data=np.zeros(max(self.num_scale_blocks, 1), dtype=np.uint32),
        )
        alb_words_n = max(words_per_ch * 3, 1) if vol.has_albedo_grid else 1
        alb_scales_n = max(self.num_scale_blocks * 3, 1) if vol.has_albedo_grid else 1
        self._albedo_words = self._device.create_buffer(
            size=alb_words_n * 4,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
            data=np.zeros(alb_words_n, dtype=np.uint32),
        )
        self._albedo_scales = self._device.create_buffer(
            size=alb_scales_n * 4,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
            data=np.zeros(alb_scales_n, dtype=np.uint32),
        )
        self._pack_fk: FastKernel | None = None
        self._pack_gen: int = -1
        self.pack(wait=True)

    @property
    def fp32_bytes(self) -> int:
        vol = self.bundle.volumes[self.volume_index]
        return int(vol.num_floats * 4 + (vol.num_albedo_floats * 4 if vol.has_albedo_grid else 0))

    @property
    def quantized_bytes(self) -> int:
        vol = self.bundle.volumes[self.volume_index]
        b = int(self._sigma_words.size + self._sigma_scales.size)
        if vol.has_albedo_grid:
            b += int(self._albedo_words.size + self._albedo_scales.size)
        return b

    @property
    def compression_ratio(self) -> float:
        return float(self.fp32_bytes) / float(max(self.quantized_bytes, 1))

    def bind_globals(self, cursor: Any) -> None:
        cursor["g_q_sigma_words"] = self._sigma_words
        cursor["g_q_sigma_scales"] = self._sigma_scales
        cursor["g_q_albedo_words"] = self._albedo_words
        cursor["g_q_albedo_scales"] = self._albedo_scales

    def record_pack(
        self,
        cmd: spy.CommandEncoder,
        *,
        stochastic: bool = True,
        rng_seed: int = 0,
    ) -> None:
        """Pack current FP32 volume buffers (sigma + optional RGB albedo) in 1 fused dispatch."""
        vol = self.bundle.volumes[self.volume_index]
        gen = int(getattr(self.bundle, "_upload_gen", 0))
        if self._pack_fk is None or self._pack_gen != gen:
            nx, ny, nz = self.dims
            fk = FastKernel.from_module(self._device, self._mod, "pack_dense_volume_quant_all", tg=(64, 1, 1))
            fk.bind(
                sigma_data=self.bundle.grid_data_buffer,
                albedo_data=self.bundle.albedo_data_buffer,
                sigma_words=self._sigma_words,
                sigma_scales=self._sigma_scales,
                albedo_words=self._albedo_words,
                albedo_scales=self._albedo_scales,
                sigma_offset=int(self.bundle.grid_offset(self.volume_index)),
                albedo_offset=int(self.bundle.albedo_offset(self.volume_index)),
                dims=spy.uint3(nx, ny, nz),
                bits=int(self.bits),
            )
            self._pack_fk = fk
            self._pack_gen = gen
        ep = self._pack_fk.ep_cur
        ep["stochastic"] = 1 if stochastic else 0
        ep["rng_seed"] = int(rng_seed) & 0xFFFFFFFF
        self._pack_fk.dispatch_groups(cmd, self.num_scale_blocks, 4 if vol.has_albedo_grid else 1, 1)

    def pack(self, *, stochastic: bool = True, rng_seed: int = 0, wait: bool = True) -> None:
        cmd = self._device.create_command_encoder()
        self.record_pack(cmd, stochastic=stochastic, rng_seed=rng_seed)
        self._device.submit_command_buffer(cmd.finish())
        if wait:
            self._device.wait()

    def unpack_to_numpy(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Unpack GPU bit-packed INT4/INT2 buffers back to dense FP32 arrays for verification."""
        vol = self.bundle.volumes[self.volume_index]
        nx, ny, nz = self.dims
        n = nx * ny * nz
        sig_out = self._device.create_buffer(
            size=n * 4, struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source,
        )
        alb_out = self._device.create_buffer(
            size=(n * 3 * 4 if vol.has_albedo_grid else 4), struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source,
        )
        fn = self._mod.unpack_quant_to_dense.write(self.bind_globals)
        cmd = self._device.create_command_encoder()
        fn.dispatch(
            thread_count=spy.uint3(n, 1, 1),
            dst_sigma=sig_out,
            dst_albedo=alb_out,
            dims=spy.uint3(nx, ny, nz),
            bits=int(self.bits),
            has_albedo=1 if vol.has_albedo_grid else 0,
            command_encoder=cmd,
        )
        self._device.submit_command_buffer(cmd.finish())
        self._device.wait()
        s = sig_out.to_numpy().view(np.float32).reshape(nx, ny, nz, 1).copy()
        a = alb_out.to_numpy().view(np.float32).reshape(nx, ny, nz, 3).copy() if vol.has_albedo_grid else None
        return s, a


class QuantizedGradCompressor:
    """Block-scaled unbiased stochastic-rounded INT4 / INT2 gradient compressor & fused Adam updater."""

    def __init__(self, bundle: VolumeBundle, volume_index: int = 0, bits: int = 4) -> None:
        if bits not in (2, 4):
            raise ValueError(f"QuantizedGradCompressor supports bits in (2, 4), got {bits}")
        self.bundle = bundle
        self.volume_index = int(volume_index)
        self.bits = int(bits)
        self._device = bundle.device
        self._mod = spy.Module.load_from_file(self._device, "volpath_sm/quantized_volume.slang")

        vol = bundle.volumes[volume_index]
        self._sig_count = int(vol.num_floats)
        self._alb_count = int(vol.num_albedo_floats) if vol.has_albedo_grid else 0
        self._sig_words, self._sig_scales = self._alloc_packed(self._sig_count)
        self._alb_words, self._alb_scales = self._alloc_packed(max(self._alb_count, 1))
        self._gc_gen: int = -1
        self._fk_comp_sig: FastKernel | None = None
        self._fk_comp_alb: FastKernel | None = None
        self._fk_decomp_sig: FastKernel | None = None
        self._fk_decomp_alb: FastKernel | None = None

    def _alloc_packed(self, count: int) -> tuple[spy.Buffer, spy.Buffer]:
        n_blocks = max((count + 63) // 64, 1)
        words_per_block = 8 if self.bits == 4 else 4
        w_buf = self._device.create_buffer(
            size=n_blocks * words_per_block * 4,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
        )
        s_buf = self._device.create_buffer(
            size=n_blocks * 4,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
        )
        return w_buf, s_buf

    @property
    def grad_compression_ratio(self) -> float:
        fp32_b = (self._sig_count + self._alb_count) * 4
        q_b = int(self._sig_words.size + self._sig_scales.size)
        if self._alb_count > 0:
            q_b += int(self._alb_words.size + self._alb_scales.size)
        return float(fp32_b) / float(max(q_b, 1))

    def _ensure_gc_kernels(self) -> None:
        gen = int(getattr(self.bundle, "_upload_gen", 0))
        if self._fk_comp_sig is not None and self._gc_gen == gen:
            return
        self._fk_comp_sig = FastKernel.from_module(self._device, self._mod, "compress_grad_block_sr", tg=(64, 1, 1))
        self._fk_comp_sig.bind(
            raw_grads=self.bundle.grid_grad_buffer,
            packed_grad_words=self._sig_words,
            grad_block_scales=self._sig_scales,
            offset=int(self.bundle.grid_offset(self.volume_index)),
            count=self._sig_count,
            bits=self.bits,
        )
        self._fk_decomp_sig = FastKernel.from_module(self._device, self._mod, "decompress_grad_block", tg=(64, 1, 1))
        self._fk_decomp_sig.bind(
            packed_grad_words=self._sig_words,
            grad_block_scales=self._sig_scales,
            out_grads=self.bundle.grid_grad_buffer,
            offset=int(self.bundle.grid_offset(self.volume_index)),
            count=self._sig_count,
            bits=self.bits,
        )
        if self._alb_count > 0:
            self._fk_comp_alb = FastKernel.from_module(self._device, self._mod, "compress_grad_block_sr", tg=(64, 1, 1))
            self._fk_comp_alb.bind(
                raw_grads=self.bundle.albedo_grad_buffer,
                packed_grad_words=self._alb_words,
                grad_block_scales=self._alb_scales,
                offset=int(self.bundle.albedo_offset(self.volume_index)),
                count=self._alb_count,
                bits=self.bits,
            )
            self._fk_decomp_alb = FastKernel.from_module(self._device, self._mod, "decompress_grad_block", tg=(64, 1, 1))
            self._fk_decomp_alb.bind(
                packed_grad_words=self._alb_words,
                grad_block_scales=self._alb_scales,
                out_grads=self.bundle.albedo_grad_buffer,
                offset=int(self.bundle.albedo_offset(self.volume_index)),
                count=self._alb_count,
                bits=self.bits,
            )
        self._gc_gen = gen

    def record_compress(self, cmd: spy.CommandEncoder, *, rng_seed: int = 0, zero_raw: bool = True) -> None:
        """Compress FP32 voxel gradients into bit-packed INT4/INT2 with unbiased stochastic rounding."""
        self._ensure_gc_kernels()
        assert self._fk_comp_sig is not None
        ep = self._fk_comp_sig.ep_cur
        ep["rng_seed"] = int(rng_seed) & 0xFFFFFFFF
        ep["zero_raw"] = 1 if zero_raw else 0
        self._fk_comp_sig.dispatch_groups(cmd, (self._sig_count + 63) // 64)
        if self._alb_count > 0 and self._fk_comp_alb is not None:
            ep_a = self._fk_comp_alb.ep_cur
            ep_a["rng_seed"] = (int(rng_seed) + 1_000_003) & 0xFFFFFFFF
            ep_a["zero_raw"] = 1 if zero_raw else 0
            self._fk_comp_alb.dispatch_groups(cmd, (self._alb_count + 63) // 64)

    def record_decompress(self, cmd: spy.CommandEncoder) -> None:
        """Decompress packed INT4/INT2 gradients back into bundle grad buffers (for testing / neural backprop)."""
        self._ensure_gc_kernels()
        assert self._fk_decomp_sig is not None
        self._fk_decomp_sig.dispatch_threads(cmd, self._sig_count)
        if self._alb_count > 0 and self._fk_decomp_alb is not None:
            self._fk_decomp_alb.dispatch_threads(cmd, self._alb_count)

    def record_quant_adam_step(
        self,
        cmd: spy.CommandEncoder,
        optimizer: GPUVolumeOptimizer,
        *,
        rng_seed: int = 0,
        lr_scale: float = 1.0,
        refresh_majorants: bool = True,
    ) -> None:
        """Compress raw grads to INT4/INT2 SR (zeroing raw grads) and run Adam directly from bit-packed grads!"""
        self.record_compress(cmd, rng_seed=rng_seed, zero_raw=True)
        optimizer._check_bundle()
        optimizer.t += 1
        bc1 = 1.0 - optimizer.beta1**optimizer.t
        bc2 = 1.0 - optimizer.beta2**optimizer.t

        m_s, v_s = optimizer._moments["sigma_t"]
        self._mod.adam_step_from_quant_grad.dispatch(
            thread_count=spy.uint3(self._sig_count, 1, 1),
            params=self.bundle.grid_data_buffer,
            packed_grad_words=self._sig_words,
            grad_block_scales=self._sig_scales,
            moment1=m_s,
            moment2=v_s,
            begin=int(self.bundle.grid_offset(self.volume_index)),
            count=self._sig_count,
            bits=self.bits,
            lr=float(optimizer.lr * lr_scale),
            beta1=optimizer.beta1,
            beta2=optimizer.beta2,
            eps=optimizer.eps,
            bias_correction1=bc1,
            bias_correction2=bc2,
            min_value=optimizer.min_value,
            max_value=optimizer.max_value,
            command_encoder=cmd,
        )
        if self._alb_count > 0:
            m_a, v_a = optimizer._moments["albedo"]
            self._mod.adam_step_from_quant_grad.dispatch(
                thread_count=spy.uint3(self._alb_count, 1, 1),
                params=self.bundle.albedo_data_buffer,
                packed_grad_words=self._alb_words,
                grad_block_scales=self._alb_scales,
                moment1=m_a,
                moment2=v_a,
                begin=int(self.bundle.albedo_offset(self.volume_index)),
                count=self._alb_count,
                bits=self.bits,
                lr=float(optimizer.albedo_lr * lr_scale),
                beta1=optimizer.beta1,
                beta2=optimizer.beta2,
                eps=optimizer.eps,
                bias_correction1=bc1,
                bias_correction2=bc2,
                min_value=optimizer.albedo_min,
                max_value=optimizer.albedo_max,
                command_encoder=cmd,
            )
        if refresh_majorants:
            self.bundle.refresh_majorants(cmd, [self.volume_index])
