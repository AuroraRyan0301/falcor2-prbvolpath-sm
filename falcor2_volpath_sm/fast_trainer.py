# SPDX-License-Identifier: Apache-2.0
"""Zero-bubble GPU-resident multi-view Sample Matching trainer for Falcor2.

Eliminates CPU-GPU stalls, redundant primal passes, empty segment zero-fills,
empty probe dispatches, and separate zero_grad buffer clears by recording every
stage of an optimization step into a single Vulkan CommandEncoder using:
  - Analytic AABB-mask pixel pre-culling across all training views
  - Single-pass split-sample cross-paired primal + loss + dL/dI in groupshared memory
  - Register-resident WRS + warp-aggregated compact segment queue
  - Hardware `dispatch_compute_indirect` with operator splitting (Direct NEE vs Suffix)
  - Fused `adam_step_fused_zero` + majorant refresh
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Sequence

import falcor2 as f2
import numpy as np
import slangpy as spy
from falcor2.editor.scene_shader import SceneShaderHelper

from ._fast_dispatch import FastKernel
from .optim import GPUVolumeOptimizer
from .profiler import GPUProfiler
from .quantization import QuantizedVolumeCache
from .volume import HeterogeneousVolume, VolumeBundle

_COMPACT_SEGMENT_BYTES = 96  # 6 x float4
_BATCH_CAMERA_BYTES = 64     # 4 x float4
_ACTIVE_PIXEL_BYTES = 16     # 1 x float4


def _find_coprime_stride(n: int, target: int = 2_654_435_761) -> int:
    if n <= 1:
        return 1
    s = target % n
    if s < 1:
        s = 1
    while math.gcd(s, n) != 1:
        s = (s + 1) % n
        if s == 0:
            s = 1
    return int(s)


def _ray_aabb_hits_batch(
    origins: np.ndarray,
    dirs: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> np.ndarray:
    """Vectorized slab test returning bool mask of rays intersecting [bmin, bmax] with t > 0."""
    inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), 1e30)
    t0 = (bmin[None, :] - origins) * inv_d
    t1 = (bmax[None, :] - origins) * inv_d
    tmin = np.minimum(t0, t1).max(axis=-1)
    tmax = np.maximum(t0, t1).min(axis=-1)
    return (tmax >= np.maximum(tmin, 0.0)) & (tmax > 0.0)


def compute_aabb_active_pixels(
    cameras: Sequence[f2.Camera],
    width: int,
    height: int,
    aabb_min: tuple[float, float, float],
    aabb_max: tuple[float, float, float],
    is_orthographic: bool = False,
    pad_aabb: float = 0.02,
    cull_background: bool = True,
) -> tuple[np.ndarray, int]:
    """Compute exact set of `(view_idx, px, py, weight)` pixels whose pixel frustum
    intersects the volume AABB (testing all 4 pixel corners + center).

    Returns `(active_pixels_struct_array, total_pixel_count)`.
    Pixels outside the returned set have identically zero derivative w.r.t. the volume.
    """
    bmin = np.asarray(aabb_min, dtype=np.float32)
    bmax = np.asarray(aabb_max, dtype=np.float32)
    ext = bmax - bmin
    bmin_p = bmin - pad_aabb * ext
    bmax_p = bmax + pad_aabb * ext

    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32), indexing="xy")
    xs_f = xs.reshape(-1)
    ys_f = ys.reshape(-1)
    n_pix = xs_f.size

    offsets = [(0.5, 0.5), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    chunks = []
    for v_idx, cam in enumerate(cameras):
        cu = cam.calc_uniforms(width, height)
        pos = np.array([cu.position.x, cu.position.y, cu.position.z], dtype=np.float32)
        iu = np.array([cu.image_u.x, cu.image_u.y, cu.image_u.z], dtype=np.float32)
        iv = np.array([cu.image_v.x, cu.image_v.y, cu.image_v.z], dtype=np.float32)
        iw = np.array([cu.image_w.x, cu.image_w.y, cu.image_w.z], dtype=np.float32)

        if not cull_background:
            mask = np.ones(n_pix, dtype=bool)
        else:
            mask = np.zeros(n_pix, dtype=bool)
            for ox, oy in offsets:
                u = (xs_f + ox) / float(width)
                v = 1.0 - (ys_f + oy) / float(height)
                ndc_x = u * 2.0 - 1.0
                ndc_y = v * 2.0 - 1.0
                if is_orthographic:
                    orig = pos[None, :] + ndc_x[:, None] * iu[None, :] + ndc_y[:, None] * iv[None, :]
                    d = iw / max(float(np.linalg.norm(iw)), 1e-12)
                    dirs = np.broadcast_to(d[None, :], orig.shape)
                else:
                    orig = np.broadcast_to(pos[None, :], (n_pix, 3))
                    dirs = ndc_x[:, None] * iu[None, :] + ndc_y[:, None] * iv[None, :] + iw[None, :]
                    dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)
                mask |= _ray_aabb_hits_batch(orig, dirs, bmin_p, bmax_p)

        hit_ids = np.flatnonzero(mask)
        if hit_ids.size > 0:
            arr = np.empty(hit_ids.size, dtype=[("view_idx", "<u4"), ("px", "<u4"), ("py", "<u4"), ("weight", "<f4")])
            arr["view_idx"] = v_idx
            arr["px"] = xs_f[hit_ids].astype(np.uint32)
            arr["py"] = ys_f[hit_ids].astype(np.uint32)
            arr["weight"] = 1.0
            chunks.append(arr)

    total_pixels = len(cameras) * width * height
    if not chunks:
        # Fallback to all pixels if AABB is outside all cameras
        return compute_aabb_active_pixels(cameras, width, height, aabb_min, aabb_max, is_orthographic, cull_background=False)
    return np.concatenate(chunks, axis=0), total_pixels


def pack_batch_cameras(
    cameras: Sequence[f2.Camera],
    width: int,
    height: int,
    is_orthographic: bool = False,
) -> np.ndarray:
    """Pack Falcor2 cameras into 64-byte aligned `BatchCamera` structured array."""
    dtype = np.dtype(
        [
            ("pos", "<f4", 3), ("width", "<u4"),
            ("iu", "<f4", 3),  ("height", "<u4"),
            ("iv", "<f4", 3),  ("is_ortho", "<u4"),
            ("iw", "<f4", 3),  ("target_offset", "<u4"),
        ]
    )
    assert dtype.itemsize == _BATCH_CAMERA_BYTES
    out = np.empty(len(cameras), dtype=dtype)
    for i, cam in enumerate(cameras):
        cu = cam.calc_uniforms(width, height)
        out[i]["pos"] = (cu.position.x, cu.position.y, cu.position.z)
        out[i]["width"] = width
        out[i]["iu"] = (cu.image_u.x, cu.image_u.y, cu.image_u.z)
        out[i]["height"] = height
        out[i]["iv"] = (cu.image_v.x, cu.image_v.y, cu.image_v.z)
        out[i]["is_ortho"] = 1 if is_orthographic else 0
        out[i]["iw"] = (cu.image_w.x, cu.image_w.y, cu.image_w.z)
        out[i]["target_offset"] = i * width * height
    return out


@dataclass
class FastTrainerConfig:
    batch_pixels: int = 8192
    spp_half: int = 2               # Total lanes per pixel = 2 * spp_half (must divide 64)
    max_depth: int = 6
    rr_depth: int = 5
    rr_max_survival: float = 0.99
    gradient_samples_per_segment: int = 4
    segment_slots: int = 1          # 1 = linear register-reservoir (fastest!), >1 = quad
    quad_probes: int = 1
    use_nee: bool = True
    loss_type: Literal["l2", "clamped_half_l2", "relative_l2", "huber"] = "l2"
    loss_clamp: float = 0.0
    lambda_var: float = 0.0         # DiffVar-SM variance penalty weight
    cull_background: bool = True
    use_morton_sort: bool = False         # Optional 1-pass GPU Morton ray-coherence sort (best for out-of-L2 256^3+ grids)
    is_orthographic: bool = False
    ema_beta: float = 0.85
    max_compact_records_factor: int = 16  # Eager quad cap; overflow smoothly falls back to unbiased tail reservoir!
    estimator: Literal["sm", "drt"] = "sm"  # "sm" = Sample Matching (Yu 2026), "drt" = Official DRT (Nimier-David 2022)
    restir_candidates: int = 1      # 1 = standard NEE, 4 or 8 = Differentiable Volumetric ReSTIR
    restir_use_cache: bool = False  # True = enable world-space 3D spatiotemporal reservoir cache
    restir_grid_res: int = 16
    use_mcmc: bool = False          # True = GPU persistent Kelemen Metropolis-Hastings pixel sampler
    mcmc_p_large: float = 0.25      # Large-step uniform jump probability
    mcmc_err_weight: float = 1.0    # Target density weight on live EMA pixel MSE
    mcmc_edge_weight: float = 0.25  # Target density weight on static target edge magnitude
    mcmc_floor: float = 1e-4        # Positive density floor (guarantees ergodicity & low variance)
    grad_domain_weight: float = 0.0 # Correlated shift-mapped image gradient-domain loss weight
    laplace_alpha: float = 0.0      # 3D Screened-Laplacian voxel gradient preconditioner (0..0.5)
    volume_quant_bits: int = 0      # 0 = FP32, 4 = bit-packed INT4, 2 = bit-packed INT2


_LOSS_TYPE_MAP = {
    "l2": 0,
    "clamped_half_l2": 1,
    "relative_l2": 2,
    "huber": 3,
}


class FastVolpathTrainer:
    """Zero-bubble GPU-resident inverse volume trainer backed by `fast_pipeline.slang`."""

    def __init__(
        self,
        device: spy.Device,
        scene: f2.Scene,
        cameras: Sequence[f2.Camera],
        targets: Sequence[np.ndarray],
        volumes: VolumeBundle,
        config: FastTrainerConfig | None = None,
        profiler: GPUProfiler | None = None,
    ) -> None:
        self._device = device
        self.scene = scene
        self.volumes = volumes
        self.config = config or FastTrainerConfig()
        self.profiler = profiler

        spp_total = 2 * int(self.config.spp_half)
        if spp_total <= 0 or 64 % spp_total != 0:
            raise ValueError(f"2 * spp_half ({spp_total}) must divide 64")

        self.num_views = len(cameras)
        h, w = int(targets[0].shape[0]), int(targets[0].shape[1])
        self.width = w
        self.height = h

        # Upload all cameras & target images ONCE to GPU
        cam_arr = pack_batch_cameras(cameras, w, h, is_orthographic=self.config.is_orthographic)
        self._cameras_buf = device.create_buffer(
            size=cam_arr.nbytes,
            struct_size=_BATCH_CAMERA_BYTES,
            usage=spy.BufferUsage.shader_resource,
            data=cam_arr.view(np.uint8),
        )

        tgt_rgba = np.zeros((self.num_views, h, w, 4), dtype=np.float32)
        for i, t in enumerate(targets):
            arr = np.asarray(t, dtype=np.float32)
            tgt_rgba[i, ..., :3] = arr[..., :3]
        self._targets_buf = device.create_buffer(
            size=tgt_rgba.nbytes,
            struct_size=16,
            usage=spy.BufferUsage.shader_resource,
            data=tgt_rgba.reshape(-1),
        )

        # Compute exact AABB-culled active pixel pool
        vol0 = volumes.volumes[0]
        active_arr, total_pix = compute_aabb_active_pixels(
            cameras, w, h, vol0.aabb_min, vol0.aabb_max,
            is_orthographic=self.config.is_orthographic,
            cull_background=self.config.cull_background,
        )
        self.active_pixel_count = int(active_arr.shape[0])
        self.total_pixel_count = int(total_pix)
        self.cull_ratio = 1.0 - (self.active_pixel_count / max(self.total_pixel_count, 1))
        self._stride = _find_coprime_stride(self.active_pixel_count)
        self._active_pixels_host = active_arr

        self._active_pixels_buf = device.create_buffer(
            size=active_arr.nbytes,
            struct_size=_ACTIVE_PIXEL_BYTES,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            data=active_arr.view(np.uint8),
        )
        self._pixel_ema_buf = device.create_buffer(
            size=self.active_pixel_count * 4,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
            data=np.zeros(self.active_pixel_count, dtype=np.float32),
        )
        # Precompute static image edge magnitude ||grad_xy(target)||^2 & (view,y,x) -> active_idx LUT
        edge_prior = np.zeros(self.active_pixel_count, dtype=np.float32)
        view_lut = np.full((self.num_views, h, w), -1, dtype=np.int32)
        view_lut[active_arr["view_idx"], active_arr["py"], active_arr["px"]] = np.arange(
            self.active_pixel_count, dtype=np.int32
        )
        for vi in range(self.num_views):
            im = tgt_rgba[vi, ..., :3]
            if self.config.loss_clamp > 0.0:
                im = np.clip(im, 0.0, self.config.loss_clamp)
            gx = np.zeros_like(im)
            gy = np.zeros_like(im)
            gx[:, :-1, :] = im[:, 1:, :] - im[:, :-1, :]
            gy[:-1, :, :] = im[1:, :, :] - im[:-1, :, :]
            emag = np.mean(gx * gx + gy * gy, axis=-1).astype(np.float32)
            sel = active_arr["view_idx"] == vi
            if np.any(sel):
                edge_prior[sel] = emag[active_arr["py"][sel], active_arr["px"][sel]]

        self._pixel_edge_buf = device.create_buffer(
            size=self.active_pixel_count * 4,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource,
            data=edge_prior,
        )
        self._view_xy_lut_buf = device.create_buffer(
            size=view_lut.nbytes,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource,
            data=view_lut.reshape(-1),
        )
        self._mcmc_norm_buf = device.create_buffer(
            size=16,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source,
            data=np.zeros(4, dtype=np.float32),
        )
        self._media_tools_mod = spy.Module.load_from_file(device, "volpath_sm/media_tools.slang")
        self._laplace_scratch_sig: spy.Buffer | None = None
        self._laplace_scratch_alb: spy.Buffer | None = None
        self._laplace_fks: dict[Any, Any] = {}
        self._buf_gen: int = 0
        self._util_fks: dict[str, FastKernel] | None = None
        self._util_bound_gen: int = -1

        # Allocate reusable scratch buffers sized for config.batch_pixels
        self._alloc_batch_buffers(self.config.batch_pixels, self.config.spp_half)

        # Shader compilation & specialization caches
        self._scene_shader = SceneShaderHelper(device)
        self._light_sampler = f2.PowerLightSampler()
        if self.config.estimator not in ("sm", "drt"):
            raise ValueError(f"Unsupported estimator: {self.config.estimator!r} (expected 'sm' or 'drt')")
        shader_rel = "volpath_sm/fast_pipeline_drt.slang" if self.config.estimator == "drt" else "volpath_sm/fast_pipeline.slang"
        self._base_module = spy.Module.load_from_file(device, shader_rel)
        self._kernel_cache: dict[Any, dict[str, Any]] = {}
        self._kernel_cache_key: Any = None
        self._active_bundle_fks: dict[str, Any] | None = None
        self._has_geom: bool = False
        self._step_idx: int = 0
        self._quant_caches: dict[int, QuantizedVolumeCache] = {}
        self._active_quant_cache: QuantizedVolumeCache | None = None
        if self.config.volume_quant_bits in (2, 4):
            self.set_volume_quant_bits(self.config.volume_quant_bits)

    def _alloc_batch_buffers(self, batch_pixels: int, spp_half: int) -> None:
        dev = self._device
        num_lanes = int(batch_pixels) * 2 * int(spp_half)
        self._batch_pixels_cap = int(batch_pixels)
        self._num_lanes_cap = num_lanes
        self._buf_gen += 1

        self._explicit_batch_buf = dev.create_buffer(
            size=batch_pixels * _ACTIVE_PIXEL_BYTES,
            struct_size=_ACTIVE_PIXEL_BYTES,
            usage=(
                spy.BufferUsage.shader_resource
                | spy.BufferUsage.unordered_access
                | spy.BufferUsage.copy_destination
                | spy.BufferUsage.copy_source
            ),
            data=np.zeros(batch_pixels * 4, dtype=np.uint32),
        )
        self._explicit_active_idx_buf = dev.create_buffer(
            size=batch_pixels * 4,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source,
            data=np.zeros(batch_pixels, dtype=np.uint32),
        )
        rng_m = np.random.default_rng(1337)
        mcmc_init = np.empty(
            batch_pixels,
            dtype=[("active_idx", "<u4"), ("energy", "<f4"), ("rng_state", "<u4"), ("_pad", "<u4")],
        )
        mcmc_init["active_idx"] = rng_m.integers(0, max(self.active_pixel_count, 1), size=batch_pixels, dtype=np.uint32)
        mcmc_init["energy"] = np.float32(self.config.mcmc_floor)
        mcmc_init["rng_state"] = rng_m.integers(1, 0xFFFFFFFF, size=batch_pixels, dtype=np.uint32)
        mcmc_init["_pad"] = 0
        self._mcmc_states_buf = dev.create_buffer(
            size=mcmc_init.nbytes,
            struct_size=16,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
            data=mcmc_init.view(np.uint8),
        )
        self._resolved_batch_buf = dev.create_buffer(
            size=batch_pixels * _ACTIVE_PIXEL_BYTES,
            struct_size=_ACTIVE_PIXEL_BYTES,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        )
        self._lane_radiance_buf = dev.create_buffer(
            size=num_lanes * 16,
            struct_size=16,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        )
        self._lane_adj_buf = dev.create_buffer(
            size=num_lanes * 16,
            struct_size=16,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        )
        use_dv = self.config.lambda_var > 0.0
        indep_n = num_lanes if use_dv else 1
        self._lane_L_indep_buf = dev.create_buffer(
            size=indep_n * 16,
            struct_size=16,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        )

        # Compact segment queue: generous cap (actual active segments << num_lanes * slots)
        slots_cap = max(1, min(self.config.segment_slots, self.config.max_compact_records_factor))
        self._max_compact_records = max(num_lanes * slots_cap, 4096)
        self._compact_records_buf = dev.create_buffer(
            size=self._max_compact_records * _COMPACT_SEGMENT_BYTES,
            struct_size=_COMPACT_SEGMENT_BYTES,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        )
        q_n = self._max_compact_records if use_dv else 1
        self._compact_quad_trans_buf = dev.create_buffer(
            size=q_n * 16,
            struct_size=16,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        )
        self._compact_quad_scatt_buf = dev.create_buffer(
            size=q_n * 16,
            struct_size=16,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        )
        if self.config.estimator == "drt":
            nee_cache_n = self._max_compact_records
        elif use_dv:
            nee_cache_n = self._max_compact_records * max(self.config.quad_probes, 1)
        else:
            nee_cache_n = 1
        self._probe_nee_cache_buf = dev.create_buffer(
            size=nee_cache_n * 16,
            struct_size=16,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        )

        self._seg_counter_buf = dev.create_buffer(
            size=16,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
            data=np.zeros(4, dtype=np.uint32),
        )
        self._indirect_args_buf = dev.create_buffer(
            size=24,  # Two uint3 DispatchIndirectArgs (direct @ 0, suffix @ 12)
            struct_size=4,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.indirect_argument
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
            ),
            data=np.zeros(6, dtype=np.uint32),
        )
        self._loss_accum_buf = dev.create_buffer(
            size=16,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source,
            data=np.zeros(4, dtype=np.float32),
        )
        # Double-buffered world-space 3D light reservoirs for Differentiable Volumetric ReSTIR
        use_restir = self.config.restir_candidates > 1
        r_res = int(self.config.restir_grid_res) if (use_restir and self.config.restir_use_cache) else 1
        r_count = max(r_res ** 3, 1)
        zeros_r = np.zeros(r_count * 16, dtype=np.uint32)
        self._restir_bufs = [
            dev.create_buffer(
                size=r_count * 64,
                struct_size=64,
                usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                data=zeros_r,
            ),
            dev.create_buffer(
                size=r_count * 64,
                struct_size=64,
                usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                data=zeros_r,
            ),
        ]
        self._restir_claims_buf = dev.create_buffer(
            size=r_count * 4,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access,
            data=np.zeros(r_count, dtype=np.uint32),
        )
        self._sorted_batch_buf = dev.create_buffer(
            size=max(batch_pixels, 1) * _ACTIVE_PIXEL_BYTES,
            struct_size=_ACTIVE_PIXEL_BYTES,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
        )
        self._sorted_active_idx_buf = dev.create_buffer(
            size=max(batch_pixels, 1) * 4,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            data=np.zeros(max(batch_pixels, 1), dtype=np.uint32),
        )
        self._morton_keys_buf = dev.create_buffer(
            size=max(batch_pixels, 1) * 4,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
        )
        self._morton_counts_buf = dev.create_buffer(
            size=2048 * 4,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            data=np.zeros(2048, dtype=np.uint32),
        )
        self._morton_offsets_buf = dev.create_buffer(
            size=2048 * 4,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            data=np.zeros(2048, dtype=np.uint32),
        )
        self._restir_parity = 0

    def _has_scene_geometry(self) -> bool:
        try:
            return len(self.scene.geometry_instances) > 0
        except Exception:
            return False

    def _bind_light_sampler(self, cursor: Any) -> None:
        cursor["light_sampler"] = self._light_sampler

    def _bind_quant_globals(self, cursor: Any) -> None:
        if self._active_quant_cache is not None:
            self._active_quant_cache.bind_globals(cursor)

    def set_volume_quant_bits(self, bits: int) -> QuantizedVolumeCache | None:
        """Switch active tracing volume precision (0=FP32, 2=INT2, 4=INT4) with cached pipelines."""
        bits = int(bits)
        if bits not in (0, 2, 4):
            raise ValueError(f"volume_quant_bits must be 0, 2, or 4, got {bits}")
        self.config.volume_quant_bits = bits
        if bits == 0:
            self._active_quant_cache = None
            return None
        if bits not in self._quant_caches:
            self._quant_caches[bits] = QuantizedVolumeCache(self.volumes, volume_index=0, bits=bits)
        self._active_quant_cache = self._quant_caches[bits]
        return self._active_quant_cache

    def warmup_precisions(self, bits_list: Sequence[int] = (0,)) -> None:
        """Pre-compile and warm up GPU pipelines for each requested precision mode (0, 2, 4)."""
        saved = self.config.volume_quant_bits
        for b in bits_list:
            self.set_volume_quant_bits(int(b))
            cmd = self._device.create_command_encoder()
            if int(b) != 0:
                self.record_pack_quant(cmd, stochastic=False, rng_seed=0)
            self.record_backward_step(cmd, seed=0, alt_seed=1, step_idx=0, batch_pixels=min(64, self.config.batch_pixels))
            self._device.submit_command_buffer(cmd.finish())
        self._device.wait()
        self.volumes.zero_grad()
        self.set_volume_quant_bits(saved)

    def record_pack_quant(self, cmd: spy.CommandEncoder, *, stochastic: bool = True, rng_seed: int = 0) -> None:
        """Repack current FP32 volume into active INT2/INT4 bit-packed cache inside `cmd`."""
        if self._active_quant_cache is not None:
            self._active_quant_cache.record_pack(cmd, stochastic=stochastic, rng_seed=rng_seed)

    def _prepare_kernels(self) -> None:
        self._light_sampler.update(self.scene)
        has_geom = self._has_scene_geometry()
        has_adaptive = self.volumes.has_adaptive
        has_albedo = self.volumes.has_albedo_grid
        has_dense_maj = self.volumes.has_dense_majorant_grid
        enable_diffvar = self.config.lambda_var > 0.0
        enable_restir = self.config.restir_candidates > 1
        vol_qbits = int(self.config.volume_quant_bits) if (not has_adaptive and self._active_quant_cache is not None) else 0

        module, requirements = self._scene_shader.prepare(self.scene, self._base_module)
        cache_key = (
            id(module),
            self._light_sampler.slang_type_name,
            self._light_sampler.shader_generation,
            requirements,
            has_geom,
            has_adaptive,
            has_albedo,
            has_dense_maj,
            enable_diffvar,
            enable_restir,
            vol_qbits,
        )
        if cache_key == self._kernel_cache_key and self._active_bundle_fks is not None:
            return
        if cache_key in self._kernel_cache:
            self._active_bundle_fks = self._kernel_cache[cache_key]
            self._has_geom = has_geom
            self._kernel_cache_key = cache_key
            return

        prelude = (
            self._light_sampler.shader_specialization_source
            + f"export struct LightSampler : ILightSampler = {self._light_sampler.slang_type_name};\n"
        )
        constants = {
            "HAS_SCENE_GEOMETRY": bool(has_geom),
            "HAS_ADAPTIVE_MEDIA": bool(has_adaptive),
            "HAS_ALBEDO_GRIDS": bool(has_albedo),
            "HAS_DENSE_MAJORANT_GRIDS": bool(has_dense_maj),
            "ENABLE_DIFFVAR": bool(enable_diffvar),
            "ENABLE_RESTIR": bool(enable_restir),
            "USE_QUANT_VOLUME": bool(vol_qbits != 0),
            "USE_QUANT_INT2": bool(vol_qbits == 2),
        }
        type_conformances = list(requirements.type_conformances)
        if not any(tc.interface_name == "IMaterial" for tc in type_conformances):
            type_conformances.append(spy.TypeConformance("IMaterial", "InvalidMaterial", 0))

        # Build specialized ComputePipelines + persistent Root ShaderObjects (ZERO per-step reflection!)
        spec_lines = ["import falcor2.render;", prelude]
        for k, v in constants.items():
            spec_lines.append(f"export static const bool {k} = {'true' if v else 'false'};")
        spec_src = "\n".join(spec_lines) + "\n"
        spec_name = f"fast_spec_{abs(hash(cache_key)) & 0xFFFFFFFF:08x}"
        sess = module.session
        spec_mod = sess.load_module_from_source(spec_name, spec_src)

        def _link_fk(ep_name: str, tg: tuple[int, int, int]) -> FastKernel:
            prog = self._device.link_program(
                [module.device_module, spec_mod],
                [module.device_module.entry_point(ep_name, type_conformances)],
            )
            pipe = self._device.create_compute_pipeline(prog)
            return FastKernel(self._device, prog, pipe, tg=tg)

        def _link_fk_pair(ep_name: str, tg: tuple[int, int, int]) -> tuple[FastKernel, FastKernel]:
            prog = self._device.link_program(
                [module.device_module, spec_mod],
                [module.device_module.entry_point(ep_name, type_conformances)],
            )
            pipe = self._device.create_compute_pipeline(prog)
            return FastKernel(self._device, prog, pipe, tg=tg), FastKernel(self._device, prog, pipe, tg=tg)

        # Compile non-scene utility kernels ONCE across all precision modes
        if self._util_fks is None:
            self._util_fks = {
                "clear": _link_fk("clear_step_counters", (1, 1, 1)),
                "reduce_mcmc": _link_fk("reduce_mcmc_energy", (64, 1, 1)),
                "mcmc_step": _link_fk("mcmc_step_pixels", (64, 1, 1)),
                "prep_indirect": _link_fk("prepare_indirect_args", (1, 1, 1)),
                "morton_count": _link_fk("morton_count_buckets", (64, 1, 1)),
                "morton_prefix": _link_fk("morton_prefix_sum_2048", (256, 1, 1)),
                "morton_scatter": _link_fk("morton_scatter_items", (64, 1, 1)),
            }
            self._util_bound_gen = -1

        primal_fk = _link_fk("fused_batch_primal_loss", (64, 1, 1))
        replay_fk = _link_fk("fused_adjoint_replay_compact", (64, 1, 1))
        probes_direct_fks = _link_fk_pair("fused_probes_direct_indirect", (64, 1, 1))
        probes_suffix_fks = _link_fk_pair("fused_probes_suffix_indirect", (64, 1, 1))

        bundle_fks = {
            "primal": primal_fk,
            "replay": replay_fk,
            "probes_direct": probes_direct_fks,
            "probes_suffix": probes_suffix_fks,
            "bound_sig": None,
            "last_exp_id": -1,
            "last_exp_idx_id": -1,
        }
        self._kernel_cache[cache_key] = bundle_fks
        self._active_bundle_fks = bundle_fks
        self._has_geom = has_geom
        self._kernel_cache_key = cache_key

    def _ensure_static_bindings(self) -> None:
        assert self._util_fks is not None and self._active_bundle_fks is not None
        if self._util_bound_gen != self._buf_gen:
            self._util_fks["clear"].bind(
                seg_counter=self._seg_counter_buf,
                loss_accum=self._loss_accum_buf,
                mcmc_norm=self._mcmc_norm_buf,
            )
            self._util_fks["reduce_mcmc"].bind(
                pixel_ema_error=self._pixel_ema_buf,
                pixel_edge_prior=self._pixel_edge_buf,
                mcmc_norm=self._mcmc_norm_buf,
            )
            self._util_fks["mcmc_step"].bind(
                active_pixels=self._active_pixels_buf,
                pixel_ema_error=self._pixel_ema_buf,
                pixel_edge_prior=self._pixel_edge_buf,
                view_xy_to_active=self._view_xy_lut_buf,
                mcmc_norm=self._mcmc_norm_buf,
                mcmc_states=self._mcmc_states_buf,
                explicit_batch_pixels=self._explicit_batch_buf,
                explicit_active_indices=self._explicit_active_idx_buf,
            )
            self._util_fks["prep_indirect"].bind(
                seg_counter=self._seg_counter_buf,
                indirect_args=self._indirect_args_buf,
                max_compact_records=int(self._max_compact_records),
                n_probes=int(self.config.gradient_samples_per_segment),
                q_probes=int(self.config.quad_probes),
            )
            self._util_fks["morton_count"].bind(
                active_pixels=self._active_pixels_buf,
                src_explicit_pixels=self._explicit_batch_buf,
                item_keys=self._morton_keys_buf,
                bucket_counts=self._morton_counts_buf,
            )
            self._util_fks["morton_prefix"].bind(
                bucket_counts=self._morton_counts_buf,
                bucket_offsets=self._morton_offsets_buf,
            )
            self._util_fks["morton_scatter"].bind(
                active_pixels=self._active_pixels_buf,
                src_explicit_pixels=self._explicit_batch_buf,
                src_explicit_indices=self._explicit_active_idx_buf,
                item_keys=self._morton_keys_buf,
                bucket_offsets=self._morton_offsets_buf,
                dst_sorted_pixels=self._sorted_batch_buf,
                dst_sorted_indices=self._sorted_active_idx_buf,
            )
            self._util_bound_gen = self._buf_gen

        vol_gen = int(getattr(self.volumes, "_upload_gen", 0))
        q_id = id(self._active_quant_cache) if (self._active_quant_cache is not None and self.config.volume_quant_bits != 0) else 0
        sig = (self._buf_gen, vol_gen, q_id)
        fks = self._active_bundle_fks
        if fks["bound_sig"] == sig:
            return

        media = self.volumes.media_binding()

        def _bind_scene_and_quant(fk: FastKernel) -> None:
            rc = fk.root_cur
            self._scene_shader.bind_scene(rc)
            self._bind_light_sampler(rc)
            if q_id != 0 and self._active_quant_cache is not None:
                self._active_quant_cache.bind_globals(rc)

        # Primal + Loss
        pfk: FastKernel = fks["primal"]
        _bind_scene_and_quant(pfk)
        pfk.bind(
            media=media,
            cameras=self._cameras_buf,
            targets=self._targets_buf,
            active_pixels=self._active_pixels_buf,
            explicit_batch_pixels=self._explicit_batch_buf,
            explicit_active_indices=self._explicit_active_idx_buf,
            resolved_batch_pixels=self._resolved_batch_buf,
            lane_radiance=self._lane_radiance_buf,
            lane_adj=self._lane_adj_buf,
            lane_L_indep=self._lane_L_indep_buf,
            pixel_ema_error=self._pixel_ema_buf,
            loss_accum=self._loss_accum_buf,
        )
        fks["last_exp_id"] = id(self._explicit_batch_buf)
        fks["last_exp_idx_id"] = id(self._explicit_active_idx_buf)

        # Adjoint Replay + Compact
        rfk: FastKernel = fks["replay"]
        _bind_scene_and_quant(rfk)
        rfk.bind(
            media=media,
            cameras=self._cameras_buf,
            resolved_batch_pixels=self._resolved_batch_buf,
            lane_radiance=self._lane_radiance_buf,
            lane_adj=self._lane_adj_buf,
            lane_L_indep=self._lane_L_indep_buf,
            compact_records=self._compact_records_buf,
            compact_quad_trans=self._compact_quad_trans_buf,
            compact_quad_scatt=self._compact_quad_scatt_buf,
            seg_counter=self._seg_counter_buf,
        )

        # Indirect Probes (2 parity slots: read/write ReSTIR ping-pong pre-bound!)
        for parity in (0, 1):
            for fk in (fks["probes_direct"][parity], fks["probes_suffix"][parity]):
                _bind_scene_and_quant(fk)
                fk.bind_root(
                    g_probe_media=media,
                    g_probe_records=self._compact_records_buf,
                    g_probe_counters=self._seg_counter_buf,
                    g_probe_quad_trans=self._compact_quad_trans_buf,
                    g_probe_quad_scatt=self._compact_quad_scatt_buf,
                    g_probe_nee_cache=self._probe_nee_cache_buf,
                    g_restir_read=self._restir_bufs[parity],
                    g_restir_write=self._restir_bufs[1 - parity],
                    g_restir_claims=self._restir_claims_buf,
                )

        fks["bound_sig"] = sig

    def _make_settings_dict(
        self,
        *,
        seed: int,
        alt_seed: int,
        step_idx: int,
        batch_pixels: int,
        sampling_mode: int = 0,
        loss_scale: float | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        if loss_scale is None:
            loss_scale = float(self.active_pixel_count) / float(max(self.total_pixel_count, 1))
        return {
            "batch_pixels": int(batch_pixels),
            "spp_half": int(cfg.spp_half),
            "num_lanes": int(batch_pixels * 2 * cfg.spp_half),
            "active_pixel_count": int(self.active_pixel_count),
            "seed": int(seed) & 0xFFFFFFFF,
            "alt_seed": int(alt_seed) & 0xFFFFFFFF,
            "step_idx": int(step_idx) & 0xFFFFFFFF,
            "stride": int(self._stride),
            "max_depth": int(cfg.max_depth),
            "rr_depth": int(cfg.rr_depth),
            "gradient_samples_per_segment": int(cfg.gradient_samples_per_segment),
            "segment_slots": int(cfg.segment_slots),
            "volume_count": int(self.volumes.volume_count),
            "has_scene_geometry": 1 if self._has_geom else 0,
            "use_nee": 1 if cfg.use_nee else 0,
            "rr_max_survival": float(cfg.rr_max_survival),
            "max_compact_records": int(self._max_compact_records),
            "loss_type": _LOSS_TYPE_MAP[cfg.loss_type],
            "loss_clamp": float(cfg.loss_clamp),
            "loss_scale": float(loss_scale),
            "sampling_mode": int(sampling_mode),
            "quad_probes": int(cfg.quad_probes),
            "lambda_var": float(cfg.lambda_var),
            "ema_beta": float(cfg.ema_beta),
            "restir_candidates": int(cfg.restir_candidates),
            "restir_use_cache": 1 if cfg.restir_use_cache else 0,
            "restir_grid_res": int(cfg.restir_grid_res),
            "grad_domain_weight": float(cfg.grad_domain_weight),
            "mcmc_p_large": float(cfg.mcmc_p_large),
            "mcmc_err_weight": float(cfg.mcmc_err_weight),
            "mcmc_edge_weight": float(cfg.mcmc_edge_weight),
            "mcmc_floor": float(cfg.mcmc_floor),
            "view_width": int(self.width),
            "view_height": int(self.height),
            "gd_axis": int(step_idx & 1),
            "_pad_mcmc": 0,
        }

    def record_backward_step(
        self,
        cmd: spy.CommandEncoder,
        *,
        seed: int | None = None,
        alt_seed: int | None = None,
        step_idx: int | None = None,
        batch_pixels: int | None = None,
        explicit_batch_buf: spy.Buffer | None = None,
        loss_scale: float | None = None,
    ) -> None:
        """Record primal + loss + compact replay + indirect direct/suffix probes into `cmd`."""
        self._prepare_kernels()
        if step_idx is None:
            step_idx = self._step_idx
            self._step_idx += 1
        if seed is None:
            seed = (step_idx * 1_664_525 + 1_013_904_223) & 0xFFFFFFFF
        if alt_seed is None:
            alt_seed = (seed ^ 0x517CC1B7) & 0xFFFFFFFF
        bp = int(batch_pixels if batch_pixels is not None else self.config.batch_pixels)
        if bp > self._batch_pixels_cap:
            self._alloc_batch_buffers(bp, self.config.spp_half)

        self._ensure_static_bindings()
        assert self._util_fks is not None and self._active_bundle_fks is not None
        ufks = self._util_fks
        fks = self._active_bundle_fks

        use_gpu_sampler = (explicit_batch_buf is None) and (self.config.use_mcmc or self.config.grad_domain_weight > 0.0)
        do_morton = (explicit_batch_buf is None) and bool(self.config.use_morton_sort)
        sampling_mode = 1 if (explicit_batch_buf is not None or use_gpu_sampler or do_morton) else 0
        if explicit_batch_buf is not None:
            exp_buf = explicit_batch_buf
            exp_idx_buf = self._explicit_active_idx_buf
        elif do_morton:
            exp_buf = self._sorted_batch_buf
            exp_idx_buf = self._sorted_active_idx_buf
        else:
            exp_buf = self._explicit_batch_buf
            exp_idx_buf = self._explicit_active_idx_buf

        settings = self._make_settings_dict(
            seed=seed, alt_seed=alt_seed, step_idx=step_idx,
            batch_pixels=bp, sampling_mode=sampling_mode, loss_scale=loss_scale,
        )
        num_lanes = settings["num_lanes"]
        prof = self.profiler

        # 0. Clear counters
        ufks["clear"].dispatch_groups(cmd, 1)

        # 0b. GPU Persistent MCMC / Paired Gradient-Domain Sampler (zero CPU sync!)
        if use_gpu_sampler:
            if self.config.use_mcmc:
                fk_rm = ufks["reduce_mcmc"]
                fk_rm.ep_cur["settings"] = settings
                fk_rm.dispatch_threads(cmd, self.active_pixel_count)
            n_chains = (bp // 2) if self.config.grad_domain_weight > 0.0 else bp
            fk_ms = ufks["mcmc_step"]
            fk_ms.ep_cur["settings"] = settings
            fk_ms.ep_cur["use_mcmc_mh"] = 1 if self.config.use_mcmc else 0
            fk_ms.dispatch_threads(cmd, max(n_chains, 1))

        # 0c. 1-Pass GPU Morton (view_idx, 4x4 tile) Ray-Coherence Bucket Sort
        if do_morton:
            is_paired_gd = 1 if (use_gpu_sampler and self.config.grad_domain_weight > 0.0) else 0
            src_from_exp = 1 if use_gpu_sampler else 0
            n_items = (bp // 2) if is_paired_gd else bp
            fk_mc = ufks["morton_count"]
            fk_mc.ep_cur["settings"] = settings
            fk_mc.ep_cur["src_from_explicit"] = src_from_exp
            fk_mc.ep_cur["is_paired_gd"] = is_paired_gd
            fk_mc.dispatch_threads(cmd, max(n_items, 1))
            ufks["morton_prefix"].dispatch_groups(cmd, 1)
            fk_ms2 = ufks["morton_scatter"]
            fk_ms2.ep_cur["settings"] = settings
            fk_ms2.ep_cur["src_from_explicit"] = src_from_exp
            fk_ms2.ep_cur["is_paired_gd"] = is_paired_gd
            fk_ms2.dispatch_threads(cmd, max(n_items, 1))

        # 1. Fused Split-Sample Primal + Loss + dL/dI
        h1 = prof.begin_range(cmd, "1_fused_primal_loss") if prof else -1
        pfk: FastKernel = fks["primal"]
        pfk.ep_cur["settings"] = settings
        exp_id = id(exp_buf)
        if exp_id != fks["last_exp_id"]:
            pfk.ep_cur["explicit_batch_pixels"] = exp_buf
            fks["last_exp_id"] = exp_id
        exp_idx_id = id(exp_idx_buf)
        if exp_idx_id != fks["last_exp_idx_id"]:
            pfk.ep_cur["explicit_active_indices"] = exp_idx_buf
            fks["last_exp_idx_id"] = exp_idx_id
        pfk.dispatch_threads(cmd, num_lanes)
        if prof:
            prof.end_range(cmd, h1)

        # 2. Compact Adjoint Replay + Register Reservoir + Warp-Aggregated Append
        h2 = prof.begin_range(cmd, "2_replay_compact") if prof else -1
        rfk: FastKernel = fks["replay"]
        rfk.ep_cur["settings"] = settings
        rfk.dispatch_threads(cmd, num_lanes)
        if prof:
            prof.end_range(cmd, h2)

        # 3. Prepare hardware DispatchIndirectArgs
        ufks["prep_indirect"].dispatch_groups(cmd, 1)
        cmd.set_buffer_state(self._indirect_args_buf, spy.ResourceState.indirect_argument)

        parity = self._restir_parity & 1
        # 4A. Indirect Direct NEE + Transmittance Probes
        h3 = prof.begin_range(cmd, "3_probes_direct_ind") if prof else -1
        dfk: FastKernel = fks["probes_direct"][parity]
        dfk.root_cur["g_probe_settings"] = settings
        dfk.dispatch_indirect(cmd, self._indirect_args_buf, 0)
        if prof:
            prof.end_range(cmd, h3)

        # 4B. Indirect Suffix Indirect-Illumination Probes
        h4 = prof.begin_range(cmd, "4_probes_suffix_ind") if prof else -1
        sfk: FastKernel = fks["probes_suffix"][parity]
        sfk.root_cur["g_probe_settings"] = settings
        sfk.dispatch_indirect(cmd, self._indirect_args_buf, 12)
        if prof:
            prof.end_range(cmd, h4)

        cmd.set_buffer_state(self._indirect_args_buf, spy.ResourceState.unordered_access)
        if self.config.restir_candidates > 1 and self.config.restir_use_cache:
            self._restir_parity ^= 1

    def record_laplace_precond(self, cmd: spy.CommandEncoder, alpha: float | None = None) -> None:
        """Apply 3D Screened-Laplacian positive-definite preconditioner to dense volume gradients in `cmd`."""
        a = float(self.config.laplace_alpha if alpha is None else alpha)
        if a <= 0.0:
            return
        from .volume import HeterogeneousVolume
        bundle = self.volumes
        sig_buf = bundle.grid_grad_buffer
        if self._laplace_scratch_sig is None or self._laplace_scratch_sig.size < sig_buf.size:
            self._laplace_scratch_sig = self._device.create_buffer(
                size=sig_buf.size,
                usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
            )
            self._laplace_fks.clear()
        vol_gen = int(getattr(bundle, "_upload_gen", 0))
        for i, vol in enumerate(bundle.volumes):
            if not isinstance(vol, HeterogeneousVolume):
                continue
            dims = vol.dims
            cnt = int(vol.num_floats)
            skey = ("sig", i, vol_gen)
            pair = self._laplace_fks.get(skey)
            if pair is None:
                off = int(bundle.grid_offset(i))
                fk_lap = FastKernel.from_module(self._device, self._media_tools_mod, "laplace_precond_dense_grad", tg=(64, 1, 1))
                fk_lap.bind(
                    grad_in=sig_buf, grad_out=self._laplace_scratch_sig,
                    offset=off, dims=spy.uint3(dims[0], dims[1], dims[2]), channels=int(vol.channels),
                )
                fk_cpy = FastKernel.from_module(self._device, self._media_tools_mod, "copy_raw_floats", tg=(64, 1, 1))
                fk_cpy.bind(src=self._laplace_scratch_sig, dst=sig_buf, offset=off, count=cnt)
                pair = (fk_lap, fk_cpy)
                self._laplace_fks[skey] = pair
            fk_lap, fk_cpy = pair
            fk_lap.ep_cur["alpha"] = a
            fk_lap.dispatch_threads(cmd, cnt)
            fk_cpy.dispatch_threads(cmd, cnt)

            if vol.has_albedo_grid:
                alb_buf = bundle.albedo_grad_buffer
                if self._laplace_scratch_alb is None or self._laplace_scratch_alb.size < alb_buf.size:
                    self._laplace_scratch_alb = self._device.create_buffer(
                        size=alb_buf.size,
                        usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                    )
                    self._laplace_fks.clear()
                a_cnt = int(vol.num_albedo_floats)
                akey = ("alb", i, vol_gen)
                apair = self._laplace_fks.get(akey)
                if apair is None:
                    a_off = int(bundle.albedo_offset(i))
                    fk_lap_a = FastKernel.from_module(self._device, self._media_tools_mod, "laplace_precond_dense_grad", tg=(64, 1, 1))
                    fk_lap_a.bind(
                        grad_in=alb_buf, grad_out=self._laplace_scratch_alb,
                        offset=a_off, dims=spy.uint3(dims[0], dims[1], dims[2]), channels=3,
                    )
                    fk_cpy_a = FastKernel.from_module(self._device, self._media_tools_mod, "copy_raw_floats", tg=(64, 1, 1))
                    fk_cpy_a.bind(src=self._laplace_scratch_alb, dst=alb_buf, offset=a_off, count=a_cnt)
                    apair = (fk_lap_a, fk_cpy_a)
                    self._laplace_fks[akey] = apair
                fk_lap_a, fk_cpy_a = apair
                fk_lap_a.ep_cur["alpha"] = a
                fk_lap_a.dispatch_threads(cmd, a_cnt)
                fk_cpy_a.dispatch_threads(cmd, a_cnt)

    def step(
        self,
        optimizer: GPUVolumeOptimizer,
        *,
        lr_scale: float = 1.0,
        wait: bool = False,
        refresh_majorants: bool = True,
    ) -> None:
        """Execute ONE complete zero-bubble GPU training step (primal+loss+replay+probes+precond+Adam+zero_grad+majorants)."""
        prof = self.profiler
        if prof:
            prof.begin_step()
        cmd = self._device.create_command_encoder()
        self.record_backward_step(cmd)
        if self.config.laplace_alpha > 0.0:
            self.record_laplace_precond(cmd)
        h5 = prof.begin_range(cmd, "5_adam_zero_maj") if prof else -1
        optimizer.record_step(cmd, zero_grad=True, refresh_majorants=refresh_majorants, lr_scale=lr_scale)
        if prof:
            prof.end_range(cmd, h5)
        self._device.submit_command_buffer(cmd.finish())
        if prof:
            prof.end_step(wait=True)
        elif wait:
            self._device.wait()

    def step_many(
        self,
        optimizer: GPUVolumeOptimizer,
        n_steps: int,
        *,
        lr_scale: float = 1.0,
        majorant_every: int = 1,
        wait: bool = False,
    ) -> None:
        """Record `n_steps` consecutive optimization steps into ONE CommandEncoder with ZERO CPU-GPU bubbles!"""
        cmd = self._device.create_command_encoder()
        for s in range(int(n_steps)):
            self.record_backward_step(cmd)
            if self.config.laplace_alpha > 0.0:
                self.record_laplace_precond(cmd)
            do_maj = (majorant_every <= 1) or (((s + 1) % majorant_every) == 0) or (s == n_steps - 1)
            optimizer.record_step(cmd, zero_grad=True, refresh_majorants=do_maj, lr_scale=lr_scale)
        self._device.submit_command_buffer(cmd.finish())
        if wait:
            self._device.wait()

    def read_last_stats(self) -> dict[str, float]:
        """Read last step's scalar loss and compacted segment count (triggers sync; use outside hot loop)."""
        self._device.wait()
        cnt = self._seg_counter_buf.to_numpy().view(np.uint32)
        loss = float(self._loss_accum_buf.to_numpy().view(np.float32)[0])
        return {
            "loss": loss,
            "active_segments": int(cnt[1]),
            "raw_segments": int(cnt[0]),
            "max_segments": int(self._max_compact_records),
            "eager_attempts": int(cnt[2]),
            "overflow_fallbacks": int(cnt[3]),
            "overflow_dropped": max(0, int(cnt[0]) - int(self._max_compact_records)),
            "cull_ratio": float(self.cull_ratio),
        }
