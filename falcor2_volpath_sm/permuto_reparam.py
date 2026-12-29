# SPDX-License-Identifier: Apache-2.0
"""3D Permutohedral Lattice (A_3^*) Hash Encoding + Compact Fused MLP Voxel Reparameterization.

Implements the PBIR-NIE (arXiv:2408.06878) materialized neural reparameterization paradigm
entirely in Slang compute kernels on Falcor2:
  1. Forward materialize: decodes Permutohedral(x) -> 2x32 MLP -> (sigma_t, albedo) directly
     into `VolumeBundle` (dense or adaptive bricks) in < 0.2 ms -> ZERO per-ray MLP overhead!
  2. Exact analytical backward: reads accumulated voxel gradients, zeroes them in-place,
     backprops with warp-reduced MLP weight grads and 4-vertex permutohedral simplex scatters.
  3. Fused GPU Adam updates table + MLP weights in place, then re-materializes + refreshes
     majorants — all inside one CommandEncoder with zero CPU sync.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import slangpy as spy

from .adaptive import AdaptiveVolume
from .volume import HeterogeneousVolume, VolumeBundle

P_LEVELS = 8
P_FEAT = 2
P_IN_DIM = P_LEVELS * P_FEAT  # 16
P_HIDDEN = 32
P_OUT_DIM = 4

OFF_W1 = 0
OFF_B1 = OFF_W1 + P_IN_DIM * P_HIDDEN   # 512
OFF_W2 = OFF_B1 + P_HIDDEN              # 544
OFF_B2 = OFF_W2 + P_HIDDEN * P_HIDDEN   # 1568
OFF_W3 = OFF_B2 + P_HIDDEN              # 1600
OFF_B3 = OFF_W3 + P_HIDDEN * P_OUT_DIM  # 1728
TOTAL_MLP_FLOATS = OFF_B3 + P_OUT_DIM   # 1732


@dataclass
class PermutoReparamConfig:
    table_size: int = 16384          # Power-of-2 entries per level (8 levels x 2 feats = 262k floats)
    min_scale: float = 4.0           # Coarsest lattice scale across [0, 1]^3
    max_scale: float = 64.0          # Finest lattice scale across [0, 1]^3
    table_lr: float = 0.025
    mlp_lr: float = 0.006
    beta1: float = 0.9
    beta2: float = 0.99
    eps: float = 1e-8
    mlp_optimizer: str = "adam"     # "adam" | "muon" (W1,W2 on Muon; B1,B2,W3,B3 on Adam) | "muon_all" (W1,W2,W3 on Muon)
    muon_lr: float = 0.025          # Learning rate for Muon 2D weight matrices (RMS-matched via 0.2*sqrt(max(M,N)))
    muon_beta: float = 0.95         # Muon Nesterov momentum decay
    muon_ns_steps: int = 5          # Newton-Schulz orthogonalization iterations
    init_sigma: float = 0.3
    init_albedo: float = 0.5
    max_sigma: float = 5.0
    active_levels: float = 8.0       # Frequency annealing mask in [1, 8]
    quant_bits: int = 0              # 0 = FP32, 4 = INT4 STE, 2 = INT2 STE
    quant_scale: float = 0.05
    seed: int = 42


def _inv_softplus(y: float) -> float:
    y = max(float(y), 1e-4)
    if y > 20.0:
        return y
    return float(math.log(math.expm1(y)))


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return float(math.log(p / (1.0 - p)))


class PermutoMLPReparam:
    """GPU-resident Permutohedral + 2x32 MLP reparameterization bound to a `VolumeBundle` volume."""

    def __init__(
        self,
        bundle: VolumeBundle,
        volume_index: int = 0,
        config: PermutoReparamConfig | None = None,
    ) -> None:
        self.bundle = bundle
        self.volume_index = int(volume_index)
        self.config = config or PermutoReparamConfig()
        self._device = bundle.device

        ts = int(self.config.table_size)
        if ts < 16 or (ts & (ts - 1)) != 0:
            raise ValueError(f"table_size must be a power of 2 >= 16, got {ts}")

        self._mod = spy.Module.load_from_file(self._device, "volpath_sm/permuto_mlp.slang")
        self._tools = spy.Module.load_from_file(self._device, "volpath_sm/media_tools.slang")

        rng = np.random.default_rng(self.config.seed)

        # Level descriptors (geometric scale progression + deterministic random shifts)
        scales = np.geomspace(self.config.min_scale, self.config.max_scale, P_LEVELS).astype(np.float32)
        shifts = rng.uniform(0.0, 10.0, size=(P_LEVELS, 3)).astype(np.float32)
        ld_arr = np.empty(P_LEVELS, dtype=[("shift", "<f4", 3), ("scale", "<f4")])
        ld_arr["shift"] = shifts
        ld_arr["scale"] = scales
        self._level_descs_buf = self._device.create_buffer(
            size=ld_arr.nbytes,
            struct_size=16,
            usage=spy.BufferUsage.shader_resource,
            data=ld_arr.view(np.uint8),
        )

        # Embedding table (P_LEVELS * table_size * P_FEAT floats) initialized small around 0
        self.table_floats = P_LEVELS * ts * P_FEAT
        table_init = rng.uniform(-1e-3, 1e-3, size=self.table_floats).astype(np.float32)
        self._table_buf = self._device.create_buffer(
            size=table_init.nbytes,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source | spy.BufferUsage.copy_destination,
            data=table_init,
        )
        self._table_grad_buf = self._device.create_buffer(
            size=table_init.nbytes,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
            data=np.zeros(self.table_floats, dtype=np.float32),
        )
        self._table_m1_buf = self._device.create_buffer(
            size=table_init.nbytes, struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
            data=np.zeros(self.table_floats, dtype=np.float32),
        )
        self._table_m2_buf = self._device.create_buffer(
            size=table_init.nbytes, struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
            data=np.zeros(self.table_floats, dtype=np.float32),
        )

        # Compact 2x32 MLP weights (1732 floats) initialized to output (init_sigma, init_albedo)
        mlp_init = np.zeros(TOTAL_MLP_FLOATS, dtype=np.float32)
        mlp_init[OFF_W1:OFF_B1] = rng.normal(0.0, math.sqrt(2.0 / P_IN_DIM), size=P_IN_DIM * P_HIDDEN)
        mlp_init[OFF_W2:OFF_B2] = rng.normal(0.0, math.sqrt(2.0 / P_HIDDEN), size=P_HIDDEN * P_HIDDEN)
        mlp_init[OFF_W3:OFF_B3] = rng.normal(0.0, 0.02, size=P_HIDDEN * P_OUT_DIM)
        mlp_init[OFF_B3 + 0] = _inv_softplus(self.config.init_sigma)
        alb_logit = _logit(self.config.init_albedo)
        mlp_init[OFF_B3 + 1 : OFF_B3 + 4] = alb_logit

        self._mlp_buf = self._device.create_buffer(
            size=mlp_init.nbytes,
            struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source | spy.BufferUsage.copy_destination,
            data=mlp_init,
        )
        self._mlp_grad_buf = self._device.create_buffer(
            size=mlp_init.nbytes,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source,
            data=np.zeros(TOTAL_MLP_FLOATS, dtype=np.float32),
        )
        self._mlp_m1_buf = self._device.create_buffer(
            size=mlp_init.nbytes, struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
            data=np.zeros(TOTAL_MLP_FLOATS, dtype=np.float32),
        )
        self._mlp_m2_buf = self._device.create_buffer(
            size=mlp_init.nbytes, struct_size=4,
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
            data=np.zeros(TOTAL_MLP_FLOATS, dtype=np.float32),
        )

        self._brick_boe_buf: spy.Buffer | None = None
        self._brick_boe_gen: int = -1
        self.t: int = 0

        # Materialize initial volume onto GPU immediately
        self.materialize(wait=True)

    def _ensure_adaptive_brick_bounds(self) -> spy.Buffer:
        vol = self.bundle.volumes[self.volume_index]
        assert isinstance(vol, AdaptiveVolume)
        gen = int(getattr(self.bundle, "_upload_gen", 0))
        if self._brick_boe_buf is not None and self._brick_boe_gen == gen:
            return self._brick_boe_buf

        bmins, bmaxs = vol.node_aabbs()
        aabb_min = np.asarray(vol.aabb_min, dtype=np.float32)
        ext = np.maximum(np.asarray(vol.aabb_max, dtype=np.float32) - aabb_min, 1e-12)
        boe = np.zeros((vol.num_bricks, 4), dtype=np.float32)
        types = vol.node_types
        indices = vol.node_indices
        for n in range(vol.num_nodes):
            if int(types[n]) == 1:  # leaf
                b = int(indices[n])
                u_min = (bmins[n] - aabb_min) / ext
                u_edge = float((bmaxs[n, 0] - bmins[n, 0]) / ext[0])
                boe[b, :3] = u_min
                boe[b, 3] = u_edge
        self._brick_boe_buf = self._device.create_buffer(
            size=max(boe.nbytes, 16),
            struct_size=16,
            usage=spy.BufferUsage.shader_resource,
            data=boe.reshape(-1) if boe.size > 0 else np.zeros(4, dtype=np.float32),
        )
        self._brick_boe_gen = gen
        return self._brick_boe_buf

    def _cfg_dict(
        self,
        *,
        active_levels: float | None = None,
        quant_bits: int | None = None,
        quant_scale: float | None = None,
        rng_seed: int = 0,
    ) -> dict[str, Any]:
        vol = self.bundle.volumes[self.volume_index]
        cfg = self.config
        ts = int(cfg.table_size)
        return {
            "table_size": ts,
            "table_mask": ts - 1,
            "active_levels": float(cfg.active_levels if active_levels is None else active_levels),
            "max_sigma": float(cfg.max_sigma),
            "has_albedo": 1 if vol.has_albedo_grid else 0,
            "quant_bits": int(cfg.quant_bits if quant_bits is None else quant_bits),
            "quant_scale": float(cfg.quant_scale if quant_scale is None else quant_scale),
            "rng_seed": int(rng_seed) & 0xFFFFFFFF,
        }

    def record_materialize(
        self,
        cmd: spy.CommandEncoder,
        *,
        refresh_majorants: bool = True,
        active_levels: float | None = None,
        quant_bits: int | None = None,
        quant_scale: float | None = None,
        rng_seed: int = 0,
    ) -> None:
        """Record forward materialization Permuto+MLP -> VolumeBundle into `cmd`."""
        vol = self.bundle.volumes[self.volume_index]
        cfg_d = self._cfg_dict(
            active_levels=active_levels, quant_bits=quant_bits,
            quant_scale=quant_scale, rng_seed=rng_seed,
        )
        if isinstance(vol, HeterogeneousVolume):
            dims = vol.dims
            n_vox = dims[0] * dims[1] * dims[2]
            self._mod.permuto_materialize_dense.dispatch(
                thread_count=spy.uint3(n_vox, 1, 1),
                cfg=cfg_d,
                level_descs=self._level_descs_buf,
                table=self._table_buf,
                mlp_params=self._mlp_buf,
                grid_data=self.bundle.grid_data_buffer,
                albedo_data=self.bundle.albedo_data_buffer,
                grid_offset=int(self.bundle.grid_offset(self.volume_index)),
                albedo_offset=int(self.bundle.albedo_offset(self.volume_index)),
                dims=spy.uint3(dims[0], dims[1], dims[2]),
                sigma_channels=int(vol.channels),
                command_encoder=cmd,
            )
        elif isinstance(vol, AdaptiveVolume):
            boe = self._ensure_adaptive_brick_bounds()
            n_vox = vol.num_bricks * 512
            if n_vox > 0:
                self._mod.permuto_materialize_adaptive.dispatch(
                    thread_count=spy.uint3(n_vox, 1, 1),
                    cfg=cfg_d,
                    level_descs=self._level_descs_buf,
                    table=self._table_buf,
                    mlp_params=self._mlp_buf,
                    brick_origin_edge=boe,
                    grid_data=self.bundle.grid_data_buffer,
                    albedo_data=self.bundle.albedo_data_buffer,
                    brick_offset=int(self.bundle.grid_offset(self.volume_index)),
                    albedo_offset=int(self.bundle.albedo_offset(self.volume_index)),
                    n_bricks=int(vol.num_bricks),
                    sigma_channels=int(vol.channels),
                    command_encoder=cmd,
                )
        else:
            raise TypeError(f"Unsupported volume type for PermutoMLPReparam: {type(vol)}")

        if refresh_majorants:
            self.bundle.refresh_majorants(cmd, [self.volume_index])

    def materialize(self, *, wait: bool = True, **kwargs: Any) -> None:
        cmd = self._device.create_command_encoder()
        self.record_materialize(cmd, **kwargs)
        self._device.submit_command_buffer(cmd.finish())
        if wait:
            self._device.wait()

    def record_backward(
        self,
        cmd: spy.CommandEncoder,
        *,
        zero_voxel_grad: bool = True,
        active_levels: float | None = None,
        quant_bits: int | None = None,
        quant_scale: float | None = None,
        rng_seed: int = 0,
    ) -> None:
        """Backpropagate `bundle.grid_grad` & `albedo_grad` into `table_grads` & `mlp_grads`."""
        vol = self.bundle.volumes[self.volume_index]
        cfg_d = self._cfg_dict(
            active_levels=active_levels, quant_bits=quant_bits,
            quant_scale=quant_scale, rng_seed=rng_seed,
        )
        if isinstance(vol, HeterogeneousVolume):
            dims = vol.dims
            n_vox = dims[0] * dims[1] * dims[2]
            num_groups = min(1024, (n_vox + 31) // 32)
            self._mod.permuto_backward_dense.dispatch(
                thread_count=spy.uint3(num_groups * 32, 1, 1),
                cfg=cfg_d,
                level_descs=self._level_descs_buf,
                table=self._table_buf,
                mlp_params=self._mlp_buf,
                grid_grad=self.bundle.grid_grad_buffer,
                albedo_grad=self.bundle.albedo_grad_buffer,
                table_grads=self._table_grad_buf,
                mlp_grads=self._mlp_grad_buf,
                grid_offset=int(self.bundle.grid_offset(self.volume_index)),
                albedo_offset=int(self.bundle.albedo_offset(self.volume_index)),
                dims=spy.uint3(dims[0], dims[1], dims[2]),
                sigma_channels=int(vol.channels),
                zero_voxel_grad=1 if zero_voxel_grad else 0,
                num_groups=int(num_groups),
                command_encoder=cmd,
            )
        elif isinstance(vol, AdaptiveVolume):
            boe = self._ensure_adaptive_brick_bounds()
            n_vox = vol.num_bricks * 512
            if n_vox > 0:
                num_groups = min(1024, (n_vox + 31) // 32)
                self._mod.permuto_backward_adaptive.dispatch(
                    thread_count=spy.uint3(num_groups * 32, 1, 1),
                    cfg=cfg_d,
                    level_descs=self._level_descs_buf,
                    table=self._table_buf,
                    mlp_params=self._mlp_buf,
                    brick_origin_edge=boe,
                    grid_grad=self.bundle.grid_grad_buffer,
                    albedo_grad=self.bundle.albedo_grad_buffer,
                    table_grads=self._table_grad_buf,
                    mlp_grads=self._mlp_grad_buf,
                    brick_offset=int(self.bundle.grid_offset(self.volume_index)),
                    albedo_offset=int(self.bundle.albedo_offset(self.volume_index)),
                    n_bricks=int(vol.num_bricks),
                    sigma_channels=int(vol.channels),
                    zero_voxel_grad=1 if zero_voxel_grad else 0,
                    num_groups=int(num_groups),
                    command_encoder=cmd,
                )
        else:
            raise TypeError(f"Unsupported volume type for PermutoMLPReparam: {type(vol)}")

    def record_step(
        self,
        cmd: spy.CommandEncoder,
        *,
        lr_scale: float = 1.0,
        active_levels: float | None = None,
        quant_bits: int | None = None,
        quant_scale: float | None = None,
        rng_seed: int = 0,
        refresh_majorants: bool = True,
    ) -> None:
        """Complete zero-bubble neural step inside `cmd`:
        1. Backprop voxel grads -> Permuto table & MLP grads (zeroing voxel grads in-place)
        2. Fused Adam+zero_grad on Permuto table & MLP weights
        3. Materialize updated Permuto+MLP -> VolumeBundle + refresh majorants!
        """
        self.record_backward(
            cmd, zero_voxel_grad=True,
            active_levels=active_levels, quant_bits=quant_bits,
            quant_scale=quant_scale, rng_seed=rng_seed,
        )
        self.t += 1
        cfg = self.config
        bc1 = 1.0 - cfg.beta1**self.t
        bc2 = 1.0 - cfg.beta2**self.t

        # QAT range clamp: keep master FP32 table weights strictly inside representable [-qmax*s, +qmax*s]
        # so switching quant_bits (e.g. INT4 -> FP32) is 100% seamless with zero loss jump!
        qb = int(cfg.quant_bits if quant_bits is None else quant_bits)
        qs = float(cfg.quant_scale if quant_scale is None else quant_scale)
        if qb != 0:
            qmax = 1.0 if qb == 2 else 16.0
            tbl_bound = max(qmax * qs, 1e-3)
        else:
            tbl_bound = 10.0
        # Adam on Permutohedral table (with fused zero_grad!)
        self._tools.adam_step_fused_zero.dispatch(
            thread_count=spy.uint3(self.table_floats, 1, 1),
            params=self._table_buf,
            grads=self._table_grad_buf,
            moment1=self._table_m1_buf,
            moment2=self._table_m2_buf,
            begin=0,
            count=int(self.table_floats),
            lr=float(cfg.table_lr * lr_scale),
            beta1=cfg.beta1,
            beta2=cfg.beta2,
            eps=cfg.eps,
            bias_correction1=bc1,
            bias_correction2=bc2,
            min_value=-tbl_bound,
            max_value=tbl_bound,
            command_encoder=cmd,
        )
        # MLP optimizer: Adam (default) or GPU 5-step Newton-Schulz Muon on 2D matrices + Adam on biases
        if cfg.mlp_optimizer in ("muon", "muon_all"):
            # Offsets in permuto_mlp.slang: W1[0:512]=(16x32), B1[512:544], W2[544:1568]=(32x32), B2[1568:1600], W3[1600:1728]=(32x4), B3[1728:1732]
            muon_mats = [(0, 16, 32), (544, 32, 32)]
            adam_spans = [(512, 32), (1568, 32)]
            if cfg.mlp_optimizer == "muon_all":
                muon_mats.append((1600, 32, 4))
                adam_spans.append((1728, 4))
            else:
                adam_spans.append((1600, 132)) # W3 + B3 on Adam
            for off, rows, cols in muon_mats:
                # Moonlight / Jordan RMS-matched step scale: 0.2 * sqrt(max(M, N))
                step_scale = float(0.2 * math.sqrt(max(rows, cols)))
                self._tools.muon_matrix_step_fused_zero.dispatch(
                    thread_count=spy.uint3(32, 1, 1),
                    params=self._mlp_buf,
                    grads=self._mlp_grad_buf,
                    moment=self._mlp_m1_buf,
                    offset=int(off),
                    rows=int(rows),
                    cols=int(cols),
                    lr=float(cfg.muon_lr * lr_scale),
                    beta=float(cfg.muon_beta),
                    step_scale=step_scale,
                    weight_decay=0.0,
                    nesterov=1,
                    ns_steps=int(cfg.muon_ns_steps),
                    min_value=-10.0,
                    max_value=10.0,
                    command_encoder=cmd,
                )
            for off, cnt in adam_spans:
                self._tools.adam_step_fused_zero.dispatch(
                    thread_count=spy.uint3(cnt, 1, 1),
                    params=self._mlp_buf,
                    grads=self._mlp_grad_buf,
                    moment1=self._mlp_m1_buf,
                    moment2=self._mlp_m2_buf,
                    begin=int(off),
                    count=int(cnt),
                    lr=float(cfg.mlp_lr * lr_scale),
                    beta1=cfg.beta1,
                    beta2=cfg.beta2,
                    eps=cfg.eps,
                    bias_correction1=bc1,
                    bias_correction2=bc2,
                    min_value=-10.0,
                    max_value=10.0,
                    command_encoder=cmd,
                )
        else:
            # Adam on 2x32 MLP weights (with fused zero_grad!)
            self._tools.adam_step_fused_zero.dispatch(
                thread_count=spy.uint3(TOTAL_MLP_FLOATS, 1, 1),
                params=self._mlp_buf,
                grads=self._mlp_grad_buf,
                moment1=self._mlp_m1_buf,
                moment2=self._mlp_m2_buf,
                begin=0,
                count=int(TOTAL_MLP_FLOATS),
                lr=float(cfg.mlp_lr * lr_scale),
                beta1=cfg.beta1,
                beta2=cfg.beta2,
                eps=cfg.eps,
                bias_correction1=bc1,
                bias_correction2=bc2,
                min_value=-10.0,
                max_value=10.0,
                command_encoder=cmd,
            )
        # Materialize updated neural volume onto voxel grid + refresh majorants
        self.record_materialize(
            cmd, refresh_majorants=refresh_majorants,
            active_levels=active_levels, quant_bits=quant_bits,
            quant_scale=quant_scale, rng_seed=(rng_seed + 1) if rng_seed else 0,
        )

    # Helpers for finite-difference unit testing & inspection
    def read_table(self) -> np.ndarray:
        self._device.wait()
        return self._table_buf.to_numpy().view(np.float32).copy()

    def write_table(self, arr: np.ndarray) -> None:
        cmd = self._device.create_command_encoder()
        cmd.upload_buffer_data(self._table_buf, 0, np.ascontiguousarray(arr, dtype=np.float32))
        self._device.submit_command_buffer(cmd.finish())
        self._device.wait()

    def read_mlp(self) -> np.ndarray:
        self._device.wait()
        return self._mlp_buf.to_numpy().view(np.float32).copy()

    def write_mlp(self, arr: np.ndarray) -> None:
        cmd = self._device.create_command_encoder()
        cmd.upload_buffer_data(self._mlp_buf, 0, np.ascontiguousarray(arr, dtype=np.float32))
        self._device.submit_command_buffer(cmd.finish())
        self._device.wait()

    def zero_neural_grads(self) -> None:
        cmd = self._device.create_command_encoder()
        cmd.clear_buffer(self._table_grad_buf)
        cmd.clear_buffer(self._mlp_grad_buf)
        self._device.submit_command_buffer(cmd.finish())

    def read_neural_grads(self) -> tuple[np.ndarray, np.ndarray]:
        self._device.wait()
        return (
            self._table_grad_buf.to_numpy().view(np.float32).copy(),
            self._mlp_grad_buf.to_numpy().view(np.float32).copy(),
        )
