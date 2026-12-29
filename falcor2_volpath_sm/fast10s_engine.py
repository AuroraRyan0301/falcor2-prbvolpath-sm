# SPDX-License-Identifier: Apache-2.0
"""Unified <=10-second inverse volumetric rendering engine (`FastVolpath10s`).

Combines all acceleration pillars on NVIDIA Falcor2:
  1. Zero-bubble GPU-resident split-sample + AABB-culled + compacted indirect operator-split pipeline
  2. DiffVar-SM (variance-differentiating Sample Matching)
  3. Differentiable Volumetric ReSTIR (M-candidate RIS + tear-free atomic world-space 3D MIS cache)
  4. GPU persistent Kelemen MCMC pixel sampling + Correlated Shift-Mapped Gradient-Domain loss
     + 3D Screened-Laplacian gradient preconditioning
  5. 3D Permutohedral Lattice (A_3^*) + 2x32 SiLU MLP materialized voxel reparameterization
     (PBIR-NIE, arXiv:2408.06878) with Warp-GEMM backward & continuous coarse-to-fine promotion
  6. Bit-packed INT2 (12.8x) / INT4 (7.1x) 2x2x2 volume storage + unbiased stochastic-rounded
     low-bit gradients + progressive precision schedule (INT2 -> INT4 -> FP32)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Sequence

import falcor2 as f2
import numpy as np
import slangpy as spy

from .fast_trainer import FastTrainerConfig, FastVolpathTrainer
from .optim import GPUVolumeOptimizer
from .permuto_reparam import PermutoMLPReparam, PermutoReparamConfig
from .quantization import (
    ProgressivePrecisionSchedule,
    QuantizedGradCompressor,
)
from .adaptive import AdaptiveVolume, BRICK_RES, NODE_EMPTY, NODE_LEAF
from .volume import HeterogeneousVolume, VolumeBundle


@dataclass
class Fast10sConfig:
    budget_s: float = 10.0
    target_res: int = 64
    coarse_res: int = 64            # Continuous Permuto-MLP materializes at coarse_res early, then target_res!
    batch_pixels: int = 8192
    spp_half: int = 2               # 4 spp total per pixel (split 2+2 cross-paired)
    chunk_steps: int = 10           # Steps queued per Vulkan CommandEncoder (zero CPU-GPU bubbles)
    max_depth: int = 6
    rr_depth: int = 5
    gradient_samples_per_segment: int = 4
    segment_slots: int = 1          # 1 = register-resident linear reservoir; max_depth+1 = PR #1939 SM_quad
    quad_probes: int = 1
    max_compact_records_factor: int = 16
    estimator: str = "sm"           # "sm" (Sample Matching) or "drt" (SIGGRAPH 2022 DRT)
    loss_type: str = "l2"
    loss_clamp: float = 0.0
    # Pillars toggles (enables clean ablation studies!)
    use_permuto_mlp: bool = True
    permuto_fraction: float = 0.75  # Fraction of budget spent in Permuto-MLP before seamless FP32 voxel polish
    coarse_fraction: float = 0.35   # Fraction of budget spent at coarse_res (when coarse_res < target_res)
    use_progressive_quant: bool = True
    use_quant_grads: bool = True
    use_diffvar: bool = False
    lambda_var: float = 0.015
    use_restir: bool = False
    restir_candidates: int = 2
    restir_use_cache: bool = True
    use_mcmc: bool = True
    mcmc_floor: float = 0.015       # Smooth bounded HT importance weights while concentrating on edges/errors
    grad_domain_weight: float = 0.04
    laplace_alpha: float = 0.15
    # Scene / volume hyperparameters
    init_sigma: float = 0.3
    init_albedo: float = 0.5
    max_sigma: float = 5.0
    scale: float = 2.0
    anisotropy: float = 0.0
    has_albedo_grid: bool = True
    table_size: int = 16384
    table_lr: float = 0.03
    mlp_lr: float = 0.008
    mlp_optimizer: str = "muon"
    muon_lr: float = 0.0375
    muon_beta: float = 0.95
    voxel_lr: float = 0.06
    albedo_lr: float = 0.025
    voxel_eps: float = 1e-4         # Prevents single-ray MC noise spikes on sparse 128^3 voxels!
    polish_lr_factor: float = 0.25  # Gentle FP32 voxel polish after Permuto-MLP handoff
    # Sparse AdaptiveVolume brick pruning on coarse -> fine promotion
    use_sparse_adaptive_promote: bool = True
    sparse_prune_extinction: float = 0.03  # Scale-invariant optical depth threshold: prune blocks with max(sigma_t)*scale <= thresh
    sparse_dilate_bricks: int = 1       # 3x3x3 safety halo in bricks so silhouettes are never clipped
    sparse_max_active_ratio: float = 0.52  # Switch to AdaptiveVolume only when pruning >=48% of bricks


class FastVolpath10s:
    """End-to-end <=10-second inverse volumetric reconstruction orchestrator."""

    def __init__(
        self,
        device: spy.Device,
        scene: f2.Scene,
        train_cams: Sequence[f2.Camera],
        train_targets: Sequence[np.ndarray],
        aabb_min: tuple[float, float, float],
        aabb_max: tuple[float, float, float],
        config: Fast10sConfig,
    ) -> None:
        self.device = device
        self.scene = scene
        self.train_cams = list(train_cams)
        self.train_targets = list(train_targets)
        self.aabb_min = aabb_min
        self.aabb_max = aabb_max
        self.config = config

    def _make_bundle(self, res: int, init_sig: float, init_alb: float) -> VolumeBundle:
        cfg = self.config
        sig = np.full((res, res, res, 1), init_sig, dtype=np.float32)
        alb = np.full((res, res, res, 3), init_alb, dtype=np.float32) if cfg.has_albedo_grid else None
        vol = HeterogeneousVolume(
            sigma_t_grid=sig,
            aabb_min=self.aabb_min,
            aabb_max=self.aabb_max,
            albedo=(init_alb,) * 3,
            albedo_grid=alb,
            scale=cfg.scale,
            anisotropy=cfg.anisotropy,
            majorant_cell_factor=8,
        )
        return VolumeBundle(self.device, [vol])

    def _make_dummy_adaptive_bundle(self, target_res: int) -> VolumeBundle:
        cfg = self.config
        R = target_res // BRICK_RES
        n_nodes = R * R * R
        types = np.zeros(n_nodes, dtype=np.uint8)
        indices = np.zeros(n_nodes, dtype=np.int64)
        types[0] = NODE_LEAF
        indices[0] = 0
        bricks = np.full((1, BRICK_RES, BRICK_RES, BRICK_RES, 1), cfg.init_sigma, dtype=np.float32)
        alb_bricks = np.full((1, BRICK_RES, BRICK_RES, BRICK_RES, 3), cfg.init_albedo, dtype=np.float32) if cfg.has_albedo_grid else None
        vol = AdaptiveVolume(
            node_types=types,
            node_indices=indices,
            bricks=bricks,
            aabb_min=self.aabb_min,
            aabb_max=self.aabb_max,
            root_dims=(R, R, R),
            max_depth=0,
            albedo=(cfg.init_albedo,) * 3,
            scale=cfg.scale,
            anisotropy=cfg.anisotropy,
            albedo_bricks=alb_bricks,
        )
        return VolumeBundle(self.device, [vol])

    def _build_sparse_adaptive_from_coarse(
        self,
        coarse_sigma: np.ndarray,
        target_res: int,
    ) -> tuple[AdaptiveVolume | None, float]:
        cfg = self.config
        if target_res % BRICK_RES != 0:
            return None, 1.0
        R = target_res // BRICK_RES
        C = int(coarse_sigma.shape[0])
        if C < R or (C % R) != 0:
            return None, 1.0
        f = C // R
        block_max = coarse_sigma.reshape(R, f, R, f, R, f, -1).max(axis=(1, 3, 5, 6))
        eff_thresh = float(cfg.sparse_prune_extinction) / max(float(cfg.scale), 1e-6)
        occ = block_max > eff_thresh
        # Separable 3x3x3 morphological dilation (exact box halo of radius `sparse_dilate_bricks`)
        for _ in range(max(int(cfg.sparse_dilate_bricks), 0)):
            p = np.pad(occ, ((1, 1), (0, 0), (0, 0)), constant_values=False)
            occ = p[:-2] | p[1:-1] | p[2:]
            p = np.pad(occ, ((0, 0), (1, 1), (0, 0)), constant_values=False)
            occ = p[:, :-2, :] | p[:, 1:-1, :] | p[:, 2:, :]
            p = np.pad(occ, ((0, 0), (0, 0), (1, 1)), constant_values=False)
            occ = p[:, :, :-2] | p[:, :, 1:-1] | p[:, :, 2:]
        n_total = R * R * R
        n_active = int(occ.sum())
        ratio = float(n_active) / float(max(n_total, 1))
        if n_active <= 0 or ratio > float(cfg.sparse_max_active_ratio):
            return None, ratio
        flat_occ = occ.reshape(-1)
        types = np.where(flat_occ, NODE_LEAF, NODE_EMPTY).astype(np.uint8)
        indices = np.zeros(n_total, dtype=np.int64)
        indices[flat_occ] = np.arange(n_active, dtype=np.int64)
        bricks = np.full((n_active, BRICK_RES, BRICK_RES, BRICK_RES, 1), cfg.init_sigma, dtype=np.float32)
        alb_bricks = (
            np.full((n_active, BRICK_RES, BRICK_RES, BRICK_RES, 3), cfg.init_albedo, dtype=np.float32)
            if cfg.has_albedo_grid
            else None
        )
        vol = AdaptiveVolume(
            node_types=types,
            node_indices=indices,
            bricks=bricks,
            aabb_min=self.aabb_min,
            aabb_max=self.aabb_max,
            root_dims=(R, R, R),
            max_depth=0,
            albedo=(cfg.init_albedo,) * 3,
            scale=cfg.scale,
            anisotropy=cfg.anisotropy,
            albedo_bricks=alb_bricks,
        )
        return vol, ratio

    def _make_trainer_cfg(self, *, laplace_alpha: float = 0.0, quant_bits: int = 0) -> FastTrainerConfig:
        cfg = self.config
        return FastTrainerConfig(
            batch_pixels=cfg.batch_pixels,
            spp_half=cfg.spp_half,
            max_depth=cfg.max_depth,
            rr_depth=cfg.rr_depth,
            gradient_samples_per_segment=cfg.gradient_samples_per_segment,
            segment_slots=cfg.segment_slots,
            quad_probes=cfg.quad_probes,
            max_compact_records_factor=cfg.max_compact_records_factor,
            estimator=cfg.estimator,  # type: ignore[arg-type]
            loss_type=cfg.loss_type,  # type: ignore[arg-type]
            loss_clamp=cfg.loss_clamp,
            lambda_var=cfg.lambda_var if cfg.use_diffvar else 0.0,
            restir_candidates=cfg.restir_candidates if cfg.use_restir else 1,
            restir_use_cache=cfg.restir_use_cache if cfg.use_restir else False,
            use_mcmc=cfg.use_mcmc,
            mcmc_floor=cfg.mcmc_floor,
            grad_domain_weight=cfg.grad_domain_weight,
            laplace_alpha=laplace_alpha,
            volume_quant_bits=quant_bits,
            cull_background=True,
        )

    def run(
        self,
        eval_callback: Callable[[VolumeBundle], float] | None = None,
        checkpoints_s: Sequence[float] = (1.0, 2.0, 3.0, 5.0, 8.0, 10.0),
    ) -> tuple[VolumeBundle, dict[str, Any]]:
        """Run optimization strictly within `config.budget_s` seconds (excluding one-time compilation).

        Returns `(final_volume_bundle, report_dict)`.
        """
        cfg = self.config
        use_coarse = cfg.use_permuto_mlp and (cfg.coarse_res < cfg.target_res)
        start_res = cfg.coarse_res if use_coarse else cfg.target_res

        vols_fine = self._make_bundle(cfg.target_res, cfg.init_sigma, cfg.init_albedo)
        vols_coarse = self._make_bundle(start_res, cfg.init_sigma, cfg.init_albedo) if use_coarse else vols_fine

        # Build trainer(s) and pre-compile pipelines BEFORE starting wall-clock timer
        trainer_fine = FastVolpathTrainer(
            self.device, self.scene, self.train_cams, self.train_targets, vols_fine,
            config=self._make_trainer_cfg(laplace_alpha=0.0, quant_bits=0),
        )
        trainer_coarse = (
            FastVolpathTrainer(
                self.device, self.scene, self.train_cams, self.train_targets, vols_coarse,
                config=self._make_trainer_cfg(laplace_alpha=0.0, quant_bits=0),
            )
            if use_coarse
            else trainer_fine
        )

        # Warm up all precision pipelines needed (INT2, INT4, FP32) once
        prec_list = (2, 4, 0) if cfg.use_progressive_quant else (0,)
        trainer_coarse.warmup_precisions(prec_list)
        if trainer_fine is not trainer_coarse:
            trainer_fine.warmup_precisions((4, 0) if cfg.use_progressive_quant else (0,))

        # Pre-warm sparse AdaptiveVolume trainer pipeline BEFORE wall-clock timer starts!
        can_sparse_promote = (
            use_coarse
            and cfg.use_sparse_adaptive_promote
            and (cfg.target_res % BRICK_RES == 0)
            and (start_res >= (cfg.target_res // BRICK_RES))
            and (start_res % (cfg.target_res // BRICK_RES) == 0)
        )
        vols_adapt: VolumeBundle | None = None
        trainer_adapt: FastVolpathTrainer | None = None
        if can_sparse_promote:
            vols_adapt = self._make_dummy_adaptive_bundle(cfg.target_res)
            trainer_adapt = FastVolpathTrainer(
                self.device, self.scene, self.train_cams, self.train_targets, vols_adapt,
                config=self._make_trainer_cfg(laplace_alpha=0.0, quant_bits=0),
            )
            trainer_adapt.warmup_precisions((0,))

        reparam: PermutoMLPReparam | None = None
        grad_comp_coarse: QuantizedGradCompressor | None = None
        grad_comp_fine: QuantizedGradCompressor | None = None

        if cfg.use_permuto_mlp:
            reparam = PermutoMLPReparam(
                vols_coarse, 0,
                PermutoReparamConfig(
                    table_size=cfg.table_size,
                    min_scale=4.0,
                    max_scale=float(max(cfg.target_res, 32)),
                    table_lr=cfg.table_lr,
                    mlp_lr=cfg.mlp_lr,
                    mlp_optimizer=cfg.mlp_optimizer,
                    muon_lr=cfg.muon_lr,
                    muon_beta=cfg.muon_beta,
                    init_sigma=cfg.init_sigma,
                    init_albedo=cfg.init_albedo,
                    max_sigma=cfg.max_sigma,
                ),
            )
            cmd_w = self.device.create_command_encoder()
            reparam.record_materialize(cmd_w, refresh_majorants=True)
            self.device.submit_command_buffer(cmd_w.finish())
            self.device.wait()
            if vols_adapt is not None:
                # Warm up adaptive Permuto materialize + compact backward pipelines before timer starts
                reparam.bundle = vols_adapt
                reparam._brick_boe_buf = None
                cmd_wa = self.device.create_command_encoder()
                reparam.record_materialize(cmd_wa, refresh_majorants=True)
                reparam.record_backward(cmd_wa, zero_voxel_grad=True)
                self.device.submit_command_buffer(cmd_wa.finish())
                self.device.wait()
                reparam.zero_neural_grads()
                reparam.bundle = vols_coarse
                reparam._brick_boe_buf = None

        if cfg.use_quant_grads and cfg.use_progressive_quant:
            grad_comp_coarse = QuantizedGradCompressor(vols_coarse, 0, bits=4)
            grad_comp_fine = grad_comp_coarse if not use_coarse else QuantizedGradCompressor(vols_fine, 0, bits=4)

        vox_lr_eff = cfg.voxel_lr * cfg.polish_lr_factor if cfg.use_permuto_mlp else cfg.voxel_lr
        alb_lr_eff = cfg.albedo_lr * cfg.polish_lr_factor if cfg.use_permuto_mlp else cfg.albedo_lr
        opt_fine = GPUVolumeOptimizer(
            vols_fine,
            lr=vox_lr_eff,
            eps=cfg.voxel_eps,
            min_value=0.0,
            max_value=cfg.max_sigma,
            albedo_lr=alb_lr_eff,
        )
        if cfg.laplace_alpha > 0.0:
            cmd_lw = self.device.create_command_encoder()
            trainer_fine.record_laplace_precond(cmd_lw, alpha=cfg.laplace_alpha)
            self.device.submit_command_buffer(cmd_lw.finish())
            self.device.wait()
        vols_coarse.zero_grad()
        vols_fine.zero_grad()
        self.device.wait()

        sched = ProgressivePrecisionSchedule(
            int2_end=0.08 if cfg.use_progressive_quant else 0.0,
            int4_end=min(0.30, cfg.permuto_fraction) if cfg.use_progressive_quant else 0.0,
            start_levels=5.0,
            max_levels=8.0,
            level_ramp_end=0.20,
        )

        # Initial evaluation at t = 0.0s
        cps = [t for t in checkpoints_s if t <= cfg.budget_s + 1e-6]
        next_cp = 0
        trace: list[dict[str, Any]] = []
        if eval_callback is not None:
            psnr0 = eval_callback(vols_coarse)
            trace.append(dict(t=0.0, it=0, stage="init", held_psnr=round(psnr0, 3)))

        elapsed = 0.0
        total_iters = 0
        promoted_to_fine = not use_coarse
        handed_off_to_voxel = not cfg.use_permuto_mlp
        stage_label = "permuto_coarse" if use_coarse else ("permuto_fine" if cfg.use_permuto_mlp else "voxel_fp32")
        sparse_brick_ratio = 1.0
        used_sparse_adaptive = False

        # 2-in-flight async command buffer pipelining: overlap CPU recording of chunk k+1
        # with GPU execution of chunk k (eliminates CPU-GPU serialization bubbles!).
        t_wall_start = time.perf_counter()
        eval_overhead_s = 0.0
        pending_submit: Any = None
        pending_iters = 0

        def _drain_pending() -> None:
            nonlocal pending_submit, pending_iters, total_iters
            if pending_submit is not None:
                self.device.wait_for_submit(pending_submit)
                total_iters += pending_iters
                pending_submit = None
                pending_iters = 0

        while True:
            elapsed = (time.perf_counter() - t_wall_start) - eval_overhead_s
            if elapsed >= cfg.budget_s:
                break
            prog = min(elapsed / max(cfg.budget_s, 1e-6), 1.0)
            st = sched.query(prog)

            # Seamless continuous Permuto-MLP promotion from coarse_res -> sparse AdaptiveVolume or dense target_res
            if (not promoted_to_fine) and (prog >= cfg.coarse_fraction):
                _drain_pending()
                assert reparam is not None
                if can_sparse_promote and vols_adapt is not None and trainer_adapt is not None:
                    coarse_sig = vols_coarse.read_params(0)
                    sparse_vol, sparse_brick_ratio = self._build_sparse_adaptive_from_coarse(coarse_sig, cfg.target_res)
                    if sparse_vol is not None:
                        vols_adapt.volumes[0] = sparse_vol
                        vols_adapt.upload()
                        vols_fine = vols_adapt
                        trainer_fine = trainer_adapt
                        grad_comp_fine = None
                        opt_fine = GPUVolumeOptimizer(
                            vols_fine,
                            lr=vox_lr_eff,
                            eps=cfg.voxel_eps,
                            min_value=0.0,
                            max_value=cfg.max_sigma,
                            albedo_lr=alb_lr_eff,
                        )
                        used_sparse_adaptive = True
                reparam.bundle = vols_fine
                reparam._brick_boe_buf = None
                reparam.materialize(active_levels=st.active_levels, quant_bits=0, refresh_majorants=True, wait=True)
                promoted_to_fine = True
                stage_label = "permuto_fine_sparse" if used_sparse_adaptive else "permuto_fine"

            # Seamless zero-loss-jump handoff from Permuto-MLP -> FP32 direct voxel polish
            if (not handed_off_to_voxel) and (prog >= cfg.permuto_fraction) and (cfg.permuto_fraction < 0.999):
                _drain_pending()
                assert reparam is not None
                if not promoted_to_fine:
                    reparam.bundle = vols_fine
                    reparam._brick_boe_buf = None
                    promoted_to_fine = True
                reparam.materialize(active_levels=8.0, quant_bits=0, refresh_majorants=True, wait=True)
                vols_fine.zero_grad()
                opt_fine.reset_state()
                self.device.wait()
                handed_off_to_voxel = True
                stage_label = "voxel_polish_fp32"

            active_trainer = trainer_fine if promoted_to_fine else trainer_coarse
            active_grad_comp = grad_comp_fine if promoted_to_fine else grad_comp_coarse
            is_adapt_active = promoted_to_fine and used_sparse_adaptive
            qbits = st.volume_bits if (cfg.use_progressive_quant and not handed_off_to_voxel and not is_adapt_active) else 0
            active_trainer.set_volume_quant_bits(qbits)

            # Record `chunk_steps` consecutive steps into ONE Vulkan CommandEncoder WHILE GPU runs prev chunk!
            n_chunk = int(cfg.chunk_steps)
            step_base = total_iters + pending_iters
            cmd = self.device.create_command_encoder()
            for k in range(n_chunk):
                step_i = step_base + k
                if not handed_off_to_voxel:
                    assert reparam is not None
                    p_stage = min(prog / max(cfg.permuto_fraction, 1e-6), 1.0)
                    lr_s = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * p_stage))
                    if qbits != 0:
                        active_trainer.record_pack_quant(cmd, stochastic=True, rng_seed=step_i + 1)
                    active_trainer.record_backward_step(cmd)
                    if cfg.use_quant_grads and st.grad_bits == 4 and active_grad_comp is not None:
                        active_grad_comp.record_compress(cmd, rng_seed=step_i + 17, zero_raw=True)
                        active_grad_comp.record_decompress(cmd)
                    tbl_qbits = 4 if (cfg.use_progressive_quant and st.table_bits in (2, 4) and step_i >= 20) else 0
                    tbl_qscale = 0.03
                    reparam.record_step(
                        cmd,
                        lr_scale=lr_s,
                        active_levels=st.active_levels,
                        quant_bits=tbl_qbits,
                        quant_scale=tbl_qscale,
                        rng_seed=step_i + 31,
                        refresh_majorants=True,
                    )
                else:
                    p_pol = min(
                        max((prog - (cfg.permuto_fraction if cfg.use_permuto_mlp else 0.0))
                            / max(1.0 - (cfg.permuto_fraction if cfg.use_permuto_mlp else 0.0), 1e-6), 0.0),
                        1.0,
                    )
                    lr_s = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * p_pol))
                    active_trainer.record_backward_step(cmd)
                    if cfg.laplace_alpha > 0.0 and p_pol < 0.75:
                        cur_alpha = cfg.laplace_alpha * (1.0 - p_pol / 0.75)
                        active_trainer.record_laplace_precond(cmd, alpha=cur_alpha)
                    opt_fine.record_step(cmd, zero_grad=True, refresh_majorants=True, lr_scale=lr_s)

            cb = cmd.finish()
            # Wait for previous in-flight chunk ONLY after recording is done -> max 1 GPU chunk in flight!
            _drain_pending()
            pending_submit = self.device.submit_command_buffer(cb)
            pending_iters = n_chunk

            elapsed = (time.perf_counter() - t_wall_start) - eval_overhead_s
            if next_cp < len(cps) and elapsed >= cps[next_cp]:
                _drain_pending()
                elapsed = (time.perf_counter() - t_wall_start) - eval_overhead_s
                t_ev0 = time.perf_counter()
                while next_cp < len(cps) and elapsed >= cps[next_cp]:
                    cp_t = cps[next_cp]
                    if eval_callback is not None:
                        active_vols = vols_fine if promoted_to_fine else vols_coarse
                        psnr = eval_callback(active_vols)
                        trace.append(dict(t=round(elapsed, 3), target_t=cp_t, it=total_iters, stage=stage_label, held_psnr=round(psnr, 3)))
                    next_cp += 1
                eval_overhead_s += time.perf_counter() - t_ev0

        _drain_pending()
        elapsed = (time.perf_counter() - t_wall_start) - eval_overhead_s

        # Ensure final volume is materialized at target_res in full FP32
        if cfg.use_permuto_mlp and not handed_off_to_voxel and reparam is not None:
            reparam.bundle = vols_fine
            reparam._brick_boe_buf = None
            reparam.materialize(active_levels=8.0, quant_bits=0, refresh_majorants=True, wait=True)

        final_psnr = eval_callback(vols_fine) if eval_callback is not None else 0.0
        report = dict(
            budget_s=cfg.budget_s,
            elapsed_s=round(elapsed, 3),
            iters=total_iters,
            ms_per_iter=round((elapsed / max(total_iters, 1)) * 1e3, 3),
            cull_ratio=round(trainer_fine.cull_ratio, 4),
            sparse_adaptive=used_sparse_adaptive,
            sparse_brick_ratio=round(sparse_brick_ratio, 4),
            final_held_psnr=round(final_psnr, 3),
            trace=trace,
        )
        return vols_fine, report
