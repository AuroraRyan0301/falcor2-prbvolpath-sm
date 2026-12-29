# SPDX-License-Identifier: Apache-2.0
"""GPU-resident Adam for the parameters of a `VolumeBundle` (dense grids and adaptive bricks).

Parameters (`grid_data`, `albedo_data`), gradients (`grid_grad`, `albedo_grad`) and the Adam
moments stay on the GPU. One `step()` records `adam_step` for every optimized volume range plus
the majorant refresh into a single command encoder and submits it: no host transfers, no buffer
allocation. Two parameter groups: extinction (lr, [min_value, max_value]) and albedo
(albedo_lr, [albedo_min, albedo_max]), each with its own moment buffers. Topology changes
(`topology.adapt_topology` / `compact`) carry the state over with `export_state` /
`import_state`. Design: "GPU optimization" in docs/adaptive_grid.md.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import slangpy as spy

from ._fast_dispatch import FastKernel
from .media_tools import get_media_tools_module
from .volume import VolumeBundle, _is_grid_volume

_RW_USAGE = (
    spy.BufferUsage.unordered_access
    | spy.BufferUsage.shader_resource
    | spy.BufferUsage.copy_source
    | spy.BufferUsage.copy_destination
)

FIELDS = ("sigma_t", "albedo")

# Optimizer state of one volume on the host: {field: (moment1, moment2)} with arrays shaped like
# that field's parameters (`VolumeBundle.read_params(i, field)`).
VolumeState = dict[str, tuple[np.ndarray, np.ndarray]]


class GPUVolumeOptimizer:
    """Adam with clamping, mirroring `VolumeAdamOptimizer` on the GPU.

    Extinction values are clamped to [min_value, max_value]; albedo values (volumes with an albedo
    grid; always optimized together with their extinction) use albedo_lr (default lr) and are
    clamped to [albedo_min, albedo_max] = [0, 1] by default.

    Usage per iteration: `bundle.zero_grad()`, accumulate gradients with
    `render_backward(..., zero_grad=False)` over all views, then `step()`. Gradients are read
    from the bundle's gradient buffers as they are; `step()` does not clear them.

    `volume_indices=None` optimizes every dense and adaptive volume of the bundle. If the bundle
    re-uploads (`upload`, `update_grid`, `update_params`) without `import_state`, the next
    `step()` warns, reallocates the moments and restarts from t = 0.
    """

    def __init__(
        self,
        bundle: VolumeBundle,
        lr: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        min_value: float = 0.0,
        max_value: float = 100.0,
        volume_indices: Sequence[int] | None = None,
        albedo_lr: float | None = None,
        albedo_min: float = 0.0,
        albedo_max: float = 1.0,
    ) -> None:
        self.bundle = bundle
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self.albedo_lr = self.lr if albedo_lr is None else float(albedo_lr)
        self.albedo_min = float(albedo_min)
        self.albedo_max = float(albedo_max)
        self._requested_indices = None if volume_indices is None else [int(i) for i in volume_indices]
        self._device = bundle.device
        self._module = get_media_tools_module(self._device)
        self.t = 0
        self._allocate()
        self.reset_state()

    # ------------------------------------------------------------------ state

    def _resolve_indices(self) -> list[int]:
        vols = self.bundle.volumes
        if self._requested_indices is None:
            return [i for i, v in enumerate(vols) if _is_grid_volume(v)]
        for i in self._requested_indices:
            if not 0 <= i < len(vols) or not _is_grid_volume(vols[i]):
                raise ValueError(f"Volume {i} is not a dense or adaptive volume with parameters")
        return list(self._requested_indices)

    def _bundle_signature(self) -> tuple:
        b = self.bundle
        return (b.grid_data_buffer, int(b.grid_data_buffer.size), b.albedo_data_buffer, int(b.albedo_data_buffer.size))

    def _allocate(self) -> None:
        """(Re)bind to the bundle's current buffers and allocate moment buffers (contents undefined)."""
        bundle = self.bundle
        self._signature = self._bundle_signature()
        self.volume_indices = self._resolve_indices()
        self._ranges = {
            f: [(i, *bundle.param_range(i, f)) for i in self.volume_indices] for f in FIELDS
        }
        sizes = {"sigma_t": int(bundle.grid_data_buffer.size), "albedo": int(bundle.albedo_data_buffer.size)}
        self._moments = {
            f: (
                self._device.create_buffer(size=sizes[f], struct_size=4, usage=_RW_USAGE),
                self._device.create_buffer(size=sizes[f], struct_size=4, usage=_RW_USAGE),
            )
            for f in FIELDS
        }
        self._adam_fks: dict[tuple[bool, str, int], FastKernel] = {}

    def reset_state(self) -> None:
        """Zero all moment buffers on the GPU and restart the step counter."""
        cmd = self._device.create_command_encoder()
        for m, v in self._moments.values():
            cmd.clear_buffer(m)
            cmd.clear_buffer(v)
        self._device.submit_command_buffer(cmd.finish())
        self.t = 0

    def _is_stale(self) -> bool:
        """True if the bundle re-uploaded (buffer identities or sizes changed) since binding."""
        sig = self._bundle_signature()
        return any((a is not b) if isinstance(a, spy.Buffer) else (a != b) for a, b in zip(sig, self._signature))

    def _check_bundle(self) -> None:
        if self._is_stale():
            warnings.warn(
                "GPUVolumeOptimizer: the VolumeBundle re-uploaded its buffers; "
                "reallocating and resetting the Adam state",
                RuntimeWarning,
                stacklevel=3,
            )
            self._allocate()
            self.reset_state()

    @property
    def moment1_buffer(self) -> spy.Buffer:
        return self._moments["sigma_t"][0]

    @property
    def moment2_buffer(self) -> spy.Buffer:
        return self._moments["sigma_t"][1]

    @property
    def albedo_moment1_buffer(self) -> spy.Buffer:
        return self._moments["albedo"][0]

    @property
    def albedo_moment2_buffer(self) -> spy.Buffer:
        return self._moments["albedo"][1]

    def rebind(self, reset_state: bool = True) -> None:
        """Rebind to the bundle's current buffers after a re-upload (e.g. a resolution change).

        reset_state=True zeros the moments and restarts the step count (what Dr.Jit's optimizers
        do when a parameter changes shape); False zeros the moments but keeps the step count. To
        carry moments over a re-upload, use `export_state` / `import_state` instead."""
        if reset_state:
            self._allocate()
            self.reset_state()
        else:
            self.import_state({})

    # ------------------------------------------------------------------ state transfer

    def export_state(self) -> dict[int, VolumeState]:
        """Download the Adam moments of every optimized volume, in the bundle's current layout:
        {volume_index: {field: (m, v)}}, arrays shaped like `read_params(i, field)`. Call it
        before a topology change; it must still match the bundle's buffers (no re-upload since)."""
        if self._is_stale():
            raise RuntimeError("export_state: the bundle re-uploaded since the optimizer was bound")
        out: dict[int, VolumeState] = {i: {} for i in self.volume_indices}
        for f in FIELDS:
            ranges = [r for r in self._ranges[f] if r[2] > 0]
            if not ranges:
                continue
            m_raw = self._moments[f][0].to_numpy().view(np.float32)
            v_raw = self._moments[f][1].to_numpy().view(np.float32)
            for i, begin, count in ranges:
                shape = self.bundle._param_shape(i, f)
                out[i][f] = (
                    m_raw[begin : begin + count].reshape(shape).copy(),
                    v_raw[begin : begin + count].reshape(shape).copy(),
                )
        return out

    def import_state(self, state: dict[int, VolumeState]) -> None:
        """Rebind to the bundle's current buffers (after an `upload()`) and load the moments from
        `state` (as from `export_state`, possibly remapped to a new topology). The step counter
        is kept; no warning. Volumes or fields missing from `state` start with zero moments."""
        self._allocate()
        host = {
            f: (
                np.zeros(int(self._moments[f][0].size) // 4, dtype=np.float32),
                np.zeros(int(self._moments[f][1].size) // 4, dtype=np.float32),
            )
            for f in FIELDS
        }
        for f in FIELDS:
            for i, begin, count in self._ranges[f]:
                entry = state.get(i, {}).get(f)
                if entry is None or count == 0:
                    continue
                m, v = (np.asarray(a, dtype=np.float32).reshape(-1) for a in entry)
                if m.size != count or v.size != count:
                    raise ValueError(f"import_state: volume {i} {f} has {m.size} moments, expected {count}")
                host[f][0][begin : begin + count] = m
                host[f][1][begin : begin + count] = v
        cmd = self._device.create_command_encoder()
        for f in FIELDS:
            cmd.upload_buffer_data(self._moments[f][0], 0, host[f][0])
            cmd.upload_buffer_data(self._moments[f][1], 0, host[f][1])
        self._device.submit_command_buffer(cmd.finish())
        self._device.wait()

    # ------------------------------------------------------------------ step

    def record_step(
        self,
        cmd: spy.CommandEncoder,
        *,
        zero_grad: bool = False,
        refresh_majorants: bool = True,
        lr_scale: float = 1.0,
    ) -> None:
        """Record one in-place Adam update (and optional fused zero_grad + majorant refresh)
        into an existing `CommandEncoder` with zero extra submission or synchronization."""
        self._check_bundle()
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        bundle = self.bundle
        groups = {
            "sigma_t": (
                bundle.grid_data_buffer,
                bundle.grid_grad_buffer,
                self.lr * lr_scale,
                self.min_value,
                self.max_value,
            ),
            "albedo": (
                bundle.albedo_data_buffer,
                bundle.albedo_grad_buffer,
                self.albedo_lr * lr_scale,
                self.albedo_min,
                self.albedo_max,
            ),
        }
        ep_name = "adam_step_fused_zero" if zero_grad else "adam_step"
        for f in FIELDS:
            params, grads, lr, lo, hi = groups[f]
            m, v = self._moments[f]
            for idx_r, (_, begin, count) in enumerate(self._ranges[f]):
                if count <= 0:
                    continue
                kkey = (bool(zero_grad), f, idx_r)
                fk = self._adam_fks.get(kkey)
                if fk is None:
                    fk = FastKernel.from_module(self._device, self._module, ep_name, tg=(64, 1, 1))
                    fk.bind(
                        params=params,
                        grads=grads,
                        moment1=m,
                        moment2=v,
                        begin=int(begin),
                        count=int(count),
                        beta1=float(self.beta1),
                        beta2=float(self.beta2),
                        eps=float(self.eps),
                        min_value=float(lo),
                        max_value=float(hi),
                    )
                    self._adam_fks[kkey] = fk
                ep = fk.ep_cur
                ep["lr"] = float(lr)
                ep["bias_correction1"] = float(bc1)
                ep["bias_correction2"] = float(bc2)
                fk.dispatch_threads(cmd, int(count))
        if refresh_majorants:
            bundle.refresh_majorants(cmd, self.volume_indices)

    def step(self, *, zero_grad: bool = False, lr_scale: float = 1.0) -> None:
        """One Adam update of all optimized ranges in place, then a majorant refresh.

        Recorded into one command encoder and submitted without waiting; later GPU work on the
        same device (renders, readbacks) is ordered after it.
        """
        cmd = self._device.create_command_encoder()
        self.record_step(cmd, zero_grad=zero_grad, refresh_majorants=True, lr_scale=lr_scale)
        self._device.submit_command_buffer(cmd.finish())
