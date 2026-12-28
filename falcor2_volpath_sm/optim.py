# SPDX-License-Identifier: Apache-2.0
"""GPU-resident Adam for the parameters of a `VolumeBundle` (dense grids and adaptive bricks).

Parameters (`grid_data`), gradients (`grid_grad`) and the Adam moments stay on the GPU. One
`step()` records `adam_step` for every optimized volume range plus the majorant refresh into a
single command encoder and submits it: no host transfers, no buffer allocation. Topology is
fixed; see "Phase 2 contract" in docs/adaptive_grid.md.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import slangpy as spy

from .media_tools import get_media_tools_module
from .volume import VolumeBundle, _is_grid_volume

_RW_USAGE = (
    spy.BufferUsage.unordered_access
    | spy.BufferUsage.shader_resource
    | spy.BufferUsage.copy_source
    | spy.BufferUsage.copy_destination
)


class GPUVolumeOptimizer:
    """Adam with clamping to [min_value, max_value], mirroring `VolumeAdamOptimizer` on the GPU.

    Usage per iteration: `bundle.zero_grad()`, accumulate gradients with
    `render_backward(..., zero_grad=False)` over all views, then `step()`. Gradients are read
    from `bundle.grid_grad_buffer` as they are; `step()` does not clear them.

    `volume_indices=None` optimizes every dense and adaptive volume of the bundle. If the bundle
    re-uploads (`upload`, `update_grid`, `update_params`), the next `step()` warns,
    reallocates the moments and restarts from t = 0.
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
    ) -> None:
        self.bundle = bundle
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self._requested_indices = None if volume_indices is None else [int(i) for i in volume_indices]
        self._device = bundle.device
        self._module = get_media_tools_module(self._device)
        self.t = 0
        self._allocate()

    # ------------------------------------------------------------------ state

    def _resolve_indices(self) -> list[int]:
        vols = self.bundle.volumes
        if self._requested_indices is None:
            return [i for i, v in enumerate(vols) if _is_grid_volume(v)]
        for i in self._requested_indices:
            if not 0 <= i < len(vols) or not _is_grid_volume(vols[i]):
                raise ValueError(f"Volume {i} is not a dense or adaptive volume with parameters")
        return list(self._requested_indices)

    def _allocate(self) -> None:
        grid = self.bundle.grid_data_buffer
        self._grid_buffer = grid
        self._grid_bytes = int(grid.size)
        self.volume_indices = self._resolve_indices()
        self._ranges = [(i, *self.bundle.param_range(i)) for i in self.volume_indices]
        self._m = self._device.create_buffer(size=self._grid_bytes, struct_size=4, usage=_RW_USAGE)
        self._v = self._device.create_buffer(size=self._grid_bytes, struct_size=4, usage=_RW_USAGE)
        self.reset_state()

    def reset_state(self) -> None:
        """Zero both moment buffers on the GPU and restart the step counter."""
        cmd = self._device.create_command_encoder()
        cmd.clear_buffer(self._m)
        cmd.clear_buffer(self._v)
        self._device.submit_command_buffer(cmd.finish())
        self.t = 0

    def _check_bundle(self) -> None:
        grid = self.bundle.grid_data_buffer
        if grid is not self._grid_buffer or int(grid.size) != self._grid_bytes:
            warnings.warn(
                "GPUVolumeOptimizer: the VolumeBundle re-uploaded its buffers; "
                "reallocating and resetting the Adam state",
                RuntimeWarning,
                stacklevel=3,
            )
            self._allocate()

    @property
    def moment1_buffer(self) -> spy.Buffer:
        return self._m

    @property
    def moment2_buffer(self) -> spy.Buffer:
        return self._v

    # ------------------------------------------------------------------ step

    def step(self) -> None:
        """One Adam update of all optimized ranges in place, then a majorant refresh.

        Recorded into one command encoder and submitted without waiting; later GPU work on the
        same device (renders, readbacks) is ordered after it.
        """
        self._check_bundle()
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        bundle = self.bundle
        cmd = self._device.create_command_encoder()
        for _, begin, count in self._ranges:
            if count <= 0:
                continue
            self._module.adam_step.dispatch(
                thread_count=spy.uint3(count, 1, 1),
                params=bundle.grid_data_buffer,
                grads=bundle.grid_grad_buffer,
                moment1=self._m,
                moment2=self._v,
                begin=int(begin),
                count=int(count),
                lr=self.lr,
                beta1=self.beta1,
                beta2=self.beta2,
                eps=self.eps,
                bias_correction1=bc1,
                bias_correction2=bc2,
                min_value=self.min_value,
                max_value=self.max_value,
                command_encoder=cmd,
            )
        bundle.refresh_majorants(cmd, self.volume_indices)
        self._device.submit_command_buffer(cmd.finish())
