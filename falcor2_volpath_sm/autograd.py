# SPDX-License-Identifier: Apache-2.0
"""Optimizers and optional PyTorch autograd bridge for Falcor2 volume rendering."""

from __future__ import annotations

from typing import Any

import falcor2 as f2
import numpy as np

from .integrator import PRBVolpathSMIntegrator
from .volume import VolumeBundle


class VolumeAdamOptimizer:
    """Lightweight Adam optimizer for 3D volume grids with positivity clamping."""

    def __init__(
        self,
        shape: tuple[int, ...],
        lr: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        min_value: float = 0.0,
        max_value: float = 100.0,
    ) -> None:
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self.m = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.t = 0

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self.t += 1
        g = np.nan_to_num(np.asarray(grad, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (g * g)
        m_hat = self.m / (1.0 - self.beta1**self.t)
        v_hat = self.v / (1.0 - self.beta2**self.t)
        updated = params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return np.clip(updated, self.min_value, self.max_value).astype(np.float32)


def make_torch_render_function() -> Any:
    """Return a `torch.autograd.Function` subclass wrapping `PRBVolpathSMIntegrator`.

    Imports PyTorch lazily so `falcor2_volpath_sm` works without PyTorch installed.
    """
    import torch

    class _Falcor2VolumeRenderFn(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx: Any,
            sigma_t_grid: "torch.Tensor",
            integrator: PRBVolpathSMIntegrator,
            scene: f2.Scene,
            camera: f2.Camera,
            volumes: VolumeBundle,
            volume_index: int,
            spp: int,
            spp_grad: int,
            seed: int,
            seed_grad: int,
            is_orthographic: bool,
        ) -> "torch.Tensor":
            grid_np = sigma_t_grid.detach().cpu().numpy().astype(np.float32)
            volumes.update_grid(volume_index, grid_np)
            img_np = integrator.render(
                scene=scene,
                camera=camera,
                volumes=volumes,
                spp=spp,
                seed=seed,
                is_orthographic=is_orthographic,
            )
            ctx.integrator = integrator
            ctx.scene = scene
            ctx.camera = camera
            ctx.volumes = volumes
            ctx.volume_index = volume_index
            ctx.spp_grad = spp_grad
            ctx.seed_grad = seed_grad
            ctx.is_orthographic = is_orthographic
            ctx.orig_shape = tuple(sigma_t_grid.shape)
            ctx.orig_device = sigma_t_grid.device
            ctx.orig_dtype = sigma_t_grid.dtype
            return torch.from_numpy(img_np).to(device=sigma_t_grid.device, dtype=sigma_t_grid.dtype)

        @staticmethod
        def backward(ctx: Any, grad_output: "torch.Tensor") -> tuple[Any, ...]:  # type: ignore[override]
            grad_img = grad_output.detach().cpu().numpy().astype(np.float32)
            ctx.integrator.render_backward(
                scene=ctx.scene,
                camera=ctx.camera,
                volumes=ctx.volumes,
                image_grad=grad_img,
                spp=ctx.spp_grad,
                seed=ctx.seed_grad,
                is_orthographic=ctx.is_orthographic,
                zero_grad=True,
            )
            grad_grid = ctx.volumes.read_grad(ctx.volume_index).reshape(ctx.orig_shape)
            grad_tensor = torch.from_numpy(grad_grid).to(
                device=ctx.orig_device, dtype=ctx.orig_dtype
            )
            return (grad_tensor, None, None, None, None, None, None, None, None, None, None)

    return _Falcor2VolumeRenderFn
