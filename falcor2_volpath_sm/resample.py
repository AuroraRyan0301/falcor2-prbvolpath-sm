# SPDX-License-Identifier: Apache-2.0
"""Dense grid resampling (phase 3c): trilinear upsampling of a dense volume inside a
`VolumeBundle`, as the old Mitsuba driver did (`python/optimize.py: upsample_grid`).

The old code calls `scipy.ndimage.zoom(values, factors, order=1, mode="nearest", prefilter=False,
grid_mode=True)`: output cell centers map to input coordinates `(o + 0.5) * n_in / n_out - 0.5`,
clamped to `[0, n_in - 1]`, then linear interpolation per axis. That is exactly our dense field
(cell-centered, clamped trilinear) sampled at the new cell centers, so an upsampled grid renders
the same field up to the new resolution's interpolation. `zoom_linear` implements it in NumPy
(the image has no SciPy).

On upsampling the old driver assigned new tensors to the Dr.Jit Adam optimizer; a shape change
resets that parameter's state (moments and step count). `upsample_dense_volume` mirrors this
with `GPUVolumeOptimizer.rebind(reset_state=True)`. (The old learning-rate halving after each
upsampling step is part of the training schedule, see `examples/astronaut.py`.)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .volume import HeterogeneousVolume, VolumeBundle


def _axis_weights(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = (np.arange(n_out, dtype=np.float64) + 0.5) * (n_in / n_out) - 0.5
    x = np.clip(x, 0.0, n_in - 1)
    i0 = np.floor(x).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_in - 1)
    return i0, i1, x - i0


def zoom_linear(arr: np.ndarray, new_dims: Sequence[int]) -> np.ndarray:
    """Resample the first 3 axes of an (nx, ny, nz[, C]) array to `new_dims` with
    `scipy.ndimage.zoom(order=1, mode="nearest", prefilter=False, grid_mode=True)` semantics
    (cell-centered, edge-clamped linear interpolation, separable). Returns float32."""
    a = np.asarray(arr, dtype=np.float32)
    squeeze = a.ndim == 3
    if squeeze:
        a = a[..., None]
    if a.ndim != 4 or len(new_dims) != 3:
        raise ValueError(f"expected (nx, ny, nz[, C]) and 3 new dims, got {a.shape} and {tuple(new_dims)}")
    out = a
    for axis, n_out in enumerate(int(n) for n in new_dims):
        n_in = out.shape[axis]
        if n_in == n_out:
            continue
        i0, i1, w = _axis_weights(n_in, n_out)
        shape = [1] * out.ndim
        shape[axis] = n_out
        w = w.astype(np.float32).reshape(shape)
        out = np.take(out, i0, axis=axis) * (np.float32(1.0) - w) + np.take(out, i1, axis=axis) * w
    out = np.ascontiguousarray(out, dtype=np.float32)
    return out[..., 0] if squeeze else out


def upsample_dense_volume(
    bundle: VolumeBundle,
    volume_index: int,
    new_dims: int | Sequence[int],
    optimizer=None,
) -> dict:
    """Resize dense volume `volume_index` (sigma and, if present, the albedo grid) to `new_dims`
    by `zoom_linear`, re-upload the bundle (majorants refreshed) and rebind `optimizer`
    (a `GPUVolumeOptimizer`) with a reset Adam state (moments and step count, as Dr.Jit on a
    shape change). The current GPU parameters are downloaded first. Returns {old_dims, new_dims}."""
    vol = bundle.volumes[volume_index]
    if not isinstance(vol, HeterogeneousVolume):
        raise TypeError(f"Volume {volume_index} is not a dense HeterogeneousVolume")
    dims = (int(new_dims),) * 3 if np.isscalar(new_dims) else tuple(int(n) for n in new_dims)
    bundle.download_params([volume_index])
    old = vol.dims
    vol.sigma_t_grid = zoom_linear(vol.sigma_t_grid, dims)
    if vol.albedo_grid is not None:
        vol.albedo_grid = zoom_linear(vol.albedo_grid, dims)
    bundle.upload()
    if optimizer is not None:
        optimizer.rebind(reset_state=True)
    return {"old_dims": tuple(old), "new_dims": dims}
