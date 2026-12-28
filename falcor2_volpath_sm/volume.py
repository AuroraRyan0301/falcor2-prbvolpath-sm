# SPDX-License-Identifier: Apache-2.0
"""Participating media descriptors and differentiable 3D volume grids for Falcor2."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import slangpy as spy

MEDIUM_TYPE_HOMOGENEOUS = 0
MEDIUM_TYPE_HETEROGENEOUS = 1

# Exact 96-byte (6 x 16-byte) layout matching `VolumeDesc` in `volpath_sm/volume.slang`.
_VOLUME_DESC_STRUCT = struct.Struct("<3fI3ff3ff3ff3II4I")
assert _VOLUME_DESC_STRUCT.size == 96


def _to_float3(val: float | Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    if isinstance(val, (int, float)):
        v = float(val)
        return (v, v, v)
    arr = np.asarray(val, dtype=np.float32).reshape(-1)
    if arr.size == 1:
        v = float(arr[0])
        return (v, v, v)
    if arr.size != 3:
        raise ValueError(f"Expected scalar or 3-element vector, got shape {arr.shape}")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


@dataclass
class HomogeneousVolume:
    """Homogeneous participating medium bounded by an axis-aligned box."""

    aabb_min: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    aabb_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sigma_t: float | tuple[float, float, float] = (1.0, 1.0, 1.0)
    albedo: float | tuple[float, float, float] = (0.8, 0.8, 0.8)
    scale: float = 1.0
    anisotropy: float = 0.0
    use_nee: bool = True

    def pack_desc(self, grid_offset: int = 0) -> bytes:
        bmin = _to_float3(self.aabb_min)
        bmax = _to_float3(self.aabb_max)
        st = _to_float3(self.sigma_t)
        alb = _to_float3(self.albedo)
        majorant = max(st) * float(self.scale)
        return _VOLUME_DESC_STRUCT.pack(
            bmin[0], bmin[1], bmin[2], MEDIUM_TYPE_HOMOGENEOUS,
            bmax[0], bmax[1], bmax[2], float(self.scale),
            st[0], st[1], st[2], float(majorant),
            alb[0], alb[1], alb[2], float(self.anisotropy),
            1, 1, 1, 1,
            int(grid_offset), 1 if self.use_nee else 0, 0, 0,
        )


@dataclass
class HeterogeneousVolume:
    """Differentiable heterogeneous participating medium backed by a 3D extinction grid.

    `sigma_t_grid` must have shape `(nx, ny, nz)` (1-channel achromatic) or
    `(nx, ny, nz, C)` where `C` is 1 or 3 (chromatic RGB extinction).
    """

    sigma_t_grid: np.ndarray
    aabb_min: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    aabb_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    albedo: float | tuple[float, float, float] = (0.8, 0.8, 0.8)
    scale: float = 1.0
    anisotropy: float = 0.0
    use_nee: bool = True
    majorant_scale: float = 1.05
    min_majorant: float = 1e-4

    def __post_init__(self) -> None:
        arr = np.asarray(self.sigma_t_grid, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., None]
        if arr.ndim != 4 or arr.shape[-1] not in (1, 3):
            raise ValueError(
                f"sigma_t_grid must have shape (nx, ny, nz) or (nx, ny, nz, 1|3), got {arr.shape}"
            )
        self.sigma_t_grid = np.ascontiguousarray(arr, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return tuple(int(x) for x in self.sigma_t_grid.shape)

    @property
    def dims(self) -> tuple[int, int, int]:
        return (int(self.sigma_t_grid.shape[0]), int(self.sigma_t_grid.shape[1]), int(self.sigma_t_grid.shape[2]))

    @property
    def channels(self) -> int:
        return int(self.sigma_t_grid.shape[3])

    @property
    def num_floats(self) -> int:
        return int(self.sigma_t_grid.size)

    def compute_majorant(self) -> float:
        """Compute a strictly bounding scalar majorant across all voxels and channels.

        A small headroom factor (`majorant_scale > 1`) ensures `sigma_n > 0`
        everywhere so ratio-tracking shadow-ray transmittance adjoints are well-defined
        even at maximum-density voxels.
        """
        max_val = float(np.max(self.sigma_t_grid)) if self.sigma_t_grid.size > 0 else 0.0
        return max(max_val * float(self.scale) * float(self.majorant_scale), float(self.min_majorant))

    def pack_desc(self, grid_offset: int) -> bytes:
        bmin = _to_float3(self.aabb_min)
        bmax = _to_float3(self.aabb_max)
        alb = _to_float3(self.albedo)
        nx, ny, nz = self.dims
        majorant = self.compute_majorant()
        return _VOLUME_DESC_STRUCT.pack(
            bmin[0], bmin[1], bmin[2], MEDIUM_TYPE_HETEROGENEOUS,
            bmax[0], bmax[1], bmax[2], float(self.scale),
            0.0, 0.0, 0.0, float(majorant),
            alb[0], alb[1], alb[2], float(self.anisotropy),
            nx, ny, nz, self.channels,
            int(grid_offset), 1 if self.use_nee else 0, 0, 0,
        )


@dataclass
class VolumeBundle:
    """GPU buffers packing one or more participating media for Falcor2 shaders."""

    device: spy.Device
    volumes: list[HomogeneousVolume | HeterogeneousVolume] = field(default_factory=list)

    _volume_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _grid_data_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _grid_grad_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _grid_offsets: list[int] = field(default_factory=list, init=False, repr=False)
    _total_grid_floats: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.upload()

    def upload(self) -> None:
        """Pack descriptors and voxel grids and upload them to GPU buffers."""
        self._grid_offsets = []
        grid_chunks: list[np.ndarray] = []
        desc_bytes = bytearray()
        offset = 0

        for vol in self.volumes:
            self._grid_offsets.append(offset)
            desc_bytes.extend(vol.pack_desc(grid_offset=offset))
            if isinstance(vol, HeterogeneousVolume):
                flat = np.ascontiguousarray(vol.sigma_t_grid.reshape(-1), dtype=np.float32)
                grid_chunks.append(flat)
                offset += int(flat.size)

        if len(self.volumes) == 0:
            # Dummy 1-entry buffer so Slang StructuredBuffer binding is always valid
            desc_bytes.extend(HomogeneousVolume(sigma_t=0.0, albedo=0.0).pack_desc(0))

        self._total_grid_floats = max(offset, 1)
        if grid_chunks:
            packed_grid = np.ascontiguousarray(np.concatenate(grid_chunks), dtype=np.float32)
        else:
            packed_grid = np.zeros((1,), dtype=np.float32)

        desc_arr = np.frombuffer(desc_bytes, dtype=np.uint8).copy()
        self._volume_buffer = self.device.create_buffer(
            size=desc_arr.nbytes,
            struct_size=_VOLUME_DESC_STRUCT.size,
            usage=spy.BufferUsage.shader_resource,
            data=desc_arr,
        )

        self._grid_data_buffer = self.device.create_buffer(
            size=packed_grid.nbytes,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.copy_destination,
            data=packed_grid,
        )

        self._grid_grad_buffer = self.device.create_buffer(
            size=self._total_grid_floats * 4,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
            data=np.zeros((self._total_grid_floats,), dtype=np.float32),
        )

    def update_grid(self, volume_index: int, new_grid: np.ndarray) -> None:
        """Update a heterogeneous volume's extinction grid and refresh GPU buffers."""
        vol = self.volumes[volume_index]
        if not isinstance(vol, HeterogeneousVolume):
            raise TypeError(f"Volume {volume_index} is not a HeterogeneousVolume")
        arr = np.asarray(new_grid, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., None]
        if arr.shape != vol.shape:
            raise ValueError(f"Expected grid shape {vol.shape}, got {arr.shape}")
        vol.sigma_t_grid = np.ascontiguousarray(arr, dtype=np.float32)
        self.upload()

    def zero_grad(self) -> None:
        """Reset all voxel extinction gradients to zero on the GPU."""
        assert self._grid_grad_buffer is not None
        self._grid_grad_buffer.copy_from_numpy(
            np.zeros((self._total_grid_floats,), dtype=np.float32)
        )

    def read_grad(self, volume_index: int = 0) -> np.ndarray:
        """Download accumulated extinction gradient for `volumes[volume_index]`."""
        vol = self.volumes[volume_index]
        if not isinstance(vol, HeterogeneousVolume):
            raise TypeError(f"Volume {volume_index} is not a HeterogeneousVolume")
        assert self._grid_grad_buffer is not None
        raw = self._grid_grad_buffer.to_numpy().view(np.float32)
        off = self._grid_offsets[volume_index]
        return raw[off : off + vol.num_floats].reshape(vol.shape).copy()

    @property
    def volume_count(self) -> int:
        return len(self.volumes)

    @property
    def volume_buffer(self) -> spy.Buffer:
        assert self._volume_buffer is not None
        return self._volume_buffer

    @property
    def grid_data_buffer(self) -> spy.Buffer:
        assert self._grid_data_buffer is not None
        return self._grid_data_buffer

    @property
    def grid_grad_buffer(self) -> spy.Buffer:
        assert self._grid_grad_buffer is not None
        return self._grid_grad_buffer

    def media_binding(self) -> dict[str, spy.Buffer]:
        """Return the kernel binding for the `media` entry-point parameter.

        Mirrors the `MediaData` struct in `slang/volpath_sm/volume.slang`. The keys must
        match that struct's field names exactly (`volumes`, `grid_data`, `grid_grad`);
        if you add, remove or rename a field on one side, change the other as well.
        """
        return {
            "volumes": self.volume_buffer,
            "grid_data": self.grid_data_buffer,
            "grid_grad": self.grid_grad_buffer,
        }
