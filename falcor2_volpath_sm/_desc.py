# SPDX-License-Identifier: Apache-2.0
"""Byte layout of `VolumeDesc` shared by all medium types (no GPU dependencies)."""

from __future__ import annotations

import struct
from typing import Sequence

import numpy as np

MEDIUM_TYPE_HOMOGENEOUS = 0
MEDIUM_TYPE_HETEROGENEOUS = 1
MEDIUM_TYPE_ADAPTIVE = 2

# Exact 112-byte (7 x 16-byte) layout matching `VolumeDesc` in `volpath_sm/volume.slang`.
# Fields: aabb_min, medium_type | aabb_max, scale | const_sigma_t, majorant |
#         albedo, anisotropy | grid_dims, grid_channels |
#         grid_offset, use_nee, brick_offset, max_depth |
#         albedo_offset, has_albedo_grid, majorant_grid_offset, majorant_cell_factor
# (majorant_grid_offset: float index of a dense volume's coarse majorant grid in
#  MediaData.majorant_grid; majorant_cell_factor: F voxels per cell edge, 0 = one global majorant)
_VOLUME_DESC_STRUCT = struct.Struct("<3fI3ff3ff3ff3II4I4I")
assert _VOLUME_DESC_STRUCT.size == 112
VOLUME_DESC_BYTES = _VOLUME_DESC_STRUCT.size
# Byte offset of VolumeDesc.majorant (written in place by dense_write_majorant).
VOLUME_DESC_MAJORANT_OFFSET = 44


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
