# SPDX-License-Identifier: Apache-2.0
"""Thin wrappers around the kernels in `slang/volpath_sm/media_tools.slang`.

The debug kernels evaluate the shader-side medium functions (`medium_eval_sigma_t`,
`medium_accumulate_grad`, `MajorantIterator`) for arbitrary points and rays, so tests can
compare them against the NumPy reference. They work for every medium type.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import slangpy as spy

MEDIA_TOOLS_MODULE = "volpath_sm/media_tools.slang"

# Per-device module cache: {id(device): (device, module)}. Keeping the device in the value
# guards against id reuse after a device is destroyed.
_MODULE_CACHE: dict[int, tuple[Any, spy.Module]] = {}


def get_media_tools_module(device: spy.Device) -> spy.Module:
    """Load (once per device) the media maintenance / debug kernel module."""
    hit = _MODULE_CACHE.get(id(device))
    if hit is not None and hit[0] is device:
        return hit[1]
    module = spy.Module.load_from_file(device, MEDIA_TOOLS_MODULE)
    _MODULE_CACHE[id(device)] = (device, module)
    return module


def _float4_buffer(device: spy.Device, xyz: np.ndarray, w: np.ndarray | float = 0.0) -> spy.Buffer:
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    arr = np.zeros((xyz.shape[0], 4), dtype=np.float32)
    arr[:, :3] = xyz
    arr[:, 3] = w
    return device.create_buffer(
        size=arr.nbytes,
        struct_size=16,
        usage=spy.BufferUsage.shader_resource,
        data=arr.reshape(-1),
    )


def _rw_buffer(device: spy.Device, count: int, stride: int) -> spy.Buffer:
    return device.create_buffer(
        size=max(count, 1) * stride,
        struct_size=stride,
        usage=(
            spy.BufferUsage.unordered_access
            | spy.BufferUsage.shader_resource
            | spy.BufferUsage.copy_source
            | spy.BufferUsage.copy_destination
        ),
        data=np.zeros((max(count, 1) * stride // 4,), dtype=np.uint32),
    )


def eval_points(volumes, volume_index: int, points: np.ndarray) -> np.ndarray:
    """GPU `medium_eval_sigma_t` of `volumes.volumes[volume_index]` at world points -> (n, 3)."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    n = int(pts.shape[0])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    device = volumes.device
    module = get_media_tools_module(device)
    out = _rw_buffer(device, n, 16)
    module.debug_eval_points.dispatch(
        thread_count=spy.uint3(n, 1, 1),
        media=volumes.media_binding(),
        volume_index=int(volume_index),
        positions=_float4_buffer(device, pts),
        sigma_out=out,
        count=n,
    )
    return out.to_numpy().view(np.float32).reshape(n, 4)[:, :3].copy()


def accumulate_points(
    volumes,
    volume_index: int,
    points: np.ndarray,
    d_sigma_t: np.ndarray,
    zero_grad: bool = True,
) -> np.ndarray:
    """GPU `medium_accumulate_grad(media, vol, p_i, d_sigma_t_i, 0)` for every point, then
    return `volumes.read_grad(volume_index)`."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    dst = np.asarray(d_sigma_t, dtype=np.float32).reshape(-1, 3)
    if dst.shape[0] != pts.shape[0]:
        raise ValueError("points and d_sigma_t must have the same length")
    if zero_grad:
        volumes.zero_grad()
    n = int(pts.shape[0])
    if n > 0:
        device = volumes.device
        module = get_media_tools_module(device)
        module.debug_accumulate_points.dispatch(
            thread_count=spy.uint3(n, 1, 1),
            media=volumes.media_binding(),
            volume_index=int(volume_index),
            positions=_float4_buffer(device, pts),
            d_sigma_t=_float4_buffer(device, dst),
            count=n,
        )
    return volumes.read_grad(volume_index)


def eval_albedo_points(volumes, volume_index: int, points: np.ndarray) -> np.ndarray:
    """GPU albedo field (`debug_eval_albedo_points`) of a volume at world points -> (n, 3)."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    n = int(pts.shape[0])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    device = volumes.device
    module = get_media_tools_module(device)
    out = _rw_buffer(device, n, 16)
    module.debug_eval_albedo_points.dispatch(
        thread_count=spy.uint3(n, 1, 1),
        media=volumes.media_binding(),
        volume_index=int(volume_index),
        positions=_float4_buffer(device, pts),
        albedo_out=out,
        count=n,
    )
    return out.to_numpy().view(np.float32).reshape(n, 4)[:, :3].copy()


def accumulate_points_full(
    volumes,
    volume_index: int,
    points: np.ndarray,
    d_sigma_t: np.ndarray,
    d_sigma_s: np.ndarray,
    zero_grad: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """GPU `medium_accumulate_grad(media, vol, p_i, d_sigma_t_i, d_sigma_s_i)` for every point
    (`debug_accumulate_points_full`) -> (extinction gradient, albedo gradient or None) as from
    `read_grad(volume_index, field)`."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    dst = np.asarray(d_sigma_t, dtype=np.float32).reshape(-1, 3)
    dss = np.asarray(d_sigma_s, dtype=np.float32).reshape(-1, 3)
    if dst.shape[0] != pts.shape[0] or dss.shape[0] != pts.shape[0]:
        raise ValueError("points, d_sigma_t and d_sigma_s must have the same length")
    if zero_grad:
        volumes.zero_grad()
    n = int(pts.shape[0])
    if n > 0:
        device = volumes.device
        module = get_media_tools_module(device)
        module.debug_accumulate_points_full.dispatch(
            thread_count=spy.uint3(n, 1, 1),
            media=volumes.media_binding(),
            volume_index=int(volume_index),
            positions=_float4_buffer(device, pts),
            d_sigma_t=_float4_buffer(device, dst),
            d_sigma_s=_float4_buffer(device, dss),
            count=n,
        )
    vol = volumes.volumes[volume_index]
    g_alb = volumes.read_grad(volume_index, "albedo") if vol.has_albedo_grid else None
    return volumes.read_grad(volume_index), g_alb


def trace_segments(
    volumes,
    volume_index: int,
    origins: np.ndarray,
    directions: np.ndarray,
    t_min: np.ndarray | float,
    t_max: np.ndarray | float,
    max_segments: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run `MajorantIterator` on rays.

    Returns `(segments, counts)`: segments (n, max_segments, 3) holding (t0, t1, kappa) for the
    first min(count, max_segments) segments of each ray, and counts (n,) with the total number of
    segments the iterator yielded (may exceed `max_segments`).
    """
    o = np.asarray(origins, dtype=np.float32).reshape(-1, 3)
    d = np.asarray(directions, dtype=np.float32).reshape(-1, 3)
    n = int(o.shape[0])
    if d.shape[0] != n:
        raise ValueError("origins and directions must have the same length")
    tmin = np.broadcast_to(np.asarray(t_min, dtype=np.float32), (n,))
    tmax = np.broadcast_to(np.asarray(t_max, dtype=np.float32), (n,))
    max_segments = int(max_segments)
    if n == 0:
        return np.zeros((0, max_segments, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint32)
    device = volumes.device
    module = get_media_tools_module(device)
    seg_buf = _rw_buffer(device, n * max_segments, 16)
    cnt_buf = _rw_buffer(device, n, 4)
    module.debug_trace_segments.dispatch(
        thread_count=spy.uint3(n, 1, 1),
        media=volumes.media_binding(),
        volume_index=int(volume_index),
        ray_origin_tmin=_float4_buffer(device, o, tmin),
        ray_dir_tmax=_float4_buffer(device, d, tmax),
        segments=seg_buf,
        segment_counts=cnt_buf,
        count=n,
        max_segments=max_segments,
    )
    segs = seg_buf.to_numpy().view(np.float32)[: n * max_segments * 4].reshape(n, max_segments, 4)[..., :3].copy()
    counts = cnt_buf.to_numpy().view(np.uint32)[:n].copy()
    return segs, counts
