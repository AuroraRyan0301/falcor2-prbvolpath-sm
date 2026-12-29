# SPDX-License-Identifier: Apache-2.0
"""Participating media descriptors and differentiable 3D volume grids for Falcor2."""

from __future__ import annotations

from ._fast_dispatch import FastKernel

from dataclasses import dataclass, field

import numpy as np
import slangpy as spy

from ._desc import (
    _VOLUME_DESC_STRUCT,
    MEDIUM_TYPE_ADAPTIVE,
    MEDIUM_TYPE_HETEROGENEOUS,
    MEDIUM_TYPE_HOMOGENEOUS,
    _to_float3,
)
from .adaptive import (
    ADAPTIVE_NODE_BYTES,
    NODE_INDEX_MASK,
    NODE_TYPE_SHIFT,
    AdaptiveVolume,
)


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
            0, 0, 0, 0,
        )


@dataclass
class HeterogeneousVolume:
    """Differentiable heterogeneous participating medium backed by a 3D extinction grid.

    `sigma_t_grid` must have shape `(nx, ny, nz)` (1-channel achromatic) or
    `(nx, ny, nz, C)` where `C` is 1 or 3 (chromatic RGB extinction).

    `albedo_grid` (optional) is a spatially varying RGB albedo of shape `(nx, ny, nz, 3)` (same
    dims; 1 channel broadcasts), interpolated like sigma but unscaled and unclamped. Without it
    the constant `albedo` is used (sigma_s = albedo * sigma_t either way).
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
    albedo_grid: np.ndarray | None = None
    majorant_cell_factor: int = 0

    def __post_init__(self) -> None:
        self.majorant_cell_factor = int(self.majorant_cell_factor)
        if self.majorant_cell_factor < 0:
            raise ValueError("majorant_cell_factor must be >= 0")
        arr = np.asarray(self.sigma_t_grid, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., None]
        if arr.ndim != 4 or arr.shape[-1] not in (1, 3):
            raise ValueError(
                f"sigma_t_grid must have shape (nx, ny, nz) or (nx, ny, nz, 1|3), got {arr.shape}"
            )
        self.sigma_t_grid = np.ascontiguousarray(arr, dtype=np.float32)
        if self.albedo_grid is not None:
            alb = np.asarray(self.albedo_grid, dtype=np.float32)
            if alb.ndim == 3:
                alb = alb[..., None]
            if alb.ndim != 4 or alb.shape[:3] != arr.shape[:3] or alb.shape[3] not in (1, 3):
                raise ValueError(f"albedo_grid must have shape {arr.shape[:3] + (3,)}, got {alb.shape}")
            if alb.shape[3] == 1:
                alb = np.repeat(alb, 3, axis=3)
            self.albedo_grid = np.ascontiguousarray(alb, dtype=np.float32)

    @property
    def has_albedo_grid(self) -> bool:
        return self.albedo_grid is not None

    @property
    def num_albedo_floats(self) -> int:
        return int(self.albedo_grid.size) if self.albedo_grid is not None else 0

    # NumPy references (mirror dense_eval_sigma_t / dense_accumulate_grad in volume.slang).

    def _unit_coords(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        bmin = np.asarray(_to_float3(self.aabb_min), dtype=np.float32)
        bmax = np.asarray(_to_float3(self.aabb_max), dtype=np.float32)
        extent = np.maximum(bmax - bmin, np.float32(1e-12))
        return np.clip((p - bmin) / extent, np.float32(0.0), np.float32(1.0)).astype(np.float32)

    def _corners(self, u: np.ndarray):
        dims = np.asarray(self.dims, dtype=np.float32)
        coord = np.clip(u * dims - np.float32(0.5), np.float32(0.0), np.maximum(dims - np.float32(1.0), 0.0))
        coord = coord.astype(np.float32)
        i0 = np.floor(coord).astype(np.int64)
        i1 = np.minimum(i0 + 1, np.asarray(self.dims) - 1)
        f = (coord - i0.astype(np.float32)).astype(np.float32)
        omf = (np.float32(1.0) - f).astype(np.float32)
        ii, ww = (i0, i1), (omf, f)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    yield ii[a][:, 0], ii[b][:, 1], ii[c][:, 2], (ww[a][:, 0] * ww[b][:, 1]) * ww[c][:, 2]

    def _interp(self, data: np.ndarray, u: np.ndarray) -> np.ndarray:
        val = np.zeros((u.shape[0], data.shape[3]), dtype=np.float32)
        for ix, iy, iz, w in self._corners(u):
            val += w[:, None] * data[ix, iy, iz, :]
        return val

    def eval_reference(self, points: np.ndarray) -> np.ndarray:
        """sigma_t (scaled, clamped at 0, RGB) at world points -> (n, 3) float32."""
        val = np.maximum(self._interp(self.sigma_t_grid, self._unit_coords(points)) * np.float32(self.scale), 0.0)
        return val.astype(np.float32) if self.channels == 3 else np.repeat(val, 3, axis=1).astype(np.float32)

    def eval_albedo_reference(self, points: np.ndarray) -> np.ndarray:
        """Albedo (RGB) at world points -> (n, 3) float32 (constant without albedo_grid)."""
        u = self._unit_coords(points)
        if self.albedo_grid is None:
            return np.tile(np.asarray(_to_float3(self.albedo), dtype=np.float32), (u.shape[0], 1))
        return self._interp(self.albedo_grid, u)

    def accumulate_reference_full(
        self,
        points: np.ndarray,
        d_sigma_t: np.ndarray,
        d_sigma_s: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Adjoint of sigma_t and sigma_s = albedo * sigma_t -> (grad wrt sigma_t_grid, grad wrt
        albedo_grid or None), float64: g_sigma = (d_sigma_t + albedo(p) * d_sigma_s) * scale,
        g_albedo = sigma_t(p) * d_sigma_s (C = 1 sigma grids receive the RGB sum)."""
        u = self._unit_coords(points)
        dst = np.asarray(d_sigma_t, dtype=np.float64).reshape(-1, 3)
        if dst.shape[0] != u.shape[0]:
            raise ValueError("points and d_sigma_t must have the same length")
        g = dst
        dss = None if d_sigma_s is None else np.asarray(d_sigma_s, dtype=np.float64).reshape(-1, 3)
        if dss is not None:
            g = dst + self.eval_albedo_reference(points).astype(np.float64) * dss
        g = g * float(np.float32(self.scale))
        C = self.channels
        gc = g.sum(axis=1, keepdims=True) if C == 1 else g
        nx, ny, nz = self.dims
        n_vox = nx * ny * nz
        grad = np.zeros((n_vox, C), dtype=np.float64)
        agrad = None if self.albedo_grid is None else np.zeros((n_vox, 3), dtype=np.float64)
        ga = None
        if agrad is not None and dss is not None:
            ga = self.eval_reference(points).astype(np.float64) * dss
        for ix, iy, iz, w in self._corners(u):
            flat = (ix * ny + iy) * nz + iz
            w = w.astype(np.float64)
            for c in range(C):
                grad[:, c] += np.bincount(flat, weights=w * gc[:, c], minlength=n_vox)
            if ga is not None:
                for c in range(3):
                    agrad[:, c] += np.bincount(flat, weights=w * ga[:, c], minlength=n_vox)
        grad = grad.reshape(nx, ny, nz, C)
        return grad, (None if agrad is None else agrad.reshape(nx, ny, nz, 3))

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

    @property
    def majorant_cell_dims(self) -> tuple[int, int, int]:
        """Dims of the coarse majorant grid, ceil(n_axis / F) ((0, 0, 0) for F = 0)."""
        f = self.majorant_cell_factor
        if f <= 0:
            return (0, 0, 0)
        return tuple(-(-n // f) for n in self.dims)

    @property
    def num_majorant_cells(self) -> int:
        cx, cy, cz = self.majorant_cell_dims
        return int(cx * cy * cz)

    def compute_majorant(self) -> float:
        """Compute a strictly bounding scalar majorant across all voxels and channels.

        A small headroom factor (`majorant_scale > 1`) ensures `sigma_n > 0`
        everywhere so ratio-tracking shadow-ray transmittance adjoints are well-defined
        even at maximum-density voxels.
        """
        max_val = float(np.max(self.sigma_t_grid)) if self.sigma_t_grid.size > 0 else 0.0
        return max(max_val * float(self.scale) * float(self.majorant_scale), float(self.min_majorant))

    def pack_desc(self, grid_offset: int, albedo_offset: int = 0, majorant_grid_offset: int = 0) -> bytes:
        bmin = _to_float3(self.aabb_min)
        bmax = _to_float3(self.aabb_max)
        alb = _to_float3(self.albedo)
        nx, ny, nz = self.dims
        f = self.majorant_cell_factor
        majorant = self.compute_majorant()
        return _VOLUME_DESC_STRUCT.pack(
            bmin[0], bmin[1], bmin[2], MEDIUM_TYPE_HETEROGENEOUS,
            bmax[0], bmax[1], bmax[2], float(self.scale),
            0.0, 0.0, 0.0, float(majorant),
            alb[0], alb[1], alb[2], float(self.anisotropy),
            nx, ny, nz, self.channels,
            int(grid_offset), 1 if self.use_nee else 0, 0, 0,
            int(albedo_offset) if self.has_albedo_grid else 0, 1 if self.has_albedo_grid else 0,
            int(majorant_grid_offset) if f > 0 else 0, f,
        )


def dense_majorant_grid_reference(
    vol: "HeterogeneousVolume | np.ndarray",
    cell_factor: int | None = None,
    majorant_factor: float | None = None,
) -> np.ndarray:
    """Coarse majorant grid of a dense volume, exactly as the GPU kernel
    `dense_update_majorant_grid` (media_tools.slang) computes it -> (cx, cy, cz) float32.

    `vol`: a `HeterogeneousVolume` (F = vol.majorant_cell_factor, factor = scale *
    majorant_scale) or a raw (nx, ny, nz[, C]) grid with explicit `cell_factor` and
    `majorant_factor`. Cell (cx, cy, cz) covers voxels [c*F, (c+1)*F - 1] per axis; trilinear
    lookups inside it read voxels [c*F - 1, (c+1)*F] (one-voxel halo), clamped to the grid. Value =
    max(max over those voxels and all channels, 0) * float32(majorant_factor) in float32 (NaN voxels
    count as 0; no min_majorant floor, zero cells are skipped by the iterator). Dims
    ceil(n_axis / F). GPU storage (`MediaData.majorant_grid` at `VolumeDesc.majorant_grid_offset`)
    is this array C-flattened like the dense grid: (cx * cy_dim + cy) * cz_dim + cz (z fastest).
    """
    if isinstance(vol, HeterogeneousVolume):
        grid = vol.sigma_t_grid
        f = vol.majorant_cell_factor if cell_factor is None else int(cell_factor)
        factor = float(vol.scale) * float(vol.majorant_scale) if majorant_factor is None else float(majorant_factor)
    else:
        if cell_factor is None or majorant_factor is None:
            raise ValueError("raw grids need cell_factor and majorant_factor")
        grid, f, factor = vol, int(cell_factor), float(majorant_factor)
    if f <= 0:
        raise ValueError("cell_factor must be > 0")
    a = np.asarray(grid, dtype=np.float32)
    if a.ndim == 4:
        a = a.max(axis=3) if not np.isnan(a).any() else np.nan_to_num(a, nan=0.0).max(axis=3)
    a = np.nan_to_num(a, nan=0.0)
    for axis in range(3):
        n = a.shape[axis]
        nc = -(-n // f)
        starts = np.arange(nc) * f
        block = np.maximum.reduceat(a, starts, axis=axis)  # [c*F, min((c+1)*F, n) - 1]
        lo = np.take(a, np.maximum(starts - 1, 0), axis=axis)
        hi = np.take(a, np.minimum(starts + f, n - 1), axis=axis)
        a = np.maximum(np.maximum(block, lo), hi)
    return (np.maximum(a, np.float32(0.0)) * np.float32(factor)).astype(np.float32)


def _is_grid_volume(vol: object) -> bool:
    return isinstance(vol, (HeterogeneousVolume, AdaptiveVolume))


PARAM_FIELDS = ("sigma_t", "albedo")


def _check_field(field: str) -> str:
    if field not in PARAM_FIELDS:
        raise ValueError(f"field must be one of {PARAM_FIELDS}, got {field!r}")
    return field


@dataclass
class PackedMedia:
    """Host-side packed media buffers (see `pack_media`)."""

    desc_bytes: bytes
    grid_data: np.ndarray  # float32, dense grids and adaptive bricks concatenated
    nodes: np.ndarray  # (n_nodes, 2) uint32: AdaptiveNode info, majorant bits
    grid_offsets: list[int]  # per volume: float index of its dense grid / brick 0
    node_offsets: list[int]  # per volume: absolute index of its first (root) node
    total_grid_floats: int
    albedo_data: np.ndarray = field(default_factory=lambda: np.zeros((1,), dtype=np.float32))
    albedo_offsets: list[int] = field(default_factory=list)  # per volume: float index in albedo_data
    total_albedo_floats: int = 1
    # Coarse dense majorant grids (dense volumes with majorant_cell_factor > 0), host-initialized
    # with dense_majorant_grid_reference; one dummy 0 float when there are none.
    majorant_grid: np.ndarray = field(default_factory=lambda: np.zeros((1,), dtype=np.float32))
    majorant_offsets: list[int] = field(default_factory=list)  # per volume: float index in majorant_grid
    total_majorant_floats: int = 1


def pack_media(volumes: list) -> PackedMedia:
    """Pack descriptors, voxel data and adaptive nodes exactly as uploaded to the GPU.

    Dense grids and adaptive bricks share `grid_data` in volume order. Each adaptive volume's
    nodes occupy a contiguous range of the node pool (breadth-first by depth), with interior
    child indices made absolute. Node majorants are left at 0 here; `VolumeBundle` fills them
    with the GPU maintenance kernels. Without adaptive volumes `nodes` is one dummy empty node.
    Albedo grids / albedo bricks are concatenated in volume order into `albedo_data` (one dummy
    float when no volume has one); `VolumeDesc.albedo_offset` points at each volume's block.
    """
    grid_offsets: list[int] = []
    node_offsets: list[int] = []
    albedo_offsets: list[int] = []
    grid_chunks: list[np.ndarray] = []
    node_chunks: list[np.ndarray] = []
    albedo_chunks: list[np.ndarray] = []
    majorant_offsets: list[int] = []
    majorant_chunks: list[np.ndarray] = []
    desc_bytes = bytearray()
    offset = 0
    node_offset = 0
    albedo_offset = 0
    majorant_offset = 0

    for vol in volumes:
        grid_offsets.append(offset)
        node_offsets.append(node_offset)
        albedo_offsets.append(albedo_offset)
        majorant_offsets.append(majorant_offset)
        alb_flat = None
        if isinstance(vol, AdaptiveVolume):
            desc_bytes.extend(
                vol.pack_desc(grid_offset=node_offset, brick_offset=offset, albedo_offset=albedo_offset)
            )
            flat = np.ascontiguousarray(vol.bricks.reshape(-1), dtype=np.float32)
            node_chunks.append(vol.pack_nodes(node_offset))
            node_offset += vol.num_nodes
            if vol.albedo_bricks is not None:
                alb_flat = vol.albedo_bricks.reshape(-1)
        elif isinstance(vol, HeterogeneousVolume):
            desc_bytes.extend(
                vol.pack_desc(grid_offset=offset, albedo_offset=albedo_offset, majorant_grid_offset=majorant_offset)
            )
            flat = np.ascontiguousarray(vol.sigma_t_grid.reshape(-1), dtype=np.float32)
            if vol.majorant_cell_factor > 0:
                majorant_chunks.append(dense_majorant_grid_reference(vol).reshape(-1))
                majorant_offset += vol.num_majorant_cells
            if vol.albedo_grid is not None:
                alb_flat = vol.albedo_grid.reshape(-1)
        else:
            desc_bytes.extend(vol.pack_desc(grid_offset=offset))
            flat = None
        if flat is not None and flat.size:
            grid_chunks.append(flat)
            offset += int(flat.size)
        if alb_flat is not None and alb_flat.size:
            albedo_chunks.append(np.ascontiguousarray(alb_flat, dtype=np.float32))
            albedo_offset += int(alb_flat.size)

    if len(volumes) == 0:
        # Dummy 1-entry buffer so Slang StructuredBuffer binding is always valid
        desc_bytes.extend(HomogeneousVolume(sigma_t=0.0, albedo=0.0).pack_desc(0))

    grid_data = (
        np.ascontiguousarray(np.concatenate(grid_chunks), dtype=np.float32)
        if grid_chunks
        else np.zeros((1,), dtype=np.float32)
    )
    nodes = (
        np.ascontiguousarray(np.concatenate(node_chunks, axis=0), dtype=np.uint32)
        if node_offset > 0
        else np.zeros((1, 2), dtype=np.uint32)
    )
    albedo_data = (
        np.ascontiguousarray(np.concatenate(albedo_chunks), dtype=np.float32)
        if albedo_chunks
        else np.zeros((1,), dtype=np.float32)
    )
    majorant_grid = (
        np.ascontiguousarray(np.concatenate(majorant_chunks), dtype=np.float32)
        if majorant_chunks
        else np.zeros((1,), dtype=np.float32)
    )
    return PackedMedia(
        desc_bytes=bytes(desc_bytes),
        grid_data=grid_data,
        nodes=nodes,
        grid_offsets=grid_offsets,
        node_offsets=node_offsets,
        total_grid_floats=max(offset, 1),
        albedo_data=albedo_data,
        albedo_offsets=albedo_offsets,
        total_albedo_floats=max(albedo_offset, 1),
        majorant_grid=majorant_grid,
        majorant_offsets=majorant_offsets,
        total_majorant_floats=max(majorant_offset, 1),
    )


@dataclass
class VolumeBundle:
    """GPU buffers packing one or more participating media for Falcor2 shaders."""

    device: spy.Device
    volumes: list[HomogeneousVolume | HeterogeneousVolume | AdaptiveVolume] = field(default_factory=list)

    _volume_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _grid_data_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _grid_grad_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _nodes_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _majorant_scratch: spy.Buffer | None = field(default=None, init=False, repr=False)
    _albedo_data_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _albedo_grad_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _albedo_offsets: list[int] = field(default_factory=list, init=False, repr=False)
    _majorant_grid_buffer: spy.Buffer | None = field(default=None, init=False, repr=False)
    _majorant_offsets: list[int] = field(default_factory=list, init=False, repr=False)
    _total_albedo_floats: int = field(default=0, init=False, repr=False)
    _grid_offsets: list[int] = field(default_factory=list, init=False, repr=False)
    _node_offsets: list[int] = field(default_factory=list, init=False, repr=False)
    _total_grid_floats: int = field(default=0, init=False, repr=False)
    _upload_gen: int = field(default=0, init=False, repr=False)
    _maj_fk_cache: dict[Any, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.upload()

    def upload(self) -> None:
        """Pack descriptors, voxel grids, bricks and nodes, upload them, refresh node majorants.

        This is the topology-change path: it reallocates every buffer (a `GPUVolumeOptimizer`
        on this bundle then resets its state). Parameter-only changes can use `set_params`.
        Dense `VolumeDesc.majorant`s come from the host (`compute_majorant`), so uploads are
        bit-identical to earlier versions; adaptive majorants are computed on the GPU.
        """
        packed = pack_media(self.volumes)
        self._grid_offsets = packed.grid_offsets
        self._node_offsets = packed.node_offsets
        self._total_grid_floats = packed.total_grid_floats
        self._upload_gen += 1
        self._maj_fk_cache.clear()
        self._albedo_offsets = packed.albedo_offsets
        self._total_albedo_floats = packed.total_albedo_floats
        self._majorant_offsets = packed.majorant_offsets
        # Coarse dense majorant grids: initialized from the exact NumPy reference (so uploads need
        # no GPU pass, like the host-side dense VolumeDesc.majorant), refreshed on the GPU by
        # refresh_majorants after parameter changes; always bound, 1 dummy float without any.
        self._majorant_grid_buffer = self.device.create_buffer(
            size=packed.majorant_grid.nbytes,
            struct_size=4,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
            data=packed.majorant_grid,
        )

        desc_arr = np.frombuffer(packed.desc_bytes, dtype=np.uint8).copy()
        self._volume_buffer = self.device.create_buffer(
            size=desc_arr.nbytes,
            struct_size=_VOLUME_DESC_STRUCT.size,
            # unordered_access: dense_write_majorant refreshes VolumeDesc.majorant in place.
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
            data=desc_arr,
        )

        self._grid_data_buffer = self.device.create_buffer(
            size=packed.grid_data.nbytes,
            struct_size=4,
            # unordered_access: GPUVolumeOptimizer updates parameters in place.
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
            data=packed.grid_data,
        )

        self._grid_grad_buffer = self.device.create_buffer(
            size=self._total_grid_floats * 4,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
        )
        # Albedo grids / bricks (1-float dummies without any): same float layout in both buffers.
        self._albedo_data_buffer = self.device.create_buffer(
            size=packed.albedo_data.nbytes,
            struct_size=4,
            # unordered_access: GPUVolumeOptimizer updates albedo in place.
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
            data=packed.albedo_data,
        )
        self._albedo_grad_buffer = self.device.create_buffer(
            size=self._total_albedo_floats * 4,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
        )
        self.zero_grad()

        self._nodes_buffer = self.device.create_buffer(
            size=packed.nodes.nbytes,
            struct_size=ADAPTIVE_NODE_BYTES,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
            data=packed.nodes.reshape(-1),
        )

        # One 32-bit max-reduction slot per volume (slot = volume index) for dense_reduce_max.
        self._majorant_scratch = self.device.create_buffer(
            size=max(len(self.volumes), 1) * 4,
            struct_size=4,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
        )
        adaptive = [i for i, v in enumerate(self.volumes) if isinstance(v, AdaptiveVolume)]
        if adaptive:
            self.refresh_majorants(volume_indices=adaptive)

    def param_range(self, volume_index: int, field: str = "sigma_t") -> tuple[int, int]:
        """(begin, count): float range of a volume's parameters.

        field="sigma_t": range in `grid_data` / `grid_grad` (dense: the flattened (nx, ny, nz, C)
        grid; adaptive: all bricks). field="albedo": range in `albedo_data` / `albedo_grad`
        (count = 0 without an albedo grid). Homogeneous volumes have no parameters (count = 0).
        """
        vol = self.volumes[volume_index]
        _check_field(field)
        if field == "albedo":
            count = int(vol.num_albedo_floats) if _is_grid_volume(vol) else 0
            return int(self._albedo_offsets[volume_index]), count
        count = int(vol.num_floats) if _is_grid_volume(vol) else 0
        return int(self._grid_offsets[volume_index]), count

    def refresh_majorants(
        self,
        command_encoder: spy.CommandEncoder | None = None,
        volume_indices: list[int] | None = None,
    ) -> None:
        """Recompute majorants on the GPU from the current `grid_data`.

        - Dense volumes: `VolumeDesc.majorant = max(max(grid, 0) * scale * majorant_scale,
          min_majorant)` (as `HeterogeneousVolume.compute_majorant`), via dense_reduce_max /
          dense_write_majorant.
          With `majorant_cell_factor` F > 0 the coarse cell grid is refreshed too
          (dense_update_majorant_grid, mirrored by `dense_majorant_grid_reference`).
        - Adaptive volumes: leaf node majorants, then interior levels deepest first; the
          (informational) `VolumeDesc.majorant` is set to the global max node majorant.

        `volume_indices=None` refreshes every dense and adaptive volume; homogeneous volumes are
        skipped. With `command_encoder` the kernels are only recorded (the caller submits);
        without one they are submitted and waited for. Host-side volume objects are not changed.
        """
        if volume_indices is None:
            volume_indices = list(range(len(self.volumes)))
        indices = [int(i) for i in volume_indices if _is_grid_volume(self.volumes[int(i)])]
        if not indices:
            return
        from .media_tools import get_media_tools_module

        module = get_media_tools_module(self.device)
        own = command_encoder is None
        cmd = self.device.create_command_encoder() if own else command_encoder
        assert self._majorant_scratch is not None
        cmd.clear_buffer(self._majorant_scratch)
        for i in indices:
            vol = self.volumes[i]
            if isinstance(vol, AdaptiveVolume):
                self._record_adaptive_majorants(module, cmd, i)
            begin, count = self.param_range(i)
            k_entry = self._maj_fk_cache.get(i)
            if k_entry is None:
                fk_red = FastKernel.from_module(self.device, module, "dense_reduce_max", tg=(64, 1, 1))
                fk_red.bind(
                    grid_data=self._grid_data_buffer,
                    scratch=self._majorant_scratch,
                    slot=int(i),
                    begin=int(begin),
                    count=int(count),
                )
                if isinstance(vol, AdaptiveVolume):
                    factor, min_majorant = float(vol.scale) * float(vol.majorant_scale), 0.0
                else:
                    factor = float(vol.scale) * float(vol.majorant_scale)
                    min_majorant = float(vol.min_majorant)
                fk_wr = FastKernel.from_module(self.device, module, "dense_write_majorant", tg=(64, 1, 1))
                fk_wr.bind(
                    volume_descs=self._volume_buffer,
                    scratch=self._majorant_scratch,
                    slot=int(i),
                    volume_index=int(i),
                    factor=factor,
                    min_majorant=min_majorant,
                )
                fk_grid = None
                n_cells = 0
                if isinstance(vol, HeterogeneousVolume) and vol.majorant_cell_factor > 0:
                    nx, ny, nz = vol.dims
                    cx, cy, cz = vol.majorant_cell_dims
                    n_cells = int(vol.num_majorant_cells)
                    fk_grid = FastKernel.from_module(self.device, module, "dense_update_majorant_grid", tg=(64, 1, 1))
                    fk_grid.bind(
                        grid_data=self._grid_data_buffer,
                        majorant_grid=self._majorant_grid_buffer,
                        grid_offset=int(begin),
                        grid_dims=spy.uint3(nx, ny, nz),
                        channels=int(vol.channels),
                        cell_factor=int(vol.majorant_cell_factor),
                        cell_dims=spy.uint3(cx, cy, cz),
                        cell_offset=int(self._majorant_offsets[i]),
                        cell_count=n_cells,
                        majorant_factor=float(np.float32(float(vol.scale) * float(vol.majorant_scale))),
                    )
                k_entry = (fk_red, fk_wr, fk_grid, int(count), n_cells)
                self._maj_fk_cache[i] = k_entry
            fk_red, fk_wr, fk_grid, cnt_i, n_cells = k_entry
            if cnt_i > 0:
                fk_red.dispatch_threads(cmd, cnt_i)
            fk_wr.dispatch_groups(cmd, 1)
            if fk_grid is not None and n_cells > 0:
                fk_grid.dispatch_threads(cmd, n_cells)
        if own:
            self.device.submit_command_buffer(cmd.finish())
            self.device.wait()

    def _record_adaptive_majorants(self, module, cmd: spy.CommandEncoder, i: int) -> None:
        """Record the node majorant kernels of adaptive volume i: leaves, then interior levels."""
        akey = ("adapt", i)
        cached = self._maj_fk_cache.get(akey)
        if cached is None:
            vol = self.volumes[i]
            base = self._node_offsets[i]
            fk_leaf = FastKernel.from_module(self.device, module, "adaptive_update_leaf_majorants", tg=(64, 1, 1))
            fk_leaf.bind(
                nodes=self._nodes_buffer,
                grid_data=self._grid_data_buffer,
                node_begin=int(base),
                node_count=int(vol.num_nodes),
                brick_offset=int(self._grid_offsets[i]),
                channels=int(vol.channels),
                majorant_factor=float(vol.scale) * float(vol.majorant_scale),
            )
            offs = vol.level_offsets
            int_k = []
            for d in range(len(offs) - 3, -1, -1):
                count = int(offs[d + 1] - offs[d])
                fk_int = FastKernel.from_module(self.device, module, "adaptive_update_interior_majorants", tg=(64, 1, 1))
                fk_int.bind(
                    nodes=self._nodes_buffer,
                    node_begin=int(base + offs[d]),
                    node_count=count,
                )
                int_k.append((fk_int, count))
            cached = (fk_leaf, int(vol.num_nodes), int_k)
            self._maj_fk_cache[akey] = cached
        fk_leaf, n_nodes, int_k = cached
        fk_leaf.dispatch_threads(cmd, n_nodes)
        for fk_int, cnt in int_k:
            fk_int.dispatch_threads(cmd, cnt)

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

    @property
    def has_adaptive(self) -> bool:
        """True iff any volume is an `AdaptiveVolume` (selects HAS_ADAPTIVE_MEDIA in the integrator)."""
        return any(isinstance(v, AdaptiveVolume) for v in self.volumes)

    @property
    def has_dense_majorant_grid(self) -> bool:
        """True iff any dense volume has a coarse majorant grid (majorant_cell_factor > 0)."""
        return any(isinstance(v, HeterogeneousVolume) and v.majorant_cell_factor > 0 for v in self.volumes)

    @property
    def has_albedo_grid(self) -> bool:
        """True iff any dense or adaptive volume has an albedo grid (selects HAS_ALBEDO_GRIDS)."""
        return any(_is_grid_volume(v) and v.has_albedo_grid for v in self.volumes)

    def _adaptive(self, volume_index: int) -> AdaptiveVolume:
        vol = self.volumes[volume_index]
        if not isinstance(vol, AdaptiveVolume):
            raise TypeError(f"Volume {volume_index} is not an AdaptiveVolume")
        return vol

    def _param_shape(self, volume_index: int, field: str = "sigma_t") -> tuple[int, ...]:
        vol = self.volumes[volume_index]
        _check_field(field)
        if not _is_grid_volume(vol):
            raise TypeError(f"Volume {volume_index} has no parameters")
        if field == "albedo":
            arr = vol.albedo_bricks if isinstance(vol, AdaptiveVolume) else vol.albedo_grid
            if arr is None:
                raise TypeError(f"Volume {volume_index} has no albedo grid")
            return tuple(arr.shape)
        if isinstance(vol, AdaptiveVolume):
            return tuple(vol.bricks.shape)
        return tuple(vol.shape)

    def _set_host_array(self, volume_index: int, field: str, arr: np.ndarray) -> None:
        vol = self.volumes[volume_index]
        if field == "albedo":
            if isinstance(vol, AdaptiveVolume):
                vol.albedo_bricks = arr
            else:
                vol.albedo_grid = arr
        elif isinstance(vol, AdaptiveVolume):
            vol.bricks = arr
        else:
            vol.sigma_t_grid = arr

    def _data_buffer(self, field: str) -> spy.Buffer:
        return self.albedo_data_buffer if field == "albedo" else self.grid_data_buffer

    def _grad_buffer(self, field: str) -> spy.Buffer:
        return self.albedo_grad_buffer if field == "albedo" else self.grid_grad_buffer

    def read_params(self, volume_index: int = 0, field: str = "sigma_t") -> np.ndarray:
        """Download a volume's current parameters from the GPU.

        field="sigma_t": adaptive volumes: bricks, shape (n_bricks, 8, 8, 8, C); dense volumes:
        the grid, shape (nx, ny, nz, C). field="albedo": the albedo bricks (n_bricks, 8, 8, 8, 3)
        or albedo grid (nx, ny, nz, 3). These are the values the shaders see, which differ from
        the host-side arrays after `GPUVolumeOptimizer` steps (see `download_params`).
        """
        shape = self._param_shape(volume_index, field)
        begin, count = self.param_range(volume_index, field)
        raw = self._data_buffer(field).to_numpy().view(np.float32)
        return raw[begin : begin + count].reshape(shape).copy()

    def set_params(self, volume_index: int, values: np.ndarray, field: str = "sigma_t") -> None:
        """Write a dense grid or adaptive bricks (same shape) into the existing `grid_data`
        (field="albedo": `albedo_data`) buffer without reallocating, then refresh that volume's
        majorants on the GPU.

        The host-side array (`sigma_t_grid` / `bricks` / `albedo_grid` / `albedo_bricks`) is
        updated too, so a later `upload()` keeps the values. Unlike `update_grid` /
        `update_params`, buffer identities and any `GPUVolumeOptimizer` state are preserved.
        """
        shape = self._param_shape(volume_index, field)
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim == len(shape) - 1 and shape[-1] == 1:
            arr = arr[..., None]
        if arr.shape != shape:
            raise ValueError(f"Expected parameter shape {shape}, got {arr.shape}")
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        self._set_host_array(volume_index, field, arr)
        begin, count = self.param_range(volume_index, field)
        if count == 0:
            return
        cmd = self.device.create_command_encoder()
        cmd.upload_buffer_data(self._data_buffer(field), begin * 4, arr.reshape(-1))
        if field == "sigma_t":
            self.refresh_majorants(cmd, [volume_index])
        self.device.submit_command_buffer(cmd.finish())
        self.device.wait()

    def download_params(self, volume_indices: list[int] | None = None, field: str | None = None) -> None:
        """Copy the GPU parameters back into the host-side volume arrays (`sigma_t_grid` /
        `bricks`, and `albedo_grid` / `albedo_bricks`), e.g. after GPU optimization and before
        an `upload()` or saving. `field=None` downloads sigma and (where present) albedo;
        "sigma_t" or "albedo" restricts it to one field."""
        if volume_indices is None:
            volume_indices = [i for i, v in enumerate(self.volumes) if _is_grid_volume(v)]
        if not volume_indices:
            return
        fields = ("sigma_t", "albedo") if field is None else (_check_field(field),)
        for f in fields:
            idx = [i for i in volume_indices if self.param_range(i, f)[1] > 0]
            if not idx:
                continue
            raw = self._data_buffer(f).to_numpy().view(np.float32)
            for i in idx:
                shape = self._param_shape(i, f)
                begin, count = self.param_range(i, f)
                arr = np.ascontiguousarray(raw[begin : begin + count].reshape(shape), dtype=np.float32)
                self._set_host_array(i, f, arr)

    def update_params(self, volume_index: int, bricks: np.ndarray, albedo_bricks: np.ndarray | None = None) -> None:
        """Replace an adaptive volume's bricks (same shape) and optionally its albedo bricks,
        re-upload and refresh majorants."""
        vol = self._adaptive(volume_index)
        arr = np.asarray(bricks, dtype=np.float32)
        if arr.ndim == 4 and vol.channels == 1:
            arr = arr[..., None]
        if arr.shape != vol.bricks.shape:
            raise ValueError(f"Expected bricks shape {vol.bricks.shape}, got {arr.shape}")
        if albedo_bricks is not None:
            alb = np.asarray(albedo_bricks, dtype=np.float32)
            if vol.albedo_bricks is None or alb.shape != vol.albedo_bricks.shape:
                raise ValueError("albedo_bricks must match the volume's existing albedo bricks")
            vol.albedo_bricks = np.ascontiguousarray(alb, dtype=np.float32)
        vol.bricks = np.ascontiguousarray(arr, dtype=np.float32)
        self.upload()

    def read_nodes(self, volume_index: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Download an adaptive volume's nodes: (types, indices as stored (absolute for interior),
        majorants), each of length n_nodes."""
        vol = self._adaptive(volume_index)
        raw = self.nodes_buffer.to_numpy().view(np.uint32).reshape(-1, 2)
        base = self._node_offsets[volume_index]
        rec = raw[base : base + vol.num_nodes]
        info = rec[:, 0]
        types = (info >> np.uint32(NODE_TYPE_SHIFT)).astype(np.uint8)
        indices = (info & np.uint32(NODE_INDEX_MASK)).astype(np.int64)
        majorants = rec[:, 1].copy().view(np.float32)
        return types, indices, majorants

    def zero_grad(self) -> None:
        """Reset all extinction and albedo gradients to zero with GPU-side buffer clears.

        The clear is submitted to the device queue, so it is ordered before any later
        dispatch or readback; no host-side zero array is uploaded.
        """
        assert self._grid_grad_buffer is not None and self._albedo_grad_buffer is not None
        cmd = self.device.create_command_encoder()
        cmd.clear_buffer(self._grid_grad_buffer)
        cmd.clear_buffer(self._albedo_grad_buffer)
        self.device.submit_command_buffer(cmd.finish())

    def read_grad(self, volume_index: int = 0, field: str = "sigma_t") -> np.ndarray:
        """Download the accumulated gradient of `volumes[volume_index]`.

        field="sigma_t" (extinction): dense grids (nx, ny, nz, C), adaptive (n_bricks, 8, 8, 8, C).
        field="albedo": shaped like the albedo grid / albedo bricks.
        """
        vol = self.volumes[volume_index]
        if not _is_grid_volume(vol):
            raise TypeError(f"Volume {volume_index} has no gradient storage")
        shape = self._param_shape(volume_index, field)
        begin, count = self.param_range(volume_index, field)
        raw = self._grad_buffer(field).to_numpy().view(np.float32)
        return raw[begin : begin + count].reshape(shape).copy()

    def albedo_offset(self, volume_index: int) -> int:
        """Float index of a volume's albedo grid / albedo brick 0 in `albedo_data` / `albedo_grad`."""
        return self._albedo_offsets[volume_index]

    def grid_offset(self, volume_index: int) -> int:
        """Float index of a volume's dense grid or brick 0 in `grid_data` / `grid_grad`."""
        return self._grid_offsets[volume_index]

    def majorant_grid_offset(self, volume_index: int) -> int:
        """Float index of a dense volume's coarse majorant grid in `majorant_grid` (F > 0)."""
        return self._majorant_offsets[volume_index]

    def read_majorant_grid(self, volume_index: int) -> np.ndarray:
        """Download a dense volume's coarse majorant grid -> (cx, cy, cz) float32 (F > 0)."""
        vol = self.volumes[volume_index]
        if not isinstance(vol, HeterogeneousVolume) or vol.majorant_cell_factor <= 0:
            raise TypeError(f"Volume {volume_index} has no majorant grid")
        raw = self.majorant_grid_buffer.to_numpy().view(np.float32)
        off = self._majorant_offsets[volume_index]
        return raw[off : off + vol.num_majorant_cells].reshape(vol.majorant_cell_dims).copy()

    def node_offset(self, volume_index: int) -> int:
        """Absolute node index of an adaptive volume's first root node."""
        return self._node_offsets[volume_index]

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

    @property
    def nodes_buffer(self) -> spy.Buffer:
        assert self._nodes_buffer is not None
        return self._nodes_buffer

    @property
    def majorant_grid_buffer(self) -> spy.Buffer:
        assert self._majorant_grid_buffer is not None
        return self._majorant_grid_buffer

    @property
    def albedo_data_buffer(self) -> spy.Buffer:
        assert self._albedo_data_buffer is not None
        return self._albedo_data_buffer

    @property
    def albedo_grad_buffer(self) -> spy.Buffer:
        assert self._albedo_grad_buffer is not None
        return self._albedo_grad_buffer

    def read_majorant(self, volume_index: int) -> float:
        """Download `VolumeDesc.majorant` of one volume as currently stored on the GPU."""
        raw = self.volume_buffer.to_numpy().view(np.uint8)
        off = int(volume_index) * _VOLUME_DESC_STRUCT.size
        return float(_VOLUME_DESC_STRUCT.unpack_from(raw[off : off + _VOLUME_DESC_STRUCT.size].tobytes())[11])

    def media_binding(self) -> dict[str, spy.Buffer]:
        """Return the kernel binding for the `media` entry-point parameter.

        Mirrors the `MediaData` struct in `slang/volpath_sm/volume.slang`. The keys must
        match that struct's field names exactly (`volumes`, `grid_data`, `grid_grad`, `nodes`,
        `albedo_data`, `albedo_grad`, `majorant_grid`); if you add, remove or rename a field on one side, change
        the other as well.
        """
        return {
            "volumes": self.volume_buffer,
            "grid_data": self.grid_data_buffer,
            "grid_grad": self.grid_grad_buffer,
            "nodes": self.nodes_buffer,
            "albedo_data": self.albedo_data_buffer,
            "albedo_grad": self.albedo_grad_buffer,
            "majorant_grid": self.majorant_grid_buffer,
        }
