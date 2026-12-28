# SPDX-License-Identifier: Apache-2.0
"""Participating media descriptors and differentiable 3D volume grids for Falcor2."""

from __future__ import annotations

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


def _is_grid_volume(vol: object) -> bool:
    return isinstance(vol, (HeterogeneousVolume, AdaptiveVolume))


@dataclass
class PackedMedia:
    """Host-side packed media buffers (see `pack_media`)."""

    desc_bytes: bytes
    grid_data: np.ndarray  # float32, dense grids and adaptive bricks concatenated
    nodes: np.ndarray  # (n_nodes, 2) uint32: AdaptiveNode info, majorant bits
    grid_offsets: list[int]  # per volume: float index of its dense grid / brick 0
    node_offsets: list[int]  # per volume: absolute index of its first (root) node
    total_grid_floats: int


def pack_media(volumes: list) -> PackedMedia:
    """Pack descriptors, voxel data and adaptive nodes exactly as uploaded to the GPU.

    Dense grids and adaptive bricks share `grid_data` in volume order. Each adaptive volume's
    nodes occupy a contiguous range of the node pool (breadth-first by depth), with interior
    child indices made absolute. Node majorants are left at 0 here; `VolumeBundle` fills them
    with the GPU maintenance kernels. Without adaptive volumes `nodes` is one dummy empty node.
    """
    grid_offsets: list[int] = []
    node_offsets: list[int] = []
    grid_chunks: list[np.ndarray] = []
    node_chunks: list[np.ndarray] = []
    desc_bytes = bytearray()
    offset = 0
    node_offset = 0

    for vol in volumes:
        grid_offsets.append(offset)
        node_offsets.append(node_offset)
        if isinstance(vol, AdaptiveVolume):
            desc_bytes.extend(vol.pack_desc(grid_offset=node_offset, brick_offset=offset))
            flat = np.ascontiguousarray(vol.bricks.reshape(-1), dtype=np.float32)
            node_chunks.append(vol.pack_nodes(node_offset))
            node_offset += vol.num_nodes
        else:
            desc_bytes.extend(vol.pack_desc(grid_offset=offset))
            flat = (
                np.ascontiguousarray(vol.sigma_t_grid.reshape(-1), dtype=np.float32)
                if isinstance(vol, HeterogeneousVolume)
                else None
            )
        if flat is not None and flat.size:
            grid_chunks.append(flat)
            offset += int(flat.size)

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
    return PackedMedia(
        desc_bytes=bytes(desc_bytes),
        grid_data=grid_data,
        nodes=nodes,
        grid_offsets=grid_offsets,
        node_offsets=node_offsets,
        total_grid_floats=max(offset, 1),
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
    _grid_offsets: list[int] = field(default_factory=list, init=False, repr=False)
    _node_offsets: list[int] = field(default_factory=list, init=False, repr=False)
    _total_grid_floats: int = field(default=0, init=False, repr=False)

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

    def param_range(self, volume_index: int) -> tuple[int, int]:
        """(begin, count): float range of a volume's parameters in `grid_data` / `grid_grad`.

        Dense grids: the flattened (nx, ny, nz, C) grid. Adaptive volumes: all bricks.
        Homogeneous volumes have no parameters (count = 0).
        """
        vol = self.volumes[volume_index]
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
            if count > 0:
                module.dense_reduce_max.dispatch(
                    thread_count=spy.uint3(count, 1, 1),
                    grid_data=self._grid_data_buffer,
                    scratch=self._majorant_scratch,
                    slot=int(i),
                    begin=int(begin),
                    count=int(count),
                    command_encoder=cmd,
                )
            if isinstance(vol, AdaptiveVolume):
                # Global max node majorant = max(max(bricks), 0) * factor (no floor).
                factor, min_majorant = float(vol.scale) * float(vol.majorant_scale), 0.0
            else:
                factor = float(vol.scale) * float(vol.majorant_scale)
                min_majorant = float(vol.min_majorant)
            module.dense_write_majorant.dispatch(
                thread_count=spy.uint3(1, 1, 1),
                volume_descs=self._volume_buffer,
                scratch=self._majorant_scratch,
                slot=int(i),
                volume_index=int(i),
                factor=factor,
                min_majorant=min_majorant,
                command_encoder=cmd,
            )
        if own:
            self.device.submit_command_buffer(cmd.finish())
            self.device.wait()

    def _record_adaptive_majorants(self, module, cmd: spy.CommandEncoder, i: int) -> None:
        """Record the node majorant kernels of adaptive volume i: leaves, then interior levels."""
        vol = self.volumes[i]
        base = self._node_offsets[i]
        module.adaptive_update_leaf_majorants.dispatch(
            thread_count=spy.uint3(vol.num_nodes, 1, 1),
            nodes=self._nodes_buffer,
            grid_data=self._grid_data_buffer,
            node_begin=int(base),
            node_count=int(vol.num_nodes),
            brick_offset=int(self._grid_offsets[i]),
            channels=int(vol.channels),
            majorant_factor=float(vol.scale) * float(vol.majorant_scale),
            command_encoder=cmd,
        )
        offs = vol.level_offsets
        # Level d can hold interior nodes only if level d + 1 exists.
        for d in range(len(offs) - 3, -1, -1):
            count = offs[d + 1] - offs[d]
            module.adaptive_update_interior_majorants.dispatch(
                thread_count=spy.uint3(count, 1, 1),
                nodes=self._nodes_buffer,
                node_begin=int(base + offs[d]),
                node_count=int(count),
                command_encoder=cmd,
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

    @property
    def has_adaptive(self) -> bool:
        """True iff any volume is an `AdaptiveVolume` (selects HAS_ADAPTIVE_MEDIA in the integrator)."""
        return any(isinstance(v, AdaptiveVolume) for v in self.volumes)

    def _adaptive(self, volume_index: int) -> AdaptiveVolume:
        vol = self.volumes[volume_index]
        if not isinstance(vol, AdaptiveVolume):
            raise TypeError(f"Volume {volume_index} is not an AdaptiveVolume")
        return vol

    def _param_shape(self, volume_index: int) -> tuple[int, ...]:
        vol = self.volumes[volume_index]
        if isinstance(vol, AdaptiveVolume):
            return tuple(vol.bricks.shape)
        if isinstance(vol, HeterogeneousVolume):
            return tuple(vol.shape)
        raise TypeError(f"Volume {volume_index} has no parameters")

    def read_params(self, volume_index: int = 0) -> np.ndarray:
        """Download a volume's current parameters from the GPU.

        Adaptive volumes: bricks, shape (n_bricks, 8, 8, 8, C). Dense volumes: the grid,
        shape (nx, ny, nz, C). These are the values the shaders see, which differ from the
        host-side arrays after `GPUVolumeOptimizer` steps (see `download_params`).
        """
        shape = self._param_shape(volume_index)
        begin, count = self.param_range(volume_index)
        raw = self.grid_data_buffer.to_numpy().view(np.float32)
        return raw[begin : begin + count].reshape(shape).copy()

    def set_params(self, volume_index: int, values: np.ndarray) -> None:
        """Write a dense grid or adaptive bricks (same shape) into the existing `grid_data`
        buffer without reallocating, then refresh that volume's majorants on the GPU.

        The host-side array (`sigma_t_grid` / `bricks`) is updated too, so a later `upload()`
        keeps the values. Unlike `update_grid` / `update_params`, buffer identities and any
        `GPUVolumeOptimizer` state are preserved.
        """
        vol = self.volumes[volume_index]
        shape = self._param_shape(volume_index)
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim == len(shape) - 1 and shape[-1] == 1:
            arr = arr[..., None]
        if arr.shape != shape:
            raise ValueError(f"Expected parameter shape {shape}, got {arr.shape}")
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if isinstance(vol, AdaptiveVolume):
            vol.bricks = arr
        else:
            vol.sigma_t_grid = arr
        begin, count = self.param_range(volume_index)
        if count == 0:
            return
        cmd = self.device.create_command_encoder()
        cmd.upload_buffer_data(self.grid_data_buffer, begin * 4, arr.reshape(-1))
        self.refresh_majorants(cmd, [volume_index])
        self.device.submit_command_buffer(cmd.finish())
        self.device.wait()

    def download_params(self, volume_indices: list[int] | None = None) -> None:
        """Copy the GPU parameters back into the host-side volume arrays (`sigma_t_grid` /
        `bricks`), e.g. after GPU optimization and before an `upload()` or saving."""
        if volume_indices is None:
            volume_indices = [i for i, v in enumerate(self.volumes) if _is_grid_volume(v)]
        if not volume_indices:
            return
        raw = self.grid_data_buffer.to_numpy().view(np.float32)
        for i in volume_indices:
            vol = self.volumes[i]
            shape = self._param_shape(i)
            begin, count = self.param_range(i)
            arr = np.ascontiguousarray(raw[begin : begin + count].reshape(shape), dtype=np.float32)
            if isinstance(vol, AdaptiveVolume):
                vol.bricks = arr
            else:
                vol.sigma_t_grid = arr

    def update_params(self, volume_index: int, bricks: np.ndarray) -> None:
        """Replace an adaptive volume's bricks (same shape), re-upload and refresh majorants."""
        vol = self._adaptive(volume_index)
        arr = np.asarray(bricks, dtype=np.float32)
        if arr.ndim == 4 and vol.channels == 1:
            arr = arr[..., None]
        if arr.shape != vol.bricks.shape:
            raise ValueError(f"Expected bricks shape {vol.bricks.shape}, got {arr.shape}")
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
        """Reset all voxel extinction gradients to zero with a GPU-side buffer clear.

        The clear is submitted to the device queue, so it is ordered before any later
        dispatch or readback; no host-side zero array is uploaded.
        """
        assert self._grid_grad_buffer is not None
        cmd = self.device.create_command_encoder()
        cmd.clear_buffer(self._grid_grad_buffer)
        self.device.submit_command_buffer(cmd.finish())

    def read_grad(self, volume_index: int = 0) -> np.ndarray:
        """Download accumulated extinction gradient for `volumes[volume_index]`.

        Dense grids: shape (nx, ny, nz, C). Adaptive volumes: shape (n_bricks, 8, 8, 8, C).
        """
        vol = self.volumes[volume_index]
        if not _is_grid_volume(vol):
            raise TypeError(f"Volume {volume_index} has no gradient storage")
        assert self._grid_grad_buffer is not None
        raw = self._grid_grad_buffer.to_numpy().view(np.float32)
        off = self._grid_offsets[volume_index]
        shape = vol.bricks.shape if isinstance(vol, AdaptiveVolume) else vol.shape
        return raw[off : off + vol.num_floats].reshape(shape).copy()

    def grid_offset(self, volume_index: int) -> int:
        """Float index of a volume's dense grid or brick 0 in `grid_data` / `grid_grad`."""
        return self._grid_offsets[volume_index]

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

    def read_majorant(self, volume_index: int) -> float:
        """Download `VolumeDesc.majorant` of one volume as currently stored on the GPU."""
        raw = self.volume_buffer.to_numpy().view(np.uint8)
        off = int(volume_index) * _VOLUME_DESC_STRUCT.size
        return float(_VOLUME_DESC_STRUCT.unpack_from(raw[off : off + _VOLUME_DESC_STRUCT.size].tobytes())[11])

    def media_binding(self) -> dict[str, spy.Buffer]:
        """Return the kernel binding for the `media` entry-point parameter.

        Mirrors the `MediaData` struct in `slang/volpath_sm/volume.slang`. The keys must
        match that struct's field names exactly (`volumes`, `grid_data`, `grid_grad`, `nodes`);
        if you add, remove or rename a field on one side, change the other as well.
        """
        return {
            "volumes": self.volume_buffer,
            "grid_data": self.grid_data_buffer,
            "grid_grad": self.grid_grad_buffer,
            "nodes": self.nodes_buffer,
        }
