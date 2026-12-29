# SPDX-License-Identifier: Apache-2.0
"""I/O for external Mitsuba 3 scene data: Mitsuba `.vol` grids, EXR images,
box downsampling and cached downsampled reference images.

Grid convention (Mitsuba `gridvolume`, `src/volumes/grid.cpp` / `VolumeGrid`): the file stores
`data[z][y][x][c]` (x fastest) and voxel centers sit at `(i + 0.5) / n` of the volume's unit box,
sampled trilinearly with clamping. Our dense grids are `(nx, ny, nz, C)` with the same cell-centered
clamped trilinear lookup, so `read_vol` only transposes the axes.

`.vol` layout (little endian): b"VOL", uint8 version (3), int32 encoding (1 = float32),
int32 xres, yres, zres, int32 channels, 6 float32 bounding box (xmin, ymin, zmin, xmax, ymax, zmax),
then xres * yres * zres * channels float32.

The data root (external Mitsuba scene data, read-only) comes from env `VOLPATH_SM_POSTTRACKING` (default
`/data/PostTracking`, the docker-compose mount).
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Sequence

import numpy as np

DEFAULT_DATA_ROOT = "/data/PostTracking"
_VOL_HEADER = struct.Struct("<3sBiiiii6f")  # 48 bytes


def data_root(root: str | os.PathLike | None = None) -> Path:
    """The Mitsuba scene data root: `root`, else env VOLPATH_SM_POSTTRACKING, else /data/PostTracking."""
    if root is not None:
        return Path(root)
    return Path(os.environ.get("VOLPATH_SM_POSTTRACKING", DEFAULT_DATA_ROOT))


def has_data(root: str | os.PathLike | None = None) -> bool:
    """True iff the data root exists and contains the astronaut scene and references."""
    r = data_root(root)
    return (r / "scenes" / "astronaut-rotated" / "sensors.xml").is_file() and (
        r / "outputs" / "references" / "astronaut-rotated"
    ).is_dir()


def cache_dir() -> Path:
    """Cache directory for derived data: env VOLPATH_SM_CACHE_DIR, else <repo>/output/cache."""
    env = os.environ.get("VOLPATH_SM_CACHE_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "output" / "cache"


# ============================================================================ .vol


def read_vol(path: str | os.PathLike, with_bbox: bool = False):
    """Read a Mitsuba .vol grid -> float32 array (nx, ny, nz, C) (and the bbox (min, max) when
    `with_bbox`)."""
    raw = Path(path).read_bytes()
    if len(raw) < _VOL_HEADER.size:
        raise ValueError(f"{path}: file too short for a .vol header")
    magic, version, encoding, nx, ny, nz, c, *bbox = _VOL_HEADER.unpack_from(raw, 0)
    if magic != b"VOL" or version != 3:
        raise ValueError(f"{path}: not a Mitsuba .vol v3 file (magic {magic!r}, version {version})")
    if encoding != 1:
        raise ValueError(f"{path}: unsupported .vol encoding {encoding} (only 1 = float32)")
    count = nx * ny * nz * c
    if len(raw) < _VOL_HEADER.size + 4 * count:
        raise ValueError(f"{path}: truncated data ({len(raw)} bytes for {nx}x{ny}x{nz}x{c})")
    data = np.frombuffer(raw, dtype="<f4", count=count, offset=_VOL_HEADER.size).reshape(nz, ny, nx, c)
    arr = np.ascontiguousarray(data.transpose(2, 1, 0, 3), dtype=np.float32)
    if with_bbox:
        return arr, (tuple(bbox[:3]), tuple(bbox[3:]))
    return arr


def write_vol(
    path: str | os.PathLike,
    data: np.ndarray,
    bbox: tuple[Sequence[float], Sequence[float]] = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
) -> None:
    """Write a (nx, ny, nz[, C]) grid as a Mitsuba .vol file (float32, x fastest)."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., None]
    if arr.ndim != 4:
        raise ValueError(f"expected (nx, ny, nz[, C]), got {arr.shape}")
    nx, ny, nz, c = arr.shape
    bmin, bmax = bbox
    header = _VOL_HEADER.pack(b"VOL", 3, 1, nx, ny, nz, c, *[float(v) for v in (*bmin, *bmax)])
    body = np.ascontiguousarray(arr.transpose(2, 1, 0, 3), dtype="<f4").tobytes()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(header + body)


# ============================================================================ images


def load_exr(path: str | os.PathLike) -> np.ndarray:
    """Load an EXR (or any spy.Bitmap format) as float32 RGB (H, W, 3); row 0 is the top row."""
    import slangpy as spy

    bmp = spy.Bitmap(str(path))
    arr = np.asarray(bmp)
    if arr.ndim == 2:
        arr = arr[..., None]
    arr = arr.astype(np.float32, copy=False)
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    return np.ascontiguousarray(arr[..., :3])


def save_exr(path: str | os.PathLike, img: np.ndarray) -> None:
    """Save a float32 RGB (H, W, 3) image as EXR via spy.Bitmap."""
    import slangpy as spy

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    spy.Bitmap(np.ascontiguousarray(np.asarray(img, dtype=np.float32)[..., :3])).write(str(p))


def box_downsample(img: np.ndarray, factor: int) -> np.ndarray:
    """Average non-overlapping factor x factor pixel blocks of an (H, W[, C]) image.

    H and W must be divisible by `factor`. A pixel of a render at (H / f, W / f) with a box pixel
    filter covers exactly one block, so this is the expected low-resolution image."""
    f = int(factor)
    a = np.asarray(img, dtype=np.float32)
    if f == 1:
        return a.copy()
    h, w = a.shape[:2]
    if h % f or w % f:
        raise ValueError(f"image {h}x{w} is not divisible by the downsampling factor {f}")
    rest = a.shape[2:]
    b = a.reshape(h // f, f, w // f, f, *rest).astype(np.float64)
    return b.mean(axis=(1, 3)).astype(np.float32)


def load_reference(
    index: int,
    downsample: int = 1,
    pattern: str = "outputs/references/astronaut-rotated/ref_{:06d}.exr",
    root: str | os.PathLike | None = None,
    use_cache: bool = True,
) -> np.ndarray:
    """Reference image `index` box-downsampled by `downsample` -> float32 (H/d, W/d, 3).

    Downsampled images (d > 1) are cached as .npy under `cache_dir()/references/` keyed by the
    file name and factor (refreshed when the source EXR is newer)."""
    src = data_root(root) / pattern.format(int(index))
    d = int(downsample)
    if d == 1 or not use_cache:
        return box_downsample(load_exr(src), d)
    tag = pattern.replace("/", "_").replace("{:06d}", f"{int(index):06d}").replace(".exr", "")
    cpath = cache_dir() / "references" / f"{tag}_d{d}.npy"
    if cpath.is_file() and cpath.stat().st_mtime >= src.stat().st_mtime:
        return np.load(cpath)
    img = box_downsample(load_exr(src), d)
    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_suffix(f".tmp{os.getpid()}.npy")
    np.save(tmp, img)
    os.replace(tmp, cpath)
    return img


def load_references(
    indices: Sequence[int],
    downsample: int = 1,
    pattern: str = "outputs/references/astronaut-rotated/ref_{:06d}.exr",
    root: str | os.PathLike | None = None,
    use_cache: bool = True,
) -> list[np.ndarray]:
    """`load_reference` for several indices."""
    return [load_reference(i, downsample, pattern, root, use_cache) for i in indices]
