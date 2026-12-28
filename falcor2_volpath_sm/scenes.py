# SPDX-License-Identifier: Apache-2.0
"""Scene builders matching Mitsuba PR #1939 tests and multi-view inverse volume rendering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import falcor2 as f2
import numpy as np
import slangpy as spy

from .adaptive import AdaptiveVolume
from .volume import HeterogeneousVolume, HomogeneousVolume, VolumeBundle


def _make_grid_volume(
    grid: np.ndarray,
    adaptive: dict[str, Any] | None,
    albedo_grid: np.ndarray | None = None,
    **medium: Any,
) -> HeterogeneousVolume | AdaptiveVolume:
    """Dense `HeterogeneousVolume`, or `AdaptiveVolume.from_dense(grid, **adaptive, **medium)`
    when `adaptive` is given (keys: root_dims, max_depth, tol, empty_eps, albedo_tol,
    majorant_scale). `albedo_grid` (same dims, RGB) becomes the volume's albedo grid / bricks."""
    if adaptive is None:
        return HeterogeneousVolume(sigma_t_grid=grid, albedo_grid=albedo_grid, **medium)
    return AdaptiveVolume.from_dense(grid, albedo_grid=albedo_grid, **dict(adaptive), **medium)


@dataclass
class VolumeScene:
    """Bundled Falcor2 scene, active camera, and participating media."""

    scene: f2.Scene
    camera: f2.Camera
    volumes: VolumeBundle
    is_orthographic: bool = False


def make_uv_sphere_mesh(
    radius: float = 0.35,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    lat_segments: int = 24,
    lon_segments: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a closed triangle mesh for a UV sphere."""
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    positions = []
    normals = []
    for i in range(lat_segments + 1):
        theta = np.pi * i / lat_segments
        st, ct = np.sin(theta), np.cos(theta)
        for j in range(lon_segments + 1):
            phi = 2.0 * np.pi * j / lon_segments
            sp, cp = np.sin(phi), np.cos(phi)
            nx, ny, nz = st * cp, ct, st * sp
            normals.append([nx, ny, nz])
            positions.append([cx + radius * nx, cy + radius * ny, cz + radius * nz])

    indices = []
    stride = lon_segments + 1
    for i in range(lat_segments):
        for j in range(lon_segments):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            if i != 0:
                indices.append([a, b, d])
            if i != lat_segments - 1:
                indices.append([b, c, d])

    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(indices, dtype=np.uint32),
        np.asarray(normals, dtype=np.float32),
    )


def add_look_at_camera(
    scene: f2.Scene,
    eye: Sequence[float],
    target: Sequence[float] = (0.0, 0.0, 0.0),
    up: Sequence[float] = (0.0, 1.0, 0.0),
    fov_y: float = 45.0,
    width: int = 64,
    height: int = 64,
) -> f2.Camera:
    """Attach a Falcor2 perspective camera oriented with `look_at`."""
    eye_np = np.asarray(eye, dtype=np.float32)
    target_np = np.asarray(target, dtype=np.float32)
    fwd = target_np - eye_np
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)

    entity = scene.create_entity()
    transform = f2.Transform()
    transform.translation = spy.float3(float(eye_np[0]), float(eye_np[1]), float(eye_np[2]))
    transform.rotation = spy.math.quat_from_look_at(
        spy.float3(float(fwd[0]), float(fwd[1]), float(fwd[2])),
        spy.float3(float(up[0]), float(up[1]), float(up[2])),
    )
    entity.transform = transform

    camera = entity.create_component(f2.Camera)
    camera.width = int(width)
    camera.height = int(height)
    camera.fov_y = float(fov_y)
    return camera


def make_mitsuba_pr1939_scene(
    device: spy.Device,
    grid: np.ndarray,
    grid_scale: float = 1.0,
    albedo: float | tuple[float, float, float] = 0.8,
    medium_scale: float = 2.0,
    anisotropy: float = 0.0,
    width: int = 16,
    height: int = 16,
    include_sphere: bool = True,
    light_radiance: float | tuple[float, float, float] = 1.0,
    adaptive: dict[str, Any] | None = None,
    albedo_grid: np.ndarray | None = None,
) -> VolumeScene:
    """Build the Falcor2 equivalent of `make_scene` from Mitsuba PR #1939's test suite.

    - Constant white environment light (`radiance = 1.0`)
    - Perspective camera at `[0, 0, 4]` looking at `[0, 0, 0]`, `fov_y = 45` deg
    - Heterogeneous grid volume covering `[-1, 1]^3`, `albedo = 0.8`, `scale = 2.0`
    - Optional opaque diffuse sphere embedded inside the medium at `[0.5, 0, 0]`,
      `radius = 0.35`, `reflectance = [0.5, 0.5, 0.5]`
    - `adaptive=dict(root_dims=..., max_depth=..., tol=..., empty_eps=...)` builds the medium
      as an `AdaptiveVolume` via `from_dense` (tol / empty_eps in sigma units, i.e. after
      `medium_scale`) instead of a dense grid
    - `albedo_grid` (same dims as `grid`, RGB): spatially varying albedo instead of `albedo`
    """
    scene = f2.Scene.create(device)

    # Constant illumination matching Mitsuba `{'type': 'constant', 'radiance': 1.0}`
    light = scene.create_entity().create_component(f2.ConstantLight)
    if isinstance(light_radiance, (int, float)):
        light.color = spy.float3(1.0, 1.0, 1.0)
        light.intensity = float(light_radiance)
    else:
        light.color = spy.float3(float(light_radiance[0]), float(light_radiance[1]), float(light_radiance[2]))
        light.intensity = 1.0

    # Opaque diffuse sphere inside the medium
    if include_sphere:
        positions, indices, normals = make_uv_sphere_mesh(radius=0.35, center=(0.0, 0.0, 0.0))
        geom = scene.create_geometry(f2.StaticMeshGeometry)
        geom.set_mesh_data(positions=positions, sub_mesh_indices=[indices], normals=normals)

        mat = scene.create_material(f2.StandardMaterial)
        mat.base_color_factor = spy.float3(0.5, 0.5, 0.5)
        mat.metallic_factor = 0.0
        mat.roughness_factor = 1.0

        sphere_entity = scene.create_entity()
        sphere_tf = f2.Transform()
        sphere_tf.translation = spy.float3(0.5, 0.0, 0.0)
        sphere_entity.transform = sphere_tf
        inst = sphere_entity.create_component(f2.GeometryInstance)
        inst.geometry = geom
        inst.materials = [mat]

    camera = add_look_at_camera(
        scene,
        eye=(0.0, 0.0, 4.0),
        target=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        fov_y=45.0,
        width=width,
        height=height,
    )
    scene.update()

    scaled_grid = (np.asarray(grid, dtype=np.float32) * float(grid_scale)).astype(np.float32)
    vol = _make_grid_volume(
        scaled_grid,
        adaptive,
        albedo_grid=albedo_grid,
        aabb_min=(-1.0, -1.0, -1.0),
        aabb_max=(1.0, 1.0, 1.0),
        albedo=albedo,
        scale=medium_scale,
        anisotropy=anisotropy,
    )
    bundle = VolumeBundle(device=device, volumes=[vol])
    return VolumeScene(scene=scene, camera=camera, volumes=bundle, is_orthographic=False)


def make_colored_slab_scene(
    device: spy.Device,
    width: int = 16,
    height: int = 16,
) -> VolumeScene:
    """Build the Falcor2 equivalent of `make_colored_slab_scene` (Mitsuba PR #1939 test08).

    A colored homogeneous absorbing slab `[-0.5, 0.5]^3` (`sigma_t=[0.1, 0.5, 1.0]`,
    `scale=2.0`, `albedo=0.0`) in front of a white background, alongside an unseen
    heterogeneous cube at `[10, 0, 0]`, viewed with an orthographic camera.
    Analytical transmittance along each camera ray through depth 1.0 is
    `exp(-scale * sigma_t * 1.0) = exp(-[0.2, 1.0, 2.0])`.
    """
    scene = f2.Scene.create(device)

    light = scene.create_entity().create_component(f2.ConstantLight)
    light.color = spy.float3(1.0, 1.0, 1.0)
    light.intensity = 1.0

    # Camera centered at z=5 looking down -Z; orthographic FOV calibrated so image_u/v
    # span [-0.3, 0.3], matching Mitsuba's `T().scale([0.3, 0.3, 1])`.
    camera = add_look_at_camera(
        scene,
        eye=(0.0, 0.0, 5.0),
        target=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        fov_y=float(np.degrees(2.0 * np.arctan(0.3))),
        width=width,
        height=height,
    )
    scene.update()

    slab = HomogeneousVolume(
        aabb_min=(-0.5, -0.5, -0.5),
        aabb_max=(0.5, 0.5, 0.5),
        sigma_t=(0.1, 0.5, 1.0),
        albedo=0.0,
        scale=2.0,
    )
    unseen = HeterogeneousVolume(
        sigma_t_grid=np.full((2, 2, 2, 1), 0.5, dtype=np.float32),
        aabb_min=(9.0, -1.0, -1.0),
        aabb_max=(11.0, 1.0, 1.0),
        albedo=0.5,
        scale=1.0,
    )
    bundle = VolumeBundle(device=device, volumes=[slab, unseen])
    return VolumeScene(scene=scene, camera=camera, volumes=bundle, is_orthographic=True)


def make_procedural_cloud_grid(resolution: int = 16, channels: int = 1) -> np.ndarray:
    """Create a smooth multi-lobe 3D cloud density grid for rendering & optimization demos."""
    coords = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")

    # Three overlapping Gaussian cloud puffs (reminiscent of a bunny/cloud silhouette)
    blob1 = np.exp(-((x + 0.15) ** 2 + (y + 0.1) ** 2 + z**2) / (2.0 * 0.32**2))
    blob2 = 0.85 * np.exp(-((x - 0.28) ** 2 + (y - 0.22) ** 2 + (z - 0.08) ** 2) / (2.0 * 0.22**2))
    blob3 = 0.65 * np.exp(-((x - 0.05) ** 2 + (y - 0.42) ** 2 + (z + 0.12) ** 2) / (2.0 * 0.18**2))

    density = np.clip(2.2 * (blob1 + blob2 + blob3) - 0.25, 0.0, 3.0).astype(np.float32)
    if channels == 1:
        return density[..., None]
    if channels == 3:
        rgb = np.stack([density * 1.0, density * 0.75, density * 1.25], axis=-1).astype(np.float32)
        return rgb
    raise ValueError("channels must be 1 or 3")


def make_procedural_cloud_albedo(resolution: int = 16) -> np.ndarray:
    """Smooth RGB albedo field in [0.25, 0.95] for `make_procedural_cloud_grid`: warm (orange)
    lower-left lobe, cool (blue-green) upper-right lobe, a pinkish top lobe, blended smoothly.
    Shape (resolution, resolution, resolution, 3), cell-centered like the density grid."""
    coords = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    w1 = np.exp(-((x + 0.15) ** 2 + (y + 0.1) ** 2 + z**2) / (2.0 * 0.32**2))
    w2 = 0.85 * np.exp(-((x - 0.28) ** 2 + (y - 0.22) ** 2 + (z - 0.08) ** 2) / (2.0 * 0.22**2))
    w3 = 0.65 * np.exp(-((x - 0.05) ** 2 + (y - 0.42) ** 2 + (z + 0.12) ** 2) / (2.0 * 0.18**2))
    colors = np.array([[0.95, 0.55, 0.25], [0.3, 0.75, 0.9], [0.9, 0.4, 0.75]], dtype=np.float32)
    wsum = w1 + w2 + w3 + 1e-3
    rgb = (w1[..., None] * colors[0] + w2[..., None] * colors[1] + w3[..., None] * colors[2]) / wsum[..., None]
    # Gentle variation along z so the albedo is not piecewise constant inside a lobe.
    rgb = rgb * (0.9 + 0.1 * np.cos(np.pi * z))[..., None]
    return np.clip(rgb, 0.25, 0.95).astype(np.float32)


def make_multiview_scene(
    device: spy.Device,
    grid: np.ndarray,
    num_views: int = 6,
    radius: float = 3.5,
    elevation: float = 0.6,
    width: int = 64,
    height: int = 64,
    albedo: float | tuple[float, float, float] = 0.85,
    medium_scale: float = 2.0,
    anisotropy: float = 0.2,
    adaptive: dict[str, Any] | None = None,
    albedo_grid: np.ndarray | None = None,
) -> tuple[f2.Scene, list[f2.Camera], VolumeBundle]:
    """Create a multi-view Falcor2 scene with directional + ambient lighting for inverse volume rendering.

    `adaptive=dict(...)` builds the medium as an `AdaptiveVolume.from_dense` tree (see
    `make_mitsuba_pr1939_scene`). `albedo_grid` (same dims as `grid`, RGB) gives the medium a
    spatially varying albedo (also for adaptive builds).
    """
    scene = f2.Scene.create(device)

    # Soft ambient light + directional key light for rich 3D shading cues
    ambient = scene.create_entity().create_component(f2.ConstantLight)
    ambient.color = spy.float3(0.45, 0.5, 0.6)
    ambient.intensity = 1.0

    key_entity = scene.create_entity()
    key_tf = f2.Transform()
    key_dir = np.array([-0.6, -0.7, -0.4], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    key_tf.rotation = spy.math.quat_from_look_at(
        spy.float3(float(key_dir[0]), float(key_dir[1]), float(key_dir[2])),
        spy.float3(0.0, 1.0, 0.0),
    )
    key_entity.transform = key_tf
    key_light = key_entity.create_component(f2.DistantLight)
    key_light.color = spy.float3(1.0, 0.92, 0.82)
    key_light.intensity = 2.5

    cameras: list[f2.Camera] = []
    for k in range(num_views):
        angle = 2.0 * np.pi * k / num_views
        eye = (
            float(radius * np.cos(angle)),
            float(elevation * (1.0 if k % 2 == 0 else -0.4)),
            float(radius * np.sin(angle)),
        )
        cameras.append(
            add_look_at_camera(
                scene,
                eye=eye,
                target=(0.0, 0.0, 0.0),
                up=(0.0, 1.0, 0.0),
                fov_y=45.0,
                width=width,
                height=height,
            )
        )

    scene.update()
    vol = _make_grid_volume(
        np.asarray(grid, dtype=np.float32),
        adaptive,
        albedo_grid=albedo_grid,
        aabb_min=(-1.0, -1.0, -1.0),
        aabb_max=(1.0, 1.0, 1.0),
        albedo=albedo,
        scale=medium_scale,
        anisotropy=anisotropy,
    )
    bundle = VolumeBundle(device=device, volumes=[vol])
    return scene, cameras, bundle


# ============================================================================ astronaut-rotated (phase 3c)

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "scenes"
SCENE_ASSETS = {
    "astronaut-rotated": ASSET_DIR / "astronaut_rotated.json",
    "dust-devil": ASSET_DIR / "dust_devil.json",
}
ASTRONAUT_ASSET = SCENE_ASSETS["astronaut-rotated"]
DUST_DEVIL_ASSET = SCENE_ASSETS["dust-devil"]
# Adaptive media of the converted Mitsuba scenes: roots 4^3, finest level 4 * 8 * 2^3 = 256^3 voxels.
MITSUBA_ROOT_DIMS = (4, 4, 4)
MITSUBA_MAX_DEPTH = 3
ASTRONAUT_ROOT_DIMS = MITSUBA_ROOT_DIMS
ASTRONAUT_MAX_DEPTH = MITSUBA_MAX_DEPTH


def load_scene_asset(name_or_path: str | Path) -> dict[str, Any]:
    """A committed scene asset written by `tools/convert_mitsuba_scene.py`: a scene name
    ("astronaut-rotated", "dust-devil") or a path to the JSON."""
    path = SCENE_ASSETS.get(str(name_or_path), name_or_path)
    return json.loads(Path(path).read_text())


def load_astronaut_asset(path: str | Path | None = None) -> dict[str, Any]:
    """The committed astronaut-rotated asset (or the JSON at `path`)."""
    return load_scene_asset(path or ASTRONAUT_ASSET)


def load_dust_devil_asset(path: str | Path | None = None) -> dict[str, Any]:
    """The committed dust-devil asset (or the JSON at `path`)."""
    return load_scene_asset(path or DUST_DEVIL_ASSET)


def scene_views(asset: dict[str, Any]) -> list[int]:
    """Sensor indices that have a reference image (all cameras unless the asset lists them)."""
    return list(asset.get("reference_views", range(len(asset["cameras"]))))


def load_ground_truth(asset: dict[str, Any], data_root: str | Path | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """The asset's ground-truth (sigma_t data (n, n, n, 1), albedo (n, n, n, 3)) grids, or None."""
    from .mitsuba_io import data_root as _root, read_vol

    gt = asset.get("ground_truth")
    if not gt:
        return None
    root = _root(data_root)
    return read_vol(root / gt["sigma_t"]), read_vol(root / gt["albedo"])


def mitsuba_fov_y(fov_x_deg: float, width: int, height: int) -> float:
    """Vertical fov (degrees) of a Mitsuba perspective sensor with `fov_axis="x"`."""
    return float(np.degrees(2.0 * np.arctan(np.tan(np.radians(fov_x_deg) / 2.0) * height / width)))


def add_mitsuba_envmap(scene: f2.Scene, path: str | Path, scale: float = 1.0, y_rotation_deg: float = 0.0) -> f2.EnvMapLight:
    """Attach a Falcor2 `EnvMapLight` that reproduces a Mitsuba `envmap` emitter.

    Mitsuba (`src/emitters/envmap.cpp`, `direction_to_uv`) maps the object-space direction d to
    `u = atan2(d.x, -d.z) / (2 pi)` (wrapped to [0, 1)), `v = acos(d.y) / pi`; Falcor2's
    `world_to_latlong_map` uses the same v and `u = atan2(d.x, -d.z) / (2 pi) + 0.5`. A half-turn
    offset in u is a 180 degree rotation about +y ((x, z) -> (-x, -z) shifts atan2 by pi), so the
    light entity gets `R_mitsuba(y_rotation) * R_y(180)`. Both use row 0 = top (v = 0 at +y) and
    the same handedness (no mirroring); the empty-medium background test
    (`tests/test_astronaut_scene.py`) checks this against the reference renders.

    Brightness: Mitsuba returns `texel * scale`; Falcor2 returns `texel * color * intensity *
    2^exposure`, so `color = 1`, `intensity = scale`, `exposure = 0`.
    """
    entity = scene.create_entity()
    tf = f2.Transform()
    half = np.radians(180.0 + float(y_rotation_deg)) / 2.0
    tf.rotation = spy.quatf(0.0, float(np.sin(half)), 0.0, float(np.cos(half)))
    entity.transform = tf
    light = entity.create_component(f2.EnvMapLight)
    light.env_map_path = str(path)
    light.color = spy.float3(1.0, 1.0, 1.0)
    light.intensity = float(scale)
    light.exposure = 0.0
    return light


@dataclass
class MitsubaScene:
    """Falcor2 scene converted from an old Mitsuba scene: env map light, cameras, medium
    (`make_mitsuba_scene`, `make_astronaut_scene`, `make_dust_devil_scene`)."""

    scene: f2.Scene
    cameras: list[f2.Camera]
    camera_indices: list[int]
    volumes: VolumeBundle
    asset: dict[str, Any]
    width: int
    height: int
    downsample: int
    light: Any = None

    def camera(self, index: int) -> f2.Camera:
        """Camera of sensor `index` (reference image index)."""
        return self.cameras[self.camera_indices.index(int(index))]


AstronautScene = MitsubaScene


def make_mitsuba_medium(
    asset: dict[str, Any],
    medium: str = "dense",
    resolution: int = 64,
    adaptive_depth: int = 1,
    sigma_t_grid: np.ndarray | None = None,
    albedo_grid: np.ndarray | None = None,
    tol: float = -1.0,
    empty_eps: float = -1.0,
    albedo_tol: float = -1.0,
    majorant_cell_factor: int = 8,
) -> HeterogeneousVolume | AdaptiveVolume:
    """Medium of a converted Mitsuba scene in grid *data* units (sigma = asset scale * data,
    Mitsuba's convention), isotropic phase, RGB albedo grid.

    - medium="dense": `HeterogeneousVolume` with `sigma_t_grid` / `albedo_grid` when given, else
      constant `init_sigma_t` / `init_albedo` grids at `resolution`^3; coarse majorant grid with
      `majorant_cell_factor` voxels per cell edge (default 8, like the old runs'
      `majorant_resolution_factor=8`; 0 = one global majorant).
    - medium="adaptive": `AdaptiveVolume` with roots 4^3 and max_depth 3 (finest 256^3). Without
      grids: a uniform tree at depth `adaptive_depth` (grid 32 * 2^depth, depth 1 = 64^3-equivalent)
      holding the constant init values. With grids (dims 32 * 2^k): `from_dense(tol, empty_eps,
      albedo_tol)` (negative = uniform tree; tol / empty_eps in sigma units).
    """
    m = asset["medium"]
    common = dict(
        aabb_min=tuple(m["aabb_min"]),
        aabb_max=tuple(m["aabb_max"]),
        albedo=float(m["init_albedo"]),
        scale=float(m["scale"]),
        anisotropy=0.0,
    )
    if medium == "adaptive" and sigma_t_grid is None:
        resolution = MITSUBA_ROOT_DIMS[0] * 8 * (1 << int(adaptive_depth))
    if sigma_t_grid is None:
        sigma_t_grid = np.full((resolution,) * 3 + (1,), float(m["init_sigma_t"]), dtype=np.float32)
    if albedo_grid is None:
        albedo_grid = np.full(tuple(np.asarray(sigma_t_grid).shape[:3]) + (3,), float(m["init_albedo"]), dtype=np.float32)
    if medium == "dense":
        return HeterogeneousVolume(
            sigma_t_grid=sigma_t_grid, albedo_grid=albedo_grid, majorant_cell_factor=majorant_cell_factor, **common
        )
    if medium == "adaptive":
        return AdaptiveVolume.from_dense(
            sigma_t_grid, root_dims=MITSUBA_ROOT_DIMS, max_depth=MITSUBA_MAX_DEPTH, tol=tol,
            empty_eps=empty_eps, albedo_grid=albedo_grid, albedo_tol=albedo_tol, **common,
        )
    raise ValueError(f"unknown medium kind {medium!r} (dense | adaptive)")


make_astronaut_medium = make_mitsuba_medium


def make_mitsuba_scene(
    device: spy.Device,
    asset: dict[str, Any],
    data_root: str | Path | None = None,
    views: Sequence[int] | None = None,
    downsample: int = 1,
    medium: str = "dense",
    resolution: int = 64,
    adaptive_depth: int = 1,
    sigma_t_grid: np.ndarray | None = None,
    albedo_grid: np.ndarray | None = None,
    envmap: bool = True,
    **medium_kwargs: Any,
) -> MitsubaScene:
    """Build a converted Mitsuba scene from its asset (`load_scene_asset`).

    - Cameras: the requested sensor indices (default all cameras), film divided by `downsample`
      (must divide both sides), vertical fov from Mitsuba's horizontal fov.
    - Light: the env map (`add_mitsuba_envmap`, file under `data_root`); `envmap=False` uses no
      light (useful without the data).
    - Medium: see `make_astronaut_medium` (`medium`, `resolution`, `adaptive_depth`, grids, and
      `tol` / `empty_eps` / `albedo_tol` via `medium_kwargs`); `medium="empty"` gives a dense
      all-zero grid (background only).

    Render with `mitsuba_scene_integrator(device, asset)` (max_depth / rr_depth of the asset).
    """
    from .mitsuba_io import data_root as _root

    d = int(downsample)
    W, H = int(asset["width"]), int(asset["height"])
    if W % d or H % d:
        raise ValueError(f"downsample {d} must divide the film size {W}x{H}")
    width, height = W // d, H // d
    fov_y = mitsuba_fov_y(float(asset["fov_x_deg"]), W, H)
    indices = list(range(len(asset["cameras"]))) if views is None else [int(v) for v in views]

    scene = f2.Scene.create(device)
    light = None
    if envmap:
        e = asset["envmap"]
        light = add_mitsuba_envmap(scene, _root(data_root) / e["path"], e["scale"], e["y_rotation_deg"])
    cams = []
    for i in indices:
        c = asset["cameras"][i]
        cams.append(add_look_at_camera(scene, c["origin"], c["target"], c["up"], fov_y=fov_y, width=width, height=height))
    scene.update()

    if medium == "empty":
        m = asset["medium"]
        vol: Any = HeterogeneousVolume(
            sigma_t_grid=np.zeros((2, 2, 2, 1), np.float32), aabb_min=tuple(m["aabb_min"]),
            aabb_max=tuple(m["aabb_max"]), albedo=float(m["init_albedo"]), scale=float(m["scale"]),
        )
    else:
        vol = make_mitsuba_medium(
            asset, medium, resolution=resolution, adaptive_depth=adaptive_depth,
            sigma_t_grid=sigma_t_grid, albedo_grid=albedo_grid, **medium_kwargs,
        )
    bundle = VolumeBundle(device=device, volumes=[vol])
    return MitsubaScene(
        scene=scene, cameras=cams, camera_indices=indices, volumes=bundle, asset=asset,
        width=width, height=height, downsample=d, light=light,
    )


def make_astronaut_scene(
    device: spy.Device,
    data_root: str | Path | None = None,
    views: Sequence[int] | None = None,
    downsample: int = 1,
    medium: str = "dense",
    resolution: int = 64,
    adaptive_depth: int = 1,
    sigma_t_grid: np.ndarray | None = None,
    albedo_grid: np.ndarray | None = None,
    envmap: bool = True,
    asset: dict[str, Any] | None = None,
    **medium_kwargs: Any,
) -> MitsubaScene:
    """astronaut-rotated (film 720x1080, references are mesh renders): `make_mitsuba_scene` with
    `assets/scenes/astronaut_rotated.json` unless `asset` is given."""
    return make_mitsuba_scene(
        device, asset or load_astronaut_asset(), data_root=data_root, views=views, downsample=downsample,
        medium=medium, resolution=resolution, adaptive_depth=adaptive_depth, sigma_t_grid=sigma_t_grid,
        albedo_grid=albedo_grid, envmap=envmap, **medium_kwargs,
    )


def make_dust_devil_scene(
    device: spy.Device,
    data_root: str | Path | None = None,
    views: Sequence[int] | None = None,
    downsample: int = 1,
    medium: str = "dense",
    resolution: int = 64,
    adaptive_depth: int = 1,
    sigma_t_grid: np.ndarray | None = None,
    albedo_grid: np.ndarray | None = None,
    envmap: bool = True,
    asset: dict[str, Any] | None = None,
    **medium_kwargs: Any,
) -> MitsubaScene:
    """dust-devil (film 620x720, AABB [0,-0.5,0]..[1,1.5,1], sigma scale 100, env scale 1; references
    are renders of the 256^3 ground-truth volume, see `load_ground_truth`; sensor 53 has no
    reference, see `scene_views`): `make_mitsuba_scene` with `assets/scenes/dust_devil.json`."""
    return make_mitsuba_scene(
        device, asset or load_dust_devil_asset(), data_root=data_root, views=views, downsample=downsample,
        medium=medium, resolution=resolution, adaptive_depth=adaptive_depth, sigma_t_grid=sigma_t_grid,
        albedo_grid=albedo_grid, envmap=envmap, **medium_kwargs,
    )


def medium_footprint(asset: dict[str, Any], index: int, width: int, height: int, dilate: int = 2) -> np.ndarray:
    """(height, width) bool mask of pixels whose center ray (pinhole camera of sensor `index`, row 0
    at the top) hits the medium AABB, dilated by `dilate` pixels. Pixels outside see only the
    environment map, whatever the medium."""
    c = asset["cameras"][int(index)]
    o, t, up = (np.asarray(c[k], dtype=np.float64) for k in ("origin", "target", "up"))
    f = (t - o) / np.linalg.norm(t - o)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    tx = np.tan(np.radians(float(asset["fov_x_deg"])) / 2.0)
    ty = tx * float(asset["height"]) / float(asset["width"])
    X, Y = np.meshgrid((np.arange(width) + 0.5) / width * 2 - 1, (np.arange(height) + 0.5) / height * 2 - 1)
    d = f + X[..., None] * tx * r - Y[..., None] * ty * u
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    bmin = np.asarray(asset["medium"]["aabb_min"], dtype=np.float64)
    bmax = np.asarray(asset["medium"]["aabb_max"], dtype=np.float64)
    t0, t1 = (bmin - o) / d, (bmax - o) / d
    hit = np.minimum(t1, t0).max(-1) <= np.maximum(t0, t1).min(-1)
    hit &= np.maximum(t0, t1).min(-1) >= 0
    for _ in range(int(dilate)):
        m = hit.copy()
        m[1:] |= hit[:-1]
        m[:-1] |= hit[1:]
        m[:, 1:] |= hit[:, :-1]
        m[:, :-1] |= hit[:, 1:]
        hit = m
    return hit


def astronaut_integrator(device: spy.Device, asset: dict[str, Any] | None = None, kind: str = "sm_quad", **kwargs: Any):
    """Integrator for a converted Mitsuba scene (default astronaut-rotated) with the asset's
    max_depth / rr_depth (alias `mitsuba_scene_integrator`).

    kind: "sm_quad" (default), "sm_linear" or "prb". `gradient_samples_per_segment` (probes per
    segment, default 4 = the old `*-n4` configs) and other kwargs go to the integrator."""
    from .integrator import PRBVolpathSMIntegrator

    asset = asset or load_astronaut_asset()
    it = asset["integrator"]
    kwargs.setdefault("rr_depth", int(it["rr_depth"]))
    md = int(kwargs.pop("max_depth", it["max_depth"]))
    factory = {
        "sm_quad": PRBVolpathSMIntegrator.quad,
        "sm_linear": PRBVolpathSMIntegrator.linear,
        "prb": PRBVolpathSMIntegrator.prb_baseline,
    }[kind]
    return factory(device, max_depth=md, **kwargs)


mitsuba_scene_integrator = astronaut_integrator
