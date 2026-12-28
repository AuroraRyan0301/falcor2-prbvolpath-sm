# SPDX-License-Identifier: Apache-2.0
"""Scene builders matching Mitsuba PR #1939 tests and multi-view inverse volume rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import falcor2 as f2
import numpy as np
import slangpy as spy

from .adaptive import AdaptiveVolume
from .volume import HeterogeneousVolume, HomogeneousVolume, VolumeBundle


def _make_grid_volume(
    grid: np.ndarray,
    adaptive: dict[str, Any] | None,
    **medium: Any,
) -> HeterogeneousVolume | AdaptiveVolume:
    """Dense `HeterogeneousVolume`, or `AdaptiveVolume.from_dense(grid, **adaptive, **medium)`
    when `adaptive` is given (keys: root_dims, max_depth, tol, empty_eps, majorant_scale)."""
    if adaptive is None:
        return HeterogeneousVolume(sigma_t_grid=grid, **medium)
    return AdaptiveVolume.from_dense(grid, **dict(adaptive), **medium)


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
) -> tuple[f2.Scene, list[f2.Camera], VolumeBundle]:
    """Create a multi-view Falcor2 scene with directional + ambient lighting for inverse volume rendering.

    `adaptive=dict(...)` builds the medium as an `AdaptiveVolume.from_dense` tree (see
    `make_mitsuba_pr1939_scene`).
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
        aabb_min=(-1.0, -1.0, -1.0),
        aabb_max=(1.0, 1.0, 1.0),
        albedo=albedo,
        scale=medium_scale,
        anisotropy=anisotropy,
    )
    bundle = VolumeBundle(device=device, volumes=[vol])
    return scene, cameras, bundle
