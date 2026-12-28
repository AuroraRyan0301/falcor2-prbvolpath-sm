# SPDX-License-Identifier: Apache-2.0
"""Phase 3c: environment-map lighting (Falcor2 EnvMapLight) end to end, with a small synthetic,
clearly non-uniform lat-long map (gradient + bright spot) written to a temporary EXR.

a. Camera rays through an empty (sigma = 0) medium see exactly the lat-long texture, looked up in
   NumPy with Falcor2's convention: object-space direction d = R^T d_ws (R = light entity
   rotation), u = atan2(d.x, -d.z) / (2 pi) + 0.5, v = acos(d.y) / pi (v = 0 is +y, texel rows
   top to bottom), bilinear, texel-centered, wrap; radiance = texel * color * intensity *
   2^exposure. Also pins down the Mitsuba envmap convention (u_M = u_F - 0.5): a Falcor2
   y-rotation of theta + 180 deg reproduces a Mitsuba envmap with to_world = rotate_y(theta).
b. In a scattering medium, NEE + MIS and pure phase sampling (use_nee=False) agree (checks the
   importance-map sampling and the env-map pdf used for MIS).
c. SM quad, SM linear and PRB extinction gradients and SM albedo-grid gradients agree with
   central finite differences under the env map (no sigma = 0 voxels, so PRB is unbiased).
"""

from __future__ import annotations

import math

import falcor2 as f2
import numpy as np
import pytest
import slangpy as spy

from falcor2_volpath_sm import (
    HeterogeneousVolume,
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    make_procedural_cloud_grid,
)
from falcor2_volpath_sm.scenes import VolumeScene, add_look_at_camera

from _grad_helpers import channel_gradient_sums

ENV_H, ENV_W = 32, 64
LIGHT_COLOR = (1.0, 0.5, 0.25)
LIGHT_INTENSITY = 0.7
LIGHT_EXPOSURE = 0.5
LIGHT_SCALE = np.asarray(LIGHT_COLOR) * LIGHT_INTENSITY * 2.0**LIGHT_EXPOSURE


def make_env_texture() -> np.ndarray:
    """(ENV_H, ENV_W, 3) float32: smooth RGB gradients in u and v plus a bright spot in the upper
    hemisphere at u ~ 0.66 (not symmetric under any flip or half turn)."""
    v = (np.arange(ENV_H) + 0.5) / ENV_H
    u = (np.arange(ENV_W) + 0.5) / ENV_W
    uu, vv = np.meshgrid(u, v)
    tex = np.stack([0.2 + 0.8 * uu, 0.3 + 0.6 * vv, 0.5 + 0.4 * np.sin(2.0 * np.pi * uu)], axis=-1)
    tex[4:8, 40:45] += np.array([6.0, 4.0, 2.0])
    return tex.astype(np.float32)


@pytest.fixture(scope="module")
def env_map(tmp_path_factory) -> tuple[str, np.ndarray]:
    tex = make_env_texture()
    rgba = np.concatenate([tex, np.ones(tex.shape[:2] + (1,), np.float32)], axis=-1)
    path = str(tmp_path_factory.mktemp("envmap") / "env.exr")
    spy.Bitmap(rgba).write(path)
    return path, tex


def add_env_light(scene: f2.Scene, path: str, y_rotation_deg: float = 0.0) -> f2.EnvMapLight:
    entity = scene.create_entity()
    if y_rotation_deg != 0.0:
        tf = f2.Transform()
        tf.rotation = spy.math.quat_from_angle_axis(math.radians(y_rotation_deg), spy.float3(0.0, 1.0, 0.0))
        entity.transform = tf
    light = entity.create_component(f2.EnvMapLight)
    light.env_map_path = path
    light.color = spy.float3(*LIGHT_COLOR)
    light.intensity = LIGHT_INTENSITY
    light.exposure = LIGHT_EXPOSURE
    return light


def bilinear_wrap(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Texel-centered bilinear lookup with wrap addressing in u and v (Falcor2's default sampler)."""
    h, w = tex.shape[:2]
    x = u * w - 0.5
    y = v * h - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]

    def g(yy, xx):
        return tex[yy % h, xx % w].astype(np.float64)

    return (
        g(y0, x0) * (1 - fx) * (1 - fy)
        + g(y0, x0 + 1) * fx * (1 - fy)
        + g(y0 + 1, x0) * (1 - fx) * fy
        + g(y0 + 1, x0 + 1) * fx * fy
    )


def rot_y(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def camera_dirs(camera: f2.Camera, w: int, h: int, sub: int) -> np.ndarray:
    """World directions of sub x sub stratified samples per pixel, shape (h, w, sub*sub, 3),
    following generate_camera_ray (uv.y flipped, camera.get_ray)."""
    cu = camera.calc_uniforms(w, h)
    U, V, W = (np.array(list(x), dtype=np.float64) for x in (cu.image_u, cu.image_v, cu.image_w))
    j = (np.arange(sub) + 0.5) / sub
    px = (np.arange(w)[None, :, None, None] + j[None, None, None, :]) / w
    py = (np.arange(h)[:, None, None, None] + j[None, None, :, None]) / h
    px, py = np.broadcast_arrays(px, py)
    ndx = px * 2.0 - 1.0
    ndy = (1.0 - py) * 2.0 - 1.0
    d = ndx[..., None] * U + ndy[..., None] * V + W
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return d.reshape(h, w, sub * sub, 3)


def latlong_falcor(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.arctan2(d[..., 0], -d[..., 2]) / (2.0 * np.pi) + 0.5
    v = np.arccos(np.clip(d[..., 1], -1.0, 1.0)) / np.pi
    return u, v


def latlong_mitsuba(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mitsuba 3 envmap direction_to_uv (u without the +0.5 offset)."""
    u = np.arctan2(d[..., 0], -d[..., 2]) / (2.0 * np.pi)
    v = np.arccos(np.clip(d[..., 1], -1.0, 1.0)) / np.pi
    return u - np.floor(u), v


# ----------------------------------------------------------------------------- a. background


BG_RES, BG_SPP, BG_SUB = 32, 256, 8
BG_VIEWS = [  # (target, up): three directions incl. one looking almost straight up
    ((1.0, 0.3, 0.2), (0.0, 1.0, 0.0)),
    ((-0.3, -0.2, -1.0), (0.0, 1.0, 0.0)),
    ((0.2, 1.0, 0.1), (1.0, 0.0, 0.0)),
]


@pytest.mark.parametrize(
    "y_rotation_deg, convention, mitsuba_rotation",
    [
        pytest.param(0.0, "falcor", 0.0, id="rot0"),
        pytest.param(70.0, "falcor", 0.0, id="rot70"),
        pytest.param(180.0 + 30.0, "mitsuba", 30.0, id="mitsuba_rot30"),
    ],
)
def test_envmap_background_matches_latlong_lookup(
    device: spy.Device, env_map, y_rotation_deg: float, convention: str, mitsuba_rotation: float
) -> None:
    path, tex = env_map
    scene = f2.Scene.create(device)
    add_env_light(scene, path, y_rotation_deg)
    cams = [
        add_look_at_camera(scene, eye=(0.0, 0.0, 0.0), target=t, up=up, fov_y=100.0, width=BG_RES, height=BG_RES)
        for t, up in BG_VIEWS
    ]
    scene.update()
    # The cameras sit inside a sigma = 0 medium: escaped rays cross it and then see the env map.
    empty = HeterogeneousVolume(
        sigma_t_grid=np.zeros((4, 4, 4, 1), np.float32), aabb_min=(-0.5, -0.5, -0.5), aabb_max=(0.5, 0.5, 0.5)
    )
    bundle = VolumeBundle(device=device, volumes=[empty])
    integ = PRBVolpathSMIntegrator(device, max_depth=4)

    for k, cam in enumerate(cams):
        img = integ.render(scene, cam, bundle, spp=BG_SPP, seed=11 + k).astype(np.float64)
        d_ws = camera_dirs(cam, BG_RES, BG_RES, BG_SUB)
        if convention == "falcor":
            d_os = d_ws @ rot_y(y_rotation_deg)  # row vectors: R^T d
            u, v = latlong_falcor(d_os)
        else:
            d_os = d_ws @ rot_y(mitsuba_rotation)
            u, v = latlong_mitsuba(d_os)
        samples = bilinear_wrap(tex, u, v) * LIGHT_SCALE  # (h, w, sub^2, 3)
        ref = samples.mean(axis=2)
        # Per pixel: Monte Carlo error of the camera jitter, plus a small relative term for the
        # hardware bilinear weights (8-bit sub-texel precision).
        tol = 5.0 * samples.std(axis=2) / math.sqrt(BG_SPP) + 5e-3 * ref + 1e-4
        err = np.abs(img - ref)
        bad = err > tol
        assert not bad.any(), (
            f"view {k}: {int(bad.sum())} pixel channels off, max err/tol {float((err / tol).max()):.2f}, "
            f"img mean {img.mean(axis=(0, 1))} ref mean {ref.mean(axis=(0, 1))}"
        )
        rel = float(np.abs(img.mean(axis=(0, 1)) / ref.mean(axis=(0, 1)) - 1.0).max())
        assert rel < 2e-3, f"view {k}: image mean off by {rel:.2e}"


# ----------------------------------------------------------------------------- b. NEE vs no NEE


def make_env_medium_scene(
    device: spy.Device,
    path: str,
    grid: np.ndarray,
    albedo_grid: np.ndarray | None = None,
    albedo: float = 0.85,
    scale: float = 2.0,
    anisotropy: float = 0.0,
    res: int = 16,
) -> VolumeScene:
    """make_mitsuba_pr1939_scene's layout (camera at z = 4, medium in [-1, 1]^3, no meshes) lit by
    the synthetic env map, rotated so the bright spot is above and behind-left of the medium."""
    scene = f2.Scene.create(device)
    add_env_light(scene, path, y_rotation_deg=40.0)
    cam = add_look_at_camera(scene, eye=(0.0, 0.0, 4.0), target=(0.0, 0.0, 0.0), fov_y=45.0, width=res, height=res)
    scene.update()
    vol = HeterogeneousVolume(
        sigma_t_grid=np.asarray(grid, np.float32),
        albedo_grid=albedo_grid,
        aabb_min=(-1.0, -1.0, -1.0),
        aabb_max=(1.0, 1.0, 1.0),
        albedo=albedo,
        scale=scale,
        anisotropy=anisotropy,
    )
    return VolumeScene(scene=scene, camera=cam, volumes=VolumeBundle(device=device, volumes=[vol]))


def test_envmap_nee_mis_matches_phase_sampling(device: spy.Device, env_map) -> None:
    """Image statistics (per channel, per 4x4 block of an 8x8 grid) agree within 4 standard errors."""
    path, _ = env_map
    grid = make_procedural_cloud_grid(resolution=16, channels=1)
    vs = make_env_medium_scene(device, path, grid, albedo=0.9, scale=3.0, anisotropy=0.5, res=16)
    n_seeds, spp = 8, 1024

    def stats(use_nee: bool) -> np.ndarray:
        integ = PRBVolpathSMIntegrator(device, max_depth=8, rr_depth=8, use_nee=use_nee)
        out = []
        for s in range(n_seeds):
            img = integ.render(vs.scene, vs.camera, vs.volumes, spp=spp, seed=300 + s)
            out.append(img.reshape(4, 4, 4, 4, 3).mean(axis=(1, 3)).reshape(-1))
        return np.asarray(out, dtype=np.float64)

    a, b = stats(True), stats(False)
    se = np.sqrt((a.var(axis=0) + b.var(axis=0)) / n_seeds)
    diff = np.abs(a.mean(axis=0) - b.mean(axis=0))
    assert np.all(diff < 4.0 * se + 1e-6), f"max diff/se {float((diff / se).max()):.2f}"
    # Sanity: the env map lights the medium, and NEE actually reduces variance.
    assert float(a.mean()) > 0.05
    assert float(a.var(axis=0).sum()) < float(b.var(axis=0).sum())


# ----------------------------------------------------------------------------- c. gradients vs FD


def fd_grid() -> np.ndarray:
    rng = np.random.default_rng(31)
    return rng.uniform(0.4, 1.6, size=(6, 6, 6, 1)).astype(np.float32)


def fd_albedo() -> np.ndarray:
    axes = [np.linspace(0.0, 1.0, 6, dtype=np.float32)] * 3
    x, y, z = np.meshgrid(*axes, indexing="ij")
    alb = np.stack([0.5 + 0.3 * np.sin(3.0 * x + 1.0), 0.55 + 0.25 * np.cos(2.0 * y + z), 0.35 + 0.4 * x * z], axis=-1)
    return np.clip(alb, 0.2, 0.85).astype(np.float32)


FD_INTEGRATORS = [
    pytest.param(dict(segment_slots=5), id="sm_quad"),
    pytest.param(dict(segment_slots=1), id="sm_linear"),
    pytest.param(dict(mode="prb"), id="prb"),
]


def _integrator(device: spy.Device, cfg: dict):
    if cfg.get("mode") == "prb":
        return PRBVolpathIntegrator(device, max_depth=4)
    return PRBVolpathSMIntegrator(device, max_depth=4, **cfg)


def _assert_fd(ad: np.ndarray, fd: np.ndarray, label: str) -> None:
    n = ad.shape[0]
    se = float(np.sqrt(np.var(fd) / n + np.var(ad) / n))
    assert abs(float(ad.mean()) - float(fd.mean())) < 4.0 * se, (
        f"{label}: ad={ad.mean():.4e} fd={fd.mean():.4e} se={se:.1e}"
    )
    assert abs(float(fd.mean())) > 4.0 * se, f"{label}: FD signal too weak for a meaningful check"


@pytest.mark.parametrize("cfg", FD_INTEGRATORS)
def test_envmap_extinction_gradient_finite_differences(device: spy.Device, env_map, cfg: dict) -> None:
    """d mean(img) / d(sigma + h) over all voxels (constant albedo): AD sum vs central FD."""
    path, _ = env_map
    h, n_seeds = 0.04, 8
    grid = fd_grid()
    vs = make_env_medium_scene(device, path, grid, albedo=0.8)
    integ = _integrator(device, cfg)
    fd = np.zeros(n_seeds)
    losses = {}
    for sign in (1.0, -1.0):
        vs.volumes.set_params(0, grid + sign * h)
        losses[sign] = np.asarray(
            [float(integ.render(vs.scene, vs.camera, vs.volumes, spp=2048, seed=s).mean()) for s in range(n_seeds)]
        )
    fd = (losses[1.0] - losses[-1.0]) / (2.0 * h)
    vs.volumes.set_params(0, grid)
    ad = channel_gradient_sums(integ, vs, n_seeds, spp=128)[:, 0]
    _assert_fd(ad, fd, f"sigma {cfg}")


@pytest.mark.parametrize("cfg", FD_INTEGRATORS[:2])
def test_envmap_albedo_gradient_finite_differences(device: spy.Device, env_map, cfg: dict) -> None:
    """Per channel c: d mean(img) / d(albedo + h e_c) (albedo grid) and d / d(sigma + h): AD vs FD."""
    path, _ = env_map
    h, n_seeds = 0.04, 8
    grid, alb = fd_grid(), fd_albedo()
    vs = make_env_medium_scene(device, path, grid, albedo_grid=alb)
    assert vs.volumes.has_albedo_grid
    integ = _integrator(device, cfg)

    def mean_losses() -> np.ndarray:
        return np.asarray(
            [float(integ.render(vs.scene, vs.camera, vs.volumes, spp=1024, seed=s).mean()) for s in range(n_seeds)]
        )

    ad_a = channel_gradient_sums(integ, vs, n_seeds, spp=128, field="albedo")
    for c in range(3):
        e = np.zeros(3, np.float32)
        e[c] = h
        vs.volumes.set_params(0, alb + e, field="albedo")
        lp = mean_losses()
        vs.volumes.set_params(0, alb - e, field="albedo")
        lm = mean_losses()
        _assert_fd(ad_a[:, c], (lp - lm) / (2.0 * h), f"albedo channel {c} {cfg}")
    vs.volumes.set_params(0, alb, field="albedo")

    # Extinction gradient with the albedo grid (sigma_s = albedo(x) sigma_t(x)).
    ad_s = channel_gradient_sums(integ, vs, n_seeds, spp=128)[:, 0]
    vs.volumes.set_params(0, grid + h)
    lp = mean_losses()
    vs.volumes.set_params(0, grid - h)
    lm = mean_losses()
    vs.volumes.set_params(0, grid)
    _assert_fd(ad_s, (lp - lm) / (2.0 * h), f"sigma with albedo grid {cfg}")
