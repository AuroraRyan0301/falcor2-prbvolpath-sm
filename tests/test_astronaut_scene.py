# SPDX-License-Identifier: Apache-2.0
"""Phase 3c: astronaut-rotated scene asset, Mitsuba I/O and dense upsampling
(docs/adaptive_grid.md, "Phase 3c contract").

Data-independent: asset sanity, .vol round trip and axis order, zoom_linear (= scipy zoom order 1,
grid_mode, nearest) on constants / ramps, upsample_dense_volume on the GPU.

Data-dependent (skipped without the old project at VOLPATH_SM_POSTTRACKING / /data/PostTracking):

- converter reproduces assets/scenes/astronaut_rotated.json;
- .vol axis order on the old final volume (the medium ends where the astronaut's bbox ends in y);
- background: empty medium vs the box-downsampled references outside the medium's projected box.
  Measured (1/8 res, 32-64 spp, views 0 / 9 / 21 / 42): PSNR 52-56 dB, mean ratio ref / ours
  0.999-1.001; without the 180 degree env-map compensation 19.5-28 dB. Thresholds: PSNR > 45 dB,
  ratio within 1 %, uncompensated < 35 dB;
- forward match: the old `volpathsimple-drt-mis` final volumes (256^3) at sensor 0 vs the old
  `opt_final_0000.exr` (box-downsampled). The old run used another light than the current
  references: `skylit_garage_4k.exr` at scale 1.0 (identified by the background of its
  `ref_0000.exr`: 38.7 dB, ratio 0.999; kloofendal at any y rotation <= 14 dB). Measured
  (1/12 res, 64 spp, this test): 23.8 dB, mean ratio old / ours 1.12 (1/8 res: 23.9 dB): our image
  is ~11 % darker overall and ~1.5x darker inside the medium (an unexplained difference to the old
  Mitsuba fork; our NEE on / off and dense / adaptive renders agree). Controls: the same volumes
  with x and z swapped give 18.3 dB, lit by kloofendal 12.9 dB. Thresholds: PSNR > 21 dB and mean
  ratio in [1.0, 1.25].
"""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from falcor2_volpath_sm import GPUVolumeOptimizer, HeterogeneousVolume, VolumeBundle
from falcor2_volpath_sm.mitsuba_io import box_downsample, data_root, has_data, load_exr, load_reference, read_vol, write_vol
from falcor2_volpath_sm.resample import upsample_dense_volume, zoom_linear
from falcor2_volpath_sm.volume import dense_majorant_grid_reference, pack_media
from falcor2_volpath_sm.scenes import (
    ASTRONAUT_ASSET,
    astronaut_integrator,
    load_astronaut_asset,
    make_astronaut_scene,
    medium_footprint,
    mitsuba_fov_y,
)

REPO = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not has_data(), reason="old PostTracking data not available")
OLD = "outputs/astronaut-rotated-sn64/volpathsimple-drt-mis"


def _psnr(a, b, mask=None):
    d = (a - b) if mask is None else (a - b)[mask]
    return float(10 * np.log10(1.0 / np.mean(d * d)))


# ============================================================================ asset / I/O (no data)


def test_asset_sanity():
    asset = load_astronaut_asset()
    assert len(asset["cameras"]) == 64
    assert (asset["width"], asset["height"]) == (720, 1080)
    np.testing.assert_allclose(asset["medium"]["aabb_min"], [-1.05, -0.2, -1.0])
    np.testing.assert_allclose(asset["medium"]["aabb_max"], [0.55, 2.3, 0.5])
    assert asset["medium"]["scale"] == 100.0 and asset["envmap"]["scale"] == 0.7
    # fov_axis = "x": the vertical fov is wider for a portrait film.
    assert mitsuba_fov_y(45.0, 720, 1080) == pytest.approx(63.67, abs=0.05)


def test_vol_roundtrip_axis_order(tmp_path):
    nx, ny, nz, c = 5, 3, 4, 2
    x, y, z, ch = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), np.arange(c), indexing="ij")
    grid = (x + 10 * y + 100 * z + 1000 * ch).astype(np.float32)
    path = tmp_path / "g.vol"
    write_vol(path, grid, bbox=((-1, -2, -3), (1, 2, 3)))
    raw = path.read_bytes()
    assert raw[:3] == b"VOL" and raw[3] == 3
    assert struct.unpack_from("<iiiii", raw, 4) == (1, nx, ny, nz, c)
    flat = np.frombuffer(raw, dtype="<f4", offset=48)
    # Mitsuba order: data[((z * ny + y) * nx + x) * C + c], x fastest.
    for xi, yi, zi, ci in [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (4, 2, 3, 1)]:
        assert flat[((zi * ny + yi) * nx + xi) * c + ci] == xi + 10 * yi + 100 * zi + 1000 * ci
    back, bbox = read_vol(path, with_bbox=True)
    np.testing.assert_array_equal(back, grid)
    assert bbox == ((-1, -2, -3), (1, 2, 3))
    write_vol(path, grid[..., 0])  # 3-D input -> 1 channel
    assert read_vol(path).shape == (nx, ny, nz, 1)


def test_box_downsample():
    img = np.arange(4 * 6 * 3, dtype=np.float32).reshape(4, 6, 3)
    out = box_downsample(img, 2)
    assert out.shape == (2, 3, 3)
    np.testing.assert_allclose(out[0, 0], img[:2, :2].mean(axis=(0, 1)))
    with pytest.raises(ValueError):
        box_downsample(img, 4)


# ============================================================================ dense majorant grid (Python side)


def test_dense_majorant_grid_reference_bruteforce():
    rng = np.random.default_rng(5)
    grid = rng.normal(0.5, 1.0, (9, 6, 5, 2)).astype(np.float32)
    grid[1, 2, 3, 0] = np.nan  # NaN counts as 0
    F, factor = 3, 2.0 * 1.05
    ref = dense_majorant_grid_reference(grid, F, factor)
    assert ref.shape == (3, 2, 2)
    g = np.nan_to_num(grid, nan=0.0)
    for c in np.ndindex(*ref.shape):
        sl = tuple(slice(max(ci * F - 1, 0), min((ci + 1) * F, n - 1) + 1) for ci, n in zip(c, grid.shape[:3]))
        exp = np.float32(max(float(g[sl].max()), 0.0)) * np.float32(factor)
        assert ref[c] == exp
    # Packing: descriptor fields and the host-initialized buffer block.
    vols = [HeterogeneousVolume(sigma_t_grid=np.ones((4, 4, 4), np.float32)),
            HeterogeneousVolume(sigma_t_grid=grid[..., :1], majorant_cell_factor=F, scale=2.0)]
    packed = pack_media(vols)
    desc = struct.unpack("<3fI3ff3ff3ff3II4I4I", packed.desc_bytes[112:224])
    assert desc[-2:] == (0, F)
    assert struct.unpack("<3fI3ff3ff3ff3II4I4I", packed.desc_bytes[:112])[-2:] == (0, 0)
    np.testing.assert_array_equal(packed.majorant_grid, dense_majorant_grid_reference(vols[1]).reshape(-1))


def test_astronaut_dense_uses_majorant_cells():
    from falcor2_volpath_sm.scenes import make_astronaut_medium

    asset = load_astronaut_asset()
    vol = make_astronaut_medium(asset, "dense", resolution=64)
    assert vol.majorant_cell_factor == 8 and vol.majorant_cell_dims == (8, 8, 8)
    assert make_astronaut_medium(asset, "dense", resolution=64, majorant_cell_factor=0).majorant_cell_factor == 0


# ============================================================================ upsampling


def _zoom_bruteforce(arr, new_dims):
    """scipy.ndimage.zoom(order=1, mode='nearest', prefilter=False, grid_mode=True), per point."""
    out = np.zeros(tuple(new_dims) + arr.shape[3:], np.float64)
    dims = arr.shape[:3]
    for idx in np.ndindex(*new_dims):
        coord = [min(max((o + 0.5) * n / m - 0.5, 0.0), n - 1) for o, n, m in zip(idx, dims, new_dims)]
        i0 = [int(np.floor(cc)) for cc in coord]
        val = 0.0
        for corner in np.ndindex(2, 2, 2):
            w, ii = 1.0, []
            for a in range(3):
                f = coord[a] - i0[a]
                ii.append(min(i0[a] + corner[a], dims[a] - 1))
                w *= f if corner[a] else 1.0 - f
            val = val + w * arr[tuple(ii)]
        out[idx] = val
    return out


def test_zoom_linear_matches_scipy_semantics():
    rng = np.random.default_rng(3)
    arr = rng.random((3, 4, 2, 2)).astype(np.float32)
    np.testing.assert_allclose(zoom_linear(arr, (6, 8, 4)), _zoom_bruteforce(arr, (6, 8, 4)), atol=1e-6)
    np.testing.assert_allclose(zoom_linear(arr[..., 0], (5, 4, 7)), _zoom_bruteforce(arr[..., 0], (5, 4, 7)), atol=1e-6)


def test_zoom_linear_constants_and_ramps():
    const = np.full((8, 8, 8, 3), 0.37, np.float32)
    np.testing.assert_allclose(zoom_linear(const, (16, 16, 16)), 0.37, rtol=1e-6)
    n, m = 8, 16
    centers_in = (np.arange(n) + 0.5) / n
    centers_out = (np.arange(m) + 0.5) / m
    for axis in range(3):
        shape = [1, 1, 1]
        shape[axis] = n
        ramp = np.broadcast_to((2.0 + 3.0 * centers_in).reshape(shape), (n, n, n)).astype(np.float32)
        up = zoom_linear(ramp, (m, m, m))
        exp = 2.0 + 3.0 * np.clip(centers_out, centers_in[0], centers_in[-1])  # clamped at the edge cells
        sl = [0, 0, 0]
        sl[axis] = slice(None)
        np.testing.assert_allclose(up[tuple(sl)], exp, atol=1e-5)


def test_upsample_dense_volume_gpu(device):
    n = 8
    c = (np.arange(n) + 0.5) / n
    sig = (0.2 + np.add.outer(np.add.outer(c, 2 * c), 0.5 * c))[..., None].astype(np.float32)
    alb = np.stack([np.broadcast_to(c[:, None, None], (n, n, n))] * 3, -1).astype(np.float32)
    vol = HeterogeneousVolume(sigma_t_grid=sig, albedo_grid=alb, scale=2.0, majorant_cell_factor=4)
    bundle = VolumeBundle(device=device, volumes=[vol])
    opt = GPUVolumeOptimizer(bundle, lr=0.01)
    bundle.zero_grad()
    opt.step()
    assert opt.t == 1
    rep = upsample_dense_volume(bundle, 0, 16, optimizer=opt)
    assert rep == {"old_dims": (8, 8, 8), "new_dims": (16, 16, 16)}
    assert bundle.read_params(0).shape == (16, 16, 16, 1)
    assert bundle.read_params(0, "albedo").shape == (16, 16, 16, 3)
    assert opt.t == 0 and not opt._is_stale()
    # Linear field: identical inside the region not affected by the edge clamp.
    pts = np.random.default_rng(0).uniform(-1 + 2.0 / n, 1 - 2.0 / n, (256, 3)).astype(np.float32)
    old = HeterogeneousVolume(sigma_t_grid=sig, albedo_grid=alb, scale=2.0)
    np.testing.assert_allclose(bundle.volumes[0].eval_reference(pts), old.eval_reference(pts), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bundle.volumes[0].eval_albedo_reference(pts), old.eval_albedo_reference(pts), atol=1e-5)
    np.testing.assert_allclose(bundle.read_majorant(0), float(sig.max()) * 2.0 * vol.majorant_scale, rtol=1e-3)
    # The majorant-cell factor survives the resize; the cell grid follows the new dims.
    assert bundle.volumes[0].majorant_cell_factor == 4 and bundle.volumes[0].majorant_cell_dims == (4, 4, 4)
    opt.step()  # usable after the rebind
    assert opt.t == 1
    np.testing.assert_array_equal(bundle.read_majorant_grid(0), dense_majorant_grid_reference(bundle.volumes[0]))


# ============================================================================ data-dependent


@needs_data
def test_converter_reproduces_asset():
    spec = importlib.util.spec_from_file_location("convert_mitsuba_scene", REPO / "tools" / "convert_mitsuba_scene.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.convert(data_root()) == json.loads(ASTRONAUT_ASSET.read_text())


@needs_data
def test_old_volume_axis_order():
    """The y extent of the old reconstruction ends at the astronaut's top (bbox max y = 1.80 in
    sensors.xml -> voxel (1.80 + 0.2) / 2.5 * 256 = 204.8), so axis 1 is y."""
    sig = read_vol(data_root() / OLD / "params" / "final-medium1_sigma_t.vol")[..., 0]
    assert sig.shape == (256, 256, 256)
    prof = sig.sum(axis=(0, 2))
    top = int(np.nonzero(prof > 0.01 * prof.max())[0].max())
    assert 200 <= top <= 210


@needs_data
def test_background_matches_references(device):
    asset = load_astronaut_asset()
    views, D, spp = [0, 9, 42], 8, 32
    integ = astronaut_integrator(device, asset)
    for extra, expect_match in ((0.0, True), (180.0, False)):
        a2 = dict(asset, envmap=dict(asset["envmap"], y_rotation_deg=asset["envmap"]["y_rotation_deg"] + extra))
        sc = make_astronaut_scene(device, views=views, downsample=D, medium="empty", asset=a2)
        for k, v in enumerate(views):
            img = integ.render(sc.scene, sc.cameras[k], sc.volumes, spp=spp, seed=11 + k)
            ref = load_reference(v, D)
            bg = ~medium_footprint(asset, v, sc.width, sc.height, dilate=2)
            p = _psnr(img, ref, bg)
            ratio = ref[bg].mean(0) / img[bg].mean(0)
            if expect_match:
                assert p > 45.0, (v, p)
                np.testing.assert_allclose(ratio, 1.0, atol=0.01)
            else:
                assert p < 35.0, (v, p)


@needs_data
def test_forward_match_old_volumes(device):
    root = data_root()
    sig = read_vol(root / OLD / "params" / "final-medium1_sigma_t.vol")
    alb = read_vol(root / OLD / "params" / "final-medium1_albedo.vol")
    asset = load_astronaut_asset()
    asset = dict(asset, envmap=dict(asset["envmap"], path="scenes/common/textures/skylit_garage_4k.exr", scale=1.0))
    D = 12
    sc = make_astronaut_scene(device, views=[0], downsample=D, medium="dense", sigma_t_grid=sig, albedo_grid=alb, asset=asset)
    img = astronaut_integrator(device, asset).render(sc.scene, sc.cameras[0], sc.volumes, spp=64, seed=3)
    old = box_downsample(load_exr(root / OLD / "opt_final_0000.exr"), D)
    p = _psnr(img, old)
    ratio = float(old.mean() / img.mean())
    assert p > 21.0, p
    assert 1.0 <= ratio <= 1.25, ratio
