# SPDX-License-Identifier: Apache-2.0
"""Phase 3c follow-up: dust-devil scene (docs/adaptive_grid.md, "Phase 3c follow-up").

Data-independent: asset sanity, builder smoke test (dense and adaptive, tiny render without the env
map), voxel-space metrics of examples/astronaut.py on a synthetic grid.

Data-dependent (skipped without the old project):

- converter reproduces assets/scenes/dust_devil.json (and astronaut's stays identical);
- background: empty medium vs references outside the medium footprint. Measured (1/4 res, 32 spp,
  views 0 / 9 / 21 / 33 / 42): 47-55 dB, ratio ref / ours 0.999-1.0004 (view 60 sees the sun: 28.5 dB,
  ratio 1.001);
- forward match: the 256^3 ground truth (sigma data 0..1, scale 100; constant albedo
  (0.89, 0.847, 0.651)) rendered by us vs the references. Measured (1/4 res, 128 spp, 6 views): full
  image 33.6-44.0 dB, footprint 35.2-39.9 dB, mean ratio ref / ours inside the medium 0.997-1.003. So
  the references do not contain the emission the XML binds (it would brighten the medium), and our
  renderer reproduces them. This test (1/10 res, 64 spp, 2 views): thresholds full image > 32 dB and
  footprint ratio within 2 %.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from falcor2_volpath_sm import HeterogeneousVolume
from falcor2_volpath_sm.mitsuba_io import data_root, has_data, load_reference
from falcor2_volpath_sm.scenes import (
    ASTRONAUT_ASSET,
    DUST_DEVIL_ASSET,
    astronaut_integrator,
    load_dust_devil_asset,
    load_ground_truth,
    make_dust_devil_scene,
    medium_footprint,
    scene_views,
)

REPO = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(
    not (has_data() and (data_root() / "outputs" / "references" / "dust-devil").is_dir()),
    reason="old PostTracking data not available",
)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _psnr(a, b, mask=None):
    d = (a - b) if mask is None else (a - b)[mask]
    return float(10 * np.log10(1.0 / np.mean(d * d)))


def test_asset_sanity():
    a = load_dust_devil_asset()
    assert a["name"] == "dust-devil" and (a["width"], a["height"]) == (620, 720)
    assert len(a["cameras"]) == 64 and a["fov_x_deg"] == 45.0
    assert scene_views(a) == [i for i in range(64) if i != 53]
    np.testing.assert_allclose(a["medium"]["aabb_min"], [0, -0.5, 0])
    np.testing.assert_allclose(a["medium"]["aabb_max"], [1, 1.5, 1])
    assert a["medium"]["scale"] == 100.0 and a["envmap"]["scale"] == 1.0 and a["envmap"]["y_rotation_deg"] == 0.0
    assert a["integrator"] == {"max_depth": 64, "rr_depth": 64, "hide_emitters": False}
    assert a["ground_truth"]["sigma_t"].endswith("embergen_dust_devil_tornado_a_50-256-256-256.vol")
    assert a["ground_truth"]["albedo"].endswith("albedo-constant-sand-256-256-256.vol")


@pytest.mark.parametrize("medium", ["dense", "adaptive"])
def test_builder_smoke(device, medium):
    sc = make_dust_devil_scene(device, views=[0, 54], downsample=20, medium=medium, envmap=False)
    assert (sc.width, sc.height) == (31, 36) and sc.camera_indices == [0, 54]
    vol = sc.volumes.volumes[0]
    if medium == "dense":
        assert vol.majorant_cell_factor == 8 and vol.dims == (64, 64, 64)
    else:
        assert vol.root_dims == (4, 4, 4) and vol.max_depth == 3 and vol.num_bricks == 512
    img = astronaut_integrator(device, sc.asset).render(sc.scene, sc.camera(54), sc.volumes, spp=1, seed=0)
    assert img.shape == (36, 31, 3) and np.isfinite(img).all()


def test_voxel_metrics_synthetic():
    mod = _load(REPO / "examples" / "astronaut.py", "astronaut_example")
    asset = {"medium": {"scale": 10.0, "aabb_min": [0, -1, 0], "aabb_max": [1, 1, 2]}}
    rng = np.random.default_rng(0)
    sig = rng.random((8, 6, 4, 1)).astype(np.float32)
    sig[:2] = 0.0
    alb = rng.random((8, 6, 4, 3)).astype(np.float32)
    vm = mod.VoxelMetrics(asset, sig, alb, n_sub=50)
    same = HeterogeneousVolume(sigma_t_grid=sig, albedo_grid=alb, aabb_min=(0, -1, 0), aabb_max=(1, 1, 2), scale=10.0)
    m = vm.compute(same, full=True)
    assert m["sigma_rmse"] < 1e-5 and m["albedo_rmse"] < 1e-6 and m["n_voxels"] == 8 * 6 * 4
    assert m["n_occupied"] == int((sig > 0).sum())
    shifted = HeterogeneousVolume(sigma_t_grid=sig + 0.1, albedo_grid=alb, aabb_min=(0, -1, 0), aabb_max=(1, 1, 2), scale=10.0)
    m2 = vm.compute(shifted, full=True)
    assert m2["sigma_rmse"] == pytest.approx(1.0, rel=1e-5)
    assert m2["sigma_rel_l2_occ"] == pytest.approx(1.0 / np.sqrt(np.mean((10 * sig[sig > 0]) ** 2)), rel=1e-4)
    assert vm.compute(same)["n_voxels"] == 50


@needs_data
def test_converter_reproduces_assets():
    mod = _load(REPO / "tools" / "convert_mitsuba_scene.py", "convert_mitsuba_scene")
    assert mod.convert(data_root(), "dust-devil") == json.loads(DUST_DEVIL_ASSET.read_text())
    assert mod.dumps(mod.convert(data_root())) == ASTRONAUT_ASSET.read_text()


@needs_data
def test_background_matches_references(device):
    asset = load_dust_devil_asset()
    views, D = [0, 9, 42], 10
    sc = make_dust_devil_scene(device, views=views, downsample=D, medium="empty")
    integ = astronaut_integrator(device, asset)
    for k, v in enumerate(views):
        img = integ.render(sc.scene, sc.cameras[k], sc.volumes, spp=32, seed=3 + k)
        ref = load_reference(v, D, asset["references"])
        bg = ~medium_footprint(asset, v, sc.width, sc.height, dilate=2)
        assert _psnr(img, ref, bg) > 40.0, v
        np.testing.assert_allclose(ref[bg].mean(0) / img[bg].mean(0), 1.0, atol=0.01)


@needs_data
def test_forward_match_ground_truth(device):
    asset = load_dust_devil_asset()
    sig, alb = load_ground_truth(asset)
    views, D = [0, 21], 10
    sc = make_dust_devil_scene(device, views=views, downsample=D, medium="dense", sigma_t_grid=sig, albedo_grid=alb)
    integ = astronaut_integrator(device, asset)
    for k, v in enumerate(views):
        img = integ.render(sc.scene, sc.cameras[k], sc.volumes, spp=64, seed=11 + k)
        ref = load_reference(v, D, asset["references"])
        fp = medium_footprint(asset, v, sc.width, sc.height, dilate=2)
        assert _psnr(img, ref) > 32.0, v
        np.testing.assert_allclose(ref[fp].mean(0) / img[fp].mean(0), 1.0, atol=0.02)
