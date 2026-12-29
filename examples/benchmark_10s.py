# SPDX-License-Identifier: Apache-2.0
"""10-second inverse volumetric reconstruction benchmark & ablation harness.

Benchmarks reconstruction quality (held-out PSNR, train PSNR, and GT voxel RMSE
where available) strictly against wall-clock time (default budget: 10.0 s) across:
  - `cloud64`:    64^3 colored cloud (sigma + RGB albedo), 16 train / 2 held-out @ 128x128
  - `cloud128`:   128^3 colored cloud (sigma + RGB albedo), 24 train / 2 held-out @ 128x128
  - `dust_devil`: Real SIGGRAPH 2026 dust-devil (256^3 GT volume, scale=100, HDR envmap),
                  54 train / 8 held-out @ 155x180
  - `jellyfish`:  Real SIGGRAPH 2026 jellyfish (HDR envmap, multi-view mesh refs),
                  56 train / 8 held-out @ 180x180
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
from typing import Any

import falcor2 as f2
import numpy as np

from falcor2_volpath_sm import (
    GPUVolumeOptimizer,
    HeterogeneousVolume,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    add_look_at_camera,
    create_device,
    make_multiview_scene,
    make_procedural_cloud_albedo,
    make_procedural_cloud_grid,
    mitsuba_io as mio,
)
from falcor2_volpath_sm.fast10s_engine import Fast10sConfig, FastVolpath10s
from falcor2_volpath_sm.profiler import GPUProfiler
from falcor2_volpath_sm.scenes import add_mitsuba_envmap, mitsuba_fov_y

SAMPLE_MATCHING_ROOT = Path("/workspace/INGP-RFL-DRT/data/sample_matching")
OUT_DIR = Path("output/benchmark_10s")
CACHE_DIR = OUT_DIR / "cache"


@dataclass
class BenchmarkScene:
    name: str
    scene: f2.Scene
    train_cams: list[f2.Camera]
    train_targets: list[np.ndarray]
    held_cams: list[f2.Camera]
    held_targets: list[np.ndarray]
    width: int
    height: int
    aabb_min: tuple[float, float, float]
    aabb_max: tuple[float, float, float]
    scale: float
    anisotropy: float
    target_res: int
    init_sigma: float
    init_albedo: float
    max_sigma: float
    max_depth: int
    rr_depth: int
    clamp_loss: float
    has_albedo_grid: bool = True
    gt_sigma: np.ndarray | None = None
    gt_albedo: np.ndarray | None = None
    target_psnr_10s: float = 30.0


def compute_psnr(pred: np.ndarray, target: np.ndarray, clamp: float = 0.0) -> float:
    if clamp > 0.0:
        a = np.clip(pred, 0.0, clamp)
        b = np.clip(target, 0.0, clamp)
        peak = 1.0
    else:
        a, b = pred, target
        peak = max(float(np.max(target)), 1.0)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((peak * peak) / mse))


def eval_heldout(integ: PRBVolpathSMIntegrator, bs: BenchmarkScene, vols: VolumeBundle, spp: int = 32) -> float:
    psnrs = []
    for i, (cam, tgt) in enumerate(zip(bs.held_cams, bs.held_targets)):
        img = integ.render(bs.scene, cam, vols, spp=spp, seed=7000 + i, width=bs.width, height=bs.height)
        psnrs.append(compute_psnr(img, tgt, clamp=bs.clamp_loss))
    return float(np.mean(psnrs))


def _parse_sensors_xml(xml_path: Path) -> list[dict[str, Any]]:
    root = ET.parse(xml_path).getroot()
    cams = []
    for s in root.findall("sensor"):
        la = s.find(".//lookat")
        if la is None:
            continue
        def _vec(k: str) -> list[float]:
            return [float(x) for x in la.attrib[k].split(",")]
        cams.append(dict(origin=_vec("origin"), target=_vec("target"), up=_vec("up")))
    return cams


def _load_or_cache_refs(scene_key: str, ref_dir: Path, indices: list[int], downsample: int) -> list[np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{scene_key}_d{downsample}.npz"
    if cache_file.is_file():
        with np.load(cache_file) as data:
            if all(f"v{i}" in data for i in indices):
                return [data[f"v{i}"].astype(np.float32) for i in indices]
    out: dict[str, np.ndarray] = {}
    imgs: list[np.ndarray] = []
    for i in indices:
        p = ref_dir / f"ref_{i:06d}.exr"
        img = mio.load_exr(p)
        if downsample > 1:
            img = mio.box_downsample(img, downsample)
        img = np.ascontiguousarray(img, dtype=np.float32)
        out[f"v{i}"] = img
        imgs.append(img)
    np.savez(cache_file, **out)
    return imgs


def load_benchmark_scene(device, name: str) -> BenchmarkScene:
    if name in ("cloud64", "cloud128"):
        res = 64 if name == "cloud64" else 128
        n_train = 16 if name == "cloud64" else 24
        n_held = 2
        w, h = 128, 128
        gt_sig = make_procedural_cloud_grid(resolution=res, channels=1)
        gt_alb = make_procedural_cloud_albedo(resolution=res)
        sc, cams, target_vols = make_multiview_scene(
            device, gt_sig, num_views=n_train + n_held, width=w, height=h, albedo_grid=gt_alb
        )
        ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=6, rr_depth=5)
        train_cams, held_cams = cams[:n_train], cams[n_train:]
        train_tgts = [ref_integ.render(sc, c, target_vols, spp=128, seed=10 + i) for i, c in enumerate(train_cams)]
        held_tgts = [ref_integ.render(sc, c, target_vols, spp=256, seed=900 + i) for i, c in enumerate(held_cams)]
        return BenchmarkScene(
            name=name,
            scene=sc,
            train_cams=train_cams,
            train_targets=train_tgts,
            held_cams=held_cams,
            held_targets=held_tgts,
            width=w,
            height=h,
            aabb_min=(-1.0, -1.0, -1.0),
            aabb_max=(1.0, 1.0, 1.0),
            scale=2.0,
            anisotropy=0.2,
            target_res=res,
            init_sigma=0.3,
            init_albedo=0.5,
            max_sigma=5.0,
            max_depth=6,
            rr_depth=5,
            clamp_loss=0.0,
            has_albedo_grid=True,
            gt_sigma=gt_sig,
            gt_albedo=gt_alb,
            target_psnr_10s=42.5 if name == "cloud64" else 42.0,
        )

    if name == "dust_devil":
        ref_dir = SAMPLE_MATCHING_ROOT / "mi_ref" / "dust-devil"
        scene_dir = SAMPLE_MATCHING_ROOT / "scenes" / "dust-devil"
        all_cams_meta = _parse_sensors_xml(scene_dir / "sensors.xml")
        valid_ids = [i for i in range(len(all_cams_meta)) if (ref_dir / f"ref_{i:06d}.exr").is_file()]
        held_ids = valid_ids[::8][:8]
        held_set = set(held_ids)
        train_ids = [i for i in valid_ids if i not in held_set]
        d = 4
        W, H = 620, 720
        w, h = W // d, H // d
        fov_y = mitsuba_fov_y(45.0, W, H)

        sc = f2.Scene.create(device)
        add_mitsuba_envmap(
            sc,
            SAMPLE_MATCHING_ROOT / "scenes/common/textures/kloofendal_38d_partly_cloudy_4k.exr",
            scale=1.0,
            y_rotation_deg=0.0,
        )
        all_cams = {}
        for i in valid_ids:
            c = all_cams_meta[i]
            all_cams[i] = add_look_at_camera(sc, c["origin"], c["target"], c["up"], fov_y=fov_y, width=w, height=h)
        sc.update()

        all_refs = _load_or_cache_refs("dust_devil", ref_dir, valid_ids, d)
        ref_map = dict(zip(valid_ids, all_refs))
        gt_sig = mio.read_vol(scene_dir / "volumes/embergen_dust_devil_tornado_a_50-256-256-256.vol")
        return BenchmarkScene(
            name=name,
            scene=sc,
            train_cams=[all_cams[i] for i in train_ids],
            train_targets=[ref_map[i] for i in train_ids],
            held_cams=[all_cams[i] for i in held_ids],
            held_targets=[ref_map[i] for i in held_ids],
            width=w,
            height=h,
            aabb_min=(0.0, -0.5, 0.0),
            aabb_max=(1.0, 1.5, 1.0),
            scale=100.0,
            anisotropy=0.0,
            target_res=128,
            init_sigma=0.02,
            init_albedo=0.75,
            max_sigma=1.5,
            max_depth=64,  # Aligned 1:1 with Mitsuba 3 dust-devil/common.xml & mi_ref GT
            rr_depth=64,
            clamp_loss=2.0,
            has_albedo_grid=True,
            gt_sigma=gt_sig,
            gt_albedo=None,
            target_psnr_10s=33.0,
        )

    if name == "jellyfish":
        ref_dir = SAMPLE_MATCHING_ROOT / "mi_ref" / "jellyfish"
        scene_dir = SAMPLE_MATCHING_ROOT / "scenes" / "jellyfish"
        all_cams_meta = _parse_sensors_xml(scene_dir / "sensors.xml")
        valid_ids = [i for i in range(len(all_cams_meta)) if (ref_dir / f"ref_{i:06d}.exr").is_file()]
        held_ids = valid_ids[::8][:8]
        held_set = set(held_ids)
        train_ids = [i for i in valid_ids if i not in held_set]
        d = 4
        W, H = 720, 720
        w, h = W // d, H // d
        fov_y = mitsuba_fov_y(30.0, W, H)

        sc = f2.Scene.create(device)
        add_mitsuba_envmap(sc, scene_dir / "hdr.exr", scale=1.5, y_rotation_deg=0.0)
        all_cams = {}
        for i in valid_ids:
            c = all_cams_meta[i]
            all_cams[i] = add_look_at_camera(sc, c["origin"], c["target"], c["up"], fov_y=fov_y, width=w, height=h)
        sc.update()

        all_refs = _load_or_cache_refs("jellyfish", ref_dir, valid_ids, d)
        ref_map = dict(zip(valid_ids, all_refs))
        return BenchmarkScene(
            name=name,
            scene=sc,
            train_cams=[all_cams[i] for i in train_ids],
            train_targets=[ref_map[i] for i in train_ids],
            held_cams=[all_cams[i] for i in held_ids],
            held_targets=[ref_map[i] for i in held_ids],
            width=w,
            height=h,
            aabb_min=(-1.0, -1.0, -1.0),
            aabb_max=(1.0, 1.0, 1.0),
            scale=20.0,
            anisotropy=0.0,
            target_res=128,
            init_sigma=0.05,
            init_albedo=0.6,
            max_sigma=10.0,
            max_depth=8,   # Aligned 1:1 with Mitsuba 3 jellyfish/common.xml & mi_ref GT
            rr_depth=64,
            clamp_loss=2.0,
            has_albedo_grid=True,
            gt_sigma=None,
            gt_albedo=None,
            target_psnr_10s=26.0,
        )

    raise ValueError(f"Unknown scene: {name}")


def run_baseline(device, bs: BenchmarkScene, budget_s: float) -> dict[str, Any]:
    res = bs.target_res
    sig0 = np.full((res, res, res, 1), bs.init_sigma, dtype=np.float32)
    alb0 = np.full((res, res, res, 3), bs.init_albedo, dtype=np.float32) if bs.has_albedo_grid else None
    vol = HeterogeneousVolume(
        sigma_t_grid=sig0,
        aabb_min=bs.aabb_min,
        aabb_max=bs.aabb_max,
        albedo=(bs.init_albedo,) * 3,
        albedo_grid=alb0,
        scale=bs.scale,
        anisotropy=bs.anisotropy,
        majorant_cell_factor=8,
    )
    vols = VolumeBundle(device, [vol])
    if bs.max_depth >= 32:
        integ = PRBVolpathSMIntegrator.linear(device, max_depth=bs.max_depth, rr_depth=bs.rr_depth, gradient_samples_per_segment=4)
    else:
        integ = PRBVolpathSMIntegrator.quad(device, max_depth=bs.max_depth, rr_depth=bs.rr_depth, gradient_samples_per_segment=4)
    lr = 0.08 if bs.scale <= 5.0 else 0.02
    opt = GPUVolumeOptimizer(vols, lr=lr, min_value=0.0, max_value=bs.max_sigma, albedo_lr=0.02)

    views_per_iter = min(4, len(bs.train_cams))
    spp = 8
    rng = np.random.default_rng(42)

    # Warm-up (excluded from optimization budget, compiles Slang kernels once)
    vols.zero_grad()
    p0 = integ.render(bs.scene, bs.train_cams[0], vols, spp=spp, seed=0, width=bs.width, height=bs.height)
    dL0 = np.zeros_like(p0)
    integ.render_backward(bs.scene, bs.train_cams[0], vols, dL0, spp=spp, seed=1, alt_seed=2, zero_grad=False)
    opt.step()
    device.wait()
    # Re-reset params after warmup
    vols.set_params(0, sig0)
    if alb0 is not None:
        vols.set_params(0, alb0, field="albedo")
    opt.reset_state()

    checkpoints = [t for t in (1.0, 2.0, 3.0, 5.0, 8.0, budget_s) if t <= budget_s + 1e-6]
    next_cp = 0
    trace: list[dict[str, Any]] = []
    elapsed = 0.0
    it = 0
    psnr0 = eval_heldout(integ, bs, vols, spp=24)
    trace.append(dict(t=0.0, it=0, held_psnr=round(psnr0, 3)))

    while elapsed < budget_s:
        t0 = time.perf_counter()
        vols.zero_grad()
        v_ids = rng.choice(len(bs.train_cams), size=views_per_iter, replace=False)
        for v in v_ids:
            cam, tgt = bs.train_cams[v], bs.train_targets[v]
            pred = integ.render(bs.scene, cam, vols, spp=spp, seed=it * 100 + int(v), width=bs.width, height=bs.height)
            if bs.clamp_loss > 0.0:
                c_pred = np.clip(pred, 0.0, bs.clamp_loss)
                c_tgt = np.clip(tgt, 0.0, bs.clamp_loss)
                mask = (pred > 0.0) & (pred < bs.clamp_loss)
                dL = np.where(mask, (c_pred - c_tgt) / (pred.size * views_per_iter), 0.0).astype(np.float32)
            else:
                dL = ((2.0 / pred.size) * (pred - tgt) / views_per_iter).astype(np.float32)
            integ.render_backward(
                bs.scene, cam, vols, dL, spp=spp,
                seed=100_000 + it * 100 + int(v), alt_seed=500_000 + it * 100 + int(v), zero_grad=False,
            )
        opt.step()
        device.wait()
        elapsed += time.perf_counter() - t0
        it += 1

        while next_cp < len(checkpoints) and elapsed >= checkpoints[next_cp]:
            cp_t = checkpoints[next_cp]
            psnr = eval_heldout(integ, bs, vols, spp=24)
            trace.append(dict(t=round(elapsed, 3), target_t=cp_t, it=it, held_psnr=round(psnr, 3)))
            next_cp += 1

    final_spp = 128 if bs.name in ('cloud64', 'cloud128') else 64
    final_psnr = eval_heldout(integ, bs, vols, spp=final_spp)
    ms_per_iter = (elapsed / max(it, 1)) * 1e3
    return dict(
        mode="baseline",
        scene=bs.name,
        budget_s=budget_s,
        elapsed_s=round(elapsed, 3),
        iters=it,
        ms_per_iter=round(ms_per_iter, 3),
        final_held_psnr=round(final_psnr, 3),
        trace=trace,
    )



def make_fast10s_config(bs: BenchmarkScene, budget_s: float, variant: str = "fast10s_full") -> Fast10sConfig:
    is_env_scene = bs.name in ("dust_devil", "jellyfish")
    loss_type = "clamped_half_l2" if bs.clamp_loss > 0.0 else "l2"
    if bs.scale >= 50.0:
        vox_lr, tbl_lr, mlp_lr, alb_lr, vox_eps = 0.015, 0.025, 0.008, 0.025, 5e-4
        pipe_eps = 2e-5
    elif bs.scale >= 10.0:
        vox_lr, tbl_lr, mlp_lr, alb_lr, vox_eps = 0.030, 0.030, 0.009, 0.030, 5e-4
        pipe_eps = 1e-5
    else:
        vox_lr, tbl_lr, mlp_lr, alb_lr, vox_eps = 0.070, 0.030, 0.010, 0.030, 5e-5
        pipe_eps = 1e-6

    common = dict(
        budget_s=budget_s,
        target_res=bs.target_res,
        coarse_res=min(64, bs.target_res),
        batch_pixels=8192 if bs.target_res <= 64 else 12288,
        spp_half=2,
        chunk_steps=10,
        max_depth=bs.max_depth,
        rr_depth=bs.rr_depth,
        gradient_samples_per_segment=4,
        segment_slots=1,
        quad_probes=1,
        loss_type=loss_type,
        loss_clamp=bs.clamp_loss,
        init_sigma=bs.init_sigma,
        init_albedo=bs.init_albedo,
        max_sigma=bs.max_sigma,
        scale=bs.scale,
        anisotropy=bs.anisotropy,
        has_albedo_grid=bs.has_albedo_grid,
        table_size=16384 if bs.target_res <= 64 else 65536,
        table_lr=tbl_lr,
        mlp_lr=mlp_lr,
        voxel_lr=vox_lr,
        albedo_lr=alb_lr,
        voxel_eps=vox_eps,
        polish_lr_factor=0.12 if is_env_scene else 0.30,
    )
    if variant == "fast_pipe":
        c = dict(common)
        c["voxel_eps"] = pipe_eps
        return Fast10sConfig(
            **c,
            use_permuto_mlp=False,
            use_progressive_quant=False,
            use_quant_grads=False,
            use_diffvar=False,
            use_restir=False,
            use_mcmc=False,
            grad_domain_weight=0.0,
            laplace_alpha=0.10,
        )
    if variant == "fast_permuto":
        return Fast10sConfig(
            **common,
            use_permuto_mlp=True,
            permuto_fraction=0.75,
            coarse_fraction=0.40,
            use_progressive_quant=False,
            use_quant_grads=False,
            use_diffvar=False,
            use_restir=False,
            use_mcmc=False,
            grad_domain_weight=0.0,
            laplace_alpha=0.15,
        )
    if variant == "fast10s_full":
        return Fast10sConfig(
            **common,
            use_permuto_mlp=True,
            permuto_fraction=0.90,
            coarse_fraction=0.18,
            use_progressive_quant=True,
            use_quant_grads=True,
            use_diffvar=True,
            lambda_var=0.015 if not is_env_scene else 0.001,
            use_restir=is_env_scene,
            restir_candidates=2,
            restir_use_cache=True,
            use_mcmc=True,
            mcmc_floor=0.003 if is_env_scene else 0.01,
            grad_domain_weight=0.025,
            laplace_alpha=0.10,
        )
    if variant == "fast10s_sm_quad":
        c = dict(common)
        c["segment_slots"] = bs.max_depth + 1
        return Fast10sConfig(
            **c,
            estimator="sm",
            max_compact_records_factor=16,
            use_permuto_mlp=True,
            permuto_fraction=0.90,
            coarse_fraction=0.18,
            use_progressive_quant=True,
            use_quant_grads=True,
            use_diffvar=False,
            lambda_var=0.0,
            use_restir=False,
            use_mcmc=True,
            mcmc_floor=0.003 if is_env_scene else 0.01,
            grad_domain_weight=0.025,
            laplace_alpha=0.10,
        )
    if variant == "fast10s_drt":
        c = dict(common)
        c["segment_slots"] = 1
        c["gradient_samples_per_segment"] = 1
        return Fast10sConfig(
            **c,
            estimator="drt",
            max_compact_records_factor=16,
            use_permuto_mlp=True,
            permuto_fraction=0.90,
            coarse_fraction=0.18,
            use_progressive_quant=True,
            use_quant_grads=True,
            use_diffvar=False,
            lambda_var=0.0,
            use_restir=False,
            use_mcmc=True,
            mcmc_floor=0.003 if is_env_scene else 0.01,
            grad_domain_weight=0.025,
            laplace_alpha=0.10,
        )
    raise ValueError(variant)


def run_fast_variant(device, bs: BenchmarkScene, budget_s: float, variant: str) -> dict[str, Any]:
    eval_integ = PRBVolpathSMIntegrator.linear(device, max_depth=bs.max_depth, rr_depth=bs.rr_depth)
    cfg = make_fast10s_config(bs, budget_s, variant)
    engine = FastVolpath10s(
        device, bs.scene, bs.train_cams, bs.train_targets,
        bs.aabb_min, bs.aabb_max, cfg,
    )
    vols, report = engine.run(
        eval_callback=lambda v: eval_heldout(eval_integ, bs, v, spp=24),
        checkpoints_s=(1.0, 2.0, 3.0, 5.0, 8.0, budget_s),
    )
    final_spp = 128 if bs.name in ("cloud64", "cloud128") else 64
    final_psnr = eval_heldout(eval_integ, bs, vols, spp=final_spp)
    report["mode"] = variant
    report["scene"] = bs.name
    report["final_held_psnr"] = round(final_psnr, 3)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="10-second inverse volume rendering benchmark.")
    p.add_argument("--mode", default="baseline", choices=["baseline", "ablation", "fast10s", "estimator"])
    p.add_argument("--scenes", nargs="+", default=["cloud64", "dust_devil"], choices=["cloud64", "cloud128", "dust_devil", "jellyfish"])
    p.add_argument("--budget", type=float, default=10.0)
    p.add_argument("--assert-target", action="store_true")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = create_device()
    print(f"Device: {device.info.adapter_name} | mode={args.mode} | budget={args.budget:.1f}s")

    results = []
    for sname in args.scenes:
        bs = load_benchmark_scene(device, sname)
        if args.mode == "baseline":
            variants = ["baseline"]
        elif args.mode == "ablation":
            variants = ["baseline", "fast_pipe", "fast_permuto", "fast10s_full"]
        elif args.mode == "estimator":
            variants = ["baseline", "fast10s_drt", "fast10s_full", "fast10s_sm_quad"]
        else:
            variants = ["fast10s_sm_quad"]

        for var in variants:
            res = run_baseline(device, bs, args.budget) if var == "baseline" else run_fast_variant(device, bs, args.budget, var)
            results.append(res)
            (OUT_DIR / f"{var}_{sname}.json").write_text(json.dumps(res, indent=2))
            curve = "  ".join(f"{x['t']:.1f}s:{x['held_psnr']:.2f}dB" for x in res["trace"])
            print(
                f"[{res['mode']:<12s} | {sname:<10s}] iters={res['iters']:4d} ({res['ms_per_iter']:6.2f} ms/it) "
                f"final={res['final_held_psnr']:5.2f} dB | {curve}",
                flush=True,
            )
            if args.assert_target and var in ("fast10s_full", "fast10s_sm_quad"):
                assert res["final_held_psnr"] >= bs.target_psnr_10s, (
                    f"{sname} missed <=10s PSNR target: got {res['final_held_psnr']:.2f} dB < {bs.target_psnr_10s:.2f} dB"
                )


if __name__ == "__main__":
    main()
