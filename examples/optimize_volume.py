# SPDX-License-Identifier: Apache-2.0
"""Multi-view inverse volume rendering comparison: prbvolpath vs prbvolpath_sm_linear vs prbvolpath_sm_quad."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import falcor2 as f2
import numpy as np
import slangpy as spy

from falcor2_volpath_sm import (
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    VolumeAdamOptimizer,
    create_device,
    make_multiview_scene,
    make_procedural_cloud_grid,
)


def compute_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 1e-12:
        return 100.0
    peak = max(float(np.max(target)), 1.0)
    return float(10.0 * np.log10((peak * peak) / mse))


def save_rgb_png(device: spy.Device, rgb: np.ndarray, path: Path) -> None:
    h, w, _ = rgb.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1e4)
    tensor = spy.Tensor.from_numpy(device, rgba)
    f2.save_image(tensor, path)


def run_optimization(
    device: spy.Device,
    name: str,
    integrator: PRBVolpathSMIntegrator,
    scene: f2.Scene,
    train_cameras: list[f2.Camera],
    heldout_camera: f2.Camera,
    train_targets: list[np.ndarray],
    heldout_target: np.ndarray,
    init_grid: np.ndarray,
    iters: int,
    spp: int,
    lr: float,
    out_dir: Path,
) -> tuple[float, float]:
    _, _, opt_vols = make_multiview_scene(device, init_grid, num_views=1)
    params = init_grid.copy()
    opt = VolumeAdamOptimizer(params.shape, lr=lr, min_value=0.0, max_value=5.0)

    t0 = time.perf_counter()
    for it in range(iters):
        opt_vols.update_grid(0, params)
        grad_accum = np.zeros_like(params)
        for v_idx, (cam, tgt) in enumerate(zip(train_cameras, train_targets)):
            pred = integrator.render(scene, cam, opt_vols, spp=spp, seed=it * 100 + v_idx)
            dL = (2.0 / pred.size) * (pred - tgt) / len(train_cameras)
            integrator.render_backward(
                scene,
                cam,
                opt_vols,
                dL,
                spp=spp,
                seed=100_000 + it * 100 + v_idx,
                alt_seed=500_000 + it * 100 + v_idx,
            )
            grad_accum += opt_vols.read_grad(0)
        params = opt.step(params, grad_accum)

    elapsed = time.perf_counter() - t0
    opt_vols.update_grid(0, params)
    heldout_pred = integrator.render(scene, heldout_camera, opt_vols, spp=128, seed=777)
    psnr = compute_psnr(heldout_pred, heldout_target)
    save_rgb_png(device, heldout_pred, out_dir / f"recon_{name}.png")
    return psnr, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-view inverse cloud reconstruction benchmark.")
    parser.add_argument("--resolution", type=int, default=16)
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--spp", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--out-dir", type=Path, default=Path("output/optimize"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = create_device()

    target_grid = make_procedural_cloud_grid(resolution=args.resolution, channels=1)
    init_grid = np.full_like(target_grid, 0.3)

    scene, cameras, target_vols = make_multiview_scene(
        device, target_grid, num_views=7, width=args.size, height=args.size
    )
    train_cams = cameras[:6]
    heldout_cam = cameras[6]

    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=6)
    train_targets = [ref_integ.render(scene, c, target_vols, spp=128, seed=i) for i, c in enumerate(train_cams)]
    heldout_target = ref_integ.render(scene, heldout_cam, target_vols, spp=256, seed=99)
    save_rgb_png(device, heldout_target, args.out_dir / "target_heldout.png")

    print(f"{'Integrator':<24} {'Held-out PSNR':>15} {'Time (s)':>12}")
    print("-" * 54)
    for name, integ in [
        ("prbvolpath", PRBVolpathIntegrator(device, max_depth=6)),
        ("prbvolpath_sm_linear", PRBVolpathSMIntegrator.linear(device, max_depth=6)),
        ("prbvolpath_sm_quad", PRBVolpathSMIntegrator.quad(device, max_depth=6)),
    ]:
        psnr, elapsed = run_optimization(
            device=device,
            name=name,
            integrator=integ,
            scene=scene,
            train_cameras=train_cams,
            heldout_camera=heldout_cam,
            train_targets=train_targets,
            heldout_target=heldout_target,
            init_grid=init_grid,
            iters=args.iters,
            spp=args.spp,
            lr=args.lr,
            out_dir=args.out_dir,
        )
        print(f"{name:<24} {psnr:>12.2f} dB {elapsed:>11.2f}s")


if __name__ == "__main__":
    main()
