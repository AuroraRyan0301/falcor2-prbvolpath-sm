# SPDX-License-Identifier: Apache-2.0
"""Multi-view inverse volume rendering on the GPU: prbvolpath vs prbvolpath_sm_linear vs prbvolpath_sm_quad.

Parameters, gradients and Adam state stay on the GPU (`GPUVolumeOptimizer`). The optimized
medium is one of:

- `dense`:   a dense grid at the target resolution,
- `uniform`: a full adaptive tree (root dims R, every root refined to `--depth`),
- `oracle`:  the topology of `AdaptiveVolume.from_dense(target, tol, empty_eps)`; only the
  oracle leaves are optimized (empty nodes stay at sigma = 0).

All media start from the constant `--init` (over the leaves for the trees).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import falcor2 as f2
import numpy as np
import slangpy as spy

from falcor2_volpath_sm import (
    GPUVolumeOptimizer,
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    VolumeBundle,
    create_device,
    make_multiview_scene,
    make_procedural_cloud_grid,
)
from falcor2_volpath_sm.adaptive import AdaptiveVolume

INTEGRATORS = {
    "prbvolpath": lambda dev: PRBVolpathIntegrator(dev, max_depth=6),
    "prbvolpath_sm_linear": lambda dev: PRBVolpathSMIntegrator.linear(dev, max_depth=6),
    "prbvolpath_sm_quad": lambda dev: PRBVolpathSMIntegrator.quad(dev, max_depth=6),
}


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


def make_opt_volumes(device: spy.Device, args: argparse.Namespace, target_grid: np.ndarray) -> VolumeBundle:
    """Initial optimization medium for `args.medium` (see the module docstring)."""
    root = (args.root_dims,) * 3
    if args.medium == "dense":
        init = np.full_like(target_grid, args.init)
        return make_multiview_scene(device, init, num_views=1)[2]
    if args.medium == "uniform":
        res = args.root_dims * 8 * (1 << args.depth)
        init = np.full((res, res, res, target_grid.shape[-1]), args.init, dtype=np.float32)
        # Negative tol / empty_eps force a full tree down to args.depth.
        adaptive = dict(root_dims=root, max_depth=args.depth, tol=-1.0, empty_eps=-1.0)
        return make_multiview_scene(device, init, num_views=1, adaptive=adaptive)[2]
    if args.medium == "oracle":
        adaptive = dict(root_dims=root, max_depth=args.depth, tol=args.tol, empty_eps=args.empty_eps)
        vols = make_multiview_scene(device, target_grid, num_views=1, adaptive=adaptive)[2]
        vols.set_params(0, np.full_like(vols.volumes[0].bricks, args.init))
        return vols
    raise ValueError(args.medium)


def describe_medium(vols: VolumeBundle) -> tuple[int, int, str]:
    """(parameter count, GPU bytes incl. nodes, short description)."""
    vol = vols.volumes[0]
    if isinstance(vol, AdaptiveVolume):
        st = vol.stats()
        desc = (
            f"tree roots={st['root_dims']} leaves/depth={st['leaves_per_depth']} "
            f"empty={st['n_empty']} bricks={st['n_bricks']}"
        )
        return st["n_params"], st["bytes"], desc
    return vol.num_floats, vol.num_floats * 4, f"dense {vol.shape[:3]} C={vol.channels}"


def run_optimization(
    device: spy.Device,
    name: str,
    integrator: PRBVolpathSMIntegrator,
    scene: f2.Scene,
    train_cameras: list[f2.Camera],
    heldout_camera: f2.Camera,
    train_targets: list[np.ndarray],
    heldout_target: np.ndarray,
    args: argparse.Namespace,
    target_grid: np.ndarray,
) -> dict:
    opt_vols = make_opt_volumes(device, args, target_grid)
    opt = GPUVolumeOptimizer(opt_vols, lr=args.lr, min_value=0.0, max_value=5.0)

    t0 = time.perf_counter()
    for it in range(args.iters):
        if it == 1:
            # Exclude the first iteration (kernel compilation) from s/iter.
            device.wait()
            t0 = time.perf_counter()
        opt_vols.zero_grad()
        for v_idx, (cam, tgt) in enumerate(zip(train_cameras, train_targets)):
            pred = integrator.render(scene, cam, opt_vols, spp=args.spp, seed=it * 100 + v_idx)
            dL = (2.0 / pred.size) * (pred - tgt) / len(train_cameras)
            integrator.render_backward(
                scene,
                cam,
                opt_vols,
                dL,
                spp=args.spp,
                seed=100_000 + it * 100 + v_idx,
                alt_seed=500_000 + it * 100 + v_idx,
                zero_grad=False,
            )
        opt.step()
    device.wait()
    elapsed = time.perf_counter() - t0
    timed_iters = max(args.iters - 1, 1)

    train_psnr = float(
        np.mean(
            [
                compute_psnr(integrator.render(scene, cam, opt_vols, spp=128, seed=700 + i), tgt)
                for i, (cam, tgt) in enumerate(zip(train_cameras, train_targets))
            ]
        )
    )
    heldout_pred = integrator.render(scene, heldout_camera, opt_vols, spp=128, seed=777)
    save_rgb_png(device, heldout_pred, args.out_dir / f"recon_{args.medium}_{name}.png")
    n_params, n_bytes, desc = describe_medium(opt_vols)
    return dict(
        train_psnr=train_psnr,
        heldout_psnr=compute_psnr(heldout_pred, heldout_target),
        s_per_iter=elapsed / timed_iters,
        n_params=n_params,
        n_bytes=n_bytes,
        desc=desc,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-view inverse cloud reconstruction (GPU Adam).")
    parser.add_argument("--medium", choices=["dense", "uniform", "oracle"], default="dense")
    parser.add_argument("--resolution", type=int, default=32, help="target (and dense) grid resolution")
    parser.add_argument("--root-dims", type=int, default=2, help="adaptive root grid R (R^3 roots)")
    parser.add_argument("--depth", type=int, default=1, help="uniform tree depth / oracle max_depth")
    parser.add_argument("--tol", type=float, default=0.1, help="oracle from_dense tol (sigma units)")
    parser.add_argument("--empty-eps", type=float, default=1e-3, help="oracle from_dense empty_eps (sigma units)")
    parser.add_argument("--init", type=float, default=0.3, help="constant initial value")
    parser.add_argument("--integrators", nargs="+", choices=list(INTEGRATORS), default=list(INTEGRATORS))
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--spp", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--out-dir", type=Path, default=Path("output/optimize"))
    args = parser.parse_args()

    if args.medium == "oracle":
        need = args.root_dims * 8
        if args.resolution % need != 0:
            parser.error(f"--medium oracle needs --resolution = {need} * 2^k (k <= --depth)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = create_device()

    target_grid = make_procedural_cloud_grid(resolution=args.resolution, channels=1)

    scene, cameras, target_vols = make_multiview_scene(
        device, target_grid, num_views=7, width=args.size, height=args.size
    )
    train_cams = cameras[:6]
    heldout_cam = cameras[6]

    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=6)
    train_targets = [ref_integ.render(scene, c, target_vols, spp=128, seed=i) for i, c in enumerate(train_cams)]
    heldout_target = ref_integ.render(scene, heldout_cam, target_vols, spp=256, seed=99)
    save_rgb_png(device, heldout_target, args.out_dir / "target_heldout.png")

    print(f"medium: {args.medium}")
    header = f"{'Integrator':<22} {'Train PSNR':>11} {'Held-out PSNR':>14} {'s/iter':>8} {'Params':>9} {'Bytes':>10}"
    print(header)
    print("-" * len(header))
    desc = ""
    for name in args.integrators:
        res = run_optimization(
            device=device,
            name=name,
            integrator=INTEGRATORS[name](device),
            scene=scene,
            train_cameras=train_cams,
            heldout_camera=heldout_cam,
            train_targets=train_targets,
            heldout_target=heldout_target,
            args=args,
            target_grid=target_grid,
        )
        desc = res["desc"]
        print(
            f"{name:<22} {res['train_psnr']:>8.2f} dB {res['heldout_psnr']:>11.2f} dB "
            f"{res['s_per_iter']:>8.3f} {res['n_params']:>9d} {res['n_bytes']:>10d}"
        )
    print(f"optimized medium: {desc}")


if __name__ == "__main__":
    main()
