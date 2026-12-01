# SPDX-License-Identifier: Apache-2.0
"""Benchmark gradient mean, variance, and speed: prbvolpath vs prbvolpath_sm_linear vs prbvolpath_sm_quad."""

from __future__ import annotations

import argparse
import time

import numpy as np

from falcor2_volpath_sm import (
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    create_device,
    make_mitsuba_pr1939_scene,
)


def make_thin_grid(res: int = 8) -> np.ndarray:
    rng = np.random.default_rng(0)
    grid = rng.uniform(0.4, 1.6, size=(res, res, res, 1)).astype(np.float32)
    thin = rng.uniform(size=grid.shape) < 0.5
    grid[thin] = rng.uniform(0.05, 0.1, size=int(thin.sum())).astype(np.float32)
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradient variance & FD benchmark for Falcor2 prbvolpath_sm.")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--max-depth", type=int, default=6)
    args = parser.parse_args()

    device = create_device()
    print(f"Device: {device.info.adapter_name} ({device.desc.type})")

    grid = make_thin_grid(8)
    vscene = make_mitsuba_pr1939_scene(
        device, grid, width=args.width, height=args.height, include_sphere=True
    )
    dL_dimg = np.full(
        (args.height, args.width, 3), 1.0 / float(args.height * args.width * 3), dtype=np.float32
    )

    # Central finite difference reference along all voxels
    h = 0.04
    vp = make_mitsuba_pr1939_scene(device, grid + h, width=args.width, height=args.height, include_sphere=True)
    vm = make_mitsuba_pr1939_scene(device, grid - h, width=args.width, height=args.height, include_sphere=True)
    ref_integ = PRBVolpathSMIntegrator.quad(device, max_depth=args.max_depth)
    fd_vals = []
    for s in range(8):
        lp = float(ref_integ.render(vp.scene, vp.camera, vp.volumes, spp=1024, seed=s).mean())
        lm = float(ref_integ.render(vm.scene, vm.camera, vm.volumes, spp=1024, seed=s).mean())
        fd_vals.append((lp - lm) / (2.0 * h))
    fd_mean = float(np.mean(fd_vals))
    fd_se = float(np.std(fd_vals) / np.sqrt(len(fd_vals)))
    print(f"Central FD reference (sum of voxel grads): {fd_mean:.6e} +/- {fd_se:.2e}\n")

    configs = [
        ("prbvolpath", PRBVolpathIntegrator(device, max_depth=args.max_depth)),
        ("prbvolpath_sm_linear", PRBVolpathSMIntegrator.linear(device, max_depth=args.max_depth)),
        ("prbvolpath_sm_quad", PRBVolpathSMIntegrator.quad(device, max_depth=args.max_depth)),
    ]

    baseline_var = None
    print(f"{'Integrator':<24} {'Mean Grad Sum':>15} {'Voxel Var':>13} {'Rel Var':>10} {'Time/seed':>12}")
    print("-" * 78)
    for name, integ in configs:
        # Warmup shader compilation
        integ.render_backward(vscene.scene, vscene.camera, vscene.volumes, dL_dimg, spp=4, seed=0)

        t0 = time.perf_counter()
        grads = []
        for s in range(args.seeds):
            integ.render_backward(
                vscene.scene,
                vscene.camera,
                vscene.volumes,
                dL_dimg,
                spp=args.spp,
                seed=1000 + s,
                alt_seed=50000 + s,
            )
            grads.append(vscene.volumes.read_grad(0).copy())
        elapsed = (time.perf_counter() - t0) / args.seeds

        stacked = np.stack(grads, axis=0)
        mean_sum = float(stacked.sum(axis=(1, 2, 3, 4)).mean())
        voxel_var = float(np.var(stacked, axis=0).mean())
        if baseline_var is None:
            baseline_var = voxel_var
        rel_var = voxel_var / max(baseline_var, 1e-30)
        print(f"{name:<24} {mean_sum:>15.6e} {voxel_var:>13.4e} {rel_var:>9.3f}x {elapsed*1e3:>9.2f} ms")


if __name__ == "__main__":
    main()
