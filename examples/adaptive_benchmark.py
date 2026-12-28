# SPDX-License-Identifier: Apache-2.0
"""Dense vs adaptive (brick-tree) extinction grid: storage, accuracy and render / backward timings.

    python examples/adaptive_benchmark.py --res 256 --tol 0.05 --empty-eps 1e-3

The medium is a sparse procedural cloud (`make_procedural_cloud_grid`). The adaptive tree is
built with `AdaptiveVolume.from_dense`; tol and empty_eps are in sigma units (after the medium
scale). Timings are wall-clock per call (GPU work is synchronous), after a warm-up call that also
compiles the kernels.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from falcor2_volpath_sm import (
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    create_device,
    make_mitsuba_pr1939_scene,
    make_procedural_cloud_grid,
)


def _time_ms(fn, repeats: int) -> float:
    fn()  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--res", type=int, default=256, help="dense grid resolution (res = root * 8 * 2^k)")
    parser.add_argument("--root", type=int, default=8, help="root grid dims per axis")
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--tol", type=float, default=0.05, help="merge tolerance in sigma units")
    parser.add_argument("--empty-eps", type=float, default=1e-3, help="empty threshold on region sigma max")
    parser.add_argument("--medium-scale", type=float, default=2.0)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-path-depth", type=int, default=6)
    args = parser.parse_args()

    device = create_device()
    print(f"Device: {device.info.adapter_name}")

    grid = make_procedural_cloud_grid(resolution=args.res, channels=1)
    print(f"Cloud grid {grid.shape}, non-zero voxels: {100.0 * np.count_nonzero(grid) / grid[..., 0].size:.1f}%")

    common = dict(width=args.width, height=args.height, include_sphere=False, medium_scale=args.medium_scale)
    t0 = time.perf_counter()
    adaptive_opts = dict(
        root_dims=(args.root,) * 3, max_depth=args.max_depth, tol=args.tol, empty_eps=args.empty_eps
    )
    vs_adapt = make_mitsuba_pr1939_scene(device, grid, adaptive=adaptive_opts, **common)
    t_build = time.perf_counter() - t0
    vs_dense = make_mitsuba_pr1939_scene(device, grid, **common)

    avol = vs_adapt.volumes.volumes[0]
    st = avol.stats()
    dense_params = int(grid.size)
    sigma = np.maximum(args.medium_scale * grid, 0.0)
    recon = avol.to_dense(grid.shape[:3])
    err = np.abs(recon - sigma)

    print(f"\nAdaptive tree (from_dense in {t_build:.2f} s incl. upload): root {st['root_dims']}, depth {st['tree_depth']}")
    print(f"  nodes per depth    {st['nodes_per_depth']}")
    print(f"  leaves per depth   {st['leaves_per_depth']}")
    print(f"  empty per depth    {st['empty_per_depth']}")
    print(f"  interior per depth {st['interior_per_depth']}")
    print(f"  reconstruction error at dense cell centers: max {err.max():.4f}, rms {np.sqrt((err**2).mean()):.5f} (sigma units)")
    print(f"\n{'':<10} {'params':>12} {'bytes':>14}")
    print(f"{'dense':<10} {dense_params:>12,d} {dense_params * 4:>14,d}")
    print(f"{'adaptive':<10} {st['n_params']:>12,d} {st['bytes']:>14,d}   ({st['bytes'] / (dense_params * 4):.3f}x)")

    h, w = args.height, args.width
    dL = np.full((h, w, 3), 1.0 / float(h * w * 3), dtype=np.float32)
    integrators = {
        "linear": PRBVolpathSMIntegrator.linear(device, max_depth=args.max_path_depth),
        "quad": PRBVolpathSMIntegrator.quad(device, max_depth=args.max_path_depth),
        "prb": PRBVolpathIntegrator(device, max_depth=args.max_path_depth),
    }

    for label, vs in (("dense", vs_dense), ("adaptive", vs_adapt)):
        def _zero_and_wait(bundle=vs.volumes) -> None:
            bundle.zero_grad()
            device.wait()

        zg = _time_ms(_zero_and_wait, args.repeats)
        print(f"zero_grad + device.wait ({label}): {zg:.3f} ms (included in every backward call)")

    print(f"\n{args.width}x{args.height}, {args.spp} spp, {args.repeats} repeats")
    print(f"{'integrator':<8} {'grid':<9} {'primal ms':>10} {'backward ms':>12} {'mean |img - dense img|':>24}")
    for name, integ in integrators.items():
        imgs = {}
        for label, vs in (("dense", vs_dense), ("adaptive", vs_adapt)):
            primal = _time_ms(
                lambda: integ.render(vs.scene, vs.camera, vs.volumes, spp=args.spp, seed=1), args.repeats
            )
            backward = _time_ms(
                lambda: integ.render_backward(
                    vs.scene, vs.camera, vs.volumes, dL, spp=args.spp, seed=2, alt_seed=3
                ),
                args.repeats,
            )
            imgs[label] = integ.render(vs.scene, vs.camera, vs.volumes, spp=256, seed=7)
            diff = "" if label == "dense" else f"{np.abs(imgs['adaptive'] - imgs['dense']).mean():.4f}"
            print(f"{name:<8} {label:<9} {primal:>10.2f} {backward:>12.2f} {diff:>24}")


if __name__ == "__main__":
    main()
