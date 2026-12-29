# SPDX-License-Identifier: Apache-2.0
"""Seconds per optimization iteration: CPU path vs GPU path, dense and adaptive media.

- CPU path: `read_grad` -> NumPy `VolumeAdamOptimizer.step` -> `update_grid` / `update_params`
  (full re-upload and majorant recomputation).
- GPU path: `GPUVolumeOptimizer.step()` (Adam in place + GPU majorant refresh, one submit).

Reported per medium: the optimizer update alone, and a full iteration (one view: render +
render_backward + update). Example:

    python examples/optimizer_benchmark.py --res 128 --iters 10
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from falcor2_volpath_sm import (
    AdaptiveVolume,
    GPUVolumeOptimizer,
    PRBVolpathSMIntegrator,
    VolumeAdamOptimizer,
    create_device,
    make_multiview_scene,
    make_procedural_cloud_grid,
)


def build_media(device, res: int, root: int, size: int):
    target = make_procedural_cloud_grid(resolution=res, channels=1)
    k = (res // (root * 8)).bit_length() - 1
    if root * 8 * (1 << k) != res:
        raise SystemExit(f"--res must be {root * 8} * 2^k")
    kw = dict(num_views=2, width=size, height=size)
    init = np.full_like(target, 0.3)
    scene, cams, _ = make_multiview_scene(device, target, **kw)
    media = {
        "dense": make_multiview_scene(device, init, **kw)[2],
        "uniform": make_multiview_scene(
            device, init, adaptive=dict(root_dims=root, max_depth=k, tol=-1.0, empty_eps=-1.0), **kw
        )[2],
    }
    oracle = make_multiview_scene(
        device, target, adaptive=dict(root_dims=root, max_depth=k, tol=0.1, empty_eps=1e-3), **kw
    )[2]
    oracle.set_params(0, np.full_like(oracle.volumes[0].bricks, 0.3))
    media["oracle"] = oracle
    return scene, cams[0], target, media


def cpu_update(vols, opt: VolumeAdamOptimizer, state: dict) -> None:
    grad = vols.read_grad(0)
    state["p"] = opt.step(state["p"], grad)
    if isinstance(vols.volumes[0], AdaptiveVolume):
        vols.update_params(0, state["p"])
    else:
        vols.update_grid(0, state["p"])


def time_loop(fn, iters: int, device) -> float:
    fn()  # warm-up (kernel compilation)
    device.wait()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    device.wait()
    return (time.perf_counter() - t0) / iters


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--root", type=int, default=8)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()

    device = create_device()
    scene, cam, target, media = build_media(device, args.res, args.root, args.size)
    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4)
    tgt = integ.render(scene, cam, make_multiview_scene(device, target, num_views=1)[2], spp=16, seed=1)

    print(f"res={args.res}^3 image={args.size}^2 spp={args.spp} iters={args.iters}")
    hdr = f"{'medium':<8} {'params':>9} {'CPU upd':>9} {'GPU upd':>9} {'speedup':>8} {'CPU iter':>9} {'GPU iter':>9} {'speedup':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, vols in media.items():
        n = vols.param_range(0)[1]
        # Seed the gradient buffer once so the update-only timings run real Adam maths.
        pred = integ.render(scene, cam, vols, spp=args.spp, seed=0)
        integ.render_backward(scene, cam, vols, (2.0 / pred.size) * (pred - tgt), spp=args.spp, seed=1)

        state = {"p": vols.read_params(0)}
        cpu_opt = VolumeAdamOptimizer(state["p"].shape, lr=0.05, max_value=5.0)
        p0 = state["p"].copy()
        cpu_upd = time_loop(lambda: cpu_update(vols, cpu_opt, state), args.iters, device)

        gpu_opt = GPUVolumeOptimizer(vols, lr=0.05, max_value=5.0)
        vols.set_params(0, p0)
        gpu_upd = time_loop(gpu_opt.step, args.iters, device)

        def full(update):
            it = [0]

            def run():
                it[0] += 1
                pred = integ.render(scene, cam, vols, spp=args.spp, seed=10 * it[0])
                dl = (2.0 / pred.size) * (pred - tgt)
                integ.render_backward(scene, cam, vols, dl, spp=args.spp, seed=10 * it[0] + 1)
                update()

            return run

        vols.set_params(0, p0)
        state["p"] = p0.copy()
        cpu_opt = VolumeAdamOptimizer(p0.shape, lr=0.05, max_value=5.0)
        cpu_it = time_loop(full(lambda: cpu_update(vols, cpu_opt, state)), args.iters, device)
        gpu_opt = GPUVolumeOptimizer(vols, lr=0.05, max_value=5.0)  # after the CPU path re-uploaded
        vols.set_params(0, p0)
        gpu_it = time_loop(full(gpu_opt.step), args.iters, device)
        print(
            f"{name:<8} {n:>9d} {cpu_upd:>8.4f}s {gpu_upd:>8.4f}s {cpu_upd / gpu_upd:>7.1f}x "
            f"{cpu_it:>8.4f}s {gpu_it:>8.4f}s {cpu_it / gpu_it:>7.1f}x"
        )


if __name__ == "__main__":
    main()
