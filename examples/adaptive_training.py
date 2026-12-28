# SPDX-License-Identifier: Apache-2.0
"""Joint sigma + albedo reconstruction of a colored cloud with an adaptive tree that refines
during training (phase 3b), compared with dense, uniform-tree and oracle-tree media.

Media (all start from constant sigma `--init` and constant albedo `--albedo-init`):

- `dense`:    dense grids at the target resolution (sigma and RGB albedo),
- `uniform`:  a full tree, every root refined to `--max-depth` (phase 2),
- `oracle`:   the topology of `AdaptiveVolume.from_dense(target, tol, empty_eps)` (phase 2),
- `adaptive`: a coarse start (all roots are depth-0 leaves), refined by `adapt_topology` from
  iteration `--start` every `--every` iterations up to the brick budget `--max-bricks`; at the
  end `compact()` prunes almost-empty leaves and merges smooth siblings (optionally followed by
  `--finetune` iterations).

Reports held-out / train PSNR and parameter counts over time, and before / after compact.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from falcor2_volpath_sm import (
    AdaptiveVolume,
    BrickStatsTracker,
    GPUVolumeOptimizer,
    PRBVolpathSMIntegrator,
    TopologyPolicy,
    adapt_topology,
    compact,
    create_device,
    make_multiview_scene,
    make_procedural_cloud_albedo,
    make_procedural_cloud_grid,
)


def compute_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 1e-12:
        return 100.0
    peak = max(float(np.max(target)), 1.0)
    return float(10.0 * np.log10((peak * peak) / mse))


def n_params(vols) -> int:
    vol = vols.volumes[0]
    if isinstance(vol, AdaptiveVolume):
        return int(vol.stats()["n_params"])
    return int(vol.num_floats + vol.num_albedo_floats)


def make_medium(device, kind: str, args, target_grid: np.ndarray, target_albedo: np.ndarray):
    root = (args.root_dims,) * 3
    full = args.root_dims * 8 * (1 << args.max_depth)
    alb0 = lambda res: np.full((res, res, res, 3), args.albedo_init, dtype=np.float32)  # noqa: E731
    sig0 = lambda res: np.full((res, res, res, 1), args.init, dtype=np.float32)  # noqa: E731
    if kind == "dense":
        return make_multiview_scene(device, sig0(args.resolution), num_views=1, albedo_grid=alb0(args.resolution))[2]
    if kind == "uniform":
        adaptive = dict(root_dims=root, max_depth=args.max_depth, tol=-1.0, empty_eps=-1.0)
        return make_multiview_scene(device, sig0(full), num_views=1, adaptive=adaptive, albedo_grid=alb0(full))[2]
    if kind == "oracle":
        adaptive = dict(
            root_dims=root, max_depth=args.max_depth, tol=args.oracle_tol, empty_eps=args.empty_eps,
            albedo_tol=args.oracle_albedo_tol,
        )
        vols = make_multiview_scene(device, target_grid, num_views=1, adaptive=adaptive, albedo_grid=target_albedo)[2]
        vols.set_params(0, np.full_like(vols.volumes[0].bricks, args.init))
        vols.set_params(0, np.full_like(vols.volumes[0].albedo_bricks, args.albedo_init), field="albedo")
        return vols
    if kind == "adaptive":
        coarse = args.root_dims * 8
        # Uniform tree at depth 0 (every root a leaf) with max_depth allowing refinement.
        adaptive = dict(root_dims=root, max_depth=args.max_depth, tol=-1.0, empty_eps=-1.0)
        return make_multiview_scene(device, sig0(coarse), num_views=1, adaptive=adaptive, albedo_grid=alb0(coarse))[2]
    raise ValueError(kind)


def train(device, kind, vols, integ, scene, cams, targets, held_cam, held_target, args, iters, log, opt=None,
          tracker=None, policy=None, it0=0):
    """Run `iters` iterations; log (iteration, held-out PSNR, params) every --eval-every."""
    if opt is None:
        opt = GPUVolumeOptimizer(vols, lr=args.lr, min_value=0.0, max_value=5.0, albedo_lr=args.albedo_lr)
    t_total = 0.0
    for it in range(it0, it0 + iters):
        t0 = time.perf_counter()
        vols.zero_grad()
        for v, (cam, tgt) in enumerate(zip(cams, targets)):
            pred = integ.render(scene, cam, vols, spp=args.spp, seed=it * 100 + v)
            dL = (2.0 / pred.size) * (pred - tgt) / len(cams)
            integ.render_backward(
                scene, cam, vols, dL, spp=args.spp,
                seed=100_000 + it * 100 + v, alt_seed=500_000 + it * 100 + v, zero_grad=False,
            )
        if tracker is not None:
            tracker.update()
        opt.step()
        if tracker is not None:
            rep = adapt_topology(vols, 0, opt, tracker, policy, it)
            if rep["refined"]:
                print(
                    f"  [{kind}] it {it}: refined {rep['refined']} leaves, bricks {rep['n_bricks_before']} -> "
                    f"{rep['n_bricks_after']}, params {rep['n_params_before']} -> {rep['n_params_after']}"
                    + (" (budget reached)" if rep["budget_limited"] else "")
                )
        device.wait()
        t_total += time.perf_counter() - t0
        if (it + 1) % args.eval_every == 0 or it + 1 == it0 + iters:
            psnr = compute_psnr(integ.render(scene, held_cam, vols, spp=64, seed=777), held_target)
            log.append((it + 1, psnr, n_params(vols)))
    return opt, t_total / max(iters, 1)


def evaluate(integ, scene, cams, targets, held_cam, held_target, vols) -> tuple[float, float]:
    train_psnr = float(np.mean([
        compute_psnr(integ.render(scene, c, vols, spp=128, seed=700 + i), t) for i, (c, t) in enumerate(zip(cams, targets))
    ]))
    held = compute_psnr(integ.render(scene, held_cam, vols, spp=256, seed=777), held_target)
    return train_psnr, held


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--resolution", type=int, default=64, help="target / dense resolution")
    p.add_argument("--root-dims", type=int, default=2)
    p.add_argument("--max-depth", type=int, default=2, help="finest effective resolution root*8*2^max_depth")
    p.add_argument("--media", nargs="+", default=["dense", "uniform", "oracle", "adaptive"],
                   choices=["dense", "uniform", "oracle", "adaptive"])
    p.add_argument("--iters", type=int, default=120)
    p.add_argument("--views", type=int, default=6)
    p.add_argument("--size", type=int, default=48)
    p.add_argument("--spp", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--albedo-lr", type=float, default=0.02)
    p.add_argument("--init", type=float, default=0.3)
    p.add_argument("--albedo-init", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=20)
    # Adaptation schedule.
    p.add_argument("--start", type=int, default=15, help="warm-up iterations before the first refinement")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--stop", type=int, default=None, help="last refinement iteration (default: 60%% of --iters)")
    p.add_argument("--max-bricks", type=int, default=None, help="brick budget (default: 40%% of the full tree)")
    p.add_argument("--max-refine-per-round", type=int, default=None)
    p.add_argument("--flat-tol", type=float, default=0.02, help="flat_tol_sigma (sigma units)")
    p.add_argument("--flat-tol-albedo", type=float, default=0.02)
    p.add_argument("--albedo-weight", type=float, default=1.0)
    # Compact.
    # Optimized fields carry per-voxel optimization noise of a few tenths in sigma units (and
    # weakly observed corners do not reach 0), so the compact tolerances are much looser than
    # those for from_dense on a clean grid.
    p.add_argument("--tol", type=float, default=0.5, help="compact merge tol (sigma units)")
    p.add_argument("--albedo-tol", type=float, default=0.1)
    p.add_argument("--empty-eps", type=float, default=0.2, help="compact / oracle empty_eps (sigma units)")
    p.add_argument("--finetune", type=int, default=20, help="iterations after compact (0: none)")
    # Oracle tree.
    p.add_argument("--oracle-tol", type=float, default=0.1)
    p.add_argument("--oracle-albedo-tol", type=float, default=0.1)
    p.add_argument("--out-dir", type=Path, default=Path("output/adaptive_training"))
    args = p.parse_args()

    full = args.root_dims * 8 * (1 << args.max_depth)
    if args.resolution != full:
        p.error(f"--resolution must equal root_dims * 8 * 2^max_depth = {full}")
    n_roots = args.root_dims**3
    full_bricks = n_roots * 8**args.max_depth
    max_bricks = args.max_bricks if args.max_bricks is not None else int(0.4 * full_bricks)
    stop = args.stop if args.stop is not None else int(0.6 * args.iters)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = create_device()
    target_grid = make_procedural_cloud_grid(resolution=args.resolution, channels=1)
    target_albedo = make_procedural_cloud_albedo(args.resolution)
    scene, cameras, target_vols = make_multiview_scene(
        device, target_grid, albedo_grid=target_albedo, num_views=args.views + 1, width=args.size, height=args.size
    )
    cams, held_cam = cameras[: args.views], cameras[args.views]
    integ = PRBVolpathSMIntegrator.quad(device, max_depth=6)
    targets = [integ.render(scene, c, target_vols, spp=256, seed=i) for i, c in enumerate(cams)]
    held_target = integ.render(scene, held_cam, target_vols, spp=512, seed=99)
    print(
        f"target {args.resolution}^3 colored cloud, {args.views} views {args.size}^2, {args.iters} iters, "
        f"tree roots {args.root_dims}^3 max_depth {args.max_depth} (full tree {full_bricks} bricks)"
    )

    results = {}
    for kind in args.media:
        vols = make_medium(device, kind, args, target_grid, target_albedo)
        log: list = [(0, compute_psnr(integ.render(scene, held_cam, vols, spp=64, seed=777), held_target), n_params(vols))]
        tracker = policy = None
        if kind == "adaptive":
            policy = TopologyPolicy(
                start=args.start, every=args.every, stop=stop, max_bricks=max_bricks,
                max_refine_per_round=args.max_refine_per_round, flat_tol_sigma=args.flat_tol,
                flat_tol_albedo=args.flat_tol_albedo, albedo_weight=args.albedo_weight,
            )
            tracker = BrickStatsTracker(vols, 0, ema_beta=policy.ema_beta)
        opt, s_iter = train(device, kind, vols, integ, scene, cams, targets, held_cam, held_target, args, args.iters,
                            log, tracker=tracker, policy=policy)
        res = dict(log=log, s_iter=s_iter, final=evaluate(integ, scene, cams, targets, held_cam, held_target, vols),
                   params=n_params(vols))
        if isinstance(vols.volumes[0], AdaptiveVolume) and kind in ("adaptive", "oracle", "uniform"):
            st_before = vols.volumes[0].stats()
            rep = compact(vols, 0, opt, tol=args.tol, albedo_tol=args.albedo_tol, empty_eps=args.empty_eps, tracker=tracker)
            res["compact"] = rep
            res["after_compact"] = evaluate(integ, scene, cams, targets, held_cam, held_target, vols)
            res["params_after_compact"] = n_params(vols)
            res["leaves_before"] = st_before["leaves_per_depth"]
            res["leaves_after"] = vols.volumes[0].stats()["leaves_per_depth"]
            if args.finetune > 0:
                ft_log: list = []
                train(device, kind, vols, integ, scene, cams, targets, held_cam, held_target, args, args.finetune,
                      ft_log, opt=opt, it0=args.iters)
                res["after_finetune"] = evaluate(integ, scene, cams, targets, held_cam, held_target, vols)
        results[kind] = res

    print("\nHeld-out PSNR (dB) / params over iterations")
    for kind, res in results.items():
        print(f"  {kind:<9} " + "  ".join(f"it{i}: {ps:.2f}/{n}" for i, ps, n in res["log"]))
    header = f"{'medium':<9} {'train dB':>9} {'held dB':>8} {'params':>9} {'s/iter':>7}"
    print("\n" + header + "\n" + "-" * len(header))
    for kind, res in results.items():
        tr, he = res["final"]
        print(f"{kind:<9} {tr:>9.2f} {he:>8.2f} {res['params']:>9d} {res['s_iter']:>7.3f}")
        if "compact" in res:
            rep = res["compact"]
            tr2, he2 = res["after_compact"]
            print(
                f"{'  compact':<9} {tr2:>9.2f} {he2:>8.2f} {res['params_after_compact']:>9d}   "
                f"pruned {rep['pruned']}, merged {rep['merged']} (+{rep['merged_empty']} empty), "
                f"bricks {rep['n_bricks_before']} -> {rep['n_bricks_after']}, "
                f"leaves/depth {res['leaves_before']} -> {res['leaves_after']}"
            )
            if "after_finetune" in res:
                tr3, he3 = res["after_finetune"]
                print(f"{'  +tune':<9} {tr3:>9.2f} {he3:>8.2f}")


if __name__ == "__main__":
    main()
