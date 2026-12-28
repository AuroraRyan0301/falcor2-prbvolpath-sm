# SPDX-License-Identifier: Apache-2.0
"""astronaut-rotated / dust-devil (old Mitsuba project, phase 3c): dense grid vs adaptive grid.

`--scene dust-devil` trains on the dust-devil references (film 620x720, D = 4 -> 155x180; 63 sensors,
53 has no reference) and, since that scene has a 256^3 ground-truth volume, adds voxel-space metrics
(sigma RMSE / relative L2 and albedo RMSE at the ground-truth voxel centers, all and occupied,
`VoxelMetrics`) at every evaluation and in the final summary. Output defaults to output/dust_devil.

Two variants, trained with identical views, seeds, spp, learning rates and iteration counts:

- `dense`: the old coarse-to-fine schedule, dense sigma + RGB albedo grids 64^3 -> 128^3 -> 256^3,
  trilinear upsampling with an Adam reset (`upsample_dense_volume`, as the old
  `python/optimize.py`), at `--dense-upsample-at` (default 15% / 40% of the iterations; the old
  driver used 1% / 10% of 32000 iterations, which is too early for a ~1-2k iteration budget).
- `adaptive`: a uniform tree at depth 1 (roots 4^3, 64^3-equivalent, max_depth 3 = 256^3), refined
  by `adapt_topology` from `--refine-start` every `--refine-every` iterations until
  `--refine-stop` (default: the same window as the dense upsampling; brick budget
  `--max-bricks` ~ 0.3 x the full 256^3 tree), `compact()` at `--compact-at` (default 75%), then
  fine-tuning to the end.

Each iteration: K random training views (`--views-per-iter`, deterministic) at film / D
(`--downsample`); primal at spp * primal_spp_factor (seed s), half-L2 loss on images clamped to [0, --clamp]
L = 0.5 * mean((clamp(I) - clamp(ref))^2) over all pixels and channels of the batch with
dL/dI = (clamp(I) - clamp(ref)) / N where 0 < I < clamp, else 0 (N = number of elements), backward at
spp with another seed. The clamp (default 2; the scene's radiance is <= ~1.2 except the sky near
the sun) keeps the directly visible sun (up to 3e4 in the references, seen through the medium box
in several views) from dominating the loss and its gradient noise; --clamp 0 gives plain half-L2. References are
the mesh renders box-downsampled by D (cached under output/cache). The learning rates are halved
at `--lr-halve-at` (fractions of the iterations, both variants; off by default, the old driver
halved at the upsampling points with its 10x larger lr).

Logged per iteration (output/astronaut/<variant>/log.csv): iteration, wall time (cumulative,
excluding evaluation), train loss, parameter count, brick count / dense resolution, majorant, and
every `--eval-every` iterations the held-out loss / PSNR (views 0, 8, ..., 56 at D, fixed seed and
spp). Topology / upsampling events go to events.json. At the end: full-resolution evaluation
(held-out and a subset of training views), final parameters (params.npz), summary.json, and a
combined output/astronaut/summary.json with the convergence table (iterations and wall time to
reach loss / PSNR thresholds). `--eval-old` evaluates the old Mitsuba final volumes under the same
protocol (note: those were optimized under another env map, skylit_garage_4k.exr at scale 1.0, so
they are comparison rows, not a reproduction).

Example (smoke run):
    python examples/astronaut.py --iters 300 --eval-every 50 --final-spp 16
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from falcor2_volpath_sm import (
    AdaptiveVolume,
    BrickStatsTracker,
    GPUVolumeOptimizer,
    TopologyPolicy,
    adapt_topology,
    compact,
    create_device,
)
from falcor2_volpath_sm.mitsuba_io import data_root, load_exr, load_references, read_vol
from falcor2_volpath_sm.resample import upsample_dense_volume
from falcor2_volpath_sm.scenes import (
    astronaut_integrator,
    load_ground_truth,
    load_scene_asset,
    make_astronaut_scene,
    make_mitsuba_scene,
    scene_views,
)

OLD_METHODS = ("volpathsimple-drt-mis", "volpathfm-drt", "volpathsimple-drt-mis-linear")
OLD_RESULTS = "outputs/astronaut-rotated-sn64"


# ============================================================================ helpers


def _json_default(o):
    return o.tolist() if hasattr(o, "tolist") else float(o)


def psnr(mse: float, peak: float = 1.0) -> float:
    return float(10.0 * math.log10(peak * peak / max(mse, 1e-20)))


def n_params(vols) -> int:
    vol = vols.volumes[0]
    if isinstance(vol, AdaptiveVolume):
        return int(vol.stats()["n_params"])
    return int(vol.num_floats + vol.num_albedo_floats)


def size_info(vols) -> tuple[int, int]:
    """(bricks, dense resolution): adaptive -> (n_bricks, 0); dense -> (0, nx)."""
    vol = vols.volumes[0]
    if isinstance(vol, AdaptiveVolume):
        return int(vol.num_bricks), 0
    return 0, int(vol.dims[0])


def max_majorant(vols) -> float:
    vol = vols.volumes[0]
    if isinstance(vol, AdaptiveVolume):
        return float(np.max(vols.read_nodes(0)[2]))
    return float(vols.read_majorant(0))


def clamp_img(x: np.ndarray, c: float) -> np.ndarray:
    """Clamp an HDR image to [0, c] (c <= 0: unchanged)."""
    return np.clip(x, 0.0, c) if c > 0 else x


def clamped_residual(img: np.ndarray, ref: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """(residual of the clamped images, dLoss/dI of 0.5 * residual^2 per element): the derivative is
    zero where the estimate is outside [0, c] (c <= 0: plain residual and derivative)."""
    if c <= 0:
        d = img - ref
        return d, d
    d = clamp_img(img, c) - clamp_img(ref, c)
    return d, np.where((img > 0.0) & (img < c), d, 0.0)


def evaluate(integ, sc, vols, views, refs, spp, seed, clamp, width=None, height=None) -> dict:
    """Mean loss / PSNR over views (peak 1): on images clamped to [0, clamp] (the training
    objective, insensitive to the sun) and on the raw HDR images (`*_raw`). PSNR of the pooled MSE."""
    mses, raws = [], []
    for v, ref in zip(views, refs):
        img = integ.render(sc.scene, sc.camera(v), vols, spp=spp, seed=seed + 7919 * v, width=width, height=height)
        mses.append(float(np.mean(clamped_residual(img, ref, clamp)[0] ** 2)))
        raws.append(float(np.mean((img - ref) ** 2)))
    mse, raw = float(np.mean(mses)), float(np.mean(raws))
    return {"loss": 0.5 * mse, "psnr": psnr(mse), "psnr_mean_views": float(np.mean([psnr(m) for m in mses])),
            "loss_raw": 0.5 * raw, "psnr_raw": psnr(raw)}


class VoxelMetrics:
    """Voxel-space error of a reconstruction against a ground-truth grid (dust-devil).

    The reconstructed field is evaluated with the exact NumPy field evaluators
    (`eval_reference` / `eval_albedo_reference` of the dense or adaptive volume, i.e. the shader's
    trilinear / brick lookup) at ground-truth voxel centers. sigma in sigma units (data * scale).
    Reported: sigma RMSE, relative L2 error ||rec - gt|| / ||gt||, albedo RMSE (RGB), over all voxels
    and over the occupied region (gt sigma > 0, suffix `_occ`). Periodic evaluations use a fixed
    random subset of `n_sub` voxels (seeded); `compute(..., full=True)` uses every voxel."""

    def __init__(self, asset: dict, gt_sigma: np.ndarray, gt_albedo: np.ndarray, n_sub: int = 1 << 20, seed: int = 0):
        self.scale = float(asset["medium"]["scale"])
        self.sigma = (gt_sigma[..., 0] * self.scale).astype(np.float32)
        self.albedo = gt_albedo.astype(np.float32)
        self.dims = self.sigma.shape
        bmin = np.asarray(asset["medium"]["aabb_min"], np.float64)
        bmax = np.asarray(asset["medium"]["aabb_max"], np.float64)
        self.axes = [bmin[a] + (np.arange(n) + 0.5) / n * (bmax[a] - bmin[a]) for a, n in enumerate(self.dims)]
        n_vox = int(np.prod(self.dims))
        rng = np.random.default_rng(seed)
        self.sub = np.sort(rng.choice(n_vox, size=min(int(n_sub), n_vox), replace=False))

    def _points(self, flat: np.ndarray) -> np.ndarray:
        ix, iy, iz = np.unravel_index(flat, self.dims)
        return np.stack([self.axes[0][ix], self.axes[1][iy], self.axes[2][iz]], axis=1).astype(np.float32)

    def compute(self, vol, full: bool = False, chunk: int = 1 << 20) -> dict:
        flat_all = np.arange(int(np.prod(self.dims))) if full else self.sub
        se = sa = sg = 0.0
        se_o = sa_o = sg_o = 0.0
        n = n_o = 0
        for s in range(0, flat_all.size, chunk):
            flat = flat_all[s : s + chunk]
            pts = self._points(flat)
            rec = vol.eval_reference(pts)[:, 0].astype(np.float64)
            rec_a = vol.eval_albedo_reference(pts).astype(np.float64)
            gt = self.sigma.reshape(-1)[flat].astype(np.float64)
            gt_a = self.albedo.reshape(-1, 3)[flat].astype(np.float64)
            occ = gt > 0
            d2, a2 = (rec - gt) ** 2, ((rec_a - gt_a) ** 2).mean(axis=1)
            se += d2.sum(); sg += (gt * gt).sum(); sa += a2.sum(); n += gt.size
            se_o += d2[occ].sum(); sg_o += (gt[occ] ** 2).sum(); sa_o += a2[occ].sum(); n_o += int(occ.sum())
        out = {
            "sigma_rmse": math.sqrt(se / max(n, 1)), "sigma_rel_l2": math.sqrt(se / max(sg, 1e-30)),
            "albedo_rmse": math.sqrt(sa / max(n, 1)),
            "sigma_rmse_occ": math.sqrt(se_o / max(n_o, 1)), "sigma_rel_l2_occ": math.sqrt(se_o / max(sg_o, 1e-30)),
            "albedo_rmse_occ": math.sqrt(sa_o / max(n_o, 1)), "n_voxels": int(n), "n_occupied": int(n_o),
        }
        return out


VOXEL_FIELDS = ["sigma_rmse", "sigma_rel_l2", "albedo_rmse", "sigma_rmse_occ", "sigma_rel_l2_occ", "albedo_rmse_occ"]


def fraction_iter(frac: float, iters: int) -> int:
    return int(frac * iters)


# ============================================================================ training


def build_variant(device, kind: str, args, asset):
    sc = make_mitsuba_scene(
        device, asset, data_root=args.data_root, downsample=args.downsample,
        medium=kind, resolution=args.dense_init_res, adaptive_depth=args.adaptive_depth,
        **({"majorant_cell_factor": args.majorant_cell_factor} if kind == "dense" else {}),
    )
    return sc


def train_variant(device, kind: str, args, asset, schedule, refs_train, held_views, refs_held, out_dir: Path,
                  voxel: VoxelMetrics | None = None) -> dict:
    sc = build_variant(device, kind, args, asset)
    vols = sc.volumes
    integ = astronaut_integrator(device, asset, kind=args.integrator, gradient_samples_per_segment=args.probes)
    opt = GPUVolumeOptimizer(
        vols, lr=args.lr, albedo_lr=args.albedo_lr, min_value=0.0, max_value=args.max_value,
    )
    tracker = policy = None
    if kind == "adaptive":
        policy = TopologyPolicy(
            start=args.refine_start, every=args.refine_every, stop=args.refine_stop,
            max_bricks=args.max_bricks, max_refine_per_round=args.max_refine_per_round,
            flat_tol_sigma=args.flat_tol, flat_tol_albedo=args.flat_tol_albedo,
        )
        tracker = BrickStatsTracker(vols, 0, ema_beta=policy.ema_beta)
    halve_at = sorted(fraction_iter(f, args.iters) for f in args.lr_halve_at)
    up_at = sorted((fraction_iter(f, args.iters), r) for f, r in zip(args.dense_upsample_at, args.dense_upsample_res))

    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["iteration", "time_s", "loss", "n_params", "n_bricks", "dense_res", "majorant", "lr",
              "heldout_loss", "heldout_psnr"] + (VOXEL_FIELDS if voxel is not None else [])
    fcsv = open(out_dir / "log.csv", "w", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=fields)
    writer.writeheader()
    events: list[dict] = []
    rows: list[dict] = []
    wall = 0.0
    K = args.views_per_iter
    spp_primal = args.spp * args.primal_spp_factor

    def do_voxel() -> dict:
        if voxel is None:
            return {}
        vols.download_params()
        m = voxel.compute(vols.volumes[0])
        print(f"  [{kind}] voxel: sigma RMSE {m['sigma_rmse']:.3f} (occupied {m['sigma_rmse_occ']:.3f}), rel L2 "
              f"{m['sigma_rel_l2']:.3f} (occ {m['sigma_rel_l2_occ']:.3f}), albedo RMSE occ {m['albedo_rmse_occ']:.4f}")
        return {k: m[k] for k in VOXEL_FIELDS}

    def do_eval(it: int) -> dict:
        r = evaluate(integ, sc, vols, held_views, refs_held, args.eval_spp, args.eval_seed, args.clamp)
        print(f"  [{kind}] it {it:5d}  t {wall:8.1f}s  held-out loss {r['loss']:.3e}  PSNR {r['psnr']:.2f} dB  "
              f"params {n_params(vols)}")
        return r

    # Warm-up: compile the kernels outside the timed loop (gradients cleared again below).
    v0 = schedule[0][0]
    integ.render(sc.scene, sc.camera(v0), vols, spp=1, seed=1)
    integ.render_backward(sc.scene, sc.camera(v0), vols, np.zeros((sc.height, sc.width, 3), np.float32), spp=1, seed=2)
    vols.zero_grad()
    iter_times: list[float] = []

    if held_views:
        r0 = do_eval(0)
        row0 = {"iteration": 0, "time_s": 0.0, "loss": "", "n_params": n_params(vols),
                "n_bricks": size_info(vols)[0], "dense_res": size_info(vols)[1], "majorant": max_majorant(vols),
                "lr": args.lr, "heldout_loss": r0["loss"], "heldout_psnr": r0["psnr"], **do_voxel()}
        writer.writerow(row0)
        rows.append(row0)

    for it in range(args.iters):
        t0 = time.perf_counter()
        factor = 0.5 ** sum(1 for h in halve_at if it >= h)
        opt.lr = args.lr * factor
        opt.albedo_lr = args.albedo_lr * factor
        for _, res in (u for u in up_at if u[0] == it and kind == "dense"):
            rep = upsample_dense_volume(vols, 0, res, optimizer=opt)
            events.append({"iteration": it, "event": "upsample", **{k: list(v) for k, v in rep.items()},
                           "n_params": n_params(vols)})
            print(f"  [{kind}] it {it}: upsample {rep['old_dims']} -> {rep['new_dims']}")
        views = schedule[it]
        vols.zero_grad()
        loss = 0.0
        for k, v in enumerate(views):
            seed = args.seed * 1_000_003 + it * 1000 + k * 10
            img = integ.render(sc.scene, sc.camera(v), vols, spp=spp_primal, seed=seed)
            diff, dloss = clamped_residual(img, refs_train[v], args.clamp)
            loss += 0.5 * float(np.mean(diff * diff)) / K
            grad = (dloss / (diff.size * K)).astype(np.float32)
            integ.render_backward(sc.scene, sc.camera(v), vols, grad, spp=args.spp, seed=seed + 5,
                                  alt_seed=seed + 7, zero_grad=False)
        if tracker is not None:
            tracker.update()
        opt.step()
        if kind == "adaptive":
            rep = adapt_topology(vols, 0, opt, tracker, policy, it)
            if rep["refined"]:
                events.append({"iteration": it, "event": "refine", "refined": rep["refined"],
                               "n_bricks_before": rep["n_bricks_before"], "n_bricks_after": rep["n_bricks_after"],
                               "budget_limited": rep["budget_limited"], "n_params": n_params(vols)})
                print(f"  [{kind}] it {it}: refined {rep['refined']} leaves, bricks {rep['n_bricks_before']} -> "
                      f"{rep['n_bricks_after']}" + (" (budget reached)" if rep["budget_limited"] else ""))
            if it == args.compact_at:
                vols.download_params([0], "sigma_t")
                bmax = vols.volumes[0].bricks.reshape(vols.volumes[0].num_bricks, -1).max(axis=1) * vols.volumes[0].scale
                print(f"  [{kind}] it {it}: brick sigma max percentiles 10/50/90/99: "
                      f"{np.percentile(bmax, [10, 50, 90, 99]).round(2).tolist()}")
                rep = compact(vols, 0, opt, tol=args.compact_tol, albedo_tol=args.compact_albedo_tol,
                              empty_eps=args.empty_eps, tracker=tracker)
                rep = {k: v for k, v in rep.items()}
                events.append({"iteration": it, "event": "compact", **rep, "n_params": n_params(vols)})
                print(f"  [{kind}] it {it}: compact pruned {rep['pruned']}, merged {rep['merged']} "
                      f"(+{rep['merged_empty']} empty), bricks {rep['n_bricks_before']} -> {rep['n_bricks_after']}")
        device.wait()
        iter_times.append(time.perf_counter() - t0)
        wall += iter_times[-1]
        nb, dres = size_info(vols)
        row = {"iteration": it + 1, "time_s": round(wall, 4), "loss": loss, "n_params": n_params(vols),
               "n_bricks": nb, "dense_res": dres, "majorant": "", "lr": opt.lr, "heldout_loss": "", "heldout_psnr": ""}
        if held_views and ((it + 1) % args.eval_every == 0 or it + 1 == args.iters):
            r = do_eval(it + 1)
            row.update(heldout_loss=r["loss"], heldout_psnr=r["psnr"], majorant=max_majorant(vols), **do_voxel())
        elif (it + 1) % 10 == 0:
            print(f"  [{kind}] it {it + 1:5d}  t {wall:8.1f}s  loss {loss:.3e}  ({wall / (it + 1):.3f} s/it)")
        writer.writerow(row)
        rows.append(row)
        fcsv.flush()
    fcsv.close()
    (out_dir / "events.json").write_text(json.dumps(events, indent=1, default=_json_default))

    # Final parameters.
    vols.download_params()
    vol = vols.volumes[0]
    if isinstance(vol, AdaptiveVolume):
        np.savez_compressed(
            out_dir / "params.npz", kind="adaptive", node_types=vol.node_types, node_indices=vol.node_indices,
            bricks=vol.bricks, albedo_bricks=vol.albedo_bricks, root_dims=np.array(vol.root_dims),
            max_depth=vol.max_depth, aabb_min=np.array(vol.aabb_min), aabb_max=np.array(vol.aabb_max), scale=vol.scale,
        )
    else:
        np.savez_compressed(
            out_dir / "params.npz", kind="dense", sigma_t=vol.sigma_t_grid, albedo=vol.albedo_grid,
            aabb_min=np.array(vol.aabb_min), aabb_max=np.array(vol.aabb_max), scale=vol.scale,
        )
    final = final_eval(integ, sc, vols, args, held_views, kind)
    if voxel is not None:
        t0 = time.perf_counter()
        final["voxel"] = voxel.compute(vols.volumes[0], full=True)
        fv = final["voxel"]
        print(f"  [{kind}] final voxel (all {fv['n_voxels']} gt voxels, {time.perf_counter() - t0:.0f}s): sigma RMSE "
              f"{fv['sigma_rmse']:.3f} / occupied {fv['sigma_rmse_occ']:.3f}, rel L2 {fv['sigma_rel_l2']:.3f} / "
              f"{fv['sigma_rel_l2_occ']:.3f}, albedo RMSE {fv['albedo_rmse']:.4f} / {fv['albedo_rmse_occ']:.4f}")
    summary = {
        "variant": kind, "iters": args.iters, "wall_time_s": wall, "s_per_iter": wall / max(args.iters, 1),
        "s_per_iter_median": float(np.median(iter_times)) if iter_times else 0.0,
        "s_per_iter_median_last_quarter": float(np.median(iter_times[-max(1, len(iter_times) // 4):])) if iter_times else 0.0,
        "final_train_loss_smoothed": smoothed_final(rows, args.smooth), "n_params": n_params(vols),
        "n_bricks": size_info(vols)[0], "dense_res": size_info(vols)[1], "final": final, "events": events,
    }
    if isinstance(vol, AdaptiveVolume):
        summary["tree"] = {k: v for k, v in vol.stats().items() if k != "root_dims"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    return {"summary": summary, "rows": rows}


def final_eval(integ, sc, vols, args, held_views, label: str) -> dict:
    """Full-resolution (film / --final-downsample) evaluation on held-out and training views."""
    d = args.final_downsample
    W, H = sc.asset["width"] // d, sc.asset["height"] // d
    pattern = sc.asset["references"]
    out = {"downsample": d, "spp": args.final_spp}
    for name, views in (("heldout", held_views), ("train", args.final_train_views)):
        if not views:
            continue
        refs = load_references(views, d, pattern, args.data_root)
        t0 = time.perf_counter()
        out[name] = evaluate(integ, sc, vols, views, refs, args.final_spp, args.eval_seed + 1, args.clamp,
                             width=W, height=H)
        out[name]["views"] = list(views)
        print(f"  [{label}] final {name} ({len(views)} views, {W}x{H}, {args.final_spp} spp): "
              f"PSNR {out[name]['psnr']:.2f} dB (raw HDR {out[name]['psnr_raw']:.2f}), loss {out[name]['loss']:.3e} "
              f"({time.perf_counter() - t0:.1f}s)")
    return out


def smoothed(values: list[float], window: int) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return v
    w = max(1, min(int(window), v.size))
    c = np.cumsum(np.insert(v, 0, 0.0))
    out = np.empty_like(v)
    for i in range(v.size):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def smoothed_final(rows, window) -> float:
    losses = [r["loss"] for r in rows if r["loss"] != ""]
    s = smoothed(losses, window)
    return float(s[-1]) if s.size else float("nan")


def convergence(results: dict, args) -> dict:
    """Iterations / wall time for each variant to reach loss and held-out PSNR thresholds.

    Loss: trailing mean over --smooth iterations; default thresholds = the worse variant's final
    smoothed loss x (2, 1.5, 1.25, 1.1, 1.0). PSNR: held-out evaluations; default thresholds = the
    lower final held-out PSNR - (3, 2, 1, 0.5, 0) dB."""
    curves = {}
    for kind, res in results.items():
        rows = [r for r in res["rows"] if r["loss"] != ""]
        curves[kind] = {
            "it": [r["iteration"] for r in rows], "t": [r["time_s"] for r in rows],
            "loss": smoothed([r["loss"] for r in rows], args.smooth),
            "eval": [(r["iteration"], r["time_s"], r["heldout_psnr"]) for r in res["rows"] if r["heldout_psnr"] != ""],
        }
    loss_th = args.loss_thresholds
    if not loss_th:
        worst = max(float(c["loss"][-1]) for c in curves.values())
        loss_th = [worst * f for f in (2.0, 1.5, 1.25, 1.1, 1.0)]
    psnr_th = args.psnr_thresholds
    if not psnr_th and all(c["eval"] for c in curves.values()):
        low = min(c["eval"][-1][2] for c in curves.values())
        psnr_th = [low - d for d in (3.0, 2.0, 1.0, 0.5, 0.0)]
    table = {"loss_thresholds": loss_th, "psnr_thresholds": psnr_th or [], "variants": {}}
    for kind, c in curves.items():
        lt = []
        for th in loss_th:
            idx = np.nonzero(c["loss"] <= th)[0]
            lt.append(None if idx.size == 0 else {"iteration": c["it"][idx[0]], "time_s": c["t"][idx[0]]})
        pt = []
        for th in psnr_th or []:
            hit = next(((i, t) for i, t, p in c["eval"] if p >= th), None)
            pt.append(None if hit is None else {"iteration": hit[0], "time_s": hit[1]})
        table["variants"][kind] = {"loss": lt, "psnr": pt}
    return table


def print_convergence(table: dict) -> None:
    def fmt(x):
        return "      -      " if x is None else f"{x['iteration']:6d} {x['time_s']:7.0f}s"

    print("\nConvergence: first iteration / wall time reaching each threshold")
    print("  smoothed train loss <= " + " | ".join(f"{t:.3e}" for t in table["loss_thresholds"]))
    for kind, v in table["variants"].items():
        print(f"    {kind:<9} " + " | ".join(fmt(x) for x in v["loss"]))
    if table["psnr_thresholds"]:
        print("  held-out PSNR >= " + " | ".join(f"{t:.2f}" for t in table["psnr_thresholds"]))
        for kind, v in table["variants"].items():
            print(f"    {kind:<9} " + " | ".join(fmt(x) for x in v["psnr"]))


def eval_old(device, args, asset, held_views, refs_held, out_root: Path) -> dict:
    """The old Mitsuba final volumes (256^3) rendered with our renderer under the same protocol.

    They were optimized under a different light (skylit_garage_4k.exr, scale 1.0, determined from
    their ref_0000.exr), so they are not expected to match the kloofendal references well."""
    res = {}
    for meth in OLD_METHODS:
        base = data_root(args.data_root) / OLD_RESULTS / meth / "params"
        if not (base / "final-medium1_sigma_t.vol").is_file():
            print(f"  [old] {meth}: missing, skipped")
            continue
        sig = read_vol(base / "final-medium1_sigma_t.vol")
        alb = read_vol(base / "final-medium1_albedo.vol")
        # Exact tree of the dense grid (tol = empty_eps = 0): same field, per-node majorants.
        sc = make_astronaut_scene(device, data_root=args.data_root, downsample=args.downsample, medium="adaptive",
                                  sigma_t_grid=sig, albedo_grid=alb, tol=0.0, empty_eps=0.0, albedo_tol=0.0,
                                  asset=asset)
        integ = astronaut_integrator(device, asset, kind=args.integrator, gradient_samples_per_segment=args.probes)
        r = {"heldout_D": evaluate(integ, sc, sc.volumes, held_views, refs_held, args.eval_spp, args.eval_seed, args.clamp)}
        print(f"  [old {meth}] held-out at D: PSNR {r['heldout_D']['psnr']:.2f} dB, loss {r['heldout_D']['loss']:.3e}")
        r["final"] = final_eval(integ, sc, sc.volumes, args, held_views, f"old {meth}")
        res[meth] = r
    (out_root / "old_results.json").write_text(json.dumps(res, indent=1))
    return res


def maybe_plot(results: dict, out_root: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for kind, res in results.items():
        rows = [r for r in res["rows"] if r["loss"] != ""]
        it = [r["iteration"] for r in rows]
        t = [r["time_s"] for r in rows]
        s = smoothed([r["loss"] for r in rows], 50)
        ax[0].semilogy(it, s, label=kind)
        ax[1].semilogy(t, s, label=kind)
        ev = [(r["iteration"], r["heldout_psnr"]) for r in res["rows"] if r["heldout_psnr"] != ""]
        if ev:
            ax[2].plot(*zip(*ev), marker="o", label=kind)
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("train loss (smoothed)")
    ax[1].set_xlabel("wall time [s]"); ax[2].set_xlabel("iteration"); ax[2].set_ylabel("held-out PSNR [dB]")
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(out_root / "convergence.png", dpi=120)


# ============================================================================ main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variants", nargs="+", default=["dense", "adaptive"], choices=["dense", "adaptive"])
    p.add_argument("--scene", default="astronaut-rotated", choices=["astronaut-rotated", "dust-devil"])
    p.add_argument("--voxel-samples", type=int, default=1 << 20,
                   help="ground-truth voxels sampled per periodic voxel-space eval (scenes with a ground truth)")
    p.add_argument("--data-root", default=None, help="old project root (default: env VOLPATH_SM_POSTTRACKING)")
    p.add_argument("--out-dir", type=Path, default=None, help="default output/astronaut or output/dust_devil")
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--integrator", default="sm_quad", choices=["sm_quad", "sm_linear", "prb"])
    p.add_argument("--probes", type=int, default=4,
                   help="gradient_samples_per_segment of the sample-matching integrators (old *-n4 configs: 4)")
    p.add_argument("--majorant-cell-factor", type=int, default=8,
                   help="dense variant: voxels per majorant-grid cell edge (0: one global majorant)")
    p.add_argument("--holdout", type=int, default=8, help="hold out views 0, 64/h, ... (h views); 0: train on all")
    p.add_argument("--views-per-iter", type=int, default=4)
    p.add_argument("--downsample", type=int, default=4, help="training / held-out eval resolution = film / D")
    p.add_argument("--spp", type=int, default=4, help="backward spp")
    p.add_argument("--primal-spp-factor", type=int, default=4, help="primal spp = spp * factor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.005,
                   help="Adam lr on sigma grid data (sigma = 100 * data). The old 0.05 turns the box into a noise "
                        "haze here (4 views / iteration): held-out 16.1 -> 13 dB, while 0.005 reaches 20.3 dB "
                        "after 80 iterations (dense 64^3, 1/8 res)")
    p.add_argument("--albedo-lr", type=float, default=0.02)
    p.add_argument("--max-value", type=float, default=250.0, help="sigma data clamp (old max_density)")
    p.add_argument("--clamp", type=float, default=2.0,
                   help="loss on images clamped to [0, clamp] (the references contain the sun, up to 3e4); <= 0: raw")
    p.add_argument("--lr-halve-at", type=float, nargs="*", default=[],
                   help="fractions of --iters where both lrs halve (both variants; the old driver used 0.01 0.1 "
                        "with lr 0.05); default: constant lr")
    # Dense schedule.
    p.add_argument("--dense-init-res", type=int, default=64)
    p.add_argument("--dense-upsample-at", type=float, nargs="*", default=[0.15, 0.4],
                   help="fractions of --iters (old driver: 0.01 0.1 of 32000 iterations; for ~1-2k iterations "
                        "that leaves 64^3 after a few steps, and 256^3 at lr 0.005 plateaus at ~17.5 dB held-out "
                        "while 64^3 alone reaches 21.7 dB after 300 iterations, 1/8 res)")
    p.add_argument("--dense-upsample-res", type=int, nargs="*", default=[128, 256])
    # Adaptive schedule (iterations; defaults derived from --iters).
    p.add_argument("--adaptive-depth", type=int, default=1, help="initial uniform depth (1 = 64^3-equivalent)")
    p.add_argument("--refine-start", type=int, default=None,
                   help="default: the first dense upsampling iteration (matched schedules)")
    p.add_argument("--refine-every", type=int, default=None, help="default 1%% of --iters (>= 5)")
    p.add_argument("--refine-stop", type=int, default=None, help="default: the last dense upsampling iteration")
    p.add_argument("--max-bricks", type=int, default=int(0.3 * 32768))
    p.add_argument("--max-refine-per-round", type=int, default=None)
    p.add_argument("--flat-tol", type=float, default=0.5, help="flat_tol_sigma (sigma units)")
    p.add_argument("--flat-tol-albedo", type=float, default=0.02)
    p.add_argument("--compact-at", type=int, default=None, help="default 75%% of --iters (-1: never)")
    p.add_argument("--compact-tol", type=float, default=10.0, help="merge tol (sigma units; sigma reaches ~1e3 here)")
    p.add_argument("--compact-albedo-tol", type=float, default=0.2)
    p.add_argument("--empty-eps", type=float, default=2.0, help="prune leaves with sigma max <= eps (sigma units)")
    # Evaluation.
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-spp", type=int, default=32)
    p.add_argument("--eval-seed", type=int, default=424242)
    p.add_argument("--final-downsample", type=int, default=1)
    p.add_argument("--final-spp", type=int, default=16, help="full-res renders are expensive at converged densities")
    p.add_argument("--final-train-views", type=int, nargs="*", default=None,
                   help="training views for the final eval (default: 4 evenly spaced)")
    p.add_argument("--smooth", type=int, default=50, help="trailing window of the smoothed train loss")
    p.add_argument("--loss-thresholds", type=float, nargs="*", default=None)
    p.add_argument("--psnr-thresholds", type=float, nargs="*", default=None)
    p.add_argument("--eval-old", action="store_true", help="also evaluate the old Mitsuba final volumes")
    args = p.parse_args()

    n = args.iters
    ups = sorted(int(f * n) for f in args.dense_upsample_at) or [int(0.15 * n), int(0.4 * n)]
    args.refine_start = args.refine_start if args.refine_start is not None else max(1, ups[0])
    args.refine_every = args.refine_every if args.refine_every is not None else max(5, int(0.01 * n))
    args.refine_stop = args.refine_stop if args.refine_stop is not None else max(args.refine_start, ups[-1])
    args.compact_at = args.compact_at if args.compact_at is not None else int(0.75 * n)

    asset = load_scene_asset(args.scene)
    if args.out_dir is None:
        args.out_dir = Path("output") / args.scene.replace("-rotated", "").replace("-", "_")
    if args.eval_old and args.scene != "astronaut-rotated":
        p.error("--eval-old only exists for astronaut-rotated")
    # Held-out views spread over the sensors that have references (astronaut: 0, 8, ..., 56;
    # dust-devil, sensor 53 missing: 0, 8, 16, 24, 32, 39, 47, 56).
    available = scene_views(asset)
    nh = max(0, min(int(args.holdout), len(available)))
    held = [available[int(round(i * len(available) / nh))] for i in range(nh)] if nh > 0 else []
    train = [i for i in available if i not in held]
    voxel = None
    gt = load_ground_truth(asset, args.data_root)
    if gt is not None:
        voxel = VoxelMetrics(asset, *gt, n_sub=args.voxel_samples)
        print(f"ground truth: sigma {gt[0].shape} (max {voxel.sigma.max():.1f}, occupied {float((voxel.sigma > 0).mean()):.3f}), "
              f"albedo {gt[1].shape}; voxel metrics on {voxel.sub.size} sampled voxels per eval, all at the end")
    if args.final_train_views is None:
        args.final_train_views = [train[int(round(i))] for i in np.linspace(0, len(train) - 1, min(4, len(train)))]
    rng = np.random.default_rng(args.seed)
    schedule = [list(rng.choice(train, size=args.views_per_iter, replace=False)) for _ in range(args.iters)]

    pattern = asset["references"]
    t0 = time.perf_counter()
    refs_train = dict(zip(train, load_references(train, args.downsample, pattern, args.data_root)))
    refs_held = load_references(held, args.downsample, pattern, args.data_root)
    print(f"loaded {len(train)} + {len(held)} references at 1/{args.downsample} in {time.perf_counter() - t0:.1f}s")
    print(f"variants {args.variants}, {args.iters} iters, {args.views_per_iter} views/iter, spp {args.spp} "
          f"(primal {args.spp * args.primal_spp_factor}), lr {args.lr} / albedo {args.albedo_lr}, "
          f"integrator {args.integrator} (probes {args.probes}), dense majorant cells F={args.majorant_cell_factor}; adaptive: refine {args.refine_start}..{args.refine_stop} every "
          f"{args.refine_every}, max_bricks {args.max_bricks}, compact at {args.compact_at}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps({k: (str(v) if isinstance(v, Path) else v)
                                                         for k, v in vars(args).items()}, indent=1))

    device = create_device()
    results = {}
    for kind in args.variants:
        print(f"\n=== {kind} ===")
        results[kind] = train_variant(device, kind, args, asset, schedule, refs_train, held, refs_held,
                                      args.out_dir / kind, voxel=voxel)

    combined = {k: r["summary"] for k, r in results.items()}
    if len(results) >= 1:
        table = convergence(results, args)
        combined["convergence"] = table
        print_convergence(table)
    if args.eval_old:
        print("\n=== old Mitsuba final volumes ===")
        combined["old"] = eval_old(device, args, asset, held, refs_held, args.out_dir)
    (args.out_dir / "summary.json").write_text(json.dumps(combined, indent=1, default=_json_default))
    maybe_plot(results, args.out_dir)

    print("\nvariant     s/iter (median, last quarter)   params     final held-out PSNR   final train PSNR")
    for kind, s in ((k, r["summary"]) for k, r in results.items()):
        f = s["final"]
        print(f"{kind:<10} {s['s_per_iter']:7.3f} ({s['s_per_iter_median']:.3f}, {s['s_per_iter_median_last_quarter']:.3f})"
              f"  {s['n_params']:9d}   "
              f"{f.get('heldout', {}).get('psnr', float('nan')):8.2f}            {f.get('train', {}).get('psnr', float('nan')):8.2f}")


if __name__ == "__main__":
    main()
