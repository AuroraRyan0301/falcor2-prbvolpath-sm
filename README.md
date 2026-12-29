# falcor2-prbvolpath-sm

**Falcor2 / SlangPy implementation of Sample Matching (`prbvolpath_sm`)** — ported from [Mitsuba 3 PR #1939](https://github.com/mitsuba-renderer/mitsuba3/pull/1939) ([SIGGRAPH 2026](https://auroraryan0301.github.io/samplematching/)), extended with a **sub-10-second (`FastVolpath10s`) GPU-resident inverse volumetric rendering engine**.

![Inverse Volume Reconstruction on Falcor2](assets/teaser.png)

## Sub-10-Second Inverse Volumetric Reconstruction (`FastVolpath10s`)

`FastVolpath10s` combines six systems & algorithmic pillars natively in Slang / Vulkan on Falcor2 to deliver feedforward-speed multi-view volumetric reconstruction in **3–10 seconds** (reaching high-PSNR convergence in **3–5s** on RTX 6000D):

1. **Zero-Bubble Operator Fusion, Pre-Linked `FastKernel`s & Async Pipelining (`_fast_dispatch.py`, `fast_pipeline.slang`, `fast_trainer.py`)**:
   - Pre-linked `ComputePipeline` + persistent root `ShaderObject` binding (`~2 us/dispatch`), slashing CPU recording by **7×–12.5×** (`4.39 ms -> 0.35 ms/it`), paired with 2-in-flight async Vulkan command-buffer pipelining (`wait_for_submit`) for **~98% GPU utilization**.
   - Analytic AABB active-pixel pre-culling + single-pass split-sample cross-paired primal + loss + `dL/dI` in workgroup shared memory (zero global image atomics, 100% unbiased) + optional 2048-bucket GPU Morton ray-coherence sorting (`use_morton_sort`).
   - Register-resident WRS (`segment_slots=1`) + warp-aggregated atomic append (`WavePrefixCountBits`) + hardware `dispatch_compute_indirect` separating direct NEE probes from indirect suffix probes.
2. **3D Permutohedral Lattice ($A_3^*$) + 2×32 SiLU MLP + GPU Muon + Sparse `AdaptiveVolume` Promotion (`permuto_mlp.slang`, `permuto_mlp_coopmat.slang`, `permuto_reparam.py`)**:
   - Inspired by [PBIR-NIE (arXiv:2408.06878)](https://arxiv.org/abs/2408.06878) and PermutoSDF: materializes a continuous neural field (`L=8, F=2` permutohedral hash table + `2×32` SiLU MLP) onto the voxel grid (dense or sparse `AdaptiveVolume`) before megakernel path tracing.
   - **Fused 4-CTA parallel GPU 5-step quintic Newton-Schulz Muon** (`muon_mlp_2x32_step_fused_zero` in `media_tools.slang`, default MLP optimizer, `1.5e-8` parity vs sequential reference).
   - **Zero-spill Warp-Transposed Register-GEMM + warp-coalesced coarse-level atomics (`l < 4`) + indirect active-voxel compaction** (`permuto_backward_compact_indirect`), cutting `128³` backward from `7.73 ms -> 1.06 ms` (15% active) / `2.85 ms` (50% active), plus an optional Blackwell/Ada `VK_KHR_cooperative_matrix` Tensor Core backend (`use_coopmat=True`, `cos = 1.0000` down to `1e-7` grads).
   - **Scale-invariant sparse `AdaptiveVolume` promotion**: at `coarse_fraction`, automatically prunes empty `8³` bricks (with a `3×3×3` 1-brick safety halo so silhouettes are never clipped) into a single-level `16³` `AdaptiveVolume` whenever pruning eliminates ≥48% of bricks.
3. **Bit-Packed INT2 / INT4 Quantization & Progressive Precision (`quantized_volume.slang`, `quantization.py`)**:
   - Single-dispatch fused `pack_dense_volume_quant_all` packing `2×2×2` micro-block `sigma_t` + RGB `albedo` (**7.11×** INT4 / **12.80×** INT2 compression vs FP32) consumed directly inside `volume.slang`, plus unbiased stochastic-rounded low-bit gradients (`QuantizedGradCompressor`), FP4 QAT table quantization, and wall-clock `INT2 -> INT4 -> FP32` scheduling.
4. **DiffVar-SM (`ENABLE_DIFFVAR`)**:
   - Joint `sigma_t` + RGB `albedo` variance-differentiating Sample Matching fused directly into the indirect probe kernels (`1.90×` gradient variance reduction, verified against finite differences).
5. **Unbiased Differentiable Volumetric ReSTIR (`ENABLE_RESTIR`)**:
   - Exact **Primary-Sample-Space GRIS (PSS-GRIS)** M-candidate RIS + double-buffered world-space 3D spatiotemporal reservoir cache with unconditional atomic single-writer claims (`InterlockedExchange`) and $\theta_t$-consistent balance-heuristic MIS (verified unbiased against 4,096-spp naive 3D voxel gradients on real 4K HDR `dust_devil` and adversarial close/one-sided `RectLight` tests).
6. **GPU Persistent MCMC + Correlated Gradient-Domain Loss + 3D Laplacian Preconditioning**:
   - Persistent GPU Kelemen-style Metropolis-Hastings pixel chains with symmetric boundary proposals and exact Horvitz-Thompson weighting, shift-mapped Common Random Numbers image gradient-domain loss, and 3D Screened-Laplacian voxel preconditioning.

### 3s / 5s / 10s Benchmark (NVIDIA RTX 6000D, Held-Out PSNR)

Measured strictly over **3.0 s / 5.0 s / 10.0 s** wall-clock optimization budgets (excluding one-time Slang compilation) on two procedural colored clouds (`cloud64`, `cloud128`) and two real SIGGRAPH 2026 HDR envmap scenes (`dust_devil`, `jellyfish`):

| Scene | `baseline` (10s) | **`fast10s_full` (3s)** | **`fast10s_full` (5s)** | **`fast10s_full` (10s)** | Speedup / Iter vs. Baseline | Active Bricks |
|---|---:|---:|---:|---:|---:|---:|
| **`cloud64`** (`64³`, σ+albedo) | 40.77 dB (19.45 ms/it) | **43.09 dB** (1.75 ms/it, 1720 it) | **43.81 dB** (1.60 ms/it, 3130 it) | **43.70 dB** (1.59 ms/it, 6290 it) | **12.2×** | dense (100%) |
| **`cloud128`** (`128³`, σ+albedo) | 39.48 dB (22.02 ms/it) | **43.25 dB** (2.42 ms/it, 1250 it) | **43.73 dB** (2.42 ms/it, 2070 it) | **43.82 dB** (2.38 ms/it, 4200 it) | **9.3×** | sparse (49.7%) |
| **`dust_devil`** (`256³` real, 4K HDR) | 23.83 dB (104.25 ms/it) | **33.61 dB** (6.38 ms/it, 480 it) | **34.04 dB** (6.65 ms/it, 770 it) | **34.18–34.67 dB** (6.5–7.2 ms/it, 1390–1560 it) | **14.4×–16.1×** | dense (58% occ) |
| **`jellyfish`** (`320³` mesh, HDR) | 25.44 dB (61.77 ms/it) | **25.77 dB** (3.97 ms/it, 770 it) | **25.87 dB** (3.98 ms/it, 1270 it) | **26.42 dB** (4.19 ms/it, 2400 it) | **14.7×** | sparse (39.6%) |

> **Every single scene beats the 10-second baseline PSNR in just 3.0 seconds** (`cloud64 +2.32 dB`, `cloud128 +3.77 dB`, `dust_devil +9.78 dB`, `jellyfish +0.33 dB`).

## Speed & Variance vs. Mitsuba 3 (Baseline Integrator)

Measured on **NVIDIA RTX 6000D** (identical scene, steady-state 2-seed forward + backward step):

![Speed and Variance Benchmark](assets/benchmark.png)

| Scale | Integrator | Mitsuba 3 (`cuda_ad_rgb`) | Falcor2 (`Vulkan`) | Speedup |
|---|---|---:|---:|---:|
| Small (32×32, 32 spp, 8³) | `prbvolpath_sm_linear` / `quad` | 43.5 ms / 44.0 ms | **6.0 ms** / **11.1 ms** | **7.3× / 4.0×** |
| Medium (128×128, 32 spp, 32³) | `prbvolpath_sm_linear` / `quad` | 60.4 ms / 62.1 ms | **10.2 ms** / **12.8 ms** | **5.9× / 4.9×** |
| Large (256×256, 32 spp, 64³) | `prbvolpath_sm_linear` / `quad` | 129.8 ms / 150.8 ms | **22.6 ms** / **38.0 ms** | **5.7× / 4.0×** |

## Quick Start

Requires [NVlabs/falcor2](https://github.com/NVlabs/falcor2) installed in your Python environment:

```bash
pip install -e ".[dev]"
pytest                                                        # 121/121 unit, FD, unbiasedness & hardware tests
python examples/benchmark_10s.py --mode fast10s --budget 10 --scenes cloud64 cloud128
python examples/benchmark_10s.py --mode ablation --budget 10 --scenes cloud64 cloud128 dust_devil jellyfish
python examples/variance_benchmark.py
python examples/optimize_volume.py
```

### Sub-10s Reconstruction API (`FastVolpath10s`)

```python
from falcor2_volpath_sm import (
    Fast10sConfig,
    FastVolpath10s,
    PRBVolpathSMIntegrator,
    create_device,
    make_multiview_scene,
    make_procedural_cloud_albedo,
    make_procedural_cloud_grid,
)

device = create_device()
gt_sig = make_procedural_cloud_grid(resolution=64, channels=1)
gt_alb = make_procedural_cloud_albedo(resolution=64)
scene, cams, target_vols = make_multiview_scene(device, gt_sig, num_views=16, width=128, height=128, albedo_grid=gt_alb)

ref = PRBVolpathSMIntegrator.quad(device, max_depth=6, rr_depth=5)
targets = [ref.render(scene, c, target_vols, spp=128, seed=i) for i, c in enumerate(cams)]

cfg = Fast10sConfig(
    budget_s=10.0,
    target_res=64,
    scale=2.0,
    anisotropy=0.2,
    use_permuto_mlp=True,
    use_progressive_quant=True,
    use_quant_grads=True,
    use_diffvar=True,
    use_mcmc=True,
    grad_domain_weight=0.025,
)
engine = FastVolpath10s(device, scene, cams, targets, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), cfg)
recon_vols, report = engine.run()
print(report["iters"], report["ms_per_iter"])
```

### Low-Level Integrator API

```python
import numpy as np
from falcor2_volpath_sm import PRBVolpathSMIntegrator, create_device, make_mitsuba_pr1939_scene

device = create_device()
grid = np.random.default_rng(0).uniform(0.4, 1.6, size=(8, 8, 8, 1)).astype(np.float32)
vscene = make_mitsuba_pr1939_scene(device, grid, width=64, height=64)

integrator = PRBVolpathSMIntegrator.quad(device, max_depth=6)  # or .linear(...)
img = integrator.render(vscene.scene, vscene.camera, vscene.volumes, spp=64, seed=0)
integrator.render_backward(vscene.scene, vscene.camera, vscene.volumes, np.full_like(img, 1.0 / img.size), spp=64, seed=100)
grad = vscene.volumes.read_grad(0)
```

### Docker

The image builds Falcor2 from source and runs on the GPU through Vulkan. It needs the NVIDIA Container Toolkit on the host.

```bash
docker compose build                 # first build compiles Falcor2 and its dependencies; slow
docker compose run --rm dev pytest   # the repo is bind-mounted at /workspace
docker compose run --rm dev          # interactive shell
```

## Citation

```bibtex
@article{Yu2026SampleMatching,
  author  = {Yu, Ruihan and Wang, Yu-Chen and Ling, Jingwang and Xu, Feng and Zhao, Shuang},
  title   = {Sample Matching for Joint Extinction Gradient Estimation in Differentiable Volume Rendering},
  journal = {ACM Transactions on Graphics (SIGGRAPH)},
  volume  = {45},
  number  = {4},
  year    = {2026},
  doi     = {10.1145/3811329}
}
```
