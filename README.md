# falcor2-prbvolpath-sm

**Falcor2 / SlangPy implementation of Sample Matching (`prbvolpath_sm`)** — ported from [Mitsuba 3 PR #1939](https://github.com/mitsuba-renderer/mitsuba3/pull/1939) ([SIGGRAPH 2026](https://auroraryan0301.github.io/samplematching/)), extended with a **sub-10-second (`FastVolpath10s`) GPU-resident inverse volumetric rendering engine**.

![Inverse Volume Reconstruction on Falcor2](assets/teaser.png)

## Sub-10-Second Inverse Volumetric Reconstruction (`FastVolpath10s`)

`FastVolpath10s` combines six systems & algorithmic pillars natively in Slang / Vulkan on Falcor2 to deliver feedforward-speed multi-view volumetric reconstruction within a strict **10.0-second** wall-clock budget:

1. **Zero-Bubble Operator Fusion & Splitting (`fast_pipeline.slang`, `fast_trainer.py`)**:
   - Analytic AABB active-pixel pre-culling across all training views.
   - Single-pass split-sample cross-paired primal + loss + `dL/dI` in workgroup shared memory (zero global image atomics, zero redundant forward pass, 100% unbiased).
   - Register-resident WRS (`segment_slots=1`) + warp-aggregated atomic append (`WavePrefixCountBits`) into a compact `CompactSegmentRecord` queue.
   - Hardware `dispatch_compute_indirect` separating low-register direct NEE probes (`fused_probes_direct_indirect`) from indirect suffix probes (`fused_probes_suffix_indirect`), plus fused `adam_step_fused_zero` queued across multi-step Vulkan command buffers.
2. **3D Permutohedral Lattice ($A_3^*$) + 2×32 SiLU MLP Materialized Reparameterization (`permuto_mlp.slang`, `permuto_reparam.py`)**:
   - Inspired by [PBIR-NIE (arXiv:2408.06878)](https://arxiv.org/abs/2408.06878) and PermutoSDF: materializes a compact continuous neural field (`L=8, F=2` permutohedral hash table + `2×32` SiLU MLP) onto the discrete voxel grid (dense or adaptive) before megakernel path tracing, avoiding per-ray MLP evaluation overhead.
   - Persistent 32-thread **Warp-Transposed Register-GEMM** backward kernel with `groupshared` MLP weight caching, bank-conflict-free staging tiles (`15.3 KB`), and native hardware `OpAtomicFAddEXT` (`InterlockedAdd(float)`) — cutting `64³` backward time by `16×` (`16.15 ms -> 1.01 ms`).
   - Continuous coarse-to-fine promotion (`64³ -> 128³`) followed by seamless zero-jump FP32 voxel polish.
3. **Bit-Packed INT2 / INT4 Quantization & Progressive Precision (`quantized_volume.slang`, `quantization.py`)**:
   - Real GPU bit-packed `2×2×2` micro-block volume storage (**7.11×** INT4 / **12.80×** INT2 compression vs FP32) with per-`4³`-block packed `half2` `(min, scale)` consumed directly inside `volume.slang` during delta tracking.
   - Unbiased stochastic-rounded INT4/INT2 gradient compression (`QuantizedGradCompressor`), 4-bit log-spaced FP4 QAT table quantization with master-weight range clamping, and wall-clock `INT2 -> INT4 -> FP32` progressive precision scheduling.
4. **DiffVar-SM (`ENABLE_DIFFVAR`)**:
   - Joint `sigma_t` + RGB `albedo` variance-differentiating Sample Matching fused directly into the indirect probe kernels (`1.90×` gradient variance reduction, verified against finite differences).
5. **Differentiable Volumetric ReSTIR (`ENABLE_RESTIR`)**:
   - Unbiased M-candidate RIS with 4-tap coarse transmittance target PDF + double-buffered world-space 3D spatiotemporal reservoir cache guarded by atomic single-writer per-cell claims (`InterlockedExchange`) for tear-free multi-warp execution on HDR envmaps (`1.31×` variance reduction, `0.9994` gradient cosine).
6. **GPU Persistent MCMC + Correlated Gradient-Domain Loss + 3D Laplacian Preconditioning**:
   - Persistent GPU Kelemen-style Metropolis-Hastings pixel chains with exact Horvitz-Thompson inverse-propensity weighting (concentrating rays on sparse foregrounds and silhouettes), shift-mapped Common Random Numbers image gradient-domain loss, and 3D 6-neighbor Screened-Laplacian voxel preconditioning (`media_tools.slang`).

### 10-Second Benchmark & Ablation (NVIDIA RTX 6000D, Held-Out PSNR)

Measured strictly over a **10.0 s** wall-clock optimization budget (excluding one-time Slang compilation) on two procedural colored clouds (`cloud64`, `cloud128`) and two real SIGGRAPH 2026 HDR envmap scenes (`dust_devil`, `jellyfish`):

| Scene | `baseline` (10s) | `fast_pipe` (10s) | `fast_permuto` (10s) | **`fast10s_full` (10s)** | Gain vs. Baseline | Speedup / Iter | 1.0s PSNR (`fast10s_full` vs. `baseline`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cloud64`** (`64³`, σ+albedo) | 40.77 dB (19.45 ms/it) | 40.49 dB (**1.95 ms/it**) | 43.41 dB (2.49 ms/it) | **43.55 dB** (3.31 ms/it) | **+2.78 dB** | **5.9×** (10.0× pipe) | **37.34 dB** vs. 36.81 dB |
| **`cloud128`** (`128³`, σ+albedo) | 39.48 dB (22.02 ms/it) | 38.49 dB (**2.60 ms/it**) | 43.37 dB (3.95 ms/it) | **43.83 dB** (6.34 ms/it) | **+4.35 dB** | **3.5×** (8.5× pipe) | **37.71 dB** vs. 34.75 dB |
| **`dust_devil`** (`256³` real, 4K HDR) | 23.83 dB (104.25 ms/it) | 26.73 dB (**4.77 ms/it**) | 34.19 dB (7.59 ms/it) | **34.20 dB** (10.18 ms/it) | **+10.37 dB** | **10.2×** (21.9× pipe) | **30.56 dB** vs. 19.47 dB |
| **`jellyfish`** (`320³` mesh, HDR) | 25.44 dB (61.77 ms/it) | 22.11 dB (**4.11 ms/it**) | 25.95 dB (5.64 ms/it) | **26.18 dB** (7.79 ms/it) | **+0.74 dB** | **7.9×** (15.0× pipe) | **22.54 dB** vs. 19.19 dB |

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
pytest                                                        # 115/115 unit, FD, unbiasedness & hardware tests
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
