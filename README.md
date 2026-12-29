# falcor2-prbvolpath-sm

**Falcor2 / SlangPy implementation of Sample Matching (`prbvolpath_sm`)** — ported from [Mitsuba 3 PR #1939](https://github.com/mitsuba-renderer/mitsuba3/pull/1939) ([SIGGRAPH 2026](https://auroraryan0301.github.io/samplematching/)).

![Inverse Volume Reconstruction on Falcor2](assets/teaser.png)

## Speed & Variance vs. Mitsuba 3

Measured on **NVIDIA RTX 6000D** (identical scene, steady-state 2-seed forward + backward step):

![Speed and Variance Benchmark](assets/benchmark.png)

| Scale | Integrator | Mitsuba 3 (`cuda_ad_rgb`) | Falcor2 (`Vulkan`) | Speedup |
|---|---|---:|---:|---:|
| Small (32×32, 32 spp, 8³) | `prbvolpath_sm_linear` / `quad` | 43.5 ms / 44.0 ms | **6.0 ms** / **11.1 ms** | **7.3× / 4.0×** |
| Medium (128×128, 32 spp, 32³) | `prbvolpath_sm_linear` / `quad` | 60.4 ms / 62.1 ms | **10.2 ms** / **12.8 ms** | **5.9× / 4.9×** |
| Large (256×256, 32 spp, 64³) | `prbvolpath_sm_linear` / `quad` | 129.8 ms / 150.8 ms | **22.6 ms** / **38.0 ms** | **5.7× / 4.0×** |

## Key Differences vs. Mitsuba 3 PR #1939

- **Static Slang compute pipeline**: Compiles `primal_pass → adjoint_replay_sm → adjoint_probes_sm` once and submits them in a single Vulkan command buffer, avoiding per-iteration Dr.Jit graph tracing and AD tape overhead.
- **Inline hardware `RayQuery`**: Uses Vulkan compute `RayQuery` against `falcor2.Scene` (`g_scene.tlas`) instead of OptiX continuation ray tracing, avoiding per-trace live-state spills.
- **Analytic AABB medium boundaries**: Medium entry/exit uses register-only slab AABB intersection rather than `null`-BSDF triangle box intersections, while interior/exterior opaque surfaces still use hardware RT.
- **Fused trilinear adjoint splatting**: Extinction gradients (both 1-channel and 3-channel RGB) are splatted directly inside the probe and shadow kernels via lock-free `InterlockedCompareExchange` atomics without intermediate AD buffers.

## Quick Start

Requires [NVlabs/falcor2](https://github.com/NVlabs/falcor2) installed in your Python environment:

```bash
pip install -e ".[dev]"
pytest                              # 17/17 unbiasedness, FD & variance tests
python examples/variance_benchmark.py
python examples/optimize_volume.py
```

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
