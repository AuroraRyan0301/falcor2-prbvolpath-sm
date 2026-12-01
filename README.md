# falcor2-prbvolpath-sm

**Sample Matching for Joint Extinction Gradient Estimation in Differentiable Volume Rendering**, ported from [Mitsuba 3 PR #1939 (`prbvolpath_sm`)](https://github.com/mitsuba-renderer/mitsuba3/pull/1939) to [NVIDIA Falcor2](https://github.com/NVlabs/falcor2) / SlangPy.

> Ruihan Yu, Yu-Chen Wang, Jingwang Ling, Feng Xu, Shuang Zhao.  
> **Sample Matching for Joint Extinction Gradient Estimation in Differentiable Volume Rendering.**  
> *ACM Transactions on Graphics* 45(4), SIGGRAPH 2026.  
> [paper](https://auroraryan0301.github.io/samplematching/static/papers/sample_matching_paper.pdf) · [supplementary](https://auroraryan0301.github.io/samplematching/static/papers/sample_matching_supplementary.pdf) · [project page](https://auroraryan0301.github.io/samplematching/) · [doi:10.1145/3811329](https://doi.org/10.1145/3811329)

## Overview

Differentiating volumetric light transport with respect to extinction $\sigma_t$ yields two opposite-sign terms: denser media scatter more light toward the camera ($+\partial \sigma_s \cdot L_i$), while simultaneously attenuating light passing through ($-\partial \sigma_t \cdot L$). Standard differential delta tracking (`prbvolpath`) evaluates these terms at uncorrelated real- and null-collision vertices, leaving their negative correlation unused and causing high variance (and $1/\sigma_t$ blowup in thin voxels).

**Sample Matching (`prbvolpath_sm`)** evaluates both terms at the exact same probe points along each completed volumetric path segment, dramatically reducing extinction gradient variance while remaining strictly unbiased.

### Key Features in this Falcor2 Port

- **Native Falcor2 / SlangPy GPU architecture**:
  - Integrates directly with `falcor2.Scene`, `falcor2.Camera`, `falcor2.PowerLightSampler`, `falcor2.render` (`HenyeyGreensteinPhaseFunction`, `RayQuery` hardware TLAS traversal, `StandardMaterial`, `ConstantLight`, `DistantLight`, `EnvMapLight`, area lights), and `falcor2.RenderNode`.
- **Two-kernel adjoint pass** (mirroring Mitsuba PR #1939):
  - **Kernel 1 (`adjoint_replay_sm`)**: Replays the primal volumetric path, differentiates shadow-ray ratio-tracking transmittance, and writes completed segment records with weighted reservoir sampling.
  - **Kernel 2 (`adjoint_probes_sm`)**: Consumes segment records, places `gradient_samples_per_segment` matched probe samples along each segment (direct + suffix indirect on the first probe, direct on the rest), and splats joint transmittance and in-scattering voxel gradients atomically into 3D grids.
- **All complexity regimes & baseline included**:
  - `PRBVolpathSMIntegrator.quad(...)` (`segment_slots = max_depth + 1`, default)
  - `PRBVolpathSMIntegrator.linear(...)` (`segment_slots = 1`, weighted reservoir sampling)
  - `PRBVolpathIntegrator(...)` (standard differential delta tracking PRB baseline for apples-to-apples unbiasedness & variance comparisons)
- **Full medium & scene support**:
  - 1-channel achromatic and 3-channel chromatic RGB heterogeneous 3D voxel grids (trilinear interpolation + exact adjoint trilinear splatting)
  - Homogeneous RGB participating media & multi-medium coexistence
  - Opaque/reflective/emissive Falcor2 surfaces inside and outside volumes (hardware inline `RayQuery`)
  - Isotropic and anisotropic Henyey-Greenstein phase functions
  - Optional PyTorch `torch.autograd.Function` bridge (`make_torch_render_function()`) and `VolumeAdamOptimizer`

## Project Layout

```text
falcor2-prbvolpath-sm/
├── slang/volpath_sm/
│   ├── volume.slang             # Homogeneous/heterogeneous volumes, AABB, trilinear eval & atomic adjoint splat
│   ├── segment_record.slang     # 80-byte aligned SegmentRecord between Kernel 1 and Kernel 2
│   └── prbvolpath_sm.slang      # primal_pass, adjoint_replay_sm, adjoint_probes_sm, adjoint_replay_prb
├── falcor2_volpath_sm/
│   ├── device.py                # Falcor2 device setup with volpath_sm Slang include paths
│   ├── volume.py                # HomogeneousVolume, HeterogeneousVolume, VolumeBundle GPU manager
│   ├── integrator.py            # PRBVolpathSMIntegrator, PRBVolpathIntegrator, PRBVolpathSMNode
│   ├── scenes.py                # Mitsuba PR #1939 test scenes & multi-view cloud scenes
│   └── autograd.py              # VolumeAdamOptimizer & optional PyTorch autograd bridge
├── examples/
│   ├── render_volume.py         # Headless primal rendering via PRBVolpathSMNode
│   ├── variance_benchmark.py    # Finite-difference & variance benchmark (prb vs sm_linear vs sm_quad)
│   └── optimize_volume.py       # Multi-view inverse cloud reconstruction benchmark
└── tests/
    └── test_prbvolpath_sm.py    # Full pytest verification suite ported from Mitsuba PR #1939
```

## Installation

1. Build and install [NVlabs/falcor2](https://github.com/NVlabs/falcor2) in your Python environment (`setup.sh` / `setup.bat`).
2. Install this package in editable mode:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
from falcor2_volpath_sm import (
    PRBVolpathSMIntegrator,
    create_device,
    make_mitsuba_pr1939_scene,
)

device = create_device()
grid = np.random.default_rng(0).uniform(0.4, 1.6, size=(8, 8, 8, 1)).astype(np.float32)
vscene = make_mitsuba_pr1939_scene(device, grid, width=64, height=64)

# Default quadratic sample matching (segment_slots = max_depth + 1)
integrator = PRBVolpathSMIntegrator.quad(
    device, max_depth=6, gradient_samples_per_segment=4
)
# Or linear complexity via weighted reservoir sampling (segment_slots = 1):
# integrator = PRBVolpathSMIntegrator.linear(device, max_depth=6)

img = integrator.render(vscene.scene, vscene.camera, vscene.volumes, spp=64, seed=0)

dL_dimg = np.full_like(img, 1.0 / img.size)
integrator.render_backward(
    vscene.scene, vscene.camera, vscene.volumes, dL_dimg, spp=64, seed=100
)
sigma_t_grad = vscene.volumes.read_grad(0)
```

## Running Tests & Benchmarks

```bash
# Run the full test suite (primal parity, 1ch/3ch unbiasedness, central FD, HG phase, variance reduction, inverse optimization)
pytest

# Gradient variance & central finite-difference benchmark
python examples/variance_benchmark.py

# Multi-view inverse volume reconstruction comparison
python examples/optimize_volume.py

# Headless primal render via Falcor2 RenderNode
python examples/render_volume.py --output output/cloud_primal.png
```

## Verification & Benchmarks

Verified on **NVIDIA RTX 6000D** (`DeviceType.vulkan`, Falcor2 + SlangPy):

- **Test suite**: All 17 pytest tests in `tests/test_prbvolpath_sm.py` pass (`17 passed in 23.72s`), covering:
  - Primal equivalence against `prbvolpath`
  - Unbiasedness of 1-channel and 3-channel RGB extinction gradients (`prbvolpath_sm`, `sm_1probe`, `prbvolpath_sm_linear`, `prbvolpath_sm_quad`)
  - Central finite-difference verification on thin-voxel 1-channel grids, 3-channel RGB grids, and anisotropic Henyey-Greenstein ($g = 0.6$) media
  - Multi-medium coexistence (colored homogeneous slab + unseen heterogeneous cube vs analytical Beer-Lambert)
  - Variance reduction over `prbvolpath`, multi-view inverse optimization convergence, and Falcor2 `PRBVolpathSMNode` API

### Gradient Variance & Finite-Difference Benchmark (`examples/variance_benchmark.py`)

Scene: $8^3$ thin-voxel heterogeneous cube with embedded diffuse sphere (`32x32`, `32 spp`, `max_depth=6`, `32` seeds).  
Central finite-difference reference (sum of voxel gradients): `-2.314202e-01 ± 5.49e-04`.

| Integrator | Mean Grad Sum | Voxel Variance | Relative Variance | Time / seed |
|---|---:|---:|---:|---:|
| `prbvolpath` | `-2.306494e-01` | `5.4132e-08` | `1.000x` | `3.89 ms` |
| `prbvolpath_sm_linear` | `-2.316048e-01` | `1.3974e-08` | **`0.258x`** | `4.64 ms` |
| `prbvolpath_sm_quad` | `-2.312141e-01` | `7.1373e-09` | **`0.132x`** | `9.07 ms` |

### Multi-View Inverse Cloud Reconstruction (`examples/optimize_volume.py`)

Scene: $16^3$ heterogeneous cloud, 6 training views + 1 held-out view (`48x48`, `8 spp`, `80` Adam iterations, `max_depth=6`).

| Integrator | Held-out View PSNR (256 spp) | Optimization Time |
|---|---:|---:|
| `prbvolpath` | `38.50 dB` | `1.64 s` |
| `prbvolpath_sm_linear` | **`45.15 dB`** | `1.92 s` |
| `prbvolpath_sm_quad` | **`45.61 dB`** | `1.67 s` |

## Citation

```bibtex
@article{Yu2026SampleMatching,
    author = {Yu, Ruihan and Wang, Yu-Chen and Ling, Jingwang and Xu, Feng and Zhao, Shuang},
    title = {Sample Matching for Joint Extinction Gradient Estimation in Differentiable Volume Rendering},
    journal = {ACM Transactions on Graphics (Proceedings of SIGGRAPH)},
    volume = {45},
    number = {4},
    year = {2026},
    doi = {10.1145/3811329}
}
```
