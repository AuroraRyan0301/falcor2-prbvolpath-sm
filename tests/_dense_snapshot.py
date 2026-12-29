# SPDX-License-Identifier: Apache-2.0
"""Fixed-seed snapshot of dense-grid renders and gradients.

Used as a regression baseline so refactors of the shader/media plumbing can be
checked to leave dense-grid behaviour unchanged. Regenerate the stored baseline with

    python tests/_dense_snapshot.py tests/data/dense_baseline.npz

only when a change is *meant* to alter dense-grid results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from falcor2_volpath_sm import (
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    create_device,
    make_colored_slab_scene,
    make_mitsuba_pr1939_scene,
)


def _grid(channels: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    g = rng.uniform(0.4, 1.6, size=(4, 4, 4, channels)).astype(np.float32)
    if channels == 3:
        g[..., 1] *= 0.6
        g[..., 2] *= 1.4
    return g


def compute_snapshot(device) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    integrators = {
        "quad": PRBVolpathSMIntegrator.quad(device, max_depth=4),
        "linear": PRBVolpathSMIntegrator.linear(device, max_depth=4),
        "prb": PRBVolpathIntegrator(device, max_depth=4),
    }

    for ch in (1, 3):
        anis = 0.0 if ch == 1 else 0.6
        vs = make_mitsuba_pr1939_scene(device, _grid(ch), anisotropy=anis)
        h, w = int(vs.camera.height), int(vs.camera.width)
        dL = np.full((h, w, 3), 1.0 / float(h * w * 3), dtype=np.float32)
        for name, integ in integrators.items():
            out[f"pr1939_c{ch}_{name}_primal"] = integ.render(vs.scene, vs.camera, vs.volumes, spp=32, seed=3)
            integ.render_backward(
                vs.scene, vs.camera, vs.volumes, dL, spp=32, seed=100, alt_seed=200, zero_grad=True
            )
            out[f"pr1939_c{ch}_{name}_grad"] = vs.volumes.read_grad(0)

    slab = make_colored_slab_scene(device)
    for name, integ in integrators.items():
        out[f"slab_{name}_primal"] = integ.render(
            slab.scene, slab.camera, slab.volumes, spp=64, seed=5, is_orthographic=True
        )
    return out


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/data/dense_baseline.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    snap = compute_snapshot(create_device())
    np.savez_compressed(path, **snap)
    print(f"wrote {len(snap)} arrays to {path}")
