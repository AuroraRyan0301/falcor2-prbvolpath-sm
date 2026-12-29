# SPDX-License-Identifier: Apache-2.0
"""Gradient-statistics helpers shared by the statistical test modules."""

from __future__ import annotations

from typing import Callable

import numpy as np


def channel_gradient_sums(
    integrator,
    vscene,
    n_seeds: int,
    spp: int,
    reduce: Callable[[np.ndarray], np.ndarray] | None = None,
    field: str = "sigma_t",
) -> np.ndarray:
    """Compute sum of voxel extinction gradients per channel for `n_seeds` seeds.

    Matches `channel_gradient_sums` in Mitsuba PR #1939:
    loss = mean(img)  =>  dL/d(img[y, x, c]) = 1 / (H * W * 3).

    `reduce(grad)` maps one seed's gradient array (as returned by `read_grad(0)`) to the
    vector of statistics to collect; the default is the per-channel sum. `field="albedo"`
    collects the albedo gradient instead of the extinction gradient.
    """
    h, w = int(vscene.camera.height), int(vscene.camera.width)
    dL_dimg = np.full((h, w, 3), 1.0 / float(h * w * 3), dtype=np.float32)
    channels = vscene.volumes.volumes[0].channels if field == "sigma_t" else 3

    vals = []
    for s in range(n_seeds):
        integrator.render_backward(
            scene=vscene.scene,
            camera=vscene.camera,
            volumes=vscene.volumes,
            image_grad=dL_dimg,
            spp=spp,
            seed=1000 + s,
            alt_seed=20000 + s,
            is_orthographic=vscene.is_orthographic,
            zero_grad=True,
        )
        grad = vscene.volumes.read_grad(0, field)
        assert np.isfinite(grad).all(), "non-finite gradients encountered"
        if reduce is None:
            vals.append(grad.reshape(-1, channels).sum(axis=0))
        else:
            vals.append(np.asarray(reduce(grad), dtype=np.float64).reshape(-1))
    return np.asarray(vals, dtype=np.float64)


def assert_gradients_agree(v_ref: np.ndarray, v_sm: np.ndarray, label: str) -> None:
    """Per channel, the two sample means must agree within 4 standard errors."""
    n_seeds = v_ref.shape[0]
    for c in range(v_ref.shape[1]):
        m_ref = float(v_ref[:, c].mean())
        m_sm = float(v_sm[:, c].mean())
        se = float(((v_ref[:, c].var() + v_sm[:, c].var()) / n_seeds) ** 0.5)
        assert abs(m_sm - m_ref) < 4.0 * se, (
            f"gradient mismatch in channel {c}: sm={m_sm:.4e} ref={m_ref:.4e} "
            f"se={se:.1e} ({label})"
        )
