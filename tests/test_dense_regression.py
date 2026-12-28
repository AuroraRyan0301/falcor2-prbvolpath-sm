# SPDX-License-Identifier: Apache-2.0
"""Dense-grid regression test against a stored fixed-seed baseline.

`tests/data/dense_baseline.npz` was produced by `tests/_dense_snapshot.py` from the
code before the media-plumbing refactor. Refactors that are meant to be
behaviour-preserving for dense grids must reproduce it up to GPU run-to-run noise
(measured at <= 1.4e-6 of max|baseline| per array; the tolerance is 1e-5).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_TESTS_DIR = Path(__file__).resolve().parent
_BASELINE_PATH = _TESTS_DIR / "data" / "dense_baseline.npz"


def _load_snapshot_module():
    spec = importlib.util.spec_from_file_location("_dense_snapshot", _TESTS_DIR / "_dense_snapshot.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dense_regression(device) -> None:
    with np.load(_BASELINE_PATH) as data:
        baseline = {k: data[k] for k in data.files}

    actual = _load_snapshot_module().compute_snapshot(device)

    assert set(actual) == set(baseline), (
        f"snapshot keys differ: missing={sorted(set(baseline) - set(actual))}, "
        f"extra={sorted(set(actual) - set(baseline))}"
    )

    failures = []
    for key in sorted(baseline):
        base = baseline[key]
        act = np.asarray(actual[key])
        atol = 1e-5 * max(float(np.abs(base).max()), 1e-30)
        try:
            np.testing.assert_allclose(act, base, rtol=0, atol=atol, err_msg=f"key={key}")
        except AssertionError as exc:
            failures.append(f"{key}: {exc}")
    assert not failures, "dense regression mismatch:\n" + "\n\n".join(failures)
