# SPDX-License-Identifier: Apache-2.0
"""Shared pytest fixtures."""

from __future__ import annotations

import pytest
import slangpy as spy

from falcor2_volpath_sm import create_device


@pytest.fixture(scope="module")
def device() -> spy.Device:
    return create_device()
