# SPDX-License-Identifier: Apache-2.0
"""Device creation helpers with Falcor2 and volpath_sm Slang include paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import falcor2 as f2
import slangpy as spy


SLANG_DIR = Path(__file__).resolve().parent.parent / "slang"


def get_slang_include_paths() -> list[str]:
    """Return Slang include paths combining Falcor2's shaders and `volpath_sm`."""
    return [str(SLANG_DIR), *f2.get_slang_include_paths()]


def create_device(
    device_type: spy.DeviceType = spy.DeviceType.vulkan,
    enable_debug_layers: bool = False,
    extra_include_paths: list[str] | None = None,
    **kwargs: Any,
) -> spy.Device:
    """Create a Falcor2 device configured to compile `volpath_sm` Slang modules.

    Defaults to Vulkan so inline hardware ray queries (`RayQuery`) work across
    compute shaders on Linux and Windows GPUs.
    """
    include_paths = [str(SLANG_DIR)]
    if extra_include_paths:
        include_paths.extend(extra_include_paths)

    desc: dict[str, Any] = {
        "type": device_type,
        "enable_debug_layers": enable_debug_layers,
        "compiler_options": {
            "include_paths": include_paths,
        },
    }
    desc.update(kwargs)
    return f2.create_device(desc)
