# SPDX-License-Identifier: Apache-2.0
"""Sample Matching PRB Volumetric Integrator for NVIDIA Falcor2."""

from . import media_tools
from .adaptive import AdaptiveVolume
from .autograd import VolumeAdamOptimizer, make_torch_render_function
from .device import SLANG_DIR, create_device, get_slang_include_paths
from .optim import GPUVolumeOptimizer
from .integrator import (
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    PRBVolpathSMNode,
)
from .scenes import (
    VolumeScene,
    add_look_at_camera,
    make_colored_slab_scene,
    make_mitsuba_pr1939_scene,
    make_multiview_scene,
    make_procedural_cloud_grid,
)
from .volume import (
    MEDIUM_TYPE_ADAPTIVE,
    MEDIUM_TYPE_HETEROGENEOUS,
    MEDIUM_TYPE_HOMOGENEOUS,
    HeterogeneousVolume,
    HomogeneousVolume,
    VolumeBundle,
)

__all__ = [
    "SLANG_DIR",
    "MEDIUM_TYPE_HOMOGENEOUS",
    "MEDIUM_TYPE_HETEROGENEOUS",
    "MEDIUM_TYPE_ADAPTIVE",
    "AdaptiveVolume",
    "media_tools",
    "create_device",
    "get_slang_include_paths",
    "HomogeneousVolume",
    "HeterogeneousVolume",
    "VolumeBundle",
    "VolumeScene",
    "PRBVolpathSMIntegrator",
    "PRBVolpathIntegrator",
    "PRBVolpathSMNode",
    "VolumeAdamOptimizer",
    "GPUVolumeOptimizer",
    "make_torch_render_function",
    "add_look_at_camera",
    "make_mitsuba_pr1939_scene",
    "make_colored_slab_scene",
    "make_procedural_cloud_grid",
    "make_multiview_scene",
]
