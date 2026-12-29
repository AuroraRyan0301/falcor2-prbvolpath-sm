# SPDX-License-Identifier: Apache-2.0
"""Sample Matching PRB Volumetric Integrator for NVIDIA Falcor2."""

from . import media_tools, mitsuba_io
from .adaptive import AdaptiveVolume
from .autograd import VolumeAdamOptimizer, make_torch_render_function
from .device import SLANG_DIR, create_device, get_slang_include_paths
from .optim import GPUVolumeOptimizer
from .fast10s_engine import Fast10sConfig, FastVolpath10s
from .fast_trainer import FastTrainerConfig, FastVolpathTrainer, compute_aabb_active_pixels
from .permuto_reparam import PermutoMLPReparam, PermutoReparamConfig
from .profiler import GPUProfiler, ProfileSummary
from .quantization import (
    PrecisionStage,
    ProgressivePrecisionSchedule,
    QuantizedGradCompressor,
    QuantizedVolumeCache,
)
from .topology import (
    BrickStatsTracker,
    TopologyPolicy,
    adapt_topology,
    compact,
)
from .integrator import (
    PRBVolpathIntegrator,
    PRBVolpathSMIntegrator,
    PRBVolpathSMNode,
)
from .resample import upsample_dense_volume, zoom_linear
from .scenes import (
    AstronautScene,
    VolumeScene,
    add_look_at_camera,
    MitsubaScene,
    astronaut_integrator,
    load_astronaut_asset,
    load_dust_devil_asset,
    load_ground_truth,
    load_scene_asset,
    make_astronaut_scene,
    make_dust_devil_scene,
    make_mitsuba_scene,
    mitsuba_scene_integrator,
    scene_views,
    make_colored_slab_scene,
    make_mitsuba_pr1939_scene,
    make_multiview_scene,
    make_procedural_cloud_albedo,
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
    "mitsuba_io",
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
    "GPUProfiler",
    "ProfileSummary",
    "FastTrainerConfig",
    "FastVolpathTrainer",
    "compute_aabb_active_pixels",
    "PermutoReparamConfig",
    "PermutoMLPReparam",
    "PrecisionStage",
    "ProgressivePrecisionSchedule",
    "QuantizedVolumeCache",
    "QuantizedGradCompressor",
    "Fast10sConfig",
    "FastVolpath10s",
    "make_torch_render_function",
    "add_look_at_camera",
    "make_mitsuba_pr1939_scene",
    "make_colored_slab_scene",
    "make_procedural_cloud_grid",
    "make_procedural_cloud_albedo",
    "make_multiview_scene",
    "TopologyPolicy",
    "BrickStatsTracker",
    "adapt_topology",
    "compact",
    "AstronautScene",
    "make_astronaut_scene",
    "MitsubaScene",
    "make_mitsuba_scene",
    "make_dust_devil_scene",
    "load_scene_asset",
    "load_dust_devil_asset",
    "load_ground_truth",
    "scene_views",
    "mitsuba_scene_integrator",
    "astronaut_integrator",
    "load_astronaut_asset",
    "upsample_dense_volume",
    "zoom_linear",
]
