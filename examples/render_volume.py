# SPDX-License-Identifier: Apache-2.0
"""Headless volumetric rendering demo using Falcor2 + PRBVolpathSMNode."""

from __future__ import annotations

import argparse
from pathlib import Path

import falcor2 as f2

from falcor2_volpath_sm import (
    PRBVolpathSMNode,
    create_device,
    make_multiview_scene,
    make_procedural_cloud_grid,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a heterogeneous 3D cloud volume in Falcor2.")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--spp", type=int, default=128)
    parser.add_argument("--resolution", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("output/cloud_primal.png"))
    args = parser.parse_args()

    device = create_device()
    grid = make_procedural_cloud_grid(resolution=args.resolution, channels=1)
    scene, cameras, volumes = make_multiview_scene(
        device, grid, num_views=1, width=args.width, height=args.height
    )

    node = PRBVolpathSMNode.create(device, max_depth=8)
    image_tensor = node(scene, cameras[0], volumes, sample_count=args.spp, seed=42)
    f2.save_image(image_tensor, args.output)
    print(f"Saved {args.output} ({args.width}x{args.height}, {args.spp} spp)")


if __name__ == "__main__":
    main()
