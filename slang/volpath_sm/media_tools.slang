// SPDX-License-Identifier: Apache-2.0
// Maintenance and debug compute kernels for participating media (see docs/adaptive_grid.md).
//
// Maintenance (used by VolumeBundle): node majorant refresh for adaptive brick trees.
// Debug / test: point evaluation, gradient splatting and majorant-segment traversal through the
// same medium_* functions the integrator uses, for any medium type.

import volpath_sm.volume;

/// Leaf nodes in [node_begin, node_begin + node_count): majorant = max(max(brick), 0) * majorant_factor.
/// Empty nodes: 0. Interior nodes are left untouched.
/// majorant_factor = scale * majorant_scale; `brick_offset` is the volume's absolute float index of brick 0.
[shader("compute")]
[numthreads(64, 1, 1)]
void adaptive_update_leaf_majorants(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<AdaptiveNode> nodes,
    StructuredBuffer<float> grid_data,
    uniform uint node_begin,
    uniform uint node_count,
    uniform uint brick_offset,
    uniform uint channels,
    uniform float majorant_factor
)
{
    if (tid.x >= node_count)
        return;
    uint i = node_begin + tid.x;
    AdaptiveNode node = nodes[i];
    uint type = adaptive_node_type(node.info);
    if (type == ADAPTIVE_NODE_INTERIOR)
        return;
    float m = 0.0;
    if (type == ADAPTIVE_NODE_LEAF) {
        uint n = ADAPTIVE_BRICK_VOXELS * channels;
        uint base = brick_offset + adaptive_node_index(node.info) * n;
        float vmax = 0.0;
        for (uint k = 0u; k < n; ++k)
            vmax = max(vmax, grid_data[base + k]);
        m = vmax * majorant_factor;
    }
    nodes[i].majorant = m;
}

/// Interior nodes in [node_begin, node_begin + node_count): majorant = max of their 8 children.
/// Dispatch once per depth level, deepest interior level first.
[shader("compute")]
[numthreads(64, 1, 1)]
void adaptive_update_interior_majorants(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<AdaptiveNode> nodes,
    uniform uint node_begin,
    uniform uint node_count
)
{
    if (tid.x >= node_count)
        return;
    uint i = node_begin + tid.x;
    uint info = nodes[i].info;
    if (adaptive_node_type(info) != ADAPTIVE_NODE_INTERIOR)
        return;
    uint first = adaptive_node_index(info);
    float m = nodes[first].majorant;
    [unroll]
    for (uint k = 1u; k < 8u; ++k)
        m = max(m, nodes[first + k].majorant);
    nodes[i].majorant = m;
}

/// sigma_out[i].xyz = medium_eval_sigma_t(positions[i].xyz) of volume `volume_index` (w = 0).
[shader("compute")]
[numthreads(64, 1, 1)]
void debug_eval_points(
    uint3 tid : SV_DispatchThreadID,
    uniform MediaData media,
    uniform uint volume_index,
    StructuredBuffer<float4> positions,
    RWStructuredBuffer<float4> sigma_out,
    uniform uint count
)
{
    uint i = tid.x;
    if (i >= count)
        return;
    VolumeDesc vol = media.volumes[volume_index];
    sigma_out[i] = float4(medium_eval_sigma_t(media, vol, positions[i].xyz), 0.0);
}

/// medium_accumulate_grad(positions[i].xyz, d_sigma_t[i].xyz, d_sigma_s = 0) into media.grid_grad.
[shader("compute")]
[numthreads(64, 1, 1)]
void debug_accumulate_points(
    uint3 tid : SV_DispatchThreadID,
    uniform MediaData media,
    uniform uint volume_index,
    StructuredBuffer<float4> positions,
    StructuredBuffer<float4> d_sigma_t,
    uniform uint count
)
{
    uint i = tid.x;
    if (i >= count)
        return;
    VolumeDesc vol = media.volumes[volume_index];
    medium_accumulate_grad(media, vol, positions[i].xyz, d_sigma_t[i].xyz, float3(0.0));
}

/// Safety cap on the number of segments counted per ray.
static const uint DEBUG_TRACE_MAX_COUNT = 1u << 16u;

/// Ray i: origin = ray_origin_tmin[i].xyz, t_min = .w, dir = ray_dir_tmax[i].xyz, t_max = .w.
/// Writes up to `max_segments` segments (t0, t1, kappa, 0) to segments[i * max_segments + k] and
/// the total yielded count (possibly > max_segments) to segment_counts[i].
[shader("compute")]
[numthreads(64, 1, 1)]
void debug_trace_segments(
    uint3 tid : SV_DispatchThreadID,
    uniform MediaData media,
    uniform uint volume_index,
    StructuredBuffer<float4> ray_origin_tmin,
    StructuredBuffer<float4> ray_dir_tmax,
    RWStructuredBuffer<float4> segments,
    RWStructuredBuffer<uint> segment_counts,
    uniform uint count,
    uniform uint max_segments
)
{
    uint i = tid.x;
    if (i >= count)
        return;
    VolumeDesc vol = media.volumes[volume_index];
    float4 ot = ray_origin_tmin[i];
    float4 dt = ray_dir_tmax[i];
    MajorantIterator it = MajorantIterator(media, vol, ot.xyz, dt.xyz, ot.w, dt.w);
    MajorantSegment seg;
    uint n = 0u;
    while (n < DEBUG_TRACE_MAX_COUNT && it.next(seg)) {
        if (n < max_segments)
            segments[i * max_segments + n] = float4(seg.t0, seg.t1, seg.kappa, 0.0);
        ++n;
    }
    segment_counts[i] = n;
}
