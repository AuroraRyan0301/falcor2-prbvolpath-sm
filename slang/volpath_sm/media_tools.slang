// SPDX-License-Identifier: Apache-2.0
// Maintenance and debug compute kernels for participating media (see docs/adaptive_grid.md).
//
// Maintenance (used by VolumeBundle): node majorant refresh for adaptive brick trees.
// Optimization (used by GPUVolumeOptimizer / VolumeBundle.refresh_majorants): in-place Adam step
// and dense-grid majorant reduction.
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

// ---------------------------------------------------------------------------------------------
// Phase 2: GPU optimization on a fixed tree (docs/adaptive_grid.md, "Phase 2 contract").
// Parameters (grid_data), gradients (grid_grad) and Adam moments share one float layout.
// ---------------------------------------------------------------------------------------------

/// Byte size of one packed VolumeDesc and byte offset of its `majorant` field
/// (keep in sync with _VOLUME_DESC_STRUCT in falcor2_volpath_sm/volume.py).
static const uint VOLUME_DESC_BYTES = 96u;
static const uint VOLUME_DESC_MAJORANT_OFFSET = 44u;
/// Threads per group of the 1D maintenance kernels below.
static const uint MEDIA_TOOLS_GROUP_SIZE = 64u;

/// One Adam step on elements [begin, begin + count) of params / grads / moment1 / moment2
/// (same index in all four buffers). Float32 mirror of VolumeAdamOptimizer.step (autograd.py):
///   g = isfinite(grad) ? grad : 0
///   m = beta1 * m + (1 - beta1) * g;  v = beta2 * v + (1 - beta2) * g * g
///   p = clamp(p - lr * (m / bias_correction1) / (sqrt(v / bias_correction2) + eps), min_value, max_value)
/// bias_correction_k = 1 - beta_k^t is precomputed by the caller. Gradients are not cleared.
/// beta1 / beta2 are doubles so that (1 - beta_k) is formed in double precision and then rounded,
/// as NumPy does with the Python-float betas: from a float32 beta2 = 0.999, 1 - beta2 would be
/// off by 1.3e-5 relative. Pass Python floats (or float64).
[shader("compute")]
[numthreads(64, 1, 1)]
void adam_step(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<float> params,
    RWByteAddressBuffer grads,
    RWStructuredBuffer<float> moment1,
    RWStructuredBuffer<float> moment2,
    uniform uint begin,
    uniform uint count,
    uniform float lr,
    uniform double beta1,
    uniform double beta2,
    uniform float eps,
    uniform float bias_correction1,
    uniform float bias_correction2,
    uniform float min_value,
    uniform float max_value
)
{
    if (tid.x >= count)
        return;
    uint i = begin + tid.x;
    float g = asfloat(grads.Load(i * 4u));
    if (!isfinite(g))
        g = 0.0;
    float b1 = float(beta1);
    float b2 = float(beta2);
    float one_minus_b1 = float(1.0l - beta1);
    float one_minus_b2 = float(1.0l - beta2);
    // `precise` keeps the NumPy operation order (no FMA contraction).
    precise float m = b1 * moment1[i] + one_minus_b1 * g;
    precise float v = b2 * moment2[i] + one_minus_b2 * (g * g);
    moment1[i] = m;
    moment2[i] = v;
    precise float m_hat = m / bias_correction1;
    precise float v_hat = v / bias_correction2;
    precise float p = params[i] - (lr * m_hat) / (sqrt(v_hat) + eps);
    params[i] = clamp(p, min_value, max_value);
}

groupshared uint gs_dense_reduce_max;

/// Atomic max of asuint(max(x, 0)) over grid_data[begin, begin + count) into 32-bit word `slot`
/// of scratch. Non-negative floats order like their bit patterns, so a uint atomic max is exact
/// (float atomic max is not available on all GPUs). NaN and negative values count as 0.
/// The caller zeroes the scratch word first. One element per thread; the group reduces through
/// wave ops and groupshared memory and issues at most one global atomic, only when its maximum
/// exceeds the current value.
[shader("compute")]
[numthreads(64, 1, 1)]
void dense_reduce_max(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<float> grid_data,
    RWByteAddressBuffer scratch,
    uniform uint slot,
    uniform uint begin,
    uniform uint count
)
{
    // 1D dispatch with numthreads(64, 1, 1): the group-local index is tid.x % 64.
    uint local = tid.x % MEDIA_TOOLS_GROUP_SIZE;
    uint bits = 0u;
    if (tid.x < count) {
        float x = grid_data[begin + tid.x];
        if (x > 0.0) // false for NaN, -0.0 and negatives
            bits = asuint(x);
    }
    if (local == 0u)
        gs_dense_reduce_max = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint wave_max = WaveActiveMax(bits);
    if (WaveIsFirstLane() && wave_max != 0u) {
        uint unused;
        InterlockedMax(gs_dense_reduce_max, wave_max, unused);
    }
    GroupMemoryBarrierWithGroupSync();
    if (local == 0u) {
        uint group_max = gs_dense_reduce_max;
        uint addr = slot * 4u;
        // Plain load first: most groups cannot raise the maximum and skip the atomic.
        if (group_max > scratch.Load(addr)) {
            uint unused;
            scratch.InterlockedMax(addr, group_max, unused);
        }
    }
}

/// One thread: VolumeDesc[volume_index].majorant = max(asfloat(scratch word slot) * factor,
/// min_majorant), with factor = scale * majorant_scale. Reproduces
/// HeterogeneousVolume.compute_majorant(); no other descriptor bytes are written.
[shader("compute")]
[numthreads(64, 1, 1)]
void dense_write_majorant(
    uint3 tid : SV_DispatchThreadID,
    RWByteAddressBuffer volume_descs,
    RWByteAddressBuffer scratch,
    uniform uint slot,
    uniform uint volume_index,
    uniform float factor,
    uniform float min_majorant
)
{
    if (tid.x != 0u)
        return;
    float vmax = asfloat(scratch.Load(slot * 4u));
    float majorant = max(vmax * factor, min_majorant);
    volume_descs.Store(volume_index * VOLUME_DESC_BYTES + VOLUME_DESC_MAJORANT_OFFSET, asuint(majorant));
}
