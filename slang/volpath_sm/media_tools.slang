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

/// albedo_out[i].xyz = albedo of volume `volume_index` at positions[i].xyz (w = 0), from
/// medium_eval_sigma_t_albedo: the albedo grid if the volume has one, else the constant albedo.
[shader("compute")]
[numthreads(64, 1, 1)]
void debug_eval_albedo_points(
    uint3 tid : SV_DispatchThreadID,
    uniform MediaData media,
    uniform uint volume_index,
    StructuredBuffer<float4> positions,
    RWStructuredBuffer<float4> albedo_out,
    uniform uint count
)
{
    uint i = tid.x;
    if (i >= count)
        return;
    VolumeDesc vol = media.volumes[volume_index];
    albedo_out[i] = float4(medium_eval_albedo(media, vol, positions[i].xyz), 0.0);
}

/// medium_accumulate_grad(positions[i].xyz, d_sigma_t[i].xyz, d_sigma_s[i].xyz) into
/// media.grid_grad and (for volumes with an albedo grid) media.albedo_grad.
[shader("compute")]
[numthreads(64, 1, 1)]
void debug_accumulate_points_full(
    uint3 tid : SV_DispatchThreadID,
    uniform MediaData media,
    uniform uint volume_index,
    StructuredBuffer<float4> positions,
    StructuredBuffer<float4> d_sigma_t,
    StructuredBuffer<float4> d_sigma_s,
    uniform uint count
)
{
    uint i = tid.x;
    if (i >= count)
        return;
    VolumeDesc vol = media.volumes[volume_index];
    medium_accumulate_grad(media, vol, positions[i].xyz, d_sigma_t[i].xyz, d_sigma_s[i].xyz);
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
// GPU optimization (docs/adaptive_grid.md, "GPU optimization").
// Parameters (grid_data), gradients (grid_grad) and Adam moments share one float layout.
// ---------------------------------------------------------------------------------------------

/// Byte size of one packed VolumeDesc and byte offset of its `majorant` field
/// (keep in sync with _VOLUME_DESC_STRUCT in falcor2_volpath_sm/volume.py).
static const uint VOLUME_DESC_BYTES = 112u;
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


/// Dense majorant cell grid (docs/adaptive_grid.md, "Majorants and traversal"); one thread per cell,
/// dispatch thread_count = cell_count = C.x * C.y * C.z with C = cell_dims = ceil(grid_dims / F).
/// Cell i = (cx * C.y + cy) * C.z + cz (z fastest):
///   majorant_grid[cell_offset + i] = max(0, max over channels and voxels v with
///       v_a in [max(c_a F - 1, 0), min((c_a + 1) F, n_a - 1)] of grid_data[...]) * majorant_factor
/// with grid_data voxel (x, y, z, ch) at grid_offset + ((x * n_y + y) * n_z + z) * channels + ch and
/// majorant_factor = float32(scale * majorant_scale). NaN and negative values count as 0; no
/// min_majorant floor (zero cells are skipped by the iterator). One float32 multiply, so the NumPy
/// reference (dense_majorant_grid_reference) matches exactly.
[shader("compute")]
[numthreads(64, 1, 1)]
void dense_update_majorant_grid(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<float> grid_data,
    RWStructuredBuffer<float> majorant_grid,
    uniform uint grid_offset,
    uniform uint3 grid_dims,
    uniform uint channels,
    uniform uint cell_factor,
    uniform uint3 cell_dims,
    uniform uint cell_offset,
    uniform uint cell_count,
    uniform float majorant_factor
)
{
    uint i = tid.x;
    if (i >= cell_count)
        return;
    uint3 c;
    c.z = i % cell_dims.z;
    uint rest = i / cell_dims.z;
    c.y = rest % cell_dims.y;
    c.x = rest / cell_dims.y;
    uint3 lo = c * cell_factor;
    lo = uint3(max(int3(lo) - int3(1), int3(0)));
    uint3 hi = min((c + uint3(1u)) * cell_factor, grid_dims - uint3(1u));
    float m = 0.0;
    for (uint x = lo.x; x <= hi.x; ++x) {
        for (uint y = lo.y; y <= hi.y; ++y) {
            uint row = grid_offset + ((x * grid_dims.y + y) * grid_dims.z + lo.z) * channels;
            uint n = (hi.z - lo.z + 1u) * channels;
            for (uint k = 0u; k < n; ++k) {
                float v = grid_data[row + k];
                if (v > m) // false for NaN
                    m = v;
            }
        }
    }
    majorant_grid[cell_offset + i] = m * majorant_factor;
}

// ---------------------------------------------------------------------------------------------
// Per-brick statistics for refinement (docs/adaptive_grid.md, "Adaptivity").
// ---------------------------------------------------------------------------------------------

/// Threads per brick of adaptive_brick_stats (one workgroup per brick).
static const uint BRICK_STATS_GROUP_SIZE = 64u;
/// Per-thread partials: (min sigma, max sigma, sum sigma, sum g_sigma^2) and
/// (min albedo, max albedo, sum g_albedo^2, unused).
groupshared float4 gs_brick_sigma[64];
groupshared float4 gs_brick_albedo[64];

/// Squared gradient element; non-finite values count as 0 (as in adam_step).
float brick_stats_grad_sq(RWByteAddressBuffer grad, uint float_index)
{
    float g = asfloat(grad.Load(float_index * 4u));
    return isfinite(g) ? g * g : 0.0;
}

/// Statistics of bricks [0, n_bricks) of one adaptive volume. Dispatch thread_count = n_bricks * 64;
/// workgroup b handles brick b. Sigma brick b: channels * 512 floats at brick_offset + b * 512 * channels
/// in grid_data / grid_grad. Albedo brick b (has_albedo != 0): 1536 floats at albedo_offset + b * 1536
/// in albedo_data / albedo_grad (not read when has_albedo == 0, so 1-float dummies are fine).
///   stats[2b]     = (min raw sigma, max raw sigma, mean raw sigma, albedo max - min)
///                   (raw = unscaled, over all voxels and channels; albedo range 0 without albedo)
///   stats[2b + 1] = (ema_g_sigma, ema_g_albedo, g_sigma, g_albedo)
///                   g_* = L2 norm of the brick's current gradient (non-finite elements count as 0;
///                   g_albedo = 0 without albedo), ema = ema_beta * ema + (1 - ema_beta) * g.
///                   If the stored ema_g_sigma is < 0 (reset sentinel) or NaN, both EMAs restart at g.
/// Gradients are not cleared.
[shader("compute")]
[numthreads(64, 1, 1)]
void adaptive_brick_stats(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<float> grid_data,
    RWByteAddressBuffer grid_grad,
    StructuredBuffer<float> albedo_data,
    RWByteAddressBuffer albedo_grad,
    RWStructuredBuffer<float4> stats,
    uniform uint brick_offset,
    uniform uint albedo_offset,
    uniform uint n_bricks,
    uniform uint channels,
    uniform uint has_albedo,
    uniform float ema_beta
)
{
    // 1D dispatch with numthreads(64, 1, 1): brick = group index, local = index in the group.
    uint b = tid.x / BRICK_STATS_GROUP_SIZE;
    uint local = tid.x % BRICK_STATS_GROUP_SIZE;
    if (b >= n_bricks)
        return; // uniform across the group

    const float BIG = 3.402823466e38;
    uint n = ADAPTIVE_BRICK_VOXELS * channels;
    uint base = brick_offset + b * n;
    float4 ps = float4(BIG, -BIG, 0.0, 0.0);
    for (uint k = local; k < n; k += BRICK_STATS_GROUP_SIZE) {
        float v = grid_data[base + k];
        ps.x = min(ps.x, v);
        ps.y = max(ps.y, v);
        ps.z += v;
        ps.w += brick_stats_grad_sq(grid_grad, base + k);
    }
    float4 pa = float4(BIG, -BIG, 0.0, 0.0);
    if (has_albedo != 0u) {
        uint abase = albedo_offset + b * ADAPTIVE_ALBEDO_BRICK_FLOATS;
        for (uint k = local; k < ADAPTIVE_ALBEDO_BRICK_FLOATS; k += BRICK_STATS_GROUP_SIZE) {
            float v = albedo_data[abase + k];
            pa.x = min(pa.x, v);
            pa.y = max(pa.y, v);
            pa.z += brick_stats_grad_sq(albedo_grad, abase + k);
        }
    }
    gs_brick_sigma[local] = ps;
    gs_brick_albedo[local] = pa;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = BRICK_STATS_GROUP_SIZE / 2u; s > 0u; s >>= 1u) {
        if (local < s) {
            float4 o = gs_brick_sigma[local + s];
            float4 m = gs_brick_sigma[local];
            gs_brick_sigma[local] = float4(min(m.x, o.x), max(m.y, o.y), m.z + o.z, m.w + o.w);
            float4 oa = gs_brick_albedo[local + s];
            float4 ma = gs_brick_albedo[local];
            gs_brick_albedo[local] = float4(min(ma.x, oa.x), max(ma.y, oa.y), ma.z + oa.z, 0.0);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (local != 0u)
        return;

    float4 rs = gs_brick_sigma[0];
    float4 ra = gs_brick_albedo[0];
    bool albedo = has_albedo != 0u;
    float g_sigma = sqrt(rs.w);
    float g_albedo = albedo ? sqrt(ra.z) : 0.0;
    float4 prev = stats[2u * b + 1u];
    float ema_sigma = g_sigma;
    float ema_albedo = g_albedo;
    if (prev.x >= 0.0) { // false for the reset sentinel (< 0) and NaN
        ema_sigma = ema_beta * prev.x + (1.0 - ema_beta) * g_sigma;
        ema_albedo = ema_beta * prev.y + (1.0 - ema_beta) * g_albedo;
    }
    stats[2u * b] = float4(rs.x, rs.y, rs.z / float(n), albedo ? (ra.y - ra.x) : 0.0);
    stats[2u * b + 1u] = float4(ema_sigma, ema_albedo, g_sigma, g_albedo);
}

/// Fused Adam step that also zeroes `grads[i]` in place right after loading it,
/// eliminating a separate `zero_grad()` buffer-clear pass and command barrier.
[shader("compute")]
[numthreads(64, 1, 1)]
void adam_step_fused_zero(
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
    grads.Store(i * 4u, 0u);
    if (!isfinite(g))
        g = 0.0;
    float b1 = float(beta1);
    float b2 = float(beta2);
    float one_minus_b1 = float(1.0l - beta1);
    float one_minus_b2 = float(1.0l - beta2);
    precise float m = b1 * moment1[i] + one_minus_b1 * g;
    precise float v = b2 * moment2[i] + one_minus_b2 * (g * g);
    moment1[i] = m;
    moment2[i] = v;
    precise float m_hat = m / bias_correction1;
    precise float v_hat = v / bias_correction2;
    precise float p = params[i] - (lr * m_hat) / (sqrt(v_hat) + eps);
    params[i] = clamp(p, min_value, max_value);
}

/// 3D 6-neighbor Screened-Laplacian gradient preconditioner (Nicolet et al. 2021 style).
/// Reads raw dense gradients from `grad_in`, writes P*g = (1 - alpha)*g + (alpha/6)*sum_{N6} g
/// into `grad_out`. Positive-definite for alpha in [0, 0.5], smoothing sparse voxel noise.
[shader("compute")]
[numthreads(64, 1, 1)]
void laplace_precond_dense_grad(
    uint3 tid : SV_DispatchThreadID,
    RWByteAddressBuffer grad_in,
    RWByteAddressBuffer grad_out,
    uniform uint offset,
    uniform uint3 dims,
    uniform uint channels,
    uniform float alpha
)
{
    uint n_vox = dims.x * dims.y * dims.z;
    uint total = n_vox * channels;
    uint idx = tid.x;
    if (idx >= total)
        return;

    uint c = idx % channels;
    uint v = idx / channels;
    uint z = v % dims.z;
    uint rem = v / dims.z;
    uint y = rem % dims.y;
    uint x = rem / dims.y;

    uint stride_z = channels;
    uint stride_y = dims.z * channels;
    uint stride_x = dims.y * stride_y;
    uint base = offset + idx;

    float g0 = asfloat(grad_in.Load(base * 4u));
    if (!isfinite(g0)) g0 = 0.0;

    float sum_n = 0.0;
    uint xm = (x > 0u) ? (x - 1u) : 0u;
    uint xp = (x + 1u < dims.x) ? (x + 1u) : (dims.x - 1u);
    uint ym = (y > 0u) ? (y - 1u) : 0u;
    uint yp = (y + 1u < dims.y) ? (y + 1u) : (dims.y - 1u);
    uint zm = (z > 0u) ? (z - 1u) : 0u;
    uint zp = (z + 1u < dims.z) ? (z + 1u) : (dims.z - 1u);

    uint idx_xm = offset + ((xm * dims.y + y) * dims.z + z) * channels + c;
    uint idx_xp = offset + ((xp * dims.y + y) * dims.z + z) * channels + c;
    uint idx_ym = offset + ((x * dims.y + ym) * dims.z + z) * channels + c;
    uint idx_yp = offset + ((x * dims.y + yp) * dims.z + z) * channels + c;
    uint idx_zm = offset + ((x * dims.y + y) * dims.z + zm) * channels + c;
    uint idx_zp = offset + ((x * dims.y + y) * dims.z + zp) * channels + c;

    float g_xm = asfloat(grad_in.Load(idx_xm * 4u)); if (isfinite(g_xm)) sum_n += g_xm;
    float g_xp = asfloat(grad_in.Load(idx_xp * 4u)); if (isfinite(g_xp)) sum_n += g_xp;
    float g_ym = asfloat(grad_in.Load(idx_ym * 4u)); if (isfinite(g_ym)) sum_n += g_ym;
    float g_yp = asfloat(grad_in.Load(idx_yp * 4u)); if (isfinite(g_yp)) sum_n += g_yp;
    float g_zm = asfloat(grad_in.Load(idx_zm * 4u)); if (isfinite(g_zm)) sum_n += g_zm;
    float g_zp = asfloat(grad_in.Load(idx_zp * 4u)); if (isfinite(g_zp)) sum_n += g_zp;

    float g_pre = (1.0 - alpha) * g0 + (alpha * (1.0 / 6.0)) * sum_n;
    grad_out.Store(base * 4u, asuint(g_pre));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void copy_raw_floats(
    uint3 tid : SV_DispatchThreadID,
    RWByteAddressBuffer src,
    RWByteAddressBuffer dst,
    uniform uint offset,
    uniform uint count
)
{
    if (tid.x >= count)
        return;
    uint addr = (offset + tid.x) * 4u;
    dst.Store(addr, src.Load(addr));
}

// ============================================================================
// GPU Muon Optimizer (MomentUm Orthogonalized by Newton-Schulz, Jordan 2024)
// Single-CTA (32-thread warp) 5-step quintic Newton-Schulz polar orthogonalizer
// for compact 2D neural weight matrices (rows, cols <= 32), fused with zero_grad!
// ============================================================================

groupshared float gs_muon_X[32][32];
groupshared float gs_muon_A[32][32];
groupshared float gs_muon_B[32][32];

[shader("compute")]
[numthreads(32, 1, 1)]
void muon_matrix_step_fused_zero(
    uint3 gtid : SV_GroupThreadID,
    RWStructuredBuffer<float> params,
    RWByteAddressBuffer grads,
    RWStructuredBuffer<float> moment,
    uniform uint offset,
    uniform uint rows,
    uniform uint cols,
    uniform float lr,
    uniform float beta,
    uniform float step_scale,
    uniform float weight_decay,
    uniform uint nesterov,
    uniform uint ns_steps,
    uniform float min_value,
    uniform float max_value
)
{
    uint lane = gtid.x;
    bool transposed = (rows > cols);
    uint R = transposed ? cols : rows; // R <= C <= 32
    uint C = transposed ? rows : cols;

    float row_sq = 0.0;
    if (lane < R) {
        for (uint c = 0u; c < C; ++c) {
            uint flat = transposed ? (c * cols + lane) : (lane * cols + c);
            uint idx = offset + flat;
            float g = asfloat(grads.Load(idx * 4u));
            grads.Store(idx * 4u, 0u); // Fused zero_grad!
            if (!isfinite(g)) g = 0.0;

            float m = beta * moment[idx] + (1.0 - beta) * g;
            moment[idx] = m;
            float u = (nesterov != 0u) ? ((1.0 - beta) * g + beta * m) : m;
            gs_muon_X[lane][c] = u;
            row_sq += u * u;
        }
    }

    float total_sq = WaveActiveSum(row_sq);
    GroupMemoryBarrierWithGroupSync();
    if (!(total_sq > 1e-24))
        return;

    float inv_norm = rsqrt(total_sq + 1e-14);
    if (lane < R) {
        for (uint c = 0u; c < C; ++c) {
            gs_muon_X[lane][c] *= inv_norm;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Optimal quintic Newton-Schulz coefficients (Jordan et al. 2024)
    static const float NS_A = 3.4445;
    static const float NS_B = -4.7750;
    static const float NS_C = 2.0315;

    for (uint it = 0u; it < ns_steps; ++it) {
        // A = X @ X^T (R x R)
        if (lane < R) {
            for (uint j = 0u; j < R; ++j) {
                float s = 0.0;
                for (uint k = 0u; k < C; ++k) {
                    s = fma(gs_muon_X[lane][k], gs_muon_X[j][k], s);
                }
                gs_muon_A[lane][j] = s;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // B = b * A + c * (A @ A) (R x R)
        if (lane < R) {
            for (uint j = 0u; j < R; ++j) {
                float a2 = 0.0;
                for (uint k = 0u; k < R; ++k) {
                    a2 = fma(gs_muon_A[lane][k], gs_muon_A[k][j], a2);
                }
                gs_muon_B[lane][j] = fma(NS_C, a2, NS_B * gs_muon_A[lane][j]);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // X_new = a * X + B @ X (R x C)
        float xn[32] = {};
        if (lane < R) {
            for (uint c = 0u; c < C; ++c) {
                float s = NS_A * gs_muon_X[lane][c];
                for (uint k = 0u; k < R; ++k) {
                    s = fma(gs_muon_B[lane][k], gs_muon_X[k][c], s);
                }
                xn[c] = s;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < R) {
            for (uint c = 0u; c < C; ++c) {
                gs_muon_X[lane][c] = xn[c];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Apply orthogonalized Muon step (+ optional decoupled weight decay) & clamp
    if (lane < R) {
        float decay = 1.0 - lr * weight_decay;
        float eff_lr = lr * step_scale;
        for (uint c = 0u; c < C; ++c) {
            uint flat = transposed ? (c * cols + lane) : (lane * cols + c);
            uint idx = offset + flat;
            float p = params[idx] * decay - eff_lr * gs_muon_X[lane][c];
            params[idx] = clamp(p, min_value, max_value);
        }
    }
}

/// Fused 4-CTA parallel optimizer for the 2x32 Permuto-MLP (1,732 floats total):
///   - CTA 0 (gid.x == 0): W1 [0..512)     (16x32) via 5-step quintic Newton-Schulz Muon
///   - CTA 1 (gid.x == 1): W2 [544..1568)  (32x32) via 5-step quintic Newton-Schulz Muon
///   - CTA 2 (gid.x == 2): W3 [1600..1728) (32x4)  via Muon if muon_all != 0 else Adam
///   - CTA 3 (gid.x == 3): B1 [512..544) + B2 [1568..1600) + B3 [1728..1732) via Adam
/// Replaces 5-6 sequential dispatches with 1 parallel dispatch + fused zero_grad!
[shader("compute")]
[numthreads(32, 1, 1)]
void muon_mlp_2x32_step_fused_zero(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    RWStructuredBuffer<float> params,
    RWByteAddressBuffer grads,
    RWStructuredBuffer<float> moment1,
    RWStructuredBuffer<float> moment2,
    uniform float muon_lr,
    uniform float muon_beta,
    uniform uint muon_all,
    uniform uint ns_steps,
    uniform float mlp_lr,
    uniform float beta1,
    uniform float beta2,
    uniform float eps,
    uniform float bias_correction1,
    uniform float bias_correction2,
    uniform float min_value,
    uniform float max_value
)
{
    uint lane = gtid.x;
    uint cta = gid.x;

    // CTA 3: Adam on biases B1[512:544], B2[1568:1600], B3[1728:1732]
    if (cta == 3u) {
        // B1 (32 floats)
        {
            uint idx = 512u + lane;
            float g = asfloat(grads.Load(idx * 4u));
            grads.Store(idx * 4u, 0u);
            if (!isfinite(g)) g = 0.0;
            float m = beta1 * moment1[idx] + (1.0 - beta1) * g;
            float v = beta2 * moment2[idx] + (1.0 - beta2) * g * g;
            moment1[idx] = m;
            moment2[idx] = v;
            float step = (m / bias_correction1) / (sqrt(v / bias_correction2) + eps);
            params[idx] = clamp(params[idx] - mlp_lr * step, min_value, max_value);
        }
        // B2 (32 floats)
        {
            uint idx = 1568u + lane;
            float g = asfloat(grads.Load(idx * 4u));
            grads.Store(idx * 4u, 0u);
            if (!isfinite(g)) g = 0.0;
            float m = beta1 * moment1[idx] + (1.0 - beta1) * g;
            float v = beta2 * moment2[idx] + (1.0 - beta2) * g * g;
            moment1[idx] = m;
            moment2[idx] = v;
            float step = (m / bias_correction1) / (sqrt(v / bias_correction2) + eps);
            params[idx] = clamp(params[idx] - mlp_lr * step, min_value, max_value);
        }
        // B3 (4 floats)
        if (lane < 4u) {
            uint idx = 1728u + lane;
            float g = asfloat(grads.Load(idx * 4u));
            grads.Store(idx * 4u, 0u);
            if (!isfinite(g)) g = 0.0;
            float m = beta1 * moment1[idx] + (1.0 - beta1) * g;
            float v = beta2 * moment2[idx] + (1.0 - beta2) * g * g;
            moment1[idx] = m;
            moment2[idx] = v;
            float step = (m / bias_correction1) / (sqrt(v / bias_correction2) + eps);
            params[idx] = clamp(params[idx] - mlp_lr * step, min_value, max_value);
        }
        return;
    }

    // CTA 2 with muon_all == 0: Adam on W3[1600:1728] (128 floats = 4 per lane)
    if (cta == 2u && muon_all == 0u) {
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = 1600u + k * 32u + lane;
            float g = asfloat(grads.Load(idx * 4u));
            grads.Store(idx * 4u, 0u);
            if (!isfinite(g)) g = 0.0;
            float m = beta1 * moment1[idx] + (1.0 - beta1) * g;
            float v = beta2 * moment2[idx] + (1.0 - beta2) * g * g;
            moment1[idx] = m;
            moment2[idx] = v;
            float step = (m / bias_correction1) / (sqrt(v / bias_correction2) + eps);
            params[idx] = clamp(params[idx] - mlp_lr * step, min_value, max_value);
        }
        return;
    }

    // CTAs 0, 1, (and 2 when muon_all != 0): 5-step quintic Newton-Schulz Muon
    uint offset = 0u;
    uint rows = 16u;
    uint cols = 32u;
    if (cta == 1u) {
        offset = 544u;
        rows = 32u;
        cols = 32u;
    } else if (cta == 2u) {
        offset = 1600u;
        rows = 32u;
        cols = 4u;
    }

    bool transposed = (rows > cols);
    uint R = transposed ? cols : rows;
    uint C = transposed ? rows : cols;
    float step_scale = 0.2 * sqrt(float(max(rows, cols)));

    float row_sq = 0.0;
    if (lane < R) {
        for (uint c = 0u; c < C; ++c) {
            uint flat = transposed ? (c * cols + lane) : (lane * cols + c);
            uint idx = offset + flat;
            float g = asfloat(grads.Load(idx * 4u));
            grads.Store(idx * 4u, 0u);
            if (!isfinite(g)) g = 0.0;

            float m = muon_beta * moment1[idx] + (1.0 - muon_beta) * g;
            moment1[idx] = m;
            float u = (1.0 - muon_beta) * g + muon_beta * m; // Nesterov
            gs_muon_X[lane][c] = u;
            row_sq += u * u;
        }
    }

    float total_sq = WaveActiveSum(row_sq);
    GroupMemoryBarrierWithGroupSync();
    if (!(total_sq > 1e-24))
        return;

    float inv_norm = rsqrt(total_sq + 1e-14);
    if (lane < R) {
        for (uint c = 0u; c < C; ++c) {
            gs_muon_X[lane][c] *= inv_norm;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    static const float NS_A = 3.4445;
    static const float NS_B = -4.7750;
    static const float NS_C = 2.0315;

    for (uint it = 0u; it < ns_steps; ++it) {
        if (lane < R) {
            for (uint j = 0u; j < R; ++j) {
                float s = 0.0;
                for (uint k = 0u; k < C; ++k) {
                    s = fma(gs_muon_X[lane][k], gs_muon_X[j][k], s);
                }
                gs_muon_A[lane][j] = s;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (lane < R) {
            for (uint j = 0u; j < R; ++j) {
                float a2 = 0.0;
                for (uint k = 0u; k < R; ++k) {
                    a2 = fma(gs_muon_A[lane][k], gs_muon_A[k][j], a2);
                }
                gs_muon_B[lane][j] = fma(NS_C, a2, NS_B * gs_muon_A[lane][j]);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        float xn[32] = {};
        if (lane < R) {
            for (uint c = 0u; c < C; ++c) {
                float s = NS_A * gs_muon_X[lane][c];
                for (uint k = 0u; k < R; ++k) {
                    s = fma(gs_muon_B[lane][k], gs_muon_X[k][c], s);
                }
                xn[c] = s;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < R) {
            for (uint c = 0u; c < C; ++c) {
                gs_muon_X[lane][c] = xn[c];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane < R) {
        float eff_lr = muon_lr * step_scale;
        for (uint c = 0u; c < C; ++c) {
            uint flat = transposed ? (c * cols + lane) : (lane * cols + c);
            uint idx = offset + flat;
            float p = params[idx] - eff_lr * gs_muon_X[lane][c];
            params[idx] = clamp(p, min_value, max_value);
        }
    }
}
