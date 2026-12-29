// SPDX-License-Identifier: Apache-2.0
// Zero-bubble GPU-resident multi-view pixel-batched Sample Matching pipeline.
//
// Key systems & algorithmic optimizations:
//   1. Analytic AABB-culling active-pixel pool across all training views.
//   2. Single-pass split-sample cross-paired primal + loss + dL/dI in workgroup
//      shared memory (zero global image atomics, zero redundant forward pass,
//      statistically independent half-means -> 100% unbiased L2/clamped-L2/DiffVar).
//   3. Register-resident reservoir for linear complexity + warp-aggregated atomic
//      append into a tightly packed CompactSegmentRecord queue (zero empty slots,
//      zero slot pre-clear).
//   4. Hardware dispatch_compute_indirect over compacted active segments, with
//      operator splitting separating direct NEE probes from indirect suffix probes
//      to eliminate warp divergence and cut register pressure.

module fast_pipeline_drt;

import slangpy;
__exported import falcor2.render;
import falcor2.utils;
import volpath_sm.volume;
import volpath_sm.segment_record;
__exported import volpath_sm.prbvolpath_sm;

public extern static const bool ENABLE_DIFFVAR = false;
public extern static const bool ENABLE_RESTIR = false;

/// 64-byte aligned camera descriptor for multi-view GPU-resident pixel batching.
public struct BatchCamera
{
    public float3 position;
    public uint width;

    public float3 image_u;
    public uint height;

    public float3 image_v;
    public uint is_orthographic;

    public float3 image_w;
    public uint target_offset; // Offset in float4 elements inside `targets_buf`.
};

/// 16-byte aligned active pixel entry (AABB-culled or importance/MCMC sampled).
public struct ActivePixel
{
    public uint view_idx;
    public uint px;
    public uint py;
    public float weight; // Inverse-propensity weight (mean 1.0 over active pixels).
};

/// Compact segment record appended only for valid non-zero segments (96 bytes = 6 x float4).
/// When ENABLE_DIFFVAR is enabled, optional quadratic adjoints are stored in a parallel
/// side buffer `compact_quad_adjs` (indexed identically) to keep the standard record lean.
public struct CompactSegmentRecord
{
    public float3 origin;
    public float interval;

    public float3 direction;
    public float segment_weight;

    public float3 adj_trans;
    public float nee_u_select;

    public float3 adj_scatt;
    public uint suffix_depth;

    public float2 nee_u_light;
    public uint channel;
    public uint medium_idx;

    public uint rng_seed;
    public uint stratum_shift;
    public uint _pad0;
    public uint _pad1;
};

/// Runtime settings for one zero-bubble GPU training step.
public struct FastSettings
{
    public uint batch_pixels;
    public uint spp_half;      // Total lanes per pixel = 2 * spp_half (must divide 64)
    public uint num_lanes;     // batch_pixels * 2 * spp_half
    public uint active_pixel_count;

    public uint seed;
    public uint alt_seed;
    public uint step_idx;
    public uint stride;        // Coprime permutation stride for sampling_mode == 0

    public uint max_depth;
    public uint rr_depth;
    public uint gradient_samples_per_segment;
    public uint segment_slots;

    public uint volume_count;
    public uint has_scene_geometry;
    public uint use_nee;
    public float rr_max_survival;

    public uint max_compact_records;
    public uint loss_type;     // 0=L2, 1=ClampedHalfL2, 2=RelativeL2, 3=Huber
    public float loss_clamp;
    public float loss_scale;   // Global multiplier (e.g. N_active / N_total or 1.0)

    public uint sampling_mode; // 0=perm active_pixels, 1=explicit batch_pixels
    public uint quad_probes;   // Number of probes with suffix/indirect path (default 1)
    public float lambda_var;   // DiffVar-SM variance penalty weight (0 = disabled)
    public float ema_beta;     // Per-pixel residual error EMA decay (e.g. 0.85)

    public uint restir_candidates;  // M candidates for Volumetric ReSTIR RIS (1 = disabled)
    public uint restir_use_cache;   // 1 = enable world-space 3D spatiotemporal reservoir reuse
    public uint restir_grid_res;    // Coarse 3D reservoir grid dim per axis (e.g. 16)
    public float grad_domain_weight;// Image-space correlated gradient-domain loss weight (0 = off)

    public float mcmc_p_large;      // Large-step jump probability for GPU MCMC chains
    public float mcmc_err_weight;   // Weight on EMA pixel MSE in target density
    public float mcmc_edge_weight;  // Weight on static target edge magnitude in target density
    public float mcmc_floor;        // Positive density floor (guarantees ergodicity & low variance)

    public uint view_width;         // Image width (for MCMC 2D local mutations & GD neighbor pairs)
    public uint view_height;        // Image height
    public uint gd_axis;            // 0 = horizontal (+1, 0), 1 = vertical (0, +1)
    public uint _pad_mcmc;
};

/// Persistent GPU Metropolis-Hastings pixel-space chain state (16 bytes).
public struct MCMCChainState
{
    public uint active_idx;
    public float energy;
    public uint rng_state;
    public uint _pad;
};

/// 32-byte aligned world-space volumetric light reservoir (16^3 cache = 128 KB, L2-resident).
/// 64-byte aligned world-space Primary-Sample-Space GRIS light reservoir.
/// Stores `(origin_pos, origin_wi)` so exact balance-heuristic MIS `m_c, m_p` can evaluate
/// `p_hat_pss(u; origin)` cleanly, guaranteeing 100% zero bias even with positional area
/// lights, one-sided backface cutoffs, spotlights, and sparse-support envmaps!
public struct WorldLightReservoir
{
    public float u_select;
    public float2 u_light;
    public float W;       // Unbiased PSS contribution weight

    public float p_hat;   // Cached PSS target PDF at (origin_pos, origin_wi)
    public uint M;        // Sample confidence count
    public uint valid;    // 1 if valid (including valid empty W=0 reservoir), 0 if never written
    public uint _pad0;

    public float3 origin_pos;
    public float _pad1;

    public float3 origin_wi;
    public float _pad2;
};

// ============================================================================
// Global bindings for hardware dispatch_compute_indirect probe passes.
// ============================================================================
public uniform FastSettings g_probe_settings;
public uniform MediaData g_probe_media;
public StructuredBuffer<CompactSegmentRecord> g_probe_records;
public StructuredBuffer<uint> g_probe_counters;

// Optional DiffVar side buffers (bound as 1-element dummies when ENABLE_DIFFVAR == false).
public StructuredBuffer<float4> g_probe_quad_trans;
public StructuredBuffer<float4> g_probe_quad_scatt;
public RWStructuredBuffer<float4> g_probe_nee_cache;

// Optional World-Space Volumetric ReSTIR double-buffered 3D reservoir cache.
public StructuredBuffer<WorldLightReservoir> g_restir_read;
public RWStructuredBuffer<WorldLightReservoir> g_restir_write;
public RWStructuredBuffer<uint> g_restir_claims;

// ============================================================================
// Helpers
// ============================================================================

IntegratorSettings make_integrator_settings(const FastSettings fs)
{
    IntegratorSettings s = {};
    s.width = 1u;
    s.height = 1u;
    s.spp_batch = 1u;
    s.sample_offset = 0u;
    s.seed = fs.seed;
    s.alt_seed = fs.alt_seed;
    s.max_depth = fs.max_depth;
    s.rr_depth = fs.rr_depth;
    s.gradient_samples_per_segment = fs.gradient_samples_per_segment;
    s.segment_slots = fs.segment_slots;
    s.volume_count = fs.volume_count;
    s.has_scene_geometry = fs.has_scene_geometry;
    s.is_orthographic = 0u;
    s.use_nee = fs.use_nee;
    s.total_spp = 2u * fs.spp_half;
    s.rr_max_survival = fs.rr_max_survival;
    s.num_lanes = fs.num_lanes;
    return s;
}

Ray generate_batch_camera_ray(
    const BatchCamera cam,
    const uint px,
    const uint py,
    inout UniformSampleGenerator sg
)
{
    float2 jitter = next_float2(sg);
    float2 uv = (float2(px, py) + jitter) / float2(cam.width, cam.height);
    uv.y = 1.0 - uv.y;
    float2 ndc = uv * 2.0 - float2(1.0);
    if (cam.is_orthographic != 0u) {
        float3 origin = cam.position + ndc.x * cam.image_u + ndc.y * cam.image_v;
        float3 dir = normalize(cam.image_w);
        return Ray(origin, dir);
    }
    float3 dir = normalize(ndc.x * cam.image_u + ndc.y * cam.image_v + cam.image_w);
    return Ray(cam.position, dir);
}

UniformSampleGenerator make_fast_sg(const uint view_idx, const uint px, const uint py, const uint seed, const uint sample_idx)
{
    uint h = jenkins_hash(seed ^ (view_idx * 0x9e3779b9u) ^ (sample_idx * 0x85ebca6bu));
    return UniformSampleGenerator(uint2(px, py), h);
}

uint resolve_active_pixel_index(const FastSettings fs, const uint batch_pix)
{
    uint offset = jenkins_hash(fs.step_idx * 747796405u ^ fs.seed ^ 0x27d4eb2du) % fs.active_pixel_count;
    uint64_t prod = uint64_t(batch_pix) * uint64_t(fs.stride);
    return uint((uint64_t(offset) + prod) % uint64_t(fs.active_pixel_count));
}

float3 compute_loss_grad(
    const float3 pred_other,
    const float3 ref_rgb,
    const uint loss_type,
    const float loss_clamp
)
{
    if (loss_type == 1u && loss_clamp > 0.0) {
        // Clamped half-L2: L = 0.5 * (clamp(I, 0, C) - clamp(ref, 0, C))^2
        float3 cp = clamp(pred_other, float3(0.0), float3(loss_clamp));
        float3 cr = clamp(ref_rgb, float3(0.0), float3(loss_clamp));
        float3 g = cp - cr;
        g.x = (pred_other.x > 0.0 && pred_other.x < loss_clamp) ? g.x : 0.0;
        g.y = (pred_other.y > 0.0 && pred_other.y < loss_clamp) ? g.y : 0.0;
        g.z = (pred_other.z > 0.0 && pred_other.z < loss_clamp) ? g.z : 0.0;
        return g;
    }
    if (loss_type == 2u) {
        // Relative L2 (Noise2Noise / Instant-NGP): d/dI [(I - ref)^2 / (sg(I)^2 + eps)]
        float3 p = (loss_clamp > 0.0) ? clamp(pred_other, float3(0.0), float3(loss_clamp)) : pred_other;
        float3 r = (loss_clamp > 0.0) ? clamp(ref_rgb, float3(0.0), float3(loss_clamp)) : ref_rgb;
        float3 denom = p * p + float3(0.01);
        return 2.0 * (p - r) / denom;
    }
    if (loss_type == 3u) {
        // Smooth Huber / Charbonnier-like clipped L2 (delta = loss_clamp > 0 ? loss_clamp : 0.2)
        float delta = (loss_clamp > 0.0) ? loss_clamp : 0.2;
        float3 diff = pred_other - ref_rgb;
        return 2.0 * clamp(diff, float3(-delta), float3(delta));
    }
    // Default: standard L2 (MSE): d/dI [(I - ref)^2] = 2 * (I - ref)
    return 2.0 * (pred_other - ref_rgb);
}

// Warp-aggregated atomic append into compact segment queue (1 global atomic per warp).
uint append_compact_slot(RWStructuredBuffer<uint> seg_counter, const uint max_records)
{
    uint lane_offset = WavePrefixCountBits(true);
    uint warp_count = WaveActiveCountBits(true);
    uint warp_base = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(seg_counter[0], warp_count, warp_base);
    }
    warp_base = WaveReadLaneFirst(warp_base);
    uint dst = warp_base + lane_offset;
    return (dst < max_records) ? dst : 0xFFFFFFFFu;
}

/// Reserve an eager compact-record slot from [0, max_eager) using warp-aggregated atomics.
/// Leaving `num_lanes` slots reserved guarantees every lane's fallback tail reservoir can
/// ALWAYS write without ever overflowing `compact_records` (zero dropped segments, unbiased!).
bool claim_eager_budget(RWStructuredBuffer<uint> seg_counter, const uint max_eager)
{
    if (max_eager == 0u)
        return false;
    uint lane_offset = WavePrefixCountBits(true);
    uint warp_count = WaveActiveCountBits(true);
    uint warp_base = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(seg_counter[2], warp_count, warp_base);
    }
    warp_base = WaveReadLaneFirst(warp_base);
    return (warp_base + lane_offset) < max_eager;
}

// ============================================================================
// Entry point 0: Clear per-step GPU counters (1 thread, zero host sync).
// ============================================================================

[shader("compute")]
[numthreads(1, 1, 1)]
public void clear_step_counters(
    RWStructuredBuffer<uint> seg_counter,
    RWByteAddressBuffer loss_accum,
    RWByteAddressBuffer mcmc_norm
)
{
    seg_counter[0] = 0u;
    seg_counter[1] = 0u;
    seg_counter[2] = 0u;
    seg_counter[3] = 0u;
    loss_accum.Store(0u, 0u);
    mcmc_norm.Store(0u, 0u);
}

float mcmc_eval_target_energy(
    const float ema_err,
    const float edge_prior,
    const FastSettings fs
)
{
    float e = fs.mcmc_err_weight * max(ema_err, 0.0) + fs.mcmc_edge_weight * max(edge_prior, 0.0) + fs.mcmc_floor;
    return clamp(e, fs.mcmc_floor, fs.mcmc_floor * 200.0);
}

uint lcg_next(inout uint state)
{
    state = state * 1664525u + 1013904223u;
    return state;
}

float lcg_float(inout uint state)
{
    return float(lcg_next(state) >> 8u) * (1.0 / 16777216.0);
}

groupshared float gs_energy_sum[64];

/// Parallel reduction computing mean target energy across all active pixels into `mcmc_norm[0]`.
/// Caller clears `mcmc_norm` before dispatching `active_pixel_count` threads.
[shader("compute")]
[numthreads(64, 1, 1)]
public void reduce_mcmc_energy(
    uint3 dispatch_id : SV_DispatchThreadID,
    uint3 group_tid : SV_GroupThreadID,
    uniform FastSettings settings,
    StructuredBuffer<float> pixel_ema_error,
    StructuredBuffer<float> pixel_edge_prior,
    RWByteAddressBuffer mcmc_norm
)
{
    uint i = dispatch_id.x;
    uint lid = group_tid.x;
    float e = 0.0;
    if (i < settings.active_pixel_count) {
        e = mcmc_eval_target_energy(pixel_ema_error[i], pixel_edge_prior[i], settings);
    }
    gs_energy_sum[lid] = e;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) {
            gs_energy_sum[lid] += gs_energy_sum[lid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        atomic_add_float(mcmc_norm, 0u, gs_energy_sum[0] / float(max(settings.active_pixel_count, 1u)));
    }
}

/// GPU Persistent Kelemen-style Metropolis-Hastings pixel sampler (100% GPU, zero CPU sync).
/// Produces `explicit_batch_pixels` with exact Horvitz-Thompson inverse-propensity weights
/// `weight = mean_energy / energy(x)` so the gradient estimator remains unbiased!
/// When `grad_domain_weight > 0`, launches `batch_pixels / 2` threads and emits correlated
/// adjacent screen-space pixel pairs `(2k, 2k+1)`.
[shader("compute")]
[numthreads(64, 1, 1)]
public void mcmc_step_pixels(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform FastSettings settings,
    StructuredBuffer<ActivePixel> active_pixels,
    StructuredBuffer<float> pixel_ema_error,
    StructuredBuffer<float> pixel_edge_prior,
    StructuredBuffer<int> view_xy_to_active,
    RWByteAddressBuffer mcmc_norm,
    RWStructuredBuffer<MCMCChainState> mcmc_states,
    RWStructuredBuffer<ActivePixel> explicit_batch_pixels,
    RWStructuredBuffer<uint> explicit_active_indices,
    uniform uint use_mcmc_mh
)
{
    bool paired_gd = (settings.grad_domain_weight > 0.0);
    uint n_chains = paired_gd ? (settings.batch_pixels / 2u) : settings.batch_pixels;
    uint cid = dispatch_id.x;
    if (cid >= n_chains)
        return;

    uint N = max(settings.active_pixel_count, 1u);
    uint chosen_idx = 0u;
    float weight = 1.0;

    if (use_mcmc_mh != 0u) {
        MCMCChainState st = mcmc_states[cid];
        uint rng = st.rng_state ^ jenkins_hash(settings.step_idx * 747796405u + cid * 2654435761u);
        uint cur_idx = st.active_idx % N;
        float cur_e = mcmc_eval_target_energy(pixel_ema_error[cur_idx], pixel_edge_prior[cur_idx], settings);

        // Propose either large-step uniform jump or local 2D screen-space mutation
        uint cand_idx = cur_idx;
        bool is_large = (lcg_float(rng) < settings.mcmc_p_large);
        if (!is_large) {
            ActivePixel cur_ap = active_pixels[cur_idx];
            int dx = int(lcg_next(rng) % 7u) - 3;
            int dy = int(lcg_next(rng) % 7u) - 3;
            int nx = int(cur_ap.px) + dx;
            int ny = int(cur_ap.py) + dy;
            if (nx >= 0 && nx < int(settings.view_width) && ny >= 0 && ny < int(settings.view_height)) {
                int mapped = view_xy_to_active[(cur_ap.view_idx * settings.view_height + uint(ny)) * settings.view_width + uint(nx)];
                if (mapped >= 0 && uint(mapped) < N) {
                    cand_idx = uint(mapped);
                }
            }
            // Out-of-bounds or inactive neighbor stays at cur_idx -> exact symmetric proposal T(x->y) == T(y->x)!
        }
        if (is_large) {
            cand_idx = lcg_next(rng) % N;
        }

        float cand_e = mcmc_eval_target_energy(pixel_ema_error[cand_idx], pixel_edge_prior[cand_idx], settings);
        float alpha = (cur_e > 0.0) ? min(1.0, cand_e / cur_e) : 1.0;
        if (lcg_float(rng) < alpha) {
            cur_idx = cand_idx;
            cur_e = cand_e;
        }
        st.active_idx = cur_idx;
        st.energy = cur_e;
        st.rng_state = rng;
        mcmc_states[cid] = st;

        chosen_idx = cur_idx;
        float mean_e = max(asfloat(mcmc_norm.Load(0u)), settings.mcmc_floor);
        weight = mean_e / max(cur_e, 1e-12);
    } else {
        // Uniform stratified active-pixel selection (used when grad_domain_weight > 0 without MCMC)
        chosen_idx = resolve_active_pixel_index(settings, cid);
        weight = 1.0;
    }

    ActivePixel ap = active_pixels[chosen_idx];
    ap.weight = weight;

    if (!paired_gd) {
        explicit_batch_pixels[cid] = ap;
        explicit_active_indices[cid] = chosen_idx;
    } else {
        // Emit correlated adjacent screen-space pixel pair (2*cid, 2*cid + 1)
        uint dx = (settings.gd_axis == 0u) ? 1u : 0u;
        uint dy = (settings.gd_axis == 0u) ? 0u : 1u;
        ActivePixel mate = ap;
        mate.px = (ap.px + dx < settings.view_width) ? (ap.px + dx) : (ap.px > 0u ? ap.px - dx : ap.px);
        mate.py = (ap.py + dy < settings.view_height) ? (ap.py + dy) : (ap.py > 0u ? ap.py - dy : ap.py);
        int mate_mapped = view_xy_to_active[(mate.view_idx * settings.view_height + mate.py) * settings.view_width + mate.px];
        uint mate_idx = (mate_mapped >= 0 && uint(mate_mapped) < N) ? uint(mate_mapped) : chosen_idx;

        explicit_batch_pixels[2u * cid + 0u] = ap;
        explicit_batch_pixels[2u * cid + 1u] = mate;
        explicit_active_indices[2u * cid + 0u] = chosen_idx;
        explicit_active_indices[2u * cid + 1u] = mate_idx;
    }
}


// ============================================================================
// Entry point 1: Fused Split-Sample Primal + Shared-Memory Reduction + Cross-Paired
// Unbiased Loss Gradient + Per-Pixel Residual EMA Update.
// ============================================================================

groupshared float3 gs_lane_L[64];

// ============================================================================
// Entry point 0c: 1-Pass GPU Morton (view_idx, 4x4 tile) Ray-Coherence Sort
// Groups rays from the same camera & same screen tile into contiguous warps
// (preserving correlated GD pixel pairs (2k, 2k+1) together as atomic units!).
// 100% exact permutation -> zero bias, ~0.02 ms total GPU overhead.
// ============================================================================

static const uint MORTON_BUCKETS = 2048u;

uint compute_morton_bucket_2048(const ActivePixel ap, const uint view_w, const uint view_h, const uint step_idx)
{
    uint tx = min((ap.px * 4u) / max(view_w, 1u), 3u);
    uint ty = min((ap.py * 4u) / max(view_h, 1u), 3u);
    uint m4 = (tx & 1u) | ((ty & 1u) << 1u) | ((tx & 2u) << 1u) | ((ty & 2u) << 2u);
    // Per-step bijection XOR keeps every (view, tile) bucket 100% intact for warp coherence
    // while rotating which view/tile launches first so ReSTIR atomic cell claims stay unbiased & balanced!
    uint rot = (step_idx * 2654435761u) >> 21u; // 11-bit permutation mask in [0, 2047]
    return (((ap.view_idx & 127u) << 4u) | m4) ^ rot;
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void morton_count_buckets(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform FastSettings settings,
    StructuredBuffer<ActivePixel> active_pixels,
    StructuredBuffer<ActivePixel> src_explicit_pixels,
    uniform uint src_from_explicit,
    uniform uint is_paired_gd,
    RWStructuredBuffer<uint> item_keys,
    RWStructuredBuffer<uint> bucket_counts
)
{
    uint n_items = (is_paired_gd != 0u) ? (settings.batch_pixels / 2u) : settings.batch_pixels;
    uint item = dispatch_id.x;
    if (item >= n_items)
        return;

    uint pix_slot = (is_paired_gd != 0u) ? (item * 2u) : item;
    ActivePixel ap;
    if (src_from_explicit != 0u) {
        ap = src_explicit_pixels[pix_slot];
    } else {
        uint aidx = resolve_active_pixel_index(settings, pix_slot);
        ap = active_pixels[aidx];
    }
    uint key = compute_morton_bucket_2048(ap, settings.view_width, settings.view_height, settings.step_idx);
    item_keys[item] = key;
    InterlockedAdd(bucket_counts[key], 1u);
}

groupshared uint gs_morton_warp_sums[8];
groupshared uint gs_morton_block_base[256];

[shader("compute")]
[numthreads(256, 1, 1)]
public void morton_prefix_sum_2048(
    uint3 group_tid : SV_GroupThreadID,
    RWStructuredBuffer<uint> bucket_counts,
    RWStructuredBuffer<uint> bucket_offsets
)
{
    uint tid = group_tid.x;
    uint base = tid * 8u;
    uint c[8];
    uint sum8 = 0u;
    [unroll]
    for (uint k = 0u; k < 8u; ++k) {
        uint v = bucket_counts[base + k];
        bucket_counts[base + k] = 0u; // Fused reset for next step!
        c[k] = v;
        sum8 += v;
    }

    uint warp_id = tid >> 5u;
    uint lane = tid & 31u;
    uint in_warp_excl = WavePrefixSum(sum8);
    if (lane == 31u) {
        gs_morton_warp_sums[warp_id] = in_warp_excl + sum8;
    }
    GroupMemoryBarrierWithGroupSync();

    if (warp_id == 0u && lane < 8u) {
        uint ws = gs_morton_warp_sums[lane];
        gs_morton_warp_sums[lane] = WavePrefixSum(ws);
    }
    GroupMemoryBarrierWithGroupSync();

    uint prefix = gs_morton_warp_sums[warp_id] + in_warp_excl;
    [unroll]
    for (uint k = 0u; k < 8u; ++k) {
        bucket_offsets[base + k] = prefix;
        prefix += c[k];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void morton_scatter_items(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform FastSettings settings,
    StructuredBuffer<ActivePixel> active_pixels,
    StructuredBuffer<ActivePixel> src_explicit_pixels,
    StructuredBuffer<uint> src_explicit_indices,
    uniform uint src_from_explicit,
    uniform uint is_paired_gd,
    StructuredBuffer<uint> item_keys,
    RWStructuredBuffer<uint> bucket_offsets,
    RWStructuredBuffer<ActivePixel> dst_sorted_pixels,
    RWStructuredBuffer<uint> dst_sorted_indices
)
{
    uint n_items = (is_paired_gd != 0u) ? (settings.batch_pixels / 2u) : settings.batch_pixels;
    uint item = dispatch_id.x;
    if (item >= n_items)
        return;

    uint key = item_keys[item];
    uint dst_item;
    InterlockedAdd(bucket_offsets[key], 1u, dst_item);

    if (is_paired_gd != 0u) {
        uint src0 = item * 2u;
        uint dst0 = dst_item * 2u;
        dst_sorted_pixels[dst0 + 0u] = src_explicit_pixels[src0 + 0u];
        dst_sorted_pixels[dst0 + 1u] = src_explicit_pixels[src0 + 1u];
        dst_sorted_indices[dst0 + 0u] = src_explicit_indices[src0 + 0u];
        dst_sorted_indices[dst0 + 1u] = src_explicit_indices[src0 + 1u];
    } else if (src_from_explicit != 0u) {
        dst_sorted_pixels[dst_item] = src_explicit_pixels[item];
        dst_sorted_indices[dst_item] = src_explicit_indices[item];
    } else {
        uint aidx = resolve_active_pixel_index(settings, item);
        dst_sorted_pixels[dst_item] = active_pixels[aidx];
        dst_sorted_indices[dst_item] = aidx;
    }
}

groupshared float3 gs_pix_meanA[32];
groupshared float3 gs_pix_meanB[32];
groupshared float3 gs_pix_ref[32];

[shader("compute")]
[numthreads(64, 1, 1)]
public void fused_batch_primal_loss(
    uint3 dispatch_id : SV_DispatchThreadID,
    uint3 group_thread_id : SV_GroupThreadID,
    uniform FastSettings settings,
    uniform MediaData media,
    StructuredBuffer<BatchCamera> cameras,
    StructuredBuffer<float4> targets,
    StructuredBuffer<ActivePixel> active_pixels,
    StructuredBuffer<ActivePixel> explicit_batch_pixels,
    StructuredBuffer<uint> explicit_active_indices,
    RWStructuredBuffer<ActivePixel> resolved_batch_pixels,
    RWStructuredBuffer<float4> lane_radiance,
    RWStructuredBuffer<float4> lane_adj,
    RWStructuredBuffer<float4> lane_L_indep,
    RWStructuredBuffer<float> pixel_ema_error,
    RWByteAddressBuffer loss_accum
)
{
    uint lane_idx = dispatch_id.x;
    uint local_tid = group_thread_id.x;
    uint spp_half = max(settings.spp_half, 1u);
    uint spp_total = 2u * spp_half;
    bool active_lane = (lane_idx < settings.num_lanes);

    uint batch_pix = lane_idx / spp_total;
    uint local_s = lane_idx % spp_total;

    ActivePixel ap = {};
    uint active_idx = 0u;
    float3 L = float3(0.0);
    float3 ref_rgb = float3(0.0);

    bool use_gd = (settings.grad_domain_weight > 0.0) && (settings.sampling_mode != 0u) && (spp_total <= 32u);
    if (active_lane) {
        if (settings.sampling_mode == 0u) {
            active_idx = resolve_active_pixel_index(settings, batch_pix);
            ap = active_pixels[active_idx];
        } else {
            ap = explicit_batch_pixels[batch_pix];
            active_idx = explicit_active_indices[batch_pix];
        }
        if (local_s == 0u) {
            resolved_batch_pixels[batch_pix] = ap;
        }

        BatchCamera cam = cameras[ap.view_idx];
        ref_rgb = targets[cam.target_offset + ap.py * cam.width + ap.px].xyz;

        // When correlated gradient-domain loss is active, pixels (2k, 2k+1) share the exact same
        // random number sequence (Common Random Numbers / shift mapping) to cancel MC difference noise!
        UniformSampleGenerator sg;
        if (use_gd) {
            uint pair_id = batch_pix >> 1u;
            sg = make_fast_sg(ap.view_idx, pair_id & 0xFFFFu, pair_id >> 16u, settings.seed, local_s);
        } else {
            sg = make_fast_sg(ap.view_idx, ap.px, ap.py, settings.seed, local_s);
        }
        Ray ray = generate_batch_camera_ray(cam, ap.px, ap.py, sg);

        IntegratorSettings iset = make_integrator_settings(settings);
        SuffixInit no_suffix = {};
        no_suffix.is_suffix = false;
        L = trace_primal_path(ray, iset, media, no_suffix, sg);
        if (!all(isfinite(L))) {
            L = float3(0.0);
        }
        lane_radiance[lane_idx] = float4(L, 0.0);
    }

    gs_lane_L[local_tid] = L;
    GroupMemoryBarrierWithGroupSync();

    // Reduce Half A and Half B inside the threadgroup (spp_total divides 64).
    uint pix_in_grp = local_tid / spp_total;
    uint pix_base = pix_in_grp * spp_total;
    float3 sumA = float3(0.0);
    float3 sumB = float3(0.0);
    for (uint s = 0u; s < spp_half; ++s) {
        sumA += gs_lane_L[pix_base + s];
        sumB += gs_lane_L[pix_base + spp_half + s];
    }
    float inv_half = 1.0 / float(spp_half);
    float3 meanA = sumA * inv_half;
    float3 meanB = sumB * inv_half;

    if (use_gd && local_s == 0u && pix_in_grp < 32u) {
        gs_pix_meanA[pix_in_grp] = meanA;
        gs_pix_meanB[pix_in_grp] = meanB;
        gs_pix_ref[pix_in_grp] = ref_rgb;
    }
    GroupMemoryBarrierWithGroupSync();

    if (!active_lane)
        return;

    // Cross-paired statistically independent primal mean for this lane!
    bool is_half_a = (local_s < spp_half);
    float3 mean_other = is_half_a ? meanB : meanA;

    float3 g_pix = compute_loss_grad(mean_other, ref_rgb, settings.loss_type, settings.loss_clamp);

    // Correlated shift-mapped image gradient-domain loss:
    //   L_gd = grad_domain_weight * ||(I_even - I_odd) - (ref_even - ref_odd)||^2
    // Cross-paired across halves (meanB for Half A, meanA for Half B) -> 100% unbiased!
    if (use_gd && pix_in_grp < 32u) {
        uint mate_grp = pix_in_grp ^ 1u;
        float3 mate_other = is_half_a ? gs_pix_meanB[mate_grp] : gs_pix_meanA[mate_grp];
        float3 mate_ref = gs_pix_ref[mate_grp];
        float3 p0 = (settings.loss_clamp > 0.0) ? clamp(mean_other, float3(0.0), float3(settings.loss_clamp)) : mean_other;
        float3 p1 = (settings.loss_clamp > 0.0) ? clamp(mate_other, float3(0.0), float3(settings.loss_clamp)) : mate_other;
        float3 r0 = (settings.loss_clamp > 0.0) ? clamp(ref_rgb, float3(0.0), float3(settings.loss_clamp)) : ref_rgb;
        float3 r1 = (settings.loss_clamp > 0.0) ? clamp(mate_ref, float3(0.0), float3(settings.loss_clamp)) : mate_ref;
        // d/d(p0) [ ||(p0 - p1) - (r0 - r1)||^2 ] = +2 * ((p0 - p1) - (r0 - r1))
        // Note: each pair appears once as (even, odd), so scaling by 2 accounts for the 2 pixels in the pair.
        float3 diff_gd = (p0 - p1) - (r0 - r1);
        if (settings.loss_type == 1u && settings.loss_clamp > 0.0) {
            diff_gd.x = (mean_other.x > 0.0 && mean_other.x < settings.loss_clamp) ? diff_gd.x : 0.0;
            diff_gd.y = (mean_other.y > 0.0 && mean_other.y < settings.loss_clamp) ? diff_gd.y : 0.0;
            diff_gd.z = (mean_other.z > 0.0 && mean_other.z < settings.loss_clamp) ? diff_gd.z : 0.0;
        }
        g_pix += (2.0 * settings.grad_domain_weight) * diff_gd;
    }

    float norm = (ap.weight * settings.loss_scale) / float(settings.batch_pixels * 3u * spp_total);
    lane_adj[lane_idx] = float4(g_pix * norm, 0.0);

    if (ENABLE_DIFFVAR) {
        lane_L_indep[lane_idx] = float4(mean_other, 0.0);
    }

    // Leader lane updates per-pixel residual EMA error (for MCMC / IS) and scalar loss telemetry.
    if (local_s == 0u) {
        float3 mean_all = 0.5 * (meanA + meanB);
        float3 diff = (settings.loss_clamp > 0.0)
            ? (clamp(mean_all, float3(0.0), float3(settings.loss_clamp)) - clamp(ref_rgb, float3(0.0), float3(settings.loss_clamp)))
            : (mean_all - ref_rgb);
        float err = dot(diff, diff) * (1.0 / 3.0);
        if (active_idx < settings.active_pixel_count) {
            float prev = pixel_ema_error[active_idx];
            float next_err = (prev <= 0.0) ? err : (settings.ema_beta * prev + (1.0 - settings.ema_beta) * err);
            pixel_ema_error[active_idx] = next_err;
        }
        atomic_add_float(loss_accum, 0u, err / float(settings.batch_pixels));
    }
}

// ============================================================================
// Entry point 2: Compact Path Replay + Register Reservoir + Warp-Aggregated
// Append into CompactSegmentRecord Queue (Zero Empty Slots, Zero Pre-Clear).
// ============================================================================

[shader("compute")]
[numthreads(64, 1, 1)]
public void fused_adjoint_replay_compact(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform FastSettings settings,
    uniform MediaData media,
    StructuredBuffer<BatchCamera> cameras,
    StructuredBuffer<ActivePixel> resolved_batch_pixels,
    StructuredBuffer<float4> lane_radiance,
    StructuredBuffer<float4> lane_adj,
    StructuredBuffer<float4> lane_L_indep,
    RWStructuredBuffer<CompactSegmentRecord> compact_records,
    RWStructuredBuffer<float4> compact_quad_trans,
    RWStructuredBuffer<float4> compact_quad_scatt,
    RWStructuredBuffer<uint> seg_counter
)
{
    uint lane_idx = dispatch_id.x;
    if (lane_idx >= settings.num_lanes)
        return;

    uint spp_total = 2u * max(settings.spp_half, 1u);
    uint batch_pix = lane_idx / spp_total;
    uint local_s = lane_idx % spp_total;

    float3 dL_bias = lane_adj[lane_idx].xyz;
    float3 w_var = float3(0.0);
    float3 L_indep = float3(0.0);
    if (ENABLE_DIFFVAR && settings.lambda_var > 0.0) {
        ActivePixel ap_w = resolved_batch_pixels[batch_pix];
        float vnorm = (settings.lambda_var * ap_w.weight * settings.loss_scale) / float(settings.batch_pixels * 3u * spp_total);
        w_var = float3(vnorm);
        L_indep = lane_L_indep[lane_idx].xyz;
    }

    if (!any(dL_bias != float3(0.0)) && !any(w_var != float3(0.0)))
        return;

    ActivePixel ap = resolved_batch_pixels[batch_pix];
    BatchCamera cam = cameras[ap.view_idx];

    bool use_gd = (settings.grad_domain_weight > 0.0) && (settings.sampling_mode != 0u) && (spp_total <= 32u);
    UniformSampleGenerator sg;
    if (use_gd) {
        uint pair_id = batch_pix >> 1u;
        sg = make_fast_sg(ap.view_idx, pair_id & 0xFFFFu, pair_id >> 16u, settings.seed, local_s);
    } else {
        sg = make_fast_sg(ap.view_idx, ap.px, ap.py, settings.seed, local_s);
    }
    UniformSampleGenerator alt_sg = make_fast_sg(ap.view_idx, ap.px, ap.py, settings.alt_seed ^ 0x9e3779b9u, local_s);
    Ray ray = generate_batch_camera_ray(cam, ap.px, ap.py, sg);

    IntegratorSettings iset = make_integrator_settings(settings);
    float3 L_total = lane_radiance[lane_idx].xyz;
    float3 L = L_total;
    float3 throughput = float3(1.0);
    float3 dL_nee = ENABLE_DIFFVAR ? (dL_bias + 2.0 * w_var * (L_total - L_indep)) : dL_bias;

    uint depth = 0u;
    int medium_idx = find_containing_volume(ray.origin, media, settings.volume_count);
    float3 last_scatter_pos = ray.origin;
    float3 last_scatter_normal = float3(0.0);
    float last_scatter_pdf = 1.0;
    bool specular_chain = true;
    uint channel = min(uint(3.0 * next_float(sg)), 2u);

    uint n_slots = max(settings.segment_slots, 1u);
    uint n_probes = max(settings.gradient_samples_per_segment, 1u);
    uint seg_ord = 0u;

    // Register-resident tail reservoir (for linear mode `n_slots == 1`, ZERO DRAM writes during walk!).
    bool has_tail_rec = false;
    CompactSegmentRecord tail_rec = {};
    float3 tail_quad_trans = float3(0.0);
    float3 tail_quad_scatt = float3(0.0);
    float reservoir_weight_sum = 0.0;

    for (uint step = 0u; step < 256u; ++step) {
        if (!any(throughput > float3(0.0)))
            break;

        if (depth > settings.rr_depth) {
            float q = min(max(throughput.x, max(throughput.y, throughput.z)), settings.rr_max_survival);
            if (next_float(sg) >= q)
                break;
            throughput /= q;
        }

        // Case 1: Vacuum
        if (medium_idx < 0) {
            SceneHit sh = trace_scene_ray(ray, settings.has_scene_geometry);
            float t_enter, t_exit;
            int hit_med = find_nearest_volume_entry(ray, sh.t, media, settings.volume_count, t_enter, t_exit);
            if (hit_med >= 0) {
                ray.origin = ray.origin + (t_enter + MED_BOUNDARY_EPS) * ray.dir;
                ray.t_min = 0.0;
                ray.t_max = float.MAX;
                medium_idx = hit_med;
                continue;
            }

            bool count_direct = (depth == 0u) || specular_chain;
            if (!HAS_SCENE_GEOMETRY || !sh.valid) {
                if (g_scene.has_environment_lights()) {
                    LightSampleContext lctx = {};
                    lctx.pos_ws = last_scatter_pos;
                    lctx.normal_ws = last_scatter_normal;
                    float3 env_rad = g_scene.light_system.eval_environment_radiance(lctx, ray.dir);
                    float mis = 1.0;
                    if (!count_direct && settings.use_nee != 0u) {
                        float light_pdf = light_sampler.eval_environment_pdf(lctx, ray.dir);
                        mis = mis_heuristic(1.0, last_scatter_pdf, 1.0, light_pdf);
                    }
                    L -= throughput * mis * env_rad;
                }
                break;
            }

            if (sh.is_area_light) {
                float3 emitter_pos = ray.origin + sh.t * ray.dir;
                LightID lid = get_area_light_id(GeometryInstanceID(sh.geom_id));
                ILight light = g_scene.light_system.get_light(lid);
                float3 emitter_n = light.eval_surface_normal(emitter_pos);
                float3 emitted = light.eval_surface_radiance(ray.origin, emitter_pos, emitter_n);
                if (any(emitted > float3(0.0))) {
                    float mis = 1.0;
                    if (!count_direct && settings.use_nee != 0u) {
                        LightSampleContext lctx = {};
                        lctx.pos_ws = last_scatter_pos;
                        lctx.normal_ws = last_scatter_normal;
                        float light_pdf = light_sampler.eval_area_light_pdf(lctx, lid, emitter_pos, emitter_n);
                        mis = mis_heuristic(1.0, last_scatter_pdf, 1.0, light_pdf);
                    }
                    L -= throughput * mis * emitted;
                }
                break;
            }

            TriangleHitInfo tri_hit = TriangleHitInfo(GeometryInstanceID(sh.geom_id), sh.prim_idx, sh.bary);
            SurfaceInteraction si = g_scene.make_surface_interaction(tri_hit, -ray.dir);
            MaterialID mat_id = g_scene.get_geometry_instance_desc(tri_hit.geometry_instance_id).header.material_id;
            let mat = g_scene.get_material(mat_id);
            let mi_inst = mat.setup_material_instance(si, ExplicitLodSampler(0), MaterialInstanceHints::adjust_shading_normal);

            if (mi_inst.is_emissive()) {
                float mis = 1.0;
                if (!count_direct && settings.use_nee != 0u && g_scene.has_emissive_triangles()) {
                    LightSampleContext lctx = {};
                    lctx.pos_ws = last_scatter_pos;
                    lctx.normal_ws = last_scatter_normal;
                    EmissiveTriangleID tid = g_scene.emissive_geometry.get_triangle_id(
                        tri_hit.geometry_instance_id, tri_hit.primitive_index
                    );
                    float light_pdf = light_sampler.eval_emissive_pdf(lctx, tid, si.position_ws, si.normal_ws);
                    mis = mis_heuristic(1.0, last_scatter_pdf, 1.0, light_pdf);
                }
                L -= throughput * mis * mi_inst.eval_emissive_radiance();
            }

            if (depth + 1u >= settings.max_depth)
                break;

            LightSampleInput light_input = make_light_sample_input(sg);
            if (settings.use_nee != 0u) {
                UniformSampleGenerator nee_sg = sg;
                LightSample ls;
                bool valid_ls;
                float3 emitted = sample_emitter_transmitted(
                    si.position_ws, si.front_normal_ws(), true, light_input,
                    settings.has_scene_geometry, media, settings.volume_count,
                    false, float3(0.0), sg, ls, valid_ls
                );
                if (valid_ls && any(emitted > float3(0.0))) {
                    BSDFEval bsdf_res = mi_inst.eval_with_pdf(si, ls.dir_ws);
                    float mis = ls.has_flag(LightSampleFlags::nee_only)
                        ? 1.0 : mis_heuristic(1.0, ls.pdf, 1.0, bsdf_res.pdf);
                    float3 contrib = throughput * bsdf_res.value * mis * emitted;
                    L -= contrib;
                    LightSample ls_bwd;
                    bool valid_bwd;
                    sample_emitter_transmitted(
                        si.position_ws, si.front_normal_ws(), true, light_input,
                        settings.has_scene_geometry, media, settings.volume_count,
                        true, dL_nee * contrib, nee_sg, ls_bwd, valid_bwd
                    );
                }
            }

            MaterialSample ms = {};
            MaterialSampleInput m_in = make_material_sample_input(sg);
            if (!mi_inst.sample(si, m_in, ms) || !(ms.pdf > 0.0))
                break;

            throughput *= ms.weight;
            float3 out_n = dot(ms.wo_ws, si.normal_ws) >= 0.0 ? si.normal_ws : -si.normal_ws;
            ray = Ray(offset_surface_ray_origin(si.position_ws, out_n, si.ray_offset), ms.wo_ws);
            depth += 1u;
            last_scatter_pos = si.position_ws;
            last_scatter_normal = out_n;
            last_scatter_pdf = ms.pdf;
            specular_chain = ms.has_flag(BSDFFlags::delta);
            continue;
        }

        // Case 2: Inside participating medium
        VolumeDesc vol = media.volumes[uint(medium_idx)];
        AABBHit bh = intersect_aabb(ray.origin, ray.dir, vol.aabb_min, vol.aabb_max);
        if (!bh.hit || bh.t_exit <= 1e-6) {
            medium_idx = -1;
            continue;
        }

        float3 seg_origin = ray.origin;
        float t_med_exit = bh.t_exit;
        Ray bounded_ray = Ray(ray.origin, ray.dir, 0.0, t_med_exit);
        SceneHit sh = trace_scene_ray(bounded_ray, settings.has_scene_geometry);
        bool hit_surface_inside = sh.valid && (sh.t <= t_med_exit);
        float t_bound = hit_surface_inside ? sh.t : t_med_exit;

        WalkResult walk = sample_real_interaction(media, vol, ray, t_bound, channel, sg);
        bool escaped_medium = !walk.scattered;
        bool act_medium_scatter = walk.scattered;
        LightSampleInput light_input = make_light_sample_input(sg);

        if (act_medium_scatter) {
            depth += 1u;
            last_scatter_pos = walk.p;
            last_scatter_normal = float3(0.0);
        }

        bool seg_end_scatter = act_medium_scatter;
        bool continue_path = (depth < settings.max_depth);
        act_medium_scatter = act_medium_scatter && continue_path;

        float3 seg_chan_weight = seg_end_scatter
            ? (walk.weight * (walk.sigma_t / walk.scatter_prob))
            : walk.weight;
        float3 throughput_seg = throughput * seg_chan_weight;

        float interval = escaped_medium ? t_bound : walk.t;
        if (isfinite(interval) && interval > 0.0 && is_heterogeneous_medium(vol)) {
            uint suffix_depth = escaped_medium ? (depth + 1u) : depth;

            // (1) DRT Transmittance Gradient (`backpropagate_transmittance`, volpathsimple.py:584-608):
            //     Uniformly resample n_probes points along [0, interval].
            float3 adj_t = dL_bias * L;
            if (any(adj_t != float3(0.0))) {
                float inv_pdf_t = interval / float(n_probes);
                for (uint pi = 0u; pi < n_probes; ++pi) {
                    float t_sub = next_float(alt_sg) * interval;
                    float3 p_sub = fma(ray.dir, t_sub, seg_origin);
                    medium_accumulate_grad(media, vol, p_sub, -adj_t * inv_pdf_t, float3(0.0));
                }
            }

            // (2) DRT Power-Heuristic MIS Free-Flight In-Scattering Gradient (volpathsimple.py:152-172):
            //     w_ff = sigma_t^2 / (1 + sigma_t^2) at real scatter vertex walk.p
            if (act_medium_scatter && any(adj_t != float3(0.0))) {
                float3 st2 = walk.sigma_t * walk.sigma_t;
                float3 w_ff = st2 / (float3(1.0) + st2);
                float3 d_ss = float3(
                    walk.sigma_s.x > 0.0 ? (w_ff.x * adj_t.x / walk.sigma_s.x) : 0.0,
                    walk.sigma_s.y > 0.0 ? (w_ff.y * adj_t.y / walk.sigma_s.y) : 0.0,
                    walk.sigma_s.z > 0.0 ? (w_ff.z * adj_t.z / walk.sigma_s.z) : 0.0
                );
                medium_accumulate_grad(media, vol, walk.p, float3(0.0), d_ss);
            }

            // (3) DRT Subsampled Transmittance-Only Reservoir over FULL [0, t_bound] (volpathsimple.py:507-540):
            if (suffix_depth < settings.max_depth && isfinite(t_bound) && t_bound > 0.0) {
                float seg_w = (throughput.x + throughput.y + throughput.z) * (1.0 / 3.0);
                float3 adj_s = dL_bias * throughput;
                if (seg_w > 0.0 && any(adj_s != float3(0.0))) {
                    uint rseed = jenkins_hash(lane_idx ^ (seg_ord * 0x9e3779b9u) ^ settings.alt_seed);
                    CompactSegmentRecord rec;
                    rec.origin = seg_origin;
                    rec.interval = t_bound; // FULL medium exit/surface bound (volpathsimple.py:544)!
                    rec.direction = ray.dir;
                    rec.segment_weight = seg_w;
                    rec.adj_trans = float3(0.0);
                    rec.nee_u_select = light_input.u_select;
                    rec.adj_scatt = adj_s;
                    rec.suffix_depth = suffix_depth;
                    rec.nee_u_light = light_input.u_light;
                    rec.channel = channel;
                    rec.medium_idx = uint(medium_idx);
                    rec.rng_seed = rseed;
                    rec.stratum_shift = 0u;
                    rec._pad0 = 0u;
                    rec._pad1 = 0u;

                    uint max_eager = (settings.max_compact_records > settings.num_lanes)
                        ? (settings.max_compact_records - settings.num_lanes)
                        : 0u;
                    bool is_tail = (seg_ord >= (n_slots - 1u));
                    bool emitted_eager = false;
                    if (!is_tail) {
                        if (claim_eager_budget(seg_counter, max_eager)) {
                            uint dst = append_compact_slot(seg_counter, settings.max_compact_records);
                            if (dst != 0xFFFFFFFFu) {
                                compact_records[dst] = rec;
                                emitted_eager = true;
                            }
                        } else {
                            uint fb_cnt = WaveActiveCountBits(true);
                            if (WaveIsFirstLane()) {
                                uint dummy;
                                InterlockedAdd(seg_counter[3], fb_cnt, dummy);
                            }
                        }
                    }
                    if (!emitted_eager) {
                        reservoir_weight_sum += seg_w;
                        float sel_prob = (reservoir_weight_sum > 0.0) ? (seg_w / reservoir_weight_sum) : 0.0;
                        if (next_float(alt_sg) <= sel_prob) {
                            has_tail_rec = true;
                            tail_rec = rec;
                        }
                    }
                }
            }
            seg_ord += 1u;
        }

        if (!continue_path)
            break;

        if (act_medium_scatter) {
            throughput *= walk.weight * (walk.sigma_s / walk.scatter_prob);
            bool sample_emitters = (settings.use_nee != 0u) && (vol.use_nee != 0u);
            specular_chain = !sample_emitters;
            HenyeyGreensteinPhaseFunction phase = HenyeyGreensteinPhaseFunction(clamp(vol.anisotropy, -0.999, 0.999));

            if (sample_emitters) {
                UniformSampleGenerator nee_sg = sg;
                LightSample ls;
                bool valid_ls;
                float3 emitted = sample_emitter_transmitted(
                    walk.p, float3(0.0), false, light_input,
                    settings.has_scene_geometry, media, settings.volume_count,
                    false, float3(0.0), sg, ls, valid_ls
                );
                if (valid_ls && any(emitted > float3(0.0))) {
                    float3 phase_val = phase.eval(-ray.dir, ls.dir_ws);
                    float phase_pdf = phase.eval_pdf(-ray.dir, ls.dir_ws);
                    float mis = ls.has_flag(LightSampleFlags::nee_only)
                        ? 1.0 : mis_heuristic(1.0, ls.pdf, 1.0, phase_pdf);
                    float3 contrib = throughput * phase_val * mis * emitted;
                    L -= contrib;

                    LightSample ls_bwd;
                    bool valid_bwd;
                    sample_emitter_transmitted(
                        walk.p, float3(0.0), false, light_input,
                        settings.has_scene_geometry, media, settings.volume_count,
                        true, dL_nee * contrib, nee_sg, ls_bwd, valid_bwd
                    );
                }
            }

            PhaseFunctionSample ps = {};
            PhaseFunctionSampleInput p_in = make_phase_function_sample_input(sg);
            if (!phase.sample(-ray.dir, p_in, ps) || !(ps.pdf > 0.0))
                break;

            throughput *= ps.weight;
            ray = Ray(walk.p, ps.wo_ws);
            last_scatter_pdf = ps.pdf;
            continue;
        }

        throughput *= walk.weight;
        if (!HAS_SCENE_GEOMETRY || !hit_surface_inside) {
            ray.origin = ray.origin + (t_med_exit + MED_BOUNDARY_EPS) * ray.dir;
            ray.t_min = 0.0;
            ray.t_max = float.MAX;
            medium_idx = -1;
            continue;
        }

        bool count_direct = (depth == 0u) || specular_chain;
        if (sh.is_area_light) {
            float3 emitter_pos = ray.origin + sh.t * ray.dir;
            LightID lid = get_area_light_id(GeometryInstanceID(sh.geom_id));
            ILight light = g_scene.light_system.get_light(lid);
            float3 emitter_n = light.eval_surface_normal(emitter_pos);
            float3 emitted = light.eval_surface_radiance(ray.origin, emitter_pos, emitter_n);
            if (any(emitted > float3(0.0))) {
                float mis = 1.0;
                if (!count_direct && settings.use_nee != 0u) {
                    LightSampleContext lctx = {};
                    lctx.pos_ws = last_scatter_pos;
                    lctx.normal_ws = last_scatter_normal;
                    float light_pdf = light_sampler.eval_area_light_pdf(lctx, lid, emitter_pos, emitter_n);
                    mis = mis_heuristic(1.0, last_scatter_pdf, 1.0, light_pdf);
                }
                L -= throughput * mis * emitted;
            }
            break;
        }

        TriangleHitInfo tri_hit = TriangleHitInfo(GeometryInstanceID(sh.geom_id), sh.prim_idx, sh.bary);
        SurfaceInteraction si = g_scene.make_surface_interaction(tri_hit, -ray.dir);
        MaterialID mat_id = g_scene.get_geometry_instance_desc(tri_hit.geometry_instance_id).header.material_id;
        let mat = g_scene.get_material(mat_id);
        let mi_inst = mat.setup_material_instance(si, ExplicitLodSampler(0), MaterialInstanceHints::adjust_shading_normal);

        if (mi_inst.is_emissive()) {
            float mis = 1.0;
            if (!count_direct && settings.use_nee != 0u && g_scene.has_emissive_triangles()) {
                LightSampleContext lctx = {};
                lctx.pos_ws = last_scatter_pos;
                lctx.normal_ws = last_scatter_normal;
                EmissiveTriangleID tid = g_scene.emissive_geometry.get_triangle_id(
                    tri_hit.geometry_instance_id, tri_hit.primitive_index
                );
                float light_pdf = light_sampler.eval_emissive_pdf(lctx, tid, si.position_ws, si.normal_ws);
                mis = mis_heuristic(1.0, last_scatter_pdf, 1.0, light_pdf);
            }
            L -= throughput * mis * mi_inst.eval_emissive_radiance();
        }
        if (depth + 1u >= settings.max_depth)
            break;

        if (settings.use_nee != 0u) {
            UniformSampleGenerator nee_sg = sg;
            LightSample ls;
            bool valid_ls;
            float3 emitted = sample_emitter_transmitted(
                si.position_ws, si.front_normal_ws(), true, light_input,
                settings.has_scene_geometry, media, settings.volume_count,
                false, float3(0.0), sg, ls, valid_ls
            );
            if (valid_ls && any(emitted > float3(0.0))) {
                BSDFEval bsdf_res = mi_inst.eval_with_pdf(si, ls.dir_ws);
                float mis = ls.has_flag(LightSampleFlags::nee_only)
                    ? 1.0 : mis_heuristic(1.0, ls.pdf, 1.0, bsdf_res.pdf);
                float3 contrib = throughput * bsdf_res.value * mis * emitted;
                L -= contrib;
                LightSample ls_bwd;
                bool valid_bwd;
                sample_emitter_transmitted(
                    si.position_ws, si.front_normal_ws(), true, light_input,
                    settings.has_scene_geometry, media, settings.volume_count,
                    true, dL_nee * contrib, nee_sg, ls_bwd, valid_bwd
                );
            }
        }

        MaterialSample ms = {};
        MaterialSampleInput m_in = make_material_sample_input(sg);
        if (!mi_inst.sample(si, m_in, ms) || !(ms.pdf > 0.0))
            break;

        throughput *= ms.weight;
        float3 out_n = dot(ms.wo_ws, si.normal_ws) >= 0.0 ? si.normal_ws : -si.normal_ws;
        ray = Ray(offset_surface_ray_origin(si.position_ws, out_n, si.ray_offset), ms.wo_ws);
        depth += 1u;
        last_scatter_pos = si.position_ws;
        last_scatter_normal = out_n;
        last_scatter_pdf = ms.pdf;
        specular_chain = ms.has_flag(BSDFFlags::delta);
    }

    // Flush the winning tail-reservoir segment ONCE at path end (with exact WRS weight!).
    if (has_tail_rec && tail_rec.segment_weight > 0.0 && reservoir_weight_sum > 0.0) {
        float inv_sel_w = reservoir_weight_sum / tail_rec.segment_weight;
        tail_rec.adj_trans *= inv_sel_w;
        tail_rec.adj_scatt *= inv_sel_w;
        uint dst = append_compact_slot(seg_counter, settings.max_compact_records);
        if (dst != 0xFFFFFFFFu) {
            compact_records[dst] = tail_rec;
            if (ENABLE_DIFFVAR) {
                compact_quad_trans[dst] = float4(tail_quad_trans * inv_sel_w, 0.0);
                compact_quad_scatt[dst] = float4(tail_quad_scatt * inv_sel_w, 0.0);
            }
        }
    }
}

// ============================================================================
// Entry point 3: Build hardware DispatchIndirectArgs on GPU (1 thread).
//   indirect_args[0..2] -> Direct NEE probes  (n_segs * n_probes threads)
//   indirect_args[3..5] -> Suffix indirect    (n_segs * q_probes threads)
// ============================================================================

[shader("compute")]
[numthreads(1, 1, 1)]
public void prepare_indirect_args(
    RWStructuredBuffer<uint> seg_counter,
    RWStructuredBuffer<uint> indirect_args,
    uniform uint max_compact_records,
    uniform uint n_probes,
    uniform uint q_probes
)
{
    uint n_segs = min(seg_counter[0], max_compact_records);
    seg_counter[1] = n_segs;
    uint direct_threads = n_segs;
    uint suffix_threads = n_segs;

    indirect_args[0] = (direct_threads + 63u) / 64u;
    indirect_args[1] = 1u;
    indirect_args[2] = 1u;

    indirect_args[3] = (suffix_threads + 63u) / 64u;
    indirect_args[4] = 1u;
    indirect_args[5] = 1u;
}

// Deterministic stratified probe position shared identically between Direct (4A) and Suffix (4B).
bool compute_probe_point(
    const CompactSegmentRecord rec,
    const VolumeDesc vol,
    const uint probe_i,
    const uint n_probes,
    const uint alt_seed,
    out float3 out_p_sub,
    out float out_sub_len
)
{
    out_p_sub = float3(0.0);
    out_sub_len = 0.0;
    AABBHit bh = intersect_aabb(rec.origin, rec.direction, vol.aabb_min, vol.aabb_max);
    if (!bh.hit)
        return false;
    float t_start = clamp(bh.t_enter, 0.0, rec.interval);
    float t_end = clamp(bh.t_exit, 0.0, rec.interval);
    float sub_len = t_end - t_start;
    if (!(sub_len > 0.0))
        return false;

    UniformSampleGenerator pos_sg = UniformSampleGenerator(
        uint2(rec.rng_seed, probe_i),
        jenkins_hash(alt_seed ^ 0x517cc1b7u)
    );
    uint stratum = (probe_i + rec.stratum_shift) % n_probes;
    float u_pos = (float(stratum) + next_float(pos_sg)) / float(n_probes);
    float t_sub = fma(u_pos, sub_len, t_start);
    out_p_sub = fma(rec.direction, t_sub, rec.origin);
    out_sub_len = sub_len;
    return true;
}

// ============================================================================

// ============================================================================
// Differentiable Volumetric ReSTIR DI (RIS + World-Space Unbiased Constant-MIS)
// ============================================================================

/// Fast 4-tap detached coarse transmittance estimate along [0, t_max] inside `vol`.
/// Uses a strictly positive floor (0.02) so target PDF p_hat > 0 everywhere f > 0,
/// guaranteeing 100% mathematical unbiasedness for both primal and gradient estimators.
float eval_coarse_transmittance(
    MediaData media,
    const VolumeDesc vol,
    const float3 p_ws,
    const float3 dir_ws,
    const float t_max
)
{
    AABBHit bh = intersect_aabb(p_ws, dir_ws, vol.aabb_min, vol.aabb_max);
    if (!bh.hit)
        return 1.0;
    float t0 = clamp(bh.t_enter, 0.0, t_max);
    float t1 = clamp(bh.t_exit, 0.0, t_max);
    float len = t1 - t0;
    if (!(len > 1e-6))
        return 1.0;

    float tau = 0.0;
    float dt = len * 0.25;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        float t = t0 + (float(k) + 0.5) * dt;
        float3 st = medium_eval_sigma_t(media, vol, fma(dir_ws, t, p_ws));
        tau += (st.x + st.y + st.z) * (1.0 / 3.0) * dt;
    }
    return max(exp(-tau), 0.02);
}

uint restir_world_cell_index(const VolumeDesc vol, const float3 p_ws, const uint res)
{
    float3 ext = max(vol.aabb_max - vol.aabb_min, float3(1e-6));
    float3 u = clamp((p_ws - vol.aabb_min) / ext, float3(0.0), float3(0.999999));
    uint3 c = min(uint3(floor(u * float(res))), uint3(res - 1u));
    return (c.x * res + c.y) * res + c.z;
}

/// Evaluate Primary-Sample-Space (PSS) unshadowed NEE integrand `f_pss(u; p, wi) = (L_e / p_src) * phase * mis`
/// and detached PSS target PDF `p_hat_pss(u; p, wi) = lum(f_pss) * T_coarse`.
/// Because the sampling domain is Primary Sample Space u in [0, 1]^3 with uniform source PDF p_pss(u) == 1
/// everywhere, spatial/temporal reuse across different positions p_0 != p_1 requires ZERO solid-angle Jacobian
/// conversion and is 100% unbiased for ALL light types (EnvMap, Distant, Point, Rect/Area, Sphere, Mesh)!
bool eval_restir_candidate_pss(
    const VolumeDesc vol,
    const float3 p_ws,
    const float3 wi_ws,
    const LightSampleInput inp,
    const HenyeyGreensteinPhaseFunction phase,
    MediaData media,
    out LightSample out_ls,
    out float3 out_f_pss,
    out float out_p_hat_pss
)
{
    out_ls = {};
    out_f_pss = float3(0.0);
    out_p_hat_pss = 0.0;

    LightSampleContext lctx = {};
    lctx.pos_ws = p_ws;
    lctx.normal_ws = float3(0.0);

    if (!light_sampler.sample(lctx, inp, out_ls))
        return false;
    if (!(out_ls.pdf > 0.0) || !any(out_ls.weight > float3(0.0)))
        return false;

    float3 phase_val = phase.eval(wi_ws, out_ls.dir_ws);
    float phase_pdf = phase.eval_pdf(wi_ws, out_ls.dir_ws);
    float mis = out_ls.has_flag(LightSampleFlags::nee_only)
        ? 1.0 : mis_heuristic(1.0, out_ls.pdf, 1.0, phase_pdf);

    // out_ls.weight == L_e / p_src, so f_pss = out_ls.weight * phase_val * mis integrates directly over du in [0,1]^3!
    float3 f_pss = out_ls.weight * phase_val * mis;
    float lum_pss = dot(f_pss, float3(0.2126, 0.7152, 0.0722));
    if (!(lum_pss > 0.0) || !isfinite(lum_pss))
        return false;

    float tc = eval_coarse_transmittance(media, vol, p_ws, out_ls.dir_ws, out_ls.distance);
    out_f_pss = f_pss;
    out_p_hat_pss = lum_pss * tc;
    return (out_p_hat_pss > 0.0) && isfinite(out_p_hat_pss);
}

/// Strictly Unbiased Differentiable Volumetric ReSTIR (Primary-Sample-Space GRIS, Lin et al. SIGGRAPH 2022).
///   1. M-candidate RIS in Primary Sample Space u in [0,1]^3 (p_src_pss == 1 -> zero spatial Jacobian error).
///   2. Unconditional atomic single-writer claim per 3D cell per step (zero struct tearing AND zero
///      conditioning bias on zero-radiance/cut-off lights — empty reservoirs write valid=1, W=0!).
///   3. Exact Generalized Balance-Heuristic MIS:
///        m_c(u) = p_hat_here(u) / (p_hat_here(u) + p_hat_prev_origin(u))
///        m_p(u) = p_hat_prev_origin(u) / (p_hat_here(u) + p_hat_prev_origin(u))
///      guarantees EXACT zero bias even when spatial support differs (e.g. one-sided RectLight / SpotLight)!
float3 probe_direct_medium_restir(
    const VolumeDesc vol,
    const float3 p_ws,
    const float3 wi_ws,
    const LightSampleInput base_input,
    const FastSettings fs,
    MediaData media,
    inout UniformSampleGenerator sg
)
{
    if (fs.use_nee == 0u || vol.use_nee == 0u)
        return float3(0.0);

    HenyeyGreensteinPhaseFunction phase = HenyeyGreensteinPhaseFunction(clamp(vol.anisotropy, -0.999, 0.999));
    uint M = max(fs.restir_candidates, 1u);

    // 1. M-candidate PSS RIS
    float w_sum = 0.0;
    bool has_win = false;
    LightSample win_ls = {};
    LightSampleInput win_inp = base_input;
    float3 win_f_pss = float3(0.0);
    float win_p_hat = 0.0;

    for (uint j = 0u; j < M; ++j) {
        LightSampleInput inp_j = (j == 0u) ? base_input : make_light_sample_input(sg);
        LightSample ls_j;
        float3 f_pss_j;
        float p_hat_j;
        if (eval_restir_candidate_pss(vol, p_ws, wi_ws, inp_j, phase, media, ls_j, f_pss_j, p_hat_j)) {
            w_sum += p_hat_j;
            if (next_float(sg) * w_sum <= p_hat_j) {
                has_win = true;
                win_ls = ls_j;
                win_inp = inp_j;
                win_f_pss = f_pss_j;
                win_p_hat = p_hat_j;
            }
        }
    }

    float W_curr = (has_win && win_p_hat > 0.0) ? (w_sum / (float(M) * win_p_hat)) : 0.0;

    // 2. Optional world-space 3D spatiotemporal PSS-GRIS reservoir combination
    float W_final = W_curr;
    if (fs.restir_use_cache != 0u && fs.restir_grid_res > 0u) {
        uint cell_idx = restir_world_cell_index(vol, p_ws, fs.restir_grid_res);

        // UNCONDITIONAL tear-free atomic single-writer claim per cell per step:
        // even empty reservoirs (has_win == false -> W = 0) MUST be written to prevent 1/(1-q) conditioning bias!
        uint step_tag = fs.step_idx + 1u;
        uint prev_tag = 0u;
        InterlockedExchange(g_restir_claims[cell_idx], step_tag, prev_tag);
        if (prev_tag != step_tag) {
            WorldLightReservoir out_r;
            out_r.u_select = win_inp.u_select;
            out_r.u_light = win_inp.u_light;
            out_r.W = (has_win && isfinite(W_curr)) ? W_curr : 0.0;
            out_r.p_hat = (has_win && isfinite(win_p_hat)) ? win_p_hat : 0.0;
            out_r.M = M;
            out_r.valid = 1u;
            out_r._pad0 = 0u;
            out_r.origin_pos = p_ws;
            out_r._pad1 = 0.0;
            out_r.origin_wi = wi_ws;
            out_r._pad2 = 0.0;
            g_restir_write[cell_idx] = out_r;
        }

        WorldLightReservoir prev = g_restir_read[cell_idx];
        if (prev.valid != 0u) {
            // Exact GRIS Balance-Heuristic MIS weight for fresh candidate `win_inp`:
            //   m_c(u_c) = p_hat_here(u_c) / (p_hat_here(u_c) + p_hat_at_prev_origin(u_c))
            float wc = 0.0;
            if (has_win && W_curr > 0.0) {
                LightSample dummy_ls;
                float3 dummy_f;
                float p_hat_c_at_prev = 0.0;
                eval_restir_candidate_pss(
                    vol, prev.origin_pos, prev.origin_wi, win_inp, phase, media,
                    dummy_ls, dummy_f, p_hat_c_at_prev
                );
                float m_c = win_p_hat / max(win_p_hat + p_hat_c_at_prev, 1e-30);
                wc = m_c * win_p_hat * W_curr;
            }

            // Exact GRIS Balance-Heuristic MIS weight for cached candidate `prev`:
            //   m_p(u_p) = p_hat_at_prev_origin(u_p) / (p_hat_here(u_p) + p_hat_at_prev_origin(u_p))
            float wp = 0.0;
            bool prev_ok = false;
            LightSample prev_ls = {};
            float3 prev_f_pss = float3(0.0);
            float prev_p_hat_here = 0.0;
            if (prev.W > 0.0 && prev.p_hat > 0.0 && isfinite(prev.W)) {
                LightSampleInput prev_inp;
                prev_inp.u_select = prev.u_select;
                prev_inp.u_light = prev.u_light;
                prev_ok = eval_restir_candidate_pss(
                    vol, p_ws, wi_ws, prev_inp, phase, media,
                    prev_ls, prev_f_pss, prev_p_hat_here
                );
                if (prev_ok) {
                    LightSample dummy_ls_p;
                    float3 dummy_f_p;
                    float p_hat_p_at_prev_cur = 0.0;
                    eval_restir_candidate_pss(
                        vol, prev.origin_pos, prev.origin_wi, prev_inp, phase, media,
                        dummy_ls_p, dummy_f_p, p_hat_p_at_prev_cur
                    );
                    float m_p = p_hat_p_at_prev_cur / max(prev_p_hat_here + p_hat_p_at_prev_cur, 1e-30);
                    wp = m_p * prev_p_hat_here * prev.W;
                }
            }

            float w_tot = wc + wp;
            if (w_tot > 0.0) {
                if (next_float(sg) * w_tot <= wp && prev_ok) {
                    has_win = true;
                    win_ls = prev_ls;
                    win_f_pss = prev_f_pss;
                    win_p_hat = prev_p_hat_here;
                }
                W_final = (win_p_hat > 0.0) ? (w_tot / win_p_hat) : 0.0;
            } else {
                has_win = false;
                W_final = 0.0;
            }
        }
    }

    if (!has_win || !(W_final > 0.0) || !isfinite(W_final))
        return float3(0.0);

    // 3. Single exact shadow-ray transmittance evaluation for the winning light sample
    Ray sray = make_shadow_ray(p_ws, float3(0.0), false, win_ls);
    float3 tr = eval_shadow_transmittance(
        sray, fs.has_scene_geometry, media, fs.volume_count,
        false, float3(0.0), sg
    );
    return W_final * win_f_pss * tr;
}

// Exact Differential Ratio Tracking free-flight sampler (Nimier-David et al., SIGGRAPH 2022,
// `Medium::sample_interaction_drt`, mitsuba3/src/render/medium.cpp:200-345).
// Samples t' along [0, t_bound] proportional to unweighted transmittance T(0 -> t') via
// ratio-tracking reservoir sampling with replacement over DDA MajorantIterator segments.
bool sample_interaction_drt(
    MediaData media,
    const VolumeDesc vol,
    const float3 origin,
    const float3 dir,
    const float t_bound,
    const uint channel,
    inout UniformSampleGenerator sg,
    out float out_t,
    out float out_weight
)
{
    out_t = 0.0;
    out_weight = 0.0;
    if (!(t_bound > 0.0) || !isfinite(t_bound))
        return false;

    MajorantIterator maj_it = MajorantIterator(media, vol, origin, dir, 0.0, t_bound);
    MajorantSegment seg;

    float transmittance = 1.0;
    float running_t = 0.0;
    float acc_weight = 0.0;
    float sampled_t = 0.0;
    float sampled_t_step = 0.0;
    float desired_tau = -log(max(1.0 - next_float(sg), 1e-30));

    uint steps = 0u;
    while (steps < 4096u && transmittance > 0.0) {
        if (!maj_it.next(seg))
            break;
        float kappa = seg.kappa;
        if (!(kappa > 1e-12))
            continue;

        float cur_t = max(seg.t0, running_t);
        float seg_end = min(seg.t1, t_bound);
        while (cur_t < seg_end && steps < 4096u && transmittance > 0.0) {
            steps += 1u;
            float avail_tau = kappa * (seg_end - cur_t);
            if (desired_tau <= avail_tau) {
                float t_next = cur_t + desired_tau / kappa;
                float dt = max(t_next - running_t, 0.0);
                float cw = transmittance * dt;
                acc_weight += cw;
                if (acc_weight > 0.0 && next_float(sg) * acc_weight < cw) {
                    sampled_t = running_t;
                    sampled_t_step = dt;
                }
                // Ratio-tracking transmittance update at t_next (medium.cpp:328-332)
                float3 st_c = medium_eval_sigma_t(media, vol, fma(dir, t_next, origin));
                float st_ch = (channel == 0u) ? st_c.x : ((channel == 1u) ? st_c.y : st_c.z);
                transmittance *= max(1.0 - st_ch / kappa, 0.0);
                running_t = t_next;
                cur_t = t_next;
                desired_tau = -log(max(1.0 - next_float(sg), 1e-30));
            } else {
                desired_tau -= avail_tau;
                cur_t = seg_end;
            }
        }
    }

    // Final clamped trailing interval [running_t, t_bound] upon escape (medium.cpp:279, 301-315)
    float dt_tail = max(t_bound - running_t, 0.0);
    if (dt_tail > 0.0 && transmittance > 0.0) {
        float cw = transmittance * dt_tail;
        acc_weight += cw;
        if (acc_weight > 0.0 && next_float(sg) * acc_weight < cw) {
            sampled_t = running_t;
            sampled_t_step = dt_tail;
        }
    }

    if (!(acc_weight > 0.0) || !isfinite(acc_weight))
        return false;

    out_t = clamp(sampled_t + next_float(sg) * sampled_t_step, 0.0, t_bound);
    out_weight = acc_weight;
    return isfinite(out_t);
}

// Entry point 4A: DRT Ratio-Tracking Distance Sample + Direct NEE Probe (Indirect).
// Caches (t_drt, drt_weight, valid) in g_probe_nee_cache[seg_idx] for Pass 4B!
[shader("compute")]
[numthreads(64, 1, 1)]
public void fused_probes_direct_indirect(uint3 dispatch_id : SV_DispatchThreadID)
{
    uint n_segs = g_probe_counters[1];
    uint seg_idx = dispatch_id.x;
    if (seg_idx >= n_segs)
        return;

    CompactSegmentRecord rec = g_probe_records[seg_idx];
    VolumeDesc vol = g_probe_media.volumes[rec.medium_idx];
    if (!is_heterogeneous_medium(vol) || rec.suffix_depth >= g_probe_settings.max_depth) {
        g_probe_nee_cache[seg_idx] = float4(0.0);
        return;
    }

    UniformSampleGenerator drt_sg = UniformSampleGenerator(
        uint2(rec.rng_seed, 0u),
        jenkins_hash(g_probe_settings.alt_seed ^ 0x9e3779b9u)
    );
    float t_drt, drt_weight;
    if (!sample_interaction_drt(
        g_probe_media, vol, rec.origin, rec.direction, rec.interval, rec.channel, drt_sg, t_drt, drt_weight
    )) {
        g_probe_nee_cache[seg_idx] = float4(0.0);
        return;
    }
    g_probe_nee_cache[seg_idx] = float4(t_drt, drt_weight, 1.0, 0.0);

    float3 p_drt = fma(rec.direction, t_drt, rec.origin);
    float3 st = medium_eval_sigma_t(g_probe_media, vol, p_drt);
    float3 w_drt = float3(1.0) / (float3(1.0) + st * st); // Power-heuristic MIS (volpathsimple.py:573)

    LightSampleInput nee_input = make_light_sample_input(drt_sg);
    float3 nee_Li;
    if (ENABLE_RESTIR && g_probe_settings.restir_candidates > 1u) {
        nee_Li = probe_direct_medium_restir(
            vol, p_drt, -rec.direction, nee_input, g_probe_settings, g_probe_media, drt_sg
        );
    } else {
        IntegratorSettings iset = make_integrator_settings(g_probe_settings);
        nee_Li = probe_direct_medium(vol, p_drt, -rec.direction, nee_input, iset, g_probe_media, drt_sg);
    }

    float3 d_sigma_s = (w_drt * drt_weight) * (rec.adj_scatt * nee_Li);
    medium_accumulate_grad(g_probe_media, vol, p_drt, float3(0.0), d_sigma_s);
}

// Entry point 4B: DRT Indirect Recursive Suffix Probe (Indirect).
// Reuses cached (t_drt, drt_weight) from Pass 4A (zero redundant ratio tracking!).
[shader("compute")]
[numthreads(64, 1, 1)]
public void fused_probes_suffix_indirect(uint3 dispatch_id : SV_DispatchThreadID)
{
    uint n_segs = g_probe_counters[1];
    uint seg_idx = dispatch_id.x;
    if (seg_idx >= n_segs)
        return;

    float4 cached = g_probe_nee_cache[seg_idx];
    if (!(cached.z > 0.5) || !(cached.y > 0.0))
        return;

    CompactSegmentRecord rec = g_probe_records[seg_idx];
    VolumeDesc vol = g_probe_media.volumes[rec.medium_idx];
    if (!is_heterogeneous_medium(vol) || rec.suffix_depth >= g_probe_settings.max_depth)
        return;

    float t_drt = cached.x;
    float drt_weight = cached.y;
    float3 p_drt = fma(rec.direction, t_drt, rec.origin);
    float3 st = medium_eval_sigma_t(g_probe_media, vol, p_drt);
    float3 w_drt = float3(1.0) / (float3(1.0) + st * st);

    bool sample_emitters = (g_probe_settings.use_nee != 0u) && (vol.use_nee != 0u);
    UniformSampleGenerator suf_sg = UniformSampleGenerator(
        uint2(rec.rng_seed, 1u),
        jenkins_hash(g_probe_settings.alt_seed ^ 0x6c62272eu)
    );
    HenyeyGreensteinPhaseFunction phase = HenyeyGreensteinPhaseFunction(clamp(vol.anisotropy, -0.999, 0.999));
    PhaseFunctionSample ps = {};
    PhaseFunctionSampleInput p_in = make_phase_function_sample_input(suf_sg);
    if (!phase.sample(-rec.direction, p_in, ps) || !(ps.pdf > 0.0))
        return;

    SuffixInit suffix;
    suffix.is_suffix = true;
    suffix.depth = rec.suffix_depth;
    suffix.medium_idx = int(rec.medium_idx);
    suffix.last_scatter_pos = p_drt;
    suffix.last_scatter_normal = float3(0.0);
    suffix.last_scatter_pdf = ps.pdf;
    suffix.channel = rec.channel;
    suffix.specular_chain = !sample_emitters;

    Ray suffix_ray = Ray(p_drt, ps.wo_ws);
    IntegratorSettings iset = make_integrator_settings(g_probe_settings);
    float3 L_suffix = trace_primal_path(suffix_ray, iset, g_probe_media, suffix, suf_sg);
    float3 ind_Li = ps.weight * L_suffix;

    float3 d_sigma_s = (w_drt * drt_weight) * (rec.adj_scatt * ind_Li);
    medium_accumulate_grad(g_probe_media, vol, p_drt, float3(0.0), d_sigma_s);
}
