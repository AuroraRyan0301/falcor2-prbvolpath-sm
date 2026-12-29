// SPDX-License-Identifier: Apache-2.0
// Real Bit-Packed INT4 & INT2 2x2x2 Micro-Block Volume Storage, Unbiased Stochastic Rounding,
// Direct Quantized Trilinear Evaluation, and Block-Scaled Low-Bit Gradient Compression.
//
// Memory compression vs FP32:
//   - INT4: 8 voxels (2x2x2 micro-block) in 1 uint32 + 4B half2 scale per 4^3 block -> ~7.1x compression
//   - INT2: 16 voxels (2 micro-blocks)   in 1 uint32 + 4B half2 scale per 4^3 block -> ~12.8x compression
// Entire 128^3 and 256^3 volumes stay L2-cache-resident during volumetric delta tracking!

module quantized_volume;

import slangpy;

// Global bindings consumed directly by `volume.slang` when VOLUME_QUANT_MODE != 0.
// Dead-code-eliminated when VOLUME_QUANT_MODE == 0 (FP32 default).
public StructuredBuffer<uint> g_q_sigma_words;
public StructuredBuffer<uint> g_q_sigma_scales;   // Packed half2 (min_val, scale) per 4^3 block
public StructuredBuffer<uint> g_q_albedo_words;   // 3 words per 2x2x2 (INT4) or per two 2x2x2 (INT2)
public StructuredBuffer<uint> g_q_albedo_scales;  // 3 x packed half2 per 4^3 block (R, G, B)

// ============================================================================
// Half2 Packing Helpers (exact IEEE-754 float16 pair in 1 uint32)
// ============================================================================

public uint pack_half2(const float a, const float b)
{
    uint ha = f32tof16(a) & 0xFFFFu;
    uint hb = f32tof16(b) & 0xFFFFu;
    return ha | (hb << 16u);
}

public float2 unpack_half2(const uint packed)
{
    return float2(f16tof32(packed & 0xFFFFu), f16tof32((packed >> 16u) & 0xFFFFu));
}

float quant_rng_float(const uint idx, const uint seed)
{
    uint h = idx * 747796405u + seed * 2891336453u + 277803737u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h ^= (h >> 22u);
    return float(h >> 8u) * (1.0 / 16777216.0);
}

uint scale_block_index(const uint x, const uint y, const uint z, const uint3 dims)
{
    uint3 sdims = (dims + uint3(3u)) >> 2u;
    return ((x >> 2u) * sdims.y + (y >> 2u)) * sdims.z + (z >> 2u);
}

uint micro_block_index(const uint x, const uint y, const uint z, const uint3 dims)
{
    uint3 mdims = (dims + uint3(1u)) >> 1u;
    return ((x >> 1u) * mdims.y + (y >> 1u)) * mdims.z + (z >> 1u);
}

uint micro_sub_index(const uint x, const uint y, const uint z)
{
    return ((x & 1u) << 2u) | ((y & 1u) << 1u) | (z & 1u); // 0..7
}

// ============================================================================
// Direct Bit-Packed Voxel Load & Trilinear Evaluation (INT4 & INT2)
// ============================================================================

public float load_quant_sigma_voxel(
    const uint3 dims,
    const uint x,
    const uint y,
    const uint z,
    const uint bits
)
{
    uint sb = scale_block_index(x, y, z, dims);
    float2 ms = unpack_half2(g_q_sigma_scales[sb]);
    uint mb = micro_block_index(x, y, z, dims);
    uint sub = micro_sub_index(x, y, z);

    uint q;
    if (bits == 4u) {
        uint word = g_q_sigma_words[mb];
        q = (word >> (sub * 4u)) & 0xFu;
    } else {
        // INT2: 2 micro-blocks (16 voxels) packed per uint32
        uint word = g_q_sigma_words[mb >> 1u];
        uint shift = ((mb & 1u) * 8u + sub) * 2u;
        q = (word >> shift) & 0x3u;
    }
    return fma(float(q), ms.y, ms.x);
}

public float3 load_quant_albedo_voxel(
    const uint3 dims,
    const uint x,
    const uint y,
    const uint z,
    const uint bits
)
{
    uint sb = scale_block_index(x, y, z, dims) * 3u;
    float2 ms_r = unpack_half2(g_q_albedo_scales[sb + 0u]);
    float2 ms_g = unpack_half2(g_q_albedo_scales[sb + 1u]);
    float2 ms_b = unpack_half2(g_q_albedo_scales[sb + 2u]);

    uint mb = micro_block_index(x, y, z, dims);
    uint sub = micro_sub_index(x, y, z);

    uint qr, qg, qb;
    if (bits == 4u) {
        uint base = mb * 3u;
        uint sh = sub * 4u;
        qr = (g_q_albedo_words[base + 0u] >> sh) & 0xFu;
        qg = (g_q_albedo_words[base + 1u] >> sh) & 0xFu;
        qb = (g_q_albedo_words[base + 2u] >> sh) & 0xFu;
    } else {
        uint base = (mb >> 1u) * 3u;
        uint sh = ((mb & 1u) * 8u + sub) * 2u;
        qr = (g_q_albedo_words[base + 0u] >> sh) & 0x3u;
        qg = (g_q_albedo_words[base + 1u] >> sh) & 0x3u;
        qb = (g_q_albedo_words[base + 2u] >> sh) & 0x3u;
    }
    return float3(
        fma(float(qr), ms_r.y, ms_r.x),
        fma(float(qg), ms_g.y, ms_g.x),
        fma(float(qb), ms_b.y, ms_b.x)
    );
}

/// Fast cell-centered trilinear evaluation directly from bit-packed INT4/INT2 buffers.
/// When all 8 corners fall inside a single 2x2x2 micro-block (exact block hit), fetches only ONE
/// uint32 word total (8x memory transaction reduction!).
public float3 trilinear_quant_eval_sigma(const uint3 dims, const float3 u_coord, const uint bits)
{
    float3 dims_f = float3(dims);
    float3 coord = clamp(u_coord * dims_f - float3(0.5), float3(0.0), max(dims_f - float3(1.0), float3(0.0)));
    uint3 i0 = uint3(floor(coord));
    uint3 i1 = min(i0 + uint3(1u), dims - uint3(1u));
    float3 f = coord - float3(i0);
    float3 omf = float3(1.0) - f;

    // Fast path: all 8 trilinear corners live in the EXACT same 2x2x2 micro-block (1 uint32 load!)
    if (((i0.x >> 1u) == (i1.x >> 1u)) && ((i0.y >> 1u) == (i1.y >> 1u)) && ((i0.z >> 1u) == (i1.z >> 1u))) {
        uint sb = scale_block_index(i0.x, i0.y, i0.z, dims);
        float2 ms = unpack_half2(g_q_sigma_scales[sb]);
        uint mb = micro_block_index(i0.x, i0.y, i0.z, dims);
        float val;
        if (bits == 4u) {
            uint w = g_q_sigma_words[mb];
            float c000 = float((w >> 0u)  & 0xFu);
            float c001 = float((w >> 4u)  & 0xFu);
            float c010 = float((w >> 8u)  & 0xFu);
            float c011 = float((w >> 12u) & 0xFu);
            float c100 = float((w >> 16u) & 0xFu);
            float c101 = float((w >> 20u) & 0xFu);
            float c110 = float((w >> 24u) & 0xFu);
            float c111 = float((w >> 28u) & 0xFu);
            // Note: if i0 == i1 along any axis (boundary clamp), fall back to general path below
            if (all(i0 != i1)) {
                float q_interp =
                    (omf.x * omf.y * omf.z) * c000 + (omf.x * omf.y * f.z) * c001 +
                    (omf.x * f.y   * omf.z) * c010 + (omf.x * f.y   * f.z) * c011 +
                    (f.x   * omf.y * omf.z) * c100 + (f.x   * omf.y * f.z) * c101 +
                    (f.x   * f.y   * omf.z) * c110 + (f.x   * f.y   * f.z) * c111;
                val = fma(q_interp, ms.y, ms.x);
                return float3(val);
            }
        } else if (all(i0 != i1)) {
            uint w = g_q_sigma_words[mb >> 1u] >> ((mb & 1u) * 16u);
            float c000 = float((w >> 0u)  & 0x3u);
            float c001 = float((w >> 2u)  & 0x3u);
            float c010 = float((w >> 4u)  & 0x3u);
            float c011 = float((w >> 6u)  & 0x3u);
            float c100 = float((w >> 8u)  & 0x3u);
            float c101 = float((w >> 10u) & 0x3u);
            float c110 = float((w >> 12u) & 0x3u);
            float c111 = float((w >> 14u) & 0x3u);
            float q_interp =
                (omf.x * omf.y * omf.z) * c000 + (omf.x * omf.y * f.z) * c001 +
                (omf.x * f.y   * omf.z) * c010 + (omf.x * f.y   * f.z) * c011 +
                (f.x   * omf.y * omf.z) * c100 + (f.x   * omf.y * f.z) * c101 +
                (f.x   * f.y   * omf.z) * c110 + (f.x   * f.y   * f.z) * c111;
            val = fma(q_interp, ms.y, ms.x);
            return float3(val);
        }
    }

    float c000 = load_quant_sigma_voxel(dims, i0.x, i0.y, i0.z, bits);
    float c001 = load_quant_sigma_voxel(dims, i0.x, i0.y, i1.z, bits);
    float c010 = load_quant_sigma_voxel(dims, i0.x, i1.y, i0.z, bits);
    float c011 = load_quant_sigma_voxel(dims, i0.x, i1.y, i1.z, bits);
    float c100 = load_quant_sigma_voxel(dims, i1.x, i0.y, i0.z, bits);
    float c101 = load_quant_sigma_voxel(dims, i1.x, i0.y, i1.z, bits);
    float c110 = load_quant_sigma_voxel(dims, i1.x, i1.y, i0.z, bits);
    float c111 = load_quant_sigma_voxel(dims, i1.x, i1.y, i1.z, bits);
    float v =
        (omf.x * omf.y * omf.z) * c000 + (omf.x * omf.y * f.z) * c001 +
        (omf.x * f.y   * omf.z) * c010 + (omf.x * f.y   * f.z) * c011 +
        (f.x   * omf.y * omf.z) * c100 + (f.x   * omf.y * f.z) * c101 +
        (f.x   * f.y   * omf.z) * c110 + (f.x   * f.y   * f.z) * c111;
    return float3(v);
}

public float3 trilinear_quant_eval_albedo(const uint3 dims, const float3 u_coord, const uint bits)
{
    float3 dims_f = float3(dims);
    float3 coord = clamp(u_coord * dims_f - float3(0.5), float3(0.0), max(dims_f - float3(1.0), float3(0.0)));
    uint3 i0 = uint3(floor(coord));
    uint3 i1 = min(i0 + uint3(1u), dims - uint3(1u));
    float3 f = coord - float3(i0);
    float3 omf = float3(1.0) - f;

    float3 c000 = load_quant_albedo_voxel(dims, i0.x, i0.y, i0.z, bits);
    float3 c001 = load_quant_albedo_voxel(dims, i0.x, i0.y, i1.z, bits);
    float3 c010 = load_quant_albedo_voxel(dims, i0.x, i1.y, i0.z, bits);
    float3 c011 = load_quant_albedo_voxel(dims, i0.x, i1.y, i1.z, bits);
    float3 c100 = load_quant_albedo_voxel(dims, i1.x, i0.y, i0.z, bits);
    float3 c101 = load_quant_albedo_voxel(dims, i1.x, i0.y, i1.z, bits);
    float3 c110 = load_quant_albedo_voxel(dims, i1.x, i1.y, i0.z, bits);
    float3 c111 = load_quant_albedo_voxel(dims, i1.x, i1.y, i1.z, bits);
    return
        (omf.x * omf.y * omf.z) * c000 + (omf.x * omf.y * f.z) * c001 +
        (omf.x * f.y   * omf.z) * c010 + (omf.x * f.y   * f.z) * c011 +
        (f.x   * omf.y * omf.z) * c100 + (f.x   * omf.y * f.z) * c101 +
        (f.x   * f.y   * omf.z) * c110 + (f.x   * f.y   * f.z) * c111;
}

// ============================================================================
// Pack Kernels: Dense FP32 -> Bit-Packed INT4 / INT2 2x2x2 Micro-Blocks
// One 64-thread workgroup handles one entire 4x4x4 scale-block (zero atomics!).
// ============================================================================

groupshared float gs_vals[64];
groupshared float gs_min_v[64];
groupshared float gs_max_v[64];
groupshared uint gs_q[64];

/// Pack dense sigma_t (1-ch) or one channel of albedo (3-ch) into bit-packed INT4/INT2.
/// Dispatch `sdims.x * sdims.y * sdims.z * 64` threads (1 workgroup per 4x4x4 block).
[shader("compute")]
[numthreads(64, 1, 1)]
public void pack_dense_channel_quant(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    StructuredBuffer<float> src_data,
    RWStructuredBuffer<uint> dst_words,
    RWStructuredBuffer<uint> dst_scales,
    uniform uint src_offset,
    uniform uint3 dims,
    uniform uint src_channels,
    uniform uint channel_idx,
    uniform uint dst_channel_stride, // 1 for sigma, 3 for RGB albedo
    uniform uint bits,               // 4 or 2
    uniform uint stochastic,         // 1 = unbiased stochastic rounding, 0 = nearest
    uniform uint rng_seed
)
{
    uint3 sdims = (dims + uint3(3u)) >> 2u;
    uint sb = gid.x;
    uint sz = sb % sdims.z;
    uint srem = sb / sdims.z;
    uint sy = srem % sdims.y;
    uint sx = srem / sdims.y;

    uint lid = gtid.x;
    uint lz = lid & 3u;
    uint ly = (lid >> 2u) & 3u;
    uint lx = lid >> 4u;

    uint gx = sx * 4u + lx;
    uint gy = sy * 4u + ly;
    uint gz = sz * 4u + lz;
    bool in_b = (gx < dims.x) && (gy < dims.y) && (gz < dims.z);

    float v = 0.0;
    if (in_b) {
        uint flat = src_offset + ((gx * dims.y + gy) * dims.z + gz) * src_channels + channel_idx;
        v = src_data[flat];
        if (!isfinite(v)) v = 0.0;
    }
    gs_vals[lid] = v;
    gs_min_v[lid] = in_b ? v : 1e30;
    gs_max_v[lid] = in_b ? v : -1e30;
    GroupMemoryBarrierWithGroupSync();

    // Shared-memory min/max reduction over the 4x4x4 block
    [unroll]
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) {
            gs_min_v[lid] = min(gs_min_v[lid], gs_min_v[lid + s]);
            gs_max_v[lid] = max(gs_max_v[lid], gs_max_v[lid + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float bmin = (gs_min_v[0] < 1e20) ? gs_min_v[0] : 0.0;
    float bmax = (gs_max_v[0] > -1e20) ? gs_max_v[0] : bmin;
    float qmax_f = (bits == 4u) ? 15.0 : 3.0;
    uint qmax_u = (bits == 4u) ? 15u : 3u;
    // Quantize bmin/scale through half2 so packing uses the EXACT dequantized (min, scale)!
    float raw_scale = max((bmax - bmin) / qmax_f, 1e-6);
    uint packed_ms = pack_half2(bmin, raw_scale);
    float2 ms = unpack_half2(packed_ms);

    if (lid == 0u) {
        dst_scales[sb * dst_channel_stride + channel_idx] = packed_ms;
    }

    // Quantize voxel value with unbiased stochastic rounding or round-to-nearest
    uint q = 0u;
    if (in_b) {
        float norm = (v - ms.x) / max(ms.y, 1e-7);
        float qf;
        if (stochastic != 0u) {
            float u = quant_rng_float(((gx * dims.y + gy) * dims.z + gz) * src_channels + channel_idx, rng_seed);
            qf = floor(norm + u);
        } else {
            qf = round(norm);
        }
        q = uint(clamp(qf, 0.0, qmax_f));
    }
    gs_q[lid] = q;
    GroupMemoryBarrierWithGroupSync();

    // Pack the 8 (2x2x2) micro-blocks inside this 4x4x4 scale-block!
    // Each micro-block has local offset (mx, my, mz) in {0,1}^3 inside the 4x4x4 block.
    uint3 mdims = (dims + uint3(1u)) >> 1u;
    if (bits == 4u) {
        // First 8 threads each pack one 2x2x2 micro-block (8 x 4 bits = 1 uint32)
        if (lid < 8u) {
            uint mx = (lid >> 2u) & 1u;
            uint my = (lid >> 1u) & 1u;
            uint mz = lid & 1u;
            uint gmx = sx * 2u + mx;
            uint gmy = sy * 2u + my;
            uint gmz = sz * 2u + mz;
            if (gmx < mdims.x && gmy < mdims.y && gmz < mdims.z) {
                uint word = 0u;
                [unroll]
                for (uint sub = 0u; sub < 8u; ++sub) {
                    uint vx = mx * 2u + ((sub >> 2u) & 1u);
                    uint vy = my * 2u + ((sub >> 1u) & 1u);
                    uint vz = mz * 2u + (sub & 1u);
                    uint qv = gs_q[(vx << 4u) | (vy << 2u) | vz];
                    word |= (qv & 0xFu) << (sub * 4u);
                }
                uint mb = (gmx * mdims.y + gmy) * mdims.z + gmz;
                dst_words[mb * dst_channel_stride + channel_idx] = word;
            }
        }
    } else {
        // INT2: first 4 threads each pack a pair of z-adjacent micro-blocks (mz=0 and mz=1 -> 16 x 2 bits = 1 uint32).
        // Assumes dims.z is a multiple of 4 (so mdims.z is even -> pairs never cross z-rows!).
        if (lid < 4u) {
            uint mx = (lid >> 1u) & 1u;
            uint my = lid & 1u;
            uint gmx = sx * 2u + mx;
            uint gmy = sy * 2u + my;
            uint gmz0 = sz * 2u;
            if (gmx < mdims.x && gmy < mdims.y && gmz0 < mdims.z) {
                uint word = 0u;
                [unroll]
                for (uint pair = 0u; pair < 2u; ++pair) {
                    uint mz = pair;
                    [unroll]
                    for (uint sub = 0u; sub < 8u; ++sub) {
                        uint vx = mx * 2u + ((sub >> 2u) & 1u);
                        uint vy = my * 2u + ((sub >> 1u) & 1u);
                        uint vz = mz * 2u + (sub & 1u);
                        uint qv = gs_q[(vx << 4u) | (vy << 2u) | vz];
                        word |= (qv & 0x3u) << ((pair * 8u + sub) * 2u);
                    }
                }
                uint mb0 = (gmx * mdims.y + gmy) * mdims.z + gmz0;
                dst_words[(mb0 >> 1u) * dst_channel_stride + channel_idx] = word;
            }
        }
    }
}

/// Debug / verification kernel: unpack bit-packed INT4/INT2 back to dense FP32.
[shader("compute")]
[numthreads(64, 1, 1)]
public void unpack_quant_to_dense(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<float> dst_sigma,
    RWStructuredBuffer<float> dst_albedo,
    uniform uint3 dims,
    uniform uint bits,
    uniform uint has_albedo
)
{
    uint n = dims.x * dims.y * dims.z;
    uint v = tid.x;
    if (v >= n)
        return;
    uint z = v % dims.z;
    uint rem = v / dims.z;
    uint y = rem % dims.y;
    uint x = rem / dims.y;

    dst_sigma[v] = load_quant_sigma_voxel(dims, x, y, z, bits);
    if (has_albedo != 0u) {
        float3 a = load_quant_albedo_voxel(dims, x, y, z, bits);
        dst_albedo[v * 3u + 0u] = a.x;
        dst_albedo[v * 3u + 1u] = a.y;
        dst_albedo[v * 3u + 2u] = a.z;
    }
}

// ============================================================================
// Block-Scaled Unbiased Stochastic-Rounded INT4 / INT2 Gradient Compression
// Compresses a gradient buffer by 8x (INT4) or 16x (INT2) with E[Q_SR(g)] == g!
// ============================================================================

groupshared float gs_g[64];
groupshared float gs_absmax[64];
groupshared uint gs_gq[64];

/// Quantize `raw_grads[offset .. offset + count)` in blocks of 64 floats into packed INT4/INT2
/// signed codes with per-64-element float32 scale + unbiased stochastic rounding.
/// Dispatch `ceil(count / 64) * 64` threads.
[shader("compute")]
[numthreads(64, 1, 1)]
public void compress_grad_block_sr(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    RWByteAddressBuffer raw_grads,
    RWStructuredBuffer<uint> packed_grad_words,
    RWStructuredBuffer<float> grad_block_scales,
    uniform uint offset,
    uniform uint count,
    uniform uint bits,       // 4 (signed -7..+7 -> stored +7 as 0..14) or 2 (4-level symmetric {-3,-1,+1,+3}/2 -> 0..3)
    uniform uint rng_seed,
    uniform uint zero_raw
)
{
    uint b = gid.x;
    uint lid = gtid.x;
    uint idx = b * 64u + lid;
    bool in_b = (idx < count);

    float g = 0.0;
    if (in_b) {
        g = asfloat(raw_grads.Load((offset + idx) * 4u));
        if (zero_raw != 0u) raw_grads.Store((offset + idx) * 4u, 0u);
        if (!isfinite(g)) g = 0.0;
    }
    gs_g[lid] = g;
    gs_absmax[lid] = abs(g);
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) {
            gs_absmax[lid] = max(gs_absmax[lid], gs_absmax[lid + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float amax = gs_absmax[0];
    float scale = (amax > 0.0) ? ((bits == 4u) ? (amax / 7.0) : (amax / 1.5)) : 0.0;
    if (lid == 0u) {
        grad_block_scales[b] = scale;
    }

    uint q = 0u;
    if (in_b && scale > 0.0) {
        float u = quant_rng_float(idx, rng_seed);
        if (bits == 4u) {
            // Map [-7, +7] -> [0, 14] via unbiased stochastic rounding
            float shifted = clamp(g / scale + 7.0, 0.0, 14.0);
            q = uint(clamp(floor(shifted + u), 0.0, 14.0));
        } else {
            // 4-level INT2: {-1.5, -0.5, +0.5, +1.5} * scale -> map [-1.5, +1.5] -> [0, 3]
            float shifted = clamp(g / scale + 1.5, 0.0, 3.0);
            q = uint(clamp(floor(shifted + u), 0.0, 3.0));
        }
    } else if (bits == 4u) {
        q = 7u; // exact zero code
    }
    gs_gq[lid] = q;
    GroupMemoryBarrierWithGroupSync();

    if (bits == 4u) {
        // 8 values per uint32 -> 8 words per 64-element block
        if (lid < 8u) {
            uint w = 0u;
            [unroll]
            for (uint k = 0u; k < 8u; ++k) {
                w |= (gs_gq[lid * 8u + k] & 0xFu) << (k * 4u);
            }
            packed_grad_words[b * 8u + lid] = w;
        }
    } else {
        // 16 values per uint32 -> 4 words per 64-element block
        if (lid < 4u) {
            uint w = 0u;
            [unroll]
            for (uint k = 0u; k < 16u; ++k) {
                w |= (gs_gq[lid * 16u + k] & 0x3u) << (k * 2u);
            }
            packed_grad_words[b * 4u + lid] = w;
        }
    }
}

/// Fused Adam step consuming bit-packed INT4/INT2 gradients directly (zero FP32 gradient read!).
[shader("compute")]
[numthreads(64, 1, 1)]
public void adam_step_from_quant_grad(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<float> params,
    StructuredBuffer<uint> packed_grad_words,
    StructuredBuffer<float> grad_block_scales,
    RWStructuredBuffer<float> moment1,
    RWStructuredBuffer<float> moment2,
    uniform uint begin,
    uniform uint count,
    uniform uint bits,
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
    uint idx = tid.x;
    if (idx >= count)
        return;

    uint b = idx >> 6u;
    uint local = idx & 63u;
    float scale = grad_block_scales[b];
    float g = 0.0;
    if (scale > 0.0) {
        if (bits == 4u) {
            uint w = packed_grad_words[b * 8u + (local >> 3u)];
            uint q = (w >> ((local & 7u) * 4u)) & 0xFu;
            g = (float(q) - 7.0) * scale;
        } else {
            uint w = packed_grad_words[b * 4u + (local >> 4u)];
            uint q = (w >> ((local & 15u) * 2u)) & 0x3u;
            g = (float(q) - 1.5) * scale;
        }
    }

    uint i = begin + idx;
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

/// Decompress packed INT4/INT2 gradients back to float32 (for testing & neural backprop).
[shader("compute")]
[numthreads(64, 1, 1)]
public void decompress_grad_block(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<uint> packed_grad_words,
    StructuredBuffer<float> grad_block_scales,
    RWByteAddressBuffer out_grads,
    uniform uint offset,
    uniform uint count,
    uniform uint bits
)
{
    uint idx = tid.x;
    if (idx >= count)
        return;
    uint b = idx >> 6u;
    uint local = idx & 63u;
    float scale = grad_block_scales[b];
    float g = 0.0;
    if (scale > 0.0) {
        if (bits == 4u) {
            uint w = packed_grad_words[b * 8u + (local >> 3u)];
            uint q = (w >> ((local & 7u) * 4u)) & 0xFu;
            g = (float(q) - 7.0) * scale;
        } else {
            uint w = packed_grad_words[b * 4u + (local >> 4u)];
            uint q = (w >> ((local & 15u) * 2u)) & 0x3u;
            g = (float(q) - 1.5) * scale;
        }
    }
    out_grads.Store((offset + idx) * 4u, asuint(g));
}

/// Fused 1-dispatch volume packer for sigma_t (gid.y == 0) + RGB albedo (gid.y == 1..3).
/// Dispatch groups = (num_scale_blocks, has_albedo ? 4 : 1, 1). Bit-exact with 4x pack_dense_channel_quant!
[shader("compute")]
[numthreads(64, 1, 1)]
public void pack_dense_volume_quant_all(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    StructuredBuffer<float> sigma_data,
    StructuredBuffer<float> albedo_data,
    RWStructuredBuffer<uint> sigma_words,
    RWStructuredBuffer<uint> sigma_scales,
    RWStructuredBuffer<uint> albedo_words,
    RWStructuredBuffer<uint> albedo_scales,
    uniform uint sigma_offset,
    uniform uint albedo_offset,
    uniform uint3 dims,
    uniform uint bits,
    uniform uint stochastic,
    uniform uint rng_seed
)
{
    uint3 sdims = (dims + uint3(3u)) >> 2u;
    uint sb = gid.x;
    uint sz = sb % sdims.z;
    uint srem = sb / sdims.z;
    uint sy = srem % sdims.y;
    uint sx = srem / sdims.y;

    bool is_alb = (gid.y > 0u);
    uint ch = is_alb ? (gid.y - 1u) : 0u;
    uint src_channels = is_alb ? 3u : 1u;
    uint dst_stride = is_alb ? 3u : 1u;
    uint seed_eff = is_alb ? (rng_seed + ch * 1000003u) : rng_seed;

    uint lid = gtid.x;
    uint lz = lid & 3u;
    uint ly = (lid >> 2u) & 3u;
    uint lx = lid >> 4u;

    uint gx = sx * 4u + lx;
    uint gy = sy * 4u + ly;
    uint gz = sz * 4u + lz;
    bool in_b = (gx < dims.x) && (gy < dims.y) && (gz < dims.z);

    float v = 0.0;
    if (in_b) {
        uint flat = ((gx * dims.y + gy) * dims.z + gz) * src_channels + ch;
        v = is_alb ? albedo_data[albedo_offset + flat] : sigma_data[sigma_offset + flat];
        if (!isfinite(v)) v = 0.0;
    }
    gs_vals[lid] = v;
    gs_min_v[lid] = in_b ? v : 1e30;
    gs_max_v[lid] = in_b ? v : -1e30;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) {
            gs_min_v[lid] = min(gs_min_v[lid], gs_min_v[lid + s]);
            gs_max_v[lid] = max(gs_max_v[lid], gs_max_v[lid + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float bmin = (gs_min_v[0] < 1e20) ? gs_min_v[0] : 0.0;
    float bmax = (gs_max_v[0] > -1e20) ? gs_max_v[0] : bmin;
    float qmax_f = (bits == 4u) ? 15.0 : 3.0;
    float raw_scale = max((bmax - bmin) / qmax_f, 1e-6);
    uint packed_ms = pack_half2(bmin, raw_scale);
    float2 ms = unpack_half2(packed_ms);

    if (lid == 0u) {
        if (is_alb) albedo_scales[sb * 3u + ch] = packed_ms;
        else        sigma_scales[sb] = packed_ms;
    }

    uint q = 0u;
    if (in_b) {
        float norm = (v - ms.x) / max(ms.y, 1e-7);
        float qf;
        if (stochastic != 0u) {
            float u = quant_rng_float(((gx * dims.y + gy) * dims.z + gz) * src_channels + ch, seed_eff);
            qf = floor(norm + u);
        } else {
            qf = round(norm);
        }
        q = uint(clamp(qf, 0.0, qmax_f));
    }
    gs_q[lid] = q;
    GroupMemoryBarrierWithGroupSync();

    uint3 mdims = (dims + uint3(1u)) >> 1u;
    if (bits == 4u) {
        if (lid < 8u) {
            uint mx = (lid >> 2u) & 1u;
            uint my = (lid >> 1u) & 1u;
            uint mz = lid & 1u;
            uint gmx = sx * 2u + mx;
            uint gmy = sy * 2u + my;
            uint gmz = sz * 2u + mz;
            if (gmx < mdims.x && gmy < mdims.y && gmz < mdims.z) {
                uint word = 0u;
                [unroll]
                for (uint sub = 0u; sub < 8u; ++sub) {
                    uint vx = mx * 2u + ((sub >> 2u) & 1u);
                    uint vy = my * 2u + ((sub >> 1u) & 1u);
                    uint vz = mz * 2u + (sub & 1u);
                    uint qv = gs_q[(vx << 4u) | (vy << 2u) | vz];
                    word |= (qv & 0xFu) << (sub * 4u);
                }
                uint mb = (gmx * mdims.y + gmy) * mdims.z + gmz;
                if (is_alb) albedo_words[mb * 3u + ch] = word;
                else        sigma_words[mb] = word;
            }
        }
    } else {
        if (lid < 4u) {
            uint mx = (lid >> 1u) & 1u;
            uint my = lid & 1u;
            uint gmx = sx * 2u + mx;
            uint gmy = sy * 2u + my;
            uint gmz0 = sz * 2u;
            if (gmx < mdims.x && gmy < mdims.y && gmz0 < mdims.z) {
                uint word = 0u;
                [unroll]
                for (uint pair = 0u; pair < 2u; ++pair) {
                    uint mz = pair;
                    [unroll]
                    for (uint sub = 0u; sub < 8u; ++sub) {
                        uint vx = mx * 2u + ((sub >> 2u) & 1u);
                        uint vy = my * 2u + ((sub >> 1u) & 1u);
                        uint vz = mz * 2u + (sub & 1u);
                        uint qv = gs_q[(vx << 4u) | (vy << 2u) | vz];
                        word |= (qv & 0x3u) << ((pair * 8u + sub) * 2u);
                    }
                }
                uint mb0 = (gmx * mdims.y + gmy) * mdims.z + gmz0;
                if (is_alb) albedo_words[(mb0 >> 1u) * 3u + ch] = word;
                else        sigma_words[mb0 >> 1u] = word;
            }
        }
    }
}
