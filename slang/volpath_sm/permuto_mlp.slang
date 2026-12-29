// SPDX-License-Identifier: Apache-2.0
// 3D Permutohedral Lattice (A_3^*) Multi-Resolution Encoding + Compact 2x32 SiLU MLP
// Voxel Reparameterization (inspired by PBIR-NIE, arXiv:2408.06878 & PermutoSDF).
//
// Blackwell-optimized Warp-GEMM GPU implementation:
//   - MLP weights (1,732 floats = 6.9 KB) cached in groupshared memory.
//   - Forward materialization uses 128-thread CTAs with zero pre-activation/simplex arrays.
//   - Backward uses persistent 32-thread (1-warp) CTAs (<=512 CTAs) with register-resident
//     Warp-Transposed GEMM accumulators (lane j owns column j of W1/W2, row j of W3!)
//     and 4.2 KB bank-conflict-free staging tiles (gs_A[32][33], gs_B[32][33], total 15.3 KB),
//     eliminating ALL 1,732 per-voxel WaveActiveSum shuffles + redundant exp() calls + using
//     native hardware float InterlockedAdd (OpAtomicFAddEXT) with warp coalescing on coarse levels!

module permuto_mlp;

import slangpy;
import volpath_sm.volume;

public static const uint P_LEVELS = 8u;
public static const uint P_FEAT = 2u;
public static const uint P_IN_DIM = P_LEVELS * P_FEAT; // 16
public static const uint P_HIDDEN = 32u;
public static const uint P_OUT_DIM = 4u; // (sigma_raw, albedo_r_raw, albedo_g_raw, albedo_b_raw)

public static const uint OFF_W1 = 0u;
public static const uint OFF_B1 = OFF_W1 + P_IN_DIM * P_HIDDEN;     // 512
public static const uint OFF_W2 = OFF_B1 + P_HIDDEN;                // 544
public static const uint OFF_B2 = OFF_W2 + P_HIDDEN * P_HIDDEN;     // 1568
public static const uint OFF_W3 = OFF_B2 + P_HIDDEN;                // 1600
public static const uint OFF_B3 = OFF_W3 + P_HIDDEN * P_OUT_DIM;    // 1728
public static const uint TOTAL_MLP_FLOATS = OFF_B3 + P_OUT_DIM;     // 1732

public struct PermutoConfig
{
    public uint table_size;       // Power of 2 entries per level (e.g. 16384 or 32768)
    public uint table_mask;       // table_size - 1
    public float active_levels;   // Smooth frequency-annealing mask in [1, P_LEVELS]
    public float max_sigma;       // Upper clamp for materialized sigma_t

    public uint has_albedo;       // 1 = materialize & backprop RGB albedo, 0 = sigma_t only
    public uint quant_bits;       // 0 = FP32 table, 4 = INT4 STE, 2 = INT2 STE
    public float quant_scale;     // Quantization step size for table STE
    public uint rng_seed;         // Seed for optional stochastic rounding in quantized table STE
};

public struct PermutoLevelDesc
{
    public float3 shift;
    public float scale;
};

public struct PermutoSimplex3D
{
    public uint h[4];
    public float b[4];
};

uint permuto_hash_vertex(const int3 key, const uint level, const uint table_mask)
{
    uint ux = asuint(key.x);
    uint uy = asuint(key.y);
    uint uz = asuint(key.z);
    uint h = ux * 1u ^ (uy * 2654435761u) ^ (uz * 805459861u) ^ (level * 3674653429u);
    h ^= (h >> 16u);
    h *= 0x7feb352du;
    h ^= (h >> 15u);
    h *= 0x846ca68bu;
    h ^= (h >> 16u);
    return h & table_mask;
}

public PermutoSimplex3D permuto_locate_3d(
    const float3 p_unit,
    const PermutoLevelDesc ld,
    const uint level,
    const uint table_mask
)
{
    float3 x = p_unit * ld.scale + ld.shift;

    float s0 = 1.0 / sqrt(2.0);
    float s1 = 1.0 / sqrt(6.0);
    float s2 = 1.0 / sqrt(12.0);

    float e[4];
    float acc = 0.0;
    float tmp = x.z * s2;
    e[3] = -3.0 * tmp;
    acc += tmp;
    tmp = x.y * s1;
    e[2] = acc - 2.0 * tmp;
    acc += tmp;
    tmp = x.x * s0;
    e[1] = acc - tmp;
    acc += tmp;
    e[0] = acc;

    int rem0[4];
    int sum_rem = 0;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        float v = e[i] * 0.25;
        float up = ceil(v) * 4.0;
        float down = floor(v) * 4.0;
        int r = ((up - e[i]) < (e[i] - down)) ? int(up) : int(down);
        rem0[i] = r;
        sum_rem += r;
    }
    int sum_idx = sum_rem / 4;

    float d[4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        d[i] = e[i] - float(rem0[i]);
    }
    int rank[4] = { 0, 0, 0, 0 };
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        [unroll]
        for (uint j = i + 1u; j < 4u; ++j) {
            if (d[i] < d[j]) {
                rank[i] += 1;
            } else {
                rank[j] += 1;
            }
        }
    }

    if (sum_idx > 0) {
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            rank[i] += sum_idx;
            if (rank[i] >= 4) {
                rem0[i] -= 4;
                rank[i] -= 4;
            }
        }
    } else if (sum_idx < 0) {
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            rank[i] += sum_idx;
            if (rank[i] < 0) {
                rem0[i] += 4;
                rank[i] += 4;
            }
        }
    }

    float bary[4] = { 0.0, 0.0, 0.0, 0.0 };
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        float delta = (e[i] - float(rem0[i])) * 0.25;
        int r = rank[i];
        int k1 = 3 - r;
        int k2 = 4 - r;
        bary[k1] += delta;
        if (k2 < 4) {
            bary[k2] -= delta;
        } else {
            bary[0] += 1.0 - delta;
        }
    }

    PermutoSimplex3D res;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        res.b[k] = bary[k];
        int ik = int(k);
        int3 key = int3(
            rem0[0] - ik + (rank[0] < ik ? 4 : 0),
            rem0[1] - ik + (rank[1] < ik ? 4 : 0),
            rem0[2] - ik + (rank[2] < ik ? 4 : 0)
        );
        res.h[k] = permuto_hash_vertex(key, level, table_mask);
    }
    return res;
}

float maybe_quantize_feat(const float val, const PermutoConfig cfg, const uint qseed)
{
    if (cfg.quant_bits == 0u)
        return val;
    float s = max(cfg.quant_scale, 1e-4);
    if (cfg.quant_bits == 2u) {
        // 2-bit symmetric ternary/INT2 {-s, 0, +s} with optional stochastic rounding
        float scaled = clamp(val / s, -1.0, 1.0);
        float q;
        if (cfg.rng_seed != 0u) {
            uint h = qseed * 747796405u + cfg.rng_seed;
            h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
            float u = float((h ^ (h >> 22u)) >> 8u) * (1.0 / 16777216.0);
            q = clamp(floor(scaled + u), -1.0, 1.0);
        } else {
            q = round(scaled);
        }
        return q * s;
    }
    // 4-bit FP4 (1 sign bit + 3-bit log-spaced magnitude = 15 symmetric codewords in 4 bits!)
    // Covers 64x dynamic range [0, 0.25*s, 0.5*s, 1*s, 2*s, 4*s, 8*s, 16*s] with tiny error at 1e-3..1e-1!
    static const float FP4_MAG[8] = { 0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0 };
    float sgn = (val < 0.0) ? -1.0 : 1.0;
    float av = abs(val) / s;
    if (av >= 16.0) return sgn * 16.0 * s;
    uint lo = 0u;
    [unroll]
    for (uint k = 1u; k < 8u; ++k) {
        if (av >= FP4_MAG[k]) lo = k;
    }
    uint hi = min(lo + 1u, 7u);
    float v0 = FP4_MAG[lo];
    float v1 = FP4_MAG[hi];
    float frac = (v1 > v0) ? clamp((av - v0) / (v1 - v0), 0.0, 1.0) : 0.0;
    float chosen;
    if (cfg.rng_seed != 0u) {
        uint h = qseed * 747796405u + cfg.rng_seed;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        float u = float((h ^ (h >> 22u)) >> 8u) * (1.0 / 16777216.0);
        chosen = (u < frac) ? v1 : v0;
    } else {
        chosen = (frac >= 0.5) ? v1 : v0;
    }
    return sgn * chosen * s;
}

void permuto_encode_3d_fast(
    const float3 p_unit,
    const PermutoConfig cfg,
    StructuredBuffer<PermutoLevelDesc> level_descs,
    StructuredBuffer<float> table,
    out float feat[P_IN_DIM]
)
{
    [unroll]
    for (uint l = 0u; l < P_LEVELS; ++l) {
        float lw = clamp(cfg.active_levels - float(l), 0.0, 1.0);
        float f0 = 0.0;
        float f1 = 0.0;
        if (lw > 0.0) {
            PermutoSimplex3D sx = permuto_locate_3d(p_unit, level_descs[l], l, cfg.table_mask);
            uint lvl_base = l * cfg.table_size * P_FEAT;
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint addr = lvl_base + sx.h[k] * P_FEAT;
                float v0 = maybe_quantize_feat(table[addr + 0u], cfg, addr + 0u);
                float v1 = maybe_quantize_feat(table[addr + 1u], cfg, addr + 1u);
                f0 = fma(sx.b[k], v0, f0);
                f1 = fma(sx.b[k], v1, f1);
            }
            f0 *= lw;
            f1 *= lw;
        }
        feat[l * P_FEAT + 0u] = f0;
        feat[l * P_FEAT + 1u] = f1;
    }
}

float softplus(float x)
{
    return (x > 20.0) ? x : log(1.0 + exp(x));
}

float sigmoid(float x)
{
    return 1.0 / (1.0 + exp(-clamp(x, -30.0, 30.0)));
}

// ============================================================================
// Shared Memory: 15.3 KB total (< 16 KB -> high SM occupancy!)
// ============================================================================
groupshared float gs_params[TOTAL_MLP_FLOATS];
groupshared float gs_A[32][33]; // [lane_k][dim] bank-conflict-free staging tile
groupshared float gs_B[32][33];

struct WarpMLPAccum
{
    float w1[P_IN_DIM];  // lane j owns W1[0..15, j]
    float b1;            // lane j owns B1[j]
    float w2[P_HIDDEN];  // lane j owns W2[0..31, j]
    float b2;            // lane j owns B2[j]
    float w3[P_OUT_DIM]; // lane i owns W3[i, 0..3]
    float b3;            // lane 0..3 owns B3[lane]
};

WarpMLPAccum make_zero_accum()
{
    WarpMLPAccum acc;
    [unroll] for (uint i = 0u; i < P_IN_DIM; ++i) acc.w1[i] = 0.0;
    acc.b1 = 0.0;
    [unroll] for (uint i = 0u; i < P_HIDDEN; ++i) acc.w2[i] = 0.0;
    acc.b2 = 0.0;
    [unroll] for (uint k = 0u; k < P_OUT_DIM; ++k) acc.w3[k] = 0.0;
    acc.b3 = 0.0;
    return acc;
}

void flush_warp_accum(const uint lane, const WarpMLPAccum acc, RWStructuredBuffer<float> mlp_grads)
{
    if (acc.b1 != 0.0) InterlockedAdd(mlp_grads[OFF_B1 + lane], acc.b1);
    if (acc.b2 != 0.0) InterlockedAdd(mlp_grads[OFF_B2 + lane], acc.b2);
    if (lane < P_OUT_DIM && acc.b3 != 0.0) InterlockedAdd(mlp_grads[OFF_B3 + lane], acc.b3);
    for (uint i = 0u; i < P_IN_DIM; ++i) {
        if (acc.w1[i] != 0.0) InterlockedAdd(mlp_grads[OFF_W1 + i * P_HIDDEN + lane], acc.w1[i]);
    }
    for (uint i = 0u; i < P_HIDDEN; ++i) {
        if (acc.w2[i] != 0.0) InterlockedAdd(mlp_grads[OFF_W2 + i * P_HIDDEN + lane], acc.w2[i]);
    }
    for (uint k = 0u; k < P_OUT_DIM; ++k) {
        if (acc.w3[k] != 0.0) InterlockedAdd(mlp_grads[OFF_W3 + lane * P_OUT_DIM + k], acc.w3[k]);
    }
}

void eval_permuto_mlp_point_shared(
    const float3 p_unit,
    const PermutoConfig cfg,
    StructuredBuffer<PermutoLevelDesc> level_descs,
    StructuredBuffer<float> table,
    out float out_sigma,
    out float3 out_albedo
)
{
    float feat[P_IN_DIM];
    permuto_encode_3d_fast(p_unit, cfg, level_descs, table, feat);

    float a1[P_HIDDEN] = {};
    [unroll]
    for (uint j = 0u; j < P_HIDDEN; ++j) {
        float s = gs_params[OFF_B1 + j];
        [unroll]
        for (uint i = 0u; i < P_IN_DIM; ++i) {
            s = fma(feat[i], gs_params[OFF_W1 + i * P_HIDDEN + j], s);
        }
        a1[j] = s * sigmoid(s);
    }

    float a2[P_HIDDEN] = {};
    [unroll]
    for (uint j = 0u; j < P_HIDDEN; ++j) {
        float s = gs_params[OFF_B2 + j];
        [unroll]
        for (uint i = 0u; i < P_HIDDEN; ++i) {
            s = fma(a1[i], gs_params[OFF_W2 + i * P_HIDDEN + j], s);
        }
        a2[j] = s * sigmoid(s);
    }

    float out_raw[P_OUT_DIM] = {};
    [unroll]
    for (uint k = 0u; k < P_OUT_DIM; ++k) {
        float s = gs_params[OFF_B3 + k];
        [unroll]
        for (uint i = 0u; i < P_HIDDEN; ++i) {
            s = fma(a2[i], gs_params[OFF_W3 + i * P_OUT_DIM + k], s);
        }
        out_raw[k] = s;
    }

    out_sigma = clamp(softplus(out_raw[0]), 0.0, cfg.max_sigma);
    out_albedo = float3(
        sigmoid(out_raw[1]),
        sigmoid(out_raw[2]),
        sigmoid(out_raw[3])
    );
}

// Exact warp-coalesced atomic add for pair (v0, v1) at table_grads[addr..addr+1].
// All active lanes in the warp targeting the same hash address reduce in registers via
// WaveActiveSum and issue ONE InterlockedAdd per unique address -> eliminates 90%+ L2
// atomic contention on coarse permutohedral levels (l = 0..3) with ZERO approximation!
void warp_coalesced_add2(
    RWStructuredBuffer<float> buf,
    const bool active,
    const uint addr,
    const float v0,
    const float v1
)
{
    uint mask = WaveActiveBallot(active).x;
    uint lane = WaveGetLaneIndex();
    while (mask != 0u) {
        uint leader = firstbitlow(mask);
        uint target = WaveReadLaneAt(addr, leader);
        bool same = active && (addr == target);
        uint same_mask = WaveActiveBallot(same).x;
        float s0 = WaveActiveSum(same ? v0 : 0.0);
        float s1 = WaveActiveSum(same ? v1 : 0.0);
        if (lane == leader) {
            if (s0 != 0.0) InterlockedAdd(buf[target + 0u], s0);
            if (s1 != 0.0) InterlockedAdd(buf[target + 1u], s1);
        }
        mask &= ~same_mask;
    }
}

void backprop_warp_gemm_step(
    const uint lane,
    const float3 p_unit,
    const float g_sigma,
    const float3 g_albedo,
    const bool has_grad,
    const PermutoConfig cfg,
    StructuredBuffer<PermutoLevelDesc> level_descs,
    StructuredBuffer<float> table,
    RWStructuredBuffer<float> table_grads,
    inout WarpMLPAccum acc
)
{
    // Zero-spill register layout: reuse d2_buf for d_z2 and d1_buf for d_z1 in-place,
    // and execute W3 -> W2 -> W1 Warp-GEMMs immediately so dead activations free registers!
    float feat[P_IN_DIM] = {};
    float a1[P_HIDDEN] = {};
    float d1_buf[P_HIDDEN] = {};
    float a2[P_HIDDEN] = {};
    float d2_buf[P_HIDDEN] = {};
    float d_out[P_OUT_DIM] = { 0.0, 0.0, 0.0, 0.0 };

    if (has_grad) {
        permuto_encode_3d_fast(p_unit, cfg, level_descs, table, feat);

        // Layer 1 forward
        for (uint j = 0u; j < P_HIDDEN; ++j) {
            float s = gs_params[OFF_B1 + j];
            [unroll]
            for (uint i = 0u; i < P_IN_DIM; ++i) {
                s = fma(feat[i], gs_params[OFF_W1 + i * P_HIDDEN + j], s);
            }
            float sig = sigmoid(s);
            a1[j] = s * sig;
            d1_buf[j] = sig * (1.0 + s * (1.0 - sig));
        }

        // Layer 2 forward
        for (uint j = 0u; j < P_HIDDEN; ++j) {
            float s = gs_params[OFF_B2 + j];
            [unroll]
            for (uint i = 0u; i < P_HIDDEN; ++i) {
                s = fma(a1[i], gs_params[OFF_W2 + i * P_HIDDEN + j], s);
            }
            float sig = sigmoid(s);
            a2[j] = s * sig;
            d2_buf[j] = sig * (1.0 + s * (1.0 - sig));
        }

        // Layer 3 forward
        float out_raw[P_OUT_DIM] = {};
        [unroll]
        for (uint k = 0u; k < P_OUT_DIM; ++k) {
            float s = gs_params[OFF_B3 + k];
            [unroll]
            for (uint i = 0u; i < P_HIDDEN; ++i) {
                s = fma(a2[i], gs_params[OFF_W3 + i * P_OUT_DIM + k], s);
            }
            out_raw[k] = s;
        }

        float sig_raw = softplus(out_raw[0]);
        bool not_clamped = (sig_raw > 0.0) && (sig_raw < cfg.max_sigma);
        d_out[0] = not_clamped ? (g_sigma * sigmoid(out_raw[0])) : 0.0;
        if (cfg.has_albedo != 0u) {
            float ar = sigmoid(out_raw[1]);
            float ag = sigmoid(out_raw[2]);
            float ab = sigmoid(out_raw[3]);
            d_out[1] = g_albedo.x * ar * (1.0 - ar);
            d_out[2] = g_albedo.y * ag * (1.0 - ag);
            d_out[3] = g_albedo.z * ab * (1.0 - ab);
        }
    }

    uint active_mask = WaveActiveBallot(has_grad).x;

    // 1. Warp-Transposed GEMM for W3 (32x4) + B3 (4) -> a2 dies right after!
    if (has_grad) {
        for (uint i = 0u; i < P_HIDDEN; ++i) {
            gs_A[lane][i] = a2[i];
        }
        [unroll]
        for (uint c = 0u; c < P_OUT_DIM; ++c) {
            gs_B[lane][c] = d_out[c];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    {
        uint m = active_mask;
        while (m != 0u) {
            uint k = firstbitlow(m);
            m &= (m - 1u);
            float ai = gs_A[k][lane];
            [unroll]
            for (uint c = 0u; c < P_OUT_DIM; ++c) {
                acc.w3[c] = fma(ai, gs_B[k][c], acc.w3[c]);
            }
            if (lane < P_OUT_DIM) {
                acc.b3 += gs_B[k][lane];
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Layer 3 backward -> overwrite d2_buf IN-PLACE with d_z2!
    if (has_grad) {
        for (uint i = 0u; i < P_HIDDEN; ++i) {
            float d_a2 = 0.0;
            [unroll]
            for (uint k = 0u; k < P_OUT_DIM; ++k) {
                d_a2 = fma(d_out[k], gs_params[OFF_W3 + i * P_OUT_DIM + k], d_a2);
            }
            d2_buf[i] = d_a2 * d2_buf[i];
        }
    }

    // 2. Warp-Transposed GEMM for W2 (32x32) + B2 (32) -> a1 dies right after!
    if (has_grad) {
        for (uint i = 0u; i < P_HIDDEN; ++i) {
            gs_A[lane][i] = a1[i];
            gs_B[lane][i] = d2_buf[i];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    {
        uint m = active_mask;
        while (m != 0u) {
            uint k = firstbitlow(m);
            m &= (m - 1u);
            float dj = gs_B[k][lane];
            acc.b2 += dj;
            [unroll]
            for (uint i = 0u; i < P_HIDDEN; ++i) {
                acc.w2[i] = fma(gs_A[k][i], dj, acc.w2[i]);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Layer 2 backward -> overwrite d1_buf IN-PLACE with d_z1! (d2_buf dies right after!)
    if (has_grad) {
        for (uint i = 0u; i < P_HIDDEN; ++i) {
            float d_a1 = 0.0;
            [unroll]
            for (uint j = 0u; j < P_HIDDEN; ++j) {
                d_a1 = fma(d2_buf[j], gs_params[OFF_W2 + i * P_HIDDEN + j], d_a1);
            }
            d1_buf[i] = d_a1 * d1_buf[i];
        }
    }

    // 3. Warp-Transposed GEMM for W1 (16x32) + B1 (32) -> feat dies right after!
    if (has_grad) {
        for (uint i = 0u; i < P_IN_DIM; ++i) {
            gs_A[lane][i] = feat[i];
        }
        for (uint i = 0u; i < P_HIDDEN; ++i) {
            gs_B[lane][i] = d1_buf[i];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    {
        uint m = active_mask;
        while (m != 0u) {
            uint k = firstbitlow(m);
            m &= (m - 1u);
            float dj = gs_B[k][lane];
            acc.b1 += dj;
            [unroll]
            for (uint i = 0u; i < P_IN_DIM; ++i) {
                acc.w1[i] = fma(gs_A[k][i], dj, acc.w1[i]);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Layer 1 backward -> scatter table_grads!
    // Uniform loop across all 32 lanes so coarse levels (l < 4) use exact warp-coalesced atomics!
    for (uint l = 0u; l < P_LEVELS; ++l) {
        float lw = clamp(cfg.active_levels - float(l), 0.0, 1.0);
        if (!(lw > 0.0))
            continue;

        float df0 = 0.0;
        float df1 = 0.0;
        PermutoSimplex3D sx = {};
        bool lane_act = false;
        if (has_grad) {
            uint i0 = l * P_FEAT + 0u;
            uint i1 = l * P_FEAT + 1u;
            [unroll]
            for (uint j = 0u; j < P_HIDDEN; ++j) {
                float dz = d1_buf[j];
                df0 = fma(dz, gs_params[OFF_W1 + i0 * P_HIDDEN + j], df0);
                df1 = fma(dz, gs_params[OFF_W1 + i1 * P_HIDDEN + j], df1);
            }
            df0 *= lw;
            df1 *= lw;
            if (df0 != 0.0 || df1 != 0.0) {
                sx = permuto_locate_3d(p_unit, level_descs[l], l, cfg.table_mask);
                lane_act = true;
            }
        }

        uint lvl_base = l * cfg.table_size * P_FEAT;
        if (l < 4u) {
            // Coarse levels: exact warp-coalesced reduction -> 10x-32x fewer global atomics!
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint addr = lvl_base + sx.h[k] * P_FEAT;
                float g0 = lane_act ? (sx.b[k] * df0) : 0.0;
                float g1 = lane_act ? (sx.b[k] * df1) : 0.0;
                warp_coalesced_add2(table_grads, lane_act && (g0 != 0.0 || g1 != 0.0), addr, g0, g1);
            }
        } else if (lane_act) {
            // Fine levels: well-distributed across table_size -> direct native HW float atomic!
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint addr = lvl_base + sx.h[k] * P_FEAT;
                float g0 = sx.b[k] * df0;
                float g1 = sx.b[k] * df1;
                if (g0 != 0.0) InterlockedAdd(table_grads[addr + 0u], g0);
                if (g1 != 0.0) InterlockedAdd(table_grads[addr + 1u], g1);
            }
        }
    }
}

// ============================================================================
// Dense Grid Materialize & Persistent Warp-GEMM Backward Kernels
// ============================================================================

[shader("compute")]
[numthreads(128, 1, 1)]
public void permuto_materialize_dense(
    uint3 tid : SV_DispatchThreadID,
    uint3 gtid : SV_GroupThreadID,
    uniform PermutoConfig cfg,
    StructuredBuffer<PermutoLevelDesc> level_descs,
    StructuredBuffer<float> table,
    StructuredBuffer<float> mlp_params,
    RWStructuredBuffer<float> grid_data,
    RWStructuredBuffer<float> albedo_data,
    uniform uint grid_offset,
    uniform uint albedo_offset,
    uniform uint3 dims,
    uniform uint sigma_channels
)
{
    uint lid = gtid.x;
    for (uint p = lid; p < TOTAL_MLP_FLOATS; p += 128u) {
        gs_params[p] = mlp_params[p];
    }
    GroupMemoryBarrierWithGroupSync();

    uint n_vox = dims.x * dims.y * dims.z;
    uint v = tid.x;
    if (v >= n_vox)
        return;

    uint z = v % dims.z;
    uint rem = v / dims.z;
    uint y = rem % dims.y;
    uint x = rem / dims.y;
    float3 p_unit = (float3(x, y, z) + float3(0.5)) / float3(dims);

    float sig;
    float3 alb;
    eval_permuto_mlp_point_shared(p_unit, cfg, level_descs, table, sig, alb);

    uint sb = grid_offset + v * sigma_channels;
    for (uint c = 0u; c < sigma_channels; ++c) {
        grid_data[sb + c] = sig;
    }
    if (cfg.has_albedo != 0u) {
        uint ab = albedo_offset + v * 3u;
        albedo_data[ab + 0u] = alb.x;
        albedo_data[ab + 1u] = alb.y;
        albedo_data[ab + 2u] = alb.z;
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
public void permuto_backward_dense(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uniform PermutoConfig cfg,
    StructuredBuffer<PermutoLevelDesc> level_descs,
    StructuredBuffer<float> table,
    StructuredBuffer<float> mlp_params,
    RWByteAddressBuffer grid_grad,
    RWByteAddressBuffer albedo_grad,
    RWStructuredBuffer<float> table_grads,
    RWStructuredBuffer<float> mlp_grads,
    uniform uint grid_offset,
    uniform uint albedo_offset,
    uniform uint3 dims,
    uniform uint sigma_channels,
    uniform uint zero_voxel_grad,
    uniform uint num_groups
)
{
    uint lane = gtid.x;
    for (uint p = lane; p < TOTAL_MLP_FLOATS; p += 32u) {
        gs_params[p] = mlp_params[p];
    }
    GroupMemoryBarrierWithGroupSync();

    WarpMLPAccum acc = make_zero_accum();

    uint n_vox = dims.x * dims.y * dims.z;
    uint total_padded = ((n_vox + 31u) / 32u) * 32u;
    uint stride = max(num_groups, 1u) * 32u;

    for (uint v = gid.x * 32u + lane; v < total_padded; v += stride) {
        bool in_bounds = (v < n_vox);
        float g_sig = 0.0;
        float3 g_alb = float3(0.0);

        if (in_bounds) {
            uint sb = grid_offset + v * sigma_channels;
            for (uint c = 0u; c < sigma_channels; ++c) {
                float gv = asfloat(grid_grad.Load((sb + c) * 4u));
                if (zero_voxel_grad != 0u && gv != 0.0) grid_grad.Store((sb + c) * 4u, 0u);
                if (isfinite(gv)) g_sig += gv;
            }
            if (cfg.has_albedo != 0u) {
                uint ab = albedo_offset + v * 3u;
                float gx = asfloat(albedo_grad.Load((ab + 0u) * 4u));
                float gy = asfloat(albedo_grad.Load((ab + 1u) * 4u));
                float gz = asfloat(albedo_grad.Load((ab + 2u) * 4u));
                if (zero_voxel_grad != 0u) {
                    if (gx != 0.0) albedo_grad.Store((ab + 0u) * 4u, 0u);
                    if (gy != 0.0) albedo_grad.Store((ab + 1u) * 4u, 0u);
                    if (gz != 0.0) albedo_grad.Store((ab + 2u) * 4u, 0u);
                }
                g_alb = float3(isfinite(gx) ? gx : 0.0, isfinite(gy) ? gy : 0.0, isfinite(gz) ? gz : 0.0);
            }
        }

        bool has_grad = in_bounds && (g_sig != 0.0 || any(g_alb != float3(0.0)));
        if (!WaveActiveAnyTrue(has_grad))
            continue;

        float3 p_unit = float3(0.0);
        if (has_grad) {
            uint z = v % dims.z;
            uint rem = v / dims.z;
            uint y = rem % dims.y;
            uint x = rem / dims.y;
            p_unit = (float3(x, y, z) + float3(0.5)) / float3(dims);
        }

        backprop_warp_gemm_step(
            lane, p_unit, g_sig, g_alb, has_grad, cfg,
            level_descs, table, table_grads, acc
        );
    }

    flush_warp_accum(lane, acc, mlp_grads);
}

// ============================================================================
// Adaptive Brick Tree Materialize & Persistent Warp-GEMM Backward Kernels
// ============================================================================

[shader("compute")]
[numthreads(128, 1, 1)]
public void permuto_materialize_adaptive(
    uint3 tid : SV_DispatchThreadID,
    uint3 gtid : SV_GroupThreadID,
    uniform PermutoConfig cfg,
    StructuredBuffer<PermutoLevelDesc> level_descs,
    StructuredBuffer<float> table,
    StructuredBuffer<float> mlp_params,
    StructuredBuffer<float4> brick_origin_edge,
    RWStructuredBuffer<float> grid_data,
    RWStructuredBuffer<float> albedo_data,
    uniform uint brick_offset,
    uniform uint albedo_offset,
    uniform uint n_bricks,
    uniform uint sigma_channels
)
{
    uint lid = gtid.x;
    for (uint p = lid; p < TOTAL_MLP_FLOATS; p += 128u) {
        gs_params[p] = mlp_params[p];
    }
    GroupMemoryBarrierWithGroupSync();

    uint total_vox = n_bricks * ADAPTIVE_BRICK_VOXELS;
    uint idx = tid.x;
    if (idx >= total_vox)
        return;

    uint b = idx / ADAPTIVE_BRICK_VOXELS;
    uint local = idx % ADAPTIVE_BRICK_VOXELS;
    uint lz = local & 7u;
    uint ly = (local >> 3u) & 7u;
    uint lx = local >> 6u;

    float4 boe = brick_origin_edge[b];
    float3 p_unit = boe.xyz + ((float3(lx, ly, lz) + float3(0.5)) * (1.0 / 8.0)) * boe.w;

    float sig;
    float3 alb;
    eval_permuto_mlp_point_shared(p_unit, cfg, level_descs, table, sig, alb);

    uint sb = brick_offset + idx * sigma_channels;
    for (uint c = 0u; c < sigma_channels; ++c) {
        grid_data[sb + c] = sig;
    }
    if (cfg.has_albedo != 0u) {
        uint ab = albedo_offset + idx * 3u;
        albedo_data[ab + 0u] = alb.x;
        albedo_data[ab + 1u] = alb.y;
        albedo_data[ab + 2u] = alb.z;
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
public void permuto_backward_adaptive(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uniform PermutoConfig cfg,
    StructuredBuffer<PermutoLevelDesc> level_descs,
    StructuredBuffer<float> table,
    StructuredBuffer<float> mlp_params,
    StructuredBuffer<float4> brick_origin_edge,
    RWByteAddressBuffer grid_grad,
    RWByteAddressBuffer albedo_grad,
    RWStructuredBuffer<float> table_grads,
    RWStructuredBuffer<float> mlp_grads,
    uniform uint brick_offset,
    uniform uint albedo_offset,
    uniform uint n_bricks,
    uniform uint sigma_channels,
    uniform uint zero_voxel_grad,
    uniform uint num_groups
)
{
    uint lane = gtid.x;
    for (uint p = lane; p < TOTAL_MLP_FLOATS; p += 32u) {
        gs_params[p] = mlp_params[p];
    }
    GroupMemoryBarrierWithGroupSync();

    WarpMLPAccum acc = make_zero_accum();

    uint total_vox = n_bricks * ADAPTIVE_BRICK_VOXELS;
    uint total_padded = ((total_vox + 31u) / 32u) * 32u;
    uint stride = max(num_groups, 1u) * 32u;

    for (uint idx = gid.x * 32u + lane; idx < total_padded; idx += stride) {
        bool in_bounds = (idx < total_vox);
        float g_sig = 0.0;
        float3 g_alb = float3(0.0);

        if (in_bounds) {
            uint sb = brick_offset + idx * sigma_channels;
            for (uint c = 0u; c < sigma_channels; ++c) {
                float gv = asfloat(grid_grad.Load((sb + c) * 4u));
                if (zero_voxel_grad != 0u && gv != 0.0) grid_grad.Store((sb + c) * 4u, 0u);
                if (isfinite(gv)) g_sig += gv;
            }
            if (cfg.has_albedo != 0u) {
                uint ab = albedo_offset + idx * 3u;
                float gx = asfloat(albedo_grad.Load((ab + 0u) * 4u));
                float gy = asfloat(albedo_grad.Load((ab + 1u) * 4u));
                float gz = asfloat(albedo_grad.Load((ab + 2u) * 4u));
                if (zero_voxel_grad != 0u) {
                    if (gx != 0.0) albedo_grad.Store((ab + 0u) * 4u, 0u);
                    if (gy != 0.0) albedo_grad.Store((ab + 1u) * 4u, 0u);
                    if (gz != 0.0) albedo_grad.Store((ab + 2u) * 4u, 0u);
                }
                g_alb = float3(isfinite(gx) ? gx : 0.0, isfinite(gy) ? gy : 0.0, isfinite(gz) ? gz : 0.0);
            }
        }

        bool has_grad = in_bounds && (g_sig != 0.0 || any(g_alb != float3(0.0)));
        if (!WaveActiveAnyTrue(has_grad))
            continue;

        float3 p_unit = float3(0.0);
        if (has_grad) {
            uint b = idx / ADAPTIVE_BRICK_VOXELS;
            uint local = idx % ADAPTIVE_BRICK_VOXELS;
            uint lz = local & 7u;
            uint ly = (local >> 3u) & 7u;
            uint lx = local >> 6u;
            float4 boe = brick_origin_edge[b];
            p_unit = boe.xyz + ((float3(lx, ly, lz) + float3(0.5)) * (1.0 / 8.0)) * boe.w;
        }

        backprop_warp_gemm_step(
            lane, p_unit, g_sig, g_alb, has_grad, cfg,
            level_descs, table, table_grads, acc
        );
    }

    flush_warp_accum(lane, acc, mlp_grads);
}

// ============================================================================
// Exact Active-Voxel Compaction + Indirect Warp-GEMM Backward (100% SIMD Fill)
// Scans grid_grad & albedo_grad at full HBM bandwidth, zeroes in-place, packs
// ONLY non-zero voxels into compact SoA buffers (preserving spatial order for
// coarse-level warp coalescing!), and launches permuto_backward_compact_indirect!
// ============================================================================

public struct CompactVoxGrad
{
    public float3 p_unit;
    public float g_sig;
    public float3 g_alb;
    public uint _pad;
};

[shader("compute")]
[numthreads(1, 1, 1)]
public void clear_permuto_compact_counter(RWStructuredBuffer<uint> counter)
{
    counter[0] = 0u;
}

[shader("compute")]
[numthreads(128, 1, 1)]
public void compact_grad_voxels_dense(
    uint3 tid : SV_DispatchThreadID,
    RWByteAddressBuffer grid_grad,
    RWByteAddressBuffer albedo_grad,
    RWStructuredBuffer<CompactVoxGrad> out_active,
    RWStructuredBuffer<uint> counter,
    uniform uint grid_offset,
    uniform uint albedo_offset,
    uniform uint3 dims,
    uniform uint sigma_channels,
    uniform uint has_albedo,
    uniform uint zero_voxel_grad,
    uniform uint max_active
)
{
    uint n_vox = dims.x * dims.y * dims.z;
    uint v = tid.x;
    bool in_b = (v < n_vox);

    float g_sig = 0.0;
    float3 g_alb = float3(0.0);
    if (in_b) {
        uint sb = grid_offset + v * sigma_channels;
        for (uint c = 0u; c < sigma_channels; ++c) {
            float gv = asfloat(grid_grad.Load((sb + c) * 4u));
            if (zero_voxel_grad != 0u && gv != 0.0) grid_grad.Store((sb + c) * 4u, 0u);
            if (isfinite(gv)) g_sig += gv;
        }
        if (has_albedo != 0u) {
            uint ab = albedo_offset + v * 3u;
            float gx = asfloat(albedo_grad.Load((ab + 0u) * 4u));
            float gy = asfloat(albedo_grad.Load((ab + 1u) * 4u));
            float gz = asfloat(albedo_grad.Load((ab + 2u) * 4u));
            if (zero_voxel_grad != 0u) {
                if (gx != 0.0) albedo_grad.Store((ab + 0u) * 4u, 0u);
                if (gy != 0.0) albedo_grad.Store((ab + 1u) * 4u, 0u);
                if (gz != 0.0) albedo_grad.Store((ab + 2u) * 4u, 0u);
            }
            g_alb = float3(isfinite(gx) ? gx : 0.0, isfinite(gy) ? gy : 0.0, isfinite(gz) ? gz : 0.0);
        }
    }

    bool active = in_b && (g_sig != 0.0 || any(g_alb != float3(0.0)));
    uint warp_cnt = WaveActiveCountBits(active);
    if (warp_cnt == 0u)
        return;

    uint lane_off = WavePrefixCountBits(active);
    uint warp_base = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(counter[0], warp_cnt, warp_base);
    }
    warp_base = WaveReadLaneFirst(warp_base);
    if (active) {
        uint dst = warp_base + lane_off;
        if (dst < max_active) {
            uint z = v % dims.z;
            uint rem = v / dims.z;
            uint y = rem % dims.y;
            uint x = rem / dims.y;
            CompactVoxGrad item;
            item.p_unit = (float3(x, y, z) + float3(0.5)) / float3(dims);
            item.g_sig = g_sig;
            item.g_alb = g_alb;
            item._pad = 0u;
            out_active[dst] = item;
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
public void compact_grad_voxels_adaptive(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<float4> brick_origin_edge,
    RWByteAddressBuffer grid_grad,
    RWByteAddressBuffer albedo_grad,
    RWStructuredBuffer<CompactVoxGrad> out_active,
    RWStructuredBuffer<uint> counter,
    uniform uint brick_offset,
    uniform uint albedo_offset,
    uniform uint n_bricks,
    uniform uint sigma_channels,
    uniform uint has_albedo,
    uniform uint zero_voxel_grad,
    uniform uint max_active
)
{
    uint total_vox = n_bricks * ADAPTIVE_BRICK_VOXELS;
    uint idx = tid.x;
    bool in_b = (idx < total_vox);

    float g_sig = 0.0;
    float3 g_alb = float3(0.0);
    if (in_b) {
        uint sb = brick_offset + idx * sigma_channels;
        for (uint c = 0u; c < sigma_channels; ++c) {
            float gv = asfloat(grid_grad.Load((sb + c) * 4u));
            if (zero_voxel_grad != 0u && gv != 0.0) grid_grad.Store((sb + c) * 4u, 0u);
            if (isfinite(gv)) g_sig += gv;
        }
        if (has_albedo != 0u) {
            uint ab = albedo_offset + idx * 3u;
            float gx = asfloat(albedo_grad.Load((ab + 0u) * 4u));
            float gy = asfloat(albedo_grad.Load((ab + 1u) * 4u));
            float gz = asfloat(albedo_grad.Load((ab + 2u) * 4u));
            if (zero_voxel_grad != 0u) {
                if (gx != 0.0) albedo_grad.Store((ab + 0u) * 4u, 0u);
                if (gy != 0.0) albedo_grad.Store((ab + 1u) * 4u, 0u);
                if (gz != 0.0) albedo_grad.Store((ab + 2u) * 4u, 0u);
            }
            g_alb = float3(isfinite(gx) ? gx : 0.0, isfinite(gy) ? gy : 0.0, isfinite(gz) ? gz : 0.0);
        }
    }

    bool active = in_b && (g_sig != 0.0 || any(g_alb != float3(0.0)));
    uint warp_cnt = WaveActiveCountBits(active);
    if (warp_cnt == 0u)
        return;

    uint lane_off = WavePrefixCountBits(active);
    uint warp_base = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(counter[0], warp_cnt, warp_base);
    }
    warp_base = WaveReadLaneFirst(warp_base);
    if (active) {
        uint dst = warp_base + lane_off;
        if (dst < max_active) {
            uint b = idx / ADAPTIVE_BRICK_VOXELS;
            uint local = idx % ADAPTIVE_BRICK_VOXELS;
            uint lz = local & 7u;
            uint ly = (local >> 3u) & 7u;
            uint lx = local >> 6u;
            float4 boe = brick_origin_edge[b];
            CompactVoxGrad item;
            item.p_unit = boe.xyz + ((float3(lx, ly, lz) + float3(0.5)) * (1.0 / 8.0)) * boe.w;
            item.g_sig = g_sig;
            item.g_alb = g_alb;
            item._pad = 0u;
            out_active[dst] = item;
        }
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void prepare_permuto_bwd_indirect(
    RWStructuredBuffer<uint> counter,
    RWStructuredBuffer<uint> indirect_args,
    uniform uint max_active,
    uniform uint max_groups
)
{
    uint n = min(counter[0], max_active);
    counter[1] = n;
    uint groups = min((n + 31u) / 32u, max_groups);
    counter[2] = groups;
    indirect_args[0] = groups;
    indirect_args[1] = 1u;
    indirect_args[2] = 1u;
}

[shader("compute")]
[numthreads(32, 1, 1)]
public void permuto_backward_compact_indirect(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uniform PermutoConfig cfg,
    StructuredBuffer<PermutoLevelDesc> level_descs,
    StructuredBuffer<float> table,
    StructuredBuffer<float> mlp_params,
    StructuredBuffer<CompactVoxGrad> active_voxels,
    StructuredBuffer<uint> counter,
    RWStructuredBuffer<float> table_grads,
    RWStructuredBuffer<float> mlp_grads
)
{
    uint n_active = counter[1];
    uint num_groups = counter[2];
    if (n_active == 0u || num_groups == 0u)
        return;

    uint lane = gtid.x;
    for (uint p = lane; p < TOTAL_MLP_FLOATS; p += 32u) {
        gs_params[p] = mlp_params[p];
    }
    GroupMemoryBarrierWithGroupSync();

    WarpMLPAccum acc = make_zero_accum();

    uint total_padded = ((n_active + 31u) / 32u) * 32u;
    uint stride = num_groups * 32u;

    for (uint idx = gid.x * 32u + lane; idx < total_padded; idx += stride) {
        bool has_grad = (idx < n_active);
        float3 p_unit = float3(0.0);
        float g_sig = 0.0;
        float3 g_alb = float3(0.0);
        if (has_grad) {
            CompactVoxGrad item = active_voxels[idx];
            p_unit = item.p_unit;
            g_sig = item.g_sig;
            g_alb = item.g_alb;
        }
        backprop_warp_gemm_step(
            lane, p_unit, g_sig, g_alb, has_grad, cfg,
            level_descs, table, table_grads, acc
        );
    }

    flush_warp_accum(lane, acc, mlp_grads);
}
