// SPDX-License-Identifier: Apache-2.0
// Heterogeneous & homogeneous participating media for Falcor2 Sample Matching PRB.

module volume;

__exported import volpath_sm.quantized_volume;

/// Compile-time quantization mode for dense volume lookups: 0 = FP32 (default), 2 = bit-packed INT2, 4 = bit-packed INT4.
public extern static const bool USE_QUANT_VOLUME = false;
public extern static const bool USE_QUANT_INT2 = false;

/// Link-time constant (set like HAS_SCENE_GEOMETRY via the kernels' `constants`). False removes
/// all adaptive-brick-tree code from the kernels, which keeps the dense path as fast as before
/// adaptive media existed; adaptive volumes then render as empty. Defaults to true, so every
/// medium type works when the constant is not set.
public extern static const bool HAS_ADAPTIVE_MEDIA = true;

/// Link-time constant, set like HAS_ADAPTIVE_MEDIA (Python: VolumeBundle.has_albedo_grid). False
/// removes all spatially varying albedo code, so every volume uses its constant
/// VolumeDesc.albedo (volumes with an albedo grid then ignore it). Defaults to true.
public extern static const bool HAS_ALBEDO_GRIDS = true;

/// Link-time constant, set like HAS_ADAPTIVE_MEDIA (Python: any dense volume with
/// majorant_cell_factor > 0). False removes the dense majorant-grid traversal, so every dense
/// volume uses its single global VolumeDesc.majorant (volumes with F > 0 then still render
/// correctly, only slower). Defaults to true.
public extern static const bool HAS_DENSE_MAJORANT_GRIDS = true;

/// Type of participating medium.
public static const uint MEDIUM_TYPE_HOMOGENEOUS = 0u;
public static const uint MEDIUM_TYPE_HETEROGENEOUS = 1u;
/// Adaptive brick tree (hierarchical 8^3 bricks on the leaves of a root-grid octree forest).
/// See docs/adaptive_grid.md for the field definition and GPU layout.
public static const uint MEDIUM_TYPE_ADAPTIVE = 2u;

/// Node types stored in AdaptiveNode.info bits 31..30.
public static const uint ADAPTIVE_NODE_EMPTY = 0u;
public static const uint ADAPTIVE_NODE_LEAF = 1u;
public static const uint ADAPTIVE_NODE_INTERIOR = 2u;
/// Brick edge length in voxels (bricks are 8^3).
public static const uint ADAPTIVE_BRICK_DIM = 8u;
/// Floats per brick channel (8^3).
public static const uint ADAPTIVE_BRICK_VOXELS = 512u;
/// Floats per RGB albedo brick (8^3 x 3).
public static const uint ADAPTIVE_ALBEDO_BRICK_FLOATS = 1536u;

/// One node of an adaptive brick tree (8 bytes, StructuredBuffer stride 8).
///   info bits 31..30: type (ADAPTIVE_NODE_EMPTY / _LEAF / _INTERIOR)
///   info bits 29..0:  index (leaf: brick index relative to the volume's brick_offset;
///                     interior: ABSOLUTE node index of the first of 8 consecutive children,
///                     child order (o_x << 2) | (o_y << 1) | o_z)
///   majorant: leaf = max(brick) * scale * majorant_scale (0 if max <= 0); empty = 0;
///             interior = max of its 8 children.
public struct AdaptiveNode
{
    public uint info;
    public float majorant;
};

public uint adaptive_node_type(uint info) { return info >> 30u; }
public uint adaptive_node_index(uint info) { return info & 0x3FFFFFFFu; }

/// Descriptor for one participating medium in a VolumeScene.
/// Supports both homogeneous RGB media and heterogeneous 3D voxel grids
/// (1-channel achromatic or 3-channel chromatic RGB extinction).
public struct VolumeDesc
{
    /// World-space axis-aligned bounding box min corner.
    public float3 aabb_min;
    /// MEDIUM_TYPE_HOMOGENEOUS, MEDIUM_TYPE_HETEROGENEOUS or MEDIUM_TYPE_ADAPTIVE.
    public uint medium_type;

    /// World-space axis-aligned bounding box max corner.
    public float3 aabb_max;
    /// Global scalar multiplier on extinction (matches Mitsuba's medium `scale`).
    public float scale;

    /// Constant extinction (used for homogeneous media).
    public float3 const_sigma_t;
    /// Scalar majorant >= max(scale * sigma_t) across all voxels and channels.
    /// Adaptive media: global max node majorant (informational; shaders use node majorants).
    public float majorant;

    /// Single-scattering albedo (RGB).
    public float3 albedo;
    /// Henyey-Greenstein phase function anisotropy g in (-1, 1); 0 = isotropic.
    public float anisotropy;

    /// 3D grid resolution (nx, ny, nz) for heterogeneous media; root dims R for adaptive media.
    public uint3 grid_dims;
    /// Number of extinction channels in the grid / bricks (1 or 3).
    public uint grid_channels;

    /// Dense: float offset into the shared packed extinction grid buffer.
    /// Adaptive: absolute node index (into MediaData.nodes) of the first root node.
    public uint grid_offset;
    /// Whether this medium enables next-event estimation (default 1).
    public uint use_nee;
    /// Adaptive: absolute float index of brick 0 in grid_data / grid_grad (0 for other types).
    public uint brick_offset;
    /// Adaptive: maximum tree depth (root level = 0; 0 for other types).
    public uint max_depth;

    /// Float offset of this volume's RGB albedo grid in MediaData.albedo_data / albedo_grad
    /// (valid when has_albedo_grid != 0). Dense: NumPy array (nx, ny, nz, 3) with the sigma
    /// grid's dims. Adaptive: one 8^3 x 3 brick per sigma brick, same brick index, brick b at
    /// albedo_offset + b * ADAPTIVE_ALBEDO_BRICK_FLOATS.
    public uint albedo_offset;
    /// 1 if albedo is the grid at albedo_offset, 0 for the constant 'albedo' field above.
    public uint has_albedo_grid;
    /// Dense with majorant_cell_factor F > 0: float offset of this volume's cell majorant grid
    /// in MediaData.majorant_grid (0 otherwise). The cell grid has dims C = ceil(grid_dims / F)
    /// and NumPy order (Cx, Cy, Cz) (z fastest): cell (cx, cy, cz) at
    /// majorant_grid_offset + (cx * C.y + cy) * C.z + cz. Cell value = max(0, max over channels
    /// and voxels v with v_a in [c_a F - 1, (c_a + 1) F] clamped to the grid) * scale *
    /// majorant_scale (no min_majorant floor; 0 cells are skipped). Written by
    /// media_tools.slang dense_update_majorant_grid. The halo makes it conservative for the
    /// cell box grown by half a voxel on every side.
    public uint majorant_grid_offset;
    /// Dense only: voxels per majorant cell edge F; 0 = one global majorant (VolumeDesc.majorant).
    public uint majorant_cell_factor;
};

/// All participating-media GPU resources, bound as a single `uniform MediaData media`
/// entry-point parameter. Python binds it from `VolumeBundle.media_binding()`
/// (falcor2_volpath_sm/volume.py); keep the field names in sync with that dict.
public struct MediaData
{
    /// Packed per-medium descriptors (`volume_count` entries).
    public StructuredBuffer<VolumeDesc> volumes;
    /// All heterogeneous extinction grids concatenated as flat floats.
    public StructuredBuffer<float> grid_data;
    /// Gradient accumulator with the same float layout as `grid_data`.
    public RWByteAddressBuffer grid_grad;
    /// Node pool of all adaptive brick trees (a 1-node dummy when there are none).
    public StructuredBuffer<AdaptiveNode> nodes;
    /// All RGB albedo grids / bricks concatenated as flat floats (a 1-float dummy when no
    /// volume has an albedo grid).
    public StructuredBuffer<float> albedo_data;
    /// Albedo gradient accumulator with the same float layout as albedo_data.
    public RWByteAddressBuffer albedo_grad;
    /// Cell majorant grids of all dense volumes with majorant_cell_factor > 0, concatenated
    /// (see VolumeDesc.majorant_grid_offset; a 1-float dummy when there are none).
    public StructuredBuffer<float> majorant_grid;
};

/// True for spatially varying media (dense grid or adaptive brick tree).
public bool is_heterogeneous_medium(const VolumeDesc vol)
{
    return vol.medium_type == MEDIUM_TYPE_HETEROGENEOUS || vol.medium_type == MEDIUM_TYPE_ADAPTIVE;
}

/// Result of ray-AABB intersection.
public struct AABBHit
{
    public bool hit;
    public float t_enter;
    public float t_exit;
};

/// Analytic slab ray-AABB intersection.
/// Returns hit=true if the ray intersects the box with t_exit > max(t_enter, 0).
public AABBHit intersect_aabb(const float3 origin, const float3 dir, const float3 bmin, const float3 bmax)
{
    AABBHit res;
    res.hit = false;
    res.t_enter = 0.0;
    res.t_exit = 0.0;

    float3 inv_dir = float3(
        abs(dir.x) > 1e-12 ? (1.0 / dir.x) : (dir.x >= 0.0 ? 1e30 : -1e30),
        abs(dir.y) > 1e-12 ? (1.0 / dir.y) : (dir.y >= 0.0 ? 1e30 : -1e30),
        abs(dir.z) > 1e-12 ? (1.0 / dir.z) : (dir.z >= 0.0 ? 1e30 : -1e30)
    );

    float3 t0 = (bmin - origin) * inv_dir;
    float3 t1 = (bmax - origin) * inv_dir;

    float3 tmin = min(t0, t1);
    float3 tmax = max(t0, t1);

    float t_enter = max(max(tmin.x, tmin.y), tmin.z);
    float t_exit = min(min(tmax.x, tmax.y), tmax.z);

    if (t_exit > max(t_enter, 0.0)) {
        res.hit = true;
        res.t_enter = t_enter;
        res.t_exit = t_exit;
    }
    return res;
}

/// Returns true if world-space point `p` lies inside [bmin, bmax].
public bool point_in_aabb(const float3 p, const float3 bmin, const float3 bmax)
{
    return all(p >= bmin) && all(p <= bmax);
}

/// Native float32 atomic add on a raw RWByteAddressBuffer (`float_index` counts floats).
/// On SPIR-V this is OpAtomicFAddEXT and needs shaderBufferFloat32AtomicAdd
/// (VK_EXT_shader_atomic_float). Zero, NaN and Inf contributions are dropped.
public void atomic_add_float(RWByteAddressBuffer buf, uint float_index, float value)
{
    if (value == 0.0 || isnan(value) || isinf(value))
        return;

    __target_switch
    {
    case spirv:
        // This is exactly how RWByteAddressBuffer.InterlockedAddF32 lowers on SPIR-V. Calling
        // InterlockedAddF32 directly also declares spvAtomicFloat32MinMaxEXT (Slang's
        // atomic_glsl_hlsl_nvapi_cuda_metal_float1 alias), which the emitted code never uses
        // but which upgrades the profile and prints warning E41012 on devices without
        // float atomic min/max.
        __atomic_add(__getEquivalentStructuredBuffer<float>(buf)[float_index], value);
    default:
        buf.InterlockedAddF32(float_index * 4u, value);
    }
}

/// Compute flat voxel index (row-major: ((x * ny + y) * nz + z) * channels + c,
/// matching numpy array layout of shape (nx, ny, nz, channels)).
public uint voxel_float_index(const VolumeDesc vol, uint x, uint y, uint z, uint c)
{
    return vol.grid_offset + ((x * vol.grid_dims.y + y) * vol.grid_dims.z + z) * vol.grid_channels + c;
}

// ---------------------------------------------------------------------------
// Dense voxel grid (MEDIUM_TYPE_HETEROGENEOUS)
// ---------------------------------------------------------------------------

/// Cell-centred trilinear interpolation in a block of `grid_data` laid out as a NumPy array of
/// shape (dims.x, dims.y, dims.z, channels) starting at float index `base`, at normalized
/// coordinates `x` in [0, 1]^3 (Mitsuba 3 `gridvolume` convention):
///   coord = clamp(x * dims - 0.5, 0, dims - 1).
/// Dense grids use the whole grid (x = u); adaptive leaves use their 8^3 brick (x = local l),
/// which clamps inside each brick. channels == 1 broadcasts to RGB. Unscaled, unclamped.
float3 trilinear_block_eval(StructuredBuffer<float> grid_data, const uint base, const uint3 dims, const uint channels, const float3 x)
{
    float3 dims_f = float3(dims);
    float3 coord = clamp(x * dims_f - float3(0.5), float3(0.0), max(dims_f - float3(1.0), float3(0.0)));

    uint3 i0 = uint3(floor(coord));
    uint3 i1 = min(i0 + uint3(1u), dims - uint3(1u));
    float3 f = coord - float3(i0);
    float3 omf = float3(1.0) - f;

    float3 c000 = load_block_voxel_rgb(grid_data, base, dims, channels, i0.x, i0.y, i0.z);
    float3 c001 = load_block_voxel_rgb(grid_data, base, dims, channels, i0.x, i0.y, i1.z);
    float3 c010 = load_block_voxel_rgb(grid_data, base, dims, channels, i0.x, i1.y, i0.z);
    float3 c011 = load_block_voxel_rgb(grid_data, base, dims, channels, i0.x, i1.y, i1.z);
    float3 c100 = load_block_voxel_rgb(grid_data, base, dims, channels, i1.x, i0.y, i0.z);
    float3 c101 = load_block_voxel_rgb(grid_data, base, dims, channels, i1.x, i0.y, i1.z);
    float3 c110 = load_block_voxel_rgb(grid_data, base, dims, channels, i1.x, i1.y, i0.z);
    float3 c111 = load_block_voxel_rgb(grid_data, base, dims, channels, i1.x, i1.y, i1.z);

    return
        (omf.x * omf.y * omf.z) * c000 +
        (omf.x * omf.y * f.z)   * c001 +
        (omf.x * f.y   * omf.z) * c010 +
        (omf.x * f.y   * f.z)   * c011 +
        (f.x   * omf.y * omf.z) * c100 +
        (f.x   * omf.y * f.z)   * c101 +
        (f.x   * f.y   * omf.z) * c110 +
        (f.x   * f.y   * f.z)   * c111;
}

/// Float index of voxel (x, y, z, channel 0) of a block (see trilinear_block_eval).
uint block_voxel_index(const uint base, const uint3 dims, const uint channels, uint x, uint y, uint z)
{
    return base + ((x * dims.y + y) * dims.z + z) * channels;
}

float3 load_block_voxel_rgb(StructuredBuffer<float> grid_data, const uint base, const uint3 dims, const uint channels, uint x, uint y, uint z)
{
    uint i = block_voxel_index(base, dims, channels, x, y, z);
    if (channels == 1u) {
        float v = grid_data[i];
        return float3(v, v, v);
    }
    return float3(grid_data[i], grid_data[i + 1u], grid_data[i + 2u]);
}

/// Exact adjoint of trilinear_block_eval: splats dL/d(value) `g` (RGB) into the 8 voxels.
/// channels == 1 receives the sum of the 3 RGB components.
void trilinear_block_splat(RWByteAddressBuffer grid_grad, const uint base, const uint3 dims, const uint channels, const float3 x, const float3 g)
{
    float3 dims_f = float3(dims);
    float3 coord = clamp(x * dims_f - float3(0.5), float3(0.0), max(dims_f - float3(1.0), float3(0.0)));

    uint3 i0 = uint3(floor(coord));
    uint3 i1 = min(i0 + uint3(1u), dims - uint3(1u));
    float3 f = coord - float3(i0);
    float3 omf = float3(1.0) - f;

    float wx[2] = { omf.x, f.x };
    float wy[2] = { omf.y, f.y };
    float wz[2] = { omf.z, f.z };

    uint ix[2] = { i0.x, i1.x };
    uint iy[2] = { i0.y, i1.y };
    uint iz[2] = { i0.z, i1.z };

    if (channels == 1u) {
        float g_scalar = g.x + g.y + g.z;
        [unroll]
        for (uint a = 0u; a < 2u; ++a) {
            [unroll]
            for (uint b = 0u; b < 2u; ++b) {
                [unroll]
                for (uint c = 0u; c < 2u; ++c) {
                    float w = wx[a] * wy[b] * wz[c];
                    atomic_add_float(grid_grad, block_voxel_index(base, dims, 1u, ix[a], iy[b], iz[c]), w * g_scalar);
                }
            }
        }
    } else {
        [unroll]
        for (uint a = 0u; a < 2u; ++a) {
            [unroll]
            for (uint b = 0u; b < 2u; ++b) {
                [unroll]
                for (uint c = 0u; c < 2u; ++c) {
                    float w = wx[a] * wy[b] * wz[c];
                    uint i = block_voxel_index(base, dims, channels, ix[a], iy[b], iz[c]);
                    atomic_add_float(grid_grad, i + 0u, w * g.x);
                    atomic_add_float(grid_grad, i + 1u, w * g.y);
                    atomic_add_float(grid_grad, i + 2u, w * g.z);
                }
            }
        }
    }
}

/// trilinear_block_eval of the sigma block (base, channels) and, with the same coordinates and
/// weights, of the RGB albedo block of the same dims starting at float index albedo_base of
/// albedo_data. Unscaled, unclamped (albedo is never scaled or clamped).
void trilinear_block_eval_pair(
    StructuredBuffer<float> grid_data,
    const uint base,
    const uint channels,
    StructuredBuffer<float> albedo_data,
    const uint albedo_base,
    const uint3 dims,
    const float3 x,
    out float3 sigma_raw,
    out float3 albedo
)
{
    float3 dims_f = float3(dims);
    float3 coord = clamp(x * dims_f - float3(0.5), float3(0.0), max(dims_f - float3(1.0), float3(0.0)));

    uint3 i0 = uint3(floor(coord));
    uint3 i1 = min(i0 + uint3(1u), dims - uint3(1u));
    float3 f = coord - float3(i0);
    float3 omf = float3(1.0) - f;

    float wx[2] = { omf.x, f.x };
    float wy[2] = { omf.y, f.y };
    float wz[2] = { omf.z, f.z };
    uint ix[2] = { i0.x, i1.x };
    uint iy[2] = { i0.y, i1.y };
    uint iz[2] = { i0.z, i1.z };

    // Same corner order as trilinear_block_eval (c000, c001, c010, ..., c111).
    sigma_raw = float3(0.0);
    albedo = float3(0.0);
    [unroll]
    for (uint a = 0u; a < 2u; ++a) {
        [unroll]
        for (uint b = 0u; b < 2u; ++b) {
            [unroll]
            for (uint c = 0u; c < 2u; ++c) {
                float w = wx[a] * wy[b] * wz[c];
                sigma_raw += w * load_block_voxel_rgb(grid_data, base, dims, channels, ix[a], iy[b], iz[c]);
                albedo += w * load_block_voxel_rgb(albedo_data, albedo_base, dims, 3u, ix[a], iy[b], iz[c]);
            }
        }
    }
}

/// Normalized volume coordinates u = clamp((p - bmin) / extent, 0, 1) (dense and adaptive).
float3 volume_unit_coord(const VolumeDesc vol, const float3 p_ws)
{
    float3 extent = max(vol.aabb_max - vol.aabb_min, float3(1e-12));
    return clamp((p_ws - vol.aabb_min) / extent, float3(0.0), float3(1.0));
}

// ---------------------------------------------------------------------------
// Dense voxel grid (MEDIUM_TYPE_HETEROGENEOUS)
// ---------------------------------------------------------------------------

/// Evaluate trilinearly interpolated extinction sigma_t(p) of a dense grid medium.
/// Uses cell-centered coordinates matching Mitsuba 3's `gridvolume`:
///   coord = clamp(u * dims - 0.5, 0, dims - 1).
public float3 dense_eval_sigma_t(StructuredBuffer<float> grid_data, const VolumeDesc vol, const float3 p_ws)
{
    float3 val = trilinear_block_eval(grid_data, vol.grid_offset, vol.grid_dims, vol.grid_channels, volume_unit_coord(vol, p_ws));
    return max(val * vol.scale, float3(0.0));
}

/// Adjoint trilinear splat: given dL/d(sigma_t) and dL/d(sigma_s) at world position p_ws,
/// accumulates dL/d(grid_data) into `grid_grad` using the exact adjoint of `dense_eval_sigma_t`.
/// Note: sigma_s = albedo * sigma_t, so total dL/d(sigma_t) = d_sigma_t + albedo * d_sigma_s.
/// Constant albedo only (ignores albedo grids); the integrator uses medium_accumulate_grad.
public void dense_accumulate_grad(
    RWByteAddressBuffer grid_grad,
    const VolumeDesc vol,
    const float3 p_ws,
    const float3 d_sigma_t,
    const float3 d_sigma_s
)
{
    float3 g_sigma_t = (d_sigma_t + vol.albedo * d_sigma_s) * vol.scale;
    if (!any(g_sigma_t != float3(0.0)))
        return;
    trilinear_block_splat(grid_grad, vol.grid_offset, vol.grid_dims, vol.grid_channels, volume_unit_coord(vol, p_ws), g_sigma_t);
}

// ---------------------------------------------------------------------------
// Adaptive brick tree (MEDIUM_TYPE_ADAPTIVE). Field definition: docs/adaptive_grid.md.
// Coordinates: g = u * R ("root-grid units"; each root cell is a unit cube). A node at depth d
// covers a cube of edge 2^-d in these units.
// ---------------------------------------------------------------------------

/// Descent cap (guards against malformed trees; a node still interior after this many
/// descents is treated as empty by eval / grad and by its own majorant by the iterator).
static const uint ADAPTIVE_MAX_DESCENT = 16u;
/// Cap on node visits (yielded or skipped) per MajorantIterator.next() call.
static const uint ADAPTIVE_MAX_VISITS_PER_NEXT = 128u;

/// Terminal node of a root-to-leaf descent.
struct AdaptiveLocation
{
    /// info / majorant of the terminal node (leaf or empty; interior only on early stop).
    uint info;
    float majorant;
    /// Local coordinates of the point inside the node, in [0, 1]^3.
    float3 l;
    /// Node min corner and edge length, in root-grid units.
    float3 lo;
    float size;
};

/// World position -> root-grid coordinates g = clamp((p - bmin) / extent, 0, 1) * R.
float3 adaptive_grid_coord(const VolumeDesc vol, const float3 p_ws)
{
    return volume_unit_coord(vol, p_ws) * float3(vol.grid_dims);
}

/// Descends from the root cell containing `g` (g in [0, R]) to a leaf or empty node.
/// With `stop_at_zero`, the descent also stops at a node whose majorant is <= 0 (its whole
/// subtree has sigma = 0); the iterator uses this, eval / grad never do.
AdaptiveLocation adaptive_locate(
    StructuredBuffer<AdaptiveNode> nodes,
    const uint3 root_dims,
    const uint root_base,
    const float3 g,
    const bool stop_at_zero
)
{
    uint3 c = min(uint3(floor(max(g, float3(0.0)))), root_dims - uint3(1u));
    AdaptiveLocation loc;
    loc.l = g - float3(c);
    loc.lo = float3(c);
    loc.size = 1.0;
    AdaptiveNode node = nodes[root_base + (c.x * root_dims.y + c.y) * root_dims.z + c.z];
    [loop]
    for (uint d = 0u; d < ADAPTIVE_MAX_DESCENT; ++d) {
        if (adaptive_node_type(node.info) != ADAPTIVE_NODE_INTERIOR)
            break;
        if (stop_at_zero && !(node.majorant > 0.0))
            break;
        uint ox = loc.l.x >= 0.5 ? 1u : 0u;
        uint oy = loc.l.y >= 0.5 ? 1u : 0u;
        uint oz = loc.l.z >= 0.5 ? 1u : 0u;
        float3 of = float3(float(ox), float(oy), float(oz));
        loc.l = loc.l * 2.0 - of;
        loc.size *= 0.5;
        loc.lo += of * loc.size;
        node = nodes[adaptive_node_index(node.info) + ((ox << 2u) | (oy << 1u) | oz)];
    }
    loc.info = node.info;
    loc.majorant = node.majorant;
    return loc;
}

/// Brick lookup for point `p_ws`: returns false for empty nodes, else the brick's base float
/// index and the point's local coordinates in the leaf.
bool adaptive_find_brick(MediaData media, const VolumeDesc vol, const float3 u, out uint base, out float3 l)
{
    AdaptiveLocation loc = adaptive_locate(media.nodes, vol.grid_dims, vol.grid_offset, u * float3(vol.grid_dims), false);
    base = vol.brick_offset + adaptive_node_index(loc.info) * (ADAPTIVE_BRICK_VOXELS * vol.grid_channels);
    l = loc.l;
    return adaptive_node_type(loc.info) == ADAPTIVE_NODE_LEAF;
}

/// Leaf lookup for unit coordinates `u`: returns false for empty nodes, else the leaf's brick
/// index (relative to the volume's brick_offset) and the point's local coordinates in the leaf.
bool adaptive_find_leaf(MediaData media, const VolumeDesc vol, const float3 u, out uint brick, out float3 l)
{
    AdaptiveLocation loc = adaptive_locate(media.nodes, vol.grid_dims, vol.grid_offset, u * float3(vol.grid_dims), false);
    brick = adaptive_node_index(loc.info);
    l = loc.l;
    return adaptive_node_type(loc.info) == ADAPTIVE_NODE_LEAF;
}

/// Extinction sigma_t(p) (times `vol.scale`, clamped at 0) of an adaptive brick tree.
/// Inside a leaf: cell-centred trilinear interpolation of its 8^3 brick, clamped at the brick border.
public float3 adaptive_eval_sigma_t(MediaData media, const VolumeDesc vol, const float3 p_ws)
{
    uint base;
    float3 l;
    if (!adaptive_find_brick(media, vol, volume_unit_coord(vol, p_ws), base, l))
        return float3(0.0);
    float3 val = trilinear_block_eval(media.grid_data, base, uint3(ADAPTIVE_BRICK_DIM), vol.grid_channels, l);
    return max(val * vol.scale, float3(0.0));
}

/// Exact adjoint of `adaptive_eval_sigma_t` (like the dense path, the max(., 0) is not
/// differentiated). Constant albedo only (ignores albedo grids); see medium_accumulate_grad. Splats into the 8 brick voxels of the leaf containing `p_ws`; nothing
/// for empty nodes.
public void adaptive_accumulate_grad(
    MediaData media,
    const VolumeDesc vol,
    const float3 p_ws,
    const float3 d_sigma_t,
    const float3 d_sigma_s
)
{
    float3 g_sigma_t = (d_sigma_t + vol.albedo * d_sigma_s) * vol.scale;
    if (!any(g_sigma_t != float3(0.0)))
        return;
    uint base;
    float3 l;
    if (!adaptive_find_brick(media, vol, volume_unit_coord(vol, p_ws), base, l))
        return;
    trilinear_block_splat(media.grid_grad, base, uint3(ADAPTIVE_BRICK_DIM), vol.grid_channels, l, g_sigma_t);
}

// ---------------------------------------------------------------------------
// Medium-type dispatch. A scene can mix medium types, so dispatch is at runtime
// on `vol.medium_type`.
// ---------------------------------------------------------------------------

/// Extinction sigma_t(p) (already multiplied by `vol.scale`) of medium `vol` at world position `p`.
/// Dense grids and adaptive leaves share one trilinear block lookup (one inlined copy per call site).
public float3 medium_eval_sigma_t(MediaData media, const VolumeDesc vol, const float3 p)
{
    bool adaptive = HAS_ADAPTIVE_MEDIA && vol.medium_type == MEDIUM_TYPE_ADAPTIVE;
    if (vol.medium_type != MEDIUM_TYPE_HETEROGENEOUS && !adaptive)
        return vol.const_sigma_t * vol.scale;

    float3 x = volume_unit_coord(vol, p);
    uint base = vol.grid_offset;
    uint3 dims = vol.grid_dims;
    if (adaptive) {
        float3 l;
        if (!adaptive_find_brick(media, vol, x, base, l))
            return float3(0.0);
        x = l;
        dims = uint3(ADAPTIVE_BRICK_DIM);
    }
    float3 val;
    if (USE_QUANT_VOLUME && !adaptive && vol.grid_channels == 1u) {
        val = trilinear_quant_eval_sigma(dims, x, USE_QUANT_INT2 ? 2u : 4u);
    } else {
        val = trilinear_block_eval(media.grid_data, base, dims, vol.grid_channels, x);
    }
    return max(val * vol.scale, float3(0.0));
}

/// True if medium `vol` takes its albedo from an albedo grid (always false when HAS_ALBEDO_GRIDS
/// is false; homogeneous media and adaptive volumes compiled out by HAS_ADAPTIVE_MEDIA never do).
bool medium_has_albedo_grid(const VolumeDesc vol)
{
    bool spatial = vol.medium_type == MEDIUM_TYPE_HETEROGENEOUS
        || (HAS_ADAPTIVE_MEDIA && vol.medium_type == MEDIUM_TYPE_ADAPTIVE);
    return HAS_ALBEDO_GRIDS && vol.has_albedo_grid != 0u && spatial;
}

/// Block containing `p` for a medium with an albedo grid (dense or adaptive, see
/// medium_has_albedo_grid): block coordinates `x`, sigma block base and dims (as in
/// medium_eval_sigma_t) and the base of the matching RGB albedo block. Returns false in
/// adaptive empty nodes.
bool medium_locate_albedo_block(
    MediaData media,
    const VolumeDesc vol,
    const float3 p,
    out float3 x,
    out uint base,
    out uint albedo_base,
    out uint3 dims
)
{
    x = volume_unit_coord(vol, p);
    base = vol.grid_offset;
    albedo_base = vol.albedo_offset;
    dims = vol.grid_dims;
    if (HAS_ADAPTIVE_MEDIA && vol.medium_type == MEDIUM_TYPE_ADAPTIVE) {
        uint brick;
        float3 l;
        if (!adaptive_find_leaf(media, vol, x, brick, l))
            return false;
        base = vol.brick_offset + brick * (ADAPTIVE_BRICK_VOXELS * vol.grid_channels);
        albedo_base = vol.albedo_offset + brick * ADAPTIVE_ALBEDO_BRICK_FLOATS;
        x = l;
        dims = uint3(ADAPTIVE_BRICK_DIM);
    }
    return true;
}

/// Extinction sigma_t(p) (as medium_eval_sigma_t) and single-scattering albedo(p) of medium `vol`,
/// so that sigma_s(p) = albedo * sigma_t. Use it wherever sigma_s is formed.
/// Albedo grids are interpolated exactly like the sigma field of their medium type, sharing the
/// descent and trilinear weights, but with no scale and no max(., 0). Adaptive empty nodes and
/// media without an albedo grid return the constant vol.albedo; without an albedo grid
/// sigma_t is exactly medium_eval_sigma_t(media, vol, p).
///
/// Keep the early medium_eval_sigma_t() branch for media without an albedo grid. A variant that
/// sent every grid medium through medium_locate_albedo_block + trilinear_block_eval (and loaded the
/// albedo only if has_albedo_grid) is equivalent in source, but with HAS_ALBEDO_GRIDS = true it made
/// adjoint_probes_sm return wrong gradients: up to 3.5x too small for linear / reservoir tail-slot
/// records on adaptive trees with empty nodes when NEE is on and gradient_samples_per_segment > 1.
/// The records and reservoir sums were bit-identical; only the probe kernel's output changed. The
/// error went away with Slang optimization = none and changed with = high, so it is a miscompile
/// that depends on the code shape (Falcor2-bundled Slang, slangpy 0.43, TITAN RTX). After any change
/// to this function or the tracking loops, check that the linear-mode gradients are identical with
/// HAS_ALBEDO_GRIDS false and true on such a tree (tests/test_albedo_grid.py, linear FD test).
public void medium_eval_sigma_t_albedo(
    MediaData media,
    const VolumeDesc vol,
    const float3 p,
    out float3 sigma_t,
    out float3 albedo
)
{
    albedo = vol.albedo;
    if (!medium_has_albedo_grid(vol)) {
        sigma_t = medium_eval_sigma_t(media, vol, p);
        return;
    }
    float3 x;
    uint base;
    uint albedo_base;
    uint3 dims;
    if (!medium_locate_albedo_block(media, vol, p, x, base, albedo_base, dims)) {
        sigma_t = float3(0.0);
        return;
    }
    float3 val;
    if (USE_QUANT_VOLUME && vol.medium_type == MEDIUM_TYPE_HETEROGENEOUS && vol.grid_channels == 1u) {
        uint qbits = USE_QUANT_INT2 ? 2u : 4u;
        val = trilinear_quant_eval_sigma(dims, x, qbits);
        albedo = trilinear_quant_eval_albedo(dims, x, qbits);
    } else {
        trilinear_block_eval_pair(media.grid_data, base, vol.grid_channels, media.albedo_data, albedo_base, dims, x, val, albedo);
    }
    sigma_t = max(val * vol.scale, float3(0.0));
}

/// Single-scattering albedo(p) of medium `vol` (see medium_eval_sigma_t_albedo).
public float3 medium_eval_albedo(MediaData media, const VolumeDesc vol, const float3 p)
{
    float3 sigma_t;
    float3 albedo;
    medium_eval_sigma_t_albedo(media, vol, p, sigma_t, albedo);
    return albedo;
}

/// Accumulate dL/d(parameters) of medium `vol` into `media.grid_grad` (and `media.albedo_grad`
/// for media with an albedo grid), given dL/d(sigma_t) and dL/d(sigma_s) at world position `p`,
/// with sigma_s = albedo * sigma_t. Homogeneous media have no gradient storage.
///   g_sigma_t = (d_sigma_t + albedo(p) * d_sigma_s) * scale   (max(., 0) not differentiated)
///   g_albedo  = sigma_t(p) * d_sigma_s                          (sigma_t after scale and max(., 0))
/// both splatted with the trilinear adjoint weights of the block containing `p`.
/// Without an albedo grid, or when d_sigma_s == 0 (then albedo(p) * d_sigma_s = 0 and
/// g_albedo = 0), this is exactly the constant-albedo computation.
public void medium_accumulate_grad(
    MediaData media,
    const VolumeDesc vol,
    const float3 p,
    const float3 d_sigma_t,
    const float3 d_sigma_s
)
{
    bool adaptive = HAS_ADAPTIVE_MEDIA && vol.medium_type == MEDIUM_TYPE_ADAPTIVE;
    if (vol.medium_type != MEDIUM_TYPE_HETEROGENEOUS && !adaptive)
        return;

    bool grid_albedo = HAS_ALBEDO_GRIDS && vol.has_albedo_grid != 0u && any(d_sigma_s != float3(0.0));
    float3 g_sigma_t = (d_sigma_t + vol.albedo * d_sigma_s) * vol.scale;
    if (!grid_albedo && !any(g_sigma_t != float3(0.0)))
        return;

    float3 x = volume_unit_coord(vol, p);
    uint base = vol.grid_offset;
    uint albedo_base = vol.albedo_offset;
    uint3 dims = vol.grid_dims;
    if (adaptive) {
        uint brick;
        float3 l;
        if (!adaptive_find_leaf(media, vol, x, brick, l))
            return;
        base = vol.brick_offset + brick * (ADAPTIVE_BRICK_VOXELS * vol.grid_channels);
        albedo_base = vol.albedo_offset + brick * ADAPTIVE_ALBEDO_BRICK_FLOATS;
        x = l;
        dims = uint3(ADAPTIVE_BRICK_DIM);
    }
    if (grid_albedo) {
        float3 sigma_t = max(trilinear_block_eval(media.grid_data, base, dims, vol.grid_channels, x) * vol.scale, float3(0.0));
        float3 albedo = trilinear_block_eval(media.albedo_data, albedo_base, dims, 3u, x);
        g_sigma_t = (d_sigma_t + albedo * d_sigma_s) * vol.scale;
        float3 g_albedo = sigma_t * d_sigma_s;
        if (any(g_albedo != float3(0.0)))
            trilinear_block_splat(media.albedo_grad, albedo_base, dims, 3u, x, g_albedo);
        if (!any(g_sigma_t != float3(0.0)))
            return;
    }
    trilinear_block_splat(media.grid_grad, base, dims, vol.grid_channels, x, g_sigma_t);
}

// ---------------------------------------------------------------------------
// Majorant segments for null-collision tracking.
// ---------------------------------------------------------------------------

/// Ray interval [t0, t1] over which the scalar majorant `kappa` bounds sigma_t in every channel.
public struct MajorantSegment
{
    public float t0;
    public float t1;
    public float kappa;
};

/// Ray parameter where the root-grid-space ray g0 + gd * t leaves the slab [lo, hi] of one axis,
/// or 3e38 when it does not move along the axis or the face lies on the root-grid border
/// (border nodes extend to infinity, matching the clamped field outside the AABB).
float adaptive_axis_exit(float gd, float g0, float lo, float hi, float root)
{
    float t = 3.0e38;
    if (gd > 1e-20 && hi < root)
        t = (hi - g0) / gd;
    else if (gd < -1e-20 && lo > 0.0)
        t = (lo - g0) / gd;
    return t;
}

/// Iterates the majorant segments of medium `vol` along a ray, front to back, over [t_min, t_max].
/// Null-collision trackers take exponential steps with each segment's `kappa`; a step that
/// passes the segment end moves to the next segment and restarts at its `t0` (valid because
/// the exponential distribution is memoryless).
///
/// Dense grids (MEDIUM_TYPE_HETEROGENEOUS) with majorant_cell_factor == 0 yield exactly one
/// segment [t_min, t_max] with kappa = vol.majorant, and none if kappa <= 0 or t_max <= t_min.
/// With majorant_cell_factor F > 0 they yield one segment per traversed majorant cell (F^3
/// voxels) with that cell's majorant, in ray order, exactly like adaptive nodes below: cells
/// with majorant <= 0 are skipped, border cells extend to infinity, same nudge / visit-cap rules.
///
/// Adaptive brick trees (MEDIUM_TYPE_ADAPTIVE) yield one segment per traversed node with that
/// node's majorant, in ray order. Nodes with majorant <= 0 (empty nodes, all-zero leaves, and
/// interior nodes whose whole subtree is zero) are skipped without being yielded, so segments
/// are sorted and non-overlapping but not necessarily contiguous. Consistent with the clamped
/// field definition, nodes on the root-grid border extend to infinity outside the AABB.
/// Robustness: each node is located at a point nudged `delta_t` forward along the ray and
/// every visit advances t by at least `delta_t` (doubling on consecutive degenerate visits);
/// at most ADAPTIVE_MAX_VISITS_PER_NEXT nodes
/// are visited per next() call, after which a zero-length segment (kappa = 1) is yielded so
/// the tracker's own iteration cap bounds the total work. Trackers consume a random number on a
/// zero-length segment but sample no collision in it.
public struct MajorantIterator
{
    /// Dense: segment start. Adaptive: current ray position (start of the next node).
    float t_min;
    float t_max;
    float kappa;
    bool done;
    // The iterator keeps the caller's medium and ray instead of derived traversal state: the
    // trackers keep them live anyway, so the adaptive branch adds no registers to the dense path.
    VolumeDesc vol;
    float3 origin;
    float3 dir;
    StructuredBuffer<AdaptiveNode> nodes;
    StructuredBuffer<float> majorant_grid;

    public __init(
        MediaData media,
        const VolumeDesc vol,
        const float3 origin,
        const float3 dir,
        const float t_min,
        const float t_max
    )
    {
        this.t_min = t_min;
        this.t_max = t_max;
        this.vol = vol;
        this.origin = origin;
        this.dir = dir;
        this.nodes = media.nodes;
        this.majorant_grid = media.majorant_grid;
        if (vol.medium_type == MEDIUM_TYPE_ADAPTIVE) {
            this.kappa = 0.0;
            this.done = !HAS_ADAPTIVE_MEDIA || !(t_max > t_min);
        } else if (HAS_DENSE_MAJORANT_GRIDS && vol.medium_type == MEDIUM_TYPE_HETEROGENEOUS && vol.majorant_cell_factor != 0u) {
            this.kappa = 0.0;
            this.done = !(t_max > t_min);
        } else {
            this.kappa = vol.majorant;
            this.done = (this.kappa <= 0.0) || (t_max <= t_min);
        }
    }

    /// Writes the next segment to `seg` and returns true, or returns false when exhausted.
    [mutating]
    public bool next(out MajorantSegment seg)
    {
        seg.t0 = t_min;
        seg.t1 = t_max;
        seg.kappa = kappa;
        bool has_seg = !done;
        if (has_seg) {
            if (HAS_ADAPTIVE_MEDIA && vol.medium_type == MEDIUM_TYPE_ADAPTIVE)
                has_seg = next_adaptive(seg);
            else if (dense_cells())
                has_seg = next_dense_cells(seg);
            else
                done = true;
        }
        return has_seg;
    }

    /// True for a dense volume traversed over its majorant cell grid.
    bool dense_cells()
    {
        return HAS_DENSE_MAJORANT_GRIDS && vol.medium_type == MEDIUM_TYPE_HETEROGENEOUS
            && vol.majorant_cell_factor != 0u;
    }

    /// Dense majorant-cell traversal, the same algorithm as next_adaptive on a uniform grid of
    /// cells, in voxel units g(t) = g0 + gd * t (g in [0, n]); cell c covers [c F, (c + 1) F)
    /// per axis (the last cell may be partial, and border cells extend to infinity).
    [mutating]
    bool next_dense_cells(inout MajorantSegment seg)
    {
        float3 extent = max(vol.aabb_max - vol.aabb_min, float3(1e-12));
        float3 dims_f = float3(vol.grid_dims);
        float3 to_grid = dims_f / extent;
        float3 g0 = (origin - vol.aabb_min) * to_grid;
        float3 gd = dir * to_grid;
        uint cf = vol.majorant_cell_factor;
        float cf_f = float(cf);
        uint3 cdims = (vol.grid_dims + uint3(cf - 1u)) / cf;
        // Forward nudge: 1e-4 voxel along the fastest-moving axis, and at least a few ulps of t.
        float max_gd = max(max(abs(gd.x), abs(gd.y)), max(abs(gd.z), 1e-30));
        float delta_t = max(1e-4 / max_gd, 1e-6 * max(abs(t_min), abs(t_max)));

        float s0 = t_min;
        float s1 = t_min;
        float s_kappa = 1.0;
        bool found = false;
        float nudge = delta_t;
        for (uint visit = 0u; visit < ADAPTIVE_MAX_VISITS_PER_NEXT; ++visit) {
            if (!(t_min < t_max)) {
                done = true;
                break;
            }
            float tp = t_min + min(nudge, 0.5 * (t_max - t_min));
            if (!(tp > t_min))
                tp = t_max;
            float3 g = clamp(g0 + gd * tp, float3(0.0), dims_f);
            uint3 c = min(uint3(floor(g / cf_f)), cdims - uint3(1u));
            float3 lo = float3(c) * cf_f;
            float3 hi = lo + cf_f;
            float t_exit = min(
                min(adaptive_axis_exit(gd.x, g0.x, lo.x, hi.x, dims_f.x),
                    adaptive_axis_exit(gd.y, g0.y, lo.y, hi.y, dims_f.y)),
                adaptive_axis_exit(gd.z, g0.z, lo.z, hi.z, dims_f.z));
            if (t_exit > tp) {
                nudge = delta_t;
            } else {
                t_exit = tp;
                nudge *= 2.0;
            }
            float m = majorant_grid[vol.majorant_grid_offset + (c.x * cdims.y + c.y) * cdims.z + c.z];
            s0 = t_min;
            s1 = min(t_exit, t_max);
            s_kappa = m;
            t_min = s1;
            if (m > 0.0) {
                found = true;
                break;
            }
        }
        if (!found && !done) {
            s0 = t_min;
            s1 = t_min;
            s_kappa = 1.0;
            found = true;
        }
        seg.t0 = s0;
        seg.t1 = s1;
        seg.kappa = s_kappa;
        return found;
    }

    /// Adaptive traversal. Node location and exit faces use the same root-grid-space ray
    /// g(t) = g0 + gd * t, so the located node always contains g(tp) in the arithmetic that
    /// computes its exit (mixing world-space exits with grid-space location let rounding put a
    /// near-parallel ray on the wrong side of a face, where it advanced by delta_t per visit).
    [mutating]
    bool next_adaptive(inout MajorantSegment seg)
    {
        float3 extent = max(vol.aabb_max - vol.aabb_min, float3(1e-12));
        float3 root_f = float3(vol.grid_dims);
        float3 to_grid = root_f / extent;
        float3 g0 = (origin - vol.aabb_min) * to_grid;
        float3 gd = dir * to_grid;
        // Forward nudge: 1e-4 of the finest node edge along the fastest-moving axis, and at
        // least a few ulps of t.
        float max_gd = max(max(abs(gd.x), abs(gd.y)), max(abs(gd.z), 1e-30));
        float eps_g = 1e-4 * exp2(-float(min(vol.max_depth, ADAPTIVE_MAX_DESCENT)));
        float delta_t = max(eps_g / max_gd, 1e-6 * max(abs(t_min), abs(t_max)));

        // Zero-length placeholder (kappa = 1) unless a node or the end is found within the
        // visit cap (a long run of empty nodes).
        float s0 = t_min;
        float s1 = t_min;
        float s_kappa = 1.0;
        bool found = false;
        // Back-off for the progress guard: doubles on consecutive visits whose exit was not past
        // the probe point, so even a degenerate ray needs only O(log) visits to move on.
        float nudge = delta_t;
        for (uint visit = 0u; visit < ADAPTIVE_MAX_VISITS_PER_NEXT; ++visit) {
            if (!(t_min < t_max)) {
                done = true;
                break;
            }
            float tp = t_min + min(nudge, 0.5 * (t_max - t_min));
            // An interval too short to split in float (tp rounds back to t_min) becomes one
            // final segment: without this, a node located on the wrong side of a face by
            // rounding gave no progress at all, and the ray burnt the visit cap on every next()
            // call until the tracker's iteration cap (one warp took ~200 ms in the probes kernel).
            if (!(tp > t_min))
                tp = t_max;
            float3 g = clamp(g0 + gd * tp, float3(0.0), root_f);
            AdaptiveLocation loc = adaptive_locate(nodes, vol.grid_dims, vol.grid_offset, g, true);

            // Exit face of the node box along the ray; faces on the root-grid border extend to
            // infinity (clamped field outside the AABB), and axes the ray does not move along never exit.
            float3 hi = loc.lo + float3(loc.size);
            float t_exit = min(
                min(adaptive_axis_exit(gd.x, g0.x, loc.lo.x, hi.x, root_f.x),
                    adaptive_axis_exit(gd.y, g0.y, loc.lo.y, hi.y, root_f.y)),
                adaptive_axis_exit(gd.z, g0.z, loc.lo.z, hi.z, root_f.z));
            if (t_exit > tp) {
                nudge = delta_t;
            } else {
                t_exit = tp;
                nudge *= 2.0;
            }

            s0 = t_min;
            s1 = min(t_exit, t_max);
            s_kappa = loc.majorant;
            t_min = s1;
            if (loc.majorant > 0.0) {
                found = true;
                break;
            }
        }
        if (!found && !done) {
            // Visit cap reached inside a long run of empty nodes: zero-length placeholder segment.
            s0 = t_min;
            s1 = t_min;
            s_kappa = 1.0;
            found = true;
        }
        seg.t0 = s0;
        seg.t1 = s1;
        seg.kappa = s_kappa;
        return found;
    }
};
