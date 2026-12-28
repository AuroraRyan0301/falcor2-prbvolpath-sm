// SPDX-License-Identifier: Apache-2.0
// Heterogeneous & homogeneous participating media for Falcor2 Sample Matching PRB.

module volume;

/// Type of participating medium.
public static const uint MEDIUM_TYPE_HOMOGENEOUS = 0u;
public static const uint MEDIUM_TYPE_HETEROGENEOUS = 1u;

/// Descriptor for one participating medium in a VolumeScene.
/// Supports both homogeneous RGB media and heterogeneous 3D voxel grids
/// (1-channel achromatic or 3-channel chromatic RGB extinction).
public struct VolumeDesc
{
    /// World-space axis-aligned bounding box min corner.
    public float3 aabb_min;
    /// MEDIUM_TYPE_HOMOGENEOUS or MEDIUM_TYPE_HETEROGENEOUS.
    public uint medium_type;

    /// World-space axis-aligned bounding box max corner.
    public float3 aabb_max;
    /// Global scalar multiplier on extinction (matches Mitsuba's medium `scale`).
    public float scale;

    /// Constant extinction (used for homogeneous media).
    public float3 const_sigma_t;
    /// Scalar majorant >= max(scale * sigma_t) across all voxels and channels.
    public float majorant;

    /// Single-scattering albedo (RGB).
    public float3 albedo;
    /// Henyey-Greenstein phase function anisotropy g in (-1, 1); 0 = isotropic.
    public float anisotropy;

    /// 3D grid resolution (nx, ny, nz) for heterogeneous media.
    public uint3 grid_dims;
    /// Number of extinction channels in the grid (1 or 3).
    public uint grid_channels;

    /// Float offset into the shared packed extinction grid buffer.
    public uint grid_offset;
    /// Whether this medium enables next-event estimation (default 1).
    public uint use_nee;
    /// Padding to 16-byte alignment.
    public uint _pad0;
    public uint _pad1;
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
};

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

/// Load raw grid value at integer voxel coordinates (x, y, z) as float3.
float3 load_voxel_rgb(StructuredBuffer<float> grid_data, const VolumeDesc vol, uint x, uint y, uint z)
{
    if (vol.grid_channels == 1u) {
        float v = grid_data[voxel_float_index(vol, x, y, z, 0u)];
        return float3(v, v, v);
    }
    uint base = voxel_float_index(vol, x, y, z, 0u);
    return float3(grid_data[base], grid_data[base + 1u], grid_data[base + 2u]);
}

/// Evaluate trilinearly interpolated extinction sigma_t(p) of a dense grid medium.
/// Uses cell-centered coordinates matching Mitsuba 3's `gridvolume`:
///   coord = clamp(u * dims - 0.5, 0, dims - 1).
public float3 dense_eval_sigma_t(StructuredBuffer<float> grid_data, const VolumeDesc vol, const float3 p_ws)
{
    float3 extent = max(vol.aabb_max - vol.aabb_min, float3(1e-12));
    float3 u = (p_ws - vol.aabb_min) / extent;
    // Clamp to [0, 1] inside the volume domain
    u = clamp(u, float3(0.0), float3(1.0));

    float3 dims_f = float3(vol.grid_dims);
    float3 coord = clamp(u * dims_f - float3(0.5), float3(0.0), max(dims_f - float3(1.0), float3(0.0)));

    uint3 i0 = uint3(floor(coord));
    uint3 i1 = min(i0 + uint3(1u), vol.grid_dims - uint3(1u));
    float3 f = coord - float3(i0);
    float3 omf = float3(1.0) - f;

    float3 c000 = load_voxel_rgb(grid_data, vol, i0.x, i0.y, i0.z);
    float3 c001 = load_voxel_rgb(grid_data, vol, i0.x, i0.y, i1.z);
    float3 c010 = load_voxel_rgb(grid_data, vol, i0.x, i1.y, i0.z);
    float3 c011 = load_voxel_rgb(grid_data, vol, i0.x, i1.y, i1.z);
    float3 c100 = load_voxel_rgb(grid_data, vol, i1.x, i0.y, i0.z);
    float3 c101 = load_voxel_rgb(grid_data, vol, i1.x, i0.y, i1.z);
    float3 c110 = load_voxel_rgb(grid_data, vol, i1.x, i1.y, i0.z);
    float3 c111 = load_voxel_rgb(grid_data, vol, i1.x, i1.y, i1.z);

    float3 val =
        (omf.x * omf.y * omf.z) * c000 +
        (omf.x * omf.y * f.z)   * c001 +
        (omf.x * f.y   * omf.z) * c010 +
        (omf.x * f.y   * f.z)   * c011 +
        (f.x   * omf.y * omf.z) * c100 +
        (f.x   * omf.y * f.z)   * c101 +
        (f.x   * f.y   * omf.z) * c110 +
        (f.x   * f.y   * f.z)   * c111;

    return max(val * vol.scale, float3(0.0));
}

/// Adjoint trilinear splat: given dL/d(sigma_t) and dL/d(sigma_s) at world position p_ws,
/// accumulates dL/d(grid_data) into `grid_grad` using the exact adjoint of `dense_eval_sigma_t`.
/// Note: sigma_s = albedo * sigma_t, so total dL/d(sigma_t) = d_sigma_t + albedo * d_sigma_s.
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

    float3 extent = max(vol.aabb_max - vol.aabb_min, float3(1e-12));
    float3 u = clamp((p_ws - vol.aabb_min) / extent, float3(0.0), float3(1.0));

    float3 dims_f = float3(vol.grid_dims);
    float3 coord = clamp(u * dims_f - float3(0.5), float3(0.0), max(dims_f - float3(1.0), float3(0.0)));

    uint3 i0 = uint3(floor(coord));
    uint3 i1 = min(i0 + uint3(1u), vol.grid_dims - uint3(1u));
    float3 f = coord - float3(i0);
    float3 omf = float3(1.0) - f;

    float wx[2] = { omf.x, f.x };
    float wy[2] = { omf.y, f.y };
    float wz[2] = { omf.z, f.z };

    uint ix[2] = { i0.x, i1.x };
    uint iy[2] = { i0.y, i1.y };
    uint iz[2] = { i0.z, i1.z };

    if (vol.grid_channels == 1u) {
        float g_scalar = g_sigma_t.x + g_sigma_t.y + g_sigma_t.z;
        [unroll]
        for (uint a = 0u; a < 2u; ++a) {
            [unroll]
            for (uint b = 0u; b < 2u; ++b) {
                [unroll]
                for (uint c = 0u; c < 2u; ++c) {
                    float w = wx[a] * wy[b] * wz[c];
                    atomic_add_float(grid_grad, voxel_float_index(vol, ix[a], iy[b], iz[c], 0u), w * g_scalar);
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
                    uint base = voxel_float_index(vol, ix[a], iy[b], iz[c], 0u);
                    atomic_add_float(grid_grad, base + 0u, w * g_sigma_t.x);
                    atomic_add_float(grid_grad, base + 1u, w * g_sigma_t.y);
                    atomic_add_float(grid_grad, base + 2u, w * g_sigma_t.z);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Medium-type dispatch. A scene can mix medium types, so dispatch is at runtime
// on `vol.medium_type`.
// ---------------------------------------------------------------------------

/// Extinction sigma_t(p) (already multiplied by `vol.scale`) of medium `vol` at world position `p`.
public float3 medium_eval_sigma_t(MediaData media, const VolumeDesc vol, const float3 p)
{
    switch (vol.medium_type) {
    case MEDIUM_TYPE_HETEROGENEOUS:
        return dense_eval_sigma_t(media.grid_data, vol, p);
    // Phase 1: MEDIUM_TYPE_ADAPTIVE (brick tree) lookup goes here.
    default:
        return vol.const_sigma_t * vol.scale;
    }
}

/// Accumulate dL/d(parameters) of medium `vol` into `media.grid_grad`, given dL/d(sigma_t)
/// and dL/d(sigma_s) at world position `p`. Homogeneous media have no gradient storage.
public void medium_accumulate_grad(
    MediaData media,
    const VolumeDesc vol,
    const float3 p,
    const float3 d_sigma_t,
    const float3 d_sigma_s
)
{
    switch (vol.medium_type) {
    case MEDIUM_TYPE_HETEROGENEOUS:
        dense_accumulate_grad(media.grid_grad, vol, p, d_sigma_t, d_sigma_s);
        break;
    // Phase 1: MEDIUM_TYPE_ADAPTIVE (brick tree) adjoint splat goes here.
    default:
        break;
    }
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

/// Iterates the majorant segments of medium `vol` along a ray, front to back, over [t_min, t_max].
/// Null-collision trackers take exponential steps with each segment's `kappa`; a step that
/// passes the segment end moves to the next segment and restarts at its `t0` (valid because
/// the exponential distribution is memoryless).
///
/// Dense grids (MEDIUM_TYPE_HETEROGENEOUS) yield exactly one segment [t_min, t_max] with
/// kappa = vol.majorant, and none if kappa <= 0 or t_max <= t_min.
public struct MajorantIterator
{
    float t_min;
    float t_max;
    float kappa;
    bool done;

    public __init(
        MediaData media,
        const VolumeDesc vol,
        const float3 origin,
        const float3 dir,
        const float t_min,
        const float t_max
    )
    {
        // Phase 1: MEDIUM_TYPE_ADAPTIVE will walk the brick tree along (origin, dir) here
        // and yield one segment per traversed node with that node's majorant.
        this.t_min = t_min;
        this.t_max = t_max;
        this.kappa = vol.majorant;
        this.done = (this.kappa <= 0.0) || (t_max <= t_min);
    }

    /// Writes the next segment to `seg` and returns true, or returns false when exhausted.
    [mutating]
    public bool next(out MajorantSegment seg)
    {
        seg.t0 = t_min;
        seg.t1 = t_max;
        seg.kappa = kappa;
        if (done)
            return false;
        done = true;
        return true;
    }
};
