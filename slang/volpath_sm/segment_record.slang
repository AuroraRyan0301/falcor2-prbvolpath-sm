// SPDX-License-Identifier: Apache-2.0
// Segment record written by the path replay kernel and consumed by the
// deferred sample-matching probe kernel.

module segment_record;

/// One completed volumetric path segment stored in global memory between
/// Kernel 1 (path replay) and Kernel 2 (deferred sample-matching probes).
///
/// Mirrors `_SegmentRecord` from Mitsuba 3's `prbvolpath_sm.py`.
/// Explicitly 16-byte aligned (112 bytes total = 7 x float4).
public struct SegmentRecord
{
    /// World-space segment start position.
    public float3 origin;
    /// Length of the segment [0, interval] before real scatter or escape.
    public float interval;

    /// Normalized world-space ray direction along the segment.
    public float3 direction;
    /// Mean segment throughput weight (used for reservoir sampling & validity check > 0).
    public float segment_weight;

    /// Adjoint weight for the transmittance term (-sigma_t * adj_trans).
    public float3 adj_trans;
    /// Shared NEE emitter-selection uniform sample.
    public float nee_u_select;

    /// Adjoint weight for the in-scattering term (+sigma_s * adj_scatt * Li).
    public float3 adj_scatt;
    /// Depth at which a suffix path spawned from this segment starts.
    public uint suffix_depth;

    /// Shared NEE emitter-direction uniform sample.
    public float2 nee_u_light;
    /// Active color channel (0, 1, or 2) sampled for free-flight tracking.
    public uint channel;
    /// Index into `g_volumes` buffer for this segment's medium.
    public uint medium_idx;
};
