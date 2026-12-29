// SPDX-License-Identifier: Apache-2.0
// Sample Matching Path Replay Backpropagation Volumetric Integrator (prbvolpath_sm)
// ported from Mitsuba 3 PR #1939 to NVIDIA Falcor2 / SlangPy.
//
// Reference:
//   Ruihan Yu, Yu-Chen Wang, Jingwang Ling, Feng Xu, Shuang Zhao.
//   "Sample Matching for Joint Extinction Gradient Estimation in Differentiable
//    Volume Rendering." ACM Transactions on Graphics 45(4), SIGGRAPH 2026.

module prbvolpath_sm;

import slangpy;
__exported import falcor2.render;
import falcor2.utils;
import volpath_sm.volume;
import volpath_sm.segment_record;

// Scene light sampler specialized via prelude from Falcor2's PowerLightSampler.
public extern struct LightSampler : ILightSampler = PowerLightSampler;
public ParameterBlock<LightSampler> light_sampler;

/// Compile-time specialization: set to false when the Falcor2 scene contains no meshes/area lights
/// so material and RayQuery code is cleanly dead-code eliminated.
public extern static const bool HAS_SCENE_GEOMETRY = true;

/// Runtime integrator settings passed from Python.
public struct IntegratorSettings
{
    public uint width;
    public uint height;
    public uint spp_batch;
    public uint sample_offset;

    public uint seed;
    public uint alt_seed;
    public uint max_depth;
    public uint rr_depth;

    public uint gradient_samples_per_segment;
    public uint segment_slots;
    public uint volume_count;
    public uint has_scene_geometry;

    public uint is_orthographic;
    public uint use_nee;
    public uint total_spp;
    public float rr_max_survival;

    public uint num_lanes;
    public uint _pad0;
    public uint _pad1;
    public uint _pad2;
};

public static const float MED_BOUNDARY_EPS = 1e-5;
public static const float SHADOW_END_EPS = 1e-4;

/// State used when re-entering primal path tracing as a suffix path
/// spawned from a sample-matching gradient probe.
public struct SuffixInit
{
    public bool is_suffix;
    public uint depth;
    public int medium_idx;
    public float3 last_scatter_pos;
    public float3 last_scatter_normal;
    public float last_scatter_pdf;
    public uint channel;
    public bool specular_chain;
};

/// Result of querying Falcor2's hardware TLAS (`g_scene.tlas`).
public struct SceneHit
{
    public bool valid;
    public bool is_area_light;
    public float t;
    public uint geom_id;
    public uint prim_idx;
    public float2 bary;
};

/// Hardware inline RayQuery against Falcor2's `g_scene.tlas`.
public SceneHit trace_scene_ray(const Ray ray, const uint has_scene_geometry)
{
    SceneHit res;
    res.valid = false;
    res.is_area_light = false;
    res.t = float.MAX;
    res.geom_id = 0u;
    res.prim_idx = 0u;
    res.bary = float2(0.0);

    if (!HAS_SCENE_GEOMETRY || has_scene_geometry == 0u)
        return res;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_scene.tlas, 0u, INSTANCE_INCLUSION_MASK_REGULAR_GEOMETRY, ray.to_ray_desc());
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            q.CommitNonOpaqueTriangleHit();
        } else if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
            GeometryInstanceID geom_id = GeometryInstanceID(q.CandidateInstanceID() + q.CandidateGeometryIndex());
            if (g_scene.get_geometry_instance_type(geom_id) == GeometryType::area_light) {
                float t_al = 0.0;
                if (intersect_area_light(
                        geom_id,
                        ray.origin,
                        ray.dir,
                        q.RayTMin(),
                        q.CommittedRayT(),
                        t_al
                    )) {
                    q.CommitProceduralPrimitiveHit(t_al);
                }
            }
        }
    }

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        res.valid = true;
        res.is_area_light = false;
        res.t = q.CommittedRayT();
        res.geom_id = q.CommittedInstanceID() + q.CommittedGeometryIndex();
        res.prim_idx = q.CommittedPrimitiveIndex();
        res.bary = q.CommittedTriangleBarycentrics();
    } else if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) {
        GeometryInstanceID geom_id = GeometryInstanceID(q.CommittedInstanceID() + q.CommittedGeometryIndex());
        if (g_scene.get_geometry_instance_type(geom_id) == GeometryType::area_light) {
            res.valid = true;
            res.is_area_light = true;
            res.t = q.CommittedRayT();
            res.geom_id = uint(geom_id);
        }
    }
    return res;
}

/// Hardware inline shadow ray occlusion check against opaque geometry in `g_scene.tlas`.
public bool is_scene_occluded(const Ray ray, const uint has_scene_geometry)
{
    if (!HAS_SCENE_GEOMETRY || has_scene_geometry == 0u)
        return false;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(g_scene.tlas, 0u, INSTANCE_INCLUSION_MASK_REGULAR_GEOMETRY, ray.to_ray_desc());
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    return q.CommittedStatus() != COMMITTED_NOTHING;
}

/// Find the volume index containing world point `p`, or -1 if in vacuum.
public int find_containing_volume(const float3 p, MediaData media, const uint volume_count)
{
    for (uint i = 0u; i < volume_count; ++i) {
        if (point_in_aabb(p, media.volumes[i].aabb_min, media.volumes[i].aabb_max))
            return int(i);
    }
    return -1;
}

/// Find the nearest volume bounding box entry along `ray` strictly before `t_max`.
public int find_nearest_volume_entry(
    const Ray ray,
    const float t_max,
    MediaData media,
    const uint volume_count,
    out float out_t_enter,
    out float out_t_exit
)
{
    int best = -1;
    float best_t = t_max;
    float best_exit = 0.0;

    for (uint i = 0u; i < volume_count; ++i) {
        AABBHit bh = intersect_aabb(ray.origin, ray.dir, media.volumes[i].aabb_min, media.volumes[i].aabb_max);
        if (bh.hit && bh.t_enter > 0.0 && bh.t_enter < best_t && (bh.t_exit - bh.t_enter) > 2.0 * MED_BOUNDARY_EPS) {
            best = int(i);
            best_t = bh.t_enter;
            best_exit = bh.t_exit;
        }
    }
    out_t_enter = best_t;
    out_t_exit = best_exit;
    return best;
}

/// Construct a camera ray (perspective or orthographic) for pixel `(px, py)`.
Ray generate_camera_ray(
    const Camera camera,
    const IntegratorSettings settings,
    const uint px,
    const uint py,
    inout UniformSampleGenerator sg
)
{
    float2 jitter = next_float2(sg);
    float2 uv = (float2(px, py) + jitter) / float2(settings.width, settings.height);
    uv.y = 1.0 - uv.y;

    if (settings.is_orthographic != 0u) {
        float2 ndc = uv * 2.0 - float2(1.0);
        float3 origin = camera.position + ndc.x * camera.image_u + ndc.y * camera.image_v;
        float3 dir = normalize(camera.image_w);
        return Ray(origin, dir);
    }
    return camera.get_ray(uv);
}

/// Result of `sample_real_interaction` inner null-collision walk.
public struct WalkResult
{
    public bool scattered;
    public float t;
    public float3 p;
    public float3 sigma_t;
    public float3 sigma_s;
    public float3 weight;
    public float scatter_prob;
};

/// Walk along `ray` inside `vol` up to `max_t` until the next real scattering event or escape.
/// Mirrors `PRBVolpathSMIntegrator.sample_real_interaction` in Mitsuba 3 PR #1939.
/// For homogeneous media, performs analytic single-step exponential free-flight sampling.
public WalkResult sample_real_interaction(
    MediaData media,
    const VolumeDesc vol,
    const Ray ray,
    const float max_t,
    const uint channel,
    inout UniformSampleGenerator sg
)
{
    WalkResult res = {};
    res.scattered = false;
    res.t = max_t;
    res.p = ray.origin + max_t * ray.dir;
    res.weight = float3(1.0);
    res.scatter_prob = 1.0;

    if (vol.medium_type == MEDIUM_TYPE_HOMOGENEOUS) {
        float3 st = vol.const_sigma_t * vol.scale;
        float3 ss = vol.albedo * st;
        float st_c = st[channel];
        float u_dist = next_float(sg);
        float dt = (st_c > 0.0) ? (-log(max(1.0 - u_dist, 1e-30)) / st_c) : float.MAX;
        if (dt < max_t) {
            float3 tr = exp(-st * dt);
            float tr_pdf = st_c * tr[channel];
            res.scattered = true;
            res.t = dt;
            res.p = ray.origin + dt * ray.dir;
            res.sigma_t = st;
            res.sigma_s = ss;
            res.weight = (tr_pdf > 0.0) ? (tr / tr_pdf) : float3(0.0);
            res.scatter_prob = 1.0;
        } else {
            float3 tr = exp(-st * max_t);
            float tr_pdf = tr[channel];
            res.scattered = false;
            res.t = max_t;
            res.p = ray.origin + max_t * ray.dir;
            res.weight = (tr_pdf > 0.0) ? (tr / tr_pdf) : float3(0.0);
            res.scatter_prob = 1.0;
        }
        return res;
    }

    // Heterogeneous medium: null-collision walk over majorant segments, each with a
    // scalar majorant `kappa`. A scalar majorant guarantees exact unbiased tracking
    // across all RGB channels.
    float3 weight = float3(1.0);

    // Single flat loop over free-flight draws; crossing a segment end moves to the next
    // majorant segment in place. (A nested segment/collision loop measured ~5-15% slower.)
    // The safety cap counts free-flight draws across segments; it prevents infinite loops in
    // degenerate configs while staying unbiased for all practical optical depths.
    // The iterator is advanced at a single call site at the top of the loop (`need_segment`):
    // next() is inlined, and with adaptive media compiled in a second call site cost ~5% (PRB).
    // The random number sequence is the same as fetching the first segment before the loop.
    MajorantIterator maj_it = MajorantIterator(media, vol, ray.origin, ray.dir, 0.0, max_t);
    MajorantSegment seg;
    float kappa = 1.0;
    float t_acc = 0.0;
    float remaining = 0.0;
    bool need_segment = true;

    for (uint iter = 0u; iter < 4096u; ++iter) {
        if (need_segment) {
            // Escape after the last segment.
            if (!maj_it.next(seg))
                break;
            kappa = seg.kappa;
            t_acc = seg.t0;
            remaining = seg.t1 - seg.t0;
            need_segment = false;
        }
        float u_dist = next_float(sg);
        float dt = -log(max(1.0 - u_dist, 1e-30)) / kappa;

        if (dt >= remaining) {
            // Passed the segment end: tr / tr_pdf = exp(-kappa * remaining) / exp(-kappa * remaining) = 1.0.
            // Restart in the next segment (memoryless).
            need_segment = true;
            continue;
        }

        // Tentative collision at t_acc + dt: tr / tr_pdf = 1.0 / kappa
        weight *= (1.0 / kappa);

        float t_col = t_acc + dt;
        float3 p_col = ray.origin + t_col * ray.dir;
        // sigma_s = albedo(p) * sigma_t(p) at the same point (albedo grids share the lookup).
        float3 st;
        float3 albedo;
        medium_eval_sigma_t_albedo(media, vol, p_col, st, albedo);
        float3 ss = albedo * st;
        float3 sn = max(float3(kappa) - st, float3(0.0));

        float real_prob = clamp((st.x + st.y + st.z) / (3.0 * kappa), 0.0, 1.0);
        float u_real = next_float(sg);

        if (u_real < real_prob) {
            res.scattered = true;
            res.t = t_col;
            res.p = p_col;
            res.sigma_t = st;
            res.sigma_s = ss;
            res.weight = weight;
            res.scatter_prob = real_prob;
            return res;
        } else {
            // Null collision: accumulate null-scattering weight and continue
            float null_prob = 1.0 - real_prob;
            weight *= (null_prob > 0.0) ? (sn / null_prob) : float3(0.0);
            t_acc = t_col;
            remaining -= dt;
            if (!any(weight > float3(0.0))) {
                res.scattered = false;
                res.t = max_t;
                res.p = ray.origin + max_t * ray.dir;
                res.weight = float3(0.0);
                res.scatter_prob = 1.0;
                return res;
            }
        }
    }

    // Escaped past the last segment (or hit the collision cap).
    res.scattered = false;
    res.t = max_t;
    res.p = ray.origin + max_t * ray.dir;
    res.weight = weight;
    res.scatter_prob = 1.0;
    return res;
}

/// Evaluate transmittance along a shadow ray across all scene volumes using ratio tracking
/// (for heterogeneous media) and Beer-Lambert (for homogeneous media).
/// If `accumulate_grad` is true, accumulates the exact shadow-ray transmittance adjoint
/// `-adj_nee / sigma_n` into `media.grid_grad` at every ratio-tracking collision.
public float3 eval_shadow_transmittance(
    const Ray shadow_ray,
    const uint has_scene_geometry,
    MediaData media,
    const uint volume_count,
    const bool accumulate_grad,
    const float3 adj_nee,
    inout UniformSampleGenerator sg
)
{
    if (is_scene_occluded(shadow_ray, has_scene_geometry))
        return float3(0.0);

    float3 tr = float3(1.0);

    for (uint v = 0u; v < volume_count; ++v) {
        VolumeDesc vol = media.volumes[v];
        AABBHit bh = intersect_aabb(shadow_ray.origin, shadow_ray.dir, vol.aabb_min, vol.aabb_max);
        if (!bh.hit)
            continue;

        float t0 = clamp(bh.t_enter, 0.0, shadow_ray.t_max);
        float t1 = clamp(bh.t_exit, 0.0, shadow_ray.t_max);
        if (t1 <= t0)
            continue;

        if (vol.medium_type == MEDIUM_TYPE_HOMOGENEOUS) {
            float3 st = vol.const_sigma_t * vol.scale;
            tr *= exp(-st * (t1 - t0));
        } else {
            // Ratio tracking in one flat loop over majorant segments (see sample_real_interaction).
            // The safety cap counts free-flight draws across segments.
            // Single next() call site at the loop top, as in sample_real_interaction.
            MajorantIterator maj_it = MajorantIterator(media, vol, shadow_ray.origin, shadow_ray.dir, t0, t1);
            MajorantSegment seg;
            float kappa = 1.0;
            float t_cur = 0.0;
            float t_seg_end = 0.0;
            bool need_segment = true;

            for (uint iter = 0u; iter < 4096u; ++iter) {
                if (need_segment) {
                    // Leave this medium after the last segment.
                    if (!maj_it.next(seg))
                        break;
                    kappa = seg.kappa;
                    t_cur = seg.t0;
                    t_seg_end = seg.t1;
                    need_segment = false;
                }
                float u = next_float(sg);
                float dt = -log(max(1.0 - u, 1e-30)) / kappa;
                t_cur += dt;
                if (t_cur >= t_seg_end) {
                    // Restart in the next segment (memoryless).
                    need_segment = true;
                    continue;
                }


                float3 p_rt = shadow_ray.origin + t_cur * shadow_ray.dir;
                float3 st = medium_eval_sigma_t(media, vol, p_rt);
                float3 sn = max(float3(kappa) - st, float3(0.0));
                float3 mult = sn / kappa;

                if (accumulate_grad) {
                    float3 d_st = float3(
                        sn.x > 0.0 ? (-adj_nee.x / sn.x) : 0.0,
                        sn.y > 0.0 ? (-adj_nee.y / sn.y) : 0.0,
                        sn.z > 0.0 ? (-adj_nee.z / sn.z) : 0.0
                    );
                    medium_accumulate_grad(media, vol, p_rt, d_st, float3(0.0));
                }

                tr *= mult;
                if (!any(tr > float3(0.0)))
                    return float3(0.0);
            }
        }
    }

    return tr;
}

/// Build a shadow ray from a volume or surface vertex to a sampled `LightSample`.
public Ray make_shadow_ray(const float3 pos_ws, const float3 normal_ws, const bool is_surface, const LightSample ls)
{
    Ray sray;
    if (is_surface) {
        float3 offset_n = dot(ls.dir_ws, normal_ws) >= 0.0 ? normal_ws : -normal_ws;
        sray.origin = offset_surface_ray_origin(
            pos_ws,
            offset_n,
            Conditional<float, ENABLE_PRECISE_RAY_OFFSETS>(0.0)
        );
    } else {
        sray.origin = pos_ws;
    }
    sray.dir = ls.dir_ws;
    sray.t_min = 0.0;
    sray.t_max = ls.distance;
    if (ls.has_flag(LightSampleFlags::has_surface_point)) {
        float3 target = ls.pos_ws;
        float3 to_light = target - sray.origin;
        float dist = length(to_light);
        sray.t_max = max(dist - SHADOW_END_EPS, 0.0);
        sray.dir = dist > 0.0 ? (to_light / dist) : ls.dir_ws;
    }
    return sray;
}

/// Sample emitter and evaluate transmitted radiance (primal or adjoint transmittance).
public float3 sample_emitter_transmitted(
    const float3 pos_ws,
    const float3 normal_ws,
    const bool is_surface,
    const LightSampleInput light_input,
    const uint has_scene_geometry,
    MediaData media,
    const uint volume_count,
    const bool accumulate_grad,
    const float3 adj_nee,
    inout UniformSampleGenerator sg,
    out LightSample out_ls,
    out bool out_valid
)
{
    out_ls = {};
    out_valid = false;

    LightSampleContext lctx = {};
    lctx.pos_ws = pos_ws;
    lctx.normal_ws = is_surface ? normal_ws : float3(0.0);

    if (!light_sampler.sample(lctx, light_input, out_ls))
        return float3(0.0);
    if (!(out_ls.pdf > 0.0) || !any(out_ls.weight > float3(0.0)))
        return float3(0.0);

    out_valid = true;
    Ray sray = make_shadow_ray(pos_ws, normal_ws, is_surface, out_ls);
    float3 tr = eval_shadow_transmittance(
        sray,
        has_scene_geometry,
        media,
        volume_count,
        accumulate_grad,
        adj_nee,
        sg
    );
    return out_ls.weight * tr;
}

/// Evaluate direct illumination at a medium point `p_ws` using the segment's shared `light_input`.
public float3 probe_direct_medium(
    const VolumeDesc vol,
    const float3 p_ws,
    const float3 wi_ws,
    const LightSampleInput light_input,
    const IntegratorSettings settings,
    MediaData media,
    inout UniformSampleGenerator sg
)
{
    if (settings.use_nee == 0u || vol.use_nee == 0u)
        return float3(0.0);

    LightSample ls;
    bool valid_ls;
    float3 emitted = sample_emitter_transmitted(
        p_ws,
        float3(0.0),
        false,
        light_input,
        settings.has_scene_geometry,
        media,
        settings.volume_count,
        false,
        float3(0.0),
        sg,
        ls,
        valid_ls
    );
    if (!valid_ls || !any(emitted > float3(0.0)))
        return float3(0.0);

    HenyeyGreensteinPhaseFunction phase = HenyeyGreensteinPhaseFunction(clamp(vol.anisotropy, -0.999, 0.999));
    float3 phase_val = phase.eval(wi_ws, ls.dir_ws);
    float phase_pdf = phase.eval_pdf(wi_ws, ls.dir_ws);
    float mis = ls.has_flag(LightSampleFlags::nee_only) ? 1.0 : mis_heuristic(1.0, ls.pdf, 1.0, phase_pdf);
    return phase_val * mis * emitted;
}

/// Core primal volumetric path tracer.
/// Used both for primary camera paths (`primal_pass`) and for indirect suffix paths
/// spawned from sample-matching gradient probes (`adjoint_probes_sm`).
public float3 trace_primal_path(
    Ray ray,
    const IntegratorSettings settings,
    MediaData media,
    const SuffixInit suffix,
    inout UniformSampleGenerator sg
)
{
    float3 L = float3(0.0);
    float3 throughput = float3(1.0);

    uint depth = suffix.is_suffix ? suffix.depth : 0u;
    int medium_idx = suffix.is_suffix
        ? suffix.medium_idx
        : find_containing_volume(ray.origin, media, settings.volume_count);
    float3 last_scatter_pos = suffix.is_suffix ? suffix.last_scatter_pos : ray.origin;
    float3 last_scatter_normal = suffix.is_suffix ? suffix.last_scatter_normal : float3(0.0);
    float last_scatter_pdf = suffix.is_suffix ? suffix.last_scatter_pdf : 1.0;
    bool specular_chain = suffix.is_suffix ? suffix.specular_chain : true;

    uint channel;
    if (suffix.is_suffix) {
        channel = suffix.channel;
    } else {
        channel = min(uint(3.0 * next_float(sg)), 2u);
    }

    // Generous iteration limit to allow null boundary crossings without consuming depth
    for (uint step = 0u; step < 256u; ++step) {
        if (!any(throughput > float3(0.0)))
            break;

        // Russian roulette
        if (depth > settings.rr_depth) {
            float q = min(max(throughput.x, max(throughput.y, throughput.z)), settings.rr_max_survival);
            if (next_float(sg) >= q)
                break;
            throughput /= q;
        }

        // Case 1: Ray is in vacuum — check if it enters a medium before hitting a surface
        if (medium_idx < 0) {
            SceneHit sh = trace_scene_ray(ray, settings.has_scene_geometry);
            float t_enter, t_exit;
            int hit_med = find_nearest_volume_entry(ray, sh.t, media, settings.volume_count, t_enter, t_exit);
            if (hit_med >= 0) {
                // Cross null volume boundary without incrementing depth
                ray.origin = ray.origin + (t_enter + MED_BOUNDARY_EPS) * ray.dir;
                ray.t_min = 0.0;
                ray.t_max = float.MAX;
                medium_idx = hit_med;
                continue;
            }

            // No medium before surface hit / miss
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
                    L += throughput * mis * env_rad;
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
                    L += throughput * mis * emitted;
                }
                break;
            }

            // Triangle surface interaction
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
                L += throughput * mis * mi_inst.eval_emissive_radiance();
            }

            if (depth + 1u >= settings.max_depth)
                break;

            // Surface NEE
            LightSampleInput light_input = make_light_sample_input(sg);
            if (settings.use_nee != 0u) {
                LightSample ls;
                bool valid_ls;
                float3 emitted = sample_emitter_transmitted(
                    si.position_ws,
                    si.front_normal_ws(),
                    true,
                    light_input,
                    settings.has_scene_geometry,
                    media,
                    settings.volume_count,
                    false,
                    float3(0.0),
                    sg,
                    ls,
                    valid_ls
                );
                if (valid_ls && any(emitted > float3(0.0))) {
                    BSDFEval bsdf_res = mi_inst.eval_with_pdf(si, ls.dir_ws);
                    float mis = ls.has_flag(LightSampleFlags::nee_only)
                        ? 1.0
                        : mis_heuristic(1.0, ls.pdf, 1.0, bsdf_res.pdf);
                    L += throughput * bsdf_res.value * mis * emitted;
                }
            }

            // Surface BSDF sampling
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

        // Case 2: Ray is inside participating medium `medium_idx`
        VolumeDesc vol = media.volumes[uint(medium_idx)];
        AABBHit bh = intersect_aabb(ray.origin, ray.dir, vol.aabb_min, vol.aabb_max);
        if (!bh.hit || bh.t_exit <= 1e-6) {
            medium_idx = -1;
            continue;
        }

        float t_med_exit = bh.t_exit;
        Ray bounded_ray = Ray(ray.origin, ray.dir, 0.0, t_med_exit);
        SceneHit sh = trace_scene_ray(bounded_ray, settings.has_scene_geometry);
        bool hit_surface_inside = sh.valid && (sh.t <= t_med_exit);
        float t_bound = hit_surface_inside ? sh.t : t_med_exit;

        WalkResult walk = sample_real_interaction(media, vol, ray, t_bound, channel, sg);
        bool escaped_medium = !walk.scattered;
        bool act_medium_scatter = walk.scattered;

        // Shared emitter sample drawn identically in primal and replay passes
        LightSampleInput light_input = make_light_sample_input(sg);

        if (act_medium_scatter) {
            depth += 1u;
            last_scatter_pos = walk.p;
            last_scatter_normal = float3(0.0);
        }

        if (depth >= settings.max_depth)
            break;

        if (act_medium_scatter) {
            throughput *= walk.weight * (walk.sigma_s / walk.scatter_prob);

            // Medium NEE
            bool sample_emitters = (settings.use_nee != 0u) && (vol.use_nee != 0u);
            specular_chain = !sample_emitters;

            HenyeyGreensteinPhaseFunction phase = HenyeyGreensteinPhaseFunction(clamp(vol.anisotropy, -0.999, 0.999));

            if (sample_emitters) {
                LightSample ls;
                bool valid_ls;
                float3 emitted = sample_emitter_transmitted(
                    walk.p,
                    float3(0.0),
                    false,
                    light_input,
                    settings.has_scene_geometry,
                    media,
                    settings.volume_count,
                    false,
                    float3(0.0),
                    sg,
                    ls,
                    valid_ls
                );
                if (valid_ls && any(emitted > float3(0.0))) {
                    float3 phase_val = phase.eval(-ray.dir, ls.dir_ws);
                    float phase_pdf = phase.eval_pdf(-ray.dir, ls.dir_ws);
                    float mis = ls.has_flag(LightSampleFlags::nee_only)
                        ? 1.0
                        : mis_heuristic(1.0, ls.pdf, 1.0, phase_pdf);
                    L += throughput * phase_val * mis * emitted;
                }
            }

            // Phase function sampling
            PhaseFunctionSample ps = {};
            PhaseFunctionSampleInput p_in = make_phase_function_sample_input(sg);
            if (!phase.sample(-ray.dir, p_in, ps) || !(ps.pdf > 0.0))
                break;

            throughput *= ps.weight;
            ray = Ray(walk.p, ps.wo_ws);
            last_scatter_pdf = ps.pdf;
            continue;
        }

        // Escaped medium segment
        throughput *= walk.weight;

        if (!HAS_SCENE_GEOMETRY || !hit_surface_inside) {
            // Exited medium AABB into vacuum (null interface)
            ray.origin = ray.origin + (t_med_exit + MED_BOUNDARY_EPS) * ray.dir;
            ray.t_min = 0.0;
            ray.t_max = float.MAX;
            medium_idx = -1;
            continue;
        }

        // Hit an opaque surface INSIDE the medium (e.g. embedded sphere)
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
                L += throughput * mis * emitted;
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
            L += throughput * mis * mi_inst.eval_emissive_radiance();
        }

        if (depth + 1u >= settings.max_depth)
            break;

        if (settings.use_nee != 0u) {
            LightSample ls;
            bool valid_ls;
            float3 emitted = sample_emitter_transmitted(
                si.position_ws,
                si.front_normal_ws(),
                true,
                light_input,
                settings.has_scene_geometry,
                media,
                settings.volume_count,
                false,
                float3(0.0),
                sg,
                ls,
                valid_ls
            );
            if (valid_ls && any(emitted > float3(0.0))) {
                BSDFEval bsdf_res = mi_inst.eval_with_pdf(si, ls.dir_ws);
                float mis = ls.has_flag(LightSampleFlags::nee_only)
                    ? 1.0
                    : mis_heuristic(1.0, ls.pdf, 1.0, bsdf_res.pdf);
                L += throughput * bsdf_res.value * mis * emitted;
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
        // Ray bounced off a surface inside the medium, so medium_idx remains unchanged
    }

    return L;
}

// ============================================================================
// Entry point 1: Primal rendering pass (also records per-lane radiance L_state
// for exact path replay backpropagation when `write_lane_state != 0`).
// ============================================================================

[shader("compute")]
[numthreads(64, 1, 1)]
public void primal_pass(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform Camera camera,
    uniform IntegratorSettings settings,
    uniform MediaData media,
    RWStructuredBuffer<float4> lane_radiance,
    RWByteAddressBuffer image_accum,
    uniform uint write_lane_state
)
{
    uint lane_idx = dispatch_id.x;
    if (lane_idx >= settings.num_lanes)
        return;

    uint pixel_idx = lane_idx / settings.spp_batch;
    uint local_sample = lane_idx % settings.spp_batch;
    uint px = pixel_idx % settings.width;
    uint py = pixel_idx / settings.width;
    uint sample_idx = settings.sample_offset + local_sample;

    UniformSampleGenerator sg = UniformSampleGenerator(uint2(px, py), jenkins_hash(settings.seed) ^ sample_idx);
    Ray ray = generate_camera_ray(camera, settings, px, py, sg);

    SuffixInit no_suffix = {};
    no_suffix.is_suffix = false;

    float3 L = trace_primal_path(ray, settings, media, no_suffix, sg);

    if (write_lane_state != 0u) {
        lane_radiance[lane_idx] = float4(L, 0.0);
    }

    float inv_spp = 1.0 / float(settings.total_spp);
    uint base = pixel_idx * 4u;
    atomic_add_float(image_accum, base + 0u, L.x * inv_spp);
    atomic_add_float(image_accum, base + 1u, L.y * inv_spp);
    atomic_add_float(image_accum, base + 2u, L.z * inv_spp);
}

// ============================================================================
// Entry point 2: Kernel 1 of Sample Matching Adjoint Pass (Path Replay +
// Weighted Reservoir Segment Recording + Shadow-Ray Transmittance Adjoint).
// ============================================================================

[shader("compute")]
[numthreads(64, 1, 1)]
public void adjoint_replay_sm(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform Camera camera,
    uniform IntegratorSettings settings,
    uniform MediaData media,
    StructuredBuffer<float4> lane_radiance,
    StructuredBuffer<float4> image_grad,
    RWStructuredBuffer<SegmentRecord> records,
    RWStructuredBuffer<float> lane_reservoir_weight_sum
)
{
    uint lane_idx = dispatch_id.x;
    if (lane_idx >= settings.num_lanes)
        return;

    uint pixel_idx = lane_idx / settings.spp_batch;
    uint local_sample = lane_idx % settings.spp_batch;
    uint px = pixel_idx % settings.width;
    uint py = pixel_idx / settings.width;
    uint sample_idx = settings.sample_offset + local_sample;

    // Clear all segment slots owned by this lane
    uint n_slots = settings.segment_slots;
    for (uint s = 0u; s < n_slots; ++s) {
        SegmentRecord empty_rec = {};
        records[s * settings.num_lanes + lane_idx] = empty_rec;
    }
    lane_reservoir_weight_sum[lane_idx] = 0.0;

    float3 dL = image_grad[pixel_idx].xyz / float(settings.total_spp);
    if (!any(dL != float3(0.0)))
        return;

    // Exact replay RNG (identical seed to primal_pass!)
    UniformSampleGenerator sg = UniformSampleGenerator(uint2(px, py), jenkins_hash(settings.seed) ^ sample_idx);
    // Independent RNG for reservoir selection
    UniformSampleGenerator alt_sg = UniformSampleGenerator(uint2(px, py), jenkins_hash(settings.alt_seed ^ 0x9e3779b9u) ^ sample_idx);

    Ray ray = generate_camera_ray(camera, settings, px, py, sg);

    float3 L = lane_radiance[lane_idx].xyz;
    float3 throughput = float3(1.0);

    uint depth = 0u;
    int medium_idx = find_containing_volume(ray.origin, media, settings.volume_count);
    float3 last_scatter_pos = ray.origin;
    float3 last_scatter_normal = float3(0.0);
    float last_scatter_pdf = 1.0;
    bool specular_chain = true;
    uint channel = min(uint(3.0 * next_float(sg)), 2u);

    float reservoir_weight_sum = 0.0;
    uint seg_ord = 0u;

    for (uint step = 0u; step < 256u; ++step) {
        if (!any(throughput > float3(0.0)))
            break;

        // Russian roulette (exact replay)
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
                    si.position_ws,
                    si.front_normal_ws(),
                    true,
                    light_input,
                    settings.has_scene_geometry,
                    media,
                    settings.volume_count,
                    false,
                    float3(0.0),
                    sg,
                    ls,
                    valid_ls
                );
                if (valid_ls && any(emitted > float3(0.0))) {
                    BSDFEval bsdf_res = mi_inst.eval_with_pdf(si, ls.dir_ws);
                    float mis = ls.has_flag(LightSampleFlags::nee_only)
                        ? 1.0
                        : mis_heuristic(1.0, ls.pdf, 1.0, bsdf_res.pdf);
                    float3 contrib = throughput * bsdf_res.value * mis * emitted;
                    L -= contrib;

                    // Differentiate NEE shadow-ray transmittance
                    LightSample ls_bwd;
                    bool valid_bwd;
                    sample_emitter_transmitted(
                        si.position_ws,
                        si.front_normal_ws(),
                        true,
                        light_input,
                        settings.has_scene_geometry,
                        media,
                        settings.volume_count,
                        true,
                        dL * contrib,
                        nee_sg,
                        ls_bwd,
                        valid_bwd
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

        // Case 2: Inside participating medium `medium_idx`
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

        // Per-channel segment weight (matches prbvolpath_sm.py lines 300-304)
        float3 seg_chan_weight = seg_end_scatter
            ? (walk.weight * (walk.sigma_t / walk.scatter_prob))
            : walk.weight;
        float3 throughput_seg = throughput * seg_chan_weight;

        // Record the completed segment for Kernel 2 (even if depth limit ends the path here)
        float interval = escaped_medium ? t_bound : walk.t;
        if (isfinite(interval) && interval > 0.0 && is_heterogeneous_medium(vol)) {
            uint suffix_depth = escaped_medium ? (depth + 1u) : depth;
            bool is_tail = (seg_ord >= (n_slots - 1u));
            float seg_w = (throughput_seg.x + throughput_seg.y + throughput_seg.z) * (1.0 / 3.0);

            if (is_tail) {
                reservoir_weight_sum += seg_w;
                lane_reservoir_weight_sum[lane_idx] = reservoir_weight_sum;
            }
            float sel_prob = is_tail
                ? (reservoir_weight_sum > 0.0 ? (seg_w / reservoir_weight_sum) : 0.0)
                : 1.0;

            bool select_seg = (next_float(alt_sg) <= sel_prob);
            if (select_seg && seg_w > 0.0) {
                uint slot = (is_tail ? (n_slots - 1u) : seg_ord) * settings.num_lanes + lane_idx;
                SegmentRecord rec;
                rec.origin = seg_origin;
                rec.interval = interval;
                rec.direction = ray.dir;
                rec.segment_weight = seg_w;
                rec.adj_trans = dL * L;
                rec.nee_u_select = light_input.u_select;
                rec.adj_scatt = dL * throughput_seg;
                rec.suffix_depth = suffix_depth;
                rec.nee_u_light = light_input.u_light;
                rec.channel = channel;
                rec.medium_idx = uint(medium_idx);
                records[slot] = rec;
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
                    walk.p,
                    float3(0.0),
                    false,
                    light_input,
                    settings.has_scene_geometry,
                    media,
                    settings.volume_count,
                    false,
                    float3(0.0),
                    sg,
                    ls,
                    valid_ls
                );
                if (valid_ls && any(emitted > float3(0.0))) {
                    float3 phase_val = phase.eval(-ray.dir, ls.dir_ws);
                    float phase_pdf = phase.eval_pdf(-ray.dir, ls.dir_ws);
                    float mis = ls.has_flag(LightSampleFlags::nee_only)
                        ? 1.0
                        : mis_heuristic(1.0, ls.pdf, 1.0, phase_pdf);
                    float3 contrib = throughput * phase_val * mis * emitted;
                    L -= contrib;

                    // Differentiate NEE shadow-ray transmittance
                    LightSample ls_bwd;
                    bool valid_bwd;
                    sample_emitter_transmitted(
                        walk.p,
                        float3(0.0),
                        false,
                        light_input,
                        settings.has_scene_geometry,
                        media,
                        settings.volume_count,
                        true,
                        dL * contrib,
                        nee_sg,
                        ls_bwd,
                        valid_bwd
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

        // Escaped medium segment
        throughput *= walk.weight;

        if (!HAS_SCENE_GEOMETRY || !hit_surface_inside) {
            ray.origin = ray.origin + (t_med_exit + MED_BOUNDARY_EPS) * ray.dir;
            ray.t_min = 0.0;
            ray.t_max = float.MAX;
            medium_idx = -1;
            continue;
        }

        // Hit an opaque surface INSIDE the medium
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
                si.position_ws,
                si.front_normal_ws(),
                true,
                light_input,
                settings.has_scene_geometry,
                media,
                settings.volume_count,
                false,
                float3(0.0),
                sg,
                ls,
                valid_ls
            );
            if (valid_ls && any(emitted > float3(0.0))) {
                BSDFEval bsdf_res = mi_inst.eval_with_pdf(si, ls.dir_ws);
                float mis = ls.has_flag(LightSampleFlags::nee_only)
                    ? 1.0
                    : mis_heuristic(1.0, ls.pdf, 1.0, bsdf_res.pdf);
                float3 contrib = throughput * bsdf_res.value * mis * emitted;
                L -= contrib;

                LightSample ls_bwd;
                bool valid_bwd;
                sample_emitter_transmitted(
                    si.position_ws,
                    si.front_normal_ws(),
                    true,
                    light_input,
                    settings.has_scene_geometry,
                    media,
                    settings.volume_count,
                    true,
                    dL * contrib,
                    nee_sg,
                    ls_bwd,
                    valid_bwd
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
}

// ============================================================================
// Entry point 3: Kernel 2 of Sample Matching Adjoint Pass (Deferred Probes).
// Reads segment records written by Kernel 1, places `gradient_samples_per_segment`
// matched samples on each segment, and splats joint transmittance + in-scattering
// extinction gradients at the exact same points.
// ============================================================================

[shader("compute")]
[numthreads(64, 1, 1)]
public void adjoint_probes_sm(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform IntegratorSettings settings,
    uniform MediaData media,
    StructuredBuffer<SegmentRecord> records,
    StructuredBuffer<float> lane_reservoir_weight_sum,
    uniform uint total_records
)
{
    uint rec_idx = dispatch_id.x;
    if (rec_idx >= total_records)
        return;

    SegmentRecord rec = records[rec_idx];
    if (!(rec.segment_weight > 0.0) || !(rec.interval > 0.0))
        return;

    // Apply inverse reservoir selection weight if this record lives in the tail slot
    uint n_append = (settings.segment_slots - 1u) * settings.num_lanes;
    float inv_sel_w = 1.0;
    if (rec_idx >= n_append) {
        uint lane = rec_idx - n_append;
        inv_sel_w = lane_reservoir_weight_sum[lane] / rec.segment_weight;
    }

    float3 adj_trans = rec.adj_trans * inv_sel_w;
    float3 adj_scatt = rec.adj_scatt * inv_sel_w;

    VolumeDesc vol = media.volumes[rec.medium_idx];
    if (!is_heterogeneous_medium(vol))
        return;

    // Restrict probe samples strictly to the medium AABB
    AABBHit bh = intersect_aabb(rec.origin, rec.direction, vol.aabb_min, vol.aabb_max);
    if (!bh.hit)
        return;

    float t_start = clamp(bh.t_enter, 0.0, rec.interval);
    float t_end = clamp(bh.t_exit, 0.0, rec.interval);
    float sub_len = t_end - t_start;
    if (!(sub_len > 0.0))
        return;

    uint n_probes = settings.gradient_samples_per_segment;
    float inv_pdf = sub_len / float(n_probes);
    bool within = (rec.suffix_depth < settings.max_depth);

    LightSampleInput nee_input;
    nee_input.u_select = rec.nee_u_select;
    nee_input.u_light = rec.nee_u_light;

    UniformSampleGenerator probe_sg = UniformSampleGenerator(rec_idx, jenkins_hash(settings.alt_seed ^ 0x517cc1b7u));
    HenyeyGreensteinPhaseFunction phase = HenyeyGreensteinPhaseFunction(clamp(vol.anisotropy, -0.999, 0.999));

    for (uint i = 0u; i < n_probes; ++i) {
        float u_pos = next_float(probe_sg);
        float t_sub = fma(u_pos, sub_len, t_start);
        float3 p_sub = fma(rec.direction, t_sub, rec.origin);

        float3 Li = float3(0.0);
        if (within) {
            float3 nee_Li = probe_direct_medium(
                vol,
                p_sub,
                -rec.direction,
                nee_input,
                settings,
                media,
                probe_sg
            );

            if (i == 0u) {
                // First probe also traces one suffix path for indirect illumination
                float3 ind_Li = float3(0.0);
                PhaseFunctionSample ps = {};
                PhaseFunctionSampleInput p_in = make_phase_function_sample_input(probe_sg);
                if (phase.sample(-rec.direction, p_in, ps) && ps.pdf > 0.0) {
                    SuffixInit suffix;
                    suffix.is_suffix = true;
                    suffix.depth = rec.suffix_depth;
                    suffix.medium_idx = int(rec.medium_idx);
                    suffix.last_scatter_pos = p_sub;
                    suffix.last_scatter_normal = float3(0.0);
                    suffix.last_scatter_pdf = ps.pdf;
                    suffix.channel = rec.channel;
                    suffix.specular_chain = false;

                    Ray suffix_ray = Ray(p_sub, ps.wo_ws);
                    float3 L_suffix = trace_primal_path(
                        suffix_ray,
                        settings,
                        media,
                        suffix,
                        probe_sg
                    );
                    ind_Li = ps.weight * L_suffix;
                }
                Li = nee_Li + float(n_probes) * ind_Li;
            } else {
                Li = nee_Li;
            }
        }

        // Joint matched sample evaluation of transmittance (-) and in-scattering (+)
        float3 d_sigma_t = -adj_trans * inv_pdf;
        float3 d_sigma_s = (adj_scatt * Li) * inv_pdf;
        medium_accumulate_grad(media, vol, p_sub, d_sigma_t, d_sigma_s);
    }
}

// ============================================================================
// Entry point 4: Standard PRB Volumetric Adjoint Baseline (`prbvolpath`).
// Uses standard differential delta tracking (Vicini et al. 2021 /
// Nimier-David et al. 2022) without sample matching, for direct unbiasedness
// and variance-reduction comparisons against `prbvolpath_sm`.
// ============================================================================

[shader("compute")]
[numthreads(64, 1, 1)]
public void adjoint_replay_prb(
    uint3 dispatch_id : SV_DispatchThreadID,
    uniform Camera camera,
    uniform IntegratorSettings settings,
    uniform MediaData media,
    StructuredBuffer<float4> lane_radiance,
    StructuredBuffer<float4> image_grad
)
{
    uint lane_idx = dispatch_id.x;
    if (lane_idx >= settings.num_lanes)
        return;

    uint pixel_idx = lane_idx / settings.spp_batch;
    uint local_sample = lane_idx % settings.spp_batch;
    uint px = pixel_idx % settings.width;
    uint py = pixel_idx / settings.width;
    uint sample_idx = settings.sample_offset + local_sample;

    float3 dL = image_grad[pixel_idx].xyz / float(settings.total_spp);
    if (!any(dL != float3(0.0)))
        return;

    UniformSampleGenerator sg = UniformSampleGenerator(uint2(px, py), jenkins_hash(settings.seed) ^ sample_idx);
    Ray ray = generate_camera_ray(camera, settings, px, py, sg);

    float3 L = lane_radiance[lane_idx].xyz;
    float3 throughput = float3(1.0);

    uint depth = 0u;
    int medium_idx = find_containing_volume(ray.origin, media, settings.volume_count);
    float3 last_scatter_pos = ray.origin;
    float3 last_scatter_normal = float3(0.0);
    float last_scatter_pdf = 1.0;
    bool specular_chain = true;
    uint channel = min(uint(3.0 * next_float(sg)), 2u);

    for (uint step = 0u; step < 256u; ++step) {
        if (!any(throughput > float3(0.0)))
            break;

        if (depth > settings.rr_depth) {
            float q = min(max(throughput.x, max(throughput.y, throughput.z)), settings.rr_max_survival);
            if (next_float(sg) >= q)
                break;
            throughput /= q;
        }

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
                    si.position_ws,
                    si.front_normal_ws(),
                    true,
                    light_input,
                    settings.has_scene_geometry,
                    media,
                    settings.volume_count,
                    false,
                    float3(0.0),
                    sg,
                    ls,
                    valid_ls
                );
                if (valid_ls && any(emitted > float3(0.0))) {
                    BSDFEval bsdf_res = mi_inst.eval_with_pdf(si, ls.dir_ws);
                    float mis = ls.has_flag(LightSampleFlags::nee_only)
                        ? 1.0
                        : mis_heuristic(1.0, ls.pdf, 1.0, bsdf_res.pdf);
                    float3 contrib = throughput * bsdf_res.value * mis * emitted;
                    L -= contrib;

                    LightSample ls_bwd;
                    bool valid_bwd;
                    sample_emitter_transmitted(
                        si.position_ws,
                        si.front_normal_ws(),
                        true,
                        light_input,
                        settings.has_scene_geometry,
                        media,
                        settings.volume_count,
                        true,
                        dL * contrib,
                        nee_sg,
                        ls_bwd,
                        valid_bwd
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

        // Inside medium: replay exact walk while differentiating null & real collisions directly
        VolumeDesc vol = media.volumes[uint(medium_idx)];
        AABBHit bh = intersect_aabb(ray.origin, ray.dir, vol.aabb_min, vol.aabb_max);
        if (!bh.hit || bh.t_exit <= 1e-6) {
            medium_idx = -1;
            continue;
        }

        float t_med_exit = bh.t_exit;
        Ray bounded_ray = Ray(ray.origin, ray.dir, 0.0, t_med_exit);
        SceneHit sh = trace_scene_ray(bounded_ray, settings.has_scene_geometry);
        bool hit_surface_inside = sh.valid && (sh.t <= t_med_exit);
        float t_bound = hit_surface_inside ? sh.t : t_med_exit;

        // Replicate sample_real_interaction step-by-step to differentiate each collision
        WalkResult walk = {};
        walk.scattered = false;
        walk.t = t_bound;
        walk.p = ray.origin + t_bound * ray.dir;
        walk.weight = float3(1.0);
        walk.scatter_prob = 1.0;

        if (vol.medium_type == MEDIUM_TYPE_HOMOGENEOUS) {
            walk = sample_real_interaction(media, vol, ray, t_bound, channel, sg);
        } else {
            // Null-collision walk in one flat loop over majorant segments (see sample_real_interaction).
            // The safety cap counts free-flight draws across segments; on hitting it, `walk` keeps its
            // initial escaped state with unit weight.
            // Single next() call site at the loop top, as in sample_real_interaction.
            MajorantIterator maj_it = MajorantIterator(media, vol, ray.origin, ray.dir, 0.0, t_bound);
            MajorantSegment seg;
            {
                float kappa = 1.0;
                float t_acc = 0.0;
                float remaining = 0.0;
                float3 weight = float3(1.0);
                bool need_segment = true;

                for (uint iter = 0u; iter < 4096u; ++iter) {
                    if (need_segment) {
                        if (!maj_it.next(seg)) {
                            // Escape after the last segment.
                            walk.scattered = false;
                            walk.t = t_bound;
                            walk.p = ray.origin + t_bound * ray.dir;
                            walk.weight = weight;
                            walk.scatter_prob = 1.0;
                            break;
                        }
                        kappa = seg.kappa;
                        t_acc = seg.t0;
                        remaining = seg.t1 - seg.t0;
                        need_segment = false;
                    }
                    float u_dist = next_float(sg);
                    float dt = -log(max(1.0 - u_dist, 1e-30)) / kappa;

                    if (dt >= remaining) {
                        // Restart in the next segment (memoryless).
                        need_segment = true;
                        continue;
                    }


                    weight *= (1.0 / kappa);
                    float t_col = t_acc + dt;
                    float3 p_col = ray.origin + t_col * ray.dir;
                    float3 st;
                    float3 albedo;
                    medium_eval_sigma_t_albedo(media, vol, p_col, st, albedo);
                    float3 ss = albedo * st;
                    float3 sn = max(float3(kappa) - st, float3(0.0));

                    float real_prob = clamp((st.x + st.y + st.z) / (3.0 * kappa), 0.0, 1.0);
                    float u_real = next_float(sg);

                    if (u_real < real_prob) {
                        // Real scatter: differential delta tracking contributes +(dL * L) / sigma_s to sigma_s
                        float3 d_ss = float3(
                            ss.x > 0.0 ? (dL.x * L.x / ss.x) : 0.0,
                            ss.y > 0.0 ? (dL.y * L.y / ss.y) : 0.0,
                            ss.z > 0.0 ? (dL.z * L.z / ss.z) : 0.0
                        );
                        medium_accumulate_grad(media, vol, p_col, float3(0.0), d_ss);

                        walk.scattered = true;
                        walk.t = t_col;
                        walk.p = p_col;
                        walk.sigma_t = st;
                        walk.sigma_s = ss;
                        walk.weight = weight;
                        walk.scatter_prob = real_prob;
                        break;
                    } else {
                        // Null collision: differential delta tracking contributes -(dL * L) / sigma_n to sigma_t
                        float3 d_st = float3(
                            sn.x > 0.0 ? (-dL.x * L.x / sn.x) : 0.0,
                            sn.y > 0.0 ? (-dL.y * L.y / sn.y) : 0.0,
                            sn.z > 0.0 ? (-dL.z * L.z / sn.z) : 0.0
                        );
                        medium_accumulate_grad(media, vol, p_col, d_st, float3(0.0));

                        float null_prob = 1.0 - real_prob;
                        weight *= (null_prob > 0.0) ? (sn / null_prob) : float3(0.0);
                        t_acc = t_col;
                        remaining -= dt;
                        if (!any(weight > float3(0.0))) {
                            walk.scattered = false;
                            walk.t = t_bound;
                            walk.p = ray.origin + t_bound * ray.dir;
                            walk.weight = float3(0.0);
                            walk.scatter_prob = 1.0;
                            break;
                        }
                    }
                }
            }
        }

        LightSampleInput light_input = make_light_sample_input(sg);

        if (walk.scattered) {
            depth += 1u;
            last_scatter_pos = walk.p;
            last_scatter_normal = float3(0.0);
        }

        if (depth >= settings.max_depth)
            break;

        if (walk.scattered) {
            throughput *= walk.weight * (walk.sigma_s / walk.scatter_prob);

            bool sample_emitters = (settings.use_nee != 0u) && (vol.use_nee != 0u);
            specular_chain = !sample_emitters;
            HenyeyGreensteinPhaseFunction phase = HenyeyGreensteinPhaseFunction(clamp(vol.anisotropy, -0.999, 0.999));

            if (sample_emitters) {
                UniformSampleGenerator nee_sg = sg;
                LightSample ls;
                bool valid_ls;
                float3 emitted = sample_emitter_transmitted(
                    walk.p,
                    float3(0.0),
                    false,
                    light_input,
                    settings.has_scene_geometry,
                    media,
                    settings.volume_count,
                    false,
                    float3(0.0),
                    sg,
                    ls,
                    valid_ls
                );
                if (valid_ls && any(emitted > float3(0.0))) {
                    float3 phase_val = phase.eval(-ray.dir, ls.dir_ws);
                    float phase_pdf = phase.eval_pdf(-ray.dir, ls.dir_ws);
                    float mis = ls.has_flag(LightSampleFlags::nee_only)
                        ? 1.0
                        : mis_heuristic(1.0, ls.pdf, 1.0, phase_pdf);
                    float3 contrib = throughput * phase_val * mis * emitted;
                    L -= contrib;

                    LightSample ls_bwd;
                    bool valid_bwd;
                    sample_emitter_transmitted(
                        walk.p,
                        float3(0.0),
                        false,
                        light_input,
                        settings.has_scene_geometry,
                        media,
                        settings.volume_count,
                        true,
                        dL * contrib,
                        nee_sg,
                        ls_bwd,
                        valid_bwd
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
                si.position_ws,
                si.front_normal_ws(),
                true,
                light_input,
                settings.has_scene_geometry,
                media,
                settings.volume_count,
                false,
                float3(0.0),
                sg,
                ls,
                valid_ls
            );
            if (valid_ls && any(emitted > float3(0.0))) {
                BSDFEval bsdf_res = mi_inst.eval_with_pdf(si, ls.dir_ws);
                float mis = ls.has_flag(LightSampleFlags::nee_only)
                    ? 1.0
                    : mis_heuristic(1.0, ls.pdf, 1.0, bsdf_res.pdf);
                float3 contrib = throughput * bsdf_res.value * mis * emitted;
                L -= contrib;

                LightSample ls_bwd;
                bool valid_bwd;
                sample_emitter_transmitted(
                    si.position_ws,
                    si.front_normal_ws(),
                    true,
                    light_input,
                    settings.has_scene_geometry,
                    media,
                    settings.volume_count,
                    true,
                    dL * contrib,
                    nee_sg,
                    ls_bwd,
                    valid_bwd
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
}
