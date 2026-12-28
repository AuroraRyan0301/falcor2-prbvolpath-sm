# SPDX-License-Identifier: Apache-2.0
"""Sample Matching PRB volumetric integrator and Falcor2 RenderNode integration."""

from __future__ import annotations

from typing import Any, Literal, Optional

import falcor2 as f2
import numpy as np
import slangpy as spy
from falcor2.editor.scene_shader import SceneShaderHelper
from falcor2.reflection import reflected, reflected_property
from falcor2.rendergraph import Container, ContainerSpec, RenderNode

from .volume import VolumeBundle

# Exact byte size of `SegmentRecord` in `volpath_sm/segment_record.slang` (5 x 16 bytes).
_SEGMENT_RECORD_BYTES = 80
# Default maximum concurrent path lanes per GPU launch to bound segment buffer VRAM.
_DEFAULT_MAX_LANES_PER_BATCH = 131_072


class PRBVolpathSMIntegrator:
    """Sample Matching Path Replay Backpropagation volumetric integrator for Falcor2.

    Direct port of Mitsuba 3 PR #1939 (`prbvolpath_sm`, `prbvolpath_sm_linear`,
    `prbvolpath_sm_quad`) onto Falcor2's scene, lighting, and SlangPy GPU backend.

    Parameters
    ----------
    device:
        Falcor2 / SlangPy device created via :func:`falcor2_volpath_sm.create_device`.
    max_depth:
        Maximum path depth (default: 6).
    rr_depth:
        Depth at which Russian roulette begins (default: 5).
    gradient_samples_per_segment:
        Number of matched gradient probe samples placed per segment (default: 4).
        The first sample estimates both direct and indirect illumination; remaining
        samples estimate direct illumination only.
    segment_slots:
        Maximum number of segment records kept per path. Defaults to `max_depth + 1`
        (`prbvolpath_sm_quad`). Setting `segment_slots=1` activates weighted reservoir
        sampling across all segments (`prbvolpath_sm_linear`).
    mode:
        `"sample_matching"` (default) uses two-kernel sample matching; `"prb"` uses
        standard differential delta tracking PRB (for baseline comparisons).
    use_nee:
        Enable next-event estimation with MIS (default: True).
    rr_max_survival:
        Upper clamp on Russian roulette survival probability (default: 0.99).
    max_lanes_per_batch:
        Maximum path lanes launched in one GPU batch; larger `width * height * spp`
        renders are automatically chunked along `spp` to bound segment memory.
    """

    def __init__(
        self,
        device: spy.Device,
        max_depth: int = 6,
        rr_depth: int = 5,
        gradient_samples_per_segment: int = 4,
        segment_slots: int | None = None,
        mode: Literal["sample_matching", "prb"] = "sample_matching",
        use_nee: bool = True,
        rr_max_survival: float = 0.99,
        max_lanes_per_batch: int = _DEFAULT_MAX_LANES_PER_BATCH,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if gradient_samples_per_segment < 1:
            raise ValueError("gradient_samples_per_segment must be >= 1")
        if segment_slots is None:
            segment_slots = max_depth + 1
        if segment_slots < 1:
            raise ValueError("segment_slots must be >= 1")
        if mode not in ("sample_matching", "prb"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        self._device = device
        self.max_depth = int(max_depth)
        self.rr_depth = int(rr_depth)
        self.gradient_samples_per_segment = int(gradient_samples_per_segment)
        self.segment_slots = int(segment_slots)
        self.mode = mode
        self.use_nee = bool(use_nee)
        self.rr_max_survival = float(rr_max_survival)
        self.max_lanes_per_batch = int(max_lanes_per_batch)

        self._scene_shader = SceneShaderHelper(device)
        self._light_sampler = f2.PowerLightSampler()
        self._base_module = spy.Module.load_from_file(device, "volpath_sm/prbvolpath_sm.slang")

        self._linked_module: spy.Module | None = None
        self._scene_requirements: f2.SceneRequirements | None = None
        self._kernel_cache_key: Any = None
        self._primal_fn: Any = None
        self._replay_sm_fn: Any = None
        self._probes_sm_fn: Any = None
        self._replay_prb_fn: Any = None

        # Reusable scratch buffers sized on demand
        self._lane_radiance_buf: spy.Buffer | None = None
        self._lane_radiance_cap: int = 0
        self._records_buf: spy.Buffer | None = None
        self._records_cap: int = 0
        self._reservoir_buf: spy.Buffer | None = None
        self._reservoir_cap: int = 0

    @classmethod
    def linear(cls, device: spy.Device, max_depth: int = 6, **kwargs: Any) -> "PRBVolpathSMIntegrator":
        """Create `prbvolpath_sm_linear` (`segment_slots=1`, weighted reservoir sampling)."""
        kwargs.setdefault("segment_slots", 1)
        return cls(device, max_depth=max_depth, mode="sample_matching", **kwargs)

    @classmethod
    def quad(cls, device: spy.Device, max_depth: int = 6, **kwargs: Any) -> "PRBVolpathSMIntegrator":
        """Create `prbvolpath_sm_quad` (`segment_slots=max_depth + 1`)."""
        kwargs.setdefault("segment_slots", max_depth + 1)
        return cls(device, max_depth=max_depth, mode="sample_matching", **kwargs)

    @classmethod
    def prb_baseline(cls, device: spy.Device, max_depth: int = 6, **kwargs: Any) -> "PRBVolpathSMIntegrator":
        """Create standard differential delta-tracking `prbvolpath` baseline."""
        return cls(device, max_depth=max_depth, mode="prb", **kwargs)

    def _prepare_kernels(self, scene: f2.Scene, has_adaptive: bool, has_albedo: bool = False) -> bool:
        """(Re)build the kernels for `scene`; `has_adaptive` sets the HAS_ADAPTIVE_MEDIA link-time
        constant (False compiles all adaptive-medium code out, as dense-only scenes need),
        `has_albedo` sets HAS_ALBEDO_GRIDS (False compiles the albedo-grid code out, keeping the
        constant-albedo path identical to earlier versions). HAS_DENSE_MAJORANT_GRIDS comes from
        `self._has_dense_majorant_grid`, set by render / render_backward from the bundle (False
        compiles the dense majorant-cell traversal out; a dense volume with majorant_cell_factor > 0
        would then fall back to its global majorant). It is an attribute rather than an argument so
        the signature stays as before."""
        has_dense_majorant_grid = bool(getattr(self, "_has_dense_majorant_grid", True))
        self._light_sampler.update(scene)
        has_geom = self._has_scene_geometry(scene)
        module, requirements = self._scene_shader.prepare(scene, self._base_module)
        cache_key = (
            id(module),
            self._light_sampler.slang_type_name,
            self._light_sampler.shader_generation,
            requirements,
            has_geom,
            bool(has_adaptive),
            bool(has_albedo),
            bool(has_dense_majorant_grid),
        )
        if cache_key == self._kernel_cache_key:
            return has_geom

        prelude = (
            self._light_sampler.shader_specialization_source
            + f"export struct LightSampler : ILightSampler = {self._light_sampler.slang_type_name};\n"
        )
        constants = {
            "HAS_SCENE_GEOMETRY": bool(has_geom),
            "HAS_ADAPTIVE_MEDIA": bool(has_adaptive),
            "HAS_ALBEDO_GRIDS": bool(has_albedo),
            "HAS_DENSE_MAJORANT_GRIDS": bool(has_dense_majorant_grid),
        }
        type_conformances = list(requirements.type_conformances)
        if not any(tc.interface_name == "IMaterial" for tc in type_conformances):
            type_conformances.append(spy.TypeConformance("IMaterial", "InvalidMaterial", 0))

        def _wrap(entry: Any) -> Any:
            return (
                entry.constants(constants)
                .prelude(prelude)
                .type_conformances(type_conformances)
                .write(self._scene_shader.bind_scene)
                .write(self._bind_light_sampler)
            )

        self._linked_module = module
        self._scene_requirements = requirements
        self._primal_fn = _wrap(module.primal_pass)
        self._replay_sm_fn = _wrap(module.adjoint_replay_sm)
        self._probes_sm_fn = _wrap(module.adjoint_probes_sm)
        self._replay_prb_fn = _wrap(module.adjoint_replay_prb)
        self._kernel_cache_key = cache_key
        return has_geom

    def _bind_light_sampler(self, cursor: Any) -> None:
        cursor["light_sampler"] = self._light_sampler

    def _ensure_scratch_buffers(self, num_lanes: int, need_sm_records: bool) -> None:
        if num_lanes > self._lane_radiance_cap:
            self._lane_radiance_buf = self._device.create_buffer(
                size=num_lanes * 16,
                struct_size=16,
                usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
            )
            self._lane_radiance_cap = num_lanes

        if need_sm_records:
            total_records = num_lanes * self.segment_slots
            if total_records > self._records_cap:
                self._records_buf = self._device.create_buffer(
                    size=total_records * _SEGMENT_RECORD_BYTES,
                    struct_size=_SEGMENT_RECORD_BYTES,
                    usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                )
                self._records_cap = total_records

            if num_lanes > self._reservoir_cap:
                self._reservoir_buf = self._device.create_buffer(
                    size=num_lanes * 4,
                    struct_size=4,
                    usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                )
                self._reservoir_cap = num_lanes

    def _has_scene_geometry(self, scene: f2.Scene) -> bool:
        try:
            if len(scene.geometry_instances) > 0:
                return True
        except Exception:
            pass
        try:
            for light in scene.components.find_all(type=f2.RectLight):
                if light is not None:
                    return True
        except Exception:
            pass
        return False

    def _make_settings_dict(
        self,
        width: int,
        height: int,
        spp_batch: int,
        sample_offset: int,
        total_spp: int,
        seed: int,
        alt_seed: int,
        volumes: VolumeBundle,
        has_scene_geometry: bool,
        is_orthographic: bool,
    ) -> dict[str, Any]:
        return {
            "width": int(width),
            "height": int(height),
            "spp_batch": int(spp_batch),
            "sample_offset": int(sample_offset),
            "seed": int(seed) & 0xFFFFFFFF,
            "alt_seed": int(alt_seed) & 0xFFFFFFFF,
            "max_depth": int(self.max_depth),
            "rr_depth": int(self.rr_depth),
            "gradient_samples_per_segment": int(self.gradient_samples_per_segment),
            "segment_slots": int(self.segment_slots),
            "volume_count": int(volumes.volume_count),
            "has_scene_geometry": 1 if has_scene_geometry else 0,
            "is_orthographic": 1 if is_orthographic else 0,
            "use_nee": 1 if self.use_nee else 0,
            "total_spp": int(total_spp),
            "rr_max_survival": float(self.rr_max_survival),
            "num_lanes": int(width * height * spp_batch),
            "_pad0": 0,
            "_pad1": 0,
            "_pad2": 0,
        }

    def render(
        self,
        scene: f2.Scene,
        camera: f2.Camera,
        volumes: VolumeBundle,
        spp: int = 16,
        seed: int = 0,
        width: int | None = None,
        height: int | None = None,
        is_orthographic: bool = False,
    ) -> np.ndarray:
        """Render a primal RGB image of shape `(height, width, 3)` as `float32`."""
        w = int(width if width is not None else camera.width)
        h = int(height if height is not None else camera.height)
        if w < 1 or h < 1 or spp < 1:
            raise ValueError("width, height, and spp must be positive")

        self._has_dense_majorant_grid = volumes.has_dense_majorant_grid
        has_geom = self._prepare_kernels(scene, volumes.has_adaptive, volumes.has_albedo_grid)
        cam_uniforms = camera.calc_uniforms(w, h)

        num_pixels = w * h
        batch_spp = max(1, min(int(spp), self.max_lanes_per_batch // max(num_pixels, 1)))
        self._ensure_scratch_buffers(num_pixels * batch_spp, need_sm_records=False)

        image_buf = self._device.create_buffer(
            size=num_pixels * 16,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
            data=np.zeros((num_pixels * 4,), dtype=np.float32),
        )

        media = volumes.media_binding()
        cmd = self._device.create_command_encoder()
        sample_offset = 0
        while sample_offset < spp:
            cur_spp = min(batch_spp, spp - sample_offset)
            num_lanes = num_pixels * cur_spp
            settings = self._make_settings_dict(
                width=w,
                height=h,
                spp_batch=cur_spp,
                sample_offset=sample_offset,
                total_spp=spp,
                seed=seed,
                alt_seed=seed + 1,
                volumes=volumes,
                has_scene_geometry=has_geom,
                is_orthographic=is_orthographic,
            )
            self._primal_fn.dispatch(
                thread_count=spy.uint3(num_lanes, 1, 1),
                camera=cam_uniforms,
                settings=settings,
                media=media,
                lane_radiance=self._lane_radiance_buf,
                image_accum=image_buf,
                write_lane_state=0,
                command_encoder=cmd,
            )
            sample_offset += cur_spp

        self._device.submit_command_buffer(cmd.finish())
        self._device.wait()

        img = image_buf.to_numpy().view(np.float32).reshape(h, w, 4)[..., :3].copy()
        return img

    def render_backward(
        self,
        scene: f2.Scene,
        camera: f2.Camera,
        volumes: VolumeBundle,
        image_grad: np.ndarray,
        spp: int = 16,
        seed: int = 0,
        alt_seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        is_orthographic: bool = False,
        zero_grad: bool = True,
    ) -> np.ndarray:
        """Backpropagate `image_grad` (dL/dI) into `volumes.grid_grad_buffer`.

        Uses a detached primal pass followed by:
        - In `"sample_matching"` mode: Kernel 1 (`adjoint_replay_sm`) + Kernel 2
          (`adjoint_probes_sm`), matching Mitsuba 3 PR #1939.
        - In `"prb"` mode: `adjoint_replay_prb` (standard differential delta tracking).

        Returns the primal image rendered during the replay batch (shape `(H, W, 3)`).
        Note: for unbiased optimization gradients, pass a different `seed` than the
        primal forward pass used to compute `image_grad` (just like Mitsuba's `seed_grad`).
        """
        w = int(width if width is not None else camera.width)
        h = int(height if height is not None else camera.height)
        if alt_seed is None:
            alt_seed = seed + 1_000_003

        grad_np = np.asarray(image_grad, dtype=np.float32)
        if grad_np.shape == (h, w, 3):
            grad_rgba = np.zeros((h, w, 4), dtype=np.float32)
            grad_rgba[..., :3] = grad_np
        elif grad_np.shape == (h, w, 4):
            grad_rgba = np.ascontiguousarray(grad_np, dtype=np.float32)
        else:
            raise ValueError(f"Expected image_grad shape ({h}, {w}, 3|4), got {grad_np.shape}")

        self._has_dense_majorant_grid = volumes.has_dense_majorant_grid
        has_geom = self._prepare_kernels(scene, volumes.has_adaptive, volumes.has_albedo_grid)
        cam_uniforms = camera.calc_uniforms(w, h)

        if zero_grad:
            volumes.zero_grad()

        num_pixels = w * h
        need_sm = self.mode == "sample_matching"
        batch_spp = max(1, min(int(spp), self.max_lanes_per_batch // max(num_pixels, 1)))
        self._ensure_scratch_buffers(num_pixels * batch_spp, need_sm_records=need_sm)

        grad_buf = self._device.create_buffer(
            size=grad_rgba.nbytes,
            struct_size=16,
            usage=spy.BufferUsage.shader_resource,
            data=grad_rgba.reshape(-1),
        )
        image_buf = self._device.create_buffer(
            size=num_pixels * 16,
            usage=(
                spy.BufferUsage.unordered_access
                | spy.BufferUsage.shader_resource
                | spy.BufferUsage.copy_source
                | spy.BufferUsage.copy_destination
            ),
            data=np.zeros((num_pixels * 4,), dtype=np.float32),
        )

        media = volumes.media_binding()
        cmd = self._device.create_command_encoder()
        sample_offset = 0
        while sample_offset < spp:
            cur_spp = min(batch_spp, spp - sample_offset)
            num_lanes = num_pixels * cur_spp
            batch_alt_seed = (alt_seed + sample_offset * 2654435761) & 0xFFFFFFFF
            settings = self._make_settings_dict(
                width=w,
                height=h,
                spp_batch=cur_spp,
                sample_offset=sample_offset,
                total_spp=spp,
                seed=seed,
                alt_seed=batch_alt_seed,
                volumes=volumes,
                has_scene_geometry=has_geom,
                is_orthographic=is_orthographic,
            )

            # Pass 0: Detached primal pass storing per-lane radiance L_state
            self._primal_fn.dispatch(
                thread_count=spy.uint3(num_lanes, 1, 1),
                camera=cam_uniforms,
                settings=settings,
                media=media,
                lane_radiance=self._lane_radiance_buf,
                image_accum=image_buf,
                write_lane_state=1,
                command_encoder=cmd,
            )

            if need_sm:
                # Kernel 1: Path replay + weighted reservoir segment recording + shadow tr grad
                self._replay_sm_fn.dispatch(
                    thread_count=spy.uint3(num_lanes, 1, 1),
                    camera=cam_uniforms,
                    settings=settings,
                    media=media,
                    lane_radiance=self._lane_radiance_buf,
                    image_grad=grad_buf,
                    records=self._records_buf,
                    lane_reservoir_weight_sum=self._reservoir_buf,
                    command_encoder=cmd,
                )

                # Kernel 2: Deferred sample-matching probes (joint transmittance + in-scattering)
                total_records = num_lanes * self.segment_slots
                self._probes_sm_fn.dispatch(
                    thread_count=spy.uint3(total_records, 1, 1),
                    settings=settings,
                    media=media,
                    records=self._records_buf,
                    lane_reservoir_weight_sum=self._reservoir_buf,
                    total_records=total_records,
                    command_encoder=cmd,
                )
            else:
                # Baseline PRB: differential delta tracking directly during replay
                self._replay_prb_fn.dispatch(
                    thread_count=spy.uint3(num_lanes, 1, 1),
                    camera=cam_uniforms,
                    settings=settings,
                    media=media,
                    lane_radiance=self._lane_radiance_buf,
                    image_grad=grad_buf,
                    command_encoder=cmd,
                )

            sample_offset += cur_spp

        self._device.submit_command_buffer(cmd.finish())
        self._device.wait()

        img = image_buf.to_numpy().view(np.float32).reshape(h, w, 4)[..., :3].copy()
        return img


class PRBVolpathIntegrator(PRBVolpathSMIntegrator):
    """Standard differential delta-tracking PRB volumetric integrator baseline."""

    def __init__(self, device: spy.Device, max_depth: int = 6, rr_depth: int = 5, **kwargs: Any) -> None:
        kwargs["mode"] = "prb"
        super().__init__(device, max_depth=max_depth, rr_depth=rr_depth, **kwargs)


@reflected
class PRBVolpathSMNode(RenderNode):
    """Falcor2 RenderNode wrapper around :class:`PRBVolpathSMIntegrator`.

    Integrates cleanly with Falcor2's `RenderGraph` / `ContainerSpec` conventions
    and returns a Falcor2 `spy.Tensor` / `spy.Texture` of linear RGBA radiance.
    """

    def __init__(
        self,
        device: spy.Device,
        max_depth: int = 6,
        rr_depth: int = 5,
        gradient_samples_per_segment: int = 4,
        segment_slots: int | None = None,
    ) -> None:
        super().__init__()
        self._device = device
        self._integrator = PRBVolpathSMIntegrator(
            device,
            max_depth=max_depth,
            rr_depth=rr_depth,
            gradient_samples_per_segment=gradient_samples_per_segment,
            segment_slots=segment_slots,
        )
        self._output_spec = ContainerSpec.tensor(format=spy.Format.rgba32_float)
        self._output: Any = None

    @classmethod
    def create(cls, device: spy.Device, **kwargs: Any) -> "PRBVolpathSMNode":
        return cls(device, **kwargs)

    @property
    def integrator(self) -> PRBVolpathSMIntegrator:
        return self._integrator

    @reflected_property(value_range=(1, 64), ui_label="Max depth")
    def max_depth(self) -> int:
        return self._integrator.max_depth

    @max_depth.setter
    def max_depth(self, value: int) -> None:
        self._integrator.max_depth = max(1, int(value))

    @reflected_property(value_range=(1, 64), ui_label="Gradient samples / segment")
    def gradient_samples_per_segment(self) -> int:
        return self._integrator.gradient_samples_per_segment

    @gradient_samples_per_segment.setter
    def gradient_samples_per_segment(self, value: int) -> None:
        self._integrator.gradient_samples_per_segment = max(1, int(value))

    @reflected_property(value_range=(1, 65), ui_label="Segment slots")
    def segment_slots(self) -> int:
        return self._integrator.segment_slots

    @segment_slots.setter
    def segment_slots(self, value: int) -> None:
        self._integrator.segment_slots = max(1, int(value))

    @property
    def output_spec(self) -> ContainerSpec:
        return self._output_spec

    @output_spec.setter
    def output_spec(self, spec: ContainerSpec) -> None:
        self._output_spec = spec

    def _exec(
        self,
        scene: f2.Scene,
        camera: f2.Camera,
        volumes: VolumeBundle,
        sample_count: int = 16,
        seed: int = 0,
        is_orthographic: bool = False,
        cmd: Optional[spy.CommandEncoder] = None,
    ) -> Any:
        del cmd  # Dispatched synchronously inside integrator.render
        w, h = int(camera.width), int(camera.height)
        rgb = self._integrator.render(
            scene=scene,
            camera=camera,
            volumes=volumes,
            spp=sample_count,
            seed=seed,
            width=w,
            height=h,
            is_orthographic=is_orthographic,
        )
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = rgb

        fallback = ContainerSpec.tensor(spy.Format.rgba32_float, (h, w))
        resolved = self._output_spec.resolved(fallback)
        self._output = Container.create_temp(self._device, resolved, current=self._output)
        self._output.copy_from_numpy(rgba)
        return self._output
