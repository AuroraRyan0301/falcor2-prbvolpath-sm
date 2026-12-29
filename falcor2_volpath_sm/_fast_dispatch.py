# SPDX-License-Identifier: Apache-2.0
"""Pre-linked ComputePipeline + persistent Root ShaderObject fast-dispatch utility.

Eliminates SlangPy per-dispatch Python reflection/dict-marshaling overhead (~150-400 us/dispatch)
down to ~2 us/dispatch by linking each compute entry point once, caching the pipeline per
`(device, module, entry_point)`, and keeping a reusable root `ShaderObject` whose static buffers
are bound once and only per-step scalar uniforms are mutated.
"""

from __future__ import annotations

from typing import Any

import slangpy as spy

# Process-wide pipeline cache keyed by (id(device), id(device_module), entry_point_name)
_PIPELINE_CACHE: dict[tuple[int, int, str], tuple[spy.ShaderProgram, spy.ComputePipeline]] = {}


def get_cached_pipeline(
    device: spy.Device,
    smod: spy.Module,
    ep_name: str,
) -> tuple[spy.ShaderProgram, spy.ComputePipeline]:
    dmod = smod.device_module
    key = (id(device), id(dmod), ep_name)
    hit = _PIPELINE_CACHE.get(key)
    if hit is not None:
        return hit
    prog = device.link_program([dmod], [dmod.entry_point(ep_name)])
    pipe = device.create_compute_pipeline(prog)
    _PIPELINE_CACHE[key] = (prog, pipe)
    return prog, pipe


class FastKernel:
    """Pre-linked ComputePipeline paired with a reusable root `ShaderObject` and entry-point cursor."""

    __slots__ = ("device", "program", "pipeline", "root_so", "root_cur", "ep_cur", "tg")

    def __init__(
        self,
        device: spy.Device,
        program: spy.ShaderProgram,
        pipeline: spy.ComputePipeline,
        tg: tuple[int, int, int] = (64, 1, 1),
    ) -> None:
        self.device = device
        self.program = program
        self.pipeline = pipeline
        self.root_so = device.create_root_shader_object(program)
        self.root_cur = spy.ShaderCursor(self.root_so)
        self.ep_cur = self.root_cur.find_entry_point(0)
        self.tg = tg

    @classmethod
    def from_module(
        cls,
        device: spy.Device,
        smod: spy.Module,
        ep_name: str,
        tg: tuple[int, int, int] = (64, 1, 1),
    ) -> "FastKernel":
        prog, pipe = get_cached_pipeline(device, smod, ep_name)
        return cls(device, prog, pipe, tg=tg)

    def bind(self, **kwargs: Any) -> None:
        ep = self.ep_cur
        for k, v in kwargs.items():
            ep[k] = v

    def bind_root(self, **kwargs: Any) -> None:
        rc = self.root_cur
        for k, v in kwargs.items():
            rc[k] = v

    def dispatch_threads(
        self,
        cmd: spy.CommandEncoder,
        nx: int,
        ny: int = 1,
        nz: int = 1,
    ) -> None:
        tgx, tgy, tgz = self.tg
        gx = (int(nx) + tgx - 1) // tgx
        gy = (int(ny) + tgy - 1) // tgy
        gz = (int(nz) + tgz - 1) // tgz
        if gx <= 0 or gy <= 0 or gz <= 0:
            return
        with cmd.begin_compute_pass() as cp:
            cp.bind_pipeline(self.pipeline, self.root_so)
            cp.dispatch_compute((gx, gy, gz))

    def dispatch_groups(
        self,
        cmd: spy.CommandEncoder,
        gx: int,
        gy: int = 1,
        gz: int = 1,
    ) -> None:
        gx, gy, gz = int(gx), int(gy), int(gz)
        if gx <= 0 or gy <= 0 or gz <= 0:
            return
        with cmd.begin_compute_pass() as cp:
            cp.bind_pipeline(self.pipeline, self.root_so)
            cp.dispatch_compute((gx, gy, gz))

    def dispatch_indirect(
        self,
        cmd: spy.CommandEncoder,
        indirect_buf: spy.Buffer,
        byte_offset: int = 0,
    ) -> None:
        with cmd.begin_compute_pass() as cp:
            cp.bind_pipeline(self.pipeline, self.root_so)
            cp.dispatch_compute_indirect(spy.BufferOffsetPair(indirect_buf, int(byte_offset)))
