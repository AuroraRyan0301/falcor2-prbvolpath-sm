# SPDX-License-Identifier: Apache-2.0
"""Hardware GPU timestamp profiler for Falcor2 / SlangPy compute pipelines."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import time
from typing import Any

import slangpy as spy


@dataclass
class ProfileSummary:
    """Aggregated GPU kernel and wall-clock bubble timings (in milliseconds)."""

    gpu_ms: dict[str, float] = field(default_factory=dict)
    gpu_total_ms: float = 0.0
    wall_total_ms: float = 0.0
    samples: int = 0

    @property
    def bubble_ms(self) -> float:
        return max(self.wall_total_ms - self.gpu_total_ms, 0.0)

    @property
    def gpu_util_pct(self) -> float:
        if self.wall_total_ms <= 0.0:
            return 0.0
        return 100.0 * min(self.gpu_total_ms / self.wall_total_ms, 1.0)

    def format_table(self, title: str = "GPU Timestamp Profile") -> str:
        lines = [
            f"=== {title} (avg over {self.samples} steps) ===",
            f"  Wall/step: {self.wall_total_ms:7.3f} ms | GPU active: {self.gpu_total_ms:7.3f} ms "
            f"| Bubble/sync: {self.bubble_ms:7.3f} ms ({self.gpu_util_pct:5.1f}% GPU util)",
        ]
        for k, v in sorted(self.gpu_ms.items(), key=lambda kv: -kv[1]):
            pct = 100.0 * v / max(self.gpu_total_ms, 1e-9)
            lines.append(f"    {k:<28s} {v:7.3f} ms  ({pct:5.1f}%)")
        return "\n".join(lines)


class GPUProfiler:
    """Lightweight Vulkan/SlangPy QueryPool timestamp profiler.

    Records `(start, end)` hardware timestamps inside an active `CommandEncoder`
    with zero synchronization during recording, then resolves after `device.wait()`.
    """

    def __init__(self, device: spy.Device, max_ranges: int = 64) -> None:
        self._device = device
        self._max_ranges = int(max_ranges)
        self._pool = device.create_query_pool(type=spy.QueryType.timestamp, count=2 * self._max_ranges)
        self._freq_hz = float(getattr(device.info, "timestamp_frequency", 1_000_000_000))
        self._ranges: list[tuple[str, int, int]] = []
        self._next_slot = 0
        self._accum_gpu_ms: dict[str, float] = defaultdict(float)
        self._accum_wall_ms: float = 0.0
        self._n_steps: int = 0
        self._t0: float = 0.0

    def begin_step(self) -> None:
        self._ranges.clear()
        self._next_slot = 0
        self._t0 = time.perf_counter()

    def begin_range(self, cmd: spy.CommandEncoder, name: str) -> int:
        if self._next_slot + 2 > 2 * self._max_ranges:
            return -1
        s = self._next_slot
        self._next_slot += 2
        cmd.write_timestamp(self._pool, s)
        idx = len(self._ranges)
        self._ranges.append((name, s, s + 1))
        return idx

    def end_range(self, cmd: spy.CommandEncoder, handle: int) -> None:
        if handle < 0 or handle >= len(self._ranges):
            return
        _, _, e = self._ranges[handle]
        cmd.write_timestamp(self._pool, e)

    def end_step(self, wait: bool = True) -> None:
        if wait:
            self._device.wait()
        wall_ms = (time.perf_counter() - self._t0) * 1e3
        self._accum_wall_ms += wall_ms
        if self._next_slot > 0:
            ts = self._pool.get_timestamp_results(0, self._next_slot)
            # SlangPy's get_timestamp_results returns timestamps already scaled to seconds.
            for name, s, e in self._ranges:
                dt = max(float(ts[e] - ts[s]), 0.0) * 1e3
                self._accum_gpu_ms[name] += dt
        self._n_steps += 1

    def reset(self) -> None:
        self._accum_gpu_ms.clear()
        self._accum_wall_ms = 0.0
        self._n_steps = 0

    def summary(self) -> ProfileSummary:
        n = max(self._n_steps, 1)
        gpu_ms = {k: v / n for k, v in self._accum_gpu_ms.items()}
        return ProfileSummary(
            gpu_ms=gpu_ms,
            gpu_total_ms=sum(gpu_ms.values()),
            wall_total_ms=self._accum_wall_ms / n,
            samples=self._n_steps,
        )
