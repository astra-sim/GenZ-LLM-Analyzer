"""Ramulator 2 as GenZ/ECHELON's memory-time model (``NPU(memory_engine='ramulator')``).

With the default ``memory_engine='GenZ'`` an operator's memory time is
``bytes / offchip_mem_bw / memory_efficiency``. With ``'ramulator'`` the operator's
off-chip tensors (the same bytes GenZ counts: input, weight/KV, output) are laid out
in separate address regions, expanded into cache-line requests (reads of the
inputs and writes of the output, interleaved in proportion as a tiled kernel
issues them), split per channel and simulated in Ramulator. The memory time is
the slowest channel's DRAM time. On-chip tensors keep GenZ's analytical time.

Simulating every byte of a 1 GB weight is slow, so operators larger than
``sample_bytes`` are scaled down proportionally, simulated, and the time scaled
back up (streaming throughput is steady well before that size). Results are
cached (per process) by DRAM config and tensor sizes, so repeated layers and
repeated GenZ calls cost nothing.

Not modelled here: per-head KV-cache layout (KV is one contiguous tensor), on-chip
caches, overlap between operators.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import tempfile
from dataclasses import replace
from typing import Optional

from .generator import Stream, interleave_streams, write_channel_traces
from .ramulator_runner import RamulatorConfig, num_channels, run_channels

MiB = 1 << 20

# Shared by all RamulatorMemoryModel instances: GenZ builds a new system per call.
_CACHE = {}


@contextlib.contextmanager
def _quiet_stdout():
    """Silence Ramulator's C++ logging (fds 1 and 2); Python errors still raise."""
    try:
        saved = [os.dup(1), os.dup(2)]
    except OSError:
        yield
        return
    sys.stdout.flush()
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in saved + [devnull]:
            os.close(fd)


class RamulatorMemoryModel:
    """Per-operator DRAM time from Ramulator 2.

    Args:
        config: DRAM system (``RamulatorConfig``; default ``H100_SXM``, 80 HBM3 channels).
        line_bytes: request size and channel-interleave granularity.
        sample_bytes: simulate at most this many bytes per operator and scale the
            time up (``None``: always simulate everything).
        region_align: spacing of the tensors' address regions.
        processes: worker processes for the per-channel runs (default: one per channel,
            up to the CPU count; small operators run in-process).
    """

    def __init__(self, config: Optional[RamulatorConfig] = None, line_bytes: int = 64,
                 sample_bytes: Optional[int] = 128 * MiB, region_align: int = 2 * MiB,
                 processes: Optional[int] = None):
        self.config = config or RamulatorConfig(dram="H100_SXM")
        self.channels = num_channels(self.config)
        self.config = replace(self.config, channels=self.channels)
        self.line_bytes = line_bytes
        self.sample_bytes = sample_bytes
        self.region_align = region_align
        self.processes = processes
        self._cache_prefix = (repr(self.config), line_bytes, sample_bytes, region_align)
        self.calls = 0            # Ramulator simulations actually run

    def describe(self) -> str:
        return f"Ramulator {self.config.dram} x{self.channels} ch"

    # ------------------------------------------------------------------
    def time_for_bytes(self, read_sizes, write_sizes) -> float:
        """DRAM time in seconds for one operator reading ``read_sizes`` and writing
        ``write_sizes`` (bytes, one entry per tensor)."""
        reads = tuple(int(x) for x in read_sizes if x > 0)
        writes = tuple(int(x) for x in write_sizes if x > 0)
        total = sum(reads) + sum(writes)
        if total == 0:
            return 0.0
        key = (self._cache_prefix, reads, writes)
        if key in _CACHE:
            return _CACHE[key]

        scale = 1.0
        if self.sample_bytes and total > self.sample_bytes:
            f = self.sample_bytes / total
            L = self.line_bytes
            reads_s = tuple(max(L, int(x * f) // L * L) for x in reads)
            writes_s = tuple(max(L, int(x * f) // L * L) for x in writes)
            scale = total / (sum(reads_s) + sum(writes_s))
        else:
            reads_s, writes_s = reads, writes

        streams, base = [], 0
        for i, sz in enumerate(reads_s):
            streams.append(Stream(f"in{i}", False, [(base, sz)]))
            base += math.ceil(sz / self.region_align) * self.region_align
        for i, sz in enumerate(writes_s):
            streams.append(Stream(f"out{i}", True, [(base, sz)]))
            base += math.ceil(sz / self.region_align) * self.region_align
        addr, w, _ = interleave_streams(streams, self.line_bytes)

        with tempfile.TemporaryDirectory(prefix="genz_ramulator_") as d:
            chans = write_channel_traces([(addr, w)], os.path.join(d, "op"), self.channels, self.line_bytes)
            procs = self.processes or (1 if len(addr) < 100_000 else None)
            with _quiet_stdout():
                res = run_channels(chans, self.config, processes=procs)
        self.calls += 1
        t = res["time_ns"] * 1e-9 * scale
        _CACHE[key] = t
        return t

    def memory_time(self, op, system) -> float:
        """Off-chip memory time (s) of a GenZ ``Operator``; on-chip tensors are excluded."""
        sizes = op.get_operators_size(system)          # bytes: input_a, input_w, output
        locs = op.get_loc_list()
        reads = [sz for sz, loc in zip(sizes[:2], locs[:2]) if loc == "off"]
        writes = [sz for sz, loc in zip(sizes[2:], locs[2:]) if loc == "off"]
        return self.time_for_bytes(reads, writes)
