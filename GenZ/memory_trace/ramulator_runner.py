"""Run a generated trace through Ramulator 2 (the ``third_party/ramulator2`` submodule).

Ramulator is fetched and built the first time it is needed, by
``scripts/build_ramulator.sh`` (run it yourself to build ahead of time; set
``GENZ_RAMULATOR_AUTOBUILD=0`` to disable the automatic build). The Python package
is then imported from ``third_party/ramulator2/python``, or from
``$RAMULATOR_PYTHON`` when set.
"""
from __future__ import annotations

import importlib
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAMULATOR_DIR = os.path.join(_REPO, "third_party", "ramulator2")
BUILD_SCRIPT = os.path.join(_REPO, "scripts", "build_ramulator.sh")


def _try_import():
    for name in [m for m in sys.modules if m == "ramulator" or m.startswith("ramulator.")]:
        del sys.modules[name]                      # drop a half-imported package
    importlib.invalidate_caches()
    import ramulator  # noqa: F401
    import ramulator._ramulator  # noqa: F401  (native module, loaded lazily by ramulator itself)
    return ramulator


def build_ramulator(force: bool = False) -> None:
    """Fetch and build the Ramulator submodule for this Python (``scripts/build_ramulator.sh``)."""
    log_dir = os.path.join(_REPO, "third_party", ".build-logs")
    os.makedirs(log_dir, exist_ok=True)
    log = os.path.join(log_dir, "ramulator2.log")
    print(f"GenZ: building Ramulator 2 (one time, a few minutes); log: {log}",
          file=sys.stderr, flush=True)
    import fcntl
    with open(log + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)           # one build at a time across processes
        with open(log, "w") as out:
            r = subprocess.run(["bash", BUILD_SCRIPT] + (["--force"] if force else []),
                               stdout=out, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHON=sys.executable))
    if r.returncode != 0:
        with open(log) as f:
            tail = "".join(f.readlines()[-15:])
        raise ImportError(f"Building Ramulator 2 failed (see {log}):\n{tail}")


def import_ramulator():
    """Import Ramulator's Python package, building the submodule first if needed."""
    try:
        import ramulator  # noqa: F401
        import ramulator._ramulator  # noqa: F401
        return ramulator
    except ImportError:
        pass
    path = os.environ.get("RAMULATOR_PYTHON", os.path.join(RAMULATOR_DIR, "python"))
    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        return _try_import()
    except ImportError as e:
        err = e
    if "RAMULATOR_PYTHON" in os.environ or os.environ.get("GENZ_RAMULATOR_AUTOBUILD", "1") == "0":
        raise ImportError(
            f"Cannot import ramulator from {path}. Build it with scripts/build_ramulator.sh "
            "using the Python you run GenZ with.") from err
    build_ramulator()
    return _try_import()


# name -> (DRAM class, org preset, timing preset, controller class, default channels)
DRAM_PRESETS = {
    "DDR4": ("DDR4", "DDR4_8Gb_x8", "DDR4_2400R", "GenericDDR", 16),
    "DDR5": ("DDR5", "DDR5_16Gb_x8", "DDR5_4800AN", "GenericDDR", 16),
    "HBM2": ("HBM2", "HBM2_8Gb", "HBM2_2000Mbps", "HBM12", 16),
    "HBM3": ("HBM3", "HBM3_16Gb_8hi", "HBM3_6400Mbps", "HBM34", 16),
    # NVIDIA H100 SXM5 80 GB: 5 active HBM3 stacks x 16 GB (8-high, 16 Gb dies),
    # 16 x 64-bit channels per stack = 80 channels, 5120-bit bus at ~5.23 Gb/s/pin = 3.35 TB/s.
    "H100_SXM": ("HBM3", "HBM3_16Gb_8hi", "HBM3_5234Mbps", "HBM34", 80),
}


def register_hbm3_rate(rate: int, base: str = "HBM3_6400Mbps") -> str:
    """Add an ``HBM3_<rate>Mbps`` timing preset derived from ``base``.

    Ramulator stores timings in clock cycles. Timings that JEDEC defines in
    nanoseconds are rescaled to the slower clock (rounded up, so no constraint gets
    shorter); burst length and column-to-column / precharge-to-precharge cycle counts
    stay as they are. Secondary timings (refresh, read-to-write) are then derived by
    Ramulator from the new tCK as usual.
    """
    rm = import_ramulator()
    presets = rm.dram.HBM3.timing_presets
    name = f"HBM3_{rate}Mbps"
    if name in presets:
        return name
    src = presets[base]
    tck = round(4_000_000 / rate)                       # HBM3: CK = data rate / 4
    scale = src["tCK_ps"] / tck
    keep_cycles = {"rate", "tCK_ps", "nBL", "nCCDS", "nPPD"}
    new = {k: (v if k in keep_cycles else math.ceil(v * scale)) for k, v in src.items()}
    new.update(rate=rate, tCK_ps=tck)
    presets[name] = new
    return name


@dataclass
class RamulatorConfig:
    dram: str = "HBM3"                 # key of DRAM_PRESETS (e.g. "H100_SXM")
    org_preset: Optional[str] = None   # override the preset's organisation
    timing_preset: Optional[str] = None
    channels: Optional[int] = None     # default: the preset's (80 for H100_SXM). In-order runs
                                       # need a power of two (CacheLineInterleave)
    frontend_clock_ratio: int = 8      # frontend ticks per ``memory_clock_ratio`` memory ticks
    memory_clock_ratio: int = 1
    scheduler: str = "FRFCFS"
    row_policy: str = "Open"
    addr_mapper: str = "RoBaRaCoCh"
    # SimpleO3 only
    ipc: int = 4
    llc_capacity_per_core: str = "2MB"


def num_channels(cfg: RamulatorConfig) -> int:
    return cfg.channels or DRAM_PRESETS[cfg.dram][4]


def build_memory_system(cfg: RamulatorConfig):
    """Returns (memory_system, tick_ps, peak_bw_GBps)."""
    rm = import_ramulator()
    dram_cls, org, timing, ctrl_cls, _ = DRAM_PRESETS[cfg.dram]
    timing = cfg.timing_preset or timing
    m = re.fullmatch(r"HBM3_(\d+)Mbps", timing)
    if dram_cls == "HBM3" and m:
        register_hbm3_rate(int(m.group(1)))
    channels = num_channels(cfg)
    dram = getattr(rm.dram, dram_cls)(org_preset=cfg.org_preset or org, timing_preset=timing)
    ctrl = getattr(rm.controller, ctrl_cls)(
        dram=dram,
        scheduler=getattr(rm.scheduler, cfg.scheduler)(),
        refresh_manager=rm.refresh_manager.AllBank(),
        row_policy=getattr(rm.row_policy, cfg.row_policy)(),
        addr_mapper=getattr(rm.addr_mapper, cfg.addr_mapper)(),
    )
    mem = rm.memory_system.GenericDRAM(
        clock_ratio=cfg.memory_clock_ratio,
        controllers=[ctrl] * channels,
        channel_mapper=rm.channel_mapper.CacheLineInterleave(),
    )
    org_dict, timing_dict = dram.resolve()
    tick_ps = timing_dict["tCK_ps"] // getattr(type(dram), "tick_multiplier", 1)
    peak_bw = channels * timing_dict["rate"] * org_dict["channel_width"] / 8 / 1000  # GB/s
    return mem, tick_ps, peak_bw


def _quiet_worker():
    # Ramulator logs to stdout from C++; keep parallel workers from interleaving it.
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)


def _run_one_channel(args):
    path, cfg = args
    r = run_trace(path, "loadstore", cfg)
    r.pop("stats")
    return r


def run_channels(channel_traces, cfg: Optional[RamulatorConfig] = None, processes: Optional[int] = None) -> dict:
    """Simulate per-channel traces (from ``write_loadstore_channels``) independently.

    Each channel is a single-channel memory system with its own issuer, so a
    full queue on one channel does not stall the others (the single in-order
    ``LoadStoreTrace`` stream over many channels does). The DRAM time is that of
    the slowest channel. ``cfg.channels`` is the total channel count (for peak BW).
    """
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import replace

    cfg = cfg or RamulatorConfig()
    one = replace(cfg, channels=1)
    jobs = [(p, one) for p, n in channel_traces if n > 0]
    procs = max(1, processes or min(len(jobs), os.cpu_count() or 1))
    if procs <= 1:
        per = [_run_one_channel(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=procs, initializer=_quiet_worker) as ex:
            per = list(ex.map(_run_one_channel, jobs))
    reqs = [r["read_reqs"] + r["write_reqs"] for r in per]
    tot = max(1, sum(reqs))
    slowest = max(per, key=lambda r: r["time_ns"])
    return {
        "dram_cycles": slowest["dram_cycles"],
        "tick_ps": slowest["tick_ps"],
        "time_ns": slowest["time_ns"],
        "peak_bw_GBps": slowest["peak_bw_GBps"] * num_channels(cfg),
        "read_reqs": sum(r["read_reqs"] for r in per),
        "write_reqs": sum(r["write_reqs"] for r in per),
        "avg_read_latency_cycles": sum(r["avg_read_latency_cycles"] * r["read_reqs"] for r in per)
                                   / max(1, sum(r["read_reqs"] for r in per)),
        "row_hit_rate": sum(r["row_hit_rate"] * n for r, n in zip(per, reqs)) / tot,
        "row_conflict_rate": sum(r["row_conflict_rate"] * n for r, n in zip(per, reqs)) / tot,
        "channel_time_ns": [r["time_ns"] for r in per],
        "per_channel": per,
    }


def run_trace(trace_path: str, fmt: str = "loadstore", cfg: Optional[RamulatorConfig] = None,
              num_expected_insts: Optional[int] = None) -> dict:
    """Simulate ``trace_path`` and return a summary plus the raw Ramulator stats.

    ``fmt`` is ``"loadstore"`` (LoadStoreTrace) or ``"simpleo3"`` (SimpleO3, which
    needs ``num_expected_insts``, as returned by ``write_simpleo3``).

    Note: LoadStoreTrace stops once the last request has been *accepted*, so the
    final queue contents (at most a few dozen requests per channel) are not
    drained; this is negligible for traces of many thousands of requests.
    """
    rm = import_ramulator()
    cfg = cfg or RamulatorConfig()
    mem, tick_ps, peak_bw = build_memory_system(cfg)
    if fmt == "loadstore":
        fe = rm.frontend.LoadStoreTrace(clock_ratio=cfg.frontend_clock_ratio, path=os.path.abspath(trace_path))
    elif fmt == "simpleo3":
        if not num_expected_insts:
            raise ValueError("SimpleO3 needs num_expected_insts (the value write_simpleo3 returned).")
        fe = rm.frontend.SimpleO3(
            clock_ratio=cfg.frontend_clock_ratio, traces=[os.path.abspath(trace_path)],
            num_expected_insts=int(num_expected_insts), ipc=cfg.ipc,
            llc_capacity_per_core=cfg.llc_capacity_per_core,
            translation=rm.translation.NoTranslation(max_addr=2**62))
    else:
        raise ValueError(f"Ramulator has no built-in frontend for format {fmt!r}")

    sim = rm.Simulation(fe, mem)
    sim.run()
    sim.finalize()
    out = controller_summary(sim.stats, tick_ps, peak_bw)
    out["stats"] = sim.stats
    return out


def controller_summary(stats: dict, tick_ps: int, peak_bw: float) -> dict:
    """Summary of a finished simulation from Ramulator's stats dict."""
    ctrls = stats["memory_system"]["controller"]
    ctrls = ctrls if isinstance(ctrls, list) else [ctrls]
    cycles = max(c["cycles"] for c in ctrls)
    reads = sum(c["num_read_reqs"] for c in ctrls)
    writes = sum(c["num_write_reqs"] for c in ctrls)
    served = sum(c["num_read_reqs_served"] for c in ctrls)
    lat = sum(c["avg_read_latency"] * c["num_read_reqs_served"] for c in ctrls) / served if served else 0.0
    hits = sum(c["row_hits"] for c in ctrls)
    misses = sum(c["row_misses"] for c in ctrls)
    conflicts = sum(c["row_conflicts"] for c in ctrls)
    time_ns = cycles * tick_ps / 1000
    return {
        "dram_cycles": cycles,
        "tick_ps": tick_ps,
        "peak_bw_GBps": peak_bw,
        "time_ns": time_ns,
        "read_reqs": reads,
        "write_reqs": writes,
        "avg_read_latency_cycles": lat,
        "row_hit_rate": hits / max(1, hits + misses + conflicts),
        "row_conflict_rate": conflicts / max(1, hits + misses + conflicts),
    }
