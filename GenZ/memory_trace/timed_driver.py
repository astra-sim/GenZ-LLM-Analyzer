"""Replay a timed trace through Ramulator 2 with a bounded issue queue on the generator side.

Every request carries the time GenZ predicts it is issued (the ``timed`` trace
format: operator start + position within the operator's latency). The trace
generator releases requests at those times into a pending queue of
``queue_size`` entries per channel; the head of the queue is offered to
Ramulator each memory cycle (up to ``issue_width`` per cycle, in order, stopping
at the first one the controller rejects). When the queue is full the generator
stalls: later requests enter the queue only once entries leave, so back-pressure
from DRAM delays them past their timestamps.

For every request the driver records, in nanoseconds:

* ``time_ns``     GenZ timestamp (when the generator wants to issue it)
* ``enqueue_ns``  when it entered the pending queue (> ``time_ns`` if the queue was full)
* ``issue_ns``    when Ramulator's memory controller accepted it
* ``complete_ns`` when it completed: data returned for a read, write command
                  issued for a write (Ramulator's controller callbacks)

Channels are simulated independently and in parallel, as in ``run_channels``:
the trace is split with the ``CacheLineInterleave`` channel mapping and each
channel has its own queue and its own single-channel memory system.

Uses ``ramulator._ramulator.StepSimulation``, which lets the caller send single
requests and tick the memory clock. It is not in upstream Ramulator: it comes from
``third_party/patches/ramulator2-step-simulation.patch``, which
``scripts/build_ramulator.sh`` applies.
"""
from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import replace
from typing import Optional

import numpy as np

from .ramulator_runner import (RamulatorConfig, _quiet_worker, build_memory_system, controller_summary,
                               import_ramulator, num_channels)

OUTPUT_HEADER = "# id time_ns op addr enqueue_ns issue_ns complete_ns\n"


def _step_simulation(cfg: RamulatorConfig):
    import_ramulator()
    import ramulator._ramulator as native
    StepSimulation = getattr(native, "StepSimulation", None)
    if StepSimulation is None:
        # A native module cannot be reloaded in a running process, so no automatic rebuild here.
        raise ImportError(f"{native.__file__} was built without third_party/patches/"
                          "ramulator2-step-simulation.patch; run scripts/build_ramulator.sh "
                          "(it applies the patch and rebuilds), then restart Python.")
    mem, tick_ps, peak_bw = build_memory_system(cfg)
    sim = StepSimulation({"frontend": {"impl": "External", "clock_ratio": 1}, "memory_system": mem.to_config()})
    return sim, tick_ps, peak_bw


def simulate_queue(arrive_clk: np.ndarray, addr: np.ndarray, is_write: np.ndarray, cfg: RamulatorConfig,
                   queue_size: int = 64, issue_width: int = 8, max_drain_cycles: int = 10_000_000):
    """Drive one memory system from requests that become ready at ``arrive_clk`` (memory cycles).

    ``queue_size`` <= 0 means unbounded. Each request is one Ramulator transaction, as in
    ``LoadStoreTrace``. Returns ``(enqueue, issue, complete, max_occupancy, sim, tick_ps,
    peak_bw)``, the three arrays in memory cycles and in request order.
    """
    sim, tick_ps, peak_bw = _step_simulation(cfg)
    n = len(addr)
    arr, a, w = arrive_clk.tolist(), addr.tolist(), is_write.tolist()
    enq, iss = [0] * n, [0] * n
    cap = queue_size if queue_size > 0 else n + 1
    q: deque = deque()
    send, tick = sim.send, sim.tick
    i = clk = occ_max = 0
    while i < n or q:
        # generator side: release requests whose timestamp has come, while the queue has room
        while i < n and arr[i] <= clk and len(q) < cap:
            q.append(i)
            enq[i] = clk
            i += 1
        if len(q) > occ_max:
            occ_max = len(q)
        # offer the head of the queue to Ramulator, in order
        k = 0
        while q and k < issue_width:
            j = q[0]
            if not send(a[j], w[j], j):
                break
            iss[j] = clk
            q.popleft()
            k += 1
        # advance the memory clock; skip ahead when idle until the next timestamp
        if not q and i < n and arr[i] > clk + 1:
            tick(arr[i] - clk)
            clk = arr[i]
        else:
            tick(1)
            clk += 1
    # drain: wait for the requests still in the controller to complete
    waited = 0
    while sim.num_completed() < n:
        tick(1)
        waited += 1
        if waited > max_drain_cycles:
            raise RuntimeError(f"{n - sim.num_completed()} requests did not complete")
    tags, done_clk = sim.pop_completions()
    done = np.empty(n, dtype=np.int64)
    done[np.asarray(tags, dtype=np.int64)] = done_clk
    return (np.asarray(enq, dtype=np.int64), np.asarray(iss, dtype=np.int64), done, occ_max,
            sim, tick_ps, peak_bw)


def _format_rows(ids, t_ns, addr, w, enq_ns, iss_ns, done_ns) -> str:
    return "".join(f"{i} {t:.3f} {'W' if wi else 'R'} 0x{ai:x} {e:.3f} {s:.3f} {d:.3f}\n"
                   for i, t, wi, ai, e, s, d in zip(ids.tolist(), t_ns.tolist(), w.tolist(), addr.tolist(),
                                                    enq_ns.tolist(), iss_ns.tolist(), done_ns.tolist()))


def _run_one_channel(job):
    ch, ids, t_ns, addr, intra, w, cfg, queue_size, issue_width, line_bytes, out_path = job
    _, tick_ps, _ = build_memory_system(cfg)
    arrive = np.ceil(t_ns * 1000.0 / tick_ps).astype(np.int64)
    enq, iss, done, occ_max, sim, tick_ps, peak_bw = simulate_queue(arrive, intra, w, cfg, queue_size,
                                                                    issue_width)
    sim.finalize()
    summary = controller_summary(sim.get_stats(), tick_ps, peak_bw)
    ns = tick_ps / 1000.0
    if out_path:
        with open(out_path, "w") as f:
            f.write(OUTPUT_HEADER)
            for lo in range(0, len(ids), 1 << 16):
                s = slice(lo, lo + (1 << 16))
                f.write(_format_rows(ids[s], t_ns[s], addr[s], w[s], enq[s] * ns, iss[s] * ns, done[s] * ns))
    return {
        "channel": ch,
        "requests": len(ids),
        "end_ns": float(done.max()) * ns if len(done) else 0.0,
        "max_queue_occupancy": occ_max,
        # per-request delays in ns, for the aggregate statistics
        "stall_ns": ((enq - arrive) * ns).astype(np.float32),        # generator blocked by a full queue
        "queue_ns": ((iss - arrive) * ns).astype(np.float32),        # timestamp -> accepted by Ramulator
        "mem_ns": ((done - iss) * ns).astype(np.float32),            # accepted -> completed
        "is_write": w,
        "tick_ps": tick_ps,
        "peak_bw_GBps": peak_bw,
        "ramulator": summary,
        "path": out_path,
    }


def _pct(x: np.ndarray) -> dict:
    if not len(x):
        return {"mean": 0.0, "p50": 0.0, "p99": 0.0, "max": 0.0}
    return {"mean": float(x.mean()), "p50": float(np.percentile(x, 50)), "p99": float(np.percentile(x, 99)),
            "max": float(x.max())}


def run_timed(gen, cfg: Optional[RamulatorConfig] = None, queue_size: int = 64, issue_width: Optional[int] = None,
              out_prefix: Optional[str] = None, processes: Optional[int] = None) -> dict:
    """Simulate the GenZ-timed requests of ``gen`` (a ``MemoryTraceGenerator``) with a pending queue.

    ``queue_size``: pending-queue entries per channel on the generator side (<= 0: unbounded).
    ``issue_width``: requests offered to Ramulator per memory cycle (default
    ``cfg.frontend_clock_ratio / cfg.memory_clock_ratio``, the rate of the built-in frontends).
    ``out_prefix``: write the per-request record of channel ``i`` to ``<out_prefix>.ch<i>``
    (columns ``id time_ns op addr enqueue_ns issue_ns complete_ns``; ``id`` is the
    request's line in the ``timed`` trace, ``addr`` its address before channel mapping).
    """
    from concurrent.futures import ProcessPoolExecutor

    cfg = cfg or RamulatorConfig()
    channels = num_channels(cfg)
    issue_width = issue_width or max(1, cfg.frontend_clock_ratio // cfg.memory_clock_ratio)
    line_bytes = gen.cfg.line_bytes
    shift = int(math.log2(line_bytes))

    # split the timed request stream per channel (CacheLineInterleave mapping)
    parts = [[] for _ in range(channels)]
    base = 0
    for op, addr, w, k in gen.iter_requests():
        t = op.start_ns + k * op.latency_ns
        ids = np.arange(base, base + len(addr), dtype=np.int64)
        base += len(addr)
        blk = addr >> shift
        ch = blk % channels
        intra = ((blk // channels) << shift) | (addr & (line_bytes - 1))
        for c in np.unique(ch).tolist():
            m = ch == c
            parts[c].append((ids[m], t[m], addr[m], intra[m], w[m]))

    one = replace(cfg, channels=1)
    jobs = []
    for c, p in enumerate(parts):
        if not p:
            continue
        cols = [np.concatenate(x) for x in zip(*p)]
        jobs.append((c, *cols, one, queue_size, issue_width, line_bytes,
                     f"{out_prefix}.ch{c}" if out_prefix else None))
    parts.clear()

    procs = max(1, processes or min(len(jobs), os.cpu_count() or 1))
    if procs <= 1 or len(jobs) <= 1:
        per = [_run_one_channel(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=procs, initializer=_quiet_worker) as ex:
            per = list(ex.map(_run_one_channel, jobs))

    stall = np.concatenate([r.pop("stall_ns") for r in per])
    queue = np.concatenate([r.pop("queue_ns") for r in per])
    mem = np.concatenate([r.pop("mem_ns") for r in per])
    wr = np.concatenate([r.pop("is_write") for r in per])
    reqs = [r["ramulator"]["read_reqs"] + r["ramulator"]["write_reqs"] for r in per]
    tot = max(1, sum(reqs))
    end_ns = max(r["end_ns"] for r in per)
    return {
        "time_ns": end_ns,                                  # last completion over all channels
        "requests": int(sum(r["requests"] for r in per)),
        "read_reqs": int(sum(r["ramulator"]["read_reqs"] for r in per)),
        "write_reqs": int(sum(r["ramulator"]["write_reqs"] for r in per)),
        "queue_size": queue_size,
        "issue_width": issue_width,
        "tick_ps": per[0]["tick_ps"],
        "peak_bw_GBps": per[0]["peak_bw_GBps"] * channels,
        "max_queue_occupancy": max(r["max_queue_occupancy"] for r in per),
        "stalled_requests": int((stall > 0).sum()),
        "stall_ns": _pct(stall),
        "queue_delay_ns": _pct(queue),
        "read_latency_ns": _pct(mem[~wr]),
        "write_latency_ns": _pct(mem[wr]),
        "total_latency_ns": _pct(queue + mem),
        "row_hit_rate": sum(r["ramulator"]["row_hit_rate"] * n for r, n in zip(per, reqs)) / tot,
        "row_conflict_rate": sum(r["ramulator"]["row_conflict_rate"] * n for r, n in zip(per, reqs)) / tot,
        "channel_end_ns": [r["end_ns"] for r in per],
        "outputs": [r["path"] for r in per if r["path"]],
        "per_channel": per,
    }
