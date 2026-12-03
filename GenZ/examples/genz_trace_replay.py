"""Replay Weka/AIPerf-style agentic-coding traces through GenZ + aiconfigurator.

Simulates one LLM serving instance (vLLM-like) on an H100 and times every scheduler
iteration with GenZ `chunked_modeling` using the aiconfigurator `profiled-ops` backend.

Serving model
  * Arrivals: fixed schedule like `aiperf --fixed-schedule`. A request is sent at
    session_start + t, but never before its conversation's previous request has
    finished (and, for a parent turn after a subagent fan-out, never before every
    spawned subagent has finished - SPAWN_JOIN). `--think-time-only` instead sends
    each turn `think_time` seconds after its predecessor completes.
  * Sessions (trace files) start `--session-interval` seconds apart.
  * Scheduler: continuous batching with chunked prefill (vLLM V1 style). Each
    iteration every running decode emits one token; the remaining token budget
    (`--max-batched-tokens`) goes to prefills FCFS. At most `--max-seqs` running.
  * KV cache: paged in 64-token blocks keyed by (trace id, hash_id). A new request
    reuses the longest cached prefix of its hash_ids (automatic prefix caching).
    Finished requests' blocks stay cached and are evicted LRU when space is needed.
    Capacity = gpu_mem * `--gpu-mem-util` - weights.

Iteration latency = GenZ chunked_modeling(prefill chunks [(cached, new)], decode
contexts), memoised on bucketed shapes. Pure-decode stretches are advanced several
tokens at a time between events.

Usage:
    python genz_trace_replay.py --traces traces/agentic_coding
    python genz_trace_replay.py --traces traces/agentic_coding --no-prefix-cache
"""
import argparse
import bisect
import glob
import heapq
import json
import math
import os
import time
import warnings
from collections import OrderedDict

import numpy as np

warnings.filterwarnings("ignore")

# GenZ hard-codes /tmp/genz/data for intermediate model CSVs; on this machine that
# directory belongs to another user. Each GenZ call writes one CSV, so a replay
# produces thousands: use a private temp dir that is removed on exit.
import atexit  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

DATA_DIR = tempfile.mkdtemp(prefix="genz_replay_")
atexit.register(shutil.rmtree, DATA_DIR, ignore_errors=True)
import GenZ.Models.get_language_model as glm  # noqa: E402
import GenZ.analyse_model as am  # noqa: E402

for _mod in (glm, am):
    for _obj in vars(_mod).values():
        _d = getattr(_obj, "__defaults__", None)
        if _d and any(isinstance(v, str) and v.rstrip("/") == "/tmp/genz/data" for v in _d):
            _obj.__defaults__ = tuple(
                DATA_DIR if isinstance(v, str) and v.rstrip("/") == "/tmp/genz/data" else v for v in _d)

from aiconfigurator.sdk.common import DatabaseMode  # noqa: E402
from GenZ import chunked_modeling  # noqa: E402
from GenZ.Models import get_configs  # noqa: E402
from GenZ.npu import NPU  # noqa: E402

BLOCK = 64


# --------------------------------------------------------------------------- trace

class Req:
    __slots__ = ("rid", "trace", "conv", "idx", "t", "think", "inp", "out", "hash_ids",
                 "arrival", "admit", "cached", "prefilled", "generated", "first_tok",
                 "finish", "cache_keys", "private_blocks", "kind", "api")

    def __init__(self, rid, trace, conv, idx, r):
        self.rid, self.trace, self.conv, self.idx = rid, trace, conv, idx
        self.t, self.think, self.api = r["t"], r.get("think_time", 0.0), r.get("api_time", 0.0)
        self.inp, self.out, self.hash_ids = r["in"], max(1, r["out"]), r["hash_ids"]
        self.kind = "subagent" if "::sa:" in conv else "main"
        self.arrival = self.admit = self.first_tok = self.finish = None
        self.cached = self.prefilled = self.generated = 0
        self.cache_keys, self.private_blocks = [], 0

    @property
    def prefill_left(self):
        return self.inp - self.cached - self.prefilled

    @property
    def ctx(self):  # tokens currently in this request's KV
        return self.cached + self.prefilled + self.generated


class Conversation:
    """Ordered items of one conversation: Req objects and subagent markers."""

    def __init__(self, cid, start):
        self.cid, self.start, self.items, self.pos = cid, start, [], 0
        self.parent, self.open_children, self.done = None, 0, False


def load_traces(path, session_interval):
    files = sorted(glob.glob(os.path.join(path, "*.json"))) if os.path.isdir(path) else [path]
    convs, reqs = {}, []

    def build(cid, trace_id, entries, start):
        conv = Conversation(cid, start)
        convs[cid] = conv
        for e in entries:
            if e.get("type") == "subagent":
                child = build(f"{cid}::sa:{e['agent_id']}", trace_id, e["requests"], start)
                child.parent = conv
                conv.items.append(child)
            else:
                r = Req(len(reqs), trace_id, cid, len(conv.items), e)
                reqs.append(r)
                conv.items.append(r)
        return conv

    roots = []
    for i, f in enumerate(files):
        d = json.load(open(f))
        assert d.get("block_size", BLOCK) == BLOCK, "only 64-token blocks supported"
        roots.append(build(d["id"], d["id"], d["requests"], i * session_interval))
    return roots, convs, reqs


# --------------------------------------------------------------------- KV / prefix cache

class KVCache:
    def __init__(self, capacity_blocks, enabled=True):
        self.capacity, self.enabled = capacity_blocks, enabled
        self.blocks = OrderedDict()      # key -> refcount (LRU order; refcount 0 = evictable)
        self.private = 0                 # blocks held but not (yet) hashed
        self.hit_tokens = self.lookup_tokens = 0

    def used(self):
        return len(self.blocks) + self.private

    def evictable(self):
        return sum(1 for v in self.blocks.values() if v == 0)

    def match_prefix(self, r):
        if not self.enabled:
            return 0
        n = 0
        for h in r.hash_ids:
            if (r.trace, h) in self.blocks:
                n += 1
            else:
                break
        return min(n, len(r.hash_ids) - 1)   # always recompute at least the last block

    def try_admit(self, r):
        hit = self.match_prefix(r)
        keys = [(r.trace, h) for h in r.hash_ids[:hit]]
        for k in keys:                                   # pin hits so they cannot be evicted
            self.blocks[k] += 1
            self.blocks.move_to_end(k)
        need = (len(r.hash_ids) - hit) + math.ceil(r.out / BLOCK)
        free = self.capacity - self.used()
        if need > free + self.evictable():
            for k in keys:
                self.blocks[k] -= 1
            return False
        self._evict(need - free)
        r.cache_keys = [(r.trace, h) for h in r.hash_ids[:hit]]
        r.private_blocks = need
        self.private += need
        r.cached = hit * BLOCK
        self.hit_tokens += r.cached
        self.lookup_tokens += r.inp
        return True

    def _evict(self, n):
        if n <= 0:
            return
        for k in [k for k, v in self.blocks.items() if v == 0][:n]:
            del self.blocks[k]

    def prefill_done(self, r):
        """Prompt blocks become hashed, shareable cache blocks."""
        new = [(r.trace, h) for h in r.hash_ids[len(r.cache_keys):]]
        for k in new:
            if self.enabled:
                self.blocks[k] = self.blocks.get(k, 0) + 1
                self.blocks.move_to_end(k)
        if self.enabled:
            self.private -= len(new)
            r.private_blocks -= len(new)
            r.cache_keys += new

    def release(self, r):
        for k in r.cache_keys:
            if k in self.blocks:
                self.blocks[k] -= 1
        self.private -= r.private_blocks
        r.private_blocks = 0


# --------------------------------------------------------------------------- GenZ timing

class IterationModel:
    def __init__(self, model, system, bits):
        self.model, self.system, self.bits = model, system, bits
        self.memo, self.calls = {}, 0

    @staticmethod
    def _round(x, q):
        return max(q, int(round(x / q)) * q)

    def latency_s(self, prefills, decode_ctx):
        """prefills: [(cached_ctx, new_tokens)], decode_ctx: [ctx per decoding seq]."""
        pf = tuple(sorted((self._round(c, 1024) if c else 0, self._round(n, 128)) for c, n in prefills))
        if decode_ctx:
            nd, mean = len(decode_ctx), self._round(float(np.mean(decode_ctx)), 2048)
        else:
            nd, mean = 0, 0
        key = (pf, nd, mean)
        if key not in self.memo:
            self.calls += 1
            out = chunked_modeling(model=self.model, prefill_kv_sizes=list(pf),
                                   decode_kv_sizes=[mean] * nd, system_name=self.system,
                                   bits=self.bits, model_offload=True)
            self.memo[key] = out["Latency"] / 1000.0
        return self.memo[key]


# --------------------------------------------------------------------------- simulator

def simulate(args):
    roots, convs, reqs = load_traces(args.traces, args.session_interval)
    cfg = get_configs(args.model)
    kv_bytes_tok = 2 * cfg.num_decoder_layers * cfg.num_key_value_heads * cfg.head_dim * 2  # bf16 K+V

    npu = NPU(compute_engine="profiled-ops", system_name=args.hw, bits=args.bits,
              flops=989, frequency=1830, interchip_link_bw=450)
    npu._runtime_db.database_mode = DatabaseMode[args.db_mode]
    probe = chunked_modeling(model=args.model, prefill_kv_sizes=[(0, 128)], decode_kv_sizes=[],
                             system_name=npu, bits=args.bits, model_profiling=True)[1]
    weights_mb = probe["Total Weights (MB)"].values[0]
    mem_mb = npu.get_off_chip_mem_size()
    kv_cap_tokens = int((mem_mb * args.gpu_mem_util - weights_mb) * 2**20 / kv_bytes_tok)
    cache = KVCache(kv_cap_tokens // BLOCK, enabled=not args.no_prefix_cache)
    timer = IterationModel(args.model, npu, args.bits)

    n_main = sum(r.kind == "main" for r in reqs)
    print(f"Traces: {len(roots)} sessions, {len(reqs)} requests ({n_main} main, {len(reqs)-n_main} subagent)")
    print(f"System: {args.hw} via aiconfigurator {npu._runtime_db.backend} {npu._runtime_db.version} "
          f"[{args.db_mode}], {args.model} {args.bits}")
    print(f"Memory: {mem_mb/1024:.0f} GB x {args.gpu_mem_util} - weights {weights_mb/1024:.1f} GB "
          f"-> KV {kv_cap_tokens:,} tokens ({kv_bytes_tok//1024} KB/token); prefix cache "
          f"{'on' if cache.enabled else 'off'}\n")

    # ---- arrival bookkeeping
    pending = []                         # heap (arrival_time, rid)

    def release_next(conv, now):
        """Advance conversation `conv` after its current item finished at `now`."""
        while conv.pos < len(conv.items):
            item = conv.items[conv.pos]
            if isinstance(item, Conversation):        # spawn subagent, keep going
                conv.open_children += 1
                conv.pos += 1
                release_next(item, now)
                continue
            if conv.open_children:                    # SPAWN_JOIN: wait for subagents
                return
            r = item
            if args.think_time_only:
                first_root = conv.parent is None and conv.pos == 0
                r.arrival = conv.start + r.t if first_root else now + r.think
            else:
                r.arrival = max(conv.start + r.t, now)
            heapq.heappush(pending, (r.arrival, r.rid))
            conv.pos += 1
            return
        conv.done = True
        if conv.parent is not None:
            conv.parent.open_children -= 1
            if conv.parent.open_children == 0:
                release_next(conv.parent, now)

    for c in roots:
        release_next(c, c.start)

    waiting, running = [], []           # FCFS queue, admitted requests
    now, busy, iters = 0.0, 0.0, 0
    finished = 0
    wall = time.time()
    next_report = 0.1

    def finish(r, t):
        nonlocal finished
        r.finish = t
        cache.release(r)
        finished += 1
        release_next(convs[r.conv], t)

    while finished < len(reqs):
        while pending and pending[0][0] <= now + 1e-9:
            waiting.append(reqs[heapq.heappop(pending)[1]])
        # Admit FCFS while capacity allows.
        while waiting and len(running) < args.max_seqs and cache.try_admit(waiting[0]):
            r = waiting.pop(0)
            r.admit = now
            running.append(r)
        if not running:
            if not pending:
                raise RuntimeError("deadlock: request does not fit in KV cache")
            now = pending[0][0]
            continue

        decodes = [r for r in running if r.prefill_left == 0]
        budget = args.max_batched_tokens - len(decodes)
        chunks = []
        for r in running:
            if r.prefill_left > 0 and budget > 0:
                n = min(r.prefill_left, budget)
                chunks.append((r, n))
                budget -= n

        dt = timer.latency_s([(r.cached + r.prefilled, n) for r, n in chunks], [r.ctx for r in decodes])
        steps = 1
        if not chunks:
            # Pure decode: advance several tokens at once until the next event.
            steps = min(min(r.out - r.generated for r in decodes), args.decode_burst)
            if pending:
                steps = min(steps, max(1, int((pending[0][0] - now) / dt)))
            if waiting:
                steps = 1
        now += dt * steps
        busy += dt * steps
        iters += steps

        for r in decodes:
            r.generated += steps
            if r.generated >= r.out:
                finish(r, now)
        for r, n in chunks:
            r.prefilled += n
            if r.prefill_left == 0:
                cache.prefill_done(r)
                r.generated, r.first_tok = 1, now     # last prefill chunk emits token 1
                if r.out <= 1:
                    finish(r, now)
        running = [r for r in running if r.finish is None]

        if finished / len(reqs) >= next_report:
            print(f"  {finished/len(reqs):4.0%}  sim t={now:8.1f}s  running={len(running):3d} "
                  f"waiting={len(waiting):3d}  GenZ calls={timer.calls}  ({time.time()-wall:.0f}s)")
            next_report += 0.1

    return reqs, roots, convs, cache, timer, now, busy, iters


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", default=os.path.join(here, "traces", "agentic_coding"))
    ap.add_argument("--model", default="meta-llama/meta-llama-3.1-8b")
    ap.add_argument("--hw", default="h100_sxm", help="aiconfigurator hardware key")
    ap.add_argument("--bits", default="bf16")
    ap.add_argument("--db-mode", default="HYBRID", choices=["SILICON", "HYBRID", "SOL"])
    ap.add_argument("--session-interval", type=float, default=20.0, help="seconds between session starts")
    ap.add_argument("--think-time-only", action="store_true",
                    help="send each turn think_time after its predecessor finishes (ignore recorded t)")
    ap.add_argument("--max-batched-tokens", type=int, default=8192)
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--gpu-mem-util", type=float, default=0.9)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--decode-burst", type=int, default=32, help="max decode steps advanced per GenZ call")
    ap.add_argument("--out-csv", default=os.path.join(here, "trace_replay_results.csv"))
    args = ap.parse_args()

    reqs, roots, convs, cache, timer, end, busy, iters = simulate(args)

    ttft = np.array([r.first_tok - r.arrival for r in reqs])
    queue = np.array([r.admit - r.arrival for r in reqs])
    e2e = np.array([r.finish - r.arrival for r in reqs])
    tpot = np.array([(r.finish - r.first_tok) / (r.out - 1) for r in reqs if r.out > 1])
    in_tok = sum(r.inp for r in reqs)
    out_tok = sum(r.out for r in reqs)
    computed = sum(r.inp - r.cached for r in reqs)

    # Session makespan vs. the recorded trace duration.
    def last_req(conv):
        rs = [i for i in conv.items if isinstance(i, Req)]
        return rs[-1]
    stretch = []
    for c in roots:
        lr = last_req(c)
        stretch.append((lr.finish - c.start) / max(lr.t + lr.api, 1e-9))

    print(f"\nSimulated {len(reqs)} requests in {end:,.1f} s of serving time "
          f"({iters:,} iterations, {timer.calls} GenZ calls)")
    print(f"GPU busy {busy/end:.0%}; input {in_tok/1e6:,.1f} M tok "
          f"(prefix-cache hit {cache.hit_tokens/max(cache.lookup_tokens,1):.1%}, computed {computed/1e6:,.2f} M); "
          f"output {out_tok/1e3:,.0f} k tok -> {out_tok/end:,.0f} output tok/s")
    print(f"\n{'metric':<12}{'mean':>10}{'p50':>10}{'p90':>10}{'p99':>10}")
    for name, a, unit in [("TTFT", ttft, "s"), ("queue", queue, "s"), ("TPOT", tpot * 1000, "ms"),
                          ("E2E", e2e, "s")]:
        print(f"{name+' ('+unit+')':<12}{a.mean():>10.3f}{pct(a,50):>10.3f}{pct(a,90):>10.3f}{pct(a,99):>10.3f}")
    for kind in ("main", "subagent"):
        k = np.array([r.first_tok - r.arrival for r in reqs if r.kind == kind])
        if len(k):
            print(f"  TTFT {kind:<9} p50 {pct(k,50):.3f} s, p90 {pct(k,90):.3f} s  (n={len(k)})")
    print(f"Session duration vs recorded: median x{np.median(stretch):.2f}, max x{max(stretch):.2f}")

    with open(args.out_csv, "w") as f:
        f.write("rid,trace_id,conversation,kind,turn,t_recorded,arrival,admit,first_token,finish,"
                "in_tokens,cached_tokens,out_tokens,ttft_s,tpot_ms,e2e_s\n")
        for r in reqs:
            tp = (r.finish - r.first_tok) / (r.out - 1) * 1000 if r.out > 1 else 0.0
            f.write(f"{r.rid},{r.trace},{r.conv},{r.kind},{r.idx},{r.t},{r.arrival:.4f},{r.admit:.4f},"
                    f"{r.first_tok:.4f},{r.finish:.4f},{r.inp},{r.cached},{r.out},"
                    f"{r.first_tok-r.arrival:.4f},{tp:.3f},{r.finish-r.arrival:.4f}\n")
    print(f"Per-request results: {args.out_csv}")


if __name__ == "__main__":
    main()
