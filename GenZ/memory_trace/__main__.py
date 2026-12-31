"""Generate a Ramulator 2 memory trace from a GenZ model run, and optionally simulate it.

Examples::

    # One decode step of Llama-3.1-8B, first layer only, LoadStoreTrace format, run on HBM3
    python -m GenZ.memory_trace --model meta-llama/meta-llama-3.1-8b --phase decode \\
        --batch 8 --input-tokens 2048 --layers 1 -o decode.trace --run

    # Timed replay: GenZ timestamps, 64-entry pending queue per channel on the generator side,
    # per-request issue/completion times written to decode.timing.ch<i>
    python -m GenZ.memory_trace --phase decode --batch 8 --input-tokens 2048 --layers 1 \\
        --format timed --run --dram H100_SXM --queue-size 64 -o decode.timing

    # Prefill, SimpleO3 format (compute time becomes non-memory instructions)
    python -m GenZ.memory_trace --phase prefill --input-tokens 512 --layers 1 \\
        --format simpleo3 -o prefill.o3.trace --run --dram DDR5 --channels 4
"""
import argparse
import json
import os
import sys
import tempfile
import time
import warnings


def _redirect_genz_data_dir():
    """GenZ writes intermediate CSVs under /tmp/genz/data by default; use a private dir."""
    import GenZ.Models.get_language_model as glm
    import GenZ.analyse_model as am
    d = tempfile.mkdtemp(prefix="genz_memtrace_")
    for mod in (glm, am):
        for obj in vars(mod).values():
            defaults = getattr(obj, "__defaults__", None)
            if defaults and any(isinstance(v, str) and v.rstrip("/") == "/tmp/genz/data" for v in defaults):
                obj.__defaults__ = tuple(d if isinstance(v, str) and v.rstrip("/") == "/tmp/genz/data" else v
                                         for v in defaults)


def _model_df(a):
    from GenZ import chunked_modeling, decode_modeling, prefill_modeling
    common = dict(model=a.model, system_name=a.system, bits=a.bits, tensor_parallel=a.tp)
    if a.phase == "prefill":
        out = prefill_modeling(batch_size=a.batch, input_tokens=a.input_tokens, **common)
    elif a.phase == "decode":
        out = decode_modeling(batch_size=a.batch, input_tokens=a.input_tokens, output_tokens=a.output_tokens,
                              Bb=1, **common)
    else:
        out = chunked_modeling(prefill_kv_sizes=[tuple(p) for p in json.loads(a.prefill_kv)],
                               decode_kv_sizes=json.loads(a.decode_kv), **common)
    return out["model_df"], out["Latency"]


def _layers_arg(s: str):
    """``--layers``: a positive layer count, or ``all`` (returned as None: no limit)."""
    if s.strip().lower() == "all":
        return None
    try:
        n = int(s)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"expected a positive number of layers or 'all', got {s!r}")
    return n


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m GenZ.memory_trace", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("GenZ workload")
    g.add_argument("--model", default="meta-llama/meta-llama-3.1-8b")
    g.add_argument("--phase", choices=["prefill", "decode", "chunked"], default="decode")
    g.add_argument("--system", default="H100_GPU", help="GenZ system name (Systems/system_configs.py)")
    g.add_argument("--bits", default="bf16")
    g.add_argument("--batch", type=int, default=1)
    g.add_argument("--input-tokens", type=int, default=1024)
    g.add_argument("--output-tokens", type=int, default=0, help="decode: tokens already generated")
    g.add_argument("--tp", type=int, default=1, help="tensor parallel degree (trace is for one device)")
    g.add_argument("--prefill-kv", default="[[1024, 256]]", help="chunked: JSON [[past_kv, new_tokens], ...]")
    g.add_argument("--decode-kv", default="[2048]", help="chunked: JSON [past_kv, ...] one per decode")
    g.add_argument("--model-df", help="read the operator table from this CSV/pickle instead of running GenZ")

    t = p.add_argument_group("trace")
    t.add_argument("-o", "--output", default="genz.trace")
    t.add_argument("--format", choices=["loadstore", "simpleo3", "timed"], default="loadstore")
    t.add_argument("--layers", type=_layers_arg, default=1, metavar="{N,all}",
                   help="decoder layers to simulate: 1 for a single layer, N for the first N layers, or "
                        "'all' for every layer (default: 1). Embedding and classifier are always included")
    t.add_argument("--line-bytes", type=int, default=64)
    t.add_argument("--max-addr", type=lambda s: int(s, 0), default=None, help="wrap addresses (memory capacity)")
    t.add_argument("--no-activations", action="store_true")
    t.add_argument("--scores-off-chip", action="store_true", help="attention scores go through DRAM")
    t.add_argument("--no-kv-writeback", action="store_true")
    t.add_argument("--kv-layout", choices=["contiguous", "stream", "random", "paged"], default="contiguous",
                   help="KV cache addresses: contiguous [B][Hkv][N][D]; or blocks of --kv-block-tokens placed "
                        "in read order (stream) or at random physical blocks (random; 'paged' is the same). "
                        "Weights are always linear")
    t.add_argument("--kv-block-tokens", type=int, default=16, help="tokens per KV block (stream / random)")
    t.add_argument("--seed", type=int, default=0, help="random KV block placement and embedding rows")
    t.add_argument("--core-ghz", type=float, default=2.0, help="simpleo3: compute ns -> instructions")
    t.add_argument("--summary-csv", help="write the per-operator traffic table here")

    r = p.add_argument_group("Ramulator")
    r.add_argument("--run", action="store_true", help="simulate the trace with Ramulator 2")
    r.add_argument("--dram", default="HBM3", help="DDR4, DDR5, HBM2, HBM3 or H100_SXM (80-channel HBM3 @ 5.23 Gb/s)")
    r.add_argument("--org-preset")
    r.add_argument("--timing-preset")
    r.add_argument("--channels", type=int, default=None, help="default: the --dram preset's (16; 80 for H100_SXM)")
    r.add_argument("--frontend-clock-ratio", type=int, default=8)
    r.add_argument("--ipc", type=int, default=4)
    r.add_argument("--in-order", action="store_true",
                   help="loadstore: one in-order stream over all channels (default: split the trace per "
                        "channel and simulate the channels independently, in parallel)")
    r.add_argument("--queue-size", type=int, default=64,
                   help="timed --run: pending-queue entries per channel on the trace-generator side; requests "
                        "enter at their GenZ timestamp and the generator stalls while the queue is full "
                        "(0: unbounded)")
    r.add_argument("--issue-width", type=int, default=None,
                   help="timed --run: requests offered to Ramulator per memory cycle "
                        "(default: --frontend-clock-ratio)")
    r.add_argument("--no-request-log", action="store_true",
                   help="timed --run: skip the per-request output files, print only the summary")
    a = p.parse_args(argv)

    warnings.filterwarnings("ignore", category=FutureWarning)
    from GenZ.memory_trace import MemoryTraceGenerator, RamulatorConfig, TraceConfig, run_trace
    from GenZ.memory_trace.ramulator_runner import num_channels, run_channels

    genz_ms = None
    if a.model_df:
        import pandas as pd
        df = pd.read_pickle(a.model_df) if a.model_df.endswith((".pkl", ".pickle")) else pd.read_csv(a.model_df)
    else:
        _redirect_genz_data_dir()
        df, genz_ms = _model_df(a)

    cfg = TraceConfig(line_bytes=a.line_bytes, max_addr=a.max_addr, layers=a.layers,
                      include_activations=not a.no_activations, attn_scores_on_chip=not a.scores_off_chip,
                      kv_writeback=not a.no_kv_writeback, kv_layout=a.kv_layout,
                      kv_block_tokens=a.kv_block_tokens, seed=a.seed)
    t0 = time.time()
    gen = MemoryTraceGenerator(df, cfg)
    kw = {"core_ghz": a.core_ghz, "ipc": a.ipc} if a.format == "simpleo3" else {}
    if a.run:
        a.channels = num_channels(RamulatorConfig(dram=a.dram, channels=a.channels))
    split = a.run and a.format == "loadstore" and a.channels > 1 and not a.in_order
    timed_run = a.run and a.format == "timed"
    if timed_run:
        # Nothing to write up front: the requests go straight from the generator into the
        # queue, and the per-request output (which includes the timestamps) is written by the run.
        n = gen.totals()["requests"]
        print(f"timed requests from GenZ ({a.format}), replayed through a {a.queue_size or 'unbounded'}"
              f"-entry queue per channel")
    elif split:
        ch_traces = gen.write_loadstore_channels(a.output, a.channels, a.line_bytes)
        n = sum(c for _, c in ch_traces)
        a.output = f"{a.output}.ch[0-{a.channels - 1}]"
    else:
        n = gen.write(a.output, a.format, **kw)
    tot = gen.totals()
    if not timed_run:
        print(f"wrote {a.output} ({a.format}) in {time.time() - t0:.1f}s")
    if gen.layers_total:
        print(f"  layers traced      {gen.layers_traced} of {gen.layers_total}")
    print(f"  requests           {tot['requests']:,}" + (f"   (num_expected_insts {n:,})" if a.format == "simpleo3" else ""))
    print(f"  read / write       {tot['read_bytes'] / 2**20:,.1f} / {tot['write_bytes'] / 2**20:,.1f} MiB")
    print(f"  footprint          {tot['footprint_bytes'] / 2**30:,.2f} GiB "
          f"(weights {tot['weights_bytes'] / 2**30:.2f}, KV {tot['kv_bytes'] / 2**30:.2f})")
    print(f"  GenZ time (traced) {tot['genz_time_ns'] / 1e3:,.1f} us"
          + (f"   x{tot['scale_factor']:g} layers -> full model" if tot["scale_factor"] != 1 else ""))
    if genz_ms is not None:
        print(f"  GenZ full latency  {genz_ms * 1e3:,.1f} us")
    if a.summary_csv:
        gen.summary().to_csv(a.summary_csv, index=False)
        print(f"  per-op summary     {a.summary_csv}")

    if a.run:
        rc = RamulatorConfig(dram=a.dram, org_preset=a.org_preset, timing_preset=a.timing_preset,
                             channels=a.channels, frontend_clock_ratio=a.frontend_clock_ratio, ipc=a.ipc)
        t0 = time.time()
        if timed_run:
            _report_timed(gen, tot, rc, a, t0)
            return
        if split:
            res = run_channels(ch_traces, rc)
        else:
            res = run_trace(a.output, a.format, rc, num_expected_insts=n if a.format == "simpleo3" else None)
        bw = tot["requests"] * a.line_bytes / res["time_ns"] if res["time_ns"] else 0
        mode = "independent channels" if split else ("in-order stream" if a.format == "loadstore" else "SimpleO3 core")
        print(f"Ramulator ({a.dram} x{a.channels} ch, {mode}) in {time.time() - t0:.1f}s")
        print(f"  DRAM time          {res['time_ns'] / 1e3:,.1f} us  ({res['dram_cycles']:,} cycles @ {res['tick_ps']} ps)")
        print(f"  achieved BW        {bw:,.1f} GB/s of {res['peak_bw_GBps']:,.1f} GB/s peak "
              f"({bw / res['peak_bw_GBps']:.0%})")
        print(f"  avg read latency   {res['avg_read_latency_cycles']:.1f} cycles")
        print(f"  row hit / conflict {res['row_hit_rate']:.1%} / {res['row_conflict_rate']:.1%}")
        if tot["genz_time_ns"]:
            print(f"  DRAM / GenZ time   {res['time_ns'] / tot['genz_time_ns']:.2f}x")


def _report_timed(gen, tot, rc, a, t0):
    from GenZ.memory_trace.timed_driver import run_timed
    res = run_timed(gen, rc, queue_size=a.queue_size, issue_width=a.issue_width,
                    out_prefix=None if a.no_request_log else a.output)
    bw = tot["requests"] * a.line_bytes / res["time_ns"] if res["time_ns"] else 0

    def row(label, d):
        print(f"  {label:<18} mean {d['mean']:9,.1f}  p50 {d['p50']:9,.1f}  p99 {d['p99']:9,.1f}  "
              f"max {d['max']:9,.1f} ns")

    print(f"Ramulator ({a.dram} x{a.channels} ch, timed, queue {a.queue_size or 'unbounded'}/ch, "
          f"issue width {res['issue_width']}) in {time.time() - t0:.1f}s")
    print(f"  DRAM time          {res['time_ns'] / 1e3:,.1f} us  (last completion; {res['tick_ps']} ps/cycle)")
    print(f"  achieved BW        {bw:,.1f} GB/s of {res['peak_bw_GBps']:,.1f} GB/s peak "
          f"({bw / res['peak_bw_GBps']:.0%})")
    print(f"  queue              max occupancy {res['max_queue_occupancy']}, "
          f"{res['stalled_requests']:,} of {res['requests']:,} requests stalled by a full queue "
          f"({res['stalled_requests'] / max(1, res['requests']):.1%})")
    row("generator stall", res["stall_ns"])
    row("queue delay", res["queue_delay_ns"])
    row("read latency", res["read_latency_ns"])
    row("write latency", res["write_latency_ns"])
    row("total latency", res["total_latency_ns"])
    print(f"  row hit / conflict {res['row_hit_rate']:.1%} / {res['row_conflict_rate']:.1%}")
    if tot["genz_time_ns"]:
        print(f"  DRAM / GenZ time   {res['time_ns'] / tot['genz_time_ns']:.2f}x")
    if res["outputs"]:
        print(f"  per-request log    {a.output}.ch[0-{a.channels - 1}]  "
              "(id time_ns op addr enqueue_ns issue_ns complete_ns)")


if __name__ == "__main__":
    main()
