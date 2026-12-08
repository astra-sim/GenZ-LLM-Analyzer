import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from GenZ.memory_trace import MemoryTraceGenerator, TraceConfig
from GenZ.memory_trace.generator import extents_to_lines

MiB = 1 << 20


def _row(name, op, dim, a, w, o, lat=0.001, comp=0.0005):
    return {"Layer Name": name, "Op Type": op, "Dimension": dim, "Latency (msec)": lat,
            "Compute time (msec)": comp, "Input_a (MB)": a / MiB, "Input_w (MB)": w / MiB, "Output (MB)": o / MiB}


def toy_decode_df(layers=2, B=2, Hkv=2, N=64, D=8, bpe=2):
    """A tiny decode step: QKV GEMM, Logit/Attend Pre+Suf over a cached context of N tokens."""
    kv = B * Hkv * N * D * bpe
    rows = [_row("Repeat", "Repeat", layers, 0, 0, 0, 0, 0),
            _row("QKV", "GEMM", [((B, 1, 64), (96, 64), (B, 1, 96))], B * 64 * bpe, 96 * 64 * bpe, B * 96 * bpe),
            _row("Logit Pre", "Logit", ((B, 4, 1, D), (B, Hkv, N, D), (B, 4, 1, N)), 1024, kv, 1024),
            _row("Logit Suf", "Logit", ((B, 4, 1, D), (B, Hkv, 0, D), (B, 4, 1, 0)), 1024, 0, 0),
            _row("Attend Pre", "Attend", ((B, 4, 1, N), (B, Hkv, N, D), (B, 4, 1, D)), 1024, kv, 1024),
            _row("Attend Suf", "Attend", ((B, 4, 1, 0), (B, Hkv, 0, D), (B, 4, 1, D)), 0, 0, 1024),
            _row("End Repeat", "EndRepeat", layers, 0, 0, 0, 0, 0)]
    return pd.DataFrame(rows), kv


def test_unroll_and_layers():
    df, _ = toy_decode_df(layers=4)
    assert len(MemoryTraceGenerator(df).ops) == 4 * 5
    g = MemoryTraceGenerator(df, TraceConfig(layers=1))
    assert len(g.ops) == 5 and g.scale_factor == 4


def test_layers_switch():
    """--layers: 1 (single layer), N (first N), 'all' (every layer); bad values are rejected."""
    import argparse
    from GenZ.memory_trace.__main__ import _layers_arg
    assert _layers_arg("1") == 1 and _layers_arg("3") == 3
    assert _layers_arg("all") is None and _layers_arg("ALL") is None
    for bad in ("0", "-2", "two", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            _layers_arg(bad)
    df, _ = toy_decode_df(layers=4)
    for arg, traced, scale in (("1", 1, 4), ("3", 3, 4 / 3), ("all", 4, 1), ("9", 4, 1)):
        g = MemoryTraceGenerator(df, TraceConfig(layers=_layers_arg(arg)))
        assert (g.layers_total, g.layers_traced, g.scale_factor) == (4, traced, scale)
        assert len(g.ops) == traced * 5
        assert sorted({o.layer for o in g.ops}) == list(range(traced))


def test_kv_read_and_append():
    df, kv = toy_decode_df()
    s = MemoryTraceGenerator(df, TraceConfig(include_activations=False)).summary()
    pre = s[s.name == "Logit Pre"].iloc[0]
    assert pre.read_bytes == kv                         # whole cached context is read
    assert pre.write_bytes == 2 * 2 * 64                # one new token per (batch, head): a 64 B line each
    assert (s[s.name.str.endswith("Suf")].requests == 0).all()


def test_weights_distinct_per_layer_kv_disjoint():
    df, _ = toy_decode_df(layers=2)
    g = MemoryTraceGenerator(df)
    addrs = {}
    for op in g.ops:
        a, w, _ = g.op_requests(op)
        addrs.setdefault((op.layer, op.name), set()).update(a[~w].tolist())
    assert not addrs[(0, "QKV")] & addrs[(1, "QKV")]
    assert not addrs[(0, "Logit Pre")] & addrs[(0, "Attend Pre")]


def test_paged_layout_same_traffic():
    df, _ = toy_decode_df()
    c = MemoryTraceGenerator(df, TraceConfig(kv_layout="contiguous")).totals()
    p = MemoryTraceGenerator(df, TraceConfig(kv_layout="paged", kv_block_tokens=16)).totals()
    assert c["read_bytes"] == p["read_bytes"] and c["write_bytes"] == p["write_bytes"]


def test_kv_address_stream_and_random():
    """Stream places blocks in read order (a linear walk); random permutes them; same bytes either way."""
    from GenZ.memory_trace import KVBlockConfig, KVCacheAddressGenerator
    geom = dict(base=1 << 20, batch=3, kv_heads=2, tokens=100, head_dim=32, bytes_per_elem=2)
    s = KVCacheAddressGenerator(**geom, cfg=KVBlockConfig(16, "stream"))
    r = KVCacheAddressGenerator(**geom, cfg=KVBlockConfig(16, "random", seed=1))
    assert s.blocks_per_seq == 7 and s.tokens == 112 and s.block_bytes == 2 * 16 * 64
    assert (s.block_table.ravel() == np.arange(21)).all()
    assert sorted(r.block_table.ravel().tolist()) == list(range(21))
    assert not (r.block_table.ravel() == np.arange(21)).all()
    ls, lr = s.lines(0, 112), r.lines(0, 112)
    assert (np.diff(ls) == 64).all() and ls[0] == 1 << 20                 # whole cache, one linear walk
    assert sorted(ls.tolist()) == sorted(lr.tolist())                     # same lines, other order
    assert (np.diff(lr) != 64).sum() >= 10                                # jumps between blocks
    blk = (lr - (1 << 20)) // s.block_bytes                               # each block read whole, in turn
    assert (blk.reshape(21, -1) == r.block_table.reshape(21, 1)).all()
    # partial ranges: tokens [5, 20) of sequence 0 only, both heads
    e = s.extents(5, 20, batch=1)
    assert e == [(geom["base"] + 5 * 64, 11 * 64), (geom["base"] + (16 + 5) * 64, 11 * 64),
                 (geom["base"] + s.block_bytes, 4 * 64), (geom["base"] + s.block_bytes + 16 * 64, 4 * 64)]
    with pytest.raises(ValueError):
        KVBlockConfig(16, "zigzag")


@pytest.mark.parametrize("layout", ["stream", "random"])
def test_kv_layouts_in_generator(layout):
    """Block layouts carry the same traffic as contiguous; weights stay linear; K and V share a block table."""
    df, kv = toy_decode_df(layers=2, N=256)
    c = MemoryTraceGenerator(df, TraceConfig(kv_layout="contiguous"))
    g = MemoryTraceGenerator(df, TraceConfig(kv_layout=layout, kv_block_tokens=16))
    assert c.totals()["read_bytes"] == g.totals()["read_bytes"]
    assert c.totals()["write_bytes"] == g.totals()["write_bytes"]
    wq = [g.op_requests(op)[0] for op in g.ops if op.name == "QKV"]
    for a in wq:                                                          # one linear weight region per layer
        assert (np.diff(np.sort(a[a < g.weights_end])) == 64).all()
    pre = next(op for op in g.ops if op.name == "Logit Pre" and op.layer == 0)
    rd = next(st for st in pre.streams if st.name == "K-cache read")
    lines = extents_to_lines(rd.extents, 64)
    assert len(lines) * 64 == kv and lines.min() >= g.weights_end and lines.max() < g.kv_end
    jumps = int((np.diff(lines) != 64).sum())
    if layout == "stream":   # linear within each sequence; B=2 sequences, one jump over the spare
        # block reserved for the appended token
        assert jumps == 2 - 1
    else:
        assert jumps > 10


def test_paged_is_random():
    df, _ = toy_decode_df(layers=2, N=256)
    a = MemoryTraceGenerator(df, TraceConfig(kv_layout="paged", seed=3))
    b = MemoryTraceGenerator(df, TraceConfig(kv_layout="random", seed=3))
    for oa, ob in zip(a.ops, b.ops):
        assert (a.op_requests(oa)[0] == b.op_requests(ob)[0]).all()


def test_writers_formats():
    df, _ = toy_decode_df()
    g = MemoryTraceGenerator(df, TraceConfig(max_addr=1 << 20))
    with tempfile.TemporaryDirectory() as d:
        n = g.write_loadstore(os.path.join(d, "ls"))
        lines = open(os.path.join(d, "ls")).read().splitlines()
        assert len(lines) == n == g.totals()["requests"]
        for ln in lines:
            op, addr = ln.split()
            assert op in ("LD", "ST") and int(addr, 16) % 64 == 0 and int(addr, 16) < (1 << 20)

        insts = g.write_simpleo3(os.path.join(d, "o3"))
        o3 = [ln.split() for ln in open(os.path.join(d, "o3"))]
        assert all(len(t) in (2, 3) and all(x.isdigit() for x in t) for t in o3)
        assert insts == sum(int(t[0]) + 1 for t in o3)
        assert sum(len(t) == 3 for t in o3) == g.totals()["write_bytes"] // 64

        g.write_timed(os.path.join(d, "t"))
        ts = [float(ln.split()[0]) for ln in open(os.path.join(d, "t")) if not ln.startswith("#")]
        assert ts == sorted(ts)


@pytest.fixture(scope="module")
def genz_tmp():
    from GenZ.memory_trace.__main__ import _redirect_genz_data_dir
    _redirect_genz_data_dir()


@pytest.mark.parametrize("phase", ["prefill", "decode", "chunked"])
def test_real_genz_kv_plan(genz_tmp, phase):
    from GenZ import chunked_modeling, decode_modeling, prefill_modeling
    m = "meta-llama/meta-llama-3.1-8b"
    if phase == "prefill":
        df = prefill_modeling(model=m, batch_size=1, input_tokens=256, system_name="H100_GPU")["model_df"]
        new_tok = 256
    elif phase == "decode":
        df = decode_modeling(model=m, batch_size=4, input_tokens=512, Bb=1, system_name="H100_GPU")["model_df"]
        new_tok = 4
    else:
        df = chunked_modeling(model=m, prefill_kv_sizes=[(512, 128)], decode_kv_sizes=[300, 400],
                              system_name="H100_GPU")["model_df"]
        new_tok = 128 + 2
    g = MemoryTraceGenerator(df, TraceConfig(layers=1, include_activations=False))
    s = g.summary()
    attn = s[s.op_type.isin(["Logit", "Attend"])]
    kv_token_bytes = 8 * 128 * 2                       # Hkv * D * bf16
    assert attn.write_bytes.sum() == 2 * new_tok * kv_token_bytes
    w = s[s.op_type == "GEMM"]
    assert (w.read_bytes > 0).all()


def test_ramulator_roundtrip():
    from GenZ.memory_trace import RamulatorConfig, run_trace
    try:
        from GenZ.memory_trace.ramulator_runner import import_ramulator
        import_ramulator()
    except ImportError:
        pytest.skip("Ramulator 2 is not available (scripts/build_ramulator.sh)")
    df, _ = toy_decode_df(layers=2, N=256)
    g = MemoryTraceGenerator(df)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t")
        g.write_loadstore(p)
        r = run_trace(p, "loadstore", RamulatorConfig(dram="DDR4", channels=1))
        assert r["read_reqs"] + r["write_reqs"] == g.totals()["requests"]
        assert r["time_ns"] > 0
        p3 = os.path.join(d, "o3")
        r3 = run_trace(p3, "simpleo3", RamulatorConfig(dram="DDR4", channels=1),
                       num_expected_insts=g.write_simpleo3(p3))
        assert r3["time_ns"] > 0

        from GenZ.memory_trace import run_channels
        chans = g.write_loadstore_channels(os.path.join(d, "s"), 4)
        assert sum(n for _, n in chans) == g.totals()["requests"]
        rc = run_channels(chans, RamulatorConfig(dram="DDR4", channels=4))
        assert rc["read_reqs"] + rc["write_reqs"] == g.totals()["requests"]
        assert rc["time_ns"] == max(rc["channel_time_ns"])


def test_memory_engine_switch(genz_tmp):
    """NPU(memory_engine='ramulator') swaps GenZ's bytes/BW memory time for Ramulator's."""
    try:
        from GenZ.memory_trace.ramulator_runner import import_ramulator
        import_ramulator()
    except ImportError:
        pytest.skip("Ramulator 2 is not available (scripts/build_ramulator.sh)")
    from GenZ import NPU, decode_modeling
    from GenZ.memory_trace.ramulator_engine import RamulatorMemoryModel
    kw = dict(model="gpt-2", batch_size=4, input_tokens=512, Bb=1, system_name="H100_GPU")
    base = decode_modeling(**kw)
    ram = decode_modeling(memory_engine="ramulator", ramulator_config={"dram": "H100_SXM"}, **kw)
    mem_col = "Memory time (msec)"
    assert ram["Latency"] > 0 and (ram["model_df"][mem_col].astype(float) > 0).any()
    # Same bytes; Ramulator's H100 (3.35 TB/s, <100% efficient) is slower than GenZ's ideal 3.65 TB/s.
    assert ram["Latency"] >= base["Latency"] * 0.95
    assert (ram["model_df"]["Input_w (MB)"] == base["model_df"]["Input_w (MB)"]).all()

    # An NPU object carries the switch too, and a model instance can be shared.
    model = RamulatorMemoryModel()
    npu = NPU(flops=989, offchip_mem_bw=3400, memory_engine="ramulator", ramulator_config=model)
    again = decode_modeling(**{**kw, "system_name": npu})
    assert again["Latency"] > 0 and npu.uses_ramulator()

    # Default stays analytical.
    assert not NPU().uses_ramulator()


def _need_step_simulation():
    try:
        from GenZ.memory_trace.ramulator_runner import import_ramulator
        import_ramulator()
        from ramulator._ramulator import StepSimulation  # noqa: F401
    except ImportError:
        pytest.skip("Ramulator 2 with StepSimulation is not available (scripts/build_ramulator.sh)")


def test_timed_queue_backpressure():
    """All requests ready at cycle 0: a bounded generator-side queue stalls, an unbounded one never does."""
    _need_step_simulation()
    from GenZ.memory_trace import RamulatorConfig
    from GenZ.memory_trace.timed_driver import simulate_queue
    n = 2000
    addr = np.arange(n, dtype=np.int64) * 64
    w = np.zeros(n, dtype=bool)
    w[::10] = True
    arrive = np.zeros(n, dtype=np.int64)
    cfg = RamulatorConfig(dram="DDR4", channels=1)
    enq, iss, done, occ, *_ = simulate_queue(arrive, addr, w, cfg, queue_size=8)
    assert occ == 8 and (enq > 0).sum() > n // 2                # generator blocked by the full queue
    assert (enq >= arrive).all() and (iss >= enq).all() and (done >= iss).all()
    assert (np.diff(iss) >= 0).all()                             # in-order issue from the queue head
    enq_u, iss_u, done_u, occ_u, *_ = simulate_queue(arrive, addr, w, cfg, queue_size=0)
    assert occ_u == n and (enq_u == 0).all()
    assert (done_u >= iss_u).all()


def test_timed_run_matches_loadstore():
    _need_step_simulation()
    from GenZ.memory_trace import RamulatorConfig, run_channels, run_timed
    df, _ = toy_decode_df(layers=2, N=256)
    g = MemoryTraceGenerator(df)
    cfg = RamulatorConfig(dram="DDR4", channels=4)
    with tempfile.TemporaryDirectory() as d:
        r = run_timed(g, cfg, queue_size=16, out_prefix=os.path.join(d, "t"), processes=1)
        assert r["requests"] == r["read_reqs"] + r["write_reqs"] == g.totals()["requests"]
        rows = [ln.split() for p in r["outputs"] for ln in open(p) if not ln.startswith("#")]
        assert sorted(int(x[0]) for x in rows) == list(range(g.totals()["requests"]))
        for _, t, op, _, e, s, c in rows:
            assert op in ("R", "W") and float(s) >= float(e) and float(c) >= float(s)
        # GenZ pacing can only make the run longer than the unpaced LoadStore replay, never shorter
        ls = run_channels(g.write_loadstore_channels(os.path.join(d, "s"), 4), cfg)
        assert r["time_ns"] >= 0.9 * ls["time_ns"]
