"""Compare ECHELON's average memory bandwidth with Ramulator 2 on the same traced operators.

    python -m GenZ.memory_trace.bw_compare [--dram H100_SXM] [--channels N] [--layers 1]

For each workload: ECHELON's bytes (Input_a + Input_w + Output) over its predicted
latency, against the generated trace's bytes over Ramulator's DRAM time (per-channel
independent LoadStore replay). Results are discussed in ANALYSIS.md.
"""
import argparse
import os
import tempfile
import warnings


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="meta-llama/meta-llama-3.1-8b")
    p.add_argument("--system", default="H100_GPU")
    p.add_argument("--dram", default="HBM3")
    p.add_argument("--channels", type=int, default=None, help="default: the --dram preset's (80 for H100_SXM)")
    p.add_argument("--layers", type=int, default=1)
    a = p.parse_args(argv)

    warnings.filterwarnings("ignore")
    from GenZ.memory_trace.__main__ import _redirect_genz_data_dir
    _redirect_genz_data_dir()
    from GenZ import decode_modeling, prefill_modeling
    from GenZ.memory_trace import MemoryTraceGenerator, RamulatorConfig, TraceConfig, run_channels
    from GenZ.memory_trace.ramulator_runner import num_channels
    a.channels = num_channels(RamulatorConfig(dram=a.dram, channels=a.channels))

    cases = {
        "decode b8 ctx2048": decode_modeling(model=a.model, batch_size=8, input_tokens=2048, Bb=1,
                                             system_name=a.system)["model_df"],
        "prefill b1 512": prefill_modeling(model=a.model, batch_size=1, input_tokens=512,
                                           system_name=a.system)["model_df"],
    }
    print(f"{'workload':<20} {'ECHELON MiB':>12} {'trace MiB':>10} {'ECHELON us':>11} {'ECHELON GB/s':>13} "
          f"{'Ramulator us':>13} {'Ramulator GB/s':>15} {'ratio':>6} {'row hit':>8}")
    for name, df in cases.items():
        g = MemoryTraceGenerator(df, TraceConfig(layers=a.layers))
        s = g.summary()
        sub = df.loc[[r for r, _ in g.unrolled]]
        e_bytes = (sub["Input_a (MB)"] + sub["Input_w (MB)"] + sub["Output (MB)"]).astype(float).sum() * 2**20
        e_ns = sub["Latency (msec)"].astype(float).sum() * 1e6
        t_bytes = int((s.read_bytes + s.write_bytes).sum())
        with tempfile.TemporaryDirectory() as d:
            chans = g.write_loadstore_channels(os.path.join(d, "t"), a.channels)
            r = run_channels(chans, RamulatorConfig(dram=a.dram, channels=a.channels))
        e_bw, r_bw = e_bytes / e_ns, t_bytes / r["time_ns"]
        print(f"{name:<20} {e_bytes / 2**20:>12.1f} {t_bytes / 2**20:>10.1f} {e_ns / 1e3:>11.1f} {e_bw:>13.1f} "
              f"{r['time_ns'] / 1e3:>13.1f} {r_bw:>15.1f} {r_bw / e_bw:>6.2f} {r['row_hit_rate']:>8.1%}")
    print(f"Ramulator: {a.dram} x{a.channels} channels, peak {r['peak_bw_GBps']:.0f} GB/s")


if __name__ == "__main__":
    main()
