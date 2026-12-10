"""Memory trace generation from GenZ operator tables for the Ramulator 2 DRAM simulator.

    from GenZ import decode_modeling
    from GenZ.memory_trace import MemoryTraceGenerator, TraceConfig, run_trace

    out = decode_modeling(model="meta-llama/meta-llama-3.1-8b", batch_size=8,
                          input_tokens=2048, Bb=1, system_name="H100_GPU")
    gen = MemoryTraceGenerator(out["model_df"], TraceConfig(layers=1))
    gen.write_loadstore("decode.trace")
    print(run_trace("decode.trace")["time_ns"])

Command line: ``python -m GenZ.memory_trace --help``.
"""
from .generator import MemoryTraceGenerator, OpAccess, Stream, TraceConfig, generate_trace
from .kv_address import KVBlockConfig, KVCacheAddressGenerator
from .ramulator_runner import DRAM_PRESETS, RamulatorConfig, build_memory_system, run_channels, run_trace
from .timed_driver import run_timed

__all__ = ["MemoryTraceGenerator", "TraceConfig", "OpAccess", "Stream", "generate_trace",
           "KVBlockConfig", "KVCacheAddressGenerator",
           "RamulatorConfig", "DRAM_PRESETS", "build_memory_system", "run_channels", "run_trace", "run_timed"]
