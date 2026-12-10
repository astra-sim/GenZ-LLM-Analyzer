# Ramulator 2 integration in GenZ / ECHELON

This document describes the changes that add [Ramulator 2](https://github.com/CMU-SAFARI/ramulator2)
(cycle-level DRAM simulator, upstream version 2.1) to GenZ/ECHELON. They provide:

1. A **memory trace generator** that turns a GenZ `model_df` into DRAM request traces.
2. A **Ramulator runner** that replays those traces against DRAM presets (DDR4, DDR5, HBM2,
   HBM3, H100 SXM HBM3).
3. A **`memory_engine` switch** that lets GenZ take operator memory time from Ramulator
   instead of `bytes / bandwidth`.

**The default is unchanged.** GenZ uses its original analytical bandwidth model unless you
pass `memory_engine="ramulator"`. Without that argument, latencies match the original code
exactly and no Ramulator simulation runs.

## Top-level attribute: `memory_engine`

`memory_engine` is a new attribute on `NPU` and a new argument on every GenZ modeling entry
point. It selects how operator memory time is computed.

| Value | Memory time of an operator | Notes |
|---|---|---|
| `"GenZ"` (default) | `bytes / offchip_mem_bw / memory_efficiency` | Original behaviour |
| `"ramulator"` | Off-chip tensors simulated in Ramulator 2; on-chip tensors keep GenZ's analytical time | `memory_efficiency` is not applied, since Ramulator already models refresh, row misses and bus turnarounds |

A companion argument, `ramulator_config`, chooses the simulated DRAM. It accepts any of:

- `None`: H100 SXM, with 80 HBM3 channels at 5,234 Mb/s per pin (3,350 GB/s peak)
- a `dict` of `RamulatorConfig` fields, e.g. `{"dram": "HBM3", "channels": 64}`
- a `GenZ.memory_trace.RamulatorConfig`
- a `GenZ.memory_trace.ramulator_engine.RamulatorMemoryModel`, to control `sample_bytes`,
  `line_bytes` or `processes`

### Usage

```python
from GenZ import decode_modeling, prefill_modeling

# Original GenZ bandwidth model (default)
r = decode_modeling(model="meta-llama/meta-llama-3.1-8b", batch_size=8,
                    input_tokens=2048, system_name="H100_GPU")

# Ramulator 2, H100 SXM HBM3
r = decode_modeling(model="meta-llama/meta-llama-3.1-8b", batch_size=8,
                    input_tokens=2048, system_name="H100_GPU",
                    memory_engine="ramulator")

# Ramulator 2, a different DRAM
r = prefill_modeling(model="meta-llama/meta-llama-3.1-8b", batch_size=1,
                     input_tokens=512, system_name="H100_GPU",
                     memory_engine="ramulator",
                     ramulator_config={"dram": "HBM3", "channels": 64})
```

Directly on an `NPU`:

```python
from GenZ.npu import NPU
npu = NPU(..., memory_engine="ramulator", ramulator_config={"dram": "H100_SXM"})
npu.set_memory_engine("GenZ")      # switch back
npu.uses_ramulator()               # -> False
```

The argument is accepted by `prefill_modeling`, `decode_modeling`, `chunked_modeling`, both
speculative-decode functions and `get_inference_system`. When a function receives an existing
`NPU` and `memory_engine=None`, it leaves that NPU's engine as it is.

## Changes to existing GenZ files

| File | Change |
|---|---|
| `.gitmodules`, `third_party/ramulator2/` | Ramulator 2 added as a third-party git submodule (`https://github.com/CMU-SAFARI/ramulator2.git`), `ignore = dirty` |
| `third_party/patches/ramulator2-step-simulation.patch` | GenZ's change to Ramulator, kept outside the submodule: adds `StepSimulation` to its Python bindings |
| `scripts/build_ramulator.sh` | Fetches the submodule, applies `third_party/patches/`, builds it; GenZ runs it automatically on first use |
| `pyproject.toml`, `requirements.txt`, `.gitignore`, `README.md` | `pyyaml` dependency (Ramulator codegen); `GenZ.memory_trace` added to the packages; build logs ignored; build step in the install instructions |
| `GenZ/npu.py` | New constructor arguments `memory_engine='GenZ'` and `ramulator_config=None`; new methods `set_memory_engine()` and `uses_ramulator()`; the Ramulator model is stored as `NPU._memory_model` |
| `GenZ/operator_base.py` | `get_memory_time()`: with the Ramulator engine, the time for `off`-chip tensors comes from `system._memory_model.memory_time(op, system)`. `get_roofline()`: the division by `memory_efficiency` is skipped with the Ramulator engine |
| `GenZ/LLM_inference/utils.py` | `get_inference_system(..., memory_engine=None, ramulator_config=None)` forwards the switch to the `NPU` |
| `GenZ/LLM_inference/llm_prefill.py`, `llm_decode.py`, `llm_chunked.py`, `llm_spec_decode.py` | New `memory_engine=None` and `ramulator_config=None` arguments, forwarded to `get_inference_system` |

## New package: `GenZ/memory_trace/`

| File | Contents |
|---|---|
| `generator.py` | `MemoryTraceGenerator` and `TraceConfig`: unrolls `model_df` (including `Repeat` blocks) into per-operator address streams for weights, the KV cache (see [KV cache addresses](#kv-cache-addresses)) and activations. Writers produce LoadStore, SimpleO3 and timed traces, plus per-channel split traces |
| `kv_address.py` | `KVBlockConfig` and `KVCacheAddressGenerator`: the KV cache as fixed-size blocks, placed in read order (`stream`) or at random (`random`) |
| `kv_trace.py` | Standalone KV-cache trace, without GenZ: `python -m GenZ.memory_trace.kv_trace` |
| `ramulator_runner.py` | `DRAM_PRESETS`, `RamulatorConfig`, `build_memory_system()`, `run_trace()` and `run_channels()`, which simulates channels independently in parallel worker processes. Also registers custom HBM3 data rates, such as `HBM3_5234Mbps` |
| `ramulator_engine.py` | `RamulatorMemoryModel`, the backend of `memory_engine="ramulator"`. Operators larger than `sample_bytes` (128 MiB) are simulated proportionally scaled down and the time scaled back up. Results are cached per process |
| `__main__.py` | Command line: `python -m GenZ.memory_trace --model ... --phase decode --run --dram H100_SXM` |
| `timed_driver.py` | `run_timed()`: replays the `timed` trace at GenZ timestamps through a bounded pending queue on the generator side (`--format timed --run --queue-size N`) and records each request's enqueue, issue and completion time |
| `bw_compare.py` | Compares ECHELON and Ramulator average bandwidth on the same operators |
| `README.md` | Usage of the trace generator and runner, trace formats, and future work on GPU L1/L2 caches |
| `ANALYSIS.md` | ECHELON vs Ramulator bandwidth analysis |

Tests: `tests/test_memory_trace.py` (17 tests, including the switch, the timed queue, layer selection and the KV layouts).

`third_party/patches/ramulator2-step-simulation.patch` adds `StepSimulation` to Ramulator's Python
bindings (`src/ramulator/python/bindings.cpp`): an externally driven simulation (send one request,
tick, collect completion cycles) used by `timed_driver.py`. The submodule stays at upstream; the
build script applies the patch.

### Choosing the layers to simulate

`--layers` sets how many decoder layers are traced. Operators outside the decoder block
(embedding, classifier) are always included.

| Value | Layers traced |
|---|---|
| `--layers 1` (default) | A single layer |
| `--layers N` | The first N layers |
| `--layers all` | Every layer |

```bash
python -m GenZ.memory_trace --phase decode --batch 8 --input-tokens 2048 --layers 2 \
    --format timed --run --dram H100_SXM --queue-size 256
```

From Python, use `TraceConfig(layers=N)`; there the default, `None`, traces every layer.

Llama-3.1-8B decode (batch 8, 2048 context), `H100_SXM`, timed, `--queue-size 256`:

| `--layers` | Requests | GenZ time | DRAM time |
|---|---|---|---|
| 1 | 24.3M | 426.4 µs | 502.1 µs |
| 2 | 32.2M | 564.5 µs | 664.7 µs |
| all (32) | 268.8M | 4,705.7 µs | 5,547.5 µs |

- **Estimating the full model.** The layers of this model cost the same, so two short runs are
  enough: `run(1) + (n_layers - 1) x (run(2) - run(1))` = 502.1 + 31 x 162.6 = 5,543 µs, against
  5,547.5 µs measured. Do not use the summary's `x32 layers -> full model` scale here: it
  counts the classifier 32 times.
- **Cost of `all`.** That run took 3.6 min and 24 GB of RAM with `--no-request-log`.

### KV cache addresses

`--kv-layout` sets where each layer's K and V tensors sit in memory. Weights are always linear.

| `--kv-layout` | Placement |
|---|---|
| `contiguous` (default) | `[B][Hkv][tokens][D]`, one row of tokens per (sequence, head) |
| `stream` | Blocks of `--kv-block-tokens` tokens (default 16), in read order |
| `random` (or `paged`) | The same blocks, randomly permuted (`--seed`), as a paged allocator leaves them |

`stream` and `random` read the blocks in the same order; only their addresses differ. The K and V
of a layer share one block table, as in vLLM.

```bash
python -m GenZ.memory_trace --phase decode --batch 8 --input-tokens 2048 --layers 1 \
    --kv-layout random --kv-block-tokens 16 --seed 0 --format timed --run --dram H100_SXM

# KV cache only, without GenZ
python -m GenZ.memory_trace.kv_trace --batch 8 --kv-heads 8 --head-dim 128 --tokens 2048 \
    --block-tokens 16 --pattern random -o kv.trace
```

Effect on the 1-layer decode step above:

| `--kv-layout` | Block | DRAM time | Row hit / conflict |
|---|---|---|---|
| `contiguous` | n/a | 502.1 µs | 93.6% / 3.7% |
| `stream` | 16 tokens (32 KiB) | 502.1 µs | 93.6% / 3.7% |
| `random` | 16 tokens (32 KiB) | 500.8 µs | 93.1% / 4.2% |
| `stream` | 1 token (2 KiB) | 502.2 µs | 93.6% / 3.7% |
| `random` | 1 token (2 KiB) | 504.9 µs | 90.3% / 7.0% |

Random placement changes this step by under 1%, because the KV cache is only 64 MiB of a 1.45 GiB
footprint.

### DRAM presets

| Preset | Device | Timing | Controller | Default channels |
|---|---|---|---|---|
| `DDR4` | `DDR4_8Gb_x8` | `DDR4_2400R` | GenericDDR | 16 |
| `DDR5` | `DDR5_16Gb_x8` | `DDR5_4800AN` | GenericDDR | 16 |
| `HBM2` | `HBM2_8Gb` | `HBM2_2000Mbps` | HBM12 | 16 |
| `HBM3` | `HBM3_16Gb_8hi` | `HBM3_6400Mbps` | HBM34 | 16 |
| `H100_SXM` | `HBM3_16Gb_8hi` | `HBM3_5234Mbps` | HBM34 | 80 (5 stacks × 16) |

## Setup

Ramulator 2 is a third-party git submodule at `third_party/ramulator2`
(`https://github.com/CMU-SAFARI/ramulator2.git`, pinned to commit `7bead6c`, v2.1.0-54).
It is fetched and built automatically. You need:

- `cmake` 3.14 or newer
- a C++20 compiler: g++ 12 or newer, or clang++ 16 or newer
- Python 3.10 or newer with `pyyaml` (in `requirements.txt`)
- network access on the first build, so CMake can fetch yaml-cpp, fmt and nanobind

**Automatic build.** The first time GenZ needs Ramulator (`memory_engine="ramulator"`,
`python -m GenZ.memory_trace --run`, or `bw_compare`), it runs
`scripts/build_ramulator.sh` for the Python interpreter in use, then imports the result.
The build log is written to `third_party/.build-logs/ramulator2.log`. Later runs reuse the
build. Set `GENZ_RAMULATOR_AUTOBUILD=0` to turn the automatic build off.

**Manual build** (for example, right after cloning):

```bash
git clone --recurse-submodules <repo-url>     # or: git submodule update --init third_party/ramulator2
scripts/build_ramulator.sh                    # does nothing if already built
scripts/build_ramulator.sh --force            # rebuild
```

The script does the following:

1. Fetches the submodule if it is missing.
2. Applies GenZ's patches, `third_party/patches/ramulator2-*.patch` (a patch already applied
   is skipped; one that does not apply stops the build).
3. Picks a compiler: `$CXX` if set, otherwise the first suitable `g++`, `g++-1x`,
   `/opt/rh/gcc-toolset-1x` or `clang++`.
4. Builds the Python bindings for `$PYTHON` (default `python3`) and checks that
   `ramulator._ramulator` imports and has `StepSimulation`. An existing build without the
   patch is therefore rebuilt.

To use a Ramulator build somewhere else, set `RAMULATOR_PYTHON` to its `python/` folder;
the automatic build is then skipped.

The build regenerates some tracked files under `third_party/ramulator2/src/ramulator/dram/impl/`
(formatting only). The submodule is marked `ignore = dirty` in `.gitmodules`, so this does
not show up as a change in GenZ. To restore those files, run
`git -C third_party/ramulator2 checkout .`.

## Results (Llama-3.1-8B, bf16, `H100_GPU`)

Step latency with each engine:

| Phase | GenZ (default) | Ramulator, H100_SXM | Ratio |
|---|---|---|---|
| Decode, batch 8, 2048 context | 4,706 µs | 5,432 µs | 1.15× |
| Prefill, batch 1, 512 tokens | 8,462 µs | 8,475 µs | 1.00× (compute-bound) |
| Chunked | 5,038 µs | 5,934 µs | 1.18× |

- **Bandwidth.** On decode, Ramulator sustains 3,104 GB/s, while ECHELON assumes
  3,657 GB/s. The gap has two causes:
  - **Peak.** ECHELON's `Memory_BW: 3400` is effectively GiB/s, which is about 3.65 TB/s.
  - **Efficiency.** Ramulator reaches about 93% of the 3,350 GB/s peak.
- **Runtime cost.** The first Ramulator call takes 5–7 s. Repeated calls are served from
  the cache in about 0.03 s.
- **Sampling accuracy.** At the default 128 MiB, sampling is within 0.3% of a full
  simulation.

[`GenZ/memory_trace/ANALYSIS.md`](GenZ/memory_trace/ANALYSIS.md) covers the full bandwidth
analysis, including why prefill bandwidth is not directly comparable.

## Limitations

- Every off-chip access goes to DRAM. GPU L1/L2 caches are not modelled; the steps to add
  them are listed as future work in `GenZ/memory_trace/README.md`.
- In the switch, each tensor is one contiguous region; `--layers` and `--kv-layout` apply only
  to the standalone trace generator.
- Operators are simulated one at a time, so overlap between operators is not modelled.
- Channels are simulated independently. Ramulator's single in-order `LoadStoreTrace` issuer
  stalls every channel when one queue is full, which reaches only 41% of peak on 64 channels.
