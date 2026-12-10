# GenZ → Ramulator 2 memory traces

Turns a GenZ operator table (`model_df` from `prefill_modeling`, `decode_modeling`
or `chunked_modeling`) into DRAM request traces that Ramulator 2's frontends replay.

See [ANALYSIS.md](ANALYSIS.md) for a bandwidth comparison of ECHELON and Ramulator
(`python -m GenZ.memory_trace.bw_compare`).

## Setup

Ramulator 2 is the `third_party/ramulator2` submodule. GenZ builds it automatically the
first time it is needed, for the Python you run GenZ with. To build it ahead of time:

```bash
git submodule update --init third_party/ramulator2   # if cloned without --recurse-submodules
scripts/build_ramulator.sh
```

This needs cmake 3.14 or newer, g++ 12+ or clang++ 16+, and Python 3.10+ with `pyyaml`.
[README_Ramulator.md](../../README_Ramulator.md) has the details and options
(`GENZ_RAMULATOR_AUTOBUILD`, `RAMULATOR_PYTHON`, `CXX`, `PYTHON`).

## Command line

```bash
# one decode step of Llama-3.1-8B, first layer + classifier, simulated on 64 HBM3 channels
python -m GenZ.memory_trace --phase decode --batch 8 --input-tokens 2048 --layers 1 \
    -o decode.trace --run --dram HBM3 --channels 64

# chunked step: one prefill chunk (1024 cached + 256 new) and two decodes
python -m GenZ.memory_trace --phase chunked --prefill-kv '[[1024,256]]' --decode-kv '[2000,3000]' \
    --layers 1 -o chunk.trace --summary-csv chunk_ops.csv
```

`--help` lists all options (KV layout, activations on/off, address wrap, …).

### DRAM presets (`--dram`)

| Preset | Device | Channels (default) | Peak |
|---|---|---|---|
| `DDR4`, `DDR5`, `HBM2`, `HBM3` | Ramulator's stock presets | 16 | per preset |
| `H100_SXM` | HBM3 `16Gb_8hi`, 5.234 Gb/s/pin (`HBM3_5234Mbps`) | 80 (5 stacks × 16) | 3,350 GB/s |

Ramulator ships HBM3 timings only at 6,400 Mb/s. `HBM3_5234Mbps` is derived from them by
`register_hbm3_rate()`: timings that JEDEC defines in nanoseconds are rescaled to the slower
clock (rounded up), and refresh and other derived timings are recomputed by Ramulator.
80 channels is not a power of two, so `H100_SXM` runs only in the default per-channel
mode (the in-order mode uses Ramulator's `CacheLineInterleave`, which needs a power of two).

## Python

```python
from GenZ import decode_modeling
from GenZ.memory_trace import MemoryTraceGenerator, TraceConfig, RamulatorConfig, run_channels

df = decode_modeling(model="meta-llama/meta-llama-3.1-8b", batch_size=8, input_tokens=2048,
                     Bb=1, system_name="H100_GPU")["model_df"]
gen = MemoryTraceGenerator(df, TraceConfig(layers=1, kv_layout="paged"))
gen.summary()                                  # per-op bytes, request counts, GenZ timing
chans = gen.write_loadstore_channels("decode.trace", channels=64)
res = run_channels(chans, RamulatorConfig(dram="HBM3", channels=64))
print(res["time_ns"], res["row_hit_rate"])
```

## Ramulator as ECHELON's memory model

By default GenZ/ECHELON computes an operator's memory time as
`bytes / offchip_mem_bw / memory_efficiency`. The `memory_engine` switch replaces that
with a Ramulator 2 simulation of the operator's off-chip traffic:

```python
from GenZ import decode_modeling, NPU
from GenZ.memory_trace import RamulatorConfig
from GenZ.memory_trace.ramulator_engine import RamulatorMemoryModel

# On any modeling call (prefill_modeling, decode_modeling, chunked_modeling, spec_*):
out = decode_modeling(model="meta-llama/meta-llama-3.1-8b", batch_size=8, input_tokens=2048,
                      Bb=1, system_name="H100_GPU",
                      memory_engine="ramulator",                  # default: "GenZ" (bytes / BW)
                      ramulator_config={"dram": "H100_SXM"})      # dict, RamulatorConfig or RamulatorMemoryModel

# Or on an NPU object
npu = NPU(flops=989, offchip_mem_bw=3400, memory_engine="ramulator",
          ramulator_config=RamulatorMemoryModel(RamulatorConfig(dram="HBM3", channels=64)))
```

How it works (`ramulator_engine.py`):

* The operator's off-chip tensors, with exactly the bytes ECHELON counts (`Input_a`, `Input_w`,
  `Output`), get separate address regions. Inputs are read and the output written,
  interleaved in proportion, split per channel and simulated; the memory time is the
  slowest channel's. On-chip tensors keep the analytical on-chip time.
* `memory_efficiency` (`system_eff`) is not applied to the memory time: the DRAM model
  supplies its own efficiency. Compute and collective times are unchanged; the operator
  latency is still `max(compute, memory, communication)`.
* Operators over 128 MiB (`sample_bytes`) are scaled down, simulated, and scaled back up:
  within 0.3% of an exact run for a 1 GB weight, 7× faster.
* Results are cached per process by DRAM config and tensor sizes. A first call takes a few
  seconds (one simulation per distinct operator); repeated layers and repeated calls with the
  same shapes cost nothing.
* Not modelled: per-head KV-cache layout, on-chip caches, overlap between operators, and
  offloading (`model_offload`; the offload bandwidth only affects the `GenZ` engine).

Llama-3.1-8B on `H100_GPU`, full step latency:

| Step | `memory_engine="GenZ"` | `"ramulator"` (`H100_SXM`) | Ratio |
|---|---|---|---|
| Decode, batch 8, 2048 context | 4,706 µs | 5,432 µs | 1.15× |
| Prefill, batch 1, 512 tokens | 8,462 µs | 8,475 µs | 1.00× (compute-bound) |
| Chunked: 256 new tokens on 1,024 cached + decodes at 2,000 and 3,000 | 5,038 µs | 5,934 µs | 1.18× |

## Timed replay with a generator-side queue

`--format timed --run` replays every request at its GenZ timestamp instead of as fast as the
DRAM accepts, and reports when each request was issued and completed:

```bash
python -m GenZ.memory_trace --phase decode --batch 8 --input-tokens 2048 --layers 1 \
    --format timed --run --dram H100_SXM --queue-size 64 -o decode.timing
```

* **Queue (trace-generator side).** Each channel has a pending queue of `--queue-size`
  entries (`0`: unbounded). A request enters it at its GenZ timestamp; while the queue is
  full the generator stalls, so later requests enter late (back-pressure).
* **Issue.** Each memory cycle, up to `--issue-width` requests (default:
  `--frontend-clock-ratio`, 8) are offered to Ramulator from the head of the queue, in
  order, stopping at the first one the controller rejects.
* **Completion.** A read completes when its data returns, a write when its write command is
  issued (Ramulator's controller callbacks).
* **Output.** `<output>.ch<i>`, one line per request:
  `id time_ns op addr enqueue_ns issue_ns complete_ns`. `id` is the request's line in the
  `timed` trace; `addr` is the address before channel mapping. `--no-request-log` prints only
  the summary (stall, queue delay and read/write latency: mean, p50, p99, max).
* Channels are simulated independently and in parallel, as in the default loadstore mode.

From Python: `run_timed(gen, RamulatorConfig(dram="H100_SXM"), queue_size=64, out_prefix="decode.timing")`.
It uses `ramulator._ramulator.StepSimulation` (send one request, tick the memory clock,
collect completion cycles), which `third_party/patches/ramulator2-step-simulation.patch` adds
to Ramulator's Python bindings; `scripts/build_ramulator.sh` applies it.

Llama-3.1-8B decode (batch 8, 2048 context, 1 layer), `H100_SXM`, 64-entry queue: DRAM time
502.1 µs (the unpaced loadstore run gives 501.9 µs). The DRAM is slower than GenZ's pacing
(426.4 µs), so the queue stays full: mean queue delay 37 µs, mean read latency 69 ns once issued.

With `--queue-size 256` (same workload) the results barely change, because this decode step is
limited by DRAM bandwidth: a deeper queue moves the waiting from the generator into the queue.

| `--layers` | requests | GenZ time | DRAM time | achieved BW | max occupancy | stalled by a full queue |
|---|---|---|---|---|---|---|
| 1 | 24.3M | 426.4 µs | 502.1 µs | 93% | 256 | 99.0% |
| 2 | 32.2M | 564.5 µs | 664.7 µs | 93% | 256 | 99.3% |
| all (32) | 268.8M | 4,705.7 µs | 5,547.5 µs | 93% | 256 | 99.9% |

Mean queue delay 37.3 µs (p99 74.0 µs) against a 68.7 ns mean read latency once issued. The
per-request logs of the 1-layer run satisfy every queue invariant: each request enters at or after
its timestamp and is issued, then completed, after it enters; entry and issue are in order per
channel; occupancy never exceeds 256; and a request enters late only when the queue was full the
cycle before. The `all` run took 3.6 min and 24 GB of RAM with `--no-request-log`; the 1-layer
per-request logs alone are 1.5 GB.

### Are all layers the same?

For Llama-3.1-8B, yes apart from their addresses: across the 32 decoder layers every operator has the
same bytes, request count (7,886,336 per layer) and GenZ latency (138.04 µs per layer), because GenZ
describes the model as one layer repeated. Each layer has its own weights (436 MB apart) and KV cache
(67.6 MB apart); the activation buffers are shared. In Ramulator the layers also cost the same:
each extra layer adds 162.6 µs of DRAM time, and the 31 extra layers of the `all` run average
162.75 µs.

The classifier is outside the repeated block and is always traced, and here it is the largest
single op (about 288 µs of the 426 µs of a 1-layer run). The summary's `x32 layers -> full model`
scale therefore counts it 32 times. Estimate the full model as
`run(1 layer) + (n_layers - 1) x (run(2 layers) - run(1 layer))`: 502.1 + 31 x 162.6 = 5,543 µs
of DRAM time, against 5,547.5 µs measured with `--layers all`. Models whose layers differ (alternating
local/global attention, dense layers before MoE layers) need `--layers` large enough to cover them.

## KV cache addresses

`kv_address.py` gives the KV cache its addresses; weights always get linear ones, one region per
(layer, operator) in layer order. `--kv-layout` picks the KV layout:

| `--kv-layout` | KV tensor (K or V, per layer) |
|---|---|
| `contiguous` (default) | `[B][Hkv][tokens][D]`, one row of tokens per (sequence, head) |
| `stream` | blocks of `--kv-block-tokens` tokens, `[Hkv][block_tokens][D]` each, placed in read order: a context read walks the region linearly |
| `random` (`paged`) | the same blocks at a random permutation of the physical blocks (`--seed`), as a paged allocator leaves them: a context read jumps every block |

The reads visit blocks in the same order in both block layouts (sequence, logical block, head);
only the placement differs. K and V of a layer share one block table, as in vLLM.

```bash
python -m GenZ.memory_trace --phase decode --batch 8 --input-tokens 2048 --layers 1 \
    --kv-layout random --kv-block-tokens 16 --format timed --run --dram H100_SXM
```

On its own, without GenZ (a K/V read of the context plus the appended token, per layer):

```bash
python -m GenZ.memory_trace.kv_trace --batch 8 --kv-heads 8 --head-dim 128 --tokens 2048 \
    --block-tokens 16 --pattern random -o kv.trace
```

```python
from GenZ.memory_trace import KVBlockConfig, KVCacheAddressGenerator
k = KVCacheAddressGenerator(base=0, batch=8, kv_heads=8, tokens=2049, head_dim=128, bytes_per_elem=2,
                            cfg=KVBlockConfig(block_tokens=16, pattern="random", seed=0))
k.block_table          # (batch, blocks_per_seq) logical -> physical block
k.lines(0, 2048)       # 64 B request addresses of a context read, in read order
```

`contiguous` and `paged` give exactly the same requests as before `kv_address.py` was added
(checked on Llama-3.1-8B, 2 layers, 64.4M values each). A `stream` context read goes from line to
line within each sequence (one jump between sequences, over the block reserved for the
appended token); `random` places every block exactly once, in shuffled order; both carry the same bytes
as `contiguous`.

Effect on the decode step (Llama-3.1-8B, batch 8, 2048 context, 1 layer, `H100_SXM`, timed,
`--queue-size 256`):

| `--kv-layout` | block | DRAM time | row hit / conflict |
|---|---|---|---|
| `contiguous` | — | 502.1 µs | 93.6% / 3.7% |
| `stream` | 16 tokens (32 KiB) | 502.1 µs | 93.6% / 3.7% |
| `random` | 16 tokens (32 KiB) | 500.8 µs | 93.1% / 4.2% |
| `stream` | 1 token (2 KiB) | 502.2 µs | 93.6% / 3.7% |
| `random` | 1 token (2 KiB) | 504.9 µs | 90.3% / 7.0% |

Random placement shows only with small blocks, where row conflicts nearly double, and moves the
step by under 1%: the KV cache is 64 MiB of a 1.45 GiB footprint dominated by weights and the
classifier, and even a 2 KiB block is 32 consecutive lines. The standalone `kv_trace` output, or
longer contexts and larger batches, isolate the KV effect better.

## Trace formats

| `--format`  | Ramulator frontend | line                         | timing                                         |
|-------------|--------------------|------------------------------|------------------------------------------------|
| `loadstore` | `LoadStoreTrace`   | `LD 0x1f40` / `ST 0x1f80`    | none: issued as fast as DRAM accepts           |
| `simpleo3`  | `SimpleO3`         | `<bubbles> <load> [<store>]` | GenZ compute time → non-memory instructions    |
| `timed`     | `External` (via `timed_driver.py`) | `<time_ns> <R\|W> 0x1f40` | GenZ-predicted issue time; `--run` replays it through a generator-side queue |

## Model

* **Address map**: weights (one region per layer and operator), then the KV cache
  (per layer and sequence, K and V, `[B][Hkv][tokens][D]` or blocks placed `stream` / `random`, see above),
  then two activation ping-pong buffers.
* **GEMM**: weight, input and output streams interleaved in proportion.
* **Attention**: `Logit` reads the K cache, `Attend` reads the V cache; the new
  tokens' K/V are written (`--no-kv-writeback` turns that off). Scores stay on chip
  (`--scores-off-chip` sends them through DRAM).
* **Embedding**: a gather of one table row per token (not GenZ's one-hot GEMM).
* **Collectives** (`Sync`): no local DRAM traffic.
* `--layers` picks the decoder layers to simulate: `--layers 1` for a single layer,
  `--layers N` for the first N layers, or `--layers all` for every layer. The default is a single layer.
  It unrolls that many iterations of the decoder `Repeat` block; ops outside it
  (embedding, classifier) are always included. The summary prints `layers traced k of n`,
  and `x<n/k> layers -> full model` when only part of the model is traced.

## Running with several channels

`LoadStoreTrace` is a single in-order issuer: when one channel's queue is full, the whole
stream waits. Over many channels this caps bandwidth well below peak (~42% on 16 HBM3
channels in our test, against 86% on one channel). By default `--run` therefore splits
the trace per channel, the same way `CacheLineInterleave` does, and simulates every
channel independently and in parallel. The DRAM time is that of the slowest channel.
`--in-order` keeps the single stream.

`SimpleO3` is a CPU core (ROB, 2 MB LLC, 16 MSHRs). Its memory-level parallelism is
far below an accelerator's, so use it for compute/memory overlap studies, not peak
bandwidth.

Caveat: `LoadStoreTrace` stops once the last request is *accepted*, so the final queue
contents are not drained (negligible for traces of more than a few thousand requests).

## Future work: GPU on-chip caches (not implemented)

The trace currently sends every access to HBM. It reads each tensor exactly once per
operator, as GenZ counts it. That amounts to a perfect cache *within* an operator and no
cache *between* operators. A GPU's L2 (50 MB on H100) and L1/shared memory (256 KB per SM)
change both: operators reuse data across their boundaries, and tiled kernels re-read data
when it doesn't fit on chip.

| Traffic | Current trace | Real H100 |
|---|---|---|
| GEMM weights | read once | tiles re-read for every block of rows, mostly absorbed by L2; per-layer weights (e.g. 224 MB) are far bigger than L2, so they still come from HBM |
| Activations (decode) | HBM read + write | KB–MB in size: producer write and consumer read both hit L2 |
| Activations (prefill) | HBM read + write | 4–28 MB each: partly hit, depending on what else is in L2 |
| KV cache | read once per op | read once per query block and possibly per query head; hits depend on the attention kernel's loop order |
| KV just written (prefill) | written, then read back from HBM | often still in L2 when `Logit` reads it |

Planned steps:

1. **Generate the stream the L2 sees, not the HBM stream.** Add an `expand_tiles(op)`
   step, called from `op_requests()` when `TraceConfig.tiling` is on, that emits the
   kernel's tile loop:
   - **GEMM:** tile shape (e.g. 128×128×64), tile order (with swizzle), number of SMs
     (132 on H100, which sets how many tiles run at once). Emit input and weight tile
     reads per tile, and the output tile write once accumulation finishes.
   - **Attention:** follow the flash-attention loop. For each query block, read every K/V
     tile; under grouped-query attention, choose whether query heads that share a KV head
     run together (one read) or separately (several reads).
   - **Embedding:** the row lookup stays as it is.
2. **Put an L2 model between the stream and the writers.** A `CacheFilter` stage wrapping
   `iter_requests()`, so every writer (including the per-channel split) gets the filtered
   stream:
   - 50 MB capacity, 128 B lines of four 32 B sectors, ~16-way set-associative, LRU or
     pseudo-LRU replacement.
   - Read hit: drop the request. Miss: send the missing sectors to HBM.
   - Writes go to L2 first; a dirty line becomes an `ST` only when evicted, and all dirty
     lines are written out at the end of the trace.
   - Keep cache state from one operator to the next (this is where activation reuse comes from).
   - Optional: model L2's two halves, with addresses hashed between them.
3. **Match the request size to the HBM model.** L2 misses are 32 B sectors, usually fetched
   in pairs as 64 B. Set `line_bytes` to Ramulator's transfer size for the HBM preset, and
   pass the same value as `interleave_bytes` when splitting per channel.
4. **Make it fast enough.** A pure-Python cache model handles ~1M requests/s, and one
   decode layer is 24M or more. Options:
   - **numba:** compile the per-set LRU loop.
   - **C++ in Ramulator:** a frontend with an L2 in front of the issuers, reusing the cache
     logic in `third_party/ramulator2/src/ramulator/frontend/impl/processor/simpleO3/llc.cpp`, so the
     timing also covers hit latency and miss limits.
   - **Sampling:** simulate a subset of cache sets and scale the result.
5. **Bound it before simulating every line.** Classify whole tensors instead of single
   lines, in `_build()`: an activation or KV slice whose reuse distance (bytes touched
   between its write and its read) is under ~50 MB counts as a hit; weights larger than
   L2 count as misses. This gives upper and lower bounds on HBM traffic before the full
   cache model exists.
6. **Check against real hardware.** Profile the same shapes on an H100 with Nsight
   Compute: L2 hit rate (`lts__t_sector_hit_rate.pct`) and HBM bytes per kernel
   (`dram__bytes_read.sum`, `dram__bytes_write.sum`). Tune tile sizes and the
   replacement policy until the filtered trace's HBM bytes match per operator.

Expected impact:
- **Decode:** HBM traffic barely changes, because weights and the long-context KV cache
  dominate and don't fit in L2. Activation traffic (~1% of bytes) mostly disappears.
- **Prefill and chunked prefill:** this is where it matters. Re-read tiles can multiply
  L2 traffic, and how much of it reaches HBM depends on tile order and L2 capacity.

Suggested order: step 5 first (cheap, gives bounds), then steps 1–2 with numba.
