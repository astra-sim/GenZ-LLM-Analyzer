# Analysis: ECHELON vs Ramulator 2 average memory bandwidth

**Result:** for decode, Ramulator's average bandwidth is **23% lower** than ECHELON's
(2,818 GB/s against 3,657 GB/s), so the step takes 1.30× longer. For prefill, the two
numbers measure different things and should not be compared directly.

## Setup

| | |
|---|---|
| Model | Llama-3.1-8B, bf16 |
| ECHELON system | `H100_GPU` (`Memory_BW: 3400`, `system_eff=1`) |
| Traced operators | decoder layer 0 plus the embedding and output layers (`--layers 1`) |
| Ramulator | HBM3-6400 (`HBM3_16Gb_8hi`), 64 channels, FRFCFS, open row, `RoBaRaCoCh`, peak 3,277 GB/s |
| Replay | LoadStore trace split per channel; channels simulated independently; DRAM time = slowest channel |
| ECHELON bandwidth | bytes (`Input_a + Input_w + Output`) ÷ predicted latency of the same operators |
| Ramulator bandwidth | trace bytes ÷ simulated DRAM time |

Reproduce with:

```bash
python -m GenZ.memory_trace.bw_compare --channels 64 --dram HBM3 --layers 1
```

## Results

| Run | Bytes: ECHELON / trace | ECHELON avg BW | Ramulator avg BW | Ramulator ÷ ECHELON |
|---|---|---|---|---|
| Decode, batch 8, 2048 context | 1,487 / 1,485 MiB | **3,657 GB/s** (426 µs) | **2,818 GB/s** (553 µs) | **0.77×** (time 1.30×) |
| Prefill, batch 1, 512 tokens | 2,789 / 1,635 MiB | 2,218 GB/s (1,318 µs) | 2,614 GB/s (656 µs) | not comparable |

Ramulator row-buffer hit rate: 93.6% (decode), 93.1% (prefill).

## Decode

Both sides move the same bytes, so the gap comes from two sources:

1. **Different peak bandwidth (about 10%).** ECHELON's byte columns are binary megabytes,
   so `Memory_BW: 3400` effectively means 3,400 GiB/s ≈ 3.65 TB/s. The 64-channel HBM3
   model peaks at 3.28 TB/s, and a real H100 SXM is 3.35 TB/s.
2. **Efficiency (about 14%).** ECHELON's decode runs at 100% of its peak, because
   `system_eff=1`. Ramulator reaches 86% of peak, losing the rest to refresh, row misses
   and read/write bus turnarounds.

To match the two, set ECHELON's memory efficiency to about 0.86 and its memory bandwidth
to the DRAM configuration actually simulated.

## Prefill

- **Different times.** ECHELON's 2,218 GB/s is bytes divided by total latency, and that
  latency is mostly compute (6 of 8 operators are compute-bound). The LoadStore replay
  leaves compute out: 656 µs is only the time to move the bytes. A fair comparison needs
  compute in the Ramulator run, through the `simpleo3` or `timed` format, or a driver that
  paces requests.
- **Different bytes.** ECHELON counts 1.15 GB more:
  - It models the embedding as a one-hot GEMM (125 MB of input plus the whole 1 GB
    table), where the trace reads only 2 MB of table rows.
  - It counts the 2 × 16 MB attention score matrices, which the trace keeps on chip
    (flash attention).

## Runs that are not comparable

- **In-order replay, 64 channels: 1,355 GB/s (41% of peak).** Ramulator's `LoadStoreTrace`
  is a single in-order issuer; a full queue on one channel stalls all of them. This
  measures the issuer, not the DRAM (one channel alone reaches 86%).
- **Prefill on 4-channel DDR5 with SimpleO3: 28.5 GB/s (37% of a 76.8 GB/s peak).** A CPU
  core model on a different memory system; its few outstanding misses limit bandwidth.

## Caveats

- Every access is assumed to go to HBM; GPU L2/L1 caches are not modelled (see
  "Future work" in [README.md](README.md)).
- Only layer 0 is traced. The embedding and output layers are a larger share of these
  numbers than of a full 32-layer step.
- `LoadStoreTrace` stops once the last request is accepted, so the final queue contents
  are not drained (negligible at these trace sizes).
