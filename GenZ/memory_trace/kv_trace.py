"""Standalone KV-cache trace: K/V reads of the context (and the appended tokens) per layer, with
blocks placed by ``kv_address.py`` for streaming or random access.

    python -m GenZ.memory_trace.kv_trace --batch 8 --kv-heads 8 --head-dim 128 --tokens 2048 \\
        --block-tokens 16 --pattern random -o kv.trace
"""
import argparse

import numpy as np

from .kv_address import PATTERNS, KVBlockConfig, KVCacheAddressGenerator, sequential_fraction


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m GenZ.memory_trace.kv_trace",
                                description="Write a LoadStoreTrace of KV-cache reads (and appends) for a "
                                            "streaming or random block placement.")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--bytes-per-elem", type=int, default=2)
    p.add_argument("--tokens", type=int, default=2048, help="cached context per sequence")
    p.add_argument("--append", type=int, default=1, help="new tokens written after the context (decode: 1)")
    p.add_argument("--layers", type=int, default=1, help="layers, each with its own K and V regions")
    p.add_argument("--block-tokens", type=int, default=16, help="tokens per KV block")
    p.add_argument("--pattern", choices=PATTERNS, default="stream")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--line-bytes", type=int, default=64)
    p.add_argument("--base", type=lambda s: int(s, 0), default=0, help="start address of the KV cache")
    p.add_argument("-o", "--output", default="kv.trace")
    a = p.parse_args(argv)

    cfg = KVBlockConfig(a.block_tokens, a.pattern, a.seed)
    rng = np.random.default_rng(a.seed)
    cap = a.tokens + a.append
    base, n_req, rd_lines = a.base, 0, []
    with open(a.output, "w") as f:
        for _ in range(a.layers):
            k = KVCacheAddressGenerator(base, a.batch, a.kv_heads, cap, a.head_dim, a.bytes_per_elem, cfg, rng)
            v = KVCacheAddressGenerator(base + k.nbytes, a.batch, a.kv_heads, cap, a.head_dim, a.bytes_per_elem,
                                        cfg, block_table=k.block_table)
            base += 2 * k.nbytes
            for g in (k, v):
                rd = g.lines(0, a.tokens, a.line_bytes)
                wr = g.lines(a.tokens, cap, a.line_bytes)
                rd_lines.append(rd)
                f.write("".join(f"LD 0x{x:x}\n" for x in rd.tolist()))
                f.write("".join(f"ST 0x{x:x}\n" for x in wr.tolist()))
                n_req += len(rd) + len(wr)
    rd = np.concatenate(rd_lines)
    print(f"wrote {a.output}: {n_req:,} requests ({a.pattern}, {a.layers} layer(s), K and V)")
    print(f"  block              {a.block_tokens} tokens x {a.kv_heads} heads = {k.block_bytes:,} B, "
          f"{k.num_blocks:,} blocks per tensor")
    print(f"  footprint          {(base - a.base) / 2**20:,.1f} MiB")
    print(f"  sequential reads   {sequential_fraction(rd, a.line_bytes):.1%} of consecutive read requests "
          f"go to the next line")


if __name__ == "__main__":
    main()
