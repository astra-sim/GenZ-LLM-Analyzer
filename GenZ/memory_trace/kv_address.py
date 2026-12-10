"""KV-cache address generator: the KV cache as fixed-size blocks, placed for streaming or random access.

Each KV tensor (K or V) of one layer is stored as blocks of ``block_tokens`` tokens of one
sequence. A block holds those tokens for every KV head, laid out ``[kv_head][token][head_dim]``
(as in vLLM's paged KV cache). A block table maps each sequence's logical blocks to physical
blocks of the tensor's region:

* ``stream``: sequence ``b``'s logical block ``j`` is physical block ``b * blocks_per_seq + j``.
  Reading a context walks the region linearly, block after block.
* ``random``: the physical blocks are a random permutation of the region (``seed``), as a paged
  allocator leaves them after requests come and go. Each block lands at a random place, so a
  context read jumps to a new address every ``block_bytes``.

The order in which a read visits the blocks is the same in both: sequence by sequence, logical
block by logical block, head by head. Only where the blocks sit differs.

Used by ``MemoryTraceGenerator`` (``TraceConfig.kv_layout = "stream" | "random"``), or on its own::

    python -m GenZ.memory_trace.kv_trace --batch 8 --kv-heads 8 --head-dim 128 --tokens 2048 \\
        --block-tokens 16 --pattern random -o kv.trace
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

PATTERNS = ("stream", "random")


@dataclass
class KVBlockConfig:
    block_tokens: int = 16                # tokens per block (vLLM's block_size)
    pattern: str = "stream"               # "stream" or "random" placement of the blocks
    seed: int = 0                         # random placement, when no rng is passed

    def __post_init__(self):
        if self.pattern not in PATTERNS:
            raise ValueError(f"pattern must be one of {PATTERNS}, got {self.pattern!r}")
        if self.block_tokens < 1:
            raise ValueError(f"block_tokens must be >= 1, got {self.block_tokens}")


class KVCacheAddressGenerator:
    """Byte addresses of one KV tensor (K or V) of one layer, stored in blocks.

    ``base``: start of the tensor's region. ``tokens``: capacity per sequence (rounded up to whole
    blocks). ``block_table``: share one between K and V (or across layers) to give them the same
    placement; by default it is made from ``cfg.pattern`` with ``rng`` (or ``cfg.seed``).
    """

    def __init__(self, base: int, batch: int, kv_heads: int, tokens: int, head_dim: int, bytes_per_elem: int,
                 cfg: Optional[KVBlockConfig] = None, rng: Optional[np.random.Generator] = None,
                 block_table: Optional[np.ndarray] = None):
        self.cfg = cfg or KVBlockConfig()
        self.base, self.batch, self.kv_heads, self.head_dim = base, batch, kv_heads, head_dim
        self.tok_bytes = head_dim * bytes_per_elem               # one token of one head
        bt = self.cfg.block_tokens
        self.blocks_per_seq = max(1, math.ceil(tokens / bt))
        self.tokens = self.blocks_per_seq * bt
        self.block_bytes = kv_heads * bt * self.tok_bytes
        self.num_blocks = batch * self.blocks_per_seq
        if block_table is None:
            block_table = self.make_block_table(batch, self.blocks_per_seq, self.cfg.pattern,
                                                rng if rng is not None else np.random.default_rng(self.cfg.seed))
        block_table = np.asarray(block_table, dtype=np.int64)
        if block_table.shape != (batch, self.blocks_per_seq):
            raise ValueError(f"block_table shape {block_table.shape} != {(batch, self.blocks_per_seq)}")
        self.block_table = block_table

    @staticmethod
    def make_block_table(batch: int, blocks_per_seq: int, pattern: str, rng: np.random.Generator) -> np.ndarray:
        """(batch, blocks_per_seq) logical -> physical block numbers."""
        n = batch * blocks_per_seq
        if pattern == "stream":
            phys = np.arange(n, dtype=np.int64)
        elif pattern == "random":
            phys = rng.permutation(n).astype(np.int64)
        else:
            raise ValueError(f"pattern must be one of {PATTERNS}, got {pattern!r}")
        return phys.reshape(batch, blocks_per_seq)

    @property
    def nbytes(self) -> int:
        return self.num_blocks * self.block_bytes

    def block_addr(self, b: int, j: int) -> int:
        """Start address of sequence ``b``'s logical block ``j``."""
        return self.base + int(self.block_table[b, j]) * self.block_bytes

    def extents(self, lo: int, hi: int, batch: Optional[int] = None,
                kv_heads: Optional[int] = None) -> List[Tuple[int, int]]:
        """(addr, nbytes) of tokens ``[lo, hi)`` of the first ``batch`` sequences and ``kv_heads`` heads,
        in read order: sequence, logical block, head."""
        if hi <= lo:
            return []
        if hi > self.tokens:
            raise ValueError(f"token {hi} past the capacity of {self.tokens}")
        B = self.batch if batch is None else batch
        H = self.kv_heads if kv_heads is None else kv_heads
        bt, tb = self.cfg.block_tokens, self.tok_bytes
        ext = []
        for b in range(B):
            for j in range(lo // bt, math.ceil(hi / bt)):
                t0, t1 = max(lo, j * bt), min(hi, (j + 1) * bt)
                start = self.block_addr(b, j) + (t0 - j * bt) * tb
                for h in range(H):
                    ext.append((start + h * bt * tb, (t1 - t0) * tb))
        return ext

    def lines(self, lo: int, hi: int, line_bytes: int = 64, **kw) -> np.ndarray:
        """Line-aligned request addresses covering ``extents(lo, hi)``, in read order."""
        from .generator import extents_to_lines
        return extents_to_lines(self.extents(lo, hi, **kw), line_bytes)


def sequential_fraction(addr: np.ndarray, line_bytes: int) -> float:
    """Fraction of consecutive requests that go to the next line (1.0: a pure stream)."""
    if len(addr) < 2:
        return 1.0
    return float((np.diff(addr) == line_bytes).mean())
