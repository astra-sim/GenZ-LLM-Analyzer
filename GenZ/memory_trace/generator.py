"""Turn a GenZ operator table (``model_df``) into a DRAM request trace for Ramulator 2.

GenZ reports, for every operator, how many bytes it reads (``Input_a``,
``Input_w``) and writes (``Output``) and how long it takes. This module gives
every tensor a physical address, expands each operator into cache-line sized
requests and writes them in the trace formats that Ramulator 2's built-in
frontends read:

* ``loadstore`` -> ``ramulator.frontend.LoadStoreTrace``: ``LD 0x<addr>`` / ``ST 0x<addr>``.
  No timing: requests are issued as fast as the memory system accepts them, so
  the simulated time is the DRAM-bound time of the traffic.
* ``simpleo3``  -> ``ramulator.frontend.SimpleO3``: ``<bubbles> <load> [<store>]``.
  ``bubbles`` (non-memory instructions before the access) is derived from
  GenZ's compute time for the operator, so compute/memory overlap is modelled
  by the out-of-order core.
* ``timed``     -> ``<time_ns> <R|W> 0x<addr>``: each request stamped with the
  time GenZ predicts it is issued (operator start + fraction of its latency),
  for drivers built on Ramulator's ``External`` frontend.

Address map (all regions aligned to ``TraceConfig.align``)::

    [ weights: one region per (layer, operator), linear ] [ KV cache: per layer, per sequence, K and V ]
    [ activation ping-pong buffers ]

Modelling choices (see ``TraceConfig`` to change them):

* Operators inside GenZ ``Repeat`` blocks are unrolled; each layer gets its own
  weights and KV cache. ``layers=k`` keeps only the first ``k`` iterations to
  keep traces small (``scale_factor`` in the summary tells you how to scale).
* GEMMs stream their weight, input activation and output concurrently
  (proportionally interleaved), as a tiled kernel would.
* Attention reads the K (``Logit``) / V (``Attend``) cache from DRAM and, when
  ``kv_writeback`` is on, writes the K/V of the new tokens into the cache.
  Score matrices stay on chip (flash-attention) unless ``attn_scores_on_chip`` is off.
* The embedding lookup is a gather of one table row per token, not GenZ's
  one-hot GEMM.
* ``Sync`` (collective) operators produce no local DRAM traffic.
"""
from __future__ import annotations

import ast
import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .kv_address import KVBlockConfig, KVCacheAddressGenerator

KV_LAYOUTS = ("contiguous", "stream", "random", "paged")

MiB = 1 << 20  # GenZ's "MB" columns are binary megabytes.


@dataclass
class TraceConfig:
    line_bytes: int = 64                 # request size; must match the DRAM's tx bytes in Ramulator
    base_addr: int = 0
    align: int = 4096                    # alignment of every region
    max_addr: Optional[int] = None       # wrap addresses into [base_addr, max_addr) (memory capacity)
    layers: Optional[int] = None         # unroll only the first N iterations of each Repeat block (None: all)
    include_activations: bool = True     # emit activation reads/writes (Input_a / Output)
    attn_scores_on_chip: bool = True     # Logit output / Attend input stay on chip
    kv_writeback: bool = True            # write new tokens' K/V into the cache
    kv_layout: str = "contiguous"        # "contiguous" ([B][Hkv][Ntok][D]); or blocks of kv_block_tokens
                                         # (kv_address.py) placed "stream" (in read order) or "random";
                                         # "paged" = "random"
    kv_block_tokens: int = 16            # tokens per KV block for the "stream" / "random" layouts
    seed: int = 0                        # random KV block placement and embedding rows


@dataclass
class Stream:
    """One tensor access of an operator: a list of byte extents read or written."""
    name: str
    is_write: bool
    extents: List[Tuple[int, int]]       # (start address, nbytes)


@dataclass
class OpAccess:
    index: int                           # position in the unrolled op list
    layer: Optional[int]                 # Repeat iteration, None outside Repeat blocks
    name: str
    op_type: str
    start_ns: float
    latency_ns: float
    compute_ns: float
    streams: List[Stream] = field(default_factory=list)


def _shape_list(dim) -> List[Tuple[int, ...]]:
    """GenZ 'Dimension' -> list of tensor shapes [a, w, out]."""
    if isinstance(dim, str):              # model_df read back from CSV
        try:
            dim = ast.literal_eval(dim)
        except (ValueError, SyntaxError):
            return []
    if isinstance(dim, list) and len(dim) == 1:
        dim = dim[0]
    if isinstance(dim, (list, tuple)) and len(dim) == 3 and all(isinstance(d, (list, tuple)) for d in dim):
        return [tuple(int(x) for x in d) for d in dim]
    return []


def _col(df: pd.DataFrame, prefix: str) -> Optional[str]:
    for c in df.columns:
        if c.startswith(prefix):
            return c
    return None


class _Allocator:
    def __init__(self, base: int, align: int):
        self.cursor = base
        self.align = align

    def alloc(self, nbytes: int) -> int:
        addr = self.cursor
        self.cursor = addr + max(1, math.ceil(nbytes / self.align)) * self.align
        return addr


class _KVSeq:
    """KV cache of one attention 'sequence group' of one layer (K and V share geometry)."""

    def __init__(self, B, Hkv, ntok, D, bpe):
        self.B, self.Hkv, self.ntok, self.D, self.bpe = B, Hkv, ntok, D, bpe
        self.base = {"K": 0, "V": 0}
        self.perm = None

    @property
    def tok_bytes(self) -> int:           # one token of one head
        return self.D * self.bpe

    @property
    def nbytes(self) -> int:
        return self.B * self.Hkv * self.ntok * self.tok_bytes


def extents_to_lines(extents, line_bytes: int) -> np.ndarray:
    """Line-aligned addresses covering byte extents [(start, nbytes), ...]."""
    parts = []
    for start, nbytes in extents:
        first, last = start // line_bytes, (start + nbytes - 1) // line_bytes
        parts.append(np.arange(first, last + 1, dtype=np.int64) * line_bytes)
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def interleave_streams(streams: Sequence["Stream"], line_bytes: int):
    """(addr, is_write, frac) of several streams interleaved in proportion to their length.

    ``frac`` in [0, 1) is each request's position within the operator.
    """
    addrs, writes, keys = [], [], []
    for s in streams:
        lines = extents_to_lines(s.extents, line_bytes)
        n = len(lines)
        if not n:
            continue
        addrs.append(lines)
        writes.append(np.full(n, s.is_write))
        keys.append((np.arange(n) + 0.5) / n)
    if not addrs:
        e = np.empty(0)
        return e.astype(np.int64), e.astype(bool), e
    addr, w, k = np.concatenate(addrs), np.concatenate(writes), np.concatenate(keys)
    order = np.argsort(k, kind="stable")
    return addr[order], w[order], k[order]


def write_channel_traces(requests, prefix: str, channels: int, interleave_bytes: int):
    """Split (addr, is_write) chunks into one ``LoadStoreTrace`` file per channel.

    channel = (addr >> log2(interleave_bytes)) mod channels, with the channel removed
    from the address, as Ramulator's ``CacheLineInterleave`` does for powers of two.
    Returns ``[(path, num_requests), ...]``.
    """
    il = interleave_bytes
    shift = int(math.log2(il))
    paths = [f"{prefix}.ch{i}" for i in range(channels)]
    files = [open(p, "w") for p in paths]
    counts = [0] * channels
    try:
        for addr, w in requests:
            blk = addr >> shift
            ch = blk % channels
            intra = ((blk // channels) << shift) | (addr & (il - 1))
            for c in np.unique(ch).tolist():
                m = ch == c
                counts[c] += int(m.sum())
                files[c].write("".join(f"{'ST' if wi else 'LD'} 0x{ai:x}\n"
                                       for ai, wi in zip(intra[m].tolist(), w[m].tolist())))
    finally:
        for f in files:
            f.close()
    return list(zip(paths, counts))


class MemoryTraceGenerator:
    """Expand a GenZ ``model_df`` into DRAM requests.

    >>> out = decode_modeling(model=..., system_name=...)
    >>> gen = MemoryTraceGenerator(out['model_df'], TraceConfig(layers=1))
    >>> gen.write_loadstore('decode.trace')
    """

    def __init__(self, model_df: pd.DataFrame, config: Optional[TraceConfig] = None):
        self.cfg = config or TraceConfig()
        if self.cfg.kv_layout not in KV_LAYOUTS:
            raise ValueError(f"kv_layout must be one of {KV_LAYOUTS}, got {self.cfg.kv_layout!r}")
        self.df = model_df.reset_index(drop=True)
        self._rng = np.random.default_rng(self.cfg.seed)
        self._cols = {k: _col(self.df, k) for k in
                      ("Input_a", "Input_w", "Output", "Latency", "Compute time")}
        # layers_total: iterations of the outer (decoder) Repeat block, 0 if the model has none;
        # layers_traced: how many of them are unrolled (``TraceConfig.layers``; None = all)
        self.layers_total = self.layers_traced = 0
        self.unrolled, self.scale_factor = self._unroll()
        self.ops: List[OpAccess] = []
        self._build()

    # ------------------------------------------------------------------ unroll
    def _unroll(self):
        """Expand Repeat/EndRepeat into a flat list of (row, layer) pairs."""
        out: List[Tuple[int, Optional[int]]] = []
        scale = 1.0

        def walk(lo, hi, layer, outer):
            nonlocal scale
            i = lo
            while i < hi:
                t = self.df.loc[i, "Op Type"]
                if t == "Repeat":
                    depth, j = 1, i + 1
                    while depth:
                        tj = self.df.loc[j, "Op Type"]
                        depth += (tj == "Repeat") - (tj == "EndRepeat")
                        j += 1
                    n = int(self.df.loc[i, "Dimension"])
                    keep = n if (self.cfg.layers is None or not outer) else min(n, self.cfg.layers)
                    if outer:
                        scale = n / keep
                        self.layers_total, self.layers_traced = n, keep
                    for k in range(keep):
                        walk(i + 1, j - 1, k if outer else layer, False)
                    i = j
                else:
                    out.append((i, layer))
                    i += 1

        walk(0, len(self.df), None, True)
        return out, scale

    # ------------------------------------------------------------------ helpers
    def _bytes(self, row, key) -> int:
        c = self._cols[key]
        return int(round(float(self.df.loc[row, c]) * MiB)) if c else 0

    def _ns(self, row, key) -> float:
        c = self._cols[key]
        return float(self.df.loc[row, c]) * 1e6 if c else 0.0  # msec -> ns

    @staticmethod
    def _attn_kind(op_type: str) -> Optional[str]:
        if "Logit" in op_type:
            return "K"
        if "Attend" in op_type:
            return "V"
        return None

    @staticmethod
    def _group(name: str) -> str:
        g = re.sub(r"\b(Logit|Attend)\b", "", name).strip()
        return "Pre" if g == "Suf" else g

    # ------------------------------------------------------------------ build
    def _attention_plan(self):
        """Pair attention ops into KV sequences and size each one.

        Returns {(layer, group, occurrence): _KVSeq} and per-unrolled-op key/offset info.
        """
        seqs, info = {}, {}
        counters, has_suf = {}, set()
        for idx, (row, layer) in enumerate(self.unrolled):
            name = str(self.df.loc[row, "Layer Name"])
            if self._attn_kind(str(self.df.loc[row, "Op Type"])) and name.endswith("Suf"):
                has_suf.add(layer)
        for idx, (row, layer) in enumerate(self.unrolled):
            op_type, name = str(self.df.loc[row, "Op Type"]), str(self.df.loc[row, "Layer Name"])
            kind = self._attn_kind(op_type)
            shapes = _shape_list(self.df.loc[row, "Dimension"])
            if not kind or len(shapes) != 3 or len(shapes[1]) != 4:
                continue
            q, kv, _ = shapes
            B, Hkv, N, D = kv
            M = q[2]
            w = self._bytes(row, "Input_w")
            bpe = round(w / (B * Hkv * N * D)) if B * Hkv * N * D else 0
            grp, is_suf = self._group(name), name.endswith("Suf")
            ckey = (layer, kind, grp)
            if is_suf:
                occ = counters.get(ckey, 1) - 1
            else:
                occ = counters.get(ckey, 0)
                counters[ckey] = occ + 1
            skey = (layer, grp, occ)
            seq = seqs.get(skey)
            if seq is None:
                seq = seqs[skey] = _KVSeq(B, Hkv, 0, D, bpe)
                seq.prefix, seq.append = 0, 0
            seq.B, seq.Hkv = max(seq.B, B), max(seq.Hkv, Hkv)
            seq.bpe = seq.bpe or bpe
            # Which tokens are new (written into the cache by this step)?
            #  * Suf (decode_modeling): tokens generated in earlier steps, already cached -> none.
            #  * Dec (chunked) and Pre followed by Suf (decode_modeling): N is the cached
            #    context only; the M query tokens are appended after it.
            #  * otherwise (prefill, chunked-prefill Pre): the new tokens are the last M of N.
            if is_suf:
                lo, hi, wr = seq.prefix, seq.prefix + N, None
            else:
                seq.prefix = max(seq.prefix, N)
                lo, hi = 0, N
                if grp == "Dec" or (grp == "Pre" and layer in has_suf):
                    seq.append = max(seq.append, M)
                    wr = ("tail", M)
                else:
                    wr = ("range", max(0, N - M), N)
            seq.ntok = max(seq.ntok, hi)
            info[idx] = [skey, kind, B, Hkv, lo, hi, wr]
        for seq in seqs.values():
            seq.bpe = seq.bpe or 2
            # Capacity: whole KV blocks, and each head's token row a whole number of lines.
            line_unit = self.cfg.line_bytes // math.gcd(self.cfg.line_bytes, seq.tok_bytes)
            bt = self.cfg.kv_block_tokens
            step = line_unit * bt // math.gcd(line_unit, bt)
            seq.used = seq.ntok + seq.append
            seq.ntok = max(step, math.ceil(seq.used / step) * step)
        for v in info.values():
            wr, seq = v[6], seqs[v[0]]
            if wr is None:
                v[6] = (0, 0)
            elif wr[0] == "tail":
                v[6] = (seq.used - wr[1], seq.used)
            else:
                v[6] = wr[1:]
        return seqs, info

    def _kv_extents(self, seq: _KVSeq, kind: str, B: int, Hkv: int, lo: int, hi: int):
        """Byte extents of tokens [lo, hi) of every (batch, head) of one KV tensor."""
        if hi <= lo:
            return []
        tb, base = seq.tok_bytes, seq.base[kind]
        ext = []
        if self.cfg.kv_layout == "contiguous":
            for b in range(B):
                for h in range(Hkv):
                    ext.append((base + ((b * seq.Hkv + h) * seq.ntok + lo) * tb, (hi - lo) * tb))
            return ext
        return seq.kv[kind].extents(lo, hi, batch=B, kv_heads=Hkv)   # blocks: kv_address.py

    def _build(self):
        cfg = self.cfg
        alloc = _Allocator(cfg.base_addr, cfg.align)

        # Weights: one region per (layer, op row).
        weight_addr = {}
        for row, layer in self.unrolled:
            if self._attn_kind(str(self.df.loc[row, "Op Type"])):
                continue
            w = self._bytes(row, "Input_w")
            if w and (layer, row) not in weight_addr:
                weight_addr[(layer, row)] = alloc.alloc(w)
        self.weights_end = alloc.cursor

        # KV cache.
        seqs, attn = self._attention_plan()
        blocks = KVBlockConfig(cfg.kv_block_tokens, "random" if cfg.kv_layout == "paged" else cfg.kv_layout,
                               cfg.seed) if cfg.kv_layout != "contiguous" else None
        for seq in seqs.values():
            if blocks is None:
                seq.base["K"] = alloc.alloc(seq.nbytes)
                seq.base["V"] = alloc.alloc(seq.nbytes)
                continue
            # K and V of a sequence group share one block table, as in vLLM.
            geom = (seq.B, seq.Hkv, seq.ntok, seq.D, seq.bpe)
            k = KVCacheAddressGenerator(0, *geom, blocks, rng=self._rng)
            seq.base["K"] = k.base = alloc.alloc(k.nbytes)
            seq.base["V"] = alloc.alloc(k.nbytes)
            seq.kv = {"K": k, "V": KVCacheAddressGenerator(seq.base["V"], *geom, blocks, block_table=k.block_table)}
        self.kv_end = alloc.cursor

        # Activations: two ping-pong buffers as large as the largest activation.
        act_max = max([max(self._bytes(r, "Input_a"), self._bytes(r, "Output")) for r, _ in self.unrolled] + [1])
        act = [alloc.alloc(act_max), alloc.alloc(act_max)]
        self.footprint = alloc.cursor - cfg.base_addr
        if cfg.max_addr is not None and alloc.cursor > cfg.max_addr:
            warnings.warn(f"Address footprint {self.footprint / 2**30:.2f} GiB exceeds max_addr "
                          f"{(cfg.max_addr - cfg.base_addr) / 2**30:.2f} GiB; addresses will wrap.")
        cur = 0

        t = 0.0
        for idx, (row, layer) in enumerate(self.unrolled):
            op_type, name = str(self.df.loc[row, "Op Type"]), str(self.df.loc[row, "Layer Name"])
            op = OpAccess(idx, layer, name, op_type, t, self._ns(row, "Latency"), self._ns(row, "Compute time"))
            t += op.latency_ns
            self.ops.append(op)
            if "Sync" in op_type:
                continue
            a, w, o = self._bytes(row, "Input_a"), self._bytes(row, "Input_w"), self._bytes(row, "Output")
            kind = self._attn_kind(op_type)

            if kind and idx in attn:
                skey, kind, B, Hkv, lo, hi, (wlo, whi) = attn[idx]
                seq = seqs[skey]
                if cfg.kv_writeback and whi > wlo:
                    op.streams.append(Stream(f"{kind}-cache write", True,
                                             self._kv_extents(seq, kind, B, Hkv, wlo, whi)))
                if hi > lo:
                    op.streams.append(Stream(f"{kind}-cache read", False,
                                             self._kv_extents(seq, kind, B, Hkv, lo, hi)))
                if cfg.include_activations:
                    if kind == "K":   # Logit: Q in, scores out
                        if a:
                            op.streams.append(Stream("act in", False, [(act[cur], a)]))
                        if o and not cfg.attn_scores_on_chip:
                            op.streams.append(Stream("scores out", True, [(act[1 - cur], o)]))
                    else:             # Attend: scores in, context out
                        if a and not cfg.attn_scores_on_chip:
                            op.streams.append(Stream("scores in", False, [(act[1 - cur], a)]))
                        if o:
                            op.streams.append(Stream("act out", True, [(act[1 - cur], o)]))
                            cur = 1 - cur
                continue

            if name == "embeddings":
                shapes = _shape_list(self.df.loc[row, "Dimension"])
                out_shape = shapes[2] if shapes else (1,)
                rows = int(np.prod(out_shape[:-1])) if len(out_shape) > 1 else 1
                row_bytes = max(1, o // max(1, rows))
                n_table_rows = max(1, w // row_bytes)
                base = weight_addr.get((layer, row))
                idxs = self._rng.integers(0, n_table_rows, size=rows)
                if base is not None:
                    op.streams.append(Stream("embedding gather", False, [(base + int(r) * row_bytes, row_bytes) for r in idxs]))
                if o and cfg.include_activations:
                    op.streams.append(Stream("act out", True, [(act[cur], o)]))
                continue

            if w and (layer, row) in weight_addr:
                op.streams.append(Stream("weight", False, [(weight_addr[(layer, row)], w)]))
            if cfg.include_activations:
                if a:
                    op.streams.append(Stream("act in", False, [(act[cur], a)]))
                if o:
                    op.streams.append(Stream("act out", True, [(act[1 - cur], o)]))
                    cur = 1 - cur
        self.total_ns = t

    # ------------------------------------------------------------------ requests
    def _lines(self, extents) -> np.ndarray:
        return extents_to_lines(extents, self.cfg.line_bytes)

    def op_requests(self, op: OpAccess):
        """(addr, is_write, frac) for one operator, streams interleaved in proportion.

        ``frac`` in [0, 1) is the position of the request within the operator.
        """
        addr, w, k = interleave_streams(op.streams, self.cfg.line_bytes)
        cfg = self.cfg
        if cfg.max_addr is not None and len(addr):
            span = cfg.max_addr - cfg.base_addr
            addr = cfg.base_addr + (addr - cfg.base_addr) % span
        return addr, w, k

    def iter_requests(self) -> Iterator[Tuple[OpAccess, np.ndarray, np.ndarray, np.ndarray]]:
        for op in self.ops:
            addr, w, k = self.op_requests(op)
            if len(addr):
                yield op, addr, w, k

    # ------------------------------------------------------------------ writers
    @staticmethod
    def _write_chunks(path, chunks: Iterator[str]):
        with open(path, "w") as f:
            for c in chunks:
                f.write(c)

    def write_loadstore(self, path: str) -> int:
        """Ramulator ``LoadStoreTrace`` format. Returns the number of requests."""
        n = 0

        def gen():
            nonlocal n
            for _, addr, w, _ in self.iter_requests():
                n += len(addr)
                yield "".join(f"{'ST' if wi else 'LD'} 0x{ai:x}\n" for ai, wi in zip(addr.tolist(), w.tolist()))
        self._write_chunks(path, gen())
        return n

    def write_loadstore_channels(self, prefix: str, channels: int, interleave_bytes: Optional[int] = None):
        """One ``LoadStoreTrace`` file per channel: ``<prefix>.ch<i>``.

        Splits the stream exactly as Ramulator's ``CacheLineInterleave`` does
        (channel = (addr >> log2(interleave_bytes)) mod channels; the channel bits
        are removed from the address), so each file can be simulated as a
        single-channel memory system with its own independent issuer. Any channel
        count works (e.g. 80 for H100); for powers of two this equals Ramulator's mapping.
        Returns ``[(path, num_requests), ...]``.
        """
        return write_channel_traces(((addr, w) for _, addr, w, _ in self.iter_requests()),
                                    prefix, channels, interleave_bytes or self.cfg.line_bytes)

    def write_timed(self, path: str) -> int:
        """``<time_ns> <R|W> 0x<addr>`` with GenZ-predicted issue times."""
        n = 0

        def gen():
            nonlocal n
            yield "# time_ns op addr  (GenZ-paced; generated by GenZ.memory_trace)\n"
            for op, addr, w, k in self.iter_requests():
                n += len(addr)
                ts = op.start_ns + k * op.latency_ns
                yield "".join(f"{ti:.3f} {'W' if wi else 'R'} 0x{ai:x}\n"
                              for ti, ai, wi in zip(ts.tolist(), addr.tolist(), w.tolist()))
        self._write_chunks(path, gen())
        return n

    def write_simpleo3(self, path: str, core_ghz: float = 2.0, ipc: int = 4,
                       max_bubbles: int = 100000) -> int:
        """Ramulator ``SimpleO3`` format ``<bubbles> <load> [<store>]`` (decimal addresses).

        Each load carries the non-memory instructions GenZ's compute time implies
        (``compute_ns * core_ghz * ipc`` spread over the operator's loads). Stores are
        attached to loads in order; stores left over at the end of an operator are
        carried into the next one, and any left at the end of the trace get a load of
        their own address. Returns the number of instructions (loads + bubbles), the
        value to pass as ``num_expected_insts``.
        """
        insts = 0
        carry = np.empty(0, dtype=np.int64)

        def fmt(b, l, s):
            return "".join(f"{bi} {li} {si}\n" if si >= 0 else f"{bi} {li}\n"
                           for bi, li, si in zip(b.tolist(), l.tolist(), s.tolist()))

        def gen():
            nonlocal insts, carry
            for op, addr, w, _ in self.iter_requests():
                loads, stores = addr[~w], np.concatenate([carry, addr[w]])
                nl = len(loads)
                if nl == 0:
                    carry = stores
                    continue
                paired = np.full(nl, -1, dtype=np.int64)
                m = min(nl, len(stores))
                paired[:m] = stores[:m]
                carry = stores[m:]
                total = op.compute_ns * core_ghz * ipc
                cum = np.floor(np.arange(1, nl + 1) * total / nl)
                bub = np.minimum(np.diff(np.concatenate([[0], cum])).astype(np.int64), max_bubbles)
                insts += int(bub.sum()) + nl
                yield fmt(bub, loads, paired)
            if len(carry):
                insts += len(carry)
                yield fmt(np.zeros(len(carry), dtype=np.int64), carry, carry)
        self._write_chunks(path, gen())
        return insts

    def write(self, path: str, fmt: str = "loadstore", **kw) -> int:
        return {"loadstore": self.write_loadstore, "timed": self.write_timed,
                "simpleo3": self.write_simpleo3}[fmt](path, **kw)

    # ------------------------------------------------------------------ summary
    def summary(self) -> pd.DataFrame:
        """Per-operator traffic, address ranges and GenZ timing."""
        L = self.cfg.line_bytes
        rows = []
        for op in self.ops:
            rd = sum(len(self._lines(s.extents)) for s in op.streams if not s.is_write)
            wr = sum(len(self._lines(s.extents)) for s in op.streams if s.is_write)
            rows.append({"idx": op.index, "layer": op.layer, "name": op.name, "op_type": op.op_type,
                         "read_bytes": rd * L, "write_bytes": wr * L, "requests": rd + wr,
                         "start_ns": op.start_ns, "latency_ns": op.latency_ns, "compute_ns": op.compute_ns,
                         "streams": ", ".join(s.name for s in op.streams)})
        return pd.DataFrame(rows)

    def totals(self) -> dict:
        s = self.summary()
        return {"requests": int(s["requests"].sum()), "read_bytes": int(s["read_bytes"].sum()),
                "write_bytes": int(s["write_bytes"].sum()), "genz_time_ns": self.total_ns,
                "footprint_bytes": self.footprint,
                "weights_bytes": self.weights_end - self.cfg.base_addr,
                "kv_bytes": self.kv_end - self.weights_end, "scale_factor": self.scale_factor}


def generate_trace(model_df: pd.DataFrame, path: str, fmt: str = "loadstore",
                   config: Optional[TraceConfig] = None, **writer_kw) -> MemoryTraceGenerator:
    """One-call helper: build the generator and write ``path``."""
    gen = MemoryTraceGenerator(model_df, config)
    gen.n_written = gen.write(path, fmt, **writer_kw)
    return gen
