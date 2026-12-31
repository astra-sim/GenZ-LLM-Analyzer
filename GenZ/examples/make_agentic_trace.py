"""Generate synthetic agentic-coding traces in the Weka / AIPerf trace format.

Format (one JSON object per session file, as in semianalysisai/cc-traces-weka-*):

    {
      "id": "<uuid>",                 # session / trace id
      "models": ["<model>"],
      "block_size": 64,               # tokens per KV-cache hash block
      "hash_id_scope": "local",       # hash ids are only meaningful within this file
      "system_tokens": 0, "tool_tokens": 0,
      "requests": [
        {"t": 0.0,                    # seconds since session start (recorded send time)
         "type": "s",                 # "n" normal, "s" streaming
         "model": "<model>",
         "in": 14336,                 # input tokens == len(hash_ids) * block_size
         "out": 212,                  # output tokens
         "hash_ids": [0, 1, 2, ...],  # KV block ids; a shared leading run == shared prefix
         "api_time": 3.1,             # recorded service time (s) on the original endpoint
         "think_time": 0.0,           # client-side wait before this request (s)
         "input_types": ["text"],     # "text" = user turn, "tool_result" = machine-paced
         "stop": null},               # previous request's stop reason ("tool_use", ...)
        {"type": "subagent", "agent_id": "sa0", "t": 41.2,
         "requests": [ ...same request schema... ]},
        ...
      ]
    }

A subagent entry is spawned after the parent request that precedes it; the parent's
next request waits until every subagent spawned before it has finished (SPAWN_JOIN).

The synthetic sessions mimic Claude-Code-style agentic coding: a large system/tool
prefix, short user prompts, many tool-call round trips whose context grows by the
previous output plus the tool result, occasional subagent fan-out, and context
compaction when the context approaches the model window. Lengths are drawn from
lognormal distributions; contexts are capped to fit Llama-3.1-8B's 128k window
(the public corpus averages ~219k input tokens/request, beyond this model).

Usage:
    python make_agentic_trace.py --out traces/agentic_coding --sessions 12 --seed 0
"""
import argparse
import json
import math
import os
import uuid

import numpy as np

BLOCK = 64


def lognormal(rng, median, sigma, lo, hi):
    return float(np.clip(rng.lognormal(math.log(median), sigma), lo, hi))


class Session:
    def __init__(self, rng, model, max_ctx):
        self.rng, self.model, self.max_ctx = rng, model, max_ctx
        self.next_id = 0
        self.n_subagents = 0

    def alloc(self, tokens):
        n = max(1, math.ceil(tokens / BLOCK))
        ids = list(range(self.next_id, self.next_id + n))
        self.next_id += n
        return ids

    def api_time(self, new_tokens, out):
        # Nominal service time of the endpoint the trace was "recorded" on.
        return round(0.35 + new_tokens / 20000 + out / 70, 3)

    def request(self, t, ctx, out, think, input_types, stop, new_tokens):
        return {"t": round(t, 3), "type": "s", "model": self.model,
                "in": len(ctx) * BLOCK, "out": int(out), "hash_ids": list(ctx),
                "api_time": self.api_time(new_tokens, out),
                "think_time": round(think, 3), "input_types": input_types, "stop": stop}

    def agent_loop(self, t, ctx, n_steps, first_input, first_think, allow_subagents, keep):
        """One user turn (or one subagent task): a chain of tool-call round trips.

        Returns (entries, t_end, ctx_end). `keep` = leading blocks kept on compaction."""
        rng = self.rng
        entries = []
        pending_new = first_input            # tokens appended before the next request
        think, input_types, stop = first_think, ["text"], None
        for step in range(n_steps):
            last = step == n_steps - 1
            out = lognormal(rng, 450 if last else 160, 0.9, 16, 6000)
            # Context compaction (like Claude Code's auto-compact): before the context
            # would overflow the window, summarise it and restart from prefix + summary.
            if (len(ctx) * BLOCK + pending_new + out) > 0.92 * self.max_ctx:
                summary = 2500
                t += think
                entries.append(self.request(t, ctx, summary, think, ["text"], "compact", 0))
                t += entries[-1]["api_time"]
                ctx = ctx[:keep] + self.alloc(summary)
                think = 0.5
            ctx = ctx + self.alloc(pending_new)
            t += think
            req = self.request(t, ctx, out, think, input_types, stop, pending_new)
            entries.append(req)
            t += req["api_time"]
            if last:
                break
            # Optional subagent fan-out after this request.
            if allow_subagents and rng.random() < 0.07:
                join_t = t
                for _ in range(int(rng.integers(1, 4))):
                    sa_entries, sa_end = self.subagent(t)
                    entries.append(sa_entries)
                    join_t = max(join_t, sa_end)
                t = join_t
            # Next request = previous output + tool result.
            tool_result = lognormal(rng, 900, 1.1, 20, 30000)
            pending_new = out + tool_result
            think = lognormal(rng, 1.5, 0.8, 0.05, 60)   # tool execution time
            input_types, stop = ["tool_result"], "tool_use"
        return entries, t, ctx

    def subagent(self, t):
        rng = self.rng
        agent_id = f"sa{self.n_subagents}"
        self.n_subagents += 1
        # Subagents reuse most of the main system/tool prefix, then get their own task prompt.
        shared = self.ctx_prefix[: int(self.sys_blocks * 0.6)]
        task = lognormal(rng, 1200, 0.6, 200, 6000)
        reqs, t_end, _ = self.agent_loop(t, shared, int(rng.integers(3, 16)), task, 0.0, False, len(shared))
        return {"type": "subagent", "agent_id": agent_id, "t": round(t, 3),
                "requests": reqs}, t_end

    def build(self):
        rng = self.rng
        sys_tokens = lognormal(rng, 14000, 0.15, 8000, 22000)
        sys_ctx = self.alloc(sys_tokens)
        self.sys_blocks = len(sys_ctx)
        self.ctx_prefix = sys_ctx
        ctx, t, requests = list(sys_ctx), 0.0, []
        for turn in range(int(rng.integers(2, 6))):
            user_prompt = lognormal(rng, 250, 1.0, 10, 8000)
            think = 0.0 if turn == 0 else lognormal(rng, 40, 1.0, 3, 900)  # human think time
            steps = int(rng.integers(6, 35))
            entries, t, ctx = self.agent_loop(t, ctx, steps, user_prompt, think, True, self.sys_blocks)
            requests += entries
        return requests


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="traces/agentic_coding")
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="meta-llama/meta-llama-3.1-8b")
    ap.add_argument("--max-ctx", type=int, default=128 * 1024, help="model context window (tokens)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    totals = dict(requests=0, subagents=0, sub_requests=0, in_tok=0, out_tok=0)
    for i in range(args.sessions):
        s = Session(rng, args.model, args.max_ctx)
        reqs = s.build()
        sid = str(uuid.UUID(bytes=rng.bytes(16), version=4))
        trace = {"id": sid, "models": [args.model], "block_size": BLOCK, "hash_id_scope": "local",
                 "system_tokens": 0, "tool_tokens": 0, "requests": reqs}
        with open(os.path.join(args.out, f"{sid}.json"), "w") as f:
            json.dump(trace, f)
        for e in reqs:
            if e.get("type") == "subagent":
                totals["subagents"] += 1
                totals["sub_requests"] += len(e["requests"])
                flat = e["requests"]
            else:
                totals["requests"] += 1
                flat = [e]
            for r in flat:
                totals["in_tok"] += r["in"]
                totals["out_tok"] += r["out"]
    n = totals["requests"] + totals["sub_requests"]
    print(f"Wrote {args.sessions} traces to {args.out}/")
    print(f"  main-agent requests {totals['requests']}, subagents {totals['subagents']} "
          f"({totals['sub_requests']} requests), total {n}")
    print(f"  mean input {totals['in_tok']/n:,.0f} tok/request, mean output {totals['out_tok']/n:,.0f} tok/request")


if __name__ == "__main__":
    main()
