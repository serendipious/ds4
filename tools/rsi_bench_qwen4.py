#!/usr/bin/env python3
"""Gated RSI benchmark harness for Qwen4-35B / Flash-Next-125B in ds4.

Measures generation tok/s, prefill tok/s, MTP acceptance, and SHA-256 parity
against greedy no-MTP baseline across the 3 standard workloads:
  - code_lru   (novel Python code generation)
  - reason_sys (technical systems prose)
  - edit_code  (verbatim class rewrite + 2 new methods)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

EDIT_CODE_SRC = '''class RateLimiter:
    def __init__(self, rate: float, capacity: int):
        self.rate = rate
        self.capacity = capacity
        self.tokens = float(capacity)
        self.last = 0.0

    def allow(self, now: float, cost: float = 1.0) -> bool:
        elapsed = max(0.0, now - self.last)
        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.rate)
        self.last = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
'''

PROMPTS = {
    "code_lru": "Write a clean, thread-safe Python LRU cache class with O(1) get and put using a doubly linked list and dict. Include type hints.",
    "reason_sys": "Compare lock-free ring buffers vs mutex-guarded queues on Apple Silicon M-series unified memory. Cover cache-line bouncing, memory ordering, and throughput.",
    "edit_code": f"Rewrite this Python class verbatim, adding a `reset(self, now: float) -> None` method and a `remaining(self, now: float) -> float` method without changing existing methods:\n\n```python\n{EDIT_CODE_SRC}```",
}


def run_one(binary: str, model: str, prompt: str, extra: list[str], env_add: dict[str, str], n_tok: int, ctx: int) -> dict:
    env = dict(os.environ)
    env.update(env_add)
    cmd = [
        binary, "-m", model, "--ctx", str(ctx), "--nothink",
        "--temp", "0", "--presence-penalty", "0", "-n", str(n_tok),
        "-p", prompt,
    ] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"ds4 failed (rc={p.returncode}):\n{p.stderr[-800:]}")
    m_gen = re.search(r"generation:\s*([0-9.]+)\s*t/s", p.stderr)
    m_pre = re.search(r"prefill:\s*([0-9.]+)\s*t/s", p.stderr)
    m_mtp = re.search(r"mtp:\s*(.*)", p.stderr)
    out = p.stdout.strip()
    sha = hashlib.sha256(out.encode("utf-8")).hexdigest()[:16]
    return {
        "gen_tps": float(m_gen.group(1)) if m_gen else 0.0,
        "prefill_tps": float(m_pre.group(1)) if m_pre else 0.0,
        "mtp": m_mtp.group(1).strip() if m_mtp else "",
        "sha": sha,
        "preview": out[:120].replace("\n", "\\n"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="/Users/ark/GitHub/ds4/ds4")
    ap.add_argument("--model", default="/Users/ark/GitHub/ds4/gguf/Qwen4-35B-A3B-Q4K-Q8.gguf")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--ngrams-in-ram", action="store_true")
    ap.add_argument("--extra", default="", help="Space-separated extra flags for ds4")
    ap.add_argument("--check-ref", default=None, help="JSON file of reference no-mtp SHAs to assert exact parity")
    ap.add_argument("--save-ref", default=None)
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    extra = []
    if args.mtp:
        extra.append("--mtp")
    if args.ngrams_in_ram:
        extra.append("--ngrams-in-ram")
    if args.extra:
        extra.extend(args.extra.split())

    ref = json.loads(Path(args.check_ref).read_text()) if args.check_ref else None
    results = {}
    speeds = []
    print(f"=== {args.label} ({' '.join(extra) or 'no-mtp'}) ===", flush=True)
    for name, prompt in PROMPTS.items():
        r = run_one(args.binary, args.model, prompt, extra, {}, args.n, args.ctx)
        results[name] = r
        speeds.append(r["gen_tps"])
        parity = ""
        if ref and name in ref:
            parity = " EXACT" if r["sha"] == ref[name]["sha"] else f" DRIFT(want={ref[name]['sha']})"
        print(f"  {name:11s}: {r['gen_tps']:7.2f} t/s  pre={r['prefill_tps']:6.1f}  sha={r['sha']}{parity}  {r['mtp']}", flush=True)
    mean_tps = sum(speeds) / len(speeds)
    print(f"  AGGREGATE  : {mean_tps:7.2f} t/s", flush=True)
    if args.save_ref:
        Path(args.save_ref).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
