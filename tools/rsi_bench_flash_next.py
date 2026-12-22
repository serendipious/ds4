#!/usr/bin/env python3
"""3-prompt RSI benchmark harness for Flash-Next 125B Dual-Tier in DS4.

Matches the exact 3 standard prompts used for MTPLX and DS4 Qwen4-35B:
  1. code_lru   - novel Python LRU cache implementation
  2. reason_sys - concise systems reasoning on cache-oblivious B-trees
  3. edit_code  - realistic Python code edit with high prompt-copy overlap

Measures prefill t/s, generation t/s, 3-prompt aggregate, and peak RSS (GiB).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROMPTS = [
    (
        "code_lru",
        "Write a concise Python LRU cache class with O(1) get and put using a doubly linked list and dict. Code only.",
    ),
    (
        "reason_sys",
        "Explain in 5 concise bullet points why cache-oblivious B-trees improve memory hierarchy utilization compared to standard B-trees.",
    ),
    (
        "edit_code",
        "Here is a Python class:\n```python\nclass RateLimiter:\n    def __init__(self, max_requests: int, window_seconds: float):\n        self.max_requests = max_requests\n        self.window_seconds = window_seconds\n        self.requests = {}\n\n    def allow(self, user_id: str, now: float) -> bool:\n        bucket = self.requests.setdefault(user_id, [])\n        cutoff = now - self.window_seconds\n        bucket[:] = [t for t in bucket if t > cutoff]\n        if len(bucket) >= self.max_requests:\n            return False\n        bucket.append(now)\n        return True\n```\nRewrite this exact class unchanged except: (1) use collections.deque for O(1) pops from the left, and (2) add a `remaining(self, user_id: str, now: float) -> int` method. Output only the updated Python code.",
    ),
]


def run_one(ds4_bin: str, model: str, prompt: str, extra_args: list[str], env: dict[str, str]):
    cmd = [
        "/usr/bin/time", "-l",
        ds4_bin, "-m", model,
        "--metal", "--nothink", "--ctx", "2048", "--prefill-chunk", "512",
        "--temp", "0", "--presence-penalty", "0", "-n", "128",
        *extra_args,
        "-p", prompt,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"ds4 failed (rc={proc.returncode}):\n{proc.stderr[-1000:]}")
    out = proc.stdout.strip()
    err = proc.stderr
    m = re.search(r"prefill:\s+([0-9.]+)\s+t/s,\s+generation:\s+([0-9.]+)\s+t/s", err)
    prefill_tps = float(m.group(1)) if m else 0.0
    gen_tps = float(m.group(2)) if m else 0.0
    mrss = re.search(r"(\d+)\s+maximum resident set size", err)
    rss_gib = int(mrss.group(1)) / (1024**3) if mrss else 0.0
    mhit = re.search(r"hot_hit=([0-9.]+)%", err)
    hit_pct = float(mhit.group(1)) if mhit else -1.0
    return {
        "prefill_tps": prefill_tps,
        "gen_tps": gen_tps,
        "rss_gib": rss_gib,
        "hit_pct": hit_pct,
        "wall_s": wall,
        "out": out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds4", default="/Users/ark/GitHub/ds4/ds4")
    ap.add_argument("--model", default="/Users/ark/GitHub/ds4/gguf/Flash-Next-125B-DualTier-ds4.gguf")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--label", default="trial")
    ap.add_argument("--show-out", action="store_true")
    args = ap.parse_args()

    extra = [] if args.no_mtp else ["--mtp"]
    env = dict(os.environ)
    env.setdefault("DS4_DUAL_TIER_STATS", "1")

    results = []
    for name, prompt in PROMPTS:
        r = run_one(args.ds4, args.model, prompt, extra, env)
        results.append((name, r))
        snippet = r["out"].replace("\n", " ")[:90]
        hit_s = f" hit={r['hit_pct']:.1f}%" if r["hit_pct"] >= 0 else ""
        print(
            f"[{args.label}] {name:10s}: prefill={r['prefill_tps']:6.2f} t/s  "
            f"gen={r['gen_tps']:6.2f} t/s  rss={r['rss_gib']:.2f} GiB{hit_s}  "
            f"out={snippet!r}",
            flush=True,
        )
        if args.show_out:
            print(r["out"], flush=True)
            print("---", flush=True)

    agg = sum(r["gen_tps"] for _, r in results) / len(results)
    max_rss = max(r["rss_gib"] for _, r in results)
    avg_pf = sum(r["prefill_tps"] for _, r in results) / len(results)
    print(
        f"[{args.label}] AGGREGATE: gen={agg:.2f} t/s  prefill={avg_pf:.2f} t/s  "
        f"max_rss={max_rss:.2f} GiB  (<=40 GiB: {'PASS' if max_rss <= 40.0 else 'FAIL'})",
        flush=True,
    )


if __name__ == "__main__":
    main()
