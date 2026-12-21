#!/usr/bin/env python3
"""Gated RSI benchmark and profiling harness for Amazon Ergo 1.1T on 64GB M4 Max (<= 48 GB cap).

Runs ds4-bench against Ergo-IQ2_XXS-Q2_K.gguf with structured telemetry, independent
macOS physical-footprint monitoring, optional logit/output parity checks, and
JSON + Markdown receipts for reproducible RSI cycles.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "gguf" / "Ergo-IQ2_XXS-Q2_K.gguf"
DEFAULT_PROMPT = REPO_ROOT / "tools" / "ergo_coding_prompt.txt"
DEFAULT_OUT_DIR = REPO_ROOT / "speed-bench" / "ergo_rsi_runs"


@dataclass
class RunConfig:
    name: str
    trunk_quant: str = "q4"          # bf16 | q8 | mixed | q4 | q4_all | auto
    max_footprint_gb: float = 48.0   # hard gate & DS4_ERGO_MAX_FOOTPRINT_GB
    io_threads: int = 16
    evict: str = "lfu"               # lfu | lru
    lfu_alpha: float = 0.02
    lfu_decay: float = 0.995
    max_cold_misses: int = -1        # -1 = exact routing
    cold_weight_min: float = 0.0
    no_direct: bool = False
    ctx: int = 4096
    prefill_chunk: int = 256
    gen_tokens: int = 32
    preload_experts: int = 0         # 0 = default (model-dependent or demand-filled)
    cold_start: bool = False         # --ssd-streaming-cold
    teacher_forced: bool = False
    extra_env: Dict[str, str] = field(default_factory=dict)


@dataclass
class RunResult:
    name: str
    config: Dict
    exit_code: int
    wall_s: float
    gate_memory_pass: bool
    gate_exit_pass: bool
    peak_rss_gb: float = 0.0
    reported_phys_footprint_gb: float = 0.0
    reported_phys_footprint_gib: float = 0.0
    trunk_gib: float = 0.0
    trunk_load_s: float = 0.0
    cache_experts: int = 0
    cache_gib: float = 0.0
    kv_gib: float = 0.0
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    read_gib: float = 0.0
    direct_gib: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_hit_pct: float = 0.0
    io_wait_s: float = 0.0
    eff_nvme_gibs: float = 0.0
    gpu_compute_s: float = 0.0
    dropped_cold_experts: int = 0
    dropped_weight_pct: float = 0.0
    decode_hashes: List[str] = field(default_factory=list)
    stderr_tail: str = ""


def sample_rss_gb(pid: int) -> float:
    """Sample process RSS in decimal GB via ps (macOS)."""
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
        kb = int(out.strip())
        return (kb * 1024.0) / 1e9
    except Exception:
        return 0.0


def parse_stderr_stats(stderr_text: str, res: RunResult) -> None:
    m = re.search(r"Ergo trunk loaded \(([^)]+)\): ([0-9.]+) GiB resident / ([0-9.]+) GiB budget in ([0-9.]+)s", stderr_text)
    if m:
        res.trunk_gib = float(m.group(2))
        res.trunk_load_s = float(m.group(4))

    m = re.search(r"Ergo SSD capacity (\d+) expert pairs \(([0-9.]+) GiB\), KV ([0-9.]+) GiB", stderr_text)
    if m:
        res.cache_experts = int(m.group(1))
        res.cache_gib = float(m.group(2))
        res.kv_gib = float(m.group(3))

    m = re.search(r"Ergo expert I/O ([0-9.]+) GiB, (\d+) cache hits \(([0-9.]+)%\), (\d+) misses", stderr_text)
    if m:
        res.read_gib = float(m.group(1))
        res.cache_hits = int(m.group(2))
        res.cache_hit_pct = float(m.group(3))
        res.cache_misses = int(m.group(4))

    m = re.search(r"Ergo direct SSD reads ([0-9.]+) GiB", stderr_text)
    if m:
        res.direct_gib = float(m.group(1))

    m = re.search(
        r"Ergo timing io_wait=([0-9.]+)s \(eff ([0-9.]+) GiB/s\) gpu=([0-9.]+)s .* phys_footprint=([0-9.]+) GiB \(([0-9.]+) GB\)",
        stderr_text,
    )
    if m:
        res.io_wait_s = float(m.group(1))
        res.eff_nvme_gibs = float(m.group(2))
        res.gpu_compute_s = float(m.group(3))
        res.reported_phys_footprint_gib = float(m.group(4))
        res.reported_phys_footprint_gb = float(m.group(5))

    m = re.search(r"Ergo cold-tail dropped (\d+) experts \(([0-9.]+)% router mass\)", stderr_text)
    if m:
        res.dropped_cold_experts = int(m.group(1))
        res.dropped_weight_pct = float(m.group(2))

    res.decode_hashes = re.findall(r"ds4-bench: decode-hash (.+)", stderr_text)


def parse_csv_metrics(csv_path: Path, res: RunResult) -> None:
    if not csv_path.exists():
        return
    with csv_path.open("r", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        return
    last = rows[-1]
    for key in ("prefill_tok_s", "prefill_tps", "prompt_tok_s"):
        if key in last and last[key]:
            try:
                res.prefill_tok_s = float(last[key])
                break
            except ValueError:
                pass
    for key in ("decode_tok_s", "decode_tps", "gen_tok_s"):
        if key in last and last[key]:
            try:
                res.decode_tok_s = float(last[key])
                break
            except ValueError:
                pass


def run_one(cfg: RunConfig, model_path: Path, prompt_path: Path, out_dir: Path, show_output: bool = False) -> RunResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{cfg.name}.csv"
    log_path = out_dir / f"{cfg.name}.log"

    cmd = [
        str(REPO_ROOT / "ds4-bench"),
        "--metal",
        "-m", str(model_path),
        "--ssd-streaming",
        "--ctx-start", str(cfg.ctx),
        "--ctx-max", str(cfg.ctx),
        "--ctx-alloc", str(cfg.ctx),
        "--prefill-chunk", str(cfg.prefill_chunk),
        "--gen-tokens", str(cfg.gen_tokens),
        "--prompt-file", str(prompt_path),
        "--csv", str(csv_path),
    ]
    if cfg.cold_start:
        cmd.append("--ssd-streaming-cold")
    if cfg.preload_experts > 0:
        cmd.extend(["--ssd-streaming-preload-experts", str(cfg.preload_experts)])
    if cfg.teacher_forced:
        cmd.append("--teacher-forced-decode")
    if show_output:
        cmd.append("--show-output")

    env = os.environ.copy()
    env["DS4_ERGO_SSD_STATS"] = "1"
    env["DS4_ERGO_TRUNK_QUANT"] = cfg.trunk_quant
    env["DS4_ERGO_MAX_FOOTPRINT_GB"] = f"{cfg.max_footprint_gb:.2f}"
    env["DS4_ERGO_IO_THREADS"] = str(cfg.io_threads)
    env["DS4_ERGO_EVICT"] = cfg.evict
    env["DS4_ERGO_LFU_ALPHA"] = f"{cfg.lfu_alpha:.6f}"
    env["DS4_ERGO_LFU_DECAY"] = f"{cfg.lfu_decay:.6f}"
    env["DS4_ERGO_MAX_COLD_MISSES"] = str(cfg.max_cold_misses)
    env["DS4_ERGO_COLD_WEIGHT_MIN"] = f"{cfg.cold_weight_min:.6f}"
    if cfg.no_direct:
        env["DS4_ERGO_NO_DIRECT"] = "1"
    else:
        env.pop("DS4_ERGO_NO_DIRECT", None)
    if cfg.teacher_forced:
        env["DS4_BENCH_DECODE_LOGITS_HASH"] = "1"
    env.update(cfg.extra_env)

    print(f"\n=== Running [{cfg.name}] trunk={cfg.trunk_quant} io={cfg.io_threads} evict={cfg.evict} cold_cap={cfg.max_cold_misses} ===", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=str(REPO_ROOT))

    peak_rss = 0.0
    stop_evt = threading.Event()

    def monitor():
        nonlocal peak_rss
        while not stop_evt.is_set():
            r = sample_rss_gb(proc.pid)
            if r > peak_rss:
                peak_rss = r
            stop_evt.wait(0.5)

    mon_thread = threading.Thread(target=monitor, daemon=True)
    mon_thread.start()
    stdout_text, stderr_text = proc.communicate()
    stop_evt.set()
    mon_thread.join(timeout=2.0)
    wall_s = time.monotonic() - t0

    log_path.write_text(f"CMD: {' '.join(cmd)}\n\nSTDOUT:\n{stdout_text}\n\nSTDERR:\n{stderr_text}\n")

    res = RunResult(
        name=cfg.name,
        config=asdict(cfg),
        exit_code=proc.returncode,
        wall_s=round(wall_s, 3),
        gate_memory_pass=True,
        gate_exit_pass=(proc.returncode == 0),
        peak_rss_gb=round(peak_rss, 3),
        stderr_tail="\n".join(stderr_text.strip().splitlines()[-25:]),
    )
    parse_stderr_stats(stderr_text, res)
    parse_csv_metrics(csv_path, res)

    measured_fp = res.reported_phys_footprint_gb if res.reported_phys_footprint_gb > 0 else res.peak_rss_gb
    res.gate_memory_pass = measured_fp <= cfg.max_footprint_gb + 0.25

    print(
        f"  exit={res.exit_code} wall={res.wall_s:.1f}s | "
        f"decode={res.decode_tok_s:.2f} tok/s prefill={res.prefill_tok_s:.2f} tok/s | "
        f"hit={res.cache_hit_pct:.1f}% ({res.cache_experts} slots, {res.cache_gib:.1f} GiB) | "
        f"nvme={res.eff_nvme_gibs:.2f} GiB/s | "
        f"footprint={measured_fp:.2f} GB (gate={'PASS' if res.gate_memory_pass else 'FAIL'})",
        flush=True,
    )
    return res


def build_suite(suite_name: str, ctx: int, gen_tokens: int, prefill_chunk: int) -> List[RunConfig]:
    if suite_name == "smoke":
        return [
            RunConfig(name="m4max_q4_qd16_lfu", trunk_quant="q4", io_threads=16, evict="lfu", ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
        ]
    if suite_name == "baseline":
        return [
            RunConfig(name="stock_bf16_buf_qd4_lru", trunk_quant="bf16", io_threads=4, evict="lru", no_direct=True, ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="m4max_q8_qd16_lfu", trunk_quant="q8", io_threads=16, evict="lfu", ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="m4max_mixed_qd16_lfu", trunk_quant="mixed", io_threads=16, evict="lfu", ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="m4max_q4_qd16_lfu", trunk_quant="q4", io_threads=16, evict="lfu", ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
        ]
    if suite_name == "cache_sweep":
        return [
            RunConfig(name="q4_qd16_lru", trunk_quant="q4", io_threads=16, evict="lru", ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="q4_qd16_lfu_a002", trunk_quant="q4", io_threads=16, evict="lfu", lfu_alpha=0.02, ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="q4_qd16_lfu_a0005", trunk_quant="q4", io_threads=16, evict="lfu", lfu_alpha=0.005, ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="q4_qd8_lfu", trunk_quant="q4", io_threads=8, evict="lfu", ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="q4_qd16_coldstart", trunk_quant="q4", io_threads=16, evict="lfu", cold_start=True, ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
        ]
    if suite_name == "pareto_cold_cap":
        return [
            RunConfig(name="q4_exact_k8", trunk_quant="q4", io_threads=16, evict="lfu", max_cold_misses=-1, ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="q4_coldcap_4", trunk_quant="q4", io_threads=16, evict="lfu", max_cold_misses=4, ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="q4_coldcap_3", trunk_quant="q4", io_threads=16, evict="lfu", max_cold_misses=3, ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="q4_coldcap_2", trunk_quant="q4", io_threads=16, evict="lfu", max_cold_misses=2, ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
            RunConfig(name="q4_coldcap_1", trunk_quant="q4", io_threads=16, evict="lfu", max_cold_misses=1, ctx=ctx, gen_tokens=gen_tokens, prefill_chunk=prefill_chunk),
        ]
    raise SystemExit(f"Unknown suite: {suite_name}")


def write_summary(results: List[RunResult], out_dir: Path) -> None:
    (out_dir / "results.json").write_text(json.dumps([asdict(r) for r in results], indent=2))
    lines = [
        "# Ergo 1.1T M4 Max (<= 48 GB) RSI Benchmark Receipt",
        "",
        "| Run | Trunk | Slots (GiB) | Decode (tok/s) | Prefill (tok/s) | Hit % | NVMe (GiB/s) | I/O Wait (s) | GPU (s) | Footprint (GB) | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        fp = r.reported_phys_footprint_gb or r.peak_rss_gb
        gate = "PASS" if (r.gate_exit_pass and r.gate_memory_pass) else "FAIL"
        lines.append(
            f"| `{r.name}` | {r.config['trunk_quant']} | {r.cache_experts} ({r.cache_gib:.1f}) | "
            f"**{r.decode_tok_s:.2f}** | {r.prefill_tok_s:.2f} | {r.cache_hit_pct:.1f}% | "
            f"{r.eff_nvme_gibs:.2f} | {r.io_wait_s:.2f} | {r.gpu_compute_s:.2f} | {fp:.2f} | {gate} |"
        )
    md_path = out_dir / "summary.md"
    md_path.write_text("\n".join(lines) + "\n")
    print(f"\nWrote receipt: {md_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="smoke", choices=["smoke", "baseline", "cache_sweep", "pareto_cold_cap"])
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--show-output", action="store_true")
    args = ap.parse_args()

    if not args.model.exists():
        print(f"ERROR: Model file not found: {args.model}", file=sys.stderr)
        return 1

    run_dir = args.out_dir / f"{args.suite}_{int(time.time())}"
    configs = build_suite(args.suite, args.ctx, args.gen_tokens, args.prefill_chunk)
    results = [run_one(c, args.model, args.prompt, run_dir, show_output=args.show_output) for c in configs]
    write_summary(results, run_dir)
    return 0 if all(r.gate_exit_pass and r.gate_memory_pass for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
