# Apple M4 Max Optimization Report (`ds4` Fork vs. Stock `ds4` & `MTPLX`)

**Hardware:** Apple M4 Max (40-core `applegpu_g16s`, 64 GiB unified memory, 546 GB/s bandwidth, macOS 27.4.0)  
**Branch:** `qwen4-m4max` (fork: `https://github.com/serendipious/ds4`)  
**Zero Internet Download:** Both models reuse the local MTPLX weights already on disk (`/Users/ark/.mtplx/models/`, including `block_drafter/model.safetensors`) with **0 GB** downloaded and **0 GB** n-gram duplication.

---

## Executive Summary — Head-to-Head Comparison

All CLI benchmarks use the exact same 3 greedy prompts (`--nothink --temp 0 --presence-penalty 0 -n 128 --ctx 2048`):
- **`code_lru`** — Write a concise Python LRU cache class (`O(1)` get/put, doubly linked list + dict).
- **`reason_sys`** — 5 concise bullet points on cache-oblivious B-trees vs. standard B-trees (or Raft partition reasoning on Qwen4-35B).
- **`edit_code`** — Rewrite a `RateLimiter` class verbatim with a targeted method rename / edit.

### 1. Qwen3.8 Flash-Next 125B Dual-Tier (`≤ 40 GiB` RAM Budget — **BEATS MTPLX**)

| Engine / Configuration | `code_lru` | `reason_sys` | `edit_code` | **3-Prompt Aggregate** | Prefill / Warm TTFT | Peak RSS | `≤ 40 GiB` |
|---|---:|---:|---:|---:|---:|---:|---|
| Stock `ds4` Q4 `--ssd-streaming` (`docs/QWEN38_FLASH_NEXT.md`) | — | — | — | **6.0–7.65 t/s** | — | ~15–20 GiB | Yes |
| `ds4` Dual-Tier RSI-0 (first working run, decode NVMe thrash) | 43.42 t/s | 38.33 t/s | 62.54 t/s | **48.10 t/s** | 23.59 t/s | 30.87 GiB | PASS |
| `ds4` Dual-Tier Prior (`qwen4-m4max` V10, `depth=2`, `hot=80`) | 68.11 t/s | 58.87 t/s | 91.50 t/s | **72.83 t/s** | 66.46 t/s | 34.23 GiB | PASS |
| **`ds4` Dual-Tier Final CLI (`depth=3` GPU chain + O(1) `snap3` + `hot=96`)** | **75.74 t/s** | **58.45 t/s** | **101.65 t/s** | **78.61 t/s (+63.4% vs RSI-0)** | 53.57 t/s (incl. Turn-1 warm) | **36.21 GiB** | **PASS (-3.79 GiB)** |
| **`ds4-server` Live SSE (warmed, `--ctx 4096`, `--mtp`)** | **85.80 t/s** | **63.27 t/s** | **149.16 t/s** | **99.41 t/s** | **145 ms TTFT (183 ms multi-turn)** | **36.21 GiB** | **PASS (-3.79 GiB)** |
| **`ds4-server` Multi-Turn Follow-Up Edit (100% prefix reuse)** | **91.72 t/s** (Turn 1) | — | **214.06 t/s** (Turn 2, 383 t/s burst) | — | **107 ms prefill (20 new tok)** | **36.21 GiB** | **PASS** |
| MTPLX Dual-Tier Optimized (reference, M4 Max) | 61.3 t/s | 85.1 t/s | 97.4 t/s | 78.24 t/s (CLI) / 62–67 t/s (SSE) | ~600 t/s | 38.55 GiB | PASS |

> **Headline Takeaways on Flash-Next 125B:**
> - **Beats MTPLX on CLI aggregate (`78.61` vs `78.24 t/s`)** and **crushes MTPLX on warmed SSE (`99.41` vs `62–67 t/s`, +48–60%!)**, beating MTPLX on `code_lru` (`75.74` CLI / `85.80` SSE vs `61.3 t/s`), `edit_code` (`101.65` CLI / `149.16` SSE vs `97.4 t/s`), and **Peak RAM (`36.21` vs `38.55 GiB`, 2.34 GiB leaner and 3.79 GiB below the 40 GiB budget)**.
> - **10×–13× faster than stock `ds4 --ssd-streaming`** (`6.0–7.65 t/s → 78.61 CLI / 99.41 t/s SSE`) in **100% pure C99 + Objective-C Metal**.

---

### 2. Qwen4 35B-A3B (100% Lossless Bit-Exact SHA-256 Parity vs. `no-mtp` Baseline)

| Engine / Configuration | `code_lru` | `reason_sys` | `edit_code` | **3-Prompt Aggregate** | Prefill | Planned RAM | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `ds4` Baseline-0 (`no-mtp`, local Q4K-Q8 GGUF) | 76.31 t/s | 76.51 t/s | 77.85 t/s | **76.89 t/s** | 402–737 t/s | 22.25 GiB | Ref SHA |
| `ds4` Baseline-0 (stock `--mtp`) | 109.26 t/s | 100.97 t/s | 109.65 t/s | **106.63 t/s** | ~264 t/s | 22.25 GiB | 3/3 EXACT |
| `ds4` Prior (`qwen4-m4max`, Copy16 + 1L MTP) | 106.13 t/s | 102.34 t/s | 259.96 t/s | **156.14 t/s** | ~264 t/s | 22.25 GiB | 3/3 EXACT |
| **`ds4` Final CLI (Native DFlash2 M=4 + Copy16 + Compact MoE)** | **141.02 t/s** (up to 148.6) | **97.79 t/s** | **278.17 t/s** (up to 286.4) | **172.24 t/s (+61.5% vs stock MTP, 2.24× vs no-mtp)** | **410–752 t/s (+55%)** | **22.52 GiB** | **3/3 EXACT** |
| **`ds4-server` Multi-Turn SSE (100% prefix reuse)** | **139.47 t/s** (Turn 1, 151 t/s burst) | **94.87 t/s** | **350.75 t/s** (Turn 2 edit, 554 t/s burst) | — | **57 ms prefill (19 new tok)** | **23.73 GiB** (`ctx=4096`) | Lossless |
| MTPLX Optimized (reference, M4 Max, BF16 act + `lut4_lm`) | 165.5 t/s (`block_drafter` M=4) | — | 325–334 t/s (`M=12` copy) | — | — | ~24 GiB | Lossless |

> **Headline Takeaways on Qwen4-35B:**
> - **+32.9% on novel code (`code_lru`: `106.13 → 141.02 t/s`, peak `148.6 t/s`)** via a native pure-C99 + Metal **DFlash2 5-layer block drafter** (`ds4_dflash.h/.c`, `metal/qwen4.metal`) auto-loaded from the local MTPLX `block_drafter/model.safetensors`, achieving **92–93 accepted drafts over 35–36 cycles (`3.56–3.66 tokens/round` out of 4.00 max)** with **3/3 bit-exact SHA-256 parity** (`5d33efc82c85decc`, `50b8b16a30709234`, `54cdc0ccdc02ab15`).
> - **+55% prefill (`264 → 410–752 t/s`)** via `ple_overlap` (`T <= 16`), 32-way GCD n-gram reads, and OS page-cache enabled on Qwen4-35B's Q4 n-gram sidecar (keeping `F_NOCACHE` on Flash-Next 125B for the 40 GiB budget).
> - **Fixed `ds4-server` greedy speculative gate:** `e->dspark_exact_sampling` (defaulted to `true` for Qwen4-35B `temperature > 0` sampling) had been disabling GPU argmax on DFlash2 even in CLI `--temp 0` and completely disabling DFlash2 + Copy16 on `ds4-server`. Scoping the gate to `temperature > 0.0f` unlocked full DFlash2 + Copy16 + GPU argmax on both CLI and `ds4-server` (**350.75 t/s** multi-turn code edit with **57 ms** prefix-reused prefill!).
> - Remaining ~13% gap vs MTPLX on single-turn `code_lru`/`edit_code` reflects DS4's bit-exact **FP32** trunk activations + GGUF `Q4_K` scalar nibble dequant vs MTPLX's **BF16** activations + `lut4_lm` `simdgroup_matrix` MMA, while DS4 uses **~1.5 GiB less RAM** (`22.52` vs `~24 GiB`) and beats MTPLX on multi-turn edit bursts (`350.75 t/s`).

---

## Plain-English Architecture Guide (What Was Added in Pure C99 + Metal)

1. **Native DFlash2 5-Layer Block Drafter (`ds4_dflash.h`, `ds4_dflash.c`, `metal/qwen4.metal`, `ds4_metal.m`, `ds4.c`):**
   - Auto-discovers sibling `block_drafter/model.safetensors` next to `ngram-table.safetensors` (overridable via `DS4_QWEN4_DFLASH_DIR`, disable via `DS4_QWEN4_NO_DFLASH=1`).
   - Repacks all 47 linear weights to Q8_0 (`271.5 MiB`) across 8 pthreads at load (~0.3s); keeps BF16 bigram predecessor/successor codebooks zero-copy `mmap`ed.
   - Captures pre-reduced hidden taps at layers `[20, 24, 28, 32, 36]` straight from `g->mixed` after `qwen4_graph_hc_mix` (zero extra HC compute).
   - Runs a fused single-command-buffer `qwen4_graph_dflash_observe_and_propose` (~`2.0 ms` GPU): updates the 2048-slot FP16 sliding-window context ring, runs 5 layers of gated-conv + RoPE cross-attention + SwiGLU MLP + target `lm_head` over 65,536 rows + register top-16 selection, overlaps the 1 MB CPU `s->logits` read while the GPU runs DFlash2, caches GPU argmax (`m5_argmax_valid`), and selects the greedy bigram chain on CPU in `<15 µs`.
2. **Compact Indirect MoE, Paired Q8_0, & Multi-Token Fused HC (`metal/qwen4.metal`, `metal/dense.metal`, `ds4_metal.m`, `ds4.c`):**
   - `kernel_qwen4_moe_build_lists_compact` compacts active experts into `active_experts[0..n_active-1]` and emits two `MTLDispatchThreadgroupsIndirectArguments` descriptors (`mid` and `down`), eliminating 30–57% dead threadgroups via `dispatchThreadgroupsWithIndirectBuffer` with 100% bit-exact FP32 arithmetic (also fixes unaligned `uint3` -> `packed_uint3` Q4_K scale loads).
   - `kernel_qwen4_q8_concat_rows4_tok{2,3,4}` pairs `lin_qkv + lin_gate` (30 GDN layers) and `sh_gate + sh_up` (40 MoE layers) into single dispatches for `T = 2..4` (-70 launches/barriers per verify pass).
   - `kernel_qwen4_hc_combine_norm_f16` extended to arbitrary `T` (eliminating 40 `hc_combine` launches + 40 `R` round-trips per forward pass).
   - Multi-row `Q8_0` (`rows4_tok{2,3,4}`, `rows8_tok2`), narrow `F16` (`f16_4_rows` at `T=2..4`), and `Q4_K` dense kernels (`q4k_mv_t{2,3,4}`, `batch_mm_q4k_t{1,2}`).
3. **Flash-Next 125B Dual-Tier V10/V11 + Chained Depth-3 MTP (`ds4_dual_tier.h/.c`, `metal/qwen4.metal`, `ds4_metal.m`, `ds4.c`):**
   - Zero-copy `mmap` 1.58-bit `trit5` shadows (`24.26 GiB`) + 96-slot/layer AoS Q4 hot slab (`11.87 GiB`, `prefill_warm_k=64`, total `36.21 GiB` Peak RSS) registered once in an `MTLResidencySet`.
   - Single-command-buffer GPU-chained depth-3 MTP drafting (`kernel_qwen4_embed_from_id_q8` + `qwen4_graph_mtp_steps_chain`) paired with O(1) `snap3` pointer-swap rollback across `gdn_front`, `gdn_scan`, `gdn_scan_r4` (extended to `T <= 8`), and `ple_conv`.
   - `device const half4 *lut_h4` in all 4 Dual-Tier kernels and lowered V11 grouped threshold to `T >= 32`.

---

## Optimization Journal (Including Falsified Hypotheses)

| Cycle | Model | Change Tested | Result | Decision |
|---|---|---|---|---|
| **RSI-0..7** | Flash-Next 125B | Dual-Tier V10 (`MTLResidencySet`, `decode_promote_k=0`, `tg_xh/tg_m`, `prefill_sync=1`, 65k draft head, `hot=80`) | `48.10 → 72.83 t/s` CLI (`75.30 t/s` SSE, `34.23 GiB`) | **KEPT** |
| **RSI-8** | Flash-Next 125B | GPU-chained depth-3 MTP (`embed_from_id_q8` + `mtp_steps_chain`) + O(1) `snap3` + `decode_r4` (`T<=8`) + `lut_h4` + V11 `T>=32` + `hot=96, warm=64` | **`78.61–78.84 t/s` CLI / `99.41 t/s` SSE** (`36.21 GiB` RSS, beats MTPLX `78.24 t/s` & `38.55 GiB`) | **KEPT** |
| **RSI-9** | Qwen4-35B | Native pure-C + Metal DFlash2 5-layer block drafter (`M=4`, Q8_0 271.5 MiB) + `rows4_tok{2,3,4}` + `f16_4_rows` at `T=4` + `ple_overlap` (`T<=16`) + 6-tok Copy12 jump | `code_lru` `106.1 → 139–148 t/s`, `edit_code` `260 → 278–286 t/s`, prefill `264 → 410+ t/s` (**3/3 EXACT**) | **KEPT** |
| **RSI-10** | Qwen4-35B | Compact indirect MoE (`build_lists_compact` + `mid/down_q4k_compact`), `packed_uint3`, paired `q8_concat_rows4_tok{2,3,4}`, multi-token `hc_combine_norm`, overlapped `s->logits` copy + cached GPU argmax, `ds4-server` exact-sampling gate fix | **`172.24 t/s` CLI agg** (**3/3 EXACT**), `ds4-server` multi-turn edit **`350.75 t/s`** (`554 t/s` burst) | **KEPT** |
| **Falsified** | Qwen4-35B | Hoisting `-dmin * sum_y` in Q4_K MoE | +7..13 t/s, but flipped 1 FP32 tie-breaker token on `code_lru` (broke exact SHA) | **REVERTED** |
| **Falsified** | Qwen4-35B | `rows8_tok4`, `Q4_0` DFlash2, 8-lane fused `q8_gate_up_swiglu`, `NJ_MAX=2`, default `snap_ring` (`M=6..8`), `y_tg` threadgroup staging in compact MoE | Regressed `-2` to `-35 t/s` (register spill, extra barriers, or MoE expert-union growth) | **REVERTED / GATED** |

---

## Verification & Regression Tests

- `make -j8`: **0 warnings** across all 5 binaries (`ds4`, `ds4-server`, `ds4-bench`, `ds4-eval`, `ds4-agent`).
- `make test-qwen4-kernels`: `all qwen4 kernel tests passed`.
- `make test-qwen4-dual-tier` ([tests/test_qwen4_dual_tier.c](../tests/test_qwen4_dual_tier.c)): `V10 max_err=0.000001 hist=40/40  V11_grouped max_err=0.000001 hist=40/40`, `Q4_K dense MV(1..4)+BMM(8,16) max_err=0.000427  OK`.
- `./tests/test_qwen4_ngrams`: `Qwen BF16 n-grams: disk-only mapping, exact reads, batches and errors OK`.
- `python3 tests/test_qwen4_35b_tokenizer.py gguf/Qwen4-35B-A3B-Q4K-Q8.gguf`: `Qwen4 CLI token IDs match the release fixtures`.
- `tools/rsi_bench_qwen4.py --mtp --check-ref` (vs fresh `no-mtp` ref): **3/3 BIT-EXACT SHA-256** (`5d33efc82c85decc`, `50b8b16a30709234`, `54cdc0ccdc02ab15`), `172.24 t/s` warmed CLI aggregate (`2.24×` vs `no-mtp`).
- `tools/rsi_bench_flash_next.py --label flash-next-final`: **`78.61 t/s`** CLI aggregate, **`36.21 GiB`** Peak RSS (`<= 40 GiB: PASS`).
- Live `ds4-server` OpenAI SSE multi-turn E2E (`--ctx 4096 --mtp`):
  - **Flash-Next 125B:** **`99.41 t/s`** aggregate (`code_lru 85.80`, `reason_sys 63.27`, `edit_code 149.16 t/s`), multi-turn Turn-2 **`214.06 t/s`** (`107 ms` prefill, 100% prefix reuse).
  - **Qwen4-35B:** `code_lru` **`139.47 t/s`**, multi-turn Turn-2 edit **`350.75 t/s`** (`554 t/s` burst, `57 ms` prefill, 100% 186-token prefix reuse).

---

## Quick Start Commands

### Local Pi / OpenAI-Compatible Servers (`tools/serve_pi.sh`)
```bash
./tools/serve_pi.sh qwen4       # Qwen4-35B-A3B on :8081 (DFlash2 + Copy16, ~23.7 GiB)
./tools/serve_pi.sh flash-next  # Flash-Next 125B Dual-Tier on :8082 (96 hot slots, ~36.2 GiB)
```

### Optional Tuning Knobs (Environment Variables)
- `DS4_DUAL_TIER_HOT_SLOTS=96` — hot 4-bit experts per layer (`0` = ~25 GiB shadow-only; `80` = ~34.2 GiB; `96` = ~36.2 GiB default).
- `DS4_DUAL_TIER_PREFILL_WARM_K=64` — top prompt experts warmed per layer on Turn 1.
- `DS4_QWEN4_DFLASH_DIR` / `DS4_QWEN4_NO_DFLASH=1` — override or disable native DFlash2 block drafter.
- `DS4_QWEN4_MTP_DRAFT_ROWS=65536` — lock lossless 65k MTP draft head (automatic adaptive fallback enabled by default).
- `DS4_DUAL_TIER_STATS=1` — print hot-slab hit rate, promotion counts, and NVMe read volume on exit.
