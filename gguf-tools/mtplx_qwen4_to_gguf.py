#!/usr/bin/env python3
"""Convert a local MTPLX Qwen4-35B-A3B checkpoint into a fast DS4 qwen4exp GGUF.

Reuses the local safetensors (0 GB internet download) and references the local
Q4 ngram-table.safetensors sidecar via GGUF KV `ds4.qwen4.ngram_safetensors`
(0 GB n-gram duplication).

Output recipe:
  - Dense projections, embeddings, lm_head, shared experts, MTP eh_proj: Q8_0
  - Hyper-connection down/up/inject mixers: F16
  - Routed experts (gate/up/down, trunk + MTP): Q4_K (or MXFP4 via --down)
  - Norms, conv1d, routers, ssm_a, dt_bias, ssm_alpha, ssm_beta: F32
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

GGUF_MAGIC = b"GGUF"
ALIGN = 32

T_F32 = 0
T_F16 = 1
T_Q4_0 = 2
T_Q8_0 = 8
T_Q4_K = 12
T_BF16 = 30
T_MXFP4 = 39

BLOCK_ELEMS = {T_Q4_0: 32, T_Q8_0: 32, T_Q4_K: 256, T_MXFP4: 32}
TYPE_BYTES = {T_F32: 4, T_F16: 2, T_BF16: 2, T_Q4_0: 18, T_Q8_0: 34, T_Q4_K: 144, T_MXFP4: 17}

_LM4_MAG_EXACT = (
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
)


def tnbytes(t: int, n: int) -> int:
    if t in BLOCK_ELEMS:
        assert n % BLOCK_ELEMS[t] == 0, (t, n)
        return (n // BLOCK_ELEMS[t]) * TYPE_BYTES[t]
    return n * TYPE_BYTES[t]


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def w_str(s) -> bytes:
    b = s if isinstance(s, bytes) else s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


SCALAR_FMT = {4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q"}


class Arr:
    def __init__(self, item_type: int, values: list):
        self.item_type = item_type
        self.values = values


def kv_bytes(k: str, t: int, v) -> bytes:
    out = bytearray(w_str(k) + struct.pack("<I", t))
    if t == 8:
        out.extend(w_str(v))
        return bytes(out)
    if t == 9:
        out.extend(struct.pack("<IQ", v.item_type, len(v.values)))
        if v.item_type == 8:
            for x in v.values:
                out.extend(w_str(x))
        else:
            fmt = SCALAR_FMT[v.item_type]
            for x in v.values:
                out.extend(struct.pack(fmt, x))
        return bytes(out)
    out.extend(struct.pack(SCALAR_FMT[t], v))
    return bytes(out)


def _lut4_fwht32_f32(x: mx.array, signs: mx.array | None) -> mx.array:
    y = x.astype(mx.float32)
    dim = int(y.shape[-1])
    lead = y.shape[:-1]
    nb = dim // 32
    y = y.reshape(*lead, nb, 32)
    stride = 1
    while stride < 32:
        y = y.reshape(*lead, nb, 32 // (2 * stride), 2, stride)
        left, right = y[..., 0, :], y[..., 1, :]
        y = mx.stack([left + right, left - right], axis=-2).reshape(*lead, nb, 32)
        stride *= 2
    y = y.reshape(x.shape) * (1.0 / math.sqrt(32.0))
    if signs is not None:
        y = y * signs.astype(mx.float32)
    return y


def _lut4_dequant_f32(lut4_weight: mx.array, scales: mx.array, signs: mx.array | None) -> mx.array:
    mag = mx.array(_LM4_MAG_EXACT, dtype=mx.float16).astype(mx.float32)
    lut = mx.concatenate([mag, -mag], axis=0)
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    codes = ((lut4_weight[..., None] >> shifts) & mx.array(0xF, dtype=mx.uint32)).astype(mx.int32)
    lead = lut4_weight.shape[:-1]
    k = int(lut4_weight.shape[-1]) * 8
    gs = k // int(scales.shape[-1])
    w_rot = (
        mx.take(lut, codes.reshape(*lead, k), axis=0).reshape(*lead, k // gs, gs)
        * scales.astype(mx.float32)[..., None]
    ).reshape(*lead, k)
    if signs is not None:
        return _lut4_fwht32_f32(w_rot, signs)
    return w_rot


class SafetensorsStore:
    """Lazy shard cache over a directory with model.safetensors.index.json + mtp.safetensors."""

    def __init__(self, model_dir: Path, keep_all_shards: bool = False):
        self.dir = model_dir
        self.keep_all_shards = keep_all_shards
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = dict(idx["weight_map"])
        mtp_path = model_dir / "mtp.safetensors"
        if mtp_path.is_file():
            with mtp_path.open("rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            for k in hdr:
                if k != "__metadata__":
                    self.weight_map[k] = "mtp.safetensors"
        self._cache_fn: str | None = None
        self._cache_data: dict[str, mx.array] | None = None
        self._multi_cache: dict[str, dict[str, mx.array]] = {}

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str) -> mx.array:
        fn = self.weight_map[key]
        if self.keep_all_shards:
            if fn not in self._multi_cache:
                self._multi_cache[fn] = mx.load(str(self.dir / fn))
            return self._multi_cache[fn][key]
        if self._cache_fn != fn:
            self._cache_data = None
            mx.clear_cache()
            self._cache_data = mx.load(str(self.dir / fn))
            self._cache_fn = fn
        assert self._cache_data is not None
        return self._cache_data[key]

    def load_f32(self, prefix: str, in_dim: int | None = None) -> np.ndarray:
        """Load a linear/expert/plain tensor as contiguous float32 numpy array."""
        if self.has(prefix + ".lut4_weight"):
            w = self.get(prefix + ".lut4_weight")
            s = self.get(prefix + ".scales")
            signs = self.get(prefix + ".hadamard_in_signs") if self.has(prefix + ".hadamard_in_signs") else None
            # Process 3D expert stacks in chunks to keep GPU memory low.
            if w.ndim == 3:
                n_exp = int(w.shape[0])
                out_shape = (n_exp, int(w.shape[1]), int(w.shape[2]) * 8)
                res = np.empty(out_shape, dtype=np.float32)
                step = 32
                for e0 in range(0, n_exp, step):
                    e1 = min(n_exp, e0 + step)
                    chunk = _lut4_dequant_f32(w[e0:e1], s[e0:e1], signs)
                    mx.eval(chunk)
                    res[e0:e1] = np.array(chunk, dtype=np.float32, copy=False)
                return res
            arr = _lut4_dequant_f32(w, s, signs)
            mx.eval(arr)
            return np.array(arr, dtype=np.float32, copy=False)

        if self.has(prefix + ".scales"):
            w = self.get(prefix + ".weight")
            s = self.get(prefix + ".scales")
            b = self.get(prefix + ".biases") if self.has(prefix + ".biases") else None
            # Determine bits & group_size from shapes:
            # If in_dim known: bits = (w.shape[-1]*32)//in_dim, gs = in_dim//s.shape[-1]
            # Otherwise infer from common MLX combos (8-bit g64 -> ratio 16, 4-bit g32 -> ratio 4).
            if in_dim is not None:
                bits = (int(w.shape[-1]) * 32) // in_dim
                gs = in_dim // int(s.shape[-1])
            else:
                ratio = int(w.shape[-1]) // int(s.shape[-1])
                if ratio == 16:
                    bits, gs = 8, 64
                elif ratio == 4:
                    bits, gs = 4, 32
                elif ratio == 8:
                    bits, gs = 8, 32
                else:
                    raise ValueError(f"cannot infer bits/gs for {prefix}: w={w.shape} s={s.shape}")
            if w.ndim == 3:
                n_exp = int(w.shape[0])
                k_dim = (int(w.shape[2]) * 32) // bits
                res = np.empty((n_exp, int(w.shape[1]), k_dim), dtype=np.float32)
                step = 32
                for e0 in range(0, n_exp, step):
                    e1 = min(n_exp, e0 + step)
                    chunk = mx.dequantize(
                        w[e0:e1], s[e0:e1], b[e0:e1] if b is not None else None,
                        group_size=gs, bits=bits,
                    ).astype(mx.float32)
                    mx.eval(chunk)
                    res[e0:e1] = np.array(chunk, dtype=np.float32, copy=False)
                return res
            # For huge 2D tables like embed_tokens / lm_head, chunk along rows.
            if w.ndim == 2 and int(w.shape[0]) > 32768:
                nrows = int(w.shape[0])
                k_dim = (int(w.shape[1]) * 32) // bits
                res = np.empty((nrows, k_dim), dtype=np.float32)
                step = 16384
                for r0 in range(0, nrows, step):
                    r1 = min(nrows, r0 + step)
                    chunk = mx.dequantize(
                        w[r0:r1], s[r0:r1], b[r0:r1] if b is not None else None,
                        group_size=gs, bits=bits,
                    ).astype(mx.float32)
                    mx.eval(chunk)
                    res[r0:r1] = np.array(chunk, dtype=np.float32, copy=False)
                return res
            arr = mx.dequantize(w, s, b, group_size=gs, bits=bits).astype(mx.float32)
            mx.eval(arr)
            return np.array(arr, dtype=np.float32, copy=False)

        key = prefix if self.has(prefix) else prefix + ".weight"
        arr = self.get(key).astype(mx.float32)
        mx.eval(arr)
        return np.array(arr, dtype=np.float32, copy=False)


class Quantizer:
    def __init__(self, lib_path: Path, threads: int):
        self.lib = ctypes.CDLL(str(lib_path.resolve()))
        self.lib.ds4q_quantize_init.argtypes = [ctypes.c_int]
        self.lib.ds4q_quantize_raw_mt.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
        ]
        self.lib.ds4q_quantize_raw_mt.restype = ctypes.c_size_t
        for t in (T_Q8_0, T_Q4_K, T_MXFP4):
            self.lib.ds4q_quantize_init(t)
        self.threads = threads

    def pack(self, arr_f32: np.ndarray, dst_type: int) -> bytes:
        a = np.ascontiguousarray(arr_f32, dtype=np.float32)
        if dst_type == T_F32:
            return a.tobytes()
        if dst_type == T_F16:
            return a.astype("<f2").tobytes()
        if dst_type == T_BF16:
            u = a.view("<u4")
            return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()
        if dst_type == T_Q4_0:
            blocks = a.reshape(-1, 32)
            idx = np.argmax(np.abs(blocks), axis=1)
            maxv = blocks[np.arange(blocks.shape[0]), idx]
            d = (maxv / -8.0).astype(np.float32)
            inv_d = np.where(d != 0.0, 1.0 / d, 0.0)
            q = np.clip(np.trunc(blocks * inv_d[:, None] + 8.5), 0, 15).astype(np.uint8)
            out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
            out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
            out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
            return out.tobytes()
        ncols = a.shape[-1]
        nrows = a.size // ncols
        nbytes = tnbytes(dst_type, a.size)
        out = np.empty(nbytes, dtype=np.uint8)
        got = self.lib.ds4q_quantize_raw_mt(
            dst_type, 0, a.ctypes.data, out.ctypes.data, nrows, ncols, self.threads
        )
        if got != nbytes:
            raise RuntimeError(f"quantize size mismatch: got {got}, expected {nbytes}")
        return out.tobytes()


def build_tokenizer_kv(model_dir: Path, n_vocab: int) -> list[tuple[str, int, object]]:
    compat = model_dir / "tokenizer-compat"
    tok_json = compat / "tokenizer.json"
    if not tok_json.is_file():
        tok_json = model_dir / "tokenizer.json"
    tok = json.loads(tok_json.read_text())

    vocab_map: dict[str, int] = tok["model"]["vocab"]
    tokens: list[str | None] = [None] * n_vocab
    token_types = [1] * n_vocab

    for piece, tid in vocab_map.items():
        if 0 <= tid < n_vocab:
            tokens[tid] = piece

    for item in tok.get("added_tokens", []):
        tid = int(item["id"])
        if 0 <= tid < n_vocab:
            tokens[tid] = item["content"]
            token_types[tid] = 3  # control / special

    for i in range(n_vocab):
        if tokens[i] is None:
            tokens[i] = f"<|reserved_token_{i}|>"
            token_types[i] = 3

    merges_raw = tok["model"]["merges"]
    merges = [" ".join(m) if isinstance(m, list) else m for m in merges_raw]

    return [
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "qwen35"),
        ("tokenizer.ggml.tokens", 9, Arr(8, tokens)),
        ("tokenizer.ggml.token_type", 9, Arr(5, token_types)),
        ("tokenizer.ggml.merges", 9, Arr(8, merges)),
        ("tokenizer.ggml.eos_token_id", 4, 248046),
        ("tokenizer.ggml.padding_token_id", 4, 248044),
        ("tokenizer.ggml.add_bos_token", 7, 0),
    ]


def convert_qwen4_35b(args: argparse.Namespace) -> None:
    model_dir = Path(args.src).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.overwrite:
        sys.exit(f"Output already exists: {out_path} (pass --overwrite to replace)")

    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    h_sz = int(tc["hidden_size"])
    is_flash_next = (h_sz == 2560 and int(tc["num_hidden_layers"]) == 48 and int(tc["num_experts"]) == 512)
    is_35b = (h_sz == 2048 and int(tc["num_hidden_layers"]) == 40 and int(tc["num_experts"]) == 256)
    if not (is_35b or is_flash_next):
        sys.exit(f"Unsupported Qwen4 config: hidden_size={h_sz} layers={tc['num_hidden_layers']} experts={tc['num_experts']}")

    dual_tier = bool(is_flash_next and (model_dir / "experts_q4.mtplx").is_file() and (model_dir / "shadows").is_dir())
    if is_flash_next and not dual_tier:
        sys.exit(f"Expected Dual-Tier Flash-Next directory with experts_q4.mtplx + shadows/: {model_dir}")

    E = h_sz
    HC = 4
    HC_DIM = E * HC
    HC_LR = 320 if is_flash_next else 256
    N_TRUNK = int(tc["num_hidden_layers"])
    N_VOCAB = int(tc["vocab_size"])
    N_EXP = int(tc["num_experts"])
    N_EXP_USED = int(tc.get("num_experts_per_tok", 10 if is_flash_next else 8))
    FF_EXP = int(tc["moe_intermediate_size"])
    N_HEAD = int(tc["num_attention_heads"])
    N_KV = int(tc["num_key_value_heads"])
    HD = int(tc["head_dim"])
    Q_DIM = N_HEAD * HD
    KV_DIM = N_KV * HD
    HK = int(tc["linear_num_key_heads"])
    HV = int(tc["linear_num_value_heads"])
    VPK = HV // HK
    LD = int(tc["linear_key_head_dim"])
    K_DIM = HK * LD
    V_DIM = HV * LD
    CONV_DIM = 2 * K_DIM + V_DIM
    IDX_H = int(tc.get("indexer_n_heads", 4))
    IDX_D = int(tc.get("indexer_head_dim", 128))
    PLE_DIM = 160 if is_flash_next else 128

    TILED_ORDER = [(j % HK) * VPK + (j // HK) for j in range(HV)]

    store = SafetensorsStore(model_dir, keep_all_shards=dual_tier)
    q = Quantizer(Path(args.quants_lib), args.threads)

    has_mtp = store.has("mtp.fc_embedding.weight") and not args.no_mtp
    n_out_layers = N_TRUNK + (1 if has_mtp else 0)
    down_t = T_MXFP4 if (args.down == "mxfp4" or (FF_EXP % 256 != 0)) else T_Q4_K
    dense_t = T_Q4_K if args.dense == "q4_k" else (T_Q4_0 if args.dense == "q4_0" else T_Q8_0)
    sh_down_t = T_Q8_0 if (dense_t == T_Q4_K and (FF_EXP % 256 != 0)) else dense_t
    eh_t = T_Q8_0 if dense_t == T_Q4_K else dense_t
    head_t = T_Q4_0 if (args.dense == "q4_0" and args.head_q4) else T_Q8_0
    hc_t = T_F16

    ngram_path = model_dir / "ngram-table.safetensors"
    if not ngram_path.is_file():
        sys.exit(f"Missing Q4 n-gram sidecar: {ngram_path}")

    # Load PLE metadata arrays from layer 1
    ple_mult = np.array(store.get("language_model.model.layers.1.ple.ple_embedding.layer_multipliers"), dtype=np.int64).tolist()
    ple_offs = np.array(store.get("language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets"), dtype=np.int64).tolist()
    ple_vsz = np.array(store.get("language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"), dtype=np.int64).tolist()

    rope_theta = float(tc.get("rope_theta", tc.get("rope_parameters", {}).get("rope_theta", 10000000.0)))
    max_pos = int(tc.get("max_position_embeddings", 262144 if is_flash_next else 1048576))
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))

    model_title = (
        "Qwen3.8-Flash-Next-125B Dual-Tier (local MTPLX reuse)"
        if dual_tier
        else "Qwen4-35B-A3B Q4K-Q8 (local MTPLX reuse)"
    )

    kv: list[tuple[str, int, object]] = [
        ("general.architecture", 8, "qwen4exp"),
        ("general.type", 8, "model"),
        ("general.name", 8, model_title),
        ("general.alignment", 4, ALIGN),
        ("general.file_type", 4, 15),
        ("general.quantization_version", 4, 2),
        ("ds4.qwen4.ngram_safetensors", 8, str(ngram_path)),
    ]
    if dual_tier:
        kv.append(("ds4.qwen4.dual_tier_dir", 8, str(model_dir)))
    kv.extend([
        ("qwen4exp.block_count", 4, n_out_layers),
        ("qwen4exp.context_length", 4, max_pos),
        ("qwen4exp.embedding_length", 4, E),
        ("qwen4exp.vocab_size", 4, N_VOCAB),
        ("qwen4exp.attention.head_count", 4, N_HEAD),
        ("qwen4exp.attention.head_count_kv", 4, N_KV),
        ("qwen4exp.attention.key_length", 4, HD),
        ("qwen4exp.attention.value_length", 4, HD),
        ("qwen4exp.attention.layer_norm_rms_epsilon", 6, rms_eps),
        ("qwen4exp.attention.indexer.head_count", 4, IDX_H),
        ("qwen4exp.attention.indexer.key_length", 4, IDX_D),
        ("qwen4exp.attention.indexer.top_k", 4, 2048),
        ("qwen4exp.expert_count", 4, N_EXP),
        ("qwen4exp.expert_used_count", 4, N_EXP_USED),
        ("qwen4exp.expert_feed_forward_length", 4, FF_EXP),
        ("qwen4exp.expert_shared_feed_forward_length", 4, FF_EXP),
        ("qwen4exp.ssm.conv_kernel", 4, 4),
        ("qwen4exp.ssm.state_size", 4, LD),
        ("qwen4exp.ssm.group_count", 4, HK),
        ("qwen4exp.ssm.time_step_rank", 4, HV),
        ("qwen4exp.ssm.inner_size", 4, V_DIM),
        ("qwen4exp.full_attention_interval", 4, 4),
        ("qwen4exp.hyper_connection.count", 4, HC),
        ("qwen4exp.hyper_connection.low_rank", 4, HC_LR),
        ("qwen4exp.rope.dimension_count", 4, 64),
        ("qwen4exp.rope.freq_base", 6, rope_theta),
    ])
    if has_mtp:
        kv.append(("qwen4exp.nextn_predict_layers", 4, 1))

    compress_ratios = [0 if ((i + 1) % 4 != 0 and i < N_TRUNK) else 4 for i in range(n_out_layers)]
    kv.extend([
        ("qwen4exp.attention.compress_ratios", 9, Arr(10, compress_ratios)),
        ("qwen4exp.ple.layers", 9, Arr(10, [1])),
        ("qwen4exp.ple.ngram_size", 4, 3),
        ("qwen4exp.ple.heads_per_ngram", 4, 8),
        ("qwen4exp.ple.conv_kernel", 4, 4),
        ("qwen4exp.ple.eos_token_id", 4, 248044),
        ("qwen4exp.embedding_length_per_layer_input", 4, PLE_DIM),
        ("qwen4exp.ple.layer_multipliers", 9, Arr(10, ple_mult)),
        ("qwen4exp.ple.head_offsets", 9, Arr(10, ple_offs)),
        ("qwen4exp.ple.head_vocab_sizes", 9, Arr(10, ple_vsz)),
    ])
    kv.extend(build_tokenizer_kv(model_dir, N_VOCAB))

    # Build ordered tensor plan: (gguf_name, gguf_type, gguf_dims, producer_fn)
    plan: list[tuple[str, int, list[int], object]] = []

    def add(name: str, t: int, dims: list[int], fn):
        plan.append((name, t, dims, fn))

    def plain(src_prefix: str, t: int, in_dim: int | None = None, add_one: bool = False):
        def _run():
            arr = store.load_f32(src_prefix, in_dim=in_dim)
            if add_one:
                arr = arr + 1.0
            return q.pack(arr, t)
        return _run

    def flat_f32(src_prefix: str, in_dim: int | None = None):
        def _run():
            arr = store.load_f32(src_prefix, in_dim=in_dim).reshape(-1)
            return q.pack(arr, T_F32)
        return _run

    def perm_rows(src_prefix: str, t: int, in_dim: int | None = None):
        def _run():
            arr = store.load_f32(src_prefix, in_dim=in_dim)
            arr = arr[TILED_ORDER]
            return q.pack(arr, t)
        return _run

    def ssm_a(src_key: str):
        def _run():
            v = store.load_f32(src_key).reshape(HV)
            a = -np.exp(v[TILED_ORDER])
            return q.pack(a, T_F32)
        return _run

    def qkv_vperm(src_prefix: str):
        def _run():
            arr = store.load_f32(src_prefix, in_dim=E)  # [8192, 2048]
            qk = arr[:2 * K_DIM]
            v = arr[2 * K_DIM:].reshape(HV, LD, E)[TILED_ORDER].reshape(V_DIM, E)
            out = np.concatenate([qk, v], axis=0)
            return q.pack(out, dense_t)
        return _run

    def gate_vperm(src_prefix: str):
        def _run():
            arr = store.load_f32(src_prefix, in_dim=E).reshape(HV, LD, E)[TILED_ORDER].reshape(V_DIM, E)
            return q.pack(arr, dense_t)
        return _run

    def out_colperm(src_prefix: str):
        def _run():
            arr = store.load_f32(src_prefix, in_dim=V_DIM).reshape(E, HV, LD)[:, TILED_ORDER, :].reshape(E, V_DIM)
            return q.pack(arr, dense_t)
        return _run

    def gdn_conv_vperm(src_key: str):
        def _run():
            arr = store.load_f32(src_key).reshape(CONV_DIM, 4)
            qk = arr[:2 * K_DIM]
            v = arr[2 * K_DIM:].reshape(HV, LD, 4)[TILED_ORDER].reshape(V_DIM, 4)
            out = np.concatenate([qk, v], axis=0)
            return q.pack(out, T_F32)
        return _run

    def ple_conv(src_key: str):
        def _run():
            arr = store.load_f32(src_key).reshape(HC_DIM, 4)
            return q.pack(arr, T_F32)
        return _run

    def idx_part(src_prefix: str, row0: int, count: int):
        def _run():
            arr = store.load_f32(src_prefix, in_dim=E)[row0:row0 + count]
            return q.pack(arr, dense_t)
        return _run

    def eh_proj():
        def _run():
            e = store.load_f32("mtp.fc_embedding", in_dim=E)  # [2048, 2048]
            h = store.load_f32("mtp.fc_hidden", in_dim=E)     # [2048, 2048]
            cat = np.concatenate([e, h], axis=1)               # [2048, 4096]
            return q.pack(cat, eh_t)
        return _run

    # Global tensors
    add("token_embd.weight", head_t, [E, N_VOCAB], plain("language_model.model.embed_tokens", head_t, E))
    add("output.weight", head_t, [E, N_VOCAB], plain("language_model.lm_head", head_t, E))
    add("output_hc_norm.weight", T_F32, [HC_DIM], plain("language_model.model.hyper_connection_mixer.hc_norm", T_F32))
    add("output_hc_down.weight", hc_t, [HC_DIM, HC_LR], plain("language_model.model.hyper_connection_mixer.input_mix_weight_down", hc_t))
    add("output_hc_up.weight", hc_t, [HC_LR, HC_DIM], plain("language_model.model.hyper_connection_mixer.input_mix_weight_up", hc_t))

    # Trunk layers 0..39
    for n in range(N_TRUNK):
        P = f"language_model.model.layers.{n}."
        B = f"blk.{n}."
        add(B + "hc_attn_norm.weight", T_F32, [HC_DIM], plain(P + "attn_hyper_connection.hc_norm", T_F32))
        add(B + "hc_attn_down.weight", hc_t, [HC_DIM, HC_LR], plain(P + "attn_hyper_connection.input_mix_weight_down", hc_t))
        add(B + "hc_attn_up.weight", hc_t, [HC_LR, HC_DIM], plain(P + "attn_hyper_connection.input_mix_weight_up", hc_t))
        add(B + "hc_attn_inject.weight", hc_t, [HC_DIM, HC], plain(P + "attn_hyper_connection.block_inject_weight", hc_t))
        add(B + "hc_ffn_norm.weight", T_F32, [HC_DIM], plain(P + "mlp_hyper_connection.hc_norm", T_F32))
        add(B + "hc_ffn_down.weight", hc_t, [HC_DIM, HC_LR], plain(P + "mlp_hyper_connection.input_mix_weight_down", hc_t))
        add(B + "hc_ffn_up.weight", hc_t, [HC_LR, HC_DIM], plain(P + "mlp_hyper_connection.input_mix_weight_up", hc_t))
        add(B + "hc_ffn_inject.weight", hc_t, [HC_DIM, HC], plain(P + "mlp_hyper_connection.block_inject_weight", hc_t))

        if (n + 1) % 4 != 0:
            add(B + "attn_qkv.weight", dense_t, [E, CONV_DIM], qkv_vperm(P + "linear_attn.in_proj_qkv"))
            add(B + "attn_gate.weight", dense_t, [E, V_DIM], gate_vperm(P + "linear_attn.in_proj_z"))
            add(B + "ssm_out.weight", dense_t, [V_DIM, E], out_colperm(P + "linear_attn.out_proj"))
            add(B + "ssm_alpha.weight", T_F32, [E, HV], perm_rows(P + "linear_attn.in_proj_a", T_F32, E))
            add(B + "ssm_beta.weight", T_F32, [E, HV], perm_rows(P + "linear_attn.in_proj_b", T_F32, E))
            add(B + "ssm_a", T_F32, [HV], ssm_a(P + "linear_attn.A_log"))
            add(B + "ssm_dt.bias", T_F32, [HV], perm_rows(P + "linear_attn.dt_bias", T_F32))
            add(B + "ssm_norm.weight", T_F32, [LD], plain(P + "linear_attn.norm", T_F32))
            add(B + "ssm_conv1d.weight", T_F32, [4, CONV_DIM], gdn_conv_vperm(P + "linear_attn.conv1d.weight"))
        else:
            add(B + "attn_q.weight", dense_t, [E, 2 * Q_DIM], plain(P + "self_attn.q_proj", dense_t, E))
            add(B + "attn_k.weight", dense_t, [E, KV_DIM], plain(P + "self_attn.k_proj", dense_t, E))
            add(B + "attn_v.weight", dense_t, [E, KV_DIM], plain(P + "self_attn.v_proj", dense_t, E))
            add(B + "attn_output.weight", dense_t, [Q_DIM, E], plain(P + "self_attn.o_proj", dense_t, Q_DIM))
            add(B + "attn_q_norm.weight", T_F32, [HD], plain(P + "self_attn.q_norm", T_F32))
            add(B + "attn_k_norm.weight", T_F32, [HD], plain(P + "self_attn.k_norm", T_F32))
            add(B + "indexer.q_proj.weight", dense_t, [E, IDX_H * IDX_D], idx_part(P + "self_attn.indexer.index_qk_proj", 0, IDX_H * IDX_D))
            add(B + "indexer.k_proj.weight", dense_t, [E, IDX_D], idx_part(P + "self_attn.indexer.index_qk_proj", IDX_H * IDX_D, IDX_D))
            add(B + "indexer.q_norm.weight", T_F32, [IDX_D], plain(P + "self_attn.indexer.q_layernorm", T_F32))
            add(B + "indexer.k_norm.weight", T_F32, [IDX_D], plain(P + "self_attn.indexer.k_layernorm", T_F32))

        if n == 1:
            add(B + "ple_key.weight", dense_t, [E, HC_DIM], plain(P + "ple.key_proj", dense_t, E))
            add(B + "ple_value.weight", dense_t, [E, E], plain(P + "ple.value_proj", dense_t, E))
            add(B + "ple_norm_key.weight", T_F32, [HC_DIM], plain(P + "ple.norm_key", T_F32))
            add(B + "ple_norm_query.weight", T_F32, [HC_DIM], plain(P + "ple.norm_query", T_F32))
            add(B + "ple_norm_conv.weight", T_F32, [HC_DIM], plain(P + "ple.norm_conv", T_F32))
            add(B + "ple_conv1d.weight", T_F32, [4, HC_DIM], ple_conv(P + "ple.conv_weight"))

        add(B + "ffn_gate_inp.weight", T_F32, [E, N_EXP], plain(P + "mlp.gate", T_F32, E))
        if not dual_tier:
            add(B + "ffn_gate_exps.weight", T_Q4_K, [E, FF_EXP, N_EXP], plain(P + "mlp.switch_mlp.gate_proj", T_Q4_K, E))
            add(B + "ffn_up_exps.weight", T_Q4_K, [E, FF_EXP, N_EXP], plain(P + "mlp.switch_mlp.up_proj", T_Q4_K, E))
            add(B + "ffn_down_exps.weight", down_t, [FF_EXP, E, N_EXP], plain(P + "mlp.switch_mlp.down_proj", down_t, FF_EXP))
        add(B + "ffn_gate_shexp.weight", dense_t, [E, FF_EXP], plain(P + "mlp.shared_expert.gate_proj", dense_t, E))
        add(B + "ffn_up_shexp.weight", dense_t, [E, FF_EXP], plain(P + "mlp.shared_expert.up_proj", dense_t, E))
        add(B + "ffn_down_shexp.weight", sh_down_t, [FF_EXP, E], plain(P + "mlp.shared_expert.down_proj", sh_down_t, FF_EXP))
        add(B + "ffn_gate_inp_shexp.weight", T_F32, [E], flat_f32(P + "mlp.shared_expert_gate", E))

    # MTP layer 40
    if has_mtp:
        M = "mtp.layers.0."
        C = f"blk.{N_TRUNK}."
        add(C + "hc_attn_norm.weight", T_F32, [HC_DIM], plain(M + "attn_hyper_connection.hc_norm", T_F32))
        add(C + "hc_attn_down.weight", hc_t, [HC_DIM, HC_LR], plain(M + "attn_hyper_connection.input_mix_weight_down", hc_t))
        add(C + "hc_attn_up.weight", hc_t, [HC_LR, HC_DIM], plain(M + "attn_hyper_connection.input_mix_weight_up", hc_t))
        add(C + "hc_attn_inject.weight", hc_t, [HC_DIM, HC], plain(M + "attn_hyper_connection.block_inject_weight", hc_t))
        add(C + "hc_ffn_norm.weight", T_F32, [HC_DIM], plain(M + "mlp_hyper_connection.hc_norm", T_F32))
        add(C + "hc_ffn_down.weight", hc_t, [HC_DIM, HC_LR], plain(M + "mlp_hyper_connection.input_mix_weight_down", hc_t))
        add(C + "hc_ffn_up.weight", hc_t, [HC_LR, HC_DIM], plain(M + "mlp_hyper_connection.input_mix_weight_up", hc_t))
        add(C + "hc_ffn_inject.weight", hc_t, [HC_DIM, HC], plain(M + "mlp_hyper_connection.block_inject_weight", hc_t))

        add(C + "attn_q.weight", dense_t, [E, 2 * Q_DIM], plain(M + "self_attn.q_proj", dense_t, E))
        add(C + "attn_k.weight", dense_t, [E, KV_DIM], plain(M + "self_attn.k_proj", dense_t, E))
        add(C + "attn_v.weight", dense_t, [E, KV_DIM], plain(M + "self_attn.v_proj", dense_t, E))
        add(C + "attn_output.weight", dense_t, [Q_DIM, E], plain(M + "self_attn.o_proj", dense_t, Q_DIM))
        add(C + "attn_q_norm.weight", T_F32, [HD], plain(M + "self_attn.q_norm", T_F32))
        add(C + "attn_k_norm.weight", T_F32, [HD], plain(M + "self_attn.k_norm", T_F32))
        add(C + "indexer.q_proj.weight", dense_t, [E, IDX_H * IDX_D], idx_part(M + "self_attn.indexer.index_qk_proj", 0, IDX_H * IDX_D))
        add(C + "indexer.k_proj.weight", dense_t, [E, IDX_D], idx_part(M + "self_attn.indexer.index_qk_proj", IDX_H * IDX_D, IDX_D))
        add(C + "indexer.q_norm.weight", T_F32, [IDX_D], plain(M + "self_attn.indexer.q_layernorm", T_F32))
        add(C + "indexer.k_norm.weight", T_F32, [IDX_D], plain(M + "self_attn.indexer.k_layernorm", T_F32))

        add(C + "ffn_gate_inp.weight", T_F32, [E, N_EXP], plain(M + "mlp.gate", T_F32, E))
        add(C + "ffn_gate_exps.weight", T_Q4_K, [E, FF_EXP, N_EXP], plain(M + "mlp.switch_mlp.gate_proj", T_Q4_K, E))
        add(C + "ffn_up_exps.weight", T_Q4_K, [E, FF_EXP, N_EXP], plain(M + "mlp.switch_mlp.up_proj", T_Q4_K, E))
        add(C + "ffn_down_exps.weight", down_t, [FF_EXP, E, N_EXP], plain(M + "mlp.switch_mlp.down_proj", down_t, FF_EXP))
        add(C + "ffn_gate_shexp.weight", dense_t, [E, FF_EXP], plain(M + "mlp.shared_expert.gate_proj", dense_t, E))
        add(C + "ffn_up_shexp.weight", dense_t, [E, FF_EXP], plain(M + "mlp.shared_expert.up_proj", dense_t, E))
        add(C + "ffn_down_shexp.weight", sh_down_t, [FF_EXP, E], plain(M + "mlp.shared_expert.down_proj", sh_down_t, FF_EXP))
        add(C + "ffn_gate_inp_shexp.weight", T_F32, [E], flat_f32(M + "mlp.shared_expert_gate", E))

        add(C + "nextn.eh_proj.weight", eh_t, [2 * E, E], eh_proj())
        # pre_fc_norm_embedding & pre_fc_norm_hidden ship raw zero-centered in mtp.safetensors -> fold +1
        add(C + "nextn.enorm.weight", T_F32, [E], plain("mtp.pre_fc_norm_embedding", T_F32, add_one=True))
        add(C + "nextn.hnorm.weight", T_F32, [HC_DIM], plain("mtp.pre_fc_norm_hidden", T_F32, add_one=True))
        add(C + "nextn.hc_head_norm.weight", T_F32, [HC_DIM], plain("mtp.hyper_connection_mixer.hc_norm", T_F32))
        add(C + "nextn.hc_head_down.weight", hc_t, [HC_DIM, HC_LR], plain("mtp.hyper_connection_mixer.input_mix_weight_down", hc_t))
        add(C + "nextn.hc_head_up.weight", hc_t, [HC_LR, HC_DIM], plain("mtp.hyper_connection_mixer.input_mix_weight_up", hc_t))

    # Compute exact aligned offsets
    infos = []
    off = 0
    for name, t, dims, fn in plan:
        off = align_up(off, ALIGN)
        nbytes = tnbytes(t, math.prod(dims))
        infos.append((name, t, dims, off, nbytes, fn))
        off += nbytes

    header = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, len(infos), len(kv)))
    for k, t, v in kv:
        header.extend(kv_bytes(k, t, v))
    for name, t, dims, off_, nbytes, _ in infos:
        header.extend(w_str(name) + struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", t, off_))
    data_start = align_up(len(header), ALIGN)
    header.extend(b"\0" * (data_start - len(header)))

    total_est = data_start + off
    print(f"Converting {model_title}: {len(infos)} tensors, estimated GGUF size {total_est / (1024**3):.2f} GiB", flush=True)

    tmp_path = out_path.with_name(out_path.name + ".incomplete")
    t0 = time.time()
    written = 0
    with tmp_path.open("wb", buffering=16 << 20) as f:
        f.write(header)
        for i, (name, t, dims, off_, nbytes, fn) in enumerate(infos):
            cur = f.tell() - data_start
            if off_ > cur:
                f.write(b"\0" * (off_ - cur))
            payload = fn()
            if len(payload) != nbytes:
                raise RuntimeError(f"{name}: payload {len(payload)} != expected {nbytes}")
            f.write(payload)
            written += nbytes
            if name.endswith("ffn_down_exps.weight") or name.endswith("ffn_gate_inp_shexp.weight") and (i % 100 < 20) or i < 5 or i == len(infos) - 1:
                dt = time.time() - t0
                print(f"  [{i+1:4d}/{len(infos)}] {name:36s} {written/(1024**3):6.2f} GiB ({dt:5.1f}s)", flush=True)

    os.replace(tmp_path, out_path)
    print(f"Wrote {out_path} ({out_path.stat().st_size / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Local MTPLX Qwen4-35B-A3B model directory")
    ap.add_argument("--out", required=True, help="Output DS4 GGUF path")
    ap.add_argument("--down", choices=["q4_k", "mxfp4"], default="q4_k")
    ap.add_argument("--dense", choices=["q8_0", "q4_0", "q4_k"], default="q8_0")
    ap.add_argument("--head-q4", action="store_true", help="Also pack token_embd + lm_head as Q4_0 when --dense q4_0")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument(
        "--quants-lib",
        default=str(Path(__file__).resolve().parent / "libds4quants.dylib"),
    )
    args = ap.parse_args()
    convert_qwen4_35b(args)


if __name__ == "__main__":
    main()
