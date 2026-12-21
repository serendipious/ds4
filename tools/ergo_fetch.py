#!/usr/bin/env python3
"""Resumable, low-RAM, parallel HTTPS range downloader for Ergo-IQ2_XXS-Q2_K.gguf.

Avoids hf_xet's 8+ GB RAM spikes, hung sockets, and non-resumable .incomplete restarts.
Writes chunks directly to <dest>.part and tracks completed 16 MiB chunks in <dest>.bitmap.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

EXPECTED_BYTES = 368_112_467_968
DEFAULT_URL = "https://huggingface.co/antirez/ergo-gguf/resolve/main/Ergo-IQ2_XXS-Q2_K.gguf"
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "gguf" / "Ergo-IQ2_XXS-Q2_K.gguf"
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB -> 21,942 chunks


def load_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.is_file():
        return tok_path.read_text().strip()
    return ""


class SignedUrlCache:
    def __init__(self, url: str, token: str, ttl_s: float = 1200.0):
        self.url = url
        self.token = token
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._cdn_url = ""
        self._expires_at = 0.0

    def get(self, force_refresh: bool = False) -> str:
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._cdn_url and now < self._expires_at:
                return self._cdn_url
            headers = {"User-Agent": "ds4-ergo-fetch/1.0"}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            req = urllib.request.Request(self.url, headers=headers, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as resp:
                self._cdn_url = resp.geturl()
            self._expires_at = time.monotonic() + self.ttl_s
            return self._cdn_url


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=16)
    args = ap.parse_args()

    dest: Path = args.dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == EXPECTED_BYTES:
        print(f"Already complete: {dest} ({EXPECTED_BYTES} bytes)", flush=True)
        return 0

    chunk_bytes = args.chunk_mb * 1024 * 1024
    total_chunks = (EXPECTED_BYTES + chunk_bytes - 1) // chunk_bytes
    part_path = Path(str(dest) + ".part")
    bitmap_path = Path(str(dest) + ".bitmap")

    if bitmap_path.exists() and bitmap_path.stat().st_size == total_chunks:
        bitmap = bytearray(bitmap_path.read_bytes())
    else:
        bitmap = bytearray(total_chunks)
        bitmap_path.write_bytes(bitmap)

    # Open or create writable .part file; bypass macOS unified page cache on 343 GiB write
    fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        import fcntl
        fcntl.fcntl(fd, 48, 1)  # F_NOCACHE on macOS
    except Exception:
        pass
    st = os.fstat(fd)
    if st.st_size > EXPECTED_BYTES:
        os.ftruncate(fd, EXPECTED_BYTES)

    done_chunks = sum(1 for b in bitmap if b == 1)
    pending = [i for i in range(total_chunks) if bitmap[i] != 1]
    token = load_token()
    url_cache = SignedUrlCache(args.url, token)

    print(
        f"Resuming {dest.name}: {done_chunks}/{total_chunks} chunks done "
        f"({done_chunks * chunk_bytes / (1 << 30):.2f} / {EXPECTED_BYTES / (1 << 30):.2f} GiB), "
        f"workers={args.workers}, auth={'yes' if token else 'no'}",
        flush=True,
    )

    state_lock = threading.Lock()
    bytes_session = 0
    chunks_session = 0
    last_flush = time.monotonic()
    last_log = time.monotonic()
    t_start = time.monotonic()
    stop_flag = threading.Event()

    def fetch_chunk(idx: int) -> None:
        nonlocal bytes_session, chunks_session, last_flush, last_log, done_chunks
        start = idx * chunk_bytes
        end = min(start + chunk_bytes, EXPECTED_BYTES) - 1
        expected_len = end - start + 1

        backoff = 1.0
        for attempt in range(1, 25):
            if stop_flag.is_set():
                return
            try:
                cdn_url = url_cache.get(force_refresh=(attempt > 1))
                req = urllib.request.Request(
                    cdn_url,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "User-Agent": "ds4-ergo-fetch/1.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    buf = bytearray()
                    while len(buf) < expected_len:
                        piece = resp.read(min(1024 * 1024, expected_len - len(buf)))
                        if not piece:
                            break
                        buf.extend(piece)
                if len(buf) != expected_len:
                    raise IOError(f"short read: {len(buf)} != {expected_len}")

                # Atomic positional write via pwrite (thread-safe!)
                mv = memoryview(buf)
                written = 0
                while written < expected_len:
                    n = os.pwrite(fd, mv[written:], start + written)
                    if n <= 0:
                        raise IOError("pwrite returned 0")
                    written += n

                now = time.monotonic()
                with state_lock:
                    bitmap[idx] = 1
                    done_chunks += 1
                    chunks_session += 1
                    bytes_session += expected_len
                    if now - last_flush >= 15.0 or done_chunks == total_chunks:
                        tmp = Path(str(bitmap_path) + ".tmp")
                        tmp.write_bytes(bitmap)
                        tmp.replace(bitmap_path)
                        last_flush = now
                    if now - last_log >= 20.0 or done_chunks == total_chunks:
                        dt = max(now - t_start, 1e-3)
                        mb_s = (bytes_session / 1e6) / dt
                        done_gib = min(done_chunks * chunk_bytes, EXPECTED_BYTES) / (1 << 30)
                        rem_mb = max(0.0, (EXPECTED_BYTES - min(done_chunks * chunk_bytes, EXPECTED_BYTES)) / 1e6)
                        eta_min = (rem_mb / mb_s) / 60.0 if mb_s > 0.1 else 9999.0
                        print(
                            f"[{done_chunks}/{total_chunks}] {done_gib:.2f} / 342.83 GiB "
                            f"({100.0 * done_chunks / total_chunks:.1f}%) | "
                            f"avg {mb_s:.2f} MB/s | ETA {eta_min:.0f} min",
                            flush=True,
                        )
                        last_log = now
                return
            except Exception as exc:
                if attempt in (1, 5, 10, 20):
                    print(f"chunk {idx} attempt {attempt} failed: {exc}; retrying in {backoff:.1f}s", file=sys.stderr, flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 1.6, 30.0)
        stop_flag.set()
        raise RuntimeError(f"chunk {idx} failed after 24 attempts")

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_chunk, i) for i in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    finally:
        tmp = Path(str(bitmap_path) + ".tmp")
        tmp.write_bytes(bitmap)
        tmp.replace(bitmap_path)
        os.fsync(fd)
        os.close(fd)

    final_size = part_path.stat().st_size
    if final_size != EXPECTED_BYTES or sum(1 for b in bitmap if b == 1) != total_chunks:
        print(f"ERROR: incomplete file ({final_size} vs {EXPECTED_BYTES})", file=sys.stderr, flush=True)
        return 1

    part_path.replace(dest)
    bitmap_path.unlink(missing_ok=True)
    link_path = dest.parent.parent / "ds4flash.gguf"
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    link_path.symlink_to(dest)
    print(f"COMPLETE: {dest} ({final_size} bytes) linked at {link_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
