#!/usr/bin/env bash
# Launch or switch between local DS4 models wired into Pi (~/.pi/agent/models.json).
# Automatically stops any existing ds4-server first so both models never load
# simultaneously on a 64 GB Apple Silicon Mac.
#
# Usage:
#   ./tools/serve_pi.sh qwen4        # Qwen4 35B-A3B on 127.0.0.1:8081 (~24 GiB RAM)
#   ./tools/serve_pi.sh flash-next   # Qwen3.8 Flash-Next 125B Dual-Tier on 127.0.0.1:8082 (~35 GiB RAM)
#   ./tools/serve_pi.sh stop         # Stop any running ds4-server
#   ./tools/serve_pi.sh status       # Show currently running ds4-server

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="${HOME}/.ds4/ds4-server.pid"
mkdir -p "${HOME}/.ds4"

stop_existing() {
    if [[ -f "${PID_FILE}" ]]; then
        local old_pid
        old_pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
        if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
            echo "[ds4-pi] Stopping existing ds4-server (pid ${old_pid})..."
            kill -INT "${old_pid}" 2>/dev/null || true
            for _ in $(seq 1 40); do
                kill -0 "${old_pid}" 2>/dev/null || break
                sleep 0.2
            done
            kill -9 "${old_pid}" 2>/dev/null || true
        fi
        rm -f "${PID_FILE}"
    fi
    # Also stop any stray ds4-server bound to Pi ports 8081/8082.
    for p in 8081 8082; do
        local pids
        pids="$(lsof -tiTCP:${p} -sTCP:LISTEN 2>/dev/null || true)"
        if [[ -n "${pids}" ]]; then
            echo "[ds4-pi] Stopping listener on port ${p} (pid ${pids})..."
            kill -INT ${pids} 2>/dev/null || true
            sleep 0.5
        fi
    done
}

cmd="${1:-}"
case "${cmd}" in
    stop)
        stop_existing
        echo "[ds4-pi] Stopped."
        exit 0
        ;;
    status)
        for p in 8081 8082; do
            if curl -fsS "http://127.0.0.1:${p}/v1/models" >/dev/null 2>&1; then
                echo "[ds4-pi] LIVE on 127.0.0.1:${p}"
                curl -fsS "http://127.0.0.1:${p}/v1/models"
                echo
            fi
        done
        exit 0
        ;;
    qwen4|qwen4-35b)
        MODEL="${REPO_DIR}/gguf/Qwen4-35B-A3B-Q4K-Q8.gguf"
        PORT="${DS4_PORT:-8081}"
        CTX="${DS4_CTX:-65536}"
        KV_DIR="${HOME}/.ds4/server-kv-qwen4"
        PI_MODEL="ds4-qwen4/qwen4-35b-a3b"
        ;;
    flash-next|flash|125b)
        MODEL="${REPO_DIR}/gguf/Flash-Next-125B-DualTier-ds4.gguf"
        PORT="${DS4_PORT:-8082}"
        CTX="${DS4_CTX:-32768}"
        KV_DIR="${HOME}/.ds4/server-kv-flash-next"
        PI_MODEL="ds4-flash-next/qwen3.8-flash-next"
        export DS4_DUAL_TIER_HOT_SLOTS="${DS4_DUAL_TIER_HOT_SLOTS:-80}"
        export DS4_DUAL_TIER_PREFILL_WARM_K="${DS4_DUAL_TIER_PREFILL_WARM_K:-48}"
        export DS4_DUAL_TIER_PREFILL_SYNC="${DS4_DUAL_TIER_PREFILL_SYNC:-1}"
        ;;
    *)
        echo "Usage: $0 {qwen4|flash-next|status|stop}" >&2
        exit 1
        ;;
esac

if [[ ! -f "${MODEL}" ]]; then
    echo "[ds4-pi] Missing GGUF: ${MODEL}" >&2
    exit 1
fi

stop_existing
mkdir -p "${KV_DIR}"

echo "[ds4-pi] Launching ${MODEL} on http://127.0.0.1:${PORT}/v1 (ctx=${CTX})"
echo "[ds4-pi] In Pi, run: pi --model ${PI_MODEL}   (or switch via /model)"

cd "${REPO_DIR}"
echo "$$" > "${PID_FILE}"
exec "${REPO_DIR}/ds4-server" \
    -m "${MODEL}" \
    --metal \
    --mtp \
    --ctx "${CTX}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --kv-disk-dir "${KV_DIR}" \
    --kv-disk-space-mb 4096
