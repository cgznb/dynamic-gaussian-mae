#!/usr/bin/env bash
# Manager script for the Zenith low-priority preemption auto-resume watchdog.
#
# Subcommands:
#   bash run_zenith_lp_watchdog.sh dry-run   # Single read-only check against live Zenith API
#   bash run_zenith_lp_watchdog.sh once      # Single live reconcile & auto-resume pass
#   bash run_zenith_lp_watchdog.sh run       # Run foreground loop (for daemon managers / systemd / supervisor)
#   bash run_zenith_lp_watchdog.sh start     # Start detached background daemon (polls every 120s)
#   bash run_zenith_lp_watchdog.sh stop      # Stop background daemon cleanly
#   bash run_zenith_lp_watchdog.sh status    # Show daemon PID + managed task state
#   bash run_zenith_lp_watchdog.sh logs      # Tail last 40 lines of watchdog log
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${GMAE_PYTHON:-${REPO_DIR}/.venv/bin/python}"
SCRIPT="${REPO_DIR}/scripts/zenith_lp_watchdog.py"
MANIFEST="${GMAE_WATCHDOG_MANIFEST:-${REPO_DIR}/configs/zenith_lp_watchdog_manifest.json}"
STATE_DIR="${GMAE_WATCHDOG_STATE_DIR:-/projects/xts0030/public/cxx/gaussian_mae/watchdog}"
INTERVAL="${GMAE_WATCHDOG_INTERVAL:-120}"
PID_FILE="${STATE_DIR}/watchdog.pid"
LOG_FILE="${STATE_DIR}/watchdog.log"

mkdir -p "$STATE_DIR"

is_running() {
    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid="$(cat "$PID_FILE" 2>/dev/null || true)"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

case "${1:-}" in
    dry-run)
        shift
        exec "$PYTHON_BIN" -u "$SCRIPT" --manifest "$MANIFEST" --state-dir "$STATE_DIR" --once --dry-run "$@"
        ;;
    once)
        shift
        exec "$PYTHON_BIN" -u "$SCRIPT" --manifest "$MANIFEST" --state-dir "$STATE_DIR" --once "$@"
        ;;
    run)
        shift
        if is_running; then
            echo "Watchdog already running (PID=$(cat "$PID_FILE")). Log: $LOG_FILE"
            exit 0
        fi
        echo "$$" > "$PID_FILE"
        exec "$PYTHON_BIN" -u "$SCRIPT" \
            --manifest "$MANIFEST" \
            --state-dir "$STATE_DIR" \
            --interval "$INTERVAL" \
            "$@" >>"$LOG_FILE" 2>&1
        ;;
    start)
        shift
        if is_running; then
            echo "Watchdog already running (PID=$(cat "$PID_FILE")). Log: $LOG_FILE"
            exit 0
        fi
        if command -v setsid >/dev/null 2>&1; then
            setsid "$PYTHON_BIN" -u "$SCRIPT" \
                --manifest "$MANIFEST" \
                --state-dir "$STATE_DIR" \
                --interval "$INTERVAL" \
                "$@" </dev/null >>"$LOG_FILE" 2>&1 &
        else
            nohup "$PYTHON_BIN" -u "$SCRIPT" \
                --manifest "$MANIFEST" \
                --state-dir "$STATE_DIR" \
                --interval "$INTERVAL" \
                "$@" </dev/null >>"$LOG_FILE" 2>&1 &
        fi
        new_pid=$!
        echo "$new_pid" > "$PID_FILE"
        sleep 1
        if kill -0 "$new_pid" 2>/dev/null; then
            echo "Watchdog started (PID=${new_pid}, interval=${INTERVAL}s). Log: ${LOG_FILE}"
        else
            echo "ERROR: Watchdog failed to stay running. Tail of ${LOG_FILE}:" >&2
            tail -n 20 "$LOG_FILE" >&2 || true
            exit 1
        fi
        ;;
    stop)
        if is_running; then
            pid="$(cat "$PID_FILE")"
            kill "$pid"
            for _ in $(seq 1 15); do
                kill -0 "$pid" 2>/dev/null || break
                sleep 0.5
            done
            rm -f "$PID_FILE"
            echo "Watchdog stopped (PID=${pid})."
        else
            rm -f "$PID_FILE"
            echo "Watchdog is not running."
        fi
        ;;
    status)
        if is_running; then
            echo "Daemon: RUNNING (PID=$(cat "$PID_FILE")) | Log: $LOG_FILE"
        else
            echo "Daemon: STOPPED | Log: $LOG_FILE"
        fi
        "$PYTHON_BIN" "$SCRIPT" --manifest "$MANIFEST" --state-dir "$STATE_DIR" --status
        ;;
    logs)
        tail -n "${2:-40}" "$LOG_FILE"
        ;;
    *)
        echo "Usage: $0 {dry-run|once|run|start|stop|status|logs [N]}" >&2
        exit 2
        ;;
esac
