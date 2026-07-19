#!/bin/bash

LOG_DIR="log"
PID_FILE="$LOG_DIR/gpu_burner.pid"

echo "GPU monitor stop utility"
echo "========================"

stop_pid() {
    local pid="$1"
    local label="$2"

    if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
        echo "Skipping invalid ${label} PID: ${pid}"
        return
    fi

    if ! ps -p "$pid" >/dev/null 2>&1; then
        echo "${label} PID ${pid} is not running."
        return
    fi

    echo "Stopping ${label} PID ${pid}..."
    kill "$pid" >/dev/null 2>&1 || true
}

monitor_pids=$(pgrep -f "/gpu_monitor.sh" 2>/dev/null || true)
if [ -n "$monitor_pids" ]; then
    for pid in $monitor_pids; do
        stop_pid "$pid" "monitor"
    done
else
    echo "No running gpu_monitor.sh process found."
fi

if [ -f "$PID_FILE" ]; then
    burner_pid=$(tr -d '[:space:]' < "$PID_FILE")
    stop_pid "$burner_pid" "burner"
    rm -f "$PID_FILE"
    echo "Removed ${PID_FILE}."
else
    burner_pids=$(pgrep -f "/gpu_burner.py" 2>/dev/null || true)
    if [ -n "$burner_pids" ]; then
        for pid in $burner_pids; do
            stop_pid "$pid" "burner"
        done
    else
        echo "No running gpu_burner.py process found."
    fi
fi

echo "Done."
