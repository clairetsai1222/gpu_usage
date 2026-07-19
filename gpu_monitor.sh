#!/bin/bash

LOG_DIR="log"
SUMMARY_LOG="$LOG_DIR/gpu_daily_summary.log"
INTERVAL=5
GPU_BURNER_SCRIPT="gpu_burner.py"
GPU_BURNER_PID_FILE="$LOG_DIR/gpu_burner.pid"
# Changed CONDA_ENV_NAME to CONDA_ENV_PATH to match subsequent variable calls
CONDA_ENV_PATH="/inspire/hdd/project/emotionalcomputing/liujiali-253208120279/DepthNav/.conda_env/geotrain"
RESTRICTED_START_HOUR=18
RESTRICTED_END_HOUR=21
BURNER_TARGET_UTILIZATION=80
BURNER_POLL_SECONDS=2.0
BURNER_STOP_UTILIZATION_THRESHOLD=90
BURNER_STOP_MEMORY_THRESHOLD_MIB=64

mkdir -p "$LOG_DIR"

CURRENT_DATE=$(date +%Y%m%d)
LOG_FILE="$LOG_DIR/gpu_usage_${CURRENT_DATE}.log"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

trim() {
    local value="$*"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    printf '%s' "$value"
}

log_message() {
    echo "$(date '+%F %T'): $*" | tee -a "$LOG_FILE"
}

require_command() {
    local command_name="$1"
    if ! command -v "$command_name" >/dev/null 2>&1; then
        log_message "ERROR: required command '$command_name' is not available."
        exit 1
    fi
}

read_burner_pid() {
    if [ ! -f "$GPU_BURNER_PID_FILE" ]; then
        return 1
    fi

    local burner_pid
    burner_pid=$(tr -d '[:space:]' < "$GPU_BURNER_PID_FILE")
    if [[ ! "$burner_pid" =~ ^[0-9]+$ ]]; then
        log_message "WARNING: invalid burner PID file content, cleaning up."
        rm -f "$GPU_BURNER_PID_FILE"
        return 1
    fi

    if ! ps -p "$burner_pid" >/dev/null 2>&1; then
        log_message "WARNING: stale burner PID $burner_pid detected, cleaning up."
        rm -f "$GPU_BURNER_PID_FILE"
        return 1
    fi

    printf '%s' "$burner_pid"
    return 0
}

refresh_gpu_metadata() {
    mapfile -t GPU_LINES < <(nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
    if [ "${#GPU_LINES[@]}" -eq 0 ]; then
        log_message "ERROR: unable to read GPU information from nvidia-smi."
        return 1
    fi

    GPU_COUNT="${#GPU_LINES[@]}"
    LAST_GPU_INDEX=$((GPU_COUNT - 1))
    return 0
}

get_compute_app_lines() {
    APP_LINES=()
    while IFS= read -r app_line; do
        if [ -n "$(trim "$app_line")" ] && [[ "$app_line" != *"No running compute processes found"* ]]; then
            APP_LINES+=("$app_line")
        fi
    done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null)
}

is_restricted_time() {
    local current_hour
    current_hour=$(date +%H)
    if [ "$RESTRICTED_START_HOUR" -le "$RESTRICTED_END_HOUR" ]; then
        [ "$current_hour" -ge "$RESTRICTED_START_HOUR" ] && [ "$current_hour" -lt "$RESTRICTED_END_HOUR" ]
    else
        [ "$current_hour" -ge "$RESTRICTED_START_HOUR" ] || [ "$current_hour" -lt "$RESTRICTED_END_HOUR" ]
    fi
}

calculate_daily_usage() {
    local day_to_calculate="$1"
    local day_log="$LOG_DIR/gpu_usage_${day_to_calculate}.log"
    local total_seconds_in_day=86400
    local usage_intervals=0

    if [ -f "$day_log" ]; then
        usage_intervals=$(grep -c "GPU in use" "$day_log" 2>/dev/null || true)
    fi

    local used_seconds=$((usage_intervals * INTERVAL))
    local usage_percentage
    usage_percentage=$(awk "BEGIN {printf \"%.2f\", ($used_seconds / $total_seconds_in_day) * 100}")

    {
        echo "---"
        echo "$(date '+%F %T'): Daily GPU usage summary for ${day_to_calculate}:"
        echo "  Total GPU usage time: $((used_seconds / 3600)) hours $(((used_seconds % 3600) / 60)) minutes $((used_seconds % 60)) seconds"
        echo "  GPU usage percentage: ${usage_percentage}%"
        echo "---"
    } | tee -a "$SUMMARY_LOG"
}

validate_runtime() {
    require_command "nvidia-smi"
    require_command "conda"
    require_command "python"

    # Replaced conda env list with a directory check for prefix environments
    if [ ! -d "${CONDA_ENV_PATH}" ]; then
        log_message "ERROR: conda environment path '${CONDA_ENV_PATH}' was not found."
        exit 1
    fi

    if ! conda run -p "$CONDA_ENV_PATH" python -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        log_message "ERROR: unable to import torch with CUDA enabled in conda env '${CONDA_ENV_PATH}'."
        exit 1
    fi
}

start_gpu_burner() {
    local burner_pid
    if burner_pid=$(read_burner_pid); then
        log_message "GPU burner is already running with PID ${burner_pid}."
        return 0
    fi

    local burner_path="${SCRIPT_DIR}/${GPU_BURNER_SCRIPT}"
    if [ ! -f "$burner_path" ]; then
        log_message "ERROR: burner script not found at ${burner_path}."
        return 1
    fi

    log_message "Starting GPU burner on GPU ${LAST_GPU_INDEX} with target utilization ${BURNER_TARGET_UTILIZATION}%."

    nohup env \
        GPU_BURNER_TARGET_UTILIZATION="$BURNER_TARGET_UTILIZATION" \
        GPU_BURNER_POLL_SECONDS="$BURNER_POLL_SECONDS" \
        conda run -p "$CONDA_ENV_PATH" python "$burner_path" "$LAST_GPU_INDEX" "$GPU_BURNER_PID_FILE" \
        >> "$LOG_DIR/gpu_burner.stdout.log" 2>&1 &

    sleep 3

    if burner_pid=$(read_burner_pid); then
        log_message "GPU burner started with PID ${burner_pid}."
        return 0
    fi

    log_message "ERROR: burner failed to start or did not create a valid PID file."
    return 1
}

stop_gpu_burner() {
    local burner_pid
    if ! burner_pid=$(read_burner_pid); then
        return 0
    fi

    log_message "Stopping GPU burner PID ${burner_pid}."
    kill "$burner_pid" >/dev/null 2>&1 || true

    for _ in 1 2 3 4 5; do
        if ! ps -p "$burner_pid" >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done

    if ps -p "$burner_pid" >/dev/null 2>&1; then
        log_message "WARNING: burner PID ${burner_pid} did not exit after SIGTERM, sending SIGKILL."
        kill -9 "$burner_pid" >/dev/null 2>&1 || true

        for _ in 1 2 3; do
            if ! ps -p "$burner_pid" >/dev/null 2>&1; then
                break
            fi
            sleep 1
        done

        if ps -p "$burner_pid" >/dev/null 2>&1; then
            log_message "ERROR: burner PID ${burner_pid} is still alive after SIGKILL, GPU memory may not be released."
        fi
    fi

    rm -f "$GPU_BURNER_PID_FILE"
}

cleanup_on_exit() {
    log_message "Monitor exiting, stopping burner if it is still running."
    stop_gpu_burner
}

validate_runtime
refresh_gpu_metadata || exit 1
trap cleanup_on_exit EXIT INT TERM

while true; do
    NEW_DATE=$(date +%Y%m%d)
    if [ "$NEW_DATE" != "$CURRENT_DATE" ]; then
        log_message "Date changed from ${CURRENT_DATE} to ${NEW_DATE}, calculating daily usage."
        calculate_daily_usage "$CURRENT_DATE"
        CURRENT_DATE="$NEW_DATE"
        LOG_FILE="$LOG_DIR/gpu_usage_${CURRENT_DATE}.log"
    fi

    refresh_gpu_metadata || {
        sleep "$INTERVAL"
        continue
    }

    burner_pid=""
    if burner_pid=$(read_burner_pid); then
        :
    else
        burner_pid=""
    fi

    get_compute_app_lines

    echo "$(date '+%F %T'):" | tee -a "$LOG_FILE"

    GPU_IS_USED=false
    EXTERNAL_GPU_USAGE=false
    EXTERNAL_USAGE_DETAILS=()
    TARGET_GPU_ACTIVE=false
    TARGET_GPU_UTILIZATION=0
    TARGET_GPU_EXTERNAL_PROCESS=false
    TARGET_GPU_EXTERNAL_MEMORY=0

    declare -A GPU_UUID_TO_INDEX=()
    for gpu_line in "${GPU_LINES[@]}"; do
        IFS=',' read -r raw_index raw_uuid raw_name raw_util raw_mem_used raw_mem_total <<< "$gpu_line"
        gpu_index=$(trim "$raw_index")
        gpu_uuid=$(trim "$raw_uuid")
        gpu_name=$(trim "$raw_name")
        gpu_util=$(trim "$raw_util")
        gpu_mem_used=$(trim "$raw_mem_used")
        gpu_mem_total=$(trim "$raw_mem_total")

        GPU_UUID_TO_INDEX["$gpu_uuid"]="$gpu_index"

        echo "  GPU ${gpu_index} (${gpu_name}) Usage: ${gpu_util}% | Memory: ${gpu_mem_used} MiB / ${gpu_mem_total} MiB" | tee -a "$LOG_FILE"

        if [ "${gpu_util:-0}" -gt 0 ]; then
            GPU_IS_USED=true
            if [ "$gpu_index" -eq "$LAST_GPU_INDEX" ]; then
                TARGET_GPU_ACTIVE=true
                TARGET_GPU_UTILIZATION="${gpu_util:-0}"
            else
                EXTERNAL_GPU_USAGE=true
                EXTERNAL_USAGE_DETAILS+=("GPU ${gpu_index} utilization is ${gpu_util}%")
            fi
        fi
    done

    for app_line in "${APP_LINES[@]}"; do
        IFS=',' read -r raw_gpu_uuid raw_pid raw_process raw_used_memory <<< "$app_line"
        app_gpu_uuid=$(trim "$raw_gpu_uuid")
        app_pid=$(trim "$raw_pid")
        app_process=$(trim "$raw_process")
        app_used_memory=$(trim "$raw_used_memory")
        app_gpu_index="${GPU_UUID_TO_INDEX[$app_gpu_uuid]}"

        if [[ ! "$app_pid" =~ ^[0-9]+$ ]]; then
            continue
        fi

        if ! ps -p "$app_pid" >/dev/null 2>&1; then
            continue
        fi

        GPU_IS_USED=true
        echo "    Process on GPU ${app_gpu_index}: PID ${app_pid} | ${app_process} | ${app_used_memory} MiB" | tee -a "$LOG_FILE"

        if [ -z "$burner_pid" ] || [ "$app_pid" != "$burner_pid" ]; then
            EXTERNAL_GPU_USAGE=true
            EXTERNAL_USAGE_DETAILS+=("GPU ${app_gpu_index} process ${app_process} (PID ${app_pid}, ${app_used_memory} MiB)")

            if [ "$app_gpu_index" = "$LAST_GPU_INDEX" ] && [[ "$app_used_memory" =~ ^[0-9]+$ ]]; then
                TARGET_GPU_EXTERNAL_PROCESS=true
                TARGET_GPU_EXTERNAL_MEMORY=$((TARGET_GPU_EXTERNAL_MEMORY + app_used_memory))
            fi
        fi
    done

    if [ "$TARGET_GPU_ACTIVE" = true ] && [ -z "$burner_pid" ]; then
        EXTERNAL_GPU_USAGE=true
        EXTERNAL_USAGE_DETAILS+=("target GPU ${LAST_GPU_INDEX} is active while burner is not running")
    fi

    UTILIZATION_TRIGGERED=false
    if [ "$EXTERNAL_GPU_USAGE" = true ] && [ "${TARGET_GPU_UTILIZATION:-0}" -ge "$BURNER_STOP_UTILIZATION_THRESHOLD" ]; then
        UTILIZATION_TRIGGERED=true
    fi

    MEMORY_TRIGGERED=false
    if [ "$TARGET_GPU_EXTERNAL_PROCESS" = true ] && [ "${TARGET_GPU_EXTERNAL_MEMORY:-0}" -ge "$BURNER_STOP_MEMORY_THRESHOLD_MIB" ]; then
        MEMORY_TRIGGERED=true
    fi

    if is_restricted_time; then
        echo "  Restricted time window active (${RESTRICTED_START_HOUR}:00-${RESTRICTED_END_HOUR}:00)." | tee -a "$LOG_FILE"
        stop_gpu_burner
    elif [ "$UTILIZATION_TRIGGERED" = true ] || [ "$MEMORY_TRIGGERED" = true ]; then
        if [ "$UTILIZATION_TRIGGERED" = true ]; then
            echo "  GPU in use by external workload(s), and target GPU ${LAST_GPU_INDEX} reached ${TARGET_GPU_UTILIZATION}% (threshold: ${BURNER_STOP_UTILIZATION_THRESHOLD}%)." | tee -a "$LOG_FILE"
        fi
        if [ "$MEMORY_TRIGGERED" = true ]; then
            echo "  Non-burner process(es) on target GPU ${LAST_GPU_INDEX} hold ${TARGET_GPU_EXTERNAL_MEMORY} MiB (threshold: ${BURNER_STOP_MEMORY_THRESHOLD_MIB} MiB)." | tee -a "$LOG_FILE"
        fi
        for detail in "${EXTERNAL_USAGE_DETAILS[@]}"; do
            echo "    ${detail}" | tee -a "$LOG_FILE"
        done
        stop_gpu_burner
    elif [ "$EXTERNAL_GPU_USAGE" = true ]; then
        echo "  External workload detected, but target GPU ${LAST_GPU_INDEX} is only at ${TARGET_GPU_UTILIZATION}% (< ${BURNER_STOP_UTILIZATION_THRESHOLD}%). Keeping burner running." | tee -a "$LOG_FILE"
        for detail in "${EXTERNAL_USAGE_DETAILS[@]}"; do
            echo "    ${detail}" | tee -a "$LOG_FILE"
        done
    elif [ "$GPU_IS_USED" = true ]; then
        echo "  GPU in use by burner only." | tee -a "$LOG_FILE"
    else
        echo "  No GPU activity detected." | tee -a "$LOG_FILE"
        start_gpu_burner
    fi

    echo "-------------------------------------" | tee -a "$LOG_FILE"
    sleep "$INTERVAL"
done