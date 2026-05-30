#!/usr/bin/env bash
# Watch and restart the Qwen3-1.7B <- Qwen3-4B DAPO baseline.

set -euo pipefail
ulimit -c 0 || true

TRAIN_SCRIPT=${TRAIN_SCRIPT:-examples/on_policy_distillation_trainer/run_qwen3_1_7b_from_4b_dapo_baseline_fsdp.sh}
LOG_DIR=${LOG_DIR:-$HOME/verl/logs/qwen3_1_7b_from_qwen3_4b_dapo_forward_kl_topk16_4x4_fsdp2_paramoffload}
MAX_RESTARTS=${MAX_RESTARTS:-3}
RESTART_DELAY=${RESTART_DELAY:-60}
GPU_SAMPLE_INTERVAL=${GPU_SAMPLE_INTERVAL:-30}

mkdir -p "$LOG_DIR"

watcher_log="$LOG_DIR/watcher.log"
gpu_log="$LOG_DIR/gpu_util.csv"

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$watcher_log"
}

monitor_gpu() {
    printf 'timestamp,index,utilization.gpu,memory.used,memory.total\n' >> "$gpu_log"
    while true; do
        nvidia-smi \
            --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
            --format=csv,noheader,nounits >> "$gpu_log" 2>> "$watcher_log" || true
        sleep "$GPU_SAMPLE_INTERVAL"
    done
}

cleanup() {
    if [[ -n "${train_pid:-}" ]] && kill -0 "$train_pid" 2>/dev/null; then
        kill "$train_pid" 2>/dev/null || true
    fi
    if [[ -n "${gpu_monitor_pid:-}" ]] && kill -0 "$gpu_monitor_pid" 2>/dev/null; then
        kill "$gpu_monitor_pid" 2>/dev/null || true
    fi
}

terminate() {
    cleanup
    exit 143
}

trap cleanup EXIT
trap terminate INT TERM
trap '' HUP

monitor_gpu &
gpu_monitor_pid=$!
log "GPU monitor started with pid ${gpu_monitor_pid}; samples: ${gpu_log}"

attempt=0
while true; do
    attempt=$((attempt + 1))
    train_log="$LOG_DIR/train_attempt_${attempt}_$(date '+%Y%m%d_%H%M%S').log"
    log "Starting training attempt ${attempt}; log: ${train_log}"

    bash "$TRAIN_SCRIPT" "$@" > "$train_log" 2>&1 &
    train_pid=$!
    log "Training pid ${train_pid}"

    set +e
    wait "$train_pid"
    exit_code=$?
    set -e
    log "Training pid ${train_pid} exited with code ${exit_code}"

    if [[ "$exit_code" -eq 0 ]]; then
        log "Training completed successfully."
        exit 0
    fi

    if [[ "$attempt" -ge "$MAX_RESTARTS" ]]; then
        log "Reached MAX_RESTARTS=${MAX_RESTARTS}; not restarting."
        exit "$exit_code"
    fi

    log "Restarting in ${RESTART_DELAY}s."
    sleep "$RESTART_DELAY"
done
