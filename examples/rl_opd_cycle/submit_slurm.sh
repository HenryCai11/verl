#!/usr/bin/env bash
# Submit all RL+OPD cycle jobs to SLURM with dependency chaining.
# All 20 jobs (10 cycles × 2 phases) are submitted upfront; each job
# waits for its predecessor via --dependency=afterok.
#
# Usage:
#   bash submit_slurm.sh
#
# Data prep (one-time):
#   python examples/data_preprocess/dapo_math_singleturn.py \
#       --local_save_dir ~/data/dapo_math

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- user-adjustable ----
export BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B}
export TRAIN_FILE=${TRAIN_FILE:-$HOME/data/dapo_math/train.parquet}

export NUM_CYCLES=${NUM_CYCLES:-10}
export RL_STEPS=${RL_STEPS:-1}
export OPD_STEPS=${OPD_STEPS:-1}

export OUTPUT_DIR=${OUTPUT_DIR:-$SCRIPT_DIR/../../outputs/rl_opd_cycle_qwen3_4b}
OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR")"

# SLURM settings
PARTITION=${PARTITION:-gpubase_bynode_b2}  # b2=12h limit, b1=3h, b4=3d
ACCOUNT=${ACCOUNT:-def-xiye17_gpu}
TOTAL_GPUS=${TOTAL_GPUS:-4}  # 4 H100s per node on this cluster

# GPU split: RL uses all GPUs for student; OPD splits between student+teacher
export RL_NGPUS=${RL_NGPUS:-4}
export TEACHER_GPUS=${TEACHER_GPUS:-2}
export OPD_NGPUS=$(( TOTAL_GPUS - TEACHER_GPUS ))  # 2 GPUs for student during OPD

# Tensor parallelism
export ROLLOUT_TP=${ROLLOUT_TP:-2}
export TEACHER_TP=${TEACHER_TP:-2}

# Training hyperparams
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-12288}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-32768}
export ROLLOUT_N=${ROLLOUT_N:-8}
export ACTOR_LR=${ACTOR_LR:-1e-6}

export PROJECT_NAME=${PROJECT_NAME:-rl_opd_cycle}
# ---- end user-adjustable ----

mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/logs"

# Build --account flag only if ACCOUNT is set
ACCT_FLAG=""
[ -n "$ACCOUNT" ] && ACCT_FLAG="--account=$ACCOUNT"

echo "Submitting $NUM_CYCLES cycles ($(( NUM_CYCLES * 2 )) jobs) to partition=$PARTITION"
echo "GPU split: RL=${RL_NGPUS} | OPD student=${OPD_NGPUS} + teacher=${TEACHER_GPUS} (total=${TOTAL_GPUS})"
echo "Output: $OUTPUT_DIR"
echo ""

# Optional: wait for a prerequisite job (e.g. data prep) before starting cycle 1
PREV_JOB_ID="${DATA_PREP_JOB:-}"
CURRENT_STUDENT="$BASE_MODEL"

for i in $(seq 1 $NUM_CYCLES); do
    TEACHER_DIR="$OUTPUT_DIR/cycle_${i}_rl"
    STUDENT_DIR="$OUTPUT_DIR/cycle_${i}_opd"
    TEACHER_HF_PATH="$TEACHER_DIR/global_step_${RL_STEPS}/actor/huggingface"
    NEXT_STUDENT="$STUDENT_DIR/global_step_${OPD_STEPS}/actor/huggingface"

    mkdir -p "$TEACHER_DIR" "$STUDENT_DIR"

    DEP_FLAG=""
    [ -n "$PREV_JOB_ID" ] && DEP_FLAG="--dependency=afterok:$PREV_JOB_ID"

    # --- RL job ---
    RL_JOB_ID=$(sbatch --parsable \
        --partition="$PARTITION" \
        $ACCT_FLAG \
        $DEP_FLAG \
        --gpus-per-node=h100:${RL_NGPUS} \
        --export=ALL,CYCLE_IDX=${i},CURRENT_STUDENT="${CURRENT_STUDENT}",TEACHER_DIR="${TEACHER_DIR}" \
        "$SCRIPT_DIR/slurm_rl_step.sh")

    echo "Cycle $i RL  job: $RL_JOB_ID  (student: $CURRENT_STUDENT)"

    # --- OPD job (depends on RL) ---
    OPD_JOB_ID=$(sbatch --parsable \
        --partition="$PARTITION" \
        $ACCT_FLAG \
        --dependency=afterok:${RL_JOB_ID} \
        --gpus-per-node=h100:${TOTAL_GPUS} \
        --export=ALL,CYCLE_IDX=${i},CURRENT_STUDENT="${CURRENT_STUDENT}",TEACHER_HF_PATH="${TEACHER_HF_PATH}",STUDENT_DIR="${STUDENT_DIR}" \
        "$SCRIPT_DIR/slurm_opd_step.sh")

    echo "Cycle $i OPD job: $OPD_JOB_ID  (teacher: $TEACHER_HF_PATH)"

    CURRENT_STUDENT="$NEXT_STUDENT"
    PREV_JOB_ID="$OPD_JOB_ID"
done

echo ""
echo "All jobs submitted. Final student will be at:"
echo "  $CURRENT_STUDENT"
echo ""
echo "Monitor with:  squeue -u \$USER"
