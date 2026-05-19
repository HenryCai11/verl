#!/usr/bin/env bash
# Iterative RL + OPD experiment on Qwen3-4B with DAPO-Math-17k
#
# Each cycle:
#   1. RL on current student  -> teacher (t_i)
#   2. OPD: student generates on same data, teacher scores -> next student (s_i)
#
# Setup:
#   python examples/data_preprocess/dapo_math_singleturn.py \
#       --local_save_dir ~/data/dapo_math
#
# GPU allocation:
#   RL phase  : NGPUS_PER_NODE GPUs (all for student training+rollout)
#   OPD phase : NGPUS_PER_NODE GPUs for student  +  TEACHER_GPUS for teacher
#   => Total GPUs needed = NGPUS_PER_NODE + TEACHER_GPUS
#   Adjust NGPUS_PER_NODE down if you're on a single 8-GPU node, e.g. 6+2=8.

set -euo pipefail

# ---- user-adjustable ----
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B}
TRAIN_FILE=${TRAIN_FILE:-$HOME/data/dapo_math/train.parquet}
TEST_FILE=${TEST_FILE:-$HOME/data/dapo_math/train.parquet}   # no separate test split in DAPO-17k

NUM_CYCLES=${NUM_CYCLES:-10}
RL_STEPS=${RL_STEPS:-1}
OPD_STEPS=${OPD_STEPS:-1}

OUTPUT_DIR=${OUTPUT_DIR:-./outputs/rl_opd_cycle_qwen3_4b}

# GPU layout
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-6}   # GPUs for student (training + rollout)
TEACHER_GPUS=${TEACHER_GPUS:-2}       # GPUs for teacher inference during OPD
# Total GPUs = NGPUS_PER_NODE + TEACHER_GPUS (should equal physical GPU count)

# Tensor parallelism
ROLLOUT_TP=${ROLLOUT_TP:-2}    # TP for student rollout
TEACHER_TP=${TEACHER_TP:-2}    # TP for teacher inference

# Training hyperparams
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-64}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
ROLLOUT_N=${ROLLOUT_N:-8}    # samples per prompt during RL
ACTOR_LR=${ACTOR_LR:-1e-6}

PROJECT_NAME=${PROJECT_NAME:-rl_opd_cycle}
# ---- end user-adjustable ----

MAX_NUM_TOKENS=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1 ))
mkdir -p "$OUTPUT_DIR"

CURRENT_STUDENT="$BASE_MODEL"

for i in $(seq 1 $NUM_CYCLES); do
    echo ""
    echo "========================================="
    echo "  Cycle $i / $NUM_CYCLES"
    echo "  Student: $CURRENT_STUDENT"
    echo "========================================="

    TEACHER_DIR="$OUTPUT_DIR/cycle_${i}_rl"
    STUDENT_DIR="$OUTPUT_DIR/cycle_${i}_opd"

    # ------------------------------------------------------------------
    # Phase 1: RL  (s_{i-1}  ->  t_i)
    # ------------------------------------------------------------------
    echo "--- Phase 1: RL training (${RL_STEPS} steps) ---"
    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        algorithm.use_kl_in_reward=False \
        \
        data.train_files="$TRAIN_FILE" \
        data.val_files="$TEST_FILE" \
        data.train_batch_size=${TRAIN_BATCH_SIZE} \
        data.max_prompt_length=${MAX_PROMPT_LENGTH} \
        data.max_response_length=${MAX_RESPONSE_LENGTH} \
        data.filter_overlong_prompts=True \
        data.truncation=error \
        \
        actor_rollout_ref.model.path="$CURRENT_STUDENT" \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        \
        actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
        actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        "actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra','hf_model']" \
        \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
        actor_rollout_ref.rollout.n=${ROLLOUT_N} \
        actor_rollout_ref.rollout.max_model_len=${MAX_NUM_TOKENS} \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.free_cache_engine=True \
        \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        \
        trainer.project_name="${PROJECT_NAME}" \
        trainer.experiment_name="cycle_${i}_rl" \
        trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
        trainer.nnodes=${NNODES} \
        trainer.default_local_dir="$TEACHER_DIR" \
        trainer.total_training_steps=${RL_STEPS} \
        trainer.save_freq=${RL_STEPS} \
        trainer.val_before_train=False \
        trainer.test_freq=-1 \
        trainer.resume_mode=disable \
        trainer.logger='["console"]'

    TEACHER_HF_PATH="$TEACHER_DIR/global_step_${RL_STEPS}/actor/huggingface"

    if [ ! -d "$TEACHER_HF_PATH" ]; then
        echo "ERROR: Teacher HF checkpoint not found at $TEACHER_HF_PATH"
        exit 1
    fi

    # ------------------------------------------------------------------
    # Phase 2: OPD  (s_{i-1} + t_i  ->  s_i)
    #   Student rolls out on same prompts; teacher provides soft targets.
    #   shuffle=False so we visit the same prompt order as RL phase.
    # ------------------------------------------------------------------
    echo "--- Phase 2: OPD (${OPD_STEPS} steps), teacher=$TEACHER_HF_PATH ---"
    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        algorithm.use_kl_in_reward=False \
        \
        data.train_files="$TRAIN_FILE" \
        data.val_files="$TEST_FILE" \
        data.train_batch_size=${TRAIN_BATCH_SIZE} \
        data.max_prompt_length=${MAX_PROMPT_LENGTH} \
        data.max_response_length=${MAX_RESPONSE_LENGTH} \
        data.filter_overlong_prompts=True \
        data.truncation=error \
        data.shuffle=False \
        \
        actor_rollout_ref.model.path="$CURRENT_STUDENT" \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        \
        actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
        actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        "actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra','hf_model']" \
        \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
        actor_rollout_ref.rollout.n=1 \
        actor_rollout_ref.rollout.max_model_len=${MAX_NUM_TOKENS} \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.free_cache_engine=True \
        \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        \
        distillation.enabled=True \
        distillation.n_gpus_per_node=${TEACHER_GPUS} \
        distillation.nnodes=${NNODES} \
        distillation.teacher_models.teacher_model.model_path="$TEACHER_HF_PATH" \
        distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP} \
        distillation.teacher_models.teacher_model.inference.name=vllm \
        distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.5 \
        distillation.teacher_models.teacher_model.inference.max_model_len=${MAX_NUM_TOKENS} \
        distillation.distillation_loss.loss_mode=k1 \
        distillation.distillation_loss.use_policy_gradient=True \
        distillation.distillation_loss.use_task_rewards=False \
        distillation.distillation_loss.loss_max_clamp=10.0 \
        distillation.distillation_loss.log_prob_min_clamp=-10.0 \
        \
        trainer.project_name="${PROJECT_NAME}" \
        trainer.experiment_name="cycle_${i}_opd" \
        trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
        trainer.nnodes=${NNODES} \
        trainer.default_local_dir="$STUDENT_DIR" \
        trainer.total_training_steps=${OPD_STEPS} \
        trainer.save_freq=${OPD_STEPS} \
        trainer.val_before_train=False \
        trainer.test_freq=-1 \
        trainer.resume_mode=disable \
        trainer.logger='["console"]'

    CURRENT_STUDENT="$STUDENT_DIR/global_step_${OPD_STEPS}/actor/huggingface"

    if [ ! -d "$CURRENT_STUDENT" ]; then
        echo "ERROR: Student HF checkpoint not found at $CURRENT_STUDENT"
        exit 1
    fi

    echo "Cycle $i complete. New student: $CURRENT_STUDENT"
done

echo ""
echo "All $NUM_CYCLES cycles complete."
echo "Final student model: $CURRENT_STUDENT"
