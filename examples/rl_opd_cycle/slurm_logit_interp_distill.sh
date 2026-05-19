#!/bin/bash
#SBATCH --job-name=logit_interp_distill
#SBATCH --account=def-xiye17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/henrycai/verl/outputs/logit_interp_distill/logs/%x_%j.out
#SBATCH --error=/scratch/henrycai/verl/outputs/logit_interp_distill/logs/%x_%j.err
# --gpus-per-node and --account are overridden by the submit command

set -euo pipefail

module load cuda/13.2

CUDA13_LIB="/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/cudacore/13.2.0/lib64"
export PATH="/scratch/henrycai/qwen-serve-env/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA13_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/scratch/henrycai/verl:${PYTHONPATH:-}"
export VLLM_USE_V1=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0

# ---- defaults (all overridable via --export on sbatch command line) ----
STUDENT_MODEL=${STUDENT_MODEL:-Qwen/Qwen3-1.7B}
TEACHER_MODEL=${TEACHER_MODEL:-Qwen/Qwen3-4B}
TRAIN_FILE=${TRAIN_FILE:-$HOME/data/dapo_math/train_1k.parquet}
AIME24_FILE=${AIME24_FILE:-$HOME/data/aime/aime24.parquet}
AIME25_FILE=${AIME25_FILE:-$HOME/data/aime/aime25.parquet}

LOSS_MODE=${LOSS_MODE:-logit_interp}
INTERP_ALPHA=${INTERP_ALPHA:-0.5}
DISTILLATION_TOPK=${DISTILLATION_TOPK:-64}

# GPU layout: 2 GPUs for student (training+rollout), 2 for teacher vLLM
STUDENT_NGPUS=${STUDENT_NGPUS:-2}
TEACHER_GPUS=${TEACHER_GPUS:-2}
ROLLOUT_TP=${ROLLOUT_TP:-2}
TEACHER_TP=${TEACHER_TP:-2}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-4096}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}
VAL_N=${VAL_N:-16}
VAL_TEMPERATURE=${VAL_TEMPERATURE:-0.7}
VAL_TOP_P=${VAL_TOP_P:-0.95}
VAL_RESPONSE_LENGTH=${VAL_RESPONSE_LENGTH:-8192}
ACTOR_LR=${ACTOR_LR:-1e-6}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-200}
SAVE_FREQ=${SAVE_FREQ:-200}

OUTPUT_DIR=${OUTPUT_DIR:-/scratch/henrycai/verl/outputs/logit_interp_distill}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_1.7b_from_4b_${LOSS_MODE}_alpha${INTERP_ALPHA}}
PROJECT_NAME=${PROJECT_NAME:-logit_interp_distill}
# ---- end defaults ----

MAX_NUM_TOKENS=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1 ))
# Student vLLM engine must accommodate the LARGER of train (MAX_RESPONSE_LENGTH)
# and val (VAL_RESPONSE_LENGTH). Teacher only processes train-time responses.
STUDENT_MAX_MODEL_LEN=$(( MAX_PROMPT_LENGTH + ( VAL_RESPONSE_LENGTH > MAX_RESPONSE_LENGTH ? VAL_RESPONSE_LENGTH : MAX_RESPONSE_LENGTH ) + 1 ))
TEACHER_MAX_MODEL_LEN=${MAX_NUM_TOKENS}
EXP_DIR="$OUTPUT_DIR/$EXPERIMENT_NAME"
mkdir -p "$EXP_DIR"

echo "=== Logit Interp Distill | Job ${SLURM_JOB_ID} | Node $(hostname) ==="
echo "Student : $STUDENT_MODEL  (${STUDENT_NGPUS} GPUs)"
echo "Teacher : $TEACHER_MODEL  (${TEACHER_GPUS} GPUs, TP=${TEACHER_TP})"
echo "Loss    : ${LOSS_MODE}  alpha=${INTERP_ALPHA}  topk=${DISTILLATION_TOPK}"
echo "Output  : $EXP_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    \
    data.train_files="['$TRAIN_FILE']" \
    data.val_files="['$AIME24_FILE','$AIME25_FILE']" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.shuffle=False \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    \
    actor_rollout_ref.model.path="$STUDENT_MODEL" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    +actor_rollout_ref.model.override_config.attn_implementation=eager \
    \
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    "actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model']" \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.max_model_len=${STUDENT_MAX_MODEL_LEN} \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_TEMPERATURE} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${VAL_TOP_P} \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_N} \
    actor_rollout_ref.rollout.val_kwargs.response_length=${VAL_RESPONSE_LENGTH} \
    \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    \
    distillation.enabled=True \
    distillation.n_gpus_per_node=${TEACHER_GPUS} \
    distillation.nnodes=1 \
    distillation.teacher_models.teacher_model.model_path="$TEACHER_MODEL" \
    distillation.teacher_models.teacher_model.inference.name=vllm \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP} \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.6 \
    distillation.teacher_models.teacher_model.inference.max_model_len=${TEACHER_MAX_MODEL_LEN} \
    distillation.distillation_loss.loss_mode=${LOSS_MODE} \
    distillation.distillation_loss.interpolation_alpha=${INTERP_ALPHA} \
    distillation.distillation_loss.topk=${DISTILLATION_TOPK} \
    distillation.distillation_loss.use_task_rewards=False \
    distillation.distillation_loss.use_policy_gradient=False \
    distillation.distillation_loss.loss_max_clamp=10.0 \
    distillation.distillation_loss.log_prob_min_clamp=-10.0 \
    \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.n_gpus_per_node=${STUDENT_NGPUS} \
    trainer.nnodes=1 \
    trainer.default_local_dir="$EXP_DIR" \
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS} \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.val_before_train=True \
    trainer.test_freq=10 \
    trainer.resume_mode=disable \
    trainer.logger='["console","wandb"]' \
    ray_kwargs.ray_init.num_cpus=32
