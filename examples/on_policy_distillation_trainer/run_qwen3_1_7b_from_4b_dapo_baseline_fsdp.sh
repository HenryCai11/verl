#!/usr/bin/env bash
# OPD baseline | Qwen3-4B teacher -> Qwen3-1.7B student | DAPO math eval | vLLM rollout | FSDP training

set -xeuo pipefail
ulimit -c 0 || true

# ---- user-adjustable ----
PYTHON=${PYTHON:-python}
STUDENT_MODEL=${STUDENT_MODEL:-$HOME/verl/models/Qwen3-1.7B}
TEACHER_MODEL=${TEACHER_MODEL:-$HOME/verl/models/Qwen3-4B}
MATH_DAPO_EXTRACT_MODE=${MATH_DAPO_EXTRACT_MODE:-flex}

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
TEACHER_WORLD_SIZE=${TEACHER_WORLD_SIZE:-4}

TRAIN_FILE=${TRAIN_FILE:-$HOME/verl/data/dapo-math-17k.parquet}
AIME2024_FILE=${AIME2024_FILE:-$HOME/verl/data/aime-2024.parquet}
AIME2025_FILE=${AIME2025_FILE:-$HOME/verl/data/aime-2025.parquet}
AMC2023_FILE=${AMC2023_FILE:-$HOME/verl/data/amc-2023.parquet}
VAL_FILES=${VAL_FILES:-"['$AIME2024_FILE', '$AIME2025_FILE', '$AMC2023_FILE']"}

train_batch_size=${TRAIN_BATCH_SIZE:-64}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-64}
ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
use_dynamic_bsz=${USE_DYNAMIC_BSZ:-False}
rollout_n=${ROLLOUT_N:-4}
max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-7168}
val_response_length=${VAL_RESPONSE_LENGTH:-31744}

actor_lr=${ACTOR_LR:-1e-6}
total_epochs=${TOTAL_EPOCHS:-1}
kl_coef=${KL_COEF:-0.0}

temperature=${TEMPERATURE:-1.0}
top_p=${TOP_P:-1.0}
top_k=${TOP_K:--1}

val_temperature=${VAL_TEMPERATURE:-0.7}
val_top_p=${VAL_TOP_P:-0.95}
val_n=${VAL_N:-16}

distillation_loss_mode=${DISTILLATION_LOSS_MODE:-forward_kl_topk}
use_policy_gradient=${USE_POLICY_GRADIENT:-False}
distillation_topk=${DISTILLATION_TOPK:-16}
advantage_shifted_teacher_enabled=${ADVANTAGE_SHIFTED_TEACHER_ENABLED:-False}
advantage_shifted_teacher_temperature=${ADVANTAGE_SHIFTED_TEACHER_TEMPERATURE:-1.0}
advantage_shifted_teacher_advantage_clip=${ADVANTAGE_SHIFTED_TEACHER_ADVANTAGE_CLIP:-5.0}
advantage_shifted_teacher_normalize=${ADVANTAGE_SHIFTED_TEACHER_NORMALIZE:-True}

rollout_tp=${ROLLOUT_TP:-1}
teacher_tp=${TEACHER_TP:-1}
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.5}
teacher_gpu_mem_util=${TEACHER_GPU_MEM_UTIL:-0.5}

ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((max_prompt_length + max_response_length))}
log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-$((max_prompt_length + max_response_length))}

project_name=${PROJECT_NAME:-verl_opd_baseline}
experiment_name=${EXPERIMENT_NAME:-qwen3_1_7b_from_qwen3_4b_dapo_forward_kl_topk16_4x4_fsdp2_paramoffload}
save_freq=${SAVE_FREQ:--1}
test_freq=${TEST_FREQ:-10}
val_before_train=${VAL_BEFORE_TRAIN:-True}
logger=${LOGGER:-'["console","wandb"]'}
ckpts_dir=${CKPTS_DIR:-$HOME/verl/ckpts/${project_name}/${experiment_name}}
# ---- end user-adjustable ----

train_files="['$TRAIN_FILE']"
max_model_len=$((max_prompt_length + val_response_length))

########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=${kl_coef}
    data.train_files="$train_files"
    data.val_files="$VAL_FILES"
    data.prompt_key=prompt
    data.train_batch_size=${train_batch_size}
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=True
    data.truncation=left
    data.shuffle=True
)

MODEL=(
    actor_rollout_ref.model.path="$STUDENT_MODEL"
    actor_rollout_ref.model.use_shm=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.kl_loss_coef=${kl_coef}
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu}
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu}
    actor_rollout_ref.actor.fsdp_config.use_orig_params=True
    actor_rollout_ref.actor.fsdp_config.offload_policy=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=bf16
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem_util}
    actor_rollout_ref.rollout.n=${rollout_n}
    actor_rollout_ref.rollout.max_model_len=${max_model_len}
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_model_len}
    actor_rollout_ref.rollout.temperature=${temperature}
    actor_rollout_ref.rollout.top_p=${top_p}
    actor_rollout_ref.rollout.top_k=${top_k}
    actor_rollout_ref.rollout.response_length=${max_response_length}
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu}
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu}
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.temperature=${val_temperature}
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p}
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k}
    actor_rollout_ref.rollout.val_kwargs.n=${val_n}
    actor_rollout_ref.rollout.val_kwargs.response_length=${val_response_length}
)

DISTILL=(
    distillation.enabled=True
    distillation.n_gpus_per_node=${TEACHER_WORLD_SIZE}
    distillation.nnodes=${NNODES}
    distillation.teacher_models.teacher_model.model_path="$TEACHER_MODEL"
    distillation.teacher_models.teacher_model.inference.name=vllm
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${teacher_tp}
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=${teacher_gpu_mem_util}
    distillation.teacher_models.teacher_model.inference.max_model_len=$((max_prompt_length + max_response_length + 1))
    distillation.distillation_loss.loss_mode=${distillation_loss_mode}
    distillation.distillation_loss.topk=${distillation_topk}
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.use_policy_gradient=${use_policy_gradient}
    distillation.distillation_loss.loss_max_clamp=10.0
    distillation.distillation_loss.log_prob_min_clamp=-10.0
    distillation.distillation_loss.advantage_shifted_teacher.enabled=${advantage_shifted_teacher_enabled}
    distillation.distillation_loss.advantage_shifted_teacher.temperature=${advantage_shifted_teacher_temperature}
    distillation.distillation_loss.advantage_shifted_teacher.advantage_clip=${advantage_shifted_teacher_advantage_clip}
    distillation.distillation_loss.advantage_shifted_teacher.normalize=${advantage_shifted_teacher_normalize}
)

TRAINER=(
    trainer.balance_batch=True
    trainer.logger=${logger}
    trainer.project_name=${project_name}
    trainer.experiment_name=${experiment_name}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.val_before_train=${val_before_train}
    trainer.save_freq=${save_freq}
    trainer.test_freq=${test_freq}
    trainer.total_epochs=${total_epochs}
    trainer.default_local_dir="$ckpts_dir"
)

########################### launch ###########################
export MATH_DAPO_EXTRACT_MODE

"${PYTHON}" -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${DISTILL[@]}" \
    "${TRAINER[@]}" \
    "$@"
