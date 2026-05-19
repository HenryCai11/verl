#!/bin/bash
#SBATCH --job-name=rl_opd_opd
#SBATCH --account=def-xiye17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/henrycai/verl/outputs/rl_opd_cycle_qwen3_4b/logs/%x_%j.out
#SBATCH --error=/scratch/henrycai/verl/outputs/rl_opd_cycle_qwen3_4b/logs/%x_%j.err
# --gpus-per-node is passed by submit_slurm.sh on the sbatch command line

set -euo pipefail

module load cuda/13.2

CUDA13_LIB="/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/cudacore/13.2.0/lib64"
export PATH="/scratch/henrycai/qwen-serve-env/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA13_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/scratch/henrycai/verl:${PYTHONPATH:-}"
export VLLM_USE_V1=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0

MAX_NUM_TOKENS=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1 ))

echo "=== OPD Step | Cycle ${CYCLE_IDX} | Job ${SLURM_JOB_ID} | Node $(hostname) ==="
echo "Student: $CURRENT_STUDENT"
echo "Teacher: $TEACHER_HF_PATH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$TRAIN_FILE" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.shuffle=False \
    data.seed=${CYCLE_IDX} \
    \
    actor_rollout_ref.model.path="$CURRENT_STUDENT" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    +actor_rollout_ref.model.override_config.attn_implementation=eager \
    \
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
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
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    \
    distillation.enabled=True \
    distillation.n_gpus_per_node=${TEACHER_GPUS} \
    distillation.nnodes=1 \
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
    trainer.experiment_name="cycle_${CYCLE_IDX}_opd" \
    trainer.n_gpus_per_node=${OPD_NGPUS} \
    trainer.nnodes=1 \
    trainer.default_local_dir="$STUDENT_DIR" \
    trainer.total_training_steps=${OPD_STEPS} \
    trainer.save_freq=${OPD_STEPS} \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.resume_mode=disable \
    trainer.logger='["console"]' \
    ray_kwargs.ray_init.num_cpus=32
