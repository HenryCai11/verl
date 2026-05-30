# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import torch

from verl.utils.ulysses import (
    get_ulysses_sequence_parallel_world_size,
    slice_input_tensor,
)
from verl.workers.config import DistillationConfig, DistillationLossConfig


def kl_divergence(log_q: torch.Tensor, log_p: torch.Tensor) -> torch.Tensor:
    """Compute KL divergence between two distributions given their log probabilities."""
    log_p = log_p.float()
    log_q = log_q.float()
    p = log_p.exp()
    kld = p * (log_p - log_q)
    return kld.sum(dim=-1)


def apply_advantage_shift_to_teacher_topk(
    teacher_topk_log_probs: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    advantages: torch.Tensor,
    config: DistillationConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift teacher top-k mass toward the sampled token using its advantage."""
    shift_config = config.distillation_loss.advantage_shifted_teacher
    if not shift_config.enabled:
        return teacher_topk_log_probs, None

    if sampled_token_ids is None or advantages is None:
        raise ValueError("advantage_shifted_teacher requires sampled_token_ids and advantages in the actor batch.")

    if sampled_token_ids.is_nested:
        sampled_token_ids = sampled_token_ids.values().unsqueeze(0)
    if advantages.is_nested:
        advantages = advantages.values().unsqueeze(0)
    if sampled_token_ids.dim() == 1:
        sampled_token_ids = sampled_token_ids.unsqueeze(0)
    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(0)

    if get_ulysses_sequence_parallel_world_size() > 1 and sampled_token_ids.shape[1] != teacher_topk_ids.shape[1]:
        sampled_token_ids = slice_input_tensor(sampled_token_ids, dim=1)
    if get_ulysses_sequence_parallel_world_size() > 1 and advantages.shape[1] != teacher_topk_ids.shape[1]:
        advantages = slice_input_tensor(advantages, dim=1)

    assert sampled_token_ids.shape == advantages.shape == teacher_topk_ids.shape[:2], (
        f"Expected sampled_token_ids and advantages to match teacher sequence shape {teacher_topk_ids.shape[:2]}, "
        f"got {sampled_token_ids.shape=} and {advantages.shape=}."
    )

    sampled_token_ids = sampled_token_ids.to(device=teacher_topk_ids.device)
    advantages = advantages.to(device=teacher_topk_log_probs.device, dtype=teacher_topk_log_probs.dtype).detach()
    if shift_config.advantage_clip is not None:
        advantages = advantages.clamp(min=-shift_config.advantage_clip, max=shift_config.advantage_clip)
    shifts = advantages / shift_config.temperature

    sampled_token_matches = teacher_topk_ids.eq(sampled_token_ids.unsqueeze(-1))
    shifted_log_probs = teacher_topk_log_probs + sampled_token_matches.to(
        teacher_topk_log_probs.dtype
    ) * shifts.unsqueeze(-1)
    if shift_config.normalize:
        original_log_mass = torch.logsumexp(teacher_topk_log_probs.float(), dim=-1, keepdim=True)
        shifted_log_mass = torch.logsumexp(shifted_log_probs.float(), dim=-1, keepdim=True)
        shifted_log_probs = shifted_log_probs + (original_log_mass - shifted_log_mass).to(shifted_log_probs.dtype)

    return shifted_log_probs, sampled_token_matches.any(dim=-1)


def compute_forward_kl_topk(
    student_logits: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    advantages: torch.Tensor,
    config: DistillationConfig,
    data_format: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute forward KL distillation loss using top-k log probabilities.

    Args:
        student_logits: (bsz, seqlen/sp_size, vocab_size).
        teacher_topk_log_probs: (bsz, seqlen, topk).
        teacher_topk_ids: (bsz, seqlen, topk).
        data_format: "thd" or "bshd", models not support THD format, e.g GPT-OSS, Qwen3.5

    Returns:
    - distillation_losses: (bsz, seqlen/sp_size)
    - student_mass: (bsz, seqlen/sp_size)
    - teacher_mass: (bsz, seqlen/sp_size)
    """
    assert teacher_topk_log_probs.is_nested and teacher_topk_ids.is_nested
    teacher_topk_log_probs = teacher_topk_log_probs.values().unsqueeze(0)  # (1, total_nnz, topk)
    teacher_topk_ids = teacher_topk_ids.values().unsqueeze(0)  # (1, total_nnz, topk)

    # 1. split across sp groups (bsz, seqlen, topk) => (bsz, seqlen/sp_size, topk)
    if get_ulysses_sequence_parallel_world_size() > 1:
        teacher_topk_log_probs = slice_input_tensor(teacher_topk_log_probs, dim=1)
        teacher_topk_ids = slice_input_tensor(teacher_topk_ids, dim=1)
    assert teacher_topk_log_probs.shape[:2] == teacher_topk_ids.shape[:2] == student_logits.shape[:2]
    teacher_topk_log_probs, sampled_token_matched = apply_advantage_shift_to_teacher_topk(
        teacher_topk_log_probs=teacher_topk_log_probs,
        teacher_topk_ids=teacher_topk_ids,
        sampled_token_ids=sampled_token_ids,
        advantages=advantages,
        config=config,
    )

    # 2. compute token-wise KL divergence across sp groups
    # Only the teacher top-k student log-probs are needed. Avoid materializing
    # the full-vocabulary log_softmax tensor, which is very large for long
    # sequences and must otherwise be kept for backward.
    student_log_normalizer = torch.logsumexp(student_logits, dim=-1, keepdim=True)
    student_topk_log_probs = torch.gather(student_logits, dim=-1, index=teacher_topk_ids) - student_log_normalizer
    student_mass = student_topk_log_probs.exp().sum(dim=-1)
    teacher_mass = teacher_topk_log_probs.exp().sum(dim=-1)
    loss_config: DistillationLossConfig = config.distillation_loss
    if loss_config.log_prob_min_clamp is not None:
        student_topk_log_probs = student_topk_log_probs.clamp_min(loss_config.log_prob_min_clamp)
        teacher_topk_log_probs = teacher_topk_log_probs.clamp_min(loss_config.log_prob_min_clamp)
    distillation_losses = kl_divergence(log_q=student_topk_log_probs, log_p=teacher_topk_log_probs)

    outputs = {
        "distillation_losses": distillation_losses,
        "student_mass": student_mass,
        "teacher_mass": teacher_mass,
    }
    if sampled_token_matched is not None:
        outputs["advantage_shifted_teacher_matched"] = sampled_token_matched.float()
    return outputs
