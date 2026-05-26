# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

from verl.trainer.distillation.losses import (
    DISTILLATION_LOSS_REGISTRY,
    _compute_interpolated_log_ratio,
    _compute_k3_from_log_ratio,
)


def test_reverse_kl_k3_dist_interp_is_registered():
    assert "reverse_kl_k3_dist_interp" in DISTILLATION_LOSS_REGISTRY


def test_reverse_kl_k3_dist_interp_matches_k3_of_interpolated_ratio():
    student_log_probs = torch.tensor([[-2.0, -0.5, -3.0], [-1.2, -4.0, -0.2]])
    teacher_log_probs = torch.tensor([[-1.5, -1.0, -2.5], [-2.0, -1.0, -0.4]])
    alpha = 0.5

    interpolated_log_ratio = _compute_interpolated_log_ratio(
        teacher_log_probs=teacher_log_probs,
        student_log_probs=student_log_probs,
        interpolation_alpha=alpha,
    )
    actual = _compute_k3_from_log_ratio(interpolated_log_ratio)

    ratio = (1 - alpha) * torch.exp(teacher_log_probs - student_log_probs) + alpha
    expected = ratio - torch.log(ratio) - 1

    torch.testing.assert_close(actual, expected)


def test_reverse_kl_k3_dist_interp_alpha_zero_matches_plain_k3():
    student_log_probs = torch.tensor([[-2.0, -0.5, -3.0], [-1.2, -4.0, -0.2]])
    teacher_log_probs = torch.tensor([[-1.5, -1.0, -2.5], [-2.0, -1.0, -0.4]])

    interpolated_log_ratio = _compute_interpolated_log_ratio(
        teacher_log_probs=teacher_log_probs,
        student_log_probs=student_log_probs,
        interpolation_alpha=0.0,
    )
    actual = _compute_k3_from_log_ratio(interpolated_log_ratio)
    expected = _compute_k3_from_log_ratio(teacher_log_probs - student_log_probs)

    torch.testing.assert_close(actual, expected)
