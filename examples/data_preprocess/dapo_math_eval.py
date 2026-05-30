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
"""Prepare AIME/AMC math evaluation sets in verl parquet format."""

import argparse
import os

import datasets


INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."


def _get_first_split(dataset: datasets.DatasetDict) -> datasets.Dataset:
    if "test" in dataset:
        return dataset["test"]
    if "train" in dataset:
        return dataset["train"]
    return dataset[next(iter(dataset.keys()))]


def _pick(example: dict, *keys: str):
    for key in keys:
        if key in example and example[key] is not None:
            return example[key]
    raise KeyError(f"None of {keys} found in example keys {sorted(example.keys())}")


def _to_verl_dataset(raw_dataset: datasets.Dataset, data_source: str) -> datasets.Dataset:
    def process_fn(example, idx):
        question = str(_pick(example, "question", "problem", "prompt", "Problem")).strip()
        answer = str(_pick(example, "answer", "gold_answer", "target", "solution", "Answer")).strip()
        if not question.endswith(INSTRUCTION):
            question = f"{question}\n\n{INSTRUCTION}"
        return {
            "data_source": data_source,
            "prompt": [{"role": "user", "content": question}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": answer},
            "extra_info": {"split": "test", "index": idx},
        }

    return raw_dataset.map(process_fn, with_indices=True, remove_columns=raw_dataset.column_names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=os.path.expanduser("~/verl/data"))
    parser.add_argument("--aime2025_dataset", default="math-ai/aime25")
    parser.add_argument("--amc2023_dataset", default="math-ai/amc23")
    args = parser.parse_args()

    os.makedirs(args.local_dir, exist_ok=True)

    eval_specs = [
        ("aime2025", args.aime2025_dataset, "aime-2025.parquet"),
        ("amc2023", args.amc2023_dataset, "amc-2023.parquet"),
    ]
    for data_source, dataset_path, filename in eval_specs:
        raw = _get_first_split(datasets.load_dataset(dataset_path, trust_remote_code=True))
        verl_dataset = _to_verl_dataset(raw, data_source=data_source)
        verl_dataset.to_parquet(os.path.join(args.local_dir, filename))


if __name__ == "__main__":
    main()
