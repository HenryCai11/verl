"""
Preprocess the DAPO-Math-17k dataset (BytedTsinghua-SIA/DAPO-Math-17k)
into single-turn verl format (parquet).
"""

import argparse
import os

import datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dataset_path", default=None, help="Local path to raw dataset (skip HF download)")
    parser.add_argument("--local_save_dir", default="~/data/dapo_math", help="Output directory for parquet files")
    args = parser.parse_args()

    hf_dataset_name = "BytedTsinghua-SIA/DAPO-Math-17k"
    data_source = "math_dapo"  # maps to the registered reward function in verl

    if args.local_dataset_path:
        dataset = datasets.load_dataset(args.local_dataset_path)
    else:
        print(f"Downloading {hf_dataset_name} from HuggingFace...")
        dataset = datasets.load_dataset(hf_dataset_name)

    train_dataset = dataset["train"]

    BOXED_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

    def process_fn(example, idx):
        # DAPO-Math-17k columns: problem, solution/answer, type, level
        question = example.get("problem") or example.get("question") or ""
        if not question and "prompt" in example:
            # Already has chat-format prompt — extract text and re-wrap
            prompt_field = example["prompt"]
            if isinstance(prompt_field, list) and prompt_field:
                question = prompt_field[0].get("content", "")
            else:
                question = str(prompt_field)

        ground_truth = (
            example.get("answer")
            or example.get("solution")
            or (example.get("reward_model") or {}).get("ground_truth", "")
        )

        content = f"{question}\n\n{BOXED_INSTRUCTION}"
        return {
            "data_source": data_source,
            "prompt": [{"role": "user", "content": content}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": ground_truth},
            "extra_info": {"index": idx},
        }

    train_dataset = train_dataset.map(process_fn, with_indices=True, remove_columns=train_dataset.column_names)

    local_save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(local_save_dir, exist_ok=True)
    out_path = os.path.join(local_save_dir, "train.parquet")
    train_dataset.to_parquet(out_path)
    print(f"Saved {len(train_dataset)} examples to {out_path}")


if __name__ == "__main__":
    main()
