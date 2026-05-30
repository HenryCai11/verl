#!/usr/bin/env python
"""Log validation task averages to an existing W&B run from a training log."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
PAIR_RE = re.compile(r"(?:^| - )([^:\s]+):([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")


def parse_metrics(line: str, min_tasks: int) -> tuple[int, dict[str, float]] | None:
    line = ANSI_RE.sub("", line).replace("\r", "")
    if "val-core/" not in line or "training/global_step:" not in line:
        return None

    metrics = {key: float(value) for key, value in PAIR_RE.findall(line)}
    if "training/global_step" not in metrics:
        return None
    step = int(metrics["training/global_step"])

    grouped: dict[str, list[float]] = defaultdict(list)
    for key, value in metrics.items():
        if not key.startswith("val-core/"):
            continue
        parts = key.split("/")
        if len(parts) < 4 or parts[1] == "avg":
            continue
        suffix = "/".join(parts[2:])
        grouped[suffix].append(value)

    avg_metrics = {
        f"val-core/avg/{suffix}": sum(values) / len(values)
        for suffix, values in grouped.items()
        if len(values) >= min_tasks
    }
    if not avg_metrics:
        return None
    return step, avg_metrics


def load_logged_steps(path: Path) -> set[int]:
    if not path.exists():
        return set()
    try:
        return set(json.loads(path.read_text()).get("logged_steps", []))
    except Exception:
        return set()


def save_logged_steps(path: Path, logged_steps: set[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"logged_steps": sorted(logged_steps)}, indent=2))


def scan_log(log_file: Path, min_tasks: int) -> dict[int, dict[str, float]]:
    found = {}
    with log_file.open("r", errors="ignore") as handle:
        for line in handle:
            parsed = parse_metrics(line, min_tasks=min_tasks)
            if parsed is not None:
                step, metrics = parsed
                found[step] = metrics
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-file", required=True, type=Path)
    parser.add_argument("--state-file", required=True, type=Path)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--min-tasks", type=int, default=3)
    parser.add_argument("--min-step", type=int, default=0)
    parser.add_argument("--step-metric", default="val-core/avg_step")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    import wandb

    run = wandb.init(
        entity=args.entity,
        project=args.project,
        id=args.run_id,
        resume="allow",
        settings=wandb.Settings(_disable_stats=True),
    )
    wandb.define_metric(args.step_metric)
    wandb.define_metric("val-core/avg/*", step_metric=args.step_metric)
    logged_steps = load_logged_steps(args.state_file)

    try:
        while True:
            for step, metrics in sorted(scan_log(args.log_file, args.min_tasks).items()):
                if step < args.min_step:
                    continue
                if step in logged_steps:
                    continue
                metrics[args.step_metric] = step
                wandb.log(metrics)
                logged_steps.add(step)
                save_logged_steps(args.state_file, logged_steps)
                print(f"logged validation averages for step {step}: {sorted(metrics)}", flush=True)

            if args.once:
                break
            time.sleep(args.poll_seconds)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
