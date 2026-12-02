"""用配对训练种子重训有/无后备长度的 PPO，并在固定数据上比较。"""
import argparse
from pathlib import Path

import pandas as pd

from experiments.evaluate import model_variant, run_batch
from experiments.generate_data import read_split
from experiments.train import selected_seeds, train_one
from scheduler.settings import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "quick", "full"), default="smoke")
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ablation_smoke")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--limit-per-load", type=int)
    args = parser.parse_args()
    directory = args.data_dir / args.split
    limit = args.limit_per_load if args.limit_per_load is not None else (1 if args.mode == "smoke" else None)
    if limit is not None and limit < 1:
        parser.error("--limit-per-load 必须为正")
    records = read_split(directory, limit)
    if args.output.exists():
        parser.error(f"输出目录已存在：{args.output}。请用 --output 选择新目录。")
    variants = []
    for seed in selected_seeds(args.mode, args.seed):
        for include in (True, False):
            path = train_one(args.mode, seed, args.data_dir, args.output / "models", args.output / "logs",
                             include_backlog=include)
            variants.append(model_variant(path))
    evaluation = args.output / "evaluation"
    frame = run_batch(records, variants, evaluation, split=args.split, data_manifest=directory / "manifest.json")
    keys = ["load", "sequence_id", "training_seed"]
    metrics = ["mean_turnaround", "p95_wait", "unfinished_ratio"]
    paired = frame.pivot(index=keys, columns="algorithm", values=metrics)
    deltas = pd.DataFrame({metric: paired[(metric, "PPO-no-backlog")] - paired[(metric, "PPO")]
                           for metric in metrics}).add_suffix("_without_minus_with")
    deltas.to_csv(evaluation / "ablation_pairs.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
