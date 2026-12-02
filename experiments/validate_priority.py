"""在独立固定验证集上配对比较 SJF、原 PPO 和最短可行任务 Top-K。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from algorithms.base import Policy
from algorithms.sjf import SJF
from experiments.common import make_env, read_json, write_json
from experiments.evaluate import model_variant
from experiments.generate_data import PRIORITY_SPLIT, SPLITS, SequenceRecord, digest, read_split
from experiments.metrics import Episode, run_episode
from scheduler.observation import ActionMask, Observation, OnlineView
from scheduler.settings import LOADS, ROOT, load_config, load_nodes

SEEDS = (42, 43, 44)
SETTINGS = (("PPO", None), ("PPO-Top1", 1), ("PPO-Top2", 2), ("PPO-Top4", 4))
METRICS = (
    "mean_turnaround", "p95_wait", "short_mean_wait", "long_p95_wait", "long_max_wait", "max_wait",
)


class ShortlistPPO:
    """沿用原动作编号与观测，只限制可行任务范围。"""

    def __init__(self, base: Policy, top_k: int | None) -> None:
        self.base = base
        self.top_k = top_k

    def select_action(self, observation: Observation, action_mask: ActionMask, view: OnlineView) -> int:
        if not action_mask[:-1].any():
            return len(action_mask) - 1
        if self.top_k is None:
            return self.base.select_action(observation, action_mask, view)

        node_count = len(view.nodes)
        allocate = action_mask[:-1].reshape(-1, node_count)
        feasible = np.flatnonzero(allocate.any(axis=1))
        # 预计用时相同保持当前队列顺序。只屏蔽动作，不重排模型输入。
        shortest = sorted(feasible, key=lambda index: view.candidates[index].estimate)[:self.top_k]
        restricted = np.zeros_like(action_mask)
        restricted[:-1].reshape(-1, node_count)[shortest] = allocate[shortest]
        return self.base.select_action(observation, restricted, view)


def task_wait_metrics(episode: Episode) -> dict[str, int | float | None]:
    short = [t["waiting_time"] for t in episode.tasks if not t["is_long"]]
    long = [t["waiting_time"] for t in episode.tasks if t["is_long"]]
    complete = episode.metrics["terminated"]
    return {
        "short_count": len(short), "long_count": len(long),
        "short_mean_wait": float(np.mean(short)) if complete and short else None,
        "long_p95_wait": float(np.percentile(long, 95)) if complete and long else None,
        "long_max_wait": max(long) if complete and long else None,
    }


def evaluate(records: list[SequenceRecord], path: Path | None, seed: int | None) -> list[dict[str, Any]]:
    config = load_config("experiment")
    nodes = load_nodes()
    if path is None:
        return evaluate_policy(records, SJF(), "SJF", None, "rule-v1")

    import torch

    variant = model_variant(path)
    if variant.seed != seed or not variant.include_backlog:
        raise ValueError(f"{path} 不是预期的种子 {seed} 模型")
    metadata = variant.provenance["metadata"]
    if metadata["mode"] != "full" or metadata["nodes"] != [asdict(node) for node in nodes] or any(
        metadata["experiment"][key] != config[key] for key in ("candidate_limit", "normalization", "max_time")
    ):
        raise ValueError(f"{path} 的节点或环境配置与本次验证不同")
    results = []
    with torch.inference_mode():
        for label, top_k in SETTINGS:
            results.extend(evaluate_policy(records, ShortlistPPO(variant.policy, top_k), label, seed,
                                           variant.model_version))
    return results


def evaluate_policy(
    records: list[SequenceRecord], policy: Policy, label: str, seed: int | None, version: str,
    *, window: int | None = None,
) -> list[dict[str, Any]]:
    config = load_config("experiment")
    if window is not None:
        config["candidate_limit"] = window
    nodes = load_nodes()
    rows = []
    for record in records:
        with closing(make_env(nodes, record.tasks, config, record_events=False)) as env:
            episode = run_episode(env, policy)
        metrics = episode.metrics
        rows.append({
            "load": record.load, "sequence_id": record.sequence_id, "sequence_sha256": record.sha256,
            "strategy": label, "training_seed": seed, "model_version": version,
            "truncated": metrics["truncated"], "unfinished_ratio": metrics["unfinished_ratio"],
            **{name: metrics[name] for name in ("mean_turnaround", "p95_wait", "max_wait")},
            **task_wait_metrics(episode),
        })
    print(f"{label} seed={seed}: {len(rows)} sequences completed", flush=True)
    return rows


def summarize_validation(
    frame: pd.DataFrame, *, metrics: tuple[str, ...] = METRICS,
    pairs: tuple[tuple[str, str], ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary, comparisons = [], []
    for load, section in [("overall", frame), *frame.groupby("load", sort=False)]:
        means = {}
        for strategy, group in section.groupby("strategy", sort=False):
            scores = group.set_index("sequence_id")[list(metrics)].astype(float)
            # 任一配对模型缺少完整指标时，保留该序列的缺失。
            per_sequence = scores.groupby(level=0).mean().where(
                scores.notna().groupby(level=0).all()
            )
            means[strategy] = per_sequence
            row = {
                "load": load, "strategy": strategy, "sequences": len(per_sequence), "runs": len(group),
                "truncated": int(group["truncated"].sum()), "unfinished_ratio": group["unfinished_ratio"].mean(),
            }
            for name in metrics:
                complete = per_sequence[name].notna().all()
                row[name] = per_sequence[name].mean() if complete else np.nan
                row[f"{name}_sequence_std"] = per_sequence[name].std() if complete else np.nan
            row["worst_wait"] = scores["max_wait"].max() if scores["max_wait"].notna().all() else np.nan
            row["worst_long_wait"] = (
                scores["long_max_wait"].max() if scores["long_max_wait"].notna().all() else np.nan
            )
            summary.append(row)

        comparisons_to_run = pairs if pairs is not None else (
            (strategy, ref) for strategy in means for ref in ("SJF", "PPO") if strategy != ref
        )
        for strategy, ref in comparisons_to_run:
            differences = means[strategy] - means[ref]
            for name in metrics:
                delta = differences[name]
                complete = delta.notna().all()
                comparisons.append({
                    "load": load, "strategy": strategy, "reference": ref, "metric": name,
                    "pairs": int(delta.count()), "delta": delta.mean() if complete else np.nan,
                    "delta_std": delta.std() if complete else np.nan,
                    "lower": int(delta.lt(0).sum()), "higher": int(delta.gt(0).sum()),
                })
    return pd.DataFrame(summary), pd.DataFrame(comparisons)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / PRIORITY_SPLIT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正")
    if args.output.exists():
        parser.error(f"输出目录已存在：{args.output}。请用 --output 选择新目录。")

    data = ROOT / "data"
    records = read_split(data / PRIORITY_SPLIT)
    per_load = load_config("experiment")["splits"][PRIORITY_SPLIT]["per_load"]
    seeds = {row.seed for row in records}
    checksums = {row.sha256 for row in records}
    existing = [read_json(data / split / "manifest.json") for split in SPLITS]
    if (Counter(row.load for row in records) != dict.fromkeys(LOADS, per_load)
            or len(seeds) != len(records) or len(checksums) != len(records)
            or len({row.sequence_id for row in records}) != len(records)
            or any(row["seed"] in seeds or row["sha256"] in checksums
                   for split in existing for row in split["sequences"])):
        raise ValueError("验证数据数量不符或与已有划分重叠")
    paths = {seed: ROOT / "models" / f"full_backlog_seed{seed}" / "best_model.zip" for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, records, None, None)]
        jobs.extend(pool.submit(evaluate, records, path, seed) for seed, path in paths.items())
        rows = [row for job in jobs for row in job.result()]

    count = Counter((row["sequence_id"], row["strategy"], row["training_seed"]) for row in rows)
    expected = {(record.sequence_id, "SJF", None): 1 for record in records}
    expected.update({(record.sequence_id, label, seed): 1 for record in records
                     for label, _ in SETTINGS for seed in SEEDS})
    if count != expected:
        raise RuntimeError("未得到完整配对结果")
    frame = pd.DataFrame(rows)
    frame["training_seed"] = frame["training_seed"].astype("Int64")
    summary, comparison = summarize_validation(frame)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "experiment.json", {
        "data": str((data / PRIORITY_SPLIT).relative_to(ROOT)),
        "data_manifest_sha256": digest(data / PRIORITY_SPLIT / "manifest.json"),
        "models": [{"seed": seed, "path": str(path.relative_to(ROOT)), "sha256": digest(path)}
                   for seed, path in paths.items()],
        "strategies": dict(SETTINGS),
        "eval_config": load_config("experiment"),
        "run_count": len(frame),
    })
    for name, table in (("episode_metrics", frame), ("priority_summary", summary), ("paired_comparison", comparison)):
        table.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(summary.loc[summary.load == "high",
                      ["strategy", "runs", "short_mean_wait", "long_p95_wait", "worst_wait"]].to_string(index=False))
    print(f"Saved {len(rows)} paired runs to {args.output}")


if __name__ == "__main__":
    main()
