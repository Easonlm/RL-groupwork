"""40 候选 Top-1 的周转拆解与 PPO 节点预计用时约束。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from math import ceil, isclose
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from algorithms.base import Policy
from experiments.common import make_env, read_json, write_json
from experiments.evaluate import Variant, model_variant
from experiments.generate_data import PRIORITY_SPLIT, SequenceRecord, digest, read_split
from experiments.metrics import Episode, run_episode
from experiments.validate_nodes import Top1Nodes
from experiments.validate_priority import METRICS, SEEDS, summarize_validation, task_wait_metrics
from experiments.validate_selection import RULES, screen
from scheduler.node import NodeSpec
from scheduler.observation import ActionMask, Normalization, Observation, OnlineView
from scheduler.settings import ROOT, load_config, load_nodes

WINDOW = 40
BASE = "PPO-Top1-W40"
SJF = "SJF-W40"
LONG_ESTIMATE = 30
CASES = (
    (BASE, None, False),
    ("PPO-ETA0-W40", 0, False),
    ("PPO-ETA1-W40", 1, False),
    ("PPO-ETA2-W40", 2, False),
    ("PPO-LongETA0-W40", 0, True),
)
DIAGNOSTICS = (
    "mean_wait", "mean_execution", "short_mean_execution", "long_mean_execution",
    "short_execution_contribution", "long_execution_contribution", "nonfast_rate",
    "estimated_extra_per_task",
)


class SpeedLimitedNodes(Top1Nodes):
    """只限制当前 Top-1 任务的合法节点，保持原模型与观测投影。"""

    def __init__(
        self, nodes: tuple[NodeSpec, ...], norm: Normalization,
        *, ppo: Policy, slack: int | None, long_only: bool,
    ) -> None:
        super().__init__("PPO-Top1", nodes, norm, ppo=ppo)
        self.slack = slack
        self.long_only = long_only
        self.nonfast = 0
        self.estimated_extra = 0

    def ppo_node(self, observation: Observation, view: OnlineView, task: int, legal: ActionMask) -> int:
        estimate = view.candidates[task].estimate
        eta = np.array([ceil(estimate / node.speed) for node in view.nodes])
        fastest = int(eta[legal].min())
        allowed = legal
        if self.slack is not None and (not self.long_only or estimate >= LONG_ESTIMATE):
            allowed = legal & (eta <= fastest + self.slack)
        choices = np.flatnonzero(allowed)
        node = int(choices[0]) if len(choices) == 1 else super().ppo_node(observation, view, task, allowed)
        extra = int(eta[node]) - fastest
        self.nonfast += extra > 0
        self.estimated_extra += extra
        return node


def execution_metrics(episode: Episode) -> dict[str, float | None]:
    names = DIAGNOSTICS[1:6]
    if not episode.metrics["terminated"]:
        return dict.fromkeys(names)
    short, long = [], []
    for task in episode.tasks:
        duration = task["finish_time"] - task["start_time"]
        (long if task["is_long"] else short).append(duration)
    n = len(episode.tasks)
    runtime = (sum(short) + sum(long)) / n
    if not isclose(runtime + episode.metrics["mean_wait"], episode.metrics["mean_turnaround"], abs_tol=1e-12):
        raise RuntimeError("平均周转与排队、执行时间之和不一致")
    return dict(zip(names, (
        runtime, sum(short) / len(short) if short else None, sum(long) / len(long) if long else None,
        sum(short) / n, sum(long) / n,
    ), strict=True))


def replay(
    records: list[SequenceRecord], label: str, model: Variant | None = None,
    *, slack: int | None = None, long_only: bool = False,
) -> list[dict[str, Any]]:
    config = load_config("experiment")
    config["candidate_limit"] = WINDOW
    nodes = load_nodes()
    rows = []
    for record in records:
        with closing(make_env(nodes, record.tasks, config, record_events=False)) as env:
            policy = (
                SpeedLimitedNodes(nodes, env.norm, ppo=model.policy, slack=slack, long_only=long_only)
                if model else Top1Nodes("SJF", nodes, env.norm)
            )
            episode = run_episode(env, policy)
        n = len(episode.tasks)
        metrics = episode.metrics
        ppo = isinstance(policy, SpeedLimitedNodes)
        rows.append({
            "load": record.load, "sequence_id": record.sequence_id, "sequence_sha256": record.sha256,
            "strategy": label, "window": WINDOW, "training_seed": model.seed if model else None,
            "model_version": model.model_version if model else "rule-v1", "source": "runtime_replay",
            "truncated": metrics["truncated"], "unfinished_ratio": metrics["unfinished_ratio"],
            **{name: metrics[name] for name in ("mean_turnaround", "p95_wait", "max_wait", "mean_wait")},
            **task_wait_metrics(episode), **execution_metrics(episode),
            "nonfast_rate": (policy.nonfast if ppo else 0) / n if metrics["terminated"] else None,
            "estimated_extra_per_task": (policy.estimated_extra if ppo else 0) / n if metrics["terminated"] else None,
        })
    print(f"{label} seed={model.seed if model else None}: {len(rows)} sequences completed", flush=True)
    return rows


def evaluate(records: list[SequenceRecord], path: Path | None, seed: int | None) -> list[dict[str, Any]]:
    if path is None:
        return replay(records, SJF)

    import torch

    model = model_variant(path)
    if model.seed != seed or not model.include_backlog:
        raise ValueError(f"{path} 与冻结的模型规格不符")
    with torch.inference_mode():
        return [row for label, slack, long_only in CASES
                for row in replay(records, label, model, slack=slack, long_only=long_only)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "validation_runtime")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正")
    if args.output.exists():
        parser.error(f"输出目录已存在：{args.output}。请用 --output 选择新目录。")

    data = ROOT / "data" / PRIORITY_SPLIT
    selection = ROOT / "results" / "validation_selection"
    prior = read_json(selection / "experiment.json")
    source = selection / "episode_metrics.csv"
    manifest_hash = digest(data / "manifest.json")
    config = load_config("experiment")
    if (prior["data_manifest_sha256"] != manifest_hash or prior["eval_config"] != config
            or any(digest(ROOT / path) != checksum for path, checksum in prior["source_sha256"].items())):
        raise ValueError("已冻结验证序列、配置或先前来源文件校验失败")
    models = prior["models"]
    paths = {m["seed"]: ROOT / m["path"] for m in models}
    if set(paths) != set(SEEDS) or any(digest(paths[m["seed"]]) != m["sha256"] for m in models):
        raise ValueError("已冻结的三个模型校验失败")
    records = read_split(data)
    previous = pd.read_csv(source, dtype={"training_seed": "Int64"})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, records, None, None)]
        jobs.extend(pool.submit(evaluate, records, path, seed) for seed, path in paths.items())
        rows = [row for job in jobs for row in job.result()]

    baseline_refs = previous[previous["strategy"].isin((SJF, BASE))]
    rerun = pd.DataFrame(rows).astype({"training_seed": "Int64"})
    keys = ["sequence_id", "strategy", "training_seed"]
    metrics = ["load", "sequence_sha256", "model_version", "truncated", "unfinished_ratio", *METRICS]
    base_replays = rerun[rerun["strategy"].isin((SJF, BASE))]
    pd.testing.assert_frame_equal(
        baseline_refs[keys + metrics].sort_values(keys).reset_index(drop=True),
        base_replays[keys + metrics].sort_values(keys).reset_index(drop=True),
        check_exact=False, check_dtype=False, rtol=1e-12, atol=1e-12,
    )
    borrowed = previous[previous["strategy"].isin(("FCFS-W40", "Aging-W40"))].copy()
    borrowed["source"] = "validation_selection"
    frame = pd.concat([rerun, borrowed], ignore_index=True)
    candidates = tuple(name for name, _, _ in CASES)
    expected = {(record.sequence_id, name, seed): 1 for record in records
                for name in (*candidates, *(f"{rule}-W40" for rule in RULES))
                for seed in (SEEDS if name in candidates else (None,))}
    seen = Counter((row.sequence_id, row.strategy, None if pd.isna(row.training_seed) else int(row.training_seed))
                   for row in frame.itertuples())
    if seen != expected:
        raise RuntimeError("配对回合不完整")
    record_map = {r.sequence_id: (r.load, r.sha256) for r in records}
    if any((row.load, row.sequence_sha256) != record_map[row.sequence_id] for row in frame.itertuples()):
        raise RuntimeError("配对验证序列校验失败")
    pairs = tuple((name, SJF) for name in candidates) + tuple((name, BASE) for name in candidates if name != BASE)
    summary, comparison = summarize_validation(frame, metrics=(*METRICS, *DIAGNOSTICS), pairs=pairs)
    summary["window"] = WINDOW
    decision = screen(summary, candidates=candidates)

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "experiment.json", {
        "data": str(data.relative_to(ROOT)), "data_manifest_sha256": manifest_hash,
        "models": models, "window": WINDOW, "estimated_long_threshold": LONG_ESTIMATE,
        "policies": [{"strategy": name, "eta_slack": slack, "long_only": only} for name, slack, only in CASES],
        "source_sha256": {str(path.relative_to(ROOT)): digest(path)
                          for path in (source, selection / "experiment.json")},
        "eval_config": config, "runs": len(frame), "replayed_runs": len(rows),
    })
    for name, table in (("episode_metrics", frame), ("runtime_summary", summary),
                        ("paired_comparison", comparison), ("screening", decision)):
        table.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(decision.loc[decision["load"] == "high",
                       ["strategy", "p95_change_pct", "turnaround_improvement_pct", "status"]].to_string(index=False))
    print(f"Saved {len(frame)} paired runs to {args.output}")


if __name__ == "__main__":
    main()
