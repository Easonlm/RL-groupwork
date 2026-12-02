"""固定最短可行任务，在同一批序列上交叉比较节点规则和候选窗口。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from algorithms.base import Policy
from experiments.common import make_env, read_json, write_json
from experiments.evaluate import Variant, model_variant
from experiments.generate_data import PRIORITY_SPLIT, SequenceRecord, digest, read_split
from experiments.metrics import run_episode
from experiments.validate_priority import METRICS, SEEDS, summarize_validation, task_wait_metrics
from scheduler.node import NodeSpec
from scheduler.observation import ActionMask, Normalization, Observation, OnlineView, encode
from scheduler.settings import ROOT, load_config, load_nodes

WINDOWS = (20, 40)
MODEL_WINDOW = WINDOWS[0]
RULES = ("SJF", "Balance", "PPO-Top1")
OUTSIDE_METRIC = "outside_wait_per_task"
WAIT_METRICS = (*METRICS, "mean_wait", OUTSIDE_METRIC)


class Top1Nodes:
    """所有节点规则共用完整的任务候选窗口和最短可行任务排序。"""

    def __init__(
        self, rule: str, nodes: tuple[NodeSpec, ...], norm: Normalization,
        *, ppo: Policy | None = None,
    ) -> None:
        self.rule = rule
        self.nodes = nodes
        self.norm = norm
        self.ppo = ppo
        self.outside_ticks = 0
        self.inside_ticks = 0
        self.extended_dispatches = 0

    def select_action(self, observation: Observation, action_mask: ActionMask, view: OnlineView) -> int:
        n = len(view.nodes)
        allocate = action_mask[:-1].reshape(-1, n)
        feasible = np.flatnonzero(allocate.any(axis=1))
        if not len(feasible):
            self.outside_ticks += view.backlog
            self.inside_ticks += len(view.candidates)
            return len(action_mask) - 1

        # 同预计时长选队列中靠前的任务，和 SJF 一致。
        task = min(feasible, key=lambda index: view.candidates[index].estimate)
        legal = np.flatnonzero(allocate[task])
        self.extended_dispatches += int(task >= MODEL_WINDOW)
        if len(legal) == 1:
            node = int(legal[0])
        elif self.rule == "PPO-Top1":
            node = self.ppo_node(observation, view, int(task), allocate[task])
        else:
            runtimes = {index: ceil(view.candidates[task].estimate / view.nodes[index].speed)
                        for index in legal}
            if self.rule == "SJF":
                node = min(legal, key=runtimes.__getitem__)
            else:
                node = self.balanced_node(view, int(task), runtimes)
        return int(task) * n + int(node)

    def balanced_node(self, view: OnlineView, task: int, runtimes: dict[int, int]) -> int:
        """以相对预计用时和分配后瓶颈资源的余量共同打分。"""
        target = view.candidates[task]
        fastest = min(runtimes.values())

        def score(index: int) -> tuple[float, int, int]:
            node, spec = view.nodes[index], self.nodes[index]
            margin = min((node.free_cpu - target.cpu) / spec.cpu,
                         (node.free_memory - target.memory) / spec.memory)
            return runtimes[index] / fastest + (1 - margin), runtimes[index], index

        return min(runtimes, key=score)

    def ppo_node(self, observation: Observation, view: OnlineView, task: int, legal: ActionMask) -> int:
        """40 个候选选出任务后，在固定的 20 槽编码内查询节点偏好。"""
        if self.ppo is None:
            raise RuntimeError("缺少冻结的 PPO 节点模型")
        n = len(view.nodes)
        slot = min(task, MODEL_WINDOW - 1)
        model_view = view
        if observation.size != 5 * (n + MODEL_WINDOW) + 1:
            candidates = view.candidates[:MODEL_WINDOW]
            if task >= MODEL_WINDOW:
                candidates = (*candidates[:-1], view.candidates[task])
            backlog = view.backlog + len(view.candidates) - len(candidates)
            model_view = OnlineView(view.nodes, candidates, backlog)
            observation = encode(model_view, MODEL_WINDOW, self.norm, include_backlog=True)
        mask = np.zeros(MODEL_WINDOW * n + 1, dtype=np.bool_)
        mask[slot * n:(slot + 1) * n] = legal
        action = self.ppo.select_action(observation, mask, model_view)
        if not 0 <= action < len(mask) or not mask[action]:
            raise RuntimeError("PPO 返回了掩码外的分配")
        return action % n


def evaluate(
    records: list[SequenceRecord], path: Path | None, seed: int | None,
) -> list[dict[str, Any]]:
    if path is None:
        return [
            row for rule in ("SJF", "Balance") for width in WINDOWS
            for row in evaluate_group(records, width, rule)
        ]

    import torch

    variant = model_variant(path)
    if not variant.include_backlog or variant.seed != seed:
        raise ValueError(f"{path} 与预期种子或模型规格不符")
    with torch.inference_mode():
        return [row for width in WINDOWS for row in evaluate_group(records, width, "PPO-Top1", variant)]


def evaluate_group(
    records: list[SequenceRecord], width: int, rule: str, model: Variant | None = None,
) -> list[dict[str, Any]]:
    config = load_config("experiment")
    nodes = load_nodes()
    if model is not None:
        metadata = model.provenance["metadata"]
        if (metadata["mode"] != "full"
                or metadata["nodes"] != [asdict(node) for node in nodes]
                or metadata["experiment"]["candidate_limit"] != MODEL_WINDOW
                or any(metadata["experiment"][k] != config[k] for k in ("normalization", "max_time"))):
            raise ValueError(f"{model.variant} 与本实验的仿真或投影规格不符")
    config["candidate_limit"] = width
    label = f"{rule}-W{width}"
    seed = model.seed if model else None
    rows = []
    for record in records:
        with closing(make_env(nodes, record.tasks, config, record_events=False)) as env:
            policy = Top1Nodes(rule, nodes, env.norm, ppo=model.policy if model else None)
            episode = run_episode(env, policy)
        metrics = episode.metrics
        complete = metrics["terminated"]
        n = len(episode.tasks)
        if complete and policy.inside_ticks + policy.outside_ticks != sum(t["waiting_time"] for t in episode.tasks):
            raise RuntimeError("等待任务时间积分与实际等待时间不一致")
        rows.append({
            "load": record.load, "sequence_id": record.sequence_id, "sequence_sha256": record.sha256,
            "strategy": label, "window": width, "training_seed": seed,
            "model_version": model.model_version if model else "rule-v1",
            "truncated": metrics["truncated"], "unfinished_ratio": metrics["unfinished_ratio"],
            "outside_wait_ticks": policy.outside_ticks, "inside_wait_ticks": policy.inside_ticks,
            OUTSIDE_METRIC: policy.outside_ticks / n if complete else None,
            "extended_dispatches": policy.extended_dispatches,
            **{name: metrics[name] for name in ("mean_turnaround", "p95_wait", "max_wait", "mean_wait")},
            **task_wait_metrics(episode),
        })
    print(f"{label} seed={seed}: {len(rows)} sequences completed", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "validation_nodes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正")
    if args.output.exists():
        parser.error(f"输出目录已存在：{args.output}。请用 --output 选择新目录。")

    block = ROOT / "data" / PRIORITY_SPLIT
    previous = read_json(ROOT / "results" / PRIORITY_SPLIT / "experiment.json")
    manifest_hash = digest(block / "manifest.json")
    if manifest_hash != previous["data_manifest_sha256"]:
        raise ValueError("已冻结验证序列与任务优先级实验不同")
    records = read_split(block)
    paths = {int(model["seed"]): ROOT / model["path"] for model in previous["models"]}
    if set(paths) != set(SEEDS) or any(
        digest(paths[model["seed"]]) != model["sha256"] for model in previous["models"]
    ):
        raise ValueError("三个正式模型的种子或权重与任务优先级实验不同")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, records, None, None)]
        jobs.extend(pool.submit(evaluate, records, path, seed) for seed, path in paths.items())
        rows = [row for job in jobs for row in job.result()]

    count = Counter((row["sequence_id"], row["strategy"], row["training_seed"]) for row in rows)
    expected = {(record.sequence_id, f"{rule}-W{width}", seed): 1 for record in records
                for width in WINDOWS for rule in RULES
                for seed in (SEEDS if rule == "PPO-Top1" else (None,))}
    if count != expected:
        raise RuntimeError("未得到完整配对结果")
    frame = pd.DataFrame(rows)
    frame["training_seed"] = frame["training_seed"].astype("Int64")
    within_window = tuple((f"{rule}-W{width}", f"{ref}-W{width}") for width in WINDOWS
                          for rule, ref in (("PPO-Top1", "SJF"), ("Balance", "SJF"), ("Balance", "PPO-Top1")))
    between_windows = tuple((f"{rule}-W40", f"{rule}-W20") for rule in RULES)
    summary, comparison = summarize_validation(frame, metrics=WAIT_METRICS, pairs=within_window + between_windows)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "experiment.json", {
        "data": str(block.relative_to(ROOT)), "data_manifest_sha256": manifest_hash,
        "models": previous["models"], "windows": WINDOWS,
        "balance_score": "runtime/fastest_runtime + (1-min(post_free_cpu/total_cpu,post_free_mem/total_mem))",
        "ppo_node_context": "first 20 slots; put selected task in slot 20 if it was outside those slots",
        "eval_config": load_config("experiment"), "run_count": len(rows),
    })
    for name, table in (("episode_metrics", frame), ("node_window_summary", summary), ("paired_comparison", comparison)):
        table.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(summary.loc[summary.load == "high",
                      ["strategy", "runs", OUTSIDE_METRIC, "short_mean_wait", "long_p95_wait"]].to_string(index=False))
    print(f"Saved {len(rows)} paired runs to {args.output}")


if __name__ == "__main__":
    main()
