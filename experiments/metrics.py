"""指标、回合记录与分层汇总。"""
from collections import Counter
from dataclasses import asdict, dataclass
from math import ceil
from time import perf_counter_ns
from typing import Any

import numpy as np
import pandas as pd

from algorithms.base import Policy
from scheduler.cluster import Cluster
from scheduler.environment import ClusterEnv

QUALITY = ("mean_turnaround", "mean_wait", "p95_wait", "max_wait", "long_mean_wait")
DQN_QUALITY = ("short_mean_wait", "long_p95_wait")
DQN_METRICS = (*DQN_QUALITY, "completion_rate", "active_wait_ratio", "non_fastest_ratio")
METRICS = (*QUALITY, "cpu_utilization", "memory_utilization", "makespan", "simulated_until",
           "policy_us", "environment_us", "decision_us", "unfinished_ratio",
           "training_seconds", "turnaround_lower_bound", "waiting_lower_bound", "raw_return")
COMPARISON_COLUMNS = (
    "load", "algorithm", "metric", "best_rule", "rule_mean", "algorithm_mean",
    "paired_difference", "paired_difference_std", "relative_change_pct", "paired_count",
    "meets_metric_threshold",
)


@dataclass(slots=True)
class Episode:
    metrics: dict[str, Any]
    tasks: list[dict[str, Any]]
    events: list[dict[str, Any]]
    timeline: list[dict[str, Any]]


def snapshot(cluster: Cluster, limit: int) -> dict[str, Any]:
    cpu = sum(node.spec.cpu for node in cluster.nodes)
    memory = sum(node.spec.memory for node in cluster.nodes)
    return {
        "time": cluster.current_time,
        "queue": len(cluster.waiting),
        "backlog": max(0, len(cluster.waiting) - limit),
        "finished": len(cluster.finished),
        "cpu": sum(node.used_cpu for node in cluster.nodes) / cpu,
        "memory": sum(node.used_memory for node in cluster.nodes) / memory,
        "candidates": [
            {"任务": task.spec.task_id, "CPU": task.spec.cpu_required,
             "内存 GB": task.spec.memory_required, "预计时长": task.spec.estimated_duration,
             "等待": cluster.current_time - task.spec.arrival_time}
            for task in cluster.waiting[:limit]
        ],
        "nodes": [
            {"node": node.spec.node_id, "cpu": node.spec.cpu, "free_cpu": node.free_cpu,
             "memory": node.spec.memory, "free_memory": node.free_memory, "speed": node.spec.speed,
             "running": [task.spec.task_id for task in node.running]}
            for node in cluster.nodes
        ],
    }


def run_episode(
    env: ClusterEnv, policy: Policy, *, record_timeline: bool = False, record_actions: bool = False,
) -> Episode:
    """策略只看到公开快照。仿真与统计留在实验端。"""
    observation, _ = env.reset()
    policy_ns = environment_ns = 0
    timeline = []
    chosen: Counter[int] = Counter()
    nodes: Counter[int] = Counter()
    active_waits = slower = 0
    while True:
        t0 = perf_counter_ns()
        mask = env.action_masks()
        view = env.get_public_view()
        t1 = perf_counter_ns()
        action = policy.select_action(observation, mask, view)
        t2 = perf_counter_ns()
        policy_ns += t2 - t1
        if not env.action_space.contains(action) or not mask[action]:
            raise RuntimeError(f"策略输出非法动作 {action}")
        if record_actions:
            chosen[action] += 1
            if action == env.wait_action:
                active_waits += int(mask[:-1].any())
            else:
                task_index, node_index = env.decode_action(action)
                nodes[env.node_specs[node_index].node_id] += 1
                task = view.candidates[task_index]
                runtimes = [ceil(task.estimate / node.speed) for node in view.nodes
                            if task.cpu <= node.free_cpu and task.memory <= node.free_memory]
                slower += int(ceil(task.estimate / view.nodes[node_index].speed) > min(runtimes))
        if record_timeline and action == env.wait_action:
            timeline.append(snapshot(env._cluster, env.candidate_limit))
        t3 = perf_counter_ns()
        observation, _, terminated, truncated, info = env.step(action)
        environment_ns += (t1 - t0) + (perf_counter_ns() - t3)
        if terminated or truncated:
            break

    cluster = env._cluster
    if record_timeline:
        final = snapshot(cluster, env.candidate_limit)
        if timeline and final["time"] == timeline[-1]["time"]:
            timeline[-1] = final
        else:
            timeline.append(final)
    tasks = [
        {"task_id": task.spec.task_id, "arrival_time": task.spec.arrival_time,
         "cpu_required": task.spec.cpu_required, "memory_required": task.spec.memory_required,
         "estimated_duration": task.spec.estimated_duration, "is_long": task.spec.is_long,
         "start_time": task.start_time, "finish_time": task.finish_time,
         "assigned_node": task.assigned_node, "status": task.status,
         "waiting_time": None if task.start_time is None else task.start_time - task.spec.arrival_time,
         "turnaround_time": None if task.finish_time is None else task.finish_time - task.spec.arrival_time}
        for task in cluster.tasks
    ]
    n, time, decisions = len(tasks), env.current_time, env.decisions
    if terminated and info["raw_return"] != -sum(row["turnaround_time"] for row in tasks):
        raise AssertionError("正常回合的累计原始奖励与总周转时间不相等")
    waits = [row["waiting_time"] for row in tasks]
    long_waits = [row["waiting_time"] for row in tasks if row["is_long"]]
    result = {
        "mean_turnaround": -info["raw_return"] / n if terminated else None,
        "mean_wait": float(np.mean(waits)) if terminated else None,
        "p95_wait": float(np.percentile(waits, 95)) if terminated else None,
        "max_wait": max(waits) if terminated else None,
        "long_mean_wait": float(np.mean(long_waits)) if terminated and long_waits else None,
        "cpu_utilization": cluster.cpu_ticks / (max(1, time) * sum(node.spec.cpu for node in cluster.nodes)),
        "memory_utilization": cluster.memory_ticks / (max(1, time) * sum(node.spec.memory for node in cluster.nodes)),
        "makespan": time if terminated else None,
        "simulated_until": time,
        "policy_us": policy_ns / (1000 * decisions),
        "environment_us": environment_ns / (1000 * decisions),
        "decision_us": (policy_ns + environment_ns) / (1000 * decisions),
        "terminated": terminated, "truncated": truncated,
        "unfinished_ratio": info["unfinished_ratio"],
        "turnaround_lower_bound": -info["raw_return"] / n,
        "waiting_lower_bound": sum(
            max(0, time - row["arrival_time"]) if row["waiting_time"] is None else row["waiting_time"]
            for row in tasks
        ) / n,
        "task_count": n, "finished_count": len(cluster.finished), "decisions": decisions,
        "raw_return": info["raw_return"],
    }
    if record_actions:
        assignments = sum(nodes.values())
        short_waits = [row["waiting_time"] for row in tasks if not row["is_long"]]
        result.update({
            "short_mean_wait": float(np.mean(short_waits)) if terminated and short_waits else None,
            "long_p95_wait": float(np.percentile(long_waits, 95)) if terminated and long_waits else None,
            "completion_rate": len(cluster.finished) / n,
            "active_wait_ratio": active_waits / decisions,
            "non_fastest_ratio": slower / assignments if assignments else None,
            "active_wait_count": active_waits, "advance_count": chosen[env.wait_action],
            "assignment_count": assignments, "non_fastest_count": slower,
            "action_counts": dict(sorted(chosen.items())), "node_counts": dict(sorted(nodes.items())),
        })
    return Episode(result, tasks, [asdict(event) for event in cluster.events], timeline)


def summarize(frame: pd.DataFrame, *, record_actions: bool = False) -> pd.DataFrame:
    """先对同序列的种子求均值，再跨序列统计。单独给出种子间波动。"""
    rows = []
    columns = (*METRICS, *DQN_METRICS) if record_actions else METRICS
    for load, subset in [("overall", frame), *frame.groupby("load", sort=False)]:
        for algorithm, group in subset.groupby("algorithm", sort=False):
            metrics = group[list(columns)].apply(pd.to_numeric)
            sequence = metrics.groupby(group["sequence_id"]).mean()
            seeds = metrics.groupby(group["variant"]).mean()
            incomplete = int(group["truncated"].sum())
            row = {
                "load": load, "algorithm": algorithm, "sequence_count": len(sequence),
                "variant_count": len(seeds), "truncated_runs": incomplete, "run_count": len(group),
            }
            for metric in columns:
                available = not (metric in (*QUALITY, *DQN_QUALITY, "makespan") and incomplete)
                row[metric] = sequence[metric].mean() if available else np.nan
                row[f"{metric}_sequence_std"] = sequence[metric].std() if available else np.nan
                row[f"{metric}_seed_std"] = seeds[metric].std() if available else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def compare_rules(frame: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """每个场景用同批序列选择最强规则，并输出逐序列配对差的标准差。"""
    rows = []
    for load, subset in summary.groupby("load", sort=False):
        runs = frame if load == "overall" else frame[frame["load"] == load]
        for metric in ("mean_turnaround", "p95_wait"):
            rules = subset[subset["algorithm"].isin(("FCFS", "SJF", "Aging"))].dropna(subset=[metric])
            if rules.empty:
                continue
            best = rules.loc[rules[metric].idxmin()]
            reference = runs[runs["algorithm"] == best["algorithm"]].set_index("sequence_id")[metric]
            for _, row in subset.iterrows():
                episodes = runs[runs["algorithm"] == row["algorithm"]]
                if pd.isna(row[metric]):
                    difference = pd.Series(dtype=float)
                else:
                    paired = episodes.groupby("sequence_id")[metric].mean().to_frame("score")
                    difference = paired["score"] - reference.reindex(paired.index)
                delta = difference.mean()
                relative = 100 * delta / best[metric] if best[metric] else np.nan
                absolute_target = delta <= -0.10 * best[metric] if metric == "mean_turnaround" else delta <= 0.05 * best[metric]
                rows.append({
                    "load": load, "algorithm": row["algorithm"], "metric": metric,
                    "best_rule": best["algorithm"], "rule_mean": best[metric], "algorithm_mean": row[metric],
                    "paired_difference": delta, "paired_difference_std": difference.std(),
                    "relative_change_pct": relative, "paired_count": len(difference),
                    "meets_metric_threshold": bool(absolute_target)
                    if row["algorithm"] not in ("FCFS", "SJF", "Aging") and not pd.isna(delta) else None,
                })
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
