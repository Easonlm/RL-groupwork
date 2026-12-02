"""泊松到达、资源可行采样，以及任务 CSV 读写。"""
import csv
from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields
from itertools import product
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from scheduler.node import NodeSpec
from scheduler.task import TaskSpec

TASK_COLUMNS = tuple(field.name for field in fields(TaskSpec))


def feasible_demands(nodes: Sequence[NodeSpec], workload: Mapping[str, Any]) -> list[tuple[int, int]]:
    pairs = [
        (cpu, memory)
        for cpu, memory in product(workload["cpu_choices"], workload["memory_choices"])
        if any(cpu <= node.cpu and memory <= node.memory for node in nodes)
    ]
    if not pairs:
        raise ValueError("配置中没有可行的 CPU/内存需求组合")
    return pairs


def calibrated_capacity(nodes: Sequence[NodeSpec], workload: Mapping[str, Any]) -> float:
    """根据两个资源的平均工作量需求和速度加权供给估算到达率上界。"""
    mean_cpu, mean_memory = np.mean(feasible_demands(nodes, workload), axis=0)
    fraction = workload["short_fraction"]
    mean_work = fraction * np.mean(workload["short_work"]) + (1 - fraction) * np.mean(workload["long_work"])
    return float(min(
        sum(node.cpu * node.speed for node in nodes) / (mean_cpu * mean_work),
        sum(node.memory * node.speed for node in nodes) / (mean_memory * mean_work),
    ))


def generate_tasks(
    nodes: Sequence[NodeSpec], workload: Mapping[str, Any], load: str, seed: int,
    *, task_count: int | None = None, intensity: float | None = None,
    short_fraction: float | None = None, estimation_error: float | None = None,
) -> list[TaskSpec]:
    """按时刻生成任务，到达率以训练参考负载的资源预算为基准。"""
    count = workload["task_count"] if task_count is None else task_count
    fraction = workload["short_fraction"] if short_fraction is None else short_fraction
    error = workload["estimation_error"] if estimation_error is None else estimation_error
    factor = workload["loads"][load] if intensity is None else intensity
    if count < 1 or not 0 <= fraction <= 1 or not 0 <= error < 1 or not isfinite(factor) or factor <= 0:
        raise ValueError("任务数量/短任务比例/估计误差/到达强度无效")
    short_bounds, long_bounds = workload["short_work"], workload["long_work"]
    if any(not 0 < bounds[0] <= bounds[1] for bounds in (short_bounds, long_bounds)):
        raise ValueError("工作量区间须为递增正数区间")
    period, length, peak = (workload[key] for key in ("burst_period", "burst_length", "burst_peak"))
    if not 0 < length < period or not isfinite(peak) or peak < 1:
        raise ValueError("突发周期或倍率无效")
    base_rate = calibrated_capacity(nodes, workload) * factor
    if not isfinite(base_rate) or base_rate <= 0:
        raise ValueError("校准到达率必须为有限正数")
    rng = np.random.default_rng(seed)
    demands = feasible_demands(nodes, workload)
    tasks: list[TaskSpec] = []
    time = 0
    while len(tasks) < count:
        rate = base_rate
        if load == "burst":
            multiplier = peak if time % period < length else 1.0
            rate *= multiplier / (1 + (peak - 1) * length / period)
        arriving = min(int(rng.poisson(rate)), count - len(tasks))
        for _ in range(arriving):
            short = rng.random() < fraction
            lower, upper = short_bounds if short else long_bounds
            actual = int(rng.integers(lower, upper + 1))
            estimated = round(actual * (1 + rng.uniform(-error, error)), 6)
            cpu, memory = demands[int(rng.integers(len(demands)))]
            tasks.append(TaskSpec(f"T{len(tasks):04d}", time, cpu, memory, estimated, actual, not short))
        time += 1
    return tasks


def save_tasks(path: Path, tasks: Sequence[TaskSpec]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TASK_COLUMNS)
        writer.writeheader()
        writer.writerows(asdict(task) for task in tasks)


def load_tasks(path: Path, *, long_threshold: float = 40) -> list[TaskSpec]:
    """导入任务，缺少类别标签时按真实工作量阈值补齐事后统计标签。"""
    tasks = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not set(TASK_COLUMNS[:-1]).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} 缺少必需任务字段")
        for row in reader:
            actual = float(row["actual_workload"])
            label = (row.get("is_long") or "").strip().lower()
            if label not in {"", "true", "false", "0", "1"}:
                raise ValueError(f"无效的 is_long 标签 {label!r}")
            tasks.append(TaskSpec(
                row["task_id"].strip(), int(row["arrival_time"]), int(row["cpu_required"]),
                int(row["memory_required"]), float(row["estimated_duration"]), actual,
                label in {"true", "1"} if label else actual >= long_threshold,
            ))
    return tasks
