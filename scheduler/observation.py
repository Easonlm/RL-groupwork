"""规则策略和 PPO 共用的公开快照与固定长度编码。"""
from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import NDArray

from scheduler.cluster import Cluster

Observation = NDArray[np.float32]
ActionMask = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class NodeView:
    free_cpu: int
    free_memory: int
    speed: float
    earliest_remaining: int
    latest_remaining: int


@dataclass(frozen=True, slots=True)
class TaskView:
    cpu: int
    memory: int
    estimate: float
    waiting: int


@dataclass(frozen=True, slots=True)
class OnlineView:
    nodes: tuple[NodeView, ...]
    candidates: tuple[TaskView, ...]
    backlog: int


@dataclass(frozen=True, slots=True)
class Normalization:
    cpu: int
    memory: int
    speed: float
    duration: float
    waiting: float
    backlog: float


def public_view(cluster: Cluster, limit: int) -> OnlineView:
    """根据预计时长和已运行时间估算剩余量，超期仍在运行时记 1。"""
    now = cluster.current_time
    nodes = []
    for node in cluster.nodes:
        remaining = [
            max(1, ceil(task.spec.estimated_duration / node.spec.speed) - (now - task.start_time))
            for task in node.running
        ]
        nodes.append(NodeView(
            node.free_cpu, node.free_memory, node.spec.speed,
            min(remaining, default=0), max(remaining, default=0),
        ))
    tasks = tuple(
        TaskView(task.spec.cpu_required, task.spec.memory_required,
                 task.spec.estimated_duration, now - task.spec.arrival_time)
        for task in cluster.waiting[:limit]
    )
    return OnlineView(tuple(nodes), tasks, len(cluster.waiting) - len(tasks))


def encode(view: OnlineView, limit: int, norm: Normalization, include_backlog: bool) -> Observation:
    values: list[float] = []
    for node in view.nodes:
        values.extend((
            node.free_cpu / norm.cpu, node.free_memory / norm.memory, node.speed / norm.speed,
            node.earliest_remaining / norm.duration, node.latest_remaining / norm.duration,
        ))
    for task in view.candidates:
        values.extend((task.cpu / norm.cpu, task.memory / norm.memory,
                       task.estimate / norm.duration, task.waiting / norm.waiting, 1.0))
    values.extend([0.0] * (5 * (limit - len(view.candidates))))
    if include_backlog:
        values.append(view.backlog / norm.backlog)
    return np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
