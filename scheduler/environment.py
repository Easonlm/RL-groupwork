"""Gymnasium 适配层。策略从观测与掩码获取在线信息。"""
from collections.abc import Callable, Sequence
from math import isfinite
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from scheduler.cluster import Cluster
from scheduler.node import NodeSpec
from scheduler.observation import ActionMask, Normalization, Observation, OnlineView, encode, public_view
from scheduler.task import TaskSpec

TaskSource = Callable[[np.random.Generator], Sequence[TaskSpec]]
ActionMode = Literal["joint", "task"]


class ClusterEnv(gym.Env[Observation, int]):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self, nodes: Sequence[NodeSpec], tasks: Sequence[TaskSpec] | TaskSource,
        *, candidate_limit: int = 20, include_backlog: bool = True, max_time: int = 4000,
        max_decisions: int | None = None, reward_scale: float = 20.0,
        duration_scale: float = 150, waiting_scale: float = 400, backlog_scale: float = 200,
        record_events: bool = True, render_mode: str | None = None,
        action_mode: ActionMode = "joint",
    ) -> None:
        if not nodes or candidate_limit < 1 or max_time < 1 or (max_decisions is not None and max_decisions < 1):
            raise ValueError("节点列表、候选容量和回合上限必须有效")
        if any(not isfinite(scale) or scale <= 0
               for scale in (reward_scale, duration_scale, waiting_scale, backlog_scale)):
            raise ValueError("归一化尺度必须为有限正数")
        if render_mode not in (None, "ansi"):
            raise ValueError("只支持 ansi 渲染")
        if action_mode not in ("joint", "task"):
            raise ValueError("动作模式必须为 joint 或 task")
        self.render_mode = render_mode
        self.node_specs = tuple(nodes)
        self._source = tasks if callable(tasks) else tuple(tasks)
        self.candidate_limit = candidate_limit
        self.include_backlog = include_backlog
        self.max_time = max_time
        self.max_decisions = max_decisions
        self.reward_scale = reward_scale
        self.record_events = record_events
        self.norm = Normalization(max(n.cpu for n in nodes), max(n.memory for n in nodes),
                                  max(n.speed for n in nodes), duration_scale, waiting_scale, backlog_scale)
        self.action_mode = action_mode
        self.wait_action = candidate_limit * len(nodes) if action_mode == "joint" else candidate_limit
        self.action_space = spaces.Discrete(self.wait_action + 1)
        shape = (5 * (len(nodes) + candidate_limit) + int(include_backlog),)
        self.observation_space = spaces.Box(0.0, 1.0, shape=shape, dtype=np.float32)
        self._done = True

    @property
    def current_time(self) -> int:
        return self._cluster.current_time

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        tasks = (options or {}).get("tasks")
        if tasks is None:
            tasks = self._source(self.np_random) if callable(self._source) else self._source
        self._cluster = Cluster(self.node_specs, tasks, record_events=self.record_events)
        self.decision_limit = self.max_decisions if self.max_decisions is not None else self.max_time + len(tasks)
        self.decisions = 0
        self.raw_return = 0
        self._done = False
        return self.get_observation(), self._info(0)

    def decode_action(self, action: int) -> tuple[int, int]:
        if not self.action_space.contains(action) or action == self.wait_action:
            raise ValueError("该动作不是任务分配动作")
        if self.action_mode == "joint":
            return divmod(int(action), len(self.node_specs))
        index = int(action)
        if index >= len(self._cluster.waiting):
            raise ValueError("候选位置没有任务")
        task = self._cluster.waiting[index]
        feasible = [i for i, node in enumerate(self._cluster.nodes) if node.can_allocate(task)]
        if not feasible:
            raise ValueError("候选任务没有可行节点")
        return index, min(feasible, key=lambda i: task.spec.estimated_runtime(self.node_specs[i].speed))

    def action_masks(self) -> ActionMask:
        mask = np.zeros(self.action_space.n, dtype=np.bool_)
        candidates = self._cluster.waiting[:self.candidate_limit]
        if self.action_mode == "task":
            for index, task in enumerate(candidates):
                mask[index] = any(node.can_allocate(task) for node in self._cluster.nodes)
        else:
            size = len(self.node_specs)
            for index, task in enumerate(candidates):
                for node_index, node in enumerate(self._cluster.nodes):
                    mask[index * size + node_index] = node.can_allocate(task)
        mask[-1] = True
        return mask

    def get_public_view(self) -> OnlineView:
        return public_view(self._cluster, self.candidate_limit)

    def get_observation(self) -> Observation:
        return encode(self.get_public_view(), self.candidate_limit, self.norm, self.include_backlog)

    def receive_arrived_tasks(self) -> None:
        self._cluster.receive_arrived_tasks()

    def advance_time(self) -> int:
        return self._cluster.advance_time()

    def _info(self, raw_reward: int) -> dict[str, Any]:
        return {"raw_reward": raw_reward, "raw_return": self.raw_return, "time": self.current_time}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("请先 reset 再执行动作")
        raw_reward = 0
        if self.action_space.contains(action) and int(action) == self.wait_action:
            raw_reward = self.advance_time()
        else:
            task, node = self.decode_action(action)
            if task >= min(self.candidate_limit, len(self._cluster.waiting)):
                raise ValueError("候选位置没有任务")
            # 内核重新检查资源与任务状态，拒绝无效动作且不改变状态。
            self._cluster.allocate(task, node)
        self.decisions += 1
        self.raw_return += raw_reward
        terminated = self._cluster.complete
        truncated = not terminated and (self.current_time >= self.max_time or self.decisions >= self.decision_limit)
        self._done = terminated or truncated
        info = self._info(raw_reward)
        if self._done:
            # 评估端只在终点读取全序列的未完成比例。
            info["unfinished_ratio"] = 1 - len(self._cluster.finished) / len(self._cluster.tasks)
            self._cluster.assert_consistent()
        return self.get_observation(), raw_reward / self.reward_scale, terminated, truncated, info

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            view = self.get_public_view()
            return f"t={self.current_time} candidates={len(view.candidates)} backlog={view.backlog}"
        return None

    def close(self) -> None:
        """仿真不持有外部资源。"""
