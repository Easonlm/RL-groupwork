"""调度策略接口与三个规则共用的节点选择。"""
from collections.abc import Callable
from math import ceil
from typing import Protocol

from scheduler.observation import ActionMask, Observation, OnlineView, TaskView


class Policy(Protocol):
    def select_action(self, observation: Observation, action_mask: ActionMask, view: OnlineView) -> int:
        """返回一个动作编号。"""


def choose(
    view: OnlineView, mask: ActionMask, priority: Callable[[TaskView], float],
) -> int:
    """优先级越小越先分配，平局按队列顺序和节点索引解决。"""
    node_count = len(view.nodes)
    for task_index in sorted(range(len(view.candidates)), key=lambda index: priority(view.candidates[index])):
        start = task_index * node_count
        feasible = [index for index in range(node_count) if mask[start + index]]
        if feasible:
            task = view.candidates[task_index]
            node_index = min(feasible, key=lambda index: ceil(task.estimate / view.nodes[index].speed))
            return start + node_index
    return len(mask) - 1
