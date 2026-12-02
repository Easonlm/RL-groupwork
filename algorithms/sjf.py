"""最短预计作业优先。"""
from algorithms.base import choose
from scheduler.observation import ActionMask, Observation, OnlineView


class SJF:
    def select_action(self, observation: Observation, action_mask: ActionMask, view: OnlineView) -> int:
        return choose(view, action_mask, lambda task: task.estimate)
