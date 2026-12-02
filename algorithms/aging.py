"""按等待时长提高任务优先级。"""
from math import isfinite

from algorithms.base import choose
from scheduler.observation import ActionMask, Observation, OnlineView


class Aging:
    def __init__(self, alpha: float) -> None:
        if not isfinite(alpha) or alpha < 0:
            raise ValueError("Aging alpha 必须为有限非负数")
        self.alpha = alpha

    def select_action(self, observation: Observation, action_mask: ActionMask, view: OnlineView) -> int:
        return choose(view, action_mask, lambda task: -(1 + self.alpha * task.waiting) / task.estimate)
