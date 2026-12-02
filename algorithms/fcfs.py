"""允许回填的先来先服务。"""
from algorithms.base import choose
from scheduler.observation import ActionMask, Observation, OnlineView


class FCFS:
    def select_action(self, observation: Observation, action_mask: ActionMask, view: OnlineView) -> int:
        return choose(view, action_mask, lambda task: 0.0)
