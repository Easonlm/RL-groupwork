import numpy as np
import pytest

from experiments.metrics import Episode
from experiments.validate_runtime import SpeedLimitedNodes, execution_metrics
from scheduler.node import NodeSpec
from scheduler.observation import NodeView, Normalization, OnlineView, TaskView, encode


@pytest.mark.parametrize(("estimate", "slack", "long_only", "expected"), [
    (8, 0, False, 0),
    (8, 1, False, 0),
    (8, 2, False, 1),
    (8, 0, True, 1),
    (30, 0, True, 0),
])
def test_eta_limit_keeps_ppo_order_within_the_allowed_nodes(estimate, slack, long_only, expected):
    class PreferSlow:
        def select_action(self, observation, mask, view):
            return int(np.flatnonzero(mask)[-1])

    nodes = (NodeSpec(0, 8, 8, 2), NodeSpec(1, 8, 8, 1.5))
    view = OnlineView((NodeView(8, 8, 2, 0, 0), NodeView(8, 8, 1.5, 0, 0)),
                      (TaskView(1, 1, estimate, 0),), 0)
    norm = Normalization(8, 8, 2, 150, 400, 200)
    observation = encode(view, 40, norm, True)
    mask = np.array([True, True] + [False] * 78 + [True])
    policy = SpeedLimitedNodes(nodes, norm, ppo=PreferSlow(), slack=slack, long_only=long_only)
    assert policy.select_action(observation, mask, view) == expected


def test_execution_breakdown_uses_finish_minus_start_and_preserves_censoring():
    tasks = [{"start_time": 1, "finish_time": 4, "is_long": False},
             {"start_time": 5, "finish_time": 14, "is_long": True}]
    episode = Episode({"terminated": True, "mean_wait": 2, "mean_turnaround": 8}, tasks, [], [])
    assert execution_metrics(episode) == {
        "mean_execution": 6, "short_mean_execution": 3, "long_mean_execution": 9,
        "short_execution_contribution": 1.5, "long_execution_contribution": 4.5,
    }
    episode.metrics["terminated"] = False
    assert all(value is None for value in execution_metrics(episode).values())
