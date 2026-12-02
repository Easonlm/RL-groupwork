import numpy as np
import pytest

from algorithms.aging import Aging
from algorithms.fcfs import FCFS
from algorithms.sjf import SJF
from scheduler.observation import NodeView, OnlineView, TaskView


@pytest.mark.parametrize(("policy", "initial"), [(FCFS(), 1), (SJF(), 3), (Aging(1), 1)])
def test_rules_on_public_view(policy, initial):
    view = OnlineView((NodeView(4, 8, 1, 0, 0), NodeView(8, 16, 2, 0, 0)),
                      (TaskView(2, 4, 12, 15), TaskView(1, 2, 6, 0)), 1)
    observation = np.zeros(121, dtype=np.float32)
    assert policy.select_action(observation, np.ones(5, dtype=bool), view) == initial
    assert policy.select_action(observation, np.array([0, 0, 1, 0, 1], dtype=bool), view) == 2
    assert policy.select_action(observation, np.array([0, 0, 0, 0, 1], dtype=bool), view) == 4
