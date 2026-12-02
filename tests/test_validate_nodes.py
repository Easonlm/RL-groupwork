import numpy as np

from algorithms.sjf import SJF
from experiments.validate_nodes import Top1Nodes
from scheduler.node import NodeSpec
from scheduler.observation import NodeView, Normalization, OnlineView, TaskView, encode

NODES = (NodeSpec(0, 8, 8, 2), NodeSpec(1, 8, 8, 1.5))
NORM = Normalization(8, 8, 2, 150, 400, 200)


def test_window_40_selects_and_remaps_tasks_beyond_slot_20():
    selected = TaskView(2, 4, 2, 9)
    tasks = tuple(TaskView(1, 1, 10, 0) for _ in range(25)) + (selected,)
    nodes = (NodeView(8, 8, 2, 0, 0), NodeView(8, 8, 1.5, 0, 0))
    view = OnlineView(nodes, tasks, 0)
    observation = encode(view, 40, NORM, True)
    mask = np.array([True] * 52 + [False] * 28 + [True])

    class CheckProjected:
        def select_action(self, obs, projected_mask, projected_view):
            assert obs.shape == (111,)
            assert projected_view.candidates[-1] == selected
            assert projected_view.backlog == 6
            assert list(np.flatnonzero(projected_mask)) == [38, 39]
            return 39

    ppo = Top1Nodes("PPO-Top1", NODES, NORM, ppo=CheckProjected())
    fastest = Top1Nodes("SJF", NODES, NORM)
    assert ppo.select_action(observation, mask, view) == 51
    assert fastest.select_action(observation, mask, view) == SJF().select_action(observation, mask, view) == 50
    assert ppo.extended_dispatches == fastest.extended_dispatches == 1


def test_balanced_node_uses_both_resource_margins_and_only_counts_wait_at_advance():
    task = TaskView(2, 4, 20, 0)
    nodes = (NodeView(6, 4, 2, 0, 0), NodeView(8, 8, 1.5, 0, 0))
    view = OnlineView(nodes, (task,), 3)
    observation = encode(view, 20, NORM, True)
    mask = np.array([True, True] + [False] * 38 + [True])
    balance = Top1Nodes("Balance", NODES, NORM)
    assert balance.select_action(observation, mask, view) == 1
    assert balance.inside_ticks == balance.outside_ticks == 0
    mask[:2] = False
    assert balance.select_action(observation, mask, view) == 40
    assert (balance.inside_ticks, balance.outside_ticks) == (1, 3)
