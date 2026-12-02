import numpy as np
import pytest

from experiments.metrics import Episode
from experiments.validate_priority import ShortlistPPO, task_wait_metrics
from scheduler.observation import NodeView, OnlineView, TaskView

VIEW = OnlineView(
    (NodeView(8, 8, 1, 0, 0), NodeView(8, 8, 2, 0, 0)),
    tuple(TaskView(1, 1, estimate, 0) for estimate in [2, 5, 1, 2, 3]),
    0,
)


@pytest.mark.parametrize(("top_k", "allowed"), [
    (None, [0, 1, 3, 6, 9, 10]),
    (1, [0, 1]),
    (2, [0, 1, 6]),
    (4, [0, 1, 3, 6, 9]),
])
def test_shortlist_respects_resource_mask_and_queue_ties(top_k, allowed):
    class PickLast:
        def select_action(self, observation, mask, view):
            assert list(np.flatnonzero(mask)) == allowed
            return allowed[-1]

    original = np.array([True, True, False, True, False, False, True, False, False, True, True])
    mask = original.copy()
    policy = ShortlistPPO(PickLast(), top_k)
    assert policy.select_action(np.zeros(30), mask, VIEW) == allowed[-1]
    np.testing.assert_array_equal(original, mask)


def test_when_only_advance_is_feasible_no_model_call_is_needed():
    policy = ShortlistPPO(None, 2)
    mask = np.array([False] * 10 + [True])
    assert policy.select_action(np.zeros(30), mask, VIEW) == 10


def test_wait_metrics_use_workload_labels_and_preserve_missing_values():
    tasks = [{"is_long": label, "waiting_time": wait}
             for label, wait in [(False, 1), (False, 5), (True, 4), (True, 24)]]
    episode = Episode({"terminated": True}, tasks, [], [])
    assert task_wait_metrics(episode) == {
        "short_count": 2, "long_count": 2, "short_mean_wait": 3.0,
        "long_p95_wait": 23.0, "long_max_wait": 24,
    }
    episode.metrics["terminated"] = False
    tasks[-1]["waiting_time"] = None
    assert task_wait_metrics(episode)["long_p95_wait"] is None
