import numpy as np
import pytest

from algorithms.aging import Aging
from algorithms.fcfs import FCFS
from algorithms.sjf import SJF
from scheduler.environment import ClusterEnv
from scheduler.settings import load_nodes
from scheduler.task import TaskSpec


def job(index, *, arrival=0, cpu=1, memory=2, estimate=1, actual=3):
    return TaskSpec(str(index), arrival, cpu, memory, estimate, actual)


def test_shapes_mask_and_backfill():
    env = ClusterEnv(load_nodes(), [job(i, cpu=32, memory=64) for i in range(22)])
    obs, info = env.reset()
    assert info == {"time": 0, "raw_reward": 0, "raw_return": 0}
    assert obs.shape == (121,) and env.observation_space.contains(obs)
    assert env.get_public_view().backlog == 2 and len(env.get_public_view().candidates) == 20
    mask = env.action_masks()
    assert mask.dtype == np.bool_ and mask.shape == (81,)
    assert np.flatnonzero(mask).tolist() == [*range(2, 80, 4), 80]
    assert env.decode_action(78) == (19, 2)
    for invalid in (-1, 0, 79, 81, 2.5):
        with pytest.raises(ValueError):
            env.step(invalid)
    _, reward, terminated, truncated, _ = env.step(2)
    assert reward == 0 and not terminated and not truncated and env.current_time == 0
    assert len(env.get_public_view().candidates) == 20 and env.get_public_view().backlog == 1
    assert np.flatnonzero(env.action_masks()).tolist() == [80]
    assert env.step(80)[4]["raw_reward"] == -22
    env.reset()
    assert env.current_time == env.raw_return == env.decisions == 0
    assert len(env._cluster.events) == 22 and len(env._cluster.finished) == 0


def test_online_view_hides_workload_and_future_even_when_overdue():
    envs = [
        ClusterEnv(load_nodes(), [job(0, actual=actual), job(1, arrival=arrival)])
        for actual, arrival in ((8, 10), (200, 999))
    ]
    snapshots = []
    for env in envs:
        env.reset()
        with pytest.raises(ValueError):
            env.step(4)
        env.step(0)
        env.step(80)
        obs, *_, info = env.step(80)
        view = env.get_public_view()
        assert view.nodes[0].earliest_remaining == view.nodes[0].latest_remaining == 1
        assert not hasattr(view.nodes[0], "running") and not hasattr(view, "future")
        snapshots.append((view, obs, env.action_masks(), info))
    assert snapshots[0][0] == snapshots[1][0] and snapshots[0][3] == snapshots[1][3]
    for index in (1, 2):
        np.testing.assert_array_equal(snapshots[0][index], snapshots[1][index])


def test_idle_gap_and_truncation():
    env = ClusterEnv(load_nodes(), [job(0, arrival=3)], max_time=2, include_backlog=False)
    obs, _ = env.reset()
    assert env.observation_space.contains(obs) and obs.shape == (120,)
    assert env.step(80)[2:4] == (False, False)
    _, reward, terminated, truncated, info = env.step(80)
    assert reward == 0 and not terminated and truncated and info["unfinished_ratio"] == 1
    with pytest.raises(RuntimeError):
        env.step(80)


@pytest.mark.parametrize("policy", [FCFS(), SJF(), Aging(0.05)])
def test_rules_finish_and_reward_integral(policy):
    tasks = [job(i, cpu=2, memory=8, actual=i % 5 + 2, arrival=i // 26) for i in range(28)]
    env = ClusterEnv(load_nodes(), tasks)
    obs, _ = env.reset()
    raw_return = 0
    truncated = terminated = False
    while not (terminated or truncated):
        mask = env.action_masks()
        action = policy.select_action(obs, mask, env.get_public_view())
        assert mask[action]
        before = env.current_time
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.current_time - before == int(action == 80)
        assert env.observation_space.contains(obs) and reward == info["raw_reward"] / 20
        raw_return += info["raw_reward"]
    assert terminated and not truncated
    assert 0 < env.current_time < env.decisions
    assert raw_return == env.raw_return == -sum(t.finish_time - t.spec.arrival_time for t in env._cluster.finished)
    assert info["unfinished_ratio"] == 0
