import numpy as np
import torch

from algorithms.ppo import build_model
from experiments.ppo81_hybrid import CASES, HybridPPO
from experiments.train_ppo81_masked import AgeETAEnv, checkpoint_scores
from scheduler.environment import ClusterEnv
from scheduler.settings import load_config, load_nodes
from scheduler.task import TaskSpec
from stable_baselines3.common.callbacks import BaseCallback


class FirstLegal:
    def select_action(self, observation, mask, view):
        self.queried = mask.copy()
        return int(np.flatnonzero(mask)[0])


def test_training_mask_matches_frozen_inference_on_same_trajectory():
    config = load_config("experiment")
    nodes = load_nodes()
    tasks = (
        TaskSpec("big", 0, 32, 64, 15, 15), TaskSpec("one", 0, 16, 16, 7, 7),
        TaskSpec("two", 0, 16, 16, 7, 7), TaskSpec("later", 3, 16, 16, 4, 4),
    )
    unrestricted, masked = ClusterEnv(nodes, tasks), AgeETAEnv(nodes, tasks)
    probe = FirstLegal()
    prior = HybridPPO(probe, CASES[0], config)
    obs, _ = unrestricted.reset()
    masked.reset()
    while True:
        probe.queried = None
        action = prior.select_action(obs, unrestricted.action_masks(), unrestricted.get_public_view())
        expected = probe.queried
        if expected is None:
            expected = np.arange(81) == action
        np.testing.assert_array_equal(masked.action_masks(), expected)
        obs, *rest = unrestricted.step(action)
        other_obs, *other_rest = masked.step(action)
        np.testing.assert_array_equal(obs, other_obs)
        assert rest == other_rest
        if rest[1] or rest[2]:
            assert rest[1] and not rest[2]
            break
    assert masked.mask_counts["forced_wait"] > 0
    assert masked.mask_counts["multiple_nodes"] > 0


def test_age_changes_priority_and_eta_mask_excludes_slower_nodes():
    env = AgeETAEnv(load_nodes(), [
        TaskSpec("old", 0, 12, 12, 8, 8), TaskSpec("new", 40, 12, 12, 7, 7),
    ])
    env.reset()
    for _ in range(40):
        env.step(80)
    # 8 - .05 * 40 < 7; nodes 1 and 3 need > 5 ticks, node 2 needs 4.
    np.testing.assert_array_equal(np.flatnonzero(env.action_masks()), [2])


def test_sb3_collects_a_restricted_mask_for_each_decision():
    class ObserveMasks(BaseCallback):
        def _on_step(self):
            mask = self.locals["action_masks"][0]
            action = int(self.locals["actions"][0])
            assert mask[action]
            assert np.count_nonzero(mask[:-1].reshape(20, 4).any(axis=1)) <= 1
            assert mask[-1] != mask[:-1].any()
            return True

    torch.set_num_threads(1)
    env = AgeETAEnv(load_nodes(), [TaskSpec("small", 0, 16, 12, 7, 7)])
    config = load_config("training")
    config.update(n_steps=16, batch_size=8, n_epochs=1)
    build_model(env, config, seed=42).learn(48, callback=ObserveMasks())
    assert sum(env.mask_counts.values()) == 48
    assert env.mask_counts["multiple_nodes"] > 0


def test_selection_prefers_completion_then_high_load_p95():
    baseline = {"load": "high", "unfinished_ratio": 0.0, "p95_wait": 10.0,
                "short_mean_wait": 4.0, "mean_turnaround": 20.0}
    assert checkpoint_scores([baseline]) < checkpoint_scores([{**baseline, "unfinished_ratio": .005,
                                                                 "p95_wait": None, "mean_turnaround": None}])
    assert checkpoint_scores([baseline]) < checkpoint_scores([{**baseline, "p95_wait": 11.0,
                                                                 "short_mean_wait": 2.0}])
