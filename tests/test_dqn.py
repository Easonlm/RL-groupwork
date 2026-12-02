from argparse import Namespace

import numpy as np
import pytest
import torch

from algorithms.dqn import DQNPolicy, QNetwork, ReplayBatch, ReplayBuffer, optimize, td_targets
from experiments.common import read_json
from experiments.dqn_comparison import freeze, load_variants
from experiments.generate_data import digest, generate_split
from experiments.metrics import run_episode
from experiments.train_dqn import exploration_rate
from scheduler.environment import ClusterEnv
from scheduler.settings import load_config, load_nodes
from scheduler.task import TaskSpec


def fixed_network(bias, variant="dqn"):
    model = QNetwork(2, len(bias), (), variant)
    with torch.no_grad():
        model.action_values.weight.zero_()
        model.action_values.bias.copy_(torch.tensor(bias))
    return model


@pytest.mark.parametrize(("double", "continuing"), [(False, 11.0), (True, 5.0)])
def test_td_targets_mask_illegal_actions_and_both_endings(double, continuing):
    online = fixed_network([100.0, 9.0, 3.0])
    target = fixed_network([300.0, 4.0, 10.0])
    batch = ReplayBatch(
        torch.zeros(3, 2), torch.ones(3, 3, dtype=torch.bool), torch.tensor([1, 1, 1]),
        torch.tensor([1.0, 2.0, 3.0]), torch.zeros(3, 2),
        torch.tensor([[False, True, True], [False, False, False], [True, False, False]]),
        torch.tensor([False, True, False]), torch.tensor([False, False, True]),
    )
    targets = td_targets(batch, online, target, gamma=1, double=double)
    torch.testing.assert_close(targets, torch.tensor([continuing, 2.0, 3.0]))
    assert not targets.requires_grad
    with torch.no_grad():
        batch.next_masks[0] = False
    with pytest.raises(ValueError, match="no legal next action"):
        td_targets(batch, online, target, gamma=1, double=double)


def test_masked_greedy_and_seeded_uniform_exploration():
    policy = DQNPolicy(fixed_network([100.0, 1.0, 2.0, 99.0]))
    observation = np.zeros(2, dtype=np.float32)
    mask = np.array([False, True, True, False])
    rng = np.random.default_rng(42)
    assert policy.explore(observation, mask, 0, rng) == (2, False)
    actions = [policy.explore(observation, mask, 1, rng) for _ in range(1000)]
    assert set(actions) == {(1, True), (2, True)}
    assert 400 < actions.count((1, True)) < 600


@pytest.mark.parametrize("n_actions", [81, 21])
def test_dueling_aggregation_and_checkpoint(tmp_path, n_actions):
    network = QNetwork(121, n_actions, (128, 128), "dueling_double_dqn")
    observation = torch.zeros(3, 121)
    q_values = network(observation)
    assert q_values.shape == (3, n_actions)
    features = network.features(observation)
    torch.testing.assert_close(q_values.mean(dim=1, keepdim=True), network.state_value(features))
    path = tmp_path / "best.pt"
    DQNPolicy(network).save(path)
    reloaded = DQNPolicy.load(path)
    torch.testing.assert_close(reloaded.network(observation), q_values)
    env = ClusterEnv(load_nodes(), [TaskSpec("job", 0, 2, 4, 4, 4)],
                     action_mode="joint" if n_actions == 81 else "task")
    reloaded.check_spaces(env)


def test_replay_ring_copies_masks_and_preserves_flags():
    buffer = ReplayBuffer(2, 2, 3)
    obs = np.array([1.0, 2.0], dtype=np.float32)
    mask = np.array([False, True, True])
    with pytest.raises(ValueError, match="illegal"):
        buffer.add(obs, mask, 0, 0, obs, mask, False, False)
    for reward, terminated, truncated in [(0, False, False), (1, True, False), (2, False, True)]:
        buffer.add(obs, mask, 1, reward, obs, ~mask, terminated, truncated)
    obs[:] = 0
    mask[:] = False
    sample = buffer.sample(2, np.random.default_rng(42), "cpu")
    order = sample.rewards.argsort()
    assert sample.rewards[order].tolist() == [1, 2]
    assert sample.terminated[order].tolist() == [True, False]
    assert sample.truncated[order].tolist() == [False, True]
    assert sample.observations.tolist() == [[1, 2], [1, 2]]
    assert sample.masks.tolist() == [[False, True, True]] * 2
    assert sample.next_masks.tolist() == [[True, False, False]] * 2


def test_huber_step_updates_online_only():
    online, target = fixed_network([0.0, 0.0]), fixed_network([10.0, 99.0])
    optimizer = torch.optim.Adam(online.parameters(), lr=1e-2)
    batch = ReplayBatch(
        torch.zeros(1, 2), torch.tensor([[True, True]]), torch.tensor([0]),
        torch.zeros(1), torch.zeros(1, 2), torch.tensor([[True, False]]),
        torch.tensor([False]), torch.tensor([False]),
    )
    stats, _ = optimize(batch, online, target, optimizer, gamma=1.0, max_grad_norm=0.1)
    assert stats == {"td_loss": 9.5, "td_abs_error": 10.0, "grad_norm_before_clip": 1.0}
    assert 0 < online.action_values.bias[0] < 0.02 and online.action_values.bias[1] == 0
    assert all(p.grad is None for p in target.parameters())
    assert target.action_values.bias.tolist() == [10, 99]


def test_exploration_schedule_limits():
    config = {**load_config("dqn"), "steps": 100}
    assert exploration_rate(0, config) == 1
    assert exploration_rate(15, config) == pytest.approx(0.525)
    assert exploration_rate(30, config) == exploration_rate(100, config) == pytest.approx(0.05)


def test_task_actions_match_joint_dynamics_with_fastest_feasible_node():
    requests = [TaskSpec("big", 0, 32, 64, 10, 10), TaskSpec("small", 0, 16, 32, 1, 9)]
    task = ClusterEnv(load_nodes(), requests, action_mode="task")
    joint = ClusterEnv(load_nodes(), requests)
    np.testing.assert_array_equal(task.reset()[0], joint.reset()[0])
    assert task.action_space.n == 21 and task.wait_action == 20
    assert np.flatnonzero(task.action_masks()).tolist() == [0, 1, 20]
    # All legal nodes tie for the short estimate: lowest legal index wins.
    assert task.decode_action(1) == (1, 1)
    with pytest.raises(ValueError):
        task.step(2)
    assert task.decisions == 0
    for first, second in [(0, 2), (0, 1), *[(20, 80)] * 6]:
        one, two = task.step(first), joint.step(second)
        np.testing.assert_array_equal(one[0], two[0])
        assert one[1:] == two[1:]
    assert one[2:4] == (True, False)
    assert task._cluster.events == joint._cluster.events


def test_task_mask_hides_resource_blocked_candidate():
    requests = [TaskSpec(str(i), 0, 32, 64, 10, 10) for i in range(2)]
    env = ClusterEnv(load_nodes(), requests, action_mode="task")
    env.reset()
    assert env.decode_action(0) == (0, 2)
    env.step(0)
    assert np.flatnonzero(env.action_masks()).tolist() == [20]
    with pytest.raises(ValueError, match="没有可行节点"):
        env.step(0)
    assert env.decisions == 1


def test_comparison_action_metrics_and_wait_denominators():
    class WaitThenSlowNode:
        def select_action(self, observation, mask, view):
            return 0 if view.candidates and view.candidates[0].waiting else 80

    env = ClusterEnv(load_nodes(), [TaskSpec("job", 0, 1, 2, 4, 4)])
    result = run_episode(env, WaitThenSlowNode(), record_actions=True).metrics
    assert result["mean_turnaround"] == 5 and result["short_mean_wait"] == 1
    assert result["completion_rate"] == 1
    assert result["active_wait_ratio"] == pytest.approx(1 / 6)
    assert result["non_fastest_ratio"] == 1
    assert result["action_counts"] == {0: 1, 80: 5} and result["node_counts"] == {0: 1}


def test_heldout_data_reuses_test_distribution_with_new_sequences(tmp_path):
    config = load_config("experiment")
    options = {**config["splits"]["test"], "per_load": 1}
    old = generate_split(tmp_path, "test", split_options=options)
    heldout_seed = load_config("dqn")["heldout_seed"]
    new = generate_split(tmp_path, "dqn_test", split_options={**options, "seed": heldout_seed})
    for key in ("scenarios", "capacity", "workload", "nodes"):
        assert old[key] == new[key]
    for key in ("seed", "sha256"):
        assert {row[key] for row in old["sequences"]}.isdisjoint(row[key] for row in new["sequences"])


def test_freeze_demands_all_seeds_and_pins_checkpoint_digest(tmp_path, monkeypatch):
    import experiments.dqn_comparison as comparison

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "runs.json").write_text('{"mode": "full"}', encoding="utf-8")
    path = tmp_path / "best.pt"
    path.write_bytes(b"checkpoint")
    metadata = path.with_name("metadata.json")
    metadata.write_text("{}", encoding="utf-8")
    rows = [{"candidate": "dueling21", "seed": seed, "path": str(path),
             "sha256": digest(path), "metadata_sha256": digest(metadata)} for seed in (42, 43)]
    monkeypatch.setattr(comparison, "checkpoint_entries", lambda *_: rows)
    args = Namespace(run_dir=run_dir, output=tmp_path / "frozen.json", candidate=["dueling21"], data_dir=tmp_path)
    with pytest.raises(ValueError, match="requires completed runs"):
        freeze(args)
    assert not args.output.exists()
    rows.append({**rows[0], "seed": 44})
    freeze(args)
    plan = read_json(args.output)
    assert plan["entries"] == rows
    with pytest.raises(FileExistsError):
        freeze(args)
    path.write_bytes(b"modified checkpoint")
    with pytest.raises(ValueError, match="changed"):
        load_variants(plan["entries"])
