"""训练三种带动作掩码的 DQN，并按固定验证序列选权重。"""
import csv
import platform
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from algorithms.dqn import DQNPolicy, DQNVariant, QNetwork, ReplayBuffer, optimize
from experiments.common import make_env, write_json
from experiments.generate_data import digest, read_split
from experiments.train import PACKAGES
from experiments.validation import Validation
from scheduler.environment import ActionMode
from scheduler.settings import load_config, load_nodes
from scheduler.task import TaskSpec


def exploration_rate(step: int, config: dict[str, Any]) -> float:
    fraction = min(1.0, step / max(1, config["steps"] * config["exploration_fraction"]))
    start, end = config["exploration_initial_eps"], config["exploration_final_eps"]
    return start + fraction * (end - start)


def train_dqn(
    variant: DQNVariant, action_mode: ActionMode, mode: str, seed: int,
    data_dir: Path, model_dir: Path, log_dir: Path, *, learning_rate: float | None = None,
) -> Path:
    config = load_config("dqn")
    config.update(config.pop("comparison_modes")[mode])
    config.pop("heldout_seed")
    if learning_rate is not None:
        config["learning_rate"] = learning_rate
    torch.set_num_threads(load_config("training")["torch_threads"])
    torch.manual_seed(seed)
    action_rng, replay_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    experiment, nodes = load_config("experiment"), load_nodes()
    training = read_split(data_dir / "train")
    records = read_split(data_dir / "validation", config["validation_per_load"])

    def sample(rng: np.random.Generator) -> tuple[TaskSpec, ...]:
        return training[int(rng.integers(len(training)))].tasks

    env = make_env(nodes, sample, experiment, record_events=False, action_mode=action_mode)
    val_env = make_env(nodes, records[0].tasks, experiment, record_events=False, action_mode=action_mode)
    name = f"{mode}_{variant}_{action_mode}_seed{seed}"
    output, logs = model_dir / name, log_dir / name
    output.mkdir(parents=True)
    logs.mkdir(parents=True)
    validation = Validation(val_env, records, output)
    best = output / "best_model.pt"
    device = config["device"]
    size, = env.observation_space.shape
    n_actions = int(env.action_space.n)
    online = QNetwork(size, n_actions, tuple(config["hidden_sizes"]), variant).to(device)
    target = QNetwork(size, n_actions, tuple(config["hidden_sizes"]), variant).to(device)
    target.load_state_dict(online.state_dict())
    target.requires_grad_(False).eval()
    policy = DQNPolicy(online)
    policy.check_spaces(val_env)
    optimizer = torch.optim.Adam(online.parameters(), lr=config["learning_rate"])
    replay = ReplayBuffer(config["buffer_size"], size, n_actions)
    steps = config["steps"]
    diagnostics = ("td_loss", "td_abs_error", "grad_norm_before_clip")
    quantiles = (("min", 0), ("p05", .05), ("p50", .5), ("p95", .95), ("max", 1))
    update_totals: Counter = Counter()
    choices: Counter = Counter()
    updates = total_updates = random_actions = episode_count = 0
    last_q = None
    previous_log = 0
    observation, _ = env.reset(seed=seed)
    mask = env.action_masks()
    start = perf_counter()
    try:
        with (
            (logs / "training.csv").open("w", encoding="utf-8", newline="") as diagnostics_file,
            (logs / "episodes.csv").open("w", encoding="utf-8", newline="") as episodes_file,
            (logs / "action_counts.csv").open("w", encoding="utf-8", newline="") as actions_file,
        ):
            log = csv.writer(diagnostics_file)
            log.writerow(["step", "epsilon", "random_fraction", "updates", "total_updates", "replay_size",
                          *diagnostics, *(f"legal_q_{label}" for label, _ in quantiles)])
            episodes = csv.writer(episodes_file)
            episodes.writerow(["episode", "step", "decisions", "raw_return", "simulation_time", "terminated",
                               "truncated", "unfinished_ratio"])
            actions = csv.writer(actions_file)
            actions.writerow(["step", "source", "action", "count"])

            for step in range(1, steps + 1):
                epsilon = exploration_rate(step - 1, config)
                action, explored = policy.explore(observation, mask, epsilon, action_rng)
                choices[("random" if explored else "greedy", action)] += 1
                random_actions += int(explored)
                following, reward, terminated, truncated, info = env.step(action)
                next_mask = env.action_masks()
                replay.add(observation, mask, action, reward, following, next_mask, terminated, truncated)
                if terminated or truncated:
                    episode_count += 1
                    episodes.writerow([episode_count, step, env.decisions, info["raw_return"], env.current_time,
                                       terminated, truncated, info["unfinished_ratio"]])
                if truncated:
                    raise RuntimeError(f"Training reached the safety cap at step {step}, t={env.current_time}, "
                                       f"unfinished={info['unfinished_ratio']:.3f}")
                if step >= max(config["learning_starts"], config["batch_size"]) and step % config["train_freq"] == 0:
                    for _ in range(config["gradient_steps"]):
                        batch = replay.sample(config["batch_size"], replay_rng, device)
                        progress, q_values = optimize(
                            batch, online, target, optimizer, gamma=config["gamma"],
                            max_grad_norm=config["max_grad_norm"],
                        )
                        update_totals.update(progress)
                        updates += 1
                        total_updates += 1
                    last_q = q_values[batch.masks]
                if step % config["target_update_interval"] == 0:
                    target.load_state_dict(online.state_dict())
                if step % config["log_every"] == 0 or step == steps:
                    distribution = ([] if last_q is None else np.quantile(
                        last_q.cpu().numpy(), [value for _, value in quantiles]).tolist())
                    log.writerow([step, epsilon, random_actions / (step - previous_log),
                                  updates, total_updates, replay.size,
                                  *(update_totals[key] / updates if updates else None for key in diagnostics),
                                  *(distribution or [None] * len(quantiles))])
                    actions.writerows((step, source, act, count) for (source, act), count in sorted(choices.items()))
                    for file in (diagnostics_file, actions_file, episodes_file):
                        file.flush()
                    update_totals.clear()
                    choices.clear()
                    updates = random_actions = 0
                    last_q = None
                    previous_log = step
                if step % config["eval_every"] == 0 or step == steps:
                    validation.evaluate(policy, step, lambda: policy.save(best))
                if terminated:
                    observation, _ = env.reset()
                    mask = env.action_masks()
                else:
                    observation, mask = following, next_mask
        elapsed = perf_counter() - start
        final = output / "final_model.pt"
        policy.save(final)
    finally:
        env.close()
        val_env.close()
    write_json(output / "metadata.json", {
        "mode": mode, "seed": seed, "algorithm": variant, "action_mode": action_mode, "n_actions": n_actions,
        "include_backlog": True, "observation_size": size,
        "parameter_counts": {"online": sum(p.numel() for p in online.parameters())},
        "requested_steps": steps, "actual_steps": steps, "training_episodes": episode_count,
        "training_seconds_including_validation": elapsed,
        "best_step": validation.best_step, "best_validation_unfinished_ratio": validation.best_key[0],
        "best_validation_cost_per_task": validation.best_key[1],
        "training_truncation": "abort_before_update",
        "training_config": config, "experiment": experiment, "nodes": [asdict(n) for n in nodes],
        "data": {
            split: {"manifest_sha256": digest(data_dir / split / "manifest.json"),
                    "sequences": [row.sequence_id for row in selected]}
            for split, selected in (("train", training), ("validation", records))
        },
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {package: version(package) for package in PACKAGES},
        "model_sha256": {path.name: digest(path) for path in (best, final)}, "log_path": str(logs),
    })
    print(f"{variant}/{action_mode} seed={seed}: {steps} decisions in {elapsed:.2f} s", flush=True)
    return best
