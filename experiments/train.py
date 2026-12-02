"""在 CPU 训练并通过固定验证集选择 MaskablePPO 权重。"""
import argparse
import platform
from collections.abc import Callable, Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from algorithms.ppo import PPOPolicy, build_model, parameter_counts
from experiments.common import make_env, write_json
from experiments.generate_data import digest, read_split
from experiments.validation import Validation
from scheduler.environment import ActionMode, ClusterEnv
from scheduler.settings import ROOT, load_config, load_nodes
from scheduler.task import TaskSpec

PACKAGES = ("numpy", "pandas", "PyYAML", "gymnasium", "torch", "stable-baselines3",
            "sb3-contrib", "matplotlib", "pyparsing", "plotly", "streamlit", "pyarrow", "pytest")


class ValidationCallback(BaseCallback):
    """每轮独立验证使用掩码，先看完成比例，再比较每任务周转代价。"""

    def __init__(self, validation: Validation, interval: int) -> None:
        super().__init__()
        self.validation = validation
        self.interval = interval

    def _on_step(self) -> bool:
        # 截断轨迹不能进入 PPO 更新，避免提前截断获得低成本。
        if any(info.get("TimeLimit.truncated") for info in self.locals["infos"]):
            raise RuntimeError("训练回合触及安全上限。请检查负载、策略和 max_time，再重新训练。")
        return True

    def _evaluate(self) -> None:
        policy = PPOPolicy(self.model)
        policy.check_spaces(self.validation.env)
        self.validation.evaluate(policy, self.num_timesteps,
                                 lambda: self.model.save(self.validation.path / "best_model.zip"))

    def _on_rollout_start(self) -> None:
        if self.num_timesteps - self.validation.last_step >= self.interval:
            self._evaluate()

    def _on_training_end(self) -> None:
        if self.num_timesteps != self.validation.last_step:
            self._evaluate()


def train_one(
    mode: str, seed: int, data_dir: Path, model_dir: Path, log_dir: Path,
    *, include_backlog: bool = True, action_mode: ActionMode = "joint",
    overrides: dict[str, Any] | None = None,
    env_factory: Callable[..., ClusterEnv] = make_env,
    validation_type: type[Validation] = Validation,
    run_details: Callable[[ClusterEnv, Validation], dict[str, Any]] | None = None,
) -> Path:
    config = load_config("training")
    experiment = load_config("experiment")
    nodes = load_nodes()
    options = {**config.pop("modes")[mode], **(overrides or {})}
    config.update(options)
    goal = config.get("steps", config["total_timesteps"])
    if goal < 1 or config["eval_every"] < 1 or config["checkpoint_every"] < 1:
        raise ValueError("训练步数与日志间隔必须为正")
    training = read_split(data_dir / "train")
    validation = read_split(data_dir / "validation", options.get("validation_per_load"))

    def sample(rng: np.random.Generator) -> tuple[TaskSpec, ...]:
        return training[int(rng.integers(len(training)))].tasks

    action_label = "_task" if action_mode == "task" else ""
    name = f"{mode}_{'backlog' if include_backlog else 'no_backlog'}{action_label}_seed{seed}"
    output = model_dir / name
    logs = log_dir / name
    # 每组种子和特征配置保留独立产物。带后缀的追加运行避免覆盖。
    index = 2
    while output.exists() or logs.exists():
        output, logs = model_dir / f"{name}_r{index}", log_dir / f"{name}_r{index}"
        index += 1
    output.mkdir(parents=True)
    logs.mkdir(parents=True)
    torch.set_num_threads(config["torch_threads"])
    env = env_factory(nodes, sample, experiment, include_backlog=include_backlog,
                      record_events=False, action_mode=action_mode)
    monitored = Monitor(env, str(logs / "episodes"), info_keywords=("raw_return",))
    val_env = env_factory(nodes, validation[0].tasks, experiment, include_backlog=include_backlog,
                          record_events=False, action_mode=action_mode)
    model = build_model(monitored, config, seed)
    model.set_logger(configure(str(logs), ["csv"]))
    counts = parameter_counts(model)
    print(f"seed={seed}, parameters={counts}")

    validated = validation_type(val_env, validation, output)
    checkpoint = CheckpointCallback(min(goal, config["checkpoint_every"]), str(output / "checkpoints"))
    start = perf_counter()
    try:
        model.learn(goal, callback=[ValidationCallback(validated, config["eval_every"]), checkpoint])
        elapsed = perf_counter() - start
        model.save(output / "final_model.zip")
    finally:
        monitored.close()
        val_env.close()
    metadata = {
        "mode": mode, "seed": seed, "include_backlog": include_backlog,
        "action_mode": action_mode, "n_actions": int(env.action_space.n),
        "parameter_counts": counts, "requested_steps": goal, "actual_steps": model.num_timesteps,
        "training_seconds_including_validation": elapsed,
        "best_step": validated.best_step, "best_validation_unfinished_ratio": validated.best_key[0],
        "best_validation_cost_per_task": validated.best_key[1],
        "training_config": config, "experiment": experiment, "nodes": [asdict(n) for n in nodes],
        "data": {
            name: {"manifest_sha256": digest(data_dir / name / "manifest.json"),
                   "sequences": [row.sequence_id for row in records]}
            for name, records in (("train", training), ("validation", validation))
        },
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {package: version(package) for package in PACKAGES},
        "model_sha256": {name: digest(output / name) for name in ("best_model.zip", "final_model.zip")},
        "log_path": str(logs),
    }
    if run_details is not None:
        metadata.update(run_details(env, validated))
    write_json(output / "metadata.json", metadata)
    print(f"{model.num_timesteps} decisions in {elapsed:.2f} s. Best model: {output / 'best_model.zip'}")
    return output / "best_model.zip"


def selected_seeds(mode: str, explicit: list[int] | None) -> list[int]:
    defaults = load_config("training")["training_seeds"]
    return explicit if explicit else defaults if mode == "full" else defaults[:1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "quick", "full"), default="smoke")
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--no-backlog", action="store_true")
    parser.add_argument("--action-mode", choices=("joint", "task"), default="joint")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs")
    args = parser.parse_args()
    for seed in selected_seeds(args.mode, args.seed):
        train_one(args.mode, seed, args.data_dir, args.model_dir, args.log_dir,
                  include_backlog=not args.no_backlog, action_mode=args.action_mode)


if __name__ == "__main__":
    main()
