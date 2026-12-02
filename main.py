"""使用手工任务运行基础仿真，或从 CSV 加载任务。"""
import argparse
import json
from pathlib import Path

from experiments.common import make_env
from experiments.evaluate import model_variant, rule_variants
from experiments.metrics import run_episode
from scheduler.generator import load_tasks
from scheduler.settings import load_config, load_nodes
from scheduler.task import TaskSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--algorithm", choices=("FCFS", "SJF", "Aging", "PPO"), default="FCFS")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    config = load_config("experiment")
    tasks = load_tasks(args.csv) if args.csv else [
        TaskSpec("A", 0, 5, 8, 8, 7),
        TaskSpec("B", 0, 28, 38, 6, 6),
        TaskSpec("C", 2, 6, 16, 5, 6),
        TaskSpec("D", 10, 4, 8, 4, 4),
    ]
    if args.algorithm == "PPO":
        if args.model is None:
            parser.error("PPO 需要 --model 指向已训练的 ZIP")
        variant = model_variant(args.model)
    else:
        variant = next(var for var in rule_variants(config["aging_alpha"]) if var.algorithm == args.algorithm)
    env = make_env(load_nodes(), tasks, config, include_backlog=variant.include_backlog, action_mode=variant.action_mode)
    if args.algorithm == "PPO":
        variant.policy.check_spaces(env)
    episode = run_episode(env, variant.policy)
    for event in episode.events:
        print(f"t={event['time']:3}  {event['kind']:6}  {event['task_id']}  node={event['node_id']}")
    print(json.dumps(episode.metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
