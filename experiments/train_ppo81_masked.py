"""训练在采样与验证时均使用减法式老化＋最快＋1掩码的 PPO-81。"""
import argparse
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from math import ceil, inf
from pathlib import Path
from traceback import print_exc
from typing import Any

import numpy as np

from algorithms.base import Policy
from experiments.common import read_json, write_json
from experiments.generate_data import digest
from experiments.ppo81_hybrid import CASES, SEEDS
from experiments.train import train_one
from experiments.validation import Validation
from scheduler.environment import ClusterEnv
from scheduler.observation import ActionMask
from scheduler.settings import ROOT, load_config

MASK = CASES[0]
SELECTION = ("overall_unfinished_ratio", "high_p95_wait", "high_short_mean_wait", "high_mean_turnaround")
HIGH_COLUMNS = ("p95_wait", "short_mean_wait", "mean_turnaround")
TRAIN_SOURCES = ("experiments/train_ppo81_masked.py", "experiments/train.py", "experiments/validation.py")


class AgeETAEnv(ClusterEnv):
    """与上轮冻结的混合策略具有相同派发掩码。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.action_mode != "joint" or self.wait_action != 80 or self.observation_space.shape != (121,):
            raise ValueError("This mask requires the original 121-observation / 81-action space")
        self.mask_counts: Counter[str] = Counter()

    def action_masks(self) -> ActionMask:
        mask = np.zeros(self.action_space.n, dtype=np.bool_)
        score_limit, slot = inf, -1
        legal_nodes = []
        time = self.current_time
        nodes = self._cluster.nodes
        estimate = 0.0
        for index, task in enumerate(self._cluster.waiting[:self.candidate_limit]):
            spec = task.spec
            score = spec.estimated_duration - MASK["age_weight"] * (time - spec.arrival_time)
            if score >= score_limit:
                continue
            feasible = [i for i, node in enumerate(nodes) if node.can_allocate(task)]
            if feasible:
                legal_nodes, score_limit, slot, estimate = feasible, score, index, spec.estimated_duration
        if slot < 0:
            mask[self.wait_action] = True
            self.mask_counts["forced_wait"] += 1
            return mask
        runtimes = [ceil(estimate / self.node_specs[i].speed) for i in legal_nodes]
        limit = min(runtimes) + MASK["eta_slack"]
        allowed = [i for i, runtime in zip(legal_nodes, runtimes, strict=True) if runtime <= limit]
        for i in allowed:
            mask[slot * len(nodes) + i] = True
        self.mask_counts["multiple_nodes" if len(allowed) > 1 else "single_dispatch"] += 1
        return mask


def make_masked_env(nodes: Any, tasks: Any, config: dict[str, Any], **kwargs: Any) -> AgeETAEnv:
    scales = config["normalization"]
    return AgeETAEnv(
        nodes, tasks, candidate_limit=config["candidate_limit"],
        max_time=config["max_time"], reward_scale=config["reward_scale"],
        duration_scale=scales["duration"], waiting_scale=scales["waiting"], backlog_scale=scales["backlog"],
        **kwargs,
    )


def checkpoint_scores(rows: list[dict[str, Any]]) -> tuple[float, ...]:
    high = [row for row in rows if row["load"] == "high"]
    tail = (float(np.mean([row[key] for row in high]))
            if all(row[key] is not None for row in high) else inf for key in HIGH_COLUMNS)
    return float(np.mean([row["unfinished_ratio"] for row in rows])), *tail


class TailValidation(Validation):
    best_rank = (inf,) * len(SELECTION)

    def evaluate(self, policy: Policy, step: int, save: Callable[[], None]) -> None:
        rows = []
        env = self.env
        for record in self.records:
            obs, _ = env.reset(options={"tasks": record.tasks})
            while True:
                mask = env.action_masks()
                legal = np.flatnonzero(mask)
                action = int(legal[0]) if len(legal) == 1 else policy.select_action(obs, mask, env.get_public_view())
                if not env.action_space.contains(action) or not mask[action]:
                    raise RuntimeError("验证推理返回了被屏蔽的动作")
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            cost = -info["raw_return"] / len(record.tasks)
            waits = [task.start_time - task.spec.arrival_time for task in env._cluster.tasks] if terminated else []
            short = [wait for task, wait in zip(env._cluster.tasks, waits) if not task.spec.is_long]
            rows.append({
                "step": step, "sequence_id": record.sequence_id, "load": record.load,
                "raw_return": info["raw_return"], "cost_per_task": cost, "unfinished_ratio": info["unfinished_ratio"],
                "p95_wait": float(np.percentile(waits, 95)) if waits else None,
                "short_mean_wait": float(np.mean(short)) if short else None,
                "mean_turnaround": cost if terminated else None,
            })
        rank = checkpoint_scores(rows)
        if rank < self.best_rank:
            save()
            self.best_step, self.best_rank = step, rank
            self.best_key = rank[0], float(np.mean([row["cost_per_task"] for row in rows]))
        self.last_step = step
        self.write_rows(rows)
        print(f"validation step={step}: unfinished={rank[0]:.4f}, high P95={rank[1]:.3f}, "
              f"short wait={rank[2]:.3f}, turnaround={rank[3]:.3f}", flush=True)


def run_details(env: AgeETAEnv, validated: TailValidation) -> dict[str, Any]:
    return {
        "mask_policy": MASK,
        "training_action_masks": dict(env.mask_counts),
        "validation_selection": list(SELECTION),
        "best_validation_rank": {key: value if value < inf else None
                                 for key, value in zip(SELECTION, validated.best_rank, strict=True)},
    }


def training_protocol(mode: str) -> dict[str, Any]:
    config = load_config("training")
    config.update(config.pop("modes")[mode])
    comparison = load_config("dqn")["comparison_modes"][mode]
    config.update({key: comparison[key] for key in ("steps", "eval_every", "validation_per_load")})
    return config


def train_seed(mode: str, seed: int, data_dir: Path, output: Path) -> dict[str, Any]:
    path = output / "workers" / f"seed{seed}.log"
    with path.open("x", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            config = training_protocol(mode)
            model = train_one(
                mode, seed, data_dir, output / "models", output / "logs",
                overrides={key: config[key] for key in ("steps", "eval_every", "validation_per_load")},
                env_factory=make_masked_env, validation_type=TailValidation, run_details=run_details,
            )
            meta = read_json(model.with_name("metadata.json"))
            if sum(meta["training_action_masks"].values()) != meta["actual_steps"]:
                raise RuntimeError("Rollout steps and recorded training masks do not match")
            return {"seed": seed, "model": model.relative_to(output).as_posix()}
        except Exception as error:
            print_exc()
            return {"seed": seed, "error": repr(error)}


def train(args: argparse.Namespace) -> None:
    seeds = sorted(set(args.seed or SEEDS))
    if any(seed not in SEEDS for seed in seeds):
        raise ValueError(f"Expected seeds {SEEDS}")
    output = args.output.resolve()
    (output / "workers").mkdir(parents=True)
    baseline = read_json(ROOT / "results/ppo81_hybrid/frozen.json")
    config = training_protocol(args.mode)
    manifests = {name: digest(args.data_dir / name / "manifest.json") for name in ("train", "validation")}
    for entry in baseline["entries"]:
        metadata_path = Path(entry["path"]).with_name("metadata.json")
        metadata = read_json(metadata_path)
        if (digest(metadata_path) != entry["metadata_sha256"]
                or metadata["experiment"] != load_config("experiment")
                or (args.mode == "full" and metadata["training_config"] != config)
                or any(metadata["data"][name]["manifest_sha256"] != checksum for name, checksum in manifests.items())):
            raise ValueError("Training data or settings differ from the original PPO-81")
    protocol = {"mode": args.mode, "seeds": seeds, "training_config": config, "action_mask": MASK,
                "selection": list(SELECTION), "manifests": manifests,
                "source_sha256": {name: digest(ROOT / name) for name in TRAIN_SOURCES}}
    write_json(output / "training_plan.json", protocol)
    runs = []
    with ProcessPoolExecutor(max_workers=len(seeds)) as pool:
        futures = {pool.submit(train_seed, args.mode, seed, args.data_dir, output): seed for seed in seeds}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                row = {"seed": futures[future], "error": repr(error)}
            runs.append(row)
            runs.sort(key=lambda result: result["seed"])
            update = output / "runs.json.tmp"
            write_json(update, {"mode": args.mode, "runs": runs})
            update.replace(output / "runs.json")
            print(f"{len(runs)}/{len(seeds)} {row}", flush=True)
    if any("error" in row for row in runs):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
