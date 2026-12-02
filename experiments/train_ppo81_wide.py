"""训练只扩大隐藏层宽度的 PPO-81，复用原训练和选模入口。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from traceback import print_exc
from typing import Any

from experiments.common import read_json, write_json
from experiments.generate_data import digest
from experiments.ppo81_hybrid import SEEDS, verify_weights
from experiments.train import train_one
from scheduler.settings import ROOT, load_config

WIDTHS = (256, 256)
PARAMETERS = {"actor": 117841, "critic": 97281, "total": 215122}
TRAIN_SOURCES = ("experiments/train_ppo81_wide.py", "experiments/train.py", "experiments/validation.py")


def training_protocol(mode: str) -> dict[str, Any]:
    config = load_config("training")
    config.update(config.pop("modes")[mode])
    comparison = load_config("dqn")["comparison_modes"][mode]
    return {**config, **{key: comparison[key] for key in ("steps", "eval_every", "validation_per_load")},
            "hidden_sizes": list(WIDTHS)}


def train_seed(mode: str, seed: int, data_dir: Path, output: Path) -> dict[str, Any]:
    path = output / "workers" / f"ppo81-seed{seed}.log"
    row: dict[str, Any] = {"candidate": "ppo81", "seed": seed}
    with path.open("x", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            config = training_protocol(mode)
            model = train_one(
                mode, seed, data_dir, output / "models", output / "logs",
                overrides={key: config[key] for key in ("steps", "eval_every", "validation_per_load", "hidden_sizes")},
            )
            meta = read_json(model.with_name("metadata.json"))
            if (meta["parameter_counts"] != PARAMETERS or meta["training_config"] != config
                    or meta["actual_steps"] != config["steps"]):
                raise RuntimeError("Training output does not match the wide PPO-81 protocol")
            row["model"] = model.relative_to(output).as_posix()
        except Exception as error:
            print_exc()
            row["error"] = repr(error)
    return row


def train(args: argparse.Namespace) -> None:
    seeds = sorted(set(args.seed or SEEDS))
    if any(seed not in SEEDS for seed in seeds):
        raise ValueError(f"Expected seeds {SEEDS}")
    baseline = read_json(ROOT / "results/ppo81_hybrid/frozen.json")
    verify_weights(baseline["entries"], baseline)
    config = training_protocol(args.mode)
    manifests = {name: digest(args.data_dir / name / "manifest.json") for name in ("train", "validation")}
    for entry in baseline["entries"]:
        metadata = read_json(Path(entry["path"]).with_name("metadata.json"))
        expected = {**metadata["training_config"], "hidden_sizes": list(WIDTHS)}
        if (metadata["experiment"] != load_config("experiment")
                or (args.mode == "full" and expected != config)
                or any(metadata["data"][name]["manifest_sha256"] != checksum for name, checksum in manifests.items())):
            raise ValueError("Training data or settings other than the hidden sizes differ from the original PPO-81")

    output = args.output.resolve()
    (output / "workers").mkdir(parents=True)
    write_json(output / "training_plan.json", {
        "mode": args.mode, "seeds": seeds, "training_config": config, "parameter_counts": PARAMETERS,
        "manifests": manifests, "source_sha256": {name: digest(ROOT / name) for name in TRAIN_SOURCES},
    })
    runs = []
    with ProcessPoolExecutor(max_workers=len(seeds)) as pool:
        futures = {pool.submit(train_seed, args.mode, seed, args.data_dir, output): seed for seed in seeds}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                row = {"candidate": "ppo81", "seed": futures[future], "error": repr(error)}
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
