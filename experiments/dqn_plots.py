"""训练与独立开发验证的诊断图。"""
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from experiments.common import read_json


def save_learning_curves(entries: list[dict[str, Any]], output: Path, labels: dict[str, str]) -> None:
    validation = Figure(figsize=(10.5, 6), layout="constrained")
    diagnostics = Figure(figsize=(10.5, 8), layout="constrained")
    for figure in (validation, diagnostics):
        FigureCanvasAgg(figure)
    cost, unfinished = validation.subplots(2, 1, sharex=True)
    q, loss, error, gradient, exploration, random = diagnostics.subplots(3, 2, sharex=True).flat
    palette = colormaps["tab10"].colors
    colors = {candidate: palette[index % len(palette)]
              for index, candidate in enumerate(dict.fromkeys(entry["candidate"] for entry in entries))}
    styles = ("-", "--", "-.", ":")
    seed_styles = {seed: styles[index % len(styles)]
                   for index, seed in enumerate(sorted({entry["seed"] for entry in entries}))}
    has_dqn = False
    has_complete_cost = False
    for entry in entries:
        candidate = entry["candidate"]
        path = Path(entry["path"]).parent
        label = f"{labels[candidate]} / {entry['seed']}"
        trace = pd.read_csv(path / "validation.csv").groupby("step")[["cost_per_task", "unfinished_ratio"]].mean()
        model = read_json(path / "metadata.json")
        # A partial return is a lower bound. Keep it out of the complete-cost curve.
        completed = trace["cost_per_task"].where(trace["unfinished_ratio"].eq(0))
        has_complete_cost |= bool(completed.notna().any())
        color, style = colors[candidate], seed_styles[entry["seed"]]
        cost.plot(trace.index, completed, label=label, color=color, linestyle=style, marker=".", linewidth=1.2)
        unfinished.plot(trace.index, trace["unfinished_ratio"], color=color, linestyle=style, marker=".", linewidth=1.2)
        cost.scatter(model["best_step"], completed.reindex([model["best_step"]]), color=color, s=30)
        if "algorithm" not in model:
            continue
        has_dqn = True
        train = pd.read_csv(Path(model["log_path"]) / "training.csv")
        step = train["step"]
        q.plot(step, train["legal_q_p50"], label=label, color=color, linestyle=style)
        q.fill_between(step, train["legal_q_p05"], train["legal_q_p95"], color=color, alpha=0.12)
        for axis, key in ((loss, "td_loss"), (error, "td_abs_error"), (gradient, "grad_norm_before_clip"),
                          (exploration, "epsilon"), (random, "random_fraction")):
            axis.plot(step, train[key], color=color, linestyle=style, linewidth=1.2)
    for axis, label in ((cost, "Turnaround / task (ticks)"), (unfinished, "Unfinished tasks"),
                        (q, "Legal Q · median and p05–p95"), (loss, "Huber TD loss"), (error, "Mean |TD error|"),
                        (gradient, "Gradient norm before clipping"), (exploration, "Epsilon"),
                        (random, "Random action fraction")):
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for axis in (unfinished, exploration, random):
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_xlabel("Training decisions")
    handles, legend_labels = cost.get_legend_handles_labels()
    validation.legend(handles, legend_labels, loc="outside upper center", ncols=2, fontsize=8)
    if not has_complete_cost:
        cost.set_yticks([])
        cost.text(0.5, 0.5, "Complete turnaround unavailable across validation checkpoints",
                  ha="center", va="center", transform=cost.transAxes)
    validation.savefig(output / "validation_curves.png", dpi=150)
    if has_dqn:
        q.legend(fontsize=8, loc="best")
        diagnostics.savefig(output / "dqn_diagnostics.png", dpi=150)
