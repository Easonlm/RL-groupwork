"""静态对照图与可交互的调度图。"""
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

COLORS = ("#087f71", "#4472b7", "#ce7942", "#815bb4", "#87942f")
METRIC_LABELS = {
    "mean_turnaround": "平均周转时间", "p95_wait": "P95 等待时间",
}
PLOT_LABELS = {
    "start_time": "开始", "finish_time": "完成", "task_id": "任务",
    "arrival_time": "到达", "cpu_required": "CPU", "memory_required": "内存 GB",
    "run_length": "持续时长", "node": "节点",
}


def save_comparison_png(summary: pd.DataFrame, path: Path) -> None:
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    metrics = (("mean_turnaround", "Mean turnaround"), ("p95_wait", "Mean sequence P95 wait"))
    overall = summary[summary["load"] == "overall"].reset_index(drop=True)
    wide = len(overall) > len(COLORS)
    figure = Figure(figsize=(11.5, 4.8) if wide else (10.5, 4), layout="constrained")
    FigureCanvasAgg(figure)
    palette = colormaps["tab10"].colors if wide else COLORS
    for axis, (metric, label) in zip(figure.subplots(1, 2), metrics, strict=True):
        positions = range(len(overall))
        valid = overall[metric].notna()
        indices = overall.index[valid]
        colors = [palette[i % len(palette)] for i in indices]
        if wide:
            axis.barh(indices, overall.loc[valid, metric], color=colors)
            for i in overall.index[~valid]:
                axis.text(0.03, i, "N/A", transform=axis.get_yaxis_transform(), va="center", color="#6b7280")
            axis.set_yticks(list(positions), overall["algorithm"], fontsize=9)
            axis.set_ylim(len(overall) - 0.5, -0.5)
            axis.set_xlabel("Simulation ticks")
            axis.set_xlim(left=0)
        else:
            axis.bar(indices, overall.loc[valid, metric], color=colors)
            for i in overall.index[~valid]:
                axis.text(i, 0.045, "N/A", transform=axis.get_xaxis_transform(), ha="center", color="#6b7280")
            axis.set_xticks(list(positions), overall["algorithm"], rotation=15)
            axis.set_ylabel("Simulation ticks")
            axis.set_ylim(bottom=0)
        axis.set_title(label)
        axis.grid(axis="x" if wide else "y", alpha=0.25)
        axis.set_axisbelow(True)
    figure.savefig(path, dpi=160)


def gantt(tasks: list[dict[str, Any]], end: int, selected_time: int | None = None) -> go.Figure:
    """每个任务一行，同节点并行条形可独立查看。"""
    frame = pd.DataFrame(tasks).dropna(subset=["start_time"]).copy()
    if frame.empty:
        fig = go.Figure()
        fig.add_annotation(text="这次仿真没有启动任务", showarrow=False)
        return fig
    frame = frame.sort_values(["assigned_node", "start_time", "task_id"])
    frame["node"] = frame["assigned_node"].map(lambda node: f"Node {int(node)}")
    frame["run_length"] = frame["finish_time"].fillna(end) - frame["start_time"]
    # 截断时仍在运行的任务按实际观测区间绘制。
    fig = px.bar(frame, x="run_length", y="task_id", base="start_time", color="node",
                 orientation="h", labels=PLOT_LABELS,
                 hover_data=["start_time", "finish_time", "arrival_time", "cpu_required", "memory_required"],
                 color_discrete_sequence=COLORS)
    if selected_time is not None:
        fig.add_vline(x=selected_time, line_dash="dot", line_color="#667085")
    fig.update_xaxes(title="仿真时间", range=[0, max(1, end)])
    fig.update_yaxes(autorange="reversed", dtick=1 if len(frame) <= 35 else None)
    fig.update_layout(height=min(1100, max(320, 80 + 18 * len(frame))), barmode="overlay")
    return fig


def replay_charts(timeline: list[dict[str, Any]]) -> tuple[go.Figure, go.Figure]:
    frame = pd.DataFrame(timeline)
    resource = frame.rename(columns={"cpu": "CPU", "memory": "内存"})
    usage = px.line(resource, x="time", y=["CPU", "内存"], line_shape="hv",
                    labels={"time": "仿真时间", "value": "占用比例", "variable": "资源"},
                    color_discrete_sequence=COLORS)
    usage.update_yaxes(range=[0, 1], tickformat=".0%")
    queue = frame.rename(columns={"queue": "全部等待", "backlog": "后备"})
    queue_plot = px.line(queue, x="time", y=["全部等待", "后备"], line_shape="hv",
                         labels={"time": "仿真时间", "value": "任务数", "variable": "队列"},
                         color_discrete_sequence=COLORS)
    return usage, queue_plot


def metric_chart(summary: pd.DataFrame, metric: str) -> go.Figure:
    data = summary.dropna(subset=[metric])
    if data.empty:
        fig = go.Figure()
        fig.add_annotation(text="当前场景没有完整回合可比较", showarrow=False)
        return fig
    return px.bar(data, x="algorithm", y=metric, color="algorithm",
                  error_y=f"{metric}_sequence_std" if data[f"{metric}_sequence_std"].notna().any() else None,
                  labels={"algorithm": "调度算法", metric: f"{METRIC_LABELS[metric]}（仿真单位）"},
                  color_discrete_sequence=COLORS)
