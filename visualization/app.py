"""运行在线调度并查看历史状态、对照结果和训练日志。"""
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

# Streamlit 直接运行本文件时也能导入项目根目录的包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import make_env
from experiments.evaluate import model_variant, rule_variants
from experiments.metrics import Episode, run_episode
from scheduler.generator import generate_tasks
from scheduler.settings import LOADS, ROOT, load_config, load_nodes
from visualization.plots import COLORS, gantt, metric_chart, replay_charts

LOAD_NAMES = {
    "low": "低负载", "medium": "中负载", "high": "高负载", "burst": "突发负载",
    "overall": "全部场景", "unseen_intensity": "未见到达强度",
    "long_heavy": "长任务偏多", "noisy_estimate": "较大估计误差",
}
EVENT_NAMES = {"arrive": "到达", "start": "开始", "finish": "完成"}
TASK_NAMES = {
    "task_id": "任务", "arrival_time": "到达", "cpu_required": "CPU", "memory_required": "内存 GB",
    "estimated_duration": "预计时长", "is_long": "长任务", "start_time": "开始",
    "finish_time": "完成", "assigned_node": "节点", "status": "状态",
    "waiting_time": "等待", "turnaround_time": "周转",
}


def show_nodes(nodes: list[dict[str, Any]]) -> None:
    for offset in range(0, len(nodes), 4):
        for column, node in zip(st.columns(min(4, len(nodes) - offset)), nodes[offset:offset + 4], strict=True):
            with column:
                with st.container(border=True):
                    st.subheader(f"Node {node['node']}")
                    st.caption(f"计算速度 {node['speed']:g}×")
                    st.progress(1 - node["free_cpu"] / node["cpu"],
                                text=f"CPU 剩余 {node['free_cpu']} / {node['cpu']} 核")
                    st.progress(1 - node["free_memory"] / node["memory"],
                                text=f"内存剩余 {node['free_memory']} / {node['memory']} GB")
                    running = "、".join(node["running"])
                    st.caption(f"运行中　{running}" if running else "运行中　无")


def numeric(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def download_csv(label: str, table: pd.DataFrame, name: str) -> None:
    st.download_button(label, table.to_csv(index=False).encode("utf-8-sig"), name,
                       mime="text/csv", key=f"download-{label}-{name}")


def show_replay(episode: Episode, context: dict[str, Any]) -> None:
    metrics = episode.metrics
    st.caption(f"{context['algorithm']} · {LOAD_NAMES[context['load']]} · {metrics['task_count']} 个任务 · 种子 {context['seed']}")
    one, two, three, four = st.columns(4)
    one.metric("平均周转", numeric(metrics["mean_turnaround"]))
    two.metric("P95 等待", numeric(metrics["p95_wait"]))
    three.metric("平均 CPU 占用", f"{metrics['cpu_utilization']:.1%}")
    four.metric("已完成", f"{metrics['finished_count']} / {metrics['task_count']}")
    if metrics["truncated"]:
        st.warning(f"仿真达到安全上限。未完成比例为 {metrics['unfinished_ratio']:.1%}。")

    end = int(metrics["simulated_until"])
    time = st.slider("仿真时间", 0, end, 0, key="replay-time") if end else 0
    state = episode.timeline[time]
    st.caption(f"t = {time}　·　已完成 {state['finished']}　·　候选 {len(state['candidates'])}　·　后备 {state['backlog']}")
    show_nodes(state["nodes"])
    candidates, current_events = st.columns(2)
    with candidates:
        st.subheader("候选队列")
        if state["candidates"]:
            st.dataframe(pd.DataFrame(state["candidates"]), hide_index=True, width="stretch")
        else:
            st.caption("队列为空。")
    event_columns = ["time", "kind", "task_id", "node_id", "queue_length"]
    events = pd.DataFrame(episode.events, columns=event_columns)
    with current_events:
        st.subheader("当前事件")
        current = events.loc[events["time"] == time, ["kind", "task_id", "node_id", "queue_length"]].copy()
        current["kind"] = current["kind"].map(EVENT_NAMES)
        if current.empty:
            st.caption("该时刻无调度事件。")
        else:
            st.dataframe(current.set_axis(["事件", "任务", "节点", "等待数"], axis=1),
                         hide_index=True, width="stretch")

    st.subheader("任务甘特图")
    st.plotly_chart(gantt(episode.tasks, end, time), key="gantt", use_container_width=True)
    left, right = st.columns(2)
    usage, queue = replay_charts(episode.timeline)
    with left:
        st.subheader("资源占用")
        st.plotly_chart(usage, key="usage", use_container_width=True)
    with right:
        st.subheader("队列长度")
        st.plotly_chart(queue, key="queue", use_container_width=True)
    tasks = pd.DataFrame(episode.tasks)
    with st.expander("任务执行记录与导出"):
        st.dataframe(tasks.rename(columns=TASK_NAMES), hide_index=True, width="stretch")
        metrics_table = pd.DataFrame([{**context, **metrics}])
        left, middle, right = st.columns(3)
        with left:
            download_csv("下载事件 CSV", events, "events.csv")
        with middle:
            download_csv("下载任务 CSV", tasks, "tasks.csv")
        with right:
            download_csv("下载指标 CSV", metrics_table, "metrics.csv")


def show_comparison() -> None:
    reports = sorted(
        (ROOT / "results").rglob("summary.csv"), key=lambda path: path.stat().st_mtime_ns, reverse=True
    )
    if not reports:
        st.info("运行 python -m experiments.evaluate 生成批量对照数据。")
        return
    selected = st.selectbox("实验记录", reports, format_func=lambda path: str(path.parent.relative_to(ROOT / "results")))
    summary = pd.read_csv(selected)
    scope = st.selectbox("比较范围", summary["load"].unique(), format_func=lambda name: LOAD_NAMES.get(name, name))
    data = summary[summary["load"] == scope]
    flagged = data.loc[data["truncated_runs"] > 0, "algorithm"].tolist()
    if flagged:
        st.warning(f"这些算法在所选范围内出现截断，完整回合指标留空。{'、'.join(flagged)}")
    left, right = st.columns(2)
    for column, metric in zip((left, right), ("mean_turnaround", "p95_wait"), strict=True):
        with column:
            st.plotly_chart(metric_chart(data, metric), key=f"comparison-{metric}", use_container_width=True)
    names = {
        "algorithm": "算法", "sequence_count": "序列数", "variant_count": "训练模型数 / 规则数",
        "truncated_runs": "截断回合", "unfinished_ratio": "平均未完成比例",
        "mean_turnaround": "平均周转", "p95_wait": "P95 等待",
    }
    st.dataframe(data[list(names)].rename(columns=names), hide_index=True, width="stretch")
    download_csv("下载对照指标 CSV", pd.read_csv(selected.with_name("metrics.csv")), "metrics.csv")


def show_training() -> None:
    logs = sorted(
        (ROOT / "logs").rglob("episodes.monitor.csv"), key=lambda path: path.stat().st_mtime_ns, reverse=True
    )
    logs.extend(sorted((ROOT / "results").rglob("episodes.monitor.csv")))
    if not logs:
        st.info("运行 python -m experiments.train --mode smoke 生成实际训练日志。")
        return
    log = st.selectbox("训练记录", logs, format_func=lambda path: str(path.parent.relative_to(ROOT)))
    try:
        data = pd.read_csv(log, comment="#")
    except pd.errors.EmptyDataError:
        data = pd.DataFrame()
    if data.empty:
        st.info("这次训练暂无完整回合。")
        return
    data["decisions"] = data["l"].cumsum()
    fig = px.line(data, x="decisions", y="raw_return", markers=True, color_discrete_sequence=COLORS,
                  labels={"decisions": "已完成回合累计决策步", "raw_return": "回合累计原始奖励"})
    st.plotly_chart(fig, key="training-reward", use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="异构集群调度实验台", layout="wide")
    st.title("异构集群调度实验台")
    config = load_config("experiment")
    nodes = load_nodes()

    with st.sidebar:
        st.header("仿真配置")
        algorithm = st.selectbox("调度算法", ("FCFS", "SJF", "Aging", "PPO"), key="algorithm")
        load = st.selectbox("负载", LOADS, format_func=LOAD_NAMES.get, index=1)
        count = st.number_input("任务数量", min_value=1, max_value=2000,
                                value=config["workload"]["task_count"], step=1, key="task-count")
        seed = st.number_input("随机种子", min_value=0, max_value=2**32 - 1, value=42, step=1)
        model = None
        if algorithm == "PPO":
            models = sorted((ROOT / "models").rglob("best_model.zip"))
            models.extend(sorted((ROOT / "results").rglob("best_model.zip")))
            if models:
                model = st.selectbox("已训练模型", models, format_func=lambda path: str(path.parent.relative_to(ROOT)))
            else:
                st.info("请先运行 python -m experiments.train --mode smoke。")
        run = st.button("运行仿真", type="primary", key="run", disabled=algorithm == "PPO" and model is None)

    if run:
        try:
            with st.spinner("正在执行离散时间仿真"):
                variant = model_variant(model) if model is not None else next(
                    policy for policy in rule_variants(config["aging_alpha"]) if policy.algorithm == algorithm
                )
                tasks = generate_tasks(nodes, config["workload"], load, int(seed), task_count=int(count))
                env = make_env(nodes, tasks, config, include_backlog=variant.include_backlog,
                               action_mode=variant.action_mode)
                if model is not None:
                    variant.policy.check_spaces(env)
                episode = run_episode(env, variant.policy, record_timeline=True)
                env.close()
                context = {"algorithm": variant.algorithm, "load": load, "seed": int(seed),
                           "model_version": variant.model_version}
                st.session_state["simulation"] = (episode, context)
                st.session_state.pop("replay-time", None)
        except (ValueError, OSError, RuntimeError) as error:
            st.error(str(error))

    replay, comparison, training = st.tabs(("调度回放", "算法对照", "训练曲线"))
    with replay:
        if "simulation" in st.session_state:
            show_replay(*st.session_state["simulation"])
        else:
            st.subheader("集群节点")
            show_nodes([
                {"node": node.node_id, "cpu": node.cpu, "free_cpu": node.cpu, "memory": node.memory,
                 "free_memory": node.memory, "speed": node.speed, "running": []}
                for node in nodes
            ])
            st.info("从侧栏选择算法与负载，运行仿真后即可查看调度回放。")
    with comparison:
        show_comparison()
    with training:
        show_training()


if __name__ == "__main__":
    main()
