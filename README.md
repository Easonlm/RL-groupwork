# RL-groupwork

**基于深度强化学习的异构计算集群在线任务调度**

RL-groupwork is a Python simulator for online task scheduling on heterogeneous compute clusters. It compares reinforcement learning policies with rule-based schedulers and includes a Streamlit dashboard.

用本地 Python 模拟四个异构节点。FCFS、SJF、Aging 与 MaskablePPO 在相同的候选队列和任务序列上调度。Streamlit 支持交互仿真、时间回放、甘特图、训练及对照图表、CSV 下载。

## 安装

在项目根目录执行以下命令。使用 Python 3.11，所有节点 CPU 和内存容量均为仿真变量。

**Windows PowerShell**

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

可运行 `.\.venv\Scripts\Activate.ps1` 激活环境。若 PowerShell 阻止激活脚本，直接沿用上面的解释器路径运行下文各条命令。

**Linux（x86-64）**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -r requirements.txt
```

**macOS（Apple Silicon，原生 arm64 Python）**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

正式交付在 Windows 的 Python 3.11.9 和 CPU 版 PyTorch 上验证。其他平台需有对应的 Python 3.11 软件包。PyTorch 的不同平台安装命令见 [官方 2.7.1 安装说明](https://pytorch.org/get-started/previous-versions/#v271)。

## 运行和复现

```bash
python main.py
python -m pytest -q
python -m experiments.generate_data
python -m experiments.train --mode smoke
python -m streamlit run visualization/app.py
```

终端会打印 Streamlit 地址。浏览器中选择算法和负载，输入任务数与种子，点击「运行仿真」。选择 PPO 后可从项目模型列表加载已验证的权重。缺少模型时界面显示训练命令。

用外部 CSV 运行仿真需包含 `task_id,arrival_time,cpu_required,memory_required,estimated_duration,actual_workload`。可选 `is_long` 为布尔标签，省略时使用真实工作量 ≥ 40 的统计口径。任务到达时刻从 0 起，CPU 和内存需求必须为正整数。导入后会检查编号唯一以及每个任务至少有一个节点能容纳。

```bash
python main.py --csv data/test/test-medium-00.csv --algorithm SJF
python main.py --csv data/test/test-medium-00.csv --algorithm PPO --model models/smoke_backlog_seed42/best_model.zip
```

数据生成会核验已存在的数据清单与文件哈希。调节节点或负载参数后，使用 `--data-dir` 指向新目录以保存一套新数据，后续训练及评估使用同一参数。新一轮结果用未占用的 `--output` 路径。

## 实验入口

| 用途 | 命令 |
|---|---|
| 初步训练，一个种子 | `python -m experiments.train --mode quick` |
| 正式训练，默认三个种子 | `python -m experiments.train --mode full` |
| 重跑正式模型和三种规则的评估 | `python -m experiments.evaluate --output results/formal_test_r2` |
| 固定泛化数据，同批策略 | `python -m experiments.benchmark --output results/formal_generalization` |
| 正式消融，两种输入分别训练 | `python -m experiments.ablation --mode full --output results/formal_ablation` |
| 小规模四算法对照 | `python -m experiments.evaluate --model models/smoke_backlog_seed42/best_model.zip --limit-per-load 1 --output results/smoke_test_r2` |
| PPO 与三种 DQN 的 81/21 动作 Smoke 对照 | `python -m experiments.dqn_comparison train --mode smoke --output results/dqn_smoke_r2` |
| 在开发集配对评估并绘制学习曲线 | `python -m experiments.dqn_comparison validate --run-dir results/dqn_smoke_r2 --output results/dqn_smoke_r2/validation` |

`evaluate` 默认查找各正式种子的最佳完整模型。正式模型全缺时会提示并运行传统规则，也可通过重复传入 `--model` 指定权重。仅运行规则可加 `--rules-only`。使用 `--split validation` 比较验证结果，最终冻结配置后评估测试和泛化数据。DQN 对照的实验指标、正式验证方案和独立测试入口见 [DQN 对照报告](docs/DQN_COMPARISON_REPORT.md)。

## 文件与已验证结果

- `config/` 保存仿真、任务和训练配置，`scheduler/` 实现仿真与观测，`algorithms/` 实现策略。
- `experiments/` 提供数据生成、训练、配对评估和消融入口，`visualization/` 提供演示。
- `data/` 包含已固化的 96 条训练、16 条验证、80 条测试和 60 条泛化序列。
- `models/` 保存权重、检查点与训练配置，`logs/` 保存逐回合奖励与训练统计，`results/` 保存实际配对结果。
- `tests/` 包含单元及集成测试。原 PPO 三种子训练和 80 条固定序列的配对测试已完成。两项性能目标均未达到，数据见[正式对照结果](docs/EXPERIMENT_REPORT.md#正式三种子配对对照)。

详细教程、算法推导与结果在 [技术总结](docs/PROJECT_SUMMARY.md)、[算法说明](docs/ALGORITHM.md) 和 [实验报告](docs/EXPERIMENT_REPORT.md)。
