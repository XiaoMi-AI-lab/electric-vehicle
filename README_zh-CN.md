# Vehicle Power Control

[English](README.md)

Vehicle Power Control 是一个面向电动汽车热管理、电池与动力总成物理增强神经网络
（PENN），以及基于强化学习的能量与热管理控制的研究仓库。仓库包含四个可独立运行的
模块：

| 模块 | 目录 | 内容 |
| --- | --- | --- |
| 热管理 | `Thermal management system/` | MATLAB/Simulink 制冷、制热模型，已验证的 COP 接口工作簿，以及 1,000 条 1 Hz 实车热管理路试数据 |
| 电池 | `Battery/` | 电池电热 PENN、已发布的 Keras 权重和 5,000 条样例数据 |
| 动力总成 | `Powertrain/` | 双电机功率与冷却液温度 PENN、已发布权重、效率 Map 和 5,000 条样例数据 |
| 强化学习 | `RL/` | 1 Hz 耦合整车仿真环境，以及六个已发布的冷、热场景 PENN-DDPG 策略 |

本项目仅用于研究，不是量产车辆控制软件，不得用于车辆实装或安全关键决策。

## 目录结构

```text
.
|-- README.md
|-- README_zh-CN.md
|-- LICENSE
|-- DATA_LICENSE.md
|-- CITATION.cff
|-- requirements-python.txt
|-- Thermal management system/
|   |-- README.md
|   |-- data/
|   |   |-- README.md
|   |   `-- thermal_roadtest_1000.csv
|   `-- vehicle_thermal_management/
|       |-- models/
|       |-- scripts/
|       |-- docs/
|       `-- COP_agent_*.xlsx
|-- Battery/
|   |-- README.md
|   |-- src/
|   |-- models/
|   |-- data/
|   |-- examples/
|   `-- train.py
|-- Powertrain/
|   |-- README.md
|   |-- src/
|   |-- models/
|   |-- assets/motor_maps/
|   |-- data/
|   |-- examples/
|   `-- train.py
`-- RL/
    |-- README.md
    |-- env.py
    |-- penn_models.py
    |-- thermalvehicle.py
    |-- inputs/
    |-- models/
    |-- examples/
    `-- train.py
```

## 模块说明

### 热管理（`Thermal management system/`）

面向整车制冷与制热场景的 MATLAB/Simulink 参考模型，验证环境为 MATLAB R2024b、
Simulink、Simscape 和 Simscape Fluids。模块包含 `cooling.slx`、`heating.slx`、
单次运行与批处理脚本、首次运行检查脚本、工况表模板，以及最终交付的
`COP_agent_cooling.xlsx` / `COP_agent_heating.xlsx` 接口工作簿。

`run_vehicle_table.m` 逐行读取工况 CSV，选择制冷或制热模型，并在末尾平均窗口内计算
`COP = |Q| / |Power_comp|`，可将计算结果导出为候选 COP 工作簿。此外，
`data/thermal_roadtest_1000.csv` 提供一段连续 1,000 秒（146 列）的 1 Hz 高温高速
实车路试数据，覆盖冷媒、冷却液、乘员舱空调与电池热管理信号。详见
[模块 README](Thermal%20management%20system/README_zh-CN.md) 与
[路试数据说明](Thermal%20management%20system/data/README.md)。

### 电池（`Battery/`）

以 1 Hz 预测电池包端电压、电池温度、冷却液出口温度和 SOC 的物理增强神经网络。
前向计算中包含一阶等效电路和集总热平衡，四个小型 MLP 头负责输出有界的电学与热学
参数。已发布权重位于 `Battery/models/battery_penn/model.keras`，样例数据包含 4 个
连续片段、共 5,000 条 1 秒记录。详见 [Battery/README.md](Battery/README.md)。

### 动力总成（`Powertrain/`）

以 1 Hz 预测前、后电机电功率和两路电机冷却液出口温度的双电机 PENN。物理层使用
台架标定的效率 Map 计算电功率，PENN 对其效率修正量进行有界补偿；每个电机还包含
两节点集总冷却液模型。仓库提供已发布权重、四张效率 Map，以及 22 个片段、共
5,000 条记录的样例数据。详见 [Powertrain/README.md](Powertrain/README.md)。

### 强化学习（`RL/`）

基于 Gymnasium 的 `ThermoDriveEnv` 环境以 1 Hz 耦合电池与动力总成 PENN、冷却液
回路、热泵/PTC 模块和整车纵向动力学，运行 3,600 s 的 CLTC + WLTC 工况。DDPG
智能体控制 PTC 功率、热泵热功率、冷却液回路模式和冷却液流量，并由确定性安全层
约束最小流量、压缩机启停锁、能力范围和温度限值。六个已发布 checkpoint 覆盖低温
（`-10 °C`）与高温（`45 °C`）场景的 40、41、42 三个随机种子。详见
[RL/README.md](RL/README.md)。

## 环境要求

### MATLAB

- MATLAB R2024b 或兼容版本
- Simulink、Simscape、Simscape Fluids

使用 Simulink 模型需要具备相应 MathWorks 产品的有效许可证。

### Python

建议使用 Python 3.10 或 3.11。在仓库根目录安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-python.txt
```

Windows PowerShell 激活命令：

```powershell
.venv\Scripts\Activate.ps1
```

`Battery/` 与 `Powertrain/` 的训练使用 TensorFlow 2.15（推理同时兼容 Keras 3
权重归档加载）；`RL/` 使用 PyTorch 与 Stable-Baselines3（`>=2.6`）并读取导出的
NumPy 权重，三个 Python 模块可在同一虚拟环境中直接运行。

## 快速开始

### 验证 MATLAB 模型

```matlab
cd 'Thermal management system/vehicle_thermal_management'
[projectDir, runtimeDir] = evtm_setup();
results = verify_models(1);
outCooling = run_cooling(10);
outHeating = run_heating(10);
```

### 运行已发布的 PENN 模型

```bash
python Battery/examples/predict.py --split test
python Powertrain/examples/predict.py --split test
python RL/examples/export_penn_weights.py --verify
```

在内置 1,000 行测试集上的预期输出基准：

- `Battery`：`pooled voltage RMSE: 2.17 V   pack-temperature RMSE: 0.17 degC`
- `Powertrain`：`pooled drive-power RMSE: 2.70 kW`
- `export_penn_weights.py --verify`：`battery_penn.npz` 与 `power_penn.npz` 均为
  `max abs diff = 0.00e+00`

### 评估 PENN-DDPG 控制器

```bash
python RL/examples/evaluate_ddpg.py --scenario low
python RL/examples/evaluate_ddpg.py --scenario high
```

`low` 对应低温场景（`-10 °C`），`high` 对应高温场景（`45 °C`）。每次运行会用
三个已发布随机种子，与专家控制器及“专家控制器 + 最优扭矩分配”进行对比（低温
`6.79 ± 0.10 kWh` vs. 专家 `8.26 kWh`；高温 `6.71 ± 0.02 kWh` vs. 专家
`7.64 kWh`）。

## 数据与产物

- `Thermal management system/data/`：1,000 条 1 秒高温实车路试记录（146 个热管理、
  冷媒、冷却液、空调 HVAC 与电池信号）。
- `Battery/data/`：4 个片段、共 5,000 条 1 秒电池记录。
- `Powertrain/data/`：22 个片段、共 5,000 条 1 秒动力总成记录。
- `Powertrain/assets/motor_maps/`：前/后电机驱动/制动效率 Map。
- `RL/inputs/`：CLTC/WLTC 工况、压缩机 Map 和电机 Map。
- `RL/models/`：六个 PENN-DDPG checkpoint、NumPy PENN 权重和
  `vecnormalize.pkl` 统计量。

随附的三套实车样例数据均已脱敏（车辆标识替换为化名、时间戳重新编号为 `1..N`、
日历日期按车辆平移）。完整车队数据集为专有数据，未在本仓库发布。

训练输出、run 目录、缓存和本地预测文件已通过 `.gitignore` 排除。

## 已知限制

- 公开样例数据用于复现和冒烟测试，不能支撑量产模型精度或泛化结论。
- `Powertrain/` 中独立的单步 LSTM 冷却液温度分支在验证集上的单步误差高于上一时刻
  持续性基线（见 `Powertrain/models/rearhist_A_hist_s40/model_card.json`）；
  `RL/` 环境使用的是独立的两节点物理冷却液模型。
- RL 中的降阶对象是实验控制环境，不是经过验证的数字孪生。
- MATLAB/Simulink 模型是研究参考资产，需要有效 MathWorks 产品许可证。
- MathWorks 来源或派生的 Simulink 资产保留其原始第三方许可约束，不由本仓库重新授权。

## 许可

- 代码和文档：MIT License，见 [LICENSE](LICENSE)。
- 数据文件、模型权重、效率 Map、COP 工作簿和基准产物：按 CC BY-NC 4.0 授权用于
  非商业研究，见 [DATA_LICENSE.md](DATA_LICENSE.md)。
- 第三方来源与说明见
  [Thermal management system/vehicle_thermal_management/docs/NOTICE.md](Thermal%20management%20system/vehicle_thermal_management/docs/NOTICE.md)
  以及各模块 README。

许可证文件和模块级 notice 优先于本页摘要。

## 引用

机器可读的引用元数据见 [CITATION.cff](CITATION.cff)。如果在学术或技术工作中使用本
仓库，请按如下形式引用：

```text
Xiaomi Corporation. Vehicle Power Control: Vehicle Thermal Management,
Battery and Powertrain PENN Models, and RL Energy Management. 2026.
```
