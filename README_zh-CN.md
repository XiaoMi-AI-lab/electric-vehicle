# Vehicle Power Control

[English](README.md)

Vehicle Power Control 是一个面向电动汽车热管理、动力总成与电池物理增强神经网络
（PENN）、热泵性能 Map 查询，以及基于强化学习的热管理和能量控制研究仓库。

本仓库包含两个发布部分：

- `Thermal management system/vehicle_thermal_management/`：整车制冷、制热场景的 MATLAB/Simulink
  热管理参考模型。
- `battery/`、`power/`、`rl/`：Python 研究代码，分别包含电池 PENN、动力总成 PENN，
  以及耦合的 PENN-DDPG 能量管理环境。

本项目仅用于研究，不是量产车辆控制软件，不得用于车辆实装或安全关键决策。

## 目录结构

```text
.
|-- README.md
|-- README_zh-CN.md
|-- LICENSE
|-- DATA_LICENSE.md
|-- requirements-python.txt
|-- Thermal management system/
|   `-- vehicle_thermal_management/
|       |-- README.md
|       |-- *.slx
|       |-- *.m
|       `-- results/
|-- battery/
|   |-- README.md
|   |-- data/
|   |-- examples/
|   |-- models/
|   |-- src/
|   `-- train.py
|-- power/
|   |-- README.md
|   |-- assets/
|   |-- data/
|   |-- examples/
|   |-- models/
|   |-- src/
|   `-- train.py
`-- rl/
    |-- README.md
    |-- examples/
    |-- inputs/
    |-- models/
    `-- train.py
```

模块文档：

- [MATLAB 整车热管理模型](Thermal%20management%20system/README.md)
- [电池 PENN](battery/README.md)
- [动力总成 PENN](power/README.md)
- [强化学习控制器](rl/README.md)

## 环境要求

### MATLAB

- MATLAB R2024b Update 6 或兼容版本
- Simulink
- Simscape
- Simscape Fluids

使用 Simulink 模型需要具备相应 MathWorks 产品的有效许可证。

### Python

Python 依赖统一由 `requirements-python.txt` 定义。`battery/` 与 `power/` 中的
`.keras` checkpoint 使用 TensorFlow 2.15，RL 环境使用 PyTorch 与
Stable-Baselines3。

在仓库根目录安装 Python 依赖：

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

`requirements-python.txt` 列出了三个模块的全部 Python 依赖。

## 快速开始

### 验证 MATLAB 模型

打开 MATLAB，切换到模块目录并运行：

```matlab
cd 'Thermal management system/vehicle_thermal_management'
evtm_setup
verify_models(1)
```

短时仿真：

```matlab
outCooling = run_cooling(10);
outHeating = run_heating(10);
```

### 运行已发布的 PENN 模型

```bash
python power/examples/predict.py --split test
python battery/examples/predict.py --split test
```

### 评估 PENN-DDPG 控制器

```bash
python rl/examples/evaluate_ddpg.py --scenario low
python rl/examples/evaluate_ddpg.py --scenario high
```

`low` 与 `high` 分别对应低温与高温环境场景。

## 数据与产物

Python 部分在 `battery/data/` 和 `power/data/` 中包含少量脱敏公开数据，在
`power/assets/` 中包含电机效率图，在 `rl/inputs/` 中包含热泵和 CLTC/WLTC 工况输入。

MATLAB 部分包含 Simulink 模型、MATLAB 设置与仿真脚本、车速场景数据，以及轻量验证
工作簿。

训练输出、checkpoint、日志、TensorBoard 文件、MATLAB 缓存和本地仿真导出文件已通过
`.gitignore` 排除。

## 已知限制

- Python 公开数据量较小，适合复现和冒烟测试，不能支撑量产模型精度或泛化结论。
- RL 中的降阶对象是实验控制环境，不是经过验证的数字孪生。
- MATLAB/Simulink 模型是研究参考资产，需要有效 MathWorks 产品许可证。
- MathWorks 来源或派生的 Simulink 资产保留其原始第三方许可约束，不由本仓库重新授权。

## 许可

- 代码和文档：MIT License，见 [LICENSE](LICENSE)。
- 数据文件、模型产物、Map、报告和验证工作簿：按 CC BY-NC 4.0 授权用于非商业研究，
  见 [DATA_LICENSE.md](DATA_LICENSE.md)。
- 第三方来源与说明见
  [Thermal management system/vehicle_thermal_management/NOTICE.md](Thermal%20management%20system/vehicle_thermal_management/NOTICE.md)
  以及 `battery/README.md`、`power/README.md`、`rl/README.md`。

许可证文件和模块级 notice 优先于本页摘要。

## 引用

如果在学术或技术工作中使用本仓库，请按如下形式引用：

```text
Xiaomi Corporation. Vehicle Power Control: Vehicle Thermal Management,
Powertrain/Battery PENN Models, Heat-Pump Maps, and RL Thermal Control. 2026.
```
