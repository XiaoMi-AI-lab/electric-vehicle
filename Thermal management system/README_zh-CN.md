# 热管理

[<kbd>English</kbd>](./README.md)

本 README 只说明 MATLAB/Simulink 热管理交付内容：制冷、制热模型，运行脚本，验证记录，以及最终 COP 接口表。热管理交付包不包含也不运行电池或电驱模型。

已验证环境：MATLAB R2024b、Simulink、Simscape 和 Simscape Fluids。下文路径均相对于分支根目录，所有 MATLAB 操作都从 `Thermal management system/vehicle_thermal_management/` 开始。

## 1. 模型和文件

| 文件 | 何时使用 | 用途 |
| --- | --- | --- |
| `Thermal management system/vehicle_thermal_management/evtm_setup.m` | 第一步运行 | 检查必要软件和文件，将 `models/`、`scripts/` 加入 MATLAB 路径，并把 Simulink 生成文件放到只含 ASCII 字符的临时路径 |
| `Thermal management system/vehicle_thermal_management/models/cooling.slx` | 制冷仿真 | 制冷 Simulink/Simscape 模型 |
| `Thermal management system/vehicle_thermal_management/scripts/run_cooling.m` | 单次制冷运行 | 初始化运行环境并执行 `cooling.slx`，不需要手动打开模型 |
| `Thermal management system/vehicle_thermal_management/models/heating.slx` | 制热仿真 | 制热 Simulink/Simscape 模型 |
| `Thermal management system/vehicle_thermal_management/scripts/run_heating.m` | 单次制热运行 | 初始化运行环境并执行 `heating.slx`，不需要手动打开模型 |
| `Thermal management system/vehicle_thermal_management/models/thermal_params.m` | 两个模型工作区自动加载 | 模型参数文件；不要单独运行 |
| `Thermal management system/vehicle_thermal_management/models/vehicle_speed.mat` | 两个 Signal Editor 模块读取 | 内置 `ZeroSpeed` 和 `DriveCycle` 车速数据 |
| `Thermal management system/vehicle_thermal_management/models/thermal_scenario.m` | 从已打开的模型中调用 | 应用 `drive cycle`、`cool down` 或 `cold weather` 预设；批处理脚本不会自动调用 |
| `Thermal management system/vehicle_thermal_management/scripts/verify_models.m` | 首次运行检查 | 短时仿真两个模型，确认它们能否成功启动 |
| `Thermal management system/vehicle_thermal_management/inputs/vehicle_conditions_template.csv` | 多工况运行前 | 工况输入模板，每行填写一个制冷或制热工况 |
| `Thermal management system/vehicle_thermal_management/scripts/run_vehicle_table.m` | 多工况计算 | 读取工况 CSV，选择制冷或制热模型，逐行运行并计算 COP |
| `Thermal management system/vehicle_thermal_management/scripts/export_cop_maps.m` | 由 `run_vehicle_table.m` 调用 | 将计算点转换为候选制冷、制热 COP 表；通常不要单独调用 |
| `Thermal management system/vehicle_thermal_management/COP_agent_cooling.xlsx` | 最终制冷交付 | 已验证的制冷 COP 接口表；它不是 SLX 输入 |
| `Thermal management system/vehicle_thermal_management/COP_agent_heating.xlsx` | 最终制热交付 | 已验证的制热 COP 接口表；它不是 SLX 输入 |
| `Thermal management system/vehicle_thermal_management/docs/TEST_REPORT.md` | 验证完成后 | 模型启动、批处理和最终 COP 表验证记录 |
| `Thermal management system/vehicle_thermal_management/docs/NOTICE.md` | 使用或分发时 | MathWorks 衍生模型的来源和许可说明 |

`Thermal management system/vehicle_thermal_management/.gitattributes` 用于保护二进制模型和数据文件，`Thermal management system/vehicle_thermal_management/.gitignore` 用于排除生成的缓存、用户复制的输入 CSV 和计算结果。二者都不需要在 MATLAB 中运行。

## 2. 第一次运行和模型验证

1. 在 MATLAB 中从仓库根目录运行以下命令。命令会复制初始化检查需要的两份已发布 COP 接口表，并切换到模型目录。

   ```matlab
   modelDir = fullfile(pwd, 'Thermal management system', 'vehicle_thermal_management');
   copDir = fullfile(pwd, 'python', 'data', 'public_dataset_10k');
   copFiles = {'COP_agent_cooling.xlsx', 'COP_agent_heating.xlsx'};

   for k = 1:numel(copFiles)
       destination = fullfile(modelDir, copFiles{k});
       if ~isfile(destination)
           copyfile(fullfile(copDir, copFiles{k}), destination);
       end
   end

   cd(modelDir)
   ```

2. 初始化运行环境：

   ```matlab
   [projectDir, runtimeDir] = evtm_setup();
   ```

   该命令会检查 `models/` 下的 5 个必要文件、`scripts/` 下的 5 个脚本、输入模板和两张最终 `COP_agent_*.xlsx`。它只创建临时 Simulink 缓存及代码生成目录，不会生成 COP 结果。

3. 检查两个模型能否启动：

   ```matlab
   results = verify_models(1);
   ```

   `cooling` 和 `heating` 都显示 `passed` 即为通过。1 s 仿真只检查模型能否启动，不代表已经完成稳态 COP 验证。模型编译时可能出现已有的 Goto/From 未匹配警告；这些警告在已验证运行中不会阻止计算。只有 MATLAB 抛出错误或预期结果缺失时，才判定为失败。

4. 对两个模型分别做一次短时通路检查：

   ```matlab
   outCooling = run_cooling(10);
   outHeating = run_heating(10);
   ```

   参数为仿真秒数。10 s 只用于检查运行通路；省略参数时，使用 SLX 文件中保存的停止时间。

5. 如需查看模型，先完成初始化，再打开模型：

   ```matlab
   open_system('cooling')
   open_system('heating')
   ```

   两个模型都会加载 `models/thermal_params.m`；Signal Editor 模块读取 `models/vehicle_speed.mat`；模型中的工况链接调用 `models/thermal_scenario.m`。

已完成的验证证据见 [`Thermal management system/vehicle_thermal_management/docs/TEST_REPORT.md`](./vehicle_thermal_management/docs/TEST_REPORT.md)。

## 3. 制冷、制热多工况计算

1. 将 `Thermal management system/vehicle_thermal_management/inputs/vehicle_conditions_template.csv` 复制为 `Thermal management system/vehicle_thermal_management/inputs/vehicle_conditions.csv`。
2. 打开复制后的 CSV，不要修改列名。

   - 必填列：`mode`、`ambient_temp_degC`。
   - `mode` 只能填写 `cooling` 或 `heating`。
   - 可选列：`case_id`、`setpoint_degC`、`ac_on`、`recirculation_on`、`occupants`、`stop_time_s`、`settle_window_s`、`useful_heat_signal`。
   - 默认制冷有效换热量为 `Q_Evap`，默认制热有效换热量为 `Q_Chiller`，压缩机功率为 `Power_comp`。
   - 温度单位为 °C，换热量和功率单位为 W，时间单位为 s。

3. 如果只做运行通路检查，可设置 `stop_time_s = 10`、`settle_window_s = 5`。生成交付候选数据时，必须使用经过验证的仿真时间和平均窗口。
4. 在 Excel 中关闭 CSV，然后从 `Thermal management system/vehicle_thermal_management/` 在 MATLAB 中运行：

   ```matlab
   [projectDir, runtimeDir] = evtm_setup();
   inputFile = fullfile(projectDir, 'inputs', 'vehicle_conditions.csv');
   outputDir = fullfile(projectDir, 'results', 'generated');
   [points, outputs] = run_vehicle_table(inputFile, outputDir);
   ```

`run_vehicle_table.m` 逐行读取工况，选择 `cooling.slx` 或 `heating.slx`，并在末段平均窗口内计算 `COP = abs(Q) / abs(Power_comp)`。随后写出点表，并调用 `export_cop_maps.m` 生成候选 COP 表。

当 `points` 行数与输入 CSV 行数一致，并且存在 `results/generated/thermal_cop_points.csv` 时，说明运行成功。输入中有制冷行时才会生成候选制冷表；候选制热表同理。

工况 CSV 不是车速时间序列表。批处理使用各 SLX 中保存的车速工况和 `models/vehicle_speed.mat`（当前默认是 `ZeroSpeed`）。两行模板只用于证明流程能够运行。要形成完整的“温度 × 换热量 × COP”查表，需要增加足够多经过验证的工况行；换热量是模型输出，因此必须检查候选表的覆盖范围和空白单元格。

## 4. 输出和最终 COP 交付

| 生成文件 | 内容 |
| --- | --- |
| `Thermal management system/vehicle_thermal_management/results/generated/thermal_cop_points.csv` | 每个输入工况一行：模式、温度、有效换热量、压缩机功率、COP 和平均窗口信息 |
| `Thermal management system/vehicle_thermal_management/results/generated/COP_candidate_cooling.xlsx` | 输入包含制冷行时生成的候选制冷表 |
| `Thermal management system/vehicle_thermal_management/results/generated/COP_candidate_heating.xlsx` | 输入包含制热行时生成的候选制热表 |

候选表结构：A1 为空，第一行为带符号换热量（制冷为负、制热为正），第一列为环境温度，表格主体为 COP。

已发布的 COP 接口表位于仓库的 [COP_agent_cooling.xlsx](../python/data/public_dataset_10k/COP_agent_cooling.xlsx) 和 [COP_agent_heating.xlsx](../python/data/public_dataset_10k/COP_agent_heating.xlsx)。首次运行步骤将两份表复制到模型目录，供初始化检查使用。候选表另存到结果目录。

替换最终表前，需检查工况数量、COP 有限性、温度和换热量覆盖范围，以及模型验证结果。参见[验证记录](./vehicle_thermal_management/docs/TEST_REPORT.md)和[许可说明](./vehicle_thermal_management/docs/NOTICE.md)。
