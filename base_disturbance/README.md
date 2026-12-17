# base_disturbance

SO101 基座扰动仿真项目，包含两个独立任务目录：

| 目录 | 任务 | 主要输出 |
|---|---|---|
| `shaky-grasp/` | 桌面抓取 | `out/modes_demo.gif` |
| `desk_place/` | 抓取红方块并放到黑垫上 | `out/desk_modes_demo.gif` |

两个目录都包含各自的场景、环境、专家、扰动模式和采集脚本，运行时只需要对应目录加上仓库根目录的 `simulation` 到 `PYTHONPATH`。

`shaky-grasp` 的抓取演示使用 20 Hz 控制与六种基座扰动；`desk_place` 增加搬运、下放和松开阶段，使用相同的扰动模式，其中 `push` 周期为 3.5 s。

运行（从仓库根目录开始）：

```powershell
cd base_disturbance\shaky-grasp
$env:PYTHONPATH = "$PWD;..\..\simulation"
..\..\simulation\.venv\Scripts\python.exe -m shaky.modes_demo

cd ..\desk_place
$env:PYTHONPATH = "$PWD;..\..\simulation"
..\..\simulation\.venv\Scripts\python.exe -m desk_place.modes_demo
```

目录说明见各子目录的 `README.md`。
