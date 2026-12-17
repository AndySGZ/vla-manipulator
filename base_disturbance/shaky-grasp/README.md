# SO101 桌面抓取：基座扰动

桌面抓取任务：机械臂拾取桌面上的目标物体（演示使用 `cube_red`）。环境基于 vla-manipulator 中已标定的 SO101 模型，通过 mocap 刚体驱动基座施加运动学扰动。控制频率 20 Hz，物理步长 2 ms。

![六种扰动模式](out/modes_demo.gif)

## 输入与输出

### 环境接口

| 项目 | 格式 | 说明 |
|---|---|---|
| `action` | `float32[6]` | 关节位置目标，顺序 `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`，限幅后写入 `data.ctrl` |
| `observation.state` | `float32[6]` | 当前关节位置（`qpos`） |
| `observation.image` | `uint8[224,224,3]` | 场景相机 RGB |
| `observation.wrist_image` | `uint8[224,224,3]` | 腕部相机 RGB |
| `info` | `dict` | `simulation_time_s`、`target_position`、`tcp_position`、`grasped`、`lift_height`、`success` 等 |
| 控制周期 | 20 Hz | 每步 `frame_skip=25`，对应 50 ms |

### Demo 输入与输出

| 项目 | 内容 |
|---|---|
| 输入 | `seed=0`、`target="cube_red"`、扰动模式与参数 |
| 专家输入 | 当前关节状态、目标物体位姿、当前基座位姿（来自仿真真值） |
| 专家输出 | 每个控制步 6 维关节位置指令；episode 结束后返回 `outcome`、`success`、`grasped`、`lift_height` |
| Demo 输出 | 3×2 网格 GIF；每格显示同一时段的场景、扰动标签、基座偏移与倾角、任务结果 |

专家为脚本控制器，不包含训练后的策略网络。基座位姿只用于把世界系目标转换到基座系求 IK，不进入观测向量。

## 扰动原理

机械臂底座增加 `freejoint`，世界系中增加一个 mocap 刚体。mocap 刚体与底座上的 site 用 weld equality 连接：

- `solref = [0.004, 1.0]`
- `solimp = [0.95, 0.99, 0.001, 0.5, 2.0]`

每个控制步把 mocap 的位置和四元数设置为当前模式的输出。基座位姿由该运动学轨迹决定，不受机械臂反作用力影响。姿态扰动通过四元数直接施加到基座。

专家在每个控制步读取当前基座位姿：

```text
pose_base = T_base_world^{-1} · pose_world
```

再调用 IK 求关节角。除 hover 阶段外，所有阶段均按控制步重新求解；hover 阶段从当前控制指令在关节空间平滑移动到预解的 hover 姿态，避免初始下探。

### 模式定义

| 模式 | 基座位姿 | 参数 |
|---|---|---|
| `none` | 无偏移 | — |
| `still` | 每个 episode 采样一次固定偏移 | `xy`（m）、`tilt_deg`、`yaw_deg` |
| `sway` | x 向正弦位移，y 向二倍频位移，z 不变；叠加绕 x 轴倾角 | `amplitude_mm`、`hz`、`tilt_deg` |
| `heave` | 仅 z 向正弦位移 | `amplitude_mm`、`hz` |
| `push` | 周期性短脉冲：位移方向每 episode 随机，`A·sin(πτ/D)`；附带垂直方向倾角 | `mm`、`tilt_deg`、`period_s`、`duration_s` |
| `circle` | 半径 `R` 的匀速圆周运动；相位和旋向每 episode 随机 | `radius_mm`、`period_s`、`tilt_deg`、`yaw_follow` |

`push` 的位移在 `[0, duration_s]` 内按半正弦变化，其余时间回到零位。`circle` 的线速度为 `2πR/period_s`。

## Demo 设置与结果

六格使用同一 seed、同一任务，仅改变基座运动模式：

| 面板 | 设置 | 结果 |
|---|---|---|
| `none` | 无扰动 | success |
| `still` | 20 mm / 4° / 6° 偏航 | success |
| `sway` | 12 mm、0.5 Hz、2° 倾角 | success |
| `push` | 20 mm、2.5°、周期 2.5 s、持续 0.25 s | success |
| `circle` | 半径 20 mm、周期 4 s | success |
| `heave` | 15 mm、0.5 Hz | success |

每条 episode 130 个控制步（6.5 s）。GIF 为 130 帧、20 fps、1080×690，按控制步对齐。

## 运行

```powershell
cd base_disturbance\shaky-grasp
$env:PYTHONPATH = "$PWD;..\..\simulation"

..\..\simulation\.venv\Scripts\python.exe -m shaky.modes_demo
..\..\simulation\.venv\Scripts\python.exe -m shaky.motion_demo --motion push --push-mm 20
..\..\simulation\.venv\Scripts\python.exe -m shaky.collect --object cube_red --episodes 4 --seed 0 `
    --motion push --push-mm 20 --root .tmp/staging_shaky
```

`collect` 产出的 staging 数据字段为 `state`、`actions`、`image`、`wrist_image`、`timestamp`、`task`。`state` 和 `actions` 均为 6 维；扰动参数写入 `manifest.jsonl`，不进入观测或动作。

## 目录

```text
shaky-grasp/
├── README.md
├── shaky/
│   ├── scene.py        mocap + weld 基座
│   ├── env.py          环境与 mocap 驱动
│   ├── expert.py       基座系 IK、逐控制步重解
│   ├── motion.py       六种扰动模式
│   ├── motion_demo.py  单模式录制
│   ├── push_demo.py    push 录制
│   ├── demo.py         sway 录制
│   ├── modes_demo.py   六模式对比
│   ├── study.py        扰动幅度扫描
│   └── collect.py      数据采集
└── out/
    ├── modes_demo.gif
    ├── shaky_demo.gif
    ├── push_demo.gif
    ├── circle_demo.gif
    └── heave_demo.gif
```
