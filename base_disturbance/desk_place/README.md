# SO101 抓取与放置：黑垫任务

任务：机械臂从桌面上拾取红色方块，并放到黑色垫子上。场景包含木头桌面、200×160 mm 黑垫、红方块、键盘、显示器和线缆。环境使用已标定的 SO101 模型，控制频率 20 Hz，物理步长 2 ms。

![抓放演示](out/desk_place.gif)

## 输入与输出

### 环境接口

| 项目 | 格式 | 说明 |
|---|---|---|
| `action` | `float32[6]` | 关节位置目标，顺序 `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`，限幅后写入 `data.ctrl` |
| `observation.state` | `float32[6]` | 当前关节位置（`qpos`） |
| `observation.image` | `uint8[480,640,3]` | 场景相机 RGB |
| `observation.wrist_image` | `uint8[480,640,3]` | 腕部相机 RGB |
| `info` | `dict` | `simulation_time_s`、`target_position`、`tcp_position`、`grasped`、`lift_height`、`success` 等 |
| 控制周期 | 20 Hz | 每步 `frame_skip=25`，对应 50 ms |

### Demo 输入与输出

| 项目 | 内容 |
|---|---|
| 输入 | `seed=0`、`target="cube_red"`、扰动模式与参数 |
| 专家输入 | 当前关节状态、目标物体位姿、当前基座位姿（来自仿真真值） |
| 专家输出 | 每个控制步 6 维关节位置指令；结束后返回 `outcome`、`success`、`grasped`、`cube_position` |
| Demo 输出 | 3×2 网格 GIF；每格显示场景、扰动标签、基座偏移与倾角、任务结果 |

专家为脚本控制器，不包含训练后的策略网络。基座位姿只用于把世界系目标转换到基座系求 IK，不进入观测向量。

## 任务与成功判据

- 方块起点为 `(0.25, 0.08, 0.015)`，允许 ±8 mm 起始抖动。
- 黑垫中心为 `(0.25, -0.12)`，尺寸 200×160 mm。
- 成功条件：抓取阶段 `grasped=True`；方块中心位于黑垫矩形内（5 mm 边距）；方块高度小于 50 mm。
- episode 共 220 个控制步（11 s）。

## 专家轨迹

| 阶段 | 步数 | 目标 |
|---|---|---|
| `hover` | 30 | 方块上方 0.20 m，关节空间滑行 |
| `reach` | 20 | 方块上方 0.10 m |
| `descend` | 25 | 抓取高度 |
| `close` | 20 | 夹爪闭合 |
| `lift` | 25 | 抬起 0.14 m |
| `carry` | 30 | 黑垫上方 0.14 m |
| `lower` | 25 | 黑垫上方 0.045 m |
| `open` | 15 | 松开 |
| `retreat` | 20 | 回到黑垫上方 |
| `hold` | 10 | 保持 |

除 `hover` 外，每个阶段按控制步重新求解基座系 IK；`hover` 从当前控制指令在关节空间滑到预解 hover 姿态，避免初始下探。

## 扰动原理

机械臂底座增加 `freejoint`，世界系中增加一个 mocap 刚体。mocap 刚体与底座上的 site 用 weld equality 连接：

- `solref = [0.004, 1.0]`
- `solimp = [0.95, 0.99, 0.001, 0.5, 2.0]`

每个控制步把 mocap 的位置和四元数设置为当前模式的输出。基座位姿由该运动学轨迹决定，不受机械臂反作用力影响。姿态扰动通过四元数直接施加到基座。

专家在每个控制步读取当前基座位姿：

```text
pose_base = T_base_world^{-1} · pose_world
```

再调用 IK 求关节角。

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

六格使用同一 seed、同一任务，仅改变基座运动模式。设置与 `shaky-grasp` 的抓取演示基本一致，唯一区别是 `push` 周期为 3.5 s，用于避开夹爪闭合阶段：

| 面板 | 设置 | 结果 |
|---|---|---|
| `none` | 无扰动 | success |
| `still` | 20 mm / 4° / 6° 偏航 | success |
| `sway` | 12 mm、0.5 Hz、2° 倾角 | success |
| `push` | 20 mm、2.5°、周期 3.5 s、持续 0.25 s | success |
| `circle` | 半径 20 mm、周期 4 s | success |
| `heave` | 15 mm、0.5 Hz | success |

每条 episode 220 个控制步（11 s）。GIF 为 220 帧、20 fps、1080×690，按控制步对齐。

## 运行

```powershell
cd base_disturbance\desk_place
$env:PYTHONPATH = "$PWD;..\..\simulation"

..\..\simulation\.venv\Scripts\python.exe -m desk_place.demo
..\..\simulation\.venv\Scripts\python.exe -m desk_place.modes_demo
..\..\simulation\.venv\Scripts\python.exe -m desk_place.collect --episodes 4 --root .tmp/staging_place
```

`collect` 产出的 staging 数据字段为 `state`、`actions`、`image`、`wrist_image`、`timestamp`、`task`；图像尺寸 480×640，帧数 220，任务字符串为 `pick up the red cube and place it on the black mat`。

当前 `collect.py` 调用固定基座专家 `run_episode`，不包含基座扰动；扰动模式的调用路径为 `make_env(motion=...)` 加 `run_episode_dynamic`。

## 目录

```text
desk_place/
├── README.md
├── desk_place/
│   ├── scene.xml       桌面、黑垫、红方块与杂物
│   ├── scene.py        mocap + weld 基座
│   ├── env.py          环境与 place 判据
│   ├── expert.py       固定基座专家、基座系重解专家
│   ├── base_aware.py   基座系 IK
│   ├── motion.py       六种扰动模式
│   ├── demo.py         单次抓放 GIF
│   ├── modes_demo.py   六模式对比
│   └── collect.py      数据采集
└── out/
    ├── desk_place.gif
    └── desk_modes_demo.gif
```
