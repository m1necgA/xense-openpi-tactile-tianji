# 天机 Gento × 千觉 XTac-UMI | Retarget 与双臂 TCP Replay

2026-12-22 · 离线开发验证 · **真机 NO-GO，正式留出 CLOSED**

**当前能从真实示教生成可复查的双臂 TCP 计划。** 1617 EP0 在模拟初始位姿下生成 1,389 帧，逐帧通过已实现的几何检查。把同一轨迹交给 Pink 做逆运动学检查时，左右臂在第一帧都未求得解，连续 IK 尚未开始。这里的 Replay 指离线生成和复核计划，硬件命令数为零。

## 1. 从示教到 TCP 的调用链

```mermaid
flowchart TD
    A["LeRobot v3 · 30 Hz · observation.state"] --> B["检查帧序、时间戳、维度和坐标约定"]
    B --> C["识别 Pico 会话系或 Head-0"]
    H["Mock 初始 TCP 与模拟基座外参"] --> D
    C --> D["千觉 rebase_vectors · 各臂独立 World"]
    D --> E["双臂共同世界系 W"]
    E --> F["位置与夹爪插值、姿态 SLERP"]
    F --> G{"逐帧几何检查"}
    G -->|拒绝| N["报告首拒帧与原因"]
    G -->|通过| I["world_to_sdk 与坐标回转核验"]
    I --> J["导出世界系和 SDK 系 TCP 计划"]
    J -.-> K["独立 Pink IK 审计 · 当前样例首帧失败"]
```

| 步骤 | 代码及约定 |
|---|---|
| 读取 | [replay.py](../../examples/gento/replay.py) 校验 mirrored-v1、30 Hz、连续帧、时间戳、有限值与通道布局。每手为 XYZ、旋转矩阵前两列、夹爪，共 10 维。29D 增加头部位姿，41D 末尾 12 维不参与重基。 |
| 朝向 | [replay_agent.py](../../examples/gento/replay_agent.py) 中原有 `gento` 仍为默认。显式选择 `xense-session` 时，29/41D 默认消除首帧头部偏航，20D 默认取零。已消除偏航的输入用 `xense-head0`，拒绝再施加非零偏航。 |
| 重基 | 直接复用千觉 [rebase_umi_dataset.py](../../examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py) 和 [gripper_frame.py](../../examples/xtac_umi_bi_flexiv_rizon4_rt/gripper_frame.py)。每只手分别取本集首帧，将相对位移和旋转映射到对应的初始 TCP。 |
| 坐标 | [tianji_frames.py](../../examples/gento/tianji_frames.py) 负责各臂参考系与共同世界系的转换。当前官方兼容路径要求两臂坐标轴平行、Z 轴向上。SDK 反馈按 TCP 处理，工具变换只能应用一次。 |
| 检查 | [safety_gates.py](../../examples/gento/safety_gates.py) 在重采样后的轨迹上检查有限值、步长、工作空间、桌面余量、双臂 TCP 间距及相对 Home 位移。TCP 点检查未覆盖完整连杆碰撞。 |
| 输出 | 仅 Mock、dry-run、execute=false。可选导出左右手 TCP 矩阵和逐帧索引。关节角只用于独立审计，不下发。 |

## 2. 世界系与双臂基线

上游参考为 [XenseRobotics-AI/xense-openpi 的固定提交](https://github.com/XenseRobotics-AI/xense-openpi/tree/89d8298f403b7febb7bf606f32e040cf7a7a4192/examples/xtac_umi_bi_flexiv_rizon4_rt)。Pico 原点按 episode 重置。千觉分别在每只臂自己的 World 中计算目标。Gento 另将两臂目标变换到共同世界系 W，以便检查桌面和双臂距离。两臂轴平行不意味着原点重合。

令 Q 为绕 Z 轴旋转负初始偏航角的矩阵。对每只手，u 表示示教位置，R 表示示教姿态，h 和 H 表示该臂初始 TCP 的位置和姿态。长度单位为米。

```text
p_arm(t) = h + Q · [u(t) − u(0)]
R_arm(t) = Q · R(t) · R(0)ᵀ · Qᵀ · H
T_W_TCP  = T_W_base · T_base_TCP
T_base_TCP = inverse(T_W_base) · T_W_TCP
```

由此首帧目标恰好等于机器人 Home。更换 Home 会同时改变目标轨迹，不能把结果差异全部归因于 IK 初值。逐手重基保留相对各自首帧的运动，却会用两臂 Home 间距替换示教初始手距。例如 1617 EP0 的初始手距从 501.6 mm 变为 440.0 mm。共享物体搬运或插入还需要对象坐标系、抓取窗口和相对位姿验收。

## 3. 区分离线重基与官方 Flexiv Replay

| 项目 | 当前 Gento 离线样例 | 千觉 Flexiv Replay |
|---|---|---|
| 朝向 | 已对齐的 Head-0，yaw 为零 | 由 UMI +X 与 Flexiv +Z 指尖方向估计，向重基函数传入负的估计角 |
| 时间轴 | 读取状态序列，输出包含 Home | 首帧状态拼接动作序列，从下一采样开始输出 |
| 末段 | 止于最后一个已观察状态 | 还包含末动作所指的下一目标 |
| 初始位姿 | 模拟模板 | 复位后的实际 TCP 观测 |

[协议对照脚本](../../examples/gento/audit_replay_protocol.py) 直接对照[千觉 Replay 实现](../../examples/xtac_umi_bi_flexiv_rizon4_rt/replay_agent.py)。比较时先对齐采样时刻、偏航和插值方式。默认插值在小角度处与官方有微小差异，两集 0.25× 对照最大约 0.0000562°。

- 310 集共 86,966 个源帧。固定角度且使用相同官方插值时，公共区间原速 86,656/86,656 帧、0.25× 346,624/346,624 帧均在对照容差内。该统计只比较运动映射。
- 310/310 集的末动作均不同于末状态，位置差最大 22.9242 mm，角度差最大 5.95038°。末段没有对应观测，暂不加入可执行候选。
- 在当前模拟 Home 下，Flexiv +Z 竖直，水平朝向退化，自动指尖偏航估计拒绝 310/310 集。需要核实天机夹爪真实轴向。不能将固定偏航的结果外推到自动模式。

## 4. 分层验证结果

| 证据 | 结果 | 适用范围 |
|---|---|---|
| 单元与回归 | Gento 133/133，官方四组 60/60，含 Replay 19/19 | 两套测试分开统计，19 项不重复相加 |
| 离线真实示教 | 1617 EP0，348 → 1,389 帧，30 Hz，0.25×，计划跨度 46.27 s | 模板几何通过，零命令，未测控制器时序 |
| 负例 | 1722 EP0，输出帧 210，对应源帧 52.5，右 TCP 高度 29.448 mm 低于模板下界 30 mm | gate3 拒绝，没有导出失败轨迹 |
| 独立缓存 | 23 集，5,663 源帧，无 action。官方重基加联合门通过 16/23，3 集被 gate2 拒绝，4 集被 gate3 拒绝 | [对照脚本](../../examples/gento/audit_xense.py) 的 C 路径。与 310 集筛选子集分开统计 |
| C++ Pink IK | 1617 EP0，单位基座和模拟分基座两组均报 initial_ik_failed，左右臂均到 500 次迭代，连续阶段各 0/1,389 帧 | 缺失败残差和活跃限位，不能判定全局不可达 |
| 厂商 SDK、控制器、动力学、真机 | 当前候选未验证 | 其他轨迹的历史结果不适用于本样例 |

模板下两手 TCP 在共同 W 中为 (0.35, ±0.22, 0.25) m，姿态为单位阵。分基座对照将 ±0.22 m 放在基座上，局部 TCP 的 y 取零。两种配置没有改变共同 W 中的起点。坐标往返一致只能证明变换自洽。

## 5. 本地离线复现

在仓库根目录运行。Python 3.13 环境需要 NumPy、SciPy、PyYAML、pandas、PyArrow、tyro 和 pytest。真实示教和原始实验日志不随代码分发。使用自己的数据时应先确认坐标约定，不能期待复现相同的帧数或哈希。

```bash
export PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pytest -q -p no:cacheprovider examples/gento

# DATASET_DIR 指向已完成 Head-0 对齐的 LeRobot v3 数据集根目录
python -B examples/gento/replay.py --run examples/gento/runs/dry-run.yaml \
  --retarget xense-head0 --dataset-dir "${DATASET_DIR:?}" \
  --episode-index 0 --trace-dir trace1617
```

输出目录必须是新目录。`world.f64` 与 `sdk.f64` 为小端 float64，形状为帧数 × 2 × 4 × 4，左臂在前。先核对 `frames.csv` 中的源帧、计划时刻、夹爪及回转误差，再对比世界轨迹。1617 EP0 的 `world.f64` SHA-256 为 `ae49fbd3358ee141f296813bbcb2beba02d2c922e06ec4fae60a78b0765617fd`。数据分片校验值、负例命令及官方对照额外依赖见[离线复现说明](../../examples/gento/README.md)。

## 6. 下一步验收

1. 核对天机实际基座外参、关节零点、法兰到 TCP 的变换与指尖方向。模拟阶段可以从合法关节构型用 FK 构造已知有解的 Home，单列新轨迹及其哈希，保留原失败样例。
2. 对固定世界目标只改变求解种子，记录首败帧、位置与旋转残差、限位裕度和分支。连续求解后再检查步长、速度、加速度、起停与腕部耦合限位。
3. 用相同标定、时钟和世界目标分别核验厂商离线逆解与控制器反馈。完成全臂碰撞和故障验证前保持硬件禁用。
