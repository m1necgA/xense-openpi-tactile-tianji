# Gento × Xense XTac-UMI Offline Replay, Retargeting & Safety Framework

> **STATUS: SIMULATION / OFFLINE ONLY — REAL HARDWARE NO-GO**
> 统一工程文档与实测进展已迁至 **[`docs/gento/00_PROJECT_STATUS.md`](../../docs/gento/00_PROJECT_STATUS.md)**；主执行路线严格锁定为 **`XTac-UMI TCP → Gento World TCP → world_to_sdk → submit_cartesian`**（IK 仅用于离线可达性与连续性审计）。

[天机 × 千觉 Retarget 与 Replay 验证报告](../../docs/gento/12_XENSE_RETARGET_REPLAY.md)

## Quick Start (Offline Only)

```bash
# 1. Run full unit & adversarial contract suite
pytest -q examples/gento/tests examples/gento/n0_toolkit

# 2. Offline dry-run (always submitted=0, execute=false)
python3 examples/gento/replay.py --run examples/gento/runs/dry-run.yaml

# 3. Audit exported long-form joints.csv
PYTHONPATH=examples/gento python3 examples/gento/audit_joints.py <joints.csv>
```

## Module Layout

| Path | Role | Evidence Tier |
|---|---|---|
| [`tianji_frames.py`](tianji_frames.py) | Official `rot6d`, `mirrored-v1`, pure-yaw rebase, `PinkPose`/`PinkToolKine`, strict `transform()` | `unit_test` |
| [`safety_gates.py`](safety_gates.py) | World-frame AABB, table, inter-arm, joint step/vel, watchdog, strict bool gates | `unit_test` |
| [`replay_agent.py`](replay_agent.py) & [`replay.py`](replay.py) | 1:1 pure-yaw replay planner, SLERP resampling, LeRobot v3 loader, `MockTianjiBackend` | `unit_test` + `offline_real_data` |
| [`body_lock.py`](body_lock.py) | Name-based slow body lock & dual-master ROS publisher blocker | `unit_test` |
| [`task_geometry.py`](task_geometry.py) | `shared_rigid`, `object_frame`, `contact_constraint` checks | `unit_test` |
| [`audit_retarget.py`](audit_retarget.py) & [`audit_joints.py`](audit_joints.py) | Standalone 29D retarget gate scanner & non-cross-failure joint anomaly auditor | `offline_real_data` + `sim_cpp` |
| [`n0_toolkit/`](n0_toolkit/README.md) | N0-VTLA 29D adapter, `qa_tactile_gate.py` (`ALL_NEG1`), fail-closed `GentoN0Client` (no RTC) | `unit_test` + `offline_real_data` |
| [`experimental/`](experimental/README.md) | Offline Pink C++ / tolerance / crossed-seed diagnostic harnesses (optional Pinocchio binding) | `sim_cpp` |

## Documentation Portal

- [00 · Project Status & Readiness Matrix](../../docs/gento/00_PROJECT_STATUS.md)
- [04 · TCP Cartesian Retargeting Math & Worked Example](../../docs/gento/04_RETARGET.md)
- [05 · Continuous IK & Reachability Analysis](../../docs/gento/05_IK_AND_REACHABILITY.md)
- [08 · Sanitized Experiment Results (Mac / 4090A / 4090B)](../../docs/gento/08_EXPERIMENT_RESULTS.md)
- [11 · V2 Roadmap (Calibration, `BD67`, TOPP-RA)](../../docs/gento/11_ROADMAP.md)

## 千觉官方离线 Retarget（显式选择，模拟专用）

在仓库根执行。保留默认 `gento`。官方路径使用仓内 Apache-2.0 源码，需 pandas、tyro，读 LeRobot 另需 pyarrow。缺依赖直接失败。禁止传入已映射轨迹、策略增量或设备动作。

```bash
export PYTHONPATH=.
D="${DATASET_DIR:?Set DATASET_DIR to one Head-0 LeRobot root}"
.venv/bin/python -B examples/gento/replay.py --retarget xense-head0 --dataset-dir "$D" --episode-index 0
.venv/bin/python -B examples/gento/audit_xense.py "$D" --episode 0
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
.venv/bin/python -B -m pytest -q -p no:cacheprovider examples/gento
.venv/bin/python -B -m pytest -q -p no:cacheprovider examples/xtac_umi_bi_flexiv_rizon4_rt/{gripper_frame_test,rebase_umi_dataset_test}.py
```

### 输入与调用链

- 上游 main `89d8298f403b7febb7bf606f32e040cf7a7a4192`，目录 `examples/xtac_umi_bi_flexiv_rizon4_rt`。原文件不改。LeRobot 入口按 `merge_robot_dataset.UMI_NAMES` 校验左右两组 [xyz、旋转前两列、夹爪]，29/41D 加头部 9D，41D 的尾部 12D 不参与。仅接受 mirrored-v1、30 Hz、从帧 0 连续且时间戳匹配的记录。两手直接使用记录轴，不再镜像。拒绝带 meta/rebase.json 或 meta/merge.json 的数据。裸数组没有来源标志，调用方必须核实来源，维度无法区分已重定向 20D。
- `xense-session` 输入原会话系。29/41D 按首帧头部 +X 水平航向取 yaw，沿用 Gento 仰角门。20D 无头部时官方离线约定取 0。可用 `--yaw-rad` 固定对照。传给 rebase 的 yaw 对应 Rz(−yaw)。`xense-head0` 输入已消偏航的手部轨迹，固定 0，拒绝非零覆盖及非零初始头部偏航。均不求完整头姿逆变换。
- `replay.py` 从 observation.state 读取。Mock 的 SDK Home 经 sdk_to_world 统一到 W，`replay_agent.py` 取每手首帧 anchor，直接调用 `rebase_umi_dataset.rebase_vectors`，由 `gripper_frame.py` 处理 6D 旋转。先将 W Home 回转至各臂 World，逐臂重基，再经外参转入共同 W。Xense 路径拒绝不平行或不对重力的基座。随后按原速度插值、检查步长、工作空间、双臂间距和离 Home 位移。只允许独立臂、Mock、dry_run=true、execute=false。物体约束继续走原路径。世界 TCP → world_to_sdk → submit_cartesian 契约保留，本路径止于计划。无 IK 下发。
- 上游 Flexiv `replay_agent.estimate_yaw` 使用 UMI +X 与 Flexiv +Z 指尖的目标减来源航向，向 rebase 传负值。本适配不导入该设备回放模块。Gento 原 20D 自动模式用模拟 +X 对 +X 和双手 spread 门。实际工具轴、安装外参未核。X10 `62f2542` 的 FrameAbsolutePoses 和 X01 `a38273c` 的 AbsoluteActions 处理模型动作解码，本链不调用。官方转换同时变换 state 和 action，末帧动作不可推定等于末帧状态。

### 如何读对照

A 仅用官方独立臂和源跳变门，从平行局部系转 W。B 为原 Gento，C 为官方 W 输出经 Gento 联合门，额外在 dry-run 执行 check_step。模拟基座 y=±0.22 m，工具偏移为零。Mac 取模板 Home，缓存取原 J4=−1.7 FK Home。报告固定 0 和自动 yaw。speed=1 为原帧，Mac 仅 B 或 C 通过者另测 0.25，缓存全测 0.20。两路均有计划才计算逐帧最大欧氏距离 mm、旋转测地角 °、夹爪绝对差及首个差异帧（零起，数值比较容差 1e−9 mm、1e−9°，夹爪精确比较）。拒绝不记作零误差。

**保留默认。** 固定 yaw 数值吻合仍有安全判定差异。Mac 1042 EP28 右手第 53 帧平移 71.964 mm，超过 50 mm，0.25 倍速第 209 帧仍超过缩放限值。20D 缓存自动模式下原 Gento 双手偏航差门拒绝 23/23，官方无头部约定不能替代这项判断。正式替换还需明确源坐标、实测 TCP 轴与工具标定、统一自动 yaw 和安全协议并重验。仅离线开发证据。

### 冻结离线回放对照（2026-12-21）

仓库根目录，Python 3.13，依赖 numpy、scipy、PyYAML、pandas、pyarrow、tyro、pytest。输入保留在原路径。用全新输出目录运行。

```sh
export PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pytest -q -p no:cacheprovider examples/gento
# 按数据集根目录分别设置 DATASET_DIR 和 REJECT_DATASET_DIR
python -B examples/gento/replay.py --run examples/gento/runs/dry-run.yaml --retarget xense-head0 --dataset-dir "${DATASET_DIR:?}" --episode-index 0 --trace-dir trace1617
python -B examples/gento/replay.py --run examples/gento/runs/dry-run.yaml --retarget xense-head0 --dataset-dir "${REJECT_DATASET_DIR:?}" --episode-index 0 --trace-dir trace1722
```

- 1617 EP0 的 data/chunk-000/file-000.parquet SHA256 为 `992fcc244899cb33e768470f5d19aa41a4306d617c782708ed867cef94a8fb72`。348 帧在 30 Hz、0.25× 下生成 1389 帧，起止 0 和 1388/30 秒。world.f64 与 sdk.f64 按 `np.fromfile(path, '<f8').reshape(-1,2,4,4)` 读，左右手顺序，平移米。模板两基座为单位阵，Mock home 的 y 为 ±0.22 m，工具为零。frames.csv 记录计划时刻、零基源帧小数索引、源相对时间、夹爪及回转误差。没有测量控制器时序。
- 1722 EP0 同名分片 SHA256 为 `38fb50c518cea5ecbe4289aca1c88a408dff4faa735108de7cbad98a1d8c8096`。预期非零退出，输出帧 210（源 52.5）右手越过 gate3 工作空间边界，不导出拒绝轨迹。
- X03 db8dee37、X06 4d9f46a6 的 rebase_umi_dataset.py 采用会话均值。两集起点相差 40 mm 时各偏约 20 mm。保留 main 逐集首帧锚定。X09 5de7d1b6 的 scripts/compute_tactile_refs.py 取 18/19，对 UMI 应取 9/19。若声明 action，校验其元数据与 state 的轴序和宽度。回放仅消费 state，不自动重排或反解模型动作，标签正确但数值错位仍需来源核验。

### 两种官方时间轴与坐标约定

| 系 | 本地离线约定 |
|---|---|
| Pico | 每集重置，左右各取首帧手姿作 anchor。mirrored-v1 按原列读取，不再镜像。 |
| 每臂 World | 模拟中各自与 SDK base 重合。两臂轴平行、+Z 向上，原点可不同。Home 是该臂初始 TCP。 |
| 共同 W | 逐臂左乘 T_world_side_base 后做联合检查。共同绕 Z 转 β 时，对照统一 W 算法应传 yaw−β。 |
| SDK/base | world_to_sdk 返回局部 TCP。旧 dry-run 模板两外参为 I，±0.22 m 在 Mock Home 的 y 上。分基座对照把该偏移仅放在基座上。 |
| 法兰与工具 | 模拟工具为零，假定反馈已是 TCP，不叠加法兰偏移。Gento 指尖轴、工具与零位未标定。 |

以下为只读对照，依赖 main 89d8298 的 replay_agent.py、同仓 xense-client 及千觉 lerobot-xense 4b33cc4 的 get_logger（spdlog 2.0.6）。缺依赖直接报错。

```sh
PYTHONPATH=.:examples/gento:packages/xense-client/src:"$LEROBOT_XENSE/src" .venv/bin/python -B examples/gento/audit_replay_protocol.py "${DATASET_DIR:?}" --episode 0
```

dataset 路径移除 head yaw，20D 缺 head 取零。Flexiv 用 UMI +X 和 Flexiv +Z 估计指尖 yaw，并向 rebase_vectors 传 −yaw。仅为比较固定角度时取 Replay yaw = −head。Flexiv 自动门另列，不能据此设置 Gento 工具。官方 build_plan 拼 state[0] 和 actions，首目标在 speed_scale 个源帧处。Gento state-only 含 t=0。aligned 去掉 Gento 首帧，official_grid 再统一用官方插值，unshifted 故意按行错配。first 从比较区间 0 起算。unknown_tail_from 及其后只有 action 支持，末动作语义未证实，均不送入 Gento。此对照不解码模型动作。
