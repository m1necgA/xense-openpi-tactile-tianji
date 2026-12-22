# 06 · 离线 TCP Replay 与安全门机制（Offline Replay & Safety Gates）

> **权威代码**：[`examples/gento/replay.py`](../../examples/gento/replay.py)、[`examples/gento/replay_agent.py`](../../examples/gento/replay_agent.py)、[`examples/gento/safety_gates.py`](../../examples/gento/safety_gates.py)、[`examples/gento/body_lock.py`](../../examples/gento/body_lock.py)。
> **默认运行态**：`dry_run=true`、`execute=false`、`calibration_status=uncalibrated`、`HARDWARE NO-GO`。

---

## 1. Replay 完整调用时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as replay.py / CLI
    participant BL as body_lock.py (ROS2 一次性锁躯干)
    participant DS as LeRobot v3 Parquet + Meta
    participant RA as TianjiReplayAgent
    participant SG as SafetyGates (World Frame W)
    participant BK as Backend (Mock / Adapter)

    CLI->>CLI: 解析 YAML (SafetyConfig strict bool & finite 校验)
    alt 非 dry_run 尝试实机通道
        CLI->>BL: load_body_lock_receipt()
        BL-->>CLI: 校验 ros_control_released=True, 会话/姿态绑定, active_arm_publishers=[]
    end
    CLI->>DS: load_lerobot_episode(dataset_dir, episode_index)
    DS-->>CLI: 检查单调帧号 & 全有/全无严格递增时间戳
    CLI->>RA: build_plan(episode, left_home, right_home)
    RA->>RA: reject_full_head_inverse(), reject_hand_distance_scale()
    RA->>RA: Pure-Yaw rebase (Head-0 <=60 deg 或 hands circular mean) + resample
    loop 计划帧逐拍校验 (World Frame W)
        RA->>SG: check_workspace(), check_inter_arm(), check_displacement_from_home()
    end
    RA-->>CLI: ReplayPlan (frames20, yaw_rad, home20)
    CLI->>BK: connect() (MockTianjiBackend)
    loop 按 1/fps 节拍推进
        CLI->>BK: get_state()
        CLI->>SG: check_watchdog(now, fb_ts) & check_tracking_error() & check_joint_step()
        alt dry_run=True 或 execute=False
            CLI->>CLI: 记录 plan，submitted = 0 (零硬件命令下发)
        else dry_run=False 且 execute=True (需真机门全过)
            CLI->>SG: world_to_sdk() -> SE(3) arm base
            CLI->>BK: submit_cartesian(targets)
        end
    end
    CLI->>BK: hold() / close()
```

---

## 2. 已闭环的安全与契约防呆清单（经红队对抗回归验证）

1. **配置与序列化防呆（`safety_gates.py`）**：
   - 严格区分 Python 原生 `bool` 与 `"false"` / `0` / `[]` 等伪布尔输入（`_require_strict_bool`）。
   - `calibration_status` 只允许 `"uncalibrated"` 或 `"simulated"`，拒绝在未提供实测收据时伪造现场标定通过。
   - `enable_workspace_check`、`enable_inter_arm_distance_check`、`enable_table_check` 强制保持 `True`；`min_tcp_distance_m` 不得小于 `0.18 m`。
2. **Body-Lock 强制交接验证（`body_lock.py`）**：
   - 按 `joint_state.name` 解析升降/腰/头关节（禁止按固定数组下标）。
   - 慢速限幅：升降 `≤ 0.02 m/s`、转动 `≤ 0.10 rad/s`，核验误差 `≤ 2 mm / 0.5°`。
   - 收据必须显式包含 `ros_control_released=True`、空的 `active_arm_publishers`、匹配目标批准姿态及有效时间戳/会话绑定；缺失任一必填项直接拒绝。
3. **LeRobot v3 读取器完整性（`replay.py`）**：
   - 校验 `frame_index` 严格连续递增，拒绝重复帧或跳帧。
   - 规定 `timestamp` 全有或全无并严格单调递增，彻底堵住混分片 `[NaN, 缺失列]` 跳过校验的漏洞。
4. **节拍、看门狗与时钟域一致性（`safety_gates.py` + `replay.py`）**：
   - `MockTianjiBackend` 与 `TianjiReplay` 统一使用 `time.monotonic()` 时钟域。
   - `check_watchdog(now, feedback_ts)` 拒绝 `feedback_ts > now` 的未来时间戳（负延迟），避免不同步时钟域掩盖超时故障。
   - 对已知反馈关节序列执行 `check_joint_step()`（`≤ 5.0°/步` 与 `≤ 180.0°/s`），并在边界处校验 `world_to_sdk()` / `sdk_to_world()` 传入合法侧别与正交 $SE(3)$ 矩阵。

---

## 3. 原生 `NativeTianjiController(simulate=True)` 阻断说明

- 经源码核对与 `4090B` 对原厂 SDK `00040701` 的静态审计（见 [08_EXPERIMENT_RESULTS.md](08_EXPERIMENT_RESULTS.md)）：
  - `XenseRobotics-AI/tianji_arm` 私有子模块及 `libMarvinSDK.so` / `FxRobot.h` 在当前开源工作区中**不可用**；
  - `NativeTianjiController` 中的 `simulate=True` 模式将前 3 个关节近似为笛卡尔平移，主要测试通信时序与接口调用，**不能等效于真实机械臂运动学与动力学仿真**。
  - 因此 `LibpytianjiAdapter` 当前默认阻断实机连接，真实仿真与硬件联动列为 `BLOCKED` 直到完成 Controller Sim 闭环。
