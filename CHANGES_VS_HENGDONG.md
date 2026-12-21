# 基于原 Hengdong 仓库的改造说明（对齐 Xense 官方与 N0-VTLA）

> **统一项目文档入口**：完整技术规范、数学推导、实验汇总与下一步路线见 [`docs/gento/00_PROJECT_STATUS.md`](docs/gento/00_PROJECT_STATUS.md)。
> **状态声明**：`SIMULATION / OFFLINE ONLY — HARDWARE NO-GO`（真实硬件禁止上电、禁止连接、禁止控制下发）。

---

## 一、8 个核心问题逐一回答

### 1. 原 Hengdong 项目实现了什么？
原 `HengdongTech/xense-openpi-tactile-tianji@8c287ec` 在 Fork `xense-openpi` 基础上尝试加入 Gento 真机推理入口（原 `examples/gento/main.py`、`scripts/gento_serve_policy.py` 及 `docs/umi_retargeting/UMI到Gento全身逆解流程.md`），采用 **ROS 2 `/tj`（`marvin_msgs`）21 维关节流 + 全头部 6-DoF 逆变换 + `461 mm` 肩宽比例缩放**，但缺乏安全门、干跑隔离、真实 LeRobot v3 加载与 N0 契约校验。

### 2. Xense 官方提供了什么？
以官方最新 5 仓为唯一真相源：
- `XenseRobotics-AI/xense-openpi@89d8298`（含 `src/`、`packages/` 核心训练/模型骨架、`feat/xtac-umi-relative-pose` 纯偏航与 1:1 米制参考逻辑）
- `XenseRobotics-AI/libpytianji@16cd626`（C++ 300 Hz `PinkIKModel`、`marvin_m6.urdf`、`submit_cartesian_targets` 笛卡尔控制接口）
- `XenseRobotics-AI/xense-taccap-lerobot@28b1070`（`v0.1.6` 修复 TacCap 视触觉图像 `rot90(k=-1)` 方向）
- `XenseRobotics-AI/lerobot-xense@4b33cc4`（LeRobot v3 采集与触觉相机封装）
- `XTac-UMI-Description@604573a`（主从夹爪外参/URDF 描述，含指尖等效偏置争议边界）

### 3. 我们具体修改了什么？
- **保持官方骨架零污染**：`src/` 与 `packages/` 与 `XenseRobotics-AI/xense-openpi@89d8298` 逐字节一致；所有增量严密收口于 `examples/gento/` 与 `docs/`。
- **坐标系与安全基建**：[`tianji_frames.py`](examples/gento/tianji_frames.py)、[`safety_gates.py`](examples/gento/safety_gates.py)、[`body_lock.py`](examples/gento/body_lock.py)、[`replay_agent.py`](examples/gento/replay_agent.py)、[`replay.py`](examples/gento/replay.py)、[`task_geometry.py`](examples/gento/task_geometry.py)、[`recipes/tianji-marvin.template.yaml`](examples/gento/recipes/tianji-marvin.template.yaml)、[`runs/{dry-run,replay}.yaml`](examples/gento/runs/dry-run.yaml)。
- **N0-VTLA 适配与 QA 工具包**：[`examples/gento/n0_toolkit/`](examples/gento/n0_toolkit/README.md)（`xense_umi_to_n0_adapter.py`、`qa_tactile_gate.py`、`gento_n0_client.py`、`gento_replay.py`、`gento_tactile_contract.py`）。
- **离线 Retarget 与 IK 诊断审计**：[`audit_retarget.py`](examples/gento/audit_retarget.py)、[`audit_joints.py`](examples/gento/audit_joints.py) 及隔离实验脚本 [`examples/gento/experimental/`](examples/gento/experimental/README.md)。
- **全套文档与脱敏实验汇总**：[`docs/gento/`](docs/gento/00_PROJECT_STATUS.md)（`00`–`11`）、SVG/Mermaid 架构图及脱敏 JSON 收据。

### 4. 为什么要做这些修改？
1. 消除原 Hengdong 危险行为：原 `main.py` 默认直驱真机（24 rad/s、2 m/s 升降阶跃，现已默认退出拦截）；6-DoF `inv(T_head0)` 会歪斜重力面；`461 mm` 缩放改变运动尺度；Flexiv 常量 `C` 不能套用至 Gento；
2. 堵住红队复现的 7 项 P0 安全/契约漏洞：非布尔类型伪装（`"false"`/`0`/`[]`）绕过 `SafetyConfig` / N0 服务端元数据 / `body_lock` 收据；重连后未清空 $K=8$ 缓存动作队列；混分片 `NaN`/缺失时间戳跳过校验；看门狗接受未来时间戳；CLI 默认翻转左手 `same-axes`；
3. 将所有双臂与桌面安全门从“无物理意义的各臂局部系”迁至“躯干重力世界系 $W$”，并保证执行路线严格留在 `world_to_sdk → submit_cartesian` 笛卡尔方案；
4. 把 `ALL_NEG1` 全 `-1` 未报置信度从普通失败中分离归类，避免错误“调松阈值”或掩盖多集共用视频切片问题。

### 5. 哪些已经实测？
- **`unit_test`**：`pytest -q examples/gento/tests examples/gento/n0_toolkit` → **`109 passed`**（含真 ffmpeg 3 集多段视频与对抗反例）；`replay.py --run dry-run.yaml` 输出 `submitted=0, frames=17`。
- **`offline_real_data`**：Mac 310 集（模板 `23/310` 过门，暴露 173 height / 110 reach / 4 gap）；公开 `block-to-box` 11 集（`11/11` `>60°` 头轴差异）与 4090B 19 任务（`0.01°–89.78°`）实测证实 `+Z` vs `+X` 前向差异；4090A `23` 集 QA `22/23`；4090B 5 任务 `36` 集基础结构 `36/36`、全 `-1` 置信度 `36/36`（严格 QA `0/36`）。
- **`sim_cpp`**：4090A C++ `PinkIKModel` 完成全量 23 集 + 3 组受控单因素消融导出（4 份 `joints.csv` 全部通过 `audit_joints.py`：`17/23` 进 IK、`1/17` 全程 0 IK 失败、16 集首次失败均因 `max_iterations=500`）及 414 组两因素交叉/样条容差实验。
- **`offline_vendor_so` + `static_review`**：4090B 沙箱加载厂商 `00040701 / libGentoSDKPY.so` 确认不依赖 `libMarvinSDK.so` 且不能无控制器闭环仿真；18/18 FK/IK 往返一致（与 Pink FK 差 `0.003846 mm`）；`J4=-1.7` + 40-tick (`0.05x`) 下 8/23 过默认加速度门。

### 6. 哪些只是单测或离线验证？
- `shared_rigid` / `object_frame` / `contact_constraint` 当前主要只有合成单测；
- `body_lock.py`、`LibpytianjiAdapter`、`GentoN0Client` 断连重连均为离线 Mock / 合成测试；
- 4090A Pink IK 与 4090B 厂商 SDK 均建立在**未标定模拟基座（`I_4` 或 `±0.22 m`）与零工具偏置**之上，无动力学与真机闭环。

### 7. 目前最大的技术瓶颈是什么？
1. **缺少真机现场外参标定**（`T_W_base`、201 vs 213 mm / 0 vs 21 mm `tool_kine` 冲突、真实桌面 $z$）；
2. **双层 C⁰ 线性重采样 + 首帧静置**导致的离散加速度尖峰（靠 `0.05×` 慢速才在厂商 SDK 过 8/23）；
3. **厂商 J6/J7 四象限耦合限位（`BD67`）尚未在离线安全门独立复现**，与 Pink 单轴限位不一致；
4. **N0 真权重 `149591` 开环预测误差与 `NativeTianjiController` 完整控制器仿真尚未闭合**。

### 8. 距离真机执行还缺哪些条件？
必须顺序关闭：[09_CALIBRATION.md](docs/gento/09_CALIBRATION.md) 的 6 项现场实测、`BD67` 耦合限位对齐、去 C⁰ 折角的 C²/TOPP-RA 连续轨迹与全臂连杆胶囊碰撞门、真实控制器闭环仿真、以及 `/tj` 单主站与独立红队准入签认。在此之前**严禁解除 `HARDWARE NO-GO`**。

---

## 二、核心模块改造对照表

| 模块 | 原 Hengdong (`8c287ec`) | 本分支改造落点 |
|---|---|---|
| **坐标系 & 单位** | 6-DoF `inv(T_head0)` + `461 mm` 缩放；未隔离 mm/m | `examples/gento/tianji_frames.py`（纯 yaw、1:1 米制、`PinkPose`/`PinkToolKine`、严格 $SE(3)$ 校验） |
| **Replay & 安全门** | `main.py` 直驱 24 rad/s；缺桌面/间距/看门狗 | `replay.py`、`replay_agent.py`、`safety_gates.py`、`body_lock.py`、`task_geometry.py`（默认 dry-run） |
| **N0-VTLA & QA** | 缺客户端与视频切片/哨兵值区分 | `examples/gento/n0_toolkit/{gento_n0_client,qa_tactile_gate,xense_umi_to_n0_adapter,gento_replay}.py` |
| **审计 & 文档体系** | 仅散落草稿 | `audit_retarget.py`、`audit_joints.py`、`examples/gento/experimental/`、`docs/gento/00..11` |
