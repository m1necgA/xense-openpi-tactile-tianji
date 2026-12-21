# 01 · 总体系统架构（Architecture）

> **SIMULATION / OFFLINE ONLY — HARDWARE NO-GO**
> 核心原则：**执行主链路为 TCP 笛卡尔位姿下发**（`XTac-UMI TCP → Gento World TCP → world_to_sdk → submit_cartesian`），IK 仅用于离线可达性、限位、步长、速度与轨迹优化验证，**不改为关节角轨迹直接下发**。

---

## 1. 端到端系统架构图（System Architecture）

![Gento × XTac-UMI 系统架构图](figures/system_architecture.svg)

```mermaid
flowchart TB
    subgraph L1["数据与规范化层"]
        A["XTac-UMI / LeRobot v3<br/>(29D / 20D, 30 Hz, mirrored-v1)<br/>[已离线验证]"]
        B["QA 与缺失数据门控<br/>qa_tactile_gate.py (ALL_NEG1 -> UNREPORTED)<br/>[已离线验证]"]
        C["坐标规范化 Canonicalization<br/>col-rot6d, Head-0 pure yaw, SE(3)<br/>[已实现/单测]"]
    end

    subgraph L2["策略与几何 Retarget 层"]
        D["N0-VTLA 适配与客户端<br/>RelRot / metadata fail-closed / 禁 RTC<br/>[已实现/单测]"]
        E["Task Geometry 模式选择<br/>independent / shared_rigid / object_frame<br/>[部分验证: 合成单测]"]
        F["TCP Retargeting V1<br/>首帧 Anchor + 独立 Home + 1:1 米制 + SLERP<br/>[已离线验证]"]
    end

    subgraph L3["安全门与离线运动学审计层"]
        G["世界系安全门 SafetyGates<br/>AABB + 桌面 z>=0.03m + 双臂>=0.18m + body_lock<br/>[已实现/对抗单测]"]
        H["离线连续 IK 与关节审计 (非执行指令)<br/>Pink C++ / 厂商 SDK 00040701 / audit_joints.py<br/>[已离线验证]"]
    end

    subgraph L4["控制接口与路线边界"]
        I["world_to_sdk() -> SE(3) 基座系转换<br/>MockTianjiBackend (dry_run=true 默认)<br/>[部分验证: Mock/静态]"]
        J["现场标定 & V2 轨迹优化<br/>T_W_base / tool_kine / TOPP-RA / BD67<br/>[待实现: P0/P1 Roadmap]"]
        K["真实 Gento 双臂 (submit_cartesian + TacCap)<br/>[硬件禁用 HARDWARE NO-GO]"]
    end

    A --> B --> C
    C --> D --> E
    C --> E --> F --> G --> H --> I
    I -. 待完成标定与全仿真 .-> J -. 独立准入评审 .-> K

    classDef done fill:#dcfce7,stroke:#16a34a,color:#0f172a;
    classDef offline fill:#dbeafe,stroke:#2563eb,color:#0f172a;
    classDef partial fill:#fef9c3,stroke:#ca8a04,color:#0f172a;
    classDef todo fill:#f1f5f9,stroke:#64748b,stroke-dasharray:5 4,color:#0f172a;
    classDef nogo fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;

    class C,G done;
    class A,B,D,F,H offline;
    class E,I partial;
    class J todo;
    class K nogo;
```

---

## 2. 执行控制路线与关键架构约束

1. **为什么锁定 `submit_cartesian` 笛卡尔主路线**：
   - Xense UMI、官方 `openpi` 与 `N0-VTLA` 的动作空间均为双手 TCP 6D 位姿 + 夹爪（20D/29D），与 `libpytianji` 的 `submit_cartesian_targets`（米制、弧度、4×4 行主序）天然同构。
   - 原 Hengdong `examples/gento/main.py` 走 ROS 2 `/tj`（`marvin_msgs`）21 维关节流存在无安全门、24 rad/s 阶跃、2 m/s 升降冲撞与双主站抢占 Marvin 手臂控制权风险，现已阻断退出。
   - `body_lock.py` 仅负责开场按 `joint_state.name` 慢速锁定躯干/升降/头并核验无 ROS 手臂发布者，交出控制权后双臂由 `libpytianji` 独占。
2. **为什么仍保留 IK 审计链路**：
   - `submit_cartesian` 虽不直接发送关节角，但真机底层仍由控制器实时求逆。离线分别以 `PinkIKModel`（Pinocchio C++ `marvin_m6.urdf`）和厂商 `libGentoSDKPY.so` 审计连续轨迹的**无解（`-1010`）、单轴/耦合限位（`-1011` / `BD67`）、关节步长（`≤5°/步`）、速度（`≤180°/s`）与加速度峰值**，可在不上真机的前提下提前拦截工作空间奇异与限位碰撞。
3. **代码唯一真相源与官方对齐边界**：
   - `src/` 与 `packages/` 保持与 `XenseRobotics-AI/xense-openpi@89d8298` 逐字节一致。
   - 坐标变换唯一实现位于 [`examples/gento/tianji_frames.py`](../../examples/gento/tianji_frames.py)，安全门位于 [`examples/gento/safety_gates.py`](../../examples/gento/safety_gates.py)，N0 客户端/数据适配位于 [`examples/gento/n0_toolkit/`](../../examples/gento/n0_toolkit/README.md)，实验性离线脚本隔离置于 [`examples/gento/experimental/`](../../examples/gento/experimental/README.md)。
