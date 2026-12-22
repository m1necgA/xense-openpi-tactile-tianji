# 11 · 下一阶段技术路线图（Roadmap: IK & Retarget V2）

**2026-12-22 实验进展**　已对照测试源点样条、FK Home 和共享中点。待验证固定工具外参、接入与制动路径、耦合限位和控制器跟踪。下文保留原路线图。 [完整报告](results/2026-12-22/Gento-Retarget-Replay.md)

> **声明**：本章全部内容均属**下一阶段规划（Roadmap Only）**，**不代表已交付功能**。真实硬件继续维持 **NO-GO**。

---

## 1. V1 几何 Retarget vs V2 可达性感知 Retarget 对比图

```mermaid
flowchart LR
    subgraph V1["V1 当前已交付架构 (几何独立重基准)"]
        V1A["30 Hz XTac-UMI TCP"] --> V1B["首帧 Anchor + 固定 q_home<br/>纯水平 yaw 对齐"]
        V1B --> V1C["C0 线性+SLERP 上采样<br/>(每5帧带折角)"]
        V1C --> V1D["Pink / 厂商 IK 事后审计<br/>(无协同分段, 无 BD67)"]
    end

    subgraph V2["V2 下一阶段规划架构 (标定 + 可达性感知)"]
        V2A["30 Hz 原始轨迹 + 标定板/桌面帧"] --> V2B["真实 Gento Calibration Manifest<br/>(T_W_base + 201mm tool_kine + z_table)"]
        V2B --> V2C["任务分段 Retarget<br/>approach -> grasp window -> retreat"]
        V2C --> V2D["C2/C3 路径平滑 (去 C0 折角)<br/>+ 厂商 SDK IK (含 BD67) + 多臂角初始化"]
        V2D --> V2E["TOPP-RA 局部自适应时间参数化<br/>(0.25x-0.5x 而非 0.05x 龟速)"]
        V2E --> V2F["全臂胶囊碰撞 + 完整离线 Controller Sim"]
    end

    V1 -. 演进路线 .-> V2
```

---

## 2. 分优先级执行路线（P0 → P3）

### P0 · 坐标与现场标定清单 + 采集 SOP
- **输入**：Gento 实体机 CAD/测量数据、TacCap 主从夹爪硬件、标定板。
- **预期输出**：
  1. 实测 `calibration_manifest`（含 $T_{W,\text{base}_{L/R}}$、$T_{W,\text{headcam}}$、裁决 0/21 mm 冲突后的 `tool_kine`、`wrist/tactile` 映射、真实 `z_table` 与对称 `q_home`）；
  2. Gento 专用采集 SOP（固定标定板桌面基准 `yaw`、统一 `+X` 头轴、可达工作空间边界引导）。
- **验证标准**：导入离线全流程后，新采集 10 集样本一次通过世界系安全门率 `>= 80%`，且 `GentoCalib` 全 $SE(3)$ 约束通过。
- **依赖**：无（最高优先级前置条件）。

### P0 · IK 失败归因与 `BD67` 耦合限位对齐
- **输入**：4090B 厂商 `libGentoSDKPY.so` + `.ini` 配置文件；4090A Pinocchio 模型；代表性失败集（`EP4/EP6/EP13/EP18`）。
- **预期输出**：
  1. 100% 复现 `BD67PP/NP/NN/PN` 的 J6/J7 耦合限位校验函数并接入安全门；
  2. 输出含奇异值 $\sigma_{\min}(J)$、条件数与全臂角 $[-\pi, \pi]$ 互异分支探测的失败归因报告。
- **验证标准**：1,000+ 组 `(J6, J7)` 边界网格点离线判别与厂商 SDK 一致率 `100%`；明确区分“局部分支可解”与“几何真不可达”。
- **依赖**：可与标定清单同步开展（先在 4090B 验证，标定参数就绪后立即注入）。

### P1 · 可达性感知 Retarget V2 与连续轨迹时间参数化
- **输入**：P0 标定外参 + 30 Hz 原始轨迹 + `BD67` 耦合门。
- **预期输出**：
  1. 彻底移除 `replay_agent` 前置 C0 线性重采样，直接从原始 30 Hz 路点拟合首尾零速零加速 C² 样条；
  2. 引入 **TOPP-RA** 局部弯曲自适应时间参数化（摆脱全局 `0.05×` 慢速）；
  3. 改造 `task_geometry.py`，支持 `approach -> grasp window (shared_rigid/object_frame) -> retreat` 分段与多初值/基座起点优化；
  4. 增加 Pinocchio/胶囊体全臂连杆碰撞检查。
- **验证标准**：在同一 23 集输入与真实 `tool_kine` 下，厂商 SDK 在 `>= 0.25×` 实速下无第 0 tick 伪加速度尖峰，步长/速度/加速度/连杆碰撞 0 违约集数显著高于 V1（且严禁放宽任何阈值）。
- **依赖**：P0 标定架构 + P0 `BD67` 门控。

### P1 · 完整离线控制器仿真（Controller Sim）
- **输入**：V2 规划输出 300 Hz TCP 轨迹、`libGentoSDKPY.so` 权威运动学、Body-Lock 状态机。
- **预期输出**：带真实通信周期、看门狗超时、反馈延迟、超差断链与 `world_to_sdk` 端到端故障注入的完整控制器仿真器（替代当前 `NativeTianjiController` 前 3 关节占位）。
- **验证标准**：所有安全门故障注入测试 100% 触发安全保持（Hold/E-stop）且时序误差满足控制周期要求。
- **依赖**：P0 `BD67` + P1 V2 规划。

### P2 · N0-VTLA 真权重前向与开环评估
- **输入**：A800 Stage-2 权重与验证集、`gento_n0_client.py`。
- **预期输出**：真权重开环位置/姿态/夹爪误差统计、分任务偏差清单与视觉/触觉通道一致率检验（严禁开启 PyTorch RTC）。
- **验证标准**：`model_forward` 收据完整落盘，与推理端合同零错位（`actions_are_absolute` 与 `tactile_baseline_owner` 一致）。
- **依赖**：N0 权重访问授权。

### P3 · 独立硬件准入审查（解锁 `HARDWARE NO-GO`）
- **输入**：P0–P2 全部通过的真实收据、现场 `/tj` 双主站隔离实测记录、急停链路检查单。
- **预期输出**：独立的硬件安全签认报告与低速受控首飞申请。
- **验证标准**：全部红线项由独立审阅者复验签字后，方可讨论解除 `NO-GO`。
- **依赖**：P0 + P1 + P2 全部闭环。
