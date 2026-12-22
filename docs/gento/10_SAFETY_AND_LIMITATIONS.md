# 10 · 安全边界、已确认限制与阻断分级（Safety & Limitations）

> **状态声明**：`SIMULATION / OFFLINE ONLY — HARDWARE NO-GO`。严格禁止使用 *production-ready*、*hardware-validated* 或 *deployment-ready* 描述当前仓库状态。

---

## 1. 四层不可退让的安全红线

1. **配置默认锁死安全**：`dry_run=true`、`execute=false`、`enable_workspace_check=true`、`enable_inter_arm_distance_check=true`、`enable_table_check=true`、`min_tcp_distance_m >= 0.18 m`，严禁通过放宽阈值换取指标提升。
2. **执行通道单一原则**：双臂锁定至 `libpytianji` 笛卡尔目标接口；禁止同时开启 ROS 2 `/tj` 手臂发布者与直连 SDK（防双主站争夺）。
3. **N0 合同 Fail-Closed**：缺少布尔型 `actions_are_absolute`、`tactile_baseline_owner`、或发生断连重连合同漂移时，立即清空缓存队列并拒绝执行；PyTorch 下禁用 RTC。
4. **分母与证据诚实**：所有实验必须标明真实分母、初始外参与速度倍率，全 `-1` 传感器字段维持 `UNREPORTED` 且严格 QA 拒收。

---

## 2. 已确认的核心技术瓶颈（Confirmed Bottlenecks）

1. **未标定几何与零工具偏置失真**：当前 `4090A` / `4090B` 实验基于 `y=±0.22 m, R=I` 和 `tool_kine=0`；真实 Gento 含 `200.9–212.9 mm` 夹爪外伸与 `461 mm` 肩宽安装角，直接决定可达空间与 J6/J7 裕度。
2. **双层 C0 线性重采样与头部静置阶跃**：`replay_agent.resample_poses()` 使用分段线性 + SLERP，叠加下游样条与首帧静置造成严重离散加速度伪尖峰（`19,497°/s²`）；现有厂商 SDK `8/23` 仅靠总计 `0.05×`（20 倍慢速）压制加速度超限。
3. **Pink URDF 与厂商耦合限位不一致**：厂商 SDK 含 `BD67PP/NP/NN/PN` 耦合限位导致 `EP4/18/19/22` 报 `-1011` 或负裕度，Pink C++ 当前无此约束。
4. **碰撞门粒度不足**：当前仅检查 TCP 点到桌面及双 TCP 间距，尚未检查肘部/前臂/夹爪外壳连杆对桌面和双臂的胶囊体碰撞。
5. **双臂协同任务模式缺真实标注**：`shared_rigid` 与 `object_frame` 要求第 0 帧重合 `home` 且全集刚性恒定，尚未适配真实“接近→抓取窗→释放”多阶段示教。
6. **真机与控制器仿真空缺**：`NativeTianjiController(simulate=True)` 仅做前 3 关节位移占位，真实控制器插补与全系统动力学均未完成。

---

## 3. 阶段准入阻断矩阵（Blocking Gates）

| 目标阶段 | 必须关闭的阻断项 | 当前是否满足 |
|---|---|---|
| **离线 Replay 验证（Mock / 数据）** | 取消双层 C0 折角、修复 `task_geometry` 分段过渡、明确标定占位校验 | 部分满足（安全门已完备，轨迹平滑待升级） |
| **完整离线 Controller Sim** | 补全 `BD67` 耦合限位、接入厂商 SDK 权威 IK、建立时序/丢包/超差故障注入、首帧实测平滑接入 | **未满足（Blocked）** |
| **真机上电审批（解除 NO-GO）** | 完成 [09_CALIBRATION.md](09_CALIBRATION.md) 全 6 项实测、全臂连杆碰撞门、全动力学/重力补偿核验、通过独立红队审阅 | **未满足（NO-GO）** |
