# 00 · 项目状态与就绪度矩阵（Project Status & Readiness Matrix）

**2026-12-22 更新**　310 集中 fold 有 22 集过几何门、10 集完成连续 IK、9 集入选。axis 的 8 个候选均与 fold 重合，追加固定 Home 检查后，1540 EP13 的 axis 接入方案需排除。 [完整报告](results/2026-12-22/Gento-Retarget-Replay.md)

> **SIMULATION / OFFLINE ONLY — HARDWARE NO-GO**
> 本项目当前严格处于离线验证与仿真验证阶段，正式留出数据保持 **CLOSED**，**禁止任何真机连接、解锁或运动指令下发**。

---

## 1. 统一证据等级定义（Evidence Tiers）

所有结论、数据与文档索引严格按以下 7 级证据口径标注，严禁跨层外推（例如不得将随机 `FK/IK` 往返当作连续轨迹成功，不得将离线规划或单测当作真机验证）：

| 等级 | 含义 | 本仓当前状态 |
|---|---|---|
| `static_review` | 源码审阅、公式对照、二进制依赖 `ldd` / 接口签名检查 | **已完成** |
| `unit_test` | 本机/远端 `pytest` 单元测试与对抗反例回归 | **已完成（109 passed）** |
| `offline_real_data` | 基于真实采集数据集（LeRobot v3 `XTac-UMI` / `TacCap` / `TacVerse`）的离线统计与门控扫描 | **已完成（310 集 / 11 集 / 23 集 / 36 集 / 19 任务）** |
| `sim_cpp` | 经 C++ 原生 `PinkIKModel`（Pinocchio + `marvin_m6.urdf`）的运动学仿真求解与审计 | **已完成（4090A 23 集全量与 414 组交叉实验，非动力学）** |
| `offline_vendor_so` | 断网沙箱加载厂商 `00040701 / libGentoSDKPY.so` 手工运动学与连续轨迹校验 | **已完成（4090B 离线静态 + 18 点往返 + 23 集对照，无真机连接）** |
| `model_forward` | N0-VTLA 真权重前向、开环预测误差评估与端到端策略回放 | **BLOCKED / 待在授权 GPU 上完成真实权重开环评估** |
| `hardware` | 现场外参标定、控制器联调与真实 Gento 双臂执行 | **NO-GO（未解锁）** |

---

## 2. 模块就绪度矩阵（Module Readiness Matrix）

| 模块名称 | 实现状态 | 证据等级 | 测试分母 | 实际结果 | 已知限制 | 复现入口 | 下一步 |
|---|---|---|---|---|---|---|---|
| **官方核心骨架 (`src/`, `packages/`)** | 与官方 `89d8298` 逐字节一致 | `static_review` | `HEAD:src`, `HEAD:packages` | tree hash 完全一致，无非预期修改 | PyTorch 下不支持客户端 RTC（必报 `TypeError`） | [docs/RTC_NOTES.md](../RTC_NOTES.md) | 保持零改动同步 |
| **坐标系与纯偏航变换** | 已实现 | `unit_test` + `offline_real_data` | `tests/` + 321 集扫描 | 严禁 `inv(T_head0)` 与 461 mm 缩放；`transform()` 强制校验 $SO(3)$ / 行列式 | 默认外参仍为 `I_4` 占位；部分数据集头显前向轴为 `+Z` | [`examples/gento/tianji_frames.py`](../../examples/gento/tianji_frames.py) | 现场标定 `T_W_base` 与头轴声明 |
| **世界系安全门与 Body-Lock** | 已实现 | `unit_test` | 109 passed（含对抗反例） | 严格布尔解析、未来时间戳拒绝、审批姿态/会话绑定均生效 | 仅查 TCP 点距与桌面 z，未查全臂连杆碰撞与 J6/J7 耦合 | [`examples/gento/safety_gates.py`](../../examples/gento/safety_gates.py) | 接入连杆胶囊碰撞与 `BD67` 耦合约束 |
| **离线 Replay (`replay.py`)** | 已实现 dry-run 与 LeRobot v3 加载 | `unit_test` + `offline_real_data` | dry-run 17 帧 + 真实第 1 集 709 帧 | `submitted=0`；断连重连/混分片时间戳/Body-Lock 校验闭环 | `resample_poses` 为 C0 线性+SLERP，引发样条折角；`NativeTianjiController(simulate=True)` **BLOCKED** | [`examples/gento/replay.py`](../../examples/gento/replay.py) | 移除前置 C0 上采样，改 C2 样条 + TOPP-RA |
| **多模式 Task Geometry** | 已实现核心类，合成测试通过 | `unit_test` | `test_task_geometry.py` | 拦截反射矩阵、非刚性漂移与误用执行模式 | 要求第 0 帧重合 `home` 且全集恒定相对位姿；真实数据缺物体坐标标注 | [`examples/gento/task_geometry.py`](../../examples/gento/task_geometry.py) | 拆分接近段 + 抓取时间窗约束 |
| **离线 Retarget 与关节审计** | 已实现 | `unit_test` + `offline_real_data` + `sim_cpp` | Mac 310 集；4090A 23 集 | 历史原速模板 23/310 过门；4090A 17/23 过门、1/17 零 IK 失败；`audit_joints.py` 4/4 通过 | 结论强依赖未标定模板几何 (`tool_kine=0`) | [`examples/gento/audit_retarget.py`](../../examples/gento/audit_retarget.py), [`examples/gento/audit_joints.py`](../../examples/gento/audit_joints.py) | 注入 `201/213 mm` 工具偏置与真实外参复跑 |
| **厂商 SDK 离线运动学** | 离线研究脚本验证 | `offline_vendor_so` + `static_review` | 18 点往返 + 23 集（40-tick） | 18/18 往返通过（FK 差 `0.0038 mm`）；`0.05x` 下 8/23 过默认加速度门；无 `libMarvinSDK.so` | **无法无实机独立做控制器闭环仿真**；`BD67` 耦合公式待独立复算 | [08_EXPERIMENT_RESULTS.md](08_EXPERIMENT_RESULTS.md) | 独立复算 `BD67PP/NP/NN/PN` 耦合公式 |
| **TacVerse QA 与 N0 数据适配** | 已实现哨兵分离与 Fail-Closed 客户端 | `unit_test` + `offline_real_data` | `n0_toolkit/` + 36 集实采 | `36/36` `ALL_NEG1` 归类 `UNREPORTED`（严格 QA 拒收）；重连清空缓存队列 | A800 真权重 `149591` 开环预测误差评估 **BLOCKED / 未跑** | [`examples/gento/n0_toolkit/`](../../examples/gento/n0_toolkit/README.md) | 补齐真权重前向与开环误差基线 |
| **真实 Gento 硬件执行** | **禁用（NO-GO）** | `hardware`（未开始） | 0 | 禁止连接机器人、禁止解锁、禁止下发 | 缺现场 `.ini` 核对、外参标定、`/tj` 单主站验证与动力学验证 | [09_CALIBRATION.md](09_CALIBRATION.md) | 完成 P0 标定、Controller Sim 与独立准入评审 |

---

## 3. 文档导航

- [01_ARCHITECTURE.md](01_ARCHITECTURE.md) · 总体架构与双执行/审计分层
- [02_DATA_COLLECTION.md](02_DATA_COLLECTION.md) · 数据格式（20D/29D）、310 集与 TacVerse 实采 QA 现状
- [03_COORDINATE_FRAMES.md](03_COORDINATE_FRAMES.md) · `mirrored-v1`、`Head-0`、`rot6d`、Flexiv `C` 澄清与单位/Euler 约定
- [04_RETARGET.md](04_RETARGET.md) · **TCP 笛卡尔 Retarget 完整数学推导、代码链接与双臂搬运数值示例**
- [05_IK_AND_REACHABILITY.md](05_IK_AND_REACHABILITY.md) · Pink 与厂商 SDK IK 失败归因、两因素交叉与插值/容差分析
- [06_REPLAY.md](06_REPLAY.md) · Replay 状态机、世界系安全门、Body-Lock 与节拍保护
- [07_N0_VTLA_INTEGRATION.md](07_N0_VTLA_INTEGRATION.md) · 29D `RelRot` 合同、Fail-Closed 客户端、触觉图像与 RTC 禁令
- [08_EXPERIMENT_RESULTS.md](08_EXPERIMENT_RESULTS.md) · 严格分母隔离的脱敏实测汇总（Mac / 4090A / 4090B）
- [09_CALIBRATION.md](09_CALIBRATION.md) · 现场标定清单与真机冲突核对项
- [10_SAFETY_AND_LIMITATIONS.md](10_SAFETY_AND_LIMITATIONS.md) · 安全边界、已确认限制与阻断级联
- [11_ROADMAP.md](11_ROADMAP.md) · 下一阶段 P0–P3 技术路线与 V2 可达性感知架构
