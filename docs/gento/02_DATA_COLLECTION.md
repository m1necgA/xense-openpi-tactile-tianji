# 02 · 数据格式、采集现状与 QA 审计（Data Collection & QA）

> **证据等级**：`offline_real_data` + `unit_test`
> **核心纪律**：不同批次、不同起点配置与不同采集栈的样本严禁混合分母。

---

## 1. 数据规范：LeRobot v3、`20D` 与 `29D` 逐维定义

1. **存储格式**：LeRobot `v3.0`（`meta/info.json` + `meta/episodes/*.parquet` + `data/*.parquet` + 多集共享或分片 `.mp4`）。多集共享视频文件时，必须按 `meta/episodes` 中的 `videos/<key>/chunk_index`、`file_index` 与 `from_timestamp` 精确切帧。
2. **20D（TacCap 等双臂无头显状态/动作）**：
   - `[0:3]` 左手位置 $p_L = (x, y, z)$（m）
   - `[3:9]` 左手姿态 $r_{1..6}^L$（`rot6d` 按旋转矩阵前两列展开）
   - `[9]` 左手夹爪 $g_L \in [0, 1]$（`0` 闭、`1` 开）
   - `[10:13]` 右手位置 $p_R = (x, y, z)$（m）
   - `[13:19]` 右手姿态 $r_{1..6}^R$（`rot6d` 前两列）
   - `[19]` 右手夹爪 $g_R \in [0, 1]$
3. **29D（XTac-UMI 含头显，对应 [tianji_frames.py](../../examples/gento/tianji_frames.py) `HEAD_POSE = slice(20, 29)`）**：
   - `[0:20]` 同 20D 双臂状态/动作
   - `[20:23]` 头显位置 $p_{\text{head}}$（m）
   - `[23:29]` 头显姿态 $r_{1..6}^{\text{head}}$（`rot6d` 前两列）
4. **帧间对齐合同（已实测）**：在 310 集 `29D` 实采数据（`86,966` 帧）中，`86,656` 个非末帧严格满足 `action[t] == observation.state[t+1]`，310 个末帧均不等于当前 `observation.state`——说明动作语义为**下一拍目标绝对位姿**。

---

## 2. 现有四大实采数据集离线审计现状（分母严格隔离）

| 数据批 | 证据等级 | 规模 | 真实 QA / Retarget 结果 | 关键发现 |
|---|---|---|---|---|
| **Mac 本地 `flip_processed` 8 组** | `offline_real_data` | `310` 集 / `86,966` 帧（30 Hz, 29D, `mirrored-v1`, `tracker_confidence=1.0`） | 合成模板起点（`z=0.25 m`, 间距 `0.44 m`）下仅 **`23/310`** 过规划门（`26,143` 帧 @ `0.25x`）；`173` 首拒高度 `<0.03 m`、`110` 首拒位移 `>0.35 m`、`4` 首拒手距 `<0.18 m` | 人类初始手距 `P5=0.294 m, P50=0.422 m, P95=0.592 m`，`58.1%` 大于 `0.40 m`；`15/310` 至少一帧双臂 `<0.18 m`（最小 `0.036 m`）；头 `yaw` vs 手 `yaw` 共同通过的 5 集最大 TCP 位置差约 `39.24 mm` |
| **公开 `TacVerse block-to-box`** | `offline_real_data` | `11` 集 / `13,500` 帧（`collection_stack=None`） | **`0/11`** 通过（头 `yaw` 与手 `yaw` 均未过）；11/11 首帧触发 `>60°` 俯仰保护（实测 `68.22°–79.76°`） | **已核实根因**：该数据集第 0 帧头矩阵 `+Z_col2 ≈ +X_world (+0.962)`、`+X_col0 ≈ -Z_world (-0.965)`，即采用 **`+Z` 前向**而非 `taccap-collector` 的 **`+X` 前向**（`0.05°–33.47°`）。**严禁绕过 60° 门** |
| **4090B `TacVerse-full/xtac-umi-g1/*`** | `offline_real_data` | `19` 个任务 | `19/19` 任务 `X_col0` 仰俯角范围为 `0.01°–89.78°`，全部任务均有帧超过 `60°`（如 `arrange-desk-items-a` 占 `23.08%`，首帧 `+Z_col2 ≈ +X_world`） | 与 `block-to-box` 相同，系 `xense-taccap-lerobot` 与 `taccap-collector` 头坐标系前向轴差异，必须以显式来源声明/源端修正处理 |
| **4090A `taccap-g1-test-261127`** | `offline_real_data` | `23` 集（20D） | `qa_tactile_gate.py`（Gate 1）：**`22/23`** 通过（仅 `ep8` 帧间跳变 `0.1263 m > 0.10 m` 失败） | 供 4090A/4090B 连续 IK 与厂商 SDK 对比实验使用 |
| **4090B `TacVerse-full/taccap-g1/*` 5 任务** | `offline_real_data` | `36` 集 | 基础结构/跳变/t0 零接触 **`36/36`** 全通过；但 `tracker_confidence` 全程 `[-1.0]`（`ALL_NEG1=36`），严格 QA 通过 **`0/36`** | 本分支 [`qa_tactile_gate.py`](../../examples/gento/n0_toolkit/qa_tactile_gate.py) 已将全 `-1` 显式标为 `unreported_minus_one` 并**继续拒收**（不放宽阈值、不抬高严格通过率）；缺列则仅跳过置信度门 |

---

## 3. 对后续采集规范（SOP）的直接启示

1. **当前 7.42% (`23/310`) 通过率不是纯机器人物理极限**：大量失败来自合成模板高度（`0.25 m`）与人类绝对起始手姿/桌面偏置不匹配。但在真实采集数据中也确有 **15/310 集双手距离小于 `0.18 m`（最小 `3.6 cm`）** 的物理穿插风险。
2. **下阶段必须先定标再采集/筛查**（详见 [09_CALIBRATION.md](09_CALIBRATION.md)）：采集端应统一头/桌参考系约定（避免 `+X` / `+Z` 前向混用），并在人类操作区明确标定机械臂可达包络与最小手距提示。
