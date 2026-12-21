# 基于原 Hengdong 仓库的改造说明（对齐 Xense 官方与 N0-VTLA）

本分支 `feat/align-xense-official-gento` 基于 `HengdongTech/xense-openpi-tactile-tianji@8c287ec` 构建。

- **未改动任何官方核心代码**：`src/` 与 `packages/` 与官方 `XenseRobotics-AI/xense-openpi@89d8298` 逐字节一致。
- **全部以 Xense 官方最新 5 仓为唯一真相源**：
  - `XenseRobotics-AI/xense-openpi`（`main@89d8298` 含 PR #29、`feat/xtac-umi-relative-pose@a83b79d`）
  - `XenseRobotics-AI/libpytianji`（`main@16cd626`）
  - `XenseRobotics-AI/xense-taccap-lerobot`（`main@28b1070`，含 v0.1.6 `rot90` 视触觉旋转修复）
  - `XenseRobotics-AI/lerobot-xense`（`main@4b33cc4`，`xensesdk 2.3.3`）
- **真机状态**：`SIMULATION / OFFLINE ONLY — REAL HARDWARE NO-GO`（完成第 5 节现场标定与 `libpytianji` `simulate=True` 仿真门前禁止上真机）。

---

## 一、核心改造总览（原 Hengdong 问题 → 本次改造）

| 模块 | 原 Hengdong 仓库（`8c287ec`）问题 | 本次改造内容与文件落点 |
|---|---|---|
| **1. 坐标系与 UMI→Gento 数学映射** | `UMI到Gento全身逆解流程.md` 使用 6-DoF `inv(T_head0) @ T_hand`（起手低头 30° 会把重力面拧斜 30°）与 `461 mm / 起点手距` 比例缩放（起手 0.30 m 放大 1.54×）；未区分 Flexiv 专属矩阵 `C` 与 Gento 工具轴；混用录制 TCP 指尖 `+X` 与 URDF `+Z` | 新增 `examples/gento/tianji_frames.py`：<br>• 严格按官方按列 rot6d + Gram-Schmidt；<br>• 官方 1:1 米制每手第 0 帧锚定 rebase + 纯水平偏航 $R_z(-\psi_0)$（加 60° 仰角保护）；<br>• 显式拒绝 6-DoF 头求逆与距离缩放；<br>• 明确 `FLEXIV_FORWARD04_C` 仅属 Flexiv forward-04，新增 `GentoCalib`（`T_W_base` / `tool_kine` / `T_W_headcam`）与 `sdk_to_world` / `world_to_sdk` / `head0_from_camera`；<br>• 严格隔离 `PinkPose`（米、4×4 行主序）与 `PinkToolKine`（毫米 + 度）。 |
| **2. 世界系安全门与定时 Replay** | 原仓缺少 `examples/gento/replay.py`；原 `examples/gento/main.py` 默认直接驱动真机、单步 0.12 rad @ 200 Hz ≈ 24 rad/s（官方 7.6 倍）、无 NaN/限位门、夹爪缺测填 0（闭合）；官方 `libpytianji` 内置 `interArmDistanceSafe` 直接在各自臂局部 SDK 系比较平移（物理上无意义） | 新增 `examples/gento/safety_gates.py`、`replay_agent.py`、`replay.py`、`recipes/tianji-marvin.template.yaml`、`runs/{dry-run,replay}.yaml`：<br>• 默认 `dry_run=true`、`execute=false`、`speed_scale=0.25`；<br>• 所有安全门（桌面 `z ≥ table_z + 0.03 m`、AABB、双臂间距 `≥ 0.18 m`、20 mm 跟踪误差、NaN/Inf、看门狗）统一迁至**躯干重力世界系 `W`**，并强制关闭 `libpytianji` 内置局部系双臂/工作空间检查；<br>• 按 `1/fps` 严格定时节拍下发 + SLERP 姿态重采样 + 每拍 `get_state()` 实时校验；<br>• `LibpytianjiAdapter` 默认拒绝真机连接。 |
| **3. 身体锁死与防双主站冲突** | 原 `examples/gento/main.py` 走 ROS 2 `/tj`（`marvin_msgs`）21 维关节，启动阶段升降 2 m/s 冲向预设姿态；若与 `libpytianji` 同开会争夺 Marvin 手臂控制权 | 新增 `examples/gento/body_lock.py`：<br>• 升降/腰/头严格按 `joint_state.name` 读取（禁止按下标读）；<br>• 慢速规划（升降 `≤ 0.02 m/s`、转动 `≤ 0.10 rad/s`）；<br>• 校验到位误差（`≤ 2 mm / 0.5°`）、硬拦截活跃 ROS 手臂发布者（防双主站），落盘 JSON 收据后再移交 `libpytianji`。 |
| **4. 旧脚本安全防护** | `examples/gento/main.py` 与 `scripts/gento_serve_policy.py` 含硬编码内网/私有路径与不存在的 `pi05_gento_finetune` 配置 | 保留旧文件以便追溯，但在两处入口顶部补加明确弃用与防误用拦截说明（推荐推理统一走官方 `scripts/serve_policy.py`）。 |
| **5. N0-VTLA 数据适配、LeRobot v3 质检与推理客户端** | 原仓无官方 `taccap v0.1.6+` 到 `N0-VTLA (xtac_umi_g1_29d)` 的离线适配器、LeRobot v3 多集单视频切片工具及防双重复合客户端 | 新增 `examples/gento/n0_toolkit/`（含 `xense_umi_to_n0_adapter.py`、`qa_tactile_gate.py`、`gento_n0_client.py`、`gento_replay.py`、`gento_safety_gates.py`、`gento_umi_frame_bridge.py`）：<br>• 兼容官方 `xense-taccap-lerobot v0.1.6+`（`info.json` 缺 `tcp_frame_convention` 时要求 `--source-tcp-convention` 显式声明，不再误拒）；<br>• 支持 A800 `N0-VTLA` `mirrored-v1 -> same-axes`（左臂 `r4..r6` 取反一次且幂等）与真实 `tasks` 保留；<br>• 修复 LeRobot v3 多集共用单 `.mp4` 的按集 `from_timestamp` `t=0` 触觉质检与 `ffmpeg trim+concat` 切片重编码；<br>• 修复 `GSPS01...m/s` 序列号后缀解析；<br>• 客户端元数据守卫：服务端 `actions_are_absolute=True` 时硬拦截二次 `RelRotAbsoluteActions` 复合、拦截服务端/客户端双重触觉锁存、硬禁用 PyTorch 必炸的 RTC 客户端与 `--record`，补齐多集 `TactileBaselineLatch.reset()` 与 29D 虚拟 Head-0 分布门。 |
| **6. 11 篇历史文档纠偏与归档标注** | 多篇文档停留在旧提交（`50c8196` / `bdfbd4f` / `644fa4da`），存在 6-DoF 锚点、461 mm 缩放、触觉分辨率误写（640×480 vs 实盘 400×700）、LeRobot v2.1、已删 `XtacUmiRelativeActions`、BiFlexiv 默认频率误写（20 Hz vs 实码 30 Hz）以及 4 份重叠过时的 `rtc*.md` | 重写/修订：`docs/umi_retargeting/{UMI到Gento全身逆解流程.md, TacCap-LeRobot-TCP-state-action-zh.md, coordinates.md, XTac-UMI-Description.md}`、`examples/gento/README.md`、`inference.md`、`tactile-sensors.md`、`force-resultant.md`、`ftp1.md`；将 4 份过时重叠的 `rtc*.md` 合并为唯一权威 [`docs/RTC_NOTES.md`](docs/RTC_NOTES.md)；在 `change-readme.md`、`stage1-loader-changes.md`、`diff-vs-openpi.md` 顶部补充归档说明。 |
| **7. 单一真相源去重与 PR #1 两轮红队审阅修复（P0）** | `examples/gento/` 与 `examples/gento/n0_toolkit/` 曾各自复制坐标变换、安全门与离线后端；CLI `--target-tcp-convention` 曾默认 `same-axes`；服务端元数据/执行配置/`body_lock` 收据曾存在字符串布尔（`"false"`/`0`/`[]`）误放行、`GentoN0Client.step()` 可绕过元数据校验、`check_watchdog()` 接受未来时间戳、缺少关节步长/速度执行门以及 LeRobot 重复/缺帧检查 | 将 `examples/gento/{tianji_frames.py,safety_gates.py,replay.py}` 确立为唯一真相源并净删 2,035 行重复/过时文档；CLI 默认改回 `mirrored-v1`；`validate_n0_server_metadata()`、`SafetyConfig`、`verify_body_lock_receipt()` 全部改为严格 `isinstance(..., bool)` 类型检查并补齐时间戳/会话/目标姿态绑定与重连复验；`GentoN0Client.step()` 首次推理及重连前强制元数据校验；`check_watchdog()` 拒绝负延迟未来时间戳；新增 `check_joint_step()`（`5°` 步长 + `180°/s` 速度门）与 LeRobot 重复/缺帧/非单调检查；修复 WebSocket 101 粘包吞字节问题（**95/95 项单测通过**）。 |

---

## 二、提交记录（相对 `origin/main@8c287ec`）

1. `1208608` — 对齐天机 Gento 官方数学契约、安全门骨架、28 项单测及 11 篇文档纠偏。
2. `fe4f777` — 修复红队审阅挑出的全部 P0：世界系 `W` 安全门、严格定时 Replay、禁用有缺陷的 `libpytianji` 内置局部系检查、新增 `body_lock.py` 与反例回归测试。
3. `b77cf9b` — 合入 `examples/gento/n0_toolkit/`（官方 `taccap v0.1.6+` 与 `N0-VTLA` 适配器、LeRobot v3 多集切片 QA、防双重复合客户端及 56 项单测）。
4. `4d09a67` — 新增 `CHANGES_VS_HENGDONG.md` 改造说明文档。
5. `9b51a75` — P0 收口：单一真相源去重、4 份过时 `rtc*.md` 合并为 `docs/RTC_NOTES.md`、`diff-vs-openpi.md` 归档标注（净删 2,035 行）。
6. `f9870bf` — 修复 `WebsocketPolicyClient.connect()` 在 HTTP 101 握手后丢弃同包残留 TCP 字节的隐患（连续 5/5 压测通过）。
7. `dd8440f` — 第一轮 PR #1 审阅修复（CLI 默认 `mirrored-v1`、服务端元数据缺失拦截、`replay.py` 接入 `body_lock` 收据 + LeRobot v3 `--dataset-dir` + `time.monotonic` 默认时钟、圆周角偏航平均与回归测试）。
8. `042acd2` — 补充 4090A/4090B 离线实测进展文档。
9. **本轮红队 P0-1..P0-5 安全收口提交** — 修复全部 5 类可复现误放行：N0 合同严格布尔校验 + `GentoN0Client.step()` 推理前/重连后强制元数据校验；`body_lock` 收据严格布尔/必填发布者列表/时效/会话/审批姿态绑定；`SafetyConfig` 严格布尔与有限范围校验；`check_watchdog()` 拒绝未来时间戳与采样时序修复；新增 `check_joint_step()` 关节步长/速度门与 LeRobot 重复/缺帧校验；统一 `runs/replay.yaml` 离线候选参数口径并新增对抗回归测试（**95/95 项通过**）。

---

## 三、最新验证进展（截至 2026-12-21，按证据层级分列）

### 3.1 单元测试与远端净检出复验（证据层级：`unit_test` + `offline_ffmpeg`）

```bash
pytest -q examples/gento/tests       # 36 passed
pytest -q examples/gento/n0_toolkit  # 59 passed (含真实 ffmpeg 3-集单视频切片/重编码 + 红队对抗回归)
python3 examples/gento/replay.py --run examples/gento/runs/dry-run.yaml
# backend=MockTianjiBackend(offline_only) dry_run=True submitted=0 frames=17 speed_scale=0.25
python3 examples/gento/replay.py --run examples/gento/runs/dry-run.yaml \
  --dataset-dir <real_taccap_lerobot_v3_dir> --episode-index 1 --yaw-rad 0.0
# backend=MockTianjiBackend(offline_only) dry_run=True submitted=0 frames=709 speed_scale=0.25
```

合计 **95 / 95 项全部通过**（本机 macOS 与远端 Linux 4090A 净检出均全绿）。

### 3.2 Linux GPU 机位（RTX 4090A / 4090B）离线/仿真门禁实测（P1）

| 门禁 | 证据层级 | 实测结果 | 真实边界（未完成前严格 NO-GO） |
|---|---|---|---|
| **Gate 1：真数据质检与 Replay** | `offline_real_data` | • 4090A（23 集 / 5,663 帧 `taccap-g1-test-261127`）：`qa_tactile_gate.py` **22/23 通过（95.65%）**，准确捕获第 8 集左臂 **126.3 mm** 跳变；多集单 `.mp4` 4 路 `400×700` 触觉按集切片正常（`diff_mean 0.37–0.44`）；世界系干跑 **21/23 通过**。<br>• 4090B（5 个官方 `TacVerse-full/taccap-g1/*` 任务共 36 集逐集归因，收据 `tacverse_5task_qa_attribution.json`）：**36/36 集**的有限值、位姿跳变、`t=0` 触觉门全部通过（`diff_mean 0.005–0.017`），全部 36 集仅因 `observation.tracker_confidence` 全程为录制端未填充哨兵值 **`-1.0`** 而被当前 `>=0.5` 阈值拒收（并非视频切片或触觉故障）。 | 20D 无头位姿实采中双夹爪自然内指约 114°，CLI 需显式传 `--yaw-rad` 或使用 29D 头位姿数据；对 `-1.0` 哨兵需后续单立显式策略，不静默放宽阈值。 |
| **Gate 2：官方 C++ `PinkIKModel` 全量 23 集关节门审计** | `sim_libpytianji_cpp_pink_ik` | 原生编译官方 `libpytianji@16cd626/src/pink_ik.cpp`（Pinocchio 4.1.0）：<br>• `PinkToolKine` C++ FK vs Python `tool_kine_to_matrix`：位置误差 **`1.57e-16 m`**、姿态误差 **`4.0e-6°`**；随机 FK→IK **40/40 收敛**（`0.099 mm`, `0.015 ms`）。<br>• 镜像安全 `q_home` 下第 1 集速度扫描（0/0 IK 失败，关节限位裕度 `39.2°/27.9°`）：`1.0×` `6.86°/4.36°` → `0.25×` `1.75°/1.10°` → `0.20×` `1.40°/0.88°` → `0.15×` `1.05°/0.66°`。<br>• 全量 23 集扫描（收据 `gate2_21ep_joint_gate_audit.json`，17/23 通过世界系 TCP 门）：在未标定 `q_home` 下仅 `1/17` 集全程零 IK 失败，即使降速到 `0.10×` 最差关节步长仍达 `9.64° (L) / 6.61° (R)`（触及关节限位）。 | **实证表明单靠笛卡尔 TCP 步长门与标量 `speed_scale` 无法保证全任务关节安全**；`runs/replay.yaml` 中 `0.20` 仅为离线待验证候选参数，上机前必须接入 IK 后关节步长/速度/限位门及现场标定 `q_home`。`XenseRobotics-AI/tianji_arm` 为私有子模块，`NativeTianjiController(simulate=True)` 尚无法开源编译。 |
| **Gate 3：A800 现行 `N0-VTLA` 代码契约** | `offline_n0vtla_real_code_and_data` | 在 RTX 4090（`torch 2.10.0+cu128`）上实跑 A800 现行 `N0-VTLA` 代码 + `149591/assets/xtac_umi_g1_29d/norm_stats.json` + 真实 29D `test_oring_b` 第 0 集（1,721 帧）：<br>• `n0vtla_world_relrot` / `compose` vs 现行 `n0vtla.transforms.RelRotDeltaActions` / `RelRotAbsoluteActions`（含左臂 `[0:9]`、右臂 `[10:19]`、头部 `[20:29]`）：最大相对误差 **`2.98e-8`**、最大还原误差 **`3.49e-8`**。<br>• `VTLA_ASSET_ID=xtac_umi_g1_29d` 服务端输出链实测确认为 **`['RelRotAbsoluteActions']`**（输出已为绝对位姿）。<br>• `gento_n0_client` `RGB_KEYS` + `TactileBaselineLatch.stack()` `(2, H, W, 3)` 输入真实 `CanonicalTactileInputs`：**11/11 活跃通道 `image_mask == True`**（单帧 `(H,W,3)` 实测会静默将 4 路 `.baseline` 置 `False`）。 | `149591/model.safetensors`（7.7 GiB）暂未通过高速通道拷入 4090A，完整真权重开环推理预测误差待权重到位后补跑。 |

---

## 四、四大核心问题当前状态总结

1. **6-DoF 绝对位姿**：已废除 6-DoF `inv(T_head0)`，统一纯水平偏航 Head-0（保重力 Z 轴）+ 按列 rot6d；CLI 默认保持 `mirrored-v1`；剩余仅现场标定 `T_W_headcam` 与 `table_z_m`。
2. **相对位姿**：与 A800 现行 `N0-VTLA` `RelRotDeltaActions` / `RelRotAbsoluteActions` 实测误差 `3e-8`；确认服务端已输出绝对位姿；客户端元数据默认 fail-closed 拦截双重复合与双重触觉锁存；剩余仅真权重前向开环误差实测。
3. **Replay 链路**：已接入 `body_lock` 收据强校验、`--dataset-dir` LeRobot v3 加载、`time.monotonic` 时钟、圆周角偏航、世界系五道安全门与 C++ `PinkIKModel` 实测；剩余仅 `tianji_arm`（或 `libGentoSDK.so`）驱动闭环与现场参数。
4. **千觉 → 天机 Gento 位姿映射**：已废除 461 mm 缩放与 Flexiv 矩阵 `C` 混用，`PinkToolKine` C++ vs Python FK 机器精度对齐；剩余仅现场实物标定。

---

## 五、上真机前必须完成的 5 项现场标定与闭环门（未完成前严格 NO-GO）

1. **从夹爪 `tool_kine` 实物测量**：裁决 `XTac-UMI-Description`（主从 0.1 mm 对齐、主 `base_link` `0.1894217 m` vs 从法兰 `0.2009217 m`）与 `ee_transform.py`（从爪外伸 21 mm + 轴翻转）冲突，直接将 TCP 标定到从夹爪闭合指尖中心与目标 UMI 轴向。
2. **锁定身体下的外参标定**：实测重力对齐躯干系下的 `T_W_base['left'/'right']`、`T_W_headcam` 与桌面高度 `table_z_m`（替代模板中的单位阵占位值）。
3. **双主站与重力补偿确认**：实机确认 `/tj` 是否能只锁身体不占手臂通道，以及 Marvin `ccs_m6_40.MvKDCfg` 重力补偿对应的腰俯仰锁角。
4. **相机与触觉实物方向核验**：实测腕相机出图朝向（0° 或 180°）、4 路触觉按压手指映射、`xensesdk 2.3.3` 扫描序列号是否带 `m/s` 后缀。
5. **私有驱动仿真与真权重开环门**：接入授权 `tianji_arm`（或 `libGentoSDK.so`）完成 `NativeTianjiController(simulate=True)`（hold / 0.5 s 超时 / estop / 5° 跳变门），并用 `149591` 真实权重完成离线开环推理误差比对。
