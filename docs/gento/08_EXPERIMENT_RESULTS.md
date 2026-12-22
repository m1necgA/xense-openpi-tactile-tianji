# 08 · 离线与仿真实验实测结果汇总（Experiment Results）

> **SIMULATION / OFFLINE ONLY — HARDWARE NO-GO**
> 完整脱敏 JSON 汇总见 [`docs/gento/results/4090a_offline_ik_summary.json`](results/4090a_offline_ik_summary.json) 与 [`docs/gento/results/4090b_offline_audit_summary.json`](results/4090b_offline_audit_summary.json)。
> 所有结论明确标注状态：**`[confirmed]`（实测证实）**、**`[hypothesis]`（机制推测）**、**`[unknown]`（待现场/真机验证）**，绝不混用不同数据集分母。

## 2026-12-22 · 310 集开发集离线对照

[技术报告](results/2026-12-22/Gento-Retarget-Replay.md) · [逐集明细](results/2026-12-22/episodes.csv) · [候选清单](results/2026-12-22/shortlist.json) · [间距漂移](results/2026-12-22/drift.jsonl)

| 方案 | 几何通过 | 首帧通过 | 完成 IK | 原批次候选 |
|---|---:|---:|---:|---:|
| 独立锚定 fold | 22 | 22 | 10 | 9 |
| 共享中点 shared | 23 | 0 | 0 | 0 |
| 共享位置、姿态重基 axis | 23 | 23 | 12 | 8 |

三行都从同一批 310 集开始。axis 与 fold 重合 8 集，附加固定 Home 检查下 1540 EP13 的 axis 目标有 350 个采样点超距。下文原速模板和早期 23 集缓存是历史对照，不能与本轮合并。

从仓库根目录复核已发布的统计与文件完整性，无需机器人或 GPU。

```bash
cd docs/gento/results/2026-12-22
shasum -a 256 -c SHA256SUMS
python3 verify_summary.py
```


---

## 1. 当前实验通过漏斗与分母隔离图

```mermaid
flowchart TB
    subgraph M["分母 A: Mac 本地 310 集 (synthetic z=0.25m, 0.44m 模板)"]
        M0["310 集 / 86,966 帧 (mirrored-v1)"] --> M1["173 首拒 z &lt; 0.03m<br/>110 首拒位移 &gt; 0.35m<br/>4 首拒手距 &lt; 0.18m"]
        M0 --> M2["23/310 通过 TCP 规划<br/>(26,143 帧 @ 0.25x, 0 硬件提交)"]
    end

    subgraph P["分母 B: 公开 TacVerse block-to-box"]
        P0["11 集 / 13,500 帧"] --> P1["0/11 通过<br/>11/11 首帧触发 &gt;60 deg 门 (68.22-79.76 deg)<br/>confirmed: 源数据 +Z 前向 != +X 前向"]
    end

    subgraph A["分母 C: 4090A taccap-g1-test-261127 (23 集)"]
        A0["23 集 (20D)"] --> A1["Gate1 QA: 22/23 (ep8 跳变 0.1263m 拒收)"]
        A0 --> A2["Gate2/3 (固定基线 q_home, s=0.25):<br/>6 前置拒收, 17/23 进 Pink IK"]
        A2 --> A3["1/17 全程 0 IK 失败 (仅 ep1: 709 帧, 1.75 deg / 1.10 deg)<br/>16/17 含 ik_ok=0 帧 (首次均因 max_iterations=500)"]
    end

    subgraph B["分母 D: 4090B TacVerse-full/taccap-g1 (36 集)"]
        B0["5 任务共 36 集"] --> B1["基础结构/跳变/t0: 36/36<br/>tracker_confidence 全为 -1 (ALL_NEG1=36)<br/>严格 QA 通过: 0/36 (UNREPORTED 拒收)"]
    end
```

---

## 2. 单位、源码与单元测试基线（`unit_test` + `static_review`）

- **`pytest` 回归测试（最新整合树）**：`pytest -q examples/gento/tests examples/gento/n0_toolkit` → **`109 passed`**（涵盖坐标系转换、世界系安全门、`BodyLockReceipt`、N0 元数据 fail-closed、断连重连代次清缓存、混合时间戳、Task Geometry、`audit_joints` 与 3 集真实 ffmpeg 切片）。
- **Dry-run 基线**：`python3 examples/gento/replay.py --run examples/gento/runs/dry-run.yaml` → `backend=MockTianjiBackend(offline_only) dry_run=True submitted=0 frames=17 speed_scale=0.25`。
- **官方核心代码对比**：`src/` 与 `packages/` Git Tree SHA 与官方 `XenseRobotics-AI/xense-openpi@89d8298` 逐字节一致。

---

## 3. Mac 本机 310 集 & 公开 TacVerse 11 集扫描（`offline_real_data`）

1. **Mac 本地 `flip_processed` 8 组（310 集 / 86,966 帧，30 Hz，29D，`tracker_confidence=1.0`）**：
   - **帧对齐** `[confirmed]`：全部 `86,656` 个非末帧严格满足 `action[t] == observation.state[t+1]`；310 个末帧不等。
   - **初始手距分布** `[confirmed]`：P5 = `0.294 m`、P50 = `0.422 m`、P95 = `0.592 m`，`58.1%` 大于 `0.40 m`；`15/310` 集至少有一帧双臂距 `< 0.18 m`（最小 `0.036 m`）。
   - **合成模板过门漏斗** `[confirmed]`：`z=0.25 m`、间距 `0.44 m` 下仅 `23/310` 通过（`0.25x` 生成 `26,143` 计划帧，`0` 硬件命令），173 集因高度 `<0.03 m` 首拒、110 集因位移 `>0.35 m` 首拒、4 集因双臂 `<0.18 m` 首拒。**不能说明真机实际可达率，主因是模板桌面起点偏低** `[hypothesis]`。
   - **Yaw 策略对比** `[confirmed]`：头 `yaw` 过 `23/310`、手 `yaw` 过 `5/310`、共过 `5/310`（最大 TCP 位置差约 `39.24 mm`）。
2. **公开 `TacVerse block-to-box`（11 集 / 13,500 帧）与 4090B `xtac-umi-g1`（19 任务）**：
   - `block-to-box` `11/11` 首帧触发 `>60°` 仰角拒绝（`68.22°–79.76°`）；4090B `xtac-umi-g1` `19/19` 任务跨度 `0.01°–89.78°` 且全部任务均有帧超 `60°`。
   - **轴向实测归因** `[confirmed]`：`block-to-box` 及 `xense-taccap-lerobot` 第 0 帧头矩阵均为 `+Z_col2 ≈ +X_world`、`+X_col0 ≈ -Z_world`（`+Z` 前向），而 `taccap-collector` 为 `+X` 前向（`0.05°–33.47°`）。

---

## 4. 4090A `PinkIKModel` 实测汇总（`sim_cpp`，非动力学）

### 4.1 不同分母与配置差异澄清
| 配置 / 收据 | 输入集数 | 起点与参数 | 关键结果 | 可否等价比较 |
|---|---:|---|---|---|
| 随机 FK/IK 往返（历史） | 40 点（20L+20R） | 随机合法关节采样 | `40/40` 成功（延迟 ~`0.015 ms`） | **不可当作连续轨迹成功** |
| 首轮轨迹对照（历史） | `21/23` 历史命名；`ep1` | 非对称初始设定、`s=0.25` | `ep1` 最大步长左 `2.62°` / 右 `5.24°`（超过 5°） | 与次轮起点及参数不同 |
| 次轮 23 集基线（固定 `q_home`） | 23 集（`taccap-g1-test-261127`） | `q_home=[0, ±0.3, 0, -1.2, 0, ±0.3, 0]`, `yaw=0`, `s=0.25`, `I_4` | `17/23` 进 IK，`1/17` 零 IK 失败；`ep1` 709 帧最大步长 `1.7468° / 1.1016°`；`3/17` `≤5°/步`，`4/17` `≤180°/s` | 本轮全量基准 |

### 4.2 全量 23 集与三组受控单因素消融（经 `audit_joints.py` 4/4 验证通过）
| 配置 (`speed_scale`, `q_home`) | `arm-frames` / `valid diffs` | `ep1` IK 失败 | `ep2 R` 首个/总 IK 失败 | `ep3 L` 首个/总 IK 失败 | `step>5°` / `vel>180°/s` |
|---|---:|---|---|---|---:|
| `cfg_all23_base_s025`（全 23 集） | `32,930` / `209,706` | `0 / 0` | `f493` / `381` (`it=500`, `1.34mm`) | `f580` / `234` (`it=500`, `1.10mm`) | `32` / `19` (`limit=0`) |
| `cfg_ablation_ep1_2_3_base_s025` | `6,206` / `39,067` | `0 / 0` | `f493` / `381` | `f580` / `234` | `3` / `1` |
| `cfg_ablation_ep1_2_3_qhome_alt_s025`（`j1: 0→±0.3`） | `6,206` / `41,027` | `0 / 0` | **`f508` / `100`** (`0.18mm`) | `f578` / `237` (`0.20mm`) | **`0` / `0`** |
| `cfg_ablation_ep1_2_3_base_s015`（`s: 0.25→0.15`） | `10,340` / `65,114` | `0 / 0` | `f821` / `636` (`0.72mm`) | `f966` / `391` (`0.45mm`) | **`0` / `0`** |

- **`[confirmed]` 机制证据**：全部 16 个失败集首个失败均因 `max_iterations=500` 未收敛，且降速 `0.25→0.15` 时 `ep2 R` 与 `ep3 L` 在相同归一化轨迹位置失败（`493×0.25≈821×0.15`、`580×0.25≈966×0.15`），证明仅靠降速不能解决可达/奇异问题。

### 4.3 两因素交叉（414 配置）与样条/容差对照（`experimental/`, `sim_cpp`）
- **J4 目标锚点 vs 6 种子**（模拟基座 `y=±0.22 m`、`s=0.20`、`tool_kine=0`）：`J4 = -1.2 / -1.6 / -1.7` 正裕度完成集分别为 **`1/23` → `10/23` → `12/23`**；各目标锚点下 6 组局部种子（`±0.02..0.25 rad`）结果完全一致；`J4=-1.7` 下 `EP4/13/18` 最早贴限位均为左臂 `J6`，`EP6 R` 于 `f287` 首次失败。
- **插值与容差（12 正裕度集，300 Hz）**：反馈式分段线性峰值加速度 `19,497°/s²`（均在段首 `tick 0`）→ 固定路点线性 `17,954°/s²` → `CubicSpline+RotationSpline` `6,666°/s²` → 收紧 10× 容差 **`4,056°/s²`**（但对原始反馈插值收紧容差反而升至 `21,083°/s²`）。

---

## 5. 4090B 厂商 SDK `00040701` 与 TacVerse 实测汇总（`offline_vendor_so` + `offline_real_data`）

1. **SDK `00040701` 纯静态审计** `[confirmed]`：`ldd libGentoSDKPY.so` 仅依赖 `libm.so.6`、`libc.so.6`、`ld-linux-x86-64.so.2`，**未链接 `libMarvinSDK.so`**，目录内无 `FxRobot.h`，**不支持无控制器的闭环仿真**。
2. **18 组双臂合成 FK/IK 一致性** `[confirmed]`：`18/18` 通过，Pink vs 厂商 FK 最大位置差 `0.003846 mm`、最大姿态差 `0.001251°`。
3. **23 集连续轨迹厂商 SDK 对照（`J4=-1.7`, 模拟基座 `±0.22 m`）** `[confirmed]`：
   - 30 Hz 原路点 / 300 Hz 10-tick：`10/23` 过步长与单轴裕度门，`0/23` 过默认加速度门；
   - 300 Hz 40-tick（总时长 ×4，等价 `0.05×` 实速）：`11/23` 过单轴门、**`8/23`** 过默认加速度门（`EP1/3/11/14/15/17/20/21`；如 `EP1` 35,440 ticks 峰值 `394.43°/s²`、比值 `0.797`）。其余失败：`EP6`（`-1010` 奇异/不可达，`f287`）、`EP4`（最小裕度 `-0.00238°`）、`EP18/19/22`（`-1011` 关节越限，待复算 `BD67` 耦合限位）、`EP12/13/16`（加速度比 `1.121 / 1.749 / 2.728`）。
4. **TacVerse 5 任务 36 集独立复核** `[confirmed]`：基础结构/t0/跳变 `36/36` 通过，`ALL_NEG1=36` 保持 `UNREPORTED` 与严格 QA `0/36`。

---

## 6. 明确标记 BLOCKED（未跑通或缺失）项

| 项目 | 当前状态 | 缺失证据 / 阻断原因 |
|---|---|---|
| `NativeTianjiController(simulate=True)` | **BLOCKED** | 私有子模块/头文件缺失，当前 `simulate` 仅为前 3 关节占位测试，无真实运动学/伺服环 |
| N0-VTLA 真权重前向与开环误差 | **BLOCKED / 未完成** | 客户端与数据变换合同已在单元测试和本地干跑闭环，但 A800 真实权重预测开环轨迹误差统计尚未完成验收 |
| `BD67` J6/J7 耦合限位公式独立复算 | **Pending / `unknown`** | 已知存在四象限配置参数，尚未在离线安全门中完成网格比对 |
| 现场外参、桌面、夹爪 `tool_kine` 与真实硬件 | **HARDWARE NO-GO** | 未到现场测量与校准 |
