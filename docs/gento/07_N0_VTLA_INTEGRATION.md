# 07 · N0-VTLA 训练适配与在线推理协议（N0-VTLA Integration）

> **核心代码**：[`examples/gento/n0_toolkit/`](../../examples/gento/n0_toolkit/README.md)（含 `xense_umi_to_n0_adapter.py`、`qa_tactile_gate.py`、`gento_n0_client.py`、`gento_replay.py`）
> **RTC 硬约束**：见 [docs/RTC_NOTES.md](../RTC_NOTES.md)（PyTorch 环境下**严格禁用 RTC**）。

---

## 1. 训练数据适配与策略推理闭环图

```mermaid
flowchart LR
    subgraph Train["离线数据适配与 QA 门控"]
        D1["XTac-UMI / TacVerse LeRobot v3<br/>(rot90 视触觉 + 29D state/action)"]
        D2["qa_tactile_gate.py<br/>t0 零接触 / 跳变 / tracker_confidence 分类<br/>(ALL_NEG1 -> UNREPORTED, 严格 QA 拒收)"]
        D3["xense_umi_to_n0_adapter.py<br/>CLI 默认保持 mirrored-v1<br/>按集视频 from_timestamp 切片检验"]
        D4["A800 N0-VTLA 训练域<br/>RelRotDeltaActions / RelRotAbsoluteActions<br/>image_mask + tactile baseline diff"]
    end

    subgraph Infer["推理部署与客户端契约保护"]
        S["N0 WebSocket Policy Server<br/>必须声明 actions_are_absolute (strict bool)<br/>& tactile_baseline_owner"]
        C["GentoN0Client (gento_n0_client.py)<br/>TactileBaselineLatch + HWC 校验<br/>断连/重连代次检测 -> 清空旧队列"]
        U["仅在服务端输出 RelRot 且未还原时<br/>执行 restore_relrot_chunk (防重复复合!)"]
        R["SafetyGates + GentoReplay<br/>dry_run=True 默认, rtc_enabled=False 强制"]
    end

    D1 --> D2 --> D3 --> D4
    S <-->|"WebSocket (No RTC)"| C
    C --> U --> R
```

---

## 2. 六大关键契约与防坑边界

### 2.1 29D 数据与 `RelRot` 单端还原（防重复复合 P0）
- 29D 状态/动作契约与 UMI 对齐：前 20 维为双臂 `pose9 + gripper`，`[20:29]` 为头部 `pose9`。
- `n0vtla_world_relrot` 仅对双臂位置做世界系平移差、对旋转做左乘相对旋转 $R_{\text{rel}} = R_a R_s^\top$（参考实现仅处理手臂 `[0:20]`，头部不随手臂盲目做相对叠加）。
- **防重复复合铁律**：若训练服务端已经使用 `RelRotAbsoluteActions` 把动作从相对量还原为绝对量，客户端再还原一次会导致位姿严重错误。因此 [`validate_n0_server_metadata()`](../../examples/gento/n0_toolkit/gento_n0_client.py#L225) 强制要求服务端 metadata 显式包含严格布尔类型 `actions_are_absolute` 及合法 `tactile_baseline_owner`：
  - 缺少字段、`None`、或 `"false"` / `0` / `[]` 等非布尔类型一律 fail-closed 拒绝；
  - 客户端预期与服务端合同冲突直接中断。

### 2.2 `GentoN0Client` 重连代次检查与动作队列清空
- 默认动作分块执行长度为 $K=8$（`ActionChunkExecutor`）。若仅在队列空（`needs_chunk`）时校验服务端 metadata，则网络断线重连且服务端切换了绝对/相对合同时，客户端仍会把旧队列中剩余的 7 条缓存动作错误下发。
- 修复方案（已在 [`GentoN0Client.step()`](../../examples/gento/n0_toolkit/gento_n0_client.py#L517) 落地与测试）：**每次动作出队前先核对连接代次**；一旦发生重连，立即清空旧动作队列与混合状态并强制重新验证 metadata，验证失败前严禁消费任何动作。

### 2.3 触觉输入与 `TactileBaselineLatch`
- 官方 `xense-taccap-lerobot`（`v0.1.6`）已修复传感器读图 `rot90(k=-1)` 方向。
- [`TactileBaselineLatch`](../../examples/gento/n0_toolkit/gento_n0_client.py#L59-L95) 在每集 `start(unloaded_tactile_frames)` 阶段锁存 4 路空载基准图（`left_tactile_left`、`left_tactile_right`、`right_tactile_left`、`right_tactile_right`），要求严格 `HWC` 形状与有限范围校验，并与服务端协商唯一的 `tactile_baseline_owner`（防止服务端与客户端双重减基准图）。
- 四路缺失视触觉帧由 `image_mask` 显式置 `False`；**严禁以“方向无关差值”为由跳过手腕与指尖传感器序列号/左右手配对校验**。

### 2.4 TacVerse QA 的缺失值分类合同
- 在 [`qa_tactile_gate.py`](../../examples/gento/n0_toolkit/qa_tactile_gate.py#L336) 中严格区分以下状态：
  - `valid`：全部有限且 $\ge 0.5$；
  - `unreported_minus_one`：全程双路严格均为 `-1.0`（列在 `unreported_tracker_episode_indices`，**严格 QA 仍保持拒收 `passed=False`**，不按通过率虚增汇报）；
  - `invalid`：存在混合负值、真实低置信度（`< 0.5`）或 `NaN/Inf`；
  - `absent`：整列缺失时仅跳过置信度检查，其余跳变/t0/视频检查照常严格执行（且派生 `marker_move` 叠加图不再混入基线触觉帧检查，分片视频按精确 `(chunk_index, file_index)` 查找，禁止跨文件替补）。

### 2.5 PyTorch 环境下禁止开启客户端 RTC
- 上游 `89d8298` 中 `WebsocketClientPolicy` 无条件发送 `execution_horizon` 参数，而 PyTorch `pi0_pytorch.py` 的采样函数并不接收该参数，会必然触发 `TypeError`。因此 `gento_n0_client.py` 与 `gento_replay.py` 硬性拦截 `rtc_enabled=True`。

### 2.6 当前 N0 真权重验证边界（`BLOCKED`）
- 本分支全部适配器与客户端对抗回归均已通过本地 Mock/合成与真数据集切片校验；**A800 上 11,807-ep Stage-2 权重（`149591`）的真权重前向与开环位姿误差统计尚未在当前统一入口运行完毕，标注为 `BLOCKED / Pending model_forward`**。
