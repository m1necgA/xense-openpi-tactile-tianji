# 推理部署说明

本文说明如何部署本仓库的 π₀ / π₀.₅ 策略，覆盖 BiARX5、BiFlexiv Rizon4 RT 的推理服务端与客户端；**Gento 真机仍处于 NO-GO 状态**（旧 21 维 `examples/gento/main.py` 已冻结禁跑，当前仅允许使用 `examples/gento/replay.py` 进行离线 `dry_run=true` 与仿真验证）。命令和参数取自当前代码（`scripts/serve_policy.py`、`examples/*/README.md`）。

## 整体结构

推理分两端，中间走 WebSocket：

```
GPU 机器                                   机器人控制机
scripts/serve_policy.py  <── WebSocket ──>  examples/<robot>/main.py
（加载 checkpoint，0.0.0.0:8000）            （读传感器、发 observation、执行 action）
```

- 服务端：`scripts/serve_policy.py` 加载训练配置和 checkpoint，用 `WebsocketPolicyServer` 监听 `0.0.0.0:<port>`，默认端口 8000。CLI 是本仓库官方入口 `policy:checkpoint --policy.config --policy.dir`。
- 客户端：每台机器人一个 `examples/<robot>/main.py`，通过 `packages/xense-client` 里的 `WebsocketClientPolicy` 连接服务端，再用 `ActionChunkBroker`（普通分块执行）或 `RTCActionChunkBroker`（实时修正）消费动作块。

## 1. 启动策略服务端（GPU 机器）

```bash
cd ~/xense-openpi-tactile-tianji
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=<配置名> \
    --policy.dir=<checkpoint 目录>
```

- `<配置名>` 就是 YAML 文件名（不带 `.yaml`）。查找顺序：先找 `configs/<name>.yaml`（本机私有，gitignore），再找 `configs/_examples/<name>.yaml`，最后找 Python 里生成的配置。
- `<checkpoint 目录>` 指到具体步数，例如 `checkpoints/<config>/<exp>/29999`。目录里要有 `params/` 和 `assets/`（归一化统计量），推理时按训练配置做输入输出变换。
- 其他参数：
  - `--port 8000`：服务端口。
  - `--default_prompt "..."`：observation 里没带 `prompt` 时用这个。
  - `--record`：把每次推理的输入输出写到 `policy_records/`，排查问题用。

注意：`--env BI_ARX5` 虽然在 `EnvMode` 里，但 `DEFAULT_CHECKPOINT` 没有给它配默认 checkpoint，直接用 `--env BI_ARX5` 会报 `Unsupported environment mode`。BiARX5 也要用 `policy:checkpoint` 的写法。

启动后日志会打印主机名和 IP；客户端的 host 填这台机器在对应网口上的 IP。

## 2. BiARX5（双臂 ARX5，14 维关节）

### 前置条件

- 在 `lerobot-xense` 或带 `lerobot` BiARX5 集成的环境里运行，并安装客户端包：
  ```bash
  pip install -r examples/bi_arx5_real/requirements.txt
  pip install -e packages/xense-client
  ```
- CAN 总线（每次开机后执行）：
  ```bash
  sudo ip link set can1 type can bitrate 1000000
  sudo ip link set can3 type can bitrate 1000000
  sudo ip link set up can1
  sudo ip link set up can3
  ```

### 服务端配置

BiARX5 的数据配置是 `LeRobotAlohaDataConfig`。现有示例：`configs/_examples/tie_shoes_50_episodes_no_adjust_training_time_rtc_0426_h100.yaml`（训练时开了 RTC）。

### 客户端

```bash
python -m examples.bi_arx5_real.main \
    --host <GPU_IP> --port 8000 \
    --left_arm_port=can1 \
    --right_arm_port=can3 \
    --action_horizon=25 \
    --use_multithreading=true
```

常用参数（默认值见 `examples/bi_arx5_real/main.py` 的 `Args`）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host` / `--port` | `0.0.0.0` / `8000` | 策略服务端地址 |
| `--action_horizon` | `30` | 每个动作块执行多少步（`ActionChunkBroker`） |
| `--runtime_hz` | `30` | 控制循环频率 |
| `--controller_dt` | `0.002` | 底层控制器周期（500 Hz） |
| `--dry_run` | `False` | 只打印动作，不动机器 |
| `--rtc_enabled` | `False` | 改用 `RTCActionChunkBroker` |
| `--action_queue_size_to_get_new_actions` | `20` | RTC：队列剩多少步时请求新块 |
| `--execution_horizon` | `30` | RTC：每块执行步数 |
| `--blend_steps` | `5` | RTC：新旧块交接时混合的步数 |
| `--record` | `False` | 推理同时录 LeRobot 数据集 |
| `--record_repo_id` / `--record_root` / `--task` | — | 录制数据集的名字、保存位置、任务描述 |

首次上机先跑 `--dry_run`，确认动作数值合理后再真跑。录制数据可以用 `lerobot2mcap convert` 转成 MCAP，在 Foxglove 里检查。

## 3. BiFlexiv Rizon4 RT（双臂 Flexiv，20 维 TCP + 夹爪）

### 网络

机器人 FastDDS（1 kHz）和策略推理要走两根物理网线，否则大块图像会挤占控制链路，导致 RT 循环卡顿：

| 网口 | IP | 连接 |
|---|---|---|
| 主板网口 | DHCP（192.168.142.x） | 路由器，接两台 Flexiv |
| USB-C 网卡 | `10.142.1.2/24` | 网线直连 GPU 机器（`10.142.1.1/24`） |

```bash
# 控制机
sudo ip addr add 10.142.1.2/24 dev <usb 网卡名>
# GPU 机器
sudo ip addr add 10.142.1.1/24 dev <网卡名>
ping 10.142.1.1
```

### 服务端配置

数据配置是 `LeRobotBiFlexivDataConfig`。示例有很多，如 `pi05_base_bi_flexiv_pack_6_cosmetic_bottles_lora`，以及文件名带 `rtc` 的训练时 RTC 版本，都在 `configs/_examples/` 下。

### 客户端

`--args.robot-recipe` 必填，对应 `recipes/` 下的台架配置（也可以给一个 YAML 路径）。

```bash
mamba run -n lerobot-xense python -m examples.bi_flexiv_rizon4_rt.main \
    --args.robot-recipe forward-05 \
    --args.host 10.142.1.1 \
    --args.port 8000
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--args.robot-recipe` | 必填 | 台架 recipe 名或路径 |
| `--args.host` / `--args.port` | `localhost` / `8000` | 策略服务端地址 |
| `--args.runtime-hz` | `30.0` | 推理/执行频率，以当前 `examples/bi_flexiv_rizon4_rt/main.py` 为准 |
| `--args.action-horizon` | `50` | 每个动作块的步数 |
| `--args.stiffness-ratio` | `0.2` | 笛卡尔刚度（0–1），首次上机建议 `0.1` |
| `--args.inner-control-hz` | `1000` | 1 kHz RT 循环多久取一次新指令 |
| `--args.interpolate-cmds` | `True` | 指令之间线性插值 |
| `--args.dry-run` | `False` | 只打印动作 |
| `--args.rtc-enabled` | `False` | 开 RTC，配合下面三个参数 |
| `--args.pico4-intervention` | `False` | Pico4 VR 人工接管（两侧握把同时按住接管，松开交还） |

RTC 示例：

```bash
mamba run -n lerobot-xense python -m examples.bi_flexiv_rizon4_rt.main \
    --args.robot-recipe forward-05 \
    --args.host 10.142.1.1 --args.port 8000 \
    --args.rtc-enabled \
    --args.action-queue-size-to-get-new-actions 40 \
    --args.execution-horizon 50 \
    --args.blend-steps 3
```

`--args.pico4-intervention` 和 `--args.rtc-enabled` 不能同时开，程序启动时会直接拒绝。

## 4. Gento / 天机（不可运行）

本节旧命令会默认真机动臂，或去加载本仓不存在的配置。两条入口已冻结：

- `examples/gento/main.py`：启动即退出。旧行为是 ROS 2 `/tj` 21 维关节客户端，默认 `--policy-host 6.6.7.1`，默认发控制指令。
- `scripts/gento_serve_policy.py`：启动即退出。默认配置名 `pi05_gento_finetune` 和默认 checkpoint 路径不存在。输出图像是 HWC，官方 `*Inputs` 要 CHW。

本仓库没有 `gento_policy.py`、`LeRobotGentoDataConfig`、`pi05_gento.yaml` 或 `pi05_gento_finetune`。`get_config` 找不到这些名字。配置落地之前，Gento / 天机策略服务不能启动。

离线只允许：

```bash
python examples/gento/replay.py --run examples/gento/runs/dry-run.yaml
```

默认 `dry_run=true`、`speed_scale=0.25`，Mock 后端不连真机。训练配置真正落地后，服务端只使用官方入口：

```bash
python scripts/serve_policy.py --port=8000 policy:checkpoint \
    --policy.config=<真实存在的配置名> \
    --policy.dir=<checkpoint>
```

不要再复制旧稿里的 `gento_serve_policy.py`、`6.6.7.1`、或 `python -m examples.gento.main`。`change-readme.md` 是过期施工单。

## 5. 上机检查清单

1. 服务端日志出现 `Creating server`，客户端能连上并打印 metadata。
2. 先跑空跑：BiARX5 用 `--dry_run`，BiFlexiv 用 `--args.dry-run`。Gento / 天机旧客户端已冻结；离线只跑 `examples/gento/replay.py` 且保持 `dry_run=true`。
3. 确认图像键名、相机顺序和训练时一致。三套机器人的相机映射都在各自 policy 的 `*Inputs` 里。
4. 真跑时先调低刚度或限幅，手放在急停上。
5. 推理延迟大时，先查网络（BiFlexiv 必须分网口），再考虑开 RTC 或调小 `replan_steps` / `action_horizon`。

## 已知问题

- 本机 `scripts/check_cuda_stack.py` 报 torchcodec 加载 `libnppicc.so.12` 失败。这只影响用 torchcodec 解码视频（训练读数据）；推理服务端不解视频，一般不受影响。
- Gento / 天机还缺训练配置和 policy 变换，旧客户端与私有服务脚本已冻结，见第 4 节。
