# 归档 / 过期：不要按本文启动 Gento

> **归档声明（2026-12-21）**：本文是 2026-12-02 的施工单，对照提交 `50c8196`。当时仓库还没有 Gento 示例。现在 `examples/gento/main.py` 与 `scripts/gento_serve_policy.py` 已经落地，但两条入口都已冻结，禁止真机运行。计划中的 `gento_policy.py`、`LeRobotGentoDataConfig`、`pi05_gento.yaml`、`scripts/serve_policy_gento_ws.py` 仍未提交。现行说明以 `examples/gento/README.md` 为准。下文原文保留，只供追溯。

# 改动说明：给 xense-openpi-tactile-tianji 加 Gento 推理客户端

日期：2026-12-02。

克隆位置：`/home/holdon/Projects/xense-openpi-tactile-tianji`  
远程：https://github.com/HengdongTech/xense-openpi-tactile-tianji  
当前提交：`50c8196`（`main`）

对照文件：`/home/holdon/Projects/openpi_tj_data_collector/vla_client/openpi_client_gento.py`  
所在分支：`openpi_tj_trian_New`（提交 `b2ca7a3`，Gento 客户端接到 `/tj` 控制接口）

这份仓库里还没有 Gento 示例，也没有 `gento_policy.py`。下面是按那个客户端要加的内容。服务端口仍是 8000。

## 客户端行为（照抄原脚本）

机器人本机运行，先连 ROS，再连策略服务器。

1. 订阅 `/tj/joint_states`、`/tj/info/gripper_feedback_L`、`/tj/info/gripper_feedback_R`，以及四宫格压缩图 `/quad_tile/compressed_undistorted`。
2. 拼 21 维状态：左臂 7、左夹爪、右臂 7、右夹爪、升降、腰 yaw、腰 pitch、头 yaw、头 pitch。`/tj/joint_states` 里腰的顺序是 pitch 在前、yaw 在后，写进状态时对调。夹爪来自反馈话题，裁到 0–1。
3. 观测发给服务器时带压缩包，不在客户端拆图。键是 `compressed_image`（`packets`、`format`、`quad_width`、`quad_height`、`image_size`）、`state`、`prompt`。默认提示语是 `uncap the pen`。四宫格默认 1920×1488。
4. 发命令前保持当前姿态 1 秒，调用 `/tj/control/set_input`，数据 `3`（Custom），再按预设姿态走 3 秒。
5. 发布话题与原脚本相同：`/tj/control/user/joint_cmd_A`、`joint_cmd_B`、`joint_cmd_body`、`joint_cmd_head`，以及 `/tj/control/gripperValueL`、`gripperValueR`。`JointcmdBody` 的顺序是升降、腰 pitch、腰 yaw。每步限幅：关节和头、腰 0.12 rad，升降 0.01 m，夹爪 0.2。
6. 策略一次返回一块动作。默认执行其中 6 步（`--replan-steps`），按 `--action-rate` 30 Hz 到 `--control-rate` 200 Hz 插值后下发。推理等待期间继续按当前命令发布，避免停住。
7. Ctrl+C 时把 `/tj/control/set_input` 设回 `0`。`--disable-action-post` 只推理、不发命令。

默认策略地址是 `6.6.7.1:8000`。开录前仍要先做三件套：`/tj/control/clear_fault`、`set_ready`、`set_mode`（运行模式数据 `3`）。

## 要新增的文件

| 路径 | 作用 |
|---|---|
| `examples/gento/main.py` | 上面的 ROS 客户端。WebSocket 用本仓库的 `xense_client.websocket_client_policy.WebsocketClientPolicy`，不再改 `sys.path` 去找 `openpi_client`。去掉原文件里的 `pdb`。 |
| `src/openpi/policies/gento_policy.py` | `GentoInputs` / `GentoOutputs`。三路相机 `cam_high`、`cam_left_wrist`、`cam_right_wrist` 填进 `base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`。输出只留前 21 维。 |
| `configs/_examples/pi05_gento.yaml` | 数据类 `LeRobotGentoDataConfig`。关节维做相对当前状态的增量，两个夹爪保持绝对值。掩码与原训练配置相同：`make_bool_mask(7, -1, 7, -1, 1, 2, 2)`。 |
| `scripts/serve_policy_gento_ws.py` | 包一层现有的策略服务。客户端送来的 `compressed_image` 在这里解码：左上 `cam_high`，左下 `cam_left_wrist`，右下 `cam_right_wrist`，两路手腕最下面 48 行涂黑，再缩到 224。然后交给原来的 `create_trained_policy`。 |

`src/openpi/training/config.py` 增加 `LeRobotGentoDataConfig`。`src/openpi/training/registry.py` 的 `DATA_CONFIGS` 登记这个名字，YAML 才能加载。

## 和现有示例的差别

`bi_arx5_real`、`bi_flexiv_rizon4_rt` 在客户端把图像缩成张量，直接打给 `scripts/serve_policy.py`。Gento 原客户端不这样做，压缩四宫格要由 `serve_policy_gento_ws.py` 解开。所以 GPU 上启动的是这个脚本，不是裸的 `serve_policy.py`。端口仍是 8000，客户端类仍是 WebSocket。

```bash
python scripts/serve_policy_gento_ws.py \
  --checkpoint-dir <checkpoint目录> \
  --config-name pi05_gento
```

```bash
python -m examples.gento.main \
  --policy-host <GPU 的 IP> \
  --policy-port 8000 \
  --task-prompt "uncap the pen"
```

`xense_client` 的 `WebsocketClientPolicy` 没有原脚本用的 `get_last_timing()`。客户端保留计时打印，没有该方法时跳过 WebSocket 分段耗时，不因此中断推理。

机器人端需要本机的 ROS 2、`rclpy` 和 `marvin_msgs`。这些不在仓库的 Python 依赖里。H264 解码在服务端，需要 PyAV。
