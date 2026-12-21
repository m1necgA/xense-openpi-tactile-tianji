> **Archive note (2026-12-21)**: This file is an unedited historical snapshot from 2026-12-02 against `bdfbd4f`. For the current `XenseRobotics-AI/xense-openpi@89d8298` alignment, Gento refactor, and N0-VTLA contracts, see [`CHANGES_VS_HENGDONG.md`](CHANGES_VS_HENGDONG.md) and [`docs/RTC_NOTES.md`](docs/RTC_NOTES.md).

# 与上游 openpi 的差异

对照日期：2026-12-02。

| | 本仓库 | 上游 |
|---|---|---|
| 地址 | https://github.com/HengdongTech/xense-openpi-tactile-tianji | https://github.com/Physical-Intelligence/openpi |
| 提交 | `bdfbd4f`（2026-12-02，在 `50c8196` 上加了 `change-readme.md`） | `215abfb`（2026-08-24） |
| 共同祖先 | `0389383`（2025-09-21，上游 #683） | 同左 |

分叉之后本仓库多 351 个提交，上游多 57 个。两边直接比，286 个文件不同。模型骨架没有换：仍是 PaliGemma（SigLIP + Gemma 2B）加 Gemma 300M 动作专家，flow matching，`action_dim` 32，`action_horizon` 50。基础权重仍从 `gs://openpi-assets/checkpoints/pi05_base` 加载。

## 示例和策略

这些是机器人接口，不是另一套网络。

| | 本仓库 | 上游 |
|---|---|---|
| 示例 | BiARX5、BiFlexiv、单臂 Flexiv Rizon4、BiElite CS66、BiRebot B601、Tron2、XTac-UMI、得物视频切换、DROID | ALOHA 真机/仿真、LIBERO、UR5、DROID |
| 策略文件 | `bi_flexiv`、`bi_elite`、`xtac_umi`、`dobot_nova5`，并保留 `aloha_policy.py`、`droid_policy.py` | `aloha`、`droid`、`libero` |
| 客户端包 | `packages/xense-client` | `packages/openpi-client` |

`libero_policy.py`、`examples/aloha_*`、`examples/libero`、`examples/ur5`、`third_party/aloha`、`third_party/libero` 不在本仓库。`aloha_policy.py` 还在，BiARX5 的 14 维关节数据走 `LeRobotAlohaDataConfig`。

状态顺序不能混用：

| 机器人 | 维度 | 顺序 |
|---|---|---|
| BiARX5 | 14 | 左 6 关节、左夹爪、右 6 关节、右夹爪 |
| BiFlexiv | 20 | 两只手的 TCP 在前，两个夹爪在最后 |
| BiElite / XTac-UMI / Rebot | 20 | 每一侧是「TCP + 夹爪」 |
| Dobot Nova5 | 10 | 单臂 TCP 加夹爪；空出的左腕槽是黑图 |

模型看到的槽位仍是三张图：`base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`，状态补到 32 维，再加一句语言。触觉图不进模型。

两边都是同一条链路：GPU 上的策略服务算一块动作，机器人电脑按固定频率取其中一步发给机械臂。差别在机械臂怎么接、状态是关节还是笛卡尔，以及客户端能不能把读相机和下发动作拆开。Gento 的 `/tj` 客户端还没写进代码，计划写在 `change-readme.md`：压缩四宫格要由单独的服务脚本解开。

## BiARX5

这台是双臂 ARX5，不走 ROS。`lerobot` 里的 `BiARX5` 直接用 ARX5 SDK，左臂 `can1`、右臂 `can3`，CAN 波特率 1 Mbit/s。状态和动作沿用 ALOHA 那套 14 维关节接口，训练配置是 `LeRobotAlohaDataConfig`，进出模型走 `AlohaInputs` / `AlohaOutputs`。

14 维顺序是：左臂 6 个关节、左夹爪、右臂 6 个关节、右夹爪。三路相机是头顶 `cam_high`、左腕、右腕。关节动作在进模型前可以换成相对当前状态的增量，夹爪仍是绝对值。下发前会把关节角卡在原始限位的 0.9 倍以内，夹爪卡在 −0.1 到 1.8。

一次运行是两台机器：

1. GPU 上 `scripts/serve_policy.py` 加载训练好的 checkpoint，在 8000 端口等观测。`BI_ARX5` 这个名字没有自带的默认权重，必须指定 checkpoint。
2. 机器人电脑 `examples.bi_arx5_real.main` 连上 WebSocket，再连两只臂。
3. 开录时 `smooth_go_start` 用 2 秒回到起始关节角。
4. 之后以 30 Hz 循环。每次读关节和三路相机，图像缩成 224 并改成通道在前，14 维关节位置作为 `state` 发出去。语言指令由服务端补上。
5. 模型一次返回一串动作。默认的 `ActionChunkBroker` 每次只用其中 `action_horizon` 步（默认 30）。开了 RTC 时，队列里剩下的步数少于 20 就提前再要一块，新旧两块在衔接处混 5 步。
6. 选中的那一步写成 `left_joint_1.pos` 这类键，交给 SDK。底层控制周期是 2 ms（500 Hz），`preview_time` 0.03 秒用来在两个目标之间插值。
7. 可以干跑：照样要动作并打印，但不发给臂。也可以边跑边录成 LeRobot 数据集。

## BiFlexiv Rizon4 RT

这台是双臂 Flexiv Rizon4，走网线。机械臂的 FastDDS 和策略服务的 WebSocket 要分在两块网卡上，避免 1 kHz 的实时指令和图像包抢带宽。工位写在 recipe 里：左右臂序列号、起始位姿、头相机、夹爪。`forward-05` 这类名字对应一份 recipe。

20 维顺序和 ARX5 不同，也和 XTac-UMI 不同：左手 TCP 9 维（xyz 加 6D 旋转）、右手 TCP 9 维，最后才是左、右夹爪。相机是 `head`、`left_wrist`、`right_wrist`，触觉图不进策略。训练时前 18 维是相对当前状态的增量，两个夹爪是绝对值。对应 `LeRobotBiFlexivDataConfig` 和 `BiFlexivInputs` / `BiFlexivOutputs`。

一次运行：

1. GPU 上用 `serve_policy.py policy:checkpoint` 加载对应的 π₀.₅ checkpoint，例如某个 `pi05_base_bi_flexiv_...` 配置。
2. 机器人电脑 `examples.bi_flexiv_rizon4_rt.main --args.robot-recipe forward-05` 连接策略服务，再按 recipe 连接两只臂并回到起始位姿。复位会等实时线程把轨迹跑完，最多约 15 秒。
3. 默认也是 30 Hz 的同步循环：读相机和 20 维状态，图像同样缩到 224，发给服务端，取回动作块里的一步。
4. 这一步只把目标位姿写进共享内存，大约 0.2 ms。臂上的 C++ 实时线程以 1 kHz 去跟踪这个笛卡尔目标。
5. 若把 `action_hz` 设成大于 0，循环拆成两条线程：观测仍按约 30 Hz 读相机，动作按 `action_hz`（例如 60 Hz）从队列里取。RTC 开启时，broker 知道前 18 维是增量，会先把上一块动作换算到当前状态再拼接。
6. 干跑只打印 20 维、不发给臂。也可以同时录数据。`--args.subscribe` 把头顶相机和状态以 10 Hz 推到另一台电脑做视频切换。两只 Pico 手柄同时握住时，人可以接管，这段和拆线程不能同时开。

## 训练配置和数据配置

对照的是本仓库这一版树里的 `src/openpi/training/config.py` 和上游 `215abfb` 的同一文件。`bdfbd4f` 本身只加了 `change-readme.md`，配置代码停在 `50c8196`。

上游把所有任务写进同一个 `_CONFIGS` 列表，`get_config` 只查这张表。本仓库删掉了 `_CONFIGS`。一个任务一个 YAML，文件名就是配置名，用 `type:` 选择类。`get_config` 先找 `configs/<名字>.yaml`（本机私有），再找 `configs/_examples/<名字>.yaml`，最后才是 Python 里生成的 RoboArena 基线。RoboArena 留在 Python 里，是因为它带着 lambda 和 tokenizer 类，写不进 YAML。`uv.lock` 已从仓库去掉，装环境时现算。上游仓库里带着 `uv.lock`。

YAML 的 `type:` 必须先在 `src/openpi/training/registry.py` 的 `DATA_CONFIGS` 里登记。`SimpleDataConfig` 没登记，因为它的 `data_transforms` 是 lambda。上游三个 DROID 推理配置用的就是这种 lambda；这边改成 `DroidInferenceDataConfig`，`pi0_droid.yaml`、`pi0_fast_droid.yaml`、`pi05_droid.yaml` 才能落成文件。

`TrainConfig` 的学习率、优化器、`batch_size`、`fsdp_devices`、`weight_loader` 两边字段相同。这边多了 `strict_batch_order`，默认 `false`：worker 谁先算完谁先交 batch。上游没有这个开关。

`DataConfig` 这边多了三个字段，上游没有：

- `dataset_root`，或环境变量 `OPENPI_LEROBOT_DATASET_ROOT`，指向本地 LeRobot 目录
- `video_backend`：`torchcodec` 或 `pyav`
- `tactile`，默认 `false`。名字里带 `tactile` 的视频不解码

上游有、这边删掉的是 `DataConfig.datasets`（多份 RLDS 按权重混采）和整个 `LeRobotLiberoDataConfig`。

两边都有、默认值改过的是 `LeRobotAlohaDataConfig`。增量掩码相同：`make_bool_mask(6, -1, 6, -1)`，14 维里两臂关节相对当前状态做增量，两个夹爪保持绝对值。BiARX5 直接用这个类。上游 `adapt_to_pi` 默认 `True`（把标准 Aloha 关节空间换到 PI 内部空间），这边默认 `False`。repack 多映射了 `"prompt": "task"`。类上还有 `adapt_to_arx5`，`create()` 没有读它。

`LeRobotDROIDDataConfig` 两边一样：关节速度动作，不再套一层增量。`RLDSDroidDataConfig` 还在，但上游用 `datasets` 列表混多份 RLDS，这边只留一个 `filter_dict_path`。

增量掩码汇总如下。正数是增量，负数是绝对值。Aloha 和 DROID 上游也有，其余类只有本仓库有。

| 类 | 机器人 | 状态 | 增量掩码 |
|---|---|---|---|
| `LeRobotBiFlexivDataConfig` | 双臂 Flexiv | 20 维：左 TCP 9、右 TCP 9、左夹爪、右夹爪 | `make_bool_mask(18, -1, -1)` |
| `LeRobotTron2DataConfig` | LimX TRON2，继承 Flexiv | 同样 20 维；相机 `top` 映到 `head` | 同 Flexiv |
| `LeRobotBiEliteDataConfig` | 双臂 Elite CS66 | 20 维，每一侧是 TCP 9 + 夹爪 | `make_bool_mask(9, -1, 9, -1)` |
| `LeRobotBiRebotB601DataConfig` | 双臂 Rebot B601，继承 Elite | 同样的每侧分组；腕相机列名是 `left_left_wrist`、`right_right_wrist` | 同 Elite |
| `LeRobotDobotNova5DataConfig` | 单臂 Dobot Nova5 | 10 维：TCP 9 + 夹爪 | `make_bool_mask(9, -1)` |
| `LeRobotXtacUmiDataConfig` | 手持 TacCap，可部署到 Flexiv | 20 维，与 Elite 相同的每侧分组 | `make_bool_mask(9, -1, 9, -1)` |
| `LeRobotAlohaDataConfig` | BiARX5，沿用 ALOHA | 14 维关节 | `make_bool_mask(6, -1, 6, -1)` |
| `LeRobotDROIDDataConfig` | DROID | 上游那套关节速度接口 | 不再额外做增量 |

Elite、Rebot、XTac-UMI 是同一种掩码。Flexiv 和 Tron2 是另一种。两套不能换：Flexiv 的掩码会把第 9 维（Elite 的左夹爪）当成 TCP 增量，把右臂 TCP 的第一维当成绝对值。

XTac-UMI 另外有三个开关：`use_relative_pose_actions`（相对当前夹爪坐标系的 SE(3)，和笛卡尔增量互斥）、`use_head_camera`、`drop_head_pose`（29 维 G1 记录里丢掉头部位姿，只训两只手）。没有头相机时，`base_0_rgb` 是黑图且 `image_mask=False`。

一份典型的 Flexiv YAML（`configs/_examples/pi05_base_bi_flexiv_pick_up_cube_0824_h100.yaml`）是 π₀.₅、`discrete_state_input: true`、`enable_training_time_rtc: true`、`batch_image_views: true`、`batch_size` 256、`fsdp_devices` 8，权重从 `gs://openpi-assets/checkpoints/pi05_base/params` 加载。数据类是 `LeRobotBiFlexivDataConfig`。`data.base_config.tactile: false`，四路触觉视频不解码。`strict_batch_order: false`。`discrete_state_input` 是上游 π₀.₅ 就有的。`enable_training_time_rtc`、`batch_image_views`、`tactile`、`strict_batch_order` 是本仓库加的。上游没有这份 YAML，也没有这些机器人的 `DataConfig`。

## 训练时 RTC

`enable_training_time_rtc` 是本仓库加的。上游 `main`（`215abfb`）里没有这个字段，也没有 `training_time_rtc_sample_actions`。默认关闭。JAX 在 `src/openpi/models/pi0.py`，PyTorch 在 `src/openpi/models_pytorch/pi0_pytorch.py`，配置字段在 `Pi0Config`。

机器人按 30 Hz 执行一块动作时，GPU 同时在算下一块。新结果回来之前，旧块可能已经走了若干步。这几步不能再改。代码里这个重叠长度叫 `delay`，默认 `max_delay` 是 10 步，约 330 ms。

训练时每个样本抽 `delay ~ Uniform[0, max_delay)`：

- 前 `delay` 步用数据集里的真实动作，flow matching 的时间设为 0，不参与损失。
- 后面的步仍加噪声，损失只算这部分。实现是 `_compute_loss_training_time_rtc`。

推理走 `training_time_rtc_sample_actions`。客户端把上一块还没执行完的动作和这次的 `inference_delay` 传上来。去噪的每一步都把前缀冻回这几步，只更新后面的动作。第一次推理没有上一块时，`delay` 记为 0，整段重新生成。

这和客户端的 `RTCActionChunkBroker` 是两层。Broker 决定何时再向服务器要一块、新旧两块怎么混。Flexiv 打开 broker 的 RTC 时还会声明前 18 维是增量，把上一块换算到当前状态再拼接。训练时 RTC 则改的是模型损失和采样，让模型学会在前缀已经定下来的条件下生成后半段。没开 `enable_training_time_rtc` 的 checkpoint 仍用原来的 `sample_actions`，整段一起去噪。

`batch_image_views` 把三路相机合成一次 SigLIP 前向，数值与逐路编码相同。

PyTorch 侧删掉了上游那套覆盖 `transformers` 源码的 `transformers_replace/`，改成 `transformers_compat/` 里的子类。`sample_actions` 固定 `torch.compile(..., mode="max-autotune")`。上游后来把编译模式做成可配置项，本仓库没有那一项。

## 上游分叉之后有、这里没有的

- 用 `gsutil` 下载 GCS 权重
- 多 RLDS 联合训练和 PolaRiS 配置
- 可配置的 PyTorch 编译模式
- Gemma 许可证文件、`third_party` 子模块、Docker 相关的 `.dockerignore`

上游 README 把推理显存写成大于 8 GB。本仓库 README 写成至少 24 GB。
