# FTP-1：触觉基础策略、数据与本仓库的训练方案

查阅日期：2026-12-02。背景见 `tactile-sensors.md`（Sparsh、GS-PS）和 `force-resultant.md`（SDK 合力）。

FTP-1 是在 π0.5 上加了一个独立触觉专家、用约 3000 小时触觉操作数据预训练的策略。它的代码基于 openpi PyTorch，预训练权重公开，论文在 Flexiv 机械臂 + 千觉传感器上做过微调实验。这三点让它成为目前和本仓库最接近的触觉方案。

标「待确认」的条目是只看了论文或 README、没读代码或没实测的。

## 〇、调研背景：为什么选 FTP-1

新的触觉编码器并没有比 Sparsh 大：2026 年的新模型 AnyTouch 2 仍是 ViT-B/16，约 8600 万参数。2025–2026 年的进步主要在两处：预训练数据规模更大、包含更多动态接触；以及直接在 π0.5 上预训练带触觉的策略。和本仓库最相关的是 FTP-1 和千觉自己发布的 TacVerse 数据集。

### 候选

| 名称 | 时间 | 类型 | Xense 覆盖 | 许可证 |
|---|---|---|---|---|
| FTP-1 | 2026，CoRL | 基于 π0.5 的触觉策略 | 预训练无；在 Flexiv + Xense 上做过微调实验 | 代码 Apache-2.0；权重未标许可 |
| AnyTouch 2 | 2026，ICLR | 编码器，ViT-B/16，4 帧视频输入 | 无 | MIT（权重需填表） |
| N0-VTLA | 2026.7 | 基于 π0.5 的策略，触觉用冻结的 DINOv2 | 无，用自研传感器 | 仓库页面是空的，没确认 |
| HTT | 2026 | 光学加阵列传感器的联合编码器 | 无 | 没查 |
| T3 | 2024 | 编码器，13 种传感器，300 万样本 | 无 | MIT |
| Sparsh-X | 2025 | 多模态编码器 | 只支持 Digit 360，用不上 | CC-BY-NC |

千觉自己的 X-TouchMind V1 只看到新闻稿，没找到公开权重。

### FTP-1 最值得看

**技术栈和本仓库最接近。** 它基于 openpi PyTorch 和 π0.5，加了一个 3 亿参数的独立「触觉专家」；动作专家同时看视觉语言和触觉两路 token，触觉不塞进视觉语言前缀。checkpoint 已经放出，共约 36 亿参数。

**预训练规模。** 约 3000 小时操作数据，来自 26 个数据源、21 种传感器。

**它在 Flexiv 机械臂加千觉传感器的配置上测过。** 每个任务 100 条示范，成功率如下：

| 方法 | 插汉诺塔 | 插 USB |
|---|---|---|
| π0.5，不用触觉 | 25% | 0% |
| 同架构，不做触觉预训练 | 5% | 10% |
| FTP-1 | 55% | 30% |

这张表最有价值的一点是中间那行：只给 π0.5 加一个触觉分支，效果并不比不用触觉好。增益来自大规模触觉预训练，而不是来自「接上触觉」本身。

成本有几项：

- 千觉传感器要新训一个专用编码器，因为预训练里没有。
- 它的数据格式是 zarr，不是 LeRobot。
- 它基于旧版 openpi，还在用 `transformers_replace`，本仓库已经删掉了这个机制，合并有工作量。
- 每个任务只试了 20 次（见第五节），这些百分比的误差范围不小。

### TacVerse 补上了最大的缺口

前面所有模型的预训练数据都不含千觉传感器。TacVerse 正好补上这一点：

- 用 XTac-UMI-G1 采集，每帧 4 路触觉，已发布 1400 多小时、1.5 亿帧，30fps。
- 触觉存的是 rectify 流，分辨率 400×700。
- 键名是 `observation.images.left_tactile_left` 这种格式，和本仓库数据加载器认的命名一致。
- 许可证 CC BY-SA 4.0，允许商用；分发衍生数据集时要沿用同样的许可。

有两点要核实。一是它的格式是 LeRobot v3.0，当前 `xense-taccap-lerobot` 与本分支离线工具链均已按 LeRobot v3.0 对齐并在 4090A 上实测读取 23 集真数据通过（`pyproject.toml` 锁的 `lerobot>=0.5,<0.6`）。二是它写的传感器型号是 Xense Neutron，而之前的笔记写 XTac-UMI G1 用的是 GS-PS，两者可能是同一个东西的不同名字，也可能型号确实变了。

### 第三方对比

一篇 2026 年 11 月的论文（[arXiv 2611.00957](https://arxiv.org/abs/2611.00957)）把 Sparsh、AnyTouch、T3、UniT 放进同一个 Diffusion Policy 比较，传感器是 GelSight Mini，共做了 5000 多次真机试验：

- Sparsh-DINOv2 最好。
- 不是每个预训练模型都能赢过直接用 ResNet 处理触觉图。
- 同一个 Sparsh-DINOv2：用预训练权重并微调时成功率 81.7%，冻结时 65.3%，从随机初始化训练 38.8%；ResNet 基线是 44.3%。

另一篇论文 GeoTLM 发现，冻结的 Sparsh 和 AnyTouch 2 判断旋转方向时都接近随机猜测。

所以应该挑一个效果好的模型然后微调，而不是冻结了直接用，也别指望「更新的模型」自动更好。

### 建议

- **只换编码器**：Sparsh 是非商用许可，可以换成 AnyTouch 2（MIT）。也可以像 N0-VTLA 那样直接用 DINOv2 处理触觉差分图，每张图池化成 10 个 token，这也顺带解决了上次说的前缀 token 太多的问题。
- **用千觉数据适配**：在 TacVerse 上继续预训练所选编码器。这一步最直接地弥补了现有模型都没见过千觉传感器的问题。
- **走策略级路线**：评估 FTP-1。先读它的代码，估计并入本仓库的工作量，再决定要不要投入。

如果要继续，建议先下载 TacVerse 的免申请样本集（2.9 GB），确认本仓库能否读 v3.0 格式、触觉帧长什么样。

## 一、FTP-1 是什么

论文：FTP-1: A Generalist Foundation Tactile Policy Across Tactile Sensors for Contact-Rich Manipulation，arXiv 2606.13102，CoRL 2026。清华、上海期智研究院、Sharpa 等。

### 架构

三个专家共享一次 masked attention，每层各有自己的 QKV 投影和 FFN：

| 专家 | 配置名 | 初始化 | 看得到哪些 token |
|---|---|---|---|
| 视觉语言 | `gemma_2b`（加 SigLIP） | π0.5 | 只看自己 |
| 触觉 | `gemma_small`，约 3 亿参数 | 从零 | 只看自己 |
| 动作（flow matching） | `gemma_300m` | π0.5 | 三路都看 |

触觉不进视觉语言前缀，而是单独一路，由动作专家去读。论文的理由是：直接把触觉 token 塞进 VLM（Tactile-VLA 的做法）会干扰预训练的视觉语言知识。真机实验里，Tactile-VLA 这类基线还不如不用触觉的 π0.5。

触觉进入模型之前的路径：

1. **MTTS（形态感知触觉 token 空间）**：把所有传感器信号按「功能区」组织成 24 个槽，每个槽一个 token。平行夹爪的两个指面映射到槽 0（拇指尖）和槽 1（食指尖）。左右手各有一套功能区嵌入。
2. **传感器专用编码器**：图像类触觉缩放到 224×224，先过该传感器自己的 3 层 ViT（宽 768），再过所有图像类传感器共用的 9 层 T3 主干（从 T3 预训练权重初始化），取最后的 [CLS] 作为该功能区的 token。阵列类用 CNN，状态类（力矩等）用 Fourier 编码加 MLP。
3. **本体状态**：Fourier 编码后通过 adaptive RMSNorm 注入，不作为单独的 token。

### 统一动作空间（UAS）

每步动作 120 维，是一个稀疏向量，每种本体只填自己支持的槽，训练时用 mask 把没填的维度排除在 loss 外：

```text
[左臂 48] + [右臂 48] + [头部 3+6] + [补充 15]
每臂 48 = 腕部平移 3 + 腕部 6D 旋转 6 + 臂关节 7 + 手/夹爪 32
```

平行夹爪只用手部 32 槽里的第 28 槽。动作块长度 32 步，本仓库默认是 50 步（`Pi0Config.action_horizon`）。

训练目标从未来的状态轨迹推出来，zarr 里不需要单独的 `actions` 键。

## 二、权重

| Checkpoint | 训练数据 | 用途 | 能否直接下载 |
|---|---|---|---|
| [`MJJJJ1064/ftp1_v0426_50kstep`](https://huggingface.co/MJJJJ1064/ftp1_v0426_50kstep) | FTP-1-Dataset，5 万步 | 下游微调起点 | 能，不用申请 |
| [`MJJJJ1064/ftp1_univtac_finetune`](https://huggingface.co/MJJJJ1064/ftp1_univtac_finetune) | 上一行再用 UniVTAC 仿真微调，6 个任务 | 复现论文表 1、跑通推理 | 能 |

预训练 checkpoint 共 9.84 GB：

| 文件 | 大小 | 内容 |
|---|---|---|
| `model.safetensors` | 7.90 GB | 主模型：33.3 亿 bf16 加 3.1 亿 fp32 参数 |
| `hpt_tokenizer/shared_image_chunk_encoder.safetensors` | 0.26 GB | 共用 T3 主干，9 层 × 宽 768，约 6400 万参数 |
| `hpt_tokenizer/<传感器>_image_224_224_3.safetensors` | 每个 0.09 GB | 图像类触觉的专用编码器 |
| `normalization/<数据集>/` | 小 | 每个预训练数据集的归一化统计 |

33.3 亿 bf16 和 π0.5 本体的规模相当，所以 3.1 亿 fp32 很可能就是触觉专家。这是从数字推的，待确认：读 safetensors 文件头里的张量名即可。

**没有千觉的编码器。** 现有的图像类编码器是 GelSightMini、SharpaWave、ViTaMIn、exUMI、FreeTacMan、MCTac、OpenLoongVTouch。

**Flexiv + 千觉那组实验的微调 checkpoint 没有公开。**

## 三、预训练数据：FTP-1-Dataset

约 3000 小时，26 个数据源，21 种传感器（7 种图像类、5 种阵列类、9 种状态类），已发布在 [Hugging Face](https://huggingface.co/datasets/MJJJJ1064/FTP-1-Dataset)，FTP-1 README 说 ModelScope 上也有一份。全部是真实采集的人手或机器人示范，不含 UniVTAC。

按重采样后的训练比例：

| 类别 | 占比 | 来源 |
|---|---|---|
| 夹爪和 UMI | 50% | RH20T（3 个配置）、RDP、RDP-Bimanual、Unit、Unit-Bimanual、VLA-Touch、REASSEMBLE、FreeTacMan、exUMI、ViTaMIn、TouchInTheWild、VTouch-D-WHEEL、VTouch-QINGLONG |
| 灵巧手 | 30% | Sharpa North-FTP-1（作者新采，约 4000 条，单源最大，占 9%）、HumanoidEveryday、OpenLETDex、MotionTrans、DexUMI 的两套 |
| 人手 | 20% | EgoTac 三套（触觉手套）、OpenTouch、OmniSharingDB |

和 XTac-UMI 形式最接近的是 FreeTacMan、exUMI、ViTaMIn：手持 UMI 夹爪加光学触觉。离千觉最近的预训练传感器，论文认为是 GelSight Mini。

论文没给每个来源的原始小时数，上表只是重采样后的比例。

## 四、千觉数据：TacVerse

FTP-1 预训练里没有千觉传感器，[TacVerse](https://huggingface.co/datasets/TacVerse/TacVerse) 正好补上：

| 项 | 内容 |
|---|---|
| 采集设备 | XTac-UMI-G1，每个夹爪两枚 Xense Neutron |
| 已发布规模 | 150 多个任务，7.5 万多个 episode，1400 多小时，1.5 亿多帧，约 650 GB |
| 计划规模 | 约 1 万小时 |
| 帧率 | 30 fps |
| 触觉流 | `observation.images.{left,right}_tactile_{left,right}`，400×700，`rectify` 流，未做基线相减 |
| 相机 | 两路腕部 480×640 鱼眼；部分任务有头显双目 |
| 格式 | LeRobot v3.0 |
| 许可 | CC BY-SA 4.0，允许商用；分发衍生数据集要沿用同样许可 |
| 下载 | 主仓库需填表，自动批准；另有一个免申请的样本集 TacVerse Samples（2.9 GB） |

键名和本仓库数据加载器认的命名一致（`TACTILE_KEY_MARKER = "tactile"`）。本仓库锁的是 `lerobot>=0.5,<0.6`，LeRobot v3.0 多集单视频切片与质检已在 4090A 真数据上实测验证。

待确认：TacVerse 写的传感器型号是 Neutron，而 `tactile-sensors.md` 依据 XTac-UMI G1 文档仓库写的是 GS-PS。可能是同一个东西的两个名字，也可能型号换过。本审计没有打开 TacVerse `info.json` 实物，型号是否改名仍未知。混用前要确认。PC 采集须用 `xense-taccap-lerobot` ≥ 0.1.6；旧库方向修复是触觉图整图左右翻转一次，禁止与新方向库混进同一数据集。

## 五、论文结果

真机每个任务 20 次试验，仿真每个任务 100 次。

### 千觉传感器（预训练里没有）

Flexiv 机械臂、Robotiq 夹爪、千觉传感器，每个任务 100 条示范微调：

| 方法 | 插汉诺塔 | 插 USB |
|---|---|---|
| π0.5，不用触觉 | 25%（5/20） | 0%（0/20） |
| Tactile-VLA | 0% | 10% |
| FTP-1 架构，不做 FTP-1 预训练 | 5% | 10% |
| FTP-1 | 55%（11/20） | 30%（6/20） |

几条读法：

- 只给 π0.5 加触觉分支、不做触觉预训练，效果不比不用触觉好。增益来自预训练。
- 另一个消融：同样的轨迹、同样的预算预训练，但预训练时去掉触觉，最后在这个配置上比 FTP-1 低 37.5 个百分点。说明是触觉分支的预训练在起作用，不只是见过更多轨迹。
- 每格只有 20 次，55% 对 25% 的差距是实在的；30% 对 10% 只差 4 次，不宜过度解读。

### 预训练规模（UniVTAC 仿真）

| 预训练量 | 平均成功率 |
|---|---|
| 0%（不做 FTP-1 预训练） | 45.2% |
| 50% 数据，2.5 万步 | 59.0% |
| 100% 数据，5 万步 | 66.7% |

作者说超过 5 万步后性能饱和，原因可能是触觉数据多样性有限。

## 六、在本仓库落地的方案

目标：在双臂 Flexiv + XTac-UMI 夹爪上，用千觉触觉训练一个接触密集任务的策略，并和现有的无触觉 π0.5 对比。

### 两种做法

| | A. 直接用 FTP-1 仓库 | B. 把 FTP-1 移植进本仓库 |
|---|---|---|
| 做法 | 数据转成 zarr，在 FTP-1 仓库里微调，推理时包一层接到本仓库的服务端 | 在 `PaliGemmaWithExpertModel` 里加第三个专家，加 MTTS 编码器和数据变换 |
| 工作量 | 写一个数据转换器加一个推理适配层 | 大：改模型、权重加载、数据管线、部署 |
| 风险 | 两套代码并存；FTP-1 基于旧版 openpi，还在用 `transformers_replace`，本仓库已删 | 移植出错难查，没有参照 |
| 适合 | 先验证有没有用 | 验证有效后长期维护 |

建议先走 A。只有 A 在真机上确实比现有策略好，才值得做 B。

### 第 0 步：跑通环境

1. 按 FTP-1 README 装环境，下载 `ftp1_univtac_finetune`，跑 UniVTAC 评测，确认能复现论文表 1 的量级。
2. 读 `src/openpi/dataset_zarr.py`，确认下面几处：
   - **相机**：数据文档写的是按 `camera_main_rgb → camera_ego_rgb → right_wrist_camera_rgb → left_wrist_camera_rgb` 的优先级查找，要确认双腕相机是否都会被用上，还是只取一路。本仓库的 XTac-UMI 策略同时用左右两路腕部相机。
   - **触觉预处理**：有没有做背景差分；400×700 缩到 224×224 是直接拉伸还是填充。论文只说缩放到 224×224。
   - **动作表示**：腕部位姿在世界系下用绝对值还是相对值。本仓库现行 XTac-UMI 合同是先 rebase 成 20D 绝对 TCP，再按当前 state 做笛卡尔 delta：TCP 18 维（含 rot6d）逐元素 `action - state`，夹爪保持绝对。`src/openpi/policies/` 里没有 `XtacUmiRelativeActions`。

### 第 1 步：数据转换

写一个 XTac-UMI LeRobot → FTP-1 zarr 的转换器。可以参考 FTP-1 的 `parse_data_univtac.sh`（夹爪）和 `parse_data_touchinthewild.sh`（UMI）。对应关系：

| 本仓库（20 维状态，按手分组） | FTP-1 zarr |
|---|---|
| `left_tcp.x,y,z` 加 `r1..r6`（旋转矩阵前两列） | `left_wrist_pose: (T, 6)`，`(x, y, z, rx, ry, rz)`，旋转用 rotvec，要转换 |
| `left_gripper.pos` | `left_hand_joints: (T, 1)`，`left_hand_joints_idx` 填 28 |
| `left_wrist` 相机 | `left_wrist_camera_rgb: (T, H, W, 3)` |
| `left_tactile_left`、`left_tactile_right` | `left_tactile_data_gripper: (T, 2, 224, 224, 3)`，`left_tactile_area_gripper` 填 `[0, 1]` |
| — | `left_tactile_sensor_gripper` 填新名字，比如 `XenseNeutron`；`left_tactile_type_gripper` 填 `image` |
| 任务描述 | `sub_task_instruction: (T,)` |

右手同理。转换时要检查：

- 坐标系：UMI 数据要对齐到 FTP-1 定义的「握拳人手」约定，见它仓库的 `definition_pose_gripper_umi.png`。
- 触觉左右指和 area 0/1 的对应要固定，左右夹爪的定义要一致。
- 不要混入旧版镜像录制。
- 转完用 `visualize_zarr_data.py` 抽查几条。

数据来源：

- **任务数据**：自己在目标任务上采的 XTac-UMI 数据，开启触觉流。论文每个任务用 100 条示范。
- **可选的千觉中训练**：用 TacVerse 的一部分，把 FTP-1 在千觉数据上继续预训练一轮，再做任务微调。这样千觉专用编码器能先在大量数据上学好，而不是只靠 100 条示范从零训。论文没做这一步，是我们的假设，值不值得做要看第 3 步的结果。

### 第 2 步：微调

论文的微调设置：8 张 A800，每个数据集 2 万步，batch 64，学习率从 5e-5 衰减到 5e-6。千觉专用编码器从零初始化，共用 T3 主干、触觉专家、功能区嵌入和另外两个专家都从 `ftp1_v0426_50kstep` 加载。

本机只有一张 4090（24 GB），放不下 36 亿参数的全量微调，要用本仓库 H100 配置对应的那批机器。

### 第 3 步：对照实验

同一个任务、同一批示范、同一套评测流程，至少比这三组：

| 组 | 说明 |
|---|---|
| 基线 | 本仓库现有的 π0.5 XTac-UMI 策略，不用触觉 |
| FTP-1 | 从 `ftp1_v0426_50kstep` 微调，接触觉 |
| FTP-1 触觉置零 | 同一个 FTP-1 模型，推理时把触觉输入换成无接触参考帧 |

第三组用来确认策略真的在用触觉：如果和第二组差不多，增益就不是来自触觉。

每组每个任务至少 20 次，报「成功次数/总次数」，不只报百分比。任务挑接触决定成败的：插入、按压、易碎物抓取。像清洗盘子这种视觉就能做好的任务看不出差别。

### 第 4 步：部署

- FTP-1 的推理入口是 `FTP1InferenceWrapper`，单样本接口，每次输入当前帧，输出 32 步动作块。要在本仓库的策略服务端里包一层，把 20 维状态和 4 路触觉转成它要的格式，再把 120 维输出拆回 20 维。
- 部署端：`examples/xtac_umi_bi_flexiv_rizon4_rt` 现在强制关掉了 `gripper.enable_tactile`，要打开，并确认实时触觉帧和录制时同为 `rectify` 流、方向一致、分辨率一致。
- 本仓库的 RTC 在 FTP-1 里没有，要么先用同步推理，要么移植过去。
- 推理延迟待实测：比 π0.5 多一个触觉专家，每次还要编码 4 张触觉图。

## 七、许可证

| 组件 | 许可 |
|---|---|
| FTP-1 代码 | Apache-2.0 |
| FTP-1 权重 | Hugging Face 上没声明；且从 π0.5 权重初始化，受 openpi 发布权重时附带的条款约束 |
| T3 | MIT |
| TacVerse | CC BY-SA 4.0 |
| FTP-1-Dataset | 没查 |

研究用没问题。要商用交付，先确认 FTP-1 权重和 π0.5 权重的条款。

## 八、没查到的

- 触觉专家参数是否就是 `model.safetensors` 里那 3.1 亿 fp32 参数。
- FTP-1 的触觉预处理是否做背景差分，非正方形图怎么缩放。
- 双腕相机在 FTP-1 数据加载器里是否都会被使用。
- 腕部位姿在 FTP-1 里用绝对值还是相对值。
- FTP-1 在 Flexiv + 千觉实验里用的千觉传感器型号。
- 每个预训练数据源的原始小时数。
- FTP-1-Dataset 的许可。
- FTP-1 的推理延迟。

## 来源

- FTP-1 论文：https://arxiv.org/abs/2606.13102
- FTP-1 代码：https://github.com/michaelyuancb/ftp1-policy
- FTP-1 数据格式说明：https://github.com/michaelyuancb/ftp1-policy/blob/main/data_processing/README.md
- FTP-1 预训练权重：https://huggingface.co/MJJJJ1064/ftp1_v0426_50kstep
- FTP-1-Dataset：https://huggingface.co/datasets/MJJJJ1064/FTP-1-Dataset
- TacVerse：https://huggingface.co/datasets/TacVerse/TacVerse
- T3：https://github.com/alanzjl/t3
- N0-VTLA：https://arxiv.org/abs/2607.23782
- HTT：https://arxiv.org/abs/2606.29948
- AnyTouch 2 权重：https://huggingface.co/xxuan01/AnyTouch2-Model
- UniVTAC：https://arxiv.org/abs/2602.10093
- 触觉基础模型模仿学习对比（Sparsh、AnyTouch、T3、UniT）：https://arxiv.org/abs/2611.00957
