# 天机 Gento × 千觉 XTac-UMI · 双臂 TCP 重定向与离线回放

**分支 `1222-2031` · 2026-12-22 20:42 CST 快照**　仅离线研究，真机 **NO-GO**，正式留出集 **CLOSED**。

目前能把千觉示教转换为左右臂世界 TCP 轨迹，用天机双臂模型离线计算关节角，再回算 FK 验证。原来两种映射都中途失解的 10 集，经模拟躯干运动和局部腕部修正，**两路各有 10/10 集可算完整，5/10 集同时通过两路单轴筛查和固定 Home 位移检查**。这 10 集用于调试及选参，结果只描述这个开发子集。完整求解不代表控制器能跟踪，也不代表抓取成功。

## 哪些代码来自哪里

| 来源 | 文件与职责 |
|---|---|
| Hengdong 原仓 | [原始基线 8c287ec](https://github.com/HengdongTech/xense-openpi-tactile-tianji/tree/8c287ece1) 提供天机接入背景、历史 ROS 入口及 UMI 方案。当前交付沿用本项目 [73225a6](https://github.com/m1necgA/xense-openpi-tactile-tianji/commit/73225a6613e9946f4ca484d8f3c4c94185dc78e5) 的离线分支，旧入口不参与实验。|
| 千觉 Xense 原代码 | [xense-openpi 89d8298](https://github.com/XenseRobotics-AI/xense-openpi/tree/89d8298f403b7febb7bf606f32e040cf7a7a4192) 的 `src/`、`packages/` 保持相同 Git tree。[rebase_umi_dataset.py](examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py) 的 `rebase_vectors` 负责逐手首帧重基，[gripper_frame.py](examples/xtac_umi_bi_flexiv_rizon4_rt/gripper_frame.py) 提供位姿表达。Flexiv 轴向来自 [千觉相对位姿分支](https://github.com/XenseRobotics-AI/xense-openpi/blob/a83b79d56c1d42d2838a7d230736c13b436bd16e/examples/xtac_umi_bi_flexiv_rizon4_rt/policy_adapter.py)，仅作对照。|
| 天机机械臂模型与 IK 依赖 | 使用千觉维护的 [libpytianji 16cd626](https://github.com/XenseRobotics-AI/libpytianji/tree/16cd626486b299216fded5f6edf61578f768b7ba) 的 Marvin M6 URDF、[PinkIKModel](https://github.com/XenseRobotics-AI/libpytianji/blob/16cd626486b299216fded5f6edf61578f768b7ba/src/pink_ik.cpp)、FK、单臂七关节 Active Set QP。求解内核由上游提供。本分支没有打包厂商闭源 SDK、驱动或控制器。|
| 本项目新增或改写 · 映射和回放 | [replay.py](examples/gento/replay.py) 检查数据并执行 Mock 回放，[replay_agent.py](examples/gento/replay_agent.py) 调用上游重基并转换到统一世界系，[task_geometry.py](examples/gento/task_geometry.py) 检查分阶段双手约束。[scan_home.py](examples/gento/scan_home.py) 和 [axis_control.py](examples/gento/axis_control.py) 构造配对对照。|
| 本项目新增 · 分层运动规划 | [body_pink.cpp](examples/gento/fkstudy/body_pink.cpp) 是调用上游 Pink 的离线批处理封装。[body_study.py](examples/gento/fkstudy/body_study.py) 生成模拟躯干运动并执行双臂筛查，[pivot.py](examples/gento/fkstudy/pivot.py) 做跨平台支点敏感性对照，[wrist_feedback.py](examples/gento/fkstudy/wrist_feedback.py) 做独立 FK 和腕部反馈分析。|
| 本项目新增 · 故障定位和局部修正 | [肩腕距离](examples/gento/fkstudy/wrist_geometry.py)、[前臂方向](examples/gento/fkstudy/forearm.py)、[EP17](examples/gento/fkstudy/step17.py)、[EP6](examples/gento/fkstudy/ep6.py)、[EP13](examples/gento/fkstudy/ep13.py) 研究固定 TCP 下的可达性、解分支和冗余运动。项目代码由团队定义方案与验收条件，使用 Codex 等工具辅助实现与复核。|

## 从示教到关节轨迹

1. 读取 LeRobot 示教，主数据为 29D、30 Hz、mirrored-v1。Head-0 输入已消除初始头显 yaw，禁止重复旋转。保留手腕相对旋转。
2. **fold** 逐手对齐各自的 FK Home，可能改变双手初始间距。**shared** 只统一平移双手，原始姿态下左臂首帧 0/23 有解。**axis** 保持 shared 的指尖位置，逐集给左右手各设一个固定旋转，使首帧方向与 Home 对齐。这只是虚拟工具对照。
3. 模拟左右基座位于世界系 Y 轴 ±220 mm，初始中点固定为原点。躯干运动时保持世界目标不动，逐 tick 用 `inv(T_W_base_i(t)) @ T_W_TCP_i(t)` 得到单臂局部目标。当前工具偏置为零，尚未实测。
4. 从原始路点直接生成位置样条和旋转样条，五次时间映射平滑启停。0.25× 示教速度下以 300 Hz 离线采样，每个源间隔 40 tick。模拟身体先选择升降、俯仰、偏航，再分别解双臂，沿用上一有效关节解。尚未实现真实 17 轴联合控制。
5. 单轴筛查要求全程有解、限位裕度为正、峰速 ≤180°/s、峰加速度 ≤450°/s²。另查双 TCP 间距 ≥180 mm 和距原固定 Home ≤350 mm。阈值为离线对照口径。

## 结果分母

| 开发集与阶段 | fold | axis |
|---|---:|---:|
| 310 集、86,966 帧中进入 IK | 22/310 | 23/310 |
| 固定身体，完整求解 / 过筛 | 10 / 9 集 | 12 / 8 集 |
| 模拟身体加单轴重试，完整求解 / 过筛 | 21 / 15 集 | 23 / 15 集 |
| 仅取固定身体共同失解的 10 集，经过 EP17、EP6、EP13 逐集修正，完整求解 / 过筛 | 10 / 8 集 | 10 / 7 集 |

最后一行每条路线共 125,730 个计划 tick。两路均过单轴筛查的 7 集为 1617 EP4、6、9、13、17、23、25。axis 中 EP4、9 仍越过固定 Home 位移限制，剩 **EP6、13、17、23、25**。另外 EP5、30、42 的 axis 目标也超距，固定原始世界目标时，单改 IK 无法消除这些位移违规。

### EP13 更新 · 固定双手 TCP，改变右臂构型

固定身体时，fold 和 axis 的右臂分别在 tick 3053、3049 失解。[第一轮修正](examples/gento/fkstudy/ep13.py)让两路各走完 10,321 tick，但仍有腕部耦合风险。本项目新增的[右腕敏感性实验](examples/gento/fkstudy/probe13.py)固定世界 TCP、模拟躯干和左臂轨迹，仅调整右臂冗余坐标 `J3 − J5 − J6`。两路各测试 3 个时间窗 × 9 档幅度，仅各 2/27 组全程未越过假设边界。

| 路线 | 假设越线 tick，上一轮 → 本轮 | 本轮最小单轴裕度 | 峰加速度 | 右肘相对上一轮最大位移 |
|---|---:|---:|---:|---:|
| fold | 519 → 0 | 3.827° | 264.03°/s² | 111.61 mm |
| axis | 497 → 0 | 4.985° | 261.57°/s² | 108.69 mm |

选中开区间 (2900, 4000) 和 90° 冗余坐标脉冲。若推迟到 tick 3000 开始，仍有 162 / 88 个 tick 越线。[逐档记录](docs/gento/results/2026-12-22/ep13-wrist.jsonl)含两条基线和 54 条试验。这里用 `1.025 × abs(J6) + abs(J7) > 110.5°` 标记越线，厂商实际 BD67 边界尚未验证。右肘移动超过 10 cm，需要复核全臂碰撞。共同过筛结果仍为 **5/10**。

**优先缺口**　实测躯干轴与肩部、工具外参，核实 J6/J7 耦合边界，验证接入退出、全臂碰撞、控制器跟踪和动力学。现有 500 mm 腰部支点是模拟假设。400/500/600 mm 三档对照使用冻结的身体动作，不能与逐集重新选参的结果混算。

## 本地验证

在仓库根目录使用已装 NumPy、SciPy、pandas、PyArrow、PyYAML、tyro、pytest 的 Python 环境。

```bash
export PYTHONPATH="$PWD:$PWD/examples/gento:$PWD/examples/gento/experimental"
python -m pytest -q examples/gento/tests
python examples/gento/replay.py --run examples/gento/runs/dry-run.yaml
python docs/gento/results/2026-12-22/verify_summary.py
```

第一条运行回归测试，第二条用合成轨迹验证 Mock 零提交，第三条核对[固定身体历史报告](docs/gento/results/2026-12-22/Gento-Retarget-Replay.md)的 310 集摘要。三条命令都不会重跑全身 IK。

[离线研究代码](examples/gento/fkstudy/) 依赖原实验目录结构、原始轨迹和中间收据。实际重新求解需要上游 Pinocchio/Eigen 环境和 Pink 封装，部分脚本使用 `_pink_ik_verify` 扩展。可用 `LIBPYTIANJI_DIR` 和 `XENSE_RELPOSE_DIR` 指向两个外部源码根目录。仓库不含个人采集数据、私有 NPZ 或远端调度脚本。原有 [Gento 文档](docs/gento/00_PROJECT_STATUS.md) 和下方千觉 README 保留作为背景，最新进展以上文为准。

---

# openpi - Xense Robotics Fork

> **Note:** This is a fork of [Physical Intelligence's openpi repository](https://github.com/Physical-Intelligence/openpi), adapted and extended for **Xense Robotics platforms** (BiARX5, BiFlexiv and XTac-UMI dual-arm robots).

## 🎯 Our Contributions

This fork focuses on adapting OpenPI models to Xense Robotics platforms with the following key contributions:

- **Xense Platform Support**: Complete integration for BiARX5, BiFlexiv and XTac-UMI dual-arm robot platforms
- **Custom Training Configurations**: Fine-tuned configs for various manipulation tasks (tie shoes, pick-and-place, open lock, wipe vase, etc.)
- **Platform-Specific Policies**: `bi_flexiv_policy.py`, `xtac_umi_policy.py` and optimized data processing pipelines for Xense robots
- **Real-World Deployment**: Production-ready inference and training commands for Xense platforms
- **Streamlined Codebase**: Removed ALOHA and LIBERO dependencies to focus on DROID and Xense platforms

---

## About OpenPI

openpi holds open-source models and packages for robotics, originally published by the [Physical Intelligence team](https://www.physicalintelligence.company/).

This repository contains three types of models:

- **[π₀ model](https://www.physicalintelligence.company/blog/pi0)**: A flow-based vision-language-action model (VLA)
- **[π₀-FAST model](https://www.physicalintelligence.company/research/fast)**: An autoregressive VLA based on the FAST action tokenizer
- **[π₀.₅ model](https://www.physicalintelligence.company/blog/pi05)**: An upgraded version of π₀ with better open-world generalization trained with [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation)

For all models, we provide _base model_ checkpoints, pre-trained on 10k+ hours of robot data, and examples for using them out of the box or fine-tuning them to your own datasets.

## Requirements

**⚠️ IMPORTANT: This project requires NVIDIA GPU with CUDA support. CPU-only execution is not supported.**

### Hardware Requirements

**GPU:** NVIDIA GPU with CUDA 12 support and **minimum 24GB VRAM** is required for training and inference. The models use JAX with CUDA 12 and PyTorch with CUDA 12.8.

| Mode               | Minimum VRAM | Recommended GPU    |
| ------------------ | ------------ | ------------------ |
| Inference          | 24 GB        | RTX 4090 (24GB)    |
| Fine-Tuning (LoRA) | 24 GB        | RTX 4090 (24GB)    |
| Fine-Tuning (Full) | 70+ GB       | A100 (80GB) / H100 |

**Note:** These estimations assume a single GPU. You can use multiple GPUs with model parallelism (FSDP) to reduce per-GPU memory requirements by configuring `fsdp_devices` in the training config. Multi-node training is not currently supported.

**Operating System:** Ubuntu 22.04 or later (other Linux distributions may work but are not officially tested). Windows and macOS are not supported.

## Installation

We build on the `lerobot-xense` mamba environment, then install the client package followed by the main openpi package.

```bash
# Clone with submodules
git clone git@github.com:XenseRobotics-AI/xense-openpi.git openpi
cd openpi

# Activate the base environment
mamba activate lerobot-xense

# 1. Install the client package (xense-client, used by robot runtimes)
cd packages/xense-client
GIT_LFS_SKIP_SMUDGE=1 pip install -e .

# 2. Install the main openpi package
cd ../..
GIT_LFS_SKIP_SMUDGE=1 pip install -e .

# 3. Verify that JAX and PyTorch load one coherent pip cu128 stack
#    (requires an accessible NVIDIA GPU)
python scripts/check_cuda_stack.py
```

## Model Checkpoints

### Base Models

We provide multiple base VLA model checkpoints. These checkpoints have been pre-trained on 10k+ hours of robot data, and can be used for fine-tuning.

| Model        | Use Case    | Description                                                                                                 | Checkpoint Path                                |
| ------------ | ----------- | ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| $\pi_0$      | Fine-Tuning | Base [π₀ model](https://www.physicalintelligence.company/blog/pi0) for fine-tuning                          | `gs://openpi-assets/checkpoints/pi0_base`      |
| $\pi_0$-FAST | Fine-Tuning | Base autoregressive [π₀-FAST model](https://www.physicalintelligence.company/research/fast) for fine-tuning | `gs://openpi-assets/checkpoints/pi0_fast_base` |
| $\pi_{0.5}$  | Fine-Tuning | Base [π₀.₅ model](https://www.physicalintelligence.company/blog/pi05) for fine-tuning                       | `gs://openpi-assets/checkpoints/pi05_base`     |

### Fine-Tuned Models

We also provide "expert" checkpoints for various robot platforms and tasks. These models are fine-tuned from the base models above and intended to run directly on the target robot. These may or may not work on your particular robot. Since these checkpoints were fine-tuned on relatively small datasets collected with the DROID Franka setup, they might not generalize to your particular setup, though we found the DROID checkpoint to generalize quite broadly in practice.

| Model              | Use Case                | Description                                                                                                                                                                                                                           | Checkpoint Path                                 |
| ------------------ | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| $\pi_0$-FAST-DROID | Inference               | $\pi_0$-FAST model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/): can perform a wide range of simple table-top manipulation tasks 0-shot in new scenes on the DROID robot platform                              | `gs://openpi-assets/checkpoints/pi0_fast_droid` |
| $\pi_0$-DROID      | Fine-Tuning             | $\pi_0$ model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/): faster inference than $\pi_0$-FAST-DROID, but may not follow language commands as well                                                             | `gs://openpi-assets/checkpoints/pi0_droid`      |
| $\pi_{0.5}$-DROID  | Inference / Fine-Tuning | $\pi_{0.5}$ model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/) with [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation): fast inference and good language-following | `gs://openpi-assets/checkpoints/pi05_droid`     |

By default, checkpoints are automatically downloaded from `gs://openpi-assets` and are cached in `~/.cache/openpi` when needed. You can overwrite the download path by setting the `OPENPI_DATA_HOME` environment variable.

## Running Inference for a Pre-Trained Model

Our pre-trained model checkpoints can be run with a few lines of code (here our $\pi_0$-FAST-DROID model):

```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")

# Create a trained policy.
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference on a dummy example.
example = {
    "observation/exterior_image_1_left": ...,
    "observation/wrist_image_left": ...,
    ...
    "prompt": "pick up the fork"
}
action_chunk = policy.infer(example)["actions"]
```

You can also test this out in the [example notebook](examples/inference.ipynb).

We provide detailed step-by-step examples for running inference of our pre-trained checkpoints on [DROID](examples/droid/README.md) and [ALOHA](examples/aloha_real/README.md) robots.

**Remote Inference**: The client package (`xense-client`) provides a websocket-based policy client so that model inference can run on a more powerful remote GPU server while the robot runtime streams observations and receives action chunks in real time. See `examples/simple_client/` for a minimal reference implementation.

**Test inference without a robot**: We provide a [script](examples/simple_client/README.md) for testing inference without a robot. This script will generate a random observation and run inference with the model. See [here](examples/simple_client/README.md) for more details.

## Fine-Tuning Base Models on Your Own Data

We will explain how to fine-tune a base model on your own data using examples from the DROID dataset and Xense platform. We will explain three steps:

1. Convert your data to a LeRobot dataset (which we use for training)
2. Defining training configs and running training
3. Spinning up a policy server and running inference

### 1. Convert your data to a LeRobot dataset

For training, we use the LeRobot dataset format. You can convert your own data to this format by following the LeRobot documentation. We provide example conversion scripts for the DROID dataset in the [`examples/droid`](examples/droid) directory.

### 2. Defining training configs and running training

A training config is **one YAML file per task**, resolved by name through
`get_config(name)`. Per-user configs in `configs/<name>.yaml` are gitignored;
shared templates live in `configs/_examples/<name>.yaml`. See
[`configs/README.md`](configs/README.md) for the schema and
[`docs/yaml_config_changelog.md`](docs/yaml_config_changelog.md) for design notes.

Lookup order: `configs/<name>.yaml` → `configs/_examples/<name>.yaml` →
generated configs. First match wins. The only configs still built in Python are
the RoboArena baselines (`paligemma_*_droid`), which pass tokenizer classes and
lambdas that can't be serialized; see `config._generated_configs`.

Building blocks:

- Data transforms: Define the data mapping from your environment to the model (see [`droid_policy.py`](src/openpi/policies/droid_policy.py) or [`xtac_umi_policy.py`](src/openpi/policies/xtac_umi_policy.py) for examples)
- `DataConfig`: Defines how to process raw data from LeRobot dataset for training
- `TrainConfig`: Defines fine-tuning hyperparameters, data config, and weight loader

#### Defining a new training config in YAML

Copy the closest example from `configs/_examples/` and edit it. For a personal
in-flight experiment, put the new file directly under `configs/` (it will be
gitignored). For something you want to share with the team, put it under
`configs/_examples/` and open a PR.

**Reference:** [`configs/_examples/_FULL_REFERENCE.yaml`](configs/_examples/_FULL_REFERENCE.yaml)
lists every `TrainConfig` field, every registered class for each polymorphic
slot (`model.type`, `data.type`, `weight_loader.type`, etc.), and the current
default for each value. Open it alongside your real config when you need to
look up "what does field X do" or "what else can I put in `data.type`".

**LoRA fine-tuning:** set `model.paligemma_variant` and/or
`model.action_expert_variant` to a `*_lora` value (e.g. `gemma_2b_lora`,
`gemma_300m_lora`). The YAML loader detects the `lora` substring and
auto-derives the correct `freeze_filter` from
`Pi0Config.get_freeze_filter()` — you don't need to (and can't) write a
flax filter tree in YAML. See
[`pi05_base_bi_flexiv_pack_6_cosmetic_bottles_lora.yaml`](configs/_examples/pi05_base_bi_flexiv_pack_6_cosmetic_bottles_lora.yaml)
for a complete LoRA example.

```yaml
# configs/my_task.yaml  (filename stem = config name; do not put `name:` inside)

model:
  type: Pi0Config # registered in src/openpi/training/registry.py
  pi05: true
  paligemma_variant: gemma_2b
  action_expert_variant: gemma_300m
  enable_training_time_rtc: true
  max_delay: 10

data:
  type: LeRobotBiFlexivDataConfig
  repo_id: Xense/<your_dataset>
  use_delta_cartesian_actions: true
  default_prompt: "Describe the task here."
  base_config:
    prompt_from_task: true

weight_loader:
  type: CheckpointWeightLoader
  params_path: gs://openpi-assets/checkpoints/pi05_base/params

batch_size: 256
num_train_steps: 40000
num_workers: 64
fsdp_devices: 8
```

Then use it exactly like any other config:

```bash
python scripts/compute_norm_stats.py --config-name my_task
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  python scripts/train.py my_task \
    --exp-name=my_exp \
    --overwrite
python scripts/serve_policy.py policy:checkpoint --policy.config=my_task --policy.dir=checkpoints/my_task/my_exp/<step>
```

For the 8×H100 FSDP launch:

```bash
env -u LD_LIBRARY_PATH XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  python scripts/train.py my_task \
    --exp-name=my_exp \
    --overwrite
```

Do **not** set `XLA_FLAGS` for training. The XLA collective combining and pipelining
flags previously recommended here made FSDP training return wrong loss and gradients
(JAX 0.5.3, 8×H200, FSDP 8) and have been retired; see
[docs/training-optimization.md](docs/training-optimization.md).

Do **not** prepend `$CONDA_PREFIX/lib` to `LD_LIBRARY_PATH`. The supported
environment uses the pip CUDA 12.8 stack installed by `lerobot-xense`, and JAX shares
whichever cuDNN the torch wheel brings in (torch pins `nvidia-cudnn-cu12` exactly;
`jax-cuda12-plugin` only asks for `>=9.1,<10`). Before training, run
`python scripts/check_cuda_stack.py`; it checks loaded CUDA library sources and versions,
including mixed cuDNN dispatcher/engine libraries. Library checks do not validate training
numerics or convergence.

JAX Gemma attention uses the explicit implementation for training and inference.
Existing checkpoint weights remain compatible. Remove the retired attention options from
local training and serving YAMLs before upgrading; old options raise a configuration error.
This implementation cleanup does not fix training NaNs.

Use `--overwrite` only for a new run that may replace an existing experiment directory;
use `--resume` to preserve and continue an existing run. See
[`docs/training-optimization.md`](docs/training-optimization.md)
for configuration migration, retained optimizations, and performance validation.

⚠️ Before committing a YAML into `configs/_examples/`, scrub any machine-local
absolute paths from `weight_loader.params_path` (e.g. `/home/<you>/...`). Use
upstream URLs (`gs://openpi-assets/...`) or paths that every contributor can
resolve.

If you need to add a brand-new model class or data factory, register its string
name in [`src/openpi/training/registry.py`](src/openpi/training/registry.py)
first — then any YAML can reference it via `type: <YourClass>`.

#### Checking a config you just wrote

```bash
pytest src/openpi/training/config_yaml_test.py   # parses, and carries no machine-local paths
python scripts/train.py --help                   # your config name should appear in the list
```

To turn a config that only exists in Python (a RoboArena baseline, or one you
assembled in a REPL) into a YAML file:

```bash
python scripts/dump_config_to_yaml.py <name> --output-dir configs
```

#### Running training

Before we can run training, we need to compute the normalization statistics for the training data. Run the script below with the name of your training config (e.g., for Xense):

```bash
python scripts/compute_norm_stats.py --config-name pi05_base_xtac_umi_pick_up_cube_0807_h200
```

Now we can kick off training with the following command (the `--overwrite` flag is used to overwrite existing checkpoints if you rerun fine-tuning with the same config):

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  python scripts/train.py pi05_base_xtac_umi_pick_up_cube_0807_h200 \
    --exp-name=my_experiment \
    --overwrite
```

The command will log training progress to the console and save checkpoints to the `checkpoints` directory. You can also monitor training progress on the Weights & Biases dashboard. For maximally using the GPU memory, set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` before running training -- this enables JAX to use up to 90% of the GPU memory (vs. the default of 75%).

**Note:** We provide functionality for _reloading_ normalization statistics for state / action normalization from pre-training. This can be beneficial if you are fine-tuning to a new task on a robot that was part of our pre-training mixture.

### 3. Spinning up a policy server and running inference

Once training is complete, we can run inference by spinning up a policy server and then querying it from your robot runtime. Launching a model server is easy (we use the checkpoint for iteration 20,000 for this example, modify as needed):

```bash
python scripts/serve_policy.py policy:checkpoint --policy.config=pi05_base_xtac_umi_pick_up_cube_0807_h200 --policy.dir=checkpoints/pi05_base_xtac_umi_pick_up_cube_0807_h200/my_experiment/19999
```

This will spin up a server that listens on port 8000 and waits for observations to be sent to it. We can then run an evaluation script (or robot runtime) that queries the server.

For more detailed examples of running inference on specific platforms, see:

- [DROID README](examples/droid/README.md) for DROID platform
- [BiARX5 README](examples/bi_arx5_real/README.md) for Xense platform

If you want to embed a policy server call in your own robot runtime, take a look at the `xense-client` package at `packages/xense-client/` and the minimal reference in `examples/simple_client/`.

### More Examples

We provide more examples for how to fine-tune and run inference with our models on the ALOHA platform in the following READMEs:

## PyTorch Support

openpi now provides PyTorch implementations of π₀ and π₀.₅ models alongside the original JAX versions! The PyTorch implementation has been validated on the DROID benchmark (both inference and finetuning). A few features are currently not supported (this may change in the future):

- The π₀-FAST model
- Mixed precision training
- FSDP (fully-sharded data parallelism) training
- LoRA (low-rank adaptation) training
- EMA (exponential moving average) weights during training

### Setup

`pip install -e .` is sufficient. The PyTorch path uses `transformers>=5.5,<5.6`; Pi0-specific behavior (AdaRMS, activation precision, read-only KV cache) lives in `src/openpi/models_pytorch/transformers_compat/` and is imported directly by `gemma_pytorch.py`. The old `transformers_replace/` copy-into-site-packages workflow has been removed.

### Converting JAX Models to PyTorch

To convert a JAX model checkpoint to PyTorch format:

```bash
python examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir /path/to/jax/checkpoint \
    --config_name <config name> \
    --output_path /path/to/converted/pytorch/checkpoint
```

### Running Inference with PyTorch

The PyTorch implementation uses the same API as the JAX version - you only need to change the checkpoint path to point to the converted PyTorch model:

```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = "/path/to/converted/pytorch/checkpoint"

# Create a trained policy (automatically detects PyTorch format)
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference (same API as JAX)
action_chunk = policy.infer(example)["actions"]
```

### Policy Server with PyTorch

The policy server works identically with PyTorch models - just point to the converted checkpoint directory:

```bash
python scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_droid \
    --policy.dir=/path/to/converted/pytorch/checkpoint
```

### Finetuning with PyTorch

To finetune a model in PyTorch:

1. Convert the JAX base model to PyTorch format:

   ```bash
   python examples/convert_jax_model_to_pytorch.py \
       --config_name <config name> \
       --checkpoint_dir /path/to/jax/base/model \
       --output_path /path/to/pytorch/base/model
   ```

2. Specify the converted PyTorch model path in your config using `pytorch_weight_path`

3. Launch training using one of these modes:

```bash
# Single GPU training:
python scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>

# Example:
python scripts/train_pytorch.py debug --exp_name pytorch_test
python scripts/train_pytorch.py debug --exp_name pytorch_test --resume  # Resume from latest checkpoint

# Multi-GPU training (single node):
torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>

# Example using debug config:
torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py debug --exp_name pytorch_ddp_test
torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py debug --exp_name pytorch_ddp_test --resume

# Multi-Node Training:
torchrun \
    --nnodes=<num_nodes> \
    --nproc_per_node=<gpus_per_node> \
    --node_rank=<rank_of_node> \
    --master_addr=<master_ip> \
    --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>
```

### Precision Settings

JAX and PyTorch implementations handle precision as follows:

**JAX:**

1. Inference: most weights and computations in bfloat16, with a few computations in float32 for stability
2. Training: defaults to mixed precision: weights and gradients in float32, (most) activations and computations in bfloat16. You can change to full float32 training by setting `dtype` to float32 in the config.

**PyTorch:**

1. Inference: matches JAX -- most weights and computations in bfloat16, with a few weights converted to float32 for stability
2. Training: supports either full bfloat16 (default) or full float32. You can change it by setting `pytorch_training_precision` in the config. bfloat16 uses less memory but exhibits higher losses compared to float32. Mixed precision is not yet supported.

With torch.compile, inference speed is comparable between JAX and PyTorch.

## Troubleshooting

We will collect common issues and their solutions here. If you encounter an issue, please check here first. If you can't find a solution, please file an issue on the repo.

| Issue                                  | Resolution                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dependency conflicts                   | Make sure you are in the `lerobot-xense` mamba environment, then run `GIT_LFS_SKIP_SMUDGE=1 pip install -e .` to install openpi.                                                                                                                                                                                                                                                                                                                                                                                    |
| Training runs out of GPU memory        | Make sure you set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` (or higher) before running training to allow JAX to use more GPU memory. You can also use `--fsdp-devices <n>` where `<n>` is your number of GPUs, to enable [fully-sharded data parallelism](https://engineering.fb.com/2021/07/15/open-source/fsdp/), which reduces memory usage in exchange for slower training (the amount of slowdown depends on your particular setup). If you are still running out of memory, you may way to consider disabling EMA. |
| Policy server connection errors        | Check that the server is running and listening on the expected port. Verify network connectivity and firewall settings between client and server.                                                                                                                                                                                                                                                                                                                                                                   |
| Missing norm stats error when training | Run `scripts/compute_norm_stats.py` with your config name before starting training.                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Dataset download fails                 | Check your internet connection. For HuggingFace datasets, ensure you're logged in (`huggingface-cli login`).                                                                                                                                                                                                                                                                                                                                                                                                        |
| CUDA/GPU errors                        | Verify NVIDIA drivers are installed correctly. For Docker, ensure nvidia-container-toolkit is installed. Check GPU compatibility. You do NOT need CUDA libraries installed at a system level --- they will be installed via pip as part of openpi's dependencies. You may even want to try _uninstalling_ system CUDA libraries if you run into CUDA issues, since system libraries can sometimes cause conflicts.                                                                                                  |
| Import errors when running examples    | Make sure you've installed all dependencies with `pip install -e .`. Some examples may have additional requirements listed in their READMEs.                                                                                                                                                                                                                                                                                                                                                                        |
| Action dimensions mismatch             | Verify your data processing transforms match the expected input/output dimensions of your robot. Check the action space definitions in your policy classes.                                                                                                                                                                                                                                                                                                                                                         |
| Diverging training loss                | Check the `q01`, `q99`, and `std` values in `norm_stats.json` for your dataset. Certain dimensions that are rarely used can end up with very small `q01`, `q99`, or `std` values, leading to huge states and actions after normalization. You can manually adjust the norm stats as a workaround.                                                                                                                                                                                                                   |

---

## 🤖 Xense Platform Training & Deployment

This section contains production-ready commands for training and deploying models on Xense Robotics platforms.

### Platform Overview

- **BiARX5**: Bi-manual ARX-5 robot setup with parallel grippers
- **BiFlexiv**: Dual-arm Flexiv Rizon4 real-time setup

### Environment Variables (optional, for multi-GPU / offline datasets)

```bash
# Offline mode for locally-cached HuggingFace datasets
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# NCCL settings for multi-GPU training on hosts without NVLink/IB
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_IB_DISABLE=1
```

### Training Commands (latest per platform)

#### BiARX5 — training-time RTC

```bash
python scripts/compute_norm_stats.py --config-name tie_shoes_50_episodes_no_adjust_training_time_rtc_0426_h100
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py \
    tie_shoes_50_episodes_no_adjust_training_time_rtc_0426_h100 \
    --exp-name=tie_shoes_50_episodes_no_adjust_training_time_rtc_0426_h100 --overwrite
```

#### BiFlexiv — assemble box with phone stand

```bash
python scripts/compute_norm_stats.py --config-name pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0422_merged_fixed_h100
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py \
    pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0422_merged_fixed_h100 \
    --exp-name=pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0422_merged_fixed_h100_0422 --overwrite

python scripts/compute_norm_stats.py --config-name pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0430_merged_fixed_h100
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py \
    pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0430_merged_fixed_h100 \
    --exp-name=pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0430_merged_fixed_h100_0430 --overwrite

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py \
    pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0430_merged_fixed_h100 \
    --exp-name=pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0430_merged_fixed_h100_0510 --overwrite
```

#### BiFlexiv - shoe_insole_retrieval_and_packing_0

```bash
python scripts/compute_norm_stats.py --config-name pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py \
    pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100 \
    --exp-name=pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100_0516 --overwrite

python scripts/compute_norm_stats.py --config-name pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py \
    pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100 \
    --exp-name=pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100_0519 --overwrite
```

#### BiFlexiv - shoe_insole_retrieval_and_packing_1

```bash
python scripts/compute_norm_stats.py --config-name pi05_base_bi_flexiv_newbalance_shoe_insole_retrieval_and_packing_0616_h100
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py \
    pi05_base_bi_flexiv_newbalance_shoe_insole_retrieval_and_packing_0616_h100 \
    --exp-name=pi05_base_bi_flexiv_newbalance_shoe_insole_retrieval_and_packing_0616_h100_0626 --overwrite
```

#### BiFlexiv - bag_inspection_0611

```bash
python scripts/compute_norm_stats.py --config-name pi05_base_bi_flexiv_bag_inspection_0611_h100
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py \
    pi05_base_bi_flexiv_bag_inspection_0611_h100 \
    --exp-name=pi05_base_bi_flexiv_bag_inspection_0611_h100_0625 --overwrite
```

### Deployment Commands (latest per platform)

#### BiFlexiv — assemble box inference

```bash
python scripts/serve_policy.py \
    --default-prompt="assemble the box with the phone stand" \
    policy:checkpoint \
    --policy.config=pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0422_merged_fixed_h100 \
    --policy.dir=checkpoints/pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0422_merged_fixed_h100/pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0422_merged_fixed_h100_0422/79999

python scripts/serve_policy.py \
    --default-prompt="assemble the box with the phone stand" \
    policy:checkpoint \
    --policy.config=pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0430_merged_fixed_h100 \
    --policy.dir=checkpoints/pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0430_merged_fixed_h100/pi05_base_bi_flexiv_assemble_box_with_phone_stand_lora_0430_merged_fixed_h100_0430/79999

python scripts/serve_policy.py \
    --default-prompt="Pick up the inspection probe, press it on each red-marked spot on the whiteboard one by one, put down the probe, pick up the eraser, and wipe off all the red marks." \
    policy:checkpoint \
    --policy.config=pi05_base_bi_flexiv_whiteboard_inspect_rtc_1023_h100 \
    --policy.dir=checkpoints/pi05_base_bi_flexiv_whiteboard_inspect_rtc_1023_h100/<exp_name>/39999

python scripts/serve_policy.py \
    --default-prompt="put the yellow cube and the purple cube into the box." \
    policy:checkpoint \
    --policy.config=pi05_base_xtac_umi_g1_pick_place_fwd04_1120_h100 \
    --policy.dir=checkpoints/pi05_base_xtac_umi_g1_pick_place_fwd04_1120_h100/<exp_name>/59999

```

#### BiFlexiv - shoe_insole_retrieval_and_packing_0 inference

```bash
python scripts/serve_policy.py \
    --default-prompt="retrieve the shoe insole from the box and pack it into the shoe" \
    policy:checkpoint \
    --policy.config=pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100 \
    --policy.dir=checkpoints/pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100/pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100_0519/39999
```

```bash
python scripts/serve_policy.py \
    --default-prompt="retrieve the shoe insole from the box and pack it into the shoe" \
    policy:checkpoint \
    --policy.config=pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100 \
    --policy.dir=checkpoints/pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100/pi05_base_bi_flexiv_shoe_insole_retrieval_and_packing_0515_h100_0520/39999
```

#### BiFlexiv - newbalance_shoe_insole_retrieval_and_packing_0606 inference

```bash
python scripts/serve_policy.py \
    --default-prompt="Take the shoe out of the shoebox, open the shoe tongue, remove and reinsert the insole, then place the shoe into the shoebox." \
    policy:checkpoint \
    --policy.config=pi05_base_bi_flexiv_newbalance_shoe_insole_retrieval_and_packing_0616_h100 \
    --policy.dir=checkpoints/pi05_base_bi_flexiv_newbalance_shoe_insole_retrieval_and_packing_0616_h100/pi05_base_bi_flexiv_newbalance_shoe_insole_retrieval_and_packing_0616_h100_0701/77000
```

#### BiFlexiv - bag_inspection_0611 inference

```bash
python scripts/serve_policy.py \
    --default-prompt="Pick up the bag, open it, inspect its contents, close it, and place it on the opposite side." \
    policy:checkpoint \
    --policy.config=pi05_base_bi_flexiv_bag_inspection_0611_h100 \
    --policy.dir=checkpoints/pi05_base_bi_flexiv_bag_inspection_0611_h100/pi05_base_bi_flexiv_bag_inspection_0611_h100_0611/59999
```

### Running the robot client

A launch is described by two YAML files, so the command line stays short:

- **Recipe** — the bench: arm SNs, start/home poses, cameras, gripper block.
  `examples/<example>/recipes/`, selected with `--args.robot-recipe`.
- **Run** — everything else: policy server, RTC, recording, obs streaming,
  control-loop tuning. `examples/<example>/runs/`, selected with `--args.run`.

```bash
# One line: the run file names the bench and presets every flag.
python -m examples.bi_flexiv_rizon4_rt.main --args.run dewu-shoe-insole

# Any flag still overrides the file, for a one-off.
python -m examples.bi_flexiv_rizon4_rt.main --args.run dewu-shoe-insole --args.dry-run

# BiARX5 with tactile sensors.
python -m examples.bi_arx5_real.main --args.run tactile --args.host 192.168.2.215
```

Precedence is `dataclass defaults < run YAML < CLI flags`, and `--help` shows the
values actually in effect once a run file is applied. Every flag still works on
its own, exactly as before — a run file is optional:

```bash
# BiFlexiv RT with RTC enabled, all on the CLI. --args.robot-recipe names the
# physical bench; it replaced --args.bi-mount-type, which indexed a stations/
# table lerobot removed.
python -m examples.bi_flexiv_rizon4_rt.main \
    --args.robot-recipe forward-04 \
    --args.host 192.168.142.158 \
    --args.port 8000 \
    --args.inner-control-hz 1000 \
    --args.interpolate-cmds \
    --args.runtime-hz 30 \
    --args.rtc-enabled \
    --args.dry-run
```

See [`examples/bi_flexiv_rizon4_rt/runs/README.md`](examples/bi_flexiv_rizon4_rt/runs/README.md)
for how to write one.

### BiFlexiv RT forward mount + dewu video switch — full 3-machine demo

The shoe-insole packing demo runs across three machines: the **inference server**
(RTX 5090 GPU, runs the VLA), the **screen PC** (video-playback laptop — detection

- seamless scene-video switching + browser display), and the **robot host**
  (Flexiv Rizon4 ×2 control loop, which forwards the head camera + state to the
  screen PC). Start them in this order; see
  [`examples/dewu_video_switch/README.md`](examples/dewu_video_switch/README.md)
  for the full architecture.

**① Inference server — run on the server side**

```bash
python scripts/serve_policy.py \
    --default-prompt="Take the shoe out of the shoebox, open the shoe tongue, remove and reinsert the insole, then place the shoe into the shoebox." \
    policy:checkpoint \
    --policy.config=pi05_base_bi_flexiv_newbalance_shoe_insole_retrieval_and_packing_0616_h100 \
    --policy.dir=checkpoints/pi05_base_bi_flexiv_newbalance_shoe_insole_retrieval_and_packing_0616_h100/pi05_base_bi_flexiv_newbalance_shoe_insole_retrieval_and_packing_0616_h100_0701/77000
```

**② Screen PC (video-playback laptop) — run on the screen pc side**

```bash
# Detection + seamless video player + switch ws
# (serves web/ on :8080, switch ws :9101, obs ws :9100)
python -m examples.dewu_video_switch.app \
    --detector shoe_sm \
    --detector-config examples/dewu_video_switch/shoe_sm.json \
    --save-blue-frames

# then open the display in a browser:  http://<screen-pc-ip>:8080
```

**③ Robot host — run on the robot side**

```bash
# --args.subscribe / --args.subscribe-url wire the robot's head camera + state to
# the screen PC (②) so the on-screen scene video switches with the real inspection.
# (Note: --args.subscribe is the detection-data stream — unrelated to the
# --args.robot-recipe bench selection below.)
# --args.subscribe BLOCKS at startup until ② is reachable (handshake, like the
# VLA client waits for the inference server), so start ② before this. Add
# --args.subscribe-handshake-timeout <s> to abort instead of waiting forever.
#
# All of that is preset in examples/bi_flexiv_rizon4_rt/runs/dewu-shoe-insole.yaml;
# edit the host and subscribe-url in that file to match your two machines.
python -m examples.bi_flexiv_rizon4_rt.main --args.run dewu-shoe-insole

# First time on a new bench, look before you leap:
python -m examples.bi_flexiv_rizon4_rt.main --args.run dewu-shoe-insole --args.dry-run
```

Keep a log of a run you intend to debug afterwards:

```bash
python -m examples.bi_flexiv_rizon4_rt.main --args.run dewu-shoe-insole \
    2>&1 | tee ~/rt_diag_$(date +%F_%H%M).log
```

---

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This repository is based on the original [OpenPI](https://github.com/Physical-Intelligence/openpi) project by Physical Intelligence. We thank the Physical Intelligence team for open-sourcing their excellent work on vision-language-action models.
