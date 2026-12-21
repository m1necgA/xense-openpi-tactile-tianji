# 归档 / 过期：不是本仓 Stage 1 现状

> **归档声明（2026-12-21）**：本文记录的是 a800 上另一条 N0-VTLA Stage 1 训练线（`/mnt/data/vtla-stage1-taccap-20261124/scripts/`，`from n0vtla.models import model`）。本仓没有 `train_stage1.py`、`fast_video.py`、`n0vtla`。本仓 `_collate_fn` 已返回 Torch 张量，不能再用本文的 numpy collate 描述当前 loader。下文原文保留，只供追溯。

# Stage 1 训练脚本修改记录（2026-12-04）

本文记录 a800 上 Stage 1 训练脚本的两项修改：数据加载提速，以及每个 epoch 重新洗牌。

- **状态**：代码已替换，CPU 检查和 8 卡 GPU 试跑都已通过（见“验证情况”）。
- **生效范围**：下一次启动的训练。修改时正在跑的 `stage1-umi-huber-scratch-b384-20261129-1051` 用的是旧代码，已于 12 月 4 日 20:18（北京时间）正常跑完 20000 步。
- **实测效果**：每步 12.7–12.8 秒（旧 run 全程平均 21.8 秒），约 1.7 倍；20000 步约 71 小时（原来约 121 小时）。

## 文件与备份

目录：a800 的 `/mnt/data/vtla-stage1-taccap-20261124/scripts/`

| 文件 | 改动 | 修改后 md5 | 备份 | 备份 md5 |
|---|---|---|---|---|
| `train_stage1.py` | +118 行 / -4 行 | `8fbaab54…` | `train_stage1.py.bak-20261204` | `4023a5f1…` |
| `fast_video.py` | +11 行 / -3 行 | `4a981a1d…` | `fast_video.py.bak-20261204` | `291dc7ee…` |

另有 `train_stage1.py.bak-20261204-shm-v1`（md5 `01ed285d…`）：第一版新加载器，退出时 worker 会 abort，只留作对照，不要用。

没有改动的：N0-VTLA 共享库（`data_loader.py`、`model.py` 等）、启动脚本 `launch_umi_stage1_round2.sh`、同目录其他脚本。

## 要解决的两个问题

1. **速度**：每步 21.8 秒里，GPU 真正计算约 12 秒，其余约 10 秒在等数据或等最慢的那张卡。原因是每个 batch（0.87 GB）经管道传给训练主线程，并且在 CPU 上转成 float32（3.5 GB）后才拷到 GPU。
2. **数据重复**：采样器从未调用 `set_epoch`，focus 替换又是下标的固定哈希，所以每个 epoch（6233 步）的 batch 完全相同，约一半下标对应的帧每遍都被换掉。

## 一、`fast_video.py`

只改了 `EpisodeSubset` 类，让 focus 替换随 epoch 变化。

### 1. `_remap`：哈希里加入 epoch

修改前：

```python
def _remap(self, i: int) -> int:
    h = (i + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
```

修改后：

```python
def _remap(self, i: int, epoch: int = 0) -> int:
    h = (i + 0x9E3779B97F4A7C15 + epoch * 0xD6E8FEB86659FD93) & 0xFFFFFFFFFFFFFFFF
```

后面的混合步骤和“低 16 位决定换不换、高位决定换成哪一帧”的规则没有变。`epoch` 为 0 时结果与原来完全相同。

### 2. `__getitem__`：接受 `(epoch, index)` 形式的下标

修改前：

```python
def __getitem__(self, index):
    install()
    i = int(index.__index__())
    if i < 0 or i >= len(self):
        raise IndexError(i)
    if self._focus is not None:
        i = self._remap(i)
```

修改后：

```python
def __getitem__(self, index):
    install()
    epoch = 0
    if isinstance(index, tuple):
        epoch, index = index
    i = int(index.__index__())
    if i < 0 or i >= len(self):
        raise IndexError(i)
    if self._focus is not None:
        i = self._remap(i, epoch)
```

收到普通整数下标时按 epoch 0 处理，所以其他调用它的脚本行为不变。类的说明文字里补了一段解释。

## 二、`train_stage1.py`

### 1. 新增导入

```python
from n0vtla.models import model as _model
```

用于在脚本里直接调用 `Observation.from_dict`。

### 2. 新增 `EpochSampler`：每个 epoch 重新洗牌

```python
class EpochSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, world: int, rank: int, batch: int, *, reshuffle: bool, start_step: int = 0):
        self._inner = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world, rank=rank, shuffle=True, drop_last=True)
        self._batch = batch
        self._reshuffle = reshuffle
        self.steps_per_epoch = len(self._inner) // batch
        self._epoch, self._skip = divmod(start_step, self.steps_per_epoch)

    def __iter__(self):
        epoch, skip = self._epoch, self._skip * self._batch
        self._epoch, self._skip = epoch + 1, 0
        tag = epoch if self._reshuffle else 0
        self._inner.set_epoch(tag)
        for n, i in enumerate(self._inner):
            if n >= skip:
                yield tag, i

    def __len__(self) -> int:
        return len(self._inner)
```

- 内部仍是原来的 `DistributedSampler`，参数不变。
- 每开始一遍调用一次 `set_epoch`，洗牌结果随遍数变化。
- 发出的是 `(epoch, index)`，`EpisodeSubset` 据此改变 focus 替换。
- `reshuffle=False` 时每遍都发 `(0, index)`，等同于旧行为。
- `start_step` 用于续训：算出处在第几遍的第几步，跳过已经用过的部分。

### 3. 新增 `_collate_shared`：batch 走共享内存

```python
def _collate_shared(items):
    batch = jax.tree.map(
        lambda *xs: torch.from_numpy(np.stack([np.asarray(x) for x in xs], axis=0)).share_memory_(), *items
    )
    _LATEST_BATCH[:] = [batch]
    return batch


_LATEST_BATCH: list = []
```

与库里的 `_collate_fn` 相比，数值完全相同，多了三件事：

- `torch.from_numpy(...)`：worker 交出的是 torch 张量，管道里只传句柄；numpy 数组则是整个内容过管道。
- `.share_memory_()`：在 worker 自己的线程里就把数据放进共享内存。
- `_LATEST_BATCH`：worker 留住自己最近做好的一个 batch，做下一个时才放掉上一个。

后两条是试跑后补的。第一版只有 `torch.from_numpy`，40 步试跑数值和速度都对，但退出时每个 rank 有 worker 报 `terminate called without an active exception`，DataLoader 随后报 worker 被 Aborted（退出码仍是 0，结果完整）。原因：往共享内存拷贝和释放张量都发生在 worker 的队列后台线程里，torch 做这两件事时会放开 GIL；worker 退出时这个线程正停在 C++ 代码中，被强制结束就触发 abort。崩溃时的调用栈是 `THPVariable_subclass_dealloc → PyEval_RestoreThread → pthread_exit`。改成现在这样后，后台线程既不拷贝也不释放张量。

### 4. 新增 `build_loader`：脚本自己构建 DataLoader

```python
def build_loader(config, rank, world, *, reshuffle, start_step=0):
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info("data_config: %s", data_config)
    dataset = _data.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = _data.transform_dataset(dataset, data_config)
    local_batch = config.batch_size // world
    logging.info("local_batch_size: %d", local_batch)
    sampler = EpochSampler(dataset, world, rank, local_batch, reshuffle=reshuffle, start_step=start_step)
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=local_batch,
        sampler=sampler,
        num_workers=config.num_workers,
        multiprocessing_context="spawn" if config.num_workers > 0 else None,
        persistent_workers=config.num_workers > 0,
        collate_fn=_collate_shared,
        worker_init_fn=_data._worker_init_fn,
        drop_last=True,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, sampler
```

数据集、变换、每卡 batch 大小、worker 数、随机种子都照搬库里 `create_data_loader` 的做法。不同之处有三点：

| 项目 | 原加载器 | `build_loader` |
|---|---|---|
| 采样器 | `DistributedSampler`，不调用 `set_epoch` | `EpochSampler` |
| collate | `_collate_fn`，产出 numpy | `_collate_shared`，产出 torch 张量 |
| `pin_memory` | 关 | 开 |

交付顺序没有改，仍是按采样器顺序（`in_order` 保持默认值）。

### 5. 新增 `forever`

```python
def forever(loader):
    while True:
        yield from loader
```

一遍取完后自动开始下一遍，代替库里 `TorchDataLoader.__iter__` 的循环。

### 6. 新增两个命令行参数

```python
ap.add_argument("--loader", choices=("shm", "legacy"), default="shm", ...)
ap.add_argument("--reshuffle-epochs", action=argparse.BooleanOptionalAction, default=True, ...)
```

| 写法 | 速度 | 数据 |
|---|---|---|
| 不加参数 | 新方式 | 每遍重新洗牌 |
| `--no-reshuffle-epochs` | 新方式 | 每遍重复第 0 遍，与以前一样 |
| `--loader legacy` | 与以前一样 | 与以前一样 |

`--loader legacy` 时 `--reshuffle-epochs` 不起作用。

### 7. 创建加载器的位置

修改前：

```python
loader = _data.create_data_loader(config, framework="pytorch", shuffle=True)
```

修改后：

```python
if args.loader == "legacy":
    stream = iter(_data.create_data_loader(config, framework="pytorch", shuffle=True))
else:
    loader, sampler = build_loader(config, rank, world, reshuffle=args.reshuffle_epochs, start_step=resume_step)
    stream = forever(loader)
    logging.info("shm loader: %d steps per epoch, %s; starting in epoch %d", sampler.steps_per_epoch,
                 "reshuffled every epoch" if args.reshuffle_epochs else "epoch 0 repeated",
                 resume_step // sampler.steps_per_epoch)
```

### 8. 训练循环取数据：先上 GPU，再转 float

修改前：

```python
for observation, _actions in loader:
    data_s = time.time() - t_fetch
    if step >= args.steps or (args.max_steps_smoke and step >= args.max_steps_smoke):
        break
    observation = jax.tree.map(lambda x: x.to(device, non_blocking=True), observation)
```

修改后：

```python
for item in stream:
    data_s = time.time() - t_fetch
    if step >= args.steps or (args.max_steps_smoke and step >= args.max_steps_smoke):
        break
    if args.loader == "legacy":
        observation = jax.tree.map(lambda x: x.to(device, non_blocking=True), item[0])
    else:
        # The batch crosses as uint8; from_dict's conversion to [-1, 1] float then runs on the GPU.
        observation = _model.Observation.from_dict(
            jax.tree.map(lambda x: x.to(device, non_blocking=True), item))
    del item
```

- 原来：库里先在 CPU 上调用 `Observation.from_dict`（uint8 转 float32），脚本再把 3.5 GB 拷到 GPU。
- 现在：先把 0.87 GB 的 uint8 拷到 GPU，再调用同一个 `Observation.from_dict`，转换在 GPU 上做。

### 9. 新增日志指标 `data_s_max`

在 `step_s` 之后加：

```python
data_s_max = torch.tensor(data_s, device=device)
if distributed:
    dist.all_reduce(data_s_max, op=dist.ReduceOp.MAX)
```

并把它加入每步记录的指标：

```python
("data_s", data_s), ("data_s_max", data_s_max.item()), ("step_s", step_s)
```

`data_s` 只是 rank 0 等数据的时间，`data_s_max` 是 8 张卡里等得最久的那个。一步的快慢由最慢的卡决定，所以要看后者。它会出现在日志行和 `metrics.jsonl` 里。

## 行为变化

- **默认行为变了**：不加参数启动就是“新加载方式 + 每遍重新洗牌”。
- **第 0 遍不变**：前 6233 步的数据顺序和 focus 替换与旧代码一致。
- **6233 步之后不可逐步对比**：开启重新洗牌后，后面的 batch 与旧 run 不同。要对比就加 `--no-reshuffle-epochs`。
- **`--resume` 变了**：现在接着原来的数据位置继续；以前是从第 0 遍开头重来。
- **没变的**：模型、损失、优化器、学习率、batch 大小、图像增强。

启动示例（现有启动脚本会把多余参数原样传给 `train_stage1.py`）：

```bash
INIT_HEADS=none ./launch_umi_stage1_round2.sh                         # 新方式 + 重新洗牌
INIT_HEADS=none ./launch_umi_stage1_round2.sh --no-reshuffle-epochs   # 只提速，数据不变
INIT_HEADS=none ./launch_umi_stage1_round2.sh --loader legacy         # 完全旧行为
INIT_HEADS=none ./launch_umi_stage1_round2.sh --max-steps-smoke 40    # 冒烟测试
```

## 验证情况

已验证（只用 CPU，检查脚本 `check_stage1_loader.py`）：

- 8 个 rank 的第 0 遍顺序与不调用 `set_epoch` 的 `DistributedSampler` 逐项相同。
- 重新洗牌时第 1、2 遍顺序改变，8 个 rank 合起来仍然不重不漏地覆盖全部下标。
- 从任意一步续训，后面的 batch 序列与不中断时一致。
- epoch 0 的 focus 哈希在 20 万个下标上与原代码相同；每遍被替换的比例约 50%；同一下标连续 4 遍都被替换的比例约 6%（原来是 50%）。
- 小数据集经真实的 spawn worker 跑 3 遍共 186 个 batch：都在共享内存里，按采样器顺序到达。
- 真实数据集上取 3 个 batch（每个 4 条样本，rank 3，2 个 worker）：35 个字段与原 collate 逐位相同，`Observation.from_dict` 的结果也完全相同。

后来补的 CPU 检查：

- 退出时 abort 的复现脚本 `repro_exit_abort.py`（合成数据，14 个 worker，batch 0.87 GB）：第一版写法 3 次都 abort，现在的写法 6 次都没有。
- `check_epoch_boundary.py`，真实规模（19147876 帧，8 rank × 384，每遍 6233 步）：从第 0、6000、6232、6233、12470 步启动，8 个 rank 发出的下标都与 `DistributedSampler` 对应位置逐项相同，之后接着跑下一遍。
- 同一脚本，真实数据跨 epoch 边界取 3 个 batch（第 0 遍最后一个、第 1 遍头两个）：35 个字段与“原版读取代码按新哈希应读的帧”逐位相同；第 1 遍的 8 条样本里有 4 条换成了与第 0 遍不同的帧。

GPU 试跑（8 卡，参数与正式 run 相同，输出都在 `/tmp/stage1_smoke/`）：

| 试跑 | 内容 | 结果 |
|---|---|---|
| `smoke-shm` | 第一版，0→40 步 | 数值、速度正常；退出时 11 行 `terminate called`、8 条 worker Aborted |
| `smoke-legacy` | `--loader legacy`，4 步 | 退出干净，说明 abort 是新加载器带来的 |
| `smoke-shm2` | 现在的版本，0→40 步 | 数值与第一版逐位相同，退出干净 |
| `smoke-resume` | 现在的版本，`--resume` 正式 run 的 `step_006000`，跑到 6260 步 | 续训、跨 epoch 边界、退出都正常 |

- **数值**：第 20 步 loss 7.4208、第 40 步 6.7819；旧 run 是 7.4208、6.7820。
- **速度**：`data_s` 从约 5 秒降到 0.0005 秒，`data_s_max` 不超过 0.001 秒；`step_s` 12.7–12.8 秒；约 240 samples/s（旧 run 同一区间 146.5）。
- **显存**：每卡峰值 78.8 GB（旧 run 77.6 GB），续训那次 rank 0 到过 80.0 GB，总量 81.9 GB，没有 OOM，余量 2–3 GB。
- **续训位置**：6020–6220 步每 20 步的 `rec` 与旧 run 相差不超过 0.0002，loss 相差不超过 0.005（续训后增强用的随机数与旧 run 不同，所以不是逐位相同）。
- **epoch 边界**（第 6233 步）：切换时等了一次约 141 秒（旧 run 约 265 秒），之后恢复 12.7 秒/步；6240、6260 步 loss 为 4.3898、4.3825，旧 run 是 4.3918、4.3933。
- **一小时内的主机资源**：`/dev/shm` 稳定在 92 GB（上限 1008 GB）；训练进程最多 213 个打开文件、worker 最多 83 个（上限 1024）；共享内存统计在 251 GB 平了 33 分钟后升到 261 GB，再没变。

还没验证：

- 超过一小时的长时间运行。主机共享内存那一次 10 GB 的台阶没有查明原因，正式训练头几个小时看一眼 `free -g`。
- 每遍开头会停一次约 2 分钟（旧代码也有，更长），没有处理；20000 步里出现 3 次。

## 恢复

临时用旧行为：加 `--loader legacy`。

彻底撤销：

```bash
cd /mnt/data/vtla-stage1-taccap-20261124/scripts
cp -p train_stage1.py.bak-20261204 train_stage1.py
cp -p fast_video.py.bak-20261204 fast_video.py
```

## 其他位置

- 检查脚本和补丁副本：a800 的 `/tmp/stage1_patch/`（在 `/tmp` 下，重启后会丢）。
- GPU 试跑的脚本、日志、指标和监控记录：a800 的 `/tmp/stage1_smoke/`（同样在 `/tmp` 下）。
- 本机的源码副本：`/tmp/a800_diag/`（`orig/` 是修改前，`new/` 是修改后）。
