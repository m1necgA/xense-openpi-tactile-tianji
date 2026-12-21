# 视触觉传感器笔记：Sparsh、GS-PS 与 GelSight'17

查阅日期：2026-12-02。

三件事：Sparsh 这篇工作讲了什么、用了哪些传感器；XTac-UMI G1 上的千觉 GS-PS 和 GelSight'17 差在哪；「只做了单点法向力的标定」和 marker 各自是什么意思。

## Sparsh

Meta FAIR 与华盛顿大学、CMU 合作，CoRL 2024。目标是给视觉触觉传感器做一个通用的预训练触觉编码器，替代针对单一任务、单一传感器手工设计的感知模型。

| | 内容 |
|---|---|
| 方法 | 在无标签触觉图像上做自监督预训练，对比 MAE、DINO、DINOv2、JEPA，得到一族模型 |
| 数据 | 预训练用 46 万+ 张触觉图像，整理的数据集总量约 66.1 万样本 |
| 关键设计 | 背景差分（减去无接触参考帧）；把约 80 ms 时间窗内的多帧一起 token 化 |
| 基准 | TacBench 六个任务：力估计 T1、滑移检测 T2、位姿估计 T3、抓取稳定性 T4、织物识别 T5、Bead Maze 策略学习 T6 |
| 结论 | 比针对任务和传感器的端到端训练平均好 95.1%；Sparsh (DINO) 和 Sparsh (IJEPA) 最有竞争力 |
| 标注用量 | T1–T5 用 33% 标注数据，T6 用 50% |

冻结 Sparsh 后接一个 DPT 解码器，可以实时从触觉图像流预测法向力场和剪切力场。仓库提供 DIGIT 和 GelSight Mini 的实时 demo。

### 用到的传感器

| 传感器 | 预训练数据 | 下游任务 |
|---|---|---|
| DIGIT | YCB-Slide + 自采 Touch-Slide，约 36 万样本 | 力估计、滑移检测、位姿估计 |
| GelSight'17（带 marker） | Touch and Go | 抓取稳定性（Feeling of Success）、织物识别（Clothing） |
| GelSight Mini | ObjectFolder-Real 中的触觉图像 | 力估计、滑移检测 |

T6 用的是哪种传感器，查到的资料里没有写明。

预训练数据不包含千觉的传感器，迁移效果需要自己验证。加入新触觉数据时，README 要求补充该传感器的无接触背景图。

GelSight'17 的 Touch and Go 数据不做背景差分，原因是 marker 的偏移带着静态剪切信息。

Sparsh 的力标签是这样采的：半球、尖头、平头三种压头，先加随机法向载荷，再在凝胶上滑动 2 mm 加剪切，真值来自 ATI nano17。三轴都有真值。

## GS-PS 与 GelSight'17

XTac-UMI G1 左右指各装一个千觉 GS-PS 视触觉传感器。主文档站没写型号，只在硬件页列了 WS、OS、GS-PS-01；型号和参数来自 XTac-UMI G1 文档仓库的 `docs/product/specs.md` 和 GS-PS 产品页。

| 项目 | GS-PS | GelSight'17 |
|---|---|---|
| 成像方式 | 三色光 + 相机 | 多色光照 + 朗伯反射膜 + 相机，光度立体重建 |
| marker | 有，SDK 输出标记点位移 | 有，黑色 marker 跟踪面内剪切形变 |
| 图像分辨率 | raw `640×480`；落盘 rectify 横图 `400×700` | 640×480 |
| 帧率 | 规格 60Hz（产品页写 30–150Hz），PC 版默认 30fps 录制 | 未查到 |
| 接触面 | 传感面积 623mm²，柔性层 2–5mm，可更换 | 穹顶形凝胶面 |
| 力输出 | SDK 给六维合力、三维分布力、深度；量程 0–25N，合力精度 0.2N | 没有出厂力标定，力和滑移要自己推断或训练模型 |
| 定位 | 量产件，带 SDK 和数采流程 | 研究原型 |

成像原理是同一类，差别主要在产品化程度和自带的力输出。

文档没有明说 GS-PS 的接触面是平面还是曲面，只说 SDK「面向曲面、平面和指尖等」传感器。

### XTac-UMI 的触觉数据怎么落盘

- 落盘的是 `rectify` 流，即未做基线相减的校正图，一次只能选一种流落盘。默认 `tactile_output_types=["rectify"]`。
- 现行 PC 驱动默认直接录 `rectify`。`difference` 的基线在传感器 connect / init，不是 episode 第一帧。connect 时胶面上有压力，整段 difference 都会被减掉。深度通道在旋转后还会加 10 mm，避免后续 log 碰到 0。
- 文档明确不建议把落盘流改成 `difference`：差分是破坏性的，连接时压在胶上的力会被整段减掉。
- PC 版数采环境不带视触觉推理引擎，只能看图像，marker 位移、合力和深度要在单独的 `taccap` 环境里算。
- 采集只认 `xense-taccap-lerobot` ≥ 0.1.6。SDK 竖图 `(700, 400)` 经 `to_landscape` = `np.rot90(..., k=-1)` 存成横图 `(400, 700)`，与背包端 `RECTIFY_ROTATE_DEG = 270` 对齐。左右指走同一条旋转，没有按侧再 flip，也没有触觉裁剪。0.1.6 之前的旧驱动用 `np.transpose`，等于旋转后再左右翻转。旧集修复是整图左右翻转一次，不要再 `rot90`，也不要按左右指分别处理。新旧方向不要混进同一个数据集。驱动只旋转 `RECTIFY` / `DIFFERENCE` / `DEPTH`；`FORCE`、`MARKER_2D`、`FORCE_RESULTANT` 保持 SDK 原生坐标。

所以 Sparsh 的两种预处理（做背景差分、不做背景差分）在 XTac-UMI 数据上都能做。

## marker 是什么

marker 是印在或嵌在凝胶里的一组小标记点，通常排成点阵，相机隔着凝胶能直接看到。

反光膜本身均匀、没有纹理：

- 没有 marker 时，靠三色光的明暗只能算出表面法线和深度，即被压进去多深、压成什么形状。物体贴着凝胶横向拖动时，表面被带着平移但形状几乎不变，图像上看不出来。
- 有 marker 时，每个点是可跟踪的参考点，和无接触时的初始位置一比就得到面内位移场，进而推出切向力、扭转和滑移。

深度管法向，marker 位移管切向，合起来才是完整的三维形变。

千觉这边的对应物：

- SDK 的 `Marker2D` 输出 marker 的二维位置。
- XTac-UMI 查看工具里的绿色箭头，从每个 marker 的初始位置指向当前位置，1:1 不放大，箭头长度就是位移的像素数。没有接触时只剩绿点。
- 官方 FAQ：只有带 marker 的区域才能做精确的力测量，没有 marker 的凝胶件只能给高精度的深度和形貌。
- 官方 FAQ 举的例子是物理 marker 11×20，SDK 插值后输出 20×35。FAQ 没说是哪个型号，GS-PS 的实际点数没查到。

## 「只做了单点法向力的标定」

这句话在主文档站、产品页和 XTac-UMI 文档里都搜不到，应该是厂家口头或私下给的信息。原话和测试条件需要向千觉确认。

按字面理解，它限制的是力数值的可信范围，不是传感器能感知的范围：

| 输出 | 状态 |
|---|---|
| 单个压头垂直按压时的法向合力 Fz | 对照过真值。标称 0.2N 精度大概率是这个条件下测的 |
| 切向力 Fx/Fy、力矩 | SDK 有输出，没对照过真值 |
| 三维分布力图 | SDK 有输出，没对照过真值 |
| 多点或大面积接触下的任何力数值 | 同上 |
| marker 位移、深度、原始图像 | 几何量，直接从图像量出来，不依赖力标定 |

产品页的 0.2N 带星号，脚注内容没读到。

旁证：千觉的专利 CN115711701A 用平端圆柱压头做法向压痕标定，并明确筛掉 Fx、Fy 不远小于 Fz 的样本。这是专利，不等于 GS-PS 的出厂流程，但和「只标法向」的说法一致。

相比之下，Sparsh 的力标签三轴都有真值，覆盖比「单点法向」宽。

### 对使用方式的影响

- 直接用触觉图像（端到端喂 `rectify`，或接 Sparsh 这类编码器）：不受力标定影响，信息都在图像里。
- 用 SDK 的力数值当状态输入、阈值或监督标签：夹爪抓取通常是面接触加剪切，物体重力主要表现为切向力，正好落在未标定的工况里。Fx/Fy 和力矩只能当相对量或定性信号。
- 想用切向信息：用 marker 位移或原始图像，比用换算出来的 Fx/Fy 稳妥。

本仓库目前不受影响：数据配置的 `tactile` 默认是 `False`，触觉视频流不解码；`examples/xtac_umi_bi_flexiv_rizon4_rt` 部署时强制关掉 `use_force` 和 `gripper.enable_tactile`，checkpoint 只吃 20 维位姿和夹爪状态。

## 没查到的

- GS-PS 接触面是平面还是曲面。
- GS-PS 的物理 marker 点数。
- 0.2N 合力精度的测试条件。
- 「单点法向力标定」的官方出处。
- GelSight'17 的帧率和传感面积。
- TacBench T6 用的传感器。

## 来源

- Sparsh 项目主页：https://sparsh-ssl.github.io/
- Sparsh 仓库：https://github.com/facebookresearch/sparsh
- Xense 文档站：https://docs.xenserobotics.com/docs/latest/intro
- XenseSDK API：https://docs.xenserobotics.com/docs/latest/sdk/xensesdk/api
- XTac-UMI G1 文档仓库：https://github.com/XenseRobotics-AI/XTac-UMI-G1-Docs
- GS-PS 产品页：https://xenserobotics.com/zh/product/367/detail/23
- 千觉常见问题：https://www.xenserobotics.com/zh/problem/377
- GelSight'17 论文：https://arxiv.org/abs/1708.00922
- 专利 CN115711701A：https://patents.google.com/patent/CN115711701A/zh
