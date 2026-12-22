# 04 · TCP 笛卡尔 Retarget 数学原理与实现指南

**逐手锚定与共享中点对照**　共同 8 集中，独立锚定使 5 集间距全程更宽、3 集更窄。扣除首帧偏差后，间距差的最大变化仍达 53.009 mm。 [完整报告](results/2026-12-22/Gento-Retarget-Replay.md)

> **核心定位**：本文档面向具身智能与机器人控制工程师，使读者仅凭本说明与对应源码链接即可完整复现、验证并诊断 **XTac-UMI → Gento 世界系 TCP 笛卡尔 Retarget** 全部数学逻辑。
> **状态声明**：`SIMULATION / OFFLINE ONLY — HARDWARE NO-GO`（主执行路线为世界系 TCP 下发 `world_to_sdk → submit_cartesian`，IK 仅用于离线验证）。

![Retarget 坐标系与映射原理图](figures/retarget_frames.svg)

---

## 1. 人类示教与机器人工作空间为什么不能直接互通？

| 维度 | 人类 XTac-UMI 示教空间 $U$ | 天机 Gento 双臂工作空间 $W$ |
|---|---|---|
| **坐标原点与朝向** | Tracker 随设备初始化或集首重置；人可面向任意方位站立 | 固定于机器人躯干重心（`+Z` 竖直向上、`+X` 正前方，重力对齐） |
| **人体尺度与姿态** | 人类肩宽与手距随机分布（Mac 310 集实测：P50 = `0.422 m`，P95 = `0.592 m`，极近 `0.036 m`） | 固定双臂安装肩距与臂长极限，单臂存在肩/肘/腕奇异面、单轴限位及 `J6/J7` 耦合限位 |
| **绝对高度差** | 采集桌面高、人体身高可与真机实验台差 `10–40 cm` | 桌面硬安全门 `z >= table_z + 0.03 m`，双臂安全门 `d_LR >= 0.18 m` |

因此，**不能把 UMI 数据里的绝对 $p_{\text{umi}}(t)$ 与 $R_{\text{umi}}(t)$ 直接喂给 Gento 控制器**：不仅朝向与原点错位，还会因人机站位偏差导致直接撞桌、超工作空间 AABB 或大步长跳变。

---

## 2. 为什么采用 TCP 笛卡尔重定向（不改关节空间直接下发）

1. **动作空间同构**：UMI 数据、官方 `openpi` 与 `N0-VTLA` 均以双手 6D TCP 位姿 + 夹爪开合角表征任务语义；`libpytianji` 原生提供 `submit_cartesian_targets`（米、弧度、4×4 行主序）。
2. **保留末端的几何任务精度**：在任务关键段（对孔、捏取、拨插），保持指尖 6D 增量（`1:1` 米制平移 + 增量旋转）直接对应物理接触几何。
3. **底层保护隔离**：`libpytianji` 控制器内建 C++ 300 Hz 关节增量保护与看门狗，而关节审计（[`audit_joints.py`](../../examples/gento/audit_joints.py)）在离线端充当“可行性与连续性漏斗”。

---

## 3. 20D 与 29D 状态/动作的逐维定义

代码定义见 [`tianji_frames.py`](../../examples/gento/tianji_frames.py#L44-L53)：
- `20D`（无头显，如 `TacCap`）：
  - `[0:3]` 左臂位置 $p_L = (x, y, z)$（m）；`[3:9]` 左臂旋转前两列 $r_{1..6}^L$；`[9]` 左夹爪 $g_L \in [0, 1]$；
  - `[10:13]` 右臂位置 $p_R = (x, y, z)$（m）；`[13:19]` 右臂旋转前两列 $r_{1..6}^R$；`[19]` 右夹爪 $g_R \in [0, 1]$。
- `29D`（含头显，如 `XTac-UMI`）：
  - `[0:20]` 同 `20D`；
  - `[20:23]` 头显位置 $p_{\text{head}}$（m）；`[23:29]` 头显旋转前两列 $r_{1..6}^{\text{head}}$（`HEAD_POSE = slice(20, 29)`）。

---

## 4. Pose9、Rotation6D 与齐次矩阵 $SE(3)$ 互转

对应函数：[`pose9_to_matrix()`](../../examples/gento/tianji_frames.py#L86-L110)、[`matrix_to_pose9()`](../../examples/gento/tianji_frames.py#L113-L116)、[`rot6d_to_matrix()`](../../examples/gento/tianji_frames.py#L119-L125)、[`transform()`](../../examples/gento/tianji_frames.py#L64-L73)。

给定 9 维向量 $[x, y, z, c_{1x}, c_{1y}, c_{1z}, c_{2x}, c_{2y}, c_{2z}]$：
1. 取前两列作 Gram-Schmidt 正交化与叉积补全：
   $$b_1 = \frac{c_1}{\|c_1\|_2},\quad b_2 = \frac{c_2 - (b_1^\top c_2)b_1}{\|c_2 - (b_1^\top c_2)b_1\|_2},\quad b_3 = b_1 \times b_2$$
2. 组装齐次变换矩阵 $T = \begin{bmatrix} b_1 & b_2 & b_3 & p \\ 0 & 0 & 0 & 1 \end{bmatrix} \in SE(3)$，并通过 `transform()` 校验 $\det(R) > 0$ 与 $R^\top R = I_3$。

---

## 5. `mirrored-v1` 左手镜像坐标系处理

- 官方录制约定 `tcp_frame_convention = "mirrored-v1"` 在**导出阶段已完成左手关于 XZ 平面的镜像共轭外参处理**，左右手均统一为：`+X` 指尖方向、`+Y` 向左、`+Z` 向上。
- 因此，在 [`tianji_frames.py`](../../examples/gento/tianji_frames.py#L256-L267) 与 CLI 工具默认路径中**不对左手再次翻转**。仅当输入确认为 `same-axes` 模型数据且需要切回 UMI 约定时，才允许显式调用 [`mirrored_v1_to_same_axes_29d()`](../../examples/gento/tianji_frames.py#L162-L170)。

---

## 6. Head-0 纯偏航（Pure Yaw）与双手 Yaw 估计

### 6.1 为什么严禁使用 6-DoF `inv(T_head0)`？
对应保护函数：[`reject_full_head_inverse()`](../../examples/gento/tianji_frames.py#L364-L366)。
操作者起手时通常低头约 $20^\circ$–$45^\circ$。若乘以完整 6-DoF $T_{\text{head0}}^{-1}$，相当于把人类“俯视桌面”倾斜成了“桌面斜坡”——人手在真实世界竖直向上抬 `20 cm`，映射到机器人世界系会变成带水平前冲的斜线，破坏重力方向。

### 6.2 Head-0 纯偏航提取与 `60°` 仰角门
对应函数：[`heading()`](../../examples/gento/tianji_frames.py#L138-L147) 与 [`yaw_from_head_pose9()`](../../examples/gento/tianji_frames.py#L150-L159)。
1. 取第 0 帧头显旋转矩阵 $R_{\text{head}}(0)$，计算前向 `+X` 轴的竖直俯仰角：$\theta_{\text{elev}} = \arcsin(|R_{\text{head}}[2, 0]|)$；
2. 若 $\theta_{\text{elev}} > 60^\circ$，立即抛出异常拒收（**不绕过该门**；如 [02_DATA_COLLECTION.md](02_DATA_COLLECTION.md) 所证，这能暴露 `+Z` 前向坐标系差异）；
3. 否则提取纯水平偏航：$\psi_0 = \operatorname{atan2}(R_{\text{head}}[1, 0],\, R_{\text{head}}[0, 0])$。

### 6.3 当数据为 20D（无头显）时的双手圆周平均 Yaw
对应函数：[`estimate_yaw_from_hands()`](../../examples/gento/replay_agent.py#L34-L69)。
对左右手起始指尖朝向相对各自 `home` 朝向的偏差 $\Delta\psi_L, \Delta\psi_R$，采用**圆周均值** $\psi = \operatorname{atan2}(\sin\Delta\psi_L + \sin\Delta\psi_R,\, \cos\Delta\psi_L + \cos\Delta\psi_R)$（避免 $+179^\circ / -179^\circ$ 直接算术平均得到错误 `0°`），并门控双臂分歧 $|\text{wrap}(\Delta\psi_L - \Delta\psi_R)| \le 15^\circ$。

---

## 7. 核心数学公式：首帧锚定与独立 Home 映射

```mermaid
flowchart LR
    U["UMI 第 t 帧 (p_umi(t), R_umi(t))"] --> A["减去第0帧锚点<br/>dp = p_umi(t) - p_umi(0)<br/>dR = R_umi(t) R_umi(0)^T"]
    A --> B["水平偏航对齐 Rz = RotZ(-yaw)<br/>(1:1 米制, 严禁 461mm 缩放)"]
    B --> C["锚定至机器人起点<br/>p_robot(t) = p_home + Rz dp<br/>R_robot(t) = Rz dR Rz^T R_home"]
    C --> D["resample_poses() SLERP<br/>+ SafetyGates 世界系全检"]
    D --> E["world_to_sdk() -> inv(T_W_base) @ T_W_tcp"]
```

代码唯一实现位于 [`rebase_poses()`](../../examples/gento/tianji_frames.py#L270-L291) 与 [`rebase_vectors()`](../../examples/gento/tianji_frames.py#L294-L307)（`reject_hand_distance_scale()` 位于 [L369-L371](../../examples/gento/tianji_frames.py#L369-L371) 显式禁止任何非 `1.0` 缩放）。

记 $R_z = \operatorname{RotZ}(-\psi)$，即绕世界 $+Z$ 轴旋转 $-\psi$：
$$R_z = \begin{bmatrix} \cos(-\psi) & -\sin(-\psi) & 0 \\ \sin(-\psi) & \cos(-\psi) & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

对左、右每一侧手臂，给定人类首帧锚点 $(p_{\text{umi}}(0), R_{\text{umi}}(0))$ 与机器人初始 TCP 位姿 $(p_{\text{home}}, R_{\text{home}})$：

- **位置公式**（注意代码中 NumPy 对行向量执行 `(p - anchor) @ Rz.T`，等价于列向量 $R_z (p - p_0)$）：
  $$p_{\text{robot}}(t) = p_{\text{home}} + R_z \cdot \big(p_{\text{umi}}(t) - p_{\text{umi}}(0)\big)$$

- **姿态公式**（世界系旋转增量相似变换左乘 `home`）：
  $$R_{\text{robot}}(t) = R_z \cdot R_{\text{umi}}(t) \cdot R_{\text{umi}}(0)^\top \cdot R_z^\top \cdot R_{\text{home}}$$

**必须牢记的五项硬边界**：
1. 位置采用 **1:1 米制映射**（严禁按 `461 mm / 人类手距` 缩放）；
2. **不使用完整头部 6-DoF 逆变换**；
3. **不根据双手距离自动缩放**；
4. 位置和姿态**均以第 0 帧为参考锚点**（因此改变 $R_{\text{home}}$ 会整体旋转整条轨迹末端朝向）；
5. **轨迹降速无法解决静态不可达问题**（仅按比例拉长轨迹时间，几何落点完全不变）。

---

## 8. 双臂同步、时间重采样与夹爪执行边界

- **双臂同步与时间重采样**：[`resample_poses()`](../../examples/gento/replay_agent.py#L82-L115) 在同一虚拟时间轴 $t_k = k \cdot \text{speed\_scale}$ 上同步重采样左、右臂（平移线性 `np.interp` + 旋转逐段球面线性插值 `slerp_rotation`）。当前 V1 重采样为 **C⁰ 连续**（在原始 30 Hz 路点处存在速度折角，后续 V2 将升级为 C² 样条 + TOPP-RA，见 [11_ROADMAP.md](11_ROADMAP.md)）。
- **夹爪处理**：左右夹爪开合 $g_L(t), g_R(t)$ **在 `rebase_vectors()` 中直接 1:1 透传**（`0` 闭、`1` 开）。实际执行时，Gento 末端搭载千觉 TacCap 从夹爪，须走 `TacCap` 夹爪链路而非 Marvin ROS 夹爪话题（当前离线 Replay 中 `enable_gripper: false`，未连接真机夹爪）。

---

## 9. 为什么“独立首帧锚定”与“简单几何映射”仍会失败？

### 9.1 独立锚定对双臂相对距离的改变（理论精确推导）
在左右臂各自采用自己的首帧锚点与自己的 `home` 后，机器人左右手在 $t$ 时刻的相对向量为：
$$d_{\text{robot}}(t) = p_{\text{robot}, R}(t) - p_{\text{robot}, L}(t) = (p_{\text{home}, R} - p_{\text{home}, L}) + R_z\big(d_{\text{human}}(t) - d_{\text{human}}(0)\big)$$
这意味着：
1. 示教初始双手相对基线 $d_{\text{human}}(0)$ 被替换成了机器人初始基线 $(p_{\text{home}, R} - p_{\text{home}, L})$；
2. 更严重的是，**一旦双臂协同抓取物体并整体旋转**，$d_{\text{human}}(t) - d_{\text{human}}(0) \ne 0$，它与替换后的基线矢量相加减，会**直接改变两手之间的欧氏距离（挤压或扯脱物体）**！[`task_geometry.py`](../../examples/gento/task_geometry.py) 中新增了 `shared_rigid` / `object_frame` / `contact_constraint` 以解决耦合场景（当前待接入真实分段物体标注）。

### 9.2 为什么映射后依然会有 IK 失败？
1. **未标定外参叠加偏置**：当前离线实验使用 `T_W_base = I_4`（或模拟 `±0.22 m`）且 `tool_kine = 0`；
2. **起点与相对轨迹叠加触及工作空间边界**：如 4090A 实测中，`ep2`、`ep3` 等轨迹首帧起步虽合法，运行至 `f493` / `f580` 时进入机械臂伸展或奇异极限，Pink C++ 在 500 次迭代内无法收敛至 `0.1 mm`；
3. **隐含耦合限位**：厂商 SDK 存在 `BD67` 组 J6/J7 四象限耦合限位，单靠自由空间 TCP 合法性无法预知内部肘/腕关节极限。

---

## 10. 完整数值示例：双手搬运刚性箱体（Illustrative Example）

> **注意**：本节所有数值为人工构造的**教学示例（Illustrative Example）**，仅用于校验公式与直观说明独立锚定对双臂旋转搬运的影响，**非真实数据集或真机实验结果**。

设人类朝向前进方向偏角 $\psi_0 = +30^\circ$（故 $R_z = \operatorname{RotZ}(-30^\circ) = \begin{bmatrix} 0.8660 & 0.5000 & 0 \\ -0.5000 & 0.8660 & 0 \\ 0 & 0 & 1 \end{bmatrix}$），人类与机器人初始姿态设定如下（单位：米）：
- 人类第 $0$ 帧：$p_{L}(0) = [0.40, +0.20, 0.30]^\top$、$p_{R}(0) = [0.40, -0.20, 0.30]^\top$（人手间距 $d_{\text{human}}(0) = 0.4000\text{ m}$）；
- 机器人 `home`：$p_{\text{home}, L} = [0.35, +0.25, 0.50]^\top$、$p_{\text{home}, R} = [0.35, -0.25, 0.50]^\top$（机器人初始间距 $0.5000\text{ m}$）。

1. **阶段 $t_1$（纯平移搬运 `+0.15, +0.15, +0.15` m，箱体未旋转）**：
   - 人类手位置：$p_L(t_1) = [0.55, +0.35, 0.45]^\top$，$p_R(t_1) = [0.55, -0.05, 0.45]^\top$，增量 $\Delta p = [0.15, 0.15, 0.15]^\top$；
   - 经 $R_z(-30^\circ)\Delta p = [0.2049, 0.0549, 0.1500]^\top$ 映射后：
     - $p_{\text{robot}, L}(t_1) = [0.5549, +0.3049, 0.6500]^\top$
     - $p_{\text{robot}, R}(t_1) = [0.5549, -0.1951, 0.6500]^\top$
   - 此时双臂间距 $\|p_{\text{robot}, R}(t_1) - p_{\text{robot}, L}(t_1)\|_2 = \mathbf{0.5000\text{ m}}$（纯平移时相对间距未发生动态漂移，仅整体保持机器人初始基线）。
2. **阶段 $t_2$（箱体中心仍在 $[0.55, 0.15, 0.45]$，但绕 $Z$ 轴整体逆时针旋转 $+45^\circ$）**：
   - 人类真实手位置：$p_L(t_2) = [0.4086, +0.2914, 0.45]^\top$，$p_R(t_2) = [0.6914, +0.0086, 0.45]^\top$，人类两手间距严格保持 $\mathbf{0.4000\text{ m}}$；
   - **按当前独立首帧锚定公式映射**：
     - $p_{\text{robot}, L}(t_2) = [0.4031, +0.3249, 0.6500]^\top$
     - $p_{\text{robot}, R}(t_2) = [0.7067, -0.2151, 0.6500]^\top$
   - **实际机器人两手间距膨胀为 $\mathbf{0.6194\text{ m}}$**（比起始 `0.5000 m` 拉扯增大了 **`+11.94 cm`**）！
   - 若改用 [`task_geometry.py`](../../examples/gento/task_geometry.py#L65-L69) 的 `shared_rigid` / 对象中心变换（固定刚体相对变换 $T_L(t)^{-1}T_R(t)$ 随左手同步旋转），两手间距即可严格锁定不变。
