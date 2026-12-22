# 一条 UMI 数据如何变到天机 / Gento TCP

本文按官方 Xense 合同重写。旧稿里的 `inv(T_head0)`、`461 mm / start_hand_distance`、以及在组 4×4 之前就把位置乘 1000，全部停用。实现见 `examples/gento/tianji_frames.py` 与 `examples/gento/replay.py`。旧 ROS 客户端 `examples/gento/main.py` 已冻结，不能按本文去上电。

官方对照：`xense-openpi@89d8298` 的 `rebase_umi_dataset.py` / `replay_agent.py` / `gripper_frame.py`，以及 relpose 分支的 `policy_adapter.py`。`libpytianji` Python 边界是米、弧度、行主序 4×4。厂家毫米 / 度只出现在 `PinkToolKine`。

## 29 个数怎么切

输入可以是 20D、29D 或 41D，按侧分组。训练和本目录 Replay 最终只用 20D。

| 下标 | 字段 | 这一步交给谁 |
|---|---|---|
| 0–2 | `left_tcp.x y z` | 左手位置，单位米 |
| 3–8 | `left_tcp.r1 … r6` | 旋转矩阵前两列 |
| 9 | `left_gripper.pos` | 原样保留，不进 TCP 重定向 |
| 10–12 | `right_tcp.x y z` | 右手位置，单位米 |
| 13–18 | `right_tcp.r1 … r6` | 旋转矩阵前两列 |
| 19 | `right_gripper.pos` | 原样保留 |
| 20–22 | `head.x y z` | 只用来取第 0 帧头显 +X 航向；29D 才有 |
| 23–28 | `head.r1 … r6` | 同上 |

`r1…r6` 是旋转矩阵的前两列，不是前两行，也不是 `R.flatten()[:6]`。还原顺序与官方 `gripper_frame.py` 相同：

1. 单位化第一列 `b1 = a1 / ||a1||`
2. 第二列减去在 `b1` 上的投影，再单位化
3. `b3 = b1 × b2`
4. 按列堆成 `[b1 b2 b3]`

位置全程用米。不要在业务代码里先乘 1000。若出口是 `PinkPose`，平移仍是米，行主序 4×4 的平移在下标 3、7、11。只有 `PinkToolKine = [x_mm, y_mm, z_mm, A_deg, B_deg, C_deg]` 使用毫米和度，且 `R = Rz(C) Ry(B) Rx(A)`。同一进程不要把厂家毫米 SDK 和 `libpytianji` 混用。

手持 UMI 的指尖沿 TCP **+X**。夹爪平放时 EE 轴是 X 前、Y 左、Z 上。机械臂法兰 / Flexiv TCP 才是 +Z 沿工具轴。不要用「工具 +Z = 指尖」去解释数据集里的 `tcp.*`。

## mirrored-v1

官方 relpose 部署适配器给出常量

```text
C = [[0, 1, 0],
     [0, 0, 1],
     [1, 0, 0]]
```

列的含义：UMI +X/+Y/+Z 对应机器人法兰 +Z/+X/+Y。`det(C) = +1`，这是旋转。左右手用同一个 `C`。左手法兰翻转已经在录制里，部署端不得再乘 `diag(1, -1, -1)`，也不得再做一次镜像。

```text
R_send = R_robot @ C
R_exec = R_umi @ C.T
```

世界位置和夹爪开度不变。官方 `xense-openpi` main 在 rebase 到机器人 TCP 之后不再做这步轴变换。只有工具轴仍停在 UMI mirrored-v1、而执行端要法兰轴时，才右乘经测量的 `C`。天机工具轴若与 UMI 不同，必须实测，不能默认套用 Flexiv 的 `C`，更不能默认二次镜像。

`tcp_frame_convention` 和 `observation.tracker_confidence` 不是现行 PC 录制器 `xense-taccap-lerobot` 的必有字段。只有该数据集的 `info.json` 真有这些键时才读取。缺字段记为未知，禁止在运行时补写 `mirrored-v1`，也禁止因此改用 `diag(1, -1, -1)`。

跟踪丢帧不要靠未证实的置信度列。官方 rebase 用单帧跳变门：平移超过 0.1 m 或姿态超过 30° 则整集丢弃。

## 每一集：纯 yaw，每只手自己的第 0 帧

禁止 `inv(T_head0)`。头显俯仰、横滚不进入双手 TCP。重力轴 Z 保持向上。

第 0 帧：

```text
yaw0 = atan2(R_head0[1, 0], R_head0[0, 0])    # 无头则 yaw0 = 0，或改用双手起点航向
Rz   = rot_z(-yaw0)
T_anchor_L = 左手第 0 帧 TCP
T_anchor_R = 右手第 0 帧 TCP
```

背包导出若已经做过，第 0 帧头偏航应接近 0。不要在背包 yaw 之后再做一次全 6-DoF 头逆。

每一帧、每一只手，与官方 rebase / replay 同构。`home` 换成该臂自己的起始 TCP：

```text
p_arm(t) = p_home + Rz · (p_umi(t) - p_anchor)
R_arm(t) = Rz · R_umi(t) · R_anchorᵀ · Rzᵀ · R_home
```

实现与官方相同：

```python
rz = rot_z(-yaw)
p = p_home + (p_umi - p_anchor) @ rz.T
R = (rz @ R_umi @ R_anchor.T @ rz.T) @ R_home
```

第 0 帧落到该臂 home。左右手锚点独立。平移 1:1 米，没有 `461 mm / start_hand_distance`。起点双手距离只可记日志。够不到就让位移门或 IK 失败，不要改尺度。

头若要驱动脖子，只取相对起始的 yaw / pitch，丢掉 roll。不要用全逆去改双手。

人走动时，保留的是手相对自己第 0 帧的位移，再接到机器人 home。减掉 `T_head0` 并不能去掉走动，还会在低头、歪头时把桌面法向转歪。

## 单位与求解器

本仓新链路把重定向后的 TCP 留在米制 4×4，再交给 `PinkPose`。`examples/gento/replay.py` 默认 dry-run，Mock 后端不连真机。`libpytianji` 真连接尚未在本分支打开。

旧文档写的 `GentoRobot.inverse_kinematics`、躯干毫米、腰角度，属于另一套厂家 SDK。那条路若还要保留，必须另册，并写明与官方 `libpytianji` 互斥。按旧文档把米制位姿直接送进官方 API，或把毫米数再乘一次，都会错大约 1000 倍。

21 维下发顺序只描述已冻结的旧 ROS 客户端，不是本 Replay 的动作合同：

```text
左臂 7，左夹爪，右臂 7，右夹爪，升降，腰 yaw，腰 pitch，头 yaw，头 pitch
```

20D UMI TCP 不能直接当成这 21 维关节。

## 和训练动作的关系

官方 main（`89d8298`）在 rebase 成 20D 之后，默认动作是 TCP 18 维（含 rot6d）对当前 state 做逐元素相减，夹爪保持绝对。这不是 SE(3) 相对旋转。

rebase / replay 内部的姿态增量是世界系 `R_umi @ R_anchor.T`。relpose 的 frame-relative 才是体坐标系 `R_ref.T @ R_target`。三套数不能混用。详见 `TacCap-LeRobot-TCP-state-action-zh.md` 第 6 节对照表。
