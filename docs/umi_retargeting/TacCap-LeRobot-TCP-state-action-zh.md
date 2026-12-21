# 从 Pico 追踪器到指尖：TacCap 的 TCP 位姿怎么算？

**Pico 测到追踪器，训练数据记录指尖 TCP。** 两者之间隔着一个固定的安装偏移。先按追踪器的朝向旋转这个偏移，再加上追踪器的位置，就得到指尖的位置。朝向则单独合成，再取旋转矩阵的前两列，写成 `tcp.r1` 到 `tcp.r6`。

本文对照你给的七张截图，说明本地 PC 录制器 `xense-taccap-lerobot` 的默认路径。原文对照提交是 `644fa4da`；本机官方采集仓现行 HEAD 是 `28b10704`。外参数值若已变更，以当前 `ee_transform.py` 为准。本次抽查的左右平移近似值仍一致。截图称被跟踪设备为 *hand*；本项目读取装在主夹爪上的 **Pico motion tracker**。腕相机提供观测图像，这条代码路径没有用腕相机 SLAM 计算 TCP。

## 先读懂一个符号：谁在谁的坐标系里？

全文使用**列向量**。先看这两个记号：

$$
{}^{A}\mathbf T_B, \qquad {}^{W}\mathbf p_C(k).
$$

第一个读作“**B 在 A 中的位姿**”：它能把一个点在 B 系的坐标转换成 A 系坐标。第二个读作“第 k 次采样时，TCP 原点 C 在世界系 W 中的位置”。

| 标记的位置 | 如何读 |
| --- | --- |
| 左上标 A | 用哪套轴表达。S 是截图中的 Stage，W 是采集世界系，Eᵢ 是第 i 集的导出系，B 是机械臂基座。 |
| 右下标 T、C、H | 描述谁。T 是追踪器，C 是 TCP，H 是头显。粗体 **T** 才表示变换矩阵。 |
| 括号 (k)、(k + 1) | 当前、下一次采样。安装外参是常量，不带采样编号。 |
| r₁ 至 r₆ | 下标是旋转编码的**分量编号**，不是帧号。对应真实字段名 `tcp.r1` … `tcp.r6`。 |

刚体变换的左上角是旋转矩阵，右上角是位置列向量（米）。下面第一式写出矩阵结构，第二式用它把同一个点从 B 系换到 A 系：

$$
{}^{A}\mathbf T_B =
\begin{bmatrix} {}^{A}\mathbf R_B & {}^{A}\mathbf p_B \\ \mathbf 0^\top & 1 \end{bmatrix},
\qquad
\begin{bmatrix}\mathbf u_A\\1\end{bmatrix}
= {}^{A}\mathbf T_B \begin{bmatrix}\mathbf u_B\\1\end{bmatrix}.
$$

连乘时看中间的坐标系：从 C 到 B，再从 B 到 A，合起来就是从 C 到 A。

$$
{}^{A}\mathbf T_B\,{}^{B}\mathbf T_C={}^{A}\mathbf T_C.
$$

## 1 · 一次 XR 会话怎样建立世界系？

让头显朝机器人的正前方，再启动 **XTac UMI XR**。启动瞬间确定世界系 W：原点在当时的头显位置，+X 水平向前、+Y 向左、+Z 向上。想重复原点要固定站位，想重复轴向要固定朝向。之后人走动、转头，世界系不跟着动。PC 采集期间尽量不要在集间重启 XR；重启后视为新会话。[设备坐标说明](coordinates.md) · [启动操作](https://xenserobotics-ai.github.io/XTac-UMI-G1-Docs/common/pico4/#pico-frame)

![启动时建立世界系，之后头显可以移动](figures/world-frame-v2.png)

**截图的 Stage 就是 W 吗？** 不能仅凭名称等同。截图用 S 表示设备跟踪参考系。本地 PC 程序按序列号读取原始位姿，将四元数顺序从 `xyzw` 重排成 `wxyz`，并默认把原始轴映射为前、左、上。对位置，这一步是 (x, y, z) → (−z, −x, y)；对完整位姿，代码同时转换参考轴和设备本体轴：

$$
\mathbf G_3 =
\begin{bmatrix}0&0&-1\\-1&0&0\\0&1&0\end{bmatrix},
\quad
\mathbf G_4=\operatorname{diag}(\mathbf G_3,1),
\quad
{}^{W}\mathbf T_T(k)=\mathbf G_4\,\mathbf T_{\rm raw}(k)\,\mathbf G_4^{-1}.
$$

这是软件的轴约定转换，不是基座标定。已经读取导出的 `tcp.*` 时不要再转换一次。检查设备绑定时，一次只动一只手，核对序列号与左右标签。[追踪器读取与换轴代码](https://github.com/XenseRobotics-AI/xense-taccap-lerobot/blob/644fa4daf25c6794dd0dcc0ffbeb85d745b71ddd/src/lerobot/teleoperators/pico4/tracker.py)

## 2 · 每集参考系：同一 TCP 为什么会有另一组坐标？

| 采集或导出方式 | 位姿参考系 |
| --- | --- |
| PC 录制器默认路径 | 保留会话世界系 W，开始新一集不重设原点。 |
| 背包版 Collector 0.4.6 起，记录头显位姿 | 第 i 集使用固定系 Eᵢ：原点取开录时头显位置，+X 沿当时的水平朝向，+Z 仍向上。挂脖时以胸前设备为准。 |
| 背包版“双爪”模式，无头显位姿 | 不做上述变换，沿用录制世界系。 |

**一集是一次 episode，不是一只相机或一个 MP4。** 同一集的左右手和头显共用一个锚点。开录时让头显朝作业区正前方；之后转头，Eᵢ 不跟着转。背包原始录制、实时回放仍用 W；导出锚点见 `meta/xumi_collection_devices.json`。[背包导出原点定义](coordinates.md#episode-origin)

![同一个 TCP 分别在世界系和本集初始头显系中表达](figures/episode-frame-v2.png)

**第 0 帧：确定本集原点和朝向。** 用头显在世界系中的位置作为第 i 集的原点，用它的初始偏航角 ψᵢ 确定本集水平朝向：

$$
\begin{aligned}
\mathbf h_i &= {}^{W}\mathbf p_H(0), \\
\mathbf Q_i &= R_z(\psi_i) = {}^{W}\mathbf R_{E_i}.
\end{aligned}
$$

**第 k 帧：导出 TCP 位姿。** 位置先减去本集原点，再换到本集坐标轴；朝向只需换轴：

$$
\begin{aligned}
{}^{E_i}\mathbf p_C(k)
 &= \mathbf Q_i^\top\bigl({}^{W}\mathbf p_C(k)-\mathbf h_i\bigr),\\
{}^{E_i}\mathbf R_C(k)
 &= \mathbf Q_i^\top\,{}^{W}\mathbf R_C(k).
\end{aligned}
$$

[查看这两步的高清公式图（PNG）](figures/episode-equations.png)

例如头显初始位置为 (1, 2, 1.5) m，初始偏航为 +90°；TCP 世界坐标是 (1, 2.4, 1.2) m。导出后得到 (0.4, 0, −0.3) m，即**初始头显前方 40 cm、下方 30 cm**。第 0 帧头显的位置和偏航归零，俯仰、侧倾保留；双手位置通常不为零。自行转换 PC 数据时，整集 state 和 action 使用同一锚点；仅凭 TCP 轨迹不能反推出缺失的初始头显位姿。

## 3 · 从追踪器算 TCP：旋转偏移，再加位置

对照截图 1、3、4。取 A = S 可读截图，取 A = W 可读本地 PC 默认输出；**安装外参必须和追踪器位姿采用相同的追踪器本体轴约定**。TCP 原点取夹指闭合时两指尖最远端顶面的中心。

$$
\underbrace{{}^{A}\mathbf T_C(k)}_{\text{TCP pose}}
=
\underbrace{{}^{A}\mathbf T_T(k)}_{\text{measured}}
\;
\underbrace{{}^{T}\mathbf T_C}_{\text{fixed mount}}.
$$

把乘法展开，就能看出截图中三个安装偏移分量的物理意义：

$$
\begin{aligned}
{}^{A}\mathbf p_C(k)
 &= {}^{A}\mathbf p_T(k)
  + {}^{A}\mathbf R_T(k)\,{}^{T}\mathbf p_C,\\
{}^{A}\mathbf R_C(k)
 &= {}^{A}\mathbf R_T(k)\,{}^{T}\mathbf R_C .
\end{aligned}
$$

固定安装偏移由三个分量组成，表示**从追踪器原点指向 TCP 原点、用追踪器自身轴表达**的向量：

$$
{}^{T}\mathbf p_C=\begin{bmatrix} t_x & t_y & t_z \end{bmatrix}^{\!\top}.
$$

假设它沿追踪器 +X 长 10 cm，追踪器在原地绕世界 +Z 左转 90°，那么 TCP 的世界偏移会从“向 +X 10 cm”变成“向 +Y 10 cm”。安装尺寸没有改变。

![同一段固定安装偏移，转动前后在世界系中的分量不同](figures/tracker-offset-v2.png)

**实际外参从哪里来？** 本地 PC 代码对左右手分别使用 SolidWorks 装配体中 *Tracker frame* 与 *EE frame* 的测量。下表为内置平移的近似值；复现录制时要用完整精度、配套旋转四元数以及当时的配置覆盖值。支架重装、松动后，原标定需要重新核对。

| 手持端 | X 分量（m） | Y 分量（m） | Z 分量（m） |
| --- | ---: | ---: | ---: |
| 左手 | −0.16077 | −0.10586 | +0.02490 |
| 右手 | −0.16193 | +0.10611 | +0.02532 |

[左右手 CAD 标定值及覆盖配置](https://github.com/XenseRobotics-AI/xense-taccap-lerobot/blob/644fa4daf25c6794dd0dcc0ffbeb85d745b71ddd/src/lerobot/robots/taccap_gripper/ee_transform.py)。这些是手持主夹爪的标定，不能直接套到机械臂上的从夹爪。

**用 URDF 独立推导。** 打开[右手主夹爪 URDF](https://github.com/XenseRobotics-AI/XTac-UMI-Description/blob/604573a0fbd4f49c4c0a4a9b69dc124e62b53946/ros/taccap_master_description/urdf/taccap_g1_master_right.urdf)，找壳体根帧 L（`right_base_link`）、追踪器部件帧 P（`right_pico_link`）和末端帧 F（`right_eef_link`）。读两个 **fixed joint** 的 `origin xyz/rpy`，不要读网格的 visual origin。平移单位为米，角度单位为弧度。关节旋转的组合顺序，以及可用于核对的右手 EEF 位置如下：

$$
\begin{aligned}
\mathbf R_{\rm joint} &= R_z(\mathrm{yaw})\,R_y(\mathrm{pitch})\,R_x(\mathrm{roll}), \\
{}^{L}\mathbf p_F &= (0.036575,\;0,\;0.1894217)^{\top}\,\mathrm{m}.
\end{aligned}
$$

用根帧的两个已知位姿消去根帧，即可算出末端相对追踪器部件的位姿：

$$
{}^{P}\mathbf T_F
=\bigl({}^{L}\mathbf T_P\bigr)^{-1}{}^{L}\mathbf T_F,
\qquad
{}^{T}\mathbf T_C
={}^{T}\mathbf T_P\,{}^{P}\mathbf T_F\,{}^{F}\mathbf T_C .
$$

第一式给出 **URDF 的 F 在 P 中的位姿**。只有 P 与运行时 T、F 与运行时 C 的原点和轴向分别一致，才可直接用第一式当安装外参；否则保留第二式两端的对齐变换。在 PC 采集预览开启 `--display_data=true`：检查 Rerun 的 `/world` 中 TCP 是否落在两指中间，转动夹爪时追踪器到 TCP 的距离是否恒定。[模型坐标与指尖定义](https://github.com/XenseRobotics-AI/XTac-UMI-Description/blob/604573a0fbd4f49c4c0a4a9b69dc124e62b53946/docs/TACCAP_FLANGE_FRAMES-zh.md)

**截图 5 的相机路线。** 若另一套系统用 SLAM 测腕相机 K，改变的是实测对象和安装外参，计算 TCP 的原理相同：

$$
{}^{W}\mathbf T_C(k)={}^{W}\mathbf T_K(k)\,{}^{K}\mathbf T_C.
$$

## 4 · 从四元数直接得到六个 r

截图 6–7 的前半段是旋转合成：先把追踪器朝向与固定安装旋转合成。采用 Hamilton 乘法、单位四元数、标量在前 (w, x, y, z)，各项已统一轴约定：

$$
{}^{A}q_C(k)={}^{A}q_T(k)\otimes{}^{T}q_C .
$$

下面的 w、x、y、z 表示**最终 TCP 单位四元数**的四个分量，x、y、z 在此处不表示 TCP 位置。左列给出前三个旋转字段，右列给出后三个：

$$
\begin{aligned}
r_1 &= 1-2(y^2+z^2), & r_4 &= 2(xy-wz),\\
r_2 &= 2(xy+wz),     & r_5 &= 1-2(x^2+z^2),\\
r_3 &= 2(xz-wy),     & r_6 &= 2(yz+wx).
\end{aligned}
$$

$$
\mathbf a=(r_1,r_2,r_3)^\top,\qquad
\mathbf b=(r_4,r_5,r_6)^\top,\qquad
{}^{A}\mathbf R_C=[\,\mathbf a\;\;\mathbf b\;\;\mathbf a\times\mathbf b\,].
$$

第一列 a 回答“工具自身的 +X 指向哪里”，第二列 b 回答“自身的 +Y 指向哪里”。两个方向都用参考系 A 的轴表达。**6 个物理自由度**是 3 个平移加 3 个旋转自由度；**6D rotation** 是用六个数编码朝向。本数据用 3 个位置数加 6 个旋转数表示位姿，不需要截图 7 最后一步的欧拉角。

![两种朝向下，TCP 自身 X、Y 轴和六个旋转编码如何对应](figures/rotation-columns-v2.png)

**验算：绕 +Z 左转 90°。** 把下面的四元数代入，得到的六个分量正好与图中两根工具轴的方向一致：

$$
\begin{aligned}
q &= \bigl(\tfrac{\sqrt{2}}{2},\,0,\,0,\,\tfrac{\sqrt{2}}{2}\bigr), \\
(r_1,r_2,r_3,\;r_4,r_5,r_6) &= (0,1,0,\;-1,0,0).
\end{aligned}
$$

若只平移不转动，六个数不变。NumPy 取列可写成 `np.concatenate([R[:, 0], R[:, 1]])`；默认按行展开的 `R.flatten()[:6]` 会取错元素。对模型预测的两个向量，应先归一化第一列，再对第二列做正交化和归一化，最后叉乘；两向量近共线时不能稳定还原。[项目实际编码与解码函数](https://github.com/XenseRobotics-AI/xense-taccap-lerobot/blob/644fa4daf25c6794dd0dcc0ffbeb85d745b71ddd/src/lerobot/utils/robot_utils.py)

## 5 · 转到机械臂基座：外参放在哪一侧？

对照截图 1、4、7。**采用本文的列向量约定，基座外参左乘。** 输入在 Stage 系 S 时用第一式，输入在 PC 世界系 W 时用第二式；两者分别需要对应参考系到基座的标定：

$$
{}^{B}\mathbf T_C(k)={}^{B}\mathbf T_S\,{}^{S}\mathbf T_C(k),
\qquad
{}^{B}\mathbf T_C(k)={}^{B}\mathbf T_W\,{}^{W}\mathbf T_C(k).
$$

截图 1 第 4 步把外参写在右侧，和截图 4 的列向量公式不一致。检查中间字母：**B ← S 接 S ← C，结果才是 B ← C**。若手里是反方向的标定，先取逆；只计算朝向时，四元数也按同样的顺序相乘：

$$
\begin{aligned}
{}^{B}\mathbf T_S &= \bigl({}^{S}\mathbf T_B\bigr)^{-1}, \\
{}^{B}q_C &= {}^{B}q_S\otimes{}^{S}q_C.
\end{aligned}
$$

若数据已换到每集系，需接回对应的会话世界：

$$
{}^{B}\mathbf T_C(k)={}^{B}\mathbf T_W\,{}^{W}\mathbf T_{E_i}\,{}^{E_i}\mathbf T_C(k).
$$

头显启动时与机器人同朝向不能替代基座标定。上述公式还假定采集端和部署端的 TCP 定义一致。

## 6 · 看数据行：绝对位姿和相对动作有什么区别？

当前 PC 录制器把第 k 次采样的观测和第 k + 1 次采样的示范动作写在**同一行**。两者的 TCP 部分都是固定参考系中的绝对位姿。即使参考系是第 0 帧头显所定的，“相对本集原点”也不等于“相对上一步”。

![三次采样对应两行：后一采样的绝对位置是前一行的动作标签](figures/sample-pairs-v2.png)

图中第 0 行的 state 是 **0.40 m**，action 是 **0.42 m**；若要世界 X 轴的位移增量，才计算 **+0.02 m**。若需要含旋转的**当前 TCP 自身坐标系下的增量**，就用当前时刻的工具系表示下一时刻的工具系：

$$
\Delta\mathbf T_k
={}^{C_k}\mathbf T_{C_{k+1}}
=\bigl({}^{A}\mathbf T_C(k)\bigr)^{-1}\,{}^{A}\mathbf T_C(k+1).
$$

**验算：** 当前位姿右乘这个局部增量，应当正好还原下一时刻的位姿：

$$
{}^{A}\mathbf T_C(k)\,\Delta\mathbf T_k={}^{A}\mathbf T_C(k+1).
$$

截图 1 的 current 与 target 必须先用**同一个固定参考系**表达。只要满足这个条件，计算上述局部增量不必先求基座外参。

- **录制行本身：** 同一行的 state / action 都是固定参考系里的绝对 TCP。训练前还要选定下面三套动作合同之一，不能混用。
- **读向量：** `tcp.x/y/z` 单位为米；`gripper.pos` 是独立开度（0 闭合、1 张开）。双手字段有 `left_` 和 `right_` 前缀，启用头显后还可能有 `head.*`。按 `meta/info.json` 的字段名和顺序读取，不要假定开度总是整个 action 的最后一维。

三套相对 / 增量合同的数值不能互换：

| 合同 | 平移 | 旋转 | 夹爪 | 出处 |
|---|---|---|---|---|
| 官方 main 默认训练 | TCP 的 `xyz` 与 rot6d 六个数都做 `action - state` | 不是 SE(3)；六个 r 逐元素相减 | 绝对 | `LeRobotXtacUmiDataConfig`，mask `(9, -1, 9, -1)` |
| 官方 rebase / replay 内部 | 世界系 `p_umi(t) - p_anchor`，再乘 `Rz` | 世界系左乘 `R_umi @ R_anchor.T` | 原样 | `rebase_umi_dataset.py` |
| 官方 relpose frame-relative | 体坐标系 `R_ref.T @ (p_target - p_ref)` | `R_ref.T @ R_target`，即上文 `inv(T_k) @ T_{k+1}` | 绝对 | `xtac_umi_frame_relative_policy.py` |

上面的局部增量公式只等于第三行。它不等于 main 的 rot6d 逐元素 delta，也不等于 rebase 的世界系增量。`XtacUmiRelativeActions` 已废弃，当前官方 main 没有这个类。

[录制器时间配对](https://github.com/XenseRobotics-AI/xense-taccap-lerobot/blob/644fa4daf25c6794dd0dcc0ffbeb85d745b71ddd/src/lerobot/scripts/lerobot_record.py) · [夹爪动作字段](https://github.com/XenseRobotics-AI/xense-taccap-lerobot/blob/644fa4daf25c6794dd0dcc0ffbeb85d745b71ddd/src/lerobot/robots/taccap_gripper/taccap_gripper.py) · [每帧记录内容](https://xenserobotics-ai.github.io/XTac-UMI-G1-Docs/pc/recording/#53)。对历史 TacVerse 或 OXT 转换数据，应另核实采集版本、坐标约定及时间配对。

## 7 · 一次录制按什么顺序算？

左右手各走同一条链，差别只在第 4 步的安装外参。世界系 W 在启动 **XTac UMI XR** 时确定：原点在当时的头显位置，+X 水平向前、+Y 向左、+Z 向上。之后头显移动，W 不跟着动。下面每一步都先在 W 中完成。

**每一帧、每一只手：**

**1. 读取原始位姿。** 按追踪器序列号读取 Pico 位姿。轴是 X 向右、Y 向上、Z 朝向用户。数组为 $[x, y, z, q_x, q_y, q_z, q_w]$，四元数标量在最后。

**2. 重排四元数。** 位置三个数不动，把 $q_w$ 从下标 6 挪到下标 3，得到 $[x, y, z, q_w, q_x, q_y, q_z]$。旋转不变。后面的矩阵函数、安装四元数和六个 $r$ 都按标量在前读取；不重排会把 $q_x$ 当成标量。

**3. 换到世界系，并改追踪器自身的轴名。** 先做成矩阵，再做

$$
{}^{W}\mathbf T_T = \mathbf G_4\,\mathbf T_{\rm raw}\,\mathbf G_4^{-1}.
$$

左乘 $\mathbf G_4$ 把参考轴改成前、左、上。右乘 $\mathbf G_4^{-1}$ 把追踪器本体的轴也改成这套名字。追踪器原点的位置只被左乘，即 $(x, y, z)\rightarrow(-z, -x, y)$。

**4. 右乘这只手的固定安装外参，得到指尖 TCP。** 外参 $X={}^{T}\mathbf T_C$ 在换轴之后的追踪器轴里标定，左右手各测各的，不由一只手镜像出另一只。

$$
\mathbf p_C = \mathbf p_T + {}^{W}\mathbf R_T\,\mathbf t, \qquad
{}^{W}\mathbf R_C = {}^{W}\mathbf R_T\,{}^{T}\mathbf R_C.
$$

$\mathbf t$ 从追踪器原点指向两指闭合时指尖最远端顶面的中心。朝向由安装四元数右乘合成，$q_C = q_T\otimes{}^{T}q_C$，不加入位置。手持 UMI 记录的 TCP，平放时 X 前、Y 左、Z 上；指尖沿工具 **+X**。安装外参负责把追踪器轴转到该 EE 轴。机械臂法兰 / Flexiv TCP 才是 +Z 沿工具轴。

**5. 写成数据字段。** `tcp.x/y/z` 是 $\mathbf p_C$，单位米。`tcp.r1` 到 `tcp.r3` 是工具 +X 在当前参考系中的方向，`tcp.r4` 到 `tcp.r6` 是工具 +Y。工具 +Z 由这两列叉乘得到，不另存。`gripper.pos` 来自编码器，不走这条位姿链。

**PC 录制器默认停在这里。** 同一行的 state 是第 $k$ 次采样的绝对 TCP，action 是第 $k+1$ 次采样的绝对 TCP，两者都在 W 中。头显位姿不参与左右手的计算。

**只有背包导出、而且这一集存了头显位姿时，才改写坐标。** 这一步不回到 Pico 原始位姿，也不再乘安装外参。开录第 0 帧取头显位置 $\mathbf h_i$ 和水平偏航 $\mathbf Q_i=R_z(\psi_i)$。左右手已经得到的世界系 TCP 用同一套变换：

$$
{}^{E_i}\mathbf p = \mathbf Q_i^\top\bigl({}^{W}\mathbf p-\mathbf h_i\bigr), \qquad
{}^{E_i}\mathbf R = \mathbf Q_i^\top\,{}^{W}\mathbf R.
$$

位置先减去头显原点，再换到当时的水平朝向。朝向只更换参考轴，工具轴的名字不变，所以没有右乘 $\mathbf Q_i^{-1}$。第 0 帧头显的位置和偏航变为 0，俯仰和侧倾保留；双手一般不为 0。双爪模式不保存头显位姿，跳过这一步，TCP 留在 W。
