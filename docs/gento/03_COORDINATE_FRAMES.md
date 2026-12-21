# 03 · 坐标系约定与转换关系（Coordinate Frames）

> **权威入口**：仓库内所有坐标变换以 [`examples/gento/tianji_frames.py`](../../examples/gento/tianji_frames.py) 为唯一实现。历史草稿可参阅 [docs/umi_retargeting/coordinates.md](../umi_retargeting/coordinates.md) 与 [XTac-UMI-Description.md](../umi_retargeting/XTac-UMI-Description.md)。

---

## 1. 六大坐标系定义与关系图

```mermaid
graph LR
    U["UMI World Frame U<br/>Right-handed, metres, +Z up<br/>Tracker session / ep0 origin"]
    H["Head Frame H0<br/>HEAD_POSE [20:29]<br/>+X forward (taccap-collector)<br/>or +Z forward (xense-taccap-lerobot)"]
    E["Head-0 Pure-Yaw Frame E<br/>Only horizontal psi0 around +Z<br/>(Gravity direction preserved)"]
    W["Robot Trunk World Frame W<br/>Right-handed, metres, +Z up<br/>SafetyGates live here!"]
    B["Arm Base Frame B_L / B_R<br/>world_to_sdk: inv(T_W_base) @ T_W_tcp<br/>SE(3) checked via transform()"]
    T["TCP / Flange Frame<br/>UMI flat: +X finger, +Y left, +Z up<br/>PinkPose: 4x4 row-major, m<br/>PinkToolKine: [mm, deg] Rz(C)Ry(B)Rx(A)"]

    U -- "psi0 = atan2(R[1,0], R[0,0])" --> E
    H -. "60 deg elevation check" .-> E
    E -- "1:1 metre + anchor rebase" --> W
    W -- "to_base(T_W_base, T_W)" --> B
    B -- "tool_kine / IK" --> T
```

---

## 2. 四项最容易出错的坐标契约

### 2.1 `rot6d` 按列存储与严格正交化
- [`pose9_to_matrix()`](../../examples/gento/tianji_frames.py#L86-L110) 与 [`rot6d_to_matrix()`](../../examples/gento/tianji_frames.py#L119-L125) 严格将 `[r1, r2, r3, r4, r5, r6]` 解释为旋转矩阵的**前两列**（非行主序前两行！）：
  1. $b_1 = r_{1:3} / \|r_{1:3}\|_2$
  2. $b_2 = (r_{4:6} - (b_1^\top r_{4:6}) b_1) / \|\cdot\|_2$
  3. $b_3 = b_1 \times b_2$，$\det(R) = +1$
- [`transform()`](../../examples/gento/tianji_frames.py#L64-L73) 在边界处强校验 $4 \times 4$ 有限值、底行 $[0,0,0,1]$、$R^\top R = I_3$ 与 $\det(R) > 0$，直接拒绝反射矩阵与非正交矩阵。

### 2.2 `mirrored-v1` 左手镜像约定
- Xense 官方 `taccap` / `xtac-umi-g1` 默认导出 `tcp_frame_convention = "mirrored-v1"`：**录制端在离线校准外参时已将左手相对右手关于 XZ 平面镜像**（左右两手共享与右手一致的平放轴定义：`+X` 指尖、`+Y` 向左、`+Z` 向上），因此**推理与 Replay 端严禁再次乘以共轭翻转矩阵**（否则变成绕指尖轴二次翻转 180°）。
- 仅当某个独立训练数据显式以 `same-axes` 保存、且通过元数据核对时，才可调用转换器；CLI [`xense_umi_to_n0_adapter.py`](../../examples/gento/n0_toolkit/xense_umi_to_n0_adapter.py) 默认已恢复为 `mirrored-v1`（幂等前提：`mirrored-v1` 默认不修改轨迹）。

### 2.3 Flexiv 常量 `FLEXIV_FORWARD04_C` 不可迁移至 Gento
- [`FLEXIV_FORWARD04_C`](../../examples/gento/tianji_frames.py#L37-L42) 仅用于特定的两台 Flexiv Rizon4 臂。若把 UMI 平放轴（`+X` 指尖、`+Y` 左、`+Z` 上）直接对齐到 Gento/Marvin URDF 法兰默认约定（`+Z` 指尖、`+Y` 左指、`+X` 偏置侧），字面行列式为 $-1$（非合法旋转）。
- **正确做法**：通过实机标定 [`GentoCalib.tool_kine`](../../examples/gento/tianji_frames.py#L172-L190) 将左右从夹爪实际安装相位与闭合指尖中心直接标定为“TCP 即 UMI 轴约定”，运行时无需再套 `C`。

### 2.4 `PinkPose` vs `PinkToolKine` 单位与 Euler 顺序严格隔离
- **世界系 / Pink Pose**：米（m）、弧度（rad）、$4\times 4$ 行主序齐次矩阵；
- **厂商 `tool_kine` / Gento SDK**：毫米（mm）、度（deg），6 维向量 `[x_mm, y_mm, z_mm, A_deg, B_deg, C_deg]`；
- **Euler 旋转顺序**：内旋 `XYZ` / 外旋固定角，矩阵合成公式为 $R = R_z(C)\,R_y(B)\,R_x(A)$（见 [`pink_tool_kine_to_matrix`](../../examples/gento/tianji_frames.py#L397-L410)，已在 4090B 与 `libGentoSDKPY.so` 实测互算误差仅 `4.5e-6 deg`、`0.0 mm`）。
- **TacCap 夹爪物理偏置未决冲突**：Description 文档标称从夹爪等价系指尖相对安装面为 `[36.575, 0, 200.9217] mm`（带 12 mm 转接件为 `212.9217 mm`），主夹爪在 `base_link` 下偏置 `-11.5 mm`；而 `taccap/ee_transform.py` 另写有 `+21 mm` 外伸，须以上机卡尺实测裁决（见 [09_CALIBRATION.md](09_CALIBRATION.md)）。
