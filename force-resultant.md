# 六维合力怎么算

查阅日期：2026-12-02。传感器背景见 `tactile-sensors.md`。

六维合力是把接触面上的分布力压缩成一个力旋量：三个合力分量 $F_x, F_y, F_z$ 加三个合力矩分量 $M_x, M_y, M_z$。千觉 SDK 可以直接取，内部算法没有公开。

## 从 SDK 取

`Sensor.OutputType.ForceResultant` 在 API 文档里的说明是「六维合力向量」。

```python
from xensesdk import Sensor

sensor = Sensor.create("OP000064")
try:
    force, wrench = sensor.selectSensorInfo(
        Sensor.OutputType.Force,           # 三维分布力
        Sensor.OutputType.ForceResultant,  # 六维合力
    )
finally:
    sensor.release()
```

一次调用里同时请求，保证两个输出来自同一帧。

离线也能算：用 `Sensor.createSolver(...)` 创建求解器，先用无载荷的校正图 `calibrateSensor(rectify_image=...)`，再对每帧传 `rectify_image=`。XTac-UMI 数据集默认落盘的是 `rectify` 流，不落盘 `Force` / `ForceResultant`。官方 `difference` 基线在传感器 connect / init，不是 episode 第一帧。若第一帧已经接触，按「episode 第一帧」做参考会把接触力整段减掉。只有先证明该帧空载，才能把它当参考图。

## 原理

| 步骤 | 输入 | 输出 | 做法 |
|---|---|---|---|
| 1 | 触觉图像 | 三维位移场 | 深度图给法向位移 $u_z$，marker 位移给面内位移 $u_x, u_y$ |
| 2 | 三维位移场 | 三维分布力 | 弹性力学模型反演（边界元、有限元），或网络直接回归 |
| 3 | 三维分布力 | 六维合力 | 对所有节点求和 |

第三步：

$$
\mathbf{F} = \sum_i \mathbf{f}_i, \qquad
\mathbf{M} = \sum_i (\mathbf{r}_i - \mathbf{r}_0) \times \mathbf{f}_i
$$

$\mathbf{f}_i$ 是第 $i$ 个节点上的三维力，$\mathbf{r}_i$ 是该节点的位置，$\mathbf{r}_0$ 是力矩参考点。

合力和参考点无关。合力矩取决于参考点，换一个点数值就变：

$$
\mathbf{M}' = \mathbf{M} + (\mathbf{r}_0 - \mathbf{r}_0') \times \mathbf{F}
$$

所以比较两个传感器、两次录制或两套算法的力矩之前，要先确认参考点和坐标系一致。

千觉第二步具体用哪种方法没查到。XTac-UMI 文档提到合力和深度依赖「视触觉推理引擎」，缺 `onnxruntime` 会报错，说明至少有一部分是网络推理。

## 自己从分布力算

想自己控制参考点，或者核对 SDK 的结果时用。

```python
import numpy as np


def resultant_wrench(force, points, ref=None):
    """force: (H, W, 3) 节点力；points: (H, W, 3) 节点坐标；ref: 力矩参考点。"""
    f = force.reshape(-1, 3)
    r = points.reshape(-1, 3)
    if ref is None:
        ref = r.mean(axis=0)
    F = f.sum(axis=0)
    M = np.cross(r - ref, f).sum(axis=0)
    return np.concatenate([F, M])
```

如果 `Force` 是面力密度而不是节点力，求和前先乘每个节点代表的面积：

```python
f = force.reshape(-1, 3) * node_area  # node_area: 标量或 (H*W, 1)
```

## 用之前要实测确认的

文档没有写明以下几点：

| 问题 | 怎么确认 |
|---|---|
| 六个数的顺序 | 垂直按压，看哪个分量变化；再横向拖动、原地扭转各试一次 |
| 单位 | 用已知重量的砝码垂直压，对一下 $F_z$ 的量级 |
| 坐标系方向 | 朝已知方向拖动，看 $F_x$、$F_y$ 的正负 |
| 力矩参考点 | 在不同位置垂直按压同样的力；力矩为零的按压位置就是参考点 |
| `Force` 是节点力还是面力密度 | 自己求和的前三个分量和 `ForceResultant` 的前三个比 |
| `Force` 和 `Mesh3DInit` / `Mesh3D` 是否同一套网格 | 打印两者的 shape |

XTac-UMI PC 驱动在 0.1.6 把 `to_landscape` 从 `np.transpose` 改成顺时针 90°。旧库触觉图相对新库左右镜像。驱动只旋转图像通道，不旋转 SDK 的 `Force` / `Marker2D`。SDK 当场读出的合力仍在 SDK 原生坐标系。若从已经落盘的旧 `rectify` 事后重算，图像是镜像的，由图像推出的剪切符号会反；这不等于驱动把力向量也镜像了。旧集修复是整图左右翻转一次，并禁止与未翻转的新库混用。

## 可信度

合力是分布力求和得来的，分布力不准合力也不准。按「只做了单点法向力标定」的说法：

| 分量 | 状态 |
|---|---|
| $F_z$ | 单点垂直按压时对照过真值 |
| $F_x, F_y$ | 来自 marker 位移换算，没对照过真值 |
| $M_x, M_y, M_z$ | 既依赖未标定的切向力，又依赖力的分布位置，六个数里最不可靠 |

夹爪抓取通常是面接触加剪切，$F_x$、$F_y$ 和力矩只能当相对量或定性信号。需要切向信息时，直接用 marker 位移或原始图像更稳妥。

另外，力以无接触时的参考帧为基准。取参考帧时凝胶上压着东西，这部分力会被整段减掉，后面所有合力都带偏移。

## 来源

- XenseSDK API：https://docs.xenserobotics.com/docs/latest/sdk/xensesdk/api
- XenseSDK 后处理模式：https://docs.xenserobotics.com/docs/latest/sdk/xensesdk/post-processing-mode
- XTac-UMI G1 文档仓库：https://github.com/XenseRobotics-AI/XTac-UMI-G1-Docs
