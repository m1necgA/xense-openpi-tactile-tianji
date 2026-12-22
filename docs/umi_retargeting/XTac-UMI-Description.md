# XTac-UMI-Description

XTac-UMI G1 夹爪的机器人描述：URDF、Xacro、MJCF、USD。可以打成 ROS 2 包（Humble / Jazzy），也可以做成不依赖 ROS 的 Python wheel。

## 目的

给仿真、可视化和机械臂挂接一份一致的几何与坐标系，避免各仓库各写一份夹爪模型。

| 模型 | 是什么 | 用来做什么 |
| --- | --- | --- |
| Master（主夹爪，左/右） | 手持 leader | 数采时人拿着的那只；SDK 里也称 leader |
| Slave（从夹爪） | 装在机械臂上的 follower | 裸夹爪，或带 12 mm 的 Asm_link 转接件 |
| `taccap_description` | 从夹爪的 ROS 包 | URDF、Xacro 宏、MJCF、USD、RViz |
| `taccap_master_description` | 主夹爪的 ROS 包 | 左右 URDF、MuJoCo 预览、带开合动画的 USD |

夹指开合 0 到 28.92°（0.5047 rad），右指主动、左指镜像。按 `TACCAP_FLANGE_FRAMES-zh.md`：从夹爪（及主夹爪的“从夹爪等效系”）闭合指尖中心相对法兰安装面为 `[0.036575, 0, 0.2009217]` m（带 12 mm 转接件为 `0.2129217` m）；主夹爪 URDF 的 `base_link` 相对从夹爪等效系有 `z = -0.0115 m` 偏置，故相对主夹爪 `base_link` 的 z 为 `0.1894217` m。主从 EEF、指尖和相机在文档中标称 0.1 mm 内对齐（但与 `xense-taccap-lerobot` `ee_transform.py` 的从爪外伸 21 mm 存在冲突，上机前须实物测量裁决）。

## 用法

ROS 2 里看模型：

```bash
cd ~/ws/src && git clone https://github.com/XenseRobotics-AI/XTac-UMI-Description.git
cd ~/ws && colcon build && source install/setup.bash
ros2 launch taccap_description display.launch.py with_mount:=true
ros2 launch taccap_master_description display.launch.py side:=left
```

挂到机械臂法兰时，`+Z` 沿工具轴，用 `rpy="0 0 θ"` 设定绕 Z 的安装相位。父 link 一般是 `tool0`，子 link 是 `<side>_taccap_base_link`。这是夹爪装到臂上的法兰约定。手持采集写入数据集的 `tcp.*` 使用 mirrored-v1 / UMI EE：平放时 X 前、Y 左、Z 上，指尖沿 +X。不要用法兰 +Z 去解释数据集里的 `r1..r6`。

不装 ROS 时：

```bash
pip install git+https://github.com/XenseRobotics-AI/XTac-UMI-Description.git
```

```python
from taccap_description import get_urdf_path, get_mjcf_path, get_usd_path
from taccap_master_description import get_master_urdf_path

get_urdf_path(with_mount=True)
get_master_urdf_path(side="left")
```

纯 `.urdf` 使用相对网格路径，URDF 查看器可以直接打开。坐标系全文在 [夹爪法兰坐标系说明](https://github.com/XenseRobotics-AI/XTac-UMI-Description/blob/604573a0fbd4f49c4c0a4a9b69dc124e62b53946/docs/TACCAP_FLANGE_FRAMES-zh.md)。

## 和旁边仓库的关系

`xense-lerobot-viewer` 回放 TacCap 数据时使用这里的一类 URDF。电机、IMU 和相机内参不在本仓库，在 TacCap-Gripper SDK。采集步骤在 `xense-taccap-lerobot`。
