# Gento / 天机

旧入口已冻结，不能当真机启动命令。

- `examples/gento/main.py`：ROS 2 `/tj` 21 维关节客户端。默认会发控制指令，不走官方 `libpytianji`，没有 dry-run、NaN 拦截、工作空间、桌面、双臂间距和看门狗。文件保留，启动即退出。
- `scripts/gento_serve_policy.py`：私有服务脚本。默认配置名 `pi05_gento_finetune` 和默认 checkpoint 路径在本仓不存在。文件保留，启动即退出。

当前可跑的是离线 Replay，默认 `dry_run=true`、`speed_scale=0.25`：

```bash
python examples/gento/replay.py --run examples/gento/runs/dry-run.yaml
python examples/gento/replay.py --run examples/gento/runs/replay.yaml
```

数学与单位在 `tianji_frames.py`：官方 rot6d 前两列 + Gram-Schmidt；`mirrored-v1` 常量 `C` 双手共用；纯 yaw `Rz(-yaw0)` 加每只手第 0 帧锚点，平移 1:1 米。`PinkPose` 是米制行主序 4×4。`PinkToolKine` 的毫米和度只在这一处换算。

五道硬安全门在 `safety_gates.py`，并由 `recipes/tianji-marvin.template.yaml` 强制打开：dry-run、速度/步长、工作空间 AABB 与桌面高度、双臂间距 ≥ 0.18 m、看门狗 / NaN / estop。模板里的单位阵外参和全零关节不是现场标定，未标定前只允许 dry-run / Mock。

本目录现在吃的是 rebase 后的 20D TCP（每侧 9 位姿 + 1 夹爪），不是旧客户端的 21 维关节，也不能把未 rebase 的 29D 直接当关节下发。仓库里还没有 Gento / 天机训练配置，官方 `scripts/serve_policy.py` 目前没有可加载的 Gento checkpoint 合同。

观测/动作合同、启动步骤以本页和 `docs/umi_retargeting/UMI到Gento全身逆解流程.md` 为准。`change-readme.md` 是 2026-12-02 的施工单，已经过期。
