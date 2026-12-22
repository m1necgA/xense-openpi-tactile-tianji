# Gento × Xense XTac-UMI Offline Replay, Retargeting & Safety Framework

**2026-12-22 离线实验**　对比 FK Home、共享中点和姿态重基。实验配置未写入默认回放路径。 [完整报告](../../docs/gento/results/2026-12-22/Gento-Retarget-Replay.md)

> **STATUS: SIMULATION / OFFLINE ONLY — REAL HARDWARE NO-GO**
> 统一工程文档与实测进展已迁至 **[`docs/gento/00_PROJECT_STATUS.md`](../../docs/gento/00_PROJECT_STATUS.md)**；主执行路线严格锁定为 **`XTac-UMI TCP → Gento World TCP → world_to_sdk → submit_cartesian`**（IK 仅用于离线可达性与连续性审计）。

## Quick Start (Offline Only)

```bash
# 1. Run full unit & adversarial contract suite
pytest -q examples/gento/tests examples/gento/n0_toolkit

# 2. Offline dry-run (always submitted=0, execute=false)
python3 examples/gento/replay.py --run examples/gento/runs/dry-run.yaml

# 3. Audit exported long-form joints.csv
PYTHONPATH=examples/gento python3 examples/gento/audit_joints.py <joints.csv>
```

## Module Layout

| Path | Role | Evidence Tier |
|---|---|---|
| [`tianji_frames.py`](tianji_frames.py) | Official `rot6d`, `mirrored-v1`, pure-yaw rebase, `PinkPose`/`PinkToolKine`, strict `transform()` | `unit_test` |
| [`safety_gates.py`](safety_gates.py) | World-frame AABB, table, inter-arm, joint step/vel, watchdog, strict bool gates | `unit_test` |
| [`replay_agent.py`](replay_agent.py) & [`replay.py`](replay.py) | 1:1 pure-yaw replay planner, SLERP resampling, LeRobot v3 loader, `MockTianjiBackend` | `unit_test` + `offline_real_data` |
| [`body_lock.py`](body_lock.py) | Name-based slow body lock & dual-master ROS publisher blocker | `unit_test` |
| [`task_geometry.py`](task_geometry.py) | `shared_rigid`, `object_frame`, `contact_constraint` checks | `unit_test` |
| [`audit_retarget.py`](audit_retarget.py) & [`audit_joints.py`](audit_joints.py) | Standalone 29D retarget gate scanner & non-cross-failure joint anomaly auditor | `offline_real_data` + `sim_cpp` |
| [`n0_toolkit/`](n0_toolkit/README.md) | N0-VTLA 29D adapter, `qa_tactile_gate.py` (`ALL_NEG1`), fail-closed `GentoN0Client` (no RTC) | `unit_test` + `offline_real_data` |
| [`experimental/`](experimental/README.md) | Offline Pink C++ / tolerance / crossed-seed diagnostic harnesses (optional Pinocchio binding) | `sim_cpp` |

## Documentation Portal

- [00 · Project Status & Readiness Matrix](../../docs/gento/00_PROJECT_STATUS.md)
- [04 · TCP Cartesian Retargeting Math & Worked Example](../../docs/gento/04_RETARGET.md)
- [05 · Continuous IK & Reachability Analysis](../../docs/gento/05_IK_AND_REACHABILITY.md)
- [08 · Sanitized Experiment Results (Mac / 4090A / 4090B)](../../docs/gento/08_EXPERIMENT_RESULTS.md)
- [11 · V2 Roadmap (Calibration, `BD67`, TOPP-RA)](../../docs/gento/11_ROADMAP.md)
