"""Opus 5.5 Red-Team gates for Hengdong examples/gento: world-frame gates, pacing, body_lock."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

GENTO_DIR = Path(__file__).resolve().parents[1]
if str(GENTO_DIR) not in sys.path:
    sys.path.insert(0, str(GENTO_DIR))

import body_lock
import replay
import safety_gates
import tianji_frames


def _rot_x(rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _se3(rot: np.ndarray, xyz: list[float]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot
    m[:3, 3] = xyz
    return m


def test_world_frame_gates_catch_sdk_local_collision_and_table_penetration() -> None:
    t_w_l = _se3(_rot_x(-np.pi / 2.0), [0.0, 0.23, 1.0])
    t_w_r = _se3(_rot_x(np.pi / 2.0), [0.0, -0.23, 1.0])
    calib = tianji_frames.GentoCalib(
        T_W_base={"left": t_w_l, "right": t_w_r},
        tool_kine={"left": (0, 0, 200.92, 0, 0, 0), "right": (0, 0, 200.92, 0, 0, 0)},
        T_W_headcam=np.eye(4),
    )
    cfg = safety_gates.SafetyConfig(
        dry_run=False,
        execute=True,
        table_z_m=0.75,
        table_margin_m=0.03,
        workspace_min_m=np.array([-0.2, -0.8, 0.50]),
        workspace_max_m=np.array([1.0, 0.8, 1.60]),
        T_world_left_base=t_w_l,
        T_world_right_base=t_w_r,
    )
    gates = safety_gates.SafetyGates(cfg)

    # Collision in World W (0.0 m) while SDK-local distance is 0.20 m >= 0.18 m
    col_w = _se3(np.eye(3), [0.40, 0.0, 0.90])
    l_sdk = tianji_frames.world_to_sdk("left", col_w, calib)
    r_sdk = tianji_frames.world_to_sdk("right", col_w, calib)
    assert np.linalg.norm(l_sdk[:3, 3] - r_sdk[:3, 3]) >= 0.18
    with pytest.raises(safety_gates.SafetyGateError, match="inter-arm"):
        gates.evaluate_command_sdk(l_sdk, r_sdk, l_sdk, r_sdk, 1.0, 1.01)

    # Table penetration in World W (z=0.70 < 0.78) while SDK-local z > 0
    low_w = _se3(np.eye(3), [0.40, 0.25, 0.70])
    ok_w = _se3(np.eye(3), [0.40, -0.25, 0.95])
    l_low_sdk = tianji_frames.world_to_sdk("left", low_w, calib)
    r_ok_sdk = tianji_frames.world_to_sdk("right", ok_w, calib)
    assert l_low_sdk[2, 3] > 0.0
    with pytest.raises(safety_gates.SafetyGateError, match="table_z"):
        gates.evaluate_command_sdk(l_low_sdk, r_ok_sdk, l_low_sdk, r_ok_sdk, 1.0, 1.01)


def test_libpytianji_adapter_keeps_broken_builtin_checks_off() -> None:
    ad = replay.LibpytianjiAdapter({})
    assert ad.libpytianji_enable_inter_arm_distance_check is False
    assert ad.libpytianji_enable_workspace_check is False


def test_body_lock_by_name_slow_limits_and_dual_master_rejection(tmp_path: Path) -> None:
    # Shuffled joint order proves name-based lookup (never positional index)
    names = ["head_pitch", "waist_yaw", "lift", "head_yaw", "waist_pitch"]
    start = {"lift": 0.10, "waist_pitch": 0.0, "waist_yaw": 0.0, "head_yaw": 0.0, "head_pitch": 0.0}
    target = {"lift": 0.20, "waist_pitch": 0.10, "waist_yaw": 0.0, "head_yaw": 0.0, "head_pitch": 0.20}
    traj = body_lock.plan_slow_body_trajectory(start, target, rate_hz=50.0)
    # 0.10 m / 0.02 m/s = 5.0 s -> 250 steps at 50 Hz
    assert len(traj) == 250
    max_lift_step = max(abs(traj[i]["lift"] - traj[i - 1]["lift"]) for i in range(1, len(traj)))
    assert max_lift_step <= body_lock.MAX_LIFT_SPEED_M_S / 50.0 + 1e-12

    # Dual-master rejection when ROS arm publisher still alive
    positions = [target[n] for n in names]
    with pytest.raises(body_lock.BodyLockError, match="DUAL-MASTER CONFLICT"):
        body_lock.verify_and_write_receipt(
            target, names, positions, active_arm_publishers=["/tj/arm_a_cmd"]
        )

    # Settled error > 2 mm rejected
    bad_positions = [target[n] + (0.005 if n == "lift" else 0.0) for n in names]
    with pytest.raises(body_lock.BodyLockError, match="lift lock error"):
        body_lock.verify_and_write_receipt(target, names, bad_positions)

    # Clean receipt written when settled & zero arm publishers
    receipt_file = tmp_path / "body_lock_receipt.json"
    receipt = body_lock.verify_and_write_receipt(
        target, names, positions, active_arm_publishers=[], receipt_path=receipt_file
    )
    assert receipt.ros_control_released is True
    assert receipt_file.is_file()
