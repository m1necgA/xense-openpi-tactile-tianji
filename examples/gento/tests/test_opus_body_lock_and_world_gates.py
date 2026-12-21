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


def test_review_mustfix3_replay_enforces_body_lock_receipt_before_execute(tmp_path: Path) -> None:
    """PR #1 review Must-Fix #3: execute-mode replay must verify a valid body_lock receipt."""
    names = list(body_lock.BODY_JOINT_NAMES)
    target = {"lift": 0.15, "waist_pitch": 0.0, "waist_yaw": 0.0, "head_yaw": 0.0, "head_pitch": 0.0}
    receipt_path = tmp_path / "valid_body_lock.json"
    body_lock.verify_and_write_receipt(
        target, names, [target[n] for n in names], active_arm_publishers=[], receipt_path=receipt_path
    )

    cfg = safety_gates.SafetyConfig(dry_run=False, execute=True, speed_scale=1.0)
    gates = safety_gates.SafetyGates(cfg)
    backend = replay.MockTianjiBackend()
    ep = replay.synthetic_episode(backend.left_tcp, backend.right_tcp, steps=4, dx=0.002)

    # Missing receipt blocked
    with pytest.raises(safety_gates.SafetyGateError, match="body_lock receipt is required"):
        replay.TianjiReplay(backend, gates, fps=1000.0).run(ep, paced=False, require_body_lock=True)

    # Dual-master receipt (active ROS arm publisher) blocked
    bad_receipt = {
        "targets": target,
        "measured": target,
        "active_arm_publishers": ["/tj/arm_a_cmd"],
        "ros_control_released": True,
    }
    with pytest.raises(safety_gates.SafetyGateError, match="DUAL-MASTER CONFLICT"):
        replay.TianjiReplay(backend, gates, fps=1000.0).run(
            ep, paced=False, body_lock_receipt=bad_receipt, require_body_lock=True
        )

    # Valid receipt from body_lock.py passes cleanly
    res = replay.TianjiReplay(backend, gates, fps=1000.0).run(
        ep, paced=False, body_lock_receipt=receipt_path, require_body_lock=True
    )
    assert res["dry_run"] is False and res["submitted"] == len(res["plan"])


def test_review_mustfix4_mock_backend_default_clock_and_lerobot_loader(tmp_path: Path) -> None:
    """PR #1 review Must-Fix #4: default MockTianjiBackend clock matches time.monotonic
    and replay.load_lerobot_episode loads real LeRobot v3 parquet episodes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # 1. Default clock must NOT fail watchdog with ~2.9e9 ms
    cfg = safety_gates.SafetyConfig(dry_run=False, execute=True, speed_scale=1.0)
    gates = safety_gates.SafetyGates(cfg)
    backend = replay.MockTianjiBackend()
    ep = replay.synthetic_episode(backend.left_tcp, backend.right_tcp, steps=4, dx=0.002)
    res = replay.TianjiReplay(backend, gates, fps=1000.0).run(ep, paced=False)
    assert res["submitted"] == len(res["plan"])

    # 2. Load episode 1 out of a multi-episode LeRobot v3 parquet file (shuffled frame order)
    ds_dir = tmp_path / "lerobot_v3_sample"
    (ds_dir / "data" / "chunk-000").mkdir(parents=True)
    ep0 = replay.synthetic_episode(backend.left_tcp, backend.right_tcp, steps=3, dx=0.002)
    ep1 = replay.synthetic_episode(backend.left_tcp, backend.right_tcp, steps=4, dx=0.003)
    table = pa.table(
        {
            "episode_index": [0, 0, 0, 1, 1, 1, 1],
            "frame_index": [0, 1, 2, 3, 1, 0, 2],  # intentionally unsorted for ep1
            "observation.state": [r.tolist() for r in ep0] + [ep1[3].tolist(), ep1[1].tolist(), ep1[0].tolist(), ep1[2].tolist()],
        }
    )
    pq.write_table(table, ds_dir / "data" / "chunk-000" / "file-000.parquet")
    loaded = replay.load_lerobot_episode(ds_dir, episode_index=1)
    assert loaded.shape == ep1.shape
    np.testing.assert_allclose(loaded, ep1, atol=1e-9)


def test_review_shouldfix1_circular_hand_yaw_wrap_179_neg179() -> None:
    """PR #1 review S1: +179 deg & -179 deg hands must wrap to 2 deg spread and ~180 deg mean."""
    import replay_agent
    import tianji_frames

    def _pose(rot: np.ndarray, pos: list[float]) -> np.ndarray:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = rot
        m[:3, 3] = pos
        return m

    left = _pose(tianji_frames.rot_z(np.deg2rad(179.0)), [0.3, 0.2, 0.3])
    right = _pose(tianji_frames.rot_z(np.deg2rad(-179.0)), [0.3, -0.2, 0.3])
    home_l = _pose(np.eye(3), [0.3, 0.2, 0.3])
    home_r = _pose(np.eye(3), [0.3, -0.2, 0.3])
    yaw_rad, spread_deg = replay_agent.estimate_yaw_from_hands(
        tianji_frames.matrix_to_pose9(left),
        tianji_frames.matrix_to_pose9(right),
        home_l,
        home_r,
    )
    assert abs(spread_deg - 2.0) < 1e-6
    assert abs(abs(np.degrees(yaw_rad)) - 180.0) < 1e-6


def test_redteam_p0_2_body_lock_receipt_rejects_string_bool_missing_fields_stale_and_unapproved_pose() -> None:
    """Codex Red-Team P0-2: verify_body_lock_receipt must reject 'false', missing publishers/session/ts, stale, wrong pose."""
    import time

    target = {"lift": 0.15, "waist_pitch": 0.0, "waist_yaw": 0.0, "head_yaw": 0.0, "head_pitch": 0.0}
    now = time.time()
    valid = {
        "targets": target,
        "measured": target,
        "active_arm_publishers": [],
        "ros_control_released": True,
        "timestamp_s": now,
        "session_id": "sess-001",
        "controller_owner": "libpytianji",
    }
    body_lock.verify_body_lock_receipt(valid, now_s=now, expected_targets=target, expected_session_id="sess-001")

    # 1. Exact Codex counterexample: string "false" and missing active_arm_publishers
    with pytest.raises(body_lock.BodyLockError, match="strict bool"):
        body_lock.verify_body_lock_receipt({"ros_control_released": "false", "targets": target, "measured": target})

    # 2. Missing active_arm_publishers key (must NOT silently default to ())
    missing_pubs = {k: v for k, v in valid.items() if k != "active_arm_publishers"}
    with pytest.raises(body_lock.BodyLockError, match="active_arm_publishers"):
        body_lock.verify_body_lock_receipt(missing_pubs, now_s=now)

    # 3. Missing timestamp_s or stale receipt or future timestamp
    missing_ts = {k: v for k, v in valid.items() if k != "timestamp_s"}
    with pytest.raises(body_lock.BodyLockError, match="timestamp_s"):
        body_lock.verify_body_lock_receipt(missing_ts, now_s=now)
    stale = {**valid, "timestamp_s": now - 7200.0}
    with pytest.raises(body_lock.BodyLockError, match="stale"):
        body_lock.verify_body_lock_receipt(stale, now_s=now, max_age_s=600.0)
    future = {**valid, "timestamp_s": now + 60.0}
    with pytest.raises(body_lock.BodyLockError, match="future"):
        body_lock.verify_body_lock_receipt(future, now_s=now)

    # 4. Missing or mismatched session_id
    missing_sid = {k: v for k, v in valid.items() if k != "session_id"}
    with pytest.raises(body_lock.BodyLockError, match="session_id"):
        body_lock.verify_body_lock_receipt(missing_sid, now_s=now)
    with pytest.raises(body_lock.BodyLockError, match="session_id"):
        body_lock.verify_body_lock_receipt(valid, now_s=now, expected_session_id="sess-other")

    # 5. Targets == measured, but NOT matching approved expected_targets
    other_pose = {**target, "lift": 0.40}
    with pytest.raises(body_lock.BodyLockError, match="approved pose"):
        body_lock.verify_body_lock_receipt(valid, now_s=now, expected_targets=other_pose)


def test_redteam_p0_3_p0_4_p0_5_strict_config_bools_future_watchdog_joint_gate_and_lerobot_checks(tmp_path: Path) -> None:
    """Codex Red-Team P0-3 (string bool execute='false'), P0-4 (future watchdog), P0-5 (joint gate), LeRobot integrity."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # P0-3: Exact Codex counterexample SafetyConfig.from_mapping({"dry_run": False, "execute": "false"})
    for bad_cfg in (
        {"dry_run": False, "execute": "false"},
        {"dry_run": "true", "execute": False},
        {"dry_run": 0, "execute": 1},
        {"max_step_m": float("nan")},
        {"max_joint_velocity_deg_s": -10.0},
    ):
        with pytest.raises((ValueError, safety_gates.SafetyGateError)):
            safety_gates.SafetyConfig.from_mapping(bad_cfg)

    # P0-4: Exact Codex counterexample check_watchdog(999, 1) -> MUST reject negative age!
    gates = safety_gates.SafetyGates(safety_gates.SafetyConfig(dry_run=False, execute=True))
    with pytest.raises(safety_gates.SafetyGateError, match="future feedback timestamp"):
        gates.check_watchdog(999.0, 1.0)

    # P0-5: Joint step (>5 deg) and joint velocity (>180 deg/s) gates enforced
    q0 = np.zeros(7, dtype=np.float64)
    q_ok = np.zeros(7, dtype=np.float64)
    q_ok[6] = np.deg2rad(4.5)
    gates.check_joint_step(q0, q_ok, dt_s=1.0 / 30.0, arm="right")

    q_jump = np.zeros(7, dtype=np.float64)
    q_jump[6] = np.deg2rad(5.24)  # ep1 0.25x real peak
    with pytest.raises(safety_gates.SafetyGateError, match="step 5.24 deg > 5.00 deg"):
        gates.check_joint_step(q0, q_jump, dt_s=1.0 / 30.0, arm="right")

    # Within 5 deg step (4.0 deg) but at 100 Hz -> 400 deg/s > 180 deg/s
    q_fast = np.zeros(7, dtype=np.float64)
    q_fast[6] = np.deg2rad(4.0)
    with pytest.raises(safety_gates.SafetyGateError, match="velocity 400.0 deg/s > 180.0 deg/s"):
        gates.check_joint_step(q0, q_fast, dt_s=0.01, arm="right")

    # LeRobot loader rejects duplicate frame_index and missing frames
    backend = replay.MockTianjiBackend()
    ep = replay.synthetic_episode(backend.left_tcp, backend.right_tcp, steps=3, dx=0.002)
    dup_dir = tmp_path / "dup_ep"
    (dup_dir / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table({"episode_index": [0, 0, 0], "frame_index": [0, 1, 1], "observation.state": [r.tolist() for r in ep]}),
        dup_dir / "data" / "chunk-000" / "file-000.parquet",
    )
    with pytest.raises(ValueError, match="duplicate frame_index"):
        replay.load_lerobot_episode(dup_dir, 0)

    gap_dir = tmp_path / "gap_ep"
    (gap_dir / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table({"episode_index": [0, 0, 0], "frame_index": [0, 1, 3], "observation.state": [r.tolist() for r in ep]}),
        gap_dir / "data" / "chunk-000" / "file-000.parquet",
    )
    with pytest.raises(ValueError, match="missing/non-contiguous"):
        replay.load_lerobot_episode(gap_dir, 0)

    # Codex Round-2 P0-5: cross-shard mixed timestamps ([NaN, missing column]), duplicate [0.0, 0.0], decreasing [0.1, 0.0]
    eq_ts_dir = tmp_path / "eq_ts"
    (eq_ts_dir / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 0],
                "frame_index": [0, 1],
                "timestamp": [0.0, 0.0],
                "observation.state": [r.tolist() for r in ep[:2]],
            }
        ),
        eq_ts_dir / "data" / "chunk-000" / "file-000.parquet",
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        replay.load_lerobot_episode(eq_ts_dir, 0)

    dec_ts_dir = tmp_path / "dec_ts"
    (dec_ts_dir / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 0],
                "frame_index": [0, 1],
                "timestamp": [0.1, 0.0],
                "observation.state": [r.tolist() for r in ep[:2]],
            }
        ),
        dec_ts_dir / "data" / "chunk-000" / "file-000.parquet",
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        replay.load_lerobot_episode(dec_ts_dir, 0)

    mixed_dir = tmp_path / "mixed_shard_ts"
    (mixed_dir / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "frame_index": [0],
                "timestamp": [float("nan")],
                "observation.state": [ep[0].tolist()],
            }
        ),
        mixed_dir / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "frame_index": [1],
                "observation.state": [ep[1].tolist()],
            }
        ),
        mixed_dir / "data" / "chunk-000" / "file-001.parquet",
    )
    with pytest.raises(ValueError, match="inconsistent/mixed timestamp"):
        replay.load_lerobot_episode(mixed_dir, 0)

    # Codex Round-2 P0-2 wiring: TianjiReplay.run enforces expected_body_targets and expected_body_session_id
    names = list(body_lock.BODY_JOINT_NAMES)
    approved = {"lift": 0.15, "waist_pitch": 0.0, "waist_yaw": 0.0, "head_yaw": 0.0, "head_pitch": 0.0}
    rec = body_lock.verify_and_write_receipt(
        approved, names, [approved[n] for n in names], active_arm_publishers=[], session_id="sess-A"
    )
    exec_gates = safety_gates.SafetyGates(safety_gates.SafetyConfig(dry_run=False, execute=True, speed_scale=1.0))
    runner = replay.TianjiReplay(backend, exec_gates, fps=1000.0)
    with pytest.raises(safety_gates.SafetyGateError, match="approved pose"):
        runner.run(
            ep,
            paced=False,
            body_lock_receipt=rec,
            expected_body_targets={**approved, "lift": 0.30},
            expected_body_session_id="sess-A",
        )
    with pytest.raises(safety_gates.SafetyGateError, match="session_id"):
        runner.run(
            ep,
            paced=False,
            body_lock_receipt=rec,
            expected_body_targets=approved,
            expected_body_session_id="sess-B",
        )
    res_bound = runner.run(
        ep,
        paced=False,
        body_lock_receipt=rec,
        expected_body_targets=approved,
        expected_body_session_id="sess-A",
    )
    assert res_bound["submitted"] == len(res_bound["plan"])
