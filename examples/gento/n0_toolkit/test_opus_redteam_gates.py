"""Opus 5.5 Red-Team & A800 Verified Contract Regression Suite (Section 7 A/B gates)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import gento_n0_client as n0_client
import gento_replay as replay
import gento_safety_gates as gates_mod
import gento_umi_frame_bridge as bridge
import qa_tactile_gate as qa
import xense_umi_to_n0_adapter as adapter


def _rot_x(rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _make_se3(rot: np.ndarray, xyz: list[float] | np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return mat


def _gento_calib_fixture() -> bridge.GentoCalib:
    # Realistic Marvin/Gento arm-local SDK bases: left rotated -90 deg X at y=+0.23, right +90 deg X at y=-0.23
    t_w_left = _make_se3(_rot_x(-np.pi / 2.0), [0.0, 0.23, 1.0])
    t_w_right = _make_se3(_rot_x(np.pi / 2.0), [0.0, -0.23, 1.0])
    # Head camera pitched down 25 deg, yawed +20 deg
    t_w_head = _make_se3(bridge.rot_z(np.deg2rad(20.0)) @ _rot_y(np.deg2rad(25.0)), [0.05, 0.0, 1.45])
    return bridge.GentoCalib(
        T_W_base={"left": t_w_left, "right": t_w_right},
        tool_kine={"left": (0.0, 0.0, 200.92, 0.0, 0.0, 0.0), "right": (0.0, 0.0, 200.92, 0.0, 0.0, 0.0)},
        T_W_headcam=t_w_head,
        body_lock={"lift": 0.15, "waist_pitch": 0.0, "waist_yaw": 0.0, "head_yaw": 0.0, "head_pitch": 0.436},
    )


def test_opus_p0_inter_arm_collision_caught_in_world_frame_even_when_sdk_dist_large() -> None:
    """Opus Section 4 P0 counterexample: colliding TCPs in World W look >=0.24 m apart in SDK-local frames."""
    calib = _gento_calib_fixture()
    collide_w = _make_se3(np.eye(3), [0.40, 0.0, 0.90])
    left_sdk = bridge.world_to_sdk("left", collide_w, calib)
    right_sdk = bridge.world_to_sdk("right", collide_w, calib)

    # Confirm the exact libpytianji bug: naive SDK-local translation distance is 0.20 m (>= 0.18 m limit!),
    # so libpytianji's built-in inter-arm check would PASS even while the two hands collide at 0.0 m!
    naive_sdk_dist = float(np.linalg.norm(left_sdk[:3, 3] - right_sdk[:3, 3]))
    assert naive_sdk_dist >= 0.18

    cfg = gates_mod.SafetyConfig(
        dry_run=False,
        execute=True,
        table_z_m=0.75,
        table_margin_m=0.03,
        workspace_min_m=np.array([-0.2, -0.8, 0.78]),
        workspace_max_m=np.array([1.0, 0.8, 1.6]),
        min_tcp_distance_m=0.18,
        T_world_left_base=calib.T_W_base["left"],
        T_world_right_base=calib.T_W_base["right"],
    )
    gates = gates_mod.SafetyGates(cfg)
    with pytest.raises(gates_mod.SafetyGateError, match="inter-arm TCP distance"):
        gates.evaluate_command_sdk(left_sdk, right_sdk, left_sdk, right_sdk, last_feedback_s=1.0, now_s=1.01)


def test_opus_p0_table_penetration_caught_in_world_frame_even_when_sdk_z_positive() -> None:
    """Opus Section 5 P0 counterexample: World z=0.70 below table 0.75, even though SDK-local z is positive."""
    calib = _gento_calib_fixture()
    left_below_table_w = _make_se3(np.eye(3), [0.40, 0.25, 0.70])
    right_safe_w = _make_se3(np.eye(3), [0.40, -0.25, 0.95])
    left_sdk = bridge.world_to_sdk("left", left_below_table_w, calib)
    right_sdk = bridge.world_to_sdk("right", right_safe_w, calib)
    # In SDK local frame, left_sdk z is +0.02 (positive, would pass naive SDK check with table=0)
    assert left_sdk[2, 3] > 0.0

    cfg = gates_mod.SafetyConfig(
        dry_run=False,
        execute=True,
        table_z_m=0.75,
        table_margin_m=0.03,
        workspace_min_m=np.array([-0.2, -0.8, 0.50]),
        workspace_max_m=np.array([1.0, 0.8, 1.60]),
        T_world_left_base=calib.T_W_base["left"],
        T_world_right_base=calib.T_W_base["right"],
    )
    gates = gates_mod.SafetyGates(cfg)
    with pytest.raises(gates_mod.SafetyGateError, match="table_z\\+margin"):
        gates.evaluate_command_sdk(left_sdk, right_sdk, left_sdk, right_sdk, last_feedback_s=1.0, now_s=1.01)


def test_opus_p0_libpytianji_adapter_keeps_broken_builtin_checks_disabled() -> None:
    tpl = Path(__file__).parent / "configs" / "gento_taccap_template.yaml"
    ad = replay.LibpytianjiAdapter(tpl)
    assert ad.libpytianji_enable_inter_arm_distance_check is False
    assert ad.libpytianji_enable_workspace_check is False


def test_opus_p0_replay_strict_pacing_and_20mm_tracking_error_hold() -> None:
    """Opus P0 #4 + Section 6.2: replay paces at 1/fps and holds on >20 mm tracking error."""
    calib = _gento_calib_fixture()
    t_now = [100.0]

    def fake_clock() -> float:
        return t_now[0]

    def fake_sleep(dt: float) -> None:
        t_now[0] += float(dt)

    start_l_w = _make_se3(np.eye(3), [0.40, 0.25, 0.95])
    start_r_w = _make_se3(np.eye(3), [0.40, -0.25, 0.95])
    backend = replay.MockTianjiBackend(
        left_tcp=bridge.world_to_sdk("left", start_l_w, calib),
        right_tcp=bridge.world_to_sdk("right", start_r_w, calib),
        clock=fake_clock,
    )
    cfg = gates_mod.SafetyConfig(
        dry_run=False,
        execute=True,
        speed_scale=0.25,
        table_z_m=0.75,
        table_margin_m=0.03,
        workspace_min_m=np.array([-0.2, -0.8, 0.78]),
        workspace_max_m=np.array([1.0, 0.8, 1.6]),
        max_step_m=0.04,
        max_tracking_error_m=0.020,
        T_world_left_base=calib.T_W_base["left"],
        T_world_right_base=calib.T_W_base["right"],
    )
    gates = gates_mod.SafetyGates(cfg)
    runner = replay.GentoReplay(backend, gates, clock=fake_clock, sleep_fn=fake_sleep, fps=30.0)

    # Small 5-frame UMI move (+2 cm in X)
    ep = np.zeros((5, 20), dtype=np.float64)
    for t in range(5):
        l_m = _make_se3(np.eye(3), [0.30 + 0.005 * t, 0.20, 0.10])
        r_m = _make_se3(np.eye(3), [0.30 + 0.005 * t, -0.20, 0.10])
        ep[t, :9] = bridge.matrix_to_pose9(l_m)
        ep[t, 9] = 1.0
        ep[t, 10:19] = bridge.matrix_to_pose9(r_m)
        ep[t, 19] = 1.0

    result = runner.run(ep, fps=30.0, paced=True)
    assert result["dry_run"] is False
    times = np.asarray(result["dispatch_times_s"], dtype=np.float64)
    assert len(times) >= 5
    dts = np.diff(times)
    assert np.allclose(dts, 1.0 / 30.0, atol=1e-6)
    # Verify commands sent to backend are in SDK frame (not World frame) and map back to World cleanly
    last_l_sdk, last_r_sdk = backend.commands[-1]
    last_l_w = bridge.sdk_to_world("left", last_l_sdk, calib)
    np.testing.assert_allclose(last_l_w[:3, 3], [0.42, 0.25, 0.95], atol=1e-6)

    # Now inject >20 mm tracking lag on backend.get_state -> MUST raise gate_tracking & hold!
    class LaggingBackend(replay.MockTianjiBackend):
        def get_state(self) -> replay.TianjiState:
            st = super().get_state()
            if len(self.commands) >= 2:
                # Freeze measured TCP 30 mm behind in World X
                lag_w = bridge.sdk_to_world("left", st.left_tcp, calib)
                lag_w[0, 3] -= 0.030
                st.left_tcp = bridge.world_to_sdk("left", lag_w, calib)
            return st

    lag_backend = LaggingBackend(
        left_tcp=bridge.world_to_sdk("left", start_l_w, calib),
        right_tcp=bridge.world_to_sdk("right", start_r_w, calib),
        clock=fake_clock,
    )
    lag_runner = replay.GentoReplay(lag_backend, gates, clock=fake_clock, sleep_fn=fake_sleep, fps=30.0)
    with pytest.raises(gates_mod.SafetyGateError, match="tracking error"):
        lag_runner.run(ep, fps=30.0, paced=True)
    assert lag_backend.held is True


def _write_mp4_from_frames(path: Path, frames: np.ndarray, fps: int = 30) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t_len, h, w, c = frames.shape
    assert c == 3
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-g",
        "5",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    res = subprocess.run(cmd, input=frames.astype(np.uint8).tobytes(), capture_output=True, check=False)
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")


def _build_multiep_v3_taccap_dataset(root: Path) -> Path:
    """Build a realistic 3-episode LeRobot v3 taccap v0.1.6+ dataset with ONE shared mp4 per stream.

    - NO tcp_frame_convention in info.json (matches official xense-taccap-lerobot v0.1.6+)
    - Episode 0 (frames 0..9): still zero-contact tactile -> PASS
    - Episode 1 (frames 10..19): large tactile delta at frames 10..12 -> MUST FAIL QA
    - Episode 2 (frames 20..29): still zero-contact tactile -> PASS
    """
    fps = 30
    ep_len = 10
    total = 3 * ep_len
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)

    rows = []
    for ep in range(3):
        for f in range(ep_len):
            gidx = ep * ep_len + f
            yaw = np.deg2rad(15.0 * ep)
            l_pose = bridge.matrix_to_pose9(_make_se3(bridge.rot_z(yaw), [0.30 + 0.002 * f, 0.20, 0.10]))
            r_pose = bridge.matrix_to_pose9(_make_se3(bridge.rot_z(yaw), [0.30 + 0.002 * f, -0.20, 0.10]))
            h_pose = bridge.matrix_to_pose9(_make_se3(bridge.rot_z(yaw) @ _rot_y(np.deg2rad(20.0)), [0.0, 0.0, 0.50]))
            vec29 = np.concatenate([l_pose, [1.0], r_pose, [1.0], h_pose]).astype(np.float32)
            rows.append(
                {
                    "observation.state": vec29,
                    "action": vec29,
                    "timestamp": np.float32(f / fps),
                    "frame_index": np.int64(f),
                    "episode_index": np.int64(ep),
                    "index": np.int64(gidx),
                    "task_index": np.int64(0),
                }
            )
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)
    pd.DataFrame({"task_index": [0], "task": ["pick up red cube"]}).to_parquet(
        root / "meta" / "tasks.parquet", index=False
    )

    video_keys = (
        "observation.images.head_right",
        "observation.images.left_wrist",
        "observation.images.right_wrist",
        "observation.images.left_tactile_left",
        "observation.images.left_tactile_right",
        "observation.images.right_tactile_left",
        "observation.images.right_tactile_right",
    )
    h, w = 32, 32
    base_frames = np.full((total, h, w, 3), 120, dtype=np.uint8)
    # Make ONLY episode 1's tactile frames 10..12 strongly active (high contact diff)
    dirty_tactile = base_frames.copy()
    dirty_tactile[10] = 20
    dirty_tactile[11] = 230
    dirty_tactile[12] = 30

    for vk in video_keys:
        frames = dirty_tactile if vk == "observation.images.left_tactile_left" else base_frames
        _write_mp4_from_frames(root / "videos" / vk / "chunk-000" / "file-000.mp4", frames, fps=fps)

    ep_rows = []
    for ep in range(3):
        er: dict[str, object] = {
            "episode_index": ep,
            "length": ep_len,
            "dataset_from_index": ep * ep_len,
            "dataset_to_index": (ep + 1) * ep_len,
            "tasks": ["pick up red cube"],
        }
        for vk in video_keys:
            er[f"videos/{vk}/chunk_index"] = 0
            er[f"videos/{vk}/file_index"] = 0
            er[f"videos/{vk}/from_timestamp"] = float(ep * ep_len) / fps
            er[f"videos/{vk}/to_timestamp"] = float((ep + 1) * ep_len) / fps
        ep_rows.append(er)
    pd.DataFrame(ep_rows).to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet", index=False)

    features = {
        "observation.state": {"dtype": "float32", "shape": [29], "names": adapter.STATE_NAMES_29},
        "action": {"dtype": "float32", "shape": [29], "names": adapter.STATE_NAMES_29},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for vk in video_keys:
        features[vk] = adapter._video_feature(w, h, fps)

    # Deliberately OMIT tcp_frame_convention (matches official xense-taccap-lerobot v0.1.6+!)
    info = {
        "codebase_version": "v3.0",
        "collection_stack": "xense-taccap-lerobot",
        "fps": fps,
        "total_episodes": 3,
        "total_frames": total,
        "total_tasks": 1,
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return root


def test_opus_p0_official_taccap_v3_multiep_qa_slicing_and_same_axes(tmp_path: Path) -> None:
    """Covers Opus P0 #1 (official taccap without tcp_frame_convention), P0 #2 (v3 multi-ep mp4),
    P1 (real task text preserved), and A800 verified mirrored-v1 -> same-axes idempotency."""
    src = _build_multiep_v3_taccap_dataset(tmp_path / "src_taccap_v3")

    # 1) QA MUST catch ONLY episode 1 (frames 10..12), passing episodes 0 & 2!
    report = qa.run_qa(src)
    assert report["failed_episode_indices"] == [1]
    assert report["n_passed"] == 2

    # 2) Without --source-tcp-convention, adapter refuses silent guessing
    with pytest.raises(adapter.AdapterError, match="source-tcp-convention"):
        adapter.convert_dataset(src, tmp_path / "dst_fail", head_camera="head_right", dry_run=True)

    # 3) With explicit source_tcp_convention="mirrored-v1" and target="same-axes" (A800 149591):
    #    real ffmpeg re-encode trims & concats episodes 0 and 2 cleanly!
    dst = tmp_path / "dst_n0_same_axes"
    manifest = adapter.convert_dataset(
        src,
        dst,
        head_camera="head_right",
        dry_run=False,
        tactile_orientation="rot90",
        source_tcp_convention="mirrored-v1",
        target_tcp_convention="same-axes",
    )
    assert manifest["kept_episodes"] == [0, 2]
    assert list(manifest["dropped_episodes"].keys()) == ["1"]
    assert manifest["tcp_frame_convention"] == "same-axes"
    assert manifest["left_r4_r6_negated_for_same_axes"] is True
    assert manifest["source_tcp_convention_declared"] is True

    # Verify real task text preserved (NOT "synthetic") AND v3 video timestamps exist!
    ep_df = pd.read_parquet(dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert list(ep_df["tasks"].iloc[0]) == ["pick up red cube"]
    assert ep_df["videos/observation.image.left_wrist_left_tactile/from_timestamp"].tolist() == pytest.approx(
        [0.0, 10.0 / 30.0], abs=1e-4
    )
    # Re-run QA on the re-encoded output: BOTH kept episodes (0 & 1 renumbered) MUST pass!
    out_qa = qa.run_qa(dst)
    assert out_qa["n_episodes"] == 2
    assert out_qa["failed_episode_indices"] == []

    # Verify left_tcp.r4..r6 was negated relative to mirrored-v1, AND re-converting same-axes is idempotent!
    dst2 = tmp_path / "dst_n0_idempotent"
    manifest2 = adapter.convert_dataset(
        dst,
        dst2,
        head_camera="head_right",
        dry_run=True,
        target_tcp_convention="same-axes",
    )
    assert manifest2["left_r4_r6_negated_for_same_axes"] is False
    df1 = pd.read_parquet(dst / "data" / "chunk-000" / "file-000.parquet")
    df2 = pd.read_parquet(dst2 / "data" / "chunk-000" / "file-000.parquet")
    np.testing.assert_allclose(
        np.stack(df1["observation.state"].to_numpy()),
        np.stack(df2["observation.state"].to_numpy()),
        atol=1e-6,
    )


def test_opus_p2_constant_contact_reference_serial_suffix_and_elevation_guard() -> None:
    # Constant contact at t=0 (zero frame-to-frame diff, but differs from unloaded reference) -> MUST FAIL
    pressed = np.full((3, 8, 8, 3), 200.0)
    unloaded = np.full((8, 8, 3), 100.0)
    assert qa.evaluate_t0_contact(pressed)["ok"] is True
    res_ref = qa.evaluate_t0_contact(pressed, unloaded_reference=unloaded)
    assert res_ref["ok"] is False
    assert res_ref["ref_diff_mean"] == pytest.approx(100.0)

    # GSPS01 serial with m/s suffix (lerobot-xense bug fix)
    assert qa.parse_tactile_finger_from_serial("GSPS01A29Z0023m") == "left"
    assert qa.parse_tactile_finger_from_serial("GSPS01A29Z0024s") == "right"

    # Heading elevation > 60 deg rejected
    steep_rot = _rot_y(np.deg2rad(70.0))
    steep_pose9 = bridge.matrix_to_pose9(_make_se3(steep_rot, [0.0, 0.0, 1.5]))
    with pytest.raises(ValueError, match="elevation"):
        bridge.yaw_from_head_pose9(steep_pose9)


def test_opus_section7_n0_metadata_guards_and_virtual_head0_roundtrip() -> None:
    """Covers Opus #6 P0 (double composition), double tactile latch, PyTorch RTC/--record ban,
    multi-episode baseline reset, arms_only vs A800 29D RelRot, and E<->W<->SDK roundtrip."""
    calib = _gento_calib_fixture()

    # E <-> W <-> SDK roundtrip < 1e-9
    h0, psi0 = bridge.head0_from_camera(calib.T_W_headcam)
    pose_w = _make_se3(bridge.rot_z(0.4) @ _rot_y(-0.2), [0.45, 0.18, 0.92])
    pose_e = bridge.world_to_head0(pose_w, h0, psi0)
    pose_w_back = bridge.head0_to_world(pose_e, h0, psi0)
    np.testing.assert_allclose(pose_w_back, pose_w, atol=1e-9)
    for side in ("left", "right"):
        sdk = bridge.world_to_sdk(side, pose_w, calib)
        w_back = bridge.sdk_to_world(side, sdk, calib)
        np.testing.assert_allclose(w_back, pose_w, atol=1e-9)

    # Virtual Head-0 29D state keeps locked head pitch/roll (not identity!)
    s29 = n0_client.build_virtual_head0_state29(
        _make_se3(np.eye(3), [0.40, 0.25, 0.95]),
        0.8,
        _make_se3(np.eye(3), [0.40, -0.25, 0.95]),
        0.9,
        calib.T_W_headcam,
    )
    assert s29.shape == (29,)
    head_rot_e = bridge.pose9_to_matrix(s29[20:29])[:3, :3]
    # Pitch 25 deg preserved -> NOT identity
    assert not np.allclose(head_rot_e, np.eye(3), atol=1e-2)
    # Distribution gate
    q01 = s29 - 0.1
    q99 = s29 + 0.1
    assert n0_client.check_state_distribution_gate(s29, q01, q99)["ok"] is True
    bad_s29 = s29.copy()
    bad_s29[0] += 0.5
    gate_res = n0_client.check_state_distribution_gate(bad_s29, q01, q99)
    assert gate_res["ok"] is False and 0 in gate_res["out_of_range_dims"]

    # Double composition BLOCKED when A800 serve_policy.py already runs RelRotAbsoluteActions
    with pytest.raises(ValueError, match="DOUBLE COMPOSITION BLOCKED"):
        n0_client.validate_n0_server_metadata(
            {"actions_are_absolute": True, "action_horizon": 50},
            client_action_contract=n0_client.ACTION_CONTRACT_RELROT,
        )
    # Double tactile latch BLOCKED when serve_zmq.py owns baseline
    with pytest.raises(ValueError, match="DOUBLE TACTILE LATCH BLOCKED"):
        n0_client.validate_n0_server_metadata(
            {"actions_are_absolute": True, "tactile_baseline_owner": "server"},
            client_action_contract=n0_client.ACTION_CONTRACT_ABSOLUTE,
            client_latches_tactile=True,
        )
    # PyTorch N0 bans RTC and --record
    with pytest.raises(RuntimeError, match="RTC"):
        n0_client.validate_n0_server_metadata({"actions_are_absolute": True}, rtc_enabled=True)
    with pytest.raises(RuntimeError, match="record"):
        n0_client.validate_n0_server_metadata({"actions_are_absolute": True}, record_enabled=True)

    # arms_only=True keeps head [20:29] untouched; arms_only=False matches A800 _RELROT_BLOCKS [0:29]
    rel29 = s29.copy()
    rel29[20:23] = [0.01, 0.02, 0.03]
    res_arms = n0_client.restore_relrot_absolute(s29, rel29, arms_only=True)
    np.testing.assert_allclose(res_arms[20:29], rel29[20:29], atol=1e-9)

    # Multi-episode TactileBaselineLatch.reset() isolates episode 1 from episode 0
    latch = n0_client.TactileBaselineLatch()
    ep0_base = {k: np.full((8, 8, 3), 10, dtype=np.uint8) for k in n0_client.TACTILE_KEYS}
    ep1_base = {k: np.full((8, 8, 3), 90, dtype=np.uint8) for k in n0_client.TACTILE_KEYS}
    latch.latch(ep0_base)
    latch.reset()
    assert latch.locked is False
    latch.latch(ep1_base)
    stacked = latch.stack(ep1_base)
    assert int(stacked[n0_client.TACTILE_KEYS[0]][0].mean()) == 90


def test_opus_g1_gravity_preserved_under_30deg_head_pitch() -> None:
    """Opus G1/G7 clarification: 30 deg fixed head pitch tilts gravity under inv(T_head0),
    whereas pure-yaw backpack export preserves vertical +20 cm lift strictly along +Z."""
    head_pitch30 = _make_se3(_rot_y(np.deg2rad(30.0)), [0.0, 0.0, 1.5])
    hand_start_w = _make_se3(np.eye(3), [0.30, 0.15, 1.00])
    hand_lift_w = _make_se3(np.eye(3), [0.30, 0.15, 1.20])

    # Wrong 6-DoF inv(T_head0): +20 cm vertical lift gets tilted into X and Z!
    inv_head = np.linalg.inv(head_pitch30)
    bad_delta = (inv_head @ hand_lift_w)[:3, 3] - (inv_head @ hand_start_w)[:3, 3]
    assert abs(bad_delta[0]) > 0.09  # ~10 cm horizontal error!
    assert abs(bad_delta[2] - 0.20) > 0.02  # ~17.3 cm instead of 20 cm

    # Official pure-yaw export: +20 cm vertical lift stays strictly [0, 0, +0.20]!
    h0_p9 = bridge.matrix_to_pose9(head_pitch30)
    good_start = bridge.backpack_yaw_export_pose9(bridge.matrix_to_pose9(hand_start_w), h0_p9)
    good_lift = bridge.backpack_yaw_export_pose9(bridge.matrix_to_pose9(hand_lift_w), h0_p9)
    np.testing.assert_allclose(good_lift[:3] - good_start[:3], [0.0, 0.0, 0.20], atol=1e-9)


def test_review_mustfix1_cli_default_preserves_mirrored_v1_and_optin_same_axes(tmp_path: Path) -> None:
    """PR #1 review Must-Fix #1: CLI default must keep mirrored-v1 (no silent left-hand flip);
    same-axes flip happens ONLY when explicitly requested via --target-tcp-convention same-axes."""
    import pyarrow.parquet as pq
    from test_xense_umi_to_n0_adapter import write_synthetic_dataset

    src = write_synthetic_dataset(tmp_path / "src_cli")
    dst_default = tmp_path / "dst_default"
    rc_default = adapter.main(
        [
            "--src",
            str(src),
            "--dst",
            str(dst_default),
            "--head-camera",
            "head_right",
            "--dry-run",
            "--overwrite",
            "--skip-qa",
        ]
    )
    assert rc_default == 0
    info_def = json.loads((dst_default / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info_def["tcp_frame_convention"] == "mirrored-v1"

    dst_same = tmp_path / "dst_same"
    rc_same = adapter.main(
        [
            "--src",
            str(src),
            "--dst",
            str(dst_same),
            "--head-camera",
            "head_right",
            "--target-tcp-convention",
            "same-axes",
            "--dry-run",
            "--overwrite",
            "--skip-qa",
        ]
    )
    assert rc_same == 0
    info_same = json.loads((dst_same / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info_same["tcp_frame_convention"] == "same-axes"

    # Left TCP r4..r6 (cols 6:9) must be exact negatives between mirrored-v1 and same-axes; right unchanged
    st_def = np.stack(
        pq.read_table(dst_default / "data" / "chunk-000" / "file-000.parquet")["observation.state"].to_pylist()
    )
    st_same = np.stack(
        pq.read_table(dst_same / "data" / "chunk-000" / "file-000.parquet")["observation.state"].to_pylist()
    )
    np.testing.assert_allclose(st_same[:, 6:9], -st_def[:, 6:9], atol=1e-6)
    np.testing.assert_allclose(st_same[:, 10:20], st_def[:, 10:20], atol=1e-6)


def test_review_mustfix2_missing_server_metadata_fails_closed() -> None:
    """PR #1 review Must-Fix #2: empty or partial server metadata must be rejected by default."""
    for contract in (n0_client.ACTION_CONTRACT_ABSOLUTE, n0_client.ACTION_CONTRACT_RELROT):
        with pytest.raises(ValueError, match="MISSING CONTRACT"):
            n0_client.validate_n0_server_metadata({}, client_action_contract=contract)
    with pytest.raises(ValueError, match="MISSING CONTRACT"):
        n0_client.validate_n0_server_metadata(
            {"actions_are_absolute": True, "action_horizon": 50},
            client_action_contract=n0_client.ACTION_CONTRACT_ABSOLUTE,
        )
    # Complete explicit metadata succeeds
    n0_client.validate_n0_server_metadata(
        {"actions_are_absolute": True, "tactile_baseline_owner": "client", "action_horizon": 50},
        client_action_contract=n0_client.ACTION_CONTRACT_ABSOLUTE,
        client_latches_tactile=True,
    )


def test_redteam_p0_1_n0_contract_rejects_wrong_types_unverified_step_and_reconnect_drift() -> None:
    """Codex Red-Team P0-1: reject non-bool actions_are_absolute ('false'/0/[]), block unverified step(),
    and re-verify metadata after WebSocket reconnect if server contract drifts."""
    # 1. Exact Codex counterexamples: "false", 0, [], 1 must ALL be rejected as non-bool!
    for bad_val in ("false", "true", 0, 1, [], {}):
        for contract in (n0_client.ACTION_CONTRACT_ABSOLUTE, n0_client.ACTION_CONTRACT_RELROT):
            with pytest.raises(ValueError, match="actions_are_absolute must be a strict bool"):
                n0_client.validate_n0_server_metadata(
                    {"actions_are_absolute": bad_val, "tactile_baseline_owner": "client", "action_horizon": 50},
                    client_action_contract=contract,
                )

    # Non-bool enable_training_time_rtc / invalid client_action_contract rejected
    with pytest.raises(ValueError, match="enable_training_time_rtc must be a strict bool"):
        n0_client.validate_n0_server_metadata(
            {
                "actions_are_absolute": True,
                "tactile_baseline_owner": "client",
                "enable_training_time_rtc": "false",
            }
        )
    with pytest.raises(ValueError, match="client_action_contract"):
        n0_client.validate_n0_server_metadata(
            {"actions_are_absolute": True, "tactile_baseline_owner": "client"},
            client_action_contract="unknown_contract",
        )

    # 2. Unverified custom PolicyLike (no metadata) MUST be blocked BEFORE infer() is called
    class UnverifiedPolicy:
        def __init__(self) -> None:
            self.calls = 0

        def infer(self, obs: dict) -> dict:
            self.calls += 1
            return {"actions": np.zeros((50, 20), dtype=np.float32)}

    unverified = UnverifiedPolicy()
    client_u = n0_client.GentoN0Client(unverified, execute_k=4, blend_steps=0)
    tac = {k: np.full((8, 8, 3), 5, dtype=np.uint8) for k in n0_client.TACTILE_KEYS}
    client_u.start(tac)
    state20 = np.zeros(20, dtype=np.float64)
    state20[3:9] = [1, 0, 0, 0, 1, 0]
    state20[13:19] = [1, 0, 0, 0, 1, 0]
    with pytest.raises(RuntimeError, match="UNVERIFIED SERVER"):
        client_u.step(state20, tac)
    assert unverified.calls == 0

    # 3. WebSocket auto-connect on step() with invalid/missing metadata MUST fail BEFORE infer()
    base_policy = n0_client.MockN0Policy()
    bad_server = n0_client.MockN0WebsocketPolicyServer(
        base_policy,
        metadata={"actions_are_absolute": "false", "tactile_baseline_owner": "client", "action_horizon": 50},
    ).start()
    bad_ws = n0_client.WebsocketPolicyClient(bad_server.host, bad_server.port)
    try:
        c_bad = n0_client.GentoN0Client(bad_ws, execute_k=4, blend_steps=0)
        c_bad.start(tac)
        with pytest.raises(ValueError, match="actions_are_absolute must be a strict bool"):
            c_bad.step(state20, tac)
        assert bad_server.infer_count == 0
    finally:
        bad_ws.close()
        bad_server.stop()

    # 4. Reconnect with drifted server contract MUST be caught before consuming actions!
    good_server = n0_client.MockN0WebsocketPolicyServer(
        base_policy,
        metadata={"actions_are_absolute": True, "tactile_baseline_owner": "client", "action_horizon": 50},
    ).start()
    ws = n0_client.WebsocketPolicyClient(good_server.host, good_server.port)
    try:
        c_ok = n0_client.GentoN0Client(ws, execute_k=1, blend_steps=0, action_contract=n0_client.ACTION_CONTRACT_ABSOLUTE)
        c_ok.start(tac)
        _ = c_ok.step(state20, tac)
        assert good_server.infer_count == 1
        # Simulate disconnect + server restart with flipped contract (raw RelRot delta)
        ws.close()
        good_server.metadata = {
            "actions_are_absolute": False,
            "tactile_baseline_owner": "client",
            "action_horizon": 50,
        }
        with pytest.raises(ValueError, match="skip restoration"):
            c_ok.step(state20, tac)
        assert good_server.infer_count == 1  # drifted server NEVER inferred!
    finally:
        ws.close()
        good_server.stop()


def test_redteam_r2_p0_1_default_k8_reconnect_flushes_cached_queue_zero_stale_actions() -> None:
    """Codex Round-2 P0-1 exact counterexample: default execute_k=8 with 7 cached actions remaining.
    After disconnect + server contract drift + reconnect, step() MUST flush the cached queue and
    raise IMMEDIATELY with 0 cached actions returned after drift."""
    base_policy = n0_client.MockN0Policy()
    server = n0_client.MockN0WebsocketPolicyServer(
        base_policy,
        metadata={"actions_are_absolute": True, "tactile_baseline_owner": "client", "action_horizon": 50},
    ).start()
    ws = n0_client.WebsocketPolicyClient(server.host, server.port)
    tac = {k: np.full((8, 8, 3), 5, dtype=np.uint8) for k in n0_client.TACTILE_KEYS}
    state20 = np.zeros(20, dtype=np.float64)
    state20[3:9] = [1, 0, 0, 0, 1, 0]
    state20[13:19] = [1, 0, 0, 0, 1, 0]
    try:
        client = n0_client.GentoN0Client(ws, action_contract=n0_client.ACTION_CONTRACT_ABSOLUTE)
        assert client.execute_k == 8
        client.start(tac)
        # 1. First step fetches 8-action chunk and pops 1 -> 7 cached actions remain
        _ = client.step(state20, tac)
        assert server.infer_count == 1
        assert not client.executor.needs_chunk

        # 2. Disconnect, flip server contract to RelRot, and reconnect (generation 1 -> 2)
        ws.close()
        server.metadata = {
            "actions_are_absolute": False,
            "tactile_baseline_owner": "client",
            "action_horizon": 50,
        }
        ws.connect()
        assert ws._connect_generation == 2

        # 3. Next step() MUST detect drift BEFORE popping any of the 7 cached actions!
        cached_returned_after_drift = 0
        with pytest.raises(ValueError, match="skip restoration"):
            client.step(state20, tac)
            cached_returned_after_drift += 1
        assert cached_returned_after_drift == 0
        assert client.executor.needs_chunk is True
        assert client.executor._last_action is None
        assert server.infer_count == 1
    finally:
        ws.close()
        server.stop()
