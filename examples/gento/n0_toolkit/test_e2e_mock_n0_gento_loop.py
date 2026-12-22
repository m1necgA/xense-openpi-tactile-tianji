"""Offline end-to-end mock: UMI adapter -> RelRot WebSocket -> N0 client -> Gento replay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import gento_umi_frame_bridge as bridge
import xense_umi_to_n0_adapter as adapter
from gento_n0_client import (
    ACTION_CONTRACT_RELROT,
    ACTION_HORIZON,
    TACTILE_KEYS,
    GentoN0Client,
    HybridFaultBus,
    MockN0RelRotPolicy,
    MockN0WebsocketPolicyServer,
    MockTaccapFollower,
    WebsocketPolicyClient,
    restore_relrot_absolute,
    restore_relrot_chunk,
)
from gento_replay import (
    GentoReplay,
    GentoUmiFrameBridge,
    MockTianjiBackend,
    matrix_to_pose9,
    pose9_to_matrix,
)
from gento_safety_gates import SafetyConfig, SafetyGateError, SafetyGates
from test_xense_umi_to_n0_adapter import N_FRAMES, write_synthetic_dataset

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "configs" / "gento_taccap_template.yaml"
EXECUTE_K = 4
BLEND_STEPS = 0
TAC_HW = (8, 10)


def _tactile_frame(value: float) -> np.ndarray:
    return np.full((TAC_HW[0], TAC_HW[1], 3), value, dtype=np.uint8)


def _tactile_dict(value: float) -> dict[str, np.ndarray]:
    return {key: _tactile_frame(value) for key in TACTILE_KEYS}


def _load_converted_vectors(root: Path) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    states = np.stack(data["observation.state"].to_numpy())
    actions = np.stack(data["action"].to_numpy())
    return states, actions


def _home_pair() -> tuple[np.ndarray, np.ndarray]:
    left = np.eye(4, dtype=np.float64)
    right = np.eye(4, dtype=np.float64)
    left[:3, 3] = [0.35, 0.22, 0.25]
    right[:3, 3] = [0.35, -0.22, 0.25]
    return left, right


def test_relrot_restore_matches_n0_world_contract() -> None:
    rng = np.random.default_rng(21)
    rotation_s, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(rotation_s) < 0:
        rotation_s[:, 0] *= -1
    rotation_a = bridge.rot_z(0.4) @ rotation_s
    left_s = np.eye(4)
    left_s[:3, :3] = rotation_s
    left_s[:3, 3] = [0.20, 0.10, 0.30]
    left_a = np.eye(4)
    left_a[:3, :3] = rotation_a
    left_a[:3, 3] = [0.23, 0.12, 0.31]
    right_s = np.eye(4)
    right_s[:3, 3] = [0.20, -0.10, 0.30]
    right_a = right_s.copy()
    right_a[0, 3] += 0.01
    head = np.eye(4)
    head[:3, 3] = [0.0, 0.0, 0.0]
    state = np.concatenate(
        (bridge.matrix_to_pose9(left_s), [0.8], bridge.matrix_to_pose9(right_s), [0.7], bridge.matrix_to_pose9(head))
    )
    action = np.concatenate(
        (bridge.matrix_to_pose9(left_a), [0.4], bridge.matrix_to_pose9(right_a), [0.3], bridge.matrix_to_pose9(head))
    )
    relative = bridge.n0vtla_world_relrot(state, action)
    restored = restore_relrot_absolute(state, relative)
    np.testing.assert_allclose(restored, action, atol=1e-9)
    world = bridge.pose9_to_matrix(relative[bridge.LEFT_TCP])[:3, :3]
    body = rotation_s.T @ rotation_a
    np.testing.assert_allclose(world, rotation_a @ rotation_s.T, atol=1e-9)
    assert not np.allclose(world, body)


def test_e2e_adapter_websocket_relrot_replay(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "umi_src")
    dst = tmp_path / "n0_dst"
    manifest = adapter.convert_dataset(src, dst, head_camera="head_right", dry_run=True, overwrite=True)
    info = json.loads((dst / "meta" / "info.json").read_text(encoding="utf-8"))
    plan = json.loads((dst / "meta" / "reencode_plan.json").read_text(encoding="utf-8"))
    states, actions = _load_converted_vectors(dst)

    assert states.shape == (N_FRAMES, 32)
    assert actions.shape == (N_FRAMES, 32)
    assert info["robot_type"] == "xtac_umi_g1_29d"
    assert info["tcp_frame_convention"] == "mirrored-v1"
    assert info["n0_canonical"] is True
    assert plan["gop"] == 30
    assert manifest["head0_anchor"]["full_6dof_head_inverse"] is False
    assert manifest["legacy_pc_hflip"] is False
    for key in adapter.N0_IMAGE_KEYS:
        assert key in info["features"]
    head0 = states[0, 20:29]
    np.testing.assert_allclose(head0[:3], 0.0, atol=1e-6)
    assert abs(bridge.yaw_from_head_pose9(head0)) < 1e-6

    relative_probe = np.stack(
        [bridge.n0vtla_world_relrot(states[0, :29], actions[index, :29]) for index in range(N_FRAMES)],
        axis=0,
    )
    restored_probe = restore_relrot_absolute(states[0, :29], relative_probe)
    np.testing.assert_allclose(restored_probe, actions[:, :29], atol=1e-6)

    policy = MockN0RelRotPolicy(actions, execute_k=EXECUTE_K)
    server = MockN0WebsocketPolicyServer(
        policy,
        metadata={
            "action_horizon": ACTION_HORIZON,
            "action_contract": ACTION_CONTRACT_RELROT,
            "actions_are_absolute": False,
            "tactile_baseline_owner": "client",
        },
    ).start()
    client_ws = WebsocketPolicyClient(server.host, server.port)
    left_grip = MockTaccapFollower("left")
    right_grip = MockTaccapFollower("right")
    try:
        metadata = client_ws.connect()
        assert metadata["action_horizon"] == ACTION_HORIZON
        n0 = GentoN0Client(
            client_ws,
            execute_k=EXECUTE_K,
            blend_steps=BLEND_STEPS,
            action_contract=ACTION_CONTRACT_RELROT,
        )
        n0.verify_server(metadata)
        baseline = _tactile_dict(3)
        n0.start(baseline)
        restored_rows = []
        current_tactile = _tactile_dict(11)
        for index in range(N_FRAMES):
            observation_state = states[index]
            action20 = n0.step(observation_state, current_tactile, prompt="mock n0 gento")
            restored_rows.append(action20)
            left_grip.set_position(float(action20[9]))
            right_grip.set_position(float(action20[19]))
        restored = np.stack(restored_rows, axis=0)
        assert policy.last_observation is not None
        for key in TACTILE_KEYS:
            stack = policy.last_observation[key]
            assert stack.shape == (2, TAC_HW[0], TAC_HW[1], 3)
            np.testing.assert_array_equal(stack[0], baseline[key])
            np.testing.assert_array_equal(stack[1], current_tactile[key])
        assert policy.last_relative_chunk is not None
        assert policy.last_relative_chunk.shape[0] == ACTION_HORIZON
        last_state = np.asarray(policy.last_observation["observation.state"], dtype=np.float64)
        restored_last_chunk = restore_relrot_chunk(last_state, policy.last_relative_chunk)
        last_start = (policy.calls - 1) * EXECUTE_K
        np.testing.assert_allclose(
            restored_last_chunk[0, :20],
            actions[min(last_start, N_FRAMES - 1), :20],
            atol=1e-5,
        )
        # Relative translation is p_a - p_s, so a moving trajectory cannot equal the absolute pose.
        assert not np.allclose(policy.last_relative_chunk[0, :3], restored_last_chunk[0, :3], atol=1e-4)
        np.testing.assert_allclose(restored[:, :20], actions[:N_FRAMES, :20], atol=1e-5)
        assert left_grip.commands
        assert 0.0 <= left_grip.position <= 1.0
    finally:
        client_ws.close()
        server.stop()

    clock = {"t": 0.0}

    def now() -> float:
        clock["t"] += 0.001
        return clock["t"]

    left_home, right_home = _home_pair()
    dry_backend = MockTianjiBackend(left_home, right_home, clock=now)
    dry_gates = SafetyGates(SafetyConfig.from_yaml(TEMPLATE))
    dry_replay = GentoReplay(dry_backend, dry_gates, GentoUmiFrameBridge(), clock=now)
    dry_result = dry_replay.run(restored)
    assert dry_result["dry_run"] is True
    assert dry_result["submitted"] == 0
    assert dry_backend.commands == []

    exec_backend = MockTianjiBackend(left_home, right_home, clock=now)
    exec_gates = SafetyGates(
        SafetyConfig(
            dry_run=False,
            execute=True,
            speed_scale=1.0,
            max_step_m=0.015,
            max_step_deg=8.0,
            workspace_min_m=[-0.80, -0.80, 0.015],
            workspace_max_m=[0.80, 0.80, 1.20],
            table_z_m=0.0,
            watchdog_timeout_s=0.150,
        )
    )
    exec_replay = GentoReplay(exec_backend, exec_gates, GentoUmiFrameBridge(), clock=now)
    exec_result = exec_replay.run(restored)
    assert exec_result["dry_run"] is False
    assert exec_result["submitted"] == len(exec_result["plan"])
    assert len(exec_backend.commands) == exec_result["submitted"]
    mapped_first_left = pose9_to_matrix(exec_result["plan"][0, 0:9])
    np.testing.assert_allclose(mapped_first_left[:3, 3], left_home[:3, 3], atol=1e-9)
    last_left, last_right = exec_backend.commands[-1]
    exec_gates.check_workspace(last_left, last_right)
    distance = float(np.linalg.norm(last_left[:3, 3] - last_right[:3, 3]))
    assert distance >= exec_gates.config.min_tcp_distance_m


def test_e2e_chw_tactile_rejected_and_gripper_disconnect_estops() -> None:
    chw = np.zeros((3, TAC_HW[0], TAC_HW[1]), dtype=np.uint8)
    n0 = GentoN0Client(MockN0RelRotPolicy(np.zeros((2, 32))), action_contract=ACTION_CONTRACT_RELROT)
    frames = _tactile_dict(0)
    frames[TACTILE_KEYS[0]] = chw
    with pytest.raises(ValueError, match="H, W, 3"):
        n0.start(frames)

    backend = MockTianjiBackend()
    backend.connect()
    bus = HybridFaultBus(backend)
    gripper = MockTaccapFollower("left")
    gripper.disconnect()
    with pytest.raises(RuntimeError, match="disconnected"):
        try:
            gripper.get_position()
        except RuntimeError as error:
            bus.report("left_gripper", False, str(error))
    assert backend.estopped is True
    with pytest.raises(RuntimeError, match="estop"):
        backend.submit_cartesian(*_home_pair())


def test_e2e_chunk_boundary_blend_is_intermediate() -> None:
    recorded = np.zeros((8, 32), dtype=np.float64)
    identity_rot6d = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    for index in range(8):
        recorded[index, 0:3] = [0.20 + 0.01 * index, 0.10, 0.30]
        recorded[index, 3:9] = identity_rot6d
        recorded[index, 9] = 1.0
        recorded[index, 10:13] = [0.20 + 0.01 * index, -0.10, 0.30]
        recorded[index, 13:19] = identity_rot6d
        recorded[index, 19] = 1.0
        recorded[index, 20:23] = [0.0, 0.0, 0.0]
        recorded[index, 23:29] = identity_rot6d
    policy = MockN0RelRotPolicy(recorded, execute_k=4)
    client = GentoN0Client(policy, execute_k=4, blend_steps=2, action_contract=ACTION_CONTRACT_RELROT)
    client.start(_tactile_dict(0))
    emitted = [client.step(recorded[0], _tactile_dict(4)) for _ in range(4)]
    np.testing.assert_allclose(np.stack(emitted)[:, 0], recorded[:4, 0], atol=1e-6)
    blended = client.step(recorded[4], _tactile_dict(5))
    assert recorded[3, 0] < blended[0] < recorded[4, 0]


def test_e2e_default_gate1_blocks_hardware_dispatch() -> None:
    gates = SafetyGates(SafetyConfig.from_yaml(TEMPLATE))
    assert gates.config.dry_run is True
    assert gates.config.execute is False
    with pytest.raises(SafetyGateError) as blocked:
        gates.authorize_dispatch()
    assert blocked.value.gate == "gate1"


def test_e2e_mm_pink_pose_is_not_silently_accepted_as_workspace() -> None:
    gates = SafetyGates(SafetyConfig.from_yaml(TEMPLATE))
    left, right = _home_pair()
    millimetre_left = left.copy()
    millimetre_left[:3, 3] *= 1000.0
    with pytest.raises(SafetyGateError) as blocked:
        gates.check_workspace(millimetre_left, right)
    assert blocked.value.gate == "gate3"
    pose9_mm = matrix_to_pose9(left)
    pose9_mm[:3] *= 1000.0
    assert pose9_mm[0] == pytest.approx(350.0)
