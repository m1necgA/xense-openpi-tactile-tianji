"""离线单测：五道安全门、单位换算、触觉栈、Mock 干跑。不连真机。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gento_n0_client import (
    ACTION_HORIZON,
    TACTILE_KEYS,
    ActionChunkExecutor,
    GentoN0Client,
    MockN0Policy,
    TactileBaselineLatch,
    validate_tactile_stack,
)
from gento_replay import (
    GentoReplay,
    GentoUmiFrameBridge,
    LibpytianjiAdapter,
    MockTianjiBackend,
    matrix_to_pink_pose,
    matrix_to_pose9,
    pink_pose_to_matrix,
    pose9_to_matrix,
    tool_kine_to_matrix,
    vector20_from_state,
)
from gento_safety_gates import SafetyConfig, SafetyGateError, SafetyGates

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "configs" / "gento_taccap_template.yaml"


def _pose(xyz, rotation=None) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    if rotation is not None:
        matrix[:3, :3] = rotation
    matrix[:3, 3] = xyz
    return matrix


def _rot_z(deg: float) -> np.ndarray:
    angle = np.deg2rad(deg)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _home_pair() -> tuple[np.ndarray, np.ndarray]:
    return _pose([0.35, 0.22, 0.25]), _pose([0.35, -0.22, 0.25])


def _episode_from_home(left: np.ndarray, right: np.ndarray, steps: int = 4, dx: float = 0.004) -> np.ndarray:
    rows = []
    for index in range(steps):
        left_i = left.copy()
        right_i = right.copy()
        left_i[0, 3] += dx * index
        right_i[0, 3] += dx * index
        rows.append(
            np.concatenate(
                (matrix_to_pose9(left_i), [1.0], matrix_to_pose9(right_i), [1.0])
            )
        )
    return np.stack(rows, axis=0)


def _tactile_frame(value: float, height: int = 4, width: int = 5) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def _tactile_dict(value: float) -> dict[str, np.ndarray]:
    return {key: _tactile_frame(value) for key in TACTILE_KEYS}


def test_gate1_default_dry_run_blocks_until_execute():
    gates = SafetyGates()
    assert gates.config.dry_run is True
    assert gates.config.execute is False
    with pytest.raises(SafetyGateError) as blocked:
        gates.authorize_dispatch()
    assert blocked.value.gate == "gate1"

    still_blocked = SafetyGates(SafetyConfig(dry_run=False, execute=False))
    with pytest.raises(SafetyGateError) as blocked_execute:
        still_blocked.authorize_dispatch()
    assert blocked_execute.value.gate == "gate1"

    allowed = SafetyGates(SafetyConfig(dry_run=False, execute=True, speed_scale=0.25))
    allowed.authorize_dispatch()


def test_gate2_speed_scale_range_and_startup_interp():
    with pytest.raises(SafetyGateError) as bad_zero:
        SafetyGates(SafetyConfig(speed_scale=0.0))
    assert bad_zero.value.gate == "gate2"
    with pytest.raises(SafetyGateError) as bad_high:
        SafetyGates(SafetyConfig(speed_scale=1.1))
    assert bad_high.value.gate == "gate2"

    gates = SafetyGates()
    assert gates.config.speed_scale == pytest.approx(0.25)
    left0, right0 = _home_pair()
    left1 = left0.copy()
    left1[0, 3] += 0.012
    right1 = right0.copy()
    path = gates.startup_interpolate(left0, right0, left1, right1)
    assert len(path) >= 4
    previous_left = left0
    max_step_m, _ = gates.scaled_step_limits()
    for left, right in path:
        assert np.linalg.norm(left[:3, 3] - previous_left[:3, 3]) <= max_step_m + 1e-9
        previous_left = left
    np.testing.assert_allclose(path[-1][0], left1, atol=1e-9)


def test_gate3_workspace_and_table_height():
    gates = SafetyGates(SafetyConfig.from_yaml(TEMPLATE))
    left, right = _home_pair()
    gates.check_workspace(left, right)

    below = left.copy()
    below[2, 3] = 0.010
    with pytest.raises(SafetyGateError) as table:
        gates.check_workspace(below, right)
    assert table.value.gate == "gate3"

    outside = left.copy()
    outside[0, 3] = 1.5
    with pytest.raises(SafetyGateError) as aabb:
        gates.check_workspace(outside, right)
    assert aabb.value.gate == "gate3"


def test_gate4_step_limits_and_inter_arm_distance():
    gates = SafetyGates(SafetyConfig(speed_scale=1.0, max_step_m=0.015, max_step_deg=8.0))
    left, right = _home_pair()
    near_left = left.copy()
    near_left[0, 3] += 0.010
    gates.check_step(left, right, near_left, right)

    far_left = left.copy()
    far_left[0, 3] += 0.020
    with pytest.raises(SafetyGateError) as step_m:
        gates.check_step(left, right, far_left, right)
    assert step_m.value.gate == "gate4"

    spun = left.copy()
    spun[:3, :3] = _rot_z(12.0)
    with pytest.raises(SafetyGateError) as step_deg:
        gates.check_step(left, right, spun, right)
    assert step_deg.value.gate == "gate4"

    collide_right = right.copy()
    collide_right[:3, 3] = left[:3, 3] + np.array([0.05, 0.0, 0.0])
    with pytest.raises(SafetyGateError) as collide:
        gates.check_step(left, right, left, collide_right)
    assert collide.value.gate == "gate4"


def test_gate5_watchdog_holds_safe_pose():
    clock = {"t": 1.0}
    backend = MockTianjiBackend(clock=lambda: clock["t"])
    backend.connect()
    state = backend.get_state()
    gates = SafetyGates(SafetyConfig(dry_run=False, execute=True, speed_scale=1.0))
    backend.stall_feedback(0.200)
    with pytest.raises(SafetyGateError) as timeout:
        gates.evaluate_command(
            state.left_tcp,
            state.right_tcp,
            state.left_tcp,
            state.right_tcp,
            backend.last_feedback_s,
            clock["t"],
        )
    assert timeout.value.gate == "gate5"
    held_left, held_right = gates.hold_safe_pose(state.left_tcp, state.right_tcp)
    backend.hold()
    assert backend.held is True
    np.testing.assert_allclose(held_left, state.left_tcp)
    np.testing.assert_allclose(held_right, state.right_tcp)


def test_unit_conversion_pink_pose_metres_and_tool_kine_mm_deg():
    pose = _pose([0.12, -0.03, 0.45], _rot_z(30.0))
    pink = matrix_to_pink_pose(pose)
    assert pink.shape == (16,)
    assert pink[3] == pytest.approx(0.12)
    assert pink[7] == pytest.approx(-0.03)
    assert pink[11] == pytest.approx(0.45)
    np.testing.assert_allclose(pink_pose_to_matrix(pink), pose)

    tool = tool_kine_to_matrix([100.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert tool[0, 3] == pytest.approx(0.1)
    rotated = tool_kine_to_matrix([0.0, 0.0, 0.0, 90.0, 0.0, 0.0])
    expected_rx = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    np.testing.assert_allclose(rotated[:3, :3], expected_rx, atol=1e-12)

    adapter = LibpytianjiAdapter(TEMPLATE)
    assert adapter.left_tool_kine.shape == (6,)
    np.testing.assert_allclose(adapter.T_world_left_base, np.eye(4))
    with pytest.raises(RuntimeError, match="offline"):
        adapter.connect()


def test_frame_bridge_is_one_to_one_and_rejects_hengdong():
    bridge = GentoUmiFrameBridge()
    with pytest.raises(ValueError, match="1:1"):
        bridge.reject_hengdong_scale(461.0 / 350.0)
    with pytest.raises(ValueError, match="inv\\(T_head0\\)"):
        bridge.reject_head_se3_inverse(True)

    left_anchor = _pose([0.10, 0.05, 0.20])
    left_home = _pose([0.40, 0.20, 0.30])
    moved = left_anchor.copy()
    moved[0, 3] += 0.05
    mapped = bridge.map_pose(moved, left_anchor, left_home, yaw_rad=0.0)
    np.testing.assert_allclose(mapped[:3, 3], left_home[:3, 3] + np.array([0.05, 0.0, 0.0]))

    head = matrix_to_pose9(_pose([0.0, 0.0, 1.0], _rot_z(0.0)))
    pitched = _pose([0.0, 0.0, 1.0])
    pitched[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(np.deg2rad(20)), -np.sin(np.deg2rad(20))], [0.0, np.sin(np.deg2rad(20)), np.cos(np.deg2rad(20))]])
    yaw = bridge.yaw_from_head_pose9(matrix_to_pose9(pitched))
    assert yaw == pytest.approx(0.0, abs=1e-9)
    del head


def test_tactile_stack_shape_and_baseline_lock():
    latch = TactileBaselineLatch()
    baseline = _tactile_dict(3)
    latch.latch(baseline)
    later = latch.latch(_tactile_dict(9))
    for key in TACTILE_KEYS:
        np.testing.assert_array_equal(later[key], baseline[key])

    stacked = latch.stack(_tactile_dict(11))
    for key in TACTILE_KEYS:
        stack = stacked[key]
        assert stack.shape == (2, 4, 5, 3)
        validate_tactile_stack(stack)
        np.testing.assert_array_equal(stack[0], baseline[key])
        np.testing.assert_array_equal(stack[1], _tactile_frame(11))

    with pytest.raises(ValueError, match="ndim == 4"):
        validate_tactile_stack(_tactile_frame(1))


def test_action_chunk_executes_k_and_blends_boundary():
    executor = ActionChunkExecutor(horizon=50, execute_k=4, blend_steps=2)
    first = np.zeros((50, 20), dtype=np.float64)
    first[:, 0] = 0.30
    first[:, 1] = 0.20
    first[:, 2] = 0.25
    first[:, 3:9] = [1, 0, 0, 0, 1, 0]
    first[:, 10] = 0.30
    first[:, 11] = -0.20
    first[:, 12] = 0.25
    first[:, 13:19] = [1, 0, 0, 0, 1, 0]
    first[:, 9] = 1.0
    first[:, 19] = 1.0
    executor.ingest_chunk(first)
    emitted = [executor.pop() for _ in range(4)]
    assert executor.needs_chunk
    second = first.copy()
    second[:, 0] = 0.34
    executor.ingest_chunk(second)
    blend = executor.pop()
    assert 0.30 < blend[0] < 0.34
    assert executor.chunks_seen == 2
    del emitted


def test_mock_dry_run_full_pipeline():
    left, right = _home_pair()
    clock = {"t": 0.0}
    backend = MockTianjiBackend(left, right, clock=lambda: clock["t"])
    gates = SafetyGates(SafetyConfig.from_yaml(TEMPLATE))
    replay = GentoReplay(backend, gates, GentoUmiFrameBridge(), clock=lambda: clock["t"])
    episode = _episode_from_home(left, right, steps=5, dx=0.003)
    result = replay.run(episode)
    assert result["dry_run"] is True
    assert result["submitted"] == 0
    assert backend.commands == []
    assert result["plan"].shape[1] == 20
    np.testing.assert_allclose(result["plan"][0, :3], left[:3, 3], atol=1e-9)

    policy = MockN0Policy()
    client = GentoN0Client(policy, execute_k=4, blend_steps=2)
    client.start(_tactile_dict(0))
    home20 = vector20_from_state(type("S", (), {"left_tcp": left, "right_tcp": right})())
    action = client.step(home20, _tactile_dict(4))
    assert action.shape == (20,)
    stacked = policy.last_observation[TACTILE_KEYS[0]]
    assert stacked.shape[0] == 2
    assert stacked.ndim == 4

    frames = [_tactile_dict(4) for _ in range(6)]
    recorded_actions = np.repeat(home20[None, :], 6, axis=0)
    compare_client = GentoN0Client(MockN0Policy(recorded_actions), execute_k=4, blend_steps=0)
    comparison = compare_client.offline_open_loop_compare(
        np.repeat(home20[None, :], 6, axis=0),
        recorded_actions,
        frames,
        _tactile_dict(0),
    )
    assert comparison.steps == 6
    assert comparison.mean_l2 == pytest.approx(0.0, abs=1e-6)


def test_execute_path_submits_only_when_gates_pass():
    left, right = _home_pair()
    clock = {"t": 0.0}

    def now() -> float:
        clock["t"] += 0.001
        return clock["t"]

    backend = MockTianjiBackend(left, right, clock=now)
    gates = SafetyGates(
        SafetyConfig(
            dry_run=False,
            execute=True,
            speed_scale=1.0,
            max_step_m=0.015,
            max_step_deg=8.0,
            workspace_min_m=[-0.8, -0.8, 0.015],
            workspace_max_m=[0.8, 0.8, 1.2],
        )
    )
    replay = GentoReplay(backend, gates, clock=now)
    episode = _episode_from_home(left, right, steps=3, dx=0.004)
    result = replay.run(episode)
    assert result["dry_run"] is False
    assert result["submitted"] == len(result["plan"])
    assert len(backend.commands) == result["submitted"]
