"""Official-alignment tests for Tianji Gento math (R1) and five safety gates (R2)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

GENTO_DIR = Path(__file__).resolve().parents[1]
if str(GENTO_DIR) not in sys.path:
    sys.path.insert(0, str(GENTO_DIR))

import replay as gento_replay
import replay_agent
import safety_gates
import tianji_frames as frames

RECIPE = GENTO_DIR / "recipes" / "tianji-marvin.template.yaml"
DRY_RUN = GENTO_DIR / "runs" / "dry-run.yaml"
REPLAY_YAML = GENTO_DIR / "runs" / "replay.yaml"


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    rotation, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    return rotation


def _transform(rotation: np.ndarray, translation) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def _pose9(matrix: np.ndarray) -> np.ndarray:
    return frames.matrix_to_pose9(matrix)


def _rot_x(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def _rot_y(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def _hand20(left: np.ndarray, right: np.ndarray, grippers=(1.0, 0.5)) -> np.ndarray:
    return np.concatenate((_pose9(left), [grippers[0]], _pose9(right), [grippers[1]]))


def _episode29(left, right, head, grippers=(1.0, 0.5)) -> np.ndarray:
    return np.concatenate((_hand20(left, right, grippers), _pose9(head)))


def _home_pair() -> tuple[np.ndarray, np.ndarray]:
    return _transform(np.eye(3), [0.35, 0.22, 0.25]), _transform(np.eye(3), [0.35, -0.22, 0.25])


def test_01_rot6d_column_roundtrip_and_90deg_fixture():
    rng = np.random.default_rng(3)
    rotation = _random_rotation(rng)
    pose = np.concatenate((rng.standard_normal(3), rotation[:, 0], rotation[:, 1]))
    recovered = frames.matrix_to_pose9(frames.pose9_to_matrix(pose))
    np.testing.assert_allclose(recovered, pose, atol=1e-6)

    pose90 = np.array([0.1, 0.2, 0.3, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    matrix = frames.pose9_to_matrix(pose90)
    np.testing.assert_allclose(matrix[:3, 0], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(matrix[:3, 1], [-1.0, 0.0, 0.0])
    np.testing.assert_allclose(matrix[:3, 2], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(frames.matrix_to_pose9(matrix)[3:], [0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    row_encoding = np.concatenate((matrix[:3, :3][0], matrix[:3, :3][1]))
    assert not np.allclose(row_encoding, pose90[3:])


def test_02_gram_schmidt_right_handed():
    sloppy = np.array([0.0, 0.0, 0.0, 1.02, 0.0, 0.0, 0.01, 0.99, 0.02])
    rotation = frames.pose9_to_matrix(sloppy)[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    first = sloppy[3:6] / np.linalg.norm(sloppy[3:6])
    second = sloppy[6:9] - np.dot(first, sloppy[6:9]) * first
    second = second / np.linalg.norm(second)
    np.testing.assert_allclose(rotation[:, 2], np.cross(first, second), atol=1e-12)
    assert not np.allclose(rotation[:, 2], np.cross(second, first))
    with pytest.raises(ValueError, match="zero norm"):
        frames.pose9_to_matrix(np.zeros(9))
    with pytest.raises(ValueError, match="linearly dependent"):
        frames.pose9_to_matrix(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0]))


def test_03_forbid_flatten_first_six():
    rotation = frames.pose9_to_matrix(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0]))[:3, :3]
    official = frames.matrix_to_rot6d(rotation)
    flattened = rotation.flatten()[:6]
    np.testing.assert_allclose(official, [0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    assert not np.allclose(flattened, official)
    wrong = np.concatenate(([0.0, 0.0, 0.0], flattened))
    assert not np.allclose(frames.pose9_to_matrix(wrong)[:3, :3], rotation)


def test_04_mirrored_v1_shared_c_and_no_double_mirror():
    c = frames.UMI_AXES_IN_ROBOT
    np.testing.assert_array_equal(c, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    np.testing.assert_array_equal(frames.MIRRORED_V1_C, c)
    assert np.linalg.det(c) == pytest.approx(1.0)

    rng = np.random.default_rng(4)
    r_robot = _random_rotation(rng)
    r_back = frames.umi_to_robot_rotation(frames.robot_to_umi_rotation(r_robot))
    np.testing.assert_allclose(r_back, r_robot, atol=1e-12)

    identity = np.eye(3)
    np.testing.assert_allclose(frames.matrix_to_rot6d(frames.robot_to_umi_rotation(identity)), [0, 0, 1, 1, 0, 0])
    np.testing.assert_allclose(frames.matrix_to_rot6d(frames.umi_to_robot_rotation(identity)), [0, 1, 0, 0, 0, 1])

    left = _transform(np.eye(3), [0.4, 0.2, 0.3])
    right = _transform(_rot_x(np.pi / 2), [0.4, -0.2, 0.3])
    frames20 = _hand20(left, right)[None, :]
    sent = frames.apply_mirrored_v1_20d(frames20, to_umi=True)
    executed = frames.apply_mirrored_v1_20d(sent, to_umi=False)
    np.testing.assert_allclose(executed, frames20, atol=1e-12)
    np.testing.assert_array_equal(sent[0, [0, 1, 2, 9, 10, 11, 12, 19]], frames20[0, [0, 1, 2, 9, 10, 11, 12, 19]])

    left_umi = frames.pose9_to_matrix(sent[0, frames.LEFT_TCP])[:3, :3]
    right_umi = frames.pose9_to_matrix(sent[0, frames.RIGHT_TCP])[:3, :3]
    np.testing.assert_allclose(left_umi[:, 0], left[:3, 2], atol=1e-12)
    np.testing.assert_allclose(right_umi[:, 0], right[:3, 2], atol=1e-12)

    left_correct = frames.robot_to_umi_rotation(left[:3, :3])
    assert not np.allclose(left_correct @ frames.FORBIDDEN_LEFT_DIAG, left_correct)
    assert not np.allclose(left_correct @ frames.FORBIDDEN_MIRROR_XZ, left_correct)
    right_correct = frames.robot_to_umi_rotation(right[:3, :3])
    np.testing.assert_allclose(right_correct, right[:3, :3] @ c)


def test_05_umi_fingertip_is_plus_x():
    identity_pose = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    fingertip = frames.fingertip_direction_umi(identity_pose)
    np.testing.assert_allclose(fingertip, [1.0, 0.0, 0.0])
    assert not np.allclose(fingertip, frames.pose9_to_matrix(identity_pose)[:3, 2])
    assert frames.UMI_FINGERTIP_AXIS == 0
    assert frames.ROBOT_FLANGE_TOOL_AXIS == 2


def test_06_rebase_anchor_maps_to_home():
    rng = np.random.default_rng(0)
    anchor = _transform(_random_rotation(rng), rng.standard_normal(3))
    home = _transform(_random_rotation(rng), rng.standard_normal(3))
    for yaw in (0.0, 0.4, -1.2):
        out = frames.pose9_to_matrix(frames.rebase_poses(_pose9(anchor), anchor, home, yaw))
        np.testing.assert_allclose(out, home, atol=1e-9)


def test_07_pure_yaw_not_full_head_inverse_pitch20():
    pitch = np.deg2rad(20.0)
    r_head = _rot_y(pitch)
    assert abs(frames.heading(r_head)) < 1e-12

    left0 = _transform(np.eye(3), [0.30, 0.15, 0.10])
    right0 = _transform(np.eye(3), [0.30, -0.15, 0.10])
    head0 = _transform(r_head, [0.0, 0.0, 1.50])
    left1 = _transform(np.eye(3), [0.30, 0.15, 0.18])
    right1 = _transform(np.eye(3), [0.30, -0.15, 0.18])
    episode = np.stack([_episode29(left0, right0, head0), _episode29(left1, right1, head0)])
    left_home = _transform(np.eye(3), [0.70, 0.20, 0.15])
    right_home = _transform(np.eye(3), [0.70, -0.20, 0.15])
    rebased, yaw = frames.rebase_episode_from_head0(episode, left_home, right_home)
    assert yaw == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(rebased[1, 2] - rebased[0, 2], 0.08, atol=1e-12)
    np.testing.assert_allclose(rebased[1, 12] - rebased[0, 12], 0.08, atol=1e-12)

    t_head0_inv = np.linalg.inv(head0)
    wrong_dz = (t_head0_inv @ left1)[2, 3] - (t_head0_inv @ left0)[2, 3]
    assert abs(wrong_dz - 0.08) > 1e-3
    with pytest.raises(ValueError, match="inv\\(T_head0\\)"):
        frames.reject_full_head_inverse(True)


def test_08_yaw_maps_operator_forward_to_arm_x():
    anchor, home = np.eye(4), _transform(np.eye(3), [0.7, 0.2, 0.1])
    moved = _transform(np.eye(3), [0.0, 0.1, 0.0])
    out = frames.rebase_poses(_pose9(moved), anchor, home, np.pi / 2)
    np.testing.assert_allclose(out[:3], [0.8, 0.2, 0.1], atol=1e-9)


def test_09_backpack_yaw_export_idempotent():
    yaw0 = np.deg2rad(35.0)
    pitch = np.deg2rad(12.0)
    r_head = frames.rot_z(yaw0) @ _rot_y(pitch)
    head0 = _transform(r_head, [0.10, -0.20, 1.55])
    left0 = _transform(frames.rot_z(yaw0), [0.40, 0.05, 1.10])
    right0 = _transform(frames.rot_z(yaw0), [0.40, -0.25, 1.10])
    left1 = _transform(frames.rot_z(yaw0), [0.50, 0.05, 1.12])
    right1 = _transform(frames.rot_z(yaw0), [0.50, -0.25, 1.12])
    episode = np.stack([_episode29(left0, right0, head0), _episode29(left1, right1, head0)])
    exported = frames.backpack_yaw_export_episode(episode)
    assert frames.yaw_from_head_pose9(exported[0, frames.HEAD_POSE]) == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(exported[0, frames.HEAD_POSE][:3], [0.0, 0.0, 0.0], atol=1e-12)
    twice = frames.backpack_yaw_export_episode(exported)
    np.testing.assert_allclose(twice, exported, atol=1e-9)
    head_after = frames.pose9_to_matrix(exported[0, frames.HEAD_POSE])
    left_after = frames.pose9_to_matrix(exported[0, frames.LEFT_TCP])
    assert not np.allclose(np.linalg.inv(head_after) @ left_after, left_after, atol=1e-6)


def test_10_no_hand_distance_scale():
    def displacement_for_start_distance(distance: float) -> np.ndarray:
        left0 = _transform(np.eye(3), [0.3, distance / 2.0, 0.2])
        right0 = _transform(np.eye(3), [0.3, -distance / 2.0, 0.2])
        left1 = _transform(np.eye(3), [0.4, distance / 2.0, 0.2])
        right1 = _transform(np.eye(3), [0.4, -distance / 2.0, 0.2])
        episode = np.stack([_hand20(left0, right0), _hand20(left1, right1)])
        left_home = _transform(np.eye(3), [0.7, 0.2, 0.15])
        right_home = _transform(np.eye(3), [0.7, -0.2, 0.15])
        rebased, _ = frames.rebase_episode_from_head0(episode, left_home, right_home, yaw_from_head=False)
        return rebased[1, 0:3] - rebased[0, 0:3]

    np.testing.assert_allclose(displacement_for_start_distance(0.20), [0.10, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(displacement_for_start_distance(0.50), [0.10, 0.0, 0.0], atol=1e-12)
    tiny = displacement_for_start_distance(1e-6)
    assert np.all(np.isfinite(tiny))
    np.testing.assert_allclose(tiny, [0.10, 0.0, 0.0], atol=1e-12)
    with pytest.raises(ValueError, match="1:1"):
        frames.reject_hand_distance_scale(0.461 / 0.20)


def test_11_pink_pose_metres_and_tool_kine_mm_deg_are_isolated():
    pose = _transform(frames.rot_z(np.deg2rad(30.0)), [0.12, -0.03, 0.45])
    pink = frames.matrix_to_pink_pose(pose)
    assert pink.shape == (16,)
    assert pink[3] == pytest.approx(0.12)
    assert pink[7] == pytest.approx(-0.03)
    assert pink[11] == pytest.approx(0.45)
    np.testing.assert_allclose(frames.pink_pose_to_matrix(pink), pose)
    np.testing.assert_allclose(frames.pink_pose_from_pose9_metres(frames.matrix_to_pose9(pose))[3], 0.12)

    tool = frames.tool_kine_to_matrix([100.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert tool[0, 3] == pytest.approx(0.1)
    rotated = frames.tool_kine_to_matrix([0.0, 0.0, 0.0, 90.0, 0.0, 0.0])
    expected_rx = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    np.testing.assert_allclose(rotated[:3, :3], expected_rx, atol=1e-12)
    recovered = frames.matrix_to_tool_kine(tool)
    np.testing.assert_allclose(recovered[:3], [100.0, 0.0, 0.0], atol=1e-9)
    # Mixing units: treating PinkPose translation as millimetres would be 1000x too large.
    assert pink[3] != pytest.approx(120.0)


def test_12_three_relative_action_contracts_are_distinct():
    r_s = frames.rot_z(np.deg2rad(25.0))
    r_a = _rot_x(np.deg2rad(40.0)) @ r_s
    world = r_a @ r_s.T
    body = r_s.T @ r_a
    assert not np.allclose(world, body)

    left_s = _transform(r_s, [0.40, 0.10, 0.20])
    left_a = _transform(r_a, [0.43, 0.12, 0.21])
    right_s = _transform(np.eye(3), [0.40, -0.10, 0.20])
    right_a = _transform(_rot_y(np.deg2rad(15.0)), [0.41, -0.11, 0.22])
    state = _hand20(left_s, right_s, grippers=(0.8, 0.6))
    action = _hand20(left_a, right_a, grippers=(0.4, 0.3))

    cartesian = frames.main_cartesian_delta(state, action)
    body_se3 = frames.relpose_body_se3(state, action)
    world_rel = frames.rebase_world_relrot(state, action)
    np.testing.assert_allclose(cartesian[frames.LEFT_TCP], action[frames.LEFT_TCP] - state[frames.LEFT_TCP])
    np.testing.assert_array_equal(cartesian[[9, 19]], action[[9, 19]])
    np.testing.assert_allclose(frames.pose9_to_matrix(body_se3[frames.LEFT_TCP])[:3, :3], body, atol=1e-9)
    np.testing.assert_allclose(frames.pose9_to_matrix(world_rel[frames.LEFT_TCP])[:3, :3], world, atol=1e-9)
    rebased = frames.rebase_poses(action[frames.LEFT_TCP], left_s, np.eye(4), 0.0)
    np.testing.assert_allclose(frames.pose9_to_matrix(rebased)[:3, :3], world, atol=1e-9)
    assert not np.allclose(cartesian[frames.LEFT_TCP], body_se3[frames.LEFT_TCP])
    assert not np.allclose(cartesian[frames.LEFT_TCP], world_rel[frames.LEFT_TCP])
    assert not np.allclose(body_se3[frames.LEFT_TCP], world_rel[frames.LEFT_TCP])
    with pytest.raises(ValueError, match="Unknown relative-action contract"):
        frames.encode_relative_action("xtac_umi_relative_actions", state, action)


def test_13_frame_relative_roundtrip_fingertip_3cm():
    previous = np.zeros(20)
    previous[frames.LEFT_TCP] = [0.5, 0.2, 0.3, 0, 1, 0, -1, 0, 0]
    previous[frames.RIGHT_TCP] = [0.5, -0.2, 0.3, 0, 1, 0, -1, 0, 0]
    previous[[9, 19]] = [0.8, 0.6]
    current = previous.copy()
    current[1] += 0.03
    current[13:19] = [-1, 0, 0, 0, -1, 0]
    current[[9, 19]] = [0.4, 0.3]
    relative = frames.relpose_body_se3(previous, current)
    np.testing.assert_allclose(relative[frames.LEFT_TCP], [0.03, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-9)
    restored = frames.relpose_body_se3_compose(previous, relative)
    np.testing.assert_allclose(restored, current, atol=1e-9)


def test_14_dimension_gates():
    frames.require_main_rebased_dim(np.zeros(20))
    with pytest.raises(ValueError, match="20D"):
        frames.require_main_rebased_dim(np.zeros(29))
    with pytest.raises(ValueError, match="20D"):
        frames.require_main_rebased_dim(np.zeros(41))
    frames.require_frame_relative_dim(np.zeros(20))
    frames.require_frame_relative_dim(np.zeros(29))
    with pytest.raises(ValueError, match="20"):
        frames.require_frame_relative_dim(np.zeros(41))
    frames.require_gento_joint_action(np.zeros(21))
    with pytest.raises(ValueError, match="20D UMI"):
        frames.require_gento_joint_action(np.zeros(20))


def test_15_independent_hand_anchors():
    left0 = _transform(np.eye(3), [0.25, 0.18, 0.11])
    right0 = _transform(np.eye(3), [0.31, -0.07, 0.09])
    episode = np.stack([_hand20(left0, right0), _hand20(left0, right0)])
    left_home = _transform(np.eye(3), [0.70, 0.185, 0.15])
    right_home = _transform(_rot_x(0.2), [0.70, -0.185, 0.15])
    rebased, _ = frames.rebase_episode_from_head0(episode, left_home, right_home, yaw_from_head=False)
    np.testing.assert_allclose(frames.pose9_to_matrix(rebased[0, frames.LEFT_TCP]), left_home, atol=1e-9)
    np.testing.assert_allclose(frames.pose9_to_matrix(rebased[0, frames.RIGHT_TCP]), right_home, atol=1e-9)
    home_distance = np.linalg.norm(left_home[:3, 3] - right_home[:3, 3])
    out_distance = np.linalg.norm(rebased[0, 0:3] - rebased[0, 10:13])
    np.testing.assert_allclose(out_distance, home_distance, atol=1e-12)
    assert out_distance != pytest.approx(0.461)


@pytest.mark.parametrize("yaw", [0.0, 0.4, np.pi / 2, -2.1])
def test_16_gravity_vertical_displacement_preserved(yaw):
    anchor = _transform(_rot_x(0.3), [0.2, -0.1, 0.4])
    home = _transform(_rot_y(-0.25), [0.7, 0.2, 0.15])
    moved = _transform(anchor[:3, :3], anchor[:3, 3] + np.array([0.0, 0.0, 0.05]))
    out = frames.rebase_poses(_pose9(moved), anchor, home, yaw)
    delta = out[:3] - home[:3, 3]
    np.testing.assert_allclose(delta[2], 0.05, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(delta[:2]), 0.0, atol=1e-12)


def test_17_gate1_default_dry_run_blocks_until_execute():
    gates = safety_gates.SafetyGates()
    assert gates.config.dry_run is True
    assert gates.config.execute is False
    assert gates.config.speed_scale == pytest.approx(0.25)
    with pytest.raises(safety_gates.SafetyGateError) as blocked:
        gates.authorize_dispatch()
    assert blocked.value.gate == "gate1"
    still_blocked = safety_gates.SafetyGates(safety_gates.SafetyConfig(dry_run=False, execute=False))
    with pytest.raises(safety_gates.SafetyGateError) as blocked_execute:
        still_blocked.authorize_dispatch()
    assert blocked_execute.value.gate == "gate1"
    allowed = safety_gates.SafetyGates(safety_gates.SafetyConfig(dry_run=False, execute=True, speed_scale=0.25))
    allowed.authorize_dispatch()


def test_18_gate2_speed_scale_and_step_limits():
    with pytest.raises(safety_gates.SafetyGateError) as bad_zero:
        safety_gates.SafetyGates(safety_gates.SafetyConfig(speed_scale=0.0))
    assert bad_zero.value.gate == "gate2"
    with pytest.raises(safety_gates.SafetyGateError) as bad_high:
        safety_gates.SafetyGates(safety_gates.SafetyConfig(speed_scale=1.1))
    assert bad_high.value.gate == "gate2"

    gates = safety_gates.SafetyGates(safety_gates.SafetyConfig(speed_scale=1.0, max_step_m=0.05, max_step_deg=15.0))
    left, right = _home_pair()
    near_left = left.copy()
    near_left[0, 3] += 0.010
    gates.check_step(left, right, near_left, right)
    far_left = left.copy()
    far_left[0, 3] += 0.080
    with pytest.raises(safety_gates.SafetyGateError) as step_m:
        gates.check_step(left, right, far_left, right)
    assert step_m.value.gate == "gate2"
    scaled = safety_gates.SafetyGates(safety_gates.SafetyConfig(speed_scale=0.25, max_step_m=0.05, max_step_deg=15.0))
    max_step_m, max_step_deg = scaled.scaled_step_limits()
    assert max_step_m == pytest.approx(0.0125)
    assert max_step_deg == pytest.approx(3.75)


def test_19_gate3_workspace_aabb_and_table():
    gates = safety_gates.SafetyGates(safety_gates.SafetyConfig.from_yaml(RECIPE))
    left, right = _home_pair()
    gates.check_workspace(left, right)
    below = left.copy()
    below[2, 3] = 0.010
    with pytest.raises(safety_gates.SafetyGateError) as table:
        gates.check_workspace(below, right)
    assert table.value.gate == "gate3"
    outside = left.copy()
    outside[0, 3] = 1.5
    with pytest.raises(safety_gates.SafetyGateError) as aabb:
        gates.check_workspace(outside, right)
    assert aabb.value.gate == "gate3"
    with pytest.raises(ValueError, match="enable_workspace_check"):
        safety_gates.SafetyConfig(enable_workspace_check=False)


def test_20_gate4_inter_arm_distance():
    gates = safety_gates.SafetyGates()
    left, right = _home_pair()
    gates.check_inter_arm(left, right)
    collide_right = right.copy()
    collide_right[:3, 3] = left[:3, 3] + np.array([0.05, 0.0, 0.0])
    with pytest.raises(safety_gates.SafetyGateError) as collide:
        gates.check_inter_arm(left, collide_right)
    assert collide.value.gate == "gate4"
    with pytest.raises(ValueError, match="min_tcp_distance_m"):
        safety_gates.SafetyConfig(min_tcp_distance_m=0.10)
    with pytest.raises(ValueError, match="enable_inter_arm_distance_check"):
        safety_gates.SafetyConfig(enable_inter_arm_distance_check=False)


def test_21_gate5_watchdog_nan_and_estop():
    clock = {"t": 1.0}
    backend = gento_replay.MockTianjiBackend(clock=lambda: clock["t"])
    backend.connect()
    state = backend.get_state()
    gates = safety_gates.SafetyGates(safety_gates.SafetyConfig(dry_run=False, execute=True, speed_scale=1.0))
    backend.stall_feedback(0.250)
    with pytest.raises(safety_gates.SafetyGateError) as timeout:
        gates.evaluate_command(
            state.left_tcp,
            state.right_tcp,
            state.left_tcp,
            state.right_tcp,
            backend.last_feedback_s,
            clock["t"],
        )
    assert timeout.value.gate == "gate5"

    nan_left = state.left_tcp.copy()
    nan_left[0, 3] = np.nan
    with pytest.raises(safety_gates.SafetyGateError) as nan_gate:
        gates.check_finite_pair(nan_left, state.right_tcp)
    assert nan_gate.value.gate == "gate5"

    gates.estop()
    backend.estop()
    with pytest.raises(safety_gates.SafetyGateError) as estop:
        gates.authorize_dispatch()
    assert estop.value.gate == "gate5"
    with pytest.raises(RuntimeError, match="estop"):
        backend.submit_cartesian(state.left_tcp, state.right_tcp)


def test_22_yaml_defaults_force_five_gates():
    recipe = safety_gates.SafetyConfig.from_yaml(RECIPE)
    dry = safety_gates.load_yaml(DRY_RUN)
    replay_cfg = safety_gates.load_yaml(REPLAY_YAML)
    assert recipe.dry_run is True
    assert recipe.execute is False
    assert recipe.speed_scale == pytest.approx(0.25)
    assert recipe.min_tcp_distance_m == pytest.approx(0.18)
    assert recipe.enable_workspace_check is True
    assert recipe.enable_inter_arm_distance_check is True
    assert dry["dry_run"] is True
    assert dry["speed_scale"] == pytest.approx(0.25)
    assert replay_cfg["dry_run"] is True
    assert replay_cfg["speed_scale"] == pytest.approx(0.20)


def test_23_mock_dry_run_submits_nothing():
    result = gento_replay.run_from_yaml(DRY_RUN)
    assert result["dry_run"] is True
    assert result["submitted"] == 0
    assert result["backend_commands"] == 0
    assert result["plan"].shape[1] == 20
    np.testing.assert_allclose(result["plan"][0, :3], [0.35, 0.22, 0.25], atol=1e-9)
    assert result["pink_left0"][3] == pytest.approx(0.35)


def test_24_replay_agent_rejects_forbidden_maps_and_lands_on_home():
    left, right = _home_pair()
    episode = gento_replay.synthetic_episode(left, right, steps=4, dx=0.004)
    gates = safety_gates.SafetyGates(safety_gates.SafetyConfig.from_yaml(RECIPE))
    agent = replay_agent.TianjiReplayAgent(gates, yaw_rad=0.0, speed_scale=1.0)
    with pytest.raises(ValueError, match="inv\\(T_head0\\)"):
        agent.build_plan(episode, left, right, use_head_inverse=True)
    with pytest.raises(ValueError, match="1:1"):
        agent.build_plan(episode, left, right, scale=0.461 / 0.30)
    plan = agent.build_plan(episode, left, right, yaw_from_head=False)
    np.testing.assert_allclose(plan.frames20[0, :3], left[:3, 3], atol=1e-9)
    np.testing.assert_allclose(plan.frames20[0, 10:13], right[:3, 3], atol=1e-9)
    with pytest.raises(RuntimeError, match="disabled"):
        gento_replay.LibpytianjiAdapter({}).connect()


def test_25_world_frame_motion_is_preserved():
    rng = np.random.default_rng(1)
    anchor = _transform(_random_rotation(rng), rng.standard_normal(3))
    home = _transform(_random_rotation(rng), rng.standard_normal(3))
    world_rotation, delta = _random_rotation(rng), rng.standard_normal(3)
    moved = _transform(world_rotation @ anchor[:3, :3], anchor[:3, 3] + delta)
    out = frames.pose9_to_matrix(frames.rebase_poses(_pose9(moved), anchor, home, 0.0))
    np.testing.assert_allclose(out[:3, 3], home[:3, 3] + delta, atol=1e-9)
    np.testing.assert_allclose(out[:3, :3], world_rotation @ home[:3, :3], atol=1e-9)


@pytest.mark.parametrize("width", [20, 29, 41])
@pytest.mark.parametrize("angle", [np.pi - 1e-8, -np.pi + 1e-8, 0.72])
def test_xense_offline_plan(width, angle, monkeypatch):
    from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as official

    mock = gento_replay.MockTianjiBackend()
    x = gento_replay.synthetic_episode(mock.left_tcp, mock.right_tcp)
    x[:, 9], x[:, 19] = np.linspace(0, 1, len(x)), np.linspace(1, 0, len(x))
    x = np.pad(x, ((0, 0), (0, width - 20)))
    if width >= 29:
        x[:, 20:29] = frames.matrix_to_pose9(_transform(official.rot_z(angle), [0, 0, 1]))
    calls = []
    original = official.rebase_vectors

    def spy(*args):
        calls.append(original(*args))
        return calls[-1]

    monkeypatch.setattr(official, "rebase_vectors", spy)
    result = gento_replay.run_from_yaml(DRY_RUN, x, retarget="xense-session")
    assert len(calls) == 1 and result["dry_run"]
    assert result["submitted"] == result["backend_commands"] == 0
    assert result["yaw_rad"] == pytest.approx(angle if width >= 29 else 0)
    plan = result["plan"]
    np.testing.assert_allclose(plan[::4], calls[0], atol=1e-12)
    np.testing.assert_allclose(plan[0], result["home"], atol=1e-12)
    np.testing.assert_allclose(plan[::4, [9, 19]], x[:, [9, 19]])
    np.testing.assert_allclose(plan[-1, :3] - plan[0, :3], official.rot_z(-result["yaw_rad"])[:, 0] * .016,
                               atol=1e-12)


def test_xense_rejects_wrong_source_and_execution(tmp_path):
    mock = gento_replay.MockTianjiBackend()
    x = gento_replay.synthetic_episode(mock.left_tcp, mock.right_tcp)
    with pytest.raises(ValueError, match="twice"):
        gento_replay.run_from_yaml(DRY_RUN, x, retarget="xense-head0", yaw_rad=.1)
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/rebase.json").write_text("{}")
    with pytest.raises(ValueError, match="already rebased"):
        gento_replay.load_lerobot_episode(tmp_path, xense=True)
    gates = safety_gates.SafetyGates(safety_gates.SafetyConfig(dry_run=False, execute=True))
    agent = replay_agent.TianjiReplayAgent(gates, retarget="xense-session")
    with pytest.raises(ValueError, match="offline mock"):
        gento_replay.TianjiReplay(mock, gates, agent).run(x)
    assert not mock.connected and not mock.commands
    x[1, 0] += .06
    with pytest.raises(safety_gates.SafetyGateError, match="translation step"):
        gento_replay.run_from_yaml(DRY_RUN, x, retarget="xense-session")
    head = frames.matrix_to_pose9(_transform(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), [0, 0, 0]))
    with pytest.raises(ValueError, match="elevation"):
        gento_replay.run_from_yaml(DRY_RUN, np.column_stack((x, np.tile(head, (len(x), 1)))), retarget="xense-session")


@pytest.mark.parametrize("angle", [0., .6])
def test_xense_local_world_roundtrip(tmp_path, angle):
    from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as official

    cfg = safety_gates.SafetyConfig(speed_scale=1.)
    cfg.T_world_left_base = _transform(official.rot_z(angle), [0, .22, 0])
    cfg.T_world_right_base = _transform(official.rot_z(angle), [0, -.22, 0])
    gates = safety_gates.SafetyGates(cfg)
    local = _transform(np.eye(3), [.35, 0, .25])
    x = gento_replay.synthetic_episode(local, local)
    x[:, 10] += np.arange(len(x)) * .001
    for i, row in enumerate(x):
        row[3:9] = official.rot_z(.04 * i)[:, :2].T.ravel()
    plans = []
    for mode, yaw in (("gento", .3 - angle), ("xense-session", .3)):
        agent = replay_agent.TianjiReplayAgent(gates, retarget=mode, yaw_rad=yaw)
        mock = gento_replay.MockTianjiBackend(local, local)
        plans.append(gento_replay.TianjiReplay(mock, gates, agent).run(x)["plan"])
        assert not mock.commands
    np.testing.assert_allclose(*plans, atol=1e-12)
    trace = tmp_path / "trace"
    gento_replay.write_trace(trace, {"plan": plans[1], "config": {"speed_scale": 1.}}, gates, len(x), 30)
    sdk = np.fromfile(trace / "sdk.f64", "<f8").reshape(-1, 2, 4, 4)
    np.testing.assert_allclose(sdk[0], np.stack([local, local]), atol=1e-12)
    assert not np.array_equal(sdk, np.fromfile(trace / "world.f64", "<f8").reshape(sdk.shape))
    for side, tcp in (("left", frames.LEFT_TCP), ("right", frames.RIGHT_TCP)):
        world = frames.pose9_to_matrix(plans[1][:, tcp])
        np.testing.assert_allclose(gates.world_to_sdk(side, world[0]), local, atol=1e-12)
        expected = (x[:, tcp][:, :3] - x[0, tcp][:3]) @ official.rot_z(angle - .3).T
        np.testing.assert_allclose(world[:, :3, 3] - world[0, :3, 3], expected, atol=1e-12)

    cfg.T_world_right_base[:3, :3] = official.rot_z(-.8)
    with pytest.raises(ValueError, match="parallel"):
        agent.build_plan(x, local, local)
    for base in (cfg.T_world_left_base, cfg.T_world_right_base):
        base[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    with pytest.raises(ValueError, match="gravity"):
        agent.build_plan(x, local, local)


def test_xense_import_failure_is_explicit(monkeypatch):
    import builtins

    original = builtins.__import__

    def without_official(name, *args, **kwargs):
        if name == "examples.xtac_umi_bi_flexiv_rizon4_rt":
            raise ModuleNotFoundError("missing dependency")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_official)
    assert gento_replay.run_from_yaml(DRY_RUN)["submitted"] == 0
    with pytest.raises(ImportError, match="missing dependency"):
        gento_replay.run_from_yaml(DRY_RUN, retarget="xense-session")


def test_xense_lerobot_and_official_converter(tmp_path):
    import json
    import pandas as pd
    from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as official
    from examples.xtac_umi_bi_flexiv_rizon4_rt.merge_robot_dataset import UMI_NAMES
    from examples.xtac_umi_bi_flexiv_rizon4_rt.rebase_umi_dataset_test import _write_source

    mock = gento_replay.MockTianjiBackend()
    x = gento_replay.synthetic_episode(mock.left_tcp, mock.right_tcp)
    x[:, 9] = np.linspace(.2, .8, len(x))
    src = tmp_path / "src"
    shifted = x.copy()
    shifted[:, [0, 10]] += .04  # Below X03/X06 session split threshold.
    _write_source(src, [x, shifted])
    meta = src / "meta/info.json"
    info = json.loads(meta.read_text())
    info.update(tcp_frame_convention="mirrored-v1", fps=30)
    for feature in info["features"].values():
        feature["names"] = UMI_NAMES
    meta.write_text(json.dumps(info))
    official.main(official.Args(lerobot_home=tmp_path, src_repo_id="src", dst_repo_id="dst",
                                left_home=(.35, .22, .25, 1, 0, 0, 0), right_home=(.35, -.22, .25, 1, 0, 0, 0)))
    out = pd.read_parquet(tmp_path / "dst/data")
    for ep in (0, 1):
        loaded = gento_replay.load_lerobot_episode(src, ep, xense=True)
        result = gento_replay.run_from_yaml(DRY_RUN, loaded, retarget="xense-session")
        assert result["submitted"] == result["backend_commands"] == 0
        track = out[out.episode_index == ep].sort_values("frame_index")
        np.testing.assert_allclose(result["plan"][::4], x, atol=1e-7)
        np.testing.assert_allclose(result["plan"][::4], np.stack(track["observation.state"]), atol=1e-7)
        np.testing.assert_allclose(result["plan"][4::4], np.stack(track["action"])[:-1], atol=1e-7)
    with pytest.raises(ValueError, match="already rebased"):
        gento_replay.load_lerobot_episode(tmp_path / "dst", xense=True)
    (src / "meta/merge.json").write_text("{}")
    with pytest.raises(ValueError, match="already rebased"):
        gento_replay.load_lerobot_episode(src, xense=True)
    (src / "meta/merge.json").unlink()
    # BiFlexiv places left_gripper.pos at 18, where UMI carries right_tcp.r6.
    from examples.xtac_umi_bi_flexiv_rizon4_rt.merge_robot_dataset_test import ROBOT_NAMES
    from examples.xtac_umi_bi_flexiv_rizon4_rt.merge_robot_dataset import dim_order

    order = dim_order(UMI_NAMES, ROBOT_NAMES)
    robot = x[:, np.argsort(order)]
    assert not np.array_equal(robot[:, 9], x[:, 9])
    np.testing.assert_array_equal(robot[:, order], x)
    info["features"]["action"]["names"] = ROBOT_NAMES
    meta.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="action layout"):
        gento_replay.load_lerobot_episode(src, xense=True)
    info["features"]["action"]["names"] = UMI_NAMES
    info["features"]["observation.state"]["names"] = UMI_NAMES[10:] + UMI_NAMES[:10]
    meta.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="layout"):
        gento_replay.load_lerobot_episode(src, xense=True)

    meta.write_text(json.dumps({**info, "tcp_frame_convention": "unknown"}))
    with pytest.raises(ValueError, match="mirrored-v1"):
        gento_replay.load_lerobot_episode(src, xense=True)
    info["features"]["observation.state"]["names"] = UMI_NAMES
    meta.write_text(json.dumps(info))
    shard = src / "data/chunk-000/file-000.parquet"
    table = pd.read_parquet(shard)
    table["timestamp"] *= 2
    table.to_parquet(shard)
    with pytest.raises(ValueError, match="timestamp grid"):
        gento_replay.load_lerobot_episode(src, xense=True)


def test_head0_rejects_session_yaw_and_uses_no_second_rotation():
    from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as official

    mock = gento_replay.MockTianjiBackend()
    x = gento_replay.synthetic_episode(mock.left_tcp, mock.right_tcp)
    head = frames.matrix_to_pose9(_transform(official.rot_z(.4), [0, 0, 0]))
    session = np.column_stack((x, np.tile(head, (len(x), 1))))
    with pytest.raises(ValueError, match="zero initial"):
        gento_replay.run_from_yaml(DRY_RUN, session, retarget="xense-head0")
    session[:, 20:29] = frames.matrix_to_pose9(np.eye(4))
    result = gento_replay.run_from_yaml(DRY_RUN, session, retarget="xense-head0")
    np.testing.assert_allclose(result["plan"][::4], x, atol=1e-12)
