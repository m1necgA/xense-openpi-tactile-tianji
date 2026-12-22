"""Mathematical invariants for ``gento_umi_frame_bridge``.

Covers every item in R1_coord_retarget_math.md section 9.
"""

from __future__ import annotations

import numpy as np
import pytest

import gento_umi_frame_bridge as bridge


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
    return bridge.matrix_to_pose9(matrix)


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


# ---------------------------------------------------------------------------
# 1. rot6d column round-trip + official 90 deg fixture
# ---------------------------------------------------------------------------


def test_01_rot6d_column_roundtrip_and_90deg_fixture():
    rng = np.random.default_rng(3)
    rotation = _random_rotation(rng)
    pose = np.concatenate((rng.standard_normal(3), rotation[:, 0], rotation[:, 1]))
    recovered = bridge.matrix_to_pose9(bridge.pose9_to_matrix(pose))
    np.testing.assert_allclose(recovered, pose, atol=1e-6)

    pose90 = np.array([0.1, 0.2, 0.3, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    matrix = bridge.pose9_to_matrix(pose90)
    np.testing.assert_allclose(matrix[:3, 0], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(matrix[:3, 1], [-1.0, 0.0, 0.0])
    np.testing.assert_allclose(matrix[:3, 2], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(bridge.matrix_to_pose9(matrix)[3:], [0.0, 1.0, 0.0, -1.0, 0.0, 0.0])

    # Taking the first two ROWS would produce a different 6D and fail this fixture.
    row_encoding = np.concatenate((matrix[:3, :3][0], matrix[:3, :3][1]))
    assert not np.allclose(row_encoding, pose90[3:])


# ---------------------------------------------------------------------------
# 2. Gram-Schmidt right-handed frame
# ---------------------------------------------------------------------------


def test_02_gram_schmidt_right_handed():
    sloppy = np.array([0.0, 0.0, 0.0, 1.02, 0.0, 0.0, 0.01, 0.99, 0.02])
    rotation = bridge.pose9_to_matrix(sloppy)[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
    assert np.linalg.det(rotation) == pytest.approx(1.0)

    first = sloppy[3:6] / np.linalg.norm(sloppy[3:6])
    second = sloppy[6:9] - np.dot(first, sloppy[6:9]) * first
    second = second / np.linalg.norm(second)
    np.testing.assert_allclose(rotation[:, 2], np.cross(first, second), atol=1e-12)
    assert not np.allclose(rotation[:, 2], np.cross(second, first))

    with pytest.raises(ValueError, match="zero norm"):
        bridge.pose9_to_matrix(np.zeros(9))
    with pytest.raises(ValueError, match="linearly dependent"):
        bridge.pose9_to_matrix(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0]))


# ---------------------------------------------------------------------------
# 3. Forbid R.flatten()[:6]
# ---------------------------------------------------------------------------


def test_03_forbid_flatten_first_six():
    rotation = bridge.pose9_to_matrix(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0]))[:3, :3]
    official = bridge.matrix_to_rot6d(rotation)
    flattened = rotation.flatten()[:6]
    np.testing.assert_allclose(official, [0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    assert not np.allclose(flattened, official)
    # A flatten-based decoder would treat [R00, R01, R02, R10, R11, R12] as columns.
    wrong = np.concatenate(([0.0, 0.0, 0.0], flattened))
    wrong_matrix = bridge.pose9_to_matrix(wrong)[:3, :3]
    assert not np.allclose(wrong_matrix, rotation)


# ---------------------------------------------------------------------------
# 4. mirrored-v1 C, both hands, no second mirror
# ---------------------------------------------------------------------------


def test_04_mirrored_v1_roundtrip_shared_c_and_no_double_mirror():
    c = bridge.UMI_AXES_IN_ROBOT
    np.testing.assert_array_equal(c, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    assert np.linalg.det(c) == pytest.approx(1.0)

    rng = np.random.default_rng(4)
    r_robot = _random_rotation(rng)
    r_send = bridge.robot_to_umi_rotation(r_robot)
    r_back = bridge.umi_to_robot_rotation(r_send)
    np.testing.assert_allclose(r_back, r_robot, atol=1e-12)

    # Official adapter test: outbound rot6d becomes (z, x); inbound becomes (y, z).
    identity = np.eye(3)
    np.testing.assert_allclose(bridge.matrix_to_rot6d(bridge.robot_to_umi_rotation(identity)), [0, 0, 1, 1, 0, 0])
    np.testing.assert_allclose(bridge.matrix_to_rot6d(bridge.umi_to_robot_rotation(identity)), [0, 1, 0, 0, 0, 1])

    left = _transform(np.eye(3), [0.4, 0.2, 0.3])
    right = _transform(_rot_x(np.pi / 2), [0.4, -0.2, 0.3])
    frames = _hand20(left, right)[None, :]
    sent = bridge.apply_mirrored_v1_20d(frames, to_umi=True)
    executed = bridge.apply_mirrored_v1_20d(sent, to_umi=False)
    np.testing.assert_allclose(executed, frames, atol=1e-12)
    np.testing.assert_array_equal(sent[0, [0, 1, 2, 9, 10, 11, 12, 19]], frames[0, [0, 1, 2, 9, 10, 11, 12, 19]])

    # UMI +X follows each TCP's own +Z, even when world orientations differ.
    left_umi = bridge.pose9_to_matrix(sent[0, bridge.LEFT_TCP])[:3, :3]
    right_umi = bridge.pose9_to_matrix(sent[0, bridge.RIGHT_TCP])[:3, :3]
    np.testing.assert_allclose(left_umi[:, 0], left[:3, 2], atol=1e-12)
    np.testing.assert_allclose(right_umi[:, 0], right[:3, 2], atol=1e-12)

    # Counter-examples: a second left-hand mirror is a different map and must fail equality.
    left_correct = bridge.robot_to_umi_rotation(left[:3, :3])
    left_diag = left_correct @ bridge.FORBIDDEN_LEFT_DIAG
    left_xz = left_correct @ bridge.FORBIDDEN_MIRROR_XZ
    assert not np.allclose(left_diag, left_correct)
    assert not np.allclose(left_xz, left_correct)
    # diag(1,-1,-1) is a 180 deg rotation about X (det +1), still forbidden as a second left-hand flip.
    assert np.linalg.det(bridge.FORBIDDEN_LEFT_DIAG) == pytest.approx(1.0)
    assert np.linalg.det(bridge.FORBIDDEN_MIRROR_XZ) == pytest.approx(-1.0)
    # Right hand must use the same C as the left; mirroring only the left breaks the pair.
    right_correct = bridge.robot_to_umi_rotation(right[:3, :3])
    np.testing.assert_allclose(right_correct, right[:3, :3] @ c)


# ---------------------------------------------------------------------------
# 5. UMI fingertip axis is +X
# ---------------------------------------------------------------------------


def test_05_umi_fingertip_is_plus_x():
    identity_pose = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    fingertip = bridge.fingertip_direction_umi(identity_pose)
    np.testing.assert_allclose(fingertip, [1.0, 0.0, 0.0])
    rotation = bridge.pose9_to_matrix(identity_pose)[:3, :3]
    plus_z = rotation[:, 2]
    assert not np.allclose(fingertip, plus_z)
    assert bridge.UMI_FINGERTIP_AXIS == 0
    assert bridge.ROBOT_FLANGE_TOOL_AXIS == 2


# ---------------------------------------------------------------------------
# 6. rebase frame 0 lands on home
# ---------------------------------------------------------------------------


def test_06_rebase_anchor_maps_to_home():
    rng = np.random.default_rng(0)
    anchor = _transform(_random_rotation(rng), rng.standard_normal(3))
    home = _transform(_random_rotation(rng), rng.standard_normal(3))
    for yaw in (0.0, 0.4, -1.2):
        out = bridge.pose9_to_matrix(bridge.rebase_poses(_pose9(anchor), anchor, home, yaw))
        np.testing.assert_allclose(out, home, atol=1e-9)


# ---------------------------------------------------------------------------
# 7. pure yaw, not full 6-DoF head inverse; 20 deg pitch keeps gravity Z
# ---------------------------------------------------------------------------


def test_07_pure_yaw_not_full_head_inverse_pitch20():
    pitch = np.deg2rad(20.0)
    r_head = _rot_y(pitch)
    assert abs(bridge.heading(r_head)) < 1e-12

    left0 = _transform(np.eye(3), [0.30, 0.15, 0.10])
    right0 = _transform(np.eye(3), [0.30, -0.15, 0.10])
    head0 = _transform(r_head, [0.0, 0.0, 1.50])
    left1 = _transform(np.eye(3), [0.30, 0.15, 0.18])
    right1 = _transform(np.eye(3), [0.30, -0.15, 0.18])
    head1 = head0
    episode = np.stack(
        [
            _episode29(left0, right0, head0),
            _episode29(left1, right1, head1),
        ]
    )
    left_home = _transform(np.eye(3), [0.70, 0.20, 0.15])
    right_home = _transform(np.eye(3), [0.70, -0.20, 0.15])
    rebased, yaw = bridge.rebase_episode_from_head0(episode, left_home, right_home)
    assert yaw == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(rebased[0, 0:3], left_home[:3, 3], atol=1e-12)
    np.testing.assert_allclose(rebased[0, 10:13], right_home[:3, 3], atol=1e-12)
    # Hands moved +0.08 m in world Z. Pure yaw keeps that vertical displacement.
    np.testing.assert_allclose(rebased[1, 2] - rebased[0, 2], 0.08, atol=1e-12)
    np.testing.assert_allclose(rebased[1, 12] - rebased[0, 12], 0.08, atol=1e-12)

    # Wrong path: inv(T_head0) rotates the +Z displacement into the head frame.
    t_head0 = head0
    t_head0_inv = np.linalg.inv(t_head0)
    left1_wrong = (t_head0_inv @ left1)[:3, 3]
    left0_wrong = (t_head0_inv @ left0)[:3, 3]
    wrong_dz = left1_wrong[2] - left0_wrong[2]
    assert abs(wrong_dz - 0.08) > 1e-3
    assert abs((left1_wrong[0] - left0_wrong[0])) > 1e-3


# ---------------------------------------------------------------------------
# 8. yaw maps operator forward onto arm +X
# ---------------------------------------------------------------------------


def test_08_yaw_maps_operator_forward_to_arm_x():
    anchor, home = np.eye(4), _transform(np.eye(3), [0.7, 0.2, 0.1])
    moved = _transform(np.eye(3), [0.0, 0.1, 0.0])
    out = bridge.rebase_poses(_pose9(moved), anchor, home, np.pi / 2)
    np.testing.assert_allclose(out[:3], [0.8, 0.2, 0.1], atol=1e-9)


# ---------------------------------------------------------------------------
# 9. backpack yaw export is idempotent; inv(T_head0) is not
# ---------------------------------------------------------------------------


def test_09_backpack_yaw_export_idempotent():
    yaw0 = np.deg2rad(35.0)
    pitch = np.deg2rad(12.0)
    r_head = bridge.rot_z(yaw0) @ _rot_y(pitch)
    head0 = _transform(r_head, [0.10, -0.20, 1.55])
    left0 = _transform(bridge.rot_z(yaw0), [0.40, 0.05, 1.10])
    right0 = _transform(bridge.rot_z(yaw0), [0.40, -0.25, 1.10])
    left1 = _transform(bridge.rot_z(yaw0), [0.50, 0.05, 1.12])
    right1 = _transform(bridge.rot_z(yaw0), [0.50, -0.25, 1.12])
    episode = np.stack(
        [
            _episode29(left0, right0, head0),
            _episode29(left1, right1, head0),
        ]
    )

    exported = bridge.backpack_yaw_export_episode(episode)
    exported_yaw = bridge.yaw_from_head_pose9(exported[0, bridge.HEAD_POSE])
    assert exported_yaw == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(exported[0, bridge.HEAD_POSE][:3], [0.0, 0.0, 0.0], atol=1e-12)

    twice = bridge.backpack_yaw_export_episode(exported)
    np.testing.assert_allclose(twice, exported, atol=1e-9)

    # Full inverse of the remaining pitched head pose still changes the hands.
    head_after = bridge.pose9_to_matrix(exported[0, bridge.HEAD_POSE])
    left_after = bridge.pose9_to_matrix(exported[0, bridge.LEFT_TCP])
    left_full_inv = np.linalg.inv(head_after) @ left_after
    assert not np.allclose(left_full_inv, left_after, atol=1e-6)


# ---------------------------------------------------------------------------
# 10. no 461 mm / start_hand_distance scale
# ---------------------------------------------------------------------------


def test_10_no_hand_distance_scale():
    def displacement_for_start_distance(distance: float) -> np.ndarray:
        left0 = _transform(np.eye(3), [0.3, distance / 2.0, 0.2])
        right0 = _transform(np.eye(3), [0.3, -distance / 2.0, 0.2])
        left1 = _transform(np.eye(3), [0.4, distance / 2.0, 0.2])
        right1 = _transform(np.eye(3), [0.4, -distance / 2.0, 0.2])
        episode = np.stack([_hand20(left0, right0), _hand20(left1, right1)])
        left_home = _transform(np.eye(3), [0.7, 0.2, 0.15])
        right_home = _transform(np.eye(3), [0.7, -0.2, 0.15])
        rebased, _ = bridge.rebase_episode_from_head0(episode, left_home, right_home, yaw_from_head=False)
        return rebased[1, 0:3] - rebased[0, 0:3]

    np.testing.assert_allclose(displacement_for_start_distance(0.20), [0.10, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(displacement_for_start_distance(0.50), [0.10, 0.0, 0.0], atol=1e-12)

    # Near-zero start distance must stay finite. A 461/start_hand_distance scale would explode.
    tiny = displacement_for_start_distance(1e-6)
    assert np.all(np.isfinite(tiny))
    np.testing.assert_allclose(tiny, [0.10, 0.0, 0.0], atol=1e-12)

    # Documented Hengdong ratio is unused.
    start_hand_distance_m = 0.20
    bogus_scale = 0.461 / start_hand_distance_m
    assert bogus_scale != pytest.approx(1.0)
    assert not np.allclose(displacement_for_start_distance(0.20) * bogus_scale, [0.10, 0.0, 0.0])


# ---------------------------------------------------------------------------
# 11. metres throughout; optional millimetre exit multiplies translation once
# ---------------------------------------------------------------------------


def test_11_meters_unit_and_optional_mm_once():
    pose_m = np.array([0.12, -0.03, 0.45, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    pose_mm = bridge.pose9_meters_to_millimeters(pose_m)
    np.testing.assert_allclose(pose_mm[:3], [120.0, -30.0, 450.0])
    np.testing.assert_allclose(pose_mm[3:], pose_m[3:])
    rotation_m = bridge.pose9_to_matrix(pose_m)[:3, :3]
    rotation_mm = bridge.pose9_to_matrix(pose_mm)[:3, :3]
    np.testing.assert_allclose(rotation_mm, rotation_m, atol=1e-12)
    twice = bridge.pose9_meters_to_millimeters(pose_mm)
    assert not np.allclose(twice[:3], pose_mm[:3])


# ---------------------------------------------------------------------------
# 12. three relative-action contracts are pairwise distinct
# ---------------------------------------------------------------------------


def test_12_three_relative_action_contracts_are_distinct():
    r_s = bridge.rot_z(np.deg2rad(25.0))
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

    cartesian = bridge.main_cartesian_delta(state, action)
    body_se3 = bridge.relpose_body_se3(state, action)
    world_rel = bridge.n0vtla_world_relrot(state, action)

    np.testing.assert_allclose(cartesian[bridge.LEFT_TCP], action[bridge.LEFT_TCP] - state[bridge.LEFT_TCP])
    np.testing.assert_array_equal(cartesian[[9, 19]], action[[9, 19]])

    body_left = bridge.pose9_to_matrix(body_se3[bridge.LEFT_TCP])[:3, :3]
    world_left = bridge.pose9_to_matrix(world_rel[bridge.LEFT_TCP])[:3, :3]
    np.testing.assert_allclose(body_left, body, atol=1e-9)
    np.testing.assert_allclose(world_left, world, atol=1e-9)

    # Rebase with yaw=0 and identity home realises the world increment R_a @ R_s.T.
    rebased = bridge.rebase_poses(action[bridge.LEFT_TCP], left_s, np.eye(4), 0.0)
    np.testing.assert_allclose(bridge.pose9_to_matrix(rebased)[:3, :3], world, atol=1e-9)

    assert not np.allclose(cartesian[bridge.LEFT_TCP], body_se3[bridge.LEFT_TCP])
    assert not np.allclose(cartesian[bridge.LEFT_TCP], world_rel[bridge.LEFT_TCP])
    assert not np.allclose(body_se3[bridge.LEFT_TCP], world_rel[bridge.LEFT_TCP])

    with pytest.raises(ValueError, match="Unknown relative-action contract"):
        bridge.encode_relative_action("xtac_umi_relative_actions", state, action)


# ---------------------------------------------------------------------------
# 13. frame-relative round-trip; official 3 cm fingertip fixture
# ---------------------------------------------------------------------------


def test_13_frame_relative_roundtrip_fingertip_3cm():
    previous = np.zeros(20)
    previous[bridge.LEFT_TCP] = [0.5, 0.2, 0.3, 0, 1, 0, -1, 0, 0]  # fingertips along world +Y
    previous[bridge.RIGHT_TCP] = [0.5, -0.2, 0.3, 0, 1, 0, -1, 0, 0]
    previous[[9, 19]] = [0.8, 0.6]
    current = previous.copy()
    current[1] += 0.03
    current[13:19] = [-1, 0, 0, 0, -1, 0]
    current[[9, 19]] = [0.4, 0.3]

    relative = bridge.relpose_body_se3(previous, current)
    np.testing.assert_allclose(relative[bridge.LEFT_TCP], [0.03, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-9)
    np.testing.assert_allclose(relative[bridge.RIGHT_TCP], [0, 0, 0, 0, 1, 0, -1, 0, 0], atol=1e-9)
    np.testing.assert_array_equal(relative[[9, 19]], [0.4, 0.3])

    restored = bridge.relpose_body_se3_compose(previous, relative)
    np.testing.assert_allclose(restored, current, atol=1e-9)

    world = bridge.n0vtla_world_relrot(previous, current)
    np.testing.assert_allclose(
        bridge.n0vtla_world_relrot_compose(previous, world),
        current,
        atol=1e-9,
    )


# ---------------------------------------------------------------------------
# 14. dimension gates
# ---------------------------------------------------------------------------


def test_14_dimension_gates():
    bridge.require_main_rebased_dim(np.zeros(20))
    with pytest.raises(ValueError, match="20D"):
        bridge.require_main_rebased_dim(np.zeros(29))
    with pytest.raises(ValueError, match="20D"):
        bridge.require_main_rebased_dim(np.zeros(41))

    bridge.require_frame_relative_dim(np.zeros(20))
    bridge.require_frame_relative_dim(np.zeros(29))
    with pytest.raises(ValueError, match="20"):
        bridge.require_frame_relative_dim(np.zeros(41))
    with pytest.raises(ValueError, match="29"):
        bridge.require_frame_relative_dim(np.zeros(20), use_head_pose=True)

    bridge.require_gento_joint_action(np.zeros(21))
    with pytest.raises(ValueError, match="20D UMI"):
        bridge.require_gento_joint_action(np.zeros(20))


# ---------------------------------------------------------------------------
# 15. left / right anchors are independent
# ---------------------------------------------------------------------------


def test_15_independent_hand_anchors():
    left0 = _transform(np.eye(3), [0.25, 0.18, 0.11])
    right0 = _transform(np.eye(3), [0.31, -0.07, 0.09])
    start_distance = np.linalg.norm(left0[:3, 3] - right0[:3, 3])
    assert start_distance != pytest.approx(0.461)

    episode = np.stack([_hand20(left0, right0), _hand20(left0, right0)])
    left_home = _transform(np.eye(3), [0.70, 0.185, 0.15])
    right_home = _transform(_rot_x(0.2), [0.70, -0.185, 0.15])
    rebased, _ = bridge.rebase_episode_from_head0(episode, left_home, right_home, yaw_from_head=False)

    np.testing.assert_allclose(bridge.pose9_to_matrix(rebased[0, bridge.LEFT_TCP]), left_home, atol=1e-9)
    np.testing.assert_allclose(bridge.pose9_to_matrix(rebased[0, bridge.RIGHT_TCP]), right_home, atol=1e-9)
    home_distance = np.linalg.norm(left_home[:3, 3] - right_home[:3, 3])
    out_distance = np.linalg.norm(rebased[0, 0:3] - rebased[0, 10:13])
    np.testing.assert_allclose(out_distance, home_distance, atol=1e-12)
    assert out_distance != pytest.approx(0.461)


# ---------------------------------------------------------------------------
# 16. gravity: pure vertical displacement stays vertical for any yaw
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("yaw", [0.0, 0.4, np.pi / 2, -2.1])
def test_16_gravity_vertical_displacement_preserved(yaw):
    anchor = _transform(_rot_x(0.3), [0.2, -0.1, 0.4])
    home = _transform(_rot_y(-0.25), [0.7, 0.2, 0.15])
    moved = _transform(anchor[:3, :3], anchor[:3, 3] + np.array([0.0, 0.0, 0.05]))
    out = bridge.rebase_poses(_pose9(moved), anchor, home, yaw)
    delta = out[:3] - home[:3, 3]
    np.testing.assert_allclose(delta[2], 0.05, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(delta[:2]), 0.0, atol=1e-12)

    # inv(T_head0) with 20 deg pitch leaks the vertical step into XY.
    head = _transform(_rot_y(np.deg2rad(20.0)), [0.0, 0.0, 1.5])
    p0 = np.array([0.2, -0.1, 0.4, 1.0])
    p1 = np.array([0.2, -0.1, 0.45, 1.0])
    wrong = (np.linalg.inv(head) @ p1 - np.linalg.inv(head) @ p0)[:3]
    assert abs(wrong[2] - 0.05) > 1e-3
    assert np.linalg.norm(wrong[:2]) > 1e-3


def test_world_frame_motion_is_preserved():
    rng = np.random.default_rng(1)
    anchor = _transform(_random_rotation(rng), rng.standard_normal(3))
    home = _transform(_random_rotation(rng), rng.standard_normal(3))
    world_rotation, delta = _random_rotation(rng), rng.standard_normal(3)
    moved = _transform(world_rotation @ anchor[:3, :3], anchor[:3, 3] + delta)
    out = bridge.pose9_to_matrix(bridge.rebase_poses(_pose9(moved), anchor, home, 0.0))
    np.testing.assert_allclose(out[:3, 3], home[:3, 3] + delta, atol=1e-9)
    np.testing.assert_allclose(out[:3, :3], world_rotation @ home[:3, :3], atol=1e-9)


def test_pose9_helpers_are_batched():
    rng = np.random.default_rng(4)
    poses = []
    for _ in range(6):
        rotation = _random_rotation(rng)
        poses.append(np.concatenate((rng.standard_normal(3), rotation[:, 0], rotation[:, 1])))
    batch = np.stack(poses).reshape(2, 3, 9)
    matrices = bridge.pose9_to_matrix(batch)
    assert matrices.shape == (2, 3, 4, 4)
    np.testing.assert_allclose(bridge.matrix_to_pose9(matrices), batch, atol=1e-6)
