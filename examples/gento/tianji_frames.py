"""Tianji / Gento frame math aligned with official Xense contracts.

Truth sources:
- official ``gripper_frame.py``: rot6d first two COLUMNS + Gram-Schmidt
- official ``rebase_umi_dataset.py`` / ``replay_agent.py``: pure yaw, per-hand frame-0 anchors, 1:1 metres
- official relpose ``policy_adapter.py``: mirrored-v1 ``C``, both hands share the same rotation
- official ``libpytianji`` 0.1.4: PinkPose metres / row-major 4x4; PinkToolKine millimetres + degrees

This module does not invert a full 6-DoF headset pose, does not scale by
``461 mm / start_hand_distance``, and does not mix PinkPose metres with PinkToolKine millimetres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

LEFT_TCP = slice(0, 9)
LEFT_GRIPPER = slice(9, 10)
RIGHT_TCP = slice(10, 19)
RIGHT_GRIPPER = slice(19, 20)
HEAD_POSE = slice(20, 29)
HAND_DIM = 20
HEAD_DIM = 9
VELOCITY_DIM = 12
G1_STATE_DIM = HAND_DIM + HEAD_DIM
SOURCE_DIMS = (HAND_DIM, HAND_DIM + HEAD_DIM, HAND_DIM + HEAD_DIM + VELOCITY_DIM)
GENTO_JOINT_DIM = 21

UMI_FINGERTIP_AXIS = 0
ROBOT_FLANGE_TOOL_AXIS = 2

# Official relpose policy_adapter.py: ONLY for Flexiv Rizon4-063774 / Rizon4R-062090.
# NEVER copy onto Gento as a generic flange transform; calibrate Gento tool_kine directly.
FLEXIV_FORWARD04_C = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)
UMI_AXES_IN_ROBOT = FLEXIV_FORWARD04_C
MIRRORED_V1_C = FLEXIV_FORWARD04_C
DEFAULT_MAX_HEADING_ELEVATION_DEG = 60.0

FORBIDDEN_LEFT_DIAG = np.diag([1.0, -1.0, -1.0])
FORBIDDEN_MIRROR_XZ = np.diag([1.0, -1.0, 1.0])

MAIN_CARTESIAN_DELTA_MASK = np.array([True] * 9 + [False] + [True] * 9 + [False])

RelativeContract = Literal[
    "main_cartesian_delta",
    "relpose_body_se3",
    "rebase_world_relrot",
    "n0vtla_world_relrot",
]
RELATIVE_CONTRACTS: tuple[RelativeContract, ...] = (
    "main_cartesian_delta",
    "relpose_body_se3",
    "rebase_world_relrot",
    "n0vtla_world_relrot",
)


def transform(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("expected finite 4x4 transform")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(rotation) < 0):
        raise ValueError("expected proper SE(3) transform")
    return matrix


def arm_base(side, left, right):
    if side not in ("left", "right"):
        raise ValueError("arm side must be left or right")
    return left if side == "left" else right


def to_base(base, world):
    return np.linalg.inv(transform(base)) @ transform(world)


def pose9_to_matrix(pose: np.ndarray) -> np.ndarray:
    """``[x, y, z, r1..r6]`` -> 4x4. First two COLUMNS, Gram-Schmidt, ``b3 = b1 × b2``."""
    pose = np.asarray(pose)
    if pose.ndim == 0 or pose.shape[-1] != 9:
        raise ValueError(f"Expected pose last dimension 9, got {pose.shape}")

    first = pose[..., 3:6]
    second = pose[..., 6:9]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm < 1e-8):
        raise ValueError("Invalid 6D rotation: first column has zero norm")
    first = first / first_norm

    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm < 1e-8):
        raise ValueError("Invalid 6D rotation: columns are linearly dependent")
    second = second / second_norm
    third = np.cross(first, second)

    matrix = np.zeros((*pose.shape[:-1], 4, 4), dtype=np.result_type(pose.dtype, np.float64))
    matrix[..., :3, :3] = np.stack((first, second, third), axis=-1)
    matrix[..., :3, 3] = pose[..., :3]
    matrix[..., 3, 3] = 1.0
    return matrix


def matrix_to_pose9(matrix: np.ndarray) -> np.ndarray:
    """4x4 -> ``[x, y, z, r1..r6]`` using the first two rotation COLUMNS."""
    matrix = np.asarray(matrix)
    return np.concatenate((matrix[..., :3, 3], matrix[..., :3, 0], matrix[..., :3, 1]), axis=-1)


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d)
    if rot6d.ndim == 0 or rot6d.shape[-1] != 6:
        raise ValueError(f"Expected rot6d last dimension 6, got {rot6d.shape}")
    dummy = np.zeros((*rot6d.shape[:-1], 9), dtype=rot6d.dtype)
    dummy[..., 3:] = rot6d
    return pose9_to_matrix(dummy)[..., :3, :3]


def matrix_to_rot6d(rotation: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation)
    return np.concatenate((rotation[..., :, 0], rotation[..., :, 1]), axis=-1)


def rot_z(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def heading(rotation: np.ndarray, *, max_elevation_deg: float | None = None) -> float:
    """Yaw of the frame's +X axis about world Z: ``atan2(R[1, 0], R[0, 0])``."""
    rotation = np.asarray(rotation, dtype=np.float64)
    if max_elevation_deg is not None:
        elev_deg = float(np.degrees(np.arcsin(np.clip(abs(rotation[..., 2, 0]), 0.0, 1.0))))
        if elev_deg > float(max_elevation_deg):
            raise ValueError(
                f"heading elevation {elev_deg:.1f} deg exceeds limit {max_elevation_deg:.1f} deg"
            )
    return float(np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0]))


def yaw_from_head_pose9(
    head_pose9: np.ndarray,
    *,
    max_elevation_deg: float | None = DEFAULT_MAX_HEADING_ELEVATION_DEG,
) -> float:
    """Episode-0 headset +X heading. Pitch and roll never enter ``Rz``."""
    return heading(
        pose9_to_matrix(np.asarray(head_pose9, dtype=np.float64))[:3, :3],
        max_elevation_deg=max_elevation_deg,
    )


def mirrored_v1_to_same_axes_29d(vectors: np.ndarray) -> np.ndarray:
    """Match A800 ``convert_umi.py:9``: negate ``left_tcp.r4..r6`` (cols 6:9) once."""
    arr = np.asarray(vectors, dtype=np.float64).copy()
    if arr.shape[-1] < HAND_DIM:
        raise ValueError(f"Expected >= {HAND_DIM}D vector, got {arr.shape}")
    arr[..., 6:9] *= -1.0
    return arr


@dataclass(frozen=True)
class GentoCalib:
    """Field-calibrated Gento geometry in gravity-aligned torso World frame ``W``."""

    T_W_base: dict[str, np.ndarray]
    tool_kine: dict[str, tuple[float, ...]]
    T_W_headcam: np.ndarray
    body_lock: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for side in ("left", "right"):
            if side not in self.T_W_base:
                raise KeyError(f"GentoCalib.T_W_base missing {side!r}")
            transform(self.T_W_base[side])
            if side not in self.tool_kine or len(self.tool_kine[side]) != 6:
                raise ValueError(f"GentoCalib.tool_kine[{side!r}] must have 6 values (mm, deg)")
            if not np.isfinite(self.tool_kine[side]).all():
                raise ValueError("non-finite tool geometry")
        transform(self.T_W_headcam)


def sdk_to_world(side: Literal["left", "right"], T_sdk: np.ndarray, calib: GentoCalib) -> np.ndarray:
    return transform(calib.T_W_base[side]) @ transform(T_sdk)


def world_to_sdk(side: Literal["left", "right"], T_world: np.ndarray, calib: GentoCalib) -> np.ndarray:
    return to_base(calib.T_W_base[side], T_world)


def head0_from_camera(
    T_W_headcam: np.ndarray,
    *,
    max_elevation_deg: float | None = DEFAULT_MAX_HEADING_ELEVATION_DEG,
) -> tuple[np.ndarray, float]:
    hc = np.asarray(T_W_headcam, dtype=np.float64)
    if hc.shape != (4, 4) or not np.all(np.isfinite(hc)):
        raise ValueError("T_W_headcam must be finite 4x4")
    return hc[:3, 3].copy(), float(heading(hc[:3, :3], max_elevation_deg=max_elevation_deg))


def world_to_head0(T_W: np.ndarray, h0: np.ndarray, psi0: float) -> np.ndarray:
    """World frame ``W`` -> pure-yaw Head-0 frame ``E``: ``p_E = Rz(psi0)^T(p_W - h0)``, ``R_E = Rz(psi0)^T R_W``."""
    pose = np.asarray(T_W, dtype=np.float64)
    rz_t = rot_z(float(psi0)).T
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = rz_t @ (pose[:3, 3] - np.asarray(h0, dtype=np.float64))
    out[:3, :3] = rz_t @ pose[:3, :3]
    return out


def head0_to_world(T_E: np.ndarray, h0: np.ndarray, psi0: float) -> np.ndarray:
    """Pure-yaw Head-0 frame ``E`` -> World frame ``W`` (exact inverse of ``world_to_head0``)."""
    pose = np.asarray(T_E, dtype=np.float64)
    rz = rot_z(float(psi0))
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = rz @ pose[:3, 3] + np.asarray(h0, dtype=np.float64)
    out[:3, :3] = rz @ pose[:3, :3]
    return out


def as_homogeneous(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape[-2:] == (4, 4):
        return pose
    if pose.shape[-1] == 9:
        return pose9_to_matrix(pose)
    raise ValueError(f"Expected 4x4 or last-dim 9 pose, got {pose.shape}")


def fingertip_direction_umi(pose: np.ndarray) -> np.ndarray:
    """Handheld UMI fingertip axis is TCP +X (column 0), not +Z."""
    rotation = as_homogeneous(pose)[..., :3, :3]
    return rotation[..., :, UMI_FINGERTIP_AXIS]


def robot_to_umi_rotation(rotation_robot: np.ndarray) -> np.ndarray:
    """``R_send = R_robot @ C``. Same ``C`` for left and right."""
    return np.asarray(rotation_robot, dtype=np.float64) @ UMI_AXES_IN_ROBOT


def umi_to_robot_rotation(rotation_umi: np.ndarray) -> np.ndarray:
    """``R_exec = R_umi @ C.T``. Same ``C`` for left and right."""
    return np.asarray(rotation_umi, dtype=np.float64) @ UMI_AXES_IN_ROBOT.T


def apply_mirrored_v1_20d(frames: np.ndarray, *, to_umi: bool) -> np.ndarray:
    """Convert both TCP orientations. Positions and grippers stay unchanged."""
    frames = np.asarray(frames, dtype=np.float64)
    if frames.shape[-1] != HAND_DIM:
        raise ValueError(f"Expected last dimension {HAND_DIM}, got {frames.shape}")
    converted = frames.copy()
    basis = UMI_AXES_IN_ROBOT if to_umi else UMI_AXES_IN_ROBOT.T
    for tcp in (LEFT_TCP, RIGHT_TCP):
        matrix = pose9_to_matrix(frames[..., tcp])
        matrix[..., :3, :3] = matrix[..., :3, :3] @ basis
        converted[..., tcp] = matrix_to_pose9(matrix)
    return converted


def rebase_poses(
    poses: np.ndarray,
    anchor: np.ndarray,
    home: np.ndarray,
    yaw: float,
) -> np.ndarray:
    """Official rebase / replay, 1:1 metres:

    ``p_arm = p_home + (p_umi - p_anchor) @ Rz.T``
    ``R_arm = (Rz @ R_umi @ R_anchor.T @ Rz.T) @ R_home``
    with ``Rz = rot_z(-yaw)``.
    """
    matrices = pose9_to_matrix(np.asarray(poses, dtype=np.float64))
    anchor_m = as_homogeneous(anchor)
    home_m = as_homogeneous(home)
    rz = rot_z(-float(yaw))
    out = np.zeros_like(matrices)
    out[..., :3, 3] = home_m[:3, 3] + (matrices[..., :3, 3] - anchor_m[:3, 3]) @ rz.T
    delta = rz @ matrices[..., :3, :3] @ anchor_m[:3, :3].T @ rz.T
    out[..., :3, :3] = delta @ home_m[:3, :3]
    out[..., 3, 3] = 1.0
    return matrix_to_pose9(out)


def rebase_vectors(
    vectors: np.ndarray,
    anchors: dict[str, np.ndarray],
    homes: dict[str, np.ndarray],
    yaw: float,
) -> np.ndarray:
    """Per-side-grouped ``[..., >=20]`` -> rebased ``[..., 20]``. Grippers pass through."""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.shape[-1] < HAND_DIM:
        raise ValueError(f"Expected at least {HAND_DIM}D, got {vectors.shape}")
    out = np.array(vectors[..., :HAND_DIM], dtype=np.float64)
    for side, tcp in (("left", LEFT_TCP), ("right", RIGHT_TCP)):
        out[..., tcp] = rebase_poses(vectors[..., tcp], anchors[side], homes[side], yaw)
    return out


def rebase_episode_from_head0(
    states: np.ndarray,
    left_home: np.ndarray,
    right_home: np.ndarray,
    *,
    yaw_from_head: bool = True,
) -> tuple[np.ndarray, float]:
    """Rebase a 20/29/41D episode with each hand's own frame-0 TCP as the anchor.

    Yaw comes only from the frame-0 headset +X heading when a head pose is present.
    Full ``inv(T_head0)`` is not used. Translation is 1:1 metres.
    """
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[-1] not in SOURCE_DIMS:
        raise ValueError(f"Expected [T, 20|29|41] episode, got {states.shape}")
    first = states[0]
    anchors = {
        "left": pose9_to_matrix(first[LEFT_TCP]),
        "right": pose9_to_matrix(first[RIGHT_TCP]),
    }
    homes = {"left": as_homogeneous(left_home), "right": as_homogeneous(right_home)}
    yaw = 0.0
    if yaw_from_head and states.shape[-1] >= G1_STATE_DIM:
        yaw = yaw_from_head_pose9(first[HEAD_POSE])
    return rebase_vectors(states, anchors, homes, yaw), yaw


def backpack_yaw_export_pose9(pose9: np.ndarray, head0_pose9: np.ndarray) -> np.ndarray:
    """Backpack export: ``p_E = Rz(ψ0).T @ (p_W - h0)``, ``R_E = Rz(ψ0).T @ R_W``."""
    pose_m = pose9_to_matrix(np.asarray(pose9, dtype=np.float64))
    head_m = pose9_to_matrix(np.asarray(head0_pose9, dtype=np.float64))
    psi0 = heading(head_m[:3, :3])
    rz = rot_z(psi0)
    out = np.zeros_like(pose_m)
    delta = pose_m[..., :3, 3] - head_m[:3, 3]
    out[..., :3, 3] = delta @ rz
    out[..., :3, :3] = rz.T @ pose_m[..., :3, :3]
    out[..., 3, 3] = 1.0
    return matrix_to_pose9(out)


def backpack_yaw_export_episode(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[-1] not in (HAND_DIM, G1_STATE_DIM):
        raise ValueError(f"Expected [T, 20|29] episode, got {states.shape}")
    if states.shape[-1] < G1_STATE_DIM:
        raise ValueError("Backpack yaw export needs the 29D headset pose")
    head0 = states[0, HEAD_POSE]
    out = states.copy()
    for pose_slice in (LEFT_TCP, RIGHT_TCP, HEAD_POSE):
        out[:, pose_slice] = backpack_yaw_export_pose9(states[:, pose_slice], head0)
    return out


def reject_full_head_inverse(use_head_inverse: bool) -> None:
    if use_head_inverse:
        raise ValueError("inv(T_head0) is forbidden; only pure yaw Rz(-heading) is allowed")


def reject_hand_distance_scale(scale: float) -> None:
    if abs(float(scale) - 1.0) > 1e-12:
        raise ValueError("UMI-to-Gento translation is 1:1 metres; 461 mm / start_hand_distance is forbidden")


def matrix_to_pink_pose(matrix: np.ndarray) -> np.ndarray:
    """PinkPose: metres, row-major 4x4 flattened to 16. Translation at [3], [7], [11]."""
    pose = np.asarray(matrix, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"PinkPose source must be 4x4, got {pose.shape}")
    if not np.all(np.isfinite(pose)):
        raise ValueError("PinkPose contains NaN/Inf")
    return transform(pose).reshape(16).copy()


def pink_pose_to_matrix(pink_pose: np.ndarray) -> np.ndarray:
    values = np.asarray(pink_pose, dtype=np.float64).reshape(-1)
    if values.shape != (16,):
        raise ValueError(f"PinkPose must have 16 values, got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("PinkPose contains NaN/Inf")
    return transform(values.reshape(4, 4)).copy()


def _rx(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]], dtype=np.float64)


def _ry(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]], dtype=np.float64)


def _rz(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def tool_kine_to_matrix(tool_kine: np.ndarray) -> np.ndarray:
    """PinkToolKine ``[x_mm, y_mm, z_mm, A_deg, B_deg, C_deg]`` -> metres 4x4.

    Official ``pink_ik.cpp``: ``R = Rz(C) * Ry(B) * Rx(A)``. This is the only
    place millimetres and degrees are converted. PinkPose stays in metres.
    """
    values = np.asarray(tool_kine, dtype=np.float64).reshape(-1)
    if values.shape != (6,):
        raise ValueError(f"PinkToolKine must have 6 values, got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("PinkToolKine contains NaN/Inf")
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 3] = values[:3] * 1.0e-3
    roll, pitch, yaw = np.deg2rad(values[3:])
    matrix[:3, :3] = _rz(yaw) @ _ry(pitch) @ _rx(roll)
    return matrix


def matrix_to_tool_kine(matrix: np.ndarray) -> np.ndarray:
    pose = np.asarray(matrix, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"tool_kine source must be 4x4, got {pose.shape}")
    rotation = pose[:3, :3]
    pitch = float(np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0)))
    if abs(np.cos(pitch)) > 1e-8:
        roll = float(np.arctan2(rotation[2, 1], rotation[2, 2]))
        yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    else:
        roll = 0.0
        yaw = float(np.arctan2(-rotation[0, 1], rotation[1, 1]))
    return np.array(
        [
            pose[0, 3] * 1000.0,
            pose[1, 3] * 1000.0,
            pose[2, 3] * 1000.0,
            np.degrees(roll),
            np.degrees(pitch),
            np.degrees(yaw),
        ],
        dtype=np.float64,
    )


def pose9_meters_to_millimeters(pose9: np.ndarray) -> np.ndarray:
    """Gento millimetre exit: scale translation once. Rotation columns unchanged."""
    pose9 = np.asarray(pose9, dtype=np.float64).copy()
    if pose9.shape[-1] != 9:
        raise ValueError(f"Expected last dimension 9, got {pose9.shape}")
    pose9[..., :3] *= 1000.0
    return pose9


def pink_pose_from_pose9_metres(pose9: np.ndarray) -> np.ndarray:
    """Business poses stay in metres. Do not multiply by 1000 before PinkPose."""
    return matrix_to_pink_pose(pose9_to_matrix(pose9))


def require_main_rebased_dim(vector: np.ndarray, *, name: str = "state") -> np.ndarray:
    vector = np.asarray(vector)
    if vector.ndim == 0 or vector.shape[-1] != HAND_DIM:
        dim = None if vector.ndim == 0 else vector.shape[-1]
        hint = ""
        if dim in (29, 41):
            hint = " Raw 29D/41D recordings must be rebased to 20D first."
        raise ValueError(f"XTac-UMI {name} must be {HAND_DIM}D; got {vector.shape}.{hint}")
    return vector


def require_frame_relative_dim(
    vector: np.ndarray,
    *,
    use_head_pose: bool = False,
    name: str = "state",
) -> np.ndarray:
    vector = np.asarray(vector)
    expected = (G1_STATE_DIM,) if use_head_pose else (HAND_DIM, G1_STATE_DIM)
    if vector.ndim == 0 or vector.shape[-1] not in expected:
        raise ValueError(
            f"XTac-UMI {name} must have dimensions in {expected} with "
            f"use_head_pose={use_head_pose}; got {vector.shape}."
        )
    return vector


def require_gento_joint_action(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector)
    if vector.ndim == 0 or vector.shape[-1] != GENTO_JOINT_DIM:
        raise ValueError(
            f"Gento joint client expects {GENTO_JOINT_DIM}D actions, got {vector.shape}. "
            "20D UMI TCP actions are not accepted."
        )
    return vector


def _relative_pose9_body(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``inv(T_ref) @ T_target``: ``R_rel = R_s.T @ R_a``."""
    ref_m = pose9_to_matrix(np.asarray(reference, dtype=np.float64))
    tgt_m = pose9_to_matrix(np.asarray(target, dtype=np.float64))
    rotation_t = np.swapaxes(ref_m[..., :3, :3], -1, -2)
    position = np.einsum("...ij,...j->...i", rotation_t, tgt_m[..., :3, 3] - ref_m[..., :3, 3])
    relative = rotation_t @ tgt_m[..., :3, :3]
    return np.concatenate((position, relative[..., :, 0], relative[..., :, 1]), axis=-1)


def _compose_pose9_body(reference: np.ndarray, relative: np.ndarray) -> np.ndarray:
    ref_m = pose9_to_matrix(np.asarray(reference, dtype=np.float64))
    rel_m = pose9_to_matrix(np.asarray(relative, dtype=np.float64))
    position = ref_m[..., :3, 3] + np.einsum("...ij,...j->...i", ref_m[..., :3, :3], rel_m[..., :3, 3])
    absolute = ref_m[..., :3, :3] @ rel_m[..., :3, :3]
    matrix = np.zeros_like(ref_m)
    matrix[..., :3, :3] = absolute
    matrix[..., :3, 3] = position
    matrix[..., 3, 3] = 1.0
    return matrix_to_pose9(matrix)


def _relative_pose9_world(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World left multiply: ``R_rel = R_a @ R_s.T``, ``p_rel = p_a - p_s``."""
    ref_m = pose9_to_matrix(np.asarray(reference, dtype=np.float64))
    tgt_m = pose9_to_matrix(np.asarray(target, dtype=np.float64))
    position = tgt_m[..., :3, 3] - ref_m[..., :3, 3]
    relative = tgt_m[..., :3, :3] @ np.swapaxes(ref_m[..., :3, :3], -1, -2)
    return np.concatenate((position, relative[..., :, 0], relative[..., :, 1]), axis=-1)


def _compose_pose9_world(reference: np.ndarray, relative: np.ndarray) -> np.ndarray:
    ref_m = pose9_to_matrix(np.asarray(reference, dtype=np.float64))
    rel_m = pose9_to_matrix(np.asarray(relative, dtype=np.float64))
    position = ref_m[..., :3, 3] + rel_m[..., :3, 3]
    absolute = rel_m[..., :3, :3] @ ref_m[..., :3, :3]
    matrix = np.zeros_like(ref_m)
    matrix[..., :3, :3] = absolute
    matrix[..., :3, 3] = position
    matrix[..., 3, 3] = 1.0
    return matrix_to_pose9(matrix)


def _pose_slices_for_dim(dim: int) -> tuple[slice, ...]:
    if dim == HAND_DIM:
        return (LEFT_TCP, RIGHT_TCP)
    if dim == G1_STATE_DIM:
        return (LEFT_TCP, RIGHT_TCP, HEAD_POSE)
    raise ValueError(f"Expected 20D or 29D, got {dim}D")


def main_cartesian_delta(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Official main 20D: TCP dims including rot6d are elementwise ``action - state``."""
    state = require_main_rebased_dim(state, name="state")
    action = require_main_rebased_dim(action, name="actions")
    delta = np.array(action, dtype=np.float64, copy=True)
    delta[..., MAIN_CARTESIAN_DELTA_MASK] = (
        np.asarray(action, dtype=np.float64)[..., MAIN_CARTESIAN_DELTA_MASK]
        - np.asarray(state, dtype=np.float64)[..., MAIN_CARTESIAN_DELTA_MASK]
    )
    return delta


def main_cartesian_absolute(state: np.ndarray, delta: np.ndarray) -> np.ndarray:
    state = require_main_rebased_dim(state, name="state")
    delta = require_main_rebased_dim(delta, name="actions")
    absolute = np.array(delta, dtype=np.float64, copy=True)
    absolute[..., MAIN_CARTESIAN_DELTA_MASK] = (
        np.asarray(delta, dtype=np.float64)[..., MAIN_CARTESIAN_DELTA_MASK]
        + np.asarray(state, dtype=np.float64)[..., MAIN_CARTESIAN_DELTA_MASK]
    )
    return absolute


def relpose_body_se3(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Official relpose frame-relative: ``R_s.T @ R_a``. Grippers stay absolute."""
    state = require_frame_relative_dim(state, name="state")
    action = require_frame_relative_dim(action, name="actions")
    if state.shape[-1] != action.shape[-1]:
        raise ValueError(f"state/action dims differ: {state.shape} vs {action.shape}")
    out = np.array(action, dtype=np.float64, copy=True)
    for pose in _pose_slices_for_dim(state.shape[-1]):
        out[..., pose] = _relative_pose9_body(state[..., pose], action[..., pose])
    return out


def relpose_body_se3_compose(state: np.ndarray, relative: np.ndarray) -> np.ndarray:
    state = require_frame_relative_dim(state, name="state")
    relative = require_frame_relative_dim(relative, name="actions")
    out = np.array(relative, dtype=np.float64, copy=True)
    for pose in _pose_slices_for_dim(state.shape[-1]):
        out[..., pose] = _compose_pose9_body(state[..., pose], relative[..., pose])
    return out


def rebase_world_relrot(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Rebase internal increment: world-frame ``R_a @ R_s.T``."""
    state = np.asarray(state)
    action = np.asarray(action)
    if state.ndim == 0 or action.ndim == 0 or state.shape[-1] not in (HAND_DIM, G1_STATE_DIM):
        raise ValueError(f"rebase_world_relrot expects 20D or 29D, got {state.shape}")
    if action.shape[-1] != state.shape[-1]:
        raise ValueError(f"state/action dims differ: {state.shape} vs {action.shape}")
    out = np.array(action, dtype=np.float64, copy=True)
    for pose in _pose_slices_for_dim(state.shape[-1]):
        out[..., pose] = _relative_pose9_world(state[..., pose], action[..., pose])
    return out


def n0vtla_world_relrot(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """A800 N0-VTLA ``xtac_umi_g1_29d`` world / Head-0 left multiply ``R_a @ R_s.T``."""
    return rebase_world_relrot(state, action)


def n0vtla_world_relrot_compose(state: np.ndarray, relative: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=np.float64)
    relative = np.asarray(relative, dtype=np.float64)
    out = np.array(relative, dtype=np.float64, copy=True)
    for pose in _pose_slices_for_dim(state.shape[-1]):
        out[..., pose] = _compose_pose9_world(state[..., pose], relative[..., pose])
    return out


def encode_relative_action(
    contract: RelativeContract,
    state: np.ndarray,
    action: np.ndarray,
) -> np.ndarray:
    if contract == "main_cartesian_delta":
        return main_cartesian_delta(state, action)
    if contract == "relpose_body_se3":
        return relpose_body_se3(state, action)
    if contract in ("rebase_world_relrot", "n0vtla_world_relrot"):
        return rebase_world_relrot(state, action)
    raise ValueError(
        f"Unknown relative-action contract {contract!r}. Use one of {RELATIVE_CONTRACTS}."
    )
