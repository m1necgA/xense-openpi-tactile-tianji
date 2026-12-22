"""Thin compatibility shim re-exporting canonical frame math from ``examples/gento/tianji_frames.py``.

Single source of truth lives in ``examples/gento/tianji_frames.py`` to avoid math drift
between replay and N0-VTLA client/adapter modules.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Literal

_GENTO_DIR = str(Path(__file__).resolve().parent.parent)
if _GENTO_DIR not in sys.path:
    sys.path.insert(0, _GENTO_DIR)

from tianji_frames import (  # noqa: E402,F401
    DEFAULT_MAX_HEADING_ELEVATION_DEG,
    FLEXIV_FORWARD04_C,
    FORBIDDEN_LEFT_DIAG,
    FORBIDDEN_MIRROR_XZ,
    G1_STATE_DIM,
    GENTO_JOINT_DIM,
    HAND_DIM,
    HEAD_DIM,
    HEAD_POSE,
    LEFT_GRIPPER,
    LEFT_TCP,
    MAIN_CARTESIAN_DELTA_MASK,
    MIRRORED_V1_C,
    RIGHT_GRIPPER,
    RIGHT_TCP,
    ROBOT_FLANGE_TOOL_AXIS,
    SOURCE_DIMS,
    UMI_AXES_IN_ROBOT,
    UMI_FINGERTIP_AXIS,
    VELOCITY_DIM,
    GentoCalib,
    _compose_pose9_body,
    _compose_pose9_world,
    _pose_slices_for_dim,
    _relative_pose9_body,
    _relative_pose9_world,
    apply_mirrored_v1_20d,
    as_homogeneous,
    backpack_yaw_export_episode,
    backpack_yaw_export_pose9,
    encode_relative_action,
    fingertip_direction_umi,
    head0_from_camera,
    head0_to_world,
    heading,
    main_cartesian_absolute,
    main_cartesian_delta,
    matrix_to_pose9,
    matrix_to_rot6d,
    mirrored_v1_to_same_axes_29d,
    n0vtla_world_relrot,
    n0vtla_world_relrot_compose,
    pose9_meters_to_millimeters,
    pose9_to_matrix,
    rebase_episode_from_head0,
    rebase_poses,
    rebase_vectors,
    rebase_world_relrot,
    relpose_body_se3,
    relpose_body_se3_compose,
    require_frame_relative_dim,
    require_gento_joint_action,
    require_main_rebased_dim,
    robot_to_umi_rotation,
    rot6d_to_matrix,
    rot_z,
    sdk_to_world,
    umi_to_robot_rotation,
    world_to_head0,
    world_to_sdk,
    yaw_from_head_pose9,
)

RelativeContract = Literal["main_cartesian_delta", "relpose_body_se3", "n0vtla_world_relrot"]
RELATIVE_CONTRACTS: tuple[RelativeContract, ...] = (
    "main_cartesian_delta",
    "relpose_body_se3",
    "n0vtla_world_relrot",
)
