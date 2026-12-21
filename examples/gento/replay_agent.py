"""Open-loop Tianji Gento replay agent.

Maps a recorded UMI episode onto the arms' start TCPs with the official 1:1
pure-yaw rebase. Does not invert ``T_head0`` and does not scale by hand distance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from safety_gates import SafetyGateError, SafetyGates
from tianji_frames import (
    HEAD_POSE,
    LEFT_TCP,
    RIGHT_TCP,
    SOURCE_DIMS,
    heading,
    matrix_to_pose9,
    pose9_to_matrix,
    rebase_vectors,
    reject_full_head_inverse,
    reject_hand_distance_scale,
    yaw_from_head_pose9,
)


def _fingertip_heading(pose9: np.ndarray) -> float:
    return heading(pose9_to_matrix(pose9)[:3, :3])


def estimate_yaw_from_hands(
    left_start: np.ndarray,
    right_start: np.ndarray,
    left_home: np.ndarray,
    right_home: np.ndarray,
) -> tuple[float, float]:
    """Yaw that maps the two-hand start fingertip heading onto the two-arm home heading."""
    umi = 0.5 * (
        _fingertip_heading(left_start) + _fingertip_heading(right_start)
    )
    home = 0.5 * (
        heading(np.asarray(left_home, dtype=np.float64)[:3, :3] if np.asarray(left_home).shape == (4, 4) else pose9_to_matrix(left_home)[:3, :3])
        + heading(np.asarray(right_home, dtype=np.float64)[:3, :3] if np.asarray(right_home).shape == (4, 4) else pose9_to_matrix(right_home)[:3, :3])
    )
    yaw = umi - home
    spread = abs(_fingertip_heading(left_start) - _fingertip_heading(right_start))
    return float(yaw), float(np.degrees(spread))


def max_frame_steps(poses: np.ndarray) -> tuple[float, float]:
    if len(poses) < 2:
        return 0.0, 0.0
    matrices = pose9_to_matrix(np.asarray(poses, dtype=np.float64))
    translation = np.linalg.norm(np.diff(matrices[:, :3, 3], axis=0), axis=-1)
    relative = np.einsum("tji,tjk->tik", matrices[:-1, :3, :3], matrices[1:, :3, :3])
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return float(translation.max()), float(np.degrees(np.arccos(cosine)).max())


def resample_poses(poses: np.ndarray, speed_scale: float) -> np.ndarray:
    if not 0.0 < float(speed_scale) <= 1.0:
        raise SafetyGateError("gate2", f"speed_scale must be in (0, 1], got {speed_scale}")
    poses = np.asarray(poses, dtype=np.float64)
    if speed_scale == 1.0 or len(poses) < 2:
        return poses.copy()
    last = len(poses) - 1
    source_times = np.arange(len(poses), dtype=np.float64)
    times = np.arange(0, int(np.floor(last / speed_scale)) + 1) * speed_scale
    if not len(times) or times[-1] < last:
        times = np.append(times, last)
    out = np.stack(
        [np.interp(times, source_times, poses[:, dim]) for dim in range(poses.shape[1])],
        axis=-1,
    )
    from safety_gates import slerp_rotation

    for tcp in (LEFT_TCP, RIGHT_TCP):
        matrices = pose9_to_matrix(poses[:, tcp])
        sampled = []
        for time in times:
            left_index = int(np.floor(time))
            right_index = min(left_index + 1, last)
            alpha = 0.0 if right_index == left_index else float(time - left_index)
            rotation = slerp_rotation(
                matrices[left_index, :3, :3],
                matrices[right_index, :3, :3],
                alpha,
            )
            sampled.append(rotation)
        stacked = np.stack(sampled, axis=0)
        out[:, tcp.start + 3 : tcp.start + 6] = stacked[:, :, 0]
        out[:, tcp.start + 6 : tcp.start + 9] = stacked[:, :, 1]
    return out


@dataclass
class ReplayPlan:
    frames20: np.ndarray
    yaw_rad: float
    home20: np.ndarray


class TianjiReplayAgent:
    def __init__(
        self,
        gates: SafetyGates,
        *,
        yaw_rad: float | None = None,
        speed_scale: float | None = None,
        max_step_m: float = 0.1,
        max_step_deg: float = 30.0,
        max_yaw_spread_deg: float = 15.0,
        max_displacement_m: float | None = None,
    ) -> None:
        self.gates = gates
        self.yaw_rad = yaw_rad
        self.speed_scale = gates.config.speed_scale if speed_scale is None else float(speed_scale)
        self.max_step_m = float(max_step_m)
        self.max_step_deg = float(max_step_deg)
        self.max_yaw_spread_deg = float(max_yaw_spread_deg)
        self.max_displacement_m = (
            gates.config.max_displacement_m if max_displacement_m is None else float(max_displacement_m)
        )
        self._plan: ReplayPlan | None = None
        self._index = 0

    def build_plan(
        self,
        episode: np.ndarray,
        left_home: np.ndarray,
        right_home: np.ndarray,
        *,
        use_head_inverse: bool = False,
        scale: float = 1.0,
        yaw_from_head: bool = True,
    ) -> ReplayPlan:
        reject_full_head_inverse(use_head_inverse)
        reject_hand_distance_scale(scale)
        episode = np.asarray(episode, dtype=np.float64)
        if episode.ndim != 2 or episode.shape[-1] not in SOURCE_DIMS:
            raise ValueError(f"episode must be [T, 20|29|41], got {episode.shape}")
        if not np.all(np.isfinite(episode)):
            raise SafetyGateError("gate5", "episode contains NaN/Inf")

        left_home_m = left_home if np.asarray(left_home).shape == (4, 4) else pose9_to_matrix(left_home)
        right_home_m = right_home if np.asarray(right_home).shape == (4, 4) else pose9_to_matrix(right_home)

        if self.yaw_rad is not None:
            yaw = float(self.yaw_rad)
        elif yaw_from_head and episode.shape[-1] >= 29:
            yaw = yaw_from_head_pose9(episode[0, HEAD_POSE])
        else:
            yaw, spread_deg = estimate_yaw_from_hands(
                episode[0, LEFT_TCP],
                episode[0, RIGHT_TCP],
                left_home_m,
                right_home_m,
            )
            if spread_deg > self.max_yaw_spread_deg:
                raise SafetyGateError(
                    "gate2",
                    f"hand yaw spread {spread_deg:.2f} deg > {self.max_yaw_spread_deg:.2f} deg",
                )

        for tcp in (LEFT_TCP, RIGHT_TCP):
            step_m, step_deg = max_frame_steps(episode[:, tcp])
            if step_m > self.max_step_m or step_deg > self.max_step_deg:
                raise SafetyGateError(
                    "gate2",
                    f"source step {step_m:.4f} m / {step_deg:.2f} deg exceeds "
                    f"{self.max_step_m:.4f} m / {self.max_step_deg:.2f} deg",
                )

        anchors = {
            "left": pose9_to_matrix(episode[0, LEFT_TCP]),
            "right": pose9_to_matrix(episode[0, RIGHT_TCP]),
        }
        homes = {"left": left_home_m, "right": right_home_m}
        rebased = rebase_vectors(episode, anchors, homes, yaw)
        used_yaw = float(yaw)

        resampled = resample_poses(rebased, self.speed_scale)
        home20 = np.concatenate(
            (
                matrix_to_pose9(left_home_m),
                [float(episode[0, 9])],
                matrix_to_pose9(right_home_m),
                [float(episode[0, 19])],
            )
        )
        for row in resampled:
            left = pose9_to_matrix(row[LEFT_TCP])
            right = pose9_to_matrix(row[RIGHT_TCP])
            self.gates.check_workspace(left, right)
            self.gates.check_inter_arm(left, right)
            self.gates.check_displacement_from_home(left_home_m, right_home_m, left, right)

        self._plan = ReplayPlan(frames20=resampled, yaw_rad=float(used_yaw), home20=home20)
        self._index = 0
        return self._plan

    @property
    def done(self) -> bool:
        return self._plan is None or self._index >= len(self._plan.frames20)

    def get_action(self) -> np.ndarray:
        if self._plan is None:
            raise RuntimeError("plan has not been built")
        if self.done:
            raise RuntimeError("replay plan is exhausted")
        action = self._plan.frames20[self._index]
        self._index += 1
        return action
