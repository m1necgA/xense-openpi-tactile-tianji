"""Open-loop Tianji Gento replay agent.

Maps a recorded UMI episode onto the arms' start TCPs with the official 1:1
pure-yaw rebase. Does not invert ``T_head0`` and does not scale by hand distance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from safety_gates import SafetyGateError, SafetyGates
from task_geometry import RetargetConfig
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


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _circular_mean(angle_a: float, angle_b: float) -> float:
    return float(np.arctan2(np.sin(angle_a) + np.sin(angle_b), np.cos(angle_a) + np.cos(angle_b)))


def estimate_yaw_from_hands(
    left_start: np.ndarray,
    right_start: np.ndarray,
    left_home: np.ndarray,
    right_home: np.ndarray,
) -> tuple[float, float]:
    """Yaw that maps the two-hand start fingertip heading onto the two-arm home heading.

    Uses circular mean and shortest wrapped angle difference so +179 deg / -179 deg
    averages to 180 deg with 2 deg spread (not 0 deg / 358 deg).
    """
    left_umi = _fingertip_heading(left_start)
    right_umi = _fingertip_heading(right_start)
    left_home_h = heading(
        np.asarray(left_home, dtype=np.float64)[:3, :3]
        if np.asarray(left_home).shape == (4, 4)
        else pose9_to_matrix(left_home)[:3, :3]
    )
    right_home_h = heading(
        np.asarray(right_home, dtype=np.float64)[:3, :3]
        if np.asarray(right_home).shape == (4, 4)
        else pose9_to_matrix(right_home)[:3, :3]
    )
    yaw_l = _wrap_angle(left_umi - left_home_h)
    yaw_r = _wrap_angle(right_umi - right_home_h)
    yaw = _circular_mean(yaw_l, yaw_r)
    spread = abs(_wrap_angle(yaw_l - yaw_r))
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
    coupling_mode: str = "independent"
    calibration_status: str = "uncalibrated"


RETARGET_MODES = ("gento", "xense-session", "xense-head0")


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
        task: RetargetConfig | None = None,
        retarget: str = "gento",
    ) -> None:
        if retarget not in RETARGET_MODES:
            raise ValueError(f"unknown retarget mode: {retarget}")
        if retarget != "gento" and task is not None:
            raise ValueError("Xense requires independent arms")
        self.retarget = retarget
        self.task = task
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
        self._plan = None
        reject_full_head_inverse(use_head_inverse)
        reject_hand_distance_scale(scale)
        episode = np.asarray(episode, dtype=np.float64)
        if episode.ndim != 2 or not len(episode) or episode.shape[-1] not in SOURCE_DIMS:
            raise ValueError(f"episode must be [T, 20|29|41], got {episode.shape}")
        if not np.all(np.isfinite(episode)):
            raise SafetyGateError("gate5", "episode contains NaN/Inf")

        left_home_m = left_home if np.asarray(left_home).shape == (4, 4) else pose9_to_matrix(left_home)
        right_home_m = right_home if np.asarray(right_home).shape == (4, 4) else pose9_to_matrix(right_home)

        official = self.retarget != "gento"
        if official:
            if not self.gates.config.dry_run or self.gates.config.execute:
                raise ValueError("Xense requires dry_run=true, execute=false")
            if not yaw_from_head:
                raise ValueError("Xense offline rebase does not use fingertip yaw")
            if self.yaw_rad is not None and not np.isfinite(self.yaw_rad):
                raise ValueError("yaw must be finite")
            try:
                from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as xense
            except ImportError as exc:
                raise ImportError(f"Xense needs repo root on PYTHONPATH, pandas and tyro: {exc}") from exc

        if self.task is not None:
            if self.gates.config.can_dispatch or self.yaw_rad is not None:
                raise ValueError("object transform requires dry run and owns the full rotation")
            yaw = 0.0
        elif self.retarget == "xense-head0":
            if self.yaw_rad not in (None, 0.0):
                raise ValueError("Head-0 already aligned, cannot apply yaw twice")
            if episode.shape[1] >= 29 and abs(yaw_from_head_pose9(episode[0, HEAD_POSE])) > 1e-6:
                raise ValueError("Head-0 requires zero initial head yaw")
            yaw = 0.0
        elif self.yaw_rad is not None:
            yaw = float(self.yaw_rad)
        elif yaw_from_head and episode.shape[-1] >= 29:
            yaw = yaw_from_head_pose9(episode[0, HEAD_POSE])
        elif official:
            yaw = 0.0  # Official 20D session has no headset.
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
        if official:
            cfg = self.gates.config
            bases = {"left": cfg.T_world_left_base, "right": cfg.T_world_right_base}
            rotation = bases["left"][:3, :3]
            if not np.allclose(rotation, bases["right"][:3, :3], atol=1e-9, rtol=0):
                raise ValueError("Xense requires parallel arm World axes")
            if not np.allclose(rotation[:, 2], [0, 0, 1], atol=1e-9, rtol=0):
                raise ValueError("Xense requires gravity-aligned arm Worlds")
            # Mock SDK bases represent the two arm Worlds. Home is already TCP.
            local = {side: self.gates.world_to_sdk(side, pose) for side, pose in homes.items()}
            rebased = xense.rebase_vectors(episode, anchors, local, yaw)
            for side, tcp in (("left", LEFT_TCP), ("right", RIGHT_TCP)):
                if not np.array_equal(bases[side], np.eye(4)):  # Preserve exact identity-frame traces.
                    rebased[:, tcp] = matrix_to_pose9(bases[side] @ pose9_to_matrix(rebased[:, tcp]))
        elif self.task is None:
            rebased = rebase_vectors(episode, anchors, homes, yaw)
        else:
            rebased = self.task.map_source(episode, left_home_m, right_home_m)
        used_yaw = float(yaw)

        resampled = resample_poses(rebased, self.speed_scale)
        if self.task is not None:
            self.task.constrain(rebased, resampled)
        home20 = np.concatenate(
            (
                matrix_to_pose9(left_home_m),
                [float(episode[0, 9])],
                matrix_to_pose9(right_home_m),
                [float(episode[0, 19])],
            )
        )
        previous = (left_home_m, right_home_m)
        for index, row in enumerate(resampled):
            try:
                left = pose9_to_matrix(row[LEFT_TCP])
                right = pose9_to_matrix(row[RIGHT_TCP])
                if official:
                    self.gates.check_finite_pair(left, right)
                if official or self.task is not None:
                    self.gates.check_step(*previous, left, right)
                    previous = (left, right)
                self.gates.check_workspace(left, right)
                self.gates.check_inter_arm(left, right)
                self.gates.check_displacement_from_home(left_home_m, right_home_m, left, right)
            except SafetyGateError as exc:
                if official:
                    raise SafetyGateError(exc.gate, f"output frame {index}: {str(exc).partition(': ')[2]}") from exc
                raise

        self._plan = ReplayPlan(
            frames20=resampled, yaw_rad=float(used_yaw), home20=home20,
            coupling_mode=self.task.coupling_mode if self.task else "independent",
            calibration_status=self.gates.config.calibration_status,
        )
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
