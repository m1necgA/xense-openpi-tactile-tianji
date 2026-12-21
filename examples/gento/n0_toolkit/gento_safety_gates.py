"""Gento 五道硬安全门。默认 dry-run，超限拒绝，不夹紧后继续走。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

TABLE_MARGIN_M = 0.015
DEFAULT_TABLE_MARGIN_M = 0.030
DEFAULT_SPEED_SCALE = 0.25
DEFAULT_MAX_STEP_M = 0.015
DEFAULT_MAX_STEP_DEG = 8.0
DEFAULT_WATCHDOG_S = 0.150
DEFAULT_MIN_TCP_DISTANCE_M = 0.18
DEFAULT_MAX_TRACKING_ERROR_M = 0.020
DEFAULT_MAX_TCP_OBS_AGE_S = 0.050
DEFAULT_MAX_IMAGE_OBS_AGE_S = 0.100


class SafetyGateError(RuntimeError):
    """一道安全门拦截。``gate`` 为 gate1..gate5。"""

    def __init__(self, gate: str, message: str) -> None:
        self.gate = gate
        super().__init__(f"{gate}: {message}")


def _as_vec3(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f"{name} must be length 3, got {array.shape}")
    return array


def _as_matrix4(value: Any, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be 4x4, got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise SafetyGateError("finite", f"{name} contains NaN/Inf")
    return matrix


def rotation_step_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    relative = np.asarray(rotation_a, dtype=np.float64).T @ np.asarray(rotation_b, dtype=np.float64)
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def slerp_rotation(rotation_a: np.ndarray, rotation_b: np.ndarray, alpha: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation, Slerp

    rotations = Rotation.from_matrix(np.stack((rotation_a, rotation_b), axis=0))
    return Slerp([0.0, 1.0], rotations)([float(alpha)]).as_matrix()[0]


def interpolate_pose(start: np.ndarray, end: np.ndarray, alpha: float) -> np.ndarray:
    start = _as_matrix4(start, "start")
    end = _as_matrix4(end, "end")
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = (1.0 - alpha) * start[:3, 3] + alpha * end[:3, 3]
    out[:3, :3] = slerp_rotation(start[:3, :3], end[:3, :3], alpha)
    return out


@dataclass
class SafetyConfig:
    dry_run: bool = True
    execute: bool = False
    speed_scale: float = DEFAULT_SPEED_SCALE
    workspace_min_m: np.ndarray = field(default_factory=lambda: np.array([-0.80, -0.80, 0.015]))
    workspace_max_m: np.ndarray = field(default_factory=lambda: np.array([0.80, 0.80, 1.20]))
    table_z_m: float = 0.0
    table_margin_m: float = TABLE_MARGIN_M
    max_step_m: float = DEFAULT_MAX_STEP_M
    max_step_deg: float = DEFAULT_MAX_STEP_DEG
    min_tcp_distance_m: float = DEFAULT_MIN_TCP_DISTANCE_M
    max_tracking_error_m: float = DEFAULT_MAX_TRACKING_ERROR_M
    watchdog_timeout_s: float = DEFAULT_WATCHDOG_S
    startup_interp: bool = True
    T_world_left_base: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    T_world_right_base: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))

    def __post_init__(self) -> None:
        self.workspace_min_m = _as_vec3(self.workspace_min_m, "workspace_min_m")
        self.workspace_max_m = _as_vec3(self.workspace_max_m, "workspace_max_m")
        self.T_world_left_base = _as_matrix4(self.T_world_left_base, "T_world_left_base")
        self.T_world_right_base = _as_matrix4(self.T_world_right_base, "T_world_right_base")
        if self.table_margin_m < TABLE_MARGIN_M:
            raise ValueError(f"table_margin_m must be >= {TABLE_MARGIN_M}")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SafetyConfig":
        known = {field.name for field in cls.__dataclass_fields__.values()}
        kwargs = {key: data[key] for key in known if key in data}
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SafetyConfig":
        payload = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"YAML root must be a mapping: {path}")
        return cls.from_mapping(payload)

    @property
    def table_limit_z_m(self) -> float:
        return float(self.table_z_m) + float(self.table_margin_m)

    @property
    def can_dispatch(self) -> bool:
        return (not self.dry_run) and bool(self.execute)


class SafetyGates:
    """按官方 Replay 默认值收紧后的五道门。"""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()
        self._validate_speed_scale(self.config.speed_scale)
        self.held = False
        self.hold_left: np.ndarray | None = None
        self.hold_right: np.ndarray | None = None

    @staticmethod
    def _validate_speed_scale(speed_scale: float) -> float:
        value = float(speed_scale)
        if not (0.0 < value <= 1.0):
            raise SafetyGateError("gate2", f"speed_scale must be in (0, 1], got {speed_scale}")
        return value

    def authorize_dispatch(self) -> None:
        """门 1：默认 dry_run=True；必须显式 execute=True 且 dry_run=False。"""
        if self.config.dry_run or not self.config.execute:
            raise SafetyGateError(
                "gate1",
                "dispatch blocked: dry_run defaults True and execute defaults False",
            )

    def scaled_step_limits(self) -> tuple[float, float]:
        scale = self._validate_speed_scale(self.config.speed_scale)
        return self.config.max_step_m * scale, self.config.max_step_deg * scale

    def startup_interpolate(
        self,
        current_left: np.ndarray,
        current_right: np.ndarray,
        target_left: np.ndarray,
        target_right: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """门 2：起手按 speed_scale 与单步限幅做慢速插值，不含起点、含终点。"""
        self._validate_speed_scale(self.config.speed_scale)
        max_step_m, max_step_deg = self.scaled_step_limits()
        left_dist = float(np.linalg.norm(target_left[:3, 3] - current_left[:3, 3]))
        right_dist = float(np.linalg.norm(target_right[:3, 3] - current_right[:3, 3]))
        left_deg = rotation_step_deg(current_left[:3, :3], target_left[:3, :3])
        right_deg = rotation_step_deg(current_right[:3, :3], target_right[:3, :3])
        steps_m = int(np.ceil(max(left_dist, right_dist) / max(max_step_m, 1e-12)))
        steps_deg = int(np.ceil(max(left_deg, right_deg) / max(max_step_deg, 1e-12)))
        steps = max(1, steps_m, steps_deg)
        poses: list[tuple[np.ndarray, np.ndarray]] = []
        for index in range(1, steps + 1):
            alpha = index / steps
            poses.append(
                (
                    interpolate_pose(current_left, target_left, alpha),
                    interpolate_pose(current_right, target_right, alpha),
                )
            )
        return poses

    def check_workspace(self, left: np.ndarray, right: np.ndarray) -> None:
        """门 3：AABB + 桌面 z >= table_z + 0.015。超限拒绝。"""
        limit_z = self.config.table_limit_z_m
        for name, pose in (("left", left), ("right", right)):
            matrix = _as_matrix4(pose, name)
            xyz = matrix[:3, 3]
            if np.any(xyz < self.config.workspace_min_m) or np.any(xyz > self.config.workspace_max_m):
                raise SafetyGateError("gate3", f"{name} TCP {xyz.tolist()} outside workspace AABB")
            if xyz[2] < limit_z:
                raise SafetyGateError(
                    "gate3",
                    f"{name} TCP z={xyz[2]:.4f} < table_z+margin {limit_z:.4f}",
                )

    def check_step(
        self,
        previous_left: np.ndarray,
        previous_right: np.ndarray,
        next_left: np.ndarray,
        next_right: np.ndarray,
    ) -> None:
        """门 4：单步 15 mm / 8 deg，以及双臂最小间距。"""
        max_step_m, max_step_deg = self.scaled_step_limits()
        for name, previous, nxt in (
            ("left", previous_left, next_left),
            ("right", previous_right, next_right),
        ):
            prev = _as_matrix4(previous, f"previous_{name}")
            curr = _as_matrix4(nxt, f"next_{name}")
            delta_m = float(np.linalg.norm(curr[:3, 3] - prev[:3, 3]))
            delta_deg = rotation_step_deg(prev[:3, :3], curr[:3, :3])
            if delta_m > max_step_m + 1e-12:
                raise SafetyGateError(
                    "gate4",
                    f"{name} translation step {delta_m * 1000:.2f} mm > {max_step_m * 1000:.2f} mm",
                )
            if delta_deg > max_step_deg + 1e-9:
                raise SafetyGateError(
                    "gate4",
                    f"{name} rotation step {delta_deg:.2f} deg > {max_step_deg:.2f} deg",
                )
        distance = float(np.linalg.norm(next_left[:3, 3] - next_right[:3, 3]))
        if distance < self.config.min_tcp_distance_m:
            raise SafetyGateError(
                "gate4",
                f"inter-arm TCP distance {distance:.4f} m < {self.config.min_tcp_distance_m:.4f} m",
            )

    def check_watchdog(self, last_feedback_s: float, now_s: float) -> None:
        """门 5：反馈年龄超过 150 ms 则拦截。"""
        age = float(now_s) - float(last_feedback_s)
        if age > self.config.watchdog_timeout_s:
            raise SafetyGateError(
                "gate5",
                f"feedback age {age * 1000:.1f} ms > {self.config.watchdog_timeout_s * 1000:.1f} ms",
            )

    def hold_safe_pose(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.held = True
        self.hold_left = _as_matrix4(left, "hold_left").copy()
        self.hold_right = _as_matrix4(right, "hold_right").copy()
        return self.hold_left, self.hold_right

    def sdk_to_world(self, side: str, pose_sdk: np.ndarray) -> np.ndarray:
        """Transform arm-local SDK pose -> gravity-aligned torso World frame ``W``."""
        extrinsic = self.config.T_world_left_base if side == "left" else self.config.T_world_right_base
        return extrinsic @ _as_matrix4(pose_sdk, f"{side}_sdk")

    def world_to_sdk(self, side: str, pose_world: np.ndarray) -> np.ndarray:
        """Transform World frame ``W`` pose -> arm-local SDK pose."""
        extrinsic = self.config.T_world_left_base if side == "left" else self.config.T_world_right_base
        inv = np.eye(4, dtype=np.float64)
        inv[:3, :3] = extrinsic[:3, :3].T
        inv[:3, 3] = -extrinsic[:3, :3].T @ extrinsic[:3, 3]
        return inv @ _as_matrix4(pose_world, f"{side}_world")

    def check_tracking_error(
        self,
        measured_left_w: np.ndarray,
        measured_right_w: np.ndarray,
        commanded_left_w: np.ndarray,
        commanded_right_w: np.ndarray,
    ) -> None:
        """Opus Section 6.2: hold immediately if measured vs commanded TCP error > max_tracking_error_m."""
        for name, meas, cmd in (
            ("left", measured_left_w, commanded_left_w),
            ("right", measured_right_w, commanded_right_w),
        ):
            m = _as_matrix4(meas, f"measured_{name}")
            c = _as_matrix4(cmd, f"commanded_{name}")
            err = float(np.linalg.norm(m[:3, 3] - c[:3, 3]))
            if err > self.config.max_tracking_error_m + 1e-12:
                raise SafetyGateError(
                    "gate_tracking",
                    f"{name} tracking error {err * 1000:.2f} mm > {self.config.max_tracking_error_m * 1000:.2f} mm",
                )

    def evaluate_command_sdk(
        self,
        previous_left_sdk: np.ndarray,
        previous_right_sdk: np.ndarray,
        next_left_sdk: np.ndarray,
        next_right_sdk: np.ndarray,
        last_feedback_s: float,
        now_s: float,
        *,
        measured_left_sdk: np.ndarray | None = None,
        measured_right_sdk: np.ndarray | None = None,
        require_dispatch: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert arm-local SDK poses -> shared World frame ``W`` BEFORE running all safety gates.

        Fixes Opus P0 #3 & libpytianji bug: arm-local SDK frames have different origins and
        ±90 deg X rotations, so table height and inter-arm distance MUST be checked in World ``W``.
        """
        prev_l_w = self.sdk_to_world("left", previous_left_sdk)
        prev_r_w = self.sdk_to_world("right", previous_right_sdk)
        next_l_w = self.sdk_to_world("left", next_left_sdk)
        next_r_w = self.sdk_to_world("right", next_right_sdk)
        self.evaluate_command(
            prev_l_w,
            prev_r_w,
            next_l_w,
            next_r_w,
            last_feedback_s,
            now_s,
            require_dispatch=require_dispatch,
        )
        if measured_left_sdk is not None and measured_right_sdk is not None:
            meas_l_w = self.sdk_to_world("left", measured_left_sdk)
            meas_r_w = self.sdk_to_world("right", measured_right_sdk)
            self.check_tracking_error(meas_l_w, meas_r_w, prev_l_w, prev_r_w)
        return next_l_w, next_r_w

    def evaluate_command(
        self,
        previous_left: np.ndarray,
        previous_right: np.ndarray,
        next_left: np.ndarray,
        next_right: np.ndarray,
        last_feedback_s: float,
        now_s: float,
        *,
        require_dispatch: bool = True,
    ) -> None:
        if require_dispatch:
            self.authorize_dispatch()
        self.check_watchdog(last_feedback_s, now_s)
        self.check_workspace(next_left, next_right)
        self.check_step(previous_left, previous_right, next_left, next_right)
