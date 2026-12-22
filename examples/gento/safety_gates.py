"""Five hard safety gates for Tianji Gento replay.

R2 §6.4: dry-run default, speed/step, workspace+table AABB, inter-arm distance,
watchdog / NaN / estop. Official libpytianji leaves workspace and inter-arm
checks OFF by default; this module force-enables them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from tianji_frames import arm_base, to_base, transform

DEFAULT_DRY_RUN = True
DEFAULT_EXECUTE = False
DEFAULT_SPEED_SCALE = 0.25
DEFAULT_MAX_STEP_M = 0.05
DEFAULT_MAX_STEP_DEG = 15.0
TABLE_MARGIN_M = 0.015
DEFAULT_TABLE_MARGIN_M = 0.03
DEFAULT_MIN_TCP_DISTANCE_M = 0.18
DEFAULT_MAX_TRACKING_ERROR_M = 0.020
DEFAULT_WATCHDOG_S = 0.20
DEFAULT_MAX_DISPLACEMENT_M = 0.35
DEFAULT_MAX_JOINT_STEP_DEG = 5.0
DEFAULT_MAX_JOINT_VELOCITY_DEG_S = 180.0
DEFAULT_MAX_TCP_OBS_AGE_S = 0.050
DEFAULT_MAX_IMAGE_OBS_AGE_S = 0.100


def _require_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a strict bool, got {type(value).__name__}: {value!r}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}: {value!r}")
    fval = float(value)
    if not np.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


class SafetyGateError(RuntimeError):
    """One safety gate rejected the command. ``gate`` is gate1..gate5."""

    def __init__(self, gate: str, message: str) -> None:
        self.gate = gate
        super().__init__(f"{gate}: {message}")


def _as_vec3(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f"{name} must be length 3, got {array.shape}")
    return array


def require_finite(array: np.ndarray, name: str, *, gate: str = "gate5") -> np.ndarray:
    values = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise SafetyGateError(gate, f"{name} contains NaN/Inf")
    return values


def _as_matrix4(value: Any, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be 4x4, got {matrix.shape}")
    return require_finite(matrix, name)


def rotation_step_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    relative = np.asarray(rotation_a, dtype=np.float64).T @ np.asarray(rotation_b, dtype=np.float64)
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / scale
        x = (matrix[2, 1] - matrix[1, 2]) * scale
        y = (matrix[0, 2] - matrix[2, 0]) * scale
        z = (matrix[1, 0] - matrix[0, 1]) * scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        w = (matrix[2, 1] - matrix[1, 2]) / scale
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        w = (matrix[0, 2] - matrix[2, 0]) / scale
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        w = (matrix[1, 0] - matrix[0, 1]) / scale
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale
    quat = np.array([w, x, y, z], dtype=np.float64)
    return quat / np.linalg.norm(quat)


def _quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quat, dtype=np.float64)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp_rotation(rotation_a: np.ndarray, rotation_b: np.ndarray, alpha: float) -> np.ndarray:
    q0 = _matrix_to_quat(rotation_a)
    q1 = _matrix_to_quat(rotation_b)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if dot > 0.9995:
        mixed = q0 + float(alpha) * (q1 - q0)
        mixed = mixed / np.linalg.norm(mixed)
        return _quat_to_matrix(mixed)
    theta = float(np.arccos(dot))
    sine = float(np.sin(theta))
    mixed = (np.sin((1.0 - alpha) * theta) * q0 + np.sin(alpha * theta) * q1) / sine
    return _quat_to_matrix(mixed)


def interpolate_pose(start: np.ndarray, end: np.ndarray, alpha: float) -> np.ndarray:
    start = _as_matrix4(start, "start")
    end = _as_matrix4(end, "end")
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = (1.0 - alpha) * start[:3, 3] + alpha * end[:3, 3]
    out[:3, :3] = slerp_rotation(start[:3, :3], end[:3, :3], alpha)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return payload


@dataclass
class SafetyConfig:
    dry_run: bool = DEFAULT_DRY_RUN
    execute: bool = DEFAULT_EXECUTE
    speed_scale: float = DEFAULT_SPEED_SCALE
    workspace_min_m: np.ndarray = field(default_factory=lambda: np.array([-0.80, -0.80, 0.03]))
    workspace_max_m: np.ndarray = field(default_factory=lambda: np.array([0.80, 0.80, 1.20]))
    table_z_m: float = 0.0
    table_margin_m: float = DEFAULT_TABLE_MARGIN_M
    max_step_m: float = DEFAULT_MAX_STEP_M
    max_step_deg: float = DEFAULT_MAX_STEP_DEG
    min_tcp_distance_m: float = DEFAULT_MIN_TCP_DISTANCE_M
    max_tracking_error_m: float = DEFAULT_MAX_TRACKING_ERROR_M
    watchdog_timeout_s: float = DEFAULT_WATCHDOG_S
    max_displacement_m: float = DEFAULT_MAX_DISPLACEMENT_M
    max_joint_step_deg: float = DEFAULT_MAX_JOINT_STEP_DEG
    max_joint_velocity_deg_s: float = DEFAULT_MAX_JOINT_VELOCITY_DEG_S
    enable_workspace_check: bool = True
    enable_inter_arm_distance_check: bool = True
    enable_table_check: bool = True
    startup_interp: bool = True
    T_world_left_base: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    T_world_right_base: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))

    calibration_status: str = "uncalibrated"

    def __post_init__(self) -> None:
        if self.calibration_status not in ("uncalibrated", "simulated"):
            raise ValueError("field calibration requires a verified measurement receipt")
        self.dry_run = _require_strict_bool(self.dry_run, "dry_run")
        self.execute = _require_strict_bool(self.execute, "execute")
        self.enable_workspace_check = _require_strict_bool(
            self.enable_workspace_check, "enable_workspace_check"
        )
        self.enable_inter_arm_distance_check = _require_strict_bool(
            self.enable_inter_arm_distance_check, "enable_inter_arm_distance_check"
        )
        self.enable_table_check = _require_strict_bool(self.enable_table_check, "enable_table_check")
        self.startup_interp = _require_strict_bool(self.startup_interp, "startup_interp")

        self.speed_scale = _require_finite_float(self.speed_scale, "speed_scale")
        self.table_z_m = _require_finite_float(self.table_z_m, "table_z_m")
        self.table_margin_m = _require_finite_float(self.table_margin_m, "table_margin_m")
        self.max_step_m = _require_finite_float(self.max_step_m, "max_step_m")
        self.max_step_deg = _require_finite_float(self.max_step_deg, "max_step_deg")
        self.min_tcp_distance_m = _require_finite_float(self.min_tcp_distance_m, "min_tcp_distance_m")
        self.max_tracking_error_m = _require_finite_float(self.max_tracking_error_m, "max_tracking_error_m")
        self.watchdog_timeout_s = _require_finite_float(self.watchdog_timeout_s, "watchdog_timeout_s")
        self.max_displacement_m = _require_finite_float(self.max_displacement_m, "max_displacement_m")
        self.max_joint_step_deg = _require_finite_float(self.max_joint_step_deg, "max_joint_step_deg")
        self.max_joint_velocity_deg_s = _require_finite_float(
            self.max_joint_velocity_deg_s, "max_joint_velocity_deg_s"
        )

        self.workspace_min_m = require_finite(_as_vec3(self.workspace_min_m, "workspace_min_m"), "workspace_min_m")
        self.workspace_max_m = require_finite(_as_vec3(self.workspace_max_m, "workspace_max_m"), "workspace_max_m")
        if np.any(self.workspace_min_m >= self.workspace_max_m):
            raise ValueError("workspace_min_m must be strictly less than workspace_max_m on every axis")
        self.T_world_left_base = transform(self.T_world_left_base)
        self.T_world_right_base = transform(self.T_world_right_base)
        if not self.enable_workspace_check:
            raise ValueError("enable_workspace_check must stay True")
        if not self.enable_inter_arm_distance_check:
            raise ValueError("enable_inter_arm_distance_check must stay True")
        if not self.enable_table_check:
            raise ValueError("enable_table_check must stay True")
        if self.min_tcp_distance_m < DEFAULT_MIN_TCP_DISTANCE_M:
            raise ValueError(f"min_tcp_distance_m must be >= {DEFAULT_MIN_TCP_DISTANCE_M}")
        if self.table_margin_m < 0.0:
            raise ValueError("table_margin_m must be >= 0")
        for positive_name in (
            "max_step_m",
            "max_step_deg",
            "max_tracking_error_m",
            "watchdog_timeout_s",
            "max_displacement_m",
            "max_joint_step_deg",
            "max_joint_velocity_deg_s",
        ):
            if getattr(self, positive_name) <= 0.0:
                raise ValueError(f"{positive_name} must be > 0")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SafetyConfig":
        known = {item.name for item in cls.__dataclass_fields__.values()}
        kwargs = {key: data[key] for key in known if key in data}
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SafetyConfig":
        return cls.from_mapping(load_yaml(path))

    @property
    def table_limit_z_m(self) -> float:
        return float(self.table_z_m) + float(self.table_margin_m)

    @property
    def can_dispatch(self) -> bool:
        return (not self.dry_run) and bool(self.execute)


class SafetyGates:
    """Five hard gates. Over-limit commands are rejected, never clamped onward."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()
        self._validate_speed_scale(self.config.speed_scale)
        self.held = False
        self.estopped = False
        self.hold_left: np.ndarray | None = None
        self.hold_right: np.ndarray | None = None

    @staticmethod
    def _validate_speed_scale(speed_scale: float) -> float:
        value = float(speed_scale)
        if not (0.0 < value <= 1.0):
            raise SafetyGateError("gate2", f"speed_scale must be in (0, 1], got {speed_scale}")
        return value

    def authorize_dispatch(self) -> None:
        """Gate 1: dry_run defaults True; execute defaults False."""
        if self.estopped:
            raise SafetyGateError("gate5", "estop is latched; recover and re-anchor before dispatch")
        if self.config.dry_run or not self.config.execute:
            raise SafetyGateError(
                "gate1",
                "dispatch blocked: dry_run defaults True and execute defaults False",
            )

    def scaled_step_limits(self) -> tuple[float, float]:
        scale = self._validate_speed_scale(self.config.speed_scale)
        return self.config.max_step_m * scale, self.config.max_step_deg * scale

    def check_finite_pair(self, left: np.ndarray, right: np.ndarray) -> None:
        _as_matrix4(left, "left")
        _as_matrix4(right, "right")

    def check_workspace(self, left: np.ndarray, right: np.ndarray) -> None:
        """Gate 3: AABB plus table z >= table_z + margin."""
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
        """Gate 2: per-step translation / rotation after speed_scale."""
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
                    "gate2",
                    f"{name} translation step {delta_m:.4f} m > {max_step_m:.4f} m",
                )
            if delta_deg > max_step_deg + 1e-9:
                raise SafetyGateError(
                    "gate2",
                    f"{name} rotation step {delta_deg:.2f} deg > {max_step_deg:.2f} deg",
                )

    def check_inter_arm(self, left: np.ndarray, right: np.ndarray) -> None:
        """Gate 4: TCP distance must stay >= 0.18 m."""
        left_m = _as_matrix4(left, "left")
        right_m = _as_matrix4(right, "right")
        distance = float(np.linalg.norm(left_m[:3, 3] - right_m[:3, 3]))
        if distance < self.config.min_tcp_distance_m:
            raise SafetyGateError(
                "gate4",
                f"inter-arm TCP distance {distance:.4f} m < {self.config.min_tcp_distance_m:.4f} m",
            )

    def check_watchdog(self, last_feedback_s: float, now_s: float) -> None:
        """Gate 5: stale feedback OR negative age (future timestamp / clock-domain mixup)."""
        if isinstance(last_feedback_s, bool) or isinstance(now_s, bool):
            raise SafetyGateError("gate5", "watchdog timestamps must be numeric, not bool")
        age = float(now_s) - float(last_feedback_s)
        if not np.isfinite(age):
            raise SafetyGateError("gate5", "watchdog timestamps are not finite")
        if age < -1e-6:
            raise SafetyGateError(
                "gate5",
                f"future feedback timestamp rejected (age {age * 1000:.1f} ms < 0); check clock domain",
            )
        if age > self.config.watchdog_timeout_s:
            raise SafetyGateError(
                "gate5",
                f"feedback age {age * 1000:.1f} ms > {self.config.watchdog_timeout_s * 1000:.1f} ms",
            )

    def check_joint_step(
        self,
        q_prev_rad: np.ndarray,
        q_next_rad: np.ndarray,
        dt_s: float,
        *,
        arm: str = "arm",
    ) -> None:
        """Enforce post-IK joint step (<=5 deg native limit) and joint velocity limits."""
        prev = require_finite(np.asarray(q_prev_rad, dtype=np.float64).reshape(-1), f"{arm}_q_prev")
        nxt = require_finite(np.asarray(q_next_rad, dtype=np.float64).reshape(-1), f"{arm}_q_next")
        if prev.shape != nxt.shape or prev.size == 0:
            raise SafetyGateError("gate2", f"{arm} joint vector shape mismatch: {prev.shape} vs {nxt.shape}")
        if isinstance(dt_s, bool) or not np.isfinite(float(dt_s)) or float(dt_s) <= 0.0:
            raise SafetyGateError("gate2", f"{arm} dt_s must be positive finite, got {dt_s!r}")
        step_deg = np.degrees(np.abs(nxt - prev))
        max_step = float(step_deg.max())
        if max_step > self.config.max_joint_step_deg + 1e-9:
            joint_idx = int(step_deg.argmax())
            raise SafetyGateError(
                "gate2",
                f"{arm} joint[{joint_idx}] step {max_step:.2f} deg > {self.config.max_joint_step_deg:.2f} deg",
            )
        max_vel = max_step / float(dt_s)
        if max_vel > self.config.max_joint_velocity_deg_s + 1e-6:
            joint_idx = int(step_deg.argmax())
            raise SafetyGateError(
                "gate2",
                f"{arm} joint[{joint_idx}] velocity {max_vel:.1f} deg/s > {self.config.max_joint_velocity_deg_s:.1f} deg/s",
            )

    def check_displacement_from_home(
        self,
        home_left: np.ndarray,
        home_right: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
    ) -> None:
        for name, home, pose in (("left", home_left, left), ("right", home_right, right)):
            distance = float(np.linalg.norm(_as_matrix4(pose, name)[:3, 3] - _as_matrix4(home, f"home_{name}")[:3, 3]))
            if distance > self.config.max_displacement_m:
                raise SafetyGateError(
                    "gate2",
                    f"{name} displacement {distance:.4f} m > {self.config.max_displacement_m:.4f} m",
                )

    def startup_interpolate(
        self,
        current_left: np.ndarray,
        current_right: np.ndarray,
        target_left: np.ndarray,
        target_right: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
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

    def hold_safe_pose(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.held = True
        self.hold_left = _as_matrix4(left, "hold_left").copy()
        self.hold_right = _as_matrix4(right, "hold_right").copy()
        return self.hold_left, self.hold_right

    def estop(self) -> None:
        self.estopped = True
        self.held = True

    def sdk_to_world(self, side: str, pose_sdk: np.ndarray) -> np.ndarray:
        extrinsic = arm_base(side, self.config.T_world_left_base, self.config.T_world_right_base)
        return transform(extrinsic) @ transform(_as_matrix4(pose_sdk, f"{side}_sdk"))

    def world_to_sdk(self, side: str, pose_world: np.ndarray) -> np.ndarray:
        extrinsic = arm_base(side, self.config.T_world_left_base, self.config.T_world_right_base)
        return to_base(extrinsic, pose_world)

    def check_tracking_error(
        self,
        measured_left_w: np.ndarray,
        measured_right_w: np.ndarray,
        commanded_left_w: np.ndarray,
        commanded_right_w: np.ndarray,
    ) -> None:
        for name, meas, cmd in (
            ("left", measured_left_w, commanded_left_w),
            ("right", measured_right_w, commanded_right_w),
        ):
            err = float(np.linalg.norm(_as_matrix4(meas, f"meas_{name}")[:3, 3] - _as_matrix4(cmd, f"cmd_{name}")[:3, 3]))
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
        self.check_finite_pair(next_left, next_right)
        self.check_watchdog(last_feedback_s, now_s)
        self.check_workspace(next_left, next_right)
        self.check_step(previous_left, previous_right, next_left, next_right)
        self.check_inter_arm(next_left, next_right)
