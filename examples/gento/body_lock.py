"""One-shot Gento body-lock helper (Opus Section 2: lift / waist / head only).

Rules:
- Read body joints strictly by ``joint_state.name`` (never positional index).
- Move slowly: lift <= 0.02 m/s, rotary joints <= 0.10 rad/s.
- Verify settled error: lift <= 2 mm, rotary <= 0.5 deg.
- Verify ZERO active ROS arm command publishers before handing off to ``libpytianji``.
- Emit a JSON receipt so ``replay.py`` / ``main.py`` can assert body lock before moving arms.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import uuid

import numpy as np

BODY_JOINT_NAMES: tuple[str, ...] = (
    "lift",
    "waist_pitch",
    "waist_yaw",
    "head_yaw",
    "head_pitch",
)
MAX_LIFT_SPEED_M_S = 0.02
MAX_ROTARY_SPEED_RAD_S = 0.10
MAX_LIFT_ERROR_M = 0.002
MAX_ROTARY_ERROR_RAD = float(np.deg2rad(0.5))
DEFAULT_MAX_RECEIPT_AGE_S = 3600.0
MAX_CLOCK_FUTURE_SKEW_S = 5.0


def _require_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise BodyLockError(f"{name} must be a strict bool, got {type(value).__name__}: {value!r}")
    return value


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise BodyLockError(f"{name} must be a finite number, got {type(value).__name__}: {value!r}")
    fval = float(value)
    if not np.isfinite(fval):
        raise BodyLockError(f"{name} must be finite, got {value!r}")
    return fval


class BodyLockError(RuntimeError):
    """Raised when body lock verification or dual-master isolation fails."""


@dataclass(frozen=True)
class BodyLockReceipt:
    targets: dict[str, float]
    measured: dict[str, float]
    max_lift_err_m: float
    max_rotary_err_deg: float
    active_arm_publishers: tuple[str, ...]
    ros_control_released: bool
    timestamp_s: float
    session_id: str
    controller_owner: str = "libpytianji"

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": self.targets,
            "measured": self.measured,
            "max_lift_err_m": self.max_lift_err_m,
            "max_rotary_err_deg": self.max_rotary_err_deg,
            "active_arm_publishers": list(self.active_arm_publishers),
            "ros_control_released": self.ros_control_released,
            "timestamp_s": self.timestamp_s,
            "session_id": self.session_id,
            "controller_owner": self.controller_owner,
        }


def extract_body_joints_by_name(
    names: Sequence[str],
    positions: Sequence[float],
    required: Sequence[str] = BODY_JOINT_NAMES,
) -> dict[str, float]:
    if len(names) != len(positions):
        raise BodyLockError(f"joint_state names/positions length mismatch: {len(names)} vs {len(positions)}")
    by_name = {str(n): float(p) for n, p in zip(names, positions)}
    missing = [j for j in required if j not in by_name]
    if missing:
        raise BodyLockError(f"joint_state missing required body joint names: {missing}")
    out = {j: by_name[j] for j in required}
    if not all(np.isfinite(v) for v in out.values()):
        raise BodyLockError("non-finite body joint reading")
    return out


def plan_slow_body_trajectory(
    start: Mapping[str, float],
    target: Mapping[str, float],
    *,
    rate_hz: float = 50.0,
) -> list[dict[str, float]]:
    if rate_hz <= 0.0:
        raise ValueError("rate_hz must be positive")
    durations = []
    for name in BODY_JOINT_NAMES:
        delta = abs(float(target[name]) - float(start[name]))
        speed = MAX_LIFT_SPEED_M_S if name == "lift" else MAX_ROTARY_SPEED_RAD_S
        durations.append(delta / speed)
    total_s = max(durations, default=0.0)
    steps = max(1, int(np.ceil(total_s * rate_hz)))
    traj: list[dict[str, float]] = []
    for i in range(1, steps + 1):
        alpha = i / steps
        traj.append(
            {
                name: (1.0 - alpha) * float(start[name]) + alpha * float(target[name])
                for name in BODY_JOINT_NAMES
            }
        )
    return traj


def assert_no_dual_master(arm_publishers: Sequence[str]) -> None:
    """Block libpytianji startup if any ROS /tj arm command publisher is still alive."""
    active = tuple(str(p) for p in arm_publishers if str(p).strip())
    if active:
        raise BodyLockError(
            f"DUAL-MASTER CONFLICT: ROS arm publishers still active {active}; "
            "release ROS arm control before starting libpytianji."
        )


def verify_and_write_receipt(
    targets: Mapping[str, float],
    measured_names: Sequence[str],
    measured_positions: Sequence[float],
    *,
    active_arm_publishers: Sequence[str] = (),
    ros_control_released: bool = True,
    receipt_path: Path | str | None = None,
    timestamp_s: float | None = None,
    session_id: str | None = None,
    controller_owner: str = "libpytianji",
) -> BodyLockReceipt:
    if not _require_strict_bool(ros_control_released, "ros_control_released"):
        raise BodyLockError("ROS set_input(0) / release must complete before handing off to libpytianji")
    if isinstance(active_arm_publishers, (str, bytes)) or not isinstance(active_arm_publishers, Sequence):
        raise BodyLockError("active_arm_publishers must be a sequence of publisher names")
    assert_no_dual_master(active_arm_publishers)
    measured = extract_body_joints_by_name(measured_names, measured_positions)
    lift_err = abs(measured["lift"] - _require_finite_number(targets["lift"], "targets.lift"))
    if lift_err > MAX_LIFT_ERROR_M + 1e-12:
        raise BodyLockError(f"lift lock error {lift_err * 1000:.2f} mm > {MAX_LIFT_ERROR_M * 1000:.2f} mm")
    rotary_errs = [
        abs(measured[name] - _require_finite_number(targets[name], f"targets.{name}"))
        for name in BODY_JOINT_NAMES
        if name != "lift"
    ]
    max_rot_rad = max(rotary_errs, default=0.0)
    if max_rot_rad > MAX_ROTARY_ERROR_RAD + 1e-12:
        raise BodyLockError(
            f"rotary body lock error {np.degrees(max_rot_rad):.3f} deg > {np.degrees(MAX_ROTARY_ERROR_RAD):.3f} deg"
        )
    ts = time.time() if timestamp_s is None else _require_finite_number(timestamp_s, "timestamp_s")
    sid = uuid.uuid4().hex[:16] if session_id is None else str(session_id).strip()
    if not sid:
        raise BodyLockError("session_id must be a non-empty string")
    owner = str(controller_owner).strip()
    if not owner:
        raise BodyLockError("controller_owner must be a non-empty string")
    receipt = BodyLockReceipt(
        targets={k: float(targets[k]) for k in BODY_JOINT_NAMES},
        measured=measured,
        max_lift_err_m=lift_err,
        max_rotary_err_deg=float(np.degrees(max_rot_rad)),
        active_arm_publishers=tuple(),
        ros_control_released=True,
        timestamp_s=ts,
        session_id=sid,
        controller_owner=owner,
    )
    if receipt_path is not None:
        path = Path(receipt_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt.to_dict(), indent=2) + "\n", encoding="utf-8")
    return receipt


def verify_body_lock_receipt(
    receipt: BodyLockReceipt | Mapping[str, Any] | Path | str,
    *,
    max_age_s: float | None = DEFAULT_MAX_RECEIPT_AGE_S,
    now_s: float | None = None,
    expected_targets: Mapping[str, float] | None = None,
    expected_session_id: str | None = None,
    expected_controller_owner: str = "libpytianji",
) -> dict[str, Any]:
    """Validate an existing body-lock receipt strictly before authorizing arm dispatch."""
    if isinstance(receipt, BodyLockReceipt):
        data: dict[str, Any] = receipt.to_dict()
    elif isinstance(receipt, (str, Path)):
        path = Path(receipt)
        if not path.is_file():
            raise BodyLockError(f"body lock receipt not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise BodyLockError(f"body lock receipt must be a JSON object: {path}")
        data = raw
    elif isinstance(receipt, Mapping):
        data = dict(receipt)
    else:
        raise BodyLockError(f"unsupported body lock receipt type: {type(receipt).__name__}")

    if "ros_control_released" not in data:
        raise BodyLockError("body lock receipt missing required field 'ros_control_released'")
    if not _require_strict_bool(data["ros_control_released"], "ros_control_released"):
        raise BodyLockError("body lock receipt reports ros_control_released != True")

    if "active_arm_publishers" not in data:
        raise BodyLockError("body lock receipt missing required field 'active_arm_publishers'")
    pubs = data["active_arm_publishers"]
    if isinstance(pubs, (str, bytes)) or not isinstance(pubs, (list, tuple)):
        raise BodyLockError(
            f"body lock receipt 'active_arm_publishers' must be a list/tuple, got {type(pubs).__name__}"
        )
    assert_no_dual_master(pubs)

    if "timestamp_s" not in data:
        raise BodyLockError("body lock receipt missing required field 'timestamp_s'")
    ts = _require_finite_number(data["timestamp_s"], "timestamp_s")
    if max_age_s is not None:
        max_age = _require_finite_number(max_age_s, "max_age_s")
        if max_age <= 0.0:
            raise BodyLockError(f"max_age_s must be positive, got {max_age}")
        ref_now = time.time() if now_s is None else _require_finite_number(now_s, "now_s")
        age = ref_now - ts
        if age < -MAX_CLOCK_FUTURE_SKEW_S:
            raise BodyLockError(f"body lock receipt timestamp is in the future (age={age:.2f} s)")
        if age > max_age:
            raise BodyLockError(f"body lock receipt is stale (age={age:.1f} s > {max_age:.1f} s)")

    if "session_id" not in data or not isinstance(data["session_id"], str) or not data["session_id"].strip():
        raise BodyLockError("body lock receipt missing non-empty string 'session_id'")
    if expected_session_id is not None and data["session_id"] != expected_session_id:
        raise BodyLockError(
            f"body lock receipt session_id {data['session_id']!r} != expected {expected_session_id!r}"
        )

    owner = data.get("controller_owner")
    if not isinstance(owner, str) or not owner.strip():
        raise BodyLockError("body lock receipt missing non-empty string 'controller_owner'")
    if expected_controller_owner and owner != expected_controller_owner:
        raise BodyLockError(
            f"body lock receipt controller_owner {owner!r} != expected {expected_controller_owner!r}"
        )

    targets = data.get("targets")
    measured = data.get("measured")
    if not isinstance(targets, Mapping) or not isinstance(measured, Mapping):
        raise BodyLockError("body lock receipt missing 'targets' or 'measured' mappings")
    parsed_targets: dict[str, float] = {}
    parsed_measured: dict[str, float] = {}
    for name in BODY_JOINT_NAMES:
        if name not in targets or name not in measured:
            raise BodyLockError(f"body lock receipt missing joint {name!r}")
        parsed_targets[name] = _require_finite_number(targets[name], f"targets.{name}")
        parsed_measured[name] = _require_finite_number(measured[name], f"measured.{name}")

    if expected_targets is not None:
        for name in BODY_JOINT_NAMES:
            if name not in expected_targets:
                raise BodyLockError(f"expected_targets missing joint {name!r}")
            exp_val = _require_finite_number(expected_targets[name], f"expected_targets.{name}")
            tol = MAX_LIFT_ERROR_M if name == "lift" else MAX_ROTARY_ERROR_RAD
            if abs(parsed_targets[name] - exp_val) > tol + 1e-12:
                raise BodyLockError(
                    f"body lock receipt target {name}={parsed_targets[name]:.4f} "
                    f"does not match approved pose {exp_val:.4f}"
                )

    lift_err = abs(parsed_measured["lift"] - parsed_targets["lift"])
    if lift_err > MAX_LIFT_ERROR_M + 1e-12:
        raise BodyLockError(f"body lock receipt lift error {lift_err * 1000:.2f} mm > {MAX_LIFT_ERROR_M * 1000:.2f} mm")
    max_rot_rad = max(
        abs(parsed_measured[name] - parsed_targets[name])
        for name in BODY_JOINT_NAMES
        if name != "lift"
    )
    if max_rot_rad > MAX_ROTARY_ERROR_RAD + 1e-12:
        raise BodyLockError(
            f"body lock receipt rotary error {np.degrees(max_rot_rad):.3f} deg > {np.degrees(MAX_ROTARY_ERROR_RAD):.3f} deg"
        )
    return data
