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
from typing import Any, Mapping, Sequence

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": self.targets,
            "measured": self.measured,
            "max_lift_err_m": self.max_lift_err_m,
            "max_rotary_err_deg": self.max_rotary_err_deg,
            "active_arm_publishers": list(self.active_arm_publishers),
            "ros_control_released": self.ros_control_released,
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
) -> BodyLockReceipt:
    if not ros_control_released:
        raise BodyLockError("ROS set_input(0) / release must complete before handing off to libpytianji")
    assert_no_dual_master(active_arm_publishers)
    measured = extract_body_joints_by_name(measured_names, measured_positions)
    lift_err = abs(measured["lift"] - float(targets["lift"]))
    if lift_err > MAX_LIFT_ERROR_M + 1e-12:
        raise BodyLockError(f"lift lock error {lift_err * 1000:.2f} mm > {MAX_LIFT_ERROR_M * 1000:.2f} mm")
    rotary_errs = [
        abs(measured[name] - float(targets[name]))
        for name in BODY_JOINT_NAMES
        if name != "lift"
    ]
    max_rot_rad = max(rotary_errs, default=0.0)
    if max_rot_rad > MAX_ROTARY_ERROR_RAD + 1e-12:
        raise BodyLockError(
            f"rotary body lock error {np.degrees(max_rot_rad):.3f} deg > {np.degrees(MAX_ROTARY_ERROR_RAD):.3f} deg"
        )
    receipt = BodyLockReceipt(
        targets={k: float(targets[k]) for k in BODY_JOINT_NAMES},
        measured=measured,
        max_lift_err_m=lift_err,
        max_rotary_err_deg=float(np.degrees(max_rot_rad)),
        active_arm_publishers=tuple(),
        ros_control_released=True,
    )
    if receipt_path is not None:
        path = Path(receipt_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt.to_dict(), indent=2) + "\n", encoding="utf-8")
    return receipt
