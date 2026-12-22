"""Thin N0-toolkit wrapper around canonical ``examples/gento/safety_gates.py``.

Shares all World-frame transforms, geometry, SLERP, workspace, watchdog, and tracking
error gates with ``examples/gento/safety_gates.py`` while preserving the tighter
N0-toolkit defaults (15 mm / 8 deg step, 15 mm minimum table margin, 150 ms watchdog).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np

_GENTO_DIR = str(Path(__file__).resolve().parent.parent)
if _GENTO_DIR not in sys.path:
    sys.path.insert(0, _GENTO_DIR)

from safety_gates import (  # noqa: E402,F401
    DEFAULT_MAX_IMAGE_OBS_AGE_S,
    DEFAULT_MAX_TCP_OBS_AGE_S,
    DEFAULT_MAX_TRACKING_ERROR_M,
    DEFAULT_MIN_TCP_DISTANCE_M,
    DEFAULT_SPEED_SCALE,
    DEFAULT_TABLE_MARGIN_M,
    TABLE_MARGIN_M,
    SafetyConfig as _CanonicalSafetyConfig,
    SafetyGateError,
    SafetyGates as _CanonicalSafetyGates,
    _as_matrix4,
    _as_vec3,
    interpolate_pose,
    rotation_step_deg,
    slerp_rotation,
)

DEFAULT_MAX_STEP_M = 0.015
DEFAULT_MAX_STEP_DEG = 8.0
DEFAULT_WATCHDOG_S = 0.150


@dataclass
class SafetyConfig(_CanonicalSafetyConfig):
    workspace_min_m: np.ndarray = field(default_factory=lambda: np.array([-0.80, -0.80, TABLE_MARGIN_M]))
    table_margin_m: float = TABLE_MARGIN_M
    max_step_m: float = DEFAULT_MAX_STEP_M
    max_step_deg: float = DEFAULT_MAX_STEP_DEG
    watchdog_timeout_s: float = DEFAULT_WATCHDOG_S

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.table_margin_m < TABLE_MARGIN_M:
            raise ValueError(f"table_margin_m must be >= {TABLE_MARGIN_M}")


class SafetyGates(_CanonicalSafetyGates):
    """N0-toolkit SafetyGates profile backed by canonical ``safety_gates.SafetyGates``."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        super().__init__(config or SafetyConfig())

    def check_step(
        self,
        previous_left: np.ndarray,
        previous_right: np.ndarray,
        next_left: np.ndarray,
        next_right: np.ndarray,
    ) -> None:
        try:
            super().check_step(previous_left, previous_right, next_left, next_right)
        except SafetyGateError as err:
            raise SafetyGateError("gate4", str(err).split(": ", 1)[-1]) from err
        self.check_inter_arm(next_left, next_right)
