"""Gento 离线 Replay（N0 工具包入口）：复用 ``examples/gento/{tianji_frames,safety_gates,replay}.py``。"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

_GENTO_DIR = str(Path(__file__).resolve().parent.parent)
if _GENTO_DIR not in sys.path:
    sys.path.insert(0, _GENTO_DIR)

from gento_safety_gates import (  # noqa: E402
    SafetyConfig,
    SafetyGateError,
    SafetyGates,
    interpolate_pose,
    rotation_step_deg,
)
from replay import (  # noqa: E402,F401
    MockTianjiBackend,
    TianjiBackend,
    TianjiState,
    vector20_from_state,
)
from replay_agent import TianjiReplayAgent
from task_geometry import RetargetConfig
from safety_gates import load_yaml  # noqa: E402
from tianji_frames import (  # noqa: E402,F401
    arm_base, to_base, transform,
    HAND_DIM,
    LEFT_TCP,
    RIGHT_TCP,
    heading as heading_from_rotation,
    matrix_to_pink_pose,
    matrix_to_pose9,
    matrix_to_tool_kine,
    pink_pose_to_matrix,
    pose9_to_matrix,
    rot_z,
    tool_kine_to_matrix,
)

# Hengdong 文档中的 461 mm 肩距只作对照，本模块永不用于缩放。


def _matrix_from_yaml(value: Any, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be 4x4 row-major metres, got {matrix.shape}")
    return transform(matrix)


class GentoUmiFrameBridge:
    """官方 1:1 刚体平移 + 相对姿态锚定。禁止尺度缩放与 6-DoF 头求逆。"""

    def __init__(self, yaw_rad: float = 0.0) -> None:
        self.yaw_rad = float(yaw_rad)

    @staticmethod
    def reject_hengdong_scale(scale: float) -> None:
        if abs(float(scale) - 1.0) > 1e-12:
            raise ValueError("Hengdong scale is forbidden; UMI-to-Gento translation is 1:1")

    @staticmethod
    def reject_head_se3_inverse(use_head_inverse: bool) -> None:
        if use_head_inverse:
            raise ValueError("inv(T_head0) is forbidden; only pure yaw Rz(-heading) is allowed")

    def yaw_from_head_pose9(self, head_pose9: np.ndarray) -> float:
        rotation = pose9_to_matrix(np.asarray(head_pose9, dtype=np.float64))[:3, :3]
        return heading_from_rotation(rotation)

    def map_pose(
        self,
        umi_pose: np.ndarray,
        umi_anchor: np.ndarray,
        home: np.ndarray,
        yaw_rad: float | None = None,
    ) -> np.ndarray:
        yaw = self.yaw_rad if yaw_rad is None else float(yaw_rad)
        umi = umi_pose if umi_pose.shape == (4, 4) else pose9_to_matrix(umi_pose)
        anchor = umi_anchor if umi_anchor.shape == (4, 4) else pose9_to_matrix(umi_anchor)
        home_m = home if np.asarray(home).shape == (4, 4) else pose9_to_matrix(home)
        rz = rot_z(-yaw)
        mapped = np.eye(4, dtype=np.float64)
        mapped[:3, 3] = home_m[:3, 3] + (umi[:3, 3] - anchor[:3, 3]) @ rz.T
        mapped[:3, :3] = (rz @ umi[:3, :3] @ anchor[:3, :3].T @ rz.T) @ home_m[:3, :3]
        return mapped

    def map_vector20(
        self,
        vector20: np.ndarray,
        left_anchor: np.ndarray,
        right_anchor: np.ndarray,
        left_home: np.ndarray,
        right_home: np.ndarray,
        yaw_rad: float | None = None,
    ) -> np.ndarray:
        vector = np.asarray(vector20, dtype=np.float64).reshape(-1)
        if vector.shape[0] < HAND_DIM:
            raise ValueError(f"Expected at least 20D, got {vector.shape}")
        out = vector[:HAND_DIM].copy()
        out[LEFT_TCP] = matrix_to_pose9(self.map_pose(vector[LEFT_TCP], left_anchor, left_home, yaw_rad))
        out[RIGHT_TCP] = matrix_to_pose9(self.map_pose(vector[RIGHT_TCP], right_anchor, right_home, yaw_rad))
        return out


class LibpytianjiAdapter(TianjiBackend):
    """官方 libpytianji 适配器。单位与外参只从 YAML 读取。本骨架默认拒绝真机连接。"""

    def __init__(self, yaml_path: str | Path, *, allow_hardware: bool = False) -> None:
        self.yaml_path = Path(yaml_path)
        self.config = load_yaml(self.yaml_path)
        self.allow_hardware = bool(allow_hardware)
        self.left_tool_kine = np.asarray(self._require("left_tool_kine"), dtype=np.float64)
        self.right_tool_kine = np.asarray(self._require("right_tool_kine"), dtype=np.float64)
        if self.left_tool_kine.shape != (6,) or self.right_tool_kine.shape != (6,):
            raise ValueError("left/right_tool_kine must be PinkToolKine length 6 (mm, deg)")
        self.T_world_left_base = _matrix_from_yaml(self._require("T_world_left_base"), "T_world_left_base")
        self.T_world_right_base = _matrix_from_yaml(self._require("T_world_right_base"), "T_world_right_base")
        self.left_tool_matrix = tool_kine_to_matrix(self.left_tool_kine)
        self.right_tool_matrix = tool_kine_to_matrix(self.right_tool_kine)
        # Opus Section 4 P0: libpytianji's built-in inter-arm/workspace checks compare arm-local SDK
        # frames directly (physically invalid). Keep them False; enforce all gates in World frame W.
        self.libpytianji_enable_inter_arm_distance_check = False
        self.libpytianji_enable_workspace_check = False
        self._controller = None

    def _require(self, key: str) -> Any:
        if key not in self.config:
            raise KeyError(f"{self.yaml_path} missing required key {key}")
        return self.config[key]

    def world_from_base(self, side: str, base_pose: np.ndarray) -> np.ndarray:
        extrinsic = arm_base(side, self.T_world_left_base, self.T_world_right_base)
        return transform(extrinsic) @ transform(base_pose)

    def base_from_world(self, side: str, world_pose: np.ndarray) -> np.ndarray:
        extrinsic = arm_base(side, self.T_world_left_base, self.T_world_right_base)
        return to_base(extrinsic, world_pose)

    def to_pink_pose(self, matrix_m: np.ndarray) -> np.ndarray:
        return matrix_to_pink_pose(matrix_m)

    def connect(self) -> None:
        if not self.allow_hardware:
            raise RuntimeError(
                "LibpytianjiAdapter hardware connect is disabled in this offline toolkit; "
                "use MockTianjiBackend"
            )
        try:
            import libpytianji  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError("libpytianji is not installed") from error
        raise RuntimeError(
            f"live NativeTianjiController start is out of scope ({libpytianji.API_VERSION})"
        )

    def get_state(self) -> TianjiState:
        raise RuntimeError("LibpytianjiAdapter is offline-only in this toolkit")

    def submit_cartesian(self, left_tcp: np.ndarray, right_tcp: np.ndarray) -> None:
        raise RuntimeError("LibpytianjiAdapter is offline-only in this toolkit")

    def hold(self) -> None:
        raise RuntimeError("LibpytianjiAdapter is offline-only in this toolkit")

    def estop(self) -> None:
        raise RuntimeError("LibpytianjiAdapter is offline-only in this toolkit")

    def disconnect(self) -> None:
        self._controller = None


def resample_poses(poses: np.ndarray, speed_scale: float) -> np.ndarray:
    if not 0.0 < float(speed_scale) <= 1.0:
        raise SafetyGateError("gate2", f"speed_scale must be in (0, 1], got {speed_scale}")
    poses = np.asarray(poses, dtype=np.float64)
    if speed_scale == 1.0 or len(poses) < 2:
        return poses.copy()
    last = len(poses) - 1
    source_times = np.arange(len(poses), dtype=np.float64)
    times = np.arange(1, int(np.floor(last / speed_scale)) + 1) * speed_scale
    if not len(times) or times[-1] < last:
        times = np.append(times, last)
    out = np.stack([np.interp(times, source_times, poses[:, dim]) for dim in range(poses.shape[1])], axis=-1)
    for tcp in (LEFT_TCP, RIGHT_TCP):
        from scipy.spatial.transform import Rotation, Slerp

        matrices = pose9_to_matrix(poses[:, tcp])
        rotations = Rotation.from_matrix(matrices[:, :3, :3])
        slerp_matrices = Slerp(source_times, rotations)(times).as_matrix()
        out[:, tcp.start + 3 : tcp.start + 6] = slerp_matrices[:, :, 0]
        out[:, tcp.start + 6 : tcp.start + 9] = slerp_matrices[:, :, 1]
    return out


class GentoReplay:
    def __init__(
        self,
        backend: TianjiBackend,
        gates: SafetyGates,
        bridge: GentoUmiFrameBridge | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        fps: float = 30.0,
        task: RetargetConfig | None = None,
    ) -> None:
        self.task = task
        self.backend = backend
        self.gates = gates
        self.bridge = bridge or GentoUmiFrameBridge()
        self.clock = clock or time.monotonic
        self.sleep_fn = (time.sleep if clock is None else None) if sleep_fn is None else sleep_fn
        self.fps = float(fps)
        if self.fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}")

    def build_plan(
        self,
        episode20: np.ndarray,
        home20: np.ndarray,
        *,
        yaw_rad: float = 0.0,
        head_pose0: np.ndarray | None = None,
        use_head_inverse: bool = False,
        scale: float = 1.0,
    ) -> np.ndarray:
        self.bridge.reject_hengdong_scale(scale)
        self.bridge.reject_head_se3_inverse(use_head_inverse)
        episode = np.asarray(episode20, dtype=np.float64)
        home = np.asarray(home20, dtype=np.float64).reshape(-1)
        if episode.ndim != 2 or episode.shape[1] < HAND_DIM:
            raise ValueError(f"episode must be [T, >=20], got {episode.shape}")
        if home.shape[0] < HAND_DIM:
            raise ValueError(f"home must be 20D, got {home.shape}")
        if self.task is not None:
            if yaw_rad != 0 or head_pose0 is not None:
                raise ValueError("object transform owns the full rotation")
            return TianjiReplayAgent(self.gates, task=self.task).build_plan(
                episode[:, :20], home[LEFT_TCP], home[RIGHT_TCP]
            ).frames20
        yaw = float(yaw_rad)
        if head_pose0 is not None:
            yaw = self.bridge.yaw_from_head_pose9(head_pose0)
        left_anchor = episode[0, LEFT_TCP]
        right_anchor = episode[0, RIGHT_TCP]
        mapped = np.stack(
            [
                self.bridge.map_vector20(
                    frame,
                    left_anchor,
                    right_anchor,
                    home[LEFT_TCP],
                    home[RIGHT_TCP],
                    yaw,
                )
                for frame in episode
            ],
            axis=0,
        )
        resampled = resample_poses(mapped, self.gates.config.speed_scale)
        home_row = home[:HAND_DIM].copy()
        start_left = pose9_to_matrix(home[LEFT_TCP])
        start_right = pose9_to_matrix(home[RIGHT_TCP])
        first_left = pose9_to_matrix(resampled[0, LEFT_TCP])
        first_right = pose9_to_matrix(resampled[0, RIGHT_TCP])
        already_home = (
            np.linalg.norm(first_left[:3, 3] - start_left[:3, 3]) < 1e-12
            and rotation_step_deg(first_left[:3, :3], start_left[:3, :3]) < 1e-9
            and np.linalg.norm(first_right[:3, 3] - start_right[:3, 3]) < 1e-12
        )
        if already_home or not self.gates.config.startup_interp:
            if already_home:
                return resampled
            return np.concatenate((home_row[None, :], resampled), axis=0)
        startup = self.gates.startup_interpolate(start_left, start_right, first_left, first_right)
        startup_rows = []
        for left, right in startup:
            row = resampled[0].copy()
            row[LEFT_TCP] = matrix_to_pose9(left)
            row[RIGHT_TCP] = matrix_to_pose9(right)
            startup_rows.append(row)
        return np.concatenate((home_row[None, :], np.stack(startup_rows, axis=0), resampled), axis=0)

    def run(
        self,
        episode20: np.ndarray,
        *,
        yaw_rad: float = 0.0,
        head_pose0: np.ndarray | None = None,
        fps: float | None = None,
        paced: bool = True,
    ) -> dict[str, Any]:
        """Run replay in shared World frame ``W``, convert to arm-local SDK only at dispatch.

        Fixes Opus P0 #3 (world-frame safety gates) & P0 #4 (paced timing + live get_state).
        """
        rate_hz = float(self.fps if fps is None else fps)
        if rate_hz <= 0.0:
            raise ValueError(f"fps must be positive, got {rate_hz}")
        period_s = 1.0 / rate_hz

        if self.task is not None and (self.gates.config.can_dispatch or not isinstance(self.backend, MockTianjiBackend)):
            raise ValueError("coupled replay requires the offline mock dry run")
        self.backend.connect()
        try:
            state = self.backend.get_state()
            home_left_w = self.gates.sdk_to_world("left", state.left_tcp)
            home_right_w = self.gates.sdk_to_world("right", state.right_tcp)
            home_w_state = TianjiState(
                left_tcp=home_left_w,
                right_tcp=home_right_w,
                timestamp_s=state.timestamp_s,
                q=state.q,
            )
            home20 = vector20_from_state(home_w_state)
            plan = self.build_plan(episode20, home20, yaw_rad=yaw_rad, head_pose0=head_pose0)
            submitted = 0
            previous_left_w = home_left_w
            previous_right_w = home_right_w
            dispatch_times_s: list[float] = []
            if not self.gates.config.can_dispatch:
                return {
                    "dry_run": True,
                    "plan": plan,
                    "coupling_mode": self.task.coupling_mode if self.task else "independent",
                    "calibration_status": self.gates.config.calibration_status,
                    "submitted": 0,
                    "home": home20,
                    "dispatch_times_s": dispatch_times_s,
                }
            # Pre-validate the ENTIRE plan in World frame W before the very first command!
            check_prev_l, check_prev_r = home_left_w, home_right_w
            for row in plan:
                cand_l_w = pose9_to_matrix(row[LEFT_TCP])
                cand_r_w = pose9_to_matrix(row[RIGHT_TCP])
                self.gates.check_workspace(cand_l_w, cand_r_w)
                self.gates.check_step(check_prev_l, check_prev_r, cand_l_w, cand_r_w)
                check_prev_l, check_prev_r = cand_l_w, cand_r_w

            loop_start_s = float(self.clock())
            sleep_cb = self.sleep_fn
            for idx, row in enumerate(plan):
                if paced and idx > 0 and sleep_cb is not None:
                    deadline = loop_start_s + idx * period_s
                    remaining = deadline - float(self.clock())
                    if remaining > 0.0:
                        sleep_cb(remaining)
                now = float(self.clock())
                raw_last_fb = getattr(self.backend, "last_feedback_s", None)
                if raw_last_fb is not None and (now - float(raw_last_fb)) > self.gates.config.watchdog_timeout_s:
                    last_feedback = float(raw_last_fb)
                    measured_l_w, measured_r_w = previous_left_w, previous_right_w
                else:
                    live = self.backend.get_state()
                    last_feedback = float(live.timestamp_s)
                    now = float(self.clock())
                    measured_l_w = self.gates.sdk_to_world("left", live.left_tcp)
                    measured_r_w = self.gates.sdk_to_world("right", live.right_tcp)
                left_w = pose9_to_matrix(row[LEFT_TCP])
                right_w = pose9_to_matrix(row[RIGHT_TCP])
                try:
                    self.gates.evaluate_command(
                        previous_left_w,
                        previous_right_w,
                        left_w,
                        right_w,
                        last_feedback,
                        now,
                        require_dispatch=True,
                    )
                    self.gates.check_tracking_error(
                        measured_l_w,
                        measured_r_w,
                        previous_left_w,
                        previous_right_w,
                    )
                except SafetyGateError:
                    self.gates.hold_safe_pose(previous_left_w, previous_right_w)
                    self.backend.hold()
                    raise
                left_sdk = self.gates.world_to_sdk("left", left_w)
                right_sdk = self.gates.world_to_sdk("right", right_w)
                self.backend.submit_cartesian(left_sdk, right_sdk)
                dispatch_times_s.append(float(self.clock()))
                submitted += 1
                previous_left_w, previous_right_w = left_w, right_w
            return {
                "dry_run": False,
                "plan": plan,
                "submitted": submitted,
                "home": home20,
                "dispatch_times_s": dispatch_times_s,
                "period_s": period_s,
            }
        finally:
            self.backend.disconnect()
