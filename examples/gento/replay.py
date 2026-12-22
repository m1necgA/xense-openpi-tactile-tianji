#!/usr/bin/env python3
"""Dry-run-first Tianji Gento replay.

Default ``dry_run=true`` and ``speed_scale=0.25``. The mock backend never talks
to hardware. Live ``libpytianji`` connect stays disabled unless a later,
separately reviewed hardware path is added.

Example::

    python examples/gento/replay.py --run examples/gento/runs/dry-run.yaml
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from task_geometry import RetargetConfig
from body_lock import BodyLockError, BodyLockReceipt, verify_body_lock_receipt
from replay_agent import RETARGET_MODES, TianjiReplayAgent
from safety_gates import SafetyConfig, SafetyGateError, SafetyGates, load_yaml
from tianji_frames import (
    LEFT_TCP,
    RIGHT_TCP,
    SOURCE_DIMS,
    matrix_to_pink_pose,
    matrix_to_pose9,
    pose9_to_matrix,
)

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
RECIPES_DIR = HERE / "recipes"


@dataclass
class TianjiState:
    left_tcp: np.ndarray
    right_tcp: np.ndarray
    timestamp_s: float
    q: np.ndarray | None = None


class TianjiBackend(ABC):
    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def get_state(self) -> TianjiState: ...

    @abstractmethod
    def submit_cartesian(self, left_tcp: np.ndarray, right_tcp: np.ndarray) -> None: ...

    @abstractmethod
    def hold(self) -> None: ...

    @abstractmethod
    def estop(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...


class MockTianjiBackend(TianjiBackend):
    """Offline backend. Records commands. Never opens a robot socket."""

    def __init__(
        self,
        left_tcp: np.ndarray | None = None,
        right_tcp: np.ndarray | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.clock = clock or time.monotonic
        self.left_tcp = np.eye(4) if left_tcp is None else np.asarray(left_tcp, dtype=np.float64).copy()
        self.right_tcp = np.eye(4) if right_tcp is None else np.asarray(right_tcp, dtype=np.float64).copy()
        if left_tcp is None:
            self.left_tcp[:3, 3] = [0.35, 0.22, 0.25]
        if right_tcp is None:
            self.right_tcp[:3, 3] = [0.35, -0.22, 0.25]
        self.connected = False
        self.held = False
        self.estopped = False
        self.commands: list[tuple[np.ndarray, np.ndarray]] = []
        self.last_feedback_s = float(self.clock())

    def connect(self) -> None:
        self.connected = True
        self.last_feedback_s = float(self.clock())

    def get_state(self) -> TianjiState:
        if not self.connected:
            raise RuntimeError("MockTianjiBackend is not connected")
        self.last_feedback_s = float(self.clock())
        return TianjiState(self.left_tcp.copy(), self.right_tcp.copy(), self.last_feedback_s)

    def submit_cartesian(self, left_tcp: np.ndarray, right_tcp: np.ndarray) -> None:
        if not self.connected:
            raise RuntimeError("MockTianjiBackend is not connected")
        if self.estopped:
            raise RuntimeError("MockTianjiBackend is in estop")
        self.left_tcp = np.asarray(left_tcp, dtype=np.float64).copy()
        self.right_tcp = np.asarray(right_tcp, dtype=np.float64).copy()
        self.held = False
        self.commands.append((self.left_tcp.copy(), self.right_tcp.copy()))
        self.last_feedback_s = float(self.clock())

    def hold(self) -> None:
        self.held = True

    def estop(self) -> None:
        self.estopped = True
        self.held = True

    def disconnect(self) -> None:
        self.connected = False

    def stall_feedback(self, age_s: float) -> None:
        self.last_feedback_s = float(self.clock()) - float(age_s)


class LibpytianjiAdapter:
    """Official libpytianji boundary. Hardware connect is refused in this tree.

    Opus Section 4 P0: libpytianji's built-in inter-arm/workspace checks compare arm-local
    SDK translations directly. Keep both disabled and run all safety gates in World frame W.
    """

    def __init__(self, recipe: dict[str, Any], *, allow_hardware: bool = False) -> None:
        self.recipe = recipe
        self.allow_hardware = bool(allow_hardware)
        self.libpytianji_enable_inter_arm_distance_check = False
        self.libpytianji_enable_workspace_check = False

    def connect(self) -> None:
        raise RuntimeError(
            "LibpytianjiAdapter hardware connect is disabled; use MockTianjiBackend and dry_run=true"
        )


def resolve_run_path(run: str | Path) -> Path:
    path = Path(run)
    if path.is_file():
        return path
    candidate = RUNS_DIR / f"{run}.yaml" if not str(run).endswith(".yaml") else RUNS_DIR / str(run)
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"run YAML not found: {run}")


def resolve_recipe_path(recipe: str | Path) -> Path:
    path = Path(recipe)
    if path.is_file():
        return path
    name = str(recipe)
    for candidate in (
        RECIPES_DIR / name,
        RECIPES_DIR / f"{name}.yaml",
        RECIPES_DIR / f"{name}.template.yaml",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"recipe YAML not found: {recipe}")


def merge_config(run_cfg: dict[str, Any], recipe_cfg: dict[str, Any]) -> dict[str, Any]:
    merged = dict(recipe_cfg)
    merged.update(run_cfg)
    merged.setdefault("dry_run", True)
    merged.setdefault("execute", False)
    merged.setdefault("speed_scale", 0.25)
    merged["enable_workspace_check"] = True
    merged["enable_inter_arm_distance_check"] = True
    merged["enable_table_check"] = True
    return merged


def load_lerobot_episode(dataset_dir: str | Path, episode_index: int = 0, *, xense: bool = False) -> np.ndarray:
    """Load one episode's ``observation.state`` [T, 20|29|41] from a LeRobot v3 dataset.

    Rejects duplicate frame indices, missing/gapped frame indices, non-monotonic
    timestamps (when present), and non-finite state values.
    """
    import pyarrow.parquet as pq

    root = Path(dataset_dir)
    if xense:
        if (root / "meta/rebase.json").exists() or (root / "meta/merge.json").exists():
            raise ValueError("dataset is already rebased")
        info = json.loads((root / "meta/info.json").read_text())
        if info.get("tcp_frame_convention") != "mirrored-v1" or info.get("fps") != 30:
            raise ValueError("Xense LeRobot replay requires mirrored-v1 and 30 Hz")
    data_dir = root / "data"
    parquet_files = sorted(data_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no parquet files found under {data_dir}")
    rows: list[tuple[int, float | None, np.ndarray]] = []
    target_ep = int(episode_index)
    for pq_path in parquet_files:
        schema_names = set(pq.read_schema(pq_path).names)
        cols = ["episode_index", "frame_index", "observation.state"]
        has_ts = "timestamp" in schema_names
        if has_ts:
            cols.append("timestamp")
        table = pq.read_table(pq_path, columns=cols)
        ep_col = table["episode_index"].to_numpy()
        mask = ep_col == target_ep
        if not np.any(mask):
            continue
        frame_col = table["frame_index"].to_numpy()[mask]
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)[mask]
        ts_col = table["timestamp"].to_numpy()[mask] if has_ts else [None] * len(frame_col)
        for frame_i, ts_val, state in zip(frame_col.tolist(), ts_col, states):
            rows.append((int(frame_i), None if ts_val is None else float(ts_val), state))
    if not rows:
        raise ValueError(f"episode {target_ep} not found in {root}")
    rows.sort(key=lambda item: item[0])
    frame_indices = [item[0] for item in rows]
    if len(set(frame_indices)) != len(frame_indices):
        raise ValueError(f"episode {target_ep} contains duplicate frame_index values")
    expected_indices = list(range(frame_indices[0], frame_indices[0] + len(frame_indices)))
    if frame_indices != expected_indices:
        raise ValueError(
            f"episode {target_ep} has missing/non-contiguous frame_index sequence "
            f"(start={frame_indices[0]}, end={frame_indices[-1]}, count={len(frame_indices)})"
        )
    timestamps = [item[1] for item in rows if item[1] is not None]
    if 0 < len(timestamps) < len(rows):
        raise ValueError(
            f"episode {target_ep} has inconsistent/mixed timestamp column across shards "
            f"({len(timestamps)}/{len(rows)} rows have timestamps)"
        )
    if timestamps:
        ts_arr = np.asarray(timestamps, dtype=np.float64)
        if not np.all(np.isfinite(ts_arr)):
            raise ValueError(f"episode {target_ep} contains non-finite timestamps")
        if len(ts_arr) >= 2 and np.any(np.diff(ts_arr) <= 0.0):
            raise ValueError(f"episode {target_ep} timestamps must be strictly increasing")
    arr = np.stack([item[2] for item in rows], axis=0)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"episode {target_ep} observation.state contains NaN/Inf")
    if xense:
        if frame_indices[0] != 0 or not timestamps:
            raise ValueError("Xense requires frame zero and timestamps")
        from examples.xtac_umi_bi_flexiv_rizon4_rt.merge_robot_dataset import TCP_AXES, UMI_NAMES

        if not np.allclose(ts_arr - ts_arr[0], np.arange(len(arr)) / info["fps"], atol=1e-4, rtol=0):
            raise ValueError("timestamp grid does not match 30 Hz")
        expected = UMI_NAMES.copy()
        if arr.ndim != 2 or arr.shape[1] not in SOURCE_DIMS:
            raise ValueError("Xense requires 20D, 29D or 41D states")
        if arr.shape[1] >= 29:
            expected.extend(f"head.{field}" for field in TCP_AXES)
        # The official converter transforms both columns using the same slices.
        features = info["features"]
        for key in ("observation.state", "action"):
            if key == "action" and key not in features:
                continue  # State-only replay never synthesizes actions.
            feature = features.get(key, {})
            names = feature.get("names")
            if (feature.get("shape") != [arr.shape[1]] or not isinstance(names, list)
                    or len(names) != arr.shape[1] or names[:len(expected)] != expected):
                raise ValueError(f"unexpected Xense {key} layout")
    return arr


def synthetic_episode(left_home: np.ndarray, right_home: np.ndarray, steps: int = 5, dx: float = 0.004) -> np.ndarray:
    rows = []
    for index in range(steps):
        left = np.asarray(left_home, dtype=np.float64).copy()
        right = np.asarray(right_home, dtype=np.float64).copy()
        left[0, 3] += dx * index
        right[0, 3] += dx * index
        rows.append(
            np.concatenate((matrix_to_pose9(left), [1.0], matrix_to_pose9(right), [1.0]))
        )
    return np.stack(rows, axis=0)


def vector20_from_state(state: TianjiState, grippers: tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    return np.concatenate(
        (
            matrix_to_pose9(state.left_tcp),
            [grippers[0]],
            matrix_to_pose9(state.right_tcp),
            [grippers[1]],
        )
    )


class TianjiReplay:
    def __init__(
        self,
        backend: MockTianjiBackend,
        gates: SafetyGates,
        agent: TianjiReplayAgent | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        fps: float = 30.0,
    ) -> None:
        self.backend = backend
        self.gates = gates
        self.agent = agent or TianjiReplayAgent(gates)
        self.clock = clock or time.monotonic
        self.sleep_fn = (time.sleep if clock is None else None) if sleep_fn is None else sleep_fn
        self.fps = float(fps)

    def run(
        self,
        episode: np.ndarray,
        *,
        fps: float | None = None,
        paced: bool = True,
        body_lock_receipt: BodyLockReceipt | dict[str, Any] | str | Path | None = None,
        require_body_lock: bool = False,
        expected_body_targets: dict[str, float] | None = None,
        expected_body_session_id: str | None = None,
    ) -> dict[str, Any]:
        rate_hz = float(self.fps if fps is None else fps)
        period_s = 1.0 / rate_hz
        if self.agent.retarget != "gento" and (
            type(self.backend) is not MockTianjiBackend or not self.gates.config.dry_run or self.gates.config.execute
        ):
            raise ValueError("Xense requires the offline mock dry run")
        if self.agent.task is not None and (self.gates.config.can_dispatch or not isinstance(self.backend, MockTianjiBackend)):
            raise ValueError("coupled replay requires the offline mock dry run")
        self.backend.connect()
        try:
            state = self.backend.get_state()
            home_left_w = self.gates.sdk_to_world("left", state.left_tcp)
            home_right_w = self.gates.sdk_to_world("right", state.right_tcp)
            plan = self.agent.build_plan(episode, home_left_w, home_right_w)
            dispatch_times_s: list[float] = []
            if not self.gates.config.can_dispatch:
                return {
                    "dry_run": True,
                    "plan": plan.frames20,
                    "submitted": 0,
                    "yaw_rad": plan.yaw_rad,
                    "coupling_mode": plan.coupling_mode,
                    "calibration_status": plan.calibration_status,
                    "home": plan.home20,
                    "dispatch_times_s": dispatch_times_s,
                }
            must_check_body_lock = (
                bool(require_body_lock)
                or (body_lock_receipt is not None)
                or (expected_body_targets is not None)
                or (expected_body_session_id is not None)
                or (not isinstance(self.backend, MockTianjiBackend))
            )
            if must_check_body_lock:
                if body_lock_receipt is None:
                    raise SafetyGateError(
                        "gate1",
                        "body_lock receipt is required before dispatching arm commands; run body_lock.py first",
                    )
                try:
                    verify_body_lock_receipt(
                        body_lock_receipt,
                        expected_targets=expected_body_targets,
                        expected_session_id=expected_body_session_id,
                    )
                except BodyLockError as exc:
                    raise SafetyGateError("gate1", f"body_lock verification failed: {exc}") from exc
            submitted = 0
            previous_left_w = home_left_w
            previous_right_w = home_right_w
            previous_q: np.ndarray | None = None if state.q is None else np.asarray(state.q, dtype=np.float64).copy()
            loop_start_s = float(self.clock())
            for idx, row in enumerate(plan.frames20):
                if paced and idx > 0 and self.sleep_fn is not None:
                    remaining = (loop_start_s + idx * period_s) - float(self.clock())
                    if remaining > 0.0:
                        self.sleep_fn(remaining)
                now = float(self.clock())
                raw_last_fb = getattr(self.backend, "last_feedback_s", None)
                if raw_last_fb is not None and (now - float(raw_last_fb)) > self.gates.config.watchdog_timeout_s:
                    last_feedback = float(raw_last_fb)
                    meas_l_w, meas_r_w = previous_left_w, previous_right_w
                    live_q = previous_q
                else:
                    live = self.backend.get_state()
                    last_feedback = float(live.timestamp_s)
                    now = float(self.clock())
                    meas_l_w = self.gates.sdk_to_world("left", live.left_tcp)
                    meas_r_w = self.gates.sdk_to_world("right", live.right_tcp)
                    live_q = None if live.q is None else np.asarray(live.q, dtype=np.float64).copy()
                left_w = pose9_to_matrix(row[LEFT_TCP])
                right_w = pose9_to_matrix(row[RIGHT_TCP])
                try:
                    self.gates.check_displacement_from_home(home_left_w, home_right_w, left_w, right_w)
                    self.gates.evaluate_command(
                        previous_left_w,
                        previous_right_w,
                        left_w,
                        right_w,
                        last_feedback,
                        now,
                        require_dispatch=True,
                    )
                    self.gates.check_tracking_error(meas_l_w, meas_r_w, previous_left_w, previous_right_w)
                    if previous_q is not None and live_q is not None:
                        self.gates.check_joint_step(previous_q, live_q, period_s, arm="measured_joints")
                except SafetyGateError:
                    self.gates.hold_safe_pose(previous_left_w, previous_right_w)
                    self.backend.hold()
                    raise
                self.backend.submit_cartesian(
                    self.gates.world_to_sdk("left", left_w),
                    self.gates.world_to_sdk("right", right_w),
                )
                dispatch_times_s.append(float(self.clock()))
                submitted += 1
                previous_left_w, previous_right_w = left_w, right_w
                if live_q is not None:
                    previous_q = live_q
            return {
                "dry_run": False,
                "plan": plan.frames20,
                "submitted": submitted,
                "yaw_rad": plan.yaw_rad,
                "home": plan.home20,
                "dispatch_times_s": dispatch_times_s,
            }
        finally:
            self.backend.disconnect()


def write_trace(directory: Path, result: dict, gates: SafetyGates, source_count: int, fps: float) -> None:
    """Export only a fully checked mock plan. Time is scheduled, not measured."""
    from scipy.spatial.transform import Rotation

    plan = result["plan"]
    speed = result["config"]["speed_scale"]
    frame = np.arange(len(plan))
    source = np.minimum(frame * speed, source_count - 1)
    if source[-1] != source_count - 1 or not np.all(np.isfinite(plan)):
        raise ValueError("invalid replay endpoint or non-finite plan")
    world = np.stack([pose9_to_matrix(plan[:, tcp]) for tcp in (LEFT_TCP, RIGHT_TCP)], axis=1)
    sdk = np.empty_like(world)
    back = np.empty_like(world)
    for arm, side in enumerate(("left", "right")):
        for i, pose in enumerate(world[:, arm]):
            sdk[i, arm] = gates.world_to_sdk(side, pose)
            back[i, arm] = gates.sdk_to_world(side, sdk[i, arm])
    np.testing.assert_allclose(back, world, atol=1e-12, rtol=0)
    mm = 1000 * np.linalg.norm(back[..., :3, 3] - world[..., :3, 3], axis=-1)
    delta = world[..., :3, :3].swapaxes(-1, -2) @ back[..., :3, :3]
    deg = np.degrees(Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()).reshape(-1, 2)
    directory.mkdir()
    world.astype("<f8").tofile(directory / "world.f64")
    sdk.astype("<f8").tofile(directory / "sdk.f64")
    np.savetxt(directory / "frames.csv", np.column_stack((frame, frame / fps, source, source / 30,
               plan[:, [9, 19]], mm, deg)), delimiter=",", comments="",
               header="frame,time_s,source_index,source_s,left_grip,right_grip,left_mm,right_mm,left_deg,right_deg")


def run_from_yaml(
    run: str | Path,
    episode: np.ndarray | None = None,
    *,
    trace_dir: Path | None = None,
    yaw_rad: float | None = None,
    retarget: str = "gento",
    body_lock_receipt: BodyLockReceipt | dict[str, Any] | str | Path | None = None,
    require_body_lock: bool = True,
    expected_body_targets: dict[str, float] | None = None,
    expected_body_session_id: str | None = None,
) -> dict[str, Any]:
    run_path = resolve_run_path(run)
    run_cfg = load_yaml(run_path)
    recipe_name = run_cfg.get("robot_recipe", "tianji-marvin.template")
    recipe_cfg = load_yaml(resolve_recipe_path(recipe_name))
    merged = merge_config(run_cfg, recipe_cfg)
    gates = SafetyGates(SafetyConfig.from_mapping(merged))
    backend = MockTianjiBackend()
    mode = merged.get("coupling_mode", "independent")
    task = None
    if mode != "independent":
        task = RetargetConfig(coupling_mode=mode, **merged.get("task_geometry", {}))
        if episode is None:
            raise ValueError("coupled replay requires an explicit episode")
    elif "task_geometry" in merged:
        raise ValueError("task geometry requires an explicit coupled mode")
    agent = TianjiReplayAgent(gates, yaw_rad=yaw_rad, task=task, retarget=retarget)
    replay = TianjiReplay(backend, gates, agent=agent)
    if trace_dir is not None and (retarget == "gento" or episode is None
                                  or merged.get("runtime_hz") != replay.fps):
        raise ValueError("trace requires Xense episode and matching 30 Hz runtime")
    if episode is None:
        episode = synthetic_episode(backend.left_tcp, backend.right_tcp)
    result = replay.run(
        episode,
        body_lock_receipt=body_lock_receipt,
        require_body_lock=require_body_lock,
        expected_body_targets=expected_body_targets,
        expected_body_session_id=expected_body_session_id,
    )
    result["pink_left0"] = matrix_to_pink_pose(pose9_to_matrix(result["plan"][0, LEFT_TCP]))
    result["config"] = {
        "dry_run": gates.config.dry_run,
        "execute": gates.config.execute,
        "speed_scale": gates.config.speed_scale,
        "min_tcp_distance_m": gates.config.min_tcp_distance_m,
    }
    result["backend_commands"] = len(backend.commands)
    if trace_dir is not None:
        if not result["dry_run"] or gates.config.execute or result["submitted"] or backend.commands:
            raise RuntimeError("trace requires zero mock submissions")
        write_trace(trace_dir, result, gates, len(episode), replay.fps)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tianji Gento replay, dry-run by default")
    parser.add_argument("--run", default=str(RUNS_DIR / "dry-run.yaml"))
    parser.add_argument("--episode-npy", default=None, help="Optional [T, 20|29|41] .npy episode")
    parser.add_argument("--dataset-dir", default=None, help="Optional LeRobot v3 dataset directory")
    parser.add_argument("--trace-dir", type=Path, help="New directory for checked Xense dry-run TCP samples")
    parser.add_argument("--episode-index", type=int, default=0, help="Episode index inside --dataset-dir")
    parser.add_argument("--retarget", choices=RETARGET_MODES, default="gento")
    parser.add_argument("--yaw-rad", type=float, default=None, help="Explicit pure-yaw alignment override (rad)")
    parser.add_argument("--body-lock-receipt", default=None, help="JSON receipt produced by body_lock.py")
    args = parser.parse_args(argv)
    if args.episode_npy is not None and args.dataset_dir is not None:
        raise SystemExit("Pass either --episode-npy or --dataset-dir, not both")
    if args.dataset_dir is not None:
        episode = load_lerobot_episode(args.dataset_dir, args.episode_index, xense=args.retarget != "gento")
    elif args.episode_npy is not None:
        episode = np.load(args.episode_npy)
    else:
        episode = None
    result = run_from_yaml(
        args.run,
        episode,
        trace_dir=args.trace_dir,
        yaw_rad=args.yaw_rad,
        retarget=args.retarget,
        body_lock_receipt=args.body_lock_receipt,
    )
    print(
        f"backend=MockTianjiBackend(offline_only) dry_run={result['dry_run']} "
        f"submitted={result['submitted']} frames={len(result['plan'])} "
        f"retarget={args.retarget} yaw_rad={result['yaw_rad']} speed_scale={result['config']['speed_scale']}"
    )
    if result["dry_run"] and result["submitted"] != 0:
        raise SystemExit("dry-run submitted commands; refusing to continue")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
