#!/usr/bin/env python3
"""Dry-run-first Tianji Gento replay.

Default ``dry_run=true`` and ``speed_scale=0.25``. The mock backend never talks
to hardware. Live ``libpytianji`` connect stays disabled unless a later,
separately reviewed hardware path is added.

Example::

    python examples/gento/replay.py --run examples/gento/runs/dry-run.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from replay_agent import TianjiReplayAgent
from safety_gates import SafetyConfig, SafetyGateError, SafetyGates, load_yaml
from tianji_frames import (
    LEFT_TCP,
    RIGHT_TCP,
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


class MockTianjiBackend:
    """Offline backend. Records commands. Never opens a robot socket."""

    def __init__(
        self,
        left_tcp: np.ndarray | None = None,
        right_tcp: np.ndarray | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.clock = clock or (lambda: 0.0)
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
    """Official libpytianji boundary. Hardware connect is refused in this tree."""

    def __init__(self, recipe: dict[str, Any], *, allow_hardware: bool = False) -> None:
        self.recipe = recipe
        self.allow_hardware = bool(allow_hardware)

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
    ) -> None:
        self.backend = backend
        self.gates = gates
        self.agent = agent or TianjiReplayAgent(gates)
        self.clock = clock or (lambda: 0.0)

    def run(self, episode: np.ndarray) -> dict[str, Any]:
        self.backend.connect()
        try:
            state = self.backend.get_state()
            plan = self.agent.build_plan(episode, state.left_tcp, state.right_tcp)
            if not self.gates.config.can_dispatch:
                return {
                    "dry_run": True,
                    "plan": plan.frames20,
                    "submitted": 0,
                    "yaw_rad": plan.yaw_rad,
                    "home": plan.home20,
                }
            submitted = 0
            previous_left = state.left_tcp
            previous_right = state.right_tcp
            home_left = state.left_tcp
            home_right = state.right_tcp
            for row in plan.frames20:
                now = float(self.clock())
                left = pose9_to_matrix(row[LEFT_TCP])
                right = pose9_to_matrix(row[RIGHT_TCP])
                last_feedback = getattr(self.backend, "last_feedback_s", now)
                try:
                    self.gates.check_displacement_from_home(home_left, home_right, left, right)
                    self.gates.evaluate_command(
                        previous_left,
                        previous_right,
                        left,
                        right,
                        last_feedback,
                        now,
                        require_dispatch=True,
                    )
                except SafetyGateError:
                    self.gates.hold_safe_pose(previous_left, previous_right)
                    self.backend.hold()
                    raise
                self.backend.submit_cartesian(left, right)
                submitted += 1
                previous_left, previous_right = left, right
            return {
                "dry_run": False,
                "plan": plan.frames20,
                "submitted": submitted,
                "yaw_rad": plan.yaw_rad,
                "home": plan.home20,
            }
        finally:
            self.backend.disconnect()


def run_from_yaml(run: str | Path, episode: np.ndarray | None = None) -> dict[str, Any]:
    run_path = resolve_run_path(run)
    run_cfg = load_yaml(run_path)
    recipe_name = run_cfg.get("robot_recipe", "tianji-marvin.template")
    recipe_cfg = load_yaml(resolve_recipe_path(recipe_name))
    merged = merge_config(run_cfg, recipe_cfg)
    gates = SafetyGates(SafetyConfig.from_mapping(merged))
    backend = MockTianjiBackend()
    replay = TianjiReplay(backend, gates)
    if episode is None:
        episode = synthetic_episode(backend.left_tcp, backend.right_tcp)
    result = replay.run(episode)
    result["pink_left0"] = matrix_to_pink_pose(pose9_to_matrix(result["plan"][0, LEFT_TCP]))
    result["config"] = {
        "dry_run": gates.config.dry_run,
        "execute": gates.config.execute,
        "speed_scale": gates.config.speed_scale,
        "min_tcp_distance_m": gates.config.min_tcp_distance_m,
    }
    result["backend_commands"] = len(backend.commands)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tianji Gento replay, dry-run by default")
    parser.add_argument("--run", default=str(RUNS_DIR / "dry-run.yaml"))
    parser.add_argument("--episode-npy", default=None, help="Optional [T, 20|29|41] .npy episode")
    args = parser.parse_args(argv)
    episode = None if args.episode_npy is None else np.load(args.episode_npy)
    result = run_from_yaml(args.run, episode)
    print(
        f"dry_run={result['dry_run']} submitted={result['submitted']} "
        f"frames={len(result['plan'])} speed_scale={result['config']['speed_scale']}"
    )
    if result["dry_run"] and result["submitted"] != 0:
        raise SystemExit("dry-run submitted commands; refusing to continue")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
