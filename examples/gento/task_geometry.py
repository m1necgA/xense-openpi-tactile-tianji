"""Offline geometry for TCPs already expressed in a common, canonical convention."""
from dataclasses import dataclass

import numpy as np

from safety_gates import SafetyGateError
from tianji_frames import LEFT_TCP, RIGHT_TCP, transform, matrix_to_pose9, pose9_to_matrix


@dataclass(frozen=True)
class RetargetConfig:
    coupling_mode: str
    source_object: np.ndarray
    world_object: np.ndarray
    position_tol_m: float
    rotation_tol_deg: float
    # In contact mode both terminal TCP poses are prescribed in object coordinates.
    contact_left: np.ndarray | None = None
    contact_right: np.ndarray | None = None
    fixed_left: bool = False

    def __post_init__(self):
        if self.coupling_mode not in ('shared_rigid', 'object_frame', 'contact_constraint'):
            raise ValueError("unknown coupled task")
        for tol in (self.position_tol_m, self.rotation_tol_deg):
            if isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0:
                raise ValueError("invalid geometric tolerance")
        if type(self.fixed_left) is not bool:
            raise ValueError("fixed_left must be bool")
        transform(self.source_object)
        transform(self.world_object)
        if self.coupling_mode == 'contact_constraint':
            transform(self.contact_left)
            transform(self.contact_right)
        elif self.contact_left is not None or self.contact_right is not None:
            raise ValueError("terminal contacts require contact_constraint")

    def check(self, actual, expected, label):
        delta = np.linalg.inv(expected) @ actual
        distance = np.linalg.norm(delta[..., :3, 3], axis=-1)
        cosine = (np.trace(delta[..., :3, :3], axis1=-2, axis2=-1) - 1) / 2
        angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        bad = np.flatnonzero(~np.isfinite(delta).all(axis=(-2, -1)) |
                             (distance > self.position_tol_m) | (angle > self.rotation_tol_deg))
        if bad.size:
            i = bad[0]
            raise SafetyGateError("gate2", f"{label} sample {i}: {distance.flat[i]*1000:.4f} mm, "
                                 f"{angle.flat[i]:.4f} deg")

    def map_source(self, episode, left_home, right_home):
        mapping = transform(self.world_object) @ np.linalg.inv(transform(self.source_object))
        mapped = episode[:, :20].copy()
        for side, home in ((LEFT_TCP, left_home), (RIGHT_TCP, right_home)):
            poses = mapping @ pose9_to_matrix(episode[:, side])
            self.check(poses[0], transform(home), "object/home mismatch")
            mapped[:, side] = matrix_to_pose9(poses)
        return mapped

    def constrain(self, mapped, sampled):
        left = pose9_to_matrix(mapped[:, LEFT_TCP])
        right = pose9_to_matrix(mapped[:, RIGHT_TCP])
        out_left = pose9_to_matrix(sampled[:, LEFT_TCP])
        if self.fixed_left:
            self.check(out_left, left[0], "moving fixed hand")
        if self.coupling_mode == 'shared_rigid':
            relative = np.linalg.inv(left[0]) @ right[0]
            self.check(np.linalg.inv(left) @ right, relative, "rigid grasp drift")
            # Interpolating the hands separately shrinks a rotating baseline.
            sampled[:, RIGHT_TCP] = matrix_to_pose9(out_left @ relative)
        elif self.coupling_mode == 'contact_constraint':
            for side, contact in ((LEFT_TCP, self.contact_left), (RIGHT_TCP, self.contact_right)):
                self.check(pose9_to_matrix(sampled[-1, side]),
                           transform(self.world_object) @ transform(contact), "terminal contact")


def check_phases(world, phases):
    """Audit an already sampled TCP pair on explicit half-open tick intervals."""
    world = np.asarray(world, dtype=float)
    if world.ndim != 4 or world.shape[1:] != (2, 4, 4) or not len(world):
        raise ValueError("expected nonempty world[tick,arm,4,4]")
    for pair in world:
        for pose in pair:
            transform(pose)
    cursor = 0
    fixed = grasp = None
    for start, end, task in phases:
        if (type(start) is not int or type(end) is not int or
                start != cursor or not start < end <= len(world) or
                not isinstance(task, RetargetConfig)):
            raise ValueError("phases must partition ticks in order")
        left, right = world[start:end].transpose(1, 0, 2, 3)
        # Splitting a phase must not reset a persistent constraint.
        if not task.fixed_left:
            fixed = None
        elif fixed is None:
            fixed = left[0]
        if fixed is not None:
            task.check(left, fixed, f"fixed left from tick {start}")
        if task.coupling_mode == "shared_rigid":
            relative = np.linalg.inv(left) @ right
            if grasp is None:
                grasp = relative[0]
            task.check(relative, grasp, f"rigid from tick {start}")
        elif task.coupling_mode == "contact_constraint":
            grasp = np.linalg.inv(transform(task.contact_left)) @ transform(task.contact_right)
            for hand, contact in ((left, task.contact_left), (right, task.contact_right)):
                task.check(hand, transform(task.world_object) @ transform(contact),
                           f"contact from tick {start}")
        else:
            grasp = None  # free approach or release
        cursor = end
    if cursor != len(world):
        raise ValueError("uncovered ticks")
