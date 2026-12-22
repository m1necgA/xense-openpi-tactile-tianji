"""Read-only TCP replay study. No controller, network, or hardware imports."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import _pink_ik_verify as native
from replay_agent import TianjiReplayAgent
from safety_gates import SafetyConfig, SafetyGateError, SafetyGates
from tianji_frames import LEFT_TCP, RIGHT_TCP, pose9_to_matrix

MODEL = native.PinkIKModel()
LOW = np.array([-3.1067, -2.0944, -3.1067, -2.5307, -3.1067, -1.0472, -1.5708])
HIGH = np.array([3.1067, 2.0944, 3.1067, 1.0472, 3.1067, 1.0472, 1.5708])
HZ = 300
STEP = np.full(7, np.deg2rad(180 / HZ))
HOME = np.array([[0, .3, 0, -1.2, 0, .3, 0], [0, -.3, 0, -1.2, 0, -.3, 0]])
RECIPE = Path(__file__).resolve().parents[1] / 'recipes/tianji-marvin.template.yaml'


def fk(q):
    return np.array([MODEL.forward_kinematics(i, arm) for i, arm in enumerate(q)]).reshape(2, 4, 4)


def errors(actual, target):
    mm = np.linalg.norm(actual[..., :3, 3] - target[..., :3, 3], axis=-1) * 1000
    trace = (actual[..., :3, :3] * target[..., :3, :3]).sum(axis=(-1, -2))
    deg = np.rad2deg(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    return mm, deg


def check():
    trials = []
    for seed in (HOME, HOME + .02):
        for i, target in enumerate(fk(HOME)):
            ok, sol, diag = MODEL.solve(i, target.ravel(), seed[i], STEP)
            assert ok and diag.position_error <= 1e-4 and diag.orientation_error <= 1e-3
            trials.append([i, diag.iterations, diag.position_error * 1000, np.rad2deg(diag.orientation_error)])
    return trials


def build_target(source, target_home, bases, speed=.20):
    """Construct a world plan once, independent of the numerical IK seed."""
    cfg = SafetyConfig.from_yaml(RECIPE)
    cfg.calibration_status = 'simulated'
    cfg.T_world_left_base, cfg.T_world_right_base = bases
    agent = TianjiReplayAgent(SafetyGates(cfg), speed_scale=speed, yaw_rad=0.)
    plan = agent.build_plan(source, *(bases @ fk(target_home)))
    return np.stack([pose9_to_matrix(plan.frames20[:, side]) for side in (LEFT_TCP, RIGHT_TCP)], axis=1)


def targets(source, q, layout, speed):
    """Legacy FK-anchor regression. Base offsets here affect only world gates."""
    bases = np.stack([np.eye(4), np.eye(4)])
    if layout == 'split':
        bases[:, 1, 3] = [.22, -.22]
    elif layout != 'identity':
        raise ValueError('a mock anchor requires its own matched initial IK solution')
    return np.linalg.inv(bases) @ build_target(source, q, bases, speed)


def segment(start, goal):
    delta = goal[:, :3, :3] @ start[:, :3, :3].transpose(0, 2, 1)
    vectors = Rotation.from_matrix(delta).as_rotvec()
    alpha = np.arange(1, 11)[:, None, None] / 10
    steps = np.repeat(start[None], 10, axis=0)
    steps[:, :, :3, 3] += alpha * (goal[:, :3, 3] - start[:, :3, 3])
    rot = Rotation.from_rotvec((alpha * vectors).reshape(-1, 3)).as_matrix()
    steps[:, :, :3, :3] = rot.reshape(10, 2, 3, 3) @ start[:, :3, :3]
    assert np.allclose(steps[-1], goal)
    return steps


def run(poses, q, bounded, trace=None, *, segments=None):
    # Stop at the first failed dual-arm tick. Never use a failed iterate as a seed.
    initial = fk(q)
    actual = initial
    peak_raw = np.zeros(2)
    peak_out = np.zeros(2)
    margins = np.minimum(q - LOW, HIGH - q).min(axis=1)
    reached = []
    failure = None
    ticks = clipped = 0
    for frame, goal in enumerate(poses):
        steps = segments[frame] if segments is not None else (segment(actual, goal) if bounded else [goal])
        for tick, target in enumerate(steps):
            results = [MODEL.solve(i, target[i].ravel(), q[i], STEP) for i in (0, 1)]
            ticks += 1
            if not all(r[0] for r in results):
                failure = dict(frame=frame, tick=tick, arms=[
                    dict(arm=i, mm=r[2].position_error * 1000, deg=np.rad2deg(r[2].orientation_error),
                         iterations=r[2].iterations) for i, r in enumerate(results) if not r[0]])
                break
            candidate = np.array([r[1] for r in results])
            delta = candidate - q
            peak_raw = np.maximum(peak_raw, abs(delta).max(axis=1))
            if bounded:
                clipped += int((abs(delta) > STEP).any())
                delta = np.clip(delta, -STEP, STEP)
            q = q + delta
            assert np.isfinite(q).all() and (q >= LOW - 1e-9).all() and (q <= HIGH + 1e-9).all()
            if trace is not None:
                trace.append((q.copy(), target.copy()))
            peak_out = np.maximum(peak_out, abs(delta).max(axis=1))
            margins = np.minimum(margins, np.minimum(q - LOW, HIGH - q).min(axis=1))
        if failure:
            break
        actual = fk(q)
        reached.append(actual)
    stats = {}
    if reached:
        for key, series in zip(('mm', 'deg'), errors(np.array(reached), poses[:len(reached)])):
            stats[key] = np.percentile(series, [95, 100], axis=0).tolist()
    return dict(frames=len(poses), completed=len(reached), first_failure=failure, ticks=ticks,
                clipped=clipped, raw_deg=np.rad2deg(peak_raw).tolist(), out_deg=np.rad2deg(peak_out).tolist(),
                margin_deg=np.rad2deg(margins).tolist(), endpoint_p95_max=stats,
                initial_gap_mm=errors(initial, poses[0])[0].tolist())


if __name__ == '__main__':
    print(json.dumps(dict(backend=MODEL.backend_name(), roundtrip=check())), flush=True)
    alternate = HOME.copy()
    alternate[1] = HOME[0]
    files = sorted(Path(sys.argv[1]).glob('ep_*.npy'))
    assert len(files) == 23
    cases = [('fk', 'identity', HOME, .2),
             ('alternate', 'split', alternate, .2)]
    if sys.argv[2:] == ['--sweep']:
        cases = [('fk', 'identity', HOME, scale) for scale in (.25, .15, .10)]
        for elbow in (-1.6, -2.0):
            seed = HOME.copy()
            seed[:, 3] = elbow
            cases.append((f'elbow{elbow}', 'split', seed, .2))
    for idx in [1, 19, 20] + [i for i in range(23) if i not in (1, 19, 20)]:
        source = np.load(files[idx], allow_pickle=False)
        assert files[idx].stem == f'ep_{idx:03}' and source.shape[1] == 20
        for name, layout, q, speed in cases:
            record = dict(ep=idx, variant=name, speed=speed)
            try:
                poses = targets(source, q, layout, speed)
                record['raw'] = run(poses, q, False)
                record['planner'] = run(poses, q, True)
            except SafetyGateError as error:
                record['reject'] = str(error)
            print(json.dumps(record, allow_nan=False), flush=True)
