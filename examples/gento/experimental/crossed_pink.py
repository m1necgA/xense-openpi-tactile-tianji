"""Cross fixed world trajectories with numerical seeds. Offline simulation only."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from offline_pink_audit import HOME, HZ, MODEL, STEP, build_target, errors, fk, run
from safety_gates import SafetyGateError


def solve(world, bases, seed, trace_path=None):
    local = np.linalg.inv(bases) @ world
    initial = [MODEL.solve(i, pose.ravel(), seed[i], STEP) for i, pose in enumerate(local[0])]
    if not all(r[0] for r in initial):
        return dict(status='initial_ik_failed', iterations=[r[2].iterations for r in initial])
    q = np.array([r[1] for r in initial])
    mm, deg = errors(fk(q), local[0])
    assert max(mm) <= .1 and max(deg) <= np.rad2deg(.001)
    trace = [] if trace_path else None
    result = run(local, q, True, trace)
    if trace:
        joints = np.stack([q] + [item[0] for item in trace])
        targets = np.stack([local[0]] + [item[1] for item in trace])
        measured = np.array([fk(pair) for pair in joints])
        position, rotation = errors(measured, targets)
        velocity = np.rad2deg(np.diff(joints, axis=0)) * HZ
        assert np.isfinite(joints).all() and abs(velocity).max() <= 180.00001
        np.savez_compressed(trace_path, q_rad=joints, target=targets, fk=measured,
                            mm=position, deg=rotation, hz=HZ)
        result['trace'] = trace_path.name
    return dict(status='ik_failed' if result['first_failure'] else 'complete',
                projected_q=q.tolist(), **result)


def main(cache, out):
    out.mkdir()
    files = sorted(cache.glob('ep_*.npy'))
    assert [f.name for f in files] == [f'ep_{i:03}.npy' for i in range(23)]
    bases = np.stack([np.eye(4), np.eye(4)])
    bases[:, 1, 3] = [.22, -.22]
    elbow = HOME.copy()
    elbow[:, 3] = -1.7
    rng = np.random.default_rng(20261221)
    seeds = dict(home=HOME, plus=HOME+.02, elbow=elbow, alternate=np.stack([HOME[0]]*2),
                 random1=HOME+rng.uniform(-.25,.25,HOME.shape),
                 random2=HOME+rng.uniform(-.25,.25,HOME.shape))
    manifest = dict(calibration_status='simulated', T_W_base=bases.tolist(),
                    tool_kine=np.zeros((2, 6)).tolist(), yaw_rad=0., speed=.20,
                    coupling_mode='independent', seeds={k:v.tolist() for k,v in seeds.items()},
                    inputs={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    for ep, path in enumerate(files):
        source = np.load(path, allow_pickle=False)
        for angle in (-1.2, -1.6, -1.7):
            anchor = HOME.copy()
            anchor[:, 3] = angle
            row = dict(ep=ep, anchor=angle)
            try:
                world = build_target(source, anchor, bases)
            except SafetyGateError as error:
                row['reject'] = str(error)
            else:
                row['world_sha256'] = hashlib.sha256(world.tobytes()).hexdigest()
                row['runs'] = {}
                for name, seed in seeds.items():
                    trace = out/f'ep{ep}.npz' if angle == -1.7 and name == 'home' else None
                    row['runs'][name] = solve(world, bases, seed, trace)
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
