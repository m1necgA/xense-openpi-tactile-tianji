"""Replay the same world TCP waypoints under two solver tolerances."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import offline_pink_audit as pk


def sample(poses, mode):
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import RotationSpline
    if mode == 'linear':
        return np.stack([pk.segment(poses[max(i-1, 0)], goal) for i, goal in enumerate(poses)])
    t = np.arange(len(poses))
    u = np.arange(1, 10*(len(t)-1)+1)/10
    samples = np.repeat(poses[:1], 10*len(t), axis=0)
    samples[10:, :, :3, 3] = CubicSpline(t, poses[:, :, :3, 3], bc_type='clamped')(u)
    for arm in range(2):
        rotations = pk.Rotation.from_matrix(poses[:, arm, :3, :3])
        samples[10:, arm, :3, :3] = RotationSpline(t, rotations)(u).as_matrix()
    np.testing.assert_allclose(samples[9::10], poses, atol=1e-10, rtol=0)
    return samples.reshape(len(t), 10, 2, 4, 4)


def main(cache, root, export=None):
    bases = np.array(json.loads((root/'cross/manifest.json').read_text())['T_W_base'])
    anchor = pk.HOME.copy()
    anchor[:, 3] = -1.7
    for arm in (0, 1):
        for elbow in (-70, -90, -97):
            for offset in (-5, 0, 5):
                q = [offset, (1-2*arm)*17, 0, elbow, 0, (1-2*arm)*17, 0]
                fk = pk.MODEL.forward_kinematics(arm, np.radians(q))
                print(json.dumps(dict(arm=arm, input_deg=q, fk=list(fk))), flush=True)
    for row in map(json.loads, (root/'cross.jsonl').read_text().splitlines()):
        if row['anchor'] != -1.7 or 'runs' not in row:
            continue
        ep = row['ep']
        world = pk.build_target(np.load(cache/f'ep_{ep:03}.npy'), anchor, bases)
        sha = hashlib.sha256(world.tobytes()).hexdigest()
        assert sha == row['world_sha256']
        old = row['runs']['home']
        initial = np.array(old['projected_q'])
        if export is not None:
            with (export / f"ep{ep}.f64").open("xb") as f:
                world.astype("<f8").tofile(f)
            print(json.dumps(dict(ep=ep, frames=len(world), sha=sha, q_rad=initial.tolist())))
            continue
        for mode, factor in [('feedback', 1), ('linear', 1), ('spline', 1), ('spline', .1), ('spline', .01)]:
            opts = pk.native.PinkIKOptions()
            opts.position_tolerance = 1e-4 * factor
            opts.orientation_tolerance = 1e-3 * factor
            pk.MODEL = pk.native.PinkIKModel(opts)
            trace = []
            poses = np.linalg.inv(bases) @ world
            ticks = None if mode == 'feedback' else sample(poses, mode)
            result = pk.run(poses, initial, True, trace, segments=ticks)
            q = np.stack([initial] + [t[0] for t in trace])
            if mode == 'feedback':
                np.testing.assert_allclose(q, np.load(root/'cross'/old['trace'])['q_rad'], atol=1e-10, rtol=0)
            v = np.degrees(np.diff(q, axis=0))*pk.HZ
            a = np.diff(v, axis=0)*pk.HZ
            idx, arm, joint = map(int, np.unravel_index(abs(a).argmax(), a.shape))
            margin = np.minimum(q-pk.LOW, pk.HIGH-q)
            contact = np.argwhere(margin <= 1e-9)
            print(json.dumps(dict(ep=ep, mode=mode, factor=factor, sha=sha, peak_speed=float(abs(v).max()),
                       peak_acc=float(abs(a).max()), peak_jerk=float(abs(np.diff(a,axis=0)).max()*pk.HZ),
                       peak_at=[(idx+1)//10,(idx+1)%10,arm,joint+1],
                       first_limit_tick_arm_joint0=contact[0].tolist() if len(contact) else None,
                       **result), allow_nan=False), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
