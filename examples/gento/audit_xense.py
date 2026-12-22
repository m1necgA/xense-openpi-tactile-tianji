"""Compare Xense local arms (A), Gento world (B), gated Xense in W (C). CPU mock only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame, rebase_umi_dataset as xense
from replay import (MockTianjiBackend, SafetyConfig, SafetyGateError, SafetyGates,
                    TianjiReplay, TianjiReplayAgent, load_lerobot_episode)
from replay_agent import resample_poses
from tianji_frames import HEAD_POSE, LEFT_TCP, RIGHT_TCP, matrix_to_pose9, pose9_to_matrix

ARMS = (("left", LEFT_TCP, .22), ("right", RIGHT_TCP, -.22))


def errors(a, b):
    mm, deg = np.zeros(len(a)), np.zeros(len(a))
    for _, tcp, _ in ARMS:
        x, y = pose9_to_matrix(a[:, tcp]), pose9_to_matrix(b[:, tcp])
        mm = np.maximum(mm, 1000 * np.linalg.norm(x[:, :3, 3] - y[:, :3, 3], axis=1))
        delta = x[:, :3, :3].transpose(0, 2, 1) @ y[:, :3, :3]
        deg = np.maximum(deg, np.degrees(Rotation.from_matrix(delta).magnitude()))
    grip = np.abs(a[:, [9, 19]] - b[:, [9, 19]]).max(axis=1)
    diff = np.flatnonzero((mm > 1e-9) | (deg > 1e-9) | (grip != 0))
    return dict(mm=float(mm.max()), deg=float(deg.max()), grip=float(grip.max()),
                first=int(diff[0]) if len(diff) else None)


def compare(x, yaw, speed, home=None):
    cfg = SafetyConfig.from_yaml(Path(__file__).parent / "recipes/tianji-marvin.template.yaml")
    cfg.speed_scale = speed
    local = {}
    anchors = {}
    limits = xense.Args()
    rejected = []
    for side, tcp, offset in ARMS:
        step, turn = xense.max_frame_steps(x[:, tcp])
        if step > limits.max_step_m or turn > limits.max_step_deg:
            rejected.append(f"{side} step {step:.6f} m / {turn:.6f} deg")
        getattr(cfg, f"T_world_{side}_base")[1, 3] = offset
        anchors[side] = gripper_frame.pose9_to_matrix(x[0, tcp])
    gates = SafetyGates(cfg)
    for i, (side, _, _) in enumerate(ARMS):
        if home is None:
            local[side] = np.eye(4)
            local[side][:3, 3] = [.35, 0, .25]
        else:
            local[side] = gates.world_to_sdk(side, home[i])
    angle = yaw
    if angle is None:
        angle = xense.heading(gripper_frame.pose9_to_matrix(x[0, HEAD_POSE])[:3, :3]) if x.shape[1] >= 29 else 0.
    a = xense.rebase_vectors(x, anchors, local, angle)
    for side, tcp, _ in ARMS:
        base = getattr(cfg, f"T_world_{side}_base")
        a[:, tcp] = matrix_to_pose9(base @ pose9_to_matrix(a[:, tcp]))
    a = resample_poses(a, speed)
    row = dict(yaw_override=yaw, yaw_a=angle, speed=speed, frames=len(a), submitted=0)
    row["A"] = ", ".join(rejected) or "PASS"
    plans = {} if rejected else {"A": a}
    for key, mode in (("B", "gento"), ("C", "xense-session")):
        mock = MockTianjiBackend(local["left"], local["right"])
        agent = TianjiReplayAgent(gates, retarget=mode, yaw_rad=yaw)
        try:
            result = TianjiReplay(mock, gates, agent).run(x)
        except (SafetyGateError, ValueError) as exc:
            row[key] = str(exc)
        else:
            assert result["dry_run"] and result["submitted"] == 0
            row[key] = "PASS"
            row["yaw_" + key] = result["yaw_rad"]
            plans[key] = result["plan"]
            for prev in list(plans)[:-1]:
                row[prev + key] = errors(plans[prev], plans[key])
        assert not mock.commands
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--cache-home", type=Path, help="20D ep_cache_23 with matching simulated W homes")
    args = parser.parse_args()
    for root in args.roots:
        if args.cache_home:
            home = np.array(json.loads(args.cache_home.read_text())["home"])
            for ep in range(23):
                path = root / f"ep_{ep:03}.npy"
                x = np.load(path, allow_pickle=False)
                if x.ndim != 2 or x.shape[1] != 20 or len(x) < 2 or not np.isfinite(x).all():
                    raise ValueError(f"invalid cached episode {ep}")
                for yaw in (0., None):
                    for speed in (1., .2):
                        row = compare(x, yaw, speed, home)
                        print(json.dumps(dict(dataset=root.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                              episode=ep, source=len(x), **row), allow_nan=False), flush=True)
            continue
        info = json.loads((root / "meta/info.json").read_text())
        hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted((root / "data").rglob("*.parquet"))}
        episodes = range(info["total_episodes"]) if args.episode is None else [args.episode]
        for ep in episodes:
            x = load_lerobot_episode(root, ep, xense=True)
            for yaw in (None, 0.0):
                for speed in (1., .25):
                    row = compare(x, yaw, speed)
                    print(json.dumps(dict(dataset=root.name, sha256=hashes, episode=ep, source=len(x), **row),
                                     allow_nan=False), flush=True)
                    if row["B"] != "PASS" and row["C"] != "PASS":
                        break  # No admitted plan to resample.
