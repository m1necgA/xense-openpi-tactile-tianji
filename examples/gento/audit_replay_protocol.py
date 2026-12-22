"""Read-only comparison. Never pass action tails or Flexiv axes to Gento plans."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_xense import ARMS, errors
from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as dataset
from examples.xtac_umi_bi_flexiv_rizon4_rt import replay_agent as flexiv
from replay import load_lerobot_episode
from replay_agent import resample_poses
from tianji_frames import HEAD_POSE, matrix_to_pose9, pose9_to_matrix


def compare(root, episode):
    raw = load_lerobot_episode(root, episode, xense=True)
    ep = flexiv.load_episode(root, episode)
    np.testing.assert_array_equal(raw[:, :20], ep.states)
    if not np.isfinite(ep.actions).all() or len(raw) < 2:
        raise ValueError("expected finite actions and at least two states")
    anchors = {side: pose9_to_matrix(raw[0, tcp]) for side, tcp, _ in ARMS}
    # Identical numerical TCP home in separate simulated local Worlds.
    home = np.eye(4)
    home[:3, 3] = [.35, 0, .25]
    home20 = np.tile(np.r_[matrix_to_pose9(home), 0.], 2)
    homes = dict.fromkeys(anchors, home)
    head = dataset.heading(pose9_to_matrix(raw[0, HEAD_POSE])[:3, :3]) if raw.shape[1] >= 29 else 0.
    estimate = flexiv.estimate_yaw(ep.states[0], home20)
    try:
        flexiv.UmiReplayAgent(ep)._build(home20)
    except ValueError as exc:
        auto = str(exc)
    else:
        auto = "accepted by Flexiv only"
    local = dataset.rebase_vectors(raw, anchors, homes, head)
    for speed in (1., .25):
        states = resample_poses(local, speed)
        # Match Rz(-head) with Replay's positive applied rotation. No auto override in Gento.
        actions = flexiv.build_plan(ep, home20, -head, speed)
        common = len(states) - 1
        assert len(actions) == common + int(1 / speed)
        yield dict(dataset=root.name, episode=episode, width=raw.shape[1], fps=ep.fps,
                   source=len(raw), speed=speed, head_removed_rad=head, fixed_replay_rad=-head,
                   flexiv_estimate=vars(estimate), flexiv_auto=auto,
                   states_with_home=len(states), actions_without_home=len(actions),
                   common=common, aligned=errors(states[1:], actions[:common]),
                   official_grid=errors(flexiv._resample(local, speed), actions[:common]),
                   unshifted=errors(states, actions[:len(states)]),
                   unknown_tail_from=common, endpoint=errors(states[-1:], actions[-1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    for root in args.roots:
        for row in compare(root, args.episode):
            print(json.dumps(row, allow_nan=False))
