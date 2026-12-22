"""Check exact action shifts and compare Gento head/hand yaw without fallback."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay import MockTianjiBackend
from replay_agent import TianjiReplayAgent, estimate_yaw_from_hands
from safety_gates import SafetyConfig, SafetyGates, SafetyGateError
from tianji_frames import HEAD_POSE, LEFT_TCP, RIGHT_TCP, yaw_from_head_pose9


def audit(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"input changed: {path}")
    backend = MockTianjiBackend()
    homes = (backend.left_tcp, backend.right_tcp)
    recipe = Path(__file__).resolve().parents[1]/'recipes/tianji-marvin.template.yaml'
    agent = TianjiReplayAgent(SafetyGates(SafetyConfig.from_yaml(recipe)), speed_scale=1.)
    table = pd.read_parquet(path, columns=['episode_index', 'frame_index', 'observation.state', 'action'])
    for ep, group in table.groupby('episode_index'):
        group = group.sort_values('frame_index')
        x = np.stack(group['observation.state'])
        action = np.stack(group['action'])
        if (x.shape != (len(group), 29) or len(x) < 2 or action.shape != x.shape
                or not np.isfinite(x).all() or not np.isfinite(action).all()
                or not np.all(np.diff(group.frame_index) == 1)):
            raise ValueError(f"invalid episode {ep} in {path}")
        row = dict(dataset=path.parents[2].name, episode=ep, sha=sha, frames=len(x),
                   next_equal=(action[:-1] == x[1:]).all(axis=1).sum(),
                   current_equal=(action == x).all(axis=1).sum(),
                   last_equal=int((action[-1] == x[-1]).all()))
        hand, spread = estimate_yaw_from_hands(x[0, LEFT_TCP], x[0, RIGHT_TCP], *homes)
        row.update(hand_deg=np.degrees(hand), spread_deg=spread)
        try:
            head = yaw_from_head_pose9(x[0, HEAD_POSE])
        except ValueError as exc:
            row['head_reject'] = str(exc)
        else:
            row.update(head_deg=np.degrees(head), delta_deg=np.degrees(np.angle(np.exp(1j*(hand-head)))))
        plans = {}
        for name in ('head', 'hand'):
            try:
                plans[name] = agent.build_plan(x, *homes, yaw_from_head=name == 'head').frames20
                row[name] = 'pass'
            except (ValueError, SafetyGateError) as exc:
                row[name] = str(exc)
        if len(plans) == 2:
            diff = plans['head'] - plans['hand']
            row['max_tcp_delta_mm'] = 1000 * max(np.linalg.norm(diff[:, side.start:side.start+3], axis=1).max()
                                                  for side in (LEFT_TCP, RIGHT_TCP))
        yield row


if __name__ == '__main__':
    files = json.loads(Path(sys.argv[1]).read_text())
    records = [r for path, sha in files.items() if path.endswith('.parquet')
               for r in audit(Path(path), sha)]
    df = pd.DataFrame(records)
    if df.duplicated(['dataset', 'episode']).any():
        raise ValueError("duplicate or split episode; group shards before audit")
    df.to_csv(sys.argv[2], index=False)
