"""Offline 29D mirrored-v1 replay audit. Never constructs a hardware backend."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay import MockTianjiBackend, SafetyConfig, SafetyGateError, SafetyGates, TianjiReplayAgent, run_from_yaml
from tianji_frames import HEAD_POSE, pose9_to_matrix


def scan(root, out):
    info = json.loads((root / "meta/info.json").read_text())
    if info["tcp_frame_convention"] != "mirrored-v1" or info["fps"] != 30:
        raise ValueError("requires mirrored-v1 and 30 Hz")
    files = sorted((root / "data").rglob("*.parquet"))
    columns = ["episode_index", "frame_index", "timestamp", "observation.state"]
    table = pd.concat([pd.read_parquet(f, columns=columns) for f in files])
    if len(table) != info["total_frames"] or table.episode_index.nunique() != info["total_episodes"]:
        raise ValueError("metadata count mismatch")
    cfg = SafetyConfig.from_yaml(Path(__file__).parent / "recipes/tianji-marvin.template.yaml")
    mock = MockTianjiBackend()
    agent = TianjiReplayAgent(SafetyGates(cfg), speed_scale=1.)
    rows = []
    saved = False
    for ep, data in table.groupby("episode_index"):
        data = data.sort_values("frame_index")
        x = np.stack(data["observation.state"]).astype(float)
        row = dict(dataset=root.name, episode=int(ep), frames=len(x), elevation_deg=None, status="PASS", reason="")
        try:
            if x.shape != (len(data), 29) or not np.isfinite(x).all():
                raise ValueError("invalid state")
            if not np.all(np.diff(data.frame_index) == 1) or not np.isfinite(data.timestamp).all() or not np.all(np.diff(data.timestamp) > 0):
                raise ValueError("invalid frame or timestamp sequence")
            z = pose9_to_matrix(x[0, HEAD_POSE])[2, 0]
            row["elevation_deg"] = np.degrees(np.arcsin(abs(z)))
            plan = agent.build_plan(x, mock.left_tcp, mock.right_tcp)
        except (ValueError, SafetyGateError) as err:
            row["reason"] = str(err)
            row["status"] = err.gate if isinstance(err, SafetyGateError) else "input"
            for pattern, label in [("heading elevation", "heading"), ("source step", "jump"), ("displacement", "reach")]:
                if pattern in str(err):
                    row["status"] = label
        else:
            replay = run_from_yaml("dry-run", x)
            assert replay["dry_run"] and replay["submitted"] == replay["backend_commands"] == 0
            np.testing.assert_allclose(replay["plan"][::4], plan.frames20, atol=1e-7)
            row.update(plan_frames=len(replay["plan"]), yaw_deg=np.degrees(plan.yaw_rad), submitted=0)
            if not saved:
                pd.DataFrame(np.column_stack((data.frame_index, x[:, :3], x[:, 10:13], plan.frames20[:, :3],
                                             plan.frames20[:, 10:13])),
                             columns=["frame"] + [f"{s}_{v}_m" for s in ("umi_L","umi_R","tcp_L","tcp_R") for v in "xyz"]
                             ).to_csv(out / f"{root.name}-ep{ep}.csv", index=False)
                saved = True
        rows.append(row)
    sources = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in [root / "meta/info.json", *files]}
    return rows, sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    records, hashes = [], {}
    for dataset in args.roots:
        results, inputs = scan(dataset, args.out)
        records.extend(results)
        hashes.update(inputs)
        print(dataset.name, pd.Series([r["status"] for r in results]).value_counts().to_dict(), flush=True)
    pd.DataFrame(records).to_csv(args.out / "episodes.csv", index=False)
    (args.out / "inputs.json").write_text(json.dumps(hashes, indent=2))
