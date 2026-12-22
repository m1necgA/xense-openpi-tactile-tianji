"""Source observations only. Keep frame zero as anchor across all intervals."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ref = json.loads(Path("displacement_m.json").read_text())
counts = {f"{r['dataset']}_{r['ep']}": r["n"] for r in map(json.loads, open("paired.jsonl"))}
rows = []
for meta in sorted(Path.home().glob("Downloads/flip_processed/raw/**/meta/info.json")):
    root = meta.parents[1]
    info = json.loads(meta.read_text())
    assert info["tcp_frame_convention"] == "mirrored-v1" and info["fps"] == 30
    assert pd.read_parquet(meta.with_name("tasks.parquet")).index.tolist() == ["flip"]
    cols = ["frame_index", "episode_index", "timestamp", "observation.state"]
    data = pd.concat(pd.read_parquet(p, columns=cols) for p in (root/"data").rglob("*.parquet"))
    for ep, group in data.groupby("episode_index"):
        key = f"{root.name}_{ep}"
        s = group.sort_values("frame_index")
        n = counts[key]
        assert np.array_equal(s.frame_index, np.arange(n))
        t = s.timestamp.to_numpy(dtype=float)
        assert np.isfinite(t).all() and (np.diff(t) > 0).all()
        x = np.stack(s["observation.state"]).astype(float)
        p = np.stack([x[:, :3], x[:, 10:13]], axis=1)
        d = np.linalg.norm(p-p[:1], axis=-1)
        assert abs(d.max()-ref[key]) < 1e-10
        left, right = (d > .35).T
        over = left | right
        edges = np.flatnonzero(np.diff(np.r_[False, over, False]))
        runs = edges.reshape(-1, 2)
        first = int(edges[0]) if edges.size else None
        rows.append(dict(episode=key, frames=n, peak_mm=d.max()*1000,
                         first=first, first_s=t[first]-t[0] if edges.size else None,
                         left=int(left.sum()), right=int(right.sum()), both=int((left & right).sum()),
                         over=int(over.sum()), fraction=over.mean(), end=bool(over[-1]),
                         longest=max((int(b-a) for a,b in runs), default=0), runs=runs.tolist()))
assert len(rows) == len(ref) == len(counts) == 310 and {r["episode"] for r in rows} == set(ref)
assert sum(r["frames"] for r in rows) == 86966 and sum(r["over"] > 0 for r in rows) == 286
for row in sorted(rows, key=lambda r:r["episode"]):
    print(json.dumps(row, allow_nan=False))
