"""Check reported counts from published summaries. No SDK, robot or raw data required."""

import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def records(name):
    rows = [json.loads(line) for line in (BASE / name).read_text(encoding="utf-8").splitlines()]
    data = {r["id"]: r for r in rows}
    if len(rows) != len(data):
        raise ValueError(f"Duplicate episode in {name}")
    return data


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that checks are enabled")
    with (BASE / "episodes.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    episodes = {r["dataset"] + "_" + r["episode"]: r for r in rows}
    assert len(episodes) == len(rows) == 310
    assert sum(int(r["source_frames"]) for r in rows) == 86966
    assert sum(float(r["max_displacement_m"]) > 0.35 for r in rows) == 286
    shortlist = load("shortlist.json")
    for mode, planned, complete, candidates in [("fold", 22, 10, 9), ("shared", 23, 0, 0), ("axis", 23, 12, 8)]:
        gate = "shared" if mode == "axis" else mode
        attempted = {k for k, r in episodes.items() if r[gate] == "PASS"}
        assert len(attempted) == planned
        assert attempted == {k for k, r in episodes.items() if r[mode + "_IK"] != "not_run"}
        solved = {k for k in attempted if episodes[k][mode + "_IK"] == "complete"}
        assert len(solved) == complete
        if mode == "shared":
            assert all(episodes[k]["shared_IK"] == "initial" for k in attempted)
            continue
        selected = {k for k, r in episodes.items() if r[mode + "_candidate"] == "True"}
        assert len(selected) == candidates and selected <= solved
        assert selected == set(shortlist[mode])
    both = set(shortlist["fold"]) & set(shortlist["axis"])
    gap, drift, home, relative = [records(n + ".jsonl") for n in ("gap", "drift", "home", "relative")]
    assert len(both) == 8 and both == set(shortlist["both"]) == gap.keys() == drift.keys() == relative.keys()
    assert len(home) == 23 and sum(r["over"] for r in home.values()) == 6134
    assert sum(gap[k]["n"] for k in both) == 78928
    for k in both:
        assert gap[k]["n"] == home[k]["n"] == drift[k]["full"]["stop"] == relative[k]["n"]
        assert gap[k]["low"] == sum(s["stop"] - s["start"] for s in drift[k]["low"])
    assert sum(home[k]["over"] for k in both) == 350
    assert round(max(abs(x["full"]["mm"]) for x in drift.values()), 3) == 53.009
    windows = [s for x in drift.values() for s in x["low"]]
    assert len(windows) == 10 and sum(s["stop"] - s["start"] for s in windows) == 24650
    assert round(max(abs(s["mm"]) for s in windows), 3) == 34.086
    assert round(load("candidate.json")["peak_accel_dps2"], 2) == 261.28
    print("Verified 310 episodes, 9 fold / 8 axis candidates, 8 paired traces, 10 low-opening intervals.")


if __name__ == "__main__":
    main()
