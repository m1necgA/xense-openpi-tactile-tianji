"""Audit one configuration of 7-DOF-per-arm long-form joints.csv, offline only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from safety_gates import DEFAULT_MAX_JOINT_STEP_DEG, DEFAULT_MAX_JOINT_VELOCITY_DEG_S


def audit(df):
    keys = ["dataset", "episode", "arm", "joint"]
    numeric = ["episode", "joint", "frame", "t_s", "lower_rad", "upper_rad", "ik_ok"]
    df = df.sort_values(keys + ["frame"]).copy()
    if df.empty or df.dataset.isna().any() or not np.isfinite(df[numeric]).all().all():
        raise ValueError("empty input or non-finite metadata")
    for col in ("episode", "joint", "frame"):
        if (df[col] < 0).any() or (df[col] % 1 != 0).any():
            raise ValueError(f"invalid {col}")
    if not df.arm.isin(["L", "R"]).all() or not df.joint.between(1, 7).all():
        raise ValueError("expected L/R and joint 1..7")
    if df.duplicated(keys + ["frame"]).any() or (df.lower_rad >= df.upper_rad).any():
        raise ValueError("duplicate sample or reversed limits")
    frames = df.groupby(["dataset", "episode", "frame"])
    if (frames.size() != 14).any() or (frames.t_s.nunique() != 1).any():
        raise ValueError("each frame needs 14 synchronized joint samples")
    if not df.ik_ok.isin([0, 1]).all() or not np.isfinite(df.loc[df.ik_ok == 1, "q_rad"]).all():
        raise ValueError("invalid IK status or missing solved position")
    series = df.groupby(keys)
    dt = series.t_s.diff()
    if (dt <= 0).any() or (series.frame.diff().dropna() != 1).any():
        raise ValueError("non-increasing time or missing frame")
    df["ik_failed"] = df.ik_ok.eq(0)
    df.loc[df.ik_failed, "q_rad"] = np.nan
    df["margin_deg"] = np.degrees(np.minimum(df.q_rad - df.lower_rad, df.upper_rad - df.q_rad))
    df["step_deg"] = np.degrees(series.q_rad.diff().abs())
    df["speed_deg_s"] = df.step_deg / dt
    df["over_step"] = df.step_deg > DEFAULT_MAX_JOINT_STEP_DEG + 1e-9
    df["over_speed"] = df.speed_deg_s > DEFAULT_MAX_JOINT_VELOCITY_DEG_S + 1e-6
    df["over_limit"] = df.margin_deg < 0
    return df


if __name__ == "__main__":
    src = Path(sys.argv[1])
    result = audit(pd.read_csv(src))
    flags = ["ik_failed", "over_step", "over_speed", "over_limit"]
    events = result[result[flags].any(axis=1)].sort_values(["dataset", "episode", "frame", "arm", "joint"])
    events.to_csv(src.with_suffix(".events.csv"), index=False)
    print("observed arm-frames", len(result) // 7, "valid joint transitions", result.step_deg.count())
    print(result.groupby(["dataset", "episode", "arm", "frame"])[flags].max().sum())
