#!/usr/bin/env python3
"""Offline QA gate for Xense UMI / N0-VTLA tactile episodes.

Checks NaN/Inf, tracker confidence (when the column exists), frame-to-frame
pose jumps, and a t=0 zero-contact rest gate on the first three tactile frames.
Does not talk to hardware or remote GPUs.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

import gento_umi_frame_bridge as bridge

LEFT_TCP = bridge.LEFT_TCP
RIGHT_TCP = bridge.RIGHT_TCP
HEAD_POSE = bridge.HEAD_POSE

SOURCE_TACTILE_KEYS = (
    "observation.images.left_tactile_left",
    "observation.images.left_tactile_right",
    "observation.images.right_tactile_left",
    "observation.images.right_tactile_right",
)
N0_TACTILE_KEYS = (
    "observation.image.left_wrist_left_tactile",
    "observation.image.left_wrist_right_tactile",
    "observation.image.right_wrist_left_tactile",
    "observation.image.right_wrist_right_tactile",
)

DEFAULT_MAX_STEP_M = 0.1
DEFAULT_MAX_STEP_DEG = 30.0
DEFAULT_MIN_TRACKER_CONFIDENCE = 0.5
DEFAULT_T0_DIFF_MEAN = 8.0
DEFAULT_T0_DIFF_STD = 12.0
DEFAULT_T0_REF_DIFF_MEAN = 15.0
T0_FRAME_COUNT = 3
_SERIAL_FINGER_RE = re.compile(r"(\d+)[msMS]?\s*$")


def parse_tactile_finger_from_serial(serial: str) -> Literal["left", "right"]:
    """Classify TacCap finger side from sensor serial, allowing trailing ``m``/``s`` suffix.

    Matches official ``xense-taccap-lerobot`` ``serial_discovery.py`` (odd=left, even=right)
    and fixes ``lerobot-xense`` ``side_rules.py:41`` failing on ``GSPS01A29Z0023m``.
    """
    match = _SERIAL_FINGER_RE.search(str(serial).strip())
    if not match:
        raise ValueError(f"cannot determine tactile finger from serial {serial!r}")
    return "left" if (int(match.group(1)) % 2 == 1) else "right"


def _read_parquets(directory: Path) -> pd.DataFrame:
    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {directory}")
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def _stack_vectors(series: pd.Series) -> np.ndarray:
    values = [np.asarray(item, dtype=np.float64).reshape(-1) for item in series.to_numpy()]
    return np.stack(values, axis=0)


def load_dataset_tables(root: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    data = _read_parquets(root / "data").sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    return info, data


def load_episodes_table(root: Path) -> pd.DataFrame | None:
    episodes_dir = root / "meta" / "episodes"
    if not episodes_dir.is_dir():
        return None
    files = sorted(episodes_dir.rglob("*.parquet"))
    if not files:
        return None
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def find_video_path(
    root: Path,
    video_key: str,
    *,
    chunk_index: int = 0,
    file_index: int = 0,
) -> Path | None:
    chunk_str = f"chunk-{int(chunk_index):03d}"
    file_str = f"file-{int(file_index):03d}.mp4"
    # Never substitute another file or chunk for a missing segment.
    base = root / "videos"
    dirs = [base / video_key / chunk_str, base / chunk_str / video_key]
    if chunk_index == 0:
        dirs.append(base / video_key)
    for name in (file_str, f"file-{int(file_index):03d}.npy"):
        for directory in dirs:
            path = directory / name
            if path.is_file():
                return path
    if chunk_index == file_index == 0:
        frames = base / video_key / "frames.npy"
        if frames.is_file():
            return frames
    return None


def resolve_episode_video_segment(
    root: Path,
    video_key: str,
    episode_index: int,
    *,
    episodes_df: pd.DataFrame | None,
    episode_start_row: int,
    episode_length: int,
    fps: float,
) -> dict[str, Any]:
    """Resolve the exact LeRobot v3 video file and timestamp/frame offset for one episode."""
    chunk_index = 0
    file_index = 0
    from_ts: float | None = None
    to_ts: float | None = None
    if episodes_df is not None and "episode_index" in episodes_df.columns:
        matched = episodes_df.loc[episodes_df["episode_index"] == episode_index]
        if not matched.empty:
            row = matched.iloc[0]
            c_col = f"videos/{video_key}/chunk_index"
            f_col = f"videos/{video_key}/file_index"
            from_col = f"videos/{video_key}/from_timestamp"
            to_col = f"videos/{video_key}/to_timestamp"
            if c_col in row.index and pd.notna(row[c_col]):
                chunk_index = int(row[c_col])
            if f_col in row.index and pd.notna(row[f_col]):
                file_index = int(row[f_col])
            if from_col in row.index and pd.notna(row[from_col]):
                from_ts = float(row[from_col])
            if to_col in row.index and pd.notna(row[to_col]):
                to_ts = float(row[to_col])
    if from_ts is None:
        from_ts = float(episode_start_row) / max(float(fps), 1e-6)
    if to_ts is None:
        to_ts = float(episode_start_row + episode_length) / max(float(fps), 1e-6)
    path = find_video_path(root, video_key, chunk_index=chunk_index, file_index=file_index)
    start_frame = int(round(from_ts * float(fps)))
    return {
        "path": path,
        "chunk_index": chunk_index,
        "file_index": file_index,
        "from_timestamp": from_ts,
        "to_timestamp": to_ts,
        "start_frame": start_frame,
    }


def _feature_hw(info: dict[str, Any], key: str) -> tuple[int, int]:
    feature = info.get("features", {}).get(key, {})
    shape = feature.get("shape") or [0, 0, 3]
    names = feature.get("names") or ["height", "width", "channels"]
    if names[:2] == ["height", "width"]:
        return int(shape[0]), int(shape[1])
    video_info = feature.get("info") or {}
    if "video.height" in video_info and "video.width" in video_info:
        return int(video_info["video.height"]), int(video_info["video.width"])
    return int(shape[0]), int(shape[1])


def probe_video_hw(path: Path) -> tuple[int, int] | None:
    """Read the actual stored frame size. Dry-run copies may not match info.json."""
    if path.suffix == ".npy":
        frames = np.load(path, mmap_mode="r")
        if frames.ndim >= 3:
            return int(frames.shape[1]), int(frames.shape[2])
        return None
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=height,width",
        "-of",
        "csv=p=0:s=x",
        str(path),
    ]
    probed = subprocess.run(command, check=False, capture_output=True, text=True)
    if probed.returncode != 0 or "x" not in probed.stdout:
        return None
    width_s, height_s = probed.stdout.strip().split("x")[:2]
    return int(height_s), int(width_s)


def decode_first_frames(
    path: Path,
    height: int,
    width: int,
    count: int = T0_FRAME_COUNT,
    *,
    start_time_s: float = 0.0,
    start_frame: int | None = None,
) -> np.ndarray:
    """Decode ``count`` frames starting at an episode's v3 offset (not always file frame 0)."""
    if path.suffix == ".npy":
        frames = np.load(path)
        if frames.ndim != 4:
            raise ValueError(f"{path} must be [T,H,W,C], got {frames.shape}")
        offset = int(start_frame or 0)
        sliced = np.asarray(frames[offset : offset + count], dtype=np.float64)
        if len(sliced) < count:
            raise RuntimeError(f"{path} at offset {offset} has {len(sliced)} frames, need {count}")
        return sliced
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid video size {height}x{width} for {path}")
    command = ["ffmpeg", "-v", "error"]
    if start_frame is not None and start_frame > 0:
        end_frame = int(start_frame) + int(count) - 1
        command.extend(
            [
                "-i",
                str(path),
                "-vf",
                f"select='between(n,{int(start_frame)},{end_frame})',setpts=N/TB",
                "-vsync",
                "0",
                "-vframes",
                str(count),
            ]
        )
    else:
        if start_time_s > 0.0:
            command.extend(["-ss", f"{float(start_time_s):.6f}"])
        command.extend(["-i", str(path), "-vframes", str(count)])
    command.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    decoded = subprocess.run(command, check=False, capture_output=True)
    if decoded.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed for {path}: {decoded.stderr.decode('utf-8', 'replace')}")
    expected = count * height * width * 3
    if len(decoded.stdout) < expected:
        got = len(decoded.stdout) // max(height * width * 3, 1)
        raise RuntimeError(f"{path} decoded {got} frames at offset {start_frame or start_time_s}, need {count}")
    frames = np.frombuffer(decoded.stdout[:expected], dtype=np.uint8).reshape(count, height, width, 3)
    return frames.astype(np.float64)


def max_frame_steps(poses: np.ndarray) -> tuple[float, float]:
    """Largest per-frame translation (m) and rotation (deg) of a [T, 9] track."""
    if len(poses) < 2:
        return 0.0, 0.0
    matrices = bridge.pose9_to_matrix(np.asarray(poses, dtype=np.float64))
    translation = np.linalg.norm(np.diff(matrices[:, :3, 3], axis=0), axis=-1)
    relative = np.einsum("tji,tjk->tik", matrices[:-1, :3, :3], matrices[1:, :3, :3])
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return float(translation.max()), float(np.degrees(np.arccos(cosine)).max())


def tactile_keys_for_info(info: dict[str, Any]) -> tuple[str, ...]:
    features = info.get("features", {})
    source = tuple(key for key in SOURCE_TACTILE_KEYS if key in features)
    if source:
        return source
    mapped = tuple(key for key in N0_TACTILE_KEYS if key in features)
    if mapped:
        return mapped
    return ()  # Derived marker_move overlays are not tactile baseline images.


def _finite_report(values: np.ndarray) -> dict[str, Any]:
    finite = np.isfinite(values)
    return {
        "ok": bool(finite.all()),
        "nan_count": int(np.isnan(values).sum()),
        "inf_count": int(np.isinf(values).sum()),
    }


def evaluate_t0_contact(
    frames: np.ndarray,
    *,
    max_mean: float = DEFAULT_T0_DIFF_MEAN,
    max_std: float = DEFAULT_T0_DIFF_STD,
    unloaded_reference: np.ndarray | None = None,
    max_ref_mean: float = DEFAULT_T0_REF_DIFF_MEAN,
) -> dict[str, Any]:
    """First-three-frame rest gate + optional unloaded reference comparison.

    High frame-to-frame diff detects active press/slip at t=0; comparing against
    ``unloaded_reference`` also catches steady pre-existing contact at t=0.
    """
    frames = np.asarray(frames, dtype=np.float64)
    if frames.shape[0] < T0_FRAME_COUNT:
        return {
            "ok": False,
            "reason": f"need {T0_FRAME_COUNT} frames, got {frames.shape[0]}",
            "diff_mean": None,
            "diff_std": None,
            "ref_diff_mean": None,
        }
    diffs = np.abs(np.diff(frames[:T0_FRAME_COUNT], axis=0))
    diff_mean = float(diffs.mean())
    diff_std = float(diffs.std())
    ref_diff_mean: float | None = None
    ref_ok = True
    if unloaded_reference is not None:
        ref = np.asarray(unloaded_reference, dtype=np.float64)
        if ref.shape != frames[0].shape:
            raise ValueError(f"unloaded_reference shape {ref.shape} != frame shape {frames[0].shape}")
        ref_diff_mean = float(np.abs(frames[0] - ref).mean())
        ref_ok = ref_diff_mean <= max_ref_mean
    still_ok = diff_mean <= max_mean and diff_std <= max_std
    ok = still_ok and ref_ok
    reason = None
    if not still_ok:
        reason = "t=0 tactile frames are not a still zero-contact baseline"
    elif not ref_ok:
        reason = f"t=0 tactile frame differs from unloaded reference (mean={ref_diff_mean:.2f} > {max_ref_mean:.2f})"
    return {
        "ok": ok,
        "diff_mean": diff_mean,
        "diff_std": diff_std,
        "ref_diff_mean": ref_diff_mean,
        "max_mean": max_mean,
        "max_std": max_std,
        "max_ref_mean": max_ref_mean,
        "reason": reason,
    }


def run_qa(
    root: Path | str,
    *,
    max_step_m: float = DEFAULT_MAX_STEP_M,
    max_step_deg: float = DEFAULT_MAX_STEP_DEG,
    min_tracker_confidence: float = DEFAULT_MIN_TRACKER_CONFIDENCE,
    t0_diff_mean: float = DEFAULT_T0_DIFF_MEAN,
    t0_diff_std: float = DEFAULT_T0_DIFF_STD,
) -> dict[str, Any]:
    if not 0 <= min_tracker_confidence <= 1:
        raise ValueError("min_tracker_confidence must be in [0, 1]")
    root = Path(root)
    info, data = load_dataset_tables(root)
    episodes_df = load_episodes_table(root)
    fps = float(info.get("fps", 30.0))
    states = _stack_vectors(data["observation.state"])
    actions = _stack_vectors(data["action"])
    episode_ids = [int(value) for value in np.unique(data["episode_index"].to_numpy())]
    tactile_keys = tactile_keys_for_info(info)
    has_confidence = "observation.tracker_confidence" in data.columns

    episodes: list[dict[str, Any]] = []
    for episode in episode_ids:
        rows = np.flatnonzero(data["episode_index"].to_numpy() == episode)
        state = states[rows]
        action = actions[rows]
        checks: dict[str, Any] = {}
        reasons: list[str] = []

        state_finite = _finite_report(state)
        action_finite = _finite_report(action)
        checks["finite_state"] = state_finite
        checks["finite_action"] = action_finite
        if not state_finite["ok"] or not action_finite["ok"]:
            reasons.append("NaN/Inf in observation.state or action")

        if has_confidence:
            confidence = _stack_vectors(data.loc[rows, "observation.tracker_confidence"])
            conf_finite = _finite_report(confidence)
            conf_min = float(np.min(confidence)) if confidence.size else float("nan")
            unreported = bool(confidence.size and np.all(confidence == -1))
            conf_ok = bool(conf_finite["ok"] and conf_min >= min_tracker_confidence)
            checks["tracker_confidence"] = {
                "present": True,
                "ok": conf_ok,
                "status": "unreported_minus_one" if unreported else ("valid" if conf_ok else "invalid"),
                "min": conf_min,
                "threshold": min_tracker_confidence,
                **{k: conf_finite[k] for k in ("nan_count", "inf_count")},
            }
            if unreported:
                reasons.append("tracker confidence unreported (all -1)")
            elif not conf_ok:
                reasons.append("tracker confidence below threshold or non-finite")
        else:
            checks["tracker_confidence"] = {
                "present": False,
                "status": "absent",
                "ok": True,
                "note": "column absent; jump gate still applied",
            }

        jump_ok = True
        jump_detail: dict[str, Any] = {}
        pose_dim = state.shape[-1]
        pose_slices = [("left", LEFT_TCP), ("right", RIGHT_TCP)]
        if pose_dim >= 29:
            pose_slices.append(("head", HEAD_POSE))
        for name, tcp in pose_slices:
            if pose_dim < tcp.stop:
                continue
            step_m, step_deg = max_frame_steps(state[:, tcp])
            jump_detail[name] = {"step_m": step_m, "step_deg": step_deg}
            if step_m > max_step_m or step_deg > max_step_deg:
                jump_ok = False
        checks["pose_jump"] = {
            "ok": jump_ok,
            "max_step_m": max_step_m,
            "max_step_deg": max_step_deg,
            "tracks": jump_detail,
        }
        if not jump_ok:
            reasons.append("frame-to-frame pose jump exceeds threshold")

        t0_ok = True
        t0_detail: dict[str, Any] = {}
        if not tactile_keys:
            t0_ok = False
            t0_detail["reason"] = "no tactile video keys"
        for key in tactile_keys:
            seg = resolve_episode_video_segment(
                root,
                key,
                episode,
                episodes_df=episodes_df,
                episode_start_row=int(rows[0]),
                episode_length=int(len(rows)),
                fps=fps,
            )
            path = seg["path"]
            if path is None:
                t0_ok = False
                t0_detail[key] = {"ok": False, "reason": "tactile video missing"}
                continue
            probed = probe_video_hw(path)
            height, width = probed if probed is not None else _feature_hw(info, key)
            try:
                frames = decode_first_frames(
                    path,
                    height,
                    width,
                    start_time_s=seg["from_timestamp"],
                    start_frame=seg["start_frame"],
                )
                result = evaluate_t0_contact(frames, max_mean=t0_diff_mean, max_std=t0_diff_std)
                result["from_timestamp"] = seg["from_timestamp"]
                result["start_frame"] = seg["start_frame"]
            except Exception as exc:  # noqa: BLE001 - QA records the decode failure
                result = {"ok": False, "reason": str(exc), "diff_mean": None, "diff_std": None}
            t0_detail[key] = result
            if not result["ok"]:
                t0_ok = False
        checks["t0_zero_contact"] = {"ok": t0_ok, "streams": t0_detail}
        if not t0_ok:
            reasons.append("t=0 zero-contact baseline failed")

        passed = not reasons
        episodes.append(
            {
                "episode_index": episode,
                "n_frames": int(len(rows)),
                "passed": passed,
                "reasons": reasons,
                "checks": checks,
            }
        )

    n_total = len(episodes)
    n_passed = sum(1 for item in episodes if item["passed"])
    report = {
        "dataset": str(root),
        "n_episodes": n_total,
        "n_passed": n_passed,
        "n_failed": n_total - n_passed,
        "pass_rate": (n_passed / n_total) if n_total else 0.0,
        "thresholds": {
            "max_step_m": max_step_m,
            "max_step_deg": max_step_deg,
            "min_tracker_confidence": min_tracker_confidence,
            "t0_diff_mean": t0_diff_mean,
            "t0_diff_std": t0_diff_std,
            "t0_frames": T0_FRAME_COUNT,
        },
        "tracker_confidence_present": has_confidence,
        "unreported_tracker_episode_indices": [
            item["episode_index"] for item in episodes
            if item["checks"]["tracker_confidence"]["status"] == "unreported_minus_one"
        ],
        "tactile_keys": list(tactile_keys),
        "episodes": episodes,
        "failed_episode_indices": [item["episode_index"] for item in episodes if not item["passed"]],
    }
    return report


def write_report(report: dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QA gate for UMI tactile LeRobot datasets")
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-step-m", type=float, default=DEFAULT_MAX_STEP_M)
    parser.add_argument("--max-step-deg", type=float, default=DEFAULT_MAX_STEP_DEG)
    parser.add_argument("--min-tracker-confidence", type=float, default=DEFAULT_MIN_TRACKER_CONFIDENCE)
    parser.add_argument("--t0-diff-mean", type=float, default=DEFAULT_T0_DIFF_MEAN)
    parser.add_argument("--t0-diff-std", type=float, default=DEFAULT_T0_DIFF_STD)
    args = parser.parse_args(argv)
    report = run_qa(
        args.src,
        max_step_m=args.max_step_m,
        max_step_deg=args.max_step_deg,
        min_tracker_confidence=args.min_tracker_confidence,
        t0_diff_mean=args.t0_diff_mean,
        t0_diff_std=args.t0_diff_std,
    )
    out = args.out or (args.src / "meta" / "qa_tactile_gate.json")
    write_report(report, out)
    print(
        json.dumps(
            {
                "n_episodes": report["n_episodes"],
                "n_passed": report["n_passed"],
                "pass_rate": report["pass_rate"],
                "failed_episode_indices": report["failed_episode_indices"],
                "report": str(out),
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["n_failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
