#!/usr/bin/env python3
"""Convert Xense LeRobot UMI datasets to A800 N0-VTLA ``xtac_umi_g1_29d``.

Contract:
- keep the official ``mirrored-v1`` recording (left-hand flip already stored);
  never apply ``diag(1, -1, -1)`` or ``MIRROR_XZ`` at runtime
- Head-0 anchor is the backpack pure-yaw export ``Rz(-yaw0)``; gravity Z stays up
- 29D state/action pad to 32D with ``action_mask[0:29]=True``, ``[29:32]=False``
- seven singular N0 image keys; head eye chosen only by ``--head-camera``
- GOP=30 re-encode plan: RGB 224x168 crf 23, tactile 224x128 crf 18
- tactile hflip only with ``--legacy-pc-hflip`` (pre xense-taccap-lerobot v0.1.6)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

import gento_umi_frame_bridge as bridge
import qa_tactile_gate as qa

CANONICAL_DIM = 32
SOURCE_DIM_29 = 29
SOURCE_DIM_41 = 41
ASSET_ID = "xtac_umi_g1_29d"
TCP_CONVENTION = "mirrored-v1"
SAME_AXES_CONVENTION = "same-axes"
VALID_TCP_CONVENTIONS = (TCP_CONVENTION, SAME_AXES_CONVENTION)
TACTILE_ORIENTATIONS = ("rot90", "legacy_transpose")
LEGACY_DRIVER_CUTOFF = "0.1.6"

HEAD_CAMERA_CHOICES = ("head_right", "head_left")

SOURCE_RGB_KEYS = {
    "left_wrist": "observation.images.left_wrist",
    "right_wrist": "observation.images.right_wrist",
    "head_left": "observation.images.head_left",
    "head_right": "observation.images.head_right",
}
SOURCE_TACTILE_TO_N0 = {
    "observation.images.left_tactile_left": "observation.image.left_wrist_left_tactile",
    "observation.images.left_tactile_right": "observation.image.left_wrist_right_tactile",
    "observation.images.right_tactile_left": "observation.image.right_wrist_left_tactile",
    "observation.images.right_tactile_right": "observation.image.right_wrist_right_tactile",
}
N0_RGB_FROM_SOURCE = {
    "observation.images.left_wrist": "observation.image.left_wrist_view",
    "observation.images.right_wrist": "observation.image.right_wrist_view",
}
N0_IMAGE_KEYS = (
    "observation.image.third_view",
    "observation.image.left_wrist_view",
    "observation.image.right_wrist_view",
    "observation.image.left_wrist_left_tactile",
    "observation.image.left_wrist_right_tactile",
    "observation.image.right_wrist_left_tactile",
    "observation.image.right_wrist_right_tactile",
)

RGB_REENCODE = {"width": 224, "height": 168, "crf": 23, "gop": 30}
TACTILE_REENCODE = {"width": 224, "height": 128, "crf": 18, "gop": 30}

STATE_NAMES_29 = [
    "left_tcp.x",
    "left_tcp.y",
    "left_tcp.z",
    "left_tcp.r1",
    "left_tcp.r2",
    "left_tcp.r3",
    "left_tcp.r4",
    "left_tcp.r5",
    "left_tcp.r6",
    "left_gripper.pos",
    "right_tcp.x",
    "right_tcp.y",
    "right_tcp.z",
    "right_tcp.r1",
    "right_tcp.r2",
    "right_tcp.r3",
    "right_tcp.r4",
    "right_tcp.r5",
    "right_tcp.r6",
    "right_gripper.pos",
    "head.x",
    "head.y",
    "head.z",
    "head.r1",
    "head.r2",
    "head.r3",
    "head.r4",
    "head.r5",
    "head.r6",
]
STATE_NAMES_32 = STATE_NAMES_29 + ["pad.29", "pad.30", "pad.31"]


class AdapterError(ValueError):
    """Raised when a dataset violates the N0 / mirrored-v1 conversion contract."""


def _read_parquets(directory: Path) -> pd.DataFrame:
    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise AdapterError(f"no parquet files under {directory}")
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def _stack_vectors(series: pd.Series) -> np.ndarray:
    return np.stack([np.asarray(item, dtype=np.float64).reshape(-1) for item in series.to_numpy()], axis=0)


def load_info(root: Path) -> dict[str, Any]:
    path = root / "meta" / "info.json"
    if not path.is_file():
        raise AdapterError(f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def source_driver_record(info: dict[str, Any]) -> dict[str, Any]:
    version = (
        info.get("driver_version")
        or info.get("recorder_version")
        or info.get("taccap_lerobot_version")
        or info.get("collection_version")
    )
    return {
        "collection_stack": info.get("collection_stack"),
        "codebase_version": info.get("codebase_version"),
        "driver_version": version if version is not None else "unknown",
        "legacy_cutoff": LEGACY_DRIVER_CUTOFF,
        "tcp_frame_convention": info.get("tcp_frame_convention"),
    }


def _normalize_convention(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == TCP_CONVENTION:
        return TCP_CONVENTION
    if text == SAME_AXES_CONVENTION or text.startswith("same-axes"):
        return SAME_AXES_CONVENTION
    return text


def resolve_tcp_convention(
    info: dict[str, Any],
    *,
    source_tcp_convention: str | None = None,
) -> tuple[str, bool]:
    """Resolve source TCP convention without rejecting official xense-taccap-lerobot v0.1.6+.

    Official ``xense-taccap-lerobot`` does not write ``tcp_frame_convention`` into ``info.json``.
    For such datasets, require an explicit operator declaration via ``source_tcp_convention``.
    Returns ``(resolved_convention, declared_explicitly)``.
    """
    recorded_raw = info.get("tcp_frame_convention")
    recorded = _normalize_convention(recorded_raw)
    declared = _normalize_convention(source_tcp_convention)
    if recorded is not None and recorded not in VALID_TCP_CONVENTIONS:
        raise AdapterError(
            f"tcp_frame_convention must be one of {VALID_TCP_CONVENTIONS}, got {recorded_raw!r}."
        )
    if declared is not None and declared not in VALID_TCP_CONVENTIONS:
        raise AdapterError(
            f"source_tcp_convention must be one of {VALID_TCP_CONVENTIONS}, got {source_tcp_convention!r}."
        )
    if recorded is not None and declared is not None and recorded != declared:
        raise AdapterError(
            f"source_tcp_convention={declared!r} conflicts with info.json tcp_frame_convention={recorded!r}"
        )
    if recorded is not None:
        return recorded, False
    if declared is not None:
        return declared, True
    raise AdapterError(
        "tcp_frame_convention missing in info.json (official xense-taccap-lerobot does not write it). "
        f"Pass --source-tcp-convention explicitly ({VALID_TCP_CONVENTIONS})."
    )


def require_mirrored_v1(info: dict[str, Any]) -> None:
    convention, _ = resolve_tcp_convention(info)
    if convention != TCP_CONVENTION:
        raise AdapterError(
            f"tcp_frame_convention must be {TCP_CONVENTION!r}, got {convention!r}."
        )


def convert_left_tcp_mirrored_to_same_axes(vectors_29: np.ndarray) -> np.ndarray:
    """Match A800 ``convert_umi.py:9``: ``mirrored-v1`` -> ``same-axes`` by negating ``left_tcp.r4..r6``."""
    out = np.asarray(vectors_29, dtype=np.float64).copy()
    if out.ndim != 2 or out.shape[1] < SOURCE_DIM_29:
        raise AdapterError(f"expected [T, >=29], got {out.shape}")
    out[:, 6:9] *= -1.0
    return out


def pad_29_to_32(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != SOURCE_DIM_29:
        raise AdapterError(f"expected [T, 29] before pad, got {vectors.shape}")
    padded = np.zeros((vectors.shape[0], CANONICAL_DIM), dtype=np.float32)
    padded[:, :SOURCE_DIM_29] = vectors
    mask = np.zeros((vectors.shape[0], CANONICAL_DIM), dtype=bool)
    mask[:, :SOURCE_DIM_29] = True
    return padded, mask


def apply_head0_yaw_anchor(vectors_29: np.ndarray) -> np.ndarray:
    """Idempotent backpack Head-0 export. Does not invert a 6-DoF headset pose."""
    vectors_29 = np.asarray(vectors_29, dtype=np.float64)
    if vectors_29.ndim != 2 or vectors_29.shape[1] < SOURCE_DIM_29:
        raise AdapterError(f"Head-0 yaw anchor needs 29D poses, got {vectors_29.shape}")
    exported = bridge.backpack_yaw_export_episode(vectors_29[:, :SOURCE_DIM_29])
    return exported


def _feature_keys(info: dict[str, Any]) -> set[str]:
    return set(info.get("features", {}))


def is_n0_canonical(info: dict[str, Any]) -> bool:
    features = info.get("features", {})
    state = features.get("observation.state", {})
    shape = state.get("shape") or [0]
    return int(shape[0]) == CANONICAL_DIM and "observation.image.third_view" in features


def resolve_video_map(info: dict[str, Any], head_camera: str) -> dict[str, str]:
    if head_camera not in HEAD_CAMERA_CHOICES:
        raise AdapterError(
            f"--head-camera must be one of {HEAD_CAMERA_CHOICES}, got {head_camera!r}"
        )
    features = _feature_keys(info)
    mapping: dict[str, str] = {}

    if is_n0_canonical(info):
        missing = [key for key in N0_IMAGE_KEYS if key not in features]
        if missing:
            raise AdapterError(f"canonical dataset missing image keys: {missing}")
        recorded = info.get("n0_head_camera")
        if recorded and recorded != head_camera:
            raise AdapterError(
                f"refusing silent head-camera mix: dataset recorded {recorded}, "
                f"CLI requested {head_camera}"
            )
        return {key: key for key in N0_IMAGE_KEYS}

    head_key = SOURCE_RGB_KEYS[head_camera]
    if head_key not in features:
        raise AdapterError(f"requested --head-camera {head_camera} but {head_key} is missing")
    other = "head_left" if head_camera == "head_right" else "head_right"
    # Presence of the other eye is allowed; it is dropped, never silently substituted.
    _ = other

    mapping[head_key] = "observation.image.third_view"
    for source, dest in N0_RGB_FROM_SOURCE.items():
        if source not in features:
            raise AdapterError(f"missing required camera {source}")
        mapping[source] = dest
    for source, dest in SOURCE_TACTILE_TO_N0.items():
        if source not in features:
            raise AdapterError(f"missing required camera {source}")
        mapping[source] = dest
    if len(mapping) != 7:
        raise AdapterError(f"expected 7 mapped streams, got {sorted(mapping)}")
    return mapping


def _stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values)
    if values.dtype == bool:
        numeric = values.astype(np.float64)
        return {
            "min": values.min(0).tolist(),
            "max": values.max(0).tolist(),
            "mean": numeric.mean(0).tolist(),
            "std": numeric.std(0).tolist(),
            "count": [int(len(values))],
        }
    numeric = values.astype(np.float64)
    return {
        "min": numeric.min(0).tolist(),
        "max": numeric.max(0).tolist(),
        "mean": numeric.mean(0).tolist(),
        "std": numeric.std(0).tolist(),
        "count": [int(len(numeric))],
        **{
            f"q{int(q * 100):02d}": np.quantile(numeric, q, axis=0).tolist()
            for q in (0.01, 0.1, 0.5, 0.9, 0.99)
        },
    }


def _video_feature(width: int, height: int, fps: float) -> dict[str, Any]:
    return {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": height,
            "video.width": width,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": fps,
            "video.channels": 3,
            "has_audio": False,
        },
    }


def _load_source_tasks(src: Path) -> dict[int, str]:
    tasks_path = src / "meta" / "tasks.parquet"
    if not tasks_path.is_file():
        return {}
    df = pd.read_parquet(tasks_path)
    mapping: dict[int, str] = {}
    if "task_index" in df.columns and "task" in df.columns:
        for row in df.to_dict("records"):
            mapping[int(row["task_index"])] = str(row["task"])
    elif "task" in df.columns:
        for idx, val in enumerate(df["task"].tolist()):
            mapping[int(idx)] = str(val)
    elif len(df.index) > 0:
        for idx, val in enumerate(df.index.tolist()):
            mapping[int(idx)] = str(val)
    return mapping


def _build_trim_concat_filter(
    segments: list[tuple[float, float]],
    *,
    width: int,
    height: int,
    hflip: bool,
) -> list[str]:
    """Build ffmpeg filter_complex trimming only kept LeRobot v3 episode segments in order."""
    base_ops = [f"scale={width}:{height}"]
    if hflip:
        base_ops.insert(0, "hflip")
    post = ",".join(base_ops)
    if len(segments) == 1:
        start_s, end_s = segments[0]
        return [
            "-vf",
            f"trim=start={start_s:.6f}:end={end_s:.6f},setpts=PTS-STARTPTS,{post}",
        ]
    parts = []
    labels = []
    for idx, (start_s, end_s) in enumerate(segments):
        lbl = f"v{idx}"
        parts.append(
            f"[0:v]trim=start={start_s:.6f}:end={end_s:.6f},setpts=PTS-STARTPTS,{post}[{lbl}]"
        )
        labels.append(f"[{lbl}]")
    fc = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(segments)}:v=1:a=0[vout]"
    return ["-filter_complex", fc, "-map", "[vout]"]


def build_reencode_plan(
    src: Path,
    dst: Path,
    video_map: dict[str, str],
    *,
    legacy_pc_hflip: bool,
    fps: float,
    kept_segments_by_key: dict[str, list[tuple[float, float]]] | None = None,
) -> dict[str, Any]:
    jobs = []
    for source_key, dest_key in video_map.items():
        tactile = "tactile" in dest_key or "tactile" in source_key
        spec = TACTILE_REENCODE if tactile else RGB_REENCODE
        source_path = qa.find_video_path(src, source_key)
        dest_path = dst / "videos" / dest_key / "chunk-000" / "file-000.mp4"
        segments = (kept_segments_by_key or {}).get(source_key)
        if segments:
            filter_args = _build_trim_concat_filter(
                segments,
                width=spec["width"],
                height=spec["height"],
                hflip=bool(tactile and legacy_pc_hflip),
            )
        else:
            filters = [f"scale={spec['width']}:{spec['height']}"]
            if tactile and legacy_pc_hflip:
                filters.insert(0, "hflip")
            filter_args = ["-vf", ",".join(filters)]
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(source_path) if source_path is not None else f"<missing:{source_key}>",
            *filter_args,
            "-c:v",
            "libx264",
            "-g",
            str(spec["gop"]),
            "-keyint_min",
            str(spec["gop"]),
            "-sc_threshold",
            "0",
            "-crf",
            str(spec["crf"]),
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dest_path),
        ]
        jobs.append(
            {
                "source_key": source_key,
                "dest_key": dest_key,
                "source_path": str(source_path) if source_path is not None else None,
                "dest_path": str(dest_path),
                "kind": "tactile" if tactile else "rgb",
                "width": spec["width"],
                "height": spec["height"],
                "crf": spec["crf"],
                "gop": spec["gop"],
                "hflip": bool(tactile and legacy_pc_hflip),
                "fps": fps,
                "trimmed_segments": segments,
                "command": command,
            }
        )
    return {
        "gop": 30,
        "rgb": RGB_REENCODE,
        "tactile": TACTILE_REENCODE,
        "legacy_pc_hflip": legacy_pc_hflip,
        "jobs": jobs,
    }


def _run_reencode(plan: dict[str, Any]) -> None:
    for job in plan["jobs"]:
        if not job["source_path"]:
            raise AdapterError(f"cannot re-encode missing video {job['source_key']}")
        dest = Path(job["dest_path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(job["command"], check=False, capture_output=True)
        if result.returncode != 0:
            raise AdapterError(
                f"ffmpeg failed for {job['source_key']}: {result.stderr.decode('utf-8', 'replace')}"
            )


def _copy_or_link_videos(src: Path, dst: Path, video_map: dict[str, str]) -> None:
    for source_key, dest_key in video_map.items():
        source_path = qa.find_video_path(src, source_key)
        if source_path is None:
            continue
        dest_path = dst / "videos" / dest_key / "chunk-000" / "file-000.mp4"
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists():
            dest_path.unlink()
        try:
            dest_path.hardlink_to(source_path)
        except OSError:
            shutil.copy2(source_path, dest_path)


def _episode_anchors(states_29: np.ndarray) -> dict[str, Any]:
    head0 = states_29[0, bridge.HEAD_POSE]
    yaw = bridge.yaw_from_head_pose9(head0)
    return {
        "anchor_head_xyz_session": np.asarray(head0[:3], dtype=np.float64).tolist(),
        "anchor_head_yaw_rad_session": float(yaw),
        "formula": "p_E = Rz(yaw0).T @ (p_W - h0); R_E = Rz(yaw0).T @ R_W",
        "gravity": "Z remains world up; pitch/roll kept",
    }


def convert_dataset(
    src: Path | str,
    dst: Path | str,
    *,
    head_camera: str,
    dry_run: bool = False,
    legacy_pc_hflip: bool = False,
    tactile_orientation: Literal["rot90", "legacy_transpose"] | None = None,
    source_tcp_convention: Literal["mirrored-v1", "same-axes"] | None = None,
    target_tcp_convention: Literal["mirrored-v1", "same-axes"] = TCP_CONVENTION,
    overwrite: bool = False,
    run_quality_gate: bool = True,
    drop_failed_episodes: bool = True,
) -> dict[str, Any]:
    src = Path(src)
    dst = Path(dst)
    info = load_info(src)
    if target_tcp_convention not in VALID_TCP_CONVENTIONS:
        raise AdapterError(
            f"target_tcp_convention must be one of {VALID_TCP_CONVENTIONS}, got {target_tcp_convention!r}"
        )
    if tactile_orientation is not None:
        if tactile_orientation not in TACTILE_ORIENTATIONS:
            raise AdapterError(
                f"tactile_orientation must be one of {TACTILE_ORIENTATIONS}, got {tactile_orientation!r}"
            )
        if tactile_orientation == "legacy_transpose":
            legacy_pc_hflip = True
        elif tactile_orientation == "rot90" and legacy_pc_hflip:
            raise AdapterError("tactile_orientation='rot90' conflicts with legacy_pc_hflip=True")

    resolved_source_convention, convention_declared = resolve_tcp_convention(
        info, source_tcp_convention=source_tcp_convention
    )
    video_map = resolve_video_map(info, head_camera)

    raw_data = _read_parquets(src / "data").sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    source_episodes_df = qa.load_episodes_table(src)
    # Both the link and ffmpeg paths consume one source file per camera.
    if source_episodes_df is not None:
        for key in video_map:
            for field in ("chunk_index", "file_index"):
                column = f"videos/{key}/{field}"
                if column in source_episodes_df and not source_episodes_df[column].eq(0).fillna(False).all():
                    raise AdapterError(f"unsupported split video or missing index: {column}")
    source_tasks = _load_source_tasks(src)
    fps = float(info.get("fps", 30))

    # Pre-record each source episode's exact video segment BEFORE dropping failed episodes.
    source_episode_spans: dict[int, tuple[int, int]] = {}
    for ep_id in [int(v) for v in np.unique(raw_data["episode_index"].to_numpy())]:
        ep_rows = np.flatnonzero(raw_data["episode_index"].to_numpy() == ep_id)
        source_episode_spans[ep_id] = (int(ep_rows[0]), int(len(ep_rows)))

    data = raw_data.copy()
    states = _stack_vectors(data["observation.state"])
    actions = _stack_vectors(data["action"])
    if states.shape[-1] != actions.shape[-1]:
        raise AdapterError(f"state/action dims differ: {states.shape[-1]} vs {actions.shape[-1]}")

    already_canonical = is_n0_canonical(info)
    if already_canonical:
        if states.shape[-1] != CANONICAL_DIM:
            raise AdapterError(f"canonical state must be 32D, got {states.shape[-1]}")
        states_29 = states[:, :SOURCE_DIM_29]
        actions_29 = actions[:, :SOURCE_DIM_29]
    else:
        if states.shape[-1] not in (SOURCE_DIM_29, SOURCE_DIM_41):
            raise AdapterError(f"expected 29D or 41D UMI state, got {states.shape[-1]}D")
        states_29 = states[:, :SOURCE_DIM_29]
        actions_29 = actions[:, :SOURCE_DIM_29]

    # Convert mirrored-v1 -> same-axes ONLY when source is mirrored-v1 and target is same-axes.
    # Strictly idempotent: same-axes -> same-axes is a no-op (never double-flips left arm).
    applied_left_r46_negation = False
    if resolved_source_convention == TCP_CONVENTION and target_tcp_convention == SAME_AXES_CONVENTION:
        states_29 = convert_left_tcp_mirrored_to_same_axes(states_29)
        actions_29 = convert_left_tcp_mirrored_to_same_axes(actions_29)
        applied_left_r46_negation = True
    elif resolved_source_convention == SAME_AXES_CONVENTION and target_tcp_convention == TCP_CONVENTION:
        raise AdapterError("refusing reverse conversion from same-axes back to mirrored-v1")

    qa_report = None
    dropped: dict[str, str] = {}
    if run_quality_gate:
        qa_report = qa.run_qa(src)
        failed = set(qa_report["failed_episode_indices"])
        if failed and not drop_failed_episodes:
            raise AdapterError(f"QA rejected episodes {sorted(failed)}")
        for episode in sorted(failed):
            reasons = next(item["reasons"] for item in qa_report["episodes"] if item["episode_index"] == episode)
            dropped[str(episode)] = "; ".join(reasons)
        if failed and drop_failed_episodes:
            keep_mask = ~data["episode_index"].isin(list(failed))
            if not bool(keep_mask.any()):
                raise AdapterError(
                    "QA intercepted every episode: " + json.dumps(dropped, ensure_ascii=False)
                )
            data = data.loc[keep_mask].reset_index(drop=True)
            states_29 = states_29[keep_mask.to_numpy()]
            actions_29 = actions_29[keep_mask.to_numpy()]

    episode_ids = [int(value) for value in data["episode_index"].to_numpy()]
    unique_episodes = []
    for episode in episode_ids:
        if episode not in unique_episodes:
            unique_episodes.append(episode)

    anchored_states = np.zeros_like(states_29)
    anchored_actions = np.zeros_like(actions_29)
    anchors: dict[str, Any] = {}
    for episode in unique_episodes:
        rows = np.flatnonzero(data["episode_index"].to_numpy() == episode)
        episode_states = states_29[rows]
        episode_actions = actions_29[rows]
        anchors[str(episode)] = _episode_anchors(episode_states)
        anchored_states[rows] = apply_head0_yaw_anchor(episode_states)
        # Actions share the episode Head-0 of the observation stream, matching A800.
        head0 = episode_states[0, bridge.HEAD_POSE]
        action_export = episode_actions.copy()
        for pose_slice in (bridge.LEFT_TCP, bridge.RIGHT_TCP, bridge.HEAD_POSE):
            action_export[:, pose_slice] = bridge.backpack_yaw_export_pose9(
                episode_actions[:, pose_slice], head0
            )
        anchored_actions[rows] = action_export

    # Idempotency: a second Head-0 export must not move poses.
    for episode in unique_episodes:
        rows = np.flatnonzero(data["episode_index"].to_numpy() == episode)
        twice = apply_head0_yaw_anchor(anchored_states[rows])
        if not np.allclose(twice, anchored_states[rows], atol=1e-8):
            raise AdapterError(f"Head-0 yaw export was not idempotent on episode {episode}")

    state_32, action_mask = pad_29_to_32(anchored_states)
    action_32, action_mask_from_action = pad_29_to_32(anchored_actions)
    if not np.array_equal(action_mask, action_mask_from_action):
        raise AdapterError("state/action masks diverged")

    if dst.exists():
        if not overwrite and any(dst.iterdir()):
            raise AdapterError(f"{dst} exists; pass overwrite=True")
        shutil.rmtree(dst)
    (dst / "data" / "chunk-000").mkdir(parents=True)
    (dst / "meta" / "episodes" / "chunk-000").mkdir(parents=True)

    renumber = {episode: index for index, episode in enumerate(unique_episodes)}
    out = data.copy()
    out["observation.state"] = list(state_32)
    out["action"] = list(action_32)
    out["action_mask"] = list(action_mask)
    out["episode_index"] = out["episode_index"].map(renumber)
    out["index"] = np.arange(len(out))
    if "frame_index" in out.columns:
        regroup = []
        for _, group in out.groupby("episode_index", sort=False):
            regroup.append(np.arange(len(group)))
        out["frame_index"] = np.concatenate(regroup) if regroup else np.array([], dtype=np.int64)
    out.to_parquet(dst / "data" / "chunk-000" / "file-000.parquet", index=False)

    fps = float(info.get("fps", 30))
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [CANONICAL_DIM], "names": STATE_NAMES_32},
        "action": {"dtype": "float32", "shape": [CANONICAL_DIM], "names": STATE_NAMES_32},
        "action_mask": {"dtype": "bool", "shape": [CANONICAL_DIM], "names": None},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    if "observation.tracker_confidence" in out.columns:
        features["observation.tracker_confidence"] = info.get("features", {}).get(
            "observation.tracker_confidence",
            {"dtype": "float32", "shape": [2], "names": ["left_tracker.confidence", "right_tracker.confidence"]},
        )
    for dest_key in N0_IMAGE_KEYS:
        spec = TACTILE_REENCODE if "tactile" in dest_key else RGB_REENCODE
        features[dest_key] = _video_feature(spec["width"], spec["height"], fps)

    out_info = {
        "codebase_version": info.get("codebase_version", "v3.0"),
        "robot_type": ASSET_ID,
        "asset_id": ASSET_ID,
        "collection_stack": info.get("collection_stack"),
        "tcp_frame_convention": target_tcp_convention,
        "source_tcp_convention": resolved_source_convention,
        "n0_head_camera": head_camera,
        "n0_canonical": True,
        "head0_anchor": "backpack_pure_yaw",
        "left_hand_runtime_mirror": False,
        "left_r4_r6_negated_for_same_axes": applied_left_r46_negation,
        "total_episodes": len(unique_episodes),
        "total_frames": int(len(out)),
        "total_tasks": int(info.get("total_tasks", max(len(source_tasks), 1))),
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(unique_episodes)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (dst / "meta" / "info.json").write_text(json.dumps(out_info, indent=2) + "\n", encoding="utf-8")

    stats = {
        "observation.state": _stats(state_32),
        "action": _stats(action_32),
        "action_mask": _stats(action_mask),
    }
    (dst / "meta" / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    # Compute exact LeRobot v3 per-episode video timestamps:
    # - In re-encode mode (not dry_run), kept segments are trimmed & concatenated -> contiguous output timestamps
    # - In dry_run link/copy mode, source video is untouched -> preserve source from_timestamp / to_timestamp!
    kept_segments_by_key: dict[str, list[tuple[float, float]]] = {}
    for source_key in video_map:
        segs: list[tuple[float, float]] = []
        for ep in unique_episodes:
            start_row, ep_len = source_episode_spans[ep]
            seg = qa.resolve_episode_video_segment(
                src,
                source_key,
                ep,
                episodes_df=source_episodes_df,
                episode_start_row=start_row,
                episode_length=ep_len,
                fps=fps,
            )
            segs.append((float(seg["from_timestamp"]), float(seg["to_timestamp"])))
        kept_segments_by_key[source_key] = segs

    episode_rows = []
    cursor = 0
    for ep_pos, episode in enumerate(unique_episodes):
        ep_mask = out["episode_index"] == renumber[episode]
        length = int(ep_mask.sum())
        ep_task_list: list[str] = []
        if "task_index" in out.columns:
            t_indices = [int(v) for v in np.unique(out.loc[ep_mask, "task_index"].to_numpy())]
            ep_task_list = [source_tasks.get(ti, f"task_{ti}") for ti in t_indices]
        if not ep_task_list:
            ep_task_list = [source_tasks.get(0, "unknown_task")]
        row_entry: dict[str, Any] = {
            "episode_index": renumber[episode],
            "length": length,
            "dataset_from_index": cursor,
            "dataset_to_index": cursor + length,
            "tasks": ep_task_list,
        }
        for source_key, dest_key in video_map.items():
            if dry_run:
                from_ts, to_ts = kept_segments_by_key[source_key][ep_pos]
            else:
                from_ts = float(cursor) / max(fps, 1e-6)
                to_ts = float(cursor + length) / max(fps, 1e-6)
            row_entry[f"videos/{dest_key}/chunk_index"] = 0
            row_entry[f"videos/{dest_key}/file_index"] = 0
            row_entry[f"videos/{dest_key}/from_timestamp"] = from_ts
            row_entry[f"videos/{dest_key}/to_timestamp"] = to_ts
        episode_rows.append(row_entry)
        cursor += length
    pd.DataFrame(episode_rows).to_parquet(dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet", index=False)

    tasks_src = src / "meta" / "tasks.parquet"
    if tasks_src.is_file():
        shutil.copy2(tasks_src, dst / "meta" / "tasks.parquet")
    else:
        pd.DataFrame({"task_index": [0], "task": ["unknown_task"]}).to_parquet(dst / "meta" / "tasks.parquet", index=False)

    # Only trim/concat when episodes were dropped OR multiple segments exist
    trim_map = kept_segments_by_key if (dropped or len(unique_episodes) > 1) else None
    plan = build_reencode_plan(
        src,
        dst,
        video_map,
        legacy_pc_hflip=legacy_pc_hflip,
        fps=fps,
        kept_segments_by_key=trim_map,
    )
    (dst / "meta" / "reencode_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    if dry_run:
        _copy_or_link_videos(src, dst, video_map)
    else:
        missing = [job["source_key"] for job in plan["jobs"] if not job["source_path"]]
        if missing:
            raise AdapterError(f"missing videos for re-encode: {missing}")
        _run_reencode(plan)

    if qa_report is not None:
        qa.write_report(qa_report, dst / "meta" / "qa_source.json")

    manifest = {
        "asset_id": ASSET_ID,
        "source": str(src),
        "destination": str(dst),
        "tcp_frame_convention": target_tcp_convention,
        "source_tcp_convention": resolved_source_convention,
        "source_tcp_convention_declared": convention_declared,
        "left_r4_r6_negated_for_same_axes": applied_left_r46_negation,
        "left_hand_runtime_mirror": False,
        "forbidden_left_transforms": ["diag(1,-1,-1) at runtime", "MIRROR_XZ"],
        "head0_anchor": {
            "type": "backpack_pure_yaw",
            "formula": "p_E = Rz(yaw0).T @ (p_W - h0); R_E = Rz(yaw0).T @ R_W",
            "idempotent": True,
            "gravity_z_kept": True,
            "full_6dof_head_inverse": False,
        },
        "head_camera": head_camera,
        "video_map": video_map,
        "n0_image_keys": list(N0_IMAGE_KEYS),
        "state_action_dim": CANONICAL_DIM,
        "action_mask": {"true": [0, 29], "false": [29, 32]},
        "legacy_pc_hflip": legacy_pc_hflip,
        "tactile_orientation": tactile_orientation or ("legacy_transpose" if legacy_pc_hflip else "rot90"),
        "source_driver": source_driver_record(info),
        "dry_run": dry_run,
        "dropped_episodes": dropped,
        "kept_episodes": unique_episodes,
        "episode_anchors": anchors,
        "already_canonical_input": already_canonical,
        "qa_pass_rate": None if qa_report is None else qa_report["pass_rate"],
    }
    (dst / "meta" / "n0_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Xense UMI LeRobot data to N0 xtac_umi_g1_29d")
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--head-camera", required=True, choices=HEAD_CAMERA_CHOICES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--legacy-pc-hflip", action="store_true")
    parser.add_argument("--tactile-orientation", choices=TACTILE_ORIENTATIONS, default=None)
    parser.add_argument("--source-tcp-convention", choices=VALID_TCP_CONVENTIONS, default=None)
    parser.add_argument(
        "--target-tcp-convention",
        choices=VALID_TCP_CONVENTIONS,
        default=TCP_CONVENTION,
        help=(
            "Target TCP convention (default: mirrored-v1, matching official Xense recording). "
            "Pass 'same-axes' ONLY when explicitly targeting A800 N0-VTLA (convert_umi.py:9)."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-qa", action="store_true")
    parser.add_argument("--keep-failed-episodes", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = convert_dataset(
            args.src,
            args.dst,
            head_camera=args.head_camera,
            dry_run=args.dry_run,
            legacy_pc_hflip=args.legacy_pc_hflip,
            tactile_orientation=args.tactile_orientation,
            source_tcp_convention=args.source_tcp_convention,
            target_tcp_convention=args.target_tcp_convention,
            overwrite=args.overwrite,
            run_quality_gate=not args.skip_qa,
            drop_failed_episodes=not args.keep_failed_episodes,
        )
    except AdapterError as exc:
        print(f"ADAPTER_ERROR: {exc}")
        return 2
    print(json.dumps({"ok": True, "dst": str(args.dst), "kept": manifest["kept_episodes"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
