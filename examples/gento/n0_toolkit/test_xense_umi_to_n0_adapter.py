"""End-to-end tests for the Xense UMI → N0 adapter and tactile QA gate."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import gento_umi_frame_bridge as bridge
import qa_tactile_gate as qa
import xense_umi_to_n0_adapter as adapter

FPS = 30
N_FRAMES = 6
RGB_HW = (48, 64)  # even, tiny stand-in for 480x640
TAC_HW = (40, 70)  # even, tiny stand-in for 400x700

SOURCE_VIDEO_KEYS = (
    "observation.images.left_tactile_left",
    "observation.images.left_tactile_right",
    "observation.images.right_tactile_left",
    "observation.images.right_tactile_right",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
    "observation.images.head_left",
    "observation.images.head_right",
)


def _rot_x(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def _rot_z(angle: float) -> np.ndarray:
    return bridge.rot_z(angle)


def _pose9(position, rotation=None) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = np.eye(3) if rotation is None else rotation
    matrix[:3, 3] = position
    return bridge.matrix_to_pose9(matrix)


def _state29(t: int, *, yaw_deg: float = 35.0, pitch_deg: float = 20.0) -> np.ndarray:
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    head_r = _rot_z(yaw) @ _rot_x(pitch)
    # Distinct left-hand rot6d so a silent r4..r6 negation would be visible.
    left_r = _rot_z(yaw) @ _rot_x(0.1)
    right_r = _rot_z(yaw)
    left = _pose9([0.25, 0.18, 1.00 + 0.01 * t], left_r)
    right = _pose9([0.25, -0.18, 1.00], right_r)
    head = _pose9([0.05, 0.02, 1.45], head_r)
    return np.concatenate([left, [0.8], right, [0.7], head]).astype(np.float32)


def _write_mp4(path: Path, frames: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames.shape[1:3]
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "30",
        str(path),
    ]
    result = subprocess.run(command, input=np.ascontiguousarray(frames, dtype=np.uint8).tobytes(), capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", "replace"))


def _solid_frames(hw: tuple[int, int], color: tuple[int, int, int], n: int = N_FRAMES) -> np.ndarray:
    frames = np.zeros((n, hw[0], hw[1], 3), dtype=np.uint8)
    frames[:] = color
    return frames


def _video_feature(hw: tuple[int, int]) -> dict:
    height, width = hw
    return {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": height,
            "video.width": width,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.fps": FPS,
            "video.channels": 3,
            "has_audio": False,
        },
    }


def write_synthetic_dataset(
    root: Path,
    *,
    convention: str | None = "mirrored-v1",
    cameras: tuple[str, ...] = SOURCE_VIDEO_KEYS,
    dirty_contact: bool = False,
    nan_state: bool = False,
    jump: bool = False,
    low_confidence: bool = False,
    driver_version: str = "0.1.6",
    n_episodes: int = 1,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    index = 0
    for episode in range(n_episodes):
        for frame in range(N_FRAMES):
            state = _state29(frame)
            if jump and frame == 3:
                state = state.copy()
                state[0] += 0.25
            if nan_state and frame == 2:
                state = state.copy()
                state[1] = np.nan
            action = _state29(min(frame + 1, N_FRAMES - 1))
            confidence = np.array([0.2, 0.2] if low_confidence else [0.95, 0.97], dtype=np.float32)
            rows.append(
                {
                    "observation.state": state,
                    "action": action,
                    "observation.tracker_confidence": confidence,
                    "timestamp": np.float32(frame / FPS),
                    "frame_index": frame,
                    "episode_index": episode,
                    "index": index,
                    "task_index": 0,
                }
            )
            index += 1
    data = pd.DataFrame(rows)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    data.to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)

    features = {
        "observation.state": {"dtype": "float32", "shape": [29], "names": adapter.STATE_NAMES_29},
        "action": {"dtype": "float32", "shape": [29], "names": adapter.STATE_NAMES_29},
        "observation.tracker_confidence": {
            "dtype": "float32",
            "shape": [2],
            "names": ["left_tracker.confidence", "right_tracker.confidence"],
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for key in cameras:
        tactile = "tactile" in key
        hw = TAC_HW if tactile else RGB_HW
        features[key] = _video_feature(hw)
        if tactile:
            frames = _solid_frames(hw, (40, 40, 40))
            if dirty_contact:
                frames[0] = 10
                frames[1] = 90
                frames[2] = 180
        else:
            frames = _solid_frames(hw, (12, 80, 160))
        _write_mp4(root / "videos" / key / "chunk-000" / "file-000.mp4", frames)

    info = {
        "codebase_version": "v3.0",
        "robot_type": "xtac_umi_g1",
        "collection_stack": "xense-taccap-lerobot",
        "driver_version": driver_version,
        "total_episodes": n_episodes,
        "total_frames": n_episodes * N_FRAMES,
        "total_tasks": 1,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{n_episodes}"},
        "features": features,
    }
    if convention is not None:
        info["tcp_frame_convention"] = convention
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (root / "meta" / "stats.json").write_text("{}", encoding="utf-8")
    pd.DataFrame({"task_index": [0], "task": ["synthetic"]}).to_parquet(root / "meta" / "tasks.parquet", index=False)
    episodes = pd.DataFrame(
        {
            "episode_index": list(range(n_episodes)),
            "length": [N_FRAMES] * n_episodes,
            "dataset_from_index": [i * N_FRAMES for i in range(n_episodes)],
            "dataset_to_index": [(i + 1) * N_FRAMES for i in range(n_episodes)],
        }
    )
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    episodes.to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet", index=False)
    return root


def _load_states(root: Path) -> np.ndarray:
    data = pd.read_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    return np.stack(data["observation.state"].to_numpy())


def test_normal_end_to_end_conversion(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "normal")
    dst = tmp_path / "normal_n0"
    manifest = adapter.convert_dataset(src, dst, head_camera="head_right", dry_run=True, overwrite=True)

    info = json.loads((dst / "meta" / "info.json").read_text())
    data = pd.read_parquet(dst / "data" / "chunk-000" / "file-000.parquet")
    states = np.stack(data["observation.state"].to_numpy())
    actions = np.stack(data["action"].to_numpy())
    masks = np.stack(data["action_mask"].to_numpy())

    assert states.shape == (N_FRAMES, 32)
    assert actions.shape == (N_FRAMES, 32)
    assert masks.shape == (N_FRAMES, 32)
    assert np.all(masks[:, :29])
    assert not np.any(masks[:, 29:])
    assert np.allclose(states[:, 29:], 0.0)
    assert info["tcp_frame_convention"] == "mirrored-v1"
    assert info["robot_type"] == "xtac_umi_g1_29d"
    assert info["n0_head_camera"] == "head_right"
    for key in adapter.N0_IMAGE_KEYS:
        assert key in info["features"]
    assert "observation.image.second_third_view" not in info["features"]
    assert manifest["video_map"]["observation.images.head_right"] == "observation.image.third_view"
    assert "observation.images.head_left" not in manifest["video_map"]
    assert manifest["legacy_pc_hflip"] is False
    assert manifest["source_driver"]["driver_version"] == "0.1.6"
    assert manifest["left_hand_runtime_mirror"] is False

    head0 = states[0, 20:29]
    np.testing.assert_allclose(head0[:3], 0.0, atol=1e-6)
    assert abs(bridge.yaw_from_head_pose9(head0)) < 1e-6
    # Pitch kept: rotation is not identity after yaw removal.
    rotation = bridge.pose9_to_matrix(head0)[:3, :3]
    assert abs(rotation[2, 2] - 1.0) > 0.01

    plan = json.loads((dst / "meta" / "reencode_plan.json").read_text())
    assert plan["gop"] == 30
    assert plan["rgb"] == {"width": 224, "height": 168, "crf": 23, "gop": 30}
    assert plan["tactile"] == {"width": 224, "height": 128, "crf": 18, "gop": 30}
    assert len(plan["jobs"]) == 7
    assert all(job["gop"] == 30 for job in plan["jobs"])
    assert all(job["hflip"] is False for job in plan["jobs"])
    rgb_jobs = [job for job in plan["jobs"] if job["kind"] == "rgb"]
    tac_jobs = [job for job in plan["jobs"] if job["kind"] == "tactile"]
    assert all(job["width"] == 224 and job["height"] == 168 and job["crf"] == 23 for job in rgb_jobs)
    assert all(job["width"] == 224 and job["height"] == 128 and job["crf"] == 18 for job in tac_jobs)

    report = json.loads((dst / "meta" / "qa_source.json").read_text())
    assert report["pass_rate"] == 1.0
    assert report["n_passed"] == 1


def test_head0_export_is_idempotent_and_does_not_mirror_left(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "idem")
    dst = tmp_path / "idem_n0"
    dst2 = tmp_path / "idem_n0_again"
    adapter.convert_dataset(src, dst, head_camera="head_right", dry_run=True, overwrite=True)
    adapter.convert_dataset(dst, dst2, head_camera="head_right", dry_run=True, overwrite=True)

    first = _load_states(dst)
    second = _load_states(dst2)
    np.testing.assert_allclose(first, second, atol=1e-6)

    source = pd.read_parquet(src / "data" / "chunk-000" / "file-000.parquet")
    raw = np.stack(source["observation.state"].to_numpy())
    exported = bridge.backpack_yaw_export_episode(raw)
    np.testing.assert_allclose(first[:, :29], exported, atol=1e-5)

    # Official mirrored-v1 keeps the recorded left rot6d after the yaw change of basis.
    # Negating r4..r6 or multiplying diag(1,-1,-1) would diverge from the bridge export.
    left_src = raw[:, 0:9]
    left_wrong = left_src.copy()
    left_wrong[:, 6:9] *= -1.0
    assert not np.allclose(first[:, 6:9], bridge.backpack_yaw_export_pose9(left_wrong, raw[0, 20:29])[:, 6:9])


def test_gravity_z_kept_under_head_pitch(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "gravity")
    dst = tmp_path / "gravity_n0"
    adapter.convert_dataset(src, dst, head_camera="head_right", dry_run=True, overwrite=True)
    states = _load_states(dst)
    dz = states[1:, 2] - states[:-1, 2]
    np.testing.assert_allclose(dz, 0.01, atol=1e-5)
    np.testing.assert_allclose(states[1:, 0] - states[:-1, 0], 0.0, atol=1e-5)
    np.testing.assert_allclose(states[1:, 1] - states[:-1, 1], 0.0, atol=1e-5)


def test_dirty_start_contact_is_intercepted(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "dirty", dirty_contact=True)
    report = qa.run_qa(src)
    qa.write_report(report, tmp_path / "dirty_qa.json")
    assert report["n_failed"] == 1
    assert report["pass_rate"] == 0.0
    assert any("t=0" in reason for reason in report["episodes"][0]["reasons"])
    with pytest.raises(adapter.AdapterError, match="QA intercepted"):
        adapter.convert_dataset(src, tmp_path / "dirty_n0", head_camera="head_right", dry_run=True)


def test_non_mirrored_convention_rejected(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "plain", convention="flexiv")
    with pytest.raises(adapter.AdapterError, match="mirrored-v1"):
        adapter.convert_dataset(src, tmp_path / "plain_n0", head_camera="head_right", dry_run=True)


def test_missing_camera_rejected(tmp_path: Path) -> None:
    cameras = tuple(key for key in SOURCE_VIDEO_KEYS if key != "observation.images.left_wrist")
    src = write_synthetic_dataset(tmp_path / "missing", cameras=cameras)
    with pytest.raises(adapter.AdapterError, match="left_wrist"):
        adapter.convert_dataset(src, tmp_path / "missing_n0", head_camera="head_right", dry_run=True)


def test_head_camera_must_be_explicit_and_present(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "heads")
    with pytest.raises(adapter.AdapterError, match="head-camera"):
        adapter.convert_dataset(src, tmp_path / "heads_n0", head_camera="head", dry_run=True)
    cameras = tuple(key for key in SOURCE_VIDEO_KEYS if key != "observation.images.head_right")
    src_left_only = write_synthetic_dataset(tmp_path / "left_only", cameras=cameras)
    with pytest.raises(adapter.AdapterError, match="head_right"):
        adapter.convert_dataset(src_left_only, tmp_path / "left_n0", head_camera="head_right", dry_run=True)
    dst = tmp_path / "left_ok"
    manifest = adapter.convert_dataset(src_left_only, dst, head_camera="head_left", dry_run=True, overwrite=True)
    assert manifest["video_map"]["observation.images.head_left"] == "observation.image.third_view"


def test_legacy_hflip_only_when_flag_set(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "legacy", driver_version="0.1.5")
    dst_off = tmp_path / "legacy_off"
    dst_on = tmp_path / "legacy_on"
    adapter.convert_dataset(src, dst_off, head_camera="head_right", dry_run=True, overwrite=True)
    adapter.convert_dataset(
        src, dst_on, head_camera="head_right", dry_run=True, overwrite=True, legacy_pc_hflip=True
    )
    plan_off = json.loads((dst_off / "meta" / "reencode_plan.json").read_text())
    plan_on = json.loads((dst_on / "meta" / "reencode_plan.json").read_text())
    assert all(job["hflip"] is False for job in plan_off["jobs"])
    tactile_on = [job for job in plan_on["jobs"] if job["kind"] == "tactile"]
    rgb_on = [job for job in plan_on["jobs"] if job["kind"] == "rgb"]
    assert tactile_on and all(job["hflip"] is True for job in tactile_on)
    assert all(job["hflip"] is False for job in rgb_on)
    manifest = json.loads((dst_on / "meta" / "n0_manifest.json").read_text())
    assert manifest["legacy_pc_hflip"] is True
    assert manifest["source_driver"]["driver_version"] == "0.1.5"


def test_qa_nan_jump_and_confidence(tmp_path: Path) -> None:
    nan_src = write_synthetic_dataset(tmp_path / "nan", nan_state=True)
    jump_src = write_synthetic_dataset(tmp_path / "jump", jump=True)
    conf_src = write_synthetic_dataset(tmp_path / "conf", low_confidence=True)
    nan_report = qa.run_qa(nan_src)
    jump_report = qa.run_qa(jump_src)
    conf_report = qa.run_qa(conf_src)
    assert nan_report["n_failed"] == 1
    assert any("NaN" in reason for reason in nan_report["episodes"][0]["reasons"])
    assert jump_report["n_failed"] == 1
    assert any("jump" in reason for reason in jump_report["episodes"][0]["reasons"])
    assert conf_report["n_failed"] == 1
    assert any("confidence" in reason for reason in conf_report["episodes"][0]["reasons"])


def test_qa_cli_writes_pass_rate(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "cli_ok")
    out = tmp_path / "cli_ok.json"
    code = qa.main(["--src", str(src), "--out", str(out)])
    report = json.loads(out.read_text())
    assert code == 0
    assert report["pass_rate"] == 1.0
    dirty = write_synthetic_dataset(tmp_path / "cli_dirty", dirty_contact=True)
    dirty_out = tmp_path / "cli_dirty.json"
    dirty_code = qa.main(["--src", str(dirty), "--out", str(dirty_out)])
    dirty_report = json.loads(dirty_out.read_text())
    assert dirty_code == 2
    assert dirty_report["pass_rate"] == 0.0


def test_unreported_tracker_is_distinct_but_still_rejected(tmp_path: Path) -> None:
    src = write_synthetic_dataset(tmp_path / "tracker", n_episodes=2)
    path = src / "data/chunk-000/file-000.parquet"
    data = pd.read_parquet(path)
    data["observation.tracker_confidence"] = [[-1., -1.]] * N_FRAMES + [[-1., 0.9]] * N_FRAMES
    data.to_parquet(path, index=False)
    report = qa.run_qa(src)
    assert report["unreported_tracker_episode_indices"] == [0]
    assert report["failed_episode_indices"] == [0, 1]
    assert report["episodes"][1]["checks"]["tracker_confidence"]["status"] == "invalid"
    with pytest.raises(ValueError, match="min_tracker_confidence"):
        qa.run_qa(src, min_tracker_confidence=-1)


def test_no_video_substitution_or_overlay(tmp_path: Path) -> None:
    key = qa.SOURCE_TACTILE_KEYS[0]
    assert not qa.tactile_keys_for_info({"features": {"observation.tactile.left.marker_move": {}}})
    directory = tmp_path / "videos" / key / "chunk-000"
    directory.mkdir(parents=True)
    (directory / "file-000.mp4").touch()
    assert qa.find_video_path(tmp_path, key, file_index=1) is None
    assert qa.find_video_path(tmp_path, key, chunk_index=1) is None


@pytest.mark.parametrize("dry_run", [True, False])
def test_split_input_rejected_before_overwrite(tmp_path: Path, dry_run: bool) -> None:
    src = write_synthetic_dataset(tmp_path / "split", n_episodes=2)
    path = src / "meta/episodes/chunk-000/file-000.parquet"
    episodes = pd.read_parquet(path)
    episodes[f"videos/{SOURCE_VIDEO_KEYS[0]}/file_index"] = [0, 1]
    episodes.to_parquet(path, index=False)
    dst = tmp_path / "out"
    dst.mkdir()
    (dst / "existing").touch()
    with pytest.raises(adapter.AdapterError, match="split video"):
        adapter.convert_dataset(src, dst, head_camera="head_right", dry_run=dry_run, overwrite=True)
    assert (dst / "existing").is_file()
