#!/usr/bin/env python3
"""DEPRECATED / DO NOT RUN ON REAL HARDWARE

This private Gento serving script is frozen. Its default config name
`pi05_gento_finetune` and default checkpoint path do not exist in this
repository. It also emits HWC images, while official XTac-UMI inputs expect
CHW. Do not use it to drive a robot.

When a real Gento / Tianji training config exists, serve with the official
entry:
    python scripts/serve_policy.py --port=8000 policy:checkpoint \\
        --policy.config=<real-config-name> --policy.dir=<checkpoint>

The original source below is kept only so git history stays readable.
"""

from __future__ import annotations

if __name__ == "__main__":
    raise SystemExit(
        "DEPRECATED / DO NOT RUN ON REAL HARDWARE: scripts/gento_serve_policy.py is frozen. "
        "Use scripts/serve_policy.py after a real training config exists."
    )

from collections.abc import Mapping
import dataclasses
import logging
import pathlib
import socket
from typing import Any

import av
import cv2
import numpy as np
import tyro
from xense_client import base_policy as _base_policy

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config

DEFAULT_CHECKPOINT_DIR = pathlib.Path(
    "/shared_disk/users/weijie.ke/openpi_tj/checkpoints/pi05_gento_finetune/pi05_gento_finetune/1000"
)
DEFAULT_CONFIG_NAME = "pi05_gento_finetune"
DEFAULT_PROMPT = "uncap the pen"
GENTO_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
GENTO_STATE_DIM = 21
GENTO_ACTION_DIM = 21
IMAGE_SIZE = 224
WRIST_BOTTOM_CROP_PX = 48

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Args:
    checkpoint_dir: pathlib.Path = DEFAULT_CHECKPOINT_DIR
    config_name: str = DEFAULT_CONFIG_NAME
    host: str = "0.0.0.0"
    port: int = 8000
    default_prompt: str | None = None
    state_dim: int = GENTO_STATE_DIM
    action_dim: int = GENTO_ACTION_DIM
    chunk_size: int = 30
    record: bool = False
    warmup: bool = True


class CompressedObservationDecoder:
    """Decode the quad compressed_image sent by the real Gento client.

    Quad layout (verified against the recorder): top-left = cam_high,
    bottom-left = cam_left_wrist, bottom-right = cam_right_wrist.
    """

    def __init__(self) -> None:
        av.logging.set_level(av.logging.PANIC)
        # Keep this context alive because H264 P-frames reference earlier frames.
        self._h264_decoder = av.CodecContext.create("h264", "r")
        self._last_frame_rgb: np.ndarray | None = None

    def decode(self, obs: dict) -> tuple[dict, float]:
        compressed = obs.get("compressed_image")
        if not isinstance(compressed, dict):
            raise ValueError("observation must contain a 'compressed_image' mapping")
        packets = compressed.get("packets")
        if (
            not isinstance(packets, list)
            or not packets
            or not all(isinstance(packet, bytes) and packet for packet in packets)
        ):
            raise ValueError("compressed_image.packets must be a non-empty list of non-empty bytes")
        image_format = str(compressed.get("format", "")).lower()
        image_size = int(compressed.get("image_size", IMAGE_SIZE))
        quad_rgb = self._decode_quad_rgb(packets, image_format)
        decoded = {key: value for key, value in obs.items() if key != "compressed_image"}
        decoded["images"] = self._split_and_resize(quad_rgb, image_size)
        return decoded, 0.0

    def _decode_quad_rgb(self, packets: list[bytes], image_format: str) -> np.ndarray:
        if any(codec in image_format for codec in ("jpeg", "jpg", "png")):
            quad_bgr = cv2.imdecode(np.frombuffer(packets[-1], dtype=np.uint8), cv2.IMREAD_COLOR)
            if quad_bgr is None:
                raise ValueError(f"OpenCV failed to decode compressed image format {image_format!r}")
            return cv2.cvtColor(quad_bgr, cv2.COLOR_BGR2RGB)

        if any(codec in image_format for codec in ("h264", "avc", "x264")):
            latest_frame = None
            try:
                for payload in packets:
                    for packet in self._h264_decoder.parse(payload):
                        frames = self._h264_decoder.decode(packet)
                        if frames:
                            latest_frame = frames[-1]
            except av.FFmpegError as error:
                raise ValueError(f"FFmpeg failed to decode H264 image: {error}") from error
            if latest_frame is not None:
                self._last_frame_rgb = latest_frame.to_ndarray(format="rgb24")
            elif self._last_frame_rgb is None:
                raise ValueError("H264 packet batch produced no frame; the stream is waiting for an IDR frame")
            else:
                logger.warning("H264 packet batch produced no frame; reusing the latest decoded frame")
            return self._last_frame_rgb

        raise ValueError(f"unsupported compressed image format {image_format!r}; expected JPEG, PNG, or H264/AVC")

    @staticmethod
    def _split_and_resize(quad_rgb: np.ndarray, image_size: int) -> dict[str, np.ndarray]:
        height, width = quad_rgb.shape[:2]
        half_height, half_width = height // 2, width // 2
        if WRIST_BOTTOM_CROP_PX >= height - half_height:
            raise ValueError("wrist bottom crop must be smaller than wrist image height")
        split = {
            "cam_high": quad_rgb[:half_height, :half_width],  # top-left
            "cam_left_wrist": quad_rgb[half_height:, :half_width].copy(),  # bottom-left
            "cam_right_wrist": quad_rgb[half_height:, half_width:].copy(),  # bottom-right
        }
        split["cam_left_wrist"][-WRIST_BOTTOM_CROP_PX:, :] = 0
        split["cam_right_wrist"][-WRIST_BOTTOM_CROP_PX:, :] = 0
        return {
            name: np.ascontiguousarray(
                cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA), dtype=np.uint8
            )
            for name, image in split.items()
        }


class GentoPi05Policy(_base_policy.BasePolicy):
    """Thin OpenPI policy wrapper for Gento Pi05 WebSocket inference."""

    def __init__(self, policy: _base_policy.BasePolicy, args: Args) -> None:
        self._policy = policy
        self._args = args
        self._observation_decoder = CompressedObservationDecoder()
        self._metadata = {
            **getattr(policy, "metadata", {}),
            "server": "gento_serve_policy",
            "config_name": args.config_name,
            "checkpoint_dir": str(args.checkpoint_dir),
            "state_dim": args.state_dim,
            "action_dim": args.action_dim,
            "chunk_size": args.chunk_size,
            "cameras": list(GENTO_CAMERAS),
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def infer(self, obs: dict, **kwargs: Any) -> dict:
        # The real client (examples/gento/main.py) sends a quad compressed_image;
        # decode and split it into the three cameras. Direct images inputs still work.
        if "compressed_image" in obs:
            obs, _ = self._observation_decoder.decode(obs)
        result = dict(self._policy.infer(self._normalize_obs(obs), **kwargs))
        if "actions" in result:
            actions = np.asarray(result["actions"], dtype=np.float32)
            # Truncate the model's action horizon to the configured chunk_size.
            result["actions"] = actions[..., : self._args.chunk_size, : self._args.action_dim]
        return result

    def reset(self) -> None:
        reset = getattr(self._policy, "reset", None)
        if callable(reset):
            reset()

    def _normalize_obs(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        images = obs.get("images")
        if not isinstance(images, Mapping):
            raise ValueError("observation must contain an 'images' mapping")
        missing = [camera for camera in GENTO_CAMERAS if camera not in images]
        if missing:
            raise ValueError(f"observation images missing cameras: {missing}")

        if "state" not in obs:
            raise ValueError("observation must contain 'state'")
        state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
        if state.shape[0] != self._args.state_dim:
            raise ValueError(f"expected state shape ({self._args.state_dim},), got {state.shape}")

        normalized = {
            "images": {camera: np.asarray(images[camera]) for camera in GENTO_CAMERAS},
            "state": state,
        }
        if "prompt" in obs and obs["prompt"] is not None:
            normalized["prompt"] = obs["prompt"]
        elif self._args.default_prompt is not None:
            normalized["prompt"] = self._args.default_prompt
        return normalized


def create_policy(args: Args) -> GentoPi05Policy:
    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"checkpoint directory not found: {checkpoint_dir}")
    if not (checkpoint_dir / "params").exists() and not (checkpoint_dir / "model.safetensors").exists():
        raise FileNotFoundError(f"checkpoint must contain params/ or model.safetensors: {checkpoint_dir}")
    train_config = _config.get_config(args.config_name)
    policy = _policy_config.create_trained_policy(
        train_config,
        str(checkpoint_dir),
        default_prompt=args.default_prompt,
    )
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")
    return GentoPi05Policy(policy, args)


def warmup_policy(policy: GentoPi05Policy, args: Args) -> None:
    logger.info("warming up policy")
    zero_image = np.zeros((224, 224, 3), dtype=np.uint8)
    obs = {
        "images": dict.fromkeys(GENTO_CAMERAS, zero_image),
        "state": np.zeros(args.state_dim, dtype=np.float32),
        "prompt": args.default_prompt or DEFAULT_PROMPT,
    }
    result = policy.infer(obs)
    logger.info("warmup OK; actions shape=%s", getattr(result.get("actions"), "shape", None))


def serve(policy: GentoPi05Policy, args: Args) -> None:
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logger.info("starting Gento Pi05 server on %s:%d (%s / %s)", args.host, args.port, hostname, local_ip)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy.metadata,
    )
    server.serve_forever()


def main(args: Args) -> None:
    raise SystemExit(
        "DEPRECATED / DO NOT RUN ON REAL HARDWARE: scripts/gento_serve_policy.py is frozen. "
        "Use scripts/serve_policy.py after a real training config exists."
    )
    logging.basicConfig(level=logging.INFO, force=True)
    logger.info("checkpoint: %s", args.checkpoint_dir)
    logger.info("config: %s", args.config_name)
    policy = create_policy(args)
    if args.warmup:
        warmup_policy(policy, args)
    serve(policy, args)


if __name__ == "__main__":
    main(tyro.cli(Args))
