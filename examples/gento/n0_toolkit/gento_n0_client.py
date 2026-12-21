"""N0-VTLA 推理客户端骨架：触觉基线锁存、(2,H,W,3) 栈、50 步 chunk、RelRot 还原。"""

from __future__ import annotations

import base64
import hashlib
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

import msgpack
import numpy as np

import gento_umi_frame_bridge as bridge
from gento_replay import HAND_DIM, LEFT_TCP, RIGHT_TCP, matrix_to_pose9, pose9_to_matrix
from gento_safety_gates import interpolate_pose

TACTILE_KEYS: tuple[str, ...] = (
    "observation.image.left_wrist_left_tactile",
    "observation.image.left_wrist_right_tactile",
    "observation.image.right_wrist_left_tactile",
    "observation.image.right_wrist_right_tactile",
)
RGB_KEYS: tuple[str, ...] = (
    "observation.image.third_view",
    "observation.image.left_wrist_view",
    "observation.image.right_wrist_view",
)
ACTION_HORIZON = 50
ACTION_CONTRACT_ABSOLUTE = "absolute"
ACTION_CONTRACT_RELROT = "n0vtla_world_relrot"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class PolicyLike(Protocol):
    def infer(self, observation: Mapping[str, Any]) -> Mapping[str, Any]: ...


def _as_hwc(frame: np.ndarray) -> np.ndarray:
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"tactile frame must be (H, W, 3), got {image.shape}")
    return image


def validate_tactile_stack(stack: np.ndarray) -> np.ndarray:
    array = np.asarray(stack)
    if array.ndim != 4:
        raise ValueError(f"CanonicalTactileInputs requires arr.ndim == 4, got {array.ndim}")
    if array.shape[0] < 2 or array.shape[-1] != 3:
        raise ValueError(f"tactile stack must be (T>=2, H, W, 3), got {array.shape}")
    return array


class TactileBaselineLatch:
    """启动时锁存 4 路空载零接触基线。锁存后不再被后续帧覆盖。"""

    def __init__(self, keys: tuple[str, ...] = TACTILE_KEYS) -> None:
        if len(keys) != 4:
            raise ValueError("N0 tactile contract requires exactly 4 channels")
        self.keys = keys
        self.t0_tactile_baseline: dict[str, np.ndarray] | None = None

    @property
    def locked(self) -> bool:
        return self.t0_tactile_baseline is not None

    def latch(self, frames: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        missing = [key for key in self.keys if key not in frames]
        if missing:
            raise KeyError(f"missing tactile channels: {missing}")
        if self.t0_tactile_baseline is None:
            self.t0_tactile_baseline = {key: _as_hwc(frames[key]).copy() for key in self.keys}
        return {key: value.copy() for key, value in self.t0_tactile_baseline.items()}

    def reset(self) -> None:
        """Clear latched baseline at episode boundary so multi-episode runs never leak t0."""
        self.t0_tactile_baseline = None

    def stack(self, frames: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.t0_tactile_baseline is None:
            raise RuntimeError("t0_tactile_baseline is not latched")
        stacked: dict[str, np.ndarray] = {}
        for key in self.keys:
            current = _as_hwc(frames[key])
            baseline = self.t0_tactile_baseline[key]
            if current.shape != baseline.shape:
                raise ValueError(f"{key} shape {current.shape} != baseline {baseline.shape}")
            stacked[key] = validate_tactile_stack(np.stack((baseline, current), axis=0))
        return stacked


def _canonical_pose_dim(vector: np.ndarray) -> int:
    dim = int(np.asarray(vector).shape[-1])
    if dim >= bridge.G1_STATE_DIM:
        return bridge.G1_STATE_DIM
    if dim >= HAND_DIM:
        return HAND_DIM
    raise ValueError(f"RelRot contract needs 20D or 29D poses, got last dim {dim}")


def encode_relrot_delta(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """N0 ``RelRotDeltaActions`` / ``ChunkDeltaToCurrentState``: ``R_a @ R_s.T``.

    Translation is the world-frame difference. Grippers stay absolute. 32D padded
    vectors keep dims ``[29:32]`` unchanged.
    """
    state_arr = np.asarray(state, dtype=np.float64)
    action_arr = np.asarray(action, dtype=np.float64)
    pose_dim = _canonical_pose_dim(state_arr)
    if action_arr.shape[-1] < pose_dim:
        raise ValueError(f"action dim {action_arr.shape[-1]} < pose dim {pose_dim}")
    relative = np.array(action_arr, dtype=np.float64, copy=True)
    encoded = bridge.n0vtla_world_relrot(state_arr[..., :pose_dim], action_arr[..., :pose_dim])
    relative[..., :pose_dim] = encoded
    return relative


def restore_relrot_absolute(
    state: np.ndarray,
    relative: np.ndarray,
    *,
    arms_only: bool = False,
) -> np.ndarray:
    """N0 ``RelRotAbsoluteActions``: ``p_a = p_s + d_p``, ``R_a = R_rel @ R_s``.

    A800 verified ``n0vtla/transforms.py:482`` applies ``_RELROT_BLOCKS`` to left, right,
    and head ``[0:29]`` when unmasked. Pass ``arms_only=True`` to restore only ``[0:20]``
    and leave head ``[20:29]`` untouched (e.g. when head ``action_mask`` is False).
    NOTE: A800 ``scripts/serve_policy.py`` with ``VTLA_ASSET_ID=xtac_umi_g1_29d`` ALREADY
    applies ``RelRotAbsoluteActions`` on the server! Clients must NOT call this a second time.
    """
    state_arr = np.asarray(state, dtype=np.float64)
    relative_arr = np.asarray(relative, dtype=np.float64)
    pose_dim = HAND_DIM if arms_only else _canonical_pose_dim(state_arr)
    if relative_arr.shape[-1] < pose_dim:
        raise ValueError(f"relative dim {relative_arr.shape[-1]} < pose dim {pose_dim}")
    restored = np.array(relative_arr, dtype=np.float64, copy=True)
    if relative_arr.ndim == 1:
        restored[:pose_dim] = bridge.n0vtla_world_relrot_compose(
            state_arr[:pose_dim], relative_arr[:pose_dim]
        )
        return restored
    if relative_arr.ndim != 2:
        raise ValueError(f"relative actions must be (D,) or (H, D), got {relative_arr.shape}")
    state_pose = state_arr[:pose_dim]
    for index, row in enumerate(relative_arr):
        restored[index, :pose_dim] = bridge.n0vtla_world_relrot_compose(state_pose, row[:pose_dim])
    return restored


def restore_relrot_chunk(
    state: np.ndarray,
    chunk: np.ndarray,
    *,
    arms_only: bool = False,
) -> np.ndarray:
    actions = np.asarray(chunk, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[0] != ACTION_HORIZON:
        raise ValueError(f"RelRot chunk must be ({ACTION_HORIZON}, D), got {actions.shape}")
    return restore_relrot_absolute(state, actions, arms_only=arms_only)


def build_virtual_head0_state29(
    left_tcp_w: np.ndarray,
    left_gripper: float,
    right_tcp_w: np.ndarray,
    right_gripper: float,
    T_W_headcam: np.ndarray,
) -> np.ndarray:
    """Build A800 N0-VTLA 29D state in virtual pure-yaw Head-0 frame ``E``.

    Matches A800 ``convert_umi.py:73-86`` & Opus Section 3 #10:
    ``p_E = Rz(psi0)^T (p_W - h0)``, ``R_E = Rz(psi0)^T R_W``.
    Head ``[20:29]`` is the locked head camera pose in ``E`` (retains pitch/roll, not identity).
    """
    h0, psi0 = bridge.head0_from_camera(T_W_headcam)
    left_e = bridge.world_to_head0(left_tcp_w, h0, psi0)
    right_e = bridge.world_to_head0(right_tcp_w, h0, psi0)
    head_e = bridge.world_to_head0(T_W_headcam, h0, psi0)
    return np.concatenate(
        (
            matrix_to_pose9(left_e),
            [float(np.clip(left_gripper, 0.0, 1.0))],
            matrix_to_pose9(right_e),
            [float(np.clip(right_gripper, 0.0, 1.0))],
            matrix_to_pose9(head_e),
        )
    ).astype(np.float32)


def check_state_distribution_gate(
    state: np.ndarray,
    q01: np.ndarray,
    q99: np.ndarray,
    *,
    margin_frac: float = 0.10,
) -> dict[str, Any]:
    """Opus Section 3 #12: reject start states outside training [q01, q99] expanded by margin_frac."""
    s = np.asarray(state, dtype=np.float64).reshape(-1)
    lo = np.asarray(q01, dtype=np.float64).reshape(-1)
    hi = np.asarray(q99, dtype=np.float64).reshape(-1)
    n = min(len(s), len(lo), len(hi))
    span = np.maximum(hi[:n] - lo[:n], 1e-6)
    low_bound = lo[:n] - float(margin_frac) * span
    high_bound = hi[:n] + float(margin_frac) * span
    bad = np.flatnonzero((s[:n] < low_bound) | (s[:n] > high_bound))
    return {
        "ok": len(bad) == 0,
        "out_of_range_dims": [int(i) for i in bad],
        "margin_frac": float(margin_frac),
    }


def _require_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a strict bool, got {type(value).__name__}: {value!r}")
    return value


def validate_n0_server_metadata(
    metadata: Mapping[str, Any],
    *,
    client_action_contract: str = ACTION_CONTRACT_ABSOLUTE,
    rtc_enabled: bool = False,
    record_enabled: bool = False,
    client_latches_tactile: bool = True,
    require_explicit_contract: bool = True,
) -> None:
    """Enforce A800 N0-VTLA & Opus Section 1.5/3/7.A.10 serving contracts before inference.

    Fail-closed by default: rejects empty/incomplete server metadata or non-bool
    contract fields (e.g. ``"false"``, ``0``, ``[]``) rather than guessing.
    """
    if not isinstance(metadata, Mapping):
        raise ValueError(f"server metadata must be a mapping, got {type(metadata).__name__}")
    if client_action_contract not in (ACTION_CONTRACT_ABSOLUTE, ACTION_CONTRACT_RELROT):
        raise ValueError(
            f"client_action_contract must be {ACTION_CONTRACT_ABSOLUTE!r} or "
            f"{ACTION_CONTRACT_RELROT!r}, got {client_action_contract!r}"
        )
    if _require_strict_bool(rtc_enabled, "rtc_enabled"):
        raise RuntimeError(
            "RTC client is forbidden on PyTorch / N0-VTLA: PyTorch sample_actions rejects execution_horizon (H3)"
        )
    if _require_strict_bool(record_enabled, "record_enabled"):
        raise RuntimeError(
            "--record (PolicyRecorder) is incompatible with extra kwargs and disabled for N0 safety (H3)"
        )
    _require_strict_bool(client_latches_tactile, "client_latches_tactile")
    _require_strict_bool(require_explicit_contract, "require_explicit_contract")

    if "enable_training_time_rtc" in metadata and metadata["enable_training_time_rtc"] is not None:
        if _require_strict_bool(metadata["enable_training_time_rtc"], "enable_training_time_rtc"):
            raise RuntimeError("server advertises training-time RTC enabled, incompatible with N0 client")

    horizon = metadata.get("action_horizon")
    if horizon is not None:
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
            raise ValueError(f"action_horizon must be an integer, got {type(horizon).__name__}: {horizon!r}")
        if int(horizon) != ACTION_HORIZON:
            raise ValueError(f"expected action_horizon={ACTION_HORIZON}, server reported {horizon}")

    actions_are_absolute = metadata.get("actions_are_absolute")
    if actions_are_absolute is None:
        if require_explicit_contract:
            raise ValueError(
                "MISSING CONTRACT: server metadata omitted 'actions_are_absolute'. "
                "Refusing to guess whether actions are absolute or RelRot delta."
            )
    else:
        actions_are_absolute = _require_strict_bool(actions_are_absolute, "actions_are_absolute")
        if actions_are_absolute is True and client_action_contract == ACTION_CONTRACT_RELROT:
            raise ValueError(
                "DOUBLE COMPOSITION BLOCKED: server metadata declares actions_are_absolute=True "
                "(A800 serve_policy.py already runs RelRotAbsoluteActions), so client must use "
                "action_contract='absolute'."
            )
        if actions_are_absolute is False and client_action_contract == ACTION_CONTRACT_ABSOLUTE:
            raise ValueError(
                "server metadata declares actions_are_absolute=False (raw RelRot delta), "
                "but client action_contract='absolute' would skip restoration."
            )

    owner = metadata.get("tactile_baseline_owner")
    if owner is None:
        if require_explicit_contract:
            raise ValueError(
                "MISSING CONTRACT: server metadata omitted 'tactile_baseline_owner' "
                "('client' or 'server'). Refusing to risk double tactile baseline latching."
            )
    else:
        if not isinstance(owner, str) or owner not in ("client", "server"):
            raise ValueError(f"invalid tactile_baseline_owner={owner!r}; expected 'client' or 'server'")
        if owner == "server" and client_latches_tactile:
            raise ValueError(
                "DOUBLE TACTILE LATCH BLOCKED: server owns tactile baseline (e.g. serve_zmq.py), "
                "so client must send single frames rather than latching a second baseline."
            )


def _blend_action(previous: np.ndarray, nxt: np.ndarray, alpha: float) -> np.ndarray:
    previous = np.asarray(previous, dtype=np.float64)
    nxt = np.asarray(nxt, dtype=np.float64)
    out = (1.0 - alpha) * previous + alpha * nxt
    for tcp in (LEFT_TCP, RIGHT_TCP):
        start = pose9_to_matrix(previous[tcp])
        end = pose9_to_matrix(nxt[tcp])
        out[tcp] = matrix_to_pose9(interpolate_pose(start, end, alpha))
    out[9] = float(np.clip(out[9], 0.0, 1.0))
    out[19] = float(np.clip(out[19], 0.0, 1.0))
    return out


class ActionChunkExecutor:
    """50-step chunk：执行前 K 步，交界处平滑插值。"""

    def __init__(
        self,
        horizon: int = ACTION_HORIZON,
        execute_k: int = 8,
        blend_steps: int = 4,
    ) -> None:
        if horizon != ACTION_HORIZON:
            raise ValueError(f"N0 action horizon must be {ACTION_HORIZON}, got {horizon}")
        if not 1 <= execute_k <= horizon:
            raise ValueError(f"execute_k must be in [1, {horizon}], got {execute_k}")
        self.horizon = horizon
        self.execute_k = execute_k
        self.blend_steps = max(0, int(blend_steps))
        self._queue: list[np.ndarray] = []
        self._executed_in_chunk = 0
        self._last_action: np.ndarray | None = None
        self.chunks_seen = 0

    @property
    def needs_chunk(self) -> bool:
        return not self._queue

    def ingest_chunk(self, chunk: np.ndarray) -> None:
        actions = np.asarray(chunk, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[0] != self.horizon:
            raise ValueError(f"action chunk must be ({self.horizon}, D), got {actions.shape}")
        if actions.shape[1] < HAND_DIM:
            raise ValueError(f"action dim must be >= {HAND_DIM}, got {actions.shape[1]}")
        selected = [row[:HAND_DIM].copy() for row in actions[: self.execute_k]]
        if self._last_action is not None and self.blend_steps > 0:
            blended: list[np.ndarray] = []
            first = selected[0]
            for index in range(1, self.blend_steps + 1):
                blended.append(_blend_action(self._last_action, first, index / (self.blend_steps + 1)))
            selected = blended + selected
        self._queue = selected
        self._executed_in_chunk = 0
        self.chunks_seen += 1

    def reset(self) -> None:
        self._queue.clear()
        self._executed_in_chunk = 0
        self._last_action = None

    def pop(self) -> np.ndarray:
        if not self._queue:
            raise RuntimeError("no action remaining in the current chunk")
        action = self._queue.pop(0)
        self._last_action = action.copy()
        self._executed_in_chunk += 1
        return action


@dataclass
class OpenLoopCompareResult:
    executed: np.ndarray
    reference: np.ndarray
    mean_l2: float
    max_l2: float
    steps: int


class MockN0Policy:
    """离线策略：把观测状态复制成 50 步 chunk，可叠加记录动作。"""

    def __init__(self, recorded_actions: np.ndarray | None = None) -> None:
        self.recorded_actions = None if recorded_actions is None else np.asarray(recorded_actions, dtype=np.float64)
        self.calls = 0
        self.last_observation: dict[str, Any] | None = None
        self.metadata: dict[str, Any] = {
            "server": "mock-n0-absolute",
            "action_horizon": ACTION_HORIZON,
            "actions_are_absolute": True,
            "tactile_baseline_owner": "client",
        }

    def infer(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        self.calls += 1
        self.last_observation = dict(observation)
        for key in TACTILE_KEYS:
            if key not in observation:
                raise KeyError(f"policy observation missing {key}")
            validate_tactile_stack(observation[key])
        state = np.asarray(observation["observation.state"], dtype=np.float64).reshape(-1)
        if self.recorded_actions is None:
            chunk = np.repeat(state[:HAND_DIM][None, :], ACTION_HORIZON, axis=0)
        else:
            start = min((self.calls - 1) * 8, max(len(self.recorded_actions) - 1, 0))
            window = self.recorded_actions[start : start + ACTION_HORIZON]
            if len(window) < ACTION_HORIZON:
                pad = np.repeat(window[-1:] if len(window) else state[:HAND_DIM][None, :], ACTION_HORIZON - len(window), axis=0)
                window = np.concatenate((window, pad), axis=0) if len(window) else pad
            chunk = window[:, :HAND_DIM]
        return {"actions": chunk.astype(np.float32)}


@dataclass
class GentoN0Client:
    policy: PolicyLike
    execute_k: int = 8
    blend_steps: int = 4
    action_contract: str = ACTION_CONTRACT_ABSOLUTE
    latch: TactileBaselineLatch = field(default_factory=TactileBaselineLatch)
    executor: ActionChunkExecutor = field(init=False)
    _verified_metadata: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _verified_generation: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.action_contract not in (ACTION_CONTRACT_ABSOLUTE, ACTION_CONTRACT_RELROT):
            raise ValueError(
                f"action_contract must be {ACTION_CONTRACT_ABSOLUTE!r} or "
                f"{ACTION_CONTRACT_RELROT!r}, got {self.action_contract!r}"
            )
        self.executor = ActionChunkExecutor(ACTION_HORIZON, self.execute_k, self.blend_steps)

    def start(self, unloaded_tactile_frames: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self.latch.latch(unloaded_tactile_frames)

    def reset_episode(self) -> None:
        """Reset both latched tactile baseline and chunk executor between episodes."""
        self.latch.reset()
        self.executor.reset()

    def verify_server(
        self,
        metadata: Mapping[str, Any],
        *,
        rtc_enabled: bool = False,
        record_enabled: bool = False,
        client_latches_tactile: bool = True,
    ) -> None:
        validate_n0_server_metadata(
            metadata,
            client_action_contract=self.action_contract,
            rtc_enabled=rtc_enabled,
            record_enabled=record_enabled,
            client_latches_tactile=client_latches_tactile,
        )
        self._verified_metadata = dict(metadata)
        self._verified_generation = int(getattr(self.policy, "_connect_generation", 0))

    def _ensure_server_verified(self) -> None:
        """Fail-closed: verify metadata before first inference and after every reconnect.

        If a WebSocket client disconnects or reconnects (bumping ``_connect_generation``),
        any cached actions and chunk-boundary blend state are wiped immediately before
        re-verifying the server contract so zero stale actions can ever be emitted.
        """
        if isinstance(self.policy, WebsocketPolicyClient):
            gen = int(self.policy._connect_generation)
            needs_reconnect = self.policy._conn is None
            drifted = (
                needs_reconnect
                or self._verified_metadata is None
                or self._verified_generation != gen
            )
            if drifted:
                self.executor.reset()
                if needs_reconnect:
                    self.policy.connect()
                if self.policy.metadata is None:
                    raise RuntimeError("UNVERIFIED SERVER: WebSocket client has no server metadata")
                self.verify_server(self.policy.metadata)
            return

        gen = int(getattr(self.policy, "_connect_generation", 0))
        if self._verified_metadata is None or self._verified_generation != gen:
            self.executor.reset()
            policy_meta = getattr(self.policy, "metadata", None)
            if isinstance(policy_meta, Mapping):
                self.verify_server(policy_meta)
            else:
                raise RuntimeError(
                    "UNVERIFIED SERVER: call verify_server(metadata) before step() / infer()"
                )

    def build_observation(
        self,
        state: np.ndarray,
        tactile_frames: Mapping[str, np.ndarray],
        prompt: str = "",
        rgb_frames: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        if not self.latch.locked:
            raise RuntimeError("call start() to latch t0_tactile_baseline before inference")
        observation: dict[str, Any] = {
            "observation.state": np.asarray(state, dtype=np.float32),
            "prompt": prompt,
        }
        if rgb_frames is not None:
            for key, frame in rgb_frames.items():
                observation[key] = _as_hwc(frame)
        observation.update(self.latch.stack(tactile_frames))
        return observation

    def step(
        self,
        state: np.ndarray,
        tactile_frames: Mapping[str, np.ndarray],
        prompt: str = "",
        rgb_frames: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        observation = self.build_observation(state, tactile_frames, prompt, rgb_frames=rgb_frames)
        # Check connection generation & contract BEFORE popping any cached action!
        self._ensure_server_verified()
        if self.executor.needs_chunk:
            result = self.policy.infer(observation)
            # Guard against an internal reconnect during infer() changing the server contract
            if isinstance(self.policy, WebsocketPolicyClient):
                if self._verified_generation != int(self.policy._connect_generation):
                    self.executor.reset()
                    self.verify_server(self.policy.metadata or {})
            chunk = np.asarray(result["actions"])
            if self.action_contract == ACTION_CONTRACT_RELROT:
                chunk = restore_relrot_chunk(state, chunk)
            self.executor.ingest_chunk(chunk)
        return self.executor.pop()

    def offline_open_loop_compare(
        self,
        recorded_states: np.ndarray,
        recorded_actions: np.ndarray,
        tactile_frames_over_time: list[Mapping[str, np.ndarray]],
        unloaded_baseline: Mapping[str, np.ndarray],
    ) -> OpenLoopCompareResult:
        """离线单集开环：按记录状态推理，与记录动作比对。"""
        states = np.asarray(recorded_states, dtype=np.float64)
        actions = np.asarray(recorded_actions, dtype=np.float64)
        if len(states) != len(tactile_frames_over_time):
            raise ValueError("tactile sequence length must match recorded states")
        self.start(unloaded_baseline)
        executed = []
        for index, state in enumerate(states):
            executed.append(self.step(state, tactile_frames_over_time[index]))
        executed_arr = np.stack(executed, axis=0)
        reference = actions[: len(executed_arr), :HAND_DIM]
        delta = np.linalg.norm(executed_arr[:, :HAND_DIM] - reference, axis=-1)
        return OpenLoopCompareResult(
            executed=executed_arr,
            reference=reference,
            mean_l2=float(delta.mean()) if len(delta) else 0.0,
            max_l2=float(delta.max()) if len(delta) else 0.0,
            steps=int(len(executed_arr)),
        )


def pack_array(obj: Any) -> Any:
    """msgpack default hook compatible with official ``msgpack_numpy.pack_array``."""
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def unpack_array(obj: Any) -> Any:
    if isinstance(obj, dict) and b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if isinstance(obj, dict) and b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(payload: Any) -> bytes:
    return msgpack.packb(payload, default=pack_array, use_bin_type=True)


def unpackb(payload: bytes) -> Any:
    return msgpack.unpackb(payload, object_hook=unpack_array, raw=False)


def _ws_accept_key(key: str) -> str:
    digest = hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _recv_exact(conn: socket.socket, size: int, buf: bytearray | None = None) -> bytes:
    chunks = bytearray()
    if buf:
        take = min(size, len(buf))
        chunks.extend(buf[:take])
        del buf[:take]
    while len(chunks) < size:
        piece = conn.recv(size - len(chunks))
        if not piece:
            raise ConnectionError("websocket peer closed")
        chunks.extend(piece)
    return bytes(chunks)


def _ws_send(conn: socket.socket, payload: bytes, *, opcode: int = 0x2, mask: bool = False) -> None:
    header = bytearray()
    header.append(0x80 | (opcode & 0x0F))
    length = len(payload)
    mask_bit = 0x80 if mask else 0x00
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    data = payload
    if mask:
        masking_key = os.urandom(4)
        header.extend(masking_key)
        data = bytes(byte ^ masking_key[index % 4] for index, byte in enumerate(payload))
    conn.sendall(bytes(header) + data)


def _ws_recv(conn: socket.socket, buf: bytearray | None = None) -> bytes:
    header = _recv_exact(conn, 2, buf)
    opcode = header[0] & 0x0F
    masked = bool(header[1] & 0x80)
    length = header[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(conn, 2, buf))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(conn, 8, buf))[0]
    masking_key = _recv_exact(conn, 4, buf) if masked else b""
    payload = _recv_exact(conn, length, buf)
    if masked:
        payload = bytes(byte ^ masking_key[index % 4] for index, byte in enumerate(payload))
    if opcode == 0x8:
        raise ConnectionError("websocket close frame")
    if opcode == 0x9:
        _ws_send(conn, payload, opcode=0xA, mask=False)
        return _ws_recv(conn, buf)
    if opcode not in (0x1, 0x2):
        raise RuntimeError(f"unsupported websocket opcode {opcode}")
    return payload


def _http_headers(raw: bytes) -> dict[str, str]:
    text = raw.decode("iso-8859-1")
    lines = text.split("\r\n")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        headers[key.strip().lower()] = value.strip()
    return headers


class MockN0RelRotPolicy:
    """Offline N0 stand-in: encode recorded absolute poses as 50-step RelRotDelta."""

    def __init__(self, recorded_absolute: np.ndarray, *, execute_k: int = 8) -> None:
        recorded = np.asarray(recorded_absolute, dtype=np.float64)
        if recorded.ndim != 2 or recorded.shape[1] < HAND_DIM:
            raise ValueError(f"recorded absolute actions must be [T, >=20], got {recorded.shape}")
        if not 1 <= int(execute_k) <= ACTION_HORIZON:
            raise ValueError(f"execute_k must be in [1, {ACTION_HORIZON}], got {execute_k}")
        self.recorded_absolute = recorded
        self.execute_k = int(execute_k)
        self.calls = 0
        self.last_observation: dict[str, Any] | None = None
        self.last_relative_chunk: np.ndarray | None = None
        self.metadata: dict[str, Any] = {
            "server": "mock-n0-relrot",
            "action_horizon": ACTION_HORIZON,
            "actions_are_absolute": False,
            "tactile_baseline_owner": "client",
        }

    def infer(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        self.calls += 1
        self.last_observation = dict(observation)
        for key in TACTILE_KEYS:
            if key not in observation:
                raise KeyError(f"policy observation missing {key}")
            validate_tactile_stack(observation[key])
        state = np.asarray(observation["observation.state"], dtype=np.float64).reshape(-1)
        start = min((self.calls - 1) * self.execute_k, max(len(self.recorded_absolute) - 1, 0))
        window = self.recorded_absolute[start : start + ACTION_HORIZON]
        if len(window) < ACTION_HORIZON:
            pad_src = window[-1:] if len(window) else state[None, : self.recorded_absolute.shape[1]]
            pad = np.repeat(pad_src, ACTION_HORIZON - len(window), axis=0)
            window = np.concatenate((window, pad), axis=0) if len(window) else pad
        relative = np.stack([encode_relrot_delta(state, row) for row in window], axis=0)
        self.last_relative_chunk = relative
        return {"actions": relative.astype(np.float32)}


class MockN0WebsocketPolicyServer:
    """Stdlib RFC6455 stand-in for ``serve_policy.py``. Binds 127.0.0.1 only."""

    def __init__(self, policy: PolicyLike, metadata: Mapping[str, Any] | None = None) -> None:
        self.policy = policy
        self.metadata = dict(metadata or {"server": "mock-n0-gento", "action_horizon": ACTION_HORIZON})
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self.host, self.port = self._sock.getsockname()[:2]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, name="mock-n0-ws", daemon=True)
        self.infer_count = 0

    def start(self) -> "MockN0WebsocketPolicyServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            with socket.create_connection((self.host, self.port), timeout=0.2):
                pass
        except OSError:
            pass
        self._thread.join(timeout=2.0)
        self._sock.close()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self._handle(conn)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle(self, conn: socket.socket) -> None:
        conn.settimeout(2.0)
        request = b""
        while b"\r\n\r\n" not in request:
            piece = conn.recv(4096)
            if not piece:
                return
            request += piece
            if len(request) > 65536:
                return
        headers = _http_headers(request)
        key = headers.get("sec-websocket-key")
        if not key:
            return
        accept = _ws_accept_key(key)
        response = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        )
        conn.sendall(response.encode("ascii"))
        _ws_send(conn, packb(self.metadata), opcode=0x2, mask=False)
        while not self._stop.is_set():
            try:
                payload = _ws_recv(conn)
            except (ConnectionError, OSError, socket.timeout):
                return
            observation = unpackb(payload)
            result = self.policy.infer(observation)
            self.infer_count += 1
            _ws_send(conn, packb(result), opcode=0x2, mask=False)


class WebsocketPolicyClient:
    """Minimal client matching official WebsocketClientPolicy infer contract."""

    def __init__(self, host: str, port: int, *, timeout_s: float = 2.0) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._conn: socket.socket | None = None
        self.metadata: dict[str, Any] | None = None
        self._connect_generation: int = 0

    def connect(self) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout_s
        conn: socket.socket | None = None
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                conn = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
                break
            except OSError as error:
                last_error = error
                time.sleep(0.02)
        if conn is None:
            raise ConnectionError(f"websocket connect failed: {last_error}")
        conn.settimeout(self.timeout_s)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET / HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        conn.sendall(request.encode("ascii"))
        response = b""
        while b"\r\n\r\n" not in response:
            piece = conn.recv(4096)
            if not piece:
                raise ConnectionError("websocket handshake closed")
            response += piece
        head, leftover = response.split(b"\r\n\r\n", 1)
        if b"101" not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError(f"websocket handshake failed: {head[:120]!r}")
        self._rx_buf = bytearray(leftover)
        metadata = unpackb(_ws_recv(conn, self._rx_buf))
        self._conn = conn
        self.metadata = dict(metadata)
        self._connect_generation += 1
        return self.metadata

    def infer(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        if self._conn is None:
            self.connect()
        assert self._conn is not None
        _ws_send(self._conn, packb(dict(observation)), opcode=0x2, mask=True)
        payload = _ws_recv(self._conn, getattr(self, "_rx_buf", None))
        result = unpackb(payload)
        if not isinstance(result, dict) or "actions" not in result:
            raise RuntimeError(f"policy server returned unexpected payload: {type(result)}")
        return result

    def close(self) -> None:
        if self._conn is not None:
            try:
                _ws_send(self._conn, b"", opcode=0x8, mask=True)
            except OSError:
                pass
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
            self.metadata = None


class HybridFaultBus:
    """Any gripper / tactile / arm fault trips ``backend.estop()``."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.faults: list[str] = []

    def report(self, source: str, ok: bool, detail: str = "") -> None:
        if ok:
            return
        self.faults.append(f"{source}: {detail or 'fault'}")
        self.backend.estop()
        raise RuntimeError(f"hybrid fault -> estop ({source}): {detail}")


class MockTaccapFollower:
    """Offline TacCap follower. 0 = closed, 1 = open. Disconnect is a hard fault."""

    def __init__(self, side: str, *, connected: bool = True, position: float = 1.0) -> None:
        if side not in ("left", "right"):
            raise ValueError(f"side must be left or right, got {side!r}")
        self.side = side
        self.connected = bool(connected)
        self.position = float(np.clip(position, 0.0, 1.0))
        self.commands: list[float] = []

    def get_position(self) -> float:
        if not self.connected:
            raise RuntimeError(f"{self.side} TaccapFollower disconnected")
        return self.position

    def set_position(self, target: float) -> None:
        if not self.connected:
            raise RuntimeError(f"{self.side} TaccapFollower disconnected")
        value = float(target)
        if not np.isfinite(value):
            raise RuntimeError(f"{self.side} gripper command is not finite")
        self.position = float(np.clip(value, 0.0, 1.0))
        self.commands.append(self.position)

    def disconnect(self) -> None:
        self.connected = False

