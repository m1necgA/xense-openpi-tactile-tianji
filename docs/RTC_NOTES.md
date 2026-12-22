# RTC Implementation & Deployment Boundaries (Aligned to `XenseRobotics-AI/xense-openpi@89d8298`)

> Supersedes the four 2026-12-02 root drafts (`rtc.md`, `rtc-review.md`, `rtc-review-jax-30hz.md`, `rtc-complete.md`, originally written against `bdfbd4f`).

## 1. Hard Deployment Rules

| Backend / Stack | RTC Client Allowed? | Verified Behavior |
|---|---|---|
| **PyTorch / N0-VTLA (`149591`)** | **NO (FORBIDDEN)** | `websocket_client_policy.py` always forwards `execution_horizon`; `Policy.infer()` passes kwargs straight through to `pi0_pytorch.py` `sample_actions` / `training_time_rtc_sample_actions`, which do not accept `execution_horizon` and raise `TypeError` unconditionally—even when `enable_training_time_rtc=False`. |
| **JAX 30 Hz (`enable_training_time_rtc: true`)** | **Conditional** | Model-side prefix freezing matches Algorithm 1 (prefix matches bit-for-bit, loss masks prefix), **but client bugs H1/H3/L7 remain unfixed in upstream `89d8298`**. |
| **Gento / Tianji Replay & N0 Client** | **NO** | `examples/gento/` and `examples/gento/n0_toolkit/gento_n0_client.py` explicitly disable RTC and reject `rtc_enabled=True` (`ValueError`). |

## 2. Unfixed Upstream Bugs in `89d8298`

1. **H1 (Warmup tail jump)**: With `--rtc-enabled`, the warmup chunk leaves the queue pointing at the tail of chunk 0 on episode start, producing an initial jump.
2. **H3 (TypeError on PyTorch & `--record`)**: Client sends `execution_horizon` (`packages/xense-client/src/xense_client/websocket_client_policy.py:53-56`), which crashes PyTorch sampling (`src/openpi/models_pytorch/pi0_pytorch.py:495,583-591`) with `TypeError` (often misreported by client wrappers as server failure).
3. **L7 (Config vs README mismatch)**: Official XTac-UMI YAML configs leave `enable_training_time_rtc: false`, while README examples enable client-side RTC; JAX silently ignores prefix conditioning when disabled, whereas PyTorch crashes.
4. **M1/M2**: `reset()` does not cancel in-flight async inference; frozen delay can exceed `max_delay=10` under slow ticks.
5. **L1 (Loss scale)**: Training-time RTC sums loss across action dims rather than averaging (~32× scale vs non-RTC); never compare raw loss curves directly.

## 3. Recommended Policy

- For **N0-VTLA** and **Gento** offline/sim/future deployment: keep `rtc_enabled=False` and use synchronous chunked inference (`gento_n0_client.py`) until PyTorch RTC kwargs and H1/M1 are fixed and tested end-to-end.
- Full historical audit logs from 2026-12-02 remain preserved in git history (`main@8c287ec`).
