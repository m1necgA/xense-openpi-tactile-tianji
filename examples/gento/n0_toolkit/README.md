# Tianji Gento & N0-VTLA Offline Adapter / Replay Toolkit

Offline data-adapter, QA gate, world-frame safety gate, paced replay, and N0-VTLA client contracts aligned with official `XenseRobotics-AI/*` repositories (`xense-openpi@89d8298`, `feat/xtac-umi-relative-pose@a83b79d`, `libpytianji@16cd626`, `xense-taccap-lerobot@28b1070`, `lerobot-xense@4b33cc4`) and A800 `N0-VTLA` (`xtac_umi_g1_29d`).

## Evidence Tier (`SIMULATION / OFFLINE ONLY — REAL HARDWARE NO-GO`)

- **Verified (`unit_test` + `offline_ffmpeg`)**:
  - Column-major rot6d + Gram-Schmidt roundtrip, 1:1 metric per-hand frame-0 rebase, pure-yaw `Rz(-yaw0)` Head-0 export, 60-deg heading elevation guard;
  - World-frame (`W`) table height, AABB workspace, inter-arm distance (`>= 0.18 m`), and `20 mm` tracking error gates (`libpytianji` built-in SDK-local inter-arm/workspace checks kept disabled);
  - Paced `1/fps` replay loop with live `get_state()` polling and `dry_run=true` / `execute=false` defaults;
  - Official `xense-taccap-lerobot v0.1.6+` ingestion (explicit `--source-tcp-convention`), idempotent `mirrored-v1 -> same-axes` (`left_tcp.r4..r6` negation for A800 N0-VTLA), LeRobot v3 multi-episode single-MP4 `from_timestamp` QA & `ffmpeg trim+concat` slicing, `GSPS01...m/s` finger parsing;
  - N0-VTLA server metadata guards (blocks double `RelRotAbsoluteActions` composition, blocks double tactile baseline latching, rejects PyTorch RTC / `--record`), multi-episode `TactileBaselineLatch.reset()`, 29D virtual Head-0 state builder & distribution gate.
- **Not verified in this branch (`hardware NO-GO`)**:
  - Live `libpytianji` hardware connection / `simulate=True` C++ controller verification;
  - Field calibration of `T_W_base`, slave `tool_kine`, wrist camera `0/180 deg` orientation, and 4-channel tactile finger mapping;
  - Live checkpoint forward pass on A800 `N0-VTLA`.

## Quick Verification

```bash
pytest -q examples/gento/tests
pytest -q examples/gento/n0_toolkit
python3 examples/gento/replay.py --run examples/gento/runs/dry-run.yaml
```

### TacVerse QA and conversion limits

An absent tracker column skips only the confidence check. An episode with all
values equal to -1 is listed in `unreported_tracker_episode_indices` and
remains rejected. Mixed negative and measured values also fail. Only the
recognized source and N0 tactile camera keys qualify for the baseline check.

QA looks up the requested video chunk and file exactly. For split streams,
provide file-local timestamps. The converter supports one shared video per
camera (chunk 0, file 0) and rejects split inputs before replacing output.
