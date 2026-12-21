# Experimental Offline Diagnostics (Simulation Only)

These standalone scripts are **experimental offline diagnostic harnesses** retained under `examples/gento/experimental/` to document and reproduce offline coordinate, Pink C++ IK, seed-projection, and interpolation/tolerance studies. They are **not** part of any hardware execution path.

> **STATUS**: `SIMULATION / OFFLINE ONLY — HARDWARE NO-GO`

## Files

| Script | Purpose | Optional Dependencies |
|---|---|---|
| [`audit_frame_contract.py`](audit_frame_contract.py) | Verify `action[t] == state[t+1]` shift and compare head-yaw vs hand-yaw projections without fallback | `numpy`, `pandas`, `pyarrow` |
| [`offline_pink_audit.py`](offline_pink_audit.py) | Replay 20D/29D TCP plans through C++ `PinkIKModel` (`marvin_m6.urdf`) and log per-frame residuals/steps | `_pink_ik_verify` (C++ Pinocchio binding), `scipy` |
| [`crossed_pink.py`](crossed_pink.py) | Two-factor crossed study separating fixed world TCP targets (`anchor` J4) from 6 numerical IK seeds | `_pink_ik_verify`, `offline_pink_audit` |
| [`audit_tolerance.py`](audit_tolerance.py) | Compare `feedback`, `linear`, and `CubicSpline + RotationSpline` interpolation and solver tolerances; export hashed world TCP probes (`<f8`) | `_pink_ik_verify`, `scipy` |

## Usage

Run from the repository root with `PYTHONPATH=examples/gento:examples/gento/experimental` (plus the build path of `_pink_ik_verify` when running Pink scripts):

```bash
PYTHONPATH=examples/gento:examples/gento/experimental python3 examples/gento/experimental/audit_frame_contract.py <inputs_manifest.json> <out.csv>
```
