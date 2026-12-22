"""Run from results root. Virtual geometric controls only, no Gento calibration."""
import ast
import csv
import os
from pathlib import Path
import sys

import numpy as np
from tianji_frames import FLEXIV_FORWARD04_C, tool_kine_to_matrix

adapter = Path(os.environ.get('XENSE_RELPOSE_DIR', '../xense-official-audit-20261221/xense-openpi-relpose')) / 'examples/xtac_umi_bi_flexiv_rizon4_rt/policy_adapter.py'
assignment, = [s for s in ast.parse(adapter.read_text()).body if isinstance(s, ast.Assign)
               and getattr(s.targets[0], 'id', '') == '_UMI_AXES_IN_FLEXIV']
C = np.array(ast.literal_eval(assignment.value.args[0]))
assert np.array_equal(C, FLEXIV_FORWARD04_C) and np.linalg.det(C) == 1
# UMI +XYZ = Flexiv +ZXY. Both sides. A virtual extension along UMI X
# corresponds to Flexiv Z. Hold tips fixed and solve for the proximal point.
paths = sorted(Path('io').glob('shared_*.npy'))
assert len(paths) == 23
out = csv.writer(sys.stdout, lineterminator='\n')
out.writerow(['episode','frames','tip_min_mm','virtual21_min_mm','max_abs_gap_change_mm','L_peak_shift_from_start_mm','R_peak_shift_from_start_mm'])
for path in paths:
    u = np.load(path, allow_pickle=False)
    assert u.shape[1:] == (2,4,4) and np.isfinite(u).all()
    r = u[..., :3,:3]
    assert np.allclose(np.linalg.det(r), 1) and np.allclose(r.swapaxes(-1,-2) @ r, np.eye(3), atol=1e-6)
    f = u.copy()
    f[..., :3,:3] = r @ C.T
    assert np.allclose(f[..., :3,:3] @ C, r)
    tool = tool_kine_to_matrix([0,0,21,0,0,0])
    proximal = f @ np.linalg.inv(tool)
    delta = proximal[..., :3,3] - u[..., :3,3]
    assert np.allclose(delta, -.021*r[...,0]) and np.allclose(proximal @ tool, f)
    a,b = [1000*np.linalg.norm(t[:,0,:3,3]-t[:,1,:3,3],axis=-1) for t in (u,proximal)]
    shift = 1000*np.linalg.norm(delta-delta[0],axis=-1).max(axis=0)
    out.writerow([path.stem,len(u),a.min(),b.min(),abs(a-b).max(),*shift])
