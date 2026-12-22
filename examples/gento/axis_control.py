"""Isolate TCP convention from midpoint placement on accepted shared paths."""
from scan_home import home,cfg,r,hands,rel
from pathlib import Path
import numpy as np
import json,sys
from tianji_frames import matrix_to_pose9
root=Path(sys.argv[3])
for path in sorted((root/'io').glob('shared_*.npy')):
    w=np.load(path,allow_pickle=False)
    h=home.copy()
    h[:,:3,3]=w[0,:,:3,3]
    x=np.zeros((len(w),20))
    x[:,:9]=matrix_to_pose9(w[:,0])
    x[:,10:19]=matrix_to_pose9(w[:,1])
    agent=r.TianjiReplayAgent(r.SafetyGates(cfg),retarget='xense-head0')
    y=hands(agent.build_plan(x,*h).frames20)[::4]
    tool=np.linalg.inv(w[0])@h
    np.testing.assert_allclose(y,w@tool,atol=1e-9,rtol=0)
    np.testing.assert_allclose(rel(y),np.linalg.inv(tool[0])@rel(w)@tool[1],atol=1e-9,rtol=0)
    assert np.max(np.abs(y[:,:,:3,3]-w[:,:,:3,3]))<1e-10
    np.save(root/'axis/io'/path.name.replace('shared','axis'),y,allow_pickle=False)
    print(json.dumps(dict(name=path.stem,virtual_tcp=tool.tolist())))
