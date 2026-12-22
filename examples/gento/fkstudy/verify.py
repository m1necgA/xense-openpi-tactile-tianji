"""Verify raw trace files against motion receipts independently, no Pink import."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

root=Path(sys.argv[1])
summaries=list(map(json.loads,(root/'results.log').read_text().splitlines()))
assert summaries
for r in summaries:
    name=r['name']
    original=root/(name+'.f64')
    assert hashlib.sha256(original.read_bytes()).hexdigest()==r['sha']
    raw=root/(name+'.npz')
    with np.load(raw) as d:
        q,act,target,bases=[d[k] for k in ('q','fk','target','bases')]
    assert np.isfinite(q).all() and np.isfinite(act).all() and len(q)==r['ticks']==len(target)
    assert (not r['failure'])==(len(q)==r['total'])
    world=np.fromfile(original,'<f8').reshape(-1,2,4,4)
    assert len(world)==1389 and len(q[::10])==r['frames']
    np.testing.assert_allclose(bases@target[::10],world[:r['frames']],rtol=0,atol=1e-12)
    np.testing.assert_allclose(act[0],target[0],rtol=0,atol=1e-10)
    pos=np.linalg.norm(act[:,:,:3,3]-target[:,:,:3,3],axis=-1)*1000
    angle=Rotation.from_matrix((act[:,:,:3,:3].swapaxes(-2,-1)@target[:,:,:3,:3]).reshape(-1,3,3)).magnitude()
    vel=np.diff(q,axis=0)*300*180/np.pi
    acc=np.diff(vel,axis=0)*300
    np.testing.assert_allclose([np.abs(vel).max(),np.abs(acc).max(),pos.max(),np.rad2deg(angle.max())],
                               [r['speed_dps'],r['accel_dps2'],r['max_mm'],r['max_deg']],rtol=1e-6,atol=1e-7)
    peak=np.unravel_index(abs(acc).argmax(),acc.shape)
    print(json.dumps(dict(name=name,ticks=len(q),sha=hashlib.sha256(raw.read_bytes()).hexdigest(),
        over180=int((np.abs(vel)>180).any(axis=(1,2)).sum()),over900=int((np.abs(acc)>900).any(axis=(1,2)).sum()),
        peak_arm=int(peak[1]),peak_joint=int(peak[2])+1,peak_tick=int(peak[0])+1)))
