"""Frozen targets. Explore numerical start branches without adjusting geometry."""
import sys,json
from pathlib import Path
import numpy as np
import offline_pink_audit as pk
out=Path(sys.argv[1])
base=out.parent/'batch310-1355-r2'
files=sorted((out/'io').glob('shared_*.npy'))
assert len(files)==23
opt=pk.native.PinkIKOptions()
opt.position_tolerance=1e-7
opt.orientation_tolerance=1e-6
model=pk.native.PinkIKModel(opt)
for p in files:
    target=np.load(p,allow_pickle=False)[0,0].copy()
    target[1,3]-=.22
    for j2 in (.3,.6,.9):
        for j4 in (-1.7,-1.95,-2.2):
            seed=np.array([0,j2,0,j4,0,.3,0])
            ok,q,d=model.solve(0,target.ravel(),seed,pk.STEP)
            mm,deg=pk.errors(np.asarray(model.forward_kinematics(0,q)).reshape(4,4),target)
            print(json.dumps(dict(name=p.stem,j2=j2,j4=j4,ok=bool(ok),iters=d.iterations,
                residual_mm=d.position_error*1000,residual_deg=np.rad2deg(d.orientation_error),
                returned_mm=float(mm),returned_deg=float(deg)),allow_nan=False))
for p in sorted(base.glob('*.npz')):
    with np.load(p,allow_pickle=False) as f:
        q,w,b,m=[f[k] for k in ('q','target','bases','fk')]
    src=np.load(out/'io'/(p.stem+'.npy'),allow_pickle=False)
    assert len(q)==(len(src)-1)*40+1 and np.isfinite(q).all()
    world=b@w
    np.testing.assert_allclose(world[[0,-1]],src[[0,-1]],rtol=0,atol=1e-10)
    np.testing.assert_allclose(world[80:-80:40],src[2:-2],rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.stack([pk.fk(x) for x in q]),m,rtol=0,atol=1e-10)
    v=np.diff(q,axis=0)*(300*180/np.pi)
    a=np.diff(np.pad(v,((1,1),(0,0),(0,0))),axis=0)*300
    margin=np.rad2deg(np.minimum(q-pk.LOW,pk.HIGH-q))
    print(json.dumps(dict(name=p.stem,checked=len(q),v=abs(v).max(),a=abs(a).max(),min_margin=margin.min(),
        margin_index=np.unravel_index(margin.argmin(),q.shape)[0:3],peak_index=np.unravel_index(abs(a).argmax(),a.shape)),
        allow_nan=False,default=int))
