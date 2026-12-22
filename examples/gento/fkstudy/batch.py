"""CPU only, nominal independent joints. No controller or startup motion."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,RotationSpline
import offline_pink_audit as pk
from safety_gates import SafetyConfig,SafetyGates,SafetyGateError

out=Path(sys.argv[1])
g=SafetyGates(SafetyConfig.from_yaml(pk.RECIPE))
assert g.config.dry_run and not g.config.execute
bases=np.stack([np.eye(4)]*2)
bases[:,1,3]=[.22,-.22]
seed=np.tile([0,.6,0,-1.7,0,.3,0.],(2,1))
opt=pk.native.PinkIKOptions()
opt.position_tolerance=1e-7
opt.orientation_tolerance=1e-6

def run(path):
    knots=np.load(path,allow_pickle=False)
    assert knots.shape[1:]==(2,4,4) and len(knots)>5 and np.isfinite(knots).all()
    model=pk.native.PinkIKModel(opt)
    last=len(knots)-1
    t=np.arange(40*last+1)/40.
    u=t.copy()
    for end in (False,True):
        v=(last-t if end else t)/2
        mask=v<1
        a=v[mask]
        s=2*a**3*(6-8*a+3*a*a)
        u[mask]=last-s if end else s
    assert np.all(np.diff(u)>0)
    grid=np.arange(len(knots))
    w=np.tile(np.eye(4),(len(t),2,1,1))
    w[:,:,:3,3]=CubicSpline(grid,knots[:,:,:3,3])(u)
    for i in range(2):
        w[:,i,:3,:3]=RotationSpline(grid,Rotation.from_matrix(knots[:,i,:3,:3]))(u).as_matrix()
    np.testing.assert_allclose(w[[0,-1]],knots[[0,-1]],atol=1e-12,rtol=0)
    local=np.linalg.inv(bases)@w
    q=seed.copy()
    qs=[]
    row=dict(name=path.stem,planned=len(w))
    for k,pair in enumerate(local):
        try:
            g.check_finite_pair(*w[k])
            g.check_workspace(*w[k])
            g.check_inter_arm(*w[k])
            g.check_step(*w[max(k-1,0)],*w[k])
            g.check_displacement_from_home(*w[0],*w[k])
        except SafetyGateError as exc:
            return dict(row,status='geometry',ticks=k,detail=str(exc))
        res=[model.solve(i,p.ravel(),q[i],pk.STEP) for i,p in enumerate(pair)]
        if not all(a[0] for a in res):
            return dict(row,status='initial' if not k else 'ik',ticks=k,solved=[bool(a[0]) for a in res])
        q=np.array([a[1] for a in res])
        assert np.isfinite(q).all()
        if not k and path.name.startswith('fold'):
            np.testing.assert_allclose(q,seed,atol=1e-9,rtol=0)
        qs.append(q)
    qs=np.array(qs)
    fk=np.stack([pk.fk(q) for q in qs])
    pos,ang=pk.errors(fk,local)
    v=np.diff(np.rad2deg(qs),axis=0)*300
    acc=np.diff(np.pad(v,((1,1),(0,0),(0,0))),axis=0)*300
    margin=np.rad2deg(np.minimum(qs-pk.LOW,pk.HIGH-qs)).min()
    np.savez_compressed(out/(path.stem+'.npz'),q=qs,fk=fk,target=local,bases=bases)
    return dict(row,status='complete',ticks=len(w),mm=pos.max(),deg=ang.max(),speed=abs(v).max(),
                accel=abs(acc).max(),margin=margin,min_gap_mm=1000*np.linalg.norm(w[:,0,:3,3]-w[:,1,:3,3],axis=1).min())

files=sorted((out/'io').glob('*.npy'))
assert len(files)==(23 if sys.argv[2]=='axis' else 45)
for path in files:
    print(json.dumps(run(path),allow_nan=False),flush=True)
