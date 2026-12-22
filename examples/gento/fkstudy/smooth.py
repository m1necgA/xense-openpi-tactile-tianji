"""EP0 timing diagnostic. Same source knots, duration and initial configuration."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,RotationSpline
import offline_pink_audit as pk
from safety_gates import SafetyConfig,SafetyGates

def evaluate(out,bases,seed,model,errors):
    from hashlib import sha256
    from scipy.spatial.transform import Slerp
    p=out/'f170_6.f64'
    assert sha256(p.read_bytes()).hexdigest()=='3f1cd99f3bdb5e6fa60744a94eed662068d2fe5367fedef8fdd59ae74a70717b'
    W=np.fromfile(p,'<f8').reshape(1389,2,4,4)
    knots=W[::4]
    grid=np.arange(len(knots))
    ticks=np.arange(13881)
    t=ticks/40.
    u=t.copy()
    # Over two source intervals at either end, join stationary endpoints to unit slope.
    for end in (False,True):
        v=(347-t if end else t)/2
        mask=v<1
        a=v[mask]
        s=2*a**3*(6-8*a+3*a*a)
        u[mask]=347-s if end else s
    assert np.all(np.diff(u)>0)
    gates=SafetyGates(SafetyConfig.from_yaml(pk.RECIPE))
    assert gates.config.dry_run and not gates.config.execute
    for method in ('linear','spline'):
        w=np.tile(np.eye(4),(len(t),2,1,1))
        if method=='linear':
            k=np.minimum(ticks//10,1387)
            w[:,:,:3,3]=W[k,:,:3,3]+(W[k+1,:,:3,3]-W[k,:,:3,3])*(ticks/10-k)[:,None,None]
            for i in range(2):
                w[:,i,:3,:3]=Slerp(np.arange(1389),Rotation.from_matrix(W[:,i,:3,:3]))(ticks/10).as_matrix()
            ref=w.copy()
        else:
            w[:,:,:3,3]=CubicSpline(grid,knots[:,:,:3,3])(u)
            for i in range(2):
                w[:,i,:3,:3]=RotationSpline(grid,Rotation.from_matrix(knots[:,i,:3,:3]))(u).as_matrix()
        np.testing.assert_allclose(w[[0,-1]],knots[[0,-1]],atol=1e-12,rtol=0)
        for k,pair in enumerate(w):
            gates.check_finite_pair(*pair)
            gates.check_workspace(*pair)
            gates.check_inter_arm(*pair)
            gates.check_step(*w[max(k-1,0)],*pair)
            gates.check_displacement_from_home(*w[0],*pair)
        mm,deg=errors(w,ref)
        local=np.linalg.inv(bases)@w
        for scale in ([.001] if method=='linear' else [1,.001]):
            opt=pk.native.PinkIKOptions()
            opt.position_tolerance=1e-4*scale
            opt.orientation_tolerance=1e-3*scale
            solver=pk.native.PinkIKModel(opt)
            q=seed.copy()
            qs=[]
            for k,pair in enumerate(local):
                r=[solver.solve(i,pose.ravel(),q[i],pk.STEP) for i,pose in enumerate(pair)]
                if not all(a[0] for a in r): break
                q=np.array([a[1] for a in r])
                qs.append(q)
            n=len(qs)
            qs=np.array(qs)
            assert np.isfinite(qs).all() and np.allclose(qs[0],seed,atol=1e-9,rtol=0)
            fk=np.stack([pk.fk(q) for q in qs])
            pos,ang=errors(fk,local[:n])
            v=np.diff(np.rad2deg(qs),axis=0)*300
            a=np.diff(np.concatenate([np.zeros_like(v[:1]),v,np.zeros_like(v[:1])]),axis=0)*300
            tag=method+str(scale)
            np.savez_compressed(out/(tag+'.npz'),q=qs,fk=fk,target=local[:n],bases=bases)
            print(json.dumps(dict(name=tag,ticks=n,max_mm=pos.max(),max_deg=ang.max(),delta_mm=mm.max(),
                delta_deg=deg.max(),speed=abs(v).max(),accel=abs(a).max(),over450=int((abs(a)>450).any(axis=(1,2)).sum()),
                over900=int((abs(a)>900).any(axis=(1,2)).sum()),margin=np.rad2deg(np.minimum(qs-pk.LOW,pk.HIGH-qs)).min(),
                peak_tick=int(np.unravel_index(abs(a).argmax(),a.shape)[0])),allow_nan=False),flush=True)
