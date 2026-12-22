"""Offline Pink: separate original fixed TCP diagnostics from FK-derived homes."""
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from offline_pink_audit import HOME, HZ, MODEL, STEP, fk, LOW, HIGH, errors

out = Path(sys.argv[1])
bases = np.stack([np.eye(4)]*2)
bases[:,1,3] = [.22,-.22]
seeds = {'nominal': HOME.copy(), 'elbow': HOME.copy(), 'parallel': HOME[[0,0]].copy()}
seeds['elbow'][:,3] = -1.7
assert HZ == 300

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def diagnostic(i,q,target):
    def forward(v):
        return np.asarray(MODEL.forward_kinematics(i,v)).reshape(4,4)
    a = forward(q)
    mm,deg = errors(a,target)
    delta = 1e-6
    J = []
    for dq in np.eye(7)*delta:
        b = forward(q+dq)
        J.append(np.r_[b[:3,3]-a[:3,3],Rotation.from_matrix(b[:3,:3] @ a[:3,:3].T).as_rotvec()]/delta)
    margin = np.rad2deg(np.minimum(q-LOW,HIGH-q))
    return dict(q=q.tolist(),fk_mm=float(mm),fk_deg=float(deg),margin_deg=margin.tolist(),
                min_joint=int(margin.argmin()+1),sigma_min_m_rad=float(np.linalg.svd(J,compute_uv=False)[-1]))

def inspect():
    path=out/'original.f64'
    assert digest(path)=='ae49fbd3358ee141f296813bbcb2beba02d2c922e06ec4fae60a78b0765617fd'
    first=np.fromfile(path,'<f8').reshape(1389,2,4,4)[0]
    for name,q in seeds.items():
        assert (q>LOW).all() and (q<HIGH).all()
        print(json.dumps(dict(name=name,seed=q.tolist(),world=(bases@fk(q)).tolist())),flush=True)
    for layout,target in [('identity',first),('split',np.linalg.inv(bases)@first)]:
        for name,seed in seeds.items():
            for i,t in enumerate(target):
                ok,sol,d=MODEL.solve(i,t.ravel(),seed[i],STEP)
                entry=dict(layout=layout,seed=name,arm=i,ok=bool(ok),iterations=d.iterations,
                           solver_mm=d.position_error*1000,solver_deg=np.rad2deg(d.orientation_error),
                           initial=diagnostic(i,seed[i],t))
                q=np.asarray(sol)
                if q.shape==(7,) and np.isfinite(q).all():
                    entry['returned']=diagnostic(i,q,t)
                print(json.dumps(entry,allow_nan=False),flush=True)

if sys.argv[2] in ('homes','sweep'):
    seeds={}
    for j4 in (-1.7,-1.95,-2.2):
        for j2 in (.3,.6,.9):
            q=HOME[[0,0]].copy()
            q[:,3]=j4
            q[:,1]=j2
            seeds[f'f{abs(round(j4*100))}_{round(j2*10)}']=q
    if sys.argv[2]=='homes':
        for name,q in seeds.items():
            assert (q>LOW).all() and (q<HIGH).all()
            print(json.dumps(dict(name=name,seed=q.tolist(),world=(bases@fk(q)).tolist())),flush=True)
elif sys.argv[2]=='inspect':
    inspect()

def track(path):
    name=path.stem
    q=seeds[name].copy()
    W=np.fromfile(path,'<f8').reshape(1389,2,4,4)
    local=np.linalg.inv(bases)@W
    np.testing.assert_allclose(local[0],fk(q),atol=1e-12,rtol=0)
    # Exactly ten intervals per 30 Hz segment. No duplicated initial hold.
    ticks=np.arange((len(W)-1)*10+1)
    j=np.minimum(ticks//10,len(W)-2)
    frac=(ticks/10-j)[:,None,None]
    tcp=np.tile(np.eye(4),(len(ticks),2,1,1))
    tcp[:,:,:3,3]=local[j,:,:3,3]*(1-frac)+local[j+1,:,:3,3]*frac
    for i in range(2):
        tcp[:,i,:3,:3]=Slerp(np.arange(len(W)),Rotation.from_matrix(local[:,i,:3,:3]))(ticks/10).as_matrix()
    np.testing.assert_allclose(tcp[::10],local,atol=1e-12,rtol=0)
    history=[]
    failed=[]
    for tick,pair in enumerate(tcp):
        solutions=[MODEL.solve(i,p.ravel(),q[i],STEP) for i,p in enumerate(pair)]
        for i,(ok,sol,d) in enumerate(solutions):
            if not ok:
                failed.append(dict(tick=tick,arm=i,iterations=d.iterations,**diagnostic(i,np.asarray(sol),pair[i])))
        if failed: break
        q=np.array([v[1] for v in solutions])
        assert np.isfinite(q).all()
        history.append(q.copy())
    n=len(history)
    assert n and np.allclose(history[0],seeds[name],atol=1e-9,rtol=0)
    qs=np.stack(history)
    measured=np.stack([fk(a) for a in qs])
    mm,deg=errors(measured,tcp[:n])
    np.savez_compressed(out/(name+'.npz'),q=qs,fk=measured,target=tcp[:n],bases=bases)
    margin=np.rad2deg(np.minimum(qs-LOW,HIGH-qs))
    dif=np.diff(np.rad2deg(qs),axis=0)
    accel=np.abs(np.diff(dif,axis=0))*HZ**2
    print(json.dumps(dict(name=name,sha=digest(path),ticks=n,total=len(tcp),frames=(n-1)//10+1,
         failure=failed,margin_deg=margin.min(),max_mm=mm.max(),max_deg=deg.max(),
         step_deg=abs(dif).max(),speed_dps=abs(dif).max()*HZ,accel_dps2=accel.max(),
         accel_peak_tick=int(np.unravel_index(accel.argmax(),accel.shape)[0]+1)),allow_nan=False),flush=True)

if sys.argv[2] in ('track','sweep'):
    for path in sorted(out.glob('*.f64')):
        track(path)

if sys.argv[2]=='smooth':
    import subprocess
    with (out/'verified.jsonl').open('x') as f:
        subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('verify.py')),
                        str(out.parent/'gento-fk-20261222-fold-sweep')],check=True,stdout=f)
    from smooth import evaluate
    evaluate(out,bases,np.array([[0.,.6,0.,-1.7,0.,.3,0.]]*2),MODEL,errors)
