"""Independent Linux binding replay, virtual fixed-action pivot sensitivity."""
import hashlib,json
from pathlib import Path
import numpy as np
import _pink_ik_verify as pink
import body_study as b

opt=pink.PinkIKOptions()
opt.position_tolerance=1e-7
opt.orientation_tolerance=1e-6
solver=pink.PinkIKModel(opt)
step=[np.pi/300]*7

def replay(t):
    q=[[0,.6,0,-1.7,0,.3,0]]*2
    trace=[]
    mm=0.
    ang=0.
    failed=[]
    for k,pair in enumerate(t):
        sol=[solver.solve(i,p.ravel(),q[i],step) for i,p in enumerate(pair)]
        failed=[i for i in range(2) if not sol[i][0]]
        if failed: break
        q=[s[1] for s in sol]
        trace.append(q)
        fk=np.array([solver.forward_kinematics(i,x) for i,x in enumerate(q)]).reshape(2,4,4)
        mm=max(mm,np.linalg.norm(fk[:,:3,3]-pair[:,:3,3],axis=1).max()*1000)
        ang=max(ang,np.arccos(np.clip(((fk[:,:3,:3]*pair[:,:3,:3]).sum((1,2))-1)/2,-1,1)).max())
    qs=np.array(trace)
    assert len(qs)>1 and np.isfinite(qs).all() and mm<.000101 and ang<1.02e-6
    margin=np.degrees(np.minimum(qs-b.LOW,b.HIGH-qs))
    v=np.diff(np.degrees(qs),axis=0)*300
    a=np.diff(np.pad(v,((1,int(not failed)),(0,0),(0,0))),axis=0)*300
    def first(mask):
        return np.argwhere(mask)[0].tolist() if mask.any() else None
    return dict(ticks=len(qs),failed=failed,complete=len(qs)==len(t),mm=mm,rad=ang,
        margin=margin.min(),speed=abs(v).max(),accel=abs(a).max(),first_limit=first(margin<=0),
        first_accel=first(abs(a)>450),screen=bool(not failed and margin.min()>0 and abs(v).max()<=180 and abs(a).max()<=450))

jobs=json.loads(Path(__file__).with_name('jobs.json').read_text())
assert len(jobs)==20
for name,sha,choice in jobs:
    path=Path('batch310-1355-'+('axis' if name.startswith('axis_') else 'r2'))/'io'/(name+'.npy')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    p,r,_=b.targets(path)
    p+=b.BASE
    assert np.linalg.norm(p[:,0]-p[:,1],axis=-1).min()>=180
    for h in [500,400,600]:
        b.PIVOT=b.shoulder.mean(axis=0)-[0,0,h]
        result=replay(b.local(p,r,np.array(choice)))
        print(json.dumps(dict(name=name,choice=choice,h=h,n=len(p),**result),allow_nan=False),flush=True)
