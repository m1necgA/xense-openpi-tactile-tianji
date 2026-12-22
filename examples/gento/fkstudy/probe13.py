"""EP13 offline right-arm redundancy sensitivity, from results root."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from body_study import BASE, HIGH, LOW, local, ramp, targets
from wrist_feedback import audit, error, fk, rows

dst = Path(sys.argv[1])
assert sys.argv[2:] in ([], ['--save'])
w = np.array([0,0,1,0,-1,-1,0])

def guard():
    if any(Path('patrol',s).exists() for s in ('STOP','DONE')):
        raise SystemExit('patrol closed')

def emit(**data):
    print(json.dumps(dict(route=route,**data),allow_nan=False),flush=True)

def probe(q):
    return abs(np.degrees(q[:,:,5:])) @ [1.025,1.] - 110.5

guard()
prior = rows('ep13-2020/verified.jsonl')
pairs = rows('feedback-1822/pairs.jsonl')
assert len(pairs)==45 and prior[-1]['fixed_home']==[6,13,17,23,25]
home = 1000*np.load(sorted(Path('io').glob('fold_*.npy'))[0])[0,:,:3,3]
for route in ('fold','axis'):
    group = [j for j in pairs if j['common'] and j['name'].startswith(route)]
    assert len(group)==10 and sum(j['n'] for j in group)==125730
    j, = [j for j in group if j['name'].endswith('_13')]
    src = Path('axis' if route=='axis' else '.')/'io'/(j['name']+'.npy')
    assert hashlib.sha256(src.read_bytes()).hexdigest()==j['sha256']
    p,r,_ = targets(src)
    p += BASE
    T = local(p,r,j['choice'])
    with np.load('ep13-2020/'+route+'-bridge.npz') as f:
        old,body = f['q'],f['body']
    assert old.shape==(len(p),2,7) and len(p)==10321
    np.testing.assert_array_equal(body,ramp(np.arange(len(p)))[:,None]*j['choice'])
    reach = np.linalg.norm(p-home,axis=2).max()
    assert reach<=350
    ref, = [d for d in prior if d.get('route')==route and d.get('probe_only')==[2800,3700,15]]
    g = probe(old)
    t = int(g[:,1].argmax())
    assert ref['peak_at']==[t,1] and ref['over_ticks']==(g>0).sum(axis=0).tolist()
    assert g.max()==ref['peak_excess_deg']
    _,J = error(old[t:t+1,1],T[t:t+1,1],1)
    n = np.linalg.svd(J)[2][0,-1]
    dq = n/(n@w)
    slope = (np.sign(old[t,1,5:])*dq[5:]) @ [1.025,1.]
    assert slope<0 and np.linalg.norm(J@dq)<1e-9
    emit(peak_tick=t,over_ticks=ref['over_ticks'],peak=g.max(),slope=slope,
         linear_estimate_deg=-g.max()/slope,home_mm=reach,**audit(old,body,p,r))
    elbow = fk(old[:,1],1)[2][3]
    for s,end in [(2900,3900),(3000,4000),(2900,4000)]:
        u = np.arange(s+1,end)
        z = (u-s)/(end-s)
        x = old[u,1]
        for amp in range(10,91,10):
            guard()
            goal = old[u,1]@w+np.radians(amp)*(4*z*(1-z))**3
            for _ in range(10):
                e,J = error(x,T[u,1],1)
                b = np.c_[e,goal-x@w]
                if abs(b).max()<1e-9:
                    break
                M = np.concatenate([J,np.broadcast_to(w,(len(u),1,7))],axis=1)
                x += np.linalg.solve(M,b[...,None])[...,0]
            assert abs(b).max()<1e-9
            q = old.copy()
            q[u,1] = x
            assert np.isfinite(q).all() and np.array_equal(q[:,0],old[:,0])
            assert np.array_equal(q[:s+1],old[:s+1]) and np.array_equal(q[end:],old[end:])
            check = audit(q,body,p,r)
            assert check['fk_gap_mm']>=180 and not any(k.startswith('first_') for k in check)
            m = np.degrees(np.minimum(q-LOW,HIGH-q))
            v = np.diff(np.degrees(q),axis=0)*300
            a = np.diff(np.pad(v,((1,1),(0,0),(0,0))),axis=0)*300
            assert m.min()>0 and abs(v).max()<=180 and abs(a).max()<=450
            g = probe(q)
            over = np.flatnonzero(g[:,1]>0)
            assert g[:,0].max()<0
            shift = np.linalg.norm(fk(x,1)[2][3]-elbow[u],axis=1)
            emit(window=[s,end],amp=amp,over_ticks=(g>0).sum(axis=0).tolist(),
                 first_over=int(over[0]) if len(over) else None,peak=g.max(),
                 right_peak=g[:,1].max(),right_peak_tick=int(g[:,1].argmax()),
                 right_wrist_at_old_peak=np.degrees(q[t,1,5:]).tolist(),
                 margin=m.min(),speed=abs(v).max(),accel=abs(a).max(),
                 join_accel=abs(a[[s,end]]).max(),elbow_shift_mm=shift.max(),
                 max_delta_deg=abs(np.degrees(q-old)).max(),**check)
            if (s,end,amp)==(2900,4000,90):
                assert g.max()<0
                path = dst/(route+'-probe.npz')
                if sys.argv[2:]:
                    with path.open('xb') as out:
                        np.savez_compressed(out,q=q,body=body)
                with np.load(path) as f:
                    np.testing.assert_array_equal(f['q'],q)
                    np.testing.assert_array_equal(f['body'],body)
