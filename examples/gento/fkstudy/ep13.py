"""1617 EP13 offline paired wrist audit. Run from results root, no Pink on readback."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import BPoly
from body_study import BASE, HIGH, LOW, local, ramp, solve, targets
from wrist_feedback import audit, error, root, rows
from wrist_geometry import back, bound, runs, shoulder

dst = Path(sys.argv[1])
assert sys.argv[2:] in ([], ['--save'])
save = bool(sys.argv[2:])
if save and any(dst.glob('*.npz')):
    raise SystemExit('need empty destination')

def guard():
    if any(Path('patrol',s).exists() for s in ('STOP','DONE')):
        raise SystemExit('patrol closed')

def emit(**fields):
    print(json.dumps(fields,allow_nan=False),flush=True)

def bridge(original,T,start,end,amp):
    # Project onto a coordinate that stays sensitive to the free joint motion.
    w = np.array([0,0,1,0,-1,-1,0])
    v = original[:,1] @ w
    def edge(i):
        return [v[i],(v[i+1]-v[i-1])/2,v[i+1]+v[i-1]-2*v[i]]
    u = np.arange(start+1,end)
    z = (u-start)/(end-start)
    curve = BPoly.from_derivatives([start,end],[edge(start),edge(end)])(u)
    curve += np.radians(amp)*(4*z*(1-z))**3
    x = original[u,1]
    for _ in range(12):
        e,J = error(x,T[u,1],1)
        b = np.c_[e,curve-x@w]
        if abs(b).max()<1e-9:
            break
        mat = np.concatenate([J,np.broadcast_to(w,(len(u),1,7))],axis=1)
        x += np.linalg.solve(mat,b[...,None])[...,0]
    assert abs(b).max()<1e-9
    q = original.copy()
    q[u,1] = x
    return q

def check(label,q,y,joins=()):
    guard()
    assert q.shape==old.shape and np.isfinite(q).all()
    np.testing.assert_array_equal(q[0],old[0])
    np.testing.assert_array_equal(y[[0,-1]],body[[0,-1]])
    if joins:
        s,e = joins
        np.testing.assert_array_equal(q[:,0],old[:,0])
        np.testing.assert_array_equal(q[:s+1],old[:s+1])
        np.testing.assert_array_equal(q[e:],old[e:])
        np.testing.assert_array_equal(y,body)
    diag = audit(q,y,p,r)
    assert diag['fk_gap_mm']>=180
    m = np.degrees(np.minimum(q-LOW,HIGH-q))
    v = np.diff(np.degrees(q),axis=0)*300
    a = np.diff(np.pad(v,((1,1),(0,0),(0,0))),axis=0)*300
    ok = bool(m.min()>0 and abs(v).max()<=180 and abs(a).max()<=450)
    assert ok==(not any(k.startswith('first_') for k in diag))
    wrist = np.degrees(q[:,1,5:])
    # limits.py probe geometry only. No measured SDK envelope or acceptance decision.
    probe = np.abs(np.degrees(q[:,:,5:])) @ [1.025,1.] - 110.5
    i,h = np.unravel_index(probe.argmax(),probe.shape)
    emit(route=route,probe_only=label,over_ticks=(probe>0).sum(axis=0).tolist(),
         peak_excess_deg=probe[i,h],peak_at=[int(i),int(h)],
         peak_pair_deg=np.degrees(q[i,h,5:]).tolist())
    emit(route=route,label=label,n=len(q),screen=ok,margin=m.min(),speed=abs(v).max(),
         accel=abs(a).max(),right_wrist_min=m[:,1,5:].min(axis=0).tolist(),
         worst_ticks=m[:,1,5:].argmin(axis=0).tolist(),
         contacts=[runs(m[:,1,k]<=0) for k in (5,6)],
         max_sum_abs_deg=abs(wrist).sum(axis=1).max(),
         join_accel=abs(a[list(joins)]).max(axis=(1,2)).tolist(),
         endpoint_accel=abs(a[[0,-1]]).max(axis=(1,2)).tolist(),
         endpoint_vs_seed=abs(np.degrees(q[[0,-1]]-q[0])).max(axis=(1,2)).tolist(),**diag)
    return ok

guard()
home = 1000*np.load(sorted(Path('io').glob('fold_*.npy'))[0])[0,:,:3,3]
pairs = rows('feedback-1822/pairs.jsonl')
prev = rows('ep6-2000/verified.txt')[-1]
assert len(pairs)==45 and prev['replace_fold6'] and prev['fixed_home']==[6,17,23,25]
passed = {}
for route in ('fold','axis'):
    group = [j for j in pairs if j['common'] and j['name'].startswith(route)]
    assert len(group)==10 and sum(j['n'] for j in group)==125730
    j, = [j for j in group if j['name'].endswith('_13')]
    name = j['name']
    src = Path('axis' if route=='axis' else '.')/'io'/(name+'.npy')
    assert hashlib.sha256(src.read_bytes()).hexdigest()==j['sha256']
    p,r,_ = targets(src)
    p += BASE
    peak = np.linalg.norm(p-home,axis=2).max()
    assert peak<=350 and j['n']==len(p)==10321 and j['choice']==[50,6,0]
    with np.load(root/'final'/(name+'.npz')) as f:
        old,body = f['q'],f['body']
    u = np.arange(len(p))
    phase = ramp(u)[:,None]
    np.testing.assert_array_equal(body,phase*j['choice'])
    assert old.shape==(len(p),2,7) and not check('original',old,body)
    tick,h,k = j['body']['first_limit']
    assert [h,k]==[1,6] and j['delta'][0]==-25
    decay = 1-ramp(np.maximum(u-max(tick+300,3000),0))
    T = local(p,r,j['choice'])
    _,J = error(old[2601:3750,1],T[2601:3750,1],1)
    N = np.linalg.svd(J)[2][:,-1]
    proj = N[:,2]-N[:,4]-N[:,5]
    assert abs(proj).min()>.1
    n = N[tick-2601]
    emit(route=route,home=peak,first_tick=tick,ratio_J7_J6=n[6]/n[5],
         min_abs_projection=abs(proj).min(),null_min=np.abs(N).min(axis=0).tolist(),
         wrist_deg=np.degrees(old[tick,1,5:]).tolist(),bound_mm=bound)
    for d in (0,12.5,25,30,32,35,40,50):
        guard()
        cmd = j['choice']-decay[:,None]*[d,0,0]
        t = local(p,r,cmd)
        radius = np.linalg.norm(t[:,:,:3,3]*1000+t[:,:,:3,:3]@back-shoulder,axis=2)
        emit(route=route,drop=d,peak_mm=radius.max(axis=0).tolist(),
             outside_right=runs(radius[:,1]>bound))
        if d==25:
            lift = j['trials']['lift']
            assert abs(radius.max()-lift['peak_radius_mm'])<1e-9
            emit(route=route,old_lift=lift)
        if d!=12.5:
            continue
        path = dst/(route+'-half.npz')
        if save:
            native,q = solve(root/'body_pink',t)
            with path.open('xb') as f:
                np.savez_compressed(f,q=q,body=phase*cmd,native=json.dumps(native,allow_nan=False))
        with np.load(path) as f:
            native = json.loads(str(f['native']))
            np.testing.assert_array_equal(f['body'],phase*cmd)
            assert native['ticks']==len(p) and native['screen']==check('half',f['q'],f['body'])
            emit(route=route,native=native)
    variants = [(s,3700,0) for s in (3000,2900,2800,2700,2600)]
    variants += [(2800,e,0) for e in (3600,3650,3750)]
    variants += [(2800,3700,a) for a in (5,10,15)]
    for s,e,amp in variants:
        q = bridge(old,T,s,e,amp)
        ok = check([s,e,amp],q,body,(s,e))
        if amp==15:
            assert ok
            path = dst/(route+'-bridge.npz')
            if save:
                with path.open('xb') as f:
                    np.savez_compressed(f,q=q,body=body)
            with np.load(path) as f:
                np.testing.assert_array_equal(f['q'],q)
                np.testing.assert_array_equal(f['body'],body)
            assert 13 not in prev[route]
            passed[route] = set(prev[route])|{13}
both = passed['fold'] & passed['axis']
over = {int(j['name'].split('_')[-1]):j['axis_home_over'] for j in group}
eligible = {ep for ep,n in over.items() if n==0}
valid = both & eligible
assert valid==eligible
emit(axis_home_over_ticks=over)
assert valid=={6,13,17,23,25}
emit(fold=sorted(passed['fold']),axis=sorted(passed['axis']),both=sorted(both),fixed_home=sorted(valid))
