"""Offline EP17 local branch witnesses and second torso pulse. Run from results root."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from body_study import BASE, HIGH, LOW, local, ramp, solve, targets
from wrist_feedback import audit, error, root, rows


def guard():
    if any(Path('patrol',s).exists() for s in ('STOP','DONE')):
        raise SystemExit('patrol closed')


def witness(target, seed, fixed):
    # Independent local feasibility only. Set J6 to 55 degrees at center.
    j = [0,1,2,3,4,6]
    def expand(x):
        return np.insert(x,5,np.deg2rad(55))[None,:]
    center = len(target)//2
    def at(x):
        return error(expand(x),target[center:center+1])
    fit = least_squares(lambda x:at(x)[0][0],seed[j],bounds=(LOW[j],HIGH[j]),
                        jac=lambda x:-at(x)[1][0][:,j],max_nfev=100)
    q = np.repeat(expand(fit.x),len(target),axis=0)
    if np.linalg.norm(fit.fun)>1e-6:
        return None
    for _ in range(8):
        e,J = error(q,target)
        if abs(e).max()<1e-10:
            break
        if fixed:
            q[:,j] += np.linalg.solve(J[:,:,j],e[...,None])[...,0]
        else:
            q += (np.linalg.pinv(J) @ e[...,None])[...,0]
    e,_ = error(q,target)
    v = np.diff(np.degrees(q),axis=0)*300
    acc = np.diff(v,axis=0)*300
    margin = np.degrees(np.minimum(HIGH-q,q-LOW)).min()
    if margin<=0 or abs(e).max()>1e-8:
        return None
    assert np.isfinite(q).all()
    tick,joint = np.unravel_index(abs(acc).argmax(),acc.shape)
    return dict(peak_accel_offset_J=[int(tick+1-center),int(joint+1)],center_deg=np.degrees(q[center]).tolist(),margin_deg=margin,
                speed=abs(v).max(),accel=abs(acc).max(),prev_wrist_deg=np.degrees(q[center-1,5:]).tolist(),
                mm=np.linalg.norm(e[:,:3],axis=1).max(),deg=np.degrees(np.linalg.norm(e[:,3:],axis=1).max()/100))


mode = sys.argv[1] if len(sys.argv)>1 else 'grid'
assert mode in ('grid','--amplitude','--hold')
assert len(sys.argv)<=2 or (mode=='--hold' and len(sys.argv)==3)
grid = mode=='grid'
for row in rows('feedback-1822/pairs.jsonl'):
    name = row['name']
    if not name.endswith('1617-261214_17') or (not grid and name.startswith('axis')):
        continue
    guard()
    fold = name.startswith('fold')
    method = 'lift' if fold else 'pitch'
    old = row['trials'][method]
    t = old['ticks']
    path = Path('.' if fold else 'axis')/'io'/(name+'.npy')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    p,r,_ = targets(path)
    p += BASE
    assert len(p)==row['n']==18761 and old['failed_arms']==[0]
    assert np.linalg.norm(p[:,0]-p[:,1],axis=1).min()>=180
    with np.load(root/'final'/(name+'.npz')) as z:
        start = z['q'][0]
    u = np.arange(len(p))
    end = max(3000,row['body']['first_limit'][0]+300)
    d = row['delta']*np.eye(3)[0 if fold else 1]
    cmd = row['choice']+(1-ramp(np.maximum(u-end,0)))[:,None]*d
    T = local(p,r,cmd)
    assert (cmd[t-150:]==row['choice']).all()
    window = T[t-150:t+151,0]
    for fixed in ((True,False) if grid else ()):
        result = witness(window,start[0],fixed)
        assert result and result['mm']<.0001001 and result['deg']<.000058
        print(json.dumps(dict(name=name,method=method,fail=t,previous=old['last_wrists_deg'][0],
                              window=[t-150,t+151],fixed_J6=fixed,local=result),allow_nan=False),flush=True)
    # Only fold still has a clean prefix. A later pulse cannot remove axis tick 4599.
    if not fold:
        assert old['first_accel'][0]<t-3000
        continue
    assert not any(k.startswith('first_') for k in old)
    release = len(p)-1-3000 if mode=='--hold' else t+300
    pulse = ramp(np.maximum(u-t+3000,0))-ramp(np.maximum(u-release,0))
    steps = np.diag([25,3,5])
    deltas = np.r_[steps,-steps]
    if mode=='--amplitude':
        deltas = np.array([[0,6,0],[0,9,0],[0,12,0],[0,0,-10]])
    elif mode=='--hold':
        deltas = np.array([[0,12,0]])
    for delta in deltas:
        guard()
        y = cmd + pulse[:,None]*delta
        assert (abs(y)<=[100,15,10]).all() and np.array_equal(y[[0,-1]],cmd[[0,-1]])
        target = local(p,r,y)
        assert np.array_equal(target[:t-2999],T[:t-2999]) and np.array_equal(target[release+3000:],T[release+3000:])
        trial,q = solve(root/'body_pink',target)
        assert np.array_equal(q[0],start)
        check = audit(q,ramp(u)[:,None]*y,p,r)
        for key in ('first_limit','first_speed','first_accel'):
            assert check.get(key)==trial.get(key)
        assert check['fk_gap_mm']>=180
        trial.update(check)
        if len(q)>t:
            trial['old_tick_L67_deg'] = np.degrees(q[t,0,5:]).tolist()
        if mode=='--hold':
            trial['release'] = release
            if len(sys.argv)==3:
                guard()
                with open(sys.argv[2],'xb') as out:
                    np.savez_compressed(out,q=q,body=ramp(u)[:,None]*y)
        print(json.dumps(dict(name=name,method=method,fail=t,delta=delta.tolist(),trial=trial),
                         allow_nan=False),flush=True)
