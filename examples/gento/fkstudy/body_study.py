"""Offline virtual torso ablation. Run from results root, never imports a controller."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from wrist_geometry import targets, back, bound, shoulder

BASE = np.array([[0.,220,0],[0,-220,0]])  # mm
LOW = np.array([-3.1067,-2.0944,-3.1067,-2.5307,-3.1067,-1.0472,-1.5708])
HIGH = np.array([3.1067,2.0944,3.1067,1.0472,3.1067,1.0472,1.5708])
# No measured torso. Virtual pivot 500 mm below neutral shoulder midpoint.
PIVOT = shoulder.mean(axis=0) - [0,0,500]
GRID = np.array(np.meshgrid(np.arange(-100,101,25),np.arange(-15,16,3),
                            np.arange(-10,11,5))).reshape(3,-1).T

def ramp(tick):
    u = np.minimum(tick / 3000.,1.)
    return u**3*(10-15*u+6*u*u)

def body(x):
    # x = lift mm, pitch degrees, yaw degrees. Both arms use ONE rigid transform.
    rot = Rotation.from_euler('ZY',x[:,[2,1]],degrees=True).as_matrix()
    shift = PIVOT - rot @ PIVOT
    shift[:,2] += x[:,0]
    return rot,shift

def plan(wrist):
    # Deterministic offline preview, score both hands over the whole motion.
    # Approximate search every 40 ticks, then audit every tick with Pink.
    phase = ramp(np.arange(0,len(wrist),40))
    rot,shift = body((GRID[:,None,:]*phase[None,:,None]).reshape(-1,3))
    centers = (rot @ (BASE+shoulder).T).transpose(0,2,1) + shift[:,None,:]
    diff = centers.reshape(len(GRID),len(phase),2,3)-wrist[None,::40]
    peak = np.linalg.norm(diff,axis=-1).max(axis=(1,2))
    effort = ((GRID / [100,15,10])**2).sum(axis=1)
    score = np.maximum(peak-(bound-20),0) + effort
    best = GRID[np.argmin(score)]
    yield best
    # If the arm screen rejects, vary one body axis at a time, both directions.
    for axis in range(3):
        for sign in (-1,1):
            delta = GRID-best
            eligible = np.flatnonzero((np.count_nonzero(delta,axis=1)==1)
                                      & (delta[:,axis]*sign>0) & (peak<bound))
            if len(eligible):
                yield GRID[eligible[score[eligible].argmin()]]

def local(p,r,choice):
    x = ramp(np.arange(len(p)))[:,None]*choice
    assert (np.abs(np.diff(x,axis=0))*300 <= [20,np.degrees(.1),np.degrees(.1)]).all()
    rot,shift = body(x)
    inv = rot[:,None].swapaxes(-1,-2)
    out = np.tile(np.eye(4),(len(p),2,1,1))
    out[:,:,:3,3] = ((inv @ (p-shift[:,None,:])[...,None])[...,0]-BASE)*.001
    out[:,:,:3,:3] = inv @ r
    # Round trip through the moving bases, including both endpoint orientations.
    rebuilt = (rot[:,None] @ (out[:,:,:3,3]*1000+BASE)[...,None])[...,0]+shift[:,None,:]
    np.testing.assert_allclose(rebuilt,p,rtol=0,atol=1e-9)
    np.testing.assert_allclose(rot[:,None] @ out[:,:,:3,:3],r,rtol=0,atol=1e-12)
    return out

def solve(exe,t):
    raw = subprocess.run([exe],input=t.tobytes(),stdout=subprocess.PIPE,check=True).stdout
    data = np.frombuffer(raw,dtype=np.float64).reshape(-1,2,25)
    assert 0 < len(data) <= len(t) and np.isfinite(data).all()
    assert (data[:-1,:,0]==1).all()
    fail = np.flatnonzero(data[-1,:,0]==0)
    k = len(data)-int(len(fail)>0)
    assert (k==len(t)) == (len(fail)==0)
    q = data[:k,:,2:9]
    fk = data[:k,:,9:].reshape(k,2,4,4)
    err = np.linalg.norm(fk[:,:,:3,3]-t[:k,:,:3,3],axis=-1)
    deg = np.degrees(np.arccos(np.clip(((fk[:,:,:3,:3]*t[:k,:,:3,:3]).sum((2,3))-1)/2,-1,1)))
    assert k and err.max()<=1.001e-7 and deg.max()<.000058
    v = np.diff(np.degrees(q),axis=0)*300
    acc = np.diff(np.pad(v,((1,int(not len(fail))),(0,0),(0,0))),axis=0)*300
    margin = np.degrees(np.minimum(q-LOW,HIGH-q)).min()
    radius = np.linalg.norm(t[:,:,:3,3]*1000+t[:,:,:3,:3]@back-shoulder,axis=2)
    assert radius[:k].max() <= bound+.001
    row = dict(ticks=k,failed_arms=fail.tolist(),peak_radius_mm=radius.max(),
               outside=int(np.any(radius>bound,axis=1).sum()),max_fk_mm=err.max()*1000,
               max_fk_deg=deg.max(),margin_deg=margin,speed=np.abs(v).max(),accel=np.abs(acc).max())
    row['complete'] = bool(k==len(t))
    row['screen'] = bool(row['complete'] and margin>0 and row['speed']<=180 and row['accel']<=450)
    if len(fail):
        row['failed_attempt'] = [dict(arm=int(i),iters=int(data[-1,i,1]),
            residual_mm=float(np.linalg.norm(data[-1,i,9:].reshape(4,4)[:3,3]-t[k,i,:3,3])*1000))
            for i in fail]
    # First nonpositive margin, speed or acceleration excess on successful prefix.
    m = np.degrees(np.minimum(q-LOW,HIGH-q))
    for label,bad in [('limit',m<=0),('speed',abs(v)>180),('accel',abs(acc)>450)]:
        if bad.any():
            tick,arm,j = np.argwhere(bad)[0]
            row['first_'+label] = [int(tick)+(label=='speed'),int(arm),int(j)+1]
    return row,q

def main(out):
    history = [row for path in ['quick.jsonl','axis/results.log']
               for row in map(json.loads,Path(path).read_text().splitlines())
               if not row['name'].startswith('shared_')]
    assert len(history)==45
    for old in history:
        name = old['name']
        root = Path('axis' if name.startswith('axis_') else '.')
        path = root/'io'/(name+'.npy')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest+'  '+str(path.relative_to(root)) in (root/'input.sha256').read_text().splitlines()
        p,r,_ = targets(path)
        p += BASE
        assert len(p)==old['planned'] and np.isfinite(p).all() and np.isfinite(r).all()
        gap = np.linalg.norm(p[:,0]-p[:,1],axis=-1).min()
        assert gap >= 180
        choices = plan(p+r@back)
        choice = next(choices)
        fixed = local(p,r,np.zeros(3))
        moving = local(p,r,choice)
        np.testing.assert_array_equal(fixed[0],moving[0])
        a,_ = solve(out/'body_pink',fixed)
        if np.any(choice):
            b,q = solve(out/'body_pink',moving)
            np.savez_compressed(out/(name+'.npz'),q=q,body=ramp(np.arange(len(q)))[:,None]*choice)
        else:
            b = a
        match = a['ticks']==old['ticks'] and a['complete']==(old['status']=='complete')
        if not a['complete']:
            match &= a['failed_arms']==np.flatnonzero(np.logical_not(old['solved'])).tolist()
        assert match, name
        attempts = []
        if not b['screen']:
            for alt in choices:
                result,q = solve(out/'body_pink',local(p,r,alt))
                attempts.append(dict(choice=alt.tolist(),**result))
                if result['screen']:
                    np.savez_compressed(out/(name+'_retry.npz'),q=q,body=ramp(np.arange(len(q)))[:,None]*alt)
                    break
        print(json.dumps(dict(name=name,sha256=digest,n=len(p),choice=choice.tolist(),min_gap_mm=gap,
                              historical_match=match,fixed=a,body=b,retries=attempts),allow_nan=False),flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
