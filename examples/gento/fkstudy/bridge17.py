"""Left-arm redundancy witness only. Read the original Pink prefix from results root."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import BPoly
from body_study import BASE, LOW, HIGH, local, ramp, targets
from wrist_feedback import audit, error, rows

if len(sys.argv)>2:
    raise SystemExit('usage: bridge17.py [new-witness.npz]')
old = Path('axis17-1902')
rec, = [a for a in rows(old/'fine.jsonl') if a['pitch']==-1]
src = Path('axis/io')/(rec['name']+'.npy')
assert hashlib.sha256(src.read_bytes()).hexdigest()==rec['sha256']
p,r,_ = targets(src)
p += BASE
u = np.arange(len(p))
cmd = [75,6,0]+(1-ramp(np.maximum(u-rec['release'],0)))[:,None]*[0,-7,0]
T = local(p,r,cmd)
with np.load(old/'pitch-1.npz') as z:
    orig,x = z['q'],z['body']
k = len(orig)
assert len(p)==18761 and k==rec['trial']['ticks']==5486
np.testing.assert_array_equal(x,ramp(u[:k])[:,None]*cmd[:k])
assert audit(orig,x,p,r)['first_limit']==[4673,0,7]

# Minimum unavoidable travel toward J7 low at 450 deg/s^2 with the incoming step held.
deg = np.degrees(orig[:,0])
speed = np.maximum(0,-np.diff(deg[:,6])*300)
steps = np.floor(speed/1.5)
travel = steps*(speed-.75*(steps+1))/300
room = deg[1:,6]-np.degrees(LOW[6])
first = int(np.flatnonzero(travel>=room)[0]+1)
assert travel[4671]>room[4671] and first==4666
for t in (first-1,first,4672):
    print(json.dumps(dict(tick=t,J7_in_deg_s=-speed[t-1],room_deg=room[t-1],brake_deg=travel[t-1])))

# Leave both boundary pairs untouched. J3 parameterizes the redundant arm locally.
a,b = 4400,5300
inside = slice(a+1,b)
free = [0,1,3,4,5,6]
def endpoint(t):
    y = orig[t-1:t+2,0,2]
    return [y[1],(y[2]-y[0])/2,y[2]-2*y[1]+y[0]]

for peak in (0,8):
    if any(Path('patrol',s).exists() for s in ('STOP','DONE')):
        raise SystemExit('patrol closed')
    poly = BPoly.from_derivatives([a,5000,b],[endpoint(a),[np.radians(peak),0,0],endpoint(b)])
    q = orig.copy()
    left = q[inside,0]
    left[:,2] = poly(u[inside])
    for _ in range(10):
        e,J = error(left,T[inside,0])
        if abs(e).max()<1e-9:
            break
        left[:,free] += np.linalg.solve(J[:,:,free],e[...,None])[...,0]
    assert abs(e).max()<1e-9 and np.isfinite(q).all()
    assert np.array_equal(q[:a+1],orig[:a+1]) and np.array_equal(q[b:],orig[b:])
    assert np.array_equal(q[:,1],orig[:,1])
    check = audit(q,x,p,r)
    assert check['fk_gap_mm']>=180
    m = np.degrees(np.minimum(q-LOW,HIGH-q))
    v = np.diff(np.degrees(q),axis=0)*300
    acc = np.diff(np.pad(v,((1,0),(0,0),(0,0))),axis=0)*300
    def extreme(y):
        i,h,j = np.unravel_index(y.argmax(),y.shape)
        return [y[i,h,j],int(i),'LR'[h]+str(j+1)]
    check.update(J3_knot_deg=peak,window_L67_min_deg=m[a:b+1,0,5:].min(axis=0).tolist(),
                 speed_deg_s=abs(v).max(),accel_deg_s2=extreme(abs(acc)),
                 join_accel_deg_s2=abs(acc[[a,b]]).max(axis=(1,2)).tolist(),
                 through_exit_margin_deg=m[:b+1].min(),through_exit_accel=abs(acc[:b+1]).max())
    assert abs(v).max()<=180 and abs(acc).max()<=450
    check['prefix_margin_deg'] = m.min()
    if peak==0:
        assert check['first_limit']==[4966,0,6] and m.min()<0
    else:
        assert m.min()>0 and not any(j.startswith('first_') for j in check)
        if len(sys.argv)==2:
            with open(sys.argv[1],'xb') as out:
                np.savez_compressed(out,q=q,body=x)
    print(json.dumps(check,allow_nan=False))
