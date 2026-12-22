"""Offline EP17: bound the failed step and test early pitch feedback at fixed J3 rates."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from body_study import BASE, LOW, HIGH, local, ramp, solve, targets
from wrist_feedback import audit, error, joints, rows

def guard():
    if any(Path('patrol',s).exists() for s in ('STOP','DONE')):
        raise SystemExit('patrol closed')

guard()
assert len(sys.argv)<=2
dst = Path(sys.argv[1]) if len(sys.argv)==2 else None
rec, = [d for d in rows('axis17-1902/fine.jsonl') if d['pitch']==-1]
src = Path('axis/io')/(rec['name']+'.npy')
assert hashlib.sha256(src.read_bytes()).hexdigest()==rec['sha256']
p,r,_ = targets(src)
p += BASE
u = np.arange(len(p))
cmd = [75,6,0]+(1-ramp(np.maximum(u-rec['release'],0)))[:,None]*[0,-7,0]
T = local(p,r,cmd)
with np.load('bridge17-1921/witness.npz') as z:
    q = z['q']
    np.testing.assert_array_equal(z['body'],ramp(u[:len(q)])[:,None]*cmd[:len(q)])
k = len(q)
assert k==5486 and len(p)==18761 and rec['trial']['failed_arms']==[0]
# At constant-speed prediction, any acceleration-admissible correction h has
# |h_i| <= b. Use skew(R_goal R_pred^T), whose differential is the spatial axis.
pred = 2*q[-1:,0]-q[-2:-1,0]
e,J = error(pred,T[k:k+1,0])
e,J = e[0],J[0]
e[3:] *= np.sinc(np.linalg.norm(e[3:])/(100*np.pi))
free = [0,1,3,4,5,6]
w = np.linalg.inv(J[:,free])[4]
c = w @ J
assert abs(c[5]-1)<1e-12
b = np.radians(450)/300**2
# Rotation products differentiated twice along h have spectral norm <= ||h||_1^2.
# Translate by the sum of post-J1 link lengths (mm). Skew is nonexpansive.
links = sum(1000*np.linalg.norm(np.fromstring(joints[f'Joint{i}_L'].find('origin').get('xyz'),sep=' '))
            for i in [2,3,4,5,6,7,'TCP'])
rem = .5*(7*b)**2
tol = np.linalg.norm(w[:3])*(.0001001+links*rem)+np.linalg.norm(w[3:])*100*(1.001e-6+rem)
other = b*abs(np.delete(c,5)).sum()
lower = (w@e-tol-other)/c[5]
excess = pred[0,5]-HIGH[5]
assert links<800 and excess+lower>1e-5
print(json.dumps(dict(tick=k,arm='L',joint=6,links_mm=links,b_deg=np.degrees(b),
                      projected_rad=w@e,tolerance_and_remainder_rad=tol,other_axes_rad=other,
                      predicted_excess_deg=np.degrees(excess),min_excess_deg=np.degrees(excess+lower))))

# Preserve both arms through 5301. Same J3 extrapolation in all trials.
a,end = 5301,6200
inside = slice(a+1,end+1)
pulse = ramp(10*np.maximum(u-a,0))-ramp(10*np.maximum(u-5900,0))
assert not pulse[:a+1].any() and not pulse[end:].any()
for angle in (0,-.5,-1):
    guard()
    choice = cmd+pulse[:,None]*[0,angle,0]
    x = ramp(u)[:,None]*choice
    assert (abs(x)<=[100,15,10]).all()
    target = local(p,r,choice)
    np.testing.assert_array_equal(target[:a+1],T[:a+1])
    np.testing.assert_array_equal(target[end:],T[end:])
    y = np.empty((end+1,2,7))
    y[:a+1] = q[:a+1]
    y[inside] = q[np.minimum(u[inside],k-1)]
    y[inside,:,2] = q[a,:,2]+(u[inside,None]-a)*(q[a,:,2]-q[a-1,:,2])
    for h in (0,1):
        arm = y[inside,h]
        for _ in range(12):
            e,J = error(arm,target[inside,h],h)
            if abs(e).max()<1e-9:
                break
            arm[:,free] += np.linalg.solve(J[:,:,free],e[...,None])[...,0]
        assert abs(e).max()<1e-9
    check = audit(y,x,p,r)
    assert np.isfinite(y).all() and check['fk_gap_mm']>=180
    m = np.degrees(np.minimum(HIGH-y,y-LOW))
    v = np.diff(np.degrees(y),axis=0)*300
    acc = np.diff(np.pad(v,((1,0),(0,0),(0,0))),axis=0)*300
    check.update(pitch_delta_deg=angle,ticks=len(y),planned=len(p),margin_deg=m.min(),
                 L6_min_tick=int(m[:,0,5].argmin()),L6_at_fail_deg=m[k,0,5],
                 L6_window_min_deg=m[inside,0,5].min(),join_accel=abs(acc[a]).max(),
                 speed=abs(v).max(),accel=abs(acc).max(),
                 pitch_speed_deg_s=abs(np.diff(x[:,1])).max()*300)
    print(json.dumps(check,allow_nan=False))
    if angle==-1 and dst:
        assert m.min()>0 and abs(v).max()<=180 and abs(acc).max()<=450
        with (dst/'witness.npz').open('xb') as out:
            np.savez_compressed(out,q=y,body=x[:len(y)])

# Native binary initializes internally. Only evaluate the new -1 degree pulse.
if dst:
    guard()
    with (dst/'pink.json').open('x') as out:
        trial,native = solve(Path('body-1802/body_pink'),target)
        json.dump(trial,out,allow_nan=False)
    with (dst/'pink.npz').open('xb') as out:
        np.savez_compressed(out,q=native,body=x[:len(native)])
    with np.load('axis17-1902/pitch-1.npz') as old:
        np.testing.assert_array_equal(native[:a+1],old['q'][:a+1])
    audit(native,x,p,r)
