"""Offline axis EP17, single-factor pitch trials. Run from gento results root."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from body_study import BASE, HIGH, LOW, local, ramp, solve, targets
from wrist_geometry import back, bound, runs, shoulder
from wrist_feedback import audit, feedback, root, rows

name = 'axis_xtac-umi-g1-1617-261214_17'
record, = [a for a in rows('feedback-1822/pairs.jsonl') if a['name']==name]
path = Path('axis/io')/(name+'.npy')
assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
p,r,_ = targets(path)
p += BASE
n = len(p)
assert n==record['n']==18761 and record['choice']==[75,6,0]
home = 1000*np.load(sorted(Path('io').glob('fold_*.npy'))[0])[0,:,:3,3]
peak = np.linalg.norm(p-home,axis=2).max()
assert peak<=350 and record['axis_home_over']==0
assert np.linalg.norm(p[:,0]-p[:,1],axis=1).min()>=180
old = record['trials']['pitch']
assert old['first_limit']==[4600,0,7] and old['first_accel']==[4599,0,1] and old['ticks']==9385
u = np.arange(n)
release = record['body']['first_limit'][0]+300
assert release==4747
with np.load(root/'final'/(name+'.npz')) as z:
    start = z['q'][0]
    for j in (6,7):
        t,g,_ = feedback(z['q'],z['body'],(4447,0,j))
        assert t=={6:4446,7:4403}[j]
        np.testing.assert_array_equal(np.sign(g),[-1,-1,1] if j==6 else [1,-1,-1])

out = Path(sys.argv[1])
grid = sys.argv[2]
angles = {'runs':range(0,-16,-3),'fine':[-.5,-1,-1.5]}[grid]
verify = sys.argv[3:]==['--verify']
assert len(sys.argv)==3 or verify
saved = rows(out/(grid+'.jsonl')) if verify else []
if verify:
    assert len(saved)==len(angles)
for i,angle in enumerate(angles):
    if any(Path('patrol',s).exists() for s in ('STOP','DONE')):
        raise SystemExit('patrol closed')
    cmd = record['choice']+(1-ramp(np.maximum(u-release,0)))[:,None]*[0,angle-6,0]
    x = ramp(u)[:,None]*cmd
    assert (abs(x)<=[100,15,10]).all() and (x[release:release+1]==[75,angle,0]).all()
    assert (x[release+3000:]==record['choice']).all() and (x[0]==0).all()
    target = local(p,r,cmd)
    dest = out/f'pitch{angle}.npz'
    if verify:
        with np.load(dest) as z:
            q = z['q']
            np.testing.assert_array_equal(z['body'],x[:len(q)])
        trial = saved[i]['trial'].copy()
    else:
        trial,q = solve(root/'body_pink',target)
    k = len(q)
    assert k==trial['ticks'] and (k==n)==trial['complete']==(not trial['failed_arms'])
    np.testing.assert_array_equal(q[0],start)
    check = audit(q,x,p,r)
    assert check['fk_gap_mm']>=180
    for key in ('first_limit','first_speed','first_accel'):
        assert check.get(key)==trial.get(key)
    m = np.degrees(np.minimum(q-LOW,HIGH-q))
    v = np.degrees(np.diff(q,axis=0))*300
    a = np.diff(np.pad(v,((1,int(k==n)),(0,0),(0,0))),axis=0)*300
    np.testing.assert_allclose([m.min(),abs(v).max(),abs(a).max()],
                               [trial[j] for j in ('margin_deg','speed','accel')],atol=1e-6)
    assert trial['screen']==(k==n and m.min()>0 and abs(v).max()<=180 and abs(a).max()<=450)
    trial.update(check)
    samples = {str(t):np.degrees(q[t,0,5:]).tolist() for t in (4447,4599,4600,4747,9384,9385) if t<k}
    row = dict(name=name,sha256=record['sha256'],pitch=angle,release=release,home_mm=peak,
               left_wrist_deg=samples,early_min_L67=m[:7747,0,5:].min(axis=0).tolist(),trial=trial)
    if verify:
        assert row==saved[i]
        excess = np.linalg.norm(target[:,:,:3,3]*1000+target[:,:,:3,:3]@back-shoulder,axis=2)-bound
        assert (excess>0).any(axis=1).sum()==trial['outside']
        assert excess[:k].max()<.0002 and excess[:,1].max()<0
        # 1e-4 mm translation tolerance and 95 mm wrist lever at 1e-6 rad.
        geometry = dict(pitch=angle,peak_excess_mm=excess.max(),peak_tick=int(excess[:,0].argmax()),
                              excluded_left=runs(excess[:,0]>.0002),
                              fail_excess_mm=excess[k,0] if k<n else None,
                              last_left_deg=np.degrees(q[-1,0]).tolist(),
                              last_left_speed=v[-1,0].tolist())
        print(json.dumps(geometry,allow_nan=False))
    else:
        with dest.open('xb') as f:
            np.savez_compressed(f,q=q,body=x[:k])
        print(json.dumps(row,allow_nan=False),flush=True)
