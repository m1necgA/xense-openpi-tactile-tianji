"""Offline fold EP6. Run in results root. Default reads receipts without running Pink."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
from body_study import BASE, HIGH, LOW, local, ramp, solve, targets
from wrist_feedback import audit, error, root, rows

dst = Path(sys.argv[1])
assert sys.argv[2:] in ([], ['--save'])
save = bool(sys.argv[2:])
if save and any(dst.glob('*.npz')):
    raise SystemExit('use an empty output directory')
def guard():
    if any(Path('patrol',s).exists() for s in ('STOP','DONE')):
        raise SystemExit('patrol closed')

guard()
name = 'fold_xtac-umi-g1-1617-261214_6'
pairs = rows('feedback-1822/pairs.jsonl')
rec, = [j for j in pairs if j['name']==name]
src = Path('io')/(name+'.npy')
assert hashlib.sha256(src.read_bytes()).hexdigest()==rec['sha256']
p,r,_ = targets(src)
p += BASE
u = np.arange(len(p))
home = np.linalg.norm(p-p[0],axis=2).max()
assert len(p)==rec['n']==9761 and home<=350 and rec['choice']==[75,6,0]
assert rec['delta']==[-25,-3,-5] and rec['body']['first_limit']==[2669,1,6]
with np.load(root/'final'/(name+'.npz')) as z:
    old,x = z['q'],z['body']
phase = ramp(u)[:,None]
np.testing.assert_array_equal(x,phase*rec['choice'])
T = local(p,r,rec['choice'])

def check(label,q,y):
    guard()
    assert q.shape==(len(q),2,7) and np.isfinite(q).all()
    np.testing.assert_array_equal(q[0],old[0])
    np.testing.assert_array_equal(y[[0,-1]],x[[0,-1]])
    diag = audit(q,y,p,r)
    assert diag['fk_gap_mm']>=180
    m = np.degrees(np.minimum(HIGH-q,q-LOW))
    v = np.diff(np.degrees(q),axis=0)*300
    a = np.diff(np.pad(v,((1,int(len(q)==len(p))),(0,0),(0,0))),axis=0)*300
    i,h,j = np.unravel_index(m.argmin(),m.shape)
    ok = bool(len(q)==len(p) and m.min()>0 and abs(v).max()<=180 and abs(a).max()<=450)
    diag.update(label=label,ticks=len(q),screen=ok,margin_deg=m.min(),minimum=[int(i),int(h),int(j)+1],
                speed=abs(v).max(),accel=abs(a).max(),right_J6_contact=int((m[:,1,5]<=0).sum()),
                endpoint_accel=abs(a[[0,-1]]).max(axis=(1,2)).tolist() if len(q)==len(p) else None)
    if label.startswith('J6'):
        diag['join_accel']=abs(a[[start,end]]).max(axis=(1,2)).tolist()
    print(json.dumps(diag,allow_nan=False))
    return ok

assert not check('choice',old,x)
np.testing.assert_array_equal(np.flatnonzero(old[:,1,5]>=HIGH[5]),u[2669:3382])
print(json.dumps(dict(home_mm=home,gradient=rec['margin_gradient'],lift25=rec['trials']['lift']['first_limit'])))
for drop in (50,75,100):
    guard()
    cmd = rec['choice']-(1-ramp(np.maximum(u-3000,0)))[:,None]*[drop,0,0]
    y = phase*cmd
    assert (abs(y)<=[100,15,10]).all()
    t = local(p,r,cmd)
    path = dst/f'lift{drop}.npz'
    if save:
        result,q = solve(root/'body_pink',t)
        with path.open('xb') as out:
            np.savez_compressed(out,q=q,body=y,native=json.dumps(result,allow_nan=False))
    with np.load(path) as z:
        result = json.loads(str(z['native']))
        q = z['q']
        np.testing.assert_array_equal(z['body'],y)
    print(json.dumps(result))
    ok = check(f'lift{drop}',q,y)
    assert len(q)==result['ticks']==len(p) and ok==result['screen']==(drop==100)

# Choose J6 as coordinate because J3's null component changes sign across contact.
start,end = 2400,3700
win = slice(start+1,end)
_,J = error(old[win,1],T[win,1],1)
null = np.linalg.svd(J)[2][:,-1]
print(json.dumps(dict(null_abs_min=np.abs(null).min(axis=0).tolist())))
assert abs(null[:,5]).min()>.18 and abs(null[:,2]).min()<.001
def edge(t):
    l,c,h = old[t-1:t+2,1,5]
    return [c,(h-l)/2,h-2*c+l]

free = [0,1,2,3,4,6]
for margin in (0,1,3):
    guard()
    knot = [HIGH[5]-np.radians(margin),0,0]
    curve = BPoly.from_derivatives([start,2800,3300,end],[edge(start),knot,knot,edge(end)])
    q = old.copy()
    right = q[win,1]
    right[:,5] = curve(u[win])
    for _ in range(12):
        e,J = error(right,T[win,1],1)
        if abs(e).max()<1e-9:
            break
        right[:,free] += np.linalg.solve(J[:,:,free],e[...,None])[...,0]
    assert abs(e).max()<1e-9
    np.testing.assert_array_equal(q[:,0],old[:,0])
    np.testing.assert_array_equal(q[:start+1],old[:start+1])
    np.testing.assert_array_equal(q[end:],old[end:])
    ok = check(f'J6_{margin}',q,x)
    assert ok==(margin>0)
    if ok:
        path = dst/f'branch{margin}.npz'
        if save:
            with path.open('xb') as out:
                np.savez_compressed(out,q=q,body=x)
        with np.load(path) as z:
            np.testing.assert_array_equal(z['q'],q)
            np.testing.assert_array_equal(z['body'],x)

# Independent readback of endpoints and fixed world Home for the paired denominator.
for tag in ('lift100','branch1','branch3'):
    with np.load(dst/(tag+'.npz')) as z:
        q,y = z['q'],z['body']
    assert len(q)==len(p) and not any(k.startswith('first_') for k in audit(q,y,p,r))
    ref = [0,.6,0,-1.7,0,.3,0]
    print(json.dumps(dict(tag=tag,body_peak_rate=abs(np.diff(y,axis=0)*300).max(axis=0).tolist(),
        start_end_deg=abs(np.degrees(q[[0,-1]]-ref)).max(axis=(1,2)).tolist(),
        end_change_deg=abs(np.degrees(q[-1]-old[-1])).max())))
fixed_home = 1000*np.load(sorted(Path('io').glob('fold_*.npy'))[0])[0,:,:3,3]
passed = {'fold':set(),'axis':set()}
within = {k:set() for k in passed}
assert len(pairs)==45
for route in passed:
    group = [j for j in pairs if j['common'] and j['name'].startswith(route)]
    assert len(group)==10 and sum(j['n'] for j in group)==125730
    for j in group:
        key = j['name']
        ep = int(key.split('_')[-1])
        path = Path('axis' if route=='axis' else '.')/'io'/(key+'.npy')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==j['sha256']
        world = targets(path)[0]+BASE
        assert len(world)==j['n']
        if route=='fold':
            np.testing.assert_allclose(world[0],fixed_home,atol=1e-9,rtol=0)
        over = int((np.linalg.norm(world-fixed_home,axis=2)>350).any(axis=1).sum())
        assert over==(j['axis_home_over'] or 0)
        if not over:
            within[route].add(ep)
        if ep==17:
            prev = 'ep17-1842/hold.npz' if route=='fold' else 'step17-1940/splice.npz'
            with np.load(prev) as z:
                assert len(z['q'])==j['n']
            passed[route].add(ep)  # checked by the EP17 verifiers
        else:
            trial = j['trials'].get('lift',j['body'])
            assert trial['complete']
            if trial['screen']:
                passed[route].add(ep)
for add in (False,True):
    if add:
        passed['fold'].add(6)
    both = passed['fold'] & passed['axis']
    valid = both & within['fold'] & within['axis']
    assert valid==({6,17,23,25} if add else {17,23,25})
    print(json.dumps(dict(replace_fold6=add,fold=sorted(passed['fold']),axis=sorted(passed['axis']),
                          both=sorted(both),fixed_home=sorted(valid))))
