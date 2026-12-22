"""Read back EP17 outputs, reconstruct the exact splice, verify world FK and paired counts."""
from pathlib import Path
import sys
import numpy as np
from body_study import BASE, LOW, HIGH, targets
from wrist_feedback import audit, rows

d = Path(sys.argv[1])
assert len(sys.argv)==2 or sys.argv[2:]==['--save']
assert not any(Path('patrol',s).exists() for s in ('STOP','DONE'))
ep = 'xtac-umi-g1-1617-261214_17'
p,r,_ = targets('axis/io/axis_'+ep+'.npy')
p += BASE
home = 1000*np.load('io/fold_'+ep+'.npy')[0,:,:3,3]
peak = np.linalg.norm(p-home,axis=2).max()
assert peak<=350 and np.linalg.norm(p[:,0]-p[:,1],axis=1).min()>=180
with np.load(d/'pink.npz') as z:
    raw,x = z['q'],z['body']
assert raw.shape==(len(p),2,7)==(18761,2,7)
u = np.arange(len(p))
def ease(t,n):
    s = np.clip((u-t)/n,0,1)
    return 10*s**3-15*s**4+6*s**5
pitch = -1+7*ease(4747,3000)-ease(5301,300)+ease(5900,300)
np.testing.assert_allclose(x,np.c_[75*ease(0,3000),pitch*ease(0,3000),0*u],rtol=0,atol=1e-12)
assert (abs(np.diff(x,axis=0))*300<=[20,np.degrees(.1),np.degrees(.1)]).all()
with np.load('axis17-1902/pitch-1.npz') as z:
    np.testing.assert_array_equal(raw[:5302],z['q'][:5302])
with np.load('bridge17-1921/witness.npz') as z:
    bridge = z['q']
    np.testing.assert_array_equal(x[:5302],z['body'][:5302])
with np.load(d/'witness.npz') as z:
    short = z['q']
    np.testing.assert_array_equal(short[:5302],bridge[:5302])
    np.testing.assert_array_equal(z['body'],x[:6201])
q = raw.copy()
q[4401:5300,0] = bridge[4401:5300,0]
np.testing.assert_array_equal(q[:5302],bridge[:5302])
np.testing.assert_array_equal(np.argwhere((q!=raw).any(axis=2)),np.c_[u[4401:5300],0*u[4401:5300]])
native, = rows(d/'pink.json')
assert native['complete'] and not native['screen'] and native['ticks']==len(q)
for label,y in [('local',short),('Pink',raw),('splice',q)]:
    diag = audit(y,x,p,r)
    assert np.isfinite(y).all() and diag['fk_gap_mm']>=180
    m = np.degrees(np.minimum(HIGH-y,y-LOW))
    v = np.degrees(np.diff(y,axis=0))*300
    a = np.diff(np.pad(v,((1,int(len(y)==len(p))),(0,0),(0,0))),axis=0)*300
    ok = bool(m.min()>0 and abs(v).max()<=180 and abs(a).max()<=450)
    assert ok==(label!='Pink')
    if not ok:
        assert diag['first_accel']==native['first_accel']==[4672,0,1]
        assert diag['first_limit']==native['first_limit']==[4673,0,7]
        np.testing.assert_allclose([m.min(),abs(v).max(),abs(a).max()],
                                   [native[j] for j in ('margin_deg','speed','accel')],atol=1e-6)
    else:
        assert not any(key.startswith('first_') for key in diag)
    print(label,len(y),diag)
    print('margin speed accel',m.min(),abs(v).max(),abs(a).max())
assert np.unravel_index(m.argmin(),m.shape)==(5042,0,5)
print('Home mm',peak,'L6 margin at 5486 and min 5302-6200',m[5486,0,5],m[5302:6201,0,5].min())
print('join accel',abs(a[[4400,5300]]).max(axis=(1,2)),'endpoint accel',abs(a[[0,-1]]).max(axis=(1,2)))
print('endpoint max joint distance to f170_6 deg',abs(np.degrees(q[[0,-1]]-[0,.6,0,-1.7,0,.3,0])).max(axis=(1,2)))
pairs = rows('feedback-1822/pairs.jsonl')
fold, = rows('ep17-1842/hold.jsonl')
assert len(pairs)==45 and fold['name']=='fold_'+ep and fold['trial']['screen']
for method in ('lift','fold_hold_plus_native','fold_hold_plus_splice'):
    passed = {}
    for route in ('fold','axis'):
        group = [j for j in pairs if j['common'] and j['name'].startswith(route)]
        items = {j['name'][5:]:j['trials'].get('lift',j['body']) for j in group}
        assert len(items)==10 and ep in items and sum(j['n'] for j in group)==125730
        if method!='lift':
            items[ep] = fold['trial'] if route=='fold' else (native if method.endswith('native') else dict(complete=True,screen=ok))
        passed[route] = {key for key,t in items.items() if t['screen']}
        print(method,route,'complete screen /10',sum(t['complete'] for t in items.values()),len(passed[route]))
    both = passed['fold'] & passed['axis']
    valid = sorted(int(j['name'].split('_')[-1]) for j in group if j['name'][5:] in both and j['axis_home_over']==0)
    print('both',len(both),'fixed Home',valid)
    assert valid==([17,23,25] if method.endswith('splice') else [23,25])
if len(sys.argv)==3:
    with (d/'splice.npz').open('xb') as out:
        np.savez_compressed(out,q=q,body=x)
with np.load(d/'splice.npz') as z:
    np.testing.assert_array_equal(q,z['q'])
    np.testing.assert_array_equal(x,z['body'])
