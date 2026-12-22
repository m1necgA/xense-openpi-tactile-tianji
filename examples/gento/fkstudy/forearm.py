"""Conservative nominal Pink forearm exclusion. Run from results root."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from tianji_frames import FLEXIV_FORWARD04_C as C
from wrist_geometry import a, back, bound, runs, shoulder, targets

length = np.hypot(18,314)
z5 = Rotation.from_euler('xyz',[-a,0,3.1416]).apply([0,0,1])
# J4->J5 differs from J5 axis. Three idealized Ry(-pi/2)Rx(pi/2)
# placements plus target rotation tolerance add to the angular envelope.
beta = np.arccos(z5 @ [18,-314,0] / length) + 6*abs(a-np.pi/2) + 1e-6
upper = bound-length + 1e-4 + (95+21)*1e-6

def nearest(x,y,z):
    # Max dot with (sin q6, cos q6 sin q7, cos q6 cos q7).
    q7 = np.clip(np.arctan2(y,z),-a,a)
    yz = y*np.sin(q7)+z*np.cos(q7)
    q6 = np.clip(np.arctan2(x,yz),-1.0472,1.0472)
    return np.arccos(np.clip(x*np.sin(q6)+yz*np.cos(q6),-1,1))

def check(p,r):
    v = p + r@back - shoulder
    d = np.linalg.norm(v,axis=-1)
    assert np.isfinite(d).all() and d.min()>0
    local = np.einsum('...ji,...j->...i',r,v)/d[...,None]
    angle = np.maximum(0,nearest(*np.moveaxis(local,-1,0))-beta)
    excess = np.hypot(d-length*np.cos(angle),length*np.sin(angle))-upper
    return d,excess

# Check against exact placement matrices across both signs and joint stops.
A = Rotation.from_euler('xyz',[a,-a,0]).as_matrix()
q6,q7 = np.meshgrid(np.linspace(-1.0472,1.0472,13),np.linspace(-a,a,19))
def Z(q):
    return Rotation.from_euler('z',q.ravel()).as_matrix()

actual = (A@Z(q6)@A@Z(q7)@A)[:,2,:]
assert nearest(*actual.T).max() <= 6*abs(a-np.pi/2)
assert nearest(0,0,-1)>1.5 and nearest(1,0,0)>0.52

# Independent U0 left check using literal Pink rotations and a covering grid.
# A half step in each joint can rotate the axis by at most their sum.
grid = ((A@Z(np.linspace(-1.0472,1.0472,241)))[:,None]
        @ A @ Z(np.linspace(-a,a,361)) @ A)[...,2,:].reshape(-1,3)
cover = 1.0472/240 + a/360 + 1e-6
offset = np.linalg.norm([18,-314,0]-length*z5)

def rows(path):
    with open(path) as f:
        return list(map(json.loads,f))

fixed = rows('fixed-1744/results.jsonl')
logs = rows('quick.jsonl') + rows('axis/results.log')
assert len(logs)==68 and len(fixed)==23
prefix = {}
for row in logs:
    name = row['name']
    route,key = name.split('_',1)
    if route=='shared':
        assert row['status']=='initial' and row['solved']==[False,True]
        continue
    path = 'axis/io' if route=='axis' else 'io'
    p,r,_ = targets(f'{path}/{name}.npy')
    k = row['ticks']
    assert len(p)==row['planned'] and k>0
    d,e = check(p,r)
    assert e[:k].max()<=0, name
    item = dict(ticks=k,max_prefix_mm=e[:k].max())
    if k<len(p):
        assert row['status']=='ik'
        item['failure_mm']={h:e[k,i] for i,h in enumerate('LR') if not row['solved'][i]}
    else:
        assert row['status']=='complete'
    prefix[name]=item
assert len(prefix)==45
for old in fixed:
    key = old['id']
    p,u,_ = targets(f'io/shared_{key}.npy')
    out = dict(id=key,n=len(p),both=old['both'],home_over=old['home_over'],
               fold=prefix.get('fold_'+key),axis=prefix['axis_'+key])
    assert (out['fold'] is None)==(key=='xtac-umi-g1-1617-261214_1')
    for label,r in [('U',u),('F',u@C.T)]:
        for mm in (0,21):
            tag = label+str(mm)
            d,e = check(p-mm*u[...,0],r)
            radius = (d>bound).any(axis=1)
            assert runs(radius)==old[tag]['either']
            if tag=='U0':
                assert e[0,1]<=0
                local = r[0,0].T@(p[0,0]-shoulder[0])+A.T@[0,95,0]
                minimum = np.linalg.norm(local-length*grid,axis=1).min()
                out['U0_left_grid_mm'] = minimum-length*cover-offset-upper
                assert out['U0_left_grid_mm']>0
            blocked = (e>0).any(axis=1)
            out[tag]=dict(first_mm=e[0].tolist(),peak_mm=e.max(axis=0).tolist(),
                          left=runs(e[:,0]>0),right=runs(e[:,1]>0),
                          ticks=int(blocked.sum()),extra=int((blocked & ~radius).sum()),
                          radius_only=int((radius & ~blocked).sum()))
    print(json.dumps(out,allow_nan=False))
