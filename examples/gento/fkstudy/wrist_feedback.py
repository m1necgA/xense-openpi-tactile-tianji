"""Offline first wrist contact feedback. Run from the 310 results directory."""
import hashlib
import json
import xml.etree.ElementTree as ET
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from body_study import BASE, HIGH, LOW, PIVOT, body, local, ramp, solve, targets

root = Path('body-1802')
urdf = Path(os.environ.get('LIBPYTIANJI_DIR', '../xense-official-audit-20261221/libpytianji')) / 'libpytianji/urdf/marvin_m6.urdf'
model = ET.parse(urdf)
joints = {j.get('name'): j for j in model.findall('joint')}
assert len(joints) == 19 and sum(j.get('type') == 'revolute' for j in joints.values()) == 14
assert all((urdf.parent/m.get('filename')).is_file() for m in model.findall('.//collision/geometry/mesh'))

def rows(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))

def fk(q, hand):
    # URDF -> Pink arm SDK frame, using pink_ik.cpp sdk_from_urdf.
    side = 'LR'[hand]
    sign = 1-2*hand
    p = np.array([0., sign*1121, -37])
    R = Rotation.from_euler('x', sign*np.pi/2).as_matrix()
    origins, axes = [], []
    for key in ['Joint_Stand']+[f'Joint{i}_{side}' for i in [*range(8),'TCP']]:
        joint = joints[key]
        origin = joint.find('origin')
        p = p + R @ (1000*np.fromstring(origin.get('xyz'), sep=' '))
        R = R @ Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
        if joint.get('type') == 'revolute':
            assert joint.find('axis').get('xyz') == '0 0 1'
            axes.append(R[...,2])
            origins.append(p)
            R = R @ Rotation.from_euler('z', q[:,len(axes)-1]).as_matrix()
    return p, R, origins, axes

def error(q, target, hand=0):
    pos, mat, origins, axes = fk(q,hand)
    z = np.stack([np.broadcast_to(v,pos.shape) for v in axes],axis=1)
    arm = np.stack([pos-o for o in origins],axis=1)
    J = np.concatenate([np.cross(z,arm),100*z],axis=-1).transpose(0,2,1)
    w = Rotation.from_matrix(target[:,:3,:3] @ mat.transpose(0,2,1)).as_rotvec()
    return np.c_[1000*target[:,:3,3]-pos,100*w], J


def audit(q, x, p, r):
    k = len(q)
    rot, shift = body(x[:k])
    actual = []
    errors = []
    for h in range(2):
        pos, mat, _, _ = fk(q[:,h], h)
        world = (rot @ (pos+BASE[h])[...,None])[...,0]+shift
        actual.append(world)
        d = np.linalg.norm(world-p[:k,h],axis=1)
        angle = Rotation.from_matrix((rot@mat) @ r[:k,h].transpose(0,2,1)).magnitude()
        assert d.max() <= .0001001 and angle.max() <= 1.001e-6
        errors.append([d.max(),np.degrees(angle.max())])
    gap = np.linalg.norm(actual[0]-actual[1],axis=1)
    m = np.minimum(q-LOW,HIGH-q)
    v = np.diff(q,axis=0)*300
    a = np.diff(np.pad(v,((1,int(k==len(p))),(0,0),(0,0))),axis=0)*300
    events = {}
    for label,bad in [('limit',m<=0),('speed',abs(v)>np.pi),('accel',abs(a)>np.deg2rad(450))]:
        if bad.any():
            t,h,j = np.argwhere(bad)[0]
            events['first_'+label] = [int(t)+(label=='speed'),int(h),int(j)+1]
    return dict(world_fk_mm_deg=np.max(errors,axis=0).tolist(),fk_gap_mm=gap.min(),
                last_wrists_deg=np.degrees(q[-1,:,5:]).tolist(),**events)

def feedback(q, x, event):
    tick,h,j = event
    # Linearize at the last sample with at least 3 degrees of margin.
    wrist = q[:tick,h,j-1]
    t = int(np.flatnonzero(HIGH[j-1]-abs(wrist)>=np.deg2rad(3))[-1])
    pos, _, origins, axes = fk(q[t:t+1,h], h)
    z = np.array([a.reshape(3) for a in axes])
    J = np.c_[np.cross(z, pos[0]-np.array([o.reshape(3) for o in origins])),z].T
    R,_ = body(x[t:t+1])
    # Body twists in arm coordinates per mm, deg, deg. Fixed TCP requires opposite motion.
    up = np.array([0.,0.,1.])
    w = np.deg2rad([np.zeros(3),Rotation.from_euler('z',x[t,2],degrees=True).apply([0,1,0]),up]) @ R[0]
    v = np.cross(w,pos[0]+BASE[h]-PIVOT)
    v[0] = up @ R[0]
    dq = -np.linalg.pinv(J) @ np.c_[v,w].T
    g = -np.sign(wrist[t])*np.degrees(dq[j-1])
    delta = np.sign(g)*[25,3,5]
    return t,g,delta

def summary(s):
    return {k:v for k,v in s.items() if k in ('ticks','complete','failed_arms','screen','margin_deg','speed','accel') or k.startswith('first_')}

def main():
    old = {r['name']:r for f in ['quick.jsonl','axis/results.log'] for r in rows(f) if not r['name'].startswith('shared')}
    data = rows(root/'final/runs.jsonl')
    assert len(old)==len(data)==45 and set(old)=={r['name'] for r in data}
    common = set.intersection(*[{r['name'][5:] for r in data if r['name'].startswith(m) and not r['fixed']['complete']} for m in ['fold','axis']])
    assert len(common)==10
    home = {r['id']:r['over'] for r in rows('home-1520/pair.jsonl')}
    for row in data:
        assert not any(Path('patrol',s).exists() for s in ['STOP','DONE'])
        name = row['name']
        path = Path('axis' if name.startswith('axis') else '.')/'io'/(name+'.npy')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        p,r,_ = targets(path)
        p += BASE
        gap = np.linalg.norm(p[:,0]-p[:,1],axis=1).min()
        assert abs(gap-row['min_gap_mm'])<1e-9 and gap>=180
        a,b = row['fixed'],row['body']
        hist = old[name]
        assert len(p)==row['n']==hist['planned'] and a['ticks']==hist['ticks']
        assert a['complete']==(hist['status']=='complete')
        if not a['complete']:
            assert a['failed_arms']==np.flatnonzero(np.logical_not(hist['solved'])).tolist()
        for s in [a,b,*row['retries']]:
            assert s['screen']==(s['complete'] and s['margin_deg']>0 and s['speed']<=180 and s['accel']<=450)
        record = dict(name=name,n=len(p),sha256=row['sha256'],gap_mm=gap,common=name[5:] in common,
                      axis_home_over=home[name[5:]] if name.startswith('axis') else None,
                      fixed=summary(a),choice=row['choice'],body=summary(b),trials={})
        if any(row['choice']):
            with np.load(root/'final'/(name+'.npz')) as z:
                q = z['q']
                x = ramp(np.arange(len(p)))[:,None]*row['choice']
                assert len(q)==b['ticks'] and np.array_equal(z['body'],x[:len(q)])
            diag = audit(q,x,p,r)
            for key in ('first_limit','first_speed','first_accel'):
                assert diag.get(key)==b.get(key)
            record['body'].update(diag)
            event = b.get('first_limit')
            if record['common'] and event and event[2] in (6,7):
                t,g,delta = feedback(q,x,event)
                tick,h,j = event
                # Keep the initial ramp and smoothly remove the correction after contact.
                u = np.arange(len(p))
                decay = 1-ramp(np.maximum(u-max(tick+300,3000),0))
                change = np.clip(row['choice']+delta,[-100,-15,-10],[100,15,10])-row['choice']
                record.update(pre_tick=t,margin_gradient=g.tolist(),delta=change.tolist())
                seen = {}
                for label,mask in zip(('lift','pitch','yaw','combined'),[*np.eye(3),np.ones(3)]):
                    d = change*mask
                    if not d.any() or tuple(d) in seen:
                        record['trials'][label] = seen.get(tuple(d),'body')
                        continue
                    assert not any(Path('patrol',s).exists() for s in ['STOP','DONE'])
                    cmd = row['choice']+decay[:,None]*d
                    y = ramp(u)[:,None]*cmd
                    assert np.array_equal(y[[0,-1]],x[[0,-1]])
                    result,qq = solve(root/'body_pink',local(p,r,cmd))
                    np.testing.assert_array_equal(qq[0],q[0])
                    check = audit(qq,y,p,r)
                    for key in ('first_limit','first_speed','first_accel'):
                        assert check.get(key)==result.get(key)
                    result.update(check)
                    if len(qq)>tick:
                        result['old_tick_margin_deg'] = float(np.degrees(HIGH[j-1]-abs(qq[tick,h,j-1])))
                    record['trials'][label] = result
                    seen[tuple(d)] = label
        else:
            assert a==b
        print(json.dumps(record,allow_nan=False),flush=True)

if __name__=='__main__':
    main()
