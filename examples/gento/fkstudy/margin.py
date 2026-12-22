import csv, json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
from tick_grid import times

rows=list(csv.DictReader(open('axis-1408/pair.csv')))
old={r['id']:r for r in map(json.loads,open('ticks-1607/pair.jsonl'))}
assert len(rows)==len({r['episode'] for r in rows})==23
assert len(old)==8 and old.keys()<={r['episode'][7:] for r in rows}
for row in rows:
    name=row['episode']
    assert name.startswith('shared_')
    h=np.load('io/'+name+'.npy')
    assert h.shape==(int(row['frames']),2,4,4) and np.isfinite(h).all()
    t=np.arange(len(h))
    u=times(t)
    p=h[:,:,:3,3]
    x=h[:,:,:3,0]
    pos=CubicSpline(t,p)(u)
    axis=np.stack([RotationSpline(t,Rotation.from_matrix(r))(u).as_matrix()[:,:,0]
                   for r in h[:,:,:3,:3].transpose(1,0,2,3)],axis=1)
    def distance(a):
        return 1000*np.linalg.norm(a[:,0]-a[:,1],axis=1)
    def minimum(v):
        i=int(v.argmin())
        return dict(tick=i,source_frame=u[i],margin_mm=v[i]-180)
    a,b=distance(pos),distance(pos-.021*axis)
    src=[distance(p).min(),distance(p-.021*x).min()]
    np.testing.assert_allclose(src,[float(row[k]) for k in ('tip_min_mm','virtual21_min_mm')],rtol=0,atol=.001)
    key=name[7:]
    if key in old:
        assert len(u)==old[key]['n']
        np.testing.assert_allclose([a.min(),b.min()],[old[key]['tip_min'],old[key]['near_min']],rtol=0,atol=1e-8)
    print(json.dumps(dict(id=key,n=len(u),tip=minimum(a),near=minimum(b),
        tip_fail=int(sum(a<180)),near_fail=int(sum(b<180)),different=int(sum((a<180)!=(b<180))),
        source_min_mm=src),allow_nan=False))
