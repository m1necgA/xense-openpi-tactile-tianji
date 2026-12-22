import json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
from tick_grid import times

def peak(points, start):
    mm=1000*np.linalg.norm(points-start,axis=-1)
    assert np.isfinite(mm).all()
    i,j=map(int,np.unravel_index(mm.argmax(),mm.shape))
    return dict(index=i,hand='LR'[j],margin_mm=350-mm[i,j],
                failed=int((mm>350).any(axis=1).sum()))

raw=json.load(open('displacement_m.json'))
rows=list(map(json.loads,open('margin-1619/pair.jsonl')))
assert len(raw)==310 and sum(d>.35 for d in raw.values())==286
assert len(rows)==len({r['id'] for r in rows})==23
for row in rows:
    key=row['id']
    h=np.load('io/shared_'+key+'.npy')
    t=np.arange(len(h))
    u=times(t)
    assert len(u)==row['n']
    p=h[:,:,:3,3]
    pos=CubicSpline(t,p)(u)
    axis=np.stack([RotationSpline(t,Rotation.from_matrix(r))(u).as_matrix()[:,:,0]
                   for r in h[:,:,:3,:3].transpose(1,0,2,3)],axis=1)
    out=dict(id=key,n=len(u))
    for label,d in [('tip',0),('near',.021)]:
        src=p-d*h[:,:,:3,0]
        pts=pos-d*axis
        np.testing.assert_allclose(1000*np.linalg.norm(pts[:,0]-pts[:,1],axis=1).min(),
                                   180+row[label]['margin_mm'],rtol=0,atol=1e-8)
        a,b=peak(src,src[0]),peak(pts,src[0])
        b['source_frame']=u[b['index']]
        out[label]=dict(source=a,replay=b)
    np.testing.assert_allclose(out['tip']['source']['margin_mm'],350-1000*raw[key],rtol=0,atol=.001)
    print(json.dumps(out,allow_nan=False))
