from scipy.spatial.transform import Rotation, RotationSpline
import json
import numpy as np
from scipy.interpolate import CubicSpline
from tick_grid import times

jaw={r['episode']:r for r in map(json.loads,open('jaw-1432/paired.jsonl'))}
rows=list(map(json.loads,open('relative-1532/paired.jsonl')))
assert [r['id'] for r in rows]==json.load(open('shortlist.json'))['both']
assert sum(r['n'] for r in rows)==78928
ref={r['episode']:r for r in map(json.loads,open('offset-1444/pair.jsonl'))}
for row in rows:
    key=row['id']
    n=jaw[key]['frames']
    u=times(range(n))
    assert len(u)==row['n']
    low=np.zeros(n,bool)
    for a,b in jaw[key]['bands']['0.2']['runs']:
        low[a:b]=True
    mask=low[np.floor(u).astype(int)] & low[np.ceil(u).astype(int)]
    def positions(prefix):
        p=np.load(prefix+key+'.npy')[:,:,:3,3]
        assert p.shape==(n,2,3)
        return CubicSpline(np.arange(n),p)(u)
    def gap(p):
        return np.linalg.norm(p[:,0]-p[:,1],axis=1)*1000
    src=positions('io/shared_')
    axis=positions('axis/io/axis_')
    fold=positions('io/fold_')
    np.testing.assert_allclose(axis,src,atol=1e-10,rtol=0)
    shift=fold-src
    np.testing.assert_allclose(shift-shift[0],0,atol=1e-10)
    for method,p in [('axis',axis),('fold',fold)]:
        assert abs(gap(p).min()-row[method]['min_mm'])<1e-6
    h=np.load('io/shared_'+key+'.npy')
    grid=np.arange(n)
    q=h[:,:,:3,3]-.021*h[:,:,:3,0]
    np.testing.assert_allclose([gap(q).min(),abs(gap(q)-gap(h[:,:,:3,3])).max()],
        [ref[key]['min21_mm'],ref[key]['gap_change_mm']],rtol=0,atol=.001)
    x=np.stack([RotationSpline(grid,Rotation.from_matrix(r))(u).as_matrix()[:,:,0]
                for r in h[:,:,:3,:3].transpose(1,0,2,3)],axis=1)
    rigid=src-.021*x
    early=CubicSpline(grid,q)(u)
    error=1000*np.linalg.norm(early-rigid,axis=2)
    assert error[[0,-1]].max()<1e-6
    delta=gap(rigid)-gap(src)
    assert abs(delta).max()<=42+1e-8
    def peak(v,keep):
        if not keep.any():
            return None
        i=int(np.where(keep,abs(v),-1).argmax())
        return dict(tick=i,mm=v[i])
    all_ticks=np.ones(len(u),bool)
    print(json.dumps(dict(id=key,n=len(u),low_n=int(mask.sum()),tip_min=gap(src).min(),
        near_min=gap(rigid).min(),offset=peak(delta,all_ticks),low=peak(delta,mask),
        drift=peak(delta-delta[0],all_ticks),order=peak(error.max(axis=1),all_ticks),
        order_gap=peak(gap(early)-gap(rigid),all_ticks)),allow_nan=False))
