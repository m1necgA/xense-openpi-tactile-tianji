"""Run from results root. Replay position targets only, including after IK failure."""
from tick_grid import times
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

def index(file,key):
    return {r[key]:r for r in map(json.loads,open(file))}

src=index('start-1508/pair.jsonl','id')
jaw=index('jaw-1432/paired.jsonl','episode')
logs=index('axis/results.log','name')
assert len(src)==len(logs)==23 and sum(r['both'] for r in src.values())==8
home=np.load(sorted(Path('io').glob('fold_*.npy'))[0])[0,:,:3,3]
for key,r in src.items():
    name='axis_'+key
    log=logs[name]
    knots=np.load('axis/io/'+name+'.npy')
    assert len(knots)==r['n']==jaw[key]['frames']
    u=times(knots)
    grid=np.arange(len(knots))
    p=CubicSpline(grid,knots[:,:,:3,3])(u)
    assert len(p)==log['planned'] and np.isfinite(p).all()
    dist=np.linalg.norm(p-home,axis=2)*1000
    first=np.linalg.norm(p-p[0],axis=2).max()*1000
    mask=dist>350
    over=mask.any(axis=1)
    assert dist.max()+1e-7>=r['home_peak_mm'] and first<=350
    low=np.zeros(len(knots),bool)
    for a,b in jaw[key]['bands']['0.2']['runs']:
        low[a:b]=True
    lo=low[np.floor(u).astype(int)]
    hi=low[np.ceil(u).astype(int)]
    def runs(m):
        return np.flatnonzero(np.diff(np.r_[False,m,False])).reshape(-1,2).tolist()
    print(json.dumps(dict(id=key,both=r['both'],n=len(p),over=int(over.sum()),runs=runs(over),
        left=runs(mask[:,0]),right=runs(mask[:,1]),peak_mm=dist.max(axis=0).tolist(),
        peak_tick=dist.argmax(axis=0).tolist(),first_mm=first,low_both_ends=int((over&lo&hi).sum()),
        low_one_or_more=int((over&(lo|hi)).sum()),solved_ticks=log['ticks'],status=log['status']),allow_nan=False))
