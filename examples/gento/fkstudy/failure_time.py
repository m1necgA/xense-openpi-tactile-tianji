import json
import numpy as np
from scipy.interpolate import CubicSpline
from tick_grid import times

def read(path):
    return list(map(json.loads,open(path)))

logs=read('quick.jsonl')+read('axis/results.log')
records={r['name']:r for r in logs}
rows=read('reach-1630/pair.jsonl')
assert len(records)==len(logs)==68 and len(rows)==23
for row in rows:
    key=row['id']
    for route,root in [('fold','io'),('axis','axis/io')]:
        name=route+'_'+key
        if name not in records:
            assert route=='fold' and key=='xtac-umi-g1-1617-261214_1'
            print(json.dumps(dict(name=name,status='not_run')))
            continue
        r=records[name]
        p=np.load(f'{root}/{name}.npy')[:,:,:3,3]
        t=np.arange(len(p))
        u=times(t)
        assert len(u)==r['planned']==row['n']
        mm=1000*np.linalg.norm(CubicSpline(t,p)(u)-p[0],axis=-1)
        np.testing.assert_allclose(mm.max(),350-row['tip']['replay']['margin_mm'],atol=.001,rtol=0)
        k=r['ticks']
        out=dict(name=name,status=r['status'],ticks=k,peak_LR=mm.argmax(axis=0).tolist())
        if r['status']=='ik':
            assert 0<k<len(u) and len(r['solved'])==2 and not all(r['solved'])
            out.update(source_frame=u[k],margin_mm_LR=(350-mm[k]).tolist(),
                       failed_delta={hand:k-out['peak_LR'][i] for i,hand in enumerate('LR') if not r['solved'][i]})
        else:
            assert r['status']=='complete' and k==len(u)
        print(json.dumps(out,allow_nan=False))
