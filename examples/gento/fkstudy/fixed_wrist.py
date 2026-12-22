"""Fixed shared-anchor wrist contrasts. Run with PYTHONPATH=.../examples/gento."""
import json
import numpy as np
from tianji_frames import FLEXIV_FORWARD04_C as C
from wrist_geometry import back, bound, runs, shoulder, targets

homes = {r['id']:r for r in map(json.loads,open('home-1520/pair.jsonl'))}
both = set(json.load(open('shortlist.json'))['both'])
logs = [r for r in map(json.loads,open('quick.jsonl')) if r['name'].startswith('shared_')]
assert len(logs)==len(homes)==23 and {r['name'][7:] for r in logs}==homes.keys()
assert len(both)==8 and both=={k for k,h in homes.items() if h['both']}
assert np.array_equal(C,[[0,1,0],[0,0,1],[1,0,0]])
for row in logs:
    name = row['name']
    key = name[7:]
    assert row['status']=='initial' and row['ticks']==0 and row['solved']==[False,True]
    p,u,d0 = targets(f'io/{name}.npy')
    assert len(p)==row['planned']==homes[key]['n']
    out = dict(id=key,n=len(p),both=key in both,home_over=homes[key]['over'],U0_solved=row['solved'])
    for label,r,axis in [('U',u,0),('F',u@C.T,2)]:
        np.testing.assert_allclose(r[...,axis],u[...,0],rtol=0,atol=1e-12)
        for mm in (0,21):
            wrist = p - mm*u[...,0] + r@back
            d = np.linalg.norm(wrist-shoulder,axis=-1)
            assert np.isfinite(d).all()
            if label=='U' and mm==0:
                np.testing.assert_allclose(d,d0,rtol=0,atol=1e-9)
                assert d[0,1]<=bound
            mask = d>bound
            either = mask.any(axis=1)
            if mm==0:
                zero = either
            out[label+str(mm)] = dict(first_mm=d[0].tolist(),peak_mm=d.max(axis=0).tolist(),
                left=runs(mask[:,0]),right=runs(mask[:,1]),either=runs(either),
                ticks=int(either.sum()),added=int((either & ~zero).sum()),removed=int((zero & ~either).sum()))
    print(json.dumps(out,allow_nan=False))
