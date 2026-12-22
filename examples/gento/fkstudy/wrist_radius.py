"""Paired fold and axis wrist bounds. Run from results root."""
import json
import numpy as np
from wrist_geometry import back, bound, home_mm, runs, shoulder, targets

homes = {r['id']:r for r in map(json.loads,open('home-1520/pair.jsonl'))}
logs = {r['name']:r for r in map(json.loads,open('timing-1642/results.jsonl'))}
keys = [s[5:] for s in logs if s.startswith('axis_')]
assert len(logs)==46 and len(keys)==23
assert set(keys)==homes.keys()
home = np.load('io/fold_'+sorted(keys)[0]+'.npy',allow_pickle=False)[0,:,:3,3]*1000 - [[0,220,0],[0,-220,0]]
for key in keys:
    out = dict(id=key,bound_mm=bound,events=[])
    data = {}
    # shared retains recording axes. The per-episode rebase is for orientation only.
    src,umi,_ = targets(f'io/shared_{key}.npy')
    shift = 21*umi[...,0]
    np.testing.assert_allclose(np.linalg.norm(shift,axis=-1),21,rtol=0,atol=1e-9)
    for route,root in [('fold','io'),('axis','axis/io')]:
        name = route+'_'+key
        row = logs[name]
        if row['status']=='not_run':
            assert name=='fold_xtac-umi-g1-1617-261214_1'
            out[route]=None
            continue
        p,r,d = data[route] = targets(f'{root}/{name}.npy')
        np.testing.assert_allclose((p-src)-(p-src)[0],0,rtol=0,atol=1e-7)
        local = r[0].transpose(0,2,1) @ shift[0,...,None]
        np.testing.assert_allclose((r @ local)[...,0],shift,rtol=0,atol=1e-7)
        if route=='fold':
            np.testing.assert_allclose(d[0],home_mm,rtol=0,atol=1e-7)
        outside = d>bound
        k = row['ticks']
        assert np.isfinite(d).all() and not outside[:k].any()
        assert k==len(d) if row['status']=='complete' else 0<k<len(d)
        out[route]=dict(status=row['status'],n=len(d),max_mm=d.max(axis=0).tolist(),
                        outside_ticks=int(outside.any(axis=1).sum()),
                        first_outside=int(outside.any(axis=1).argmax()) if outside.any() else None)
        far = np.linalg.norm(p-home,axis=-1)>350
        if route=='fold':
            np.testing.assert_allclose(p[0],home,rtol=0,atol=1e-8)
            assert not far.any()
        else:
            assert len(p)==homes[key]['n']
            for i,side in enumerate(('left','right')):
                assert runs(far[:,i])==homes[key][side]
        # For unchanged rotation a translation <=21 mm cannot reduce radius by >21 mm.
        out[route]['runs'] = dict(
            left=runs(outside[:,0]),right=runs(outside[:,1]),either=runs(outside.any(axis=1)),
            home=runs(far.any(axis=1)),same_arm=runs((far & outside).any(axis=1)),
            both_gates=runs(far.any(axis=1) & outside.any(axis=1)),
            excess_gt21=runs((d>bound+21).any(axis=1)))
        near = np.linalg.norm(p-shift + r @ back - shoulder,axis=-1)
        assert np.max(abs(near-d)) <= 21+1e-9
        old,new = outside.any(axis=1),(near>bound).any(axis=1)
        out[route]['virtual21'] = dict(
            max_mm=near.max(axis=0).tolist(), outside_ticks=int(new.sum()),
            left=runs(near[:,0]>bound),right=runs(near[:,1]>bound),either=runs(new),
            added=runs(new & ~old),removed=runs(old & ~new),
            at_failure_mm={h:near[k,'LR'.index(h)] for h in row.get('failed_delta',{})})
    if len(data)==2:
        pf,rf,_ = data['fold']
        pa,ra,_ = data['axis']
        np.testing.assert_allclose(pf-pa-(pf-pa)[0],0,atol=1e-8)
        np.testing.assert_allclose(rf,ra,rtol=0,atol=1e-9)
    for route in data:
        row = logs[route+'_'+key]
        for hand in row.get('failed_delta',{}):
            k,i = row['ticks'],'LR'.index(hand)
            hits = np.flatnonzero(data[route][2][:,i]>bound)
            lag = int(hits[0]-k) if len(hits) else None
            event = dict(failed=route,tick=k,hand=hand,same_arm_lag=lag)
            for other,(p,r,d) in data.items():
                event[other]=dict(base_tcp_mm=np.linalg.norm(p[k,i]),shoulder_wrist_mm=d[k,i],
                                  R=r[k,i].tolist())
            out['events'].append(event)
    print(json.dumps(out,allow_nan=False))
