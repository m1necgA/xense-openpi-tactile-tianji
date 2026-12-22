"""Pair planned wrist bounds with the recorded either-hand opening intervals."""
import json
import numpy as np
from tick_grid import times


def mask(n, spans):
    m = np.zeros(n, bool)
    for a, b in spans:
        assert 0 <= a < b <= n and not m[a:b].any()
        m[a:b] = True
    return m


def intervals(m):
    spans = np.flatnonzero(np.diff(np.r_[False, m, False])).reshape(-1, 2).tolist()
    assert np.array_equal(mask(len(m), spans), m)
    return spans


jaw = {r['episode']: r for r in map(json.loads, open('jaw-1432/paired.jsonl'))}
home = {r['id']: r for r in map(json.loads, open('home-1520/pair.jsonl'))}
rows = list(map(json.loads, open('overlap-1707/results.jsonl')))
assert len(jaw) == 310 and len(rows) == len(home) == 23
assert {r['id'] for r in rows} == home.keys()
for row in rows:
    key = row['id']
    src = jaw[key]
    u = times(range(src['frames']))
    n = len(u)
    f, a = row['fold'], row['axis']
    assert n == a['n'] == home[key]['n']
    if f is None:
        assert key == 'xtac-umi-g1-1617-261214_1'
        print(json.dumps(dict(id=key, n=n, paired=None)))
        continue
    assert f['n'] == n
    common = mask(n, f['runs']['either']) & mask(n, a['runs']['either'])
    hard = mask(n, f['runs']['excess_gt21']) & mask(n, a['runs']['excess_gt21'])
    assert not (hard & ~common).any()
    failed = {e['failed']: e['tick'] for e in row['events']}
    if common.any():
        assert set(failed) == {'axis', 'fold'} and not common[:max(failed.values())].any()
    bands = {}
    prev = np.zeros(n, bool)
    for level in ('0.1', '0.2', '0.3'):
        band = src['bands'][level]
        small = mask(src['frames'], band['runs'])
        assert small.sum() == band['frames']
        lo, hi = small[np.floor(u).astype(int)], small[np.ceil(u).astype(int)]
        low = lo & hi
        assert not (prev & ~low).any()
        prev = low
        if level == '0.2':
            assert (low & mask(n, a['runs']['home'])).sum() == home[key]['low_both_ends']
        bands[level] = dict(low=int(low.sum()), common=intervals(common & low),
                            excess_gt21=intervals(hard & low), boundary=intervals(common & (lo ^ hi)),
                            small_at_failure={k: bool(low[t]) for k, t in failed.items()})
    print(json.dumps(dict(id=key, n=n, paired=dict(failed=failed, common=intervals(common),
                          excess_gt21=intervals(hard), bands=bands))))
