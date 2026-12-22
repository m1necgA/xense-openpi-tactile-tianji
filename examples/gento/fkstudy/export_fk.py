"""Run on the Mac with the pinned Gento checkout, without modifying the default."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
checkout,root,dataset=map(Path,sys.argv[1:])
sys.path[:0]=[str(checkout/'examples/gento'),str(checkout)]
import replay as r
assert Path(r.__file__).resolve().is_relative_to(checkout)
x=r.load_lerobot_episode(str(dataset),0,xense=True)
assert len(x)==348
cfg=r.merge_config(r.load_yaml(r.RUNS_DIR/'dry-run.yaml'),r.load_yaml(r.resolve_recipe_path('tianji-marvin.template')))
bases=np.stack([np.eye(4)]*2)
bases[:,1,3]=[.22,-.22]
cfg.update(T_world_left_base=bases[0].tolist(),T_world_right_base=bases[1].tolist())
gates=r.SafetyGates(r.SafetyConfig.from_mapping(cfg))
assert gates.config.dry_run and not gates.config.execute and gates.config.speed_scale==.25
targets=root/'targets'
targets.mkdir()
orig=np.fromfile(root/'diagnostics/original.f64','<f8').reshape(-1,2,4,4)
for record in map(json.loads,(root/'diagnostics/results.log').read_text().splitlines()):
    if 'world' not in record: continue
    name=record['name']
    world=np.array(record['world'])
    backend=r.MockTianjiBackend(*(np.linalg.inv(bases)@world))
    agent=r.TianjiReplayAgent(gates,retarget='xense-head0')
    try:
        result=r.TianjiReplay(backend,gates,agent=agent).run(x)
    except r.SafetyGateError as exc:
        print(name,'REJECT',exc)
        continue
    assert not backend.commands and result['submitted']==0 and result['dry_run']
    result['config']=dict(speed_scale=.25)
    r.write_trace(root/name,result,gates,len(x),30)
    data=(root/name/'world.f64').read_bytes()
    w=np.frombuffer(data,'<f8').reshape(orig.shape)
    np.testing.assert_allclose(w[0],world,atol=1e-12,rtol=0)
    np.testing.assert_allclose(w[:,:,:3,3]-w[0,:,:3,3],orig[:,:,:3,3]-orig[0,:,:3,3],atol=1e-10,rtol=0)
    (targets/(name+'.f64')).write_bytes(data)
    print(name,len(w),hashlib.sha256(data).hexdigest(),world[:,:3,3].tolist(), 'submitted=0')
