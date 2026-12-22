"""Mock-only plan comparison. Shared midpoint is a virtual start, not an IK solution."""
import sys,json,hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import replay as r
from task_geometry import RetargetConfig
from tianji_frames import pose9_to_matrix, LEFT_TCP, RIGHT_TCP

home=np.array(next(v for v in map(json.loads,Path(sys.argv[2]).read_text().splitlines()) if v['name']=='f170_6')['world'])
mock=r.MockTianjiBackend()
original=np.stack([mock.left_tcp,mock.right_tcp])
cfg=r.SafetyConfig.from_yaml(Path(__file__).parent/'recipes/tianji-marvin.template.yaml')
cfg.T_world_left_base[1,3]=.22
cfg.T_world_right_base[1,3]=-.22
assert cfg.dry_run and not cfg.execute and cfg.speed_scale==.25
def hands(x):
    return np.stack([pose9_to_matrix(x[:,s]) for s in (LEFT_TCP,RIGHT_TCP)],axis=1)
def rel(w):
    return np.linalg.inv(w[:,0])@w[:,1]
def scan(job):
    root,ep=job
    x=r.load_lerobot_episode(root,ep,xense=True)
    src=hands(x)
    shift=np.eye(4)
    shift[:3,3]=(home[:,:3,3]-src[0,:,:3,3]).mean(0)
    shared=shift@src[0]
    task=RetargetConfig('object_frame',np.eye(4),shift,1e-6,1e-3)
    row=dict(dataset=root.name,ep=ep,n=len(x))
    for key,h in [('original',original),('fold',home),('shared',shared)]:
        gates=r.SafetyGates(cfg)
        agent=r.TianjiReplayAgent(gates,task=task) if key=='shared' else r.TianjiReplayAgent(gates,retarget='xense-head0')
        try:
            plan=agent.build_plan(x,*h).frames20
        except (r.SafetyGateError,ValueError) as e:
            row[key]=dict(error=str(e))
            continue
        assert len(plan)==4*(len(x)-1)+1 and np.isfinite(plan).all()
        w=hands(plan)
        np.testing.assert_allclose(w[0],h,atol=1e-7)
        if key in ('shared','fold'):
            np.save(Path(sys.argv[3])/f"{key}_{root.name}_{ep}.npy",w[::4],allow_pickle=False)
        delta=np.linalg.inv(rel(src))@rel(w[::4])
        mm=1000*np.linalg.norm(delta[:,:3,3],axis=1).max()
        deg=np.rad2deg(np.arccos(np.clip((np.trace(delta[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1))).max()
        if key=='shared':
            assert mm<.001 and deg<.001
        row[key]=dict(frames=len(plan),relative_mm=mm,relative_deg=deg,min_gap_mm=1000*np.linalg.norm(w[:,0,:3,3]-w[:,1,:3,3],axis=1).min())
    return row
if __name__=='__main__':
    jobs=[]
    for f in sorted(Path(sys.argv[1]).rglob('meta/info.json')):
        root=f.parents[1]
        info=json.loads(f.read_text())
        assert info['fps']==30 and info['tcp_frame_convention']=='mirrored-v1'
        for path in [f,*sorted((root/'data').rglob('*.parquet'))]:
            print(hashlib.sha256(path.read_bytes()).hexdigest(),str(path),file=sys.stderr)
        jobs.extend((root,i) for i in range(info['total_episodes']))
    assert len(jobs)==310
    with Pool(7) as workers:
        for row in workers.imap(scan,jobs):
            print(json.dumps(row,allow_nan=False),flush=True)
