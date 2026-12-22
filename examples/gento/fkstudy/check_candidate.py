"""Local independent readback check. No device interface or actuator commands."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
d=Path(sys.argv[1])
trace=d/'smooth/spline0.001.npz'
assert hashlib.sha256(trace.read_bytes()).hexdigest()==(d/'smooth/terminal.log').read_text().split()[0]
for stage in ('diagnostics','continuous','fold-homes','fold-sweep','smooth'):
    assert (d/stage/'status').read_text().strip()=='0'
    for check in ('pre','locked','worker'):
        assert json.loads((d/stage/(check+'.json')).read_text())['ok']
with np.load(trace) as z:
    q,measured,t,b=[z[k] for k in ('q','fk','target','bases')]
assert q.shape==(13881,2,7) and np.isfinite(q).all()
expected=np.tile([0.,.6,0.,-1.7,0.,.3,0.],(2,1))
np.testing.assert_allclose(q[0],expected,atol=1e-10,rtol=0)
w=b@t
assert np.isfinite(w).all() and np.isfinite(measured).all()
old=np.fromfile(d/'fold/f170_6/world.f64','<f8').reshape(1389,2,4,4)
np.testing.assert_allclose(w[[0,-1]],old[[0,-1]],rtol=0,atol=1e-12)
np.testing.assert_allclose(w[80:-80:40],old[8:-8:4],rtol=0,atol=1e-12)
p=w[:,:,:3,3]
assert (p>=[-.8,-.8,.03]).all() and (p<=[.8,.8,1.2]).all()
dist=np.linalg.norm(p[:,0]-p[:,1],axis=-1)
assert dist.min()>=.18 and np.linalg.norm(p-p[0],axis=-1).max()<=.35
v=np.diff(q,axis=0)*300*180/np.pi
a=np.diff(np.pad(v,((1,1),(0,0),(0,0))),axis=0)*300
pos=1000*np.linalg.norm(measured[:,:,:3,3]-t[:,:,:3,3],axis=-1)
deg=np.degrees(Rotation.from_matrix((measured[:,:,:3,:3].swapaxes(-1,-2)@t[:,:,:3,:3]).reshape(-1,3,3)).magnitude())
lo=np.array([-170,-98,-170,-145,-170,-60,-90])
hi=np.array([170,98,170,60,170,60,90])
margin=np.minimum(np.rad2deg(q)-lo,hi-np.rad2deg(q))
report=next(x for x in map(json.loads,(d/'smooth/results.log').open()) if x['name']=='spline0.001')
np.testing.assert_allclose([abs(v).max(),abs(a).max(),pos.max()],[report[k] for k in ['speed','accel','max_mm']],atol=1e-8,rtol=0)
assert abs(a).max()<450 and abs(v).max()<180 and pos.max()<.1 and deg.max()<.058
print(json.dumps(dict(ticks=len(q),seconds=(len(q)-1)/300,mm=pos.max(),deg=deg.max(),min_tcp_m=dist.min(),
    nominal_single_axis_margin_deg=margin.min(),peak_step_deg=abs(v).max()/300,peak_velocity_dps=abs(v).max(),
    peak_accel_dps2=abs(a).max(),peak_jerk_dps3=abs(np.diff(a,axis=0)).max()*300,
    peak_accel_tick=int(np.unravel_index(abs(a).argmax(),a.shape)[0]),hardware=False),indent=2))
