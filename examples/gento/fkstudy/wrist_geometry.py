"""Pink target geometry with a virtual mirrored-v1 X offset. Run from results root."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
from tick_grid import times

# pink_ik.cpp buildArmModel, mm in each arm SDK frame, J1=J2 and J5=J6=J7.
a = 1.5708
shoulder = np.array([Rotation.from_euler('x', s*(np.pi/2-a)).apply([0,0,174.5])
                     for s in (1,-1)])
back = Rotation.from_euler('xyz',[a,-a,0]).inv().apply([0,95,0])
# J2-J4 includes a rotated 18 mm offset with y projection <= 18 |cos(a)|.
bound = np.sqrt(287**2+18**2+2*287*18*abs(np.cos(a))) + np.hypot(18,314)

# Independent f170_6 check in J2 coordinates (q3=0, q4=-1.7).
j3 = Rotation.from_euler('x',-a)
j4 = Rotation.from_euler('xyz',[-a,0,3.1416])*Rotation.from_euler('z',-1.7)
home_mm = np.linalg.norm([0,287,0] + j3.apply([18,0,0]+j4.apply([18,-314,0])))

def targets(path):
    h = np.load(path,allow_pickle=False)
    grid = np.arange(len(h))
    u = times(grid)
    p = 1000*CubicSpline(grid,h[:,:,:3,3])(u) - [[0,220,0],[0,-220,0]]
    r = np.stack([RotationSpline(grid,Rotation.from_matrix(hand))(u).as_matrix()
                  for hand in h[:,:,:3,:3].transpose(1,0,2,3)],axis=1)
    wrist = p + r @ back
    np.testing.assert_allclose(np.linalg.norm(wrist-p,axis=-1),95,atol=1e-9,rtol=0)
    return p,r,np.linalg.norm(wrist-shoulder,axis=-1)

def runs(mask):
    spans = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    assert (spans[:,1]-spans[:,0]).sum()==mask.sum()
    return spans.tolist()
