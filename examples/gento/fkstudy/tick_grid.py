import numpy as np

def times(knots):
    last=len(knots)-1
    t=np.arange(40*last+1)/40.
    u=t.copy()
    for end in (False,True):
        v=(last-t if end else t)/2
        mask=v<1
        a=v[mask]
        s=2*a**3*(6-8*a+3*a*a)
        u[mask]=last-s if end else s
    assert np.all(np.diff(u)>0)
    return u
