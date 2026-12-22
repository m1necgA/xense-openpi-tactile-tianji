import numpy as np
import pandas as pd
import pytest

from audit_joints import audit


def test_limit_speed_and_failed_ik_gap():
    rows = [("toy", 0, side, f, f / 50, j, np.radians(q), -1., 1., int(f != 2))
            for side in "LR" for j in range(1, 8) for f, q in enumerate([0, 4, 0, 60, 66])]
    df = pd.DataFrame(rows, columns="dataset episode arm frame t_s joint q_rad lower_rad upper_rad ik_ok".split())
    r = audit(df)
    assert r.over_speed.sum() == 28 and r.over_step.sum() == 14 and r.over_limit.sum() == 28
    assert r.loc[r.frame.isin([2, 3]), "step_deg"].isna().all()
    with pytest.raises(ValueError):
        audit(df.iloc[1:])
    with pytest.raises(ValueError):
        audit(df[df.frame != 2])
