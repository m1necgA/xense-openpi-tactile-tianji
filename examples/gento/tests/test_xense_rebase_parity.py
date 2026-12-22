"""Compare Xense main@89d8298 local-arm targets with Gento world targets."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.gento import tianji_frames as frames
from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame, rebase_umi_dataset as xense


@pytest.mark.parametrize("width", [20, 29, 41])
@pytest.mark.parametrize("yaw", [0.0, 0.72, -1.13])
def test_parallel_bases_match_official_rebase(width, yaw):
    # Same yaw supplied to both paths. This isolates rebase from heading estimation.
    rng = np.random.default_rng(42)
    data = rng.random((12, width))
    anchors, bases, local_homes, world_homes = {}, {}, {}, {}
    arms = (("left", xense.LEFT_TCP, 0.22), ("right", xense.RIGHT_TCP, -0.22))
    for side, tcp, y in arms:
        anchors[side] = gripper_frame.pose9_to_matrix(data[0, tcp])
        bases[side] = np.eye(4)
        bases[side][1, 3] = y
        home = np.eye(4)
        home[:3, :3] = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
        home[:3, 3] = [0.35, 0, 0.25]
        local_homes[side] = home
        world_homes[side] = bases[side] @ home

    expected = xense.rebase_vectors(data, anchors, local_homes, yaw)
    world = frames.rebase_vectors(data, anchors, world_homes, yaw)
    np.testing.assert_array_equal(world[:, [9, 19]], data[:, [9, 19]])
    for side, tcp, _ in arms:
        local = [frames.to_base(bases[side], t) for t in frames.pose9_to_matrix(world[:, tcp])]
        np.testing.assert_allclose(local, gripper_frame.pose9_to_matrix(expected[:, tcp]), atol=1e-12, rtol=0)
