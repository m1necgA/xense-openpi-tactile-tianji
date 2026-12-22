import sys
from pathlib import Path

import numpy as np
import pytest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "n0_toolkit")]
from replay import MockTianjiBackend, TianjiReplay
from replay_agent import TianjiReplayAgent
from safety_gates import SafetyConfig, SafetyGates, SafetyGateError
from task_geometry import RetargetConfig
from tianji_frames import LEFT_TCP, RIGHT_TCP, matrix_to_pose9, pose9_to_matrix, rot_z
from n0_toolkit.gento_replay import GentoReplay


def pose(y=0, angle=0):
    result = np.eye(4)
    result[:3, 3] = [.35, y, .25]
    result[:3, :3] = rot_z(angle)
    return result


def episode(left, right):
    return np.array([np.r_[matrix_to_pose9(l), 1., matrix_to_pose9(r), 1.]
                     for l, r in zip(left, right)])


def run(task, source, n0=False):
    gates = SafetyGates(SafetyConfig(speed_scale=.25, calibration_status='simulated'))
    backend = MockTianjiBackend()
    if n0:
        runner = GentoReplay(backend, gates, task=task)
    else:
        runner = TianjiReplay(backend, gates, TianjiReplayAgent(gates, task=task))
    result = runner.run(source)
    assert result['submitted'] == len(backend.commands) == 0
    assert result['calibration_status'] == 'simulated'
    return result['plan']


def test_box_width_mismatch_rejected():
    task = RetargetConfig('shared_rigid', pose(), pose(), .001, .1)
    with pytest.raises(SafetyGateError, match='object/home'):
        run(task, episode([pose(.2)]*2, [pose(-.2)]*2))


@pytest.mark.parametrize('n0', [False, True])
def test_rotating_rigid_carry(n0):
    task = RetargetConfig('shared_rigid', pose(), pose(), .00001, .01)
    motion = pose(angle=.06) @ np.linalg.inv(pose())
    left, right = pose(.22), pose(-.22)
    plan = run(task, episode([left, motion @ left], [right, motion @ right]), n0)
    relative = np.linalg.inv(pose9_to_matrix(plan[:, LEFT_TCP])) @ pose9_to_matrix(plan[:, RIGHT_TCP])
    np.testing.assert_allclose(relative, np.repeat(relative[:1], len(plan), axis=0), atol=1e-9)
    with pytest.raises(SafetyGateError, match='rigid grasp'):
        run(task, episode([left, left], [right, pose(-.22, .01)]), n0)


def test_fixed_left_insertion():
    task = RetargetConfig('object_frame', pose(), pose(), .001, .1, fixed_left=True)
    plan = run(task, episode([pose(.22)]*2, [pose(-.22), pose(-.21)]))
    assert plan[-1, 11] == pytest.approx(-.21)
    with pytest.raises(SafetyGateError, match='fixed hand'):
        run(task, episode([pose(.22), pose(.225)], [pose(-.22)]*2))


def test_contact_geometry():
    task = RetargetConfig('contact_constraint', np.eye(4), np.eye(4), .001, .1,
                          contact_left=pose(.22), contact_right=pose(-.21))
    for last in (pose(-.213), pose(-.21, .01)):
        with pytest.raises(SafetyGateError, match='terminal contact'):
            run(task, episode([pose(.22)]*2, [pose(-.22), last]))
    run(task, episode([pose(.22)]*2, [pose(-.22), pose(-.21)]))


def test_nonidentity_object_and_invalid_calibration():
    source = pose(.1, .2)
    target = pose()
    back = source @ np.linalg.inv(target)
    task = RetargetConfig('object_frame', source, target, .001, .1)
    plan = run(task, episode([back @ pose(.22)]*2, [back @ pose(-.22)]*2))
    np.testing.assert_allclose(pose9_to_matrix(plan[0, LEFT_TCP]), pose(.22), atol=1e-10)
    with pytest.raises(ValueError, match='receipt'):
        SafetyConfig(calibration_status='measured')
    with pytest.raises(ValueError, match='SE'):
        RetargetConfig('shared_rigid', np.diag([-1, 1, 1, 1]), target, .001, .1)


def test_coupled_execute_blocked_before_connect():
    task = RetargetConfig('shared_rigid', pose(), pose(), .001, .1)
    gates = SafetyGates(SafetyConfig(dry_run=False, execute=True))
    backend = MockTianjiBackend()
    with pytest.raises(ValueError, match='dry run'):
        TianjiReplay(backend, gates, TianjiReplayAgent(gates, task=task)).run(np.zeros((1, 20)))
    assert not backend.connected and not backend.commands


def test_tcp_boundary_rejects_bad_side_and_corrupt_calibration():
    gates = SafetyGates(SafetyConfig())
    for convert in (gates.world_to_sdk, gates.sdk_to_world):
        with pytest.raises(ValueError):
            convert("Left", pose())
        for bad in (np.diag([-1., 1., 1., 1.]), np.diag([2., 1., 1., 1.]), np.zeros((4, 4))):
            with pytest.raises(ValueError):
                convert("right", bad)
            gates.config.T_world_left_base = bad
            with pytest.raises(ValueError):
                convert("left", pose())


def test_segmented_tick_audit():
    from task_geometry import check_phases
    args = (np.eye(4), np.eye(4), .001, .1)
    approach = RetargetConfig("object_frame", *args, fixed_left=True)
    grasp = RetargetConfig("contact_constraint", *args, contact_left=pose(.22), contact_right=pose(-.22))
    carry = RetargetConfig("shared_rigid", *args)
    phases = [(0, 2, approach), (2, 5, grasp), (5, 8, carry)]
    w = np.tile([pose(.22), pose(-.22)], (8, 1, 1, 1))
    w[0, 1, 1, 3] -= .01
    w[6:, :, 0, 3] += .01
    check_phases(w, phases)
    for tick, arm in [(1, 0), (3, 1), (6, 1)]:
        bad = w.copy()
        bad[tick, arm, 0, 3] += .002
        with pytest.raises(SafetyGateError):
            check_phases(bad, phases)
    for invalid in [phases[:-1], phases[1:], phases+phases, [(False, 8, carry)]]:
        with pytest.raises(ValueError):
            check_phases(w, invalid)


def test_phase_boundary_does_not_redefine_grasp_or_fixed_hand():
    from task_geometry import check_phases
    args = (np.eye(4), np.eye(4), .001, .1)
    fixed = RetargetConfig("object_frame", *args, fixed_left=True)
    free = RetargetConfig("object_frame", *args)
    grasp = RetargetConfig("contact_constraint", *args, contact_left=pose(.22), contact_right=pose(-.22))
    carry = RetargetConfig("shared_rigid", *args)
    for before, after, arm in [(grasp, carry, 1), (carry, carry, 1), (fixed, fixed, 0)]:
        w = np.tile([pose(.22), pose(-.22)], (5, 1, 1, 1))
        w[2:, arm, 0, 3] += .002
        with pytest.raises(SafetyGateError):
            check_phases(w, [(0, 2, before), (2, 5, after)])
        check_phases(w, [(0, 2, before), (2, 3, free), (3, 5, after)])
