"""Contact physics checks. No vendor SDK, network, camera or display."""

import numpy as np
import pytest

from rokae_force.data import SCALE
from rokae_force.sim import SimArm


@pytest.mark.parametrize("task", ["insert", "extract"])
@pytest.mark.parametrize("feedback", [False, True])
def test_supervisor_and_measured_contact(task, feedback):
    arm = SimArm(seed=17, task=task, compliant=feedback)
    assert not arm.success()
    first = arm.read()
    image = arm.image()
    assert image.shape == (128, 128, 3) and image.dtype == np.uint8
    for _ in range(16):
        action = arm.expert()
        assert action.shape == (6,) and np.max(np.abs(action)) <= 1
        arm.command(action * SCALE)
        sample = arm.read()
        # Compute force and moment at the tip in world axes. The contact wrench
        # must explain the seven generalized external torques independently.
        force, moment = sample["wrench"].reshape(2, 3)
        world = (sample["wrench"].reshape(2, 3) @ sample["pose"][:3, :3].T).ravel()
        np.testing.assert_allclose(arm._jac[:, :7].T @ world, sample["tau_ext"], atol=1e-7)
        np.testing.assert_allclose(
            moment + np.cross([0, 0, 0.205], force), sample["raw_wrench"][3:], atol=1e-10
        )
        if arm.success() or arm.failed():
            break
    assert arm.success() and not arm.failed()
    assert not np.allclose(sample["q"], first["q"])
    assert not np.array_equal(image, arm.image())
    assert sample["wrench_ns"] == arm.wrench_log[-1][0]
    assert (np.diff([row[0] for row in arm.wrench_log]) > 0).all()
    readings = np.stack([row[2] for row in arm.wrench_log])
    assert (readings[:, 2].min() < -0.1 if task == "insert" else readings[:, 2].max() > 0.1)
    assert np.max(np.linalg.norm(readings[:, :3], axis=1)) == pytest.approx(arm.peak_force)
    assert 0.1 < arm.peak_force < 12
    arm.reset(seed=17)
    assert len(arm.wrench_log) == 1
    np.testing.assert_array_equal(arm.image(), image)
    np.testing.assert_allclose(arm.read()["pose"], first["pose"])


def test_force_stop_is_latched_and_keeps_trip_sample():
    arm = SimArm(seed=2)
    assert arm.monitor_ms == 1 and not arm.compliant
    # The initial XY offset puts the plug over a wall. Pressing blindly trips.
    for _ in range(6):
        arm.command([0, 0, 0.002, 0, 0, 0])
        if arm.failed():
            break
    assert arm.failure_reason == "force" and not arm.success()
    assert np.linalg.norm(arm.wrench_log[-1][2][:3]) > 12
    with pytest.raises(RuntimeError, match="latched"):
        arm.command(np.zeros(6))
    arm.reset(seed=3)
    assert not arm.failed() and arm.peak_force == 0
    with pytest.raises(ValueError):
        arm.command([0, 0, np.nan, 0, 0, 0])


def test_compliance_switch_changes_motion_without_hiding_force():
    arms = [SimArm(task="extract", seed=8, compliant=flag) for flag in [False, True]]
    for arm in arms:
        arm.command([0, 0, -0.002, 0, 0, 0])
        assert arm.read()["wrench"][2] > 0.1
        arm.command([0, 0, -0.002, 0, 0, 0])
    assert np.linalg.norm(arms[0].read()["q"] - arms[1].read()["q"]) > 1e-6
