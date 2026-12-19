"""No SDK or device I/O. Exercise the same observation and replay path as live runs."""
from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rokae_force.cli import audit
from rokae_force.data import contract, load
from rokae_force.env import ConnectorEnv, goal_region
from rokae_force.learning import Replay, read_model, write_model
from rokae_force.rollout import autonomous, make_meta, simulate, simulated_cycle
from rokae_force.safety import motion_block
from rokae_force.sim import SimArm


def test_control_and_replay_share_the_actual_wrench(tmp_path):
    arm = SimArm(task="extract")
    meta = make_meta("extract", "sim", "online", reward="geometry")
    env = ConnectorEnv(arm, meta)
    obs, _ = env.reset(seed=23)
    assert env.observation_space.contains(obs)
    observed = [obs["state"][0]]
    for i in range(20):
        proposed = np.zeros(6, dtype=np.float32)
        override = arm.expert() if i != 0 else None
        obs, _, done, _, info = env.step(proposed, override=override, source="human")
        observed.append(obs["state"][0])
        if i:
            np.testing.assert_equal(info["intervene_action"], override)
        if done:
            break
    assert arm.success()
    path = env.episode.save(tmp_path, arm, "success")
    _, d = load(path, meta["contract"])
    np.testing.assert_allclose(observed, d["state"])
    assert d["source"][0] == "policy"
    assert np.any(d["actions"] != d["proposed"])
    replay = Replay(tmp_path, meta["contract"])
    replay.refresh()
    replay.refresh()
    assert len(replay.prior) == len(d["actions"]) - 1
    assert len(replay.online) == len(d["actions"])
    assert replay.online[-1][-2:] == (1, 0)
    assert replay.online[0][-2:] == (0, 1)
    b = replay.sample(np.random.default_rng(0), 64, "sac")
    no_force = replay.sample(np.random.default_rng(0), 64, "sac", False)
    for key in ("observations", "next_observations"):
        assert np.any(b[key]["state"][..., -6:])
        assert not np.any(no_force[key]["state"][..., -6:])
        np.testing.assert_equal(b[key]["state"][..., :-6], no_force[key]["state"][..., :-6])
        np.testing.assert_equal(b[key]["wrist"], no_force[key]["wrist"])
    np.testing.assert_equal(b["actions"], no_force["actions"])
    assert audit(tmp_path, meta["contract"])["online"]["unassisted_policy_successes"] == 0
    shutil.copyfile(path, path.with_name("duplicate.npz"))
    with pytest.raises(ValueError, match="Duplicate"):
        replay.refresh()


def test_online_timeout_bootstraps_and_eval_excluded(tmp_path):
    zero = lambda *args: np.zeros(6, np.float32)
    key = contract("insert", "sim")
    for kind in ("online", "eval"):
        simulate(tmp_path, "insert", kind, 1, policy=zero, horizon=2)
    replay = Replay(tmp_path, key)
    replay.refresh()
    assert len(replay.online) == 2
    assert replay.online[-1][-2:] == (0, 1)
    assert len(replay.prior) == 0


def test_seat_region_rejects_neighbor_and_wrong_orientation():
    seat = np.eye(4)
    seat[:3, :3] = Rotation.from_rotvec([0.3, 1, 0]).as_matrix()
    pose = seat.copy()
    assert goal_region(pose, seat, "insert")
    pose[:3, 3] += seat[:3, 0] * 0.016
    assert not goal_region(pose, seat, "insert")
    pose = seat.copy()
    pose[:3, 3] -= seat[:3, 2] * 0.014
    assert goal_region(pose, seat, "extract", starting=True)
    assert not goal_region(pose, seat, "extract")
    pose[:3, 3] -= seat[:3, 2] * 0.002
    assert goal_region(pose, seat, "extract")
    pose[:3, :3] = np.eye(3)
    assert not goal_region(pose, seat, "extract")


def test_contact_guard_latches_on_axial_load_or_misalignment():
    seat, pose = np.eye(4), np.eye(4)
    frame = dict(pose=pose, wrench=np.zeros(6))
    limits = {"max_force_n": 10, "max_torque_nm": 1}
    action = np.array([0., 0., 1., 0., 0., 0.])
    pose[:3, 3] = [0, 0, -0.011]
    assert motion_block(frame, seat, action, limits) is None
    frame["wrench"][2] = -7
    assert motion_block(frame, seat, action, limits)
    assert motion_block(frame, seat, -action, limits) is None
    frame["wrench"][2] = 0
    pose[0, 3] = 0.001
    assert motion_block(frame, seat, action, limits)
    assert motion_block(frame, seat, action * 0, limits) is None


def test_checkpoints_cannot_cross_roles_tasks_or_hardware(tmp_path):
    path = tmp_path / "actor.msgpack"
    key = contract("insert", "sim")
    write_model(path, {"foo": np.zeros(2)}, {"role": "actor", "contract": key})
    assert read_model(path, key, "actor")[0]["contract"] == key
    for task, backend, role in [("extract", "sim", "actor"), ("insert", "real", "actor"),
                                ("insert", "sim", "learner")]:
        with pytest.raises(ValueError):
            read_model(path, contract(task, backend), role)


def test_no_manual_success_counted_as_autonomous():
    assert autonomous(["hold", "policy"], {})
    assert not autonomous(["policy", "human"], {})
    assert not autonomous(["policy", "hold", "policy"], {})
    assert not autonomous(["policy"], {"operator_label": "y"})
    assert not autonomous(["policy"], {"blocked": [{"step": 1}]})
    assert not autonomous(["hold"], {})


def test_continuous_stage_handoff_has_same_measured_pose(tmp_path, monkeypatch):
    import rokae_force.sim as sim
    arm = SimArm()
    monkeypatch.setattr(sim, "SimArm", lambda **kwargs: arm)

    class Teacher:
        meta = dict(step=1, use_force=True)

        def __call__(self, obs, rng, deterministic):
            return arm.expert()

    phases = {task: (tmp_path / task, Teacher(), None) for task in ("insert", "extract")}
    result = simulated_cycle(phases, 63, 45)
    assert result["insert"]["success"] and result["extract"]["success"]
    def read(task):
        path = next((tmp_path / task / "eval").glob("*.npz"))
        return load(path, contract(task, "sim"))[1]
    a, b = read("insert"), read("extract")
    for k in ("pose", "wrench", "time_ns", "rgb", "q", "dq"):
        np.testing.assert_equal(a[k][-1], b[k][0])


def test_shallow_insertion_is_not_success():
    pose = np.eye(4)
    pose[2, 3] = -0.001
    assert not goal_region(pose, np.eye(4), "insert")
    pose[2, 3] = -0.0005
    assert goal_region(pose, np.eye(4), "insert")
