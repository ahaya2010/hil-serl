"""Offline journal validation. All physical records here come from MuJoCo."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rokae_force import data
from rokae_force.env import ConnectorEnv
from rokae_force.rollout import make_meta
from rokae_force.sim import SimArm


@pytest.fixture
def episode():
    meta = make_meta("insert", "sim", "demo", seed=42, reward="geometry")
    arm = SimArm()
    env = ConnectorEnv(arm, meta)
    env.reset(seed=42)
    for _ in range(20):
        _, _, done, _, _ = env.step(np.zeros(6), override=arm.expert(), source="expert")
        if done:
            break
    assert arm.success()
    return env.episode.arrays(arm, "success")


def metadata(d, **updates):
    meta = json.loads(str(d["meta"]))
    meta.update(updates)
    d["meta"] = np.array(json.dumps(meta, sort_keys=True))
    return meta["contract"]


def test_full_stream_round_trip(episode, tmp_path):
    d = episode
    path = tmp_path / "episode.npz"
    np.savez_compressed(path, **d)
    meta, restored = data.load(path, data.contract("insert", "sim"))
    assert meta["trace_count"] == len(d["trace_wrench"]) > len(d["wrench"])
    assert len(meta["trace_sha256"]) == 64
    assert np.any(restored["wrench"][:, :3])
    np.testing.assert_array_equal(restored["trace_tau_ext"], d["trace_tau_ext"])
    with pytest.raises(ValueError, match="metadata"):
        data.validate(d, metadata(d, task="extract"))


@pytest.mark.parametrize("truncate", [False, True])
def test_off_frame_change_caught_by_digest(episode, truncate):
    d = episode
    assert d["trace_wrench_ns"][1] not in d["wrench_ns"]
    if truncate:
        for key in d:
            if key.startswith("trace_"):
                d[key] = np.delete(d[key], 1, axis=0)
    else:
        d["trace_tau_ext"][1, 2] += 0.2
    with pytest.raises(ValueError, match="checksum"):
        data.validate(d, data.contract("insert", "sim"))


def test_consistent_frame_edits_cannot_bypass_physics(episode):
    d = episode
    d["trace_wrench"][:] = 0
    d["wrench"][:] = 0
    d["state"] = data.state(d)
    with pytest.raises(ValueError, match="flange"):
        data.validate(d, metadata(d, **data._trace_metadata(d)))


def test_calibrated_flange_with_rotation_bias_and_displaced_tcp(episode):
    d = episode
    # Generate a synthetic raw sensor in a different frame. Independent inverse
    # of the expected transform tests all six components and off-frame peaks.
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", [0.5, -0.2, 0.1]).as_matrix()
    transform[:3, 3] = [0.02, -0.05, 0.14]
    bias = np.array([0.1, 0.2, -0.15, 0.01, 0.02, 0.01])
    arm = dict(flange_T_tcp=transform.tolist(), unloaded_bias=bias.tolist())
    cfg = {"arm": arm}
    key = data.contract("insert", "real", cfg)
    for name in ("trace_", ""):
        w = d[name + "wrench"]
        force = w[:, :3] @ transform[:3, :3].T
        torque = w[:, 3:] @ transform[:3, :3].T + np.cross(transform[:3, 3], force)
        d[name + "raw_wrench"] = np.column_stack((force, torque)) + bias
    d["source"][:] = "human"
    metadata(d, backend="real", reward="operator", contract=key, calibration_record=cfg,
             **data._trace_metadata(d))
    data.validate(d, key)
    d["trace_raw_wrench"][1, 3] += 0.05
    with pytest.raises(ValueError, match="flange"):
        data.validate(d, metadata(d, **data._trace_metadata(d)))


@pytest.mark.parametrize("source", ["hold", "policy"])
def test_override_must_be_explicit(episode, source):
    d = episode
    d["source"][0] = source
    with pytest.raises(ValueError, match="Hold|takeover"):
        data.validate(d, data.contract("insert", "sim"))


@pytest.mark.parametrize("bad", [np.nan, -0.1, 1.3])
def test_classifier_scores_must_be_probabilities(episode, bad):
    d = episode
    key = metadata(d, reward="classifier")
    d["score"][:] = 0.1
    d["score"][-1] = 0.96
    data.validate(d, key)
    d["score"][0] = bad
    with pytest.raises(ValueError, match="score|probability"):
        data.validate(d, key)


def test_action_must_precede_next_measurement(episode):
    d = episode
    d["command_ns"][0] = d["force_request_ns"][1]
    with pytest.raises(ValueError, match="alignment"):
        data.validate(d, data.contract("insert", "sim"))


def test_live_request_cannot_be_synthesized_from_receipt():
    arm = SimArm(seed=5)
    frame = arm.read()
    episode = data.Episode(make_meta("insert", "real", "demo"))
    with pytest.raises(ValueError, match="request timestamp"):
        episode.append_frame(frame, arm.image(), frame["time_ns"], 1)


def test_fault_trace_is_sealed_but_cannot_enter_replay(tmp_path):
    meta = make_meta("insert", "sim", "demo")
    arm = SimArm(seed=2)
    e = data.Episode(meta)
    e.fault(tmp_path, arm, "stopped.npz", "test abort")
    path = tmp_path / "faults" / "stopped.npz"
    with np.load(path, allow_pickle=False) as z:
        record = json.loads(str(z["meta"]))
        assert record["fault"] == "test abort"
        assert record["trace_count"] == 1
        assert record["trace_sha256"] == data._trace_metadata(z)["trace_sha256"]
    with pytest.raises(ValueError, match="faulted"):
        data.load(path, meta["contract"])
