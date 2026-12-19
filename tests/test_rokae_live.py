"""Exercise the real-domain actor and telemetry journal with no devices or sleeps."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from rokae_force import data, env, hardware, operator_io, rollout


@pytest.mark.parametrize("input_fault", [False, True])
def test_takeover_during_inference_preempts_dispatch(tmp_path, monkeypatch, input_fault):
    now = 1_000_000_000

    def sleep(seconds):
        nonlocal now
        now += round(seconds * 1e9)

    clock = SimpleNamespace(monotonic_ns=lambda: now, sleep=sleep)
    monkeypatch.setattr(env, "time", clock)
    monkeypatch.setattr(operator_io, "time", clock)
    cfg = dict(base_T_seated=np.eye(4).tolist(), arm=dict(
        flange_T_tcp=np.eye(4).tolist(), unloaded_bias=[0] * 6,
        max_force_n=10, max_torque_nm=1,
    ))
    commands, closed = [], []

    class Arm:
        def __init__(self, config):
            assert config["task"] == "insert"
            self.wrench_log, self.wrench_requested_ns = [], []

        def sample(self, stamp):
            load = np.array([0.0, 0, -0.1 * len(self.wrench_log), 0, 0, 0])
            self.wrench_log.append((stamp, load, load, np.ones(7), np.zeros(7)))
            self.wrench_requested_ns.append(stamp - 500_000)

        def open(self):
            # The mode switch can take longer than one active sensing interval.
            self.sample(now - 150_000_000)
            self.sample(now - 1_000_000)

        def command(self, delta):
            commands.append(delta)
            for i in range(1, 6):
                self.sample(now + 20_000_000 * i - 1_000_000)

        def read(self):
            stamp, raw, load, tau, ext = self.wrench_log[-1]
            pose = np.eye(4)
            pose[2, 3] = -0.016 + sum(delta[2] for delta in commands)
            return dict(time_ns=now, wrench_ns=stamp, force_request_ns=self.wrench_requested_ns[-1],
                        pose=pose, velocity=np.zeros(6), raw_wrench=raw, wrench=load,
                        tau=tau, tau_ext=ext, q=np.zeros(7), dq=np.zeros(7))

        def close(self):
            closed.append("arm")

    class Operator(operator_io.Operator):
        def open(self):
            pass

        def image(self):
            return np.zeros((128, 128, 3), np.uint8), now, len(commands)

        def _draw(self, *args):
            return "r" if len(commands) == 1 else ""

        def close(self):
            closed.append("operator")

    operator = Operator()
    monkeypatch.setattr(hardware, "Arm", Arm)
    monkeypatch.setattr(operator_io, "Operator", lambda task: operator)

    def policy(obs, rng, deterministic):
        if len(commands) == 2:
            if input_fault:
                operator._failure = OSError("fake HID disconnect")
            else:
                operator._on_motion(SimpleNamespace(x=0, y=0, z=-1, roll=0, pitch=0, yaw=0))
        return np.array([0, 0, 0.5, 0, 0, 0], np.float32)

    def classifier(rgb):
        return 0.1

    policy.digest, classifier.digest = "1" * 64, "2" * 64
    args = (tmp_path, "insert", "online", cfg, policy, classifier, 50)
    expected = data.contract("insert", "real", cfg)
    if input_fault:
        with pytest.raises(RuntimeError, match="worker failed"):
            rollout.live(*args, horizon=3)
        assert len(commands) == 2 and not (tmp_path / "online").exists()
        path, = (tmp_path / "faults").glob("*.npz")
        with np.load(path, allow_pickle=False) as z:
            assert json.loads(str(z["meta"]))["trace_sha256"] == data._trace_metadata(z)["trace_sha256"]
        with pytest.raises(ValueError, match="faulted"):
            data.load(path, expected)
    else:
        result = rollout.live(*args, horizon=3)
        meta, d = data.load(result["path"], expected)
        assert meta["trace_count"] == 17 and len(d["wrench"]) == 4
        assert d["source"].tolist() == ["hold", "policy", "human"]
        np.testing.assert_allclose(d["proposed"][:, 2], [0.5, 0.5, 0.5])
        np.testing.assert_allclose(d["actions"][:, 2], [0, 0.5, -1])
        np.testing.assert_allclose(commands, d["actions"] * data.LIVE_SCALE)
        np.testing.assert_allclose(d["state"][:, -6:] * data.STATE_SCALE[-6:], d["wrench"])
    assert closed == ["arm", "operator"]
