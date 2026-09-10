"""Headless protocol and failure-path checks; no robot or GPU is required."""

import json
import logging
import multiprocessing
import pickle
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import requests
from werkzeug.serving import make_server

from nubelax.env import NubelaXRobotEnv, RobotTransportError
from nubelax.mock_server import MockRobot, create_app

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
logging.getLogger("werkzeug").setLevel(logging.ERROR)


def trainer_worker(port, broadcast_port, ready, stop, result):
    from agentlace.trainer import TrainerConfig, TrainerServer
    from agentlace.data.data_store import QueuedDataStore
    from serl_launcher.utils.stage_runtime import close_trainer_server
    server = TrainerServer(TrainerConfig(port_number=port, broadcast_port=broadcast_port))
    data = QueuedDataStore(128)
    server.register_data_store("actor_env", data)
    server.start(threaded=True)
    ready.set()
    stop.wait(20)
    result.put({"size": len(data), "last_id": server.last_update_id_map["actor_env"]})
    close_trainer_server(server)


class CommunicationTests(unittest.TestCase):
    def test_server_restart_replays_retained_queue(self):
        from agentlace.trainer import TrainerClient, TrainerConfig
        from agentlace.data.data_store import QueuedDataStore
        from serl_launcher.utils.stage_runtime import confirmed_update, close_trainer_client
        reserved = [socket.socket(), socket.socket()]
        for sock in reserved:
            sock.bind(("127.0.0.1", 0))
        port, broadcast = [sock.getsockname()[1] for sock in reserved]
        for sock in reserved:
            sock.close()
        ctx = multiprocessing.get_context("spawn")
        result = ctx.Queue()
        processes = []
        client = None

        def start():
            ready, stop = ctx.Event(), ctx.Event()
            proc = ctx.Process(target=trainer_worker, args=(port, broadcast, ready, stop, result))
            processes.append((proc, stop))
            proc.start()
            self.assertTrue(ready.wait(15))
            return proc, stop

        try:
            proc, stop = start()
            queue = QueuedDataStore(128)
            client = TrainerClient("actor_env", "127.0.0.1",
                                   TrainerConfig(port_number=port, broadcast_port=broadcast),
                                   data_stores={"actor_env": queue}, timeout_ms=100)
            for i in range(4):
                queue.insert({"value": i})
            self.assertTrue(confirmed_update(client))
            self.assertTrue(confirmed_update(client))
            stop.set()
            proc.join(5)
            self.assertEqual(proc.exitcode, 0)
            self.assertEqual(result.get(timeout=2), {"size": 4, "last_id": 3})
            self.assertFalse(confirmed_update(client))
            for i in range(4, 8):
                queue.insert({"value": i})
            proc, stop = start()
            self.assertTrue(confirmed_update(client))
            stop.set()
            proc.join(5)
            self.assertEqual(proc.exitcode, 0)
            self.assertEqual(result.get(timeout=2), {"size": 8, "last_id": 7})
        finally:
            if client:
                close_trainer_client(client)
            for proc, stop in processes:
                stop.set()
                proc.join(3)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(3)
            result.close()


class MockProtocolTests(unittest.TestCase):
    def setUp(self):
        self.robot = MockRobot()
        self.server = make_server("127.0.0.1", 0, create_app(self.robot), threaded=True)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.env = NubelaXRobotEnv(self.url, hz=0)
        self.http = requests.Session()
        self.http.trust_env = False

    def tearDown(self):
        self.env.close()
        self.http.close()
        self.server.shutdown()
        self.thread.join(timeout=3)
        self.server.server_close()

    def test_schema_only_never_connects(self):
        with patch("requests.Session.post", side_effect=AssertionError("Network access")):
            spec = NubelaXRobotEnv(spec_only=True)
            self.assertEqual(spec.action_space.shape, (6,))
            self.assertEqual(spec.observation_space["state"].shape, (1, 19))
            with self.assertRaises(RuntimeError):
                spec.reset()
            spec.close()

    def test_reset_determinism_and_contract(self):
        a, _ = self.env.reset(seed=42)
        b, _ = self.env.reset(seed=42)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertTrue(self.env.observation_space.contains(a))

    def test_a_thousand_transitions_stay_bounded(self):
        self.env.max_episode_steps = 23
        self.env.reset(seed=4)
        boundaries = 0
        rng = np.random.default_rng(13)
        for _ in range(1000):
            obs, _, terminated, truncated, info = self.env.step(
                np.r_[[100, -100, 100], rng.uniform(-100, 100, 3)])
            xyz = obs["state"][0, :3]
            self.assertTrue(np.all(xyz >= self.robot.lower - 1e-7))
            self.assertTrue(np.all(xyz <= self.robot.upper + 1e-7))
            self.assertTrue(np.all(np.abs(info["executed_action"]) <= 1.00001))
            from scipy.spatial.transform import Rotation
            self.assertTrue(np.all(np.abs(Rotation.from_quat(self.robot.pose[3:]).as_rotvec()) <= 0.250001))
            if terminated or truncated:
                boundaries += 1
                self.env.reset()
        self.assertEqual(boundaries, 43)

    def test_time_limit_requires_reset(self):
        self.env.max_episode_steps = 1
        self.env.reset()
        _, reward, term, trunc, info = self.env.step(np.zeros(6))
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(reward, 0)
        self.assertEqual(info["termination_reason"], "time_limit")
        self.assertEqual(self.robot.mode, "paused")
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(6))

    def test_success_and_correction_action(self):
        obs, _ = self.env.reset(seed=8)
        for _ in range(30):
            correction = np.r_[np.clip((self.robot.target - obs["state"][0, :3]) / 0.002, -1, 1), [0.] * 3]
            self.env.set_intervention(correction)
            obs, reward, term, trunc, info = self.env.step(np.ones(6))
            np.testing.assert_allclose(info["intervene_action"], info["executed_action"])
            if term:
                self.assertEqual(reward, 1)
                self.assertFalse(trunc)
                return
        self.fail("Scripted mock correction did not reach target")

    def test_invalid_actions_never_move(self):
        self.env.reset()
        before = self.robot.pose.copy()
        for action in ([0.] * 5, [np.nan] * 6, [np.inf] * 6):
            with self.assertRaises(ValueError):
                self.env.step(action)
        np.testing.assert_array_equal(before, self.robot.pose)

    def test_six_policy_axes_map_to_seven_wire_axes(self):
        self.env.reset(seed=21)
        action = np.array([0.1, -0.2, 0.3, -0.1, 0.2, -0.3], dtype=np.float32)
        with patch.object(self.env._http, "post", wraps=self.env._http.post) as post:
            _, _, _, _, info = self.env.step(action)
        command = post.call_args.kwargs["json"]["action"]
        self.assertEqual(len(command), 7)
        np.testing.assert_array_equal(command[:6], action)
        self.assertEqual(command[6], 0.0)
        self.assertEqual(self.robot.gripper, 0.0)
        np.testing.assert_allclose(info["executed_action"], action, atol=1e-6)
        before = self.robot.pose.copy()
        malformed = dict(action=action.tolist(), session=self.env._session,
                         seq=self.env._seq + 1, deadline_ns=time.time_ns() + 10**9)
        self.assertEqual(self.http.post(self.url + "/step", json=malformed).status_code, 400)
        np.testing.assert_array_equal(before, self.robot.pose)

    def test_duplicate_sequence_rejected(self):
        self.env.reset()
        command = dict(action=[1., 0., 0., 0., 0., 0., 0.], session=self.env._session,
                       seq=1, deadline_ns=time.time_ns() + 10**9)
        self.assertEqual(self.http.post(self.url + "/step", json=command).status_code, 200)
        before = self.robot.pose.copy()
        self.assertEqual(self.http.post(self.url + "/step", json=command).status_code, 409)
        np.testing.assert_array_equal(before, self.robot.pose)

    def test_timeout_invalidates_delayed_motion(self):
        self.env.timeout_s = 0.08
        self.env.reset()
        before = self.robot.pose.copy()
        self.http.post(self.url + "/faults", json={"delay_next_s": 0.3})
        started = time.monotonic()
        with self.assertRaises(RobotTransportError):
            self.env.step(np.ones(6))
        self.assertLess(time.monotonic() - started, 0.5)
        time.sleep(0.35)
        np.testing.assert_array_equal(before, self.robot.pose)
        self.assertNotEqual(self.robot.mode, "running")
        self.env.reset()
        self.env.step(np.zeros(6))

    def test_dropped_response_and_recovery(self):
        self.env.reset()
        self.http.post(self.url + "/faults", json={"drop_next": True})
        with self.assertRaises(RobotTransportError):
            self.env.step(np.ones(6))
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(6))
        self.env.reset()
        self.env.step(np.zeros(6))

    def test_socket_disconnect_and_server_restart(self):
        self.env.reset()
        before = self.robot.pose.copy()
        port = self.server.server_port
        self.server.shutdown()
        self.thread.join(timeout=3)
        self.server.server_close()
        with self.assertRaises(RobotTransportError):
            self.env.step(np.ones(6))
        self.assertEqual(self.env.mode, "disconnected")
        np.testing.assert_array_equal(before, self.robot.pose)
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(6))
        self.server = make_server("127.0.0.1", port, create_app(self.robot), threaded=True)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.env.reset()
        self.env.step(np.zeros(6))

    def test_corrupt_observation_latches_fault(self):
        self.env.reset()
        with patch.object(self.robot, "images", return_value={"wrist_1": "invalid png"}):
            with self.assertRaises(RobotTransportError):
                self.env.step(np.zeros(6))
        self.assertEqual(self.env.mode, "fault")
        self.assertEqual(self.robot.mode, "paused")
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(6))
        self.env.reset()
        self.env.step(np.zeros(6))

    def test_estop_is_latched(self):
        self.env.reset()
        self.http.post(self.url + "/estop", json={})
        with self.assertRaises(RobotTransportError):
            self.env.step(np.ones(6))
        with self.assertRaises(RobotTransportError):
            self.env.reset()
        self.assertEqual(self.robot.mode, "estop")
        self.http.post(self.url + "/clear_fault", json={})
        self.env.reset()

    def test_force_limit_and_watchdog(self):
        self.env.reset()
        before = self.robot.pose.copy()
        self.http.post(self.url + "/faults", json={"force_n": 11.})
        _, reward, term, trunc, info = self.env.step(np.ones(6))
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(reward, 0)
        self.assertEqual(info["termination_reason"], "force_limit")
        np.testing.assert_array_equal(before, self.robot.pose)
        self.http.post(self.url + "/clear_fault", json={})
        self.env.reset()
        self.robot.watchdog_s = 0.01
        time.sleep(0.03)
        state = self.http.get(self.url + "/state").json()
        self.assertEqual(state["mode"], "paused")
        self.assertEqual(state["velocity"], [0.] * 6)

    def test_episode_audit_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.env.log_dir = Path(tmp)
            self.env.reset(seed=3)
            self.env.set_intervention(np.zeros(6))
            self.env.step(np.ones(6))
            self.env.close()
            rows = [json.loads(x) for x in next(Path(tmp).glob("*.jsonl")).read_text().splitlines()]
            self.assertEqual([r["event"] for r in rows], ["reset", "step", "end"])
            self.assertTrue(rows[1]["intervention"])
            self.assertNotEqual(rows[1]["proposed_action"], rows[1]["executed_action"])


class HeadlessStartupTests(unittest.TestCase):
    def test_ram_and_mock_specs_without_hardware(self):
        from experiments.mappings import CONFIG_MAPPING
        with patch("requests.post", side_effect=AssertionError("Robot request")):
            for name in ("ram_insertion", "usb_pickup_insertion", "nubelax_mock"):
                env = CONFIG_MAPPING[name]().get_environment(fake_env=True, classifier=True)
                self.assertGreater(env.observation_space["state"].shape[-1], 0)

    def test_empty_checkpoint_buffer_directory(self):
        from serl_launcher.utils.stage_runtime import last_buffer_step
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(last_buffer_step(tmp), -1)
            Path(tmp, "transitions_99.pkl").touch()
            Path(tmp, "transitions_100.pkl").touch()
            Path(tmp, "transitions_invalid.pkl").touch()
            self.assertEqual(last_buffer_step(tmp), 100)

    def test_interrupted_flush_preserves_bootstrap_and_ends_segment(self):
        from serl_launcher.utils.stage_runtime import flush_transitions
        pending = dict(online=[dict(dones=False, masks=1.0)], demo=[], step=7)
        with tempfile.TemporaryDirectory() as tmp:
            flush_transitions(tmp, pending, interrupted=True)
            with Path(tmp, "buffer/transitions_7.pkl").open("rb") as handle:
                rows = pickle.load(handle)
            self.assertEqual(rows, [dict(dones=True, masks=1.0)])
            self.assertEqual(pending["online"], [])
            self.assertFalse(list(Path(tmp).rglob("*.tmp")))
            flush_transitions(tmp, pending, interrupted=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
