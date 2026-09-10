"""Local-only, discrete kinematic mock. This server never controls hardware."""

import argparse
import base64
import threading
import time
import uuid

import cv2
from flask import Flask, jsonify, request
import numpy as np
from scipy.spatial.transform import Rotation


class MockRobot:
    """Serialize state changes; invalidate queued commands on reset and pause."""

    lower = np.array([-0.05, -0.05, 0.0])
    upper = np.array([0.05, 0.05, 0.1])
    scale = np.array([0.002] * 3 + [0.02] * 3 + [0.1])
    target = np.array([0.0, 0.0, 0.02])

    def __init__(self, watchdog_s=2.0):
        self.lock = threading.RLock()
        self.watchdog_s = watchdog_s
        self.mode = "ready"
        self.pose = np.array([0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 1.0])
        self.velocity = np.zeros(6)
        self.gripper = 0.0
        self.force = np.zeros(3)
        self.session = ""
        self.seq = 0
        self.last_command = time.monotonic()
        self.faults = {"delay_next_s": 0.0, "drop_next": False, "force_n": 0.0}

    def _pause(self, mode="paused"):
        self.mode = mode
        self.velocity[:] = 0
        self.session = uuid.uuid4().hex

    def snapshot(self):
        if self.mode == "running" and time.monotonic() - self.last_command > self.watchdog_s:
            self._pause()
        return dict(protocol="nubelax-mock-v1", backend="mock", mode=self.mode,
                    session=self.session, seq=self.seq, timestamp_ns=time.time_ns(),
                    pose=self.pose.tolist(), velocity=self.velocity.tolist(),
                    force=self.force.tolist(), torque=[0.0] * 3, gripper=self.gripper)

    def images(self):
        # Synthetic diagnostic pixels, not rendered physics or real camera data.
        image = np.zeros((128, 128, 3), np.uint8)
        image[:] = (24, 40, 32)
        center = tuple(np.clip((self.pose[:2] * 900 + 64).astype(int), 0, 127))
        cv2.circle(image, (64, 64), 8, (70, 170, 210), 2)
        cv2.circle(image, center, 4, (200, 220, 80), -1)
        cv2.rectangle(image, (3, 120), (int(3 + self.pose[2] * 900), 124), (180, 90, 70), -1)
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("PNG encoding failed")
        value = base64.b64encode(encoded).decode("ascii")
        return {"wrist_1": value, "wrist_2": value}

    def observation(self, **extra):
        return {**self.snapshot(), "images": self.images(), **extra}


def create_app(robot=None):
    robot = robot or MockRobot()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16384

    @app.errorhandler(ValueError)
    @app.errorhandler(TypeError)
    @app.errorhandler(KeyError)
    def bad_request(error):
        return jsonify(error=str(error)), 400

    @app.get("/state")
    def state():
        with robot.lock:
            return jsonify(robot.snapshot())

    @app.post("/reset")
    def reset():
        seed = request.get_json()["seed"]
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        with robot.lock:
            if robot.mode == "estop":
                return jsonify(error="Clear estop explicitly before reset"), 409
            rng = np.random.default_rng(seed)
            robot.pose = np.r_[rng.uniform(-0.015, 0.015, 2), 0.06, 0., 0., 0., 1.]
            robot.velocity[:] = 0
            robot.force[:] = 0
            robot.gripper = 0.0
            robot.seq = 0
            robot.session = uuid.uuid4().hex
            robot.mode = "running"
            robot.last_command = time.monotonic()
            return jsonify(robot.observation())

    @app.post("/step")
    def step():
        data = request.get_json()
        action = np.asarray(data["action"], dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("action must contain seven finite numbers")
        deadline = float(data["deadline_ns"])
        if not np.isfinite(deadline):
            raise ValueError("deadline must be finite")
        with robot.lock:
            delay = robot.faults["delay_next_s"]
            drop = robot.faults["drop_next"]
            robot.faults.update(delay_next_s=0.0, drop_next=False)
        time.sleep(delay)
        with robot.lock:
            robot.snapshot()
            if drop:
                robot._pause("fault")
                return jsonify(error="Injected unavailable response"), 503
            if (robot.mode != "running" or data["session"] != robot.session
                    or data["seq"] != robot.seq + 1 or time.time_ns() > deadline):
                return jsonify(error="Inactive, stale, duplicate or expired command"), 409
            if abs(robot.faults["force_n"]) > 10.0:
                robot.force[2] = robot.faults["force_n"]
                robot._pause("fault")
                return jsonify(robot.observation(terminated=True, reward=0.0,
                                                executed_action=[0.0] * 7,
                                                reason="force_limit"))
            clipped = np.clip(action, -1.0, 1.0)
            old_pose = robot.pose.copy()
            new_xyz = np.clip(old_pose[:3] + clipped[:3] * robot.scale[:3],
                              robot.lower, robot.upper)
            new_rot = Rotation.from_rotvec(clipped[3:6] * robot.scale[3:6]) * Rotation.from_quat(old_pose[3:])
            # Hold rotation at the limit; component clipping can amplify delta actions.
            limited_rot = (new_rot if np.all(np.abs(new_rot.as_rotvec()) <= 0.25)
                           else Rotation.from_quat(old_pose[3:]))
            old_gripper = robot.gripper
            robot.gripper = float(np.clip(old_gripper + clipped[6] * robot.scale[6], -1, 1))
            delta_rot = (limited_rot * Rotation.from_quat(old_pose[3:]).inv()).as_rotvec()
            executed = np.r_[(new_xyz - old_pose[:3]) / robot.scale[:3],
                             delta_rot / robot.scale[3:6],
                             (robot.gripper - old_gripper) / robot.scale[6]]
            robot.pose = np.r_[new_xyz, limited_rot.as_quat()]
            robot.velocity = np.r_[new_xyz - old_pose[:3], delta_rot] / 0.05
            robot.seq += 1
            robot.last_command = time.monotonic()
            success = (np.linalg.norm(new_xyz - robot.target) < 0.003
                       and np.linalg.norm(limited_rot.as_rotvec()) < 0.05)
            if success:
                robot._pause()
            return jsonify(robot.observation(terminated=bool(success), reward=float(success),
                                            executed_action=executed.tolist(),
                                            reason="success" if success else "running"))

    @app.post("/pause")
    @app.post("/estop")
    def pause():
        with robot.lock:
            mode = "estop" if request.path == "/estop" or robot.mode == "estop" else "paused"
            robot._pause(mode)
            return jsonify(robot.snapshot())

    @app.post("/clear_fault")
    def clear_fault():
        with robot.lock:
            robot._pause("ready")
            robot.faults["force_n"] = 0.0
            return jsonify(robot.snapshot())

    @app.post("/faults")
    def faults():
        data = request.get_json()
        if set(data) - set(robot.faults):
            raise ValueError("Unknown fault injection key")
        if "delay_next_s" in data and not 0 <= float(data["delay_next_s"]) <= 2:
            raise ValueError("delay_next_s must be in [0, 2]")
        if "force_n" in data and not np.isfinite(float(data["force_n"])):
            raise ValueError("force_n must be finite")
        if "drop_next" in data and not isinstance(data["drop_next"], bool):
            raise ValueError("drop_next must be boolean")
        for key in ("delay_next_s", "force_n"):
            if key in data:
                data[key] = float(data[key])
        with robot.lock:
            robot.faults.update(data)
            return jsonify(robot.faults)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5100)
    args = parser.parse_args()
    create_app().run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
