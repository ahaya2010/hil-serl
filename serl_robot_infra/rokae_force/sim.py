"""Headless AR5 contact bench. No SDK, renderer or display required."""

import time
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


_RESET = np.array([1.46, 1.48, -1.62, 1.28, 1.50, 0.09, 0.17])
_AXES = np.diag([1.0, -1.0, -1.0])
_SCALE = np.array([0.002] * 3 + [0.01] * 3)


def _panel():
    # Rectangles in the port plane, specified in mm in fixture coordinates.
    corners, colors = [], []

    def patch(cx, cy, width, height, color):
        outline = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        corners.extend(outline * (width / 2, height / 2) + [cx, cy])
        colors.append(color)

    patch(0, 0, 68, 19, (175, 179, 183))
    for x in (-16, 0, 16):
        patch(x, 0, 14.5, 8, (210, 214, 219))
        patch(x, 0, 12.9, 5.4, (21, 30, 41))
        patch(x, -1.3, 11, 1.6, (33, 78, 152))
    return np.column_stack((corners, np.zeros(len(corners)))), colors


_PANEL, _COLORS = _panel()


class SimArm:
    """Seven joint servos, a rigidly grasped connector and a spring-loaded socket."""

    def __init__(self, seed=0, task="insert", compliant=False, *, monitor_ms=1):
        if task not in ("insert", "extract"):
            raise ValueError(f"Unknown task {task!r}")
        self.task = task
        self.compliant = compliant
        if monitor_ms not in (1, 10):
            raise ValueError("Use 1 ms checks or the historical 10 ms ablation")
        self.monitor_ms = monitor_ms
        self.model = mj.MjModel.from_xml_path(str(Path(__file__).with_name("ar5_contact.xml")))
        self.data = mj.MjData(self.model)
        self._jac = np.empty((6, self.model.nv))
        self._tool = self.model.body("tool").id
        self.reset(seed)

    def open(self):
        pass

    def close(self):
        pass

    def reset(self, seed=None):
        """Randomize the socket relative to the wrist, never teleport while stepping."""
        if seed is not None or not hasattr(self, "_rng"):
            self._rng = np.random.default_rng(seed)
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[:7] = d.ctrl[:] = _RESET
        mj.mj_forward(self.model, d)
        self.start = d.site_xpos[0].copy()
        if self.task == "insert":
            offset = self._rng.uniform(-0.002, 0.002, 2)
            gap = self._rng.uniform(0.003, 0.006)
        else:
            offset = self._rng.uniform(-0.00012, 0.00012, 2)
            gap = -self._rng.uniform(0.0092, 0.0099)
            d.qpos[7:] = 0.0004 + offset[1] * np.array([-1, 1])
        d.mocap_pos[0] = self.start + np.array([*offset, -gap])
        self._brightness = self._rng.uniform(0.9, 1.1)
        self.wrench_log = []
        self.failure_reason = None
        mj.mj_step(self.model, d, nstep=50)
        self._measure()
        self.peak_force = np.linalg.norm(self._wrench[:3])
        self._record()

    @property
    def _rotation(self):
        return self.data.site_xmat[0].reshape(3, 3)

    @property
    def _error(self):
        """Vector from the tip to the mouth in nominal socket axes."""
        return _AXES @ (self.data.mocap_pos[0] - self.data.site_xpos[0])

    def _measure(self):
        d = self.data
        mj.mj_forward(self.model, d)
        if not d.ncon:
            self._wrench = np.zeros(6)
            return
        mj.mj_rnePostConstraint(self.model, d)
        # cfrc_ext reports world torque about the whole tree's COM, then force.
        moment, force = d.cfrc_ext[self._tool].reshape(2, 3)
        origin = d.subtree_com[self.model.body_rootid[self._tool]]
        tip_moment = moment + np.cross(origin - d.site_xpos[0], force)
        self._wrench = np.concatenate((self._rotation.T @ force, self._rotation.T @ tip_moment))

    def _record(self):
        d = self.data
        mj.mj_jacSite(self.model, d, self._jac[:3], self._jac[3:], 0)
        self._stamp = time.monotonic_ns()
        flange = self._wrench.copy()
        flange[3] -= 0.205 * flange[1]
        flange[4] += 0.205 * flange[0]
        self.wrench_log.append((
            self._stamp, flange, self._wrench,
            (d.qfrc_actuator + d.qfrc_gravcomp)[:7], d.qfrc_constraint[:7].copy(),
        ))

    def read(self):
        d = self.data
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = self._rotation, d.site_xpos[0]
        stamp, flange, wrench, tau, tau_ext = self.wrench_log[-1]
        return dict(
            pose=pose,
            velocity=self._jac @ d.qvel,
            wrench=wrench.copy(),
            raw_wrench=flange.copy(),
            q=d.qpos[:7].copy(),
            dq=d.qvel[:7].copy(),
            tau=tau.copy(),
            tau_ext=tau_ext.copy(),
            time_ns=stamp,
            wrench_ns=stamp,
        )

    def command(self, delta):
        """One 100 ms policy interval. Damped IK references start from measured q."""
        delta = np.asarray(delta, dtype=float)
        if delta.shape != (6,) or not np.isfinite(delta).all():
            raise ValueError("Expected six finite Cartesian deltas")
        if self.failed():
            raise RuntimeError("Simulation fault latched, reset required")
        change = np.clip(delta, -_SCALE, _SCALE)
        if self.compliant and np.any(change):
            # Give in the direction of the measured external load, up to 1 mm.
            change[:3] += np.clip(self._wrench[:3] * 0.00018, -0.001, 0.001)
            change[:3] = change[:3].clip(-0.002, 0.002)
        target = (change.reshape(2, 3) @ self._rotation.T).ravel()
        j = self._jac[:, :7]
        dq = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), target)
        d = self.data
        d.ctrl[:] = d.qpos[:7] + dq.clip(-0.035, 0.035)
        for tick in range(self.monitor_ms, 101, self.monitor_ms):
            mj.mj_step(self.model, d, nstep=self.monitor_ms)
            self._measure()
            peak = False
            if d.ncon:
                force = np.linalg.norm(self._wrench[:3])
                if force > self.peak_force:
                    self.peak_force, peak = force, True
                if force > 12.0:
                    self.failure_reason = "force"
                elif np.linalg.norm(self._wrench[3:]) > 1.0:
                    self.failure_reason = "torque"
            if tick % 10 == 0:
                if np.linalg.norm(self._error[:2]) > 0.010 or abs(self._error[2]) > 0.025:
                    self.failure_reason = self.failure_reason or "workspace"
            # Keep regular samples and any intervening new peak or stop sample.
            if tick % 10 == 0 or peak or self.failed():
                self._record()
            if self.failed():
                break

    def failed(self):
        return self.failure_reason is not None

    def success(self):
        if self.failed():
            return False
        x, y, gap = self._error
        if self.task == "extract":
            return gap >= 0.004
        return gap <= -0.009 and max(abs(x), abs(y)) < 0.00045

    def expert(self):
        """Privileged geometric supervisor used only for simulated HIL and demos."""
        x, y, gap = self._error
        if self.task == "extract":
            dz = -0.002
        elif max(abs(x), abs(y)) > 0.00025:
            dz = min(0.001, gap - 0.001)
        else:
            dz = min(0.002, gap + 0.010)
        xyz = self._rotation.T @ _AXES @ np.array([x, y, dz])
        rot = Rotation.from_matrix(self._rotation.T @ _AXES).as_rotvec()
        return (np.concatenate((xyz, rot)) / _SCALE).clip(-1, 1).astype(np.float32)

    def image(self):
        """Fast schematic wrist projection, RGB. No reward or contact annotations."""
        # Oblique wrist camera. The panel translates, rotates and changes scale.
        # The exposed metal shaft shortens as the plug disappears into the port.
        fixture = (_PANEL + self._error * 1000) @ _AXES @ self._rotation
        x, y, z = fixture.T
        scale = 64 / (64 + z)
        xy = np.column_stack((64 + 3.3 * x * scale, 53 + (2.75 * y - 2 * z) * scale))
        quads = np.rint(xy * 16).astype(np.int32).reshape(-1, 4, 2)
        img = np.full((128, 128, 3), (71, 78, 85), dtype=np.uint8)
        for quad, color in zip(quads, _COLORS):
            cv2.fillConvexPoly(img, quad, color, lineType=cv2.LINE_AA, shift=4)
        tip = 53 + round(2.45 * np.clip(-self._error[2] * 1000, 0, 10))
        cv2.rectangle(img, (45, tip), (83, 79), (191, 187, 173), -1)
        cv2.rectangle(img, (45, tip), (83, 79), (95, 95, 90), 1)
        cv2.rectangle(img, (39, 80), (89, 127), (41, 44, 51), -1)
        return cv2.convertScaleAbs(img, alpha=self._brightness)
