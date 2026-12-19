"""Wrist RGB observation and local SpaceMouse takeover. No robot SDK imports."""

import argparse
import os
import threading
import time

import numpy as np

WINDOW = "AR5 - left wrist"
FRAME_NS = 120_000_000
ACTIVE_NS = 150_000_000
CROP = (240, 70, 432, 262)
ISP = {"brightness": 20, "gamma": 450}


def axes_action(axes):
    """Apply the previous workstation's continuous dead zone in ROS axes."""
    values = np.asarray(axes, dtype=np.float32)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("SpaceMouse supplied invalid axes")
    return np.sign(values) * np.clip((np.abs(values) - 0.08) / 0.92, 0, 1)


class Operator:
    """Own a D405, a SpaceMouse and a foreground HighGUI window for one trial."""

    def __init__(self, task="insert", diagnostic=False):
        if task not in ("insert", "extract"):
            raise ValueError("Expected insert or extract")
        self.task = task
        self.diagnostic = diagnostic
        self.holding = True
        self.wrench = self.offset_mm = None
        self.policy_enabled = True
        self._mouse = self._pipeline = self._frame = self._failure = None
        self._threads = []
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._window = False
        self._shown = False
        self._consumed = -1
        # Single HID writer publishes an immutable snapshot. A short motion
        # between policy polls must latch takeover even if already recentered.
        self._motion = (np.zeros(6, np.float32), 0, 0)
        self._released = 0

    def open(self):
        import cv2
        import pyrealsense2 as rs
        import pyspacemouse

        serial = os.environ["LUOSHI_D405_LEFT_SERIAL"].strip()
        if not serial:
            raise ValueError("Set LUOSHI_D405_LEFT_SERIAL to the left D405")
        if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            raise RuntimeError("A local operator display is required")
        try:
            options = dict(axis_convention=pyspacemouse.AxisConvention.ROS,
                           dof_callback=self._on_motion, nonblocking=True)
            path = os.getenv("LUOSHI_SPACEMOUSE_PATH")
            self._mouse = (pyspacemouse.open_by_path(path, **options)
                           if path else pyspacemouse.open(**options))
            if self._mouse is None:
                raise RuntimeError("Cannot open SpaceMouse")
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            pipeline = rs.pipeline()
            profile = pipeline.start(config)
            self._pipeline = pipeline
            device = profile.get_device()
            if ("D405" not in device.get_info(rs.camera_info.name)
                    or device.get_info(rs.camera_info.serial_number) != serial):
                raise RuntimeError("Unexpected wrist camera identity")
            sensor = device.first_depth_sensor()
            self.settings = {}
            for name, target in ISP.items():
                option = getattr(rs.option, name)
                if not self.diagnostic:
                    sensor.set_option(option, target)
                self.settings[name] = sensor.get_option(option)
                if not self.diagnostic and not np.isclose(self.settings[name], target):
                    raise RuntimeError(f"Wrist camera {name} readback mismatch")
            for worker in (self._capture, self._read_hid):
                thread = threading.Thread(target=self._guard, args=(worker,), daemon=True)
                thread.start()
                self._threads.append(thread)
            if not self._ready.wait(3):
                raise TimeoutError("D405 did not start")
            self._check()
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            self._window = True
            if not self.diagnostic:
                self._check_operator()
        except BaseException:
            self.close()
            raise

    def _guard(self, worker):
        try:
            worker()
        except Exception as exc:
            if not self._stop.is_set():
                self._failure = exc
                self._stop.set()
                self._ready.set()

    def _check(self):
        if self._failure is not None:
            raise RuntimeError("D405 or SpaceMouse worker failed") from self._failure
        if self._stop.is_set():
            raise RuntimeError("Operator closed")

    def _capture(self):
        import cv2

        x0, y0, x1, y1 = CROP
        while not self._stop.is_set():
            frames = self._pipeline.wait_for_frames(1000)
            stamp = time.monotonic_ns()
            color = frames.get_color_frame()
            if not color:
                raise RuntimeError("Missing D405 color")
            number = int(color.get_frame_number())
            if self._frame is not None and number <= self._frame[2]:
                raise RuntimeError("D405 frame number stalled or reset")
            raw = np.asanyarray(color.get_data())
            if raw.shape != (480, 640, 3) or raw.dtype != np.uint8:
                raise RuntimeError("D405 must produce RGB8 640x480")
            rgb = cv2.resize(raw[y0:y1, x0:x1], (128, 128), interpolation=cv2.INTER_AREA)
            self._frame = (rgb, stamp, number)
            self._ready.set()

    def image(self):
        """Return a new crop, host receipt (monotonic ns) and device frame ID."""
        deadline = time.monotonic_ns() + FRAME_NS
        while True:
            self._check()
            rgb, stamp, number = self._frame
            now = time.monotonic_ns()
            if not 0 <= now - stamp <= FRAME_NS or now > deadline:
                raise TimeoutError("Stale or frozen D405 frame")
            if number > self._consumed:
                self._consumed = number
                return rgb, stamp, number
            self._stop.wait(0.001)

    def _on_motion(self, state):
        axes = axes_action([state.x, state.y, state.z, state.roll, state.pitch, state.yaw])
        previous, _, gesture = self._motion
        if np.any(axes) and not np.any(previous):
            gesture += 1
        self._motion = (axes, time.monotonic_ns(), gesture)

    def _checked_motion(self):
        axes, stamp, gesture = self._motion
        if np.any(axes) and time.monotonic_ns() - stamp > ACTIVE_NS:
            raise TimeoutError("SpaceMouse lost active input")
        return axes, gesture

    def _read_hid(self):
        while not self._stop.is_set():
            # read() can return the cached nonzero state even with no HID data.
            # Only the real DOF callback above is allowed to refresh the clock.
            self._checked_motion()
            for _ in range(4):
                self._mouse.read()
            self._stop.wait(0.001)

    def _draw(self, rgb, status, axes):
        import cv2

        if self._shown and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "x"
        panel = np.zeros((644, 640, 3), dtype=np.uint8)
        panel[:384, 128:512] = cv2.resize(rgb[:, :, ::-1], (384, 384),
                                         interpolation=cv2.INTER_NEAREST)
        instructions = [
            f"{self.task.upper()}   {status}",
            "TCP   " + " ".join(f"{v:+.2f}" for v in axes),
            "SPACE hold/manual   R policy (center first)" if self.policy_enabled
            else "SPACE hold/manual   R disabled - manual only",
            "Y success   F failure   X abort",
        ]
        if self.wrench is not None:
            instructions.append("TCP N / Nm  " + " ".join(f"{v:+.2f}" for v in self.wrench))
        if self.offset_mm is not None:
            instructions.append("XYZ from seat (mm)  " + " ".join(f"{v:+.2f}" for v in self.offset_mm))
        for i, text in enumerate(instructions):
            cv2.putText(panel, text, (12, 418 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (110, 235, 255) if i == 0 else (235, 235, 235), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, panel)
        self._shown = True
        key = cv2.waitKey(1) & 255
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "x"
        return chr(key).lower() if chr(key).lower() in "syfx r" else ""

    def _check_operator(self):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            rgb, _, _ = self.image()
            axes, gesture = self._checked_motion()
            centered = gesture and not np.any(axes)
            label = "READY - S to arm in HOLD" if centered else "Move mouse, then center it"
            key = self._draw(rgb, label, axes)
            if key == "x":
                raise InterruptedError("Operator cancelled startup")
            if key == "s" and centered:
                self._released = gesture
                return
        raise TimeoutError("SpaceMouse movement, neutral and S required before arming")

    def poll(self, rgb):
        """Return (manual action or None, key). Only deliberate R resumes policy."""
        self._check()
        axes, gesture = self._checked_motion()
        status = "HOLD" if self.holding else "MANUAL" if gesture != self._released else "POLICY"
        key = self._draw(rgb, "DIAGNOSTIC" if self.diagnostic else status, axes)
        self._check()
        axes, gesture = self._checked_motion()
        if key in ("y", "f", "x"):
            self.holding = True
        elif key == " ":
            if self.holding and not np.any(axes):
                self.holding = False
                self._released = -1
            else:
                self.holding = True
        elif key == "r":
            self.holding = not self.policy_enabled or bool(np.any(axes))
            if not self.holding:
                self._released = gesture
        if self.holding:
            action = np.zeros(6, np.float32)
        elif gesture != self._released:
            action = axes.copy()
        else:
            action = None
        return action, "" if key == "s" else key

    def close(self):
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=1.2)
        mouse, self._mouse = self._mouse, None
        pipeline, self._pipeline = self._pipeline, None
        try:
            if mouse is not None:
                mouse.close()
        finally:
            try:
                if pipeline is not None:
                    pipeline.stop()
            finally:
                if self._window:
                    import cv2
                    self._window = False
                    try:
                        cv2.destroyWindow(WINDOW)
                    except cv2.error:
                        pass  # The operator may have already closed this window.


def check_libraries():
    """Resolve lazy native HID symbols without enumerating devices."""
    import cv2
    import pyrealsense2 as rs
    import pyspacemouse
    from easyhid.easyhid import hidapi

    for name in ("hid_enumerate", "hid_open_path", "hid_read", "hid_close"):
        if getattr(hidapi, name, None) is None:
            raise RuntimeError("Install libhidapi-hidraw or set LD_LIBRARY_PATH before Python")
    if "NONE" in next(line for line in cv2.getBuildInformation().splitlines() if "GUI:" in line):
        raise RuntimeError("Use a desktop build of OpenCV")
    print(f"OpenCV {cv2.__version__}, SpaceMouse {pyspacemouse.__version__} "
          f"{pyspacemouse.AxisConvention.ROS}, D405 {rs.format.rgb8}, HID symbols ready")


def main():
    """Preview local input without opening a robot or changing camera settings."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--check-libs", action="store_true",
                        help="check dependencies only, without opening devices")
    args = parser.parse_args()
    if args.check_libs:
        check_libraries()
        return
    io = Operator(diagnostic=True)
    try:
        io.open()
        print(f"Read-only ISP {io.settings}, training profile {ISP}", flush=True)
        start = time.monotonic()
        count = 0
        gestures = 0
        while time.monotonic() - start < args.seconds:
            rgb, stamp, number = io.image()
            _, key = io.poll(rgb)
            count += 1
            _, gestures = io._checked_motion()
            if count % 30 == 1:
                age = (time.monotonic_ns() - stamp) / 1e6
                print(f"frame={number} host_age_ms={age:.1f} gestures={gestures}", flush=True)
            if key == "x":
                break
        if count < 2 or not gestures or np.any(io._checked_motion()[0]):
            raise SystemExit("Incomplete check: move and recenter the SpaceMouse")
        if io.settings != ISP:
            print("Current ISP differs. Live capture applies and verifies training profile.")
        print(f"Input check passed: {count} RGB crops; no robot connection.")
    finally:
        io.close()


if __name__ == "__main__":
    main()
