"""Window-local, fail-closed keyboard intervention; no global keyboard hooks."""

import json
from pathlib import Path
import time

import numpy as np


class KeyboardIntervention:
    """Only Shift plus a nonzero motion command counts as a correction.

    Pause/focus loss/reset clear held keys. Resume always requires a fresh key
    press. Events and selected actions share monotonic timestamps and IDs.
    """

    MOTION = {'W': (0, 1), 'S': (0, -1), 'A': (1, 1), 'D': (1, -1),
              'R': (2, 1), 'F': (2, -1), 'I': (3, 1), 'K': (3, -1),
              'J': (4, 1), 'L': (4, -1), 'U': (5, 1), 'O': (5, -1)}

    def __init__(self, log_path=None, amplitude=.2, synthetic=False):
        if not 0 < amplitude <= 1:
            raise ValueError('Keyboard amplitude must be in (0, 1]')
        self.amplitude = amplitude
        self.synthetic = synthetic
        self.keys = set()
        self.focused = True
        self.paused = True
        self.quit = False
        self.reset_requested = False
        self.event_id = 0
        self.segment_id = 0
        self.active = False
        self.log_path = Path(log_path) if log_path else None
        self.log('opened')

    def log(self, event, **fields):
        self.event_id += 1
        row = dict(event_id=self.event_id, event=event, monotonic_ns=time.monotonic_ns(),
                   wall_time=time.time(), synthetic=self.synthetic, **fields)
        if self.log_path:
            with self.log_path.open('a') as stream:
                stream.write(json.dumps(row) + '\n')

    def clear(self, reason):
        self.keys.clear()
        self.end_segment(reason)

    def end_segment(self, reason):
        if self.active:
            self.log('segment_end', segment_id=self.segment_id, reason=reason)
        self.active = False

    def focus(self, focused):
        self.focused = bool(focused)
        if not focused:
            self.paused = True
            self.clear('focus_lost')
        self.log('focus', focused=self.focused, paused=self.paused)

    def key(self, name, pressed, repeat=False):
        if repeat:
            return
        self.log('key', key=name, pressed=bool(pressed))
        if not pressed:
            self.keys.discard(name)
            if not self.motion_active():
                self.end_segment('release')
            return
        if name == 'ESCAPE':
            self.quit = self.paused = True
            self.clear('exit')
        elif self.focused and name == 'SPACE':
            self.paused = not self.paused
            self.clear('pause_toggle')
            self.log('pause', paused=self.paused)
        elif self.focused and name == 'BACKSPACE' and self.paused:
            self.reset_requested = True
            self.clear('reset')
            self.log('reset_requested')
        elif self.focused and not self.paused:
            self.keys.add(name)

    def vector(self):
        action = np.zeros(6, np.int32)
        for key in self.keys:
            if key in self.MOTION:
                axis, sign = self.MOTION[key]
                action[axis] += sign
        return np.clip(action * self.amplitude, -1, 1).astype(np.float32)

    def motion_active(self):
        return (self.focused and not self.paused and not self.quit
                and bool(self.keys & {'LEFT_SHIFT', 'RIGHT_SHIFT'})
                and bool(np.any(self.vector())))

    def sample(self):
        if not self.motion_active():
            self.end_segment('inactive')
            return None
        if not self.active:
            self.segment_id += 1
            self.active = True
            self.log('segment_start', segment_id=self.segment_id)
        action = self.vector()
        self.log('command', segment_id=self.segment_id, action=action.tolist())
        return action

    def audit(self):
        return dict(input_event_id=self.event_id, segment_id=self.segment_id if self.active else None,
                    input_source='synthetic' if self.synthetic else 'glfw_keyboard')


class InterventionWindow:
    """Own GLFW window: real press/release/focus callbacks plus MuJoCo rendering."""

    def __init__(self, physics, controls, title='MuJoCo FR3 | P6 keyboard intervention', video_path=None):
        import glfw
        import mujoco
        self.glfw, self.mj = glfw, mujoco
        self.physics, self.controls = physics, controls
        self.writer = None
        self.frame_count = 0
        self.closed = False
        if not glfw.init():
            raise RuntimeError('GLFW display initialization failed')
        # MuJoCo's offscreen RGB renderer leaves global GLFW hints for an
        # invisible, single-buffered window. Restore normal window defaults.
        glfw.default_window_hints()
        self.window = glfw.create_window(1280, 720, title, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError('GLFW window creation failed')
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        self.scene = mujoco.MjvScene(physics.model, maxgeom=5000)
        self.context = mujoco.MjrContext(physics.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.option = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [.37, 0, .28]
        self.camera.distance = 1.15
        self.camera.azimuth = 135
        self.camera.elevation = -25
        self.close_camera = mujoco.MjvCamera()
        self.close_camera.lookat[:] = physics.config['hole_center']
        self.close_camera.lookat[2] += .007
        self.close_camera.distance = .16
        self.close_camera.azimuth = 80
        self.close_camera.elevation = -12
        names = {getattr(glfw, 'KEY_' + name): name for name in
                 list(controls.MOTION) + ['LEFT_SHIFT', 'RIGHT_SHIFT', 'SPACE', 'ESCAPE', 'BACKSPACE', 'TAB']}

        def key_callback(window, key, scancode, action, mods):
            if key in names:
                controls.key(names[key], action != glfw.RELEASE, action == glfw.REPEAT)

        self._key_callback = key_callback
        self._focus_callback = lambda window, focused: controls.focus(focused)
        self._close_callback = lambda window: controls.key('ESCAPE', True)
        glfw.set_key_callback(self.window, self._key_callback)
        glfw.set_window_focus_callback(self.window, self._focus_callback)
        glfw.set_window_close_callback(self.window, self._close_callback)
        controls.focus(glfw.get_window_attrib(self.window, glfw.FOCUSED))
        if video_path:
            import cv2
            self.writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (1280, 720))
            if not self.writer.isOpened():
                self.close()
                raise RuntimeError('Video encoder unavailable')

    def poll(self):
        self.glfw.poll_events()
        if self.glfw.window_should_close(self.window) and not self.controls.quit:
            self.controls.key('ESCAPE', True)

    def draw(self, status='', record=False, mode=None, instructions=None):
        mj, p, glfw = self.mj, self.physics, self.glfw
        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        if width == 0 or height == 0:
            return
        full = mj.MjrRect(0, 0, width, height)
        mj.mjr_rectangle(full, .10, .12, .15, 1)
        for camera, rect in (
                (self.camera, mj.MjrRect(0, 0, width * 2 // 3, height)),
                (self.close_camera, mj.MjrRect(width * 2 // 3, 0, width // 3, height))):
            mj.mjv_updateScene(p.model, p.data, self.option, None, camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
            mj.mjr_render(rect, self.scene, self.context)
        mode = 'PAUSED' if self.controls.paused else (mode or ('HUMAN' if self.controls.active else 'POLICY'))
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, full,
                       f'{mode} | segments {self.controls.segment_id} | force {np.linalg.norm(p.last_wrench[:3]):.2f} N\n{status}', '', self.context)
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, full,
                       instructions or ('Space pause/resume | HOLD Shift + WASD/RF move | IK/JL/UO rotate\n'
                       'Backspace reset (paused only) | Esc save and exit | focus loss pauses'), '', self.context)
        if record and self.writer:
            import cv2
            pixels = np.empty((height, width, 3), np.uint8)
            mj.mjr_readPixels(pixels, None, full, self.context)
            frame = cv2.resize(np.flipud(pixels), (1280, 720))
            self.writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            self.frame_count += 1
        glfw.swap_buffers(self.window)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.controls.clear('window_close')
        if self.writer:
            self.writer.release()
        self.glfw.make_context_current(self.window)
        self.context.free()
        self.glfw.destroy_window(self.window)
        # Renderers owned by the environment may still hold GLFW contexts.
        # Do not globally glfw.terminate() before they are closed.
