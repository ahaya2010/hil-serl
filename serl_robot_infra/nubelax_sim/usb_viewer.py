"""USB policy viewer with the exact two default policy observations."""

import numpy as np

from .intervention import InterventionWindow


class USBPolicyWindow(InterventionWindow):
    def scene_views(self, width, height, strip):
        return [(self.camera, self.mj.MjrRect(0, strip, width * 2 // 3, height-strip), ''),
                (self.close_camera, self.mj.MjrRect(width * 2 // 3, strip, width // 3, height-strip), '')]

    def footer_lines(self, finished):
        return ('BC: two RGB images + robot state -> action',
                'Video saved | Esc closes window' if finished else 'Space pause / resume | Esc save and exit',
                'Insertion: learned policy | Withdrawal: position control',
                'Preheld USB-A | default simulation cameras')

    def draw_observations(self, observations, status, record=False, snapshot_path=None):
        import cv2

        mj, glfw, p = self.mj, self.glfw, self.physics
        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        if width < 320 or height < 240:
            return
        full = mj.MjrRect(0, 0, width, height)
        mj.mjr_rectangle(full, .045, .06, .08, 1)
        scalable = getattr(self, 'scalable_panel', False)
        strip = min(round(210*width/1280) if scalable else 210, height // 3)
        for camera, rect, label in self.scene_views(width, height, strip):
            mj.mjv_updateScene(p.model, p.data, self.option, None, camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
            if hasattr(self, 'decorate_scene'):
                self.decorate_scene()
            mj.mjr_render(rect, self.scene, self.context)
            if label:
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPRIGHT,
                               rect, label, '', self.context)
        finished = getattr(self, 'finished', False)
        state = getattr(self, 'view_state', 'FINISHED' if finished else 'PAUSED' if self.controls.paused else 'USB POLICY')
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, full,
                       f'{state}\n{status}', '', self.context)
        # Upload one complete strip, keeping image panels and labels together.
        panel_height, panel_width = (210, 1280) if scalable else (strip, width)
        panel = np.full((panel_height, panel_width, 3), [12, 17, 24], np.uint8)
        side = max(1, min(panel_height - 44, panel_width // 4 - 20))
        for index, key in enumerate(('wrist_1', 'wrist_2')):
            left = 18 + index * (side + 28)
            panel[34:34+side, left:left+side] = cv2.resize(
                observations[key][0], (side, side), interpolation=cv2.INTER_NEAREST)
            cv2.putText(panel, key + ' | RGB 128x128', (left, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (195, 210, 230), 1, cv2.LINE_AA)
        for index, line in enumerate(self.footer_lines(finished)):
            cv2.putText(panel, line, (2 * side + 85, 38 + 35 * index),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (225, 235, 250), 1, cv2.LINE_AA)
        if hasattr(self, 'draw_control_panel'):
            self.draw_control_panel(panel)
        if scalable:
            panel = cv2.resize(panel, (width, strip), interpolation=cv2.INTER_LINEAR)
        mj.mjr_drawPixels(np.ascontiguousarray(np.flipud(panel)).ravel(), None,
                          mj.MjrRect(0, 0, width, strip), self.context)
        if (record and self.writer) or snapshot_path:
            pixels = np.empty((height, width, 3), np.uint8)
            mj.mjr_readPixels(pixels, None, full, self.context)
            pixels = cv2.resize(np.flipud(pixels), (1280, 720))
            bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            if record and self.writer:
                self.writer.write(bgr)
                self.frame_count += 1
            if snapshot_path:
                cv2.imwrite(str(snapshot_path), bgr)
        glfw.swap_buffers(self.window)


class DualUSBWindow(USBPolicyWindow):
    def __init__(self, physics, controls, **kwargs):
        super().__init__(physics, controls, **kwargs)
        self.close_camera.distance = .19
        self.close_camera.azimuth = -65
        self.close_camera.elevation = -25
        self.b_camera = self.mj.MjvCamera()
        self.b_camera.lookat[:] = physics.config['additional_usb_sockets'][0]['position']
        self.b_camera.distance = .19
        self.b_camera.azimuth = 160
        self.b_camera.elevation = -18
        self.controller_label = 'BC INSERTION'
        self.background_playback = False
        self.rounds = 20

    def scene_views(self, width, height, strip):
        right, panel = width * 2 // 3, (height-strip) // 2
        return [(self.camera, self.mj.MjrRect(0, strip, right, height-strip), ''),
                (self.close_camera, self.mj.MjrRect(right, strip+panel, width-right, height-strip-panel), 'A | vertical'),
                (self.b_camera, self.mj.MjrRect(right, strip, width-right, panel), 'B | horizontal')]

    def footer_lines(self, finished):
        return (self.controller_label + ' | default RGB + robot state',
                'Video saved | Esc closes window' if finished else 'Space pause/resume | Esc stop and save',
                f'A insert -> withdraw -> B insert -> withdraw | {self.rounds} rounds',
                'Transfer / withdrawal: pose feedback' + (' | auto playback' if self.background_playback else ''))


class USBOnlineWindow(DualUSBWindow):
    """Keyboard training window; scene views are distinct from policy cameras."""

    def __init__(self, env, controls, **kwargs):
        super().__init__(env.physics, controls, title='USB online SAC | A / B | real keyboard correction', **kwargs)
        self.env = env
        self.synthetic = controls.synthetic
        self.port_segments = {'A': set(), 'B': set()}
        self.last_outcome = 'none'
        # Keep captured labels and policy RGB readable on large desktops too.
        self.glfw.set_window_size_limits(self.window, 1280, 720, 1280, 720)

    def footer_lines(self, finished):
        port = self.env.active_port
        command = 'Shift+F insert / Shift+R retract' if port == 'A' else 'Shift+A insert / Shift+D retract'
        return (f'TARGET {port} | {command}',
                'HOLD Shift + W/S X, A/D Y, R/F Z | I/K J/L U/O rotate',
                'Space pause/resume | paused Backspace reset | Esc save',
                'SAC online learning | ' + ('SYNTHETIC TEST' if self.synthetic else 'REAL keyboard input'))

    def draw(self, status, record=False, mode=None, instructions=None):
        if record and self.controls.active:
            self.port_segments[self.env.active_port].add(self.controls.segment_id)
        if record and self.env.last_reason != 'running':
            self.last_outcome = self.env.active_port + ': ' + self.env.last_reason
        state = 'PAUSED' if self.controls.paused else ('HUMAN' if self.controls.active else 'SAC POLICY')
        counts = f'A {len(self.port_segments["A"])} / B {len(self.port_segments["B"])}'
        geometry = self.env.geometry()
        label = (f'{state} | target {self.env.active_port} | segments {self.controls.segment_id}/20 | {counts}\n'
                 f'{status}\nDepth {geometry["depth_m"]*1000:.1f} mm | offset {geometry["lateral_m"]*1000:.2f} mm'
                 f' | last {self.last_outcome}')
        self.draw_observations(self.physics._observation(), label, record=record)


class USBMouseWindow(USBOnlineWindow):
    def __init__(self, env, controls, **kwargs):
        super().__init__(env, controls, **kwargs)
        self.scalable_panel = True
        self.glfw.set_window_size_limits(self.window, 1280, 720, self.glfw.DONT_CARE, self.glfw.DONT_CARE)
        self.glfw.set_window_size(self.window, 1920, 1080)
        title = 'USB mouse targets | drag, release, follow'
        self.glfw.set_window_title(self.window, title + (' | SYNTHETIC TEST' if controls.synthetic else ''))
        self.drag_widget = None
        self._mouse_callback = self.mouse_button
        self._cursor_callback = self.mouse_move
        self.glfw.set_mouse_button_callback(self.window, self._mouse_callback)
        self.glfw.set_cursor_pos_callback(self.window, self._cursor_callback)

    def footer_lines(self, finished):
        return ()

    def panel_cursor(self, x, y):
        width, height = self.glfw.get_framebuffer_size(self.window)
        ww, wh = self.glfw.get_window_size(self.window)
        strip = min(round(210*width/1280), height//3)
        return x*1280/max(ww, 1), (y*height/max(wh, 1) - (height-strip))*210/max(strip, 1)

    def mouse_button(self, window, button, action, mods):
        glfw, c = self.glfw, self.controls
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        x, y = self.panel_cursor(*glfw.get_cursor_pos(window))
        if action == glfw.RELEASE:
            if self.drag_widget:
                c.end_drag()
            self.drag_widget = None
            return
        if 3 <= y <= 29 and 420 <= x <= 585:
            c.toggle_precision()
            return
        if 35 <= y <= 185 and 420 <= x <= 570:
            self.drag_widget = 'align'
        elif 30 <= y <= 190 and 605 <= x <= 690:
            self.drag_widget = 'depth'
        elif 107 <= y <= 143:
            if 715 <= x <= 865:
                c.log('mouse_button', button='run_pause')
                c.key('SPACE', True)
            elif 875 <= x <= 1025:
                c.log('mouse_button', button='reset')
                if not c.paused:
                    c.key('SPACE', True)
                c.key('BACKSPACE', True)
            elif 1035 <= x <= 1245:
                c.log('mouse_button', button='mode')
                c.key('TAB', True)
            return
        else:
            return
        if c.begin_drag():
            self.set_cursor_target(x, y)
        else:
            self.drag_widget = None

    def mouse_move(self, window, x, y):
        if self.drag_widget:
            self.set_cursor_target(*self.panel_cursor(x, y))

    def set_cursor_target(self, x, y):
        local = self.controls.local_target.copy()
        if self.drag_widget == 'align':
            local[:2] = self.controls.xy_center + np.array([(x-495)/75, (110-y)/75])*self.controls.xy_half_range
        else:
            low, high = self.controls.depth_range
            local[2] = -(low + np.clip((y-35)/150, 0, 1)*(high-low))
        self.controls.drag_target(local)

    def decorate_scene(self):
        if self.scene.ngeom >= self.scene.maxgeom:
            return
        c = self.controls
        tip = c.target_position + c.target_rotation @ np.array([0, 0, self.physics.config['peg_length']])
        self.mj.mjv_initGeom(self.scene.geoms[self.scene.ngeom], self.mj.mjtGeom.mjGEOM_SPHERE,
                            np.array([.0015]*3), tip, np.eye(3).ravel(), np.array([1., .55, .1, .8], np.float32))
        self.scene.ngeom += 1

    def draw_control_panel(self, panel):
        import cv2

        c = self.controls
        color, muted, orange = (215, 230, 245), (65, 85, 105), (255, 160, 50)
        def label(text, xy, size=.45):
            cv2.putText(panel, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
        cv2.rectangle(panel, (420, 3), (585, 29), muted, 1)
        precision = 'FINE 3mm' if c.xy_half_range < .01 else 'COARSE 30mm'
        label('XY | '+precision, (424, 22), .4)
        cv2.rectangle(panel, (420, 35), (570, 185), muted, 1)
        cv2.line(panel, (495, 35), (495, 185), muted, 1)
        cv2.line(panel, (420, 110), (570, 110), muted, 1)
        target_xy = (c.local_target[:2]-c.xy_center)/c.xy_half_range*75
        xy = (int(np.clip(495+target_xy[0],420,570)), int(np.clip(110-target_xy[1],35,185)))
        cv2.drawMarker(panel, xy, orange, cv2.MARKER_CROSS, 17, 2)
        position, _ = self.physics.controller.pose()
        actual = c.basis.T @ (position-c.origin)
        current_xy = (actual[:2]-c.xy_center)/c.xy_half_range*75
        point = (int(np.clip(495+current_xy[0], 420, 570)), int(np.clip(110-current_xy[1], 35, 185)))
        cv2.circle(panel, point, 3, color, -1)
        label('DEPTH', (608, 23))
        cv2.line(panel, (650, 35), (650, 185), muted, 3)
        low, high = c.depth_range
        depth_y = int(np.clip(35+(-c.local_target[2]-low)/(high-low)*150, 35, 185))
        cv2.circle(panel, (650, depth_y), 7, orange, -1)
        label(f'{-c.local_target[2]*1000:.1f} mm', (605, 205))
        prompt = ('FINISHED: CLICK NEXT / RESET' if c.episode_finished else
                  'PAUSED: CLICK RUN TO MOVE' if c.paused else 'READY: DRAG TO MOVE THE ARM')
        label(prompt, (715, 35), .55)
        label('Orange target / white current | XY + depth = 3D', (715, 61), .43)
        label('Click COARSE / FINE to change precision', (715, 85))
        buttons = [(715, 865, 'DONE' if c.episode_finished else 'RUN' if c.paused else 'PAUSE'), (875, 1025, 'NEXT / RESET'),
                   (1035, 1245, 'USE SAC' if c.manual_mode else 'USE MOUSE')]
        for left, right, title in buttons:
            cv2.rectangle(panel, (left, 107), (right, 143), muted, 1)
            label(title, (left+12, 132), .5)
        label('Current XYZ mm: ' + ' / '.join(f'{v*1000:.1f}' for v in position), (715, 170))
        label('SYNTHETIC TEST' if c.synthetic else 'Target  XYZ mm: ' + ' / '.join(f'{v*1000:.1f}' for v in c.target_position), (715, 197))

    def draw(self, status, record=False, mode=None, instructions=None):
        c = self.controls
        if record and c.active:
            self.port_segments[self.env.active_port].add(c.segment_id)
        if record and self.env.last_reason != 'running':
            self.last_outcome = self.env.active_port + ': ' + self.env.last_reason
        state = ('FINISHED: CLICK NEXT' if c.episode_finished else 'PAUSED: CLICK RUN' if c.paused else 'DRAGGING' if c.dragging else
                 'FOLLOW TARGET' if c.executing else 'WAITING FOR MOUSE' if c.manual_mode else 'SAC POLICY')
        self.view_state = 'MOUSE TARGET' if c.manual_mode else 'SAC POLICY'
        geometry = self.env.geometry()
        remaining = np.linalg.norm(c.target_position-self.physics.controller.pose()[0])*1000
        label = (f'{state} | target {self.env.active_port} | distance to mouse target {remaining:.1f} mm\n'
                 f'{status}\nDepth {geometry["depth_m"]*1000:.1f} mm | offset {geometry["lateral_m"]*1000:.2f} mm'
                 f' | last {self.last_outcome}')
        self.draw_observations(self.physics._observation(), label, record=record)
