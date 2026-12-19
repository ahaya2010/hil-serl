"""Mouse preview, explicit handoff and pose following without a desktop or robot."""

import os
from types import SimpleNamespace
import unittest

import numpy as np

os.environ.setdefault('MUJOCO_GL', 'egl')
from nubelax_sim.usb_intervention import USBMouseIntervention, practice_reset_options
from nubelax_sim.usb_online import DualUSBTrainingEnv


class MouseTests(unittest.TestCase):
    def control(self, port='A'):
        self.position = np.array([.5, 0, .24])
        env = SimpleNamespace(active_port=port,
            nominal_ports={'A': (None, [0, 0, 0, 1]), 'B': (None, [2**-.5, 0, 0, 2**-.5])},
            physics=SimpleNamespace(controller=SimpleNamespace(pose=lambda: (self.position, np.eye(3)))))
        c = USBMouseIntervention(env)
        c.reset_target()
        return c

    def test_preview_never_moves_and_target_requires_explicit_run(self):
        c = self.control()
        c.begin_drag()
        c.drag_target([.001, 0, -.01])
        self.assertIsNone(c.sample())
        c.end_drag()
        self.assertIsNone(c.sample())
        c.key('SPACE', True)
        self.assertIsNotNone(c.sample())
        self.assertEqual(c.audit()['input_source'], 'glfw_mouse')
        self.assertEqual(c.audit()['control_method'], 'human_target_pose_feedback')
        c.focus(False)
        self.assertIsNone(c.sample())
        c.focus(True)
        self.assertIsNone(c.sample())

    def test_arrival_settles_then_waits_without_policy(self):
        c = self.control()
        c.key('SPACE', True)
        c.begin_drag()
        c.drag_target([.001, 0, 0])
        c.end_drag()
        self.assertIsNotNone(c.sample())
        self.position[:] = c.target_position
        for _ in range(6):
            np.testing.assert_array_equal(c.sample(), np.zeros(6))
            c.after_step()
        self.assertTrue(c.waiting_for_motion)
        self.assertTrue(c.manual_mode)
        self.assertIsNone(c.sample())
        c.key('TAB', True)
        self.assertFalse(c.manual_mode)
        self.assertTrue(c.paused)

    def test_same_insert_gesture_is_down_at_a_and_horizontal_at_b(self):
        for port, expected in [('A', [0, 0, -.6]), ('B', [0, .6, 0])]:
            c = self.control(port)
            c.begin_drag()
            c.drag_target([0, 0, -.01])
            c.end_drag()
            np.testing.assert_allclose(c.vector()[:3], expected, atol=1e-7)

    def test_empty_click_and_cancelled_preview_do_not_count(self):
        c = self.control()
        c.key('SPACE', True)
        c.begin_drag()
        c.end_drag()
        self.assertIsNone(c.sample())
        c.begin_drag()
        c.drag_target([.001, 0, 0])
        c.focus(False)
        c.end_drag()
        c.focus(True)
        c.key('SPACE', True)
        self.assertIsNone(c.sample())
        self.assertEqual(c.segment_id, 0)

    def test_viewer_drag_and_buttons_use_framebuffer_coordinates(self):
        from nubelax_sim.usb_viewer import USBMouseWindow

        c = self.control()
        window = USBMouseWindow.__new__(USBMouseWindow)
        window.controls, window.window, window.drag_widget = c, object(), None
        cursor = [247.5, 310.]  # Framebuffer (495, 620): center of alignment panel.
        window.glfw = SimpleNamespace(MOUSE_BUTTON_LEFT=0, RELEASE=0,
            get_cursor_pos=lambda _: cursor,
            get_window_size=lambda _: (640, 360),
            get_framebuffer_size=lambda _: (1280, 720))
        window.mouse_button(window.window, 0, 1, 0)
        window.mouse_move(window.window, 260, 310)
        self.assertTrue(c.dragging)
        self.assertIsNone(c.sample())
        window.mouse_button(window.window, 0, 0, 0)
        self.assertTrue(c.executing)
        self.assertAlmostEqual(c.local_target[0], .01)
        cursor[:] = [380, 315]  # RUN button.
        window.mouse_button(window.window, 0, 1, 0)
        self.assertFalse(c.paused)
        self.assertIsNotNone(c.sample())
        cursor[:] = [470, 315]  # RESET button pauses before requesting reset.
        window.mouse_button(window.window, 0, 1, 0)
        self.assertTrue(c.paused and c.reset_requested)
        window.glfw.get_window_size = lambda _: (960, 540)
        window.glfw.get_framebuffer_size = lambda _: (1920, 1080)
        np.testing.assert_allclose(window.panel_cursor(371.25, 465), [495, 110])

    def test_live_drag_publishes_target_before_motion_and_precision_keeps_target(self):
        c = self.control()
        c.key('SPACE', True)
        c.begin_drag()
        c.drag_target([.015, 0, 0])
        self.assertIsNotNone(c.sample())
        self.assertIsNotNone(c.audit()['target_event_id'])
        target = c.target_position.copy()
        c.toggle_precision()
        self.assertEqual(c.xy_half_range, .003)
        np.testing.assert_array_equal(c.target_position, target)
        np.testing.assert_array_equal(c.xy_center, [.015, 0])

    def test_finished_episode_requires_explicit_reset(self):
        c = self.control()
        c.episode_finished = True
        c.key('SPACE', True)
        self.assertTrue(c.paused)
        self.assertFalse(c.begin_drag())
        c.key('BACKSPACE', True)
        self.assertTrue(c.reset_requested)
        c.reset_target()
        self.assertFalse(c.episode_finished)

    def test_offset_start_and_centimeter_motion_are_visible_in_both_stations(self):
        env = DualUSBTrainingEnv()
        env.physics.render_images = False
        env.local_episode_steps = 1200
        try:
            for seed in (700, 701):
                options = practice_reset_options(seed)
                self.assertEqual(options, practice_reset_options(seed))
                env.reset(seed=seed, options=options)
                self.assertGreater(env.geometry()['lateral_m'], .01)
                c = USBMouseIntervention(env)
                c.reset_target()
                start = c.origin.copy()
                c.key('SPACE', True)
                c.begin_drag()
                c.drag_target([.015, 0, 0])
                for _ in range(180):
                    action = c.sample()
                    self.assertIsNotNone(action)
                    env.set_intervention(action, source='human')
                    _, _, terminated, truncated, info = env.step(np.zeros(6))
                    self.assertFalse(terminated or truncated, info['termination_reason'])
                    if np.linalg.norm(env.physics.controller.pose()[0]-c.target_position) < .0002:
                        break
                self.assertGreater(np.linalg.norm(env.physics.controller.pose()[0]-start), .014)
                self.assertLess(np.linalg.norm(env.physics.controller.pose()[0]-c.target_position), .0002)
                c.end_drag()
        finally:
            env.close()

    def test_mouse_targets_follow_through_real_physics(self):
        env = DualUSBTrainingEnv()
        env.physics.render_images = False
        try:
            for seed, port in [(700, 'A'), (701, 'B')]:
                env.reset(seed=seed)
                c = USBMouseIntervention(env)
                c.reset_target()
                c.key('SPACE', True)
                c.begin_drag()
                c.drag_target([.0005, -.0005, -.002])
                c.end_drag()
                for _ in range(120):
                    action = c.sample()
                    if action is None:
                        break
                    env.set_intervention(action, source='human')
                    _, _, terminated, truncated, info = env.step(np.zeros(6))
                    self.assertFalse(terminated or truncated, info['termination_reason'])
                    self.assertEqual(info['active_port'], port)
                    c.after_step()
                self.assertFalse(c.executing)
                self.assertLess(np.linalg.norm(env.physics.controller.pose()[0]-c.target_position), .00015)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
