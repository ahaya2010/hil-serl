"""Mouse target teleoperation; pose feedback is explicitly human-directed."""

import numpy as np
from scipy.spatial.transform import Rotation

from nubelax.policy_schema import ACTION_SCALE
from .intervention import KeyboardIntervention


def practice_reset_options(seed):
    """Visible, repeatable start offset, independent of the randomized socket."""
    rng = np.random.default_rng(seed)
    return {'tip_offset': [float(rng.choice([-1, 1])*rng.uniform(.012, .018)),
                           float(rng.uniform(.008, .012)), 0.]}


class USBMouseIntervention(KeyboardIntervention):
    MOTION = {}

    def __init__(self, env, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.env = env
        self.manual_mode = True
        self.executing = self.dragging = False
        self.target_event_id = None
        self.settle_steps = 0
        self.episode_finished = False

    def reset_target(self):
        position, rotation = self.env.physics.controller.pose()
        self.origin = position.copy()
        self.target_rotation = rotation.copy()
        self.basis = Rotation.from_quat(self.env.nominal_ports[self.env.active_port][1]).as_matrix()
        self.local_target = np.zeros(3)
        self.target_position = position.copy()
        self.executing = self.dragging = False
        self.settle_steps = 0
        self.target_event_id = None
        self.episode_finished = False
        self.xy_half_range = .03
        self.xy_center = np.zeros(2)
        self.depth_range = (-.025, .05)

    def toggle_precision(self):
        fine = self.xy_half_range > .003
        self.xy_half_range = .003 if fine else .03
        self.xy_center = self.local_target[:2].copy()
        depth = -self.local_target[2]
        self.depth_range = (max(-.025, depth-.005), min(.05, depth+.005)) if fine else (-.025, .05)
        self.log('mouse_precision', mode='fine' if fine else 'coarse')

    @property
    def waiting_for_motion(self):
        return self.manual_mode and not self.motion_active()

    def clear(self, reason):
        super().clear(reason)
        if self.dragging and reason == 'focus_lost':
            self.executing = False
        self.dragging = False
        if reason in ('episode_reset', 'episode_end', 'mode_change', 'exit', 'external_stop', 'window_close'):
            self.executing = False

    def key(self, name, pressed, repeat=False):
        if self.episode_finished and name in ('SPACE', 'TAB'):
            return
        if name == 'TAB' and pressed and not repeat:
            self.log('key', key=name, pressed=True)
            if self.focused:
                self.clear('mode_change')
                self.manual_mode = not self.manual_mode
                self.paused = True
                self.log('control_mode', mode='mouse_target' if self.manual_mode else 'policy')
            return
        super().key(name, pressed, repeat)

    def begin_drag(self):
        if not self.focused or self.quit or self.episode_finished:
            return False
        self.end_segment('mouse_drag')
        self.manual_mode = self.dragging = True
        self.executing = False
        self.log('mouse_down')
        return True

    def drag_target(self, local):
        if not self.dragging:
            return
        self.local_target = np.clip(np.asarray(local, float), [-.06, -.06, -.05], [.06, .06, .025])
        self.target_position = self.origin + self.basis @ self.local_target
        self.log('mouse_preview', local_target=self.local_target.tolist())
        self.publish_target()

    def publish_target(self):
        self.settle_steps = 0
        self.executing = bool(np.any(self.vector()))
        self.log('mouse_target', position=self.target_position.tolist(),
                 rotation=self.target_rotation.tolist(), execute=self.executing,
                 interaction='preview' if self.paused else 'live_drag' if self.dragging else 'follow')
        self.target_event_id = self.event_id

    def end_drag(self):
        if not self.dragging:
            return
        self.dragging = False
        self.publish_target()

    def vector(self):
        position, rotation = self.env.physics.controller.pose()
        local = self.basis.T @ (self.target_position - position)
        angular = Rotation.from_matrix(self.target_rotation @ rotation.T).as_rotvec()
        if np.linalg.norm(local) < .00004:
            local[:] = 0
        if np.linalg.norm(angular) < .001:
            angular[:] = 0
        speed = .6 if np.linalg.norm(local) > .002 else .25
        translation = self.basis @ np.clip(local / ACTION_SCALE[:3], -speed, speed)
        return np.r_[translation, np.clip(angular / ACTION_SCALE[3:], -.05, .05)].astype(np.float32)

    def motion_active(self):
        return self.focused and not self.paused and not self.quit and not self.episode_finished and self.executing

    def after_step(self):
        if not self.executing:
            return
        position, rotation = self.env.physics.controller.pose()
        arrived = (np.linalg.norm(self.target_position-position) < .00015 and
                   np.linalg.norm(Rotation.from_matrix(self.target_rotation @ rotation.T).as_rotvec()) < .003)
        self.settle_steps = self.settle_steps + 1 if arrived else 0
        if self.settle_steps >= 6 and not self.dragging:
            self.executing = False
            self.end_segment('target_reached')

    def audit(self):
        result = super().audit()
        result.update(input_source='synthetic' if self.synthetic else 'glfw_mouse',
                      target_event_id=self.target_event_id if self.active else None,
                      control_method='human_target_pose_feedback' if self.active else 'policy')
        return result
