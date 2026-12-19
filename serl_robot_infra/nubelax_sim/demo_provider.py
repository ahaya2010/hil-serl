"""Scripted collection policies using only normal env.step commands.

Privileged geometry is available to these providers, never added to policy inputs.
Negative scenarios are diagnostic distributions outside the L1 success resets.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from nubelax.policy_schema import ACTION_SCALE, fixture_transform, transform_point

NEGATIVE_CASES = ('side_stuck', 'orientation', 'shallow', 'outside', 'timeout', 'over_force')
EXPECTED_REASONS = {
    'success': 'success', 'side_stuck': 'stagnation', 'orientation': 'time_limit',
    'shallow': 'time_limit', 'outside': 'time_limit', 'timeout': 'time_limit',
    'over_force': 'force_limit',
}


def target_action(env, tip_fixture, rotation_fixture=None, speed=.3):
    frame = fixture_transform(env.config)
    rotation_fixture = (Rotation.from_euler('x', np.pi).as_matrix()
                        if rotation_fixture is None else rotation_fixture)
    rotation = frame[:3, :3] @ rotation_fixture
    target = transform_point(tip_fixture, frame) - env.config['peg_length'] * rotation[:, 2]
    p, r = env.physics.controller.pose()
    return np.r_[np.clip((target - p) / ACTION_SCALE[:3], -speed, speed),
                 np.clip(Rotation.from_matrix(rotation @ r.T).as_rotvec() / ACTION_SCALE[3:],
                         -.2, .2)].astype(np.float32)


class ScriptedProvider:
    """Approach, align, insert; bounded search/retraction if unexpected contact occurs."""

    def __init__(self, case, seed):
        if case not in ('success', *NEGATIVE_CASES):
            raise ValueError(f'Unknown case: {case}')
        self.case = case
        rng = np.random.default_rng(seed)
        self.offset = float(rng.uniform(.0135, .0145))
        self.shallow_depth = float(rng.uniform(.009, .011))
        self.bad_tilt = float(rng.uniform(.065, .085))
        self.phase = 'approach' if case == 'success' else case
        self.phase_steps = 0
        self.steps = 0
        self.recoveries = 0
        self.search_origin = None

    def reset_options(self):
        if self.case in ('side_stuck', 'outside', 'over_force'):
            return {'tip_offset': [self.offset, 0., 0.], 'orientation_offset': [0., 0., 0.]}
        return None

    def parameters(self):
        return {'case': self.case, 'offset_m': self.offset,
                'shallow_depth_m': self.shallow_depth, 'bad_tilt_rad': self.bad_tilt}

    def action(self, env):
        self.steps += 1
        self.phase_steps += 1
        if self.case != 'success':
            return self._negative(env)
        g = env.geometry()
        if self.phase == 'approach' and g['depth_m'] >= -.011:
            self.phase, self.phase_steps = 'align', 0
        if (self.phase == 'align' and g['lateral_m'] < .00012 and
                g['tilt_rad'] < .004):
            self.phase, self.phase_steps = 'insert', 0
        force = np.linalg.norm(env.physics.contact_wrench()[0][:3])
        if self.phase == 'insert' and force > 1.5 and self.recoveries == 0:
            self.phase, self.phase_steps = 'search', 0
            self.search_origin = np.asarray(g['tip_fixture']).copy()
            self.recoveries += 1
        if self.phase == 'search':
            # Small circle while holding depth; no inward push during search.
            theta = self.phase_steps * np.pi / 8
            tip = self.search_origin + [.00015 * np.cos(theta), .00015 * np.sin(theta), .0005]
            if self.phase_steps >= 16:
                self.phase, self.phase_steps = 'retract', 0
            return target_action(env, tip, speed=.1)
        if self.phase == 'retract':
            if g['depth_m'] < -.005:
                self.phase, self.phase_steps = 'align', 0
            return target_action(env, [0, 0, .01], speed=.15)
        tip = [0, 0, .01] if self.phase in ('approach', 'align') else [0, 0, -.0155]
        return target_action(env, tip, speed=.3)

    def _negative(self, env):
        if self.case == 'timeout':
            return np.zeros(6, np.float32)
        if self.case == 'orientation':
            rotation = Rotation.from_euler('x', np.pi + self.bad_tilt).as_matrix()
            return target_action(env, [0, 0, .003], rotation, speed=.2)
        if self.case == 'shallow':
            return target_action(env, [0, 0, -self.shallow_depth], speed=.2)
        action = target_action(env, [self.offset, 0, -.0155], speed=.2)
        if self.case == 'over_force':
            action[2] = -1.
        if self.case == 'side_stuck' and self.steps > 110:
            action[2] = -.8
        return action
