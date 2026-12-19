"""Manual return to a taught TCP pose after the connector has been withdrawn."""
import json
import math
from pathlib import Path

import numpy as np

from .motion import matrix, rotation_error
from .reset_orientation import orientation_plan

# Completion criteria, not velocity/workspace limits. Controller feedback is
# not an independent measurement of the physical USB connector's position.
POSITION_TOLERANCE_M = .0001
ANGLE_TOLERANCE_RAD = math.radians(.05)
SETTLE_NS = 500_000_000


def load_target(path, arm):
    target = json.loads(Path(path).read_text())
    if target.get('schema') != 'luoshi-reset-pose-v1' or target.get('arm') != arm:
        raise ValueError('Fixed reset target schema/arm mismatch')
    matrix(target['tcp_in_base'])
    matrix(target['flange_T_tcp'])
    return target


def translation_plan(robot, settings):
    target = settings['MANUAL_RESET_TARGET']
    start, goal = matrix(robot['tcp']), matrix(target['tcp_in_base'])
    if not np.allclose(robot['flange_T_tcp'], target['flange_T_tcp'], atol=1e-8):
        raise ValueError('Fixed reset tool changed')
    delta = goal[:3, 3] - start[:3, 3]
    distance = np.linalg.norm(delta)
    direction = delta / distance if distance > 1e-12 else np.zeros(3)
    if settings['CONTROL_FRAME'] == 'world':
        direction = np.asarray(robot['world_to_base']).T @ direction
    elif settings['CONTROL_FRAME'] == 'tool':
        direction = start[:3, :3].T @ direction
    speed = np.asarray(settings['MAX_LINEAR_SPEED_M_S'])
    if np.any(speed <= 0):
        raise ValueError('Fixed reset requires positive reference translation speeds')
    action = np.r_[direction * np.min(speed) / (speed * settings['LINEAR_DIRECTION']), np.zeros(3)] * settings.get('RESET_SPEED_SCALE', 1.)
    return dict(kind='fixed_translation', start_tcp=start.tolist(),
                flange_T_tcp=robot['flange_T_tcp'], goal_base=goal[:3, 3].tolist(),
                action=action.tolist())


def fixed_orientation_plan(robot, settings):
    target = settings['MANUAL_RESET_TARGET']
    goal = matrix(target['tcp_in_base'])
    orientation = dict(target, tcp_rotation_in_base=goal[:3, :3].tolist())
    # Keep the commanded taught XYZ, rather than reanchoring at feedback
    # that is merely within the completion tolerance of the translation.
    start = matrix(robot['tcp'])
    start[:3, 3] = goal[:3, 3]
    plan = orientation_plan(dict(robot, tcp=start.tolist()),
                            dict(settings, RESET_ORIENTATION_TARGET=orientation))
    plan['kind'] = 'fixed_orientation'
    return plan


class FixedPoseReturn:
    """Translate, settle, rotate, settle. Never claim commanded arrival is measured arrival."""
    def __init__(self, robot, settings):
        self.settings = settings
        self.goal = matrix(settings['MANUAL_RESET_TARGET']['tcp_in_base'])
        self.phase = 'translation'
        self.plan = translation_plan(robot, settings)
        self.settled_since = None
        self.result = dict(status='running', phase=self.phase, target_tcp=self.goal.tolist(),
                           position_tolerance_m=POSITION_TOLERANCE_M,
                           angle_tolerance_rad=ANGLE_TOLERANCE_RAD, settle_ms=SETTLE_NS / 1e6)

    def update(self, robot, now_ns):
        actual, commanded = matrix(robot['tcp']), matrix(robot['target_tcp'])
        expected_rotation = (matrix(self.plan['start_tcp'])[:3, :3] if self.phase == 'translation'
                             else self.goal[:3, :3])
        error_m = float(np.linalg.norm(actual[:3, 3] - self.goal[:3, 3]))
        error_rad = rotation_error(actual[:3, :3], self.goal[:3, :3])
        # The RT worker anchors translation to a newer measured rotation than
        # this planner's feedback sample. Use the existing stage tolerance for
        # that hold; the final orientation command still targets the taught pose.
        command_angle_tolerance = ANGLE_TOLERANCE_RAD if self.phase == 'translation' else 1e-7
        arrived = (np.linalg.norm(commanded[:3, 3] - self.goal[:3, 3]) < 1e-9
                   and rotation_error(commanded[:3, :3], expected_rotation) < command_angle_tolerance
                   and error_m <= POSITION_TOLERANCE_M
                   and rotation_error(actual[:3, :3], expected_rotation) <= ANGLE_TOLERANCE_RAD
                   and max(map(abs, robot['dq'])) < .01)
        self.result.update(position_error_m=error_m, angle_error_rad=error_rad,
                           actual_tcp=actual.tolist(), checked_monotonic_ns=now_ns)
        if not arrived:
            self.settled_since = None
        elif self.settled_since is None:
            self.settled_since = now_ns
        if self.settled_since is not None and now_ns - self.settled_since >= SETTLE_NS:
            if self.phase == 'translation':
                self.phase = 'orientation'
                self.plan = fixed_orientation_plan(robot, self.settings)
                self.settled_since = None
                self.result['phase'] = self.phase
                return 'next'
            self.result.update(status='completed', phase='completed')
            return 'completed'
        return 'waiting'

    def cancel(self):
        self.result.update(status='cancelled', phase=self.phase)
