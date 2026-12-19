"""Per-arm input arbitration and bounded Cartesian velocity dispatch.

The ROS axis convention, continuous deadzone and fixed 1 ms integration follow
the user's tuned xcore/example/spacemouse_cartesian_rt.py. No xcore file is edited.
"""

import ast
import hashlib
import math
from pathlib import Path
from threading import Event
import time

import numpy as np
from scipy.spatial.transform import Rotation
from .input_recovery import InputRecovery

# Match xcore/example/spacemouse_cartesian_rt.py on all three world axes.
# These are velocities integrated at 1 ms, not per-20-Hz-recording-step deltas.
LINEAR_SPEED = .1
ANGULAR_SPEED = math.radians(20.)
DEADZONE = .08


def load_teleop_reference(path=None, host=None):
    """Read literal motion parameters only; never execute the xcore script.

    Its default robot address is intentionally not imported. The selected arm
    continues to come exclusively from the deployment environment.
    """
    path = Path(path) if path else Path(__file__).resolve().parents[2]/'xcore/example/spacemouse_cartesian_rt.py'
    source = path.read_bytes()
    names = {'CONTROL_FRAME', 'MAX_LINEAR_SPEED_M_S', 'MAX_ANGULAR_SPEED_DEG_S',
             'LINEAR_DIRECTION', 'ANGULAR_DIRECTION', 'DEADZONE', 'DT', 'FILTER_HZ',
             'INPUT_TIMEOUT', 'MAX_CALLBACK_GAP', 'MAX_TRANSLATION_M', 'MAX_ROTATION_DEG'}
    values, overrides = {}, {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                values[name] = ast.literal_eval(node.value)
            elif name == 'BASE_RPY_OVERRIDE_DEG':
                overrides = ast.literal_eval(node.value)
    if set(values) != names:
        raise ValueError('Missing literal parameters in SpaceMouse reference: '+str(sorted(names-set(values))))
    speed = np.r_[values['MAX_LINEAR_SPEED_M_S'], np.radians(values['MAX_ANGULAR_SPEED_DEG_S'])]
    direction = np.r_[values['LINEAR_DIRECTION'], values['ANGULAR_DIRECTION']]
    if (speed.shape != (6,) or not np.isfinite(speed).all() or np.any(speed < 0)
            or direction.shape != (6,) or not np.isin(direction, (-1, 1)).all()
            or values['CONTROL_FRAME'] not in ('world', 'base', 'tool')
            or not 0 <= values['DEADZONE'] < 1 or not 1 <= values['FILTER_HZ'] <= 1000
            or values['DT'] != .001 or not all(math.isfinite(values[k]) and values[k] > 0
                for k in ('INPUT_TIMEOUT', 'MAX_CALLBACK_GAP', 'MAX_TRANSLATION_M', 'MAX_ROTATION_DEG'))
            or values['MAX_ROTATION_DEG'] > 180):
        raise ValueError('Invalid motion parameters in SpaceMouse reference')
    values['base_rpy_override_deg'] = overrides.get(host)
    if values['base_rpy_override_deg'] is not None:
        rpy = np.asarray(values['base_rpy_override_deg'])
        if rpy.shape != (3,) or not np.isfinite(rpy).all():
            raise ValueError('Invalid selected-arm base override in reference')
    values.update(source='xcore/example/spacemouse_cartesian_rt.py',
                  source_sha256=hashlib.sha256(source).hexdigest())
    return values


def measured_motion_metrics(row, player):
    """Diagnostics only: the reference has no measured-motion abort thresholds."""
    actual = np.asarray(row['tcp']).reshape(4, 4)
    target = player.target.copy()
    angle = math.acos(float(np.clip(
        (np.trace(actual[:3, :3] @ target[:3, :3].T)-1)/2, -1, 1)))
    return dict(tracking_error_m=float(np.linalg.norm(actual[:3, 3]-target[:3, 3])),
        tracking_angle_rad=angle,
        measured_displacement_m=float(np.linalg.norm(actual[:3, 3]-player.home[:3, 3])),
        max_joint_speed_rad_s=float(max(map(abs, row['dq']))))


def axes_action(axes, deadzone=DEADZONE):
    value = np.asarray(axes, dtype=float)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError('Mouse must provide six finite ROS-convention axes')
    value = np.clip(value, -1., 1.)
    # Keep reference float64 precision in control; the recorder narrows replay
    # actions to float32, while raw command receipts stay exact.
    return np.sign(value) * np.maximum(np.abs(value)-deadzone, 0) / (1-deadzone)


def quat_multiply(a, b):
    """Same [w,x,y,z] Hamilton product as the reference SpaceMouse controller."""
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y,
                     w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W])


def quat_matrix(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def rotation_quaternion(matrix):
    # Conversion is outside the RT callback: once at startup or an epoch rebase.
    q = Rotation.from_matrix(matrix).as_quat()
    value = np.r_[q[3], q[:3]]
    return value/np.linalg.norm(value)


class InputArbiter:
    """Latched human takeover; explicit, neutral-only policy handback."""

    def __init__(self, mode, settings=None, arm_order=None):
        if mode not in ('demo', 'online'):
            raise ValueError('Unknown episode mode')
        self.demo = mode == 'demo'
        self.settings = load_teleop_reference() if settings is None else settings
        self.source = 'human' if self.demo else 'hold'
        self.epoch = self.takeover_id = 0
        self.policy_seen = False
        self.paused = False
        self.chunk_id, self.chunk_point = -1, 10
        self.arm_order = tuple(arm_order) if arm_order else None
        self.selected_arm = 0
        self.input_recovery = InputRecovery(self.settings['INPUT_TIMEOUT'])
        self.recovery_holding = False
        self.recovery_event_ns = 0

    def select(self, mouse, keys, now_ns, policy_action=None, policy_info=None):
        human = axes_action(mouse['axes'], self.settings['DEADZONE'])
        neutral_ns = mouse.get('neutral_ns', mouse['motion_ns'] if not np.any(human) else 0)
        recovery = self.input_recovery.update(bool(np.any(human)), mouse['motion_ns'], now_ns,
            neutral_ns=neutral_ns, started_ns=mouse.get('input_recovery', {}).get('started_ns', 0))
        recovery_notice = None
        original_keys = list(keys)
        if recovery['waiting'] or recovery['started_ns'] > self.recovery_event_ns:
            if not self.recovery_holding:
                if self.policy_seen and self.source != 'human':
                    self.takeover_id += 1
                self.source = 'hold'
                self.epoch += 1
                self.chunk_point = 10
                recovery_notice = '鼠标掉报：已保持位置，最多等待8秒；请松开回中，收到新的回中数据后恢复遥操。'
            self.recovery_holding = True
            self.recovery_event_ns = recovery['started_ns']
            keys, human = [], np.zeros(6)
        elif self.recovery_holding:
            self.recovery_holding = False
            self.source, self.paused = 'human', False
            self.epoch += 1
            # Do not execute buffered p/r/t from the recovery period.
            keys, human = [], np.zeros(6)
            recovery_notice = '已收到新的鼠标回中数据；可继续遥操。需要策略时请重新按 p。'
        old = self.source
        rejected = False
        switched = False
        if self.arm_order:
            for index in range(len(self.arm_order)):
                if str(index+1) in keys and index != self.selected_arm:
                    if np.any(human):
                        rejected = True
                    else:
                        self.selected_arm = index
                        self.source = 'human'
                        self.paused = True
                        switched = True
        if ' ' in keys:
            self.source = 'human' if self.demo else 'hold'
            self.paused = True
        elif 'r' in keys and self.arm_order:
            self.source = 'human'
            self.paused = True
        elif 't' in keys or (np.any(human) and self.source in ('policy', 'hold') and not self.paused):
            self.source = 'human'
            self.paused = False
        elif 'p' in keys and not self.demo and not switched:
            if np.any(human):
                rejected = True
            else:
                self.source = 'policy'
                self.paused = False
        if old != self.source or ' ' in keys or switched or ('r' in keys and self.arm_order):
            self.epoch += 1
            self.chunk_point = 10  # Discard every unconsumed point of the old chunk.
        if self.source == 'human' and old != 'human' and self.policy_seen:
            self.takeover_id += 1
        if self.source == 'policy':
            self.policy_seen = True
            if self.chunk_point == 10:
                self.chunk_id += 1
                self.chunk_point = 0
            point = self.chunk_point
            self.chunk_point += 1
            size = 6 * len(self.arm_order) if self.arm_order else 6
            action = np.zeros(size, np.float32) if policy_action is None else np.asarray(policy_action, dtype=float)
            if action.shape != (size,) or not np.isfinite(action).all() or np.any(np.abs(action)>1):
                raise ValueError('Policy action violates the normalized action contract')
        else:
            action = human if self.source == 'human' and not self.paused else np.zeros(6, np.float32)
            if self.arm_order:
                packed = np.zeros(6*len(self.arm_order), dtype=float)
                packed[6*self.selected_arm:6*(self.selected_arm+1)] = action
                action = packed
            point = None
        info = policy_info or dict(kind='zero_hold_stub',version='hold-v1')
        result = dict(source=self.source, epoch=self.epoch, takeover_id=self.takeover_id,
            policy_kind=info['kind'], policy_version=info['version'],
            policy_chunk_id=self.chunk_id if self.source == 'policy' else None,
            policy_chunk_point=point, handback_rejected=rejected,
            input_axes=list(mouse['axes']), input_motion_ns=mouse['motion_ns'],
            input_neutral_ns=neutral_ns, input_recovery=recovery,
            input_recovery_hold=self.recovery_holding,
            input_recovery_notice=recovery_notice, operator_keys=original_keys)
        if self.arm_order:
            result['selected_arm'] = self.arm_order[self.selected_arm]
            # BC/SAC infer one fresh action per step; there is no predicted chunk.
            del result['policy_chunk_id'], result['policy_chunk_point']
        return action, result


class VelocityPlayer:
    """SDK-independent callback: no device reads, file writes or blocking waits."""

    def __init__(self, home, world_to_base, command, clock=time.monotonic, settings=None):
        self.settings = load_teleop_reference() if settings is None else settings
        self.speed = np.r_[self.settings['MAX_LINEAR_SPEED_M_S'],
                           np.radians(self.settings['MAX_ANGULAR_SPEED_DEG_S'])]
        self.direction = np.r_[self.settings['LINEAR_DIRECTION'], self.settings['ANGULAR_DIRECTION']]
        self.home = np.array(home, dtype=float)
        self.target = self.home.copy()
        self.position = self.home[:3, 3].copy()
        self.quaternion = rotation_quaternion(self.home[:3, :3])
        self.home_quaternion = self.quaternion.copy()
        self.world_to_base = np.array(world_to_base, dtype=float)
        self.command, self.clock = command, clock
        self.running, self.error, self.first = True, None, True
        self.finished = Event()  # Python callback has produced a finished frame.
        self.last_tick = None
        self.heartbeat = self.feedback_time = clock()
        self.pending = self.applied = None
        self.last_sequence, self.last_epoch = -1, -1
        self.count = 0
        self.max_gap = 0.
        self.input_recovery = InputRecovery(self.settings['INPUT_TIMEOUT'])
        self.input_recovery_state = dict(waiting=False, started_ns=0)

    def submit(self, message, measured):
        action = np.asarray(message['action'], dtype=float)
        sequence, epoch = message['sequence'], message['epoch']
        if (action.shape != (6,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1)
                or type(sequence) is not int or sequence != self.last_sequence + 1
                or type(epoch) is not int or epoch < self.last_epoch
                or message['source'] not in ('human', 'policy', 'hold')):
            raise ValueError('Invalid action/sequence/control epoch')
        if message['source']=='hold' and np.any(action):
            raise ValueError('Hold command must be zero')
        if self.pending is not None and message['source']!=self.pending['source'] and epoch<=self.last_epoch:
            raise ValueError('Source change requires a new control epoch')
        age = self.clock() - message['sent_monotonic_ns']/1e9
        if not 0 <= age <= self.settings['INPUT_TIMEOUT']:
            raise ValueError('Stale or future command')
        measured = np.array(measured, dtype=float).reshape(4, 4)
        if not np.isfinite(measured).all():
            raise ValueError('Nonfinite feedback')
        if self.pending is not None and (self.applied is None or self.pending['sequence'] != self.applied['sequence']):
            raise RuntimeError('Previous command was not dispatched; refusing replacement')
        retreat = message.get('retreat')
        if retreat is not None:
            from .retreat import validate_retreat
            if message['source'] != 'human':
                raise ValueError('Flange retreat requires human ownership')
            validate_retreat(retreat, action, self.settings, self.world_to_base, self.home)
        self.pending = dict(message, action=action.tolist(),
            anchor=measured.tolist() if epoch != self.last_epoch else None,
            anchor_quaternion=rotation_quaternion(measured[:3, :3]).tolist() if epoch != self.last_epoch else None)
        if retreat is not None and epoch != self.last_epoch:
            self.pending['anchor'] = retreat['start_tcp']
            self.pending['anchor_quaternion'] = rotation_quaternion(np.array(retreat['start_tcp'])[:3, :3]).tolist()
        if retreat is not None and retreat.get('kind') in ('orientation', 'fixed_orientation'):
            self.pending['goal_quaternion'] = rotation_quaternion(np.asarray(retreat['goal_rotation'])).tolist()
        self.last_sequence, self.last_epoch = sequence, epoch

    def callback(self):
        try:
            now = self.clock()
            if not self.running:
                self.command.setFinished()
                self.finished.set()
                return self.command
            if self.first:
                self.first, self.last_tick = False, now
                return self.command
            gap = now - self.last_tick
            self.max_gap = max(self.max_gap, gap)
            if gap > self.settings['MAX_CALLBACK_GAP'] or gap < 0:
                raise RuntimeError('RT callback gap; no catch-up')
            if now - min(self.heartbeat, self.feedback_time) > self.settings['INPUT_TIMEOUT']:
                raise RuntimeError('Parent/feedback watchdog')
            self.last_tick = now
            message = self.pending
            if message is None:
                return self.command
            if now - message['sent_monotonic_ns']/1e9 > self.settings['INPUT_TIMEOUT']:
                raise RuntimeError('Command producer timed out')
            new = self.applied is None or self.applied['sequence'] != message['sequence']
            position, quaternion = self.position, self.quaternion
            if new and message['anchor'] is not None:
                position = np.array(message['anchor'])[:3, 3]
                quaternion = np.asarray(message['anchor_quaternion'])
            action = np.asarray(message['action'])
            suppressed = False
            if message.get('retreat') is None:
                motion_ns = message.get('input_motion_ns', message['sent_monotonic_ns'])
                axes = message.get('input_axes', action if message['source'] == 'human' else [0.]*6)
                nonzero = (any(abs(x) > self.settings['DEADZONE'] for x in axes)
                           if 'input_axes' in message else bool(np.any(action)) and message['source'] == 'human')
                self.input_recovery_state = self.input_recovery.update(nonzero, motion_ns, round(now*1e9),
                    neutral_ns=message.get('input_neutral_ns', motion_ns if not nonzero else 0),
                    started_ns=message.get('input_recovery', {}).get('started_ns', 0))
                suppressed = (self.input_recovery_state['waiting'] or
                    self.input_recovery_state['started_ns'] >
                    message.get('input_recovery', {}).get('started_ns', 0))
                if suppressed:
                    action = np.zeros(6)
                    # Do not rebase a held target due to a stale queued epoch.
                    position, quaternion = self.position, self.quaternion
            velocity = action*self.direction*self.speed
            frame = self.settings['CONTROL_FRAME']
            if frame == 'world':
                velocity[:3] = self.world_to_base @ velocity[:3]
                velocity[3:] = self.world_to_base @ velocity[3:]
            if np.any(action):
                dp = velocity[:3]*self.settings['DT']
                rotvec = velocity[3:]*self.settings['DT']
                angle = float(np.linalg.norm(rotvec))
                scale = math.sin(angle/2)/angle if angle > 1e-12 else .5
                delta = np.r_[math.cos(angle/2), rotvec*scale]
                previous_position = position
                position = position+(quat_matrix(quaternion) @ dp if frame == 'tool' else dp)
                if message.get('retreat') is not None:
                    goal = np.asarray(message['retreat']['goal_base'])
                    # A finite keyboard move must never integrate past its goal,
                    # even between two 20 Hz recorder updates.
                    if np.dot(goal-position, goal-previous_position) <= 0:
                        position = goal.copy()
                goal_quaternion = message.get('goal_quaternion')
                remaining_angle = (2*math.acos(float(np.clip(abs(quaternion @ np.asarray(goal_quaternion)), 0., 1.)))
                                   if goal_quaternion is not None else math.inf)
                quaternion = quat_multiply(quaternion, delta) if frame == 'tool' else quat_multiply(delta, quaternion)
                if goal_quaternion is not None and remaining_angle <= angle + 1e-9:
                    quaternion = np.asarray(goal_quaternion).copy()
                quaternion /= np.linalg.norm(quaternion)
                rotation_error = 2*math.acos(float(np.clip(abs(quaternion @ self.home_quaternion), 0., 1.)))
                if (np.linalg.norm(position-self.home[:3,3]) > self.settings['MAX_TRANSLATION_M']
                        or rotation_error > math.radians(self.settings['MAX_ROTATION_DEG'])):
                    raise RuntimeError('Target exceeds reference SpaceMouse envelope: '
                        f'{self.settings["MAX_TRANSLATION_M"]:g} m / {self.settings["MAX_ROTATION_DEG"]:g} deg')
            target = np.eye(4)
            target[:3, :3], target[:3, 3] = quat_matrix(quaternion), position
            self.command.pos = target.ravel().tolist()
            self.position, self.quaternion = position, quaternion
            self.target = target
            self.count += 1
            if new:
                self.applied = {k:v for k,v in message.items() if k not in ('anchor','anchor_quaternion')}
                self.applied.update(dispatched_monotonic_ns=round(now*1e9),
                    dispatch_kind='cartesian_callback_return', target_on_dispatch=self.command.pos.copy())
            if suppressed:
                # A transition can contain motion followed by a safety hold.
                # Keep its requested action, explicitly mark the interrupted
                # interval instead of claiming that all 50 ms were executed.
                self.applied = dict(self.applied, input_recovery_interrupted=True)
        except Exception as exc:
            self.error, self.running = str(exc), False
            self.command.setFinished()
            self.finished.set()
        return self.command


# Historical right-arm import compatibility.
RightArbiter = InputArbiter
