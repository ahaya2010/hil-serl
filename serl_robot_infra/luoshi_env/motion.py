#!/usr/bin/env python3
"""Shared xCore SDK connection, lifecycle and legacy finite-motion probe.

Existing xcore examples are never imported or modified. Addresses come from
deployment configuration. The legacy probe CLI defaults to an offline plan;
configured collection reuses the SDK lifecycle and reference teleop settings.
"""

import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DT = .001
ACTION_DT = .05
CHUNK_SIZE = 10
CALLBACK_GAP = .020
STATE_TIMEOUT = .150
MAX_TRACKING_ERROR = .010
MAX_ORIENTATION_ERROR = math.radians(2)
MAX_JOINT_SPEED = .25


def check(ec):
    if ec.get('ec') != 0:
        raise RuntimeError(str(ec))


def matrix(value):
    a = np.array(value, dtype=float).reshape(4, 4)
    if (not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1, atol=1e-5)):
        raise ValueError('Invalid SE(3) matrix')
    return a


def rotation_error(a, b):
    return math.acos(float(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1)))


def build_plan(distance=.05, move_seconds=5., hold_seconds=1.):
    if not 0 < distance <= .05 or move_seconds < 5 or hold_seconds < .5:
        raise ValueError('Probe requires <= 5 cm, >= 5 s per move, >= 0.5 s hold')
    actions, phases = [np.zeros(6)], ['initial_hold']
    actions += [np.zeros(6) for _ in range(round(hold_seconds / ACTION_DT))]
    phases += ['initial_hold'] * (len(actions) - 1)
    endpoints = []
    destinations = [('left', [0, distance, 0]), ('right_return', [0, 0, 0]),
                    ('up', [0, 0, distance]), ('down_return', [0, 0, 0])]
    for label, xyz in destinations:
        start, goal = actions[-1].copy(), np.r_[xyz, np.zeros(3)]
        count = round(move_seconds / ACTION_DT)
        for step in range(1, count + 1):
            u = step / count
            blend = 10 * u**3 - 15 * u**4 + 6 * u**5
            actions.append(start + blend * (goal - start))
            phases.append(label)
        hold_start = len(actions) - 1
        for _ in range(round(hold_seconds / ACTION_DT)):
            actions.append(goal.copy())
            phases.append(label + '_hold')
        endpoints.append(dict(name=label, offset_world_m=xyz,
                              hold_start_index=hold_start, end_index=len(actions) - 1))
    return np.array(actions), phases, endpoints


class ChunkPlayer:
    """20 Hz absolute offsets in world axes, interpolated by the 1 ms SDK callback.

    The producer supplies at most two chunks ahead. The callback never performs
    robot queries, file I/O, USB I/O, printing or sleeping. Published arrays are
    immutable. This finite probe is not a learned policy or an HIL replay buffer.
    """

    def __init__(self, home, world_to_base, command, total_points, clock=time.monotonic):
        self.home = matrix(home)
        self.world_to_base = np.array(world_to_base, dtype=float)
        rotation_frame = np.eye(4)
        rotation_frame[:3, :3] = self.world_to_base
        matrix(rotation_frame)
        self.command, self.total_points, self.clock = command, total_points, clock
        self.command.pos = self.home.ravel().tolist()
        self.chunks, self.last_sequence, self.last_action = {}, -1, None
        self.tick, self.first = 0, True
        self.running, self.completed, self.error = True, False, None
        self.last_tick = None
        self.heartbeat = self.feedback_time = clock()
        self.target = self.home.copy()
        self.callback_count, self.max_gap = 0, 0.

    def submit(self, sequence, values, created_at):
        now = self.clock()
        a = np.array(values, dtype=float, copy=True)
        expected = min(CHUNK_SIZE, self.total_points - sequence * CHUNK_SIZE)
        if (type(sequence) is not int or sequence != self.last_sequence + 1
                or not math.isfinite(created_at) or not 0 <= now - created_at <= .1
                or expected <= 0 or a.shape != (expected, 6) or not np.isfinite(a).all()):
            raise ValueError('Invalid chunk sequence, timestamp or action shape')
        if (np.max(np.linalg.norm(a[:, :3], axis=1)) > .050001
                or np.any(a[:, 3:] != 0)):
            raise ValueError('Probe allows <= 5 cm translation and zero rotation only')
        if self.last_action is None:
            if np.any(a[0] != 0):
                raise ValueError('First action must hold the measured initial TCP')
            joined = a
        else:
            joined = np.vstack([self.last_action, a])
        if np.max(np.linalg.norm(np.diff(joined[:, :3], axis=0), axis=1), initial=0) > .02 * ACTION_DT:
            raise ValueError('Chunk exceeds 20 mm/s, including the chunk boundary')
        a.setflags(write=False)
        self.chunks[sequence] = a
        self.last_sequence, self.last_action = sequence, a[-1].copy()

    def offset(self, point):
        block = self.chunks.get(point // CHUNK_SIZE)
        if block is None:
            raise RuntimeError('Action chunk underrun; no old-action extrapolation')
        return block[point % CHUNK_SIZE, :3]

    def finish(self, error=None):
        self.error, self.running = error, False
        self.command.setFinished()
        return self.command

    def callback(self):
        try:
            now = self.clock()
            self.callback_count += 1
            if not self.running:
                return self.finish(self.error)
            if now - self.heartbeat > STATE_TIMEOUT or now - self.feedback_time > STATE_TIMEOUT:
                raise RuntimeError('Producer or robot feedback watchdog expired')
            if self.first:
                self.first, self.last_tick = False, now
                return self.command
            gap = now - self.last_tick
            self.max_gap = max(self.max_gap, gap)
            if gap < 0 or gap > CALLBACK_GAP:
                raise RuntimeError('RT callback gap exceeded 20 ms; no catch-up')
            self.last_tick = now
            # Advance exactly one nominal tick, never integrate a delayed wall time.
            self.tick += 1
            sample = self.tick / round(ACTION_DT / DT)
            index = min(int(sample), self.total_points - 1)
            following = min(index + 1, self.total_points - 1)
            fraction = 0 if index == following else sample - index
            offset = self.offset(index) * (1 - fraction) + self.offset(following) * fraction
            target = self.home.copy()
            target[:3, 3] += self.world_to_base @ offset
            self.command.pos = target.ravel().tolist()
            self.target = target
            if sample >= self.total_points - 1:
                self.completed = True
                return self.finish()
            return self.command
        except Exception as exc:
            return self.finish(f'{type(exc).__name__}: {exc}')


def receive(robot, sdk, previous=None, limit=32):
    count = 0
    while robot.updateRobotState(timedelta(0)):
        count += 1
        if count > limit:
            raise RuntimeError('Feedback backlog exceeded bounded drain')
    if not count:
        return previous
    row = dict(received_monotonic=time.monotonic(), drained_frames=count)
    for key, field, size in (
        ('q', sdk.RtSupportedFields.jointPos_m, 7),
        ('dq', sdk.RtSupportedFields.jointVel_m, 7),
        ('tcp', sdk.RtSupportedFields.tcpPose_m, 16),
    ):
        value = sdk.PyTypeVectorDouble()
        if robot.getStateData(field, value, size) != 0:
            raise RuntimeError('Missing feedback field: ' + key)
        row[key] = list(value.get())
        if len(row[key]) != size or not np.isfinite(row[key]).all():
            raise RuntimeError('Invalid measured feedback: ' + key)
    matrix(row['tcp'])
    return row


class ProbeRobot:
    def __init__(self, sdk, host, local, teleop_settings=None, arm_id=None, payload_reference=None):
        self.sdk, self.ec = sdk, {}
        self.robot = sdk.ArRobot()
        self.host, self.local = host, local
        self.teleop_settings = teleop_settings
        self.arm_id = arm_id
        self.payload_reference = payload_reference
        self.payload_report = self.toolset_snapshot = None
        self.connected = self.owned = self.active = self.receiving = False
        self.power_on_confirmed = False
        self.power_off_confirmed = False
        self.rt = self.player = None
        self.early_stop_errors = []
        self.cleanup_warnings = []
        self.cleanup_checks = {}
        self.callback_finish_observed = None

    def call(self, method, *args):
        self.ec.clear()
        try:
            result = method(*args, self.ec)
            check(self.ec)
        except Exception as exc:
            raise RuntimeError(f'{getattr(method, "__name__", "SDK call")}: {exc}') from exc
        return result

    def inspect(self):
        s, r = self.sdk, self.robot
        r.connectToRobot(self.host, self.local)
        self.connected = True
        state = self.call(r.operationState)
        dq = self.call(r.jointVel)
        allowed = (s.OperationState.idle, s.OperationState.rtControlling) if self.teleop_settings else (s.OperationState.idle,)
        if state not in allowed or len(dq) != 7 or not np.isfinite(dq).all() or max(map(abs, dq)) > .01:
            raise RuntimeError(f'Controller must be idle and stationary before ownership: {state}')
        base = self.call(r.baseFrame)
        if len(base) != 6 or not np.isfinite(base).all():
            raise ValueError('Invalid baseFrame')
        effective_base = list(base)
        if self.teleop_settings and self.teleop_settings.get('base_rpy_override_deg') is not None:
            effective_base[3:] = np.radians(self.teleop_settings['base_rpy_override_deg']).tolist()
        world_base = matrix(s.utility.postureToTransArray(effective_base))
        # This one-arm probe uses the verified RIGHT_IP mounting (+90 deg X).
        expected = np.array([[1., 0, 0], [0, 0, -1.], [0, 1., 0]])
        if not self.teleop_settings and rotation_error(world_base[:3, :3], expected) > math.radians(2):
            raise RuntimeError('Selected arm base rotation differs from verified right-arm mounting')
        toolset = self.call(r.toolset)
        tool = toolset.end
        if self.payload_reference:
            from .payload import snapshot, verify_load
            self.toolset_snapshot = snapshot(toolset)
            verify_load(self.toolset_snapshot['load'],self.payload_reference['load'])
        tcp = matrix(s.utility.postureToTransArray(list(tool.trans) + list(tool.rpy)))
        reference = self.call(r.cartPosture, s.CoordinateType.flangeInBase)
        flange = matrix(s.utility.postureToTransArray(list(reference.trans) + list(reference.rpy)))
        home = flange @ tcp
        info = self.call(r.robotInfo)
        result = dict(operation_state=str(state), power_state=str(self.call(r.powerState)),
                      base_pose=base, initial_tcp=home.tolist(), flange_T_tcp=tcp.tolist(),
                      joint_positions=self.call(r.jointPos), joint_velocities=dq,
                      robot_info=dict(model=info.type, version=info.version, joint_num=info.joint_num,
                                      id_sha256=hashlib.sha256(info.id.encode()).hexdigest()),
                      world_convention='X forward / Y left / Z up',
                      arm_identity='user-confirmed ZED-view right arm', hardware_accepted=False)
        self.home, self.tcp, self.reference = home, tcp, reference
        if self.arm_id is not None:
            result.pop('arm_identity')
            result.pop('hardware_accepted')
            result['arm_id'] = self.arm_id
        if self.payload_reference:
            result['toolset'] = self.toolset_snapshot
        self.world_to_base = world_base[:3, :3].T
        return result

    def wait_power(self, expected):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.call(self.robot.powerState) == expected:
                return
            time.sleep(.05)
        raise TimeoutError('Power transition not confirmed')

    def prepare(self, total_points):
        s, r = self.sdk, self.robot
        # Idle and power/safety state are independent. Read again immediately
        # before any mode change, recovery, filter/TCP command or power request.
        power = self.call(r.powerState)
        if power not in (s.PowerState.on, s.PowerState.off):
            raise RuntimeError(f'Start blocked: power_state={power}. '
                'EStop/safety stop must be resolved at the controller by the on-site operator; '
                'no automatic safety reset or enable was attempted.')
        self.owned = True
        self.call(r.setOperateMode, s.OperateMode.automatic)
        self.call(r.setMotionControlMode, s.MotionControlMode.RtCommandMode)
        self.rt = r.getRtMotionController()
        self.call(r.clearServoAlarm)
        self.call(self.rt.automaticErrorRecovery)
        frequency = self.teleop_settings['FILTER_HZ'] if self.teleop_settings else 10.
        self.call(self.rt.setFilterFrequency, frequency, frequency, frequency)
        self.call(self.rt.setEndEffectorFrame, self.tcp.ravel().tolist())
        if self.payload_reference:
            from .payload import configure_rt
            self.payload_report = configure_rt(self)
        self.call(r.setPowerState, True)
        self.wait_power(s.PowerState.on)
        self.power_on_confirmed = True
        reference = self.call(r.cartPosture, s.CoordinateType.flangeInBase)
        if reference.hasElbow and not math.isfinite(reference.elbow):
            raise ValueError('Nonfinite measured elbow angle')
        flange = matrix(s.utility.postureToTransArray(list(reference.trans) + list(reference.rpy)))
        measured = flange @ self.tcp
        if not self.teleop_settings and (np.linalg.norm(measured[:3, 3] - self.home[:3, 3]) > .002
                or rotation_error(measured[:3, :3], self.home[:3, :3]) > math.radians(.5)):
            raise RuntimeError('Robot moved while preparing; inspect before a new run')
        self.home = measured
        command = s.CartesianPosition()
        command.pos = measured.ravel().tolist()
        command.elbow, command.hasElbow = reference.elbow, reference.hasElbow
        command.confData, command.external = list(reference.confData), list(reference.external)
        self.player = ChunkPlayer(measured, self.world_to_base, command, total_points)
        self.receiving = True
        r.startReceiveRobotState(timedelta(milliseconds=8),
                                [s.RtSupportedFields.jointPos_m, s.RtSupportedFields.jointVel_m,
                                 s.RtSupportedFields.tcpPose_m])
        row, deadline = None, time.monotonic() + 3
        while row is None and time.monotonic() < deadline:
            row = receive(r, s, limit=512)
            time.sleep(.002)
        if row is None:
            raise RuntimeError('No measured RT feedback before recording')
        if not self.teleop_settings and np.linalg.norm(matrix(row['tcp'])[:3, 3] - measured[:3, 3]) > .002:
            raise RuntimeError('Measured RT TCP does not match the initial TCP frame')
        if not self.teleop_settings and rotation_error(matrix(row['tcp'])[:3, :3], measured[:3, :3]) > math.radians(.5):
            raise RuntimeError('Measured RT orientation differs from the initial TCP frame')
        return row

    def close(self, progress=None):
        errors = list(self.early_stop_errors)
        self.cleanup_warnings = []
        self.callback_finish_observed = None
        self.cleanup_checks = {
            'stop_move': False if self.active else None,
            'power_off': False if self.owned else None,
            'stop_loop': False if self.active else None,
            'idle_stationary': False if self.owned else None,
            'stop_receive': False if self.receiving else None,
            'disconnect': False if self.connected else None,
        }
        def stage(name):
            if progress is not None:
                try:
                    progress(name)
                except Exception as exc:
                    errors.append('cleanup telemetry: ' + str(exc))
        if self.player:
            self.player.running = False
        if self.active:
            # Let the Python callback finish before entering native shutdown.
            # A native join while a callback is waiting for the GIL can hang.
            finished = getattr(self.player, 'finished', None)
            if finished is not None:
                stage('cleanup_wait_finished_callback')
                self.callback_finish_observed = finished.wait(timeout=.5)
                if not self.callback_finish_observed:
                    # Controller faults can end SDK dispatch before our finish
                    # request. Native teardown below must still complete; an
                    # absent callback alone does not mean teardown failed.
                    self.cleanup_warnings.append('Finished callback was not observed within 0.5 s')
                else:
                    # Event means setFinished() returned, not controller ACK.
                    time.sleep(.01)
            stage('cleanup_stopMove')
            try:
                self.rt.stopMove()
                self.cleanup_checks['stop_move'] = True
            except Exception as exc:
                errors.append('stopMove: ' + str(exc))
        if self.owned:
            # Confirm power off BEFORE stopLoop, which has hung in this SDK.
            stage('cleanup_power_off')
            try:
                self.call(self.robot.setPowerState, False)
                self.wait_power(self.sdk.PowerState.off)
                self.power_off_confirmed = True
                self.cleanup_checks['power_off'] = True
                stage('cleanup_power_off_confirmed')
            except Exception as exc:
                errors.append(str(exc))
        if self.active:
            stage('cleanup_stopLoop')
            try:
                self.rt.stopLoop()
                self.cleanup_checks['stop_loop'] = True
            except Exception as exc:
                errors.append('stopLoop: ' + str(exc))
        if self.owned:
            stage('cleanup_idle')
            try:
                self.call(self.robot.setMotionControlMode, self.sdk.MotionControlMode.Idle)
                deadline, stable = time.monotonic() + 3, 0
                while time.monotonic() < deadline:
                    dq = self.call(self.robot.jointVel)
                    state = self.call(self.robot.operationState)
                    stable = stable + 1 if (len(dq) == 7 and np.isfinite(dq).all()
                        and max(map(abs, dq)) < .01 and state == self.sdk.OperationState.idle) else 0
                    if stable >= 3:
                        break
                    time.sleep(.05)
                if stable < 3:
                    raise RuntimeError('Idle/stationary state not confirmed during cleanup')
                self.cleanup_checks['idle_stationary'] = True
            except Exception as exc:
                errors.append(str(exc))
        if self.receiving:
            stage('cleanup_stop_receive')
            try:
                self.robot.stopReceiveRobotState()
                self.cleanup_checks['stop_receive'] = True
            except Exception as exc:
                errors.append(str(exc))
        if self.connected:
            stage('cleanup_disconnect')
            try:
                self.call(self.robot.disconnectFromRobot)
                self.cleanup_checks['disconnect'] = True
            except Exception as exc:
                errors.append(str(exc))
        return errors


def execute(probe, actions, phases, endpoints, output, *, on_feedback=None, on_chunk=None):
    feedback = probe.prepare(len(actions))
    player = probe.player
    submitted, records = [], []
    verified = {}
    started = time.monotonic()

    def publish():
        needed = min(math.ceil(len(actions) / CHUNK_SIZE),
                     int(player.tick * DT / ACTION_DT) // CHUNK_SIZE + 2)
        while player.last_sequence + 1 < needed:
            sequence = player.last_sequence + 1
            block = actions[sequence * CHUNK_SIZE:(sequence + 1) * CHUNK_SIZE]
            now = time.monotonic()
            player.submit(sequence, block, now)
            submitted.append(dict(sequence=sequence, created_monotonic=now,
                                  action_dt_s=ACTION_DT, actions=block.tolist()))
            if on_chunk is not None:
                on_chunk(submitted[-1])
        oldest = int(player.tick * DT / ACTION_DT) // CHUNK_SIZE - 1
        for key in list(player.chunks):
            if key < oldest:
                del player.chunks[key]

    publish()
    player.heartbeat = player.feedback_time = time.monotonic()
    probe.rt.setControlLoopCar(player.callback)
    probe.active = True
    probe.rt.startMove(probe.sdk.RtControllerMode.cartesianPosition)
    feedback = receive(probe.robot, probe.sdk, feedback, limit=512)
    player.heartbeat = time.monotonic()
    player.feedback_time = feedback['received_monotonic']
    probe.rt.startLoop(False)
    try:
        while player.running:
            now = time.monotonic()
            player.heartbeat = now
            publish()
            latest = receive(probe.robot, probe.sdk, feedback)
            if latest is not feedback:
                feedback = latest
                player.feedback_time = feedback['received_monotonic']
                actual = matrix(feedback['tcp'])
                target = player.target.copy()
                error = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
                angle = rotation_error(actual[:3, :3], player.home[:3, :3])
                actual_world = player.world_to_base.T @ (actual[:3, 3] - player.home[:3, 3])
                index = min(int(player.tick * DT / ACTION_DT), len(actions) - 1)
                records.append(dict(**feedback, tick=player.tick, point=index, phase=phases[index],
                    target_tcp=target.ravel().tolist(), measured_offset_world_m=actual_world.tolist(),
                    tracking_error_m=error, orientation_error_rad=angle))
                if on_feedback is not None:
                    on_feedback(records[-1])
                if (error > MAX_TRACKING_ERROR or angle > MAX_ORIENTATION_ERROR
                        or max(map(abs, feedback['dq'])) > MAX_JOINT_SPEED
                        or np.linalg.norm(actual_world) > .06):
                    raise RuntimeError('Measured tracking, orientation, joint speed or envelope limit exceeded')
                for endpoint in endpoints:
                    # Check the final half-second at each target, before the next leg.
                    if endpoint['end_index'] - 10 <= index <= endpoint['end_index']:
                        endpoint_error = float(np.linalg.norm(actual_world - endpoint['offset_world_m']))
                        if endpoint_error < .002 and max(map(abs, feedback['dq'])) < .01:
                            verified[endpoint['name']] = dict(**endpoint, measured_offset_world_m=actual_world.tolist(),
                                                              error_m=endpoint_error, tick=player.tick)
            if probe.rt.hasMotionError():
                raise RuntimeError('Controller reports a real-time motion error')
            if now - started > (len(actions) - 1) * ACTION_DT * 2 + 5:
                raise TimeoutError('Finite probe exceeded wall-clock time budget')
            time.sleep(.002)
        if player.error:
            raise RuntimeError(player.error)
        if not player.completed or len(verified) != 4:
            raise RuntimeError('Motion ended without all four measured endpoints')
        return dict(status='passed', elapsed_wall_s=time.monotonic() - started,
                    endpoint_checks=verified, max_tracking_error_m=max(r['tracking_error_m'] for r in records),
                    max_orientation_error_rad=max(r['orientation_error_rad'] for r in records),
                    feedback_records=len(records), submitted_chunks=len(submitted),
                    callback_count=player.callback_count, max_callback_gap_s=player.max_gap,
                    physical_motion_verified=True)
    finally:
        # Stop motion and callback dispatch before serializing/waiting on storage.
        player.running = False
        for operation in (probe.rt.stopMove, probe.rt.stopLoop):
            try:
                operation()
            except Exception as exc:
                probe.early_stop_errors.append(str(exc))
        if not probe.early_stop_errors:
            probe.active = False
        for name, values in [('chunks.json', submitted), ('feedback.json', records)]:
            (output / name).write_text(json.dumps(values, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('plan', 'observe', 'execute'), default='plan')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sdk-root', type=Path, default=ROOT / 'xcore/xcoresdk_python-v0.7.1.ar_6')
    parser.add_argument('--host-env', default='LUOSHI_CHUNK_HOST')
    parser.add_argument('--local-env', default='LUOSHI_CHUNK_LOCAL_HOST')
    args = parser.parse_args()
    output, sdk_root = args.output.resolve(), args.sdk_root.resolve()
    if output == ROOT / 'xcore' or (ROOT / 'xcore') in output.parents:
        parser.error('Write results outside the protected xcore directory')
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    actions, phases, endpoints = build_plan()
    plan = dict(action_semantics='absolute offset from initial TCP; world xyz metres + zero rotation vector',
                action_shape=list(actions.shape), action_dt_s=ACTION_DT, chunk_size=CHUNK_SIZE,
                sdk_callback_dt_s=DT, nominal_seconds=(len(actions) - 1) * ACTION_DT,
                endpoint_targets=endpoints, max_speed_m_s=float(np.max(np.linalg.norm(
                    np.diff(actions[:, :3], axis=0), axis=1)) / ACTION_DT),
                purpose='scripted policy-output smoke test, not human demonstrations or learned rollout')
    (output / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    np.savez_compressed(output / 'planned-actions.npz', actions=actions, phases=np.array(phases))
    if args.mode == 'plan':
        print(json.dumps(dict(status='offline_plan_only', **plan), indent=2))
        return
    host, local = os.environ.get(args.host_env), os.environ.get(args.local_env)
    if not host or not local or host == local:
        raise ValueError('Distinct robot and local addresses must be provided through environment variables')
    sys.path.insert(0, str(sdk_root))
    from Release.linux import xCoreSDK_python as sdk
    sdk_path = Path(sdk.__file__).resolve()
    if sdk_root not in sdk_path.parents:
        raise RuntimeError('SDK was imported from an unexpected location')
    probe, result = ProbeRobot(sdk, host, local), dict(status='failed', physical_motion_verified=False)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        initial = probe.inspect()
        (output / 'initial-state.json').write_text(json.dumps(initial, indent=2) + '\n')
        print('Inspected user-confirmed right arm; controller is idle; base rotation matches +90 deg X; '
              f'power_state={initial["power_state"]}.', flush=True)
        if args.mode == 'execute':
            print('Executing LEFT 5 cm -> RIGHT 5 cm -> UP 5 cm -> DOWN 5 cm; fixed orientation.', flush=True)
            result = execute(probe, actions, phases, endpoints, output)
        else:
            result['status'] = 'observed_only'
            result['power_state'] = initial['power_state']
            result['power_state_allows_start'] = initial['power_state'] in (
                str(sdk.PowerState.on), str(sdk.PowerState.off))
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        errors = probe.close()
        result.update(cleanup_errors=errors, cleanup_confirmed=not errors,
                      cleanup_warnings=probe.cleanup_warnings, cleanup_checks=probe.cleanup_checks,
                      callback_finish_observed=probe.callback_finish_observed,
                      sdk_sha256=hashlib.sha256(sdk_path.read_bytes()).hexdigest(), mode=args.mode)
        if errors:
            result['status'] = 'failed'
        (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)
    if result['status'] == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
