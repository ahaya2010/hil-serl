#!/usr/bin/env python3
"""20 Hz acquisition; optional keyboard/gripper controls and native trajectory backend.

Read-only unless --execute is explicit. No homing, recovery or load changes.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from queue import Queue, Empty, Full
import shutil
import signal
import sys
from threading import Lock, current_thread, main_thread
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))

import numpy as np
import cv2

from nubelax.policy_schema import pack_state, shift_wrench
from tabletop_pick.cameras import crop_rgb
from usb_insertion.mouse import MouseGate, MouseSample, SpaceMouseInput
from usb_insertion.recording import EpisodeWriter, atomic_json
from usb_insertion.session_lock import hardware_session
from usb_insertion.sources import (NativeBridge, Worker, communication_diagnosis, native_environment, network_report,
                                   network_snapshot, realsense_worker, zed_worker)
from usb_insertion.teleop_controls import GripperBridge, GripperIntent, Keyboard
from usb_insertion.timing import (Aligner, CameraPause, CameraTimingError, ObservationPause,
                                  PeriodicClock, Sample, SensorBuffer, TimingError)


def simulated_sensors(buffer):
    def acquire(stop):
        start = time.monotonic_ns()
        sequence = 0
        while not stop.is_set():
            stamp = time.monotonic_ns()
            pose = np.eye(4)
            pose[:3, 3] = [.5, 0., .3]
            buffer.append(Sample('robot', sequence, stamp, (stamp-start)/1e6,
                'sim_ms', dict(q=[0.]*7, dq=[0.]*7, O_T_EE=pose.flatten(order='F').tolist(),
                O_dP_EE=[0.]*6, K_F_ext_hat_K=[0.]*6, EE_T_K=np.eye(4).flatten(order='F').tolist())))
            if sequence % 3 == 0:
                for index, camera in enumerate(('wrist_1', 'side_policy')):
                    image = np.full((128, 128, 3), (sequence+index)%255, np.uint8)
                    buffer.append(Sample(camera, sequence, stamp, (stamp-start)/1e6,
                                         'sim_ms', dict(rgb=image)))
            sequence += 1
            stop.wait(.01)
    return Worker(acquire, 'synthetic-sensors')


def observation(state, frames, config, gripper_state=None):
    ee = np.asarray(state.data['O_T_EE']).reshape(4, 4, order='F')
    tcp = ee @ np.asarray(config['EE_T_TCP']).reshape(4, 4, order='F')
    sensor = ee @ np.asarray(state.data['EE_T_K']).reshape(4, 4, order='F')
    twist = np.asarray(state.data['O_dP_EE']).copy()
    twist[:3] += np.cross(twist[3:], tcp[:3, 3]-ee[:3, 3])
    wrench = shift_wrench(np.asarray(state.data['K_F_ext_hat_K'])-config['wrench_bias_K'], sensor, tcp[:3, 3])
    width = gripper_state['width_m'] if gripper_state is not None else config['gripper_width_m']
    arrays = dict(state=pack_state(tcp[:3, 3], tcp[:3, :3], twist, wrench, width))
    for key, frame in frames.items():
        arrays[key] = crop_rgb(frame.data['rgb'], config.get('rois', {}).get(key))
        if config.get('save_raw', True):
            arrays[key+'_rgb_raw'] = frame.data['rgb']
            if 'depth_raw' in frame.data:
                arrays[key+'_depth_raw'] = frame.data['depth_raw']
    if 'side_policy' in frames:
        arrays['side_classifier'] = crop_rgb(frames['side_policy'].data['rgb'], config.get('rois', {}).get('side_classifier'))
    return arrays


def validate_config(config, execute=False):
    if config.get('input_enable_mode', 'hold') not in ('hold', 'toggle'):
        raise ValueError('Invalid input_enable_mode')
    if type(config.get('translation_only', False)) is not bool:
        raise ValueError('translation_only must be a boolean')
    mode = config.get('input_motion_mode', 'all')
    if mode not in ('all', 'translation', 'rotation'):
        raise ValueError('Invalid input_motion_mode')
    if mode == 'rotation' and config.get('translation_only', False):
        raise ValueError('Rotation mode conflicts with translation-only configuration')
    tcp = np.asarray(config['EE_T_TCP'], dtype=float)
    bias = np.asarray(config['wrench_bias_K'], dtype=float)
    width = config['gripper_width_m']
    if tcp.shape != (16,) or not np.isfinite(tcp).all():
        raise ValueError('EE_T_TCP needs 16 finite column-major values')
    tcp = tcp.reshape(4,4,order='F')
    rotation = tcp[:3,:3]
    if (not np.allclose(tcp[3],[0,0,0,1],atol=1e-8,rtol=0)
            or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6,rtol=0)
            or abs(np.linalg.det(rotation)-1)>1e-6):
        raise ValueError('EE_T_TCP is not a rigid transform')
    if bias.shape != (6,) or not np.isfinite(bias).all():
        raise ValueError('wrench_bias_K needs six finite values')
    if not isinstance(width,(int,float)) or not np.isfinite(width) or not 0<=width<=.08:
        raise ValueError('Provide the fixed Franka Hand width in meters (0..0.08)')
    if execute and config.get('calibration_status') not in ('reviewed_free_space','reviewed_task'):
        raise ValueError('Review acquisition TCP, wrench bias and fixed gripper width before motion')


def source_fingerprints():
    paths = [Path(__file__), ROOT/'serl_robot_infra/nubelax/policy_schema.py',
             ROOT/'serl_robot_infra/tabletop_pick/cameras.py',
             ROOT/'serl_robot_infra/franka_env/spacemouse/pyspacemouse.py']
    paths += sorted((ROOT/'serl_robot_infra/usb_insertion').glob('*.py'))
    paths += sorted((ROOT/'serl_robot_infra/usb_insertion').glob('*.cpp'))
    paths += sorted((ROOT/'serl_robot_infra/usb_insertion').glob('*.hpp'))
    return {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def acknowledged_command(request, acknowledgement):
    if (acknowledgement.get('accepted_sequence') != request['sequence']
            or acknowledgement.get('sent_monotonic_ns') != request['sent_monotonic_ns']):
        raise ValueError('Backend acknowledgement does not match the sent command')
    # Both messages deliberately contain the send timestamp. Multiple **kwargs
    # in dict(...) reject that overlap, even when the values are identical.
    return {**request, **acknowledgement, 'accepted': True, 'sent_to_robot': True}


def restrict_action(action, translation_only, motion_mode='all'):
    if motion_mode not in ('all', 'translation', 'rotation'):
        raise ValueError('Invalid input motion mode')
    if translation_only and motion_mode == 'rotation':
        raise ValueError('Rotation mode conflicts with translation-only configuration')
    selected = np.asarray(action, dtype=float).copy()
    if translation_only or motion_mode == 'translation':
        selected[3:] = 0.
    if motion_mode == 'rotation':
        selected[:3] = 0.
    return selected


def start_cameras(buffer, config, workers, timeout_s=20.):
    """Serialize SDK startup; concurrent UVC enumeration can claim the same nodes."""
    deadline = time.monotonic() + timeout_s
    for source in config['cameras']:
        if source == 'wrist_1':
            workers.append(realsense_worker(buffer, config['d405_serial']))
        elif source == 'side_policy':
            workers.append(zed_worker(buffer, config.get('zed_serial')))
        else:
            raise ValueError(f'Unknown camera: {source}')
        # Wait for a published image, not just a spawned initialization thread.
        while not buffer.snapshot(time.monotonic_ns()).get(source):
            for worker in workers:
                worker.check()
            if time.monotonic() > deadline:
                raise TimeoutError(f'{source}: camera startup timed out')
            time.sleep(.01)


@contextmanager
def shutdown_interrupt_guard():
    """Finish bounded device shutdown and data flush even if Ctrl-C arrives here."""
    if current_thread() is not main_thread():
        yield
        return
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def run(args):
    config = json.loads(args.config.read_text()) if args.config else dict(
        EE_T_TCP=np.eye(4).flatten(order='F').tolist(), wrench_bias_K=[0.]*6,
        gripper_width_m=0., save_raw=False)
    if not args.simulate and not args.config:
        raise ValueError('Real acquisition needs explicit configuration (TCP/width/bias/cameras)')
    config['input_motion_mode'] = (getattr(args, 'motion_mode', None)
                                   or config.get('input_motion_mode', 'all'))
    validate_config(config,args.execute)
    hold_only = getattr(args, 'hold_only', False)
    finish_on_stop = getattr(args, 'finish_on_stop_button', False)
    gripper_enabled = bool(config.get('gripper', {}).get('enabled', False))
    if gripper_enabled and not args.execute:
        raise ValueError('Live gripper feedback requires --execute')
    if hold_only and not args.execute:
        raise ValueError('--hold-only requires --execute')
    if finish_on_stop and not args.execute:
        raise ValueError('--finish-on-stop-button requires --execute')
    if args.execute and (args.simulate or not args.limits or (args.no_mouse and not hold_only)):
        raise ValueError('--execute requires real mouse, real sensors and reviewed --limits')
    if args.execute:
        limits = json.loads(args.limits.read_text())
        if not limits.get('reviewed') or limits['EE_T_TCP'] != config['EE_T_TCP']:
            raise ValueError('Motion limits unreviewed or TCP differs from acquisition config')
        if limits.get('translation_only', False) != config.get('translation_only', False):
            raise ValueError('Translation-only mode differs between input and native limits')
        if set(config['cameras']) != {'wrist_1', 'side_policy'}:
            raise ValueError('Live motion requires both cameras')
    smooth_motion = args.execute and limits.get('profile') == 'wide-teleop-v2'
    toggle = config.get('input_enable_mode', 'hold') == 'toggle'
    if toggle and args.execute and not smooth_motion:
        raise ValueError('Toggle input requires the smooth wide-teleop-v2 backend')
    toggle_recording = toggle and smooth_motion and not hold_only
    cameras = ('wrist_1', 'side_policy') if args.simulate else tuple(config['cameras'])
    if set(cameras)-{'wrist_1', 'side_policy'} or not cameras:
        raise ValueError('Invalid camera selection')
    # Small image conversions/crops do not need a process-wide pool of 24
    # OpenCV workers competing with camera SDK and control IPC threads.
    cv2.setNumThreads(1)
    buffer, aligner = SensorBuffer(capacity=64), Aligner(cameras=cameras)
    workers, bridge, gripper, keyboard = [], None, None, None
    latest_mouse, mouse_lock = [MouseSample(np.zeros(6), (0,0), 0,0)], Lock()
    gate = MouseGate(hold_button_index=config.get('hold_button_index', 0),
                     stop_button_index=config.get('stop_button_index', 1),
                     enable_mode=config.get('input_enable_mode', 'hold'),
                     deadzone_mode=config.get('input_deadzone_mode', 'hard'))
    queue = Queue(maxsize=8)
    writer = EpisodeWriter(args.output, dict(simulated=args.simulate, motion_enabled=args.execute,
        acquisition_config=config, gripper_source='live_franka_hand' if gripper_enabled else 'configured_fixed_width',
        action_semantics=('normalized_base_cartesian_velocity_to_c2_quintic'
                          if smooth_motion else 'normalized_base_cartesian_input_to_fr3_usb_ik'),
        action_dimensions=7 if gripper_enabled else 6,
        gripper_action_mapping={'-1': 'open', '0': 'no_command', '1': 'close'} if gripper_enabled else None,
        gripper_action_timing=('one_shot_when_ack_received; submission_saved_as_gripper_request'
                               if gripper_enabled else None),
        hold_only=hold_only,
        recording_pause_policy=('left_click_toggle_keep_braking_and_explicit_gripper_actions'
                                if toggle_recording else None),
        camera_gap_policy=(dict(action='zero_input_until_fresh_and_settled', timeout_s=3.,
                                fresh_pairs_required=3, require_release_to_rearm=True)
                           if smooth_motion else None),
        opencv_threads=cv2.getNumThreads(),
        source_sha256=source_fingerprints(),
        robot_host_recorded=False, limits=json.loads(args.limits.read_text()) if args.limits else None))

    def write(stop):
        while not stop.is_set() or not queue.empty():
            try:
                arrays, metadata = queue.get(timeout=.1)
            except Empty:
                continue
            writer.append(arrays, metadata)
            queue.task_done()
    writer_worker = Worker(write, 'episode-writer')
    failure, count, times = None, 0, []
    operator_events = []
    gripper_intent = GripperIntent(operator_events)
    camera_pause = CameraPause()
    observation_pause = ObservationPause()
    input_fault = None
    network_before = None
    network_health = None
    completion_reason = 'duration_complete'
    try:
        if getattr(args, 'keyboard', False):
            keyboard = Keyboard(required=gripper_enabled and not hold_only)
        elif gripper_enabled:
            raise ValueError('Gripper control requires --keyboard')
        if args.simulate:
            workers.append(simulated_sensors(buffer))
        else:
            start_cameras(buffer, config, workers)
            if not args.no_mouse:
                def read_mouse(stop):
                    mouse = SpaceMouseInput()
                    try:
                        while not stop.is_set():
                            sample = mouse.poll()
                            with mouse_lock:
                                latest_mouse[0] = sample
                            stop.wait(.005)
                    finally:
                        mouse.close()
                workers.append(Worker(read_mouse, 'spacemouse'))
            # Check image transformations before creating a motion session.
            history = buffer.snapshot(time.monotonic_ns())
            for key in cameras:
                crop_rgb(history[key][-1].data['rgb'], config.get('rois', {}).get(key))
            if 'side_policy' in cameras:
                crop_rgb(history['side_policy'][-1].data['rgb'], config.get('rois', {}).get('side_classifier'))
            binary = getattr(args, 'native_binary', None) or args.native_dir/'native/fr3_usb_bridge'
            network_before = network_snapshot()
            atomic_json(args.output/'network-start.json', network_before)
            if gripper_enabled:
                gripper = GripperBridge(binary, args.config, args.output, native_environment(args.native_dir))
                deadline = time.monotonic()+5
                while True:
                    gripper.check()
                    try:
                        gripper.sample(time.monotonic_ns())
                        break
                    except RuntimeError:
                        if time.monotonic()>deadline:
                            raise TimeoutError('No fresh gripper state before arm startup')
                        time.sleep(.01)
            bridge = NativeBridge(buffer, binary, args.output/'native.log',
                                  native_environment(args.native_dir), args.limits if args.execute else None)
        # Warm up timing history. Motion startup accepts only zero/disabled packets.
        deadline, startup_seq = time.monotonic()+15, 0
        while True:
            for worker in workers:
                worker.check()
            if bridge:
                bridge.worker.check()
                if args.execute and buffer.snapshot(time.monotonic_ns()).get('robot'):
                    bridge.command(startup_seq, np.zeros(6), False)
                    bridge.acknowledgement(startup_seq)
                    startup_seq += 1
            try:
                aligner.select(buffer, time.monotonic_ns())
                break
            except TimingError:
                if time.monotonic()>deadline:
                    raise TimeoutError('No valid aligned observation after startup')
                time.sleep(.05)
        if args.execute and limits.get('profile') in ('wide-teleop-v1', 'wide-teleop-v2'):
            if bridge.session is None:
                raise RuntimeError('Wide backend did not report its startup TCP workspace')
            atomic_json(args.output/'control-session.json', bridge.session)
            resolved = bridge.session['resolved_limits']
            origin = np.asarray(resolved['reviewed_reference_pose'])[12:15]
            print(f'本轮 TCP 原点（基坐标 m）: {origin.round(6)}；'
                  f'范围 {resolved["workspace_offset_low"]} .. {resolved["workspace_offset_high"]} m'
                  if smooth_motion else
                  f'本轮 TCP 原点（基坐标 m）: {origin.round(6)}；半径 {resolved["session_radius_m"]*1000:g} mm',
                  flush=True)
        clock = PeriodicClock(time.monotonic_ns()+50_000_000)
        next_sequence = startup_seq
        end = time.monotonic()+args.seconds if args.seconds else None
        if toggle:
            # Consume buttons observed during startup; only subsequent clicks
            # may enable motion. A held startup button still requires release.
            with mouse_lock:
                gate.prime(latest_mouse[0], time.monotonic_ns())
        if args.execute:
            print('READY: zero-input hold check.' if hold_only else
                  'READY: 已暂停；单击左键开始/暂停遥操作采集，无需按住；右键停止保存。' if toggle else
                  'READY: 先松开按钮；按住左键并推拉旋钮运动，松开左键保持；右键或 Ctrl-C 结束。', flush=True)
            if finish_on_stop:
                print('右键：停止输入并正常保存本段；Ctrl-C：中断本段。', flush=True)
            if keyboard:
                print('键盘 1=平移，2=旋转，3=六轴；q=保存结束。切模式请先暂停。' if toggle else
                      '键盘 1=平移，2=旋转，3=六轴；q=保存结束。切模式请先松左键。', flush=True)
            if gripper:
                print('c=闭合抓取，o=打开（自动暂停并停稳后执行）；x=取消/停止夹爪；夹爪动作会单独记录。' if toggle else
                      '松左键并停稳后：c=闭合抓取，o=打开，x=停止夹爪。', flush=True)
            if config.get('translation_only', False) or config['input_motion_mode'] == 'translation':
                print('当前仅平移：旋钮的转动输入被禁用。', flush=True)
            elif config['input_motion_mode'] == 'rotation':
                print('当前仅旋转：旋钮的平移输入被禁用。', flush=True)
        else:
            print('READY: 只读采集，机械臂不会跟随鼠标运动。', flush=True)
        print(f'数据自动保存至: {args.output.resolve()}', flush=True)
        if args.execute:
            print(f'本轮 {args.seconds:g} 秒，从 READY 开始计时（包含等待按键的时间）。' if end is not None else
                  '持续运行：不按时长退出；右键或 Ctrl-C 结束，异常保护仍生效。', flush=True)
        last_input_reason = None
        last_workspace_limited = False
        last_planner_status = None
        next_countdown = time.monotonic()+5
        initial_position = None
        finishing = False
        finish_started = None
        last_settled = True
        last_gripper_result = None
        terminal_pending = terminal_saved = False
        paused_and_settled = True
        gripper_capture_tail = 0
        while end is None or time.monotonic()<end or smooth_motion:
            wait=(clock.next_ns-time.monotonic_ns())/1e9
            if wait>0:
                time.sleep(wait)
            cutoff = time.monotonic_ns()
            tick = clock.advance(cutoff)
            for worker in workers:
                worker.check()
            writer_worker.check()
            if bridge:
                bridge.worker.check()
            if gripper:
                gripper.check()
            if count % 40 == 0 and shutil.disk_usage(args.output).free < 2_000_000_000:
                raise RuntimeError('Less than 2 GB free disk space')
            camera_error = None
            try:
                state, frames, timing = aligner.select(buffer, cutoff)
            except CameraTimingError as error:
                if not smooth_motion:
                    raise
                # Camera waiting must not relax freshness of robot feedback.
                state = aligner.robot(buffer, cutoff)
                frames, timing, camera_error = None, None, error
            was_paused = camera_pause.active is not None
            recovered = camera_pause.observe(cutoff, error=camera_error, frames=frames,
                                            settled=last_settled) if smooth_motion else None
            camera_paused = camera_pause.active is not None
            if camera_paused or was_paused:
                gate.pause()
            if camera_paused:
                terminal_pending = False
                if not was_paused:
                    print(f'相机暂不可用：{camera_error}；平滑制动等待，缺帧单独记录。', flush=True)
            elif recovered:
                print('相机已恢复且机械臂停稳：保持暂停，请单击左键继续遥操作采集。' if toggle else
                      '相机已恢复且机械臂停稳：请松开左键，再按住继续；本段采集保留。', flush=True)
            gripper_state = gripper.sample(cutoff) if gripper else None
            if gripper_state:
                if timing is not None:
                    timing['gripper'] = {'host_received_monotonic_ns': gripper_state['received_ns'],
                                         'age_ms': gripper_state['age_ms']}
                result = gripper_state.get('last_result')
                if result and result['sequence'] != last_gripper_result:
                    status = '成功' if result.get('success') else '未成功'
                    print(f'夹爪 {result["command"]} {status}；'
                          f'实测开度 {gripper_state["width_m"]*1000:.1f} mm；'
                          f'抓取状态 {gripper_state.get("is_grasped")} '
                          f'{result.get("error", "")}', flush=True)
                    last_gripper_result = result['sequence']
                    gripper_capture_tail = 2  # Preserve completion and its next observation.
            if terminal_pending and not camera_paused:
                arrays = observation(state, frames, config, gripper_state)
                arrays.update(proposed_action=np.zeros(6), selected_action=np.zeros(6),
                              effective_action=np.zeros(6))
                terminal = dict(timing=timing, tick=tick, robot_raw=state.data,
                    terminal_observation=True,
                    command=dict(accepted=False, sent_to_robot=False, reason='terminal_observation'))
                if gripper:
                    arrays['gripper_action'] = np.asarray(0.)
                    terminal.update(gripper=gripper_state, gripper_command=None)
                queue.put_nowait((arrays, terminal))
                count += 1
                terminal_saved = True
                break
            pose = np.asarray(state.data['O_T_EE']).reshape(4, 4, order='F')
            tcp = pose @ np.asarray(config['EE_T_TCP']).reshape(4, 4, order='F')
            position = tcp[:3, 3]
            if initial_position is None:
                initial_position = (np.asarray(bridge.session['resolved_limits']['reviewed_reference_pose'])[12:15]
                                    if bridge and bridge.session else position.copy())
            if args.execute and time.monotonic()>=next_countdown:
                displacement = np.linalg.norm(position-initial_position)*1000
                wrench = np.asarray(state.data['K_F_ext_hat_K'])
                duration_status = f'剩余 {max(0, end-time.monotonic()):.0f} 秒' if end is not None else '持续运行'
                print(f'{duration_status} | 距起点 {displacement:.2f} mm | '
                      f'估计力 {np.linalg.norm(wrench[:3]):.2f} N / '
                      f'力矩 {np.linalg.norm(wrench[3:]):.2f} Nm', flush=True)
                next_countdown += 5
            with mouse_lock:
                mouse = latest_mouse[0]
            input_sampled_ns = time.monotonic_ns()
            proposed, selected, input_reason = gate.select(mouse, input_sampled_ns)
            keys = keyboard.poll() if keyboard else ''
            pressed = bool(mouse.buttons[gate.hold_button_index])
            input_active = gate.enabled if toggle else pressed
            gripper_action, gripper_command, gripper_request = 0., None, None
            duration_complete = smooth_motion and end is not None and time.monotonic() >= end
            operator_finish = finish_on_stop and (input_reason == 'stop_button' or 'q' in keys)
            gripper_blocked = (hold_only or finishing or duration_complete or camera_paused
                               or input_reason in ('stop_button', 'invalid_input_time', 'stale_motion')
                               or 'q' in keys)
            if gripper_blocked:
                gripper_intent.cancel(input_sampled_ns, 'control_unavailable_or_finishing')
            for key in keys:
                if key in '123':
                    mode = {'1': 'translation', '2': 'rotation', '3': 'all'}[key]
                    if input_active or not last_settled or (config.get('translation_only') and mode == 'rotation'):
                        print('模式未切换：请先暂停并停稳，并检查部署是否禁用旋转。' if toggle else
                              '模式未切换：请松左键并停稳，并检查部署是否禁用旋转。', flush=True)
                    else:
                        config['input_motion_mode'] = mode
                        print(f'输入模式: {mode}', flush=True)
                if key in 'cox':
                    operation = {'c': 'close', 'o': 'open', 'x': 'stop'}[key]
                    gripper_intent.event('key_received', input_sampled_ns, operation, key=key)
                    if not gripper or gripper_blocked:
                        gripper_intent.event('rejected', input_sampled_ns, operation,
                                             reason='gripper_disabled' if not gripper else 'control_unavailable_or_finishing')
                        print('夹爪请求未执行：夹爪未启用、控制暂不可用或会话正在结束。', flush=True)
                        continue
                    if key == 'x':
                        gripper_intent.cancel(input_sampled_ns, 'operator_cancel')
                    elif toggle and smooth_motion:
                        intent = gripper_intent.request(operation, input_sampled_ns, busy=gripper.busy)
                        gate.pause()
                        selected = np.zeros(6)
                        input_active = False
                        if intent['status'] == 'waiting_for_arm':
                            print(f'收到 {key}：先平滑暂停机械臂，停稳后'
                                  f'{"闭合" if key == "c" else "打开"}夹爪；无需再按一次。', flush=True)
                        elif intent['status'] == 'rejected':
                            print('夹爪正在执行上一条命令，本次请求未排队。', flush=True)
                        continue
                    if key != 'x' and (input_active or not last_settled or gripper.busy or
                                      np.max(np.abs(state.data['dq'])) >= .01):
                        print('夹爪未动作：先单击左键暂停，等待机械臂/夹爪停稳后再按 c/o。' if toggle else
                              '夹爪未动作：松左键，等待机械臂/夹爪停稳后再按 c/o。', flush=True)
                    else:
                        gripper_request = gripper.submit(operation)
                        gate.pause()
                        selected = np.zeros(6)
                        print(f'夹爪请求已提交: {operation}', flush=True)
                        break  # One discrete gripper command per recorded step.
            if gripper_intent.pending:
                gate.pause()
                selected = np.zeros(6)
                input_reason = 'gripper_wait'
                operation = gripper_intent.take_ready(input_sampled_ns,
                    settled=last_settled and state.data.get('motion_settled', True),
                    max_joint_speed=float(np.max(np.abs(state.data['dq']))), busy=gripper.busy)
                if operation:
                    gripper_request = gripper.submit(operation)
                    gripper_intent.event('submitted', time.monotonic_ns(), operation,
                                         request=gripper_request)
                    print(f'机械臂已停稳，已提交夹爪 {operation}；等待回执期间继续采集。', flush=True)
                elif not gripper_intent.pending:
                    print('3 秒内未确认机械臂停稳，夹爪请求已取消；停稳后可重新按 c/o。', flush=True)
            if gripper:
                gripper_ack = gripper.poll_acknowledgement()
                if gripper_ack:
                    operation = gripper_ack['command']
                    gripper_intent.event('accepted' if gripper_ack['accepted'] else 'rejected',
                        time.monotonic_ns(), operation, acknowledgement=gripper_ack)
                    if gripper_ack['accepted']:
                        gripper_command = gripper_ack
                        gripper_action = {'close': 1., 'open': -1., 'stop': 0.}[operation]
                        gate.pause()
                        selected = np.zeros(6)
                        label = {'close': '闭合', 'open': '打开', 'stop': '停止'}[operation]
                        detail = ''
                        if 'target_width_m' in gripper_ack:
                            detail = (f'；实测开度 {gripper_state["width_m"]*1000:.2f} mm'
                                      f' → 目标 {gripper_ack["target_width_m"]*1000:.2f} mm')
                        print(f'夹爪{label}回执已确认{detail}；机械臂保持。', flush=True)
                    else:
                        print(f'夹爪请求未接受: {operation}；保持暂停，可重新操作。', flush=True)
            if input_reason == 'invalid_input_time' or (input_reason == 'stop_button' and not operator_finish):
                input_fault = dict(reason=input_reason, buttons=mouse.buttons,
                    hold_button_index=gate.hold_button_index, stop_button_index=gate.stop_button_index,
                    sampled_monotonic_ns=input_sampled_ns, motion_received_ns=mouse.motion_received_ns,
                    packet_received_ns=mouse.packet_received_ns)
                raise RuntimeError('SpaceMouse stop button pressed' if input_reason == 'stop_button'
                                   else 'SpaceMouse input timestamp is in the future')
            if operator_finish:
                completion_reason = 'operator_finish_button'
            if operator_finish or duration_complete:
                finishing = True
                if finish_started is None:
                    finish_started = time.monotonic()
            if finishing:
                selected = np.zeros(6)
                input_reason = 'operator_finish'
                if time.monotonic()-finish_started > 12:
                    raise TimeoutError('Smooth finish/gripper did not settle within 12 seconds')
            elif gripper and (gripper.busy or gripper_command):
                selected = np.zeros(6)
                input_reason = 'gripper_busy'
                gate.pause()
            if hold_only:
                selected = np.zeros(6)
                input_reason = 'hold_only'
            if camera_paused:
                selected = np.zeros(6)
                input_reason = 'camera_wait'
                gate.pause()
            selected = restrict_action(selected, config.get('translation_only', False),
                                       config['input_motion_mode'])
            if args.execute and input_reason != last_input_reason:
                labels = {'held': '鼠标运动已使能', 'button_released': '已松开：保持',
                          'release_button_to_arm': '请先松开左键，再按住左键运动',
                          'stale_motion': '鼠标数据过期：请松开左键后重试',
                          'operator_finish': '结束本段：保持目标并保存最后观测',
                          'gripper_busy': '夹爪操作中：机械臂保持；完成后松开并重新按左键使能',
                          'gripper_wait': '夹爪请求已接收：正在等待机械臂停稳（最多 3 秒）',
                          'camera_wait': '等待新鲜图像和机械臂停稳：运动输入已暂停',
                          'hold_only': '零输入保持中'}
                if toggle:
                    labels.update(
                        toggle_enabled='遥操作采集已开始：松开左键也可运动；再次单击暂停',
                        toggle_paused='遥操作采集已暂停：平滑停稳后暂停记录；单击左键继续',
                        release_button_to_arm='已暂停：松开按钮后，单击左键开始遥操作采集',
                        stale_motion='鼠标数据过期：已暂停；输入恢复后重新单击左键继续',
                        gripper_busy='夹爪操作中并记录：机械臂保持；完成后单击左键继续')
                print(labels.get(input_reason, input_reason), flush=True)
                last_input_reason = input_reason
            command = dict(accepted=False, sent_to_robot=False, reason='read_only')
            if args.execute:
                request = bridge.command(next_sequence, selected,
                                         input_reason in ('held', 'toggle_enabled'))
                ack = bridge.acknowledgement(next_sequence)
                next_sequence += 1
                command = acknowledged_command(request, ack)
                last_settled = ack.get('motion_settled', True)
                gripper_intent.observe_hold(feedback_ns=state.received_ns,
                    settled=last_settled and state.data.get('motion_settled', True),
                    max_joint_speed=float(np.max(np.abs(state.data['dq']))),
                    disabled_zero_command=not command.get('enabled', True)
                    and not np.any(command.get('action', [1.])))
                workspace_limited = ack.get('workspace_limited', False)
                planner_status = ack.get('planner_status')
                if planner_status == 'budget_brake' and planner_status != last_planner_status:
                    print('本次规划未及时完成：沿已验证轨迹平滑制动，采集继续。', flush=True)
                elif workspace_limited and not last_workspace_limited:
                    print('空间/关节/速度约束：已限速或平滑制动；可暂停或反向输入，采集继续。', flush=True)
                last_workspace_limited = workspace_limited
                last_planner_status = planner_status
            if camera_paused:
                camera_pause.held(command)
                observation_pause.skip(cutoff, command, 'camera_recovery')
                continue  # No stale images or invented observations enter NPZ.
            # A paused arm can still perform an explicitly requested grasp.
            # Preserve that command, its feedback, and a fresh next observation.
            if gripper and (gripper_intent.pending or gripper_command or gripper.busy):
                gripper_capture_tail = 2
            capture_gripper = gripper_capture_tail > 0
            if gripper_capture_tail:
                gripper_capture_tail -= 1
            operator_paused = toggle_recording and not gate.enabled
            skip_recording = (operator_paused and paused_and_settled and last_settled
                              and not finishing and not capture_gripper)
            paused_and_settled = operator_paused and last_settled
            if skip_recording:
                observation_pause.skip(cutoff, command, 'operator_pause')
                continue
            if toggle_recording and finishing and count == 0 and last_settled and not capture_gripper:
                # Right-click before starting must not fabricate an empty demonstration.
                terminal_saved = True
                break
            gap_before = observation_pause.resume(cutoff)
            arrays = observation(state, frames, config, gripper_state)
            arrays.update(proposed_action=proposed, selected_action=selected,
                          effective_action=np.asarray(command.get('effective_action', np.zeros(6))))
            if gripper:
                arrays['gripper_action'] = np.asarray(gripper_action)
            metadata = dict(timing=timing, tick=tick, command=command, robot_raw=state.data,
                input=dict(reason=input_reason, mode=config['input_motion_mode'],
                           enable_mode=gate.enable_mode, latched_enabled=gate.enabled,
                           buttons=mouse.buttons, button_press_counts=mouse.button_press_counts,
                           sampled_monotonic_ns=input_sampled_ns,
                           motion_received_ns=mouse.motion_received_ns, packet_received_ns=mouse.packet_received_ns),
                camera_extra={key:{k:v for k,v in frame.data.items() if not isinstance(v,np.ndarray)}
                              for key,frame in frames.items()})
            if gripper:
                metadata.update(gripper=gripper_state, gripper_command=gripper_command,
                                gripper_request=gripper_request)
            if gap_before and count:
                metadata['observation_gap_before'] = gap_before
            queue.put_nowait((arrays, metadata))
            times.append(cutoff)
            count += 1
            if finishing and last_settled and not (gripper and gripper.busy):
                if smooth_motion:
                    terminal_pending = True
                else:
                    break
        if args.execute and not terminal_saved:
            # One final observation after the last action, with no further action.
            # The exporter uses this as next_observation of the terminal step.
            wait=(clock.next_ns-time.monotonic_ns())/1e9
            if wait>0:
                time.sleep(wait)
            cutoff=time.monotonic_ns()
            tick=clock.advance(cutoff)
            for worker in workers:
                worker.check()
            bridge.worker.check()
            state,frames,timing=aligner.select(buffer,cutoff)
            gripper_state = gripper.sample(cutoff) if gripper else None
            arrays=observation(state,frames,config,gripper_state)
            arrays.update(proposed_action=np.zeros(6),selected_action=np.zeros(6),effective_action=np.zeros(6))
            terminal = dict(timing=timing,tick=tick,robot_raw=state.data,
                terminal_observation=True,command=dict(accepted=False,sent_to_robot=False,reason='terminal_observation'))
            if gripper:
                arrays['gripper_action'] = np.asarray(0.)
                terminal['gripper'] = gripper_state
                terminal['gripper_command'] = None
            queue.put_nowait((arrays, terminal))
            count+=1
    except (Exception, KeyboardInterrupt) as error:
        failure = f'{type(error).__name__}: {error}'
    finally:
        with shutdown_interrupt_guard():
            if bridge:
                try:
                    bridge.close()
                except Exception as error:
                    # Preserve a late native stop reason even when the first
                    # symptom was an acknowledgement timeout during shutdown.
                    detail = str(error)
                    if not failure:
                        failure = detail
                    elif detail not in failure:
                        failure += f'; backend shutdown: {detail}'
            if gripper:
                try:
                    gripper.close()
                except Exception as error:
                    failure = failure or str(error)
            if keyboard:
                try:
                    keyboard.close()
                except Exception as error:
                    failure = failure or str(error)
            for worker in reversed(workers):
                try:
                    worker.close()
                except Exception as error:
                    failure = failure or str(error)
            try:
                writer_worker.close()
                if writer_worker.error:
                    raise writer_worker.error
                if input_fault is not None:
                    atomic_json(args.output/'input-fault.json', input_fault)
                if camera_pause.events:
                    atomic_json(args.output/'sensor-gaps.json', camera_pause.events)
                if observation_pause.events:
                    atomic_json(args.output/'recording-pauses.json', observation_pause.events)
                gripper_intent.cancel(time.monotonic_ns(), 'session_shutdown')
                if operator_events:
                    atomic_json(args.output/'operator-events.json', operator_events)
                if network_before is not None:
                    network_health = network_report(network_before, network_snapshot())
                    atomic_json(args.output/'network-health.json', network_health)
                writer.finish('aborted' if failure else 'unlabelled', failure or completion_reason)
            except Exception as error:
                failure = failure or f'Writer failure: {error}'
    result = dict(ok=failure is None, error=failure, steps=count, saved_steps=writer.count,
                  simulated=args.simulate, motion_enabled=args.execute, output=str(args.output),
                  measured_hz=(len(times)-1)*1e9/(times[-1]-times[0]) if len(times)>1 else None)
    diagnosis = communication_diagnosis(failure, network_health)
    if diagnosis:
        result['failure_diagnosis'] = diagnosis
        print(diagnosis['message'], flush=True)
        try:
            atomic_json(args.output/'failure-diagnosis.json', diagnosis)
        except OSError as error:
            result['diagnosis_save_error'] = type(error).__name__
    if config.get('motion_diagnostics') and not args.simulate:
        print('控制器与传感器已关闭，正在从保存记录生成运动、末端轨迹和力矩曲线……', flush=True)
        try:
            from plot_fr3_motion import plot_recording
            plot_recording(args.output, binary=getattr(args, 'native_binary', None), native_dir=args.native_dir)
            result['diagnostics'] = str((args.output/'diagnostics/index.html').resolve())
        except (Exception, KeyboardInterrupt) as error:
            # Diagnostics are after hardware shutdown; never lose the primary
            # outcome or turn a successfully saved demo into a motion failure.
            result['diagnostics_error'] = f'{type(error).__name__}: {error}'
            print(f'诊断图未完成（原始数据保留）：{error}', flush=True)
    print(json.dumps(result, indent=2))
    print(f'异常停止：{failure}；已保存 {writer.count} 帧。' if failure else
          f'正常结束，无报错。已保存 {writer.count} 帧至 {args.output.resolve()}。', flush=True)
    return 0 if result['ok'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--limits', type=Path)
    parser.add_argument('--native-dir', type=Path, default=ROOT/'runs/fr3_usb_insert')
    parser.add_argument('--native-binary', type=Path, help='Use a separately built native bridge')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=10., help='0 runs until operator stop or a fault; otherwise 0..600 seconds')
    parser.add_argument('--simulate', action='store_true')
    parser.add_argument('--no-mouse', action='store_true')
    parser.add_argument('--execute', action='store_true', help='Starts native async control; needs reviewed limits and a cleared workspace')
    parser.add_argument('--hold-only', action='store_true', help='With --execute: send only zero/disabled input for initial controller checks')
    parser.add_argument('--finish-on-stop-button', action='store_true',
                        help='Right button ends an unlabelled episode with a final observation; faults/Ctrl-C still abort')
    parser.add_argument('--keyboard', action='store_true', help='Terminal mode/gripper/finish hotkeys')
    parser.add_argument('--motion-mode', choices=('all', 'translation', 'rotation'),
                        help='Restrict mouse commands for axis-isolated diagnostics; saved in session metadata')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or not 0<=args.seconds<=600:
        parser.error('Recording must be between 0 and 600 seconds (0 means continuous)')
    if args.simulate:
        return run(args)
    with hardware_session(ROOT / 'runs/.fr3-acquisition.lock'):
        return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
