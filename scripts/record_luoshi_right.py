#!/usr/bin/env python3
"""Record right D405, fixed ZED Mini and right AR5 feedback on one host timeline.

Default observe mode never enables the robot. Explicit chunk mode records the
previously verified four-leg probe. Existing xcore files are never modified.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import timedelta
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
from luoshi_env.right_capture import FrameSink, ReceiptAligner, SCHEMA
from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session


from luoshi_env.workers import camera_process


def robot_process(root, sdk_root, host, local, mode, channel, stop, heartbeat):
    from luoshi_action_chunk_probe import ProbeRobot, build_plan, execute, receive
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    directory = Path(root) / 'robot'
    directory.mkdir(exist_ok=False)
    os.chdir(directory)
    sys.path.insert(0, sdk_root)
    from Release.linux import xCoreSDK_python as sdk
    probe = ProbeRobot(sdk, host, local)
    error, result, sequence, previous = None, {}, 0, None
    try:
        initial = probe.inspect()
        atomic_json(directory / 'initial-state.json', initial)
        with (directory / 'states.jsonl').open('x') as log:
            def publish(row):
                nonlocal sequence
                if stop.is_set() and mode == 'observe':
                    return
                if stop.is_set() or time.monotonic() - heartbeat.value > .5:
                    raise RuntimeError('Recorder stopped or heartbeat expired')
                payload = dict(row, sequence=sequence,
                    host_received_monotonic_ns=round(row['received_monotonic'] * 1e9),
                    host_available_monotonic_ns=time.monotonic_ns(), device_time=None,
                    device_clock='not_exposed_by_this_sdk_reader',
                    action_source='scripted_chunk' if mode == 'chunk' else 'none',
                    sent_to_robot=mode == 'chunk')
                # No synchronous disk I/O in the control process while motion is active.
                channel.put_nowait(dict(kind='robot', source='robot', payload=payload))
                if mode == 'observe':
                    log.write(json.dumps(payload, allow_nan=False) + '\n')
                    if sequence % 125 == 0:
                        log.flush()
                sequence += 1
            if mode == 'chunk':
                actions, phases, endpoints = build_plan()
                np.savez(directory / 'planned-actions.npz', actions=actions, phases=np.array(phases))
                atomic_json(directory / 'plan.json', dict(endpoints=endpoints,
                    action_dt_s=.05, chunk_size=10, total_points=len(actions)))
                def chunk(row):
                    if stop.is_set():
                        raise RuntimeError('Recorder requested stop')
                    channel.put_nowait(dict(kind='chunk', source='robot', payload=row))
                result = execute(probe, actions, phases, endpoints, directory,
                                 on_feedback=publish, on_chunk=chunk)
            else:
                probe.receiving = True
                probe.robot.startReceiveRobotState(timedelta(milliseconds=8),
                    [sdk.RtSupportedFields.jointPos_m, sdk.RtSupportedFields.jointVel_m,
                     sdk.RtSupportedFields.tcpPose_m])
                last_feedback, startup = time.monotonic(), time.monotonic()
                while not stop.is_set():
                    now = time.monotonic()
                    if now - heartbeat.value > .5:
                        raise RuntimeError('Parent recorder heartbeat expired')
                    row = receive(probe.robot, sdk, previous, limit=512 if previous is None else 32)
                    if stop.is_set():
                        break
                    if row is not None and row is not previous:
                        publish(row)
                        previous, last_feedback = row, now
                    if now - startup > 2 and now - last_feedback > .15:
                        raise RuntimeError('Robot feedback stream timed out')
                    time.sleep(.002)
                result = dict(status='observed_only', state_frames=sequence, motion_enabled=False)
            log.flush()
            os.fsync(log.fileno())
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        stop.set()
    finally:
        errors = probe.close()
        if errors:
            error = (error or '') + ' cleanup: ' + str(errors)
        result.update(error=error, cleanup_errors=errors, cleanup_confirmed=not errors,
                      mode=mode, state_frames=sequence)
        atomic_json(directory / 'report.json', result)
        channel.put(dict(kind='done', source='robot', error=error))
        channel.close()
        channel.join_thread()


def discover(d405, zed):
    import pyrealsense2 as rs
    import pyzed.sl as sl
    real = [(d.get_info(rs.camera_info.serial_number), d.get_info(rs.camera_info.name))
            for d in rs.context().query_devices()]
    stereo = [(str(d.serial_number), str(d.camera_model)) for d in sl.Camera.get_device_list()]
    matching = [serial for serial, name in real if 'D405' in name]
    if not d405:
        if len(matching) != 1:
            raise ValueError('Select the right-wrist D405 serial explicitly; discovery is ambiguous')
        d405 = matching[0]
    if d405 not in matching:
        raise ValueError('Selected D405 is not connected')
    matching = [serial for serial, name in stereo if name in ('ZED-M', 'ZED_M', 'ZED MINI')]
    if not zed:
        if len(matching) != 1:
            raise ValueError('Select the fixed ZED Mini serial explicitly')
        zed = matching[0]
    if zed not in matching:
        raise ValueError('Selected ZED Mini is not connected')
    return dict(right_wrist=d405, scene=zed)


def record(args, cameras):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    session = dict(schema=SCHEMA, mode=args.mode, cameras=cameras, nominal_observation_hz=20,
        exposure_synchronized=False, robot_address_env='LUOSHI_CHUNK_HOST',
        training_eligible=False, gripper_present=False, gripper_feedback=None,
        camera_mount_verified=True, camera_binding_basis='user_confirmed', d405_physical_mount='left_arm',
        camera_role_note='left-mounted D405 explicitly authorized as right-pipeline wrist visual input; right_wrist is a logical channel',
        gripper_presence_basis='last user description of target right arm; not sensed',
        action_contract=None if args.mode == 'observe' else dict(
            source='scripted_chunk', frame='existing world convention: X forward, Y left, Z up',
            translation='absolute offset relative to measured initial TCP, metres',
            rotation='zero rotvec; preserve initial TCP orientation',
            action_hz=20, chunk_size=10, initial_tcp='robot/initial-state.json',
            acceptance='submitted to local interpolator; not per-point controller acknowledgment'),
        frame_selection='latest committed and received frame available before observation cutoff',
        timestamps='one-host monotonic receipt/availability; native camera times retained independently',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), ROOT/'scripts/luoshi_action_chunk_probe.py',
             ROOT/'serl_robot_infra/luoshi_env/right_capture.py',
             ROOT/'serl_robot_infra/usb_insertion/sources.py',
             ROOT/'serl_robot_infra/usb_insertion/camera_calibration.py']})
    atomic_json(output / 'session.json', session)
    context = mp.get_context('spawn')
    channel, stop, heartbeat = context.Queue(maxsize=1024), context.Event(), context.Value('d', time.monotonic())
    processes, completed = {}, {}
    aligner = ReceiptAligner()
    counts, rejections, ages, skews = Counter(), [], {k:[] for k in aligner.history}, []
    failure, observations, last_images, duplicates = None, 0, {}, Counter()
    started = None
    event_log = (output / 'events.jsonl').open('x')

    def drain():
        heartbeat.value = time.monotonic()
        for _ in range(2048):
            try:
                message = channel.get_nowait()
            except Empty:
                break
            now = time.monotonic_ns()
            source, kind = message['source'], message['kind']
            counts[kind + ':' + source] += 1
            if kind in ('camera', 'robot'):
                aligner.append(source, message['payload'], now)
            else:
                event_log.write(json.dumps(dict(message, parent_received_monotonic_ns=now)) + '\n')
                event_log.flush()
                if kind == 'done':
                    completed[source] = message
                    if message['error']:
                        raise RuntimeError(source + ': ' + message['error'])
        for name, process in processes.items():
            if process.exitcode not in (None, 0):
                raise RuntimeError(f'{name} process exited with code {process.exitcode}')

    try:
        # Serialize UVC startup; each camera writes in its own process.
        for source, serial in cameras.items():
            process = context.Process(target=camera_process,
                args=(str(output), source, serial, channel, stop), name='capture-' + source)
            process.start()
            processes[source] = process
            deadline = time.monotonic() + 30
            while not aligner.history[source]:
                drain()
                if stop.is_set() or time.monotonic() > deadline:
                    raise TimeoutError(source + ' did not publish a frame')
                time.sleep(.005)
            print(source + ' is streaming and saving frames.', flush=True)
        process = context.Process(target=robot_process,
            args=(str(output), str(args.sdk_root.resolve()), os.environ['LUOSHI_CHUNK_HOST'],
                  os.environ['LUOSHI_CHUNK_LOCAL_HOST'], args.mode, channel, stop, heartbeat), name='right-robot')
        process.start()
        processes['robot'] = process
        deadline = time.monotonic() + 15
        while not aligner.history['robot']:
            drain()
            if stop.is_set() or time.monotonic() > deadline:
                raise TimeoutError('Robot did not publish actual feedback')
            time.sleep(.002)
        started = time.monotonic()
        tick = started
        with (output / 'observations.jsonl').open('x') as stream:
            while True:
                drain()
                if 'robot' in completed:
                    if args.mode != 'chunk':
                        raise RuntimeError('Read-only robot stream ended unexpectedly')
                    break
                if stop.is_set():
                    raise RuntimeError('A capture worker requested stop')
                now = time.monotonic()
                if args.mode == 'observe' and now - started >= args.seconds:
                    break
                if args.mode == 'chunk' and now - started > 60:
                    raise TimeoutError('Motion recorder exceeded finite duration')
                if now < tick:
                    time.sleep(min(.002, tick - now))
                    continue
                cutoff = time.monotonic_ns()
                try:
                    if now - tick > .020:
                        raise ValueError('Observation scheduler late by more than 20 ms')
                    observation = aligner.select(cutoff)
                    observation.update(index=observations, action_source='none' if args.mode == 'observe' else 'scripted_chunk')
                    observation['reused_camera_frame'] = {}
                    for key, frame in observation['cameras'].items():
                        reused = last_images.get(key) == frame['sequence']
                        observation['reused_camera_frame'][key] = reused
                        duplicates[key] += reused
                        last_images[key] = frame['sequence']
                    stream.write(json.dumps(observation, allow_nan=False) + '\n')
                    if observations % 20 == 0:
                        stream.flush()
                    for key in ages:
                        row = observation['robot'] if key == 'robot' else observation['cameras'][key]
                        ages[key].append(row['age_ms'])
                    skews.append(observation['camera_receipt_skew_ms'])
                    observations += 1
                except ValueError as exc:
                    rejections.append(dict(cutoff_monotonic_ns=cutoff, reason=str(exc)))
                    if args.mode == 'chunk':
                        raise RuntimeError('Recording freshness failed during motion: ' + str(exc))
                tick = max(tick + .05, now + .001)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException as exc:
        failure = f'{type(exc).__name__}: {exc}'
    finally:
        finished = time.monotonic()
        stop.set()
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # Drain while joining: child Queue feeder threads must not deadlock.
        deadline = time.monotonic() + 15
        while any(p.is_alive() for p in processes.values()) and time.monotonic() < deadline:
            try:
                drain()
            except Exception as exc:
                failure = failure or str(exc)
            time.sleep(.005)
        for name, process in processes.items():
            process.join(timeout=.1)
            if process.is_alive():
                failure = failure or name + ' shutdown unconfirmed'
                if name != 'robot':
                    process.terminate()
                    process.join(timeout=2)
                # Never SIGKILL a robot controller to pretend cleanup succeeded.
        try:
            drain()
        except Exception as exc:
            failure = failure or str(exc)
        event_log.close()
        minimum = int(args.seconds * 20 * .95) if args.mode == 'observe' else 400
        ok = failure is None and observations >= minimum and not rejections and set(completed) == set(processes)
        def stats(values):
            return {key: float(np.percentile(values, pct)) for key,pct in [('p50',50),('p95',95),('p99',99),('max',100)]} if values else None
        report = dict(status='passed' if ok else 'failed', error=failure, schema=SCHEMA,
            mode=args.mode, observations=observations,
            observation_duration_s=None if started is None else finished - started,
            received_counts=dict(counts),
            rejected_ticks=rejections, reused_frames=dict(duplicates),
            age_ms={k:stats(v) for k,v in ages.items()}, camera_receipt_skew_ms=stats(skews),
            children=completed, training_eligible=False, exposure_synchronized=False,
            motion_enabled=args.mode == 'chunk', raw_frames_are_lossless=True)
        atomic_json(output / 'report.json', report)
        print(json.dumps(report, indent=2), flush=True)
        channel.close()
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('observe','chunk'), default='observe')
    parser.add_argument('--seconds', type=float, default=15.)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--d405-serial')
    parser.add_argument('--zed-serial')
    parser.add_argument('--sdk-root', type=Path, default=ROOT/'xcore/xcoresdk_python-v0.7.1.ar_6')
    args = parser.parse_args()
    if not 2 <= args.seconds <= 600 or not np.isfinite(args.seconds):
        parser.error('seconds must be 2..600')
    if ROOT/'xcore' == args.output.resolve() or ROOT/'xcore' in args.output.resolve().parents:
        parser.error('Output must be outside xcore')
    if not os.environ.get('LUOSHI_CHUNK_HOST') or not os.environ.get('LUOSHI_CHUNK_LOCAL_HOST'):
        parser.error('Set LUOSHI_CHUNK_HOST and LUOSHI_CHUNK_LOCAL_HOST in the deployment environment')
    cameras = discover(args.d405_serial, args.zed_serial)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    with ExitStack() as stack:
        for key in sorted(['right-capture', *cameras.values(), os.environ['LUOSHI_CHUNK_HOST']]):
            digest = hashlib.sha256(key.encode()).hexdigest()[:24]
            stack.enter_context(hardware_session(Path('/tmp') / ('luoshi-capture-' + digest + '.lock')))
        raise SystemExit(record(args, cameras))


if __name__ == '__main__':
    main()
