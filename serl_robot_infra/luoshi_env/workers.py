"""Device workers shared by configured single- and multi-arm sessions."""
from contextlib import ExitStack
from datetime import timedelta
import hashlib
import os
from pathlib import Path
from queue import Empty
import signal
import sys
import time
import numpy as np
from .cartesian_control import VelocityPlayer, load_teleop_reference, measured_motion_metrics
from .capture import FrameSink
from .realtime_python import realtime_python
from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session
from usb_insertion.timing import Sample

def camera_process(root, source, serial, channel, stop, camera_kind=None, image_transform=None, image_settings=None,
                   defer_sync=False, recording_event=None, recording_cutoff=None, operator_preview=None, disk_queue=None, disk_failure=None):
    from usb_insertion.sources import realsense_worker, zed_worker
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.chdir(root)
    sink, worker, error = None, None, None
    try:
        sink = FrameSink(Path(root) / source, source, channel, device_frame_ids=(camera_kind == 'realsense' or source == 'right_wrist'), image_transform=image_transform, defer_sync=defer_sync, recording_event=recording_event, recording_cutoff=recording_cutoff, operator_preview=operator_preview, disk_queue=disk_queue, disk_failure=disk_failure)
        worker = (realsense_worker(sink, serial, source=source, image_settings=image_settings) if (camera_kind == 'realsense' or source == 'right_wrist')
                  else zed_worker(sink, serial, image_settings=image_settings))
        while not stop.wait(.01):
            worker.check()
            sink.check()
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        stop.set()
    finally:
        for resource in (worker, sink):
            if resource is not None:
                try:
                    resource.close()
                    if resource is worker:
                        resource.check()
                except BaseException as exc:
                    detail = f'{type(exc).__name__}: {exc}'
                    error = (error + '; cleanup: ' + detail) if error else detail
        result = dict(kind='done', source=source, error=error)
        atomic_json(Path(root) / f'{source}-process.json', result)
        channel.put(result)
        channel.close()
        channel.join_thread()


def synthetic_camera(root, source, serial, channel, stop, camera_kind=None, image_transform=None, image_settings=None,
                     defer_sync=False, recording_event=None, recording_cutoff=None, operator_preview=None, disk_queue=None, disk_failure=None):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sink, error = None, None
    try:
        sink = FrameSink(Path(root)/source, source, channel, image_transform=image_transform, defer_sync=defer_sync, recording_event=recording_event, recording_cutoff=recording_cutoff, operator_preview=operator_preview, disk_queue=disk_queue, disk_failure=disk_failure)
        sequence = 0
        width, height = (image_transform or {}).get('raw_size', [128,128])
        while not stop.is_set():
            now = time.monotonic_ns()
            rgb = np.full((height,width,3), (sequence % 256, 30, 90), dtype=np.uint8)
            rgb[:,:,1] = np.arange(width, dtype=np.uint16)[None,:] % 256
            rgb[:,:,2] = np.arange(height, dtype=np.uint16)[:,None] % 256
            extra = dict(rgb=rgb, calibration=dict(serial=serial, camera_model='synthetic',
                         color_intrinsics=dict(width=width,height=height,fx=100,fy=100,cx=width/2,cy=height/2)))
            if image_settings is not None:
                extra['calibration']['image_settings'] = image_settings
            if (camera_kind == 'realsense' or source=='right_wrist'):
                extra.update(depth_raw=np.full((height,width),1000,np.uint16), depth_scale_m=.0001)
            sink.append(Sample(source,sequence,now,now if source=='scene' else now/1e6,
                               'zed_image_ns' if source=='scene' else 'synthetic_ms',extra))
            sequence += 1
            stop.wait(1/30)
    except BaseException as exc:
        error = str(exc)
        stop.set()
    finally:
        if sink:
            try:
                sink.close()
            except Exception as exc:
                error = error or str(exc)
        channel.put(dict(kind='done',source=source,error=error))


def robot_process(root, backend, sdk_root, host, local, scripted, mouse_path, channel, commands, stop, heartbeat,
                  status_pipe=None, settings=None, source="robot", arm_id=None, mouse_enabled=True, gripper_config=None,
                  payload_reference=None, force_telemetry=None, recording_cutoff=None,
                  persistent=False, disk_queue=None, disk_failure=None):
    from .motion import ProbeRobot, receive
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    directory = Path(root)/('robot' if arm_id is None else 'robots/'+arm_id)
    directory.mkdir(parents=True)
    os.chdir(directory)
    parent_pid = os.getppid()
    run_root, parked, pending_park = None, bool(persistent), None
    park_settled_since = None
    initial = payload_report = None
    def save_json(path, value):
        if persistent and run_root is not None:
            from .async_recording import send
            send(disk_queue, disk_failure, run_root, 'json', path=str(path.relative_to(Path(run_root))), value=value)
        else:
            atomic_json(path, value)
    probe = player = mouse = None
    error, cleanup, records, receipts = None, [], [], []
    phase, failed_phase, rt_loop_started = 'initializing', None, False
    metrics, telemetry_error = None, None
    ownership = ExitStack()
    rt_python = ExitStack()
    python_runtime = None
    force_sampler, force_report = None, None
    mouse_state = dict(axes=[0.]*6, motion_ns=0)
    last, sequence, ack = None, 0, None
    settings = load_teleop_reference(host=host) if settings is None else settings

    def publish_status(stage):
        # A Pipe sends synchronously without a Queue feeder thread. The last
        # fault/stage must reach the parent even if native cleanup holds the GIL.
        event = dict(kind='status', source=source, phase=stage, error=error,
            failed_phase=failed_phase, power_on_confirmed=bool(probe and probe.power_on_confirmed),
            power_off_confirmed=bool(probe and probe.power_off_confirmed),
            rt_loop_started=rt_loop_started, callback_count=player.count if player else 0,
            max_callback_gap_s=player.max_gap if player else None,
            cleanup_checks=getattr(probe, 'cleanup_checks', {}),
            cleanup_warnings=getattr(probe, 'cleanup_warnings', []),
            callback_finish_observed=getattr(probe, 'callback_finish_observed', None),
            measured_metrics=metrics, monotonic_ns=time.monotonic_ns())
        if stage == 'stopping':
            event.update(last_feedback=last, last_submitted=receipts[-1] if receipts else None,
                         callback_error=player.error if player else None,
                         last_target=player.target.tolist() if player else None)
        if status_pipe is not None:
            status_pipe.send(event)
        else:
            channel.put_nowait(event)

    def cleanup_progress(stage):
        nonlocal telemetry_error
        if stage == 'cleanup_stop_receive' and gripper_config and probe.power_off_confirmed:
            from .tool_io import WristGripper
            atomic_json(directory/'gripper-final.json', WristGripper(probe.sdk, probe.robot, gripper_config).read_state())
        publish_status(stage)
        if stage == 'cleanup_power_off_confirmed':
            # Preserve the full trace before a potentially blocking stopLoop.
            try:
                atomic_json(directory/'feedback.json', records)
                atomic_json(directory/'submitted.json', receipts)
            except Exception as exc:
                telemetry_error = str(exc)

    try:
        if backend != 'synthetic':
            # The child retains ownership even if its parent exits during a
            # blocked native call. Do not allow a second recorder to take over.
            key = hashlib.sha256(host.encode()).hexdigest()[:24]
            ownership.enter_context(hardware_session(Path('/tmp')/('luoshi-capture-'+key+'.lock')))
        if not scripted and mouse_enabled:
            phase = 'open_spacemouse'
            import pyspacemouse
            def motion(state):
                mouse_state.update(axes=[state.x,state.y,state.z,state.roll,state.pitch,state.yaw],
                                   motion_ns=time.monotonic_ns())
            options = dict(axis_convention=pyspacemouse.AxisConvention.ROS,dof_callback=motion)
            mouse = pyspacemouse.open_by_path(mouse_path, **options) if mouse_path else pyspacemouse.open(**options)
            if mouse is None:
                raise RuntimeError('Cannot open SpaceMouse')
        if backend != 'synthetic':
            phase = 'load_sdk'
            sys.path.insert(0, sdk_root)
            from Release.linux import xCoreSDK_python as sdk
            options = {"arm_id":arm_id} if arm_id is not None else {}
            if payload_reference:
                options['payload_reference'] = payload_reference
            probe = ProbeRobot(sdk,host,local,teleop_settings=settings, **options)
            phase = 'inspect_robot'
            initial = probe.inspect()
            if 'RESET_ORIENTATION_TARGET' in settings:
                from .reset_orientation import check_robot
                check_robot(settings['RESET_ORIENTATION_TARGET'], initial)
            if 'MANUAL_RESET_TARGET' in settings:
                from .reset_orientation import check_robot
                check_robot(settings['MANUAL_RESET_TARGET'], initial)
            atomic_json(directory/'initial-state.json',initial)
            if gripper_config:
                from .tool_io import WristGripper
                tool = WristGripper(sdk, probe.robot, gripper_config)
                atomic_json(directory/'gripper-initial.json', tool.read_state())
            if backend=='live':
                phase = 'prepare_robot'
                python_runtime = rt_python.enter_context(realtime_python())
                last = probe.prepare(1)
                if payload_reference:
                    atomic_json(directory/'rt-payload.json',probe.payload_report)
                seed = probe.player
                player = VelocityPlayer(seed.home, seed.world_to_base, seed.command,settings=settings)
                probe.player = player
                phase = 'start_rt_loop'
                probe.rt.setControlLoopCar(player.callback)
                probe.active = True
                probe.rt.startMove(sdk.RtControllerMode.cartesianPosition)
                player.heartbeat = player.feedback_time = time.monotonic()
                probe.rt.startLoop(False)
                rt_loop_started = True
                publish_status('rt_loop_started')
            else:
                probe.receiving = True
                probe.robot.startReceiveRobotState(timedelta(milliseconds=8),
                    [sdk.RtSupportedFields.jointPos_m,sdk.RtSupportedFields.jointVel_m,sdk.RtSupportedFields.tcpPose_m])
        else:
            python_runtime = rt_python.enter_context(realtime_python())
            class Command:
                def setFinished(self):
                    pass
            home = np.eye(4)
            home[:3,3] = [.4,0,.3]
            command = Command()
            command.pos = home.ravel().tolist()
            world_to_base = np.array([[1.,0,0],[0,0,1],[0,-1,0]])
            if arm_id is not None:
                from scipy.spatial.transform import Rotation
                angles = settings.get('base_rpy_override_deg') or [0.,0.,0.]
                world_to_base = Rotation.from_euler('xyz',angles,degrees=True).as_matrix().T
            player = VelocityPlayer(home,world_to_base,command,settings=settings)
            atomic_json(directory/'initial-state.json',dict(simulated=True,initial_tcp=home.tolist()))
        if force_telemetry and not persistent:
            try:
                from .force_telemetry import ForceSampler
                force_sampler = ForceSampler(root, arm_id, None if backend == 'synthetic' else sdk,
                    probe.robot if probe else None, channel, force_telemetry, recording_cutoff).start()
            except Exception as exc:
                force_report = dict(status='incomplete', error=f'{type(exc).__name__}: {exc}')
                channel.put_nowait(dict(kind='force_done', source=arm_id, error=force_report['error']))
        phase = 'streaming'
        started = last_received = last_publish = time.monotonic()
        while not stop.is_set():
            now = time.monotonic()
            if persistent and os.getppid() != parent_pid:
                raise RuntimeError('Parent collection process exited')
            if not parked and now-heartbeat.value > settings['INPUT_TIMEOUT']:
                raise RuntimeError('Parent recorder heartbeat lost')
            if mouse is not None:
                for _ in range(4):
                    mouse.read()
            if player:
                player.heartbeat = now if parked else heartbeat.value
            if backend=='synthetic':
                player.feedback_time = now
                player.callback()
                row = dict(received_monotonic=now,q=[0.]*7,dq=[0.]*7,tcp=player.target.ravel().tolist(),drained_frames=1)
            else:
                row = receive(probe.robot,sdk,last,limit=512 if last is None else 32)
            if row is not None and row is not last:
                last, last_received = row, now
                if player:
                    player.feedback_time = row['received_monotonic']
                if backend=='live':
                    metrics = measured_motion_metrics(row, player)
                if backend!='synthetic' or now-last_publish >= .008:
                    ack = player.applied if player else ack
                    payload = dict(row, sequence=sequence, host_received_monotonic_ns=round(row['received_monotonic']*1e9),
                        host_available_monotonic_ns=time.monotonic_ns(), mouse=dict(mouse_state),
                        applied=None if ack is None else dict(ack), backend=backend,
                        device_time=None, device_clock='not_exposed_by_this_reader')
                    if arm_id is not None:
                        payload.update(flange_T_tcp=(probe.tcp if probe else np.eye(4)).tolist(),
                            world_to_base=(probe.world_to_base if probe else world_to_base).tolist(),
                            target_tcp=(player.target.ravel().tolist() if player else row['tcp']),
                            input_recovery=(dict(player.input_recovery_state) if player else {}))
                        for key in ('mouse','backend','device_time','device_clock'):
                            payload.pop(key)
                    channel.put_nowait(dict(kind='robot',source=source,payload=payload))
                    if not persistent or run_root is not None:
                        records.append(payload)
                    sequence += 1
                    last_publish = now
            if now-started>2 and now-last_received>settings['INPUT_TIMEOUT']:
                raise RuntimeError('Robot feedback timed out')
            try:
                command = commands.get_nowait()
            except Empty:
                command = None
            if command is not None and persistent and command.get('lifecycle'):
                operation = command['lifecycle']
                if operation == 'begin':
                    if not parked or pending_park is not None:
                        raise RuntimeError('Cannot begin a run before stationary park acknowledgement')
                    settings = command['settings']
                    if player:
                        player.settings = settings
                    force_report = None
                    run_root = command['root']
                    directory = Path(run_root) / 'robots' / arm_id
                    records, receipts, sequence = [], [], 0
                    save_json(directory / 'initial-state.json', initial or dict(simulated=True))
                    if probe and payload_reference:
                        save_json(directory / 'rt-payload.json', probe.payload_report)
                    if command.get('force_spec'):
                        from .force_telemetry import ForceSampler
                        force_sampler = ForceSampler(run_root, arm_id, None if backend == 'synthetic' else sdk,
                            probe.robot if probe else None, channel, command['force_spec'], recording_cutoff,
                            disk_queue=disk_queue, disk_failure=disk_failure).start()
                    if player:
                        player.pending = player.applied = None
                        player.last_sequence = player.last_epoch = -1
                    ack = None
                    # Stay parked until the first actual command; s alone cannot move.
                    channel.put(dict(kind='begun', source=source, root=run_root))
                elif operation == 'park':
                    if player:
                        player.pending = None  # Keep the last target, do not integrate old action.
                    parked = True
                    pending_park = now
                    park_settled_since = None
                else:
                    raise ValueError('Unknown persistent lifecycle command')
                command = None
            if pending_park is not None:
                stationary = (last is not None and max(map(abs, last['dq'])) < .01
                    and (player is None or (np.linalg.norm(np.asarray(last['tcp']).reshape(4,4)[:3,3] - player.target[:3,3]) <= .001
                        and np.linalg.norm(np.asarray(last['tcp']).reshape(4,4)[:3,:3] - player.target[:3,:3]) <= .015)))
                if now - pending_park > 3:
                    raise RuntimeError('Could not confirm stationary episode boundary')
                park_settled_since = (park_settled_since or now) if stationary else None
                if park_settled_since is not None and now - park_settled_since >= .25:
                    if force_sampler:
                        force_report = force_sampler.close()
                        if not force_report['thread_stopped']:
                            raise RuntimeError('Force sampler has not stopped; refusing next episode')
                        force_sampler = None
                    save_json(directory / 'feedback.json', records)
                    save_json(directory / 'submitted.json', receipts)
                    parked_report = dict(error=None, held_stationary=True, cleanup_confirmed=False,
                        persistent_connection=True, power_on_confirmed=bool(probe and probe.power_on_confirmed),
                        power_off_confirmed=False, backend=backend, feedback_frames=len(records),
                        submitted_commands=len(receipts), force_telemetry=force_report,
                        callback_count=player.count if player else 0, max_callback_gap_s=player.max_gap if player else None)
                    save_json(directory / 'report.json', parked_report)
                    from .async_recording import send
                    send(disk_queue, disk_failure, run_root, 'robot_end', name=arm_id)
                    channel.put(dict(kind='parked', source=source, root=run_root, **parked_report))
                    pending_park, run_root = None, None
                    records, receipts = [], []
            if command is not None:
                if persistent:
                    if run_root is None or pending_park is not None:
                        raise RuntimeError('Motion command outside an active episode')
                    parked = False
                if last is None:
                    raise RuntimeError('No actual feedback before command')
                if player:
                    player.submit(command,np.array(last['tcp']).reshape(4,4))
                else:
                    if ack is not None and command['sequence'] != ack['sequence']+1:
                        raise ValueError('Shadow command sequence gap')
                    ack = dict(command, dispatched_monotonic_ns=time.monotonic_ns(),
                               dispatch_kind='shadow_no_robot_send')
                receipts.append(command)
            if player and player.error:
                raise RuntimeError(player.error)
            if backend=='live' and probe.rt.hasMotionError():
                raise RuntimeError('Controller reports real-time motion error')
            time.sleep(.001)
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        failed_phase = phase
        stop.set()
    finally:
        if player:
            player.running = False
        if persistent and run_root is not None:
            if force_sampler:
                try:
                    force_report = force_sampler.close()
                    force_sampler = None
                except Exception as exc:
                    cleanup.append(str(exc))
            try:
                save_json(directory / 'feedback.json', records)
                save_json(directory / 'submitted.json', receipts)
                save_json(directory / 'report.json', dict(error=error, held_stationary=False, cleanup_confirmed=False))
                from .async_recording import send
                send(disk_queue, disk_failure, run_root, 'robot_end', name=arm_id)
            except Exception as exc:
                cleanup.append('disk: ' + str(exc))
        if persistent:
            directory = Path(root) / 'robots' / arm_id
            directory.mkdir(parents=True, exist_ok=True)
        if player:
            player.running = False
        if force_sampler:
            try:
                force_report = force_sampler.close()
            except Exception as exc:
                force_report = dict(status='incomplete', error=f'{type(exc).__name__}: {exc}')
        try:
            publish_status('stopping')
        except Exception as exc:
            telemetry_error = str(exc)
        if probe:
            cleanup = probe.close(progress=cleanup_progress)
        rt_python.close()
        if mouse:
            try:
                mouse.close()
            except Exception as exc:
                cleanup.append(str(exc))
        if telemetry_error:
            cleanup.append('telemetry: '+telemetry_error)
        if cleanup:
            error = error or str(cleanup)
        atomic_json(directory/'feedback.json',records)
        atomic_json(directory/'submitted.json',receipts)
        result = dict(error=error,cleanup_errors=cleanup,
            force_telemetry=force_report,
            python_runtime=python_runtime,
            cleanup_warnings=getattr(probe, 'cleanup_warnings', []),
            cleanup_checks=getattr(probe, 'cleanup_checks', {}),
            callback_finish_observed=getattr(probe, 'callback_finish_observed', None),
            cleanup_confirmed=not cleanup,backend=backend,feedback_frames=sequence,
            submitted_commands=len(receipts),motion_requested=backend=='live',
            motion_enabled=bool(probe and probe.power_on_confirmed),
            power_on_confirmed=bool(probe and probe.power_on_confirmed),
            power_off_confirmed=bool(probe and probe.power_off_confirmed),
            rt_loop_started=rt_loop_started,failed_phase=failed_phase,
            callback_count=player.count if player else 0, max_callback_gap_s=player.max_gap if player else None)
        atomic_json(directory/'report.json',result)
        channel.put(dict(kind='done',source=source,**result))
        channel.close()
        channel.join_thread()
        if status_pipe is not None:
            status_pipe.close()
        ownership.close()


def mouse_process(channel, stop, path=None):
    """One HID owner for a session, independent of the configured robot count."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    mouse, error = None, None
    latest = dict(axes=[0.]*6, motion_ns=0, neutral_ns=0)
    diagnostics = None
    try:
        from .input_diagnostics import MotionInputDiagnostics
        from .input_recovery import InputRecovery
        settings = load_teleop_reference()
        diagnostics = MotionInputDiagnostics(settings['INPUT_TIMEOUT'], settings['DEADZONE'])
        recovery = InputRecovery(settings['INPUT_TIMEOUT'])
        def check_recovery(now_ns):
            latest['input_recovery'] = recovery.update(
                any(abs(x) > settings['DEADZONE'] for x in latest['axes']),
                latest['motion_ns'], now_ns, neutral_ns=latest['neutral_ns'])
        import pyspacemouse
        def motion(state):
            now_ns = time.monotonic_ns()
            check_recovery(now_ns)
            latest.update(axes=[state.x,state.y,state.z,state.roll,state.pitch,state.yaw],
                          motion_ns=now_ns)
            if not any(abs(x) > settings['DEADZONE'] for x in latest['axes']):
                latest['neutral_ns'] = now_ns
            check_recovery(now_ns)
            diagnostics.motion(latest['axes'], latest['motion_ns'])
        options = dict(axis_convention=pyspacemouse.AxisConvention.ROS,dof_callback=motion)
        mouse = pyspacemouse.open_by_path(path,**options) if path else pyspacemouse.open(**options)
        if mouse is None:
            raise RuntimeError('Cannot open SpaceMouse')
        channel.put(dict(kind='ready',source='operator'))
        published = 0.
        while not stop.is_set():
            diagnostics.poll(time.monotonic_ns())
            check_recovery(time.monotonic_ns())
            for _ in range(4):
                mouse.read()
            now = time.monotonic()
            if now-published >= .005:
                channel.put_nowait(dict(kind='operator',source='operator',payload=dict(latest)))
                published = now
            stop.wait(.001)
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        stop.set()
    finally:
        if mouse is not None:
            try:
                mouse.close()
            except Exception as exc:
                error = error or str(exc)
        channel.put(dict(kind='done',source='operator',error=error,
                         input_diagnostics=None if diagnostics is None else diagnostics.summary()))
        channel.close()
        channel.join_thread()

