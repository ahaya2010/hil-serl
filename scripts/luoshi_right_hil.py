#!/usr/bin/env python3
"""Single-right-arm demo/takeover recorder. Default synthetic; live needs --execute.

The current left-mounted D405 is explicitly authorized as this pipeline's wrist
image. This entry never connects the left robot or invents gripper measurements.
"""

import argparse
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
sys.path.insert(0, str(ROOT/'serl_robot_infra'))
from luoshi_env.right_capture import FrameSink, ReceiptAligner
from luoshi_env.right_runtime import check_spacemouse_backend
from luoshi_env.right_control import (RightArbiter, VelocityPlayer, load_teleop_reference,
                                      measured_motion_metrics)
from luoshi_env.right_pipeline import SCHEMA, Journal, contract, digest, observation, validate_receipt, export_episode, buffer_counts, check_buffer_contract
from usb_insertion.hil_controls import TerminalKeys
from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session
from usb_insertion.timing import Sample
from record_luoshi_right import discover
from luoshi_env.workers import camera_process, synthetic_camera, robot_process

HELP = 's 开始单回合 | 鼠标移动/t 人工接管 | 回中后 p 交还保持策略 | 空格保持 | y 成功 | f 失败 | x 截断 | q 退出'


def with_worker_errors(failure, completed):
    """Preserve root causes delivered after a worker's shared stop flag."""
    for source, event in completed.items():
        detail = event.get('error')
        if detail and (failure is None or detail not in failure):
            failure = (failure + '; ' if failure else '') + source + ': ' + detail
    return failure


def scripted_events(step, mode, ending):
    keys = {0:['p'],10:['t'],20:['p'],30:['t'],40:['p']}.get(step,[]) if mode=='online' else []
    if step==50 and ending!='timeout':
        keys = [{'success':'y','failure':'f','abort':'x'}[ending]]
    axes = [0.]*6
    if mode=='demo' or 10<=step<20 or 30<=step<40:
        axes[1] = .2
    return keys, dict(axes=axes,motion_ns=time.monotonic_ns())


def run(args,cameras):
    root = args.output.resolve()
    settings = load_teleop_reference(host=os.environ.get('LUOSHI_CHUNK_HOST'))
    task_contract = contract(args.backend,cameras,settings=settings)
    if args.buffers:
        check_buffer_contract(args.buffers,digest(task_contract))
    print('运动参数来源：'+settings['source']+'；'
          f'平移 {np.asarray(settings["MAX_LINEAR_SPEED_M_S"])*1000} mm/s，'
          f'旋转 {settings["MAX_ANGULAR_SPEED_DEG_S"]} deg/s；'
          f'范围 {settings["MAX_TRANSLATION_M"]:g} m / {settings["MAX_ROTATION_DEG"]:g}°；'
          f'死区 {settings["DEADZONE"]:g}，RT {settings["DT"]*1000:g} ms，记录 20 Hz。',flush=True)
    root.mkdir(parents=True,exist_ok=False)
    context = mp.get_context('spawn')
    channel, commands = context.Queue(1024), context.Queue(4)
    status_reader, status_writer = context.Pipe(duplex=False)
    stop, heartbeat = context.Event(), context.Value('d',time.monotonic())
    aligner, processes, completed = ReceiptAligner(), {}, {}
    worker_status, lifecycle = {}, []
    status_open = True
    failure, journal, outcome, reason, steps = None, None, 'aborted', 'startup', 0
    keys = None
    session = dict(schema=SCHEMA,episode_id=root.name,backend=args.backend,mode=args.mode,
        contract=task_contract,contract_sha256=digest(task_contract),
        input_origin='scripted_fixture' if args.scripted else 'human_spacemouse_keyboard',
        policy_kind='zero_hold_stub',task_training_eligible=False,
        teleop_reference=settings,
        runtime_guards=dict(target_translation_m=settings['MAX_TRANSLATION_M'],
            target_rotation_deg=settings['MAX_ROTATION_DEG'],measured_translation_m=None,
            tracking_error_m=None,tracking_angle_deg=None,extra_probe_joint_speed_abort_rad_s=None,
            callback_gap_s=settings['MAX_CALLBACK_GAP'],input_timeout_s=settings['INPUT_TIMEOUT'],
            pipeline_watchdog_s=settings['INPUT_TIMEOUT']),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'scripts/luoshi_action_chunk_probe.py',
             ROOT/'serl_robot_infra/luoshi_env/right_control.py',ROOT/'serl_robot_infra/luoshi_env/right_pipeline.py',
             ROOT/'serl_robot_infra/luoshi_env/right_capture.py',ROOT/'serl_robot_infra/luoshi_env/right_runtime.py',
             ROOT/'scripts/luoshi_python.sh']})
    atomic_json(root/'session.json',session)

    def drain():
        nonlocal status_open
        heartbeat.value = time.monotonic()
        while status_open and status_reader.poll():
            try:
                event = status_reader.recv()
            except EOFError:
                status_open = False
                break
            worker_status[event['source']] = event
            lifecycle.append(event)
            if event.get('phase') != 'rt_loop_started':
                atomic_json(root/'robot-lifecycle.json',lifecycle)
            if event.get('error') and event.get('phase') == 'stopping':
                print('机器人停止原因：'+event['error'], flush=True)
        for _ in range(2048):
            try:
                event = channel.get_nowait()
            except Empty:
                break
            if event['kind'] in ('camera','robot'):
                aligner.append(event['source'],event['payload'],time.monotonic_ns())
            elif event['kind']=='done':
                completed[event['source']] = event
                if event['error']:
                    raise RuntimeError(event['source']+': '+event['error'])
        for name,process in processes.items():
            if process.exitcode not in (None,0):
                raise RuntimeError(name+' process failed')

    try:
        keys = None if args.scripted else TerminalKeys()
        for source,serial in cameras.items():
            process = context.Process(target=synthetic_camera if args.backend=='synthetic' else camera_process,
                args=(str(root),source,serial,channel,stop))
            process.start()
            processes[source] = process
            deadline = time.monotonic()+30
            while not aligner.history[source]:
                drain()
                if stop.is_set() or time.monotonic()>deadline:
                    raise RuntimeError('Camera startup failed: '+source)
                time.sleep(.003)
        print(HELP,flush=True)
        if keys:
            print('图像已就绪；按 s 才连接/准备右臂。当前模式：'+args.backend,flush=True)
            ready_deadline = time.monotonic()+60
            while True:
                drain()
                if stop.is_set() or time.monotonic()>ready_deadline:
                    raise TimeoutError('Start was not requested within 60 seconds or a camera stopped')
                events = keys.poll()
                if 'q' in events:
                    raise KeyboardInterrupt('退出，未连接机器人')
                if 's' in events:
                    break
                time.sleep(.005)
        process = context.Process(target=robot_process,args=(str(root),args.backend,str(args.sdk_root.resolve()),
            os.environ.get('LUOSHI_CHUNK_HOST'),os.environ.get('LUOSHI_CHUNK_LOCAL_HOST'),args.scripted,
            args.mouse_path,channel,commands,stop,heartbeat,status_writer,settings))
        process.start()
        status_writer.close()
        processes['robot'] = process
        deadline = time.monotonic()+20
        while not aligner.history['robot']:
            drain()
            if stop.is_set() or time.monotonic()>deadline:
                raise RuntimeError('Robot startup failed')
            time.sleep(.002)
        journal = Journal(root/'episode',session)
        arbiter = RightArbiter(args.mode,settings=settings)
        aligned = aligner.select(time.monotonic_ns())
        obs = observation(root,aligned)
        started = time.monotonic()
        buffered_keys = []
        print('RECORDING: '+str(root),flush=True)
        while True:
            drain()
            events = buffered_keys + ([] if keys is None else keys.poll())
            buffered_keys = []
            mouse = aligned['robot']['mouse']
            if args.scripted:
                events, mouse = scripted_events(steps,args.mode,args.ending)
            if any(k in events for k in ('q','x','y','f')):
                outcome = 'aborted' if ('q' in events or 'x' in events) else ('failure' if 'f' in events else 'success')
                reason = 'operator_'+outcome if not args.scripted else 'scripted_'+outcome
                break
            if time.monotonic()-started>=args.seconds:
                outcome,reason = 'unlabelled','time_limit'
                break
            action,control = arbiter.select(mouse,events,time.monotonic_ns())
            command = dict(control,sequence=steps,action=action.tolist(),sent_monotonic_ns=time.monotonic_ns())
            commands.put_nowait(command)
            deadline = aligned['cutoff_monotonic_ns']/1e9+.05
            while time.monotonic()<deadline:
                drain()
                if keys:
                    buffered_keys.extend(keys.poll())
                    if 'q' in buffered_keys:
                        raise KeyboardInterrupt('Operator quit during transition')
                if stop.is_set():
                    raise RuntimeError('Worker requested stop')
                time.sleep(.001)
            drain()
            following = aligner.select(time.monotonic_ns())
            ack = following['robot'].get('applied')
            if ack is None or ack['sequence'] != steps or ack['epoch'] != control['epoch']:
                raise RuntimeError('Current command was not observed in post-dispatch feedback')
            receipt = dict(ack,accepted=True,accepted_sequence=steps,sent_to_robot=args.backend=='live')
            validate_receipt(aligned,following,receipt,action,args.backend)
            nxt = observation(root,following)
            journal.append(obs,action.astype(np.float32),nxt,dict(observation_timing=aligned,timing=following,command=receipt,
                policy_proposed_action=[0.]*6,label_source=None))
            if events or steps%20==0:
                print(f'step={steps} source={control["source"]} takeover={control["takeover_id"]} epoch={control["epoch"]}',flush=True)
            steps += 1
            obs,aligned = nxt,following
    except BaseException as exc:
        failure = f'{type(exc).__name__}: {exc}'
        reason = failure
    finally:
        stop.set()
        saved_signal = signal.signal(signal.SIGINT,signal.SIG_IGN)
        deadline = time.monotonic()+20
        while any(p.is_alive() for p in processes.values()) and time.monotonic()<deadline:
            try:
                drain()
            except Exception as exc:
                failure = failure or str(exc)
            time.sleep(.005)
        for name,process in processes.items():
            process.join(timeout=.1)
            if process.is_alive():
                detail = name+' cleanup unconfirmed (PID '+str(process.pid)+')'
                failure = (failure+'; ' if failure else '')+detail
                print(detail+'；请现场停止并下使能，勿另起控制会话。',flush=True)
                if name!='robot':
                    process.terminate()
                    process.join(timeout=2)
        try:
            drain()
        except Exception as exc:
            failure = failure or str(exc)
        failure = with_worker_errors(with_worker_errors(failure,worker_status),completed)
        atomic_json(root/'robot-lifecycle.json',lifecycle)
        if keys:
            keys.close()
        if journal:
            try:
                if failure:
                    outcome,reason = 'aborted',failure
                journal.finish(outcome,reason)
            except Exception as exc:
                failure = failure or 'journal: '+str(exc)
        signal.signal(signal.SIGINT,saved_signal)
    exported = None
    if journal:
        try:
            exported = export_episode(root/'episode',args.buffers or root/'replay')
            counts = buffer_counts(args.buffers or root/'replay')
        except Exception as exc:
            failure = failure or 'export: '+str(exc)
            counts = {}
    else:
        counts = {}
    report = dict(status='passed' if failure is None and steps>0 and set(completed)==set(processes) else 'failed',
        error=failure,backend=args.backend,mode=args.mode,steps=steps,outcome=outcome,
        input_origin=session['input_origin'],policy_kind='zero_hold_stub',
        task_training_eligible=False,motion_requested=args.backend=='live',
        motion_enabled=completed.get('robot',worker_status.get('robot',{})).get('power_on_confirmed'),
        rt_loop_started=completed.get('robot',worker_status.get('robot',{})).get('rt_loop_started'),
        power_off_confirmed=completed.get('robot',worker_status.get('robot',{})).get('power_off_confirmed'),
        robot_cleanup_confirmed=completed.get('robot',{}).get('cleanup_confirmed',False),
        robot_cleanup_checks=completed.get('robot',worker_status.get('robot',{})).get('cleanup_checks',{}),
        robot_cleanup_warnings=completed.get('robot',worker_status.get('robot',{})).get('cleanup_warnings',[]),
        worker_status={source:{k:v for k,v in event.items()
            if k not in ('last_feedback','last_submitted','last_target')}
            for source,event in worker_status.items()},
        buffer_counts=counts,export_committed=exported is not None,children=completed,
        d405_physical_mount='left_arm',d405_usage='authorized pipeline visual input')
    atomic_json(root/'report.json',report)
    print(json.dumps(report,indent=2),flush=True)
    channel.close()
    commands.close()
    status_reader.close()
    status_writer.close()
    return 0 if report['status']=='passed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('synthetic','shadow','live'),default='synthetic')
    parser.add_argument('--mode',choices=('demo','online'),default='online')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--scripted',action='store_true',help='Injected operator fixture; prohibited for live motion')
    parser.add_argument('--ending',choices=('success','failure','abort','timeout'),default='success')
    parser.add_argument('--seconds',type=float,default=120.)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--buffers',type=Path)
    parser.add_argument('--mouse-path')
    parser.add_argument('--d405-serial')
    parser.add_argument('--zed-serial')
    parser.add_argument('--sdk-root',type=Path,default=ROOT/'xcore/xcoresdk_python-v0.7.1.ar_6')
    args = parser.parse_args()
    if args.backend=='live' and (not args.execute or args.scripted):
        parser.error('Live requires --execute and a human terminal; scripted input is diagnostic-only')
    if not 1<=args.seconds<=600 or not np.isfinite(args.seconds):
        parser.error('seconds must be 1..600')
    for path in (args.output,args.buffers):
        if path and (path.resolve()==ROOT/'xcore' or ROOT/'xcore' in path.resolve().parents):
            parser.error('Output must be outside xcore')
    if args.backend!='synthetic' and not all(os.environ.get(k) for k in ('LUOSHI_CHUNK_HOST','LUOSHI_CHUNK_LOCAL_HOST')):
        parser.error('Set deployment LUOSHI_CHUNK_HOST / LUOSHI_CHUNK_LOCAL_HOST')
    if args.backend!='synthetic' and not args.scripted:
        check_spacemouse_backend()  # Fail before camera startup or the s prompt.
    cameras = dict(right_wrist='synthetic-d405',scene='synthetic-zed') if args.backend=='synthetic' else discover(args.d405_serial,args.zed_serial)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    with ExitStack() as stack:
        if args.backend!='synthetic':
            for key in sorted(['right-capture',*cameras.values()]):
                name = hashlib.sha256(key.encode()).hexdigest()[:24]
                stack.enter_context(hardware_session(Path('/tmp')/('luoshi-capture-'+name+'.lock')))
        raise SystemExit(run(args,cameras))


if __name__=='__main__':
    main()
