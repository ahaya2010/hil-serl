"""One recording lifecycle for configured arms, cameras and learned policies."""
from contextlib import ExitStack
from collections import OrderedDict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import signal
import time

import numpy as np

from .capture import TimelineAligner
from .cartesian_control import axes_action
from .input_recovery import RECOVERY_WAIT_S
from .continuous_collection import AutomaticRetreat, AutomaticFixedReturn, WithdrawThenFixedReturn, ResetCancelled, success_reset_description
from .retreat import DISTANCE_M, SessionArbiter
from .policy_execution import execution_action, validate_scale
from .episodes import Journal, SCHEMA, buffer_counts, check_buffer_contract, digest, export_episode, observation, validate_receipt
from .runtime import check_spacemouse_backend
from .force_telemetry import configuration as force_configuration, ForceTimeline, observer_process
from .session_config import ROOT, contract, deployment, validate_record_paths
from .workers import camera_process, mouse_process, robot_process, synthetic_camera
from usb_insertion.hil_controls import TerminalKeys
from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session

HELP = ('s 开始 | 鼠标/t 人工控制 | 回中 p 交还已加载策略 | 空格保持 | '
        '↓ 遥操×0.7 / ↑ 遥操÷0.7（默认100%，范围1%–100%） | '
        f'r 沿法兰 -Z 后退 {DISTANCE_M * 100:g} cm（先回中） | '
        '1/2 选臂（多臂配置） | y 成功 | f 失败 | x 截断 | q 退出')


def fixture(step, mode, ending):
    keys = {0:['p'],10:['t'],20:['p'],30:['t'],40:['p']}.get(step,[]) if mode=='online' else []
    if step == 50:
        keys = [{'success':'y','failure':'f','aborted':'x'}[ending]]
    axes = [0.]*6
    if mode == 'demo' or 10<=step<20 or 30<=step<40:
        axes[1] = .2
    return keys,dict(axes=axes,motion_ns=time.monotonic_ns())


def record(args, config, *, policy=None, reward_model=None, model_cache=None, persistent=None):
    if getattr(args, 'teleop_only', False) and (args.policy != 'hold' or args.checkpoint
            or getattr(args, 'reward_acceptance', None) or getattr(args, 'auto_retreat', False)):
        raise ValueError('Pure teleoperation requires hold policy without checkpoint, reward or automatic reset')
    validate_scale(getattr(args, 'policy_speed_scale', 1.))
    if getattr(args, 'auto_retreat', False) and (getattr(args, 'purpose', 'task') != 'reset'
            or len(config['arm_order']) != 1 or args.buffers or args.policy != 'hold'):
        raise ValueError('Automatic retreat is a single-arm reset without a training replay')
    if getattr(args, 'evaluation', False) and (args.mode != 'online' or args.policy != 'checkpoint'
            or getattr(args, 'purpose', 'task') != 'task'):
        raise ValueError('Evaluation requires online checkpoint policy, not demo/hold/reset')
    validate_record_paths(config,args.backend,args.output,args.buffers)
    arms,cameras = deployment(config,args.backend)
    reset_speed_scale = getattr(args, 'reset_speed_scale', 1.) if getattr(args, 'purpose', 'task') == 'reset' else 1.
    if not 0 < reset_speed_scale <= 1:
        raise ValueError('Reset speed multiplier must be in (0,1]')
    for spec in arms.values():
        spec['settings']['RESET_SPEED_SCALE'] = reset_speed_scale
    if getattr(args, 'purpose', 'task') == 'task':
        force_configuration(config, args.backend)  # Validate before opening any device.
    from .fixed_pose_reset import load_target as load_fixed_target
    for arm, spec in arms.items():
        target_path = config['arms'][arm].get('manual_reset_pose_path')
        if target_path:
            spec['settings']['MANUAL_RESET_TARGET'] = load_fixed_target(ROOT / target_path, arm)
    if getattr(args, 'auto_retreat', False):
        from .reset_orientation import load_target
        for arm, spec in arms.items():
            target_path = config['arms'][arm].get('reset_orientation_path')
            if target_path:
                spec['settings']['RESET_ORIENTATION_TARGET'] = load_target(ROOT / target_path, arm)
        success_reset = config.get('success_reset', {})
        if not getattr(args, 'fixed_return', False) and success_reset.get('kind') == 'withdraw_then_fixed':
            for spec in arms.values():
                if 'MANUAL_RESET_TARGET' not in spec['settings']:
                    raise ValueError('Success reset requires the same taught target as r')
                distance = float(success_reset['withdraw_distance_m'])
                if not np.isfinite(distance) or distance <= 0:
                    raise ValueError('Invalid success reset withdrawal distance')
                spec['settings']['RETREAT_DISTANCE_M'] = distance
                spec['settings'].pop('RESET_ORIENTATION_TARGET', None)
    preview_camera = getattr(args, 'preview_camera', None)
    if preview_camera and preview_camera not in cameras:
        raise ValueError('Preview must mirror an already configured camera')
    if not 1024 <= getattr(args, 'preview_port', 39206) <= 65535:
        raise ValueError('Preview port must be in 1024..65535')
    task = contract(config,args.backend,arms,cameras)
    if args.buffers:
        check_buffer_contract(args.buffers,digest(task))
    if args.backend != 'synthetic':
        check_spacemouse_backend()
    from .policies import load_policy
    if model_cache is not None:
        if policy is not None or reward_model is not None:
            raise ValueError('Use either a model cache or externally supplied models')
        policy, reward_model = model_cache.acquire(args, task)
    if policy is None:
        policy = load_policy(args.policy,args.checkpoint,task,
                             getattr(args,'policy_sampling','deterministic'),getattr(args,'policy_seed',None),
                             allow_experimental=getattr(args,'allow_experimental_policy',False))
        policy.warmup()  # All compilation and checkpoint loading precede hardware ownership.
    if reward_model is None and getattr(args, 'reward_acceptance', None):
        from .reward_inference import load_acceptance, VisualInsertionModel
        accepted = load_acceptance(args.reward_acceptance, task)
        reward_model = VisualInsertionModel(accepted['checkpoint'], task)
    # Camera ownership is handed back before compression; keep the operator
    # lock until all postprocessing finishes to avoid overlapping collectors.
    with ExitStack() as operator_lock:
        if persistent is not None:
            persistent.acquire_operator(args.backend)
        if args.backend != 'synthetic' and persistent is None:
            token = hashlib.sha256(b'spacemouse').hexdigest()[:24]
            operator_lock.enter_context(hardware_session(Path('/tmp')/('luoshi-capture-'+token+'.lock')))
        with ExitStack() as leases:
            args.preview_lease_token = None
            if args.backend == 'live':
                from .preview_service import ensure_service, capture_lease, request, SERVICE
                port = getattr(args, 'preview_port', 39206)
                if preview_camera:
                    ensure_service(args.config, preview_camera, port, cameras[preview_camera]['serial'])
                try:
                    health = request(port, '/health', timeout=.5)
                except Exception:
                    health = {}
                if health.get('service') == SERVICE and health.get('serial') in [c['serial'] for c in cameras.values()]:
                    args.preview_lease_token = leases.enter_context(capture_lease(port, health['serial']))
            with ExitStack() as locks:
                if args.backend != 'synthetic':
                    for key in sorted(c['serial'] for c in cameras.values()):
                        token = hashlib.sha256(key.encode()).hexdigest()[:24]
                        locks.enter_context(hardware_session(Path('/tmp')/('luoshi-capture-'+token+'.lock')))
                result = _record(args,config,arms,cameras,task,policy,reward_model,persistent)
        args.preview_lease_token = None
        if persistent is not None:
            return result
        if getattr(args, 'compress_raw', False):
            # Keep the operator lock during compression; camera returns to live preview.
            report = json.loads((args.output/'report.json').read_text())
            if report['status'] == 'passed':
                from .storage import compress_run
                print(('设备已退出、任务数据已入库；' if report.get('export_committed') else
                       '设备已退出、日志已保存（未写训练buffer）；')+'开始原始相机帧无损压缩。', flush=True)
                try:
                    compress_run(args.output)
                except Exception as exc:
                    print(f'采集和入库已完成；后处理压缩失败：{exc}。'
                          '原始内容未丢弃，可稍后用 luoshi_storage.py 重试。', flush=True)
                    return 1
            else:
                print('回合异常：保留原文件；排查后可单独运行无损压缩。', flush=True)
        if not getattr(args, 'reset_after_trial', False):
            from .episode_upload import maybe_enqueue
            maybe_enqueue(args)
        return result


def _record(args, config, arms, cameras, task, policy, reward_model=None, persistent=None):
    root = args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    if persistent is not None and getattr(args, 'reset_after_trial', False):
        atomic_json(root/'post-trial-reset.json', dict(status='recording'))
    force_spec = force_configuration(config, args.backend) if getattr(args, 'purpose', 'task') == 'task' else None
    force_timeline = ForceTimeline(force_spec)
    force_observers, force_errors, force_quality = {}, {}, dict(transitions=0, valid_pairs=0)
    session = dict(schema=SCHEMA,episode_id=root.name,backend=args.backend,mode=args.mode,
        policy_speed_scale=getattr(args, 'policy_speed_scale', 1.),
        contract=task,contract_sha256=digest(task),policy=policy.info,
        input_origin='scripted_fixture' if args.scripted else 'human_spacemouse_keyboard',
        recording_durability='async_memory_v2',
        spacemouse_recovery=dict(wait_seconds=RECOVERY_WAIT_S, require_fresh_neutral=True,
            stale_seconds=next(iter(arms.values()))['settings']['INPUT_TIMEOUT']),
        raw_storage=dict(waiting='memory_only', pre_roll_frames=6,
                         post_run_compression_requested=getattr(args, 'compress_raw', False)),
        configuration=config,teleop_reference={arm:spec['settings'] for arm,spec in arms.items()},
        payload_reference={arm:spec['payload'] for arm,spec in arms.items() if spec.get('payload')},
        timing=dict(alignment='host_monotonic_receipt',exposure_synchronized=False,
                    camera_availability='preprocessed_memory_before_disk',
                    camera_selection='nearest_to_newest_common_receipt'),
        policy_warmup_ms=getattr(policy,'warmup_ms',None),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob('*.py')})
    session['persistent_capture'] = persistent is not None
    reset_session = getattr(args, 'purpose', 'task') == 'reset'
    session['purpose'] = 'reset' if reset_session else 'task'
    batch_episode_index = None if reset_session else getattr(args, 'batch_episode_index', None)
    if batch_episode_index is not None:
        session['batch_episode_index'] = batch_episode_index
    collection_index = None if reset_session else getattr(args, 'collection_episode_index', None)
    if collection_index is not None:
        session['collection_episode_index'] = collection_index
    teleop_only = getattr(args, 'teleop_only', False)
    if teleop_only:
        session['teleop_only'] = True
    if any('payload_contract_load' in spec for spec in arms.values()):
        session['payload_contract_semantics'] = 'training_reference; actual deployment loads in payload_reference and robots/*/rt-payload.json'
    if config.get('task_objective'):
        session['task_objective'] = config['task_objective']
        if not reset_session and config['task_objective'] == 'insertion_only':
            print('本批任务：仅插入；确认插入成功后 y 结束，拔出另做复位，不录入本回合。', flush=True)
    if policy.info.get('task_objective'):
        session['task_objective'] = policy.info['task_objective']
    if policy.info.get('supervised_trial'):
        print('SAC试运行：奖励模型未验收；人工 y/f/x 结束，插入成功即 y，拔出另做复位。', flush=True)
    if reward_model is not None:
        session['task_objective'] = 'insertion_only'
        session['visual_reward'] = dict(reward_model.info, warmup_ms=reward_model.warmup_ms)
    if reset_session:
        print(('已确认r：鼠标回中后返回固定示教XYZ及姿态；任意键或推动鼠标中止。'
               if getattr(args, 'fixed_return', False) else
               f'自动复位：{success_reset_description(config)}；任意键或运动中推鼠标会中止。'
               if getattr(args, 'auto_retreat', False) else
               '独立复位：s 后按 r 执行配置的复位，空格中止，q 结束；')+'不写训练 replay。', flush=True)
        if not getattr(args, 'fixed_return', False) and any('RESET_ORIENTATION_TARGET' in spec['settings'] for spec in arms.values()):
            print('后退实测到位并停稳后，保持TCP位置，旋转到已示教水平姿态。', flush=True)
    from .trial_metrics import TrialRecorder
    metrics = TrialRecorder() if getattr(args, 'evaluation', False) else None
    session['evaluation_enabled'] = metrics is not None
    if force_spec:
        session['force_telemetry'] = dict(schema='luoshi-force-v1', arm_order=list(force_spec['arms']),
            hz=force_spec['hz'], max_age_ms=force_spec['max_age_ms'], max_skew_ms=force_spec['max_skew_ms'],
            timing='host_rpc_receipt; no hardware synchronization', policy_input=False)
    atomic_json(root/'session.json',session)
    print('机械臂顺序：'+', '.join(arms)+'；相机：'+', '.join(cameras),flush=True)
    print('策略：'+str(policy.info),flush=True)
    if args.policy == 'checkpoint':
        print(f'策略执行倍率：{session["policy_speed_scale"]:.0%}（平移和旋转；人工遥操/复位独立）。', flush=True)
    for name, image in task['images'].items():
        preprocess = image.get('preprocess')
        print(f'{name}: '+(f'固定裁剪 {preprocess["crop_xyxy"]}' if preprocess else '整图缩放')+
              ' → RGB 128×128；原图与小图异步保存，视频在 verify 时生成',flush=True)
        if image.get('image_settings'):
            print(f'{name}: 显式图像参数 {image["image_settings"]}；设备读回后记录',flush=True)
    for arm,spec in arms.items():
        settings=spec['settings']
        print(f'{arm}: 沿用参考遥操，速度 {settings["MAX_LINEAR_SPEED_M_S"]} m/s / '
              f'{settings["MAX_ANGULAR_SPEED_DEG_S"]} deg/s；坐标系 {settings["CONTROL_FRAME"]}',flush=True)
        if spec.get('payload'):
            print(f'{arm}: 负载参考 {spec["payload"]["load"]}；启动前核对控制器并配置 RT 负载',flush=True)
            if 'payload_contract_load' in spec:
                print(f'{arm}: 使用已确认的部署负载；模型训练负载参考保留为 '
                      f'{spec["payload_contract_load"]}，实际负载另行记录。', flush=True)
    context = mp.get_context('spawn')
    channel = context.Queue(2048)
    stop,heartbeat = context.Event(),context.Value('d',time.monotonic())
    recording_event = context.Event()
    recording_cutoff = context.Value('q', 0)
    commands,readers,writers,processes,completed,statuses = {},{},{},{},{},{}
    lifecycle=[]
    ready=set()
    aligner = TimelineAligner(arms,cameras)
    camera_images = {name:OrderedDict() for name in cameras}
    operator = dict(axes=[0.]*6,motion_ns=0)
    journal=keys=None
    arbiter = None
    steps=0
    failure=None
    outcome,reason='aborted','startup'
    termination_key = None
    automatic_type = (AutomaticFixedReturn if getattr(args, 'fixed_return', False) else
                      WithdrawThenFixedReturn if config.get('success_reset', {}).get('kind') == 'withdraw_then_fixed'
                      else AutomaticRetreat)
    automatic = automatic_type(arms) if getattr(args, 'auto_retreat', False) else None
    preview_slot = preview_process = preview_stop = None
    persistent_started = False
    parked_reports = {}

    def drain():
        nonlocal operator
        heartbeat.value=time.monotonic()
        for source,reader in list(readers.items()):
            while reader.poll():
                try:
                    event=reader.recv()
                except EOFError:
                    reader.close();readers.pop(source)
                    break
                statuses[source]=event
                lifecycle.append(event)
                if event.get('phase')=='stopping' and event.get('error'):
                    print(source+' 停止：'+event['error'],flush=True)
        incoming, persistent_error = [], None
        if persistent is not None:
            try:
                incoming = persistent.drain()
            except Exception as exc:
                # Continue draining camera/mouse queues during shutdown. A
                # failed robot must not strand their final messages/feeders.
                persistent_error = exc
        for _ in range(4096):
            try:
                incoming.append(channel.get_nowait())
            except Empty:
                break
        for event in incoming:
            if event['kind'] in ('begun', 'parked', 'status'):
                continue
            if event['kind'] in ('camera','robot'):
                if event['kind'] == 'camera':
                    if recording_event.is_set() and event['payload'].get('preview_only'):
                        continue
                    cache = camera_images[event['source']]
                    cache[event['payload']['file']] = event['policy_rgb']
                    if len(cache) > 64:
                        cache.popitem(last=False)
                aligner.append(event['source'],event['payload'],time.monotonic_ns())
            elif event['kind']=='force':
                force_timeline.append(event['source'], event['payload'], time.monotonic_ns())
            elif event['kind']=='force_done':
                if event.get('error'):
                    force_errors[event['source']] = event['error']
            elif event['kind']=='operator':
                operator=event['payload']
            elif event['kind']=='ready':
                ready.add(event['source'])
            elif event['kind']=='done':
                completed[event['source']]=event
                if event.get('error'):
                    raise RuntimeError(event['source']+': '+event['error'])
        if persistent_error is not None:
            raise persistent_error
        for source,process in processes.items():
            if process.exitcode not in (None,0):
                raise RuntimeError(source+' process failed')

    def wait_ready(source,timeout):
        deadline=time.monotonic()+timeout
        while not aligner.history[source]:
            drain()
            if stop.is_set() or time.monotonic()>deadline:
                raise RuntimeError('Device startup failed: '+source)
            time.sleep(.003)

    try:
        keys=None if args.scripted else TerminalKeys()
        preview_camera = getattr(args, 'preview_camera', None)
        if preview_camera:
            from .operator_preview import PreviewSlot, serve
            spec = task['images'][preview_camera].get('preprocess') or {}
            width, height = spec.get('raw_size', [128, 128])
            preview_slot = PreviewSlot(context, width, height)
            preview_stop = context.Event()
            port = getattr(args, 'preview_port', 39206)
            target, extra = serve, ()
            if getattr(args, 'preview_lease_token', None):
                from .preview_service import relay
                target, extra = relay, (args.preview_lease_token,)
            preview_process = context.Process(target=target,
                args=(preview_slot, spec.get('crop_xyxy'), port, preview_stop) + extra, daemon=True)
            preview_process.start()
            print(f'相机辅助预览：http://127.0.0.1:{port}/ （原图＋局部放大；操作键仍在终端）', flush=True)
        for name,spec in cameras.items():
            process=context.Process(target=synthetic_camera if args.backend=='synthetic' else camera_process,
                args=(str(root),name,spec['serial'],channel,stop,spec['kind']),
                kwargs=dict(image_transform=task['images'][name].get('preprocess', {}),
                            image_settings=task['images'][name].get('image_settings'), defer_sync=True,
                            recording_event=recording_event, recording_cutoff=recording_cutoff,
                            operator_preview=preview_slot if name == preview_camera else None,
                            disk_queue=persistent.disk.queue if persistent else None,
                            disk_failure=persistent.disk.failure if persistent else None))
            process.start();processes[name]=process
            wait_ready(name,30)
        if not args.scripted:
            process=context.Process(target=mouse_process,args=(channel,stop,args.mouse_path))
            process.start();processes['operator']=process
            deadline=time.monotonic()+10
            while 'operator' not in ready:
                drain()
                if stop.is_set() or time.monotonic()>deadline:
                    raise RuntimeError('SpaceMouse startup failed before robot connection')
                time.sleep(.003)
        help_text = HELP
        if teleop_only:
            help_text = ('s 开始 | 鼠标/t 人工控制 | 空格保持，t 恢复 | ↓ 减速 / ↑ 加速 | '
                         'y 成功保存 | f 失败保存 | x 截断保存 | q 保存并退出；纯遥操不执行 p/r。')
        if any('MANUAL_RESET_TARGET' in spec['settings'] for spec in arms.values()):
            help_text = help_text.replace(f'r 沿法兰 -Z 后退 {DISTANCE_M * 100:g} cm（先回中）',
                                          'r 返回固定示教位置及姿态（先拔出、路径无障碍、鼠标回中）')
        print('独立自动复位（不是新任务）：松开鼠标，任意键或推动鼠标中止；不写训练buffer。'
              if reset_session and getattr(args, 'auto_retreat', False) else help_text, flush=True)
        print('鼠标非零输入超过250ms未更新：保持并等待最多8秒；收到新的回中数据后恢复遥操，策略需重新按p。', flush=True)
        if metrics is not None:
            print('评测：首次 p 生效开始计时；c 首次接触，i 开始插入（仅标记）；y 成功结束。', flush=True)
        if keys:
            auto_start = getattr(args, 'auto_start', False)
            print('图像已就绪（等待期间仅保留6帧内存缓存）；'+
                  ('独立复位自动连接（不开始新任务）：' if auto_start and reset_session else
                   '已收到继续指令，连接/准备：' if auto_start else '按 s 连接/准备：')+', '.join(arms),flush=True)
            neutral_since = None
            while True:
                drain()
                if stop.is_set():
                    raise RuntimeError('Device stopped while waiting for s')
                events=keys.poll()
                if 'q' in events:
                    termination_key = 'q'
                    raise KeyboardInterrupt('operator quit before robot startup')
                if auto_start and any(k in events for k in (' ', 'x', 'f')):
                    auto_start = False
                    print('自动开始已暂停；按 s 继续，q 退出。', flush=True)
                neutral = not np.any(axes_action(operator['axes'], next(iter(arms.values()))['settings']['DEADZONE']))
                neutral_since = (neutral_since or time.monotonic()) if neutral else None
                if 's' in events or (auto_start and neutral_since and time.monotonic()-neutral_since >= .25):
                    break
                time.sleep(.005)
        # Flush old preview references before publishing the short pre-roll.
        for name in cameras:
            aligner.history[name].clear()
            camera_images[name].clear()
        recording_event.set()
        deadline = time.monotonic()+10
        while any(not aligner.history[name] or aligner.history[name][-1].get('preview_only')
                  for name in cameras):
            drain()
            if stop.is_set() or time.monotonic()>deadline:
                raise RuntimeError('Camera recording did not start')
            time.sleep(.003)
        # No preview-only reference is allowed to enter an episode.
        for name in cameras:
            rows = aligner.history[name]
            kept = [row for row in rows if not row.get('preview_only')]
            rows.clear()
            rows.extend(kept)
        if force_spec:
            for name, address in force_spec['arms'].items():
                if name not in arms:
                    process = context.Process(target=observer_process,
                        args=(str(root), args.backend, str(args.sdk_root.resolve()), name,
                              address, channel, stop, force_spec, recording_cutoff))
                    process.start()
                    force_observers[name] = process
            print('附加记录：'+', '.join(force_spec['arms'])+' 两组关节力矩；不加入当前模型输入。', flush=True)
        if persistent is not None:
            for arm in arms:
                aligner.history['robot:' + arm].clear()
            for rows in force_timeline.history.values():
                rows.clear()
            persistent.begin(args, arms, force_spec)
            persistent_started = True
            commands = persistent.commands
            for arm in arms:
                wait_ready('robot:' + arm, 20)
        else:
            for arm,spec in arms.items():
                source='robot:'+arm
                commands[arm]=context.Queue(4)
                reader,writer=context.Pipe(duplex=False)
                readers[source],writers[source]=reader,writer
                process=context.Process(target=robot_process,
                    args=(str(root),args.backend,str(args.sdk_root.resolve()),spec['host'],spec['local'],True,None,
                          channel,commands[arm],stop,heartbeat,writer,spec['settings']),
                    kwargs=dict(source=source,arm_id=arm,mouse_enabled=False,
                                gripper_config=spec['gripper'] if args.backend!='synthetic' else None,
                                payload_reference=spec.get('payload') if args.backend!='synthetic' else None,
                                force_telemetry=force_spec if force_spec and arm in force_spec['arms'] else None,
                                recording_cutoff=recording_cutoff))
                process.start();processes[source]=process;writer.close()
                wait_ready(source,20)
        if force_spec:
            deadline = time.monotonic() + 1
            while not all(force_timeline.history.values()) and time.monotonic() < deadline:
                drain()
                if stop.is_set():
                    raise RuntimeError('Device stopped while waiting for force telemetry')
                time.sleep(.003)
        if persistent is None:
            journal = Journal(root/'episode', session, defer_sync=True)
        else:
            from .async_recording import AsyncJournal
            journal = AsyncJournal(root/'episode', session, persistent.disk.queue, persistent.disk.failure)
        arbiter=SessionArbiter('demo' if teleop_only else args.mode,arms)
        aligned=aligner.select(time.monotonic_ns())
        obs=observation(root,aligned,task,camera_images)
        if reward_model is not None and reward_model.probability(obs) > .85:
            raise ValueError('Initial observation already predicts insertion; reset before starting a task')
        started=time.monotonic()
        buffered_keys=[]
        if batch_episode_index is not None:
            print(f'开始录制：本批第 {batch_episode_index} 条', flush=True)
        print(('RESET LOG（仅复位日志，不入训练buffer）: ' if reset_session else 'RECORDING: ')+str(root),flush=True)
        last_collection_status = 0.
        while True:
            drain()
            events=buffered_keys+([] if keys is None else keys.poll())
            buffered_keys=[]
            if args.scripted:
                if automatic:
                    events, operator = [], dict(axes=[0.]*6, motion_ns=time.monotonic_ns())
                else:
                    events,operator=fixture(steps,'demo' if teleop_only else args.mode,args.ending)
            if teleop_only:
                if any(key in events for key in ('p', 'r')):
                    print('纯遥操：p/r 不执行运动；复位请结束本条后进入独立人工复位。', flush=True)
                events = [key for key in events if key not in ('p', 'r')]
                now = time.monotonic()
                if collection_index is not None and now-last_collection_status >= 2:
                    print(f'【{", ".join(arms)} 臂｜第 {collection_index} 条录制中】{steps} 步，{now-started:.1f}s', flush=True)
                    last_collection_status = now
            if metrics is not None:
                phase_keys = []
                for key in events:
                    if key in ('q', 'x', 'y', 'f'):
                        break
                    phase_keys.append(key)
                # Buffered terminal events can be consumed after the video cutoff.
                # Keep marks from the same poll at/before its recorded end time.
                marked_ns = min(time.monotonic_ns(), recording_cutoff.value or time.monotonic_ns())
                for notice in metrics.mark(phase_keys, marked_ns, steps):
                    print(notice, flush=True)
            if automatic:
                if events:
                    termination_key = events[0]
                events, reset_complete = automatic.update(operator, events, time.monotonic_ns(), aligned['robots'])
                if reset_complete:
                    outcome = 'unlabelled'
                    reason = 'fixed_pose_reset_complete' if isinstance(automatic, AutomaticFixedReturn) else 'automatic_retreat_complete'
                    break
                # Waiting for neutral input must never become manual motion.
            if reward_model is not None and 'r' in events:
                events = [key for key in events if key != 'r']
                print('插入任务内不执行拔出；先结束此回合，再使用独立 reset 入口。', flush=True)
            if any(k in events for k in ('q','x','y','f')):
                termination_key = next(k for k in ('q','x','f','y') if k in events)
                if not recording_cutoff.value:
                    recording_cutoff.value = time.monotonic_ns()
                outcome='aborted' if 'q' in events or 'x' in events else ('failure' if 'f' in events else 'success')
                reason=('scripted_' if args.scripted else 'operator_')+outcome
                if reward_model is not None and outcome == 'success':
                    outcome, reason = 'unlabelled', 'human_success_pending_visual_review'
                    print('人工报告成功但视觉尚未触发：停止并保留待复核回合，不伪造视觉奖励。', flush=True)
                break
            if time.monotonic()-started>=args.seconds:
                outcome,reason='unlabelled','time_limit';break
            # Select ownership first: a takeover must not wait on policy inference.
            policy.observe(obs)  # Causal visual history also advances during human/hold.
            control_operator = dict(operator, axes=[0.]*6) if automatic else operator
            action,control=arbiter.select(control_operator,events,time.monotonic_ns(),aligned['robots'],policy_info=policy.info,
                                         reset_plan=automatic.active_plan if automatic else None)
            if control['operator_notice']:
                print(control['operator_notice'],flush=True)
            proposed=None
            inference_ms=None
            if control['source']=='policy':
                inference_start=time.monotonic()
                proposed=policy.propose(obs)
                inference_ms=(time.monotonic()-inference_start)*1000
                control['policy_speed_scale'] = session['policy_speed_scale']
                action=execution_action(proposed, control['policy_speed_scale'])
            if control['handback_rejected']:
                print('交还/选臂未生效：请先将鼠标回中。',flush=True)
            sent=time.monotonic_ns()
            for index,arm in enumerate(arms):
                command=dict(control,sequence=steps,action=action[index*6:(index+1)*6].tolist(),
                             sent_monotonic_ns=sent)
                if control.get('retreat',{}).get('arm') != arm:
                    command.pop('retreat',None)
                commands[arm].put_nowait(command)
            if metrics is not None:
                metrics.submit(control, sent, steps)
            deadline=aligned['cutoff_monotonic_ns']/1e9+.05
            while time.monotonic()<deadline:
                drain()
                if keys:
                    buffered_keys.extend(keys.poll())
                    if not recording_cutoff.value and any(k in buffered_keys for k in ('q', 'x', 'y', 'f')):
                        recording_cutoff.value = time.monotonic_ns()
                    if 'q' in buffered_keys:
                        termination_key = 'q'
                        raise KeyboardInterrupt('operator quit during transition')
                if stop.is_set():
                    raise RuntimeError('Worker requested stop')
                time.sleep(.001)
            drain()
            following=aligner.select(time.monotonic_ns())
            receipts={arm:following['robots'][arm].get('applied') for arm in arms}
            if any(r is None or r['sequence']!=steps or r['epoch']!=control['epoch'] for r in receipts.values()):
                raise RuntimeError('Current command missing from post-dispatch feedback')
            receipt=dict(control,sequence=steps,action=action.tolist(),arm_order=list(arms),arms=receipts,
                sent_monotonic_ns=sent,dispatched_monotonic_ns=max(r['dispatched_monotonic_ns'] for r in receipts.values()),
                accepted=True,accepted_sequence=steps,sent_to_robot=args.backend=='live')
            validate_receipt(aligned,following,receipt,action,args.backend)
            nxt=observation(root,following,task,camera_images)
            visual = None
            if reward_model is not None:
                reward_started = time.monotonic()
                probability = reward_model.probability(nxt)
                visual = dict(next_observation_probability=probability,
                              success=probability > .85, checkpoint_sha256=reward_model.info['checkpoint_sha256'],
                              inference_ms=(time.monotonic()-reward_started)*1000)
            extra = {}
            if force_spec:
                pair = dict(observation=force_timeline.select(aligned['cutoff_monotonic_ns']),
                            next_observation=force_timeline.select(following['cutoff_monotonic_ns']))
                extra['force_telemetry'] = pair
                force_quality['transitions'] += 1
                force_quality['valid_pairs'] += int(all(v['valid'] for v in pair.values()))
            journal.append(obs,action.astype(np.float32),nxt,dict(observation_timing=aligned,timing=following,
                command=receipt,policy_proposed_action=None if proposed is None else proposed.tolist(),
                policy_inference_ms=inference_ms, visual_reward=visual, **extra))
            if events or steps%20==0:
                print(f'step={steps} source={control["source"]} takeover={control["takeover_id"]} '
                      f'epoch={control["epoch"]} selected={control["selected_arm"]} '
                      f'teleop={control["teleop_scale"]:.1%}',flush=True)
            steps+=1;obs,aligned=nxt,following
            if visual and visual['success']:
                outcome, reason = 'success', 'visual_insertion_probability_gt_0.85'
                print('视觉确认插入：终局奖励 1，停止并保存；拔出请单独复位。', flush=True)
                break
    except ResetCancelled as exc:
        outcome, reason = 'aborted', 'automatic_retreat_cancelled'
        print(str(exc), flush=True)
    except BaseException as exc:
        failure=f'{type(exc).__name__}: {exc}'
    finally:
        boundary_started = time.monotonic()
        saved_signal=signal.signal(signal.SIGINT,signal.SIG_IGN)
        if not recording_cutoff.value:
            recording_cutoff.value = time.monotonic_ns()
        if persistent is not None and persistent_started:
            try:
                parked_reports = persistent.park(recording_cutoff.value)
            except Exception as exc:
                failure = failure or str(exc)
                persistent.stop.set()  # Failed boundary means full hardware shutdown.
        park_elapsed = time.monotonic() - boundary_started
        stop.set()
        print('本回合结束：机械臂保持静止，数据由独立进程落盘。' if parked_reports else
              '正在停止设备并完成原图/回合落盘；请等待最终结果。', flush=True)
        # Robot stop is requested immediately above. Camera workers may still
        # be flushing a full run after acquisition has stopped.
        deadline=time.monotonic()+90
        robot_deadline=time.monotonic()+20
        stop_warning=False
        while any(p.is_alive() for p in processes.values()) and time.monotonic()<deadline:
            try:
                drain()
            except Exception as exc:
                failure=failure or str(exc)
            if not stop_warning and time.monotonic()>robot_deadline:
                pending_robots=[name for name,p in processes.items()
                                if name.startswith('robot:') and p.is_alive()]
                if pending_robots:
                    failure=failure or 'Robot cleanup exceeded 20 s: '+', '.join(pending_robots)
                    print(failure, flush=True)
                stop_warning=True
            time.sleep(.005)
        for source,process in processes.items():
            process.join(timeout=.1)
            if process.is_alive():
                failure=(failure+'; ' if failure else '')+source+' cleanup unconfirmed, PID '+str(process.pid)
                if not source.startswith('robot:'):
                    process.terminate();process.join(timeout=2)
        try:
            drain()
        except Exception as exc:
            failure=failure or str(exc)
        for arm, process in force_observers.items():
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
                force_errors[arm] = 'Read-only telemetry process shutdown timed out'
            elif process.exitcode != 0:
                force_errors[arm] = f'Read-only telemetry exit code {process.exitcode}'
        if force_spec:
            try:
                drain()
            except Exception as exc:
                failure = failure or str(exc)
            for arm in force_spec['arms']:
                path = root/'force_telemetry'/arm/'report.json'
                telemetry = ((parked_reports.get('robot:' + arm, {}).get('force_telemetry') or {})
                             if persistent else json.loads(path.read_text()) if path.exists() else {})
                if telemetry.get('status') != 'passed':
                    force_errors.setdefault(arm, 'Auxiliary sampling incomplete; see per-arm report')
            force_quality.update(errors=force_errors,
                status='passed' if force_quality['transitions'] and
                force_quality['valid_pairs'] == force_quality['transitions'] and not force_errors else 'incomplete')
            atomic_json(root/'force-telemetry-report.json', force_quality)
            if force_quality['status'] != 'passed':
                print('附加力矩记录不完整：请查看 force-telemetry-report.json；'
                      '缺失值未补零，不改变原图像/运动数据的有效性。', flush=True)
        for event in [*statuses.values(),*completed.values()]:
            if event.get('error') and event['error'] not in (failure or ''):
                failure=(failure+'; ' if failure else '')+event['error']
        atomic_json(root/'lifecycle.json',lifecycle)
        if preview_process is not None:
            preview_stop.set()
            preview_process.join(timeout=1)
            if preview_process.is_alive():
                preview_process.terminate()
                preview_process.join(timeout=1)
        if keys:
            keys.close()
        if journal:
            if failure:
                outcome,reason='aborted',failure
            try:
                journal.finish(outcome,reason)
            except Exception as exc:
                failure=failure or str(exc)
        signal.signal(signal.SIGINT,saved_signal)
    exported=False
    counts={}
    if arbiter and arbiter.fixed_reset is not None:
        arbiter.fixed_reset.cancel()
        arbiter.last_fixed_reset = dict(arbiter.fixed_reset.result, termination_reason=reason)
    if isinstance(automatic, AutomaticFixedReturn) and automatic.controller and automatic.controller.result['status'] != 'completed':
        automatic.controller.cancel()
        automatic.controller.result['termination_reason'] = reason
    if journal and not reset_session and persistent is None:
        try:
            export_episode(root/'episode',args.buffers or root/'replay')
            exported=True
            counts=buffer_counts(args.buffers or root/'replay')
        except Exception as exc:
            failure=failure or 'export: '+str(exc)
    result=dict(status='passed' if failure is None and steps and set(completed)==set(processes) else 'failed',
        error=failure,backend=args.backend,mode=args.mode,steps=steps,outcome=outcome,
        policy=policy.info,buffer_counts=counts,export_committed=exported,children={**completed, **parked_reports},
        purpose=session['purpose'], termination_reason=reason,
        termination_key=termination_key, recording_cutoff_monotonic_ns=recording_cutoff.value,
        automatic_retreat_plan=(automatic.withdrawal.plan if isinstance(automatic, WithdrawThenFixedReturn)
                                else automatic.plan if automatic else None),
        automatic_fixed_translation_plan=automatic.plan if isinstance(automatic, WithdrawThenFixedReturn) else None,
        automatic_orientation_plan=automatic.orientation_plan if automatic else None,
        manual_fixed_pose_reset=arbiter.last_fixed_reset if arbiter else None,
        confirmed_fixed_pose_reset=(dict(automatic.controller.result)
            if isinstance(automatic, AutomaticFixedReturn) and automatic.controller else None),
        visual_reward=session.get('visual_reward'), force_telemetry=force_quality if force_spec else None)
    if collection_index is not None:
        result.update(collection_episode_index=collection_index, batch_episode_index=batch_episode_index,
                      controlled_arms=list(arms), teleop_only=teleop_only)
    if persistent is not None:
        result.update(persistence_status='pending', persistence_queued=True,
                      persistent_capture=True, held_stationary=bool(parked_reports),
                      collection_timing=dict(park_s=park_elapsed,
                          boundary_to_handoff_s=time.monotonic() - boundary_started,
                          cutoff_to_handoff_s=(time.monotonic_ns() - recording_cutoff.value) / 1e9))
    atomic_json(root/'report.json',result)
    if metrics is not None:
        atomic_json(root/'trial-metrics.json', metrics.finish(result, session, recording_cutoff.value))
    if persistent is not None:
        persistent.disk.finalize(args, result,
            [name for name in cameras if name in completed],
            list(arms) if persistent_started else [])
    print(result,flush=True)
    for reader in readers.values(): reader.close()
    for queue in [channel, *(commands.values() if persistent is None else [])]: queue.close()
    return 0 if result['status']=='passed' else 1
