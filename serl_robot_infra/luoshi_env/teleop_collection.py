"""Numbered SpaceMouse episodes using the existing online recording contract."""
from copy import copy, deepcopy
from datetime import datetime
import json
from pathlib import Path
import time

from usb_insertion.hil_controls import TerminalKeys
from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session


def select_arm(config, arm):
    """Select an explicitly configured controller; never relabel another arm."""
    if arm not in config['arms']:
        raise ValueError(f'{arm} is not configured; supply its own controller/payload configuration')
    selected = deepcopy(config)
    selected['arms'] = {arm: selected['arms'][arm]}
    selected['arm_order'] = [arm]
    # Reset settings are supplied explicitly for this selected arm.
    selected.pop('success_reset', None)
    selected['arms'][arm].pop('reset_orientation_path', None)
    force = selected.get('force_telemetry', {})
    if not force.get('enabled') or arm not in force.get('arms', {}):
        raise ValueError(f'Enable force telemetry for the selected {arm} arm')
    force['arms'] = {arm: force['arms'][arm]}
    return selected


def next_episode_index(root):
    indices = []
    for path in Path(root).glob('online-*/session.json'):
        session = json.loads(path.read_text())
        if session.get('collection_episode_index') is not None:
            indices.append(int(session['collection_episode_index']))
    return max(indices, default=0) + 1


def wait_between(check=None):
    print('本条已交后台保存：s 低速复位并开始下一条 | q 退出（等待后台落盘完成）。', flush=True)
    keys = TerminalKeys()
    try:
        while True:
            if check:
                check()
            events = keys.poll()
            for key in ('q', 's'):
                if key in events:
                    return key
            time.sleep(.01)
    finally:
        keys.close()


def collect(args, config, *, recorder=None, between=None):
    from .continuous_collection import robots_clean, make_reset_args, reset_completed
    from .session_models import ReusableRecorder
    owned = recorder is None
    recorder = recorder or ReusableRecorder()
    if between is None:
        between = lambda: wait_between(recorder.capture.drain if recorder.capture else None)
    arm = config['arm_order'][0]
    root = Path(args.data_root).resolve() / arm
    root.mkdir(parents=True, exist_ok=True)
    batch = root / 'collections' / datetime.now().strftime('batch-%Y%m%d-%H%M%S-%f')
    summary = dict(status='running', arm=arm, episodes=[], resets=[])
    try:
        with hardware_session(root / '.collection.lock'):
            batch.mkdir(parents=True, exist_ok=False)
            atomic_json(batch/'configuration.json', config)
            # Preview services read args.config: use the selected configuration,
            # not the original multi-arm file.
            effective = copy(args)
            effective.config = batch/'configuration.json'
            number = next_episode_index(root)
            auto_start = False
            while not args.max_episodes or len(summary['episodes']) < args.max_episodes:
                trial = copy(effective)
                trial.output = root / datetime.now().strftime('online-%Y%m%d-%H%M%S-%f')
                trial.buffers = root/'replay'
                trial.mode, trial.policy, trial.purpose = 'online', 'hold', 'task'
                trial.teleop_only = True
                trial.collection_episode_index = number
                trial.batch_episode_index = len(summary['episodes']) + 1
                trial.auto_start, trial.auto_retreat = auto_start, False
                start_message = '复位完成，自动开始' if auto_start else '等待 s 开始'
                print(f'【{arm} 臂｜第 {number} 条｜本批第 {trial.batch_episode_index} 条】{start_message}；{trial.output}', flush=True)
                code = recorder(trial, config)
                report = json.loads((trial.output/'report.json').read_text())
                summary['episodes'].append(dict(index=number, run=str(trial.output),
                    status=report['status'], outcome=report['outcome'], steps=report['steps']))
                atomic_json(batch/'report.json', summary)
                if code or report['status'] != 'passed' or not robots_clean(report):
                    cancelled_before_start = (report.get('termination_key') == 'q'
                                              and not report.get('error') and not report['steps'])
                    summary['status'] = 'stopped' if cancelled_before_start else 'failed'
                    return 0 if summary['status'] == 'stopped' else code or 1
                pending = (report.get('persistent_capture') and report.get('persistence_queued')
                           and report.get('held_stationary'))
                if not report.get('export_committed') and not pending:
                    raise RuntimeError('Episode was not committed; stopping before another recording')
                storage = '后台落盘中' if pending else '已保存'
                print(f'【{arm} 臂｜第 {number} 条{storage}】{report["outcome"]}，{report["steps"]} 步', flush=True)
                number += 1
                if report.get('termination_key') == 'q':
                    summary['status'] = 'stopped'
                    return 0
                if args.max_episodes and len(summary['episodes']) >= args.max_episodes:
                    break
                if not args.scripted and between() == 'q':
                    summary['status'] = 'stopped'
                    return 0
                reset = make_reset_args(effective, root/'resets'/datetime.now().strftime('reset-%Y%m%d-%H%M%S-%f'))
                reset.fixed_return = args.reset_kind == 'fixed'
                reset.teleop_only = False
                reset.reset_speed_scale = args.reset_speed_scale
                print(f'已收到 s：{arm} 臂按 {args.reset_speed_scale:.0%} 倍率复位；后台继续落盘。任意键或推鼠标中止。', flush=True)
                reset_code = recorder(reset, config)
                result = json.loads((reset.output/'report.json').read_text())
                summary['resets'].append(dict(run=str(reset.output), status=result['status']))
                atomic_json(batch/'report.json', summary)
                if not reset_completed(result, reset_code):
                    summary['status'] = 'reset_failed'
                    return reset_code or 1
                auto_start = True
                print('复位实测到位并停稳；自动开始下一条。', flush=True)
            summary['status'] = 'completed'
            return 0
    except BaseException as exc:
        summary.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            if owned:
                recorder.close()
            for item in summary['episodes']:
                report = json.loads((Path(item['run'])/'report.json').read_text())
                item['export_committed'] = report.get('export_committed', False)
                item['persistence_status'] = report.get('persistence_status')
        except BaseException as exc:
            summary.update(status='failed', error=f'Finalization: {exc}')
            raise
        finally:
            if batch.exists():
                atomic_json(batch/'report.json', summary)
                print(f'采集批次记录：{batch / "report.json"}', flush=True)
