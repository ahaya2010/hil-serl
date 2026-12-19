#!/usr/bin/env python3
"""Read SpaceMouse input without importing or connecting any robot SDK."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'serl_robot_infra'))
from usb_insertion.session_lock import hardware_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='Only enumerate supported HID paths')
    parser.add_argument('--path', help='Explicit HID path; omit to use the same selection as record')
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--output', type=Path, help='Save passive timing diagnostics as JSON')
    args = parser.parse_args()
    if not 0 < args.seconds <= 300:
        parser.error('--seconds must be between 0 and 300')
    import pyspacemouse
    paths = pyspacemouse.get_connected_devices_by_path()
    print('支持的 HID 路径（同一接收器可有多个接口，不代表多只鼠标）：', flush=True)
    for path, name in paths.items():
        print(f'  {path}: {name}', flush=True)
    if args.list:
        return 0
    from luoshi_env.cartesian_control import load_teleop_reference
    from luoshi_env.input_diagnostics import MotionInputDiagnostics
    settings = load_teleop_reference()
    diagnostics = MotionInputDiagnostics(settings['INPUT_TIMEOUT'], settings['DEADZONE'])
    token = hashlib.sha256(b'spacemouse').hexdigest()[:24]
    counts = dict(reports=0, motion_reports=0, nonzero_motion_reports=0, button_reports=0)
    axes = [0.] * 6
    peaks = [0.] * 6

    def report(state):
        counts['reports'] += 1

    def motion(state):
        axes[:] = [state.x, state.y, state.z, state.roll, state.pitch, state.yaw]
        diagnostics.motion(axes, time.monotonic_ns())
        counts['motion_reports'] += 1
        counts['nonzero_motion_reports'] += int(any(abs(x) > 0 for x in axes))
        peaks[:] = [max(old, abs(new)) for old, new in zip(peaks, axes)]

    def buttons(state, values):
        counts['button_reports'] += 1
        print('buttons=' + str(values), flush=True)

    with hardware_session(Path('/tmp') / ('luoshi-capture-' + token + '.lock')):
        options = dict(axis_convention=pyspacemouse.AxisConvention.ROS,
                       callback=report, dof_callback=motion, button_callback=buttons)
        mouse = (pyspacemouse.open_by_path(args.path, **options) if args.path
                 else pyspacemouse.open(**options))
        if mouse is None:
            raise RuntimeError('Cannot open SpaceMouse')
        try:
            print(f'只读检测 {args.seconds:g} 秒：请推动、拉起、扭转旋钮并按鼠标按键。'
                  '不会连接机械臂。Ctrl+C 提前结束。', flush=True)
            start = time.monotonic()
            next_print = start
            while time.monotonic() - start < args.seconds:
                diagnostics.poll(time.monotonic_ns())
                for _ in range(4):
                    mouse.read()
                now = time.monotonic()
                if now >= next_print:
                    print(f'{now-start:5.1f}s axes=' + str([round(x, 4) for x in axes])
                          + f" motion_reports={counts['motion_reports']}", flush=True)
                    next_print = now + .5
                time.sleep(.001)
        except KeyboardInterrupt:
            pass
        finally:
            mouse.close()
    result = dict(counts, peak_abs_axes=peaks, input_diagnostics=diagnostics.summary(),
                  hardware_robot_connected=False)
    if args.output:
        from usb_insertion.recording import atomic_json
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, result)
        print('Report: '+str(args.output.resolve()), flush=True)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if diagnostics.expirations:
        print('发现非零轴数据超过参考超时阈值；链路稳定性未通过。'
              '请对比轮询间隔和轴数据年龄，不能把收到过输入当作持续正常。')
        return 3
    if counts['nonzero_motion_reports']:
        print('已收到非零六轴输入，本次检测未观察到非零输入超时；不保证长时间稳定性。')
        return 0
    print('未收到非零六轴输入。如果检测期间确实操作了旋钮，请检查电源、配套接收器及所选路径。'
          '未操作鼠标时，此结果不能证明故障。')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
