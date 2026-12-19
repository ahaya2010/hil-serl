"""AR5 双臂关节路点 API；默认离线校验，execute=True 才操作实机。

输入 left/right: 同长度 N×7，绝对关节角 rad，第一帧须接近当前姿态。
逐点 MoveAbsJ，两臂都到位后推进；无时间戳语义，不是同步 ServoJ。
"""
import argparse
import ipaddress
import json
import logging
import math
import signal
import time
from dataclasses import dataclass
from numbers import Real

LOG = logging.getLogger(__name__)


def point(values):
    values = tuple(values)
    if len(values) != 7 or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in values):
        raise ValueError('每个路点必须是七个有限数值（J1～J7，rad）')
    return tuple(float(v) for v in values)


def validate_trajectory(left, right, max_step=0.2):
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError('max_step 必须是有限正数')
    arms = tuple(tuple(point(q) for q in arm) for arm in (left, right))
    if len(arms[0]) < 2 or len(arms[0]) != len(arms[1]):
        raise ValueError('左右轨迹长度必须相同，且至少两帧')
    for name, rows in zip(('left', 'right'), arms):
        for i, (a, b) in enumerate(zip(rows, rows[1:]), 1):
            if max(abs(x-y) for x, y in zip(a, b)) > max_step:
                raise ValueError(f'{name} 第 {i} 帧关节跳变超过 {max_step} rad')
    return arms


def call(robot, method, *args):
    ec = {}
    result = getattr(robot, method)(*args, ec)
    if ec.get('ec') != 0:
        raise RuntimeError(f'{method} 失败：{ec}')
    return result


@dataclass
class Arm:
    robot: object
    ip: str
    owned: bool = False


class Cancelled(RuntimeError):
    pass


def send_dual_trajectory(left, right, *, left_ip='ROKAE_HOST_UNSET',
                         right_ip='ROKAE_HOST_UNSET', local_ip='', execute=False,
                         speed_ratio=0.05, max_step=0.2, waypoint_timeout=30.0,
                         stop_event=None, sdk=None):
    """阻塞执行一个完整轨迹块，返回完成点数；失败抛异常并尝试停止两臂。

    execute=False 不加载 SDK、不连接。支持 list 或 NumPy N×7 数组。
    stop_event 可传入 threading.Event；由其他线程 set() 请求取消。
    sdk 参数供离线测试注入。实机需独占两臂控制权，结束后双臂下电。
    """
    trajectories = validate_trajectory(left, right, max_step)
    addresses = [str(ipaddress.IPv4Address(ip)) for ip in (left_ip, right_ip)]
    if addresses[0] == addresses[1]:
        raise ValueError('左右臂 IP 不得相同')
    if local_ip and (str(ipaddress.IPv4Address(local_ip)) in addresses):
        raise ValueError('local_ip 不能等于机器人 IP')
    if not math.isfinite(speed_ratio) or not 0 < speed_ratio <= 1:
        raise ValueError('speed_ratio 必须在 (0, 1] 内')
    if not math.isfinite(waypoint_timeout) or waypoint_timeout <= 0:
        raise ValueError('waypoint_timeout 必须是有限正数')
    if not execute:
        return {'executed': False, 'waypoints': len(trajectories[0])}
    if sdk is None:
        import xCoreSDK_python as sdk

    def check():
        if stop_event is not None and stop_event.is_set():
            raise Cancelled('已请求停止双臂轨迹')

    def checked(arm, method, *args):
        check()
        result = call(arm.robot, method, *args)
        check()
        return result

    def wait_state(arm, method, expected, cancellable=True):
        deadline = time.monotonic() + 5
        while True:
            if cancellable:
                check()
            if call(arm.robot, method) == expected:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(f'{arm.ip} 等待 {method} 超时')
            time.sleep(0.02)

    arms = []
    cleanup_errors = []
    try:
        for ip in addresses:
            check()
            arm = Arm(sdk.ArRobot(), ip)
            arms.append(arm)  # 连接部分失败时也尝试断开。
            arm.robot.connectToRobot(ip, local_ip)
            check()
        # 两臂全部预检通过才上电，不自动回到远离当前姿态的轨迹起点。
        for arm, rows in zip(arms, trajectories):
            if checked(arm, 'robotInfo').joint_num != 7:
                raise RuntimeError(f'{arm.ip} 不是七轴机器人')
            if checked(arm, 'operationState') != sdk.OperationState.idle:
                raise RuntimeError(f'{arm.ip} 不空闲，请先退出拖拽或其他控制程序')
            if checked(arm, 'powerState') not in (sdk.PowerState.on, sdk.PowerState.off):
                raise RuntimeError(f'{arm.ip} 电源/安全状态异常')
            current = point(checked(arm, 'jointPos'))
            if max(abs(v) for v in point(checked(arm, 'jointVel'))) > 0.01:
                raise RuntimeError(f'{arm.ip} 尚未静止')
            if max(abs(a-b) for a, b in zip(current, rows[0])) > 0.02:
                raise RuntimeError(f'{arm.ip} 首帧距当前姿态超过 0.02 rad，拒绝自动回起点')
            limits = sdk.PyTypeVectorArrayDouble2()
            if not checked(arm, 'getSoftLimit', limits):
                raise RuntimeError(f'{arm.ip} 未启用软限位')
            bounds = limits.content()
            if len(bounds) != 7:
                raise RuntimeError('未取得七轴软限位')
            for j, bound in enumerate(bounds):
                if len(bound) != 2 or not all(math.isfinite(v) for v in bound) or bound[0] >= bound[1]:
                    raise RuntimeError('软限位数据无效')
                if any(not bound[0] <= q[j] <= bound[1] for q in (current, *rows)):
                    raise ValueError(f'{arm.ip} J{j+1} 路点超出控制器软限位')
        for arm in arms:
            check()
            arm.owned = True
            checked(arm, 'setPowerState', False)
            wait_state(arm, 'powerState', sdk.PowerState.off)
            checked(arm, 'setMotionControlMode', sdk.MotionControlMode.NrtCommandMode)
            checked(arm, 'setOperateMode', sdk.OperateMode.automatic)
            wait_state(arm, 'operateMode', sdk.OperateMode.automatic)
            checked(arm, 'moveReset')
        for arm in arms:
            checked(arm, 'setPowerState', True)
            wait_state(arm, 'powerState', sdk.PowerState.on)

        for index, targets in enumerate(zip(*trajectories)):
            for arm, target in zip(arms, targets):
                checked(arm, 'moveReset')
                command = sdk.MoveAbsJCommand(list(target), 100.0, 0.0)
                command.jointSpeed = speed_ratio
                checked(arm, 'moveAppend', [command], sdk.PyString())
            # NRT 启动调用顺序发送：没有共同的控制器时钟/硬同步保证。
            started = time.monotonic()
            for arm in arms:
                checked(arm, 'moveStart')
            LOG.info('路点 %d/%d 已启动，双臂启动调用共 %.3f ms',
                     index+1, len(trajectories[0]), (time.monotonic()-started)*1000)
            stable_since = None
            while True:
                check()
                ready = True
                for arm, target in zip(arms, targets):
                    state = checked(arm, 'operationState')
                    if state not in (sdk.OperationState.idle, sdk.OperationState.moving):
                        raise RuntimeError(f'{arm.ip} 运动状态异常：{state}')
                    if checked(arm, 'powerState') != sdk.PowerState.on:
                        raise RuntimeError(f'{arm.ip} 运动期间掉电')
                    if checked(arm, 'operateMode') != sdk.OperateMode.automatic:
                        raise RuntimeError(f'{arm.ip} 已退出自动模式')
                    q = point(checked(arm, 'jointPos'))
                    dq = point(checked(arm, 'jointVel'))
                    ready &= (state == sdk.OperationState.idle
                              and max(abs(a-b) for a, b in zip(q, target)) <= 0.003
                              and max(abs(v) for v in dq) <= 0.01)
                now = time.monotonic()
                if now-started > waypoint_timeout:
                    raise TimeoutError(f'路点 {index} 双臂到位超时')
                stable_since = (stable_since if stable_since is not None else now) if ready else None
                if stable_since is not None and now-stable_since >= 0.2:
                    break
                time.sleep(0.02)
    finally:
        def attempt(arm, method, *args):
            try:
                call(arm.robot, method, *args)
            except Exception as exc:
                cleanup_errors.append(f'{arm.ip} {method}: {exc}')
                LOG.error('清理失败：%s', cleanup_errors[-1])
        # 先向所有已接管机械臂发停止，再下电；任一失败不跳过另一臂。
        for arm in arms:
            if arm.owned:
                attempt(arm, 'stop')
        for arm in arms:
            if arm.owned:
                attempt(arm, 'setPowerState', False)
        for arm in arms:
            if arm.owned:
                try:
                    wait_state(arm, 'powerState', sdk.PowerState.off, False)
                except Exception as exc:
                    cleanup_errors.append(str(exc))
                    LOG.critical('%s 无法确认下电，请现场检查：%s', arm.ip, exc)
                else:
                    attempt(arm, 'moveReset')
                    attempt(arm, 'setMotionControlMode', sdk.MotionControlMode.Idle)
                    attempt(arm, 'setOperateMode', sdk.OperateMode.manual)
            attempt(arm, 'disconnectFromRobot')
    if cleanup_errors:
        raise RuntimeError('轨迹结束但清理不完整：' + '; '.join(cleanup_errors))
    return {'executed': True, 'waypoints': len(trajectories[0])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory', help='JSON: {"units":"rad", "left":[...], "right":[...]}')
    parser.add_argument('--left-ip', default='ROKAE_HOST_UNSET')
    parser.add_argument('--right-ip', default='ROKAE_HOST_UNSET')
    parser.add_argument('--local-ip', default='')
    parser.add_argument('--speed-ratio', type=float, default=0.05)
    parser.add_argument('--max-step', type=float, default=0.2)
    parser.add_argument('--waypoint-timeout', type=float, default=30)
    parser.add_argument('--execute', action='store_true', help='连接、自动模式上电、执行；结束双臂下电')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    # 信号处理器不调用 SDK、不获取线程锁；普通布尔值在轮询时检查。
    class Stop:
        requested = False
        def is_set(self):
            return self.requested
    stop = Stop()
    def cancel(signum, frame):
        stop.requested = True
    handlers = {s: signal.signal(s, cancel) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        with open(args.trajectory, encoding='utf-8') as f:
            data = json.load(f)
        if data.get('units') != 'rad':
            raise ValueError('JSON units 必须明确为 rad')
        result = send_dual_trajectory(data['left'], data['right'],
            left_ip=args.left_ip, right_ip=args.right_ip, local_ip=args.local_ip,
            execute=args.execute, speed_ratio=args.speed_ratio, max_step=args.max_step,
            waypoint_timeout=args.waypoint_timeout, stop_event=stop)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        LOG.error('%s', exc)
        return 1
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)


if __name__ == '__main__':
    raise SystemExit(main())
