import argparse
import csv
import ipaddress
import logging
import math
import os
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


LOGGER = logging.getLogger(__name__)
STATE_TIMEOUT = 5.0
POLL_INTERVAL = 0.2
HEADER = tuple(f"q{i}" for i in range(1, 8))
PERIOD = 0.01
WRITE_QUEUE_SIZE = 1000
WRITER_JOIN_TIMEOUT = 5.0
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


class StopRequested(Exception):
    pass


class StopFlag:
    """信号处理器只写普通标志，不获取 Event/Condition 的锁。"""

    def __init__(self):
        self.requested = False

    def is_set(self):
        return self.requested

    def wait(self, timeout):
        if not self.requested:
            time.sleep(timeout)
        return self.requested


@dataclass
class Arm:
    name: str
    ip: str
    robot: object
    drag_requested: bool = False

    @property
    def label(self):
        return f"{self.name} ({self.ip})"


def ipv4_address(value):
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as exc:
        raise argparse.ArgumentTypeError(f"无效的 IPv4 地址：{value}") from exc
    if address.is_unspecified or address.is_multicast or address.is_loopback:
        raise argparse.ArgumentTypeError("请使用可与机器人通信的网卡 IPv4 地址。")
    return str(address)


def finite_positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("必须是有限的正数。")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="AR 双臂轴空间自由拖拽；可选记录一臂的 100 Hz rad CSV；Ctrl+C 退出并下电。"
    )
    parser.add_argument(
        "--left-ip", type=ipv4_address, default="ROKAE_HOST_UNSET", help="左臂 IP（默认：%(default)s）"
    )
    parser.add_argument(
        "--right-ip", type=ipv4_address, default="ROKAE_HOST_UNSET", help="右臂 IP（默认：%(default)s）"
    )
    parser.add_argument("--record", choices=("none", "left", "right"), default="none", help="只记录所选一臂；默认不记录")
    parser.add_argument("--local-ip", type=ipv4_address, default="ROKAE_HOST_UNSET", help="所选记录臂的 SDK 连接本机地址（默认：%(default)s）；普通查询不启动状态订阅")
    parser.add_argument(
        "--trim-threshold-rad", type=finite_positive, default=0.0001,
        help="首尾裁剪的相邻记录帧最大关节变化阈值，rad（默认：%(default)s）",
    )
    parser.add_argument(
        "--max-lateness-ms", type=finite_positive, default=5.0,
        help="查询开始相对计划时刻允许的最大迟到，ms，必须小于 10（默认：%(default)s）",
    )
    args = parser.parse_args(argv)
    if args.max_lateness_ms >= PERIOD * 1000:
        parser.error("--max-lateness-ms 必须小于 10 ms，不允许跳帧或突发补采。")
    if args.left_ip == args.right_ip:
        parser.error("左右臂 IP 不能相同。")
    if args.record != "none" and args.local_ip in (args.left_ip, args.right_ip):
        parser.error("--local-ip 是本机地址，不能使用机械臂地址。")
    return args


def checked_call(arm, method, *args, **kwargs):
    """每次调用使用独立错误码；缺少错误码时也不能视为成功。"""
    ec = {}
    result = getattr(arm.robot, method)(*args, ec, **kwargs)
    if ec.get("ec") != 0:
        raise RuntimeError(f"{arm.label} {method} 失败：{ec}")
    return result


def check_stop(stop_event):
    if stop_event is not None and stop_event.is_set():
        raise StopRequested("收到退出请求")


def wait_for_state(arm, method, expected, stop_event=None):
    deadline = time.monotonic() + STATE_TIMEOUT
    while True:
        check_stop(stop_event)
        actual = checked_call(arm, method)
        if actual == expected:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"{arm.label} 等待 {method} 超时：预期 {expected}，实际 {actual}"
            )
        if stop_event is None:
            time.sleep(POLL_INTERVAL)
        else:
            stop_event.wait(POLL_INTERVAL)


def seven_values(values):
    point = tuple(values)
    if len(point) != 7 or not all(math.isfinite(value) for value in point):
        raise ValueError("本体关节位置必须恰好包含七个有限数值，且不含外部轴。")
    return point


class TrajectoryRecorder:
    """主线程仅校验和入队；后台写原始 CSV，下电后再流式裁剪。"""

    def __init__(self, arm_name, ip, threshold, directory=None):
        directory = LOG_DIR if directory is None else Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        stem = f"drag_{arm_name}_{ip.replace('.', '-')}_{stamp}_100hz_rad"
        self.path = directory / f"{stem}.csv"
        self.raw_path = directory / f"{stem}.raw.csv.partial"
        self.trim_path = directory / f"{stem}.trim.csv.partial"
        self.threshold = threshold
        self.rows = 0
        self.previous = None
        self.first_motion_before = None
        self.last_motion = None
        self.error = None
        self.finished = False
        self.items = queue.Queue(maxsize=WRITE_QUEUE_SIZE)
        self.writer_stop = threading.Event()
        self.stream = self.raw_path.open("x", encoding="utf-8", newline="")
        try:
            self.writer = csv.writer(self.stream, lineterminator="\n")
            self.writer.writerow(HEADER)
            self.stream.flush()
            self.thread = threading.Thread(target=self._write, name="trajectory-writer", daemon=True)
            self.thread.start()
        except BaseException:
            self.stream.close()
            raise
        LOGGER.info("原始轨迹临时文件：%s", self.raw_path)

    def check_error(self):
        if self.error is not None:
            raise RuntimeError(f"轨迹后台写盘失败，保留临时文件 {self.raw_path}：{self.error}") from self.error

    def submit(self, values):
        self.check_error()
        if self.finished:
            raise RuntimeError("记录已结束，不能再添加轨迹帧。")
        point = seven_values(values)
        try:
            self.items.put_nowait(point)
        except queue.Full as exc:
            raise RuntimeError("轨迹写盘队列已满；停止记录，不丢帧继续。") from exc
        if self.previous is not None:
            change = max(abs(current - previous) for current, previous in zip(point, self.previous))
            if change > self.threshold:
                if self.first_motion_before is None:
                    self.first_motion_before = self.rows - 1
                self.last_motion = self.rows
        self.previous = point
        self.rows += 1

    def _write(self):
        try:
            last_flush = time.monotonic()
            while not self.writer_stop.is_set() or not self.items.empty():
                try:
                    point = self.items.get(timeout=0.05)
                except queue.Empty:
                    point = None
                if point is not None:
                    self.writer.writerow(point)
                now = time.monotonic()
                if now - last_flush >= 1.0:
                    self.stream.flush()
                    last_flush = now
            self.stream.flush()
            os.fsync(self.stream.fileno())
        except BaseException as exc:
            self.error = exc
        finally:
            try:
                self.stream.close()
            except BaseException as exc:
                self.error = self.error or exc

    def finish(self, success):
        self.finished = True
        self.writer_stop.set()
        self.thread.join(timeout=WRITER_JOIN_TIMEOUT)
        if self.thread.is_alive():
            raise RuntimeError(f"等待写盘线程超时；未生成正式轨迹，保留 {self.raw_path}")
        self.check_error()
        if not success:
            LOGGER.warning("本次运行未成功，原始记录不定稿：%s", self.raw_path)
            return None
        if self.first_motion_before is None:
            LOGGER.warning(
                "未检测到超过 %.6g rad/帧的运动，不生成有效运动轨迹；原始记录：%s",
                self.threshold, self.raw_path,
            )
            return None

        kept = 0
        seen = 0
        with self.raw_path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.reader(source, strict=True)
            if tuple(next(reader, ())) != HEADER:
                raise ValueError("原始临时 CSV 表头不符合轨迹格式。")
            with self.trim_path.open("x", encoding="utf-8", newline="") as target:
                writer = csv.writer(target, lineterminator="\n")
                writer.writerow(HEADER)
                for index, row in enumerate(reader):
                    seven_values(tuple(float(value) for value in row))
                    seen += 1
                    if self.first_motion_before <= index <= self.last_motion:
                        # 保留原始文本，不重新量化、平滑或转换关节值。
                        writer.writerow(row)
                        kept += 1
                if seen != self.rows or kept < 2:
                    raise ValueError("原始轨迹帧数不符，或裁剪后不足两帧。")
                target.flush()
                os.fsync(target.fileno())
        # 同目录硬链接以原子方式发布且绝不覆盖已有文件，不使用会覆盖的 replace。
        os.link(self.trim_path, self.path)
        for temporary in (self.trim_path, self.raw_path):
            try:
                temporary.unlink()
            except OSError as exc:
                LOGGER.warning("轨迹已保存，但未能删除临时文件 %s：%s", temporary, exc)
        LOGGER.info(
            "轨迹已保存：%s；原始 %d 帧，裁去开头 %d 帧、末尾 %d 帧；"
            "保留 %d 帧，标称时长 %.3f s，目标 100 Hz，rad。",
            self.path, self.rows, self.first_motion_before, self.rows - 1 - self.last_motion,
            kept, (kept - 1) * PERIOD,
        )
        LOGGER.warning("记录文件未做速度/加速度、静止衔接或碰撞校验；回放前必须另行检查。")
        return self.path


@dataclass
class QueryTimingStats:
    count: int = 0
    first_start: float = 0.0
    last_start: float = 0.0
    first_return: float = 0.0
    last_return: float = 0.0
    min_interval: float = math.inf
    max_interval: float = 0.0
    min_return_interval: float = math.inf
    max_return_interval: float = 0.0
    max_duration: float = 0.0
    max_lateness: float = 0.0

    def record(self, started, completed, deadline):
        if self.count:
            self.min_interval = min(self.min_interval, started - self.last_start)
            self.max_interval = max(self.max_interval, started - self.last_start)
            self.min_return_interval = min(self.min_return_interval, completed - self.last_return)
            self.max_return_interval = max(self.max_return_interval, completed - self.last_return)
        else:
            self.first_start = started
            self.first_return = completed
        self.count += 1
        self.last_start = started
        self.last_return = completed
        self.max_duration = max(self.max_duration, completed - started)
        self.max_lateness = max(self.max_lateness, started - deadline)

    def report(self):
        LOGGER.info(
            "jointPos 查询记录 %d 帧（含裁剪前首尾）；最大查询耗时 %.3f ms，最大开始迟到 %.3f ms。",
            self.count, self.max_duration * 1000, self.max_lateness * 1000,
        )
        if self.count < 2:
            return
        mean = (self.last_start - self.first_start) / (self.count - 1)
        return_mean = (self.last_return - self.first_return) / (self.count - 1)
        LOGGER.info(
            "主机查询开始间隔 min/mean/max=%.3f/%.3f/%.3f ms；"
            "返回间隔 min/mean/max=%.3f/%.3f/%.3f ms；这些不是控制器采样时间戳。",
            self.min_interval * 1000, mean * 1000, self.max_interval * 1000,
            self.min_return_interval * 1000, return_mean * 1000, self.max_return_interval * 1000,
        )


class PeriodicJointSampler:
    """普通关节查询，目标 100 Hz；超期报错，不跳帧或突发补采。"""

    def __init__(self, arm, stop_event, on_sample, max_lateness_ms):
        self.arm = arm
        self.stop_event = stop_event
        self.on_sample = on_sample
        self.max_lateness = max_lateness_ms / 1000
        self.origin = None
        self.index = 0
        self.stats = QueryTimingStats()

    def capture(self):
        check_stop(self.stop_event)
        if self.origin is None:
            self.origin = time.monotonic()
        deadline = self.origin + self.index * PERIOD
        while True:
            check_stop(self.stop_event)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self.stop_event.wait(remaining)

        started = time.monotonic()
        lateness = started - deadline
        if lateness > self.max_lateness:
            raise RuntimeError(
                f"{self.arm.label} 第 {self.index} 帧查询开始迟到 {lateness * 1000:.3f} ms，"
                f"超过 {self.max_lateness * 1000:.3f} ms；不跳帧或补采。"
            )
        # jointPos 返回本体关节和可能存在的外部轴，只记录本体 J1～J7。
        values = tuple(checked_call(self.arm, "jointPos"))
        completed = time.monotonic()
        check_stop(self.stop_event)
        if completed >= deadline + PERIOD:
            raise RuntimeError(
                f"{self.arm.label} 第 {self.index} 帧 jointPos 查询耗时 {(completed - started) * 1000:.3f} ms，"
                "完成时已跨过下一 10 ms 时隙；不跳帧或突发补采。"
            )
        if len(values) < 7:
            raise ValueError(f"{self.arm.label} jointPos 返回不足七个本体关节。")
        point = seven_values(values[:7])
        self.on_sample(point)
        self.stats.record(started, completed, deadline)
        self.index += 1


def check_drag_states(arms, sdk, stop_event):
    for arm in arms:
        check_stop(stop_event)
        state = checked_call(arm, "operationState")
        if state != sdk.OperationState.drag:
            raise RuntimeError(f"{arm.label} 已离开拖拽模式，当前状态：{state}")


def cleanup(arms, sdk):
    """先向所有已登记的机械臂发送清理指令，再逐臂验证与断连。"""
    success = True
    for arm in arms:
        if arm.drag_requested:
            try:
                checked_call(arm, "disableDrag")
                LOGGER.info("%s 已关闭拖拽。", arm.label)
            except Exception as exc:
                success = False
                LOGGER.error("%s 关闭拖拽失败：%s", arm.label, exc)
        # 关闭拖拽失败时仍必须尝试下电，也不能阻断另一臂的清理。
        try:
            checked_call(arm, "setPowerState", False)
        except Exception as exc:
            success = False
            LOGGER.error("%s 下电指令失败：%s", arm.label, exc)

    for arm in arms:
        try:
            wait_for_state(arm, "powerState", sdk.PowerState.off)
            LOGGER.info("%s 已确认下电。", arm.label)
        except Exception as exc:
            success = False
            LOGGER.critical("%s 未能确认下电，请立即现场检查并按需急停：%s", arm.label, exc)
        try:
            checked_call(arm, "disconnectFromRobot")
        except Exception as exc:
            success = False
            LOGGER.error("%s 断开连接失败：%s", arm.label, exc)
    return success


def run(sdk, args, stop_event):
    arms = []
    recorder = None
    sampler = None
    exit_code = 0
    try:
        check_stop(stop_event)
        # 记录目录、文件权限和表头先检查，失败时尚未连接机械臂。
        if args.record != "none":
            ip = args.left_ip if args.record == "left" else args.right_ip
            recorder = TrajectoryRecorder(args.record, ip, args.trim_threshold_rad)
        for name, ip, key in (("左臂", args.left_ip, "left"), ("右臂", args.right_ip, "right")):
            check_stop(stop_event)
            if recorder is not None:
                recorder.check_error()
            arm = Arm(name, ip, sdk.ArRobot())
            arms.append(arm)
            LOGGER.info("正在连接 %s……", arm.label)
            try:
                local_ip = args.local_ip if args.record == key else ""
                arm.robot.connectToRobot(ip, local_ip)
            except Exception as exc:
                raise RuntimeError(f"{arm.label} 连接失败：{exc}") from exc

        for arm in arms:
            check_stop(stop_event)
            checked_call(arm, "setPowerState", False)
            wait_for_state(arm, "powerState", sdk.PowerState.off, stop_event)
            check_stop(stop_event)
            checked_call(arm, "setOperateMode", sdk.OperateMode.manual)
            wait_for_state(arm, "operateMode", sdk.OperateMode.manual, stop_event)
            check_stop(stop_event)
            checked_call(arm, "moveReset")

        for arm in arms:
            check_stop(stop_event)
            arm.drag_requested = True
            checked_call(
                arm, "enableDrag", int(sdk.DragParameterSpace.jointSpace),
                int(sdk.DragParameterType.freely),
                # SDK 将此参数描述为免按键拖动开关；False 保留末端按键使能。
                enable_drag_button=False,
            )
            wait_for_state(arm, "operationState", sdk.OperationState.drag, stop_event)
            LOGGER.info("%s 已开启轴空间自由拖拽，需按住末端拖拽键。", arm.label)

        if recorder is not None:
            recording_arm = arms[0] if args.record == "left" else arms[1]
            sampler = PeriodicJointSampler(recording_arm, stop_event, recorder.submit, args.max_lateness_ms)
            LOGGER.info(
                "记录 %s：jointPos 普通查询，目标 100 Hz（非严格采样），rad；"
                "首尾运动阈值 %.6g rad/帧。",
                recording_arm.label, args.trim_threshold_rad,
            )
        LOGGER.info("双臂拖拽已就绪。请注意双臂及周边碰撞；按 Ctrl+C 退出并下电。")
        if sampler is None:
            while not stop_event.wait(0.5):
                check_drag_states(arms, sdk, stop_event)
        else:
            next_check = time.monotonic() + 0.5
            while True:
                check_stop(stop_event)
                recorder.check_error()
                sampler.capture()
                now = time.monotonic()
                if now >= next_check:
                    check_drag_states(arms, sdk, stop_event)
                    next_check = time.monotonic() + 0.5
    except (StopRequested, KeyboardInterrupt):
        LOGGER.info("收到退出请求。")
    except Exception as exc:
        exit_code = 1
        LOGGER.error("双臂拖拽终止：%s", exc)
    finally:
        LOGGER.info("正在关闭拖拽并下电，请等待清理完成，不要强制终止进程。")
        if not cleanup(arms, sdk):
            exit_code = 1
            LOGGER.error("清理存在失败，请现场确认两臂均已停止拖拽并下电。")
        if recorder is not None:
            try:
                recorder.finish(success=exit_code == 0)
            except Exception as exc:
                exit_code = 1
                LOGGER.error("轨迹文件未能成功定稿，保留临时文件：%s", exc)
        if sampler is not None:
            sampler.stats.report()
    return exit_code


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prefix = Path(sys.prefix).resolve()
    if prefix.name != "xcore" or not (prefix / "conda-meta").is_dir():
        LOGGER.error("请先 conda activate xcore，再执行此脚本。")
        return 1
    try:
        import xCoreSDK_python as sdk
    except (ImportError, OSError) as exc:
        LOGGER.error("无法加载 SDK：%s", exc)
        LOGGER.error("请先在项目根目录执行：conda run -n xcore python -I -B scripts/setup_sdk.py")
        return 1

    LOGGER.info("目标：左臂 %s；右臂 %s。", args.left_ip, args.right_ip)
    LOGGER.warning("此操作会切换两臂控制状态；请确认负载、安装方向及现场安全配置正确。")
    if args.record != "none":
        LOGGER.warning(
            "记录使用 jointPos 普通查询，不启动实时状态订阅；100 Hz 是目标调度频率，"
            "查询返回时刻不是控制器采样时刻，CSV 的 10 ms 间隔及轨迹时长均为标称值。"
        )
    stop_event = StopFlag()
    stop_signal = None

    def request_stop(signum, frame):
        nonlocal stop_signal
        stop_signal = signum
        stop_event.requested = True

    previous_handlers = {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, request_stop)
        exit_code = run(sdk, args, stop_event)
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    if exit_code == 0 and stop_signal is not None:
        return 128 + stop_signal
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

