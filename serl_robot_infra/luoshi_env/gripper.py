"""DH AG Modbus RTU transport and explicitly reviewed AG-160-95-W-S adapter.

The published AG V2.6 manual covers the AG-160-95 family. The W-S transport
and installed firmware still require deployment verification.
This adapter therefore requires a deployment-specific compatibility record.
Construction/connect/read never initialize or move the gripper. A successful
write confirms a register transaction, not completed physical movement.
"""

import copy
import math
import os
import struct
import threading
import time


AG_MANUAL_URL = (
    'https://www.dh-robotics.com/wp-content/uploads/2022/12/'
    'AG%E7%B3%BB%E5%88%97-%E6%93%8D%E4%BD%9C%E8%AF%B4%E6%98%8E%E4%B9%A6'
    'MODBUS-%E7%89%88V2.6-%E5%A4%A7%E5%AF%B0%E6%9C%BA%E5%99%A8%E4%BA%BA.pdf'
)
PROFILE = 'dh-ag-modbus-v2.6'
# AG V2.6, table 2.2 and sections 2.3.3.1--2.3.3.6 / 2.3.3.14.
# 0x0102 is reserved; this profile does NOT invent a velocity register.
INITIALIZE = 0x0100
FORCE = 0x0101
TARGET_POSITION = 0x0103
INITIALIZATION_STATE = 0x0200
GRIP_STATE = 0x0201
ACTUAL_POSITION = 0x0202
IO_MODE = 0x0402


class GripperError(RuntimeError):
    """Invalid or uncertain device state; the caller must stop/reconcile."""


class ModbusError(GripperError):
    pass


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in {low}..{high}')
    return value


def _duration(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be finite and positive')
    if not math.isfinite(value) or not 0 < value <= 2:
        raise ValueError(f'{name} must be in (0, 2] seconds')
    return float(value)


def crc16(data):
    """Modbus CRC16, appended low byte first on the wire."""
    result = 0xFFFF
    for value in data:
        result ^= value
        for _ in range(8):
            result = (result >> 1) ^ (0xA001 if result & 1 else 0)
    return result


class SerialModbusRTU:
    """One exclusive serial bus, bounded transactions, no automatic retries.

    Importing this module does not import pyserial or open a device. After a
    timeout/invalid reply, reconnect explicitly; a timed-out write may have
    reached the gripper. A caller sharing an RS485 bus must share this instance.
    """

    def __init__(self, config, *, serial_factory=None):
        self.config = copy.deepcopy(config)
        self.unit = _integer(config.get('slave_id'), 1, 247, 'slave_id')
        self.timeout = _duration(config.get('timeout_s', .15), 'timeout_s')
        self.baudrate = config.get('baudrate', 115200)
        if type(self.baudrate) is not int or self.baudrate not in (4800, 9600, 19200, 38400, 57600, 115200):
            raise ValueError('Unsupported AG baudrate')
        self.parity = config.get('parity', 'N')
        self.stopbits = config.get('stopbits', 1)
        if self.parity not in ('N', 'O', 'E') or type(self.stopbits) is not int or self.stopbits not in (1, 2):
            raise ValueError('Invalid serial parity/stopbits')
        if bool(config.get('port')) == bool(config.get('port_env')):
            raise ValueError('Specify exactly one of port or port_env')
        self.factory = serial_factory
        self.serial = None
        self.faulted = False
        self.lock = threading.RLock()
        self.last_end = 0.

    def connect(self):
        with self.lock:
            if self.serial is not None:
                if self.faulted:
                    raise ModbusError('RTU transport faulted; close and reconnect explicitly')
                return
            port = self.config.get('port') or os.environ.get(self.config['port_env'])
            if not isinstance(port, str) or not port:
                raise ValueError('Set the configured gripper serial-port environment variable')
            factory = self.factory
            if factory is None:
                import serial
                factory = serial.Serial
            self.serial = factory(port=port, baudrate=self.baudrate, bytesize=8,
                                  parity=self.parity, stopbits=self.stopbits,
                                  timeout=self.timeout, write_timeout=self.timeout,
                                  exclusive=True)
            self.faulted = False
            self.last_end = time.monotonic()

    def close(self):
        with self.lock:
            if self.serial is not None:
                stream, self.serial = self.serial, None
                stream.close()

    def _read_exact(self, size, deadline):
        result = bytearray()
        while len(result) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ModbusError('RTU transaction timed out; command outcome may be unknown')
            self.serial.timeout = remaining
            block = self.serial.read(size - len(result))
            if not block:
                raise ModbusError('RTU transaction timed out; command outcome may be unknown')
            result.extend(block)
        return bytes(result)

    def _exchange(self, function, address, value):
        with self.lock:
            if self.serial is None or self.faulted:
                raise ModbusError('RTU transport is not connected or is faulted')
            # RTU frame separation, at least 3.5 character times (1.75 ms above
            # 19200 baud). No queue of stale requests is retained after a fault.
            silence = max(.00175, 3.5 * (1 + 8 + self.stopbits + (self.parity != 'N')) / self.baudrate)
            time.sleep(max(0., self.last_end + silence - time.monotonic()))
            payload = struct.pack('>BBHH', self.unit, function, address, value)
            request = payload + struct.pack('<H', crc16(payload))
            deadline = time.monotonic() + self.timeout
            try:
                self.serial.reset_input_buffer()
                self.serial.write_timeout = max(.001, deadline - time.monotonic())
                if self.serial.write(request) != len(request):
                    raise ModbusError('Partial RTU write; command outcome may be unknown')
                header = self._read_exact(2, deadline)
                if header[0] != self.unit or header[1] not in (function, function | 0x80):
                    raise ModbusError('RTU response unit/function mismatch')
                if header[1] & 0x80:
                    response = header + self._read_exact(3, deadline)
                elif function == 3:
                    count = self._read_exact(1, deadline)
                    if count[0] != value * 2:
                        raise ModbusError('RTU register count mismatch')
                    response = header + count + self._read_exact(count[0] + 2, deadline)
                else:
                    response = header + self._read_exact(6, deadline)
                if crc16(response[:-2]) != struct.unpack('<H', response[-2:])[0]:
                    raise ModbusError('RTU response CRC mismatch')
                if response[1] & 0x80:
                    raise ModbusError(f'Modbus exception 0x{response[2]:02x}')
                if function == 6 and response != request:
                    raise ModbusError('RTU write echo mismatch; command outcome may be unknown')
                if time.monotonic() > deadline:
                    raise ModbusError('RTU transaction exceeded its deadline')
                return response
            except Exception:
                self.faulted = True
                raise
            finally:
                self.last_end = time.monotonic()

    def read_holding_registers(self, address, count):
        _integer(address, 0, 65535, 'address')
        _integer(count, 1, 125, 'count')
        if address + count > 65536:
            raise ValueError('Register range overflows')
        response = self._exchange(3, address, count)
        return list(struct.unpack('>' + 'H' * count, response[3:-2]))

    def write_single_register(self, address, value):
        _integer(address, 0, 65535, 'address')
        _integer(value, 0, 65535, 'value')
        self._exchange(6, address, value)


def validate_config(config):
    """Pure validation, including explicit protocol and mechanical calibration."""
    if config.get('model') != 'AG-160-95-W-S':
        raise ValueError('This deployment adapter preserves the reported model AG-160-95-W-S')
    if config.get('protocol_profile') != PROFILE:
        raise ValueError(f'Only the documented profile {PROFILE} is implemented')
    if config.get('protocol_verified') is not True or not config.get('verification_reference'):
        raise ValueError('AG-160-95-W-S protocol compatibility must be verified against its actual manual/firmware')
    if not isinstance(config['verification_reference'], str) or not config['verification_reference'].strip():
        raise ValueError('verification_reference must identify the actual compatibility evidence')
    if any(k in config for k in ('speed', 'speed_pct', 'speed_register')):
        raise ValueError('This AG profile has no verified speed register; 0x0102 is reserved')
    _integer(config.get('force_pct'), 20, 100, 'force_pct')
    a = _integer(config.get('open_position_raw'), 0, 1000, 'open_position_raw')
    b = _integer(config.get('close_position_raw'), 0, 1000, 'close_position_raw')
    if a == b:
        raise ValueError('Open and close targets must differ')
    calibration = config.get('width_calibration')
    if calibration is not None:
        if not isinstance(calibration, dict) or not calibration.get('id'):
            raise ValueError('Width calibration requires an identifier')
        raw, widths = calibration.get('position_raw'), calibration.get('width_m')
        if not isinstance(raw, list) or not isinstance(widths, list) or len(raw) < 2 or len(raw) != len(widths):
            raise ValueError('Width calibration requires equal-length position/width arrays')
        for position in raw:
            _integer(position, 0, 1000, 'calibrated position')
        if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0 for w in widths):
            raise ValueError('Calibrated widths must be finite nonnegative metres')
        if any(a >= b for a, b in zip(raw, raw[1:])):
            raise ValueError('Calibration positions must be strictly increasing')
        changes = [b - a for a, b in zip(widths, widths[1:])]
        if not (all(v > 0 for v in changes) or all(v < 0 for v in changes)):
            raise ValueError('Calibration widths must be strictly monotonic')


class AG16095:
    """Read-only preparation plus explicit, acknowledged gripper commands.

    `transport` must provide connect/close/read_holding_registers and
    write_single_register. Calls are synchronous and bounded by transport
    timeouts; run them on the acquisition worker, outside the robot servo loop.
    close() only closes communication. It does not open or stop the fingers.
    """

    def __init__(self, config, transport=None):
        validate_config(config)
        self.config = copy.deepcopy(config)
        if transport is None:
            settings = config.get('transport', {})
            if settings.get('kind') != 'serial_rtu':
                raise ValueError('Configure a host serial_rtu port; robot-end RS485 needs its own verified bridge')
            transport = SerialModbusRTU(settings)
        self.transport = transport
        self.connected = False
        self.command_uncertain = False
        self.sequence = 0
        self.lock = threading.RLock()

    def _read(self, address, count=1):
        values = self.transport.read_holding_registers(address, count)
        if not isinstance(values, (list, tuple)) or len(values) != count:
            raise GripperError('Invalid register response length')
        for value in values:
            if type(value) is not int or not 0 <= value <= 65535:
                raise GripperError('Invalid register response value')
        return values

    def connect(self):
        with self.lock:
            if self.command_uncertain:
                raise GripperError('Previous command outcome unknown; reconcile and create a new gripper session')
            if self.connected:
                return self.read_state()
            self.transport.connect()
            self.connected = True
            try:
                if self._read(IO_MODE)[0] != 0:
                    raise GripperError('AG IO mode enabled; configure verified Modbus operation before using this driver')
                return self.read_state()
            except Exception:
                self.close()
                raise

    prepare = connect

    def _require_connected(self):
        if not self.connected:
            raise GripperError('Gripper is not connected')
        if self.command_uncertain:
            raise GripperError('Previous command outcome unknown; do not retry motion automatically')

    def _width(self, position):
        calibration = self.config.get('width_calibration')
        if calibration is None:
            return None
        raw, widths = calibration['position_raw'], calibration['width_m']
        if position < raw[0] or position > raw[-1]:
            return None
        for i in range(1, len(raw)):
            if position <= raw[i]:
                fraction = (position - raw[i - 1]) / (raw[i] - raw[i - 1])
                return widths[i - 1] + fraction * (widths[i] - widths[i - 1])

    def read_state(self):
        with self.lock:
            self._require_connected()
            begin = time.monotonic_ns()
            initialized, grip, position = self._read(INITIALIZATION_STATE, 3)
            received = time.monotonic_ns()
            if initialized not in (0, 1, 2) or grip not in (0, 1, 2, 3) or not 0 <= position <= 1000:
                raise GripperError('AG returned invalid initialization/grip/position feedback')
            force = self._read(FORCE)[0]
            target = self._read(TARGET_POSITION)[0]
            if not 20 <= force <= 100 or not 0 <= target <= 1000:
                raise GripperError('AG returned invalid force/target setting')
            width = self._width(position) if initialized == 1 else None
            return dict(model=self.config['model'], initialized=initialized == 1,
                        initialization_state=initialized, grip_state=grip,
                        is_grasped=grip == 2, object_dropped=grip == 3,
                        moving=grip == 0 or initialized == 2, position_raw=position,
                        position_normalized=position / 1000., target_position_raw=target,
                        width_m=width, width_valid=width is not None,
                        width_source='calibrated_position_feedback' if width is not None else 'unavailable',
                        calibration_id=(self.config.get('width_calibration') or {}).get('id'),
                        force_setting_pct=force, measured_force_n=None,
                        speed_setting=None, speed_valid=False,
                        sample_start_monotonic_ns=begin, received_monotonic_ns=received,
                        completed_monotonic_ns=time.monotonic_ns())

    def _write(self, address, value):
        try:
            self.transport.write_single_register(address, value)
        except Exception:
            self.command_uncertain = True
            raise

    def initialize(self, *, full=False):
        """Explicitly moves fingers for homing/calibration; never automatic."""
        if type(full) is not bool:
            raise ValueError('full must be boolean')
        with self.lock:
            self._require_connected()
            if self._read(IO_MODE)[0] != 0:
                raise GripperError('AG IO mode is enabled')
            state = self.read_state()
            if state['moving'] or state['initialization_state'] == 2:
                raise GripperError('Wait for current gripper motion/initialization before initializing')
            stamp = time.monotonic_ns()
            self._write(INITIALIZE, 0xA5 if full else 1)
            self.sequence += 1
            return dict(sequence=self.sequence, operation='full_initialize' if full else 'initialize',
                        sent_monotonic_ns=stamp, acknowledged_monotonic_ns=time.monotonic_ns(),
                        register_acknowledged=True, completion_confirmed=False)

    def command(self, action):
        if action not in ('open', 'close'):
            raise ValueError('Gripper command must be open or close')
        with self.lock:
            self._require_connected()
            if self._read(IO_MODE)[0] != 0:
                raise GripperError('AG IO mode is enabled')
            state = self.read_state()
            if not state['initialized'] or state['moving']:
                raise GripperError('Wait for explicit initialization/current gripper motion to complete')
            target = self.config[action + '_position_raw']
            begin = time.monotonic_ns()
            try:
                self._write(FORCE, self.config['force_pct'])
                if self._read(FORCE)[0] != self.config['force_pct']:
                    raise GripperError('Force setting readback mismatch; no position command sent')
                self._write(TARGET_POSITION, target)
                if self._read(TARGET_POSITION)[0] != target:
                    raise GripperError('Target register readback mismatch; command outcome unknown')
            except Exception:
                self.command_uncertain = True
                raise
            self.sequence += 1
            return dict(sequence=self.sequence, operation=action, position_raw=target,
                        force_pct=self.config['force_pct'], sent_monotonic_ns=begin,
                        acknowledged_monotonic_ns=time.monotonic_ns(),
                        register_acknowledged=True, completion_confirmed=False)

    def close(self):
        with self.lock:
            self.connected = False
            self.transport.close()


# Preserve imports from historical scripts; validation requires the corrected model.
AG16590 = AG16095
