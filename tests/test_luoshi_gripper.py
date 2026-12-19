"""AG protocol and lifecycle checks; no serial port or robot is opened."""

import struct
import unittest

from luoshi_env.gripper import (
    ACTUAL_POSITION, AG16590, FORCE, GRIP_STATE, INITIALIZATION_STATE,
    INITIALIZE, IO_MODE, TARGET_POSITION, GripperError, ModbusError,
    SerialModbusRTU, crc16,
)


def configuration():
    return dict(model='AG-160-95-W-S', protocol_profile='dh-ag-modbus-v2.6',
                protocol_verified=True, verification_reference='fake-device-test-only',
                force_pct=25, open_position_raw=900, close_position_raw=100)


class FakeRegisters:
    def __init__(self):
        self.registers = {INITIALIZATION_STATE: 1, GRIP_STATE: 1, ACTUAL_POSITION: 500,
                          FORCE: 20, TARGET_POSITION: 500, IO_MODE: 0}
        self.writes = []
        self.connected = False
        self.fail_write = None

    def connect(self):
        self.connected = True

    def close(self):
        self.connected = False

    def read_holding_registers(self, address, count):
        if not self.connected:
            raise RuntimeError('not connected')
        return [self.registers[address + i] for i in range(count)]

    def write_single_register(self, address, value):
        self.writes.append((address, value))
        if address == self.fail_write:
            raise ModbusError('lost acknowledgement')
        self.registers[address] = value


class GripperTests(unittest.TestCase):
    def make(self, config=None):
        registers = FakeRegisters()
        gripper = AG16590(config or configuration(), transport=registers)
        return gripper, registers

    def test_unverified_exact_model_is_rejected_before_connect(self):
        config = configuration()
        config['protocol_verified'] = False
        registers = FakeRegisters()
        with self.assertRaisesRegex(ValueError, 'compatibility'):
            AG16590(config, registers)
        self.assertFalse(registers.connected)
        self.assertFalse(registers.writes)

    def test_connect_read_and_close_never_initialize_or_open(self):
        g, registers = self.make()
        self.assertFalse(registers.connected)
        g.connect()
        state = g.read_state()
        self.assertEqual(state['position_raw'], 500)
        self.assertIsNone(state['width_m'])
        self.assertFalse(state['width_valid'])
        self.assertFalse(state['speed_valid'])
        self.assertIsNone(state['measured_force_n'])
        self.assertLessEqual(state['sample_start_monotonic_ns'], state['received_monotonic_ns'])
        self.assertLessEqual(state['received_monotonic_ns'], state['completed_monotonic_ns'])
        g.close()
        self.assertFalse(registers.writes)

    def test_width_uses_actual_feedback_and_explicit_nonlinear_calibration(self):
        config = configuration()
        config['width_calibration'] = dict(id='fixture-test', position_raw=[0, 500, 1000],
                                           width_m=[0., .02, .08])
        g, registers = self.make(config)
        registers.registers[ACTUAL_POSITION] = 750
        registers.registers[TARGET_POSITION] = 1000
        state = g.connect()
        self.assertAlmostEqual(state['width_m'], .05)
        self.assertEqual(state['calibration_id'], 'fixture-test')
        self.assertEqual(state['width_source'], 'calibrated_position_feedback')

    def test_uncalibrated_range_and_uninitialized_width_marked_invalid(self):
        config = configuration()
        config['width_calibration'] = dict(id='partial', position_raw=[400, 600], width_m=[.02, .04])
        g, registers = self.make(config)
        g.connect()
        registers.registers[ACTUAL_POSITION] = 700
        self.assertFalse(g.read_state()['width_valid'])
        registers.registers[ACTUAL_POSITION] = 500
        registers.registers[INITIALIZATION_STATE] = 0
        self.assertFalse(g.read_state()['width_valid'])

    def test_bad_calibration_and_unknown_speed_register_rejected(self):
        config = configuration()
        config['speed_pct'] = 20
        with self.assertRaisesRegex(ValueError, 'reserved'):
            self.make(config)
        del config['speed_pct']
        config['width_calibration'] = dict(id='invalid', position_raw=[0, 500, 1000], width_m=[0., .05, .02])
        with self.assertRaisesRegex(ValueError, 'monotonic'):
            self.make(config)

    def test_io_mode_is_checked_without_reconfiguration(self):
        g, registers = self.make()
        registers.registers[IO_MODE] = 1
        with self.assertRaisesRegex(GripperError, 'IO mode'):
            g.connect()
        self.assertFalse(registers.connected)
        self.assertFalse(registers.writes)

    def test_uninitialized_and_moving_commands_rejected(self):
        for init, grip in [(0, 1), (2, 1), (1, 0)]:
            with self.subTest(init=init, grip=grip):
                g, registers = self.make()
                registers.registers.update({INITIALIZATION_STATE: init, GRIP_STATE: grip})
                g.connect()
                with self.assertRaises(GripperError):
                    g.command('close')
                self.assertFalse(registers.writes)

    def test_initialization_refuses_existing_motion_including_recalibration(self):
        for init, grip in ((2, 1), (1, 0), (0, 0)):
            for full in (False, True):
                with self.subTest(init=init, grip=grip, full=full):
                    gripper, registers = self.make()
                    registers.registers.update({INITIALIZATION_STATE: init, GRIP_STATE: grip})
                    gripper.connect()
                    with self.assertRaisesRegex(GripperError, 'current gripper motion'):
                        gripper.initialize(full=full)
                    self.assertFalse(registers.writes)

    def test_explicit_initialization_is_not_reported_complete(self):
        g, registers = self.make()
        registers.registers[INITIALIZATION_STATE] = 0
        g.connect()
        ack = g.initialize()
        self.assertEqual(registers.writes, [(INITIALIZE, 1)])
        self.assertTrue(ack['register_acknowledged'])
        self.assertFalse(ack['completion_confirmed'])
        self.assertFalse(g.read_state()['initialized'])

    def test_command_order_ack_and_actual_position_are_distinct(self):
        g, registers = self.make()
        g.connect()
        ack = g.command('close')
        self.assertEqual(registers.writes, [(FORCE, 25), (TARGET_POSITION, 100)])
        self.assertEqual(ack['position_raw'], 100)
        self.assertFalse(ack['completion_confirmed'])
        self.assertEqual(g.read_state()['position_raw'], 500)
        self.assertEqual(g.read_state()['target_position_raw'], 100)

    def test_lost_write_ack_latches_and_never_retries_or_releases(self):
        g, registers = self.make()
        g.connect()
        registers.fail_write = TARGET_POSITION
        with self.assertRaises(ModbusError):
            g.command('close')
        count = len(registers.writes)
        with self.assertRaisesRegex(GripperError, 'unknown'):
            g.command('open')
        g.close()
        with self.assertRaisesRegex(GripperError, 'unknown'):
            g.connect()
        self.assertEqual(count, len(registers.writes))

    def test_force_readback_failure_prevents_position_and_latches(self):
        g, registers = self.make()
        g.connect()
        original = registers.read_holding_registers
        def read(address, count):
            if address == FORCE and registers.writes:
                raise ModbusError('force readback timeout')
            return original(address, count)
        registers.read_holding_registers = read
        with self.assertRaises(ModbusError):
            g.command('close')
        self.assertEqual(registers.writes, [(FORCE, 25)])
        with self.assertRaisesRegex(GripperError, 'unknown'):
            g.command('open')

    def test_invalid_feedback_rejected(self):
        for address, value in [(GRIP_STATE, 8), (ACTUAL_POSITION, 1001), (FORCE, 0),
                               (INITIALIZATION_STATE, 4), (TARGET_POSITION, 1001)]:
            with self.subTest(address=address):
                g, registers = self.make()
                registers.registers[address] = value
                with self.assertRaises(GripperError):
                    g.connect()
                self.assertFalse(registers.connected)

    def test_parameter_bounds_reject_bool_and_nonfinite(self):
        for key, value in [('force_pct', True), ('force_pct', 19), ('open_position_raw', 1001),
                            ('close_position_raw', float('nan'))]:
            with self.subTest(key=key, value=value):
                config = configuration()
                config[key] = value
                with self.assertRaises(ValueError):
                    self.make(config)


def packet(payload):
    return payload + struct.pack('<H', crc16(payload))


class FakeSerial:
    def __init__(self, responder):
        self.responder = responder
        self.incoming = b''
        self.writes = []
        self.closed = False
        self.timeout = .1

    def write(self, data):
        self.writes.append(data)
        self.incoming = self.responder(data)
        return len(data)

    def read(self, count):
        # Fragmented reads exercise accumulation without sleeping.
        count = min(count, 2)
        result, self.incoming = self.incoming[:count], self.incoming[count:]
        return result

    def reset_input_buffer(self):
        self.incoming = b''

    def close(self):
        self.closed = True


class RTUTests(unittest.TestCase):
    def transport(self, responder):
        serial = FakeSerial(responder)
        config = dict(port='/dev/test-no-device', slave_id=1, baudrate=115200, timeout_s=.05)
        settings = []
        def factory(**kwargs):
            settings.append(kwargs)
            return serial
        transport = SerialModbusRTU(config, serial_factory=factory)
        self.assertFalse(settings)
        transport.connect()
        self.assertTrue(settings[0]['exclusive'])
        return transport, serial

    def test_manual_initialization_frame_crc(self):
        t, s = self.transport(lambda request: request)
        t.write_single_register(0x0100, 1)
        self.assertEqual(s.writes[0].hex(), '01060100000149f6')

    def test_fragmented_register_response(self):
        t, s = self.transport(lambda request: packet(bytes.fromhex('0103060001000201f4')))
        self.assertEqual(t.read_holding_registers(0x0200, 3), [1, 2, 500])
        self.assertEqual(s.writes[0][:6], bytes.fromhex('000000000000'))

    def test_crc_unit_function_count_and_exception_fail_closed(self):
        replies = [b'\x01\x03\x02\x00\x01\x00\x00',
                   packet(bytes.fromhex('0203020001')),
                   packet(bytes.fromhex('0104020001')),
                   packet(bytes.fromhex('01030400010001')),
                   packet(bytes.fromhex('018302'))]
        for response in replies:
            with self.subTest(response=response.hex()):
                t, s = self.transport(lambda request: response)
                with self.assertRaises(ModbusError):
                    t.read_holding_registers(0x0200, 1)
                with self.assertRaisesRegex(ModbusError, 'faulted'):
                    t.read_holding_registers(0x0200, 1)
                self.assertEqual(len(s.writes), 1)

    def test_write_echo_mismatch_is_uncertain(self):
        t, s = self.transport(lambda request: packet(bytes.fromhex('000000000000')))
        with self.assertRaisesRegex(ModbusError, 'echo'):
            t.write_single_register(0x0103, 200)
        self.assertEqual(len(s.writes), 1)

    def test_empty_reply_timeout_no_retry(self):
        t, s = self.transport(lambda request: b'')
        with self.assertRaisesRegex(ModbusError, 'timed out'):
            t.write_single_register(0x0103, 100)
        self.assertEqual(len(s.writes), 1)

    def test_broadcast_and_unbounded_timeouts_rejected(self):
        for override in [dict(slave_id=0), dict(slave_id=248), dict(timeout_s=0),
                         dict(timeout_s=float('inf')), dict(timeout_s=True)]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                SerialModbusRTU(dict(port='/dev/test-no-device', slave_id=1) | override)


if __name__ == '__main__':
    unittest.main()
