"""Offline launcher and real recording-loop tests with fake hardware adapters."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("wide_teleop", ROOT / "scripts/fr3_wide_teleop.py")
wide = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wide)
import record_fr3_usb as recorder
from summarize_fr3_usb import summarize
from usb_insertion.recording import read_steps
from usb_insertion.teleop_controls import GripperIntent


def configs():
    identity = np.eye(4).flatten(order="F").tolist()
    config = dict(
        EE_T_TCP=identity, wrench_bias_K=[0.] * 6, gripper_width_m=.04,
        calibration_status="reviewed_free_space", cameras=["wrist_1", "side_policy"],
        d405_serial="fake", save_raw=False,
    )
    base = dict(
        reviewed=True, system_image="5.9.2", EE_T_TCP=identity, **wide.CAPS,
        workspace_low=[0, 0, 0], workspace_high=[1, 1, 1],
        reviewed_reference_pose=identity, reviewed_workspace_radius_m=.03,
        collision_profile="libfranka_0_20_5_examples", session_radius_m=.03,
    )
    return base, config


class ConfigurationTests(unittest.TestCase):
    def test_explicit_wrench_limits_override_only_the_launch_limits(self):
        base, config = configs()
        original = copy.deepcopy(base)
        for force, torque in ((50., 40.), (20., 5.)):
            limits = wide.make_limits(base, config, .6, 180,
                                      force_limit=force, torque_limit=torque)
            self.assertEqual((limits['force_limit_N'], limits['torque_limit_Nm']), (force, torque))
            self.assertEqual(limits['collision_profile'], 'preserve')
            self.assertEqual(limits['tracking_error_rad'], .01)
        self.assertEqual(base, original)
        for name, maximum in (('force_limit', 50.), ('torque_limit', 40.)):
            for value in (0., -1., float('nan'), float('inf'), maximum+.001):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    wide.make_limits(base, config, .6, 180, **{name: value})

    def test_controller_selection_and_explicit_stiffness_are_validated(self):
        base, config = configs()
        default = wide.make_limits(base, config, .6, 180)
        self.assertEqual(default['controller'], 'joint-impedance')
        self.assertNotIn('joint_stiffness', default)
        self.assertNotIn('cartesian_stiffness', default)
        cart = wide.make_limits(base, config, .6, 180, controller='cartesian-impedance',
                                cartesian_stiffness=[1000, 1000, 1000, 100, 100, 100])
        self.assertEqual(cart['controller'], 'cartesian-impedance')
        self.assertEqual(cart['cartesian_stiffness'], [1000.]*3+[100.]*3)
        self.assertEqual(cart['tracking_error_rad'], default['tracking_error_rad'])
        joint = wide.make_limits(base, config, .6, 180, joint_stiffness=[600.]*7)
        self.assertEqual(joint['joint_stiffness'], [600.]*7)
        for options in (dict(controller='position'), dict(joint_stiffness=[1]*6),
                        dict(joint_stiffness=[float('nan')]*7),
                        dict(joint_stiffness=[14251]*7), dict(joint_stiffness=[-1]*7),
                        dict(cartesian_stiffness=[1000]*6),
                        dict(controller='cartesian-impedance', joint_stiffness=[600]*7),
                        dict(controller='cartesian-impedance', cartesian_stiffness=[9]*6),
                        dict(controller='cartesian-impedance', cartesian_stiffness=[3001]*6),
                        dict(controller='cartesian-impedance', cartesian_stiffness=[1000]*6)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                wide.make_limits(base, config, .6, 180, **options)

    def test_controller_cli_reaches_native_config_without_connecting_hardware(self):
        base, config = configs()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'base.json').write_text(json.dumps(base))
            (root/'config.json').write_text(json.dumps(config))
            with patch.object(wide, 'build', side_effect=lambda d, s, o: o.write_bytes(b'fake')), \
                    patch.object(wide.subprocess, 'run'), patch.object(wide.os, 'execv') as execute:
                wide.main(['--base-limits', str(root/'base.json'), '--acquisition', str(root/'config.json'),
                    '--output', str(root/'run'), '--controller', 'cartesian-impedance',
                    '--cartesian-stiffness', '1000', '1000', '1000', '100', '100', '100',
                    '--force-limit', '25', '--torque-limit', '10'])
            execute.assert_not_called()
            limits = json.loads((root/'run/limits.json').read_text())
            self.assertEqual(limits['controller'], 'cartesian-impedance')
            self.assertEqual(limits['cartesian_stiffness'], [1000.]*3+[100.]*3)
            self.assertEqual((limits['force_limit_N'], limits['torque_limit_Nm']), (25., 10.))
            self.assertEqual(json.loads((root/'run/launch.json').read_text())['controller'],
                             'cartesian-impedance')

    def test_reuses_fingerprint_without_inheriting_old_workspace(self):
        base, config = configs()
        base["force_limit_N"] = 5.
        original = copy.deepcopy(base)
        result = wide.make_limits(base, config, .2, 15)
        self.assertEqual(base, original)
        self.assertEqual(result["EE_T_TCP"], config["EE_T_TCP"])
        self.assertEqual(result["force_limit_N"], 5.)
        self.assertEqual(result["workspace_origin"], "startup_tcp")
        self.assertEqual(result["collision_profile"], "preserve")
        self.assertNotIn("workspace_low", result)
        self.assertNotIn("reviewed_reference_pose", result)

    def test_bad_ranges_calibration_and_direction_bounds_fail(self):
        base, config = configs()
        for radius, angle in ((float("nan"), 15), (1.001, 15), (.2, 181), (.0001, 15)):
            with self.subTest(radius=radius, angle=angle), self.assertRaises(ValueError):
                wide.make_limits(base, config, radius, angle)
        for low, high in (([0, -.2, -.2], [.2] * 3), ([-1.01] * 3, [.2] * 3),
                          ([-.2] * 3, None), ([-.2] * 3, [float("inf")] * 3)):
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                wide.make_limits(base, config, .2, 15, low, high)
        result = wide.make_limits(base, config, .2, 15, [-.2, -.2, -.02], [.2, .2, .2])
        self.assertEqual(result["workspace_offset_low"][2], -.02)
        config["EE_T_TCP"] = config["EE_T_TCP"].copy()
        config["EE_T_TCP"][12] = .01
        with self.assertRaisesRegex(ValueError, "TCP differ"):
            wide.make_limits(base, config, .2, 15)

    def test_v2_defaults_do_not_inherit_old_slow_speeds_or_spherical_radius(self):
        base, config = configs()
        base.update(linear_speed_m_s=.005, angular_speed_rad_s=.005, joint_speed_rad_s=.03)
        result = wide.make_limits(base, config, .6, 180)
        self.assertEqual(result["linear_speed_m_s"], .05)
        self.assertEqual(result["angular_speed_rad_s"], .3)
        self.assertEqual(result["workspace_offset_low"], [-.6]*3)
        self.assertNotIn("session_radius_m", result)
        self.assertEqual(result["workspace_shape"], "box")
        for options in (dict(linear_speed=.101), dict(angular_speed=.501), dict(smoothing=.09)):
            with self.assertRaises(ValueError):
                wide.make_limits(base, config, .6, 180, **options)

    def test_offline_default_never_runs_recorder_and_output_is_exclusive(self):
        base, config = configs()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "base.json").write_text(json.dumps(base))
            (root / "config.json").write_text(json.dumps(config))
            argv = ["--base-limits", str(root / "base.json"),
                    "--acquisition", str(root / "config.json"), "--output", str(root / "run")]
            with patch.object(wide, "build", side_effect=lambda d, s, o: o.write_bytes(b"fake")), \
                    patch.object(wide.subprocess, "run") as run, \
                    patch.object(wide.os, "execv") as execute:
                self.assertEqual(wide.main(argv), 0)
                self.assertEqual(json.loads((root/'run/acquisition.json').read_text())['input_enable_mode'],
                                 'toggle')
                self.assertEqual(run.call_args.args[0][1], "--check-limits")
                limits = json.loads((root/'run/limits.json').read_text())
                self.assertEqual((limits['force_limit_N'], limits['torque_limit_Nm']), (50., 40.))
                execute.assert_not_called()
                with self.assertRaises(FileExistsError):
                    wide.main(argv)


class GripperIntentTests(unittest.TestCase):
    def test_requires_two_fresh_disabled_settled_feedbacks(self):
        intent = GripperIntent([])
        intent.request('close', 100)
        def observe(stamp, **kwargs):
            values = dict(feedback_ns=stamp, settled=True, max_joint_speed=0., disabled_zero_command=True)
            values.update(kwargs)
            intent.observe_hold(**values)
        def ready():
            return intent.take_ready(1000, settled=True, max_joint_speed=0., busy=False)
        observe(99)  # Feedback predating the request cannot count.
        observe(101, disabled_zero_command=False)
        observe(102, settled=False)
        observe(103, max_joint_speed=.02)
        observe(104)
        self.assertIsNone(ready())
        observe(104)  # Repeated state cannot count as a second confirmation.
        self.assertIsNone(ready())
        observe(105)
        observe(106)
        self.assertEqual(ready(), 'close')
        self.assertIsNone(ready())

    def test_repeat_does_not_extend_deadline_and_expired_intent_cannot_dispatch(self):
        events = []
        intent = GripperIntent(events)
        intent.request('close', 100)
        deadline = intent.pending['deadline_ns']
        self.assertEqual(intent.request('close', deadline-1)['status'], 'duplicate')
        self.assertEqual(intent.pending['deadline_ns'], deadline)
        intent.settled_samples = 2
        self.assertIsNone(intent.take_ready(deadline, settled=True, max_joint_speed=0., busy=False))
        self.assertIsNone(intent.pending)
        self.assertEqual(events[-1]['reason'], 'arm_settle_timeout')

    def test_busy_rejection_replacement_and_cancellation(self):
        intent = GripperIntent([])
        self.assertEqual(intent.request('close', 100, busy=True)['status'], 'rejected')
        self.assertIsNone(intent.pending)
        intent.request('close', 101)
        intent.request('open', 102)
        self.assertEqual(intent.pending['operation'], 'open')
        self.assertEqual(intent.events[-2]['reason'], 'superseded_by_new_request')
        intent.cancel(103, 'operator_cancel')
        self.assertIsNone(intent.take_ready(104, settled=True, max_joint_speed=0., busy=False))


class RecordingFinishTests(unittest.TestCase):
    def record(self, directory, *, finish, fault=False, settle_after=0, gripper_test=False,
               held=False, late_fault=False, planner_fallback=False, camera_gap=False,
               persistent_camera_gap=False, stale_robot=False, interrupt_on_close=False,
               toggle_script=None, toggle_keys=None, moving_ticks=(), communication_fault=False,
               gripper_ack_delay_ticks=0):
        """Exercise run(), writer, terminal observation, and shutdown without devices."""
        base, config = configs()
        # Nonzero tool offset detects accidental EE-vs-TCP displacement reporting.
        config["EE_T_TCP"][12] = .1
        if gripper_test:
            config["gripper"] = {"enabled": True}
        if toggle_script is not None:
            config["input_enable_mode"] = "toggle"
        limits = wide.make_limits(base, config, .2, 15)
        config_path, limits_path = directory / "config.json", directory / "limits.json"
        config_path.write_text(json.dumps(config))
        limits_path.write_text(json.dumps(limits))
        events = []
        original_aligner = recorder.Aligner
        original_pause = recorder.CameraPause
        original_gate = recorder.MouseGate
        input_tick = [0]

        class ScriptedGate(original_gate):
            def select(self, mouse, stamp):
                if toggle_script is not None:
                    buttons = toggle_script[min(input_tick[0], len(toggle_script)-1)]
                    mouse = recorder.MouseSample(np.ones(6)*.5, buttons, stamp, stamp)
                    input_tick[0] += 1
                return super().select(mouse, stamp)

        class FaultAligner(original_aligner):
            calls = 0

            def select(self, buffer, stamp):
                self.calls += 1
                if self.calls >= 3 and stale_robot:
                    raise recorder.TimingError('Stale robot state')
                if ((camera_gap and (input_tick[0] in (4, 5) if toggle_script is not None
                                     else self.calls in (3, 4)))
                        or (persistent_camera_gap and self.calls >= 3)):
                    raise recorder.CameraTimingError('side_policy: injected stale image', age_ms=105.)
                return super().select(buffer, stamp)

        class Bridge:
            def __init__(self, *args):
                self.worker = SimpleNamespace(check=lambda: None)
                origin = np.eye(4)
                origin[:3, 3] = [.6, 0, .3]
                self.session = dict(resolved_limits=dict(limits,
                    reviewed_reference_pose=origin.flatten(order="F").tolist()))
                self.requests = {}

            def command(self, sequence, action, enabled):
                if fault and sequence >= 1:
                    raise RuntimeError("injected backend fault")
                request = dict(sequence=sequence, sent_monotonic_ns=time.monotonic_ns(),
                               action=np.asarray(action).tolist(), enabled=enabled)
                self.requests[sequence] = request
                events.append(request)
                return request

            def acknowledgement(self, sequence):
                if late_fault and sequence >= 1:
                    raise TimeoutError("No command acknowledgement within 40 ms")
                return dict(accepted_sequence=sequence,
                            sent_monotonic_ns=self.requests[sequence]["sent_monotonic_ns"],
                            command_applied=not (planner_fallback and sequence < 3),
                            planner_status='budget_brake' if planner_fallback and sequence < 3 else 'holding',
                            effective_action=[0.] * 6,
                            motion_settled=sequence >= settle_after and input_tick[0]-1 not in moving_ticks)

            def close(self):
                events.append("closed")
                if communication_fault:
                    raise RuntimeError('Native backend stopped: control_command_success_rate: 0.6138 '
                                       'packets lost in a row in the last sample: 38')
                if interrupt_on_close:
                    os.kill(os.getpid(), signal.SIGINT)
                if late_fault:
                    raise RuntimeError("Native backend stopped: injected planning failure")

        class Mouse:
            def poll(self):
                stamp = time.monotonic_ns()
                buttons = ((0, 0) if toggle_script is not None else (held, not gripper_test))
                return recorder.MouseSample(np.ones(6), buttons, stamp, stamp)

            def close(self):
                pass

        class Keys:
            def __init__(self, **kwargs):
                self.count = 0

            def poll(self):
                if toggle_script is not None:
                    return (toggle_keys or {}).get(input_tick[0]-1, '')
                self.count += 1
                return 'c' if self.count == 1 else 'q'

            def close(self):
                pass

        class Grip:
            @property
            def busy(self):
                return self.ready is not None

            def __init__(self, *args):
                self.ready = None

            def check(self):
                pass

            def sample(self, stamp):
                return dict(received_ns=stamp-1_000_000, width_m=.031, age_ms=1., busy=self.busy)

            def submit(self, command):
                events.append(('gripper', command))
                self.ready = dict(command=command, accepted=True, sequence=0)
                self.ack_tick = input_tick[0]+gripper_ack_delay_ticks
                return dict(command=command, accepted=False, awaiting_ack=True, sequence=0)

            def poll_acknowledgement(self):
                if self.ready and input_tick[0] < self.ack_tick:
                    return None
                result, self.ready = self.ready, None
                return result

            def close(self):
                pass

        args = SimpleNamespace(config=config_path, limits=limits_path, output=directory / "episode",
            execute=True, simulate=False, no_mouse=False, native_dir=directory,
            seconds=3. if toggle_script is not None else .3,
            finish_on_stop_button=finish, motion_mode="translation", keyboard=gripper_test)
        with patch.object(recorder, "realsense_worker", side_effect=lambda b, s: recorder.simulated_sensors(b)), \
                patch.object(recorder, "zed_worker", side_effect=lambda b, s: recorder.Worker(
                    lambda stop: stop.wait(), "fake-camera")), \
                patch.object(recorder, "SpaceMouseInput", Mouse), \
                patch.object(recorder, "MouseGate", ScriptedGate), \
                patch.object(recorder, "NativeBridge", Bridge), \
                patch.object(recorder, "Aligner", FaultAligner), \
                patch.object(recorder, "CameraPause", side_effect=lambda: original_pause(
                    timeout_s=.2 if persistent_camera_gap else 3.)), \
                patch.object(recorder, "Keyboard", Keys), \
                patch.object(recorder, "GripperBridge", Grip):
            code = recorder.run(args)
        self.assertEqual(events[-1], "closed")
        self.last_events = events
        return code, json.loads((args.output / "episode.json").read_text()), list(read_steps(args.output))

    def test_toggle_records_braking_skips_paused_rows_and_exports_resume_gap(self):
        import export_fr3_usb
        buttons = [(0, 0), (0, 0), (1, 0), (1, 0), (0, 0), (1, 0),
                   (0, 0), (0, 0), (0, 0), (1, 0), (0, 0), (0, 1)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            code, final, rows = self.record(root, finish=True, toggle_script=buttons,
                                           moving_ticks=(5, 6))
            self.assertEqual(code, 0)
            self.assertEqual(final['outcome'], 'unlabelled')
            self.assertEqual(rows[0][1]['input']['reason'], 'toggle_enabled')
            self.assertEqual(len([m for _, m in rows if m.get('input', {}).get('reason') == 'toggle_enabled']), 5)
            braking = [m for _, m in rows if m.get('input', {}).get('reason') == 'toggle_paused']
            self.assertEqual(len(braking), 3)  # Two braking ticks and the first settled tick.
            gaps = [m['observation_gap_before'] for _, m in rows if 'observation_gap_before' in m]
            self.assertEqual(len(gaps), 1)
            self.assertEqual(gaps[0]['skipped_ticks'], 1)
            self.assertEqual(gaps[0]['reasons'], ['operator_pause'])
            self.assertFalse(gaps[0]['last_hold_ack']['enabled'])
            self.assertTrue(rows[-1][1]['terminal_observation'])
            output = root/'demo.pkl'
            export_fr3_usb.export(root/'episode', output, 'success')
            info = json.loads(output.with_suffix('.pkl.json').read_text())
            self.assertEqual(info['omitted_observation_gaps'][0]['reason'], 'operator_pause')

    def test_toggle_right_stop_while_paused_preserves_terminal_transition(self):
        import export_fr3_usb
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            code, _, rows = self.record(root, finish=True, toggle_script=[
                (0, 0), (0, 0), (1, 0), (0, 0), (1, 0), (0, 0), (0, 0), (0, 1)])
            self.assertEqual(code, 0)
            self.assertEqual(rows[-2][1]['input']['reason'], 'operator_finish')
            self.assertIn('observation_gap_before', rows[-2][1])
            self.assertNotIn('observation_gap_before', rows[-1][1])
            export_fr3_usb.export(root/'episode', root/'demo.pkl', 'success')

    def test_toggle_stop_before_start_does_not_create_demonstration_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            code, final, rows = self.record(Path(temp), finish=True,
                toggle_script=[(0, 0), (0, 0), (0, 1)])
        self.assertEqual(code, 0)
        self.assertEqual(rows, [])
        self.assertEqual(final['steps'], 0)

    def test_camera_recovery_during_toggle_pause_keeps_one_gap_until_next_click(self):
        import export_fr3_usb
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            code, _, rows = self.record(root, finish=True, camera_gap=True,
                toggle_script=[(0, 0), (1, 0), (0, 0), (1, 0), (0, 0),
                               (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
                               (1, 0), (0, 0), (0, 1)])
            self.assertEqual(code, 0)
            gaps = [m['observation_gap_before'] for _, m in rows if 'observation_gap_before' in m]
            self.assertEqual(len(gaps), 1)
            self.assertEqual(set(gaps[0]['reasons']), {'camera_recovery', 'operator_pause'})
            self.assertEqual(gaps[0]['skipped_ticks'], 6)
            output = root/'demo.pkl'
            export_fr3_usb.export(root/'episode', output, 'success')
            info = json.loads(output.with_suffix('.pkl.json').read_text())
            self.assertEqual(len(info['omitted_observation_gaps']), 1)

    def test_toggle_paused_gripper_action_and_next_observation_are_not_lost(self):
        import export_fr3_usb
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            code, _, rows = self.record(root, finish=True, gripper_test=True,
                toggle_script=[(0, 0), (0, 0), (1, 0), (0, 0), (1, 0), (0, 0),
                               (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 1)],
                toggle_keys={6: 'c'})
            self.assertEqual(code, 0)
            grasp = next(i for i, (a, _) in enumerate(rows) if float(a['gripper_action']) == 1.)
            self.assertFalse(rows[grasp][1]['command']['enabled'])
            self.assertNotIn('observation_gap_before', rows[grasp+1][1])
            self.assertEqual(rows[grasp+1][1]['input']['reason'], 'release_button_to_arm')
            export_fr3_usb.export(root/'episode', root/'demo.pkl', 'success')

    def test_gripper_key_during_motion_auto_pauses_waits_and_dispatches_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            code, _, rows = self.record(root, finish=True, gripper_test=True,
                toggle_script=[(0, 0), (0, 0), (1, 0)]+[(0, 0)]*12+[(0, 1)],
                toggle_keys={3: 'c', 4: 'c'}, moving_ticks=(3, 4, 5))
            audit = json.loads((root/'episode/operator-events.json').read_text())
        self.assertEqual(code, 0)
        self.assertEqual(self.last_events.count(('gripper', 'close')), 1)
        self.assertEqual(sum(e['status'] == 'dispatch' for e in audit), 1)
        first_wait = next(i for i, (_, m) in enumerate(rows)
                          if m.get('input', {}).get('reason') == 'gripper_wait')
        grasp = next(i for i, (a, _) in enumerate(rows) if float(a['gripper_action']) == 1.)
        self.assertGreaterEqual(grasp-first_wait, 4)
        for _, meta in rows[first_wait:-1]:
            self.assertFalse(meta['command']['enabled'])
            self.assertEqual(meta['command']['action'], [0.]*6)

    def test_pending_grasp_cancelled_by_finish_stop_key_or_camera_fault(self):
        for cancel in ('q', 'x', 'right', 'camera'):
            with self.subTest(cancel=cancel), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                buttons = [(0, 0), (0, 0), (1, 0)]+[(0, 0)]*12+[(0, 1)]
                keys = {3: 'c'}
                if cancel in ('q', 'x'):
                    keys[4] = cancel
                elif cancel == 'right':
                    buttons[4] = (0, 1)
                code, _, _ = self.record(root, finish=True, gripper_test=True,
                    toggle_script=buttons, toggle_keys=keys, moving_ticks=(3, 4, 5),
                    camera_gap=cancel == 'camera')
                audit = json.loads((root/'episode/operator-events.json').read_text())
                self.assertEqual(code, 0)
                self.assertNotIn(('gripper', 'close'), self.last_events)
                self.assertTrue(any(e['status'] == 'cancelled' for e in audit))

    def test_delayed_gripper_ack_keeps_arm_heartbeats_and_records_action_once(self):
        import export_fr3_usb
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            code, final, rows = self.record(root, finish=True, gripper_test=True,
                toggle_script=[(0, 0), (0, 0), (1, 0)]+[(0, 0)]*15+[(0, 1)],
                toggle_keys={3: 'c'}, gripper_ack_delay_ticks=3)
            self.assertEqual(code, 0)
            self.assertEqual(final['outcome'], 'unlabelled')
            submitted = next(i for i, (_, m) in enumerate(rows) if m.get('gripper_request'))
            accepted = [i for i, (a, _) in enumerate(rows) if float(a['gripper_action']) == 1.]
            self.assertEqual(accepted, [submitted+3])
            for _, m in rows[submitted:accepted[0]+1]:
                self.assertFalse(m['command']['enabled'])
                self.assertEqual(m['command']['action'], [0.]*6)
            self.assertEqual(self.last_events.count(('gripper', 'close')), 1)
            export_fr3_usb.export(root/'episode', root/'demo.pkl', 'success')

    def test_right_button_stops_input_and_saves_final_observation(self):
        with tempfile.TemporaryDirectory() as temp:
            code, final, rows = self.record(Path(temp), finish=True)
            report = summarize(Path(temp) / "episode")
            self.assertAlmostEqual(report["motion"]["maximum_displacement_mm"], 0.)
            self.assertIn("control_session", report)
        self.assertEqual(code, 0)
        self.assertEqual(final["outcome"], "unlabelled")
        self.assertEqual(final["reason"], "operator_finish_button")
        self.assertEqual(len(rows), 2)
        self.assertFalse(rows[0][1]["command"]["enabled"])
        self.assertEqual(rows[0][1]["command"]["action"], [0.] * 6)
        self.assertTrue(rows[-1][1]["terminal_observation"])

    def test_legacy_stop_and_backend_failure_remain_aborted(self):
        for finish, fault in ((False, False), (True, True)):
            with self.subTest(finish=finish, fault=fault), tempfile.TemporaryDirectory() as temp:
                code, final, _ = self.record(Path(temp), finish=finish, fault=fault)
                self.assertEqual(code, 1)
                self.assertEqual(final["outcome"], "aborted")

    def test_normal_finish_keeps_zero_heartbeats_until_braking_settles(self):
        with tempfile.TemporaryDirectory() as temp:
            code, final, rows = self.record(Path(temp), finish=True, settle_after=4)
        self.assertEqual(code, 0)
        self.assertGreaterEqual(len(rows), 5)
        for arrays, meta in rows[:-1]:
            np.testing.assert_array_equal(arrays["selected_action"], np.zeros(6))
            self.assertFalse(meta["command"]["enabled"])
        self.assertTrue(rows[-1][1]["terminal_observation"])

    def test_planner_fallback_continues_recording_through_settled_finish(self):
        with tempfile.TemporaryDirectory() as temp:
            code, final, rows = self.record(Path(temp), finish=True, settle_after=4, planner_fallback=True)
        self.assertEqual(code, 0)
        self.assertEqual(final['outcome'], 'unlabelled')
        commands = [meta['command'] for _, meta in rows[:-1]]
        self.assertTrue(any(command['command_applied'] is False for command in commands))
        self.assertTrue(commands[-1]['command_applied'])
        self.assertTrue(rows[-1][1]['terminal_observation'])

    def test_camera_gap_during_braking_and_terminal_observation_recovers(self):
        import export_fr3_usb
        for settle_after in (0, 8):
            with self.subTest(settle_after=settle_after), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                code, final, rows = self.record(directory, finish=True, settle_after=settle_after,
                                                camera_gap=True)
                self.assertEqual(code, 0)
                self.assertEqual(final['outcome'], 'unlabelled')
                gaps = json.loads((directory/'episode/sensor-gaps.json').read_text())
                self.assertEqual(len(gaps), 1)
                self.assertGreaterEqual(gaps[0]['skipped_ticks'], 4)
                self.assertEqual(gaps[0]['hold_commands_acknowledged'], gaps[0]['skipped_ticks'])
                self.assertFalse(gaps[0]['last_hold_ack']['enabled'])
                self.assertEqual(gaps[0]['last_hold_ack']['action'], [0.]*6)
                self.assertTrue(rows[-1][1]['terminal_observation'])
                self.assertEqual(sum('observation_gap_before' in meta for _, meta in rows), 1)
                output = directory/'demo.pkl'
                export_fr3_usb.export(directory/'episode', output, 'success')
                exported = json.loads(output.with_suffix('.pkl.json').read_text())
                self.assertEqual(len(exported['omitted_observation_gaps']), 1)

    def test_camera_timeout_and_stale_robot_still_abort(self):
        for options in ({'persistent_camera_gap':True}, {'stale_robot':True}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as temp:
                code, final, _ = self.record(Path(temp), finish=True, settle_after=8, **options)
                self.assertEqual(code, 1)
                self.assertEqual(final['outcome'], 'aborted')
                self.assertIn('Camera recovery exceeded' if 'persistent_camera_gap' in options
                              else 'Stale robot state', final['reason'])

    def test_ack_timeout_preserves_late_native_stop_reason(self):
        with tempfile.TemporaryDirectory() as temp:
            code, final, _ = self.record(Path(temp), finish=True, late_fault=True)
        self.assertEqual(code, 1)
        self.assertEqual(final["outcome"], "aborted")
        self.assertIn("within 40 ms", final["reason"])
        self.assertIn("injected planning failure", final["reason"])

    def test_interrupt_during_error_shutdown_still_finishes_recording(self):
        original = signal.getsignal(signal.SIGINT)
        with tempfile.TemporaryDirectory() as temp:
            code, final, rows = self.record(Path(temp), finish=True, stale_robot=True,
                                           settle_after=8, interrupt_on_close=True)
        self.assertEqual(code, 1)
        self.assertEqual(final['outcome'], 'aborted')
        self.assertIn('Stale robot state', final['reason'])
        self.assertGreater(len(rows), 0)
        self.assertEqual(signal.getsignal(signal.SIGINT), original)

    def test_late_communication_error_has_network_diagnosis_without_losing_frames(self):
        before = dict(available=True, interface='test0', counters=dict(rx_crc_errors=100, rx_errors=200))
        after = dict(before, counters=dict(rx_crc_errors=129, rx_errors=256))
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(recorder, 'network_snapshot', side_effect=[before, after]):
            root = Path(temp)
            code, final, rows = self.record(root, finish=True, stale_robot=True,
                                           settle_after=8, communication_fault=True)
            diagnosis = json.loads((root/'episode/failure-diagnosis.json').read_text())
        self.assertEqual(code, 1)
        self.assertIn('Stale robot state', final['reason'])
        self.assertIn('packets lost in a row', final['reason'])
        self.assertEqual(diagnosis['counter_delta']['rx_crc_errors'], 29)
        self.assertGreater(len(rows), 0)

    def test_gripper_action_and_measured_width_are_recorded_with_arm_held(self):
        with tempfile.TemporaryDirectory() as temp:
            code, _, rows = self.record(Path(temp), finish=True, gripper_test=True)
        self.assertEqual(code, 0)
        self.assertEqual(float(rows[0][0]["gripper_action"]), 1.)
        self.assertEqual(rows[0][1]["gripper_command"]["command"], "close")
        self.assertFalse(rows[0][1]["command"]["enabled"])
        self.assertAlmostEqual(float(rows[0][0]["state"][0, 18]), .031)

    def test_gripper_rejected_while_enable_button_is_held(self):
        with tempfile.TemporaryDirectory() as temp:
            code, _, rows = self.record(Path(temp), finish=True, gripper_test=True, held=True)
        self.assertEqual(code, 0)
        self.assertTrue(all(float(arrays["gripper_action"]) == 0 for arrays, _ in rows))


if __name__ == "__main__":
    unittest.main()
