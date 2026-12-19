"""No hardware access: timing causality, input expiry, crash recovery, version gate."""

import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from usb_insertion.mouse import MouseGate, MouseSample, SpaceMouseInput
from usb_insertion.recording import EpisodeWriter, read_steps
from usb_insertion.sources import Worker, backend_error, realsense_worker
from usb_insertion.session_lock import hardware_session
from usb_insertion.timing import (Aligner, CameraPause, CameraTimingError, PeriodicClock,
                                  Sample, SensorBuffer, TimingError, bracket_state)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('preflight', ROOT/'scripts/fr3_usb_preflight.py')
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)
EXPORT_SPEC = importlib.util.spec_from_file_location('export_fr3_usb', ROOT/'scripts/export_fr3_usb.py')
exporter = importlib.util.module_from_spec(EXPORT_SPEC)
EXPORT_SPEC.loader.exec_module(exporter)
RUN_SPEC = importlib.util.spec_from_file_location('record_fr3_usb', ROOT/'scripts/record_fr3_usb.py')
recorder = importlib.util.module_from_spec(RUN_SPEC)
RUN_SPEC.loader.exec_module(recorder)


def sample(source, milliseconds, sequence=None, **data):
    return Sample(source, milliseconds if sequence is None else sequence,
                  milliseconds*1_000_000, float(milliseconds), source+'_clock', data)


class TimingTests(unittest.TestCase):
    def test_camera_recovery_requires_distinct_fresh_pairs_and_settled_arm(self):
        pause = CameraPause()
        pause.observe(1_000_000_000, error=CameraTimingError('stale', age_ms=105))
        command = dict(accepted=True, enabled=False, sequence=7, action=[0.]*6)
        pause.held(command)
        def frames(sequence):
            return {name:sample(name, 100+sequence, sequence=sequence)
                    for name in ('wrist_1', 'side_policy')}
        for i in range(1, 5):
            self.assertIsNone(pause.observe(1_000_000_000+i*50_000_000,
                                           frames=frames(i), settled=False))
        # Repeated frames reset the recovery streak, even with a settled arm.
        self.assertIsNone(pause.observe(1_250_000_000, frames=frames(4), settled=True))
        self.assertIsNone(pause.observe(1_300_000_000, frames=frames(5), settled=True))
        self.assertIsNone(pause.observe(1_350_000_000, frames=frames(6), settled=True))
        event = pause.observe(1_400_000_000, frames=frames(7), settled=True)
        self.assertEqual(event['duration_ms'], 400.)
        self.assertIsNone(pause.active)
        pause.observe(2_000_000_000, error=CameraTimingError('stale'))
        with self.assertRaisesRegex(TimingError, 'exceeded 3 s'):
            pause.observe(5_000_000_000, error=CameraTimingError('stale again'))

    def test_stale_camera_can_hold_with_fresh_robot_but_not_stale_robot(self):
        buffer = SensorBuffer()
        for stamp in range(100, 211, 10):
            buffer.append(sample('robot', stamp))
        for name in ('wrist_1', 'side_policy'):
            buffer.append(sample(name, 105))
        aligner = Aligner()
        with self.assertRaises(CameraTimingError) as caught:
            aligner.select(buffer, 210_000_000)
        self.assertEqual(caught.exception.details['age_ms'], 105.)
        self.assertEqual(aligner.robot(buffer, 210_000_000).received_ns, 210_000_000)
        with self.assertRaisesRegex(TimingError, 'Stale robot'):
            aligner.robot(buffer, 240_000_000)

    def history(self):
        buffer = SensorBuffer()
        for stamp in (100,110,120,130,140,150):
            buffer.append(sample('robot', stamp, q=[stamp/1000]*7))
        for name in ('wrist_1', 'side_policy'):
            for stamp in (105,138):
                buffer.append(sample(name, stamp, rgb=np.zeros((2,2,3),np.uint8)))
        return buffer

    def test_does_not_use_future_frames_or_future_robot_samples(self):
        buffer = self.history()
        aligner = Aligner()
        state, frames, metadata = aligner.select(buffer, 135_000_000)
        self.assertEqual(state.received_ns,130_000_000)
        self.assertEqual(frames['wrist_1'].received_ns,105_000_000)
        bracket = metadata['cameras']['wrist_1']
        self.assertAlmostEqual(bracket['state_at_image_receipt']['q'][0],.105)
        self.assertFalse(metadata['exposure_synchronized'])
        _, _, repeated = aligner.select(buffer,136_000_000)
        self.assertTrue(repeated['cameras']['wrist_1']['repeated'])

    def test_stale_state_missing_bracket_skew_and_clock_reset_fail(self):
        with self.assertRaisesRegex(TimingError,'Stale robot'):
            Aligner().select(self.history(),200_000_000)
        b=self.history()
        with self.assertRaises(TimingError):
            b.append(Sample('robot',151,151_000_000,0.,'new_clock',{}))
        with self.assertRaises(TimingError):
            bracket_state([sample('robot',100),sample('robot',200)],150_000_000,30_000_000)
        with self.assertRaises(TimingError):
            bracket_state([sample('robot',110)],100_000_000,30_000_000)
        b=SensorBuffer()
        for t in range(100,201,10):b.append(sample('robot',t))
        b.append(sample('wrist_1',135));b.append(sample('side_policy',190))
        with self.assertRaisesRegex(TimingError,'skew'):
            Aligner().select(b,200_000_000)

    def test_orientation_interpolates_short_path_across_pi(self):
        states=[]
        for t,angle in [(100,179),(110,-179)]:
            pose=np.eye(4);pose[:3,:3]=Rotation.from_euler('z',angle,degrees=True).as_matrix()
            states.append(sample('robot',t,O_T_EE=pose.flatten(order='F').tolist()))
        result=bracket_state(states,105_000_000,30_000_000)
        pose=np.array(result['state_at_image_receipt']['O_T_EE']).reshape(4,4,order='F')
        self.assertAlmostEqual(pose[0,0],-1.)

    def test_late_loop_skips_without_replaying_old_slots(self):
        clock=PeriodicClock(1_000_000_000)
        tick=clock.advance(1_175_000_000)
        self.assertEqual(tick['skipped_slots'],3)
        self.assertEqual(clock.next_ns,1_200_000_000)


class MouseTests(unittest.TestCase):
    def test_toggle_first_click_after_ready_starts_even_if_idle_hid_was_silent(self):
        gate = MouseGate(enable_mode='toggle')
        gate.prime(MouseSample(np.zeros(6), (0, 0), 0, 0, (0, 0)), 100)
        _, action, reason = gate.select(MouseSample(np.ones(6), (1, 0), 110, 110, (1, 0)), 111)
        self.assertEqual(reason, 'toggle_enabled')
        self.assertTrue(np.any(action))
        # Held at READY is consumed and cannot enable on release.
        gate = MouseGate(enable_mode='toggle')
        gate.prime(MouseSample(np.ones(6), (1, 0), 100, 100, (1, 0)), 101)
        self.assertFalse(gate.enabled)
        self.assertFalse(np.any(gate.select(MouseSample(np.ones(6), (1, 0), 110, 110, (1, 0)), 111)[1]))
        self.assertFalse(np.any(gate.select(MouseSample(np.ones(6), (0, 0), 120, 120, (1, 0)), 121)[1]))
        self.assertEqual(gate.select(MouseSample(np.ones(6), (1, 0), 130, 130, (2, 0)), 131)[2],
                         'toggle_enabled')

    def test_hid_drain_retains_press_release_pairs_with_real_parser(self):
        reports = [[3, 0], [3, 1], [3, 0], [3, 2], [3, 0]]
        device = SimpleNamespace(
            path='fake-hid', product_id=0xc63a, usage_page=1, usage=8,
            product_string='fake', manufacturer_string='fake', release_number=1,
            serial_number='', open=lambda: None, close=lambda: None,
            set_nonblocking=lambda value: None,
            read=lambda size: reports.pop(0) if reports else [])
        with patch('easyhid.Enumeration') as enumeration:
            enumeration.return_value.find.return_value = [device]
            mouse = SpaceMouseInput()
            try:
                sample = mouse.poll()
                self.assertEqual(sample.buttons, (0, 0))
                self.assertEqual(sample.button_press_counts, (1, 1))
                self.assertEqual(sample.motion_received_ns, 0)
                self.assertGreater(sample.packet_received_ns, 0)
                self.assertEqual(mouse.poll().button_press_counts, (1, 1))
            finally:
                mouse.close()

    def test_toggle_click_latches_until_next_press_and_stop_has_priority(self):
        gate = MouseGate(enable_mode='toggle')
        def select(left=0, right=0):
            return gate.select(MouseSample(np.ones(6)*.5, (left, right), 100, 100), 101)
        select()
        self.assertEqual(select(1)[2], 'toggle_enabled')
        for _ in range(10):
            self.assertTrue(np.any(select(1)[1]))
        self.assertTrue(np.any(select()[1]))  # Releasing must keep moving.
        self.assertEqual(select(1)[2], 'toggle_paused')
        self.assertFalse(np.any(select()[1]))
        self.assertEqual(select(1, 1)[2], 'stop_button')
        self.assertFalse(gate.enabled)

    def test_toggle_short_taps_survive_sampling_and_fault_requires_new_click(self):
        gate = MouseGate(enable_mode='toggle')
        def select(counts, stamp=100, motion=None):
            return gate.select(MouseSample(np.ones(6)*.5, (0, 0),
                stamp if motion is None else motion, stamp, counts), stamp+1)
        select((0, 0))
        self.assertEqual(select((1, 0))[2], 'toggle_enabled')
        self.assertEqual(select((1, 0))[2], 'toggle_enabled')
        self.assertEqual(select((2, 0))[2], 'toggle_paused')
        self.assertEqual(select((3, 0))[2], 'toggle_enabled')
        self.assertEqual(select((3, 0), 200_000_000, motion=100)[2], 'stale_motion')
        self.assertFalse(gate.enabled)
        self.assertFalse(np.any(select((3, 0), 210_000_000)[1]))
        self.assertEqual(select((4, 0), 220_000_000)[2], 'toggle_enabled')
        gate.pause()  # Camera/gripper inhibition cannot silently restore a latch.
        self.assertFalse(np.any(select((4, 0), 230_000_000)[1]))
        self.assertFalse(np.any(select((4, 0), 240_000_000)[1]))
        self.assertEqual(select((5, 1), 250_000_000)[2], 'stop_button')
        self.assertFalse(gate.enabled)

    def test_toggle_with_swapped_buttons_and_two_taps_in_one_tick(self):
        gate = MouseGate(enable_mode='toggle', hold_button_index=1, stop_button_index=0)
        gate.select(MouseSample(np.zeros(6), (0, 0), 100, 100, (0, 0)), 101)
        _, action, reason = gate.select(MouseSample(np.ones(6), (0, 0), 110, 110, (0, 2)), 111)
        self.assertEqual(reason, 'toggle_paused')
        self.assertFalse(np.any(action))
        _, action, reason = gate.select(MouseSample(np.ones(6), (0, 0), 120, 120, (0, 3)), 121)
        self.assertEqual(reason, 'toggle_enabled')
        self.assertTrue(np.any(action))

    def test_release_to_arm_stale_motion_not_refreshed_by_buttons(self):
        gate=MouseGate()
        def s(t,button,motion=None):
            return MouseSample(np.ones(6)*.5,(button,0),t if motion is None else motion,t)
        _,action,reason=gate.select(s(100_000_000,1),100_000_000)
        self.assertFalse(np.any(action));self.assertEqual(reason,'release_button_to_arm')
        gate.select(s(110_000_000,0),110_000_000)
        _,action,_=gate.select(s(120_000_000,1),120_000_000)
        self.assertTrue(np.any(action))
        _,action,reason=gate.select(s(300_000_000,1,motion=120_000_000),300_000_000)
        self.assertFalse(np.any(action));self.assertEqual(reason,'stale_motion')
        _,action,_=gate.select(s(310_000_000,1),310_000_000)
        self.assertFalse(np.any(action))

    def test_stop_and_nonfinite_axes(self):
        gate=MouseGate()
        _,action,reason=gate.select(MouseSample(np.ones(6),(0,1),1,1),2)
        self.assertFalse(np.any(action));self.assertEqual(reason,'stop_button')
        with self.assertRaises(ValueError):gate.select(MouseSample(np.ones(6)*np.nan,(0,0),1,1),2)

    def test_observed_left_button_one_enables_and_other_button_stops(self):
        gate = MouseGate(hold_button_index=1, stop_button_index=0)
        gate.select(MouseSample(np.zeros(6),(0,0),100,100),101)
        _, action, reason = gate.select(MouseSample(np.ones(6)*.5,(0,1),110,110),111)
        self.assertEqual(reason,'held'); self.assertTrue(np.any(action))
        _, action, reason = gate.select(MouseSample(np.ones(6)*.5,(0,0),120,120),121)
        self.assertEqual(reason,'button_released'); self.assertFalse(np.any(action))
        _, action, reason = gate.select(MouseSample(np.ones(6)*.5,(1,0),130,130),131)
        self.assertEqual(reason,'stop_button'); self.assertFalse(np.any(action))
        _, _, reason = gate.select(MouseSample(np.ones(6),(0,0),200,200),150)
        self.assertEqual(reason,'invalid_input_time')
        with self.assertRaises(ValueError): MouseGate(hold_button_index=1,stop_button_index=1)


class RecordingTests(unittest.TestCase):
    def test_device_lock_rejects_second_recorder_and_releases_after_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            lock = Path(temp)/'hardware.lock'
            with self.assertRaisesRegex(ValueError, 'injected'):
                with hardware_session(lock):
                    with self.assertRaisesRegex(RuntimeError, '已有采集'):
                        with hardware_session(lock):
                            self.fail('second recorder must not acquire devices')
                    raise ValueError('injected')
            with hardware_session(lock):
                self.assertTrue(lock.exists())

    def test_camera_startup_waits_for_first_image_before_opening_next_sdk(self):
        buffer, workers = SensorBuffer(), []
        config = dict(cameras=['wrist_1', 'side_policy'], d405_serial='fake')
        def wrist(b, serial):
            def acquire(stop):
                stop.wait(.03)
                b.append(sample('wrist_1', 100))
                stop.wait()
            return Worker(acquire, 'fake-wrist')
        def side(b, serial):
            self.assertTrue(b.snapshot(time.monotonic_ns()).get('wrist_1'))
            b.append(sample('side_policy', 101))
            return Worker(lambda stop: stop.wait(), 'fake-side')
        try:
            with patch.object(recorder, 'realsense_worker', side_effect=wrist), \
                    patch.object(recorder, 'zed_worker', side_effect=side):
                recorder.start_cameras(buffer, config, workers, timeout_s=1.)
            self.assertEqual(len(workers), 2)
        finally:
            for worker in workers:
                worker.close()

    def test_realsense_releases_stream_if_configuration_after_start_fails(self):
        calls = []
        class Pipeline:
            def start(self, config):
                calls.append('start')
                return self
            def get_device(self):
                raise RuntimeError('injected depth scale failure')
            def stop(self):
                calls.append('stop')
        sdk = SimpleNamespace(pipeline=Pipeline,
            config=lambda: SimpleNamespace(enable_device=lambda s: None,
                                           enable_stream=lambda *a: None),
            stream=SimpleNamespace(color=1, depth=2), format=SimpleNamespace(rgb8=1, z16=2))
        with patch.dict('sys.modules', pyrealsense2=sdk):
            worker = realsense_worker(SensorBuffer(), 'fake')
            worker.thread.join(timeout=1)
            with self.assertRaisesRegex(RuntimeError, 'depth scale failure'):
                worker.check()
            worker.close()
        self.assertEqual(calls, ['start', 'stop'])

    def test_merges_shared_timestamp_and_rejects_unrelated_ack(self):
        request = dict(sequence=5, sent_monotonic_ns=100, action=[0.]*6, enabled=False)
        ack = dict(accepted_sequence=5, sent_monotonic_ns=100, accepted_monotonic_ns=110)
        result = recorder.acknowledged_command(request, ack)
        self.assertTrue(result['accepted'])
        self.assertEqual(result['action'], request['action'])
        for wrong in ({**ack, 'accepted_sequence': 6}, {**ack, 'sent_monotonic_ns': 101}):
            with self.assertRaises(ValueError):
                recorder.acknowledged_command(request, wrong)

    def test_interrupted_episode_recovers_only_committed_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'episode'
            writer=EpisodeWriter(path,dict(simulated=True))
            writer.append({'state':np.zeros((1,19))},{'timing':{},'command':{'accepted':False}})
            (path/'step-000001.tmp').write_bytes(b'partial write')
            rows=list(read_steps(path))
            self.assertEqual(len(rows),1)
            self.assertFalse((path/'episode.json').exists())
            writer.finish('aborted','test_interrupt')
            self.assertEqual(json.loads((path/'episode.json').read_text())['outcome'],'aborted')
            with self.assertRaises(FileExistsError):EpisodeWriter(path,{})

    def test_accepted_command_without_ack_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            writer=EpisodeWriter(Path(temporary)/'episode',{})
            with self.assertRaises(ValueError):
                writer.append({},dict(timing={},command={'accepted':True}))


class VersionTests(unittest.TestCase):
    def test_native_api_presence_does_not_prove_robot_support(self):
        self.assertFalse(preflight.assess(None,'0.20.5',True,True)['version_candidate'])
        self.assertFalse(preflight.assess('5.8.0','0.20.5',True,True)['version_candidate'])
        self.assertFalse(preflight.assess('5.9.2','0.20.5',True,False)['version_candidate'])
        result=preflight.assess('5.9.2','0.20.5',True,True)
        self.assertTrue(result['version_candidate'])
        self.assertFalse(result['native_async_motion_verified'])


class ExportTests(unittest.TestCase):
    def episode(self, directory, *, terminal=True, simulated=False, accepted_sequence=0):
        writer = EpisodeWriter(directory, dict(simulated=simulated, motion_enabled=True,
            acquisition_config={'EE_T_TCP': list(range(16))}, limits={'linear_speed_m_s': .005}))
        arrays = dict(state=np.zeros((1,19)), selected_action=np.array([.5,0,0,0,0,0]),
                      effective_action=np.array([.4,0,0,0,0,0]))
        for key in ('wrist_1','side_policy','side_classifier'):
            arrays[key] = np.zeros((1,128,128,3),np.uint8)
        writer.append(arrays, dict(timing={'decision_monotonic_ns':1_000_000_000},
            tick={'skipped_slots':0}, command=dict(accepted=True,sent_to_robot=True,enabled=True,
            sequence=0,accepted_sequence=accepted_sequence,sent_monotonic_ns=1_000_000_001,
            action=[.5,0,0,0,0,0])))
        arrays['state'] = np.ones((1,19))
        writer.append(arrays, dict(timing={'decision_monotonic_ns':1_050_000_000},
            tick={'skipped_slots':0},command={'accepted':False},terminal_observation=terminal))
        writer.finish('unlabelled','duration_complete')

    def test_exports_input_action_final_observation_and_control_metadata(self):
        import pickle
        with tempfile.TemporaryDirectory() as temp:
            episode, output = Path(temp)/'episode', Path(temp)/'demos.pkl'
            self.episode(episode)
            self.assertEqual(exporter.export(episode,output,'success'),1)
            with output.open('rb') as stream:
                row=pickle.load(stream)[0]  # This test generated the trusted pickle.
            self.assertEqual(row['actions'][0],.5)
            self.assertTrue(np.all(row['next_observations']['state']==1))
            self.assertTrue(row['dones']);self.assertEqual(row['rewards'],1)
            self.assertEqual(json.loads(output.with_suffix('.pkl.json').read_text())['limits']['linear_speed_m_s'],.005)

    def test_export_does_not_read_raw_images_and_still_rejects_truncated_episode(self):
        with tempfile.TemporaryDirectory() as temp:
            episode, output = Path(temp)/'episode', Path(temp)/'demos.pkl'
            self.episode(episode)
            path = episode/'step-000000.npz'
            with np.load(path, allow_pickle=False) as data:
                values = {key: data[key] for key in data.files}
            values['side_policy_rgb_raw'] = np.zeros((720, 1280, 3), np.uint8)
            np.savez(path, **values)
            getitem = np.lib.npyio.NpzFile.__getitem__
            def guarded(data, name):
                self.assertNotIn('_raw', name, 'export must not decode raw image arrays')
                return getitem(data, name)
            with patch.object(np.lib.npyio.NpzFile, '__getitem__', guarded):
                self.assertEqual(exporter.export(episode, output, 'success'), 1)
            (episode/'step-000001.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                exporter.export(episode, Path(temp)/'bad.pkl', 'success')
            self.assertFalse((Path(temp)/'bad.pkl').exists())

    def test_fallback_frames_are_saved_but_not_bridged_or_exported_as_actions(self):
        import pickle
        for terminal_fallback in (False, True):
            with self.subTest(terminal_fallback=terminal_fallback), tempfile.TemporaryDirectory() as temp:
                episode, output = Path(temp)/'episode', Path(temp)/'demos.pkl'
                writer = EpisodeWriter(episode, dict(simulated=False, motion_enabled=True))
                for index in range(5):
                    arrays = dict(state=np.full((1, 19), index), selected_action=np.zeros(6))
                    arrays.update({key:np.zeros((1, 2, 2, 3), np.uint8)
                                   for key in ('wrist_1', 'side_policy', 'side_classifier')})
                    applied = index != 1 and not (index == 3 and terminal_fallback)
                    writer.append(arrays, dict(
                        timing={'decision_monotonic_ns':1_000_000_000+index*50_000_000},
                        tick={'skipped_slots':0}, terminal_observation=index == 4,
                        command=dict(accepted=index < 4, sent_to_robot=index < 4,
                            enabled=False, action=[0.]*6, sequence=index, accepted_sequence=index,
                            sent_monotonic_ns=index+1, command_applied=applied,
                            planner_status='holding' if applied else 'budget_brake')))
                writer.finish('unlabelled', 'operator_finish_button')
                if terminal_fallback:
                    with self.assertRaisesRegex(ValueError, 'Terminal command was not applied'):
                        exporter.export(episode, output, 'success')
                    self.assertFalse(output.exists())
                    continue
                self.assertEqual(exporter.export(episode, output, 'success'), 3)
                self.assertEqual(len(list(read_steps(episode))), 5)
                with output.open('rb') as stream:
                    rows = pickle.load(stream)
                self.assertEqual([int(row['observations']['state'][0, 0]) for row in rows], [0, 2, 3])
                self.assertEqual([int(row['next_observations']['state'][0, 0]) for row in rows], [1, 3, 4])
                self.assertEqual([row['rewards'] for row in rows], [0., 0., 1.])
                metadata = json.loads(output.with_suffix('.pkl.json').read_text())
                self.assertEqual(metadata['omitted_unapplied_commands'],
                                 [dict(step=1, sequence=1, reason='budget_brake')])

    def test_rejects_synthetic_missing_terminal_and_mismatched_ack(self):
        for options in ({'simulated':True},{'terminal':False},{'accepted_sequence':1}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as temp:
                episode=Path(temp)/'episode'
                self.episode(episode,**options)
                with self.assertRaises(ValueError):
                    exporter.export(episode,Path(temp)/'demos.pkl','success')

    def test_wide_export_requires_and_preserves_native_origin(self):
        with tempfile.TemporaryDirectory() as temp:
            episode, output = Path(temp)/'episode', Path(temp)/'demos.pkl'
            self.episode(episode)
            session_path = episode/'session.json'
            session = json.loads(session_path.read_text())
            session['limits']['profile'] = 'wide-teleop-v1'
            session_path.write_text(json.dumps(session))
            with self.assertRaisesRegex(ValueError, 'captured TCP origin'):
                exporter.export(episode, output, 'success')
            origin = dict(resolved_limits=dict(
                reviewed_reference_pose=np.eye(4).flatten(order='F').tolist(),
                workspace_low=[-.2]*3, workspace_high=[.2]*3))
            (episode/'control-session.json').write_text(json.dumps(origin))
            exporter.export(episode, output, 'success')
            metadata = json.loads(output.with_suffix('.pkl.json').read_text())
            self.assertEqual(metadata['control_session'], origin)

    def test_live_gripper_export_keeps_seventh_action_and_measured_width(self):
        import pickle
        for accepted in (True, False):
            with self.subTest(accepted=accepted), tempfile.TemporaryDirectory() as temp:
                episode, output = Path(temp)/'episode', Path(temp)/'grasp.pkl'
                session = dict(simulated=False, motion_enabled=True, gripper_source='live_franka_hand',
                    action_semantics='normalized_base_cartesian_velocity_to_c2_quintic',
                    gripper_action_mapping={'-1':'open','0':'no_command','1':'close'})
                writer = EpisodeWriter(episode, session)
                for index in range(2):
                    stamp = 1_000_000_000 + index*50_000_000
                    state = np.zeros((1,19)); state[0,18] = .04-index*.001
                    arrays = dict(state=state, selected_action=np.zeros(6), gripper_action=1.-index)
                    arrays.update({k:np.zeros((1,128,128,3),np.uint8)
                                   for k in ('wrist_1','side_policy','side_classifier')})
                    metadata = dict(timing={'decision_monotonic_ns':stamp}, tick={'skipped_slots':0},
                        gripper=dict(received_ns=stamp-1_000_000, width_m=state[0,18]),
                        gripper_command=dict(accepted=accepted, command='close') if index==0 else None,
                        command=dict(accepted=index==0, sent_to_robot=index==0, enabled=False,
                            sequence=0, accepted_sequence=0, sent_monotonic_ns=stamp, action=[0.]*6),
                        terminal_observation=index==1)
                    writer.append(arrays, metadata)
                writer.finish('unlabelled','operator_finish_button')
                if not accepted:
                    with self.assertRaisesRegex(ValueError, 'matching acknowledgement'):
                        exporter.export(episode, output, 'success')
                    continue
                exporter.export(episode, output, 'success')
                with output.open('rb') as stream:
                    transition=pickle.load(stream)[0]
                np.testing.assert_array_equal(transition['actions'], [0,0,0,0,0,0,1])
                self.assertEqual(transition['infos']['gripper_command']['command'], 'close')
                self.assertEqual(json.loads(output.with_suffix('.pkl.json').read_text())['action_dimensions'],7)


class ConfigurationTests(unittest.TestCase):
    def test_diagnostic_modes_isolate_axes_without_losing_raw_input(self):
        raw = np.array([.2, .6, -.4, -1., .3, .1])
        original = raw.copy()
        np.testing.assert_array_equal(recorder.restrict_action(raw, False, 'translation'),
                                      [.2, .6, -.4, 0., 0., 0.])
        np.testing.assert_array_equal(recorder.restrict_action(raw, False, 'rotation'),
                                      [0., 0., 0., -1., .3, .1])
        np.testing.assert_array_equal(raw, original)
        with self.assertRaises(ValueError):
            recorder.restrict_action(raw, False, 'invalid')
        with self.assertRaises(ValueError):
            recorder.restrict_action(raw, True, 'rotation')
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            recorder.validate_config(dict(translation_only=True, input_motion_mode='rotation'))

    def test_translation_only_keeps_input_audit_and_masks_sent_rotation(self):
        original=np.array([.1,-.8,-.2,.6,.2,0.])
        limited=recorder.restrict_action(original,True)
        np.testing.assert_array_equal(limited[:3],original[:3])
        np.testing.assert_array_equal(limited[3:],np.zeros(3))
        self.assertEqual(original[3],.6)
        np.testing.assert_array_equal(recorder.restrict_action(original,False),original)

    def test_native_stop_reason_is_reported_instead_of_socket_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            log=Path(temp)/'native.log'
            log.write_text('{"type":"fault_state"}\nMeasured K-frame wrench exceeds limit: torque=1.1 Nm (limit 1.0)\n')
            error=str(backend_error(log,'Connection reset by peer'))
            self.assertIn('torque=1.1',error)
            self.assertNotIn('Connection reset by peer',error)
            log.write_text('')
            self.assertIn('Connection reset by peer',str(backend_error(log,'Connection reset by peer')))

    def test_invalid_calibration_rejected_before_opening_hardware(self):
        config=dict(EE_T_TCP=np.eye(4).flatten(order='F').tolist(),
                    wrench_bias_K=[0.]*6,gripper_width_m=.04)
        recorder.validate_config(config)
        with self.assertRaisesRegex(ValueError,'Review acquisition'):
            recorder.validate_config(config,execute=True)
        config['calibration_status']='reviewed_free_space'
        recorder.validate_config(config,execute=True)
        config['EE_T_TCP'][0]=2.
        with self.assertRaises(ValueError):recorder.validate_config(config)
        config['EE_T_TCP']=np.eye(4).flatten(order='F').tolist()
        config['gripper_width_m']=None
        with self.assertRaises(ValueError):recorder.validate_config(config)


if __name__=='__main__':
    unittest.main()
