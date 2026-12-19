"""Payload provenance and RT setup order; fake SDK only, no robot connection."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.cartesian_control import load_teleop_reference
from luoshi_env.episodes import digest
from luoshi_env import motion
from luoshi_env.payload import read_reference, read_runtime_reference, snapshot, validate_load, verify_load
from luoshi_env.session_config import load, deployment, contract
import test_luoshi_teleop_reference as teleop_fixtures


ROOT = Path(__file__).resolve().parents[1]
PROFILE = dict(mass_kg=1.5, cog_m=[0., 0., .1], inertia_kg_m2=[.0031, .0048, .0025])


class PayloadTests(unittest.TestCase):
    def test_confirmed_runtime_profile_preserves_training_provenance(self):
        live = dict(mass_kg=1.4, cog_m=[0.,0.,.09], inertia_kg_m2=[0.,0.,0.])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'payload.json'
            value = dict(schema='luoshi-confirmed-runtime-payload-v1', arm='left',
                         operator_confirmed=True, load=live, training_reference_load=PROFILE)
            path.write_text(json.dumps(value))
            result = read_runtime_reference(path, 'left', dict(load=PROFILE))
            self.assertEqual(result['load'], live)
            self.assertEqual(result['training_reference']['load'], PROFILE)
            with self.assertRaises(ValueError):
                read_runtime_reference(path, 'right', dict(load=PROFILE))
            value['operator_confirmed'] = False
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                read_runtime_reference(path, 'left', dict(load=PROFILE))

    def test_runtime_load_still_pinned_and_no_general_mismatch_bypass(self):
        expected = dict(mass_kg=1.4, cog_m=[0.,0.,.09], inertia_kg_m2=[0.,0.,0.])
        verify_load(expected, expected)
        for change in (dict(mass_kg=1.5), dict(cog_m=[0,0,.1]), dict(inertia_kg_m2=[.001]*3)):
            with self.assertRaises(ValueError):
                verify_load(dict(expected, **change), expected)

    def test_runtime_load_is_used_for_rt_instead_of_training_reference(self):
        probe, rt, row, tool, calls = self.prepared_fixture()
        live = dict(mass_kg=1.4, cog_m=[0.,0.,.09], inertia_kg_m2=[0.,0.,0.])
        tool.load.mass, tool.load.cog, tool.load.inertia = live.values()
        probe.payload_reference = dict(load=live, training_reference=dict(load=PROFILE))
        probe.toolset_snapshot = snapshot(tool)
        with patch.object(motion, 'receive', return_value=row):
            probe.prepare(1)
        self.assertEqual(calls[0], ('load', live))
        self.assertEqual(probe.payload_report['after']['load'], live)
        probe.robot.setToolset.assert_not_called()

    def test_literal_reference_never_executes_script_and_ignores_comment_mass(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'reference.py'
            path.write_text('''# Old documentation: 1 kg
LEFT_IP = 'test-controller'
LEFT_MASS_KG = 1.5
LEFT_COG_M = [0, 0, .1]
LEFT_INERTIA_KGM2 = [.0031, .0048, .0025]
raise RuntimeError('Hardware script must never execute')
''')
            actual = read_reference(path, 'LEFT', 'test-controller')
            self.assertEqual(actual['load'], PROFILE)
            self.assertEqual(len(actual['source_sha256']), 64)
            with self.assertRaisesRegex(ValueError, 'different robot'):
                read_reference(path, 'LEFT', 'other-controller')

    def test_invalid_payload_not_accepted_as_a_reference(self):
        for changes in (dict(mass_kg=float('nan')), dict(mass_kg=0),
                        dict(cog_m=[.1,.2]), dict(inertia_kg_m2=[1.,0.,0.])):
            with self.assertRaises(ValueError):
                validate_load(dict(PROFILE, **changes))

    def test_load_is_part_of_checkpoint_and_buffer_contract(self):
        config = load(ROOT/'configs/luoshi_session/insertion.example.json')
        arms, cameras = deployment(config, 'synthetic')
        initial = contract(config, 'synthetic', arms, cameras)
        changed = copy.deepcopy(arms)
        changed['left']['payload']['load']['mass_kg'] += .1
        self.assertNotEqual(digest(initial), digest(contract(config, 'synthetic', changed, cameras)))
        self.assertEqual(initial['payloads']['left'], arms['left']['payload']['load'])

    def prepared_fixture(self):
        probe, rt, row = teleop_fixtures.TeleopSetupTests().fixture(load_teleop_reference())
        tool = SimpleNamespace(load=SimpleNamespace(mass=1.5,cog=[0.,0.,.1],inertia=[.0031,.0048,.0025]),
            end=SimpleNamespace(trans=[.01,.02,.3],rpy=[0.,0.,0.]),
            ref=SimpleNamespace(trans=[.2,.1,0.],rpy=[0.,0.,.1]))
        probe.payload_reference = dict(load=copy.deepcopy(PROFILE))
        probe.toolset_snapshot = snapshot(tool)
        probe.tcp = np.eye(4)
        probe.tcp[:3,3] = tool.end.trans
        probe.robot.toolset.side_effect = lambda ec: (ec.update(ec=0) or copy.deepcopy(tool))
        calls = []
        def set_load(value, ec):
            calls.append(('load',snapshot(SimpleNamespace(load=value,end=tool.end,ref=tool.ref))['load']))
            ec.update(ec=0)
        def set_power(value, ec):
            calls.append(('power',value))
            ec.update(ec=0)
        rt.setLoad.side_effect = set_load
        probe.robot.setPowerState.side_effect = set_power
        return probe, rt, row, tool, calls

    def test_rt_load_is_verified_and_set_before_power_without_changing_tcp(self):
        probe, rt, row, tool, calls = self.prepared_fixture()
        before = snapshot(tool)
        with patch.object(motion, 'receive', return_value=row):
            probe.prepare(1)
        self.assertEqual(calls,[('load',PROFILE),('power',True)])
        self.assertEqual(probe.payload_report['before'],before)
        self.assertEqual(probe.payload_report['after'],before)
        self.assertTrue(probe.payload_report['rt_set_load_acknowledged'])
        self.assertLessEqual(probe.payload_report['acknowledged_monotonic_ns'],probe.payload_report['readback_monotonic_ns'])
        probe.robot.setToolset.assert_not_called()
        probe.robot.enableDrag.assert_not_called()
        np.testing.assert_array_equal(rt.setEndEffectorFrame.call_args.args[0],probe.tcp.ravel())
        self.assertEqual(tool.load.cog,[0.,0.,.1])

    def test_controller_load_mismatch_prevents_rt_load_and_enable(self):
        probe, rt, row, tool, calls = self.prepared_fixture()
        tool.load.mass = 1.
        with patch.object(motion, 'receive', return_value=row):
            with self.assertRaisesRegex(ValueError, 'Controller payload differs'):
                probe.prepare(1)
        self.assertEqual(calls,[])
        rt.setLoad.assert_not_called()
        probe.robot.setPowerState.assert_not_called()

    def test_rt_sdk_load_error_never_enables_or_starts_motion(self):
        probe, rt, row, tool, calls = self.prepared_fixture()
        rt.setLoad.side_effect = lambda value,ec: ec.update(ec=-3,message='setLoad rejected')
        with patch.object(motion, 'receive', return_value=row):
            with self.assertRaisesRegex(RuntimeError, 'setLoad rejected'):
                probe.prepare(1)
        probe.robot.setPowerState.assert_not_called()
        rt.startMove.assert_not_called()
        self.assertFalse(probe.power_on_confirmed)

    def test_changed_tool_frame_at_rt_readback_prevents_enable(self):
        probe, rt, row, tool, calls = self.prepared_fixture()
        def set_load(value,ec):
            ec.update(ec=0)
            tool.end.trans[2] += .01
        rt.setLoad.side_effect = set_load
        with patch.object(motion, 'receive', return_value=row):
            with self.assertRaisesRegex(ValueError, 'frame changed'):
                probe.prepare(1)
        probe.robot.setPowerState.assert_not_called()


if __name__ == '__main__':
    unittest.main()
