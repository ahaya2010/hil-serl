"""Compare new dispatch with the tuned xcore math, without importing its SDK."""

import ast
import math
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
import json

import numpy as np
from scipy.spatial.transform import Rotation

from luoshi_env.right_control import (ANGULAR_SPEED, DEADZONE, LINEAR_SPEED, VelocityPlayer,
                                      axes_action, load_teleop_reference)
from luoshi_env.right_pipeline import check_buffer_contract, contract, digest

ROOT = Path(__file__).resolve().parents[1]


class Command:
    def setFinished(self):
        self.finished = True


class SpeedParityTests(unittest.TestCase):
    def setUp(self):
        source = ast.parse((ROOT/'xcore/example/spacemouse_cartesian_rt.py').read_text())
        names = {'CONTROL_FRAME','MAX_LINEAR_SPEED_M_S','MAX_ANGULAR_SPEED_DEG_S',
                 'LINEAR_DIRECTION','ANGULAR_DIRECTION','DEADZONE','DT','FILTER_HZ',
                 'INPUT_TIMEOUT','MAX_CALLBACK_GAP','MAX_TRANSLATION_M','MAX_ROTATION_DEG'}
        self.settings = {node.targets[0].id:ast.literal_eval(node.value) for node in source.body
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in names}
        functions = [node for node in source.body if isinstance(node,ast.FunctionDef)
                     and node.name in ('quat_multiply','quat_matrix')]
        cls = next(node for node in source.body if isinstance(node,ast.ClassDef)
                   and node.name=='SpaceMouseCartesianController')
        callback = next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='_control_loop')
        # Execute only the two pure quaternion functions and callback definition.
        # Imports, top-level deployment configuration, constructors and all I/O
        # methods of the user's script are excluded.
        math_class = ast.ClassDef(name='LegacyMath',bases=[],keywords=[],body=[callback],decorator_list=[])
        tree = ast.fix_missing_locations(ast.Module(body=functions+[math_class],type_ignores=[]))
        self.clock = SimpleNamespace(value=100.)
        self.scope = dict(self.settings,np=np,math=math,time=SimpleNamespace(monotonic=lambda:self.clock.value))
        exec(compile(tree,'<xcore-math-only>','exec'),self.scope)

    def pair(self, base_rotation=None):
        home = np.eye(4)
        home[:3,:3] = Rotation.from_euler('xyz',[.1,-.2,.3]).as_matrix()
        home[:3,3] = [.3,.2,.4]
        world_to_base = np.array([[1.,0,0],[0,0,1],[0,-1,0]])
        if base_rotation is not None:
            world_to_base = Rotation.from_euler('xyz',base_rotation,degrees=True).as_matrix().T
        legacy = self.scope['LegacyMath']()
        legacy.running,legacy.first_frame,legacy.error = True,True,None
        legacy.finished = Event()
        legacy.command = Command()
        legacy.command.pos = home.ravel().tolist()
        legacy.position = legacy.home_position = home[:3,3].copy()
        q = Rotation.from_matrix(home[:3,:3]).as_quat()
        quaternion = np.r_[q[3],q[:3]]
        quaternion /= np.linalg.norm(quaternion)
        legacy.quaternion = legacy.home_quaternion = quaternion
        legacy.world_to_base = world_to_base
        legacy.speed = np.r_[self.settings['MAX_LINEAR_SPEED_M_S'],np.radians(self.settings['MAX_ANGULAR_SPEED_DEG_S'])]
        legacy.direction = np.r_[self.settings['LINEAR_DIRECTION'],self.settings['ANGULAR_DIRECTION']]
        command = Command()
        command.pos = home.ravel().tolist()
        new = VelocityPlayer(home,world_to_base,command,lambda:self.clock.value)
        return home,legacy,new

    def compare(self, inputs, base_rotation=None):
        home,legacy,new = self.pair(base_rotation)
        self.clock.value = 100.
        legacy._control_loop()
        new.callback()
        for tick in range(1,201):
            self.clock.value = 100.+tick*.001
            if (tick-1)%50==0:
                axes = inputs[(tick-1)//50]
                legacy.sample = (tuple(axes),self.clock.value)
                new.submit(dict(sequence=(tick-1)//50,epoch=0,source='human',
                    sent_monotonic_ns=round(self.clock.value*1e9),action=axes_action(axes).tolist()),home)
            new.heartbeat = new.feedback_time = self.clock.value
            legacy._control_loop()
            new.callback()
            self.assertIsNone(legacy.error)
            self.assertIsNone(new.error)
            np.testing.assert_allclose(new.target,np.array(legacy.command.pos).reshape(4,4),atol=5e-9,rtol=0)
        return home,new

    def test_both_mounting_rotations_follow_reference_callback(self):
        source=ast.parse((ROOT/'xcore/example/spacemouse_cartesian_rt.py').read_text())
        overrides=next(ast.literal_eval(n.value) for n in source.body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
            and n.targets[0].id=='BASE_RPY_OVERRIDE_DEG')
        self.assertGreaterEqual(len(overrides),1)
        for host,angles in overrides.items():
            self.assertEqual(load_teleop_reference(host=host)['base_rpy_override_deg'],angles)
            self.compare([[.2,-.6,.3,.1,.4,-.2]]*4,base_rotation=angles)
        # The right controller supplies +90 deg X itself; it has no override.
        self.assertIsNone(load_teleop_reference(host='unconfigured')['base_rpy_override_deg'])
        self.compare([[.2,-.6,.3,.1,.4,-.2]]*4,base_rotation=[90,0,0])

    def test_gain_deadzone_direction_and_cadence_match_reference(self):
        np.testing.assert_array_equal(self.settings['MAX_LINEAR_SPEED_M_S'],[LINEAR_SPEED]*3)
        np.testing.assert_allclose(np.radians(self.settings['MAX_ANGULAR_SPEED_DEG_S']),[ANGULAR_SPEED]*3,atol=1e-15)
        self.assertEqual(self.settings['DEADZONE'],DEADZONE)
        self.assertEqual(self.settings['CONTROL_FRAME'],'world')
        self.assertEqual(self.settings['DT'],.001)
        self.assertEqual(self.settings['FILTER_HZ'],10.)
        self.assertEqual(self.settings['LINEAR_DIRECTION'],(1,1,1))
        self.assertEqual(self.settings['ANGULAR_DIRECTION'],(1,1,1))
        doc = (ROOT/'xcore/example/spacemouse_cartesian_rt.md').read_text()
        self.assertIn('MAX_LINEAR_SPEED_M_S = (0.1, 0.1, 0.1)',doc)
        self.assertIn('MAX_ANGULAR_SPEED_DEG_S = (20., 20., 20.)',doc)

    def test_all_six_axes_both_signs_match_every_original_callback(self):
        for axis in range(6):
            for sign in (-1.,1.):
                with self.subTest(axis=axis,sign=sign):
                    axes = np.zeros(6)
                    axes[axis] = sign
                    home,new = self.compare([axes]*4)
                    if axis<3:
                        self.assertAlmostEqual(np.linalg.norm(new.target[:3,3]-home[:3,3]),.020,places=10)
                    else:
                        angle=Rotation.from_matrix(new.target[:3,:3]@home[:3,:3].T).magnitude()
                        self.assertAlmostEqual(np.degrees(angle),4.,places=9)

    def test_partial_input_deadzone_and_multiaxis_have_no_second_scaling(self):
        for axes in ([.08]*6,[.2]*6,[1.]*6,[.4,-.2,.8,-.3,.6,-.5]):
            with self.subTest(axes=axes):
                self.compare([axes]*4)

    def test_20hz_command_updates_keep_1ms_velocity_integration(self):
        self.compare([[.2,0,0,0,0,0],[1.,0,0,0,0,0],[0.]*6,[-.5,0,0,0,0,0]])

    def test_old_speed_buffer_contract_is_rejected_before_acquisition(self):
        current = contract('live',dict(right_wrist='test-d405',scene='test-zed'))
        old = dict(current,linear_speed_per_axis_m_s=.02,angular_speed_per_axis_rad_s=.1)
        with tempfile.TemporaryDirectory() as temporary:
            commits=Path(temporary)/'commits'
            commits.mkdir()
            (commits/'old.json').write_text(json.dumps(dict(contract_sha256=digest(old))))
            with self.assertRaisesRegex(ValueError,'action-speed contract'):
                check_buffer_contract(temporary,digest(current))
            check_buffer_contract(temporary,digest(old))

    def test_all_motion_parameters_read_from_reference_without_its_robot_address(self):
        settings=load_teleop_reference()
        for name,value in self.settings.items():
            self.assertEqual(settings[name],value)
        self.assertNotIn('ROBOT_IP',settings)
        self.assertNotIn('LOCAL_IP',settings)
        self.assertNotIn('BASE_RPY_OVERRIDE_DEG',settings)
        self.assertEqual(settings['MAX_TRANSLATION_M'],1.3)
        self.assertEqual(settings['MAX_ROTATION_DEG'],145.)

    def compare_long_trajectory(self, axes, ticks):
        home,legacy,new=self.pair()
        self.clock.value=100.
        legacy._control_loop();new.callback()
        maximum_error=0.
        for tick in range(1,ticks+1):
            self.clock.value=100.+tick*.001
            if (tick-1)%50==0:
                legacy.sample=(tuple(axes),self.clock.value)
                new.submit(dict(sequence=(tick-1)//50,epoch=0,source='human',
                    sent_monotonic_ns=round(self.clock.value*1e9),action=axes_action(axes).tolist()),home)
            new.heartbeat=new.feedback_time=self.clock.value
            legacy._control_loop();new.callback()
            self.assertEqual(bool(legacy.error),bool(new.error),f'different stop at tick {tick}')
            expected=np.array(legacy.command.pos).reshape(4,4)
            maximum_error=max(maximum_error,float(np.max(np.abs(new.target-expected))))
            np.testing.assert_allclose(new.target,expected,atol=5e-9,rtol=0)
            if new.error:
                return new,tick,maximum_error
        return new,ticks,maximum_error

    def test_pass_5cm_and_10deg_then_stop_at_the_same_reference_boundary(self):
        for axes,ticks in [([1.,0,0,0,0,0],13_100),([0,0,0,1.,0,0],7_350)]:
            with self.subTest(axes=axes):
                player,tick,error=self.compare_long_trajectory(axes,ticks)
                self.assertIn('reference SpaceMouse envelope',player.error)
                self.assertGreater(tick,7_000)
                self.assertLess(error,5e-9)

    def test_two_seconds_of_combined_motion_no_probe_range_abort(self):
        player,tick,error=self.compare_long_trajectory([.8,-.4,.6,.7,-.5,.3],2_000)
        self.assertIsNone(player.error)
        self.assertGreater(np.linalg.norm(player.target[:3,3]-player.home[:3,3]),.1)
        angle=Rotation.from_matrix(player.target[:3,:3]@player.home[:3,:3].T).magnitude()
        self.assertGreater(np.degrees(angle),10)


if __name__=='__main__':
    unittest.main()
