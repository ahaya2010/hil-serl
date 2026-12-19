"""Full-cycle termination, disturbance and mounting contracts; no hardware."""
import numpy as np
import pytest
from luoshi_sim.cycle_task import LeftCycleEnv, CycleExpert, CYCLE


def test_expert_must_withdraw_and_return_after_insertion():
    env = LeftCycleEnv(images=False)
    try:
        obs, info = env.reset(seed=1000)
        assert obs['state'].shape == (1, 70)
        expert = CycleExpert()
        saw_insert = False
        for _ in range(env.max_steps):
            _, _, term, trunc, info = env.step(expert.action(env))
            if info['phase'] == 'withdraw':
                saw_insert = True
                assert not term and not info['success']
            if term or trunc:
                break
        assert saw_insert and info['success'] and info['withdrawn']
        assert info['return_position_error_m'] < .003
        assert info['return_rotation_error_rad'] < .025
        assert [e['phase'] for e in env.events] == ['insert', 'withdraw', 'return']
        with pytest.raises(RuntimeError, match='Reset required'):
            env.step(np.zeros(12))
    finally:
        env.close()


def test_reset_distribution_and_measured_mount():
    env = LeftCycleEnv(images=False)
    try:
        for seed in (1000, 1004, 1019):
            _, info = env.reset(seed=seed)
            assert np.linalg.norm(info['initial_offset_m']) <= .1
            assert np.linalg.norm(info['initial_rotvec_rad']) <= .15
            assert not any(c.dist < -.0001 for c in env.data.contact)
        assert env.image_keys == ('left_wrist', 'scene')
        assert env.model.site('d405_mount_hole_center').pos[2] == pytest.approx(.123)
        assert CYCLE['camera_rear_m3_pitch_m'] == .020
    finally:
        env.close()


def test_holding_at_home_is_not_task_success():
    env = LeftCycleEnv(images=False, max_steps=5)
    try:
        env.reset(seed=1019)
        for _ in range(5):
            _, _, term, trunc, info = env.step(np.zeros(12))
        assert trunc and not term and not info['success'] and not info['inserted']
    finally:
        env.close()


def test_goal_features_are_derived_from_recorded_state_in_each_phase():
    from luoshi_sim.controller import pose
    from serl_launcher.utils.proprioception import cycle_goal_features, proprioception_parameters
    env = LeftCycleEnv(images=False)
    try:
        env.reset(seed=1000)
        for phase in range(4):
            env.phase = phase
            state = env.observation()['state']
            features = cycle_goal_features(state)[0]
            target, rotation = env.reference()
            p, r = pose(env.data, 'left_tcp')
            np.testing.assert_allclose(features[70:73], target-p, atol=1e-7)
            np.testing.assert_allclose(features[73:], rotation[:, :2].T.ravel()-r[:, :2].T.ravel(), atol=1e-7)
        mean, scale = proprioception_parameters(dict(version='luoshi-cycle-goal-79-v1', mean=[0.]*79, scale=[1.]*79))
        assert len(mean) == len(scale) == 79
    finally:
        env.close()
