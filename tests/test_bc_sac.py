"""BC transfer invariants and real SAC gradient smoke tests (no robot)."""

import os
import unittest

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np
from flax.core import freeze

from serl_launcher.utils.bc_sac import make_bc_initialized_sac
from serl_launcher.utils.launcher import make_bc_agent
from serl_launcher.utils.offline_training import tree_equal, parameter_delta


def test_transfer_and_updates():
    config = dict(encoder_type='small-cnn', dropout_rate=0., image_augmentation=False,
        image_keys=['wrist_1', 'wrist_2'], proprioception=dict(version='fr3-periodic-v1',
            mean=[0.] * 22, scale=[1.] * 22, fitted_frames=1))
    obs = dict(state=np.zeros((1, 19), np.float32),
               wrist_1=np.zeros((1, 32, 32, 3), np.uint8),
               wrist_2=np.zeros((1, 32, 32, 3), np.uint8))
    bc = make_bc_agent(1, obs, np.zeros(6, np.float32), image_keys=config['image_keys'],
        encoder_type='small-cnn', proprioception=config['proprioception'], loss='mse',
        dropout_rate=0., image_augmentation=False)
    agent = make_bc_initialized_sac(bc, config, obs)
    obs = jax.tree_util.tree_map(lambda x: np.stack([x, x]), obs)
    teacher = np.asarray(bc.sample_actions(obs, argmax=True))
    np.testing.assert_allclose(agent.sample_actions(obs, argmax=True),
                               np.clip(teacher, -1 + 1e-6, 1 - 1e-6), atol=2e-6, rtol=0)
    assert tree_equal(agent.state.params, agent.state.target_params)
    distribution = agent.forward_policy(obs, train=False)
    sampled, logp = distribution.sample_and_log_prob(seed=jax.random.PRNGKey(2))
    assert np.all(np.isfinite(logp)) and np.all(np.abs(sampled) <= 1)
    batch = freeze(dict(observations=obs, next_observations=obs,
        actions=np.asarray(sampled), rewards=np.array([0., 1.], np.float32),
        masks=np.array([1., 0.], np.float32), dones=np.array([False, True]),
        bc_observations=obs, bc_actions=teacher))
    warmed, info = agent.update(batch, networks_to_update=frozenset({'critic'}))
    assert tree_equal(agent.state.params['modules_actor'], warmed.state.params['modules_actor'])
    assert parameter_delta(agent.state.params['modules_critic'], warmed.state.params['modules_critic']) > 0
    trained, info = warmed.update(batch)
    assert parameter_delta(warmed.state.params['modules_actor'], trained.state.params['modules_actor']) > 0
    assert all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(info))


class BCSACTransferTests(unittest.TestCase):
    def test_transfer_and_updates(self):
        test_transfer_and_updates()


if __name__ == '__main__':
    unittest.main()
