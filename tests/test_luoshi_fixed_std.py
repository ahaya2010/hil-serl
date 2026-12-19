"""Fixed exploration scale must survive updates and BC-shaped restoration."""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import unittest
from functools import partial

import flax.linen as nn
from flax import serialization
from flax.core import freeze
import jax
import numpy as np

from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.networks.actor_critic_nets import Policy, Critic, ensemblize
from serl_launcher.networks.mlp import MLP
from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
from serl_launcher.utils.offline_training import tree_equal
from luoshi_env.fixed_temperature_sac import FixedTemperatureSAC
from luoshi_env.training_defaults import learner_update


class Encoder(nn.Module):
    def __call__(self, obs, **kwargs):
        return obs['state']


class FixedStdTests(unittest.TestCase):
    def test_updates_change_mean_but_never_sigma(self):
        obs = {'state': np.ones((4, 3), np.float32)}
        def make(fixed):
            cls = FixedTemperatureSAC if fixed else SACAgent
            return cls.create(jax.random.PRNGKey(43), {'state': obs['state'][0]},
                np.zeros(6, np.float32), image_keys=('state',),
                actor_def=Policy(Encoder(), MLP([16,16], activate_final=True), 6,
                    std_min=.0001 if fixed else 1e-5, std_max=.0001 if fixed else 5.,
                    tanh_squash_distribution=True),
                critic_def=Critic(Encoder(), ensemblize(partial(MLP,hidden_dims=[16,16]),2)()),
                temperature_def=GeqLagrangeMultiplier(init_value=.01),
                augmentation_function=None, backup_entropy=False, strict_optimizer_selection=True,
                fixed_temperature=.01 if fixed else None)
        old, agent = make(False), make(True)
        state = serialization.from_bytes(agent.state, serialization.to_bytes(old.state))
        agent = agent.replace(state=state)
        before = agent.state.params
        initial_temp_opt = agent.state.opt_states['temperature']
        batch = freeze(dict(observations=obs, next_observations=obs,
            actions=np.full((4,6), .03, np.float32), rewards=np.array([0,0,0,1],np.float32),
            masks=np.array([1,1,1,0],np.float32)))
        for _ in range(5):
            dist = agent.forward_policy(obs, train=False)
            np.testing.assert_allclose(dist.distribution.stddev(), .0001, rtol=1e-6)
            agent, info = learner_update(agent, lambda: batch, cta_ratio=2)
            self.assertEqual(info['temperature_updates'], 0)
            self.assertAlmostEqual(float(agent.forward_temperature()), .01, places=7)
        np.testing.assert_allclose(agent.forward_policy(obs, train=False).distribution.stddev(), .0001, rtol=1e-6)
        self.assertTrue(tree_equal(before['modules_actor']['Dense_1'], agent.state.params['modules_actor']['Dense_1']))
        self.assertFalse(tree_equal(before['modules_actor']['Dense_0'], agent.state.params['modules_actor']['Dense_0']))
        self.assertTrue(tree_equal(before['modules_temperature'], agent.state.params['modules_temperature']))
        self.assertTrue(tree_equal(initial_temp_opt, agent.state.opt_states['temperature']))
        grad = jax.grad(lambda p: agent.forward_policy(obs,grad_params=p,train=False).distribution.stddev().sum())(agent.state.params)
        for leaf in jax.tree_util.tree_leaves(grad):
            np.testing.assert_array_equal(leaf, np.zeros_like(leaf))


if __name__ == '__main__':
    unittest.main()
