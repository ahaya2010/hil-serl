"""BC gradients must constrain deterministic output without removing SAC noise."""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
from functools import partial
import unittest

import flax.linen as nn
from flax.core import freeze
import jax
import numpy as np
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.networks.actor_critic_nets import Policy, Critic, ensemblize
from serl_launcher.networks.mlp import MLP
from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
from serl_launcher.utils.offline_training import tree_equal
from luoshi_env.stochastic_bc_sac import StochasticBCSAC
from luoshi_env.actor_regularization import eligible_bc_keys


class Encoder(nn.Module):
    def __call__(self, obs, **kwargs):
        return obs['state']


class StochasticBCTests(unittest.TestCase):
    def setUp(self):
        obs = {'state': np.ones((2, 4), np.float32)}
        self.agent = StochasticBCSAC.create(
            jax.random.PRNGKey(43), {k: v[0] for k, v in obs.items()},
            np.zeros(6, np.float32), image_keys=('state',),
            actor_def=Policy(Encoder(), MLP([16, 16], activate_final=True),
                             6, tanh_squash_distribution=True),
            critic_def=Critic(Encoder(), ensemblize(partial(MLP, hidden_dims=[16, 16]), 2)()),
            temperature_def=GeqLagrangeMultiplier(init_value=.01),
            augmentation_function=None, backup_entropy=False, bc_actor_weight=10.)
        self.batch = freeze(dict(observations=obs, next_observations=obs,
            actions=np.zeros((2, 6), np.float32), rewards=np.array([0., 1.], np.float32),
            masks=np.array([1., 0.], np.float32), bc_mask=np.array([1., 0.], np.float32)))

    def test_bc_only_gradient_excludes_variance_head(self):
        agent, batch, rng = self.agent, self.batch, jax.random.PRNGKey(3)
        def penalty(params):
            return agent.policy_loss_fn(batch, params, rng)[1]['bc_weighted_loss']
        grad = jax.grad(penalty)(agent.state.params)['modules_actor']
        self.assertGreater(sum(float(abs(x).sum()) for x in jax.tree_util.tree_leaves(grad['Dense_0'])), 0.)
        for x in jax.tree_util.tree_leaves(grad['Dense_1']):
            np.testing.assert_array_equal(x, np.zeros_like(x))

    def test_sampling_entropy_and_temperature_retained(self):
        agent, batch = self.agent, self.batch
        a = agent.sample_actions(batch['observations'], seed=jax.random.PRNGKey(1))
        b = agent.sample_actions(batch['observations'], seed=jax.random.PRNGKey(2))
        self.assertFalse(np.array_equal(a, b))
        trained, info = agent.update(batch)
        v = info['actor']
        self.assertAlmostEqual(float(v['actor_loss']), float(v['sac_actor_loss']+v['bc_weighted_loss']), places=6)
        self.assertGreater(float(v['temperature']), 0.)
        self.assertGreater(float(v['gaussian_std_mean']), 0.)
        self.assertIn('entropy', v)
        self.assertFalse(tree_equal(agent.state.params['modules_temperature'], trained.state.params['modules_temperature']))
        self.assertFalse(tree_equal(agent.state.params['modules_actor']['Dense_1'], trained.state.params['modules_actor']['Dense_1']))

    def test_zero_weight_and_empty_mask(self):
        agent, rng = self.agent, jax.random.PRNGKey(3)
        base = SACAgent.policy_loss_fn(agent, self.batch, agent.state.params, rng)[0]
        disabled = agent.replace(config=dict(agent.config, bc_actor_weight=0.))
        self.assertEqual(float(base), float(disabled.policy_loss_fn(self.batch, agent.state.params, rng)[0]))
        batch = self.batch.copy(add_or_replace={'bc_mask': np.zeros(2, np.float32)})
        value, info = agent.policy_loss_fn(batch, agent.state.params, rng)
        self.assertEqual(float(base), float(value))
        self.assertEqual(float(info['bc_mse']), 0.)

    def test_separate_reference_leaves_critic_loss_unchanged(self):
        ref = self.batch.copy(add_or_replace={
            'bc_observations': {'state': np.zeros((2, 4), np.float32)},
            'bc_actions': np.ones((2, 6), np.float32)*.2,
            'bc_mask': np.ones(2, np.float32)})
        rng = jax.random.PRNGKey(3)
        original = self.agent.critic_loss_fn(self.batch, self.agent.state.params, rng)[0]
        changed = self.agent.critic_loss_fn(ref, self.agent.state.params, rng)[0]
        self.assertEqual(float(original), float(changed))
        _, info = self.agent.update(ref)
        self.assertTrue(np.isfinite(float(info['actor']['bc_mse'])))

    def test_scope_excludes_failure_and_holdout(self):
        split = dict(demo_train=['demo'], online_train=['good', 'bad'],
                     online_outcomes={'good': 'success', 'bad': 'failure'})
        rows = [dict(infos=dict(episode_id=e, step=0, action_source=s)) for e, s in
                [('demo', 'human'), ('good', 'human'), ('bad', 'human'), ('test', 'human'), ('policy', 'policy')]]
        self.assertEqual(eligible_bc_keys(rows, split, 'success-human'), {('demo', 0), ('good', 0)})


if __name__ == '__main__':
    unittest.main()
