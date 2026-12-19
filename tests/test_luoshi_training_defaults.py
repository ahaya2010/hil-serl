"""Versioned defaults, two-stage scheduling, and strict optimizer isolation."""
from functools import partial
from types import SimpleNamespace
import unittest

import flax.linen as nn
from flax.core import freeze
import jax
import jax.numpy as jnp
import numpy as np

from luoshi_env.training_defaults import configure_new_bc, learner_update
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.networks.actor_critic_nets import Policy, Critic, ensemblize
from serl_launcher.networks.mlp import MLP
from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
from serl_launcher.utils.offline_training import tree_equal, parameter_delta


class TinyEncoder(nn.Module):
    @nn.compact
    def __call__(self, obs, train=False, stop_gradient=False):
        value = nn.Dense(8)(obs['state'])
        return jax.lax.stop_gradient(value) if stop_gradient else value


class TrainingDefaultsTests(unittest.TestCase):
    def test_new_bc_is_explicit_and_old_metadata_unchanged(self):
        old = dict(kind='bc', seed=43)
        new = configure_new_bc(old)
        self.assertEqual(old, dict(kind='bc', seed=43))
        self.assertEqual(new['hidden_dims'], [512, 512, 512])
        self.assertEqual(new['loss'], 'nll')
        self.assertTrue(new['tanh_squash_distribution'])

    def test_schedule_draws_fresh_batches_and_updates_critic_twice(self):
        calls, samples = [], []
        agent = SimpleNamespace()
        def update(batch, networks_to_update):
            calls.append((batch, networks_to_update))
            return agent, dict(critic_loss=float(batch))
        agent.update = update
        def sample():
            samples.append(len(samples) + 1)
            return samples[-1]
        _, info = learner_update(agent, sample)
        self.assertEqual(calls, [(1, frozenset({'critic'})),
                                (2, frozenset({'critic', 'actor', 'temperature'}))])
        self.assertEqual((info['critic_updates'], info['actor_updates']), (2, 1))

    def test_nll_bc_shared_sac_transfer_and_roundtrip(self):
        import tempfile
        from pathlib import Path
        from luoshi_env.policies import create_agent
        from luoshi_env.model_inputs import fit_inputs, transform_observation
        from luoshi_env.learning import batch
        from luoshi_env.sac_agent import initialize_from_bc
        from serl_launcher.utils.offline_training import save_snapshot, restore_snapshot
        task = dict(images={'wrist_left': {}}, state_shape=[1,23],
                    image_shape=[1,128,128,3], action_shape=[6])
        obs = dict(state=np.zeros((1,23),np.float32),
                   wrist_left=np.zeros((1,128,128,3),np.uint8))
        row = dict(observations=obs, next_observations=obs,
                   actions=np.array([1.,-1.,.002,0.,0.,0.],np.float32),
                   rewards=np.float32(1), masks=np.float32(0), dones=True)
        inputs = fit_inputs([row], 'no-dq', 'both', 1)
        model = configure_new_bc(dict(kind='bc',seed=42,encoder='resnet-pretrained',
                                     inputs=inputs,image_keys=['wrist_left']))
        bc = create_agent(task,model)
        bc, info = bc.update(batch([row,row]))
        self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(info)))
        sac_model = dict(model,kind='sac',architecture='shared-sac-v2',sac=dict(
            actor_hidden_dims=[512,512,512],actor_lr=3e-4,critic_lr=3e-4,
            temperature_lr=3e-4,temperature_init=.01,discount=.98,tau=.005,target_entropy=-3))
        sac = initialize_from_bc(create_agent(task,sac_model),bc,initial_std=None)
        self.assertTrue(tree_equal(bc.state.params['modules_actor'],sac.state.params['modules_actor']))
        self.assertNotIn('encoder',sac.state.params['modules_critic'])
        transformed = transform_observation(obs,inputs,('wrist_left',))
        np.testing.assert_allclose(bc.agent.forward_policy(transformed).mode(),
                                   sac.agent.forward_policy(transformed,train=False).mode(),atol=1e-6)
        np.testing.assert_allclose(bc.agent.forward_policy(transformed).distribution.stddev(),
                                   sac.agent.forward_policy(transformed,train=False).distribution.stddev(),atol=1e-6)
        sac, metrics = learner_update(sac,lambda:batch([row,row]))
        self.assertEqual(int(sac.state.step),2)
        self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(metrics)))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=save_snapshot(Path(directory),sac.state,dict(model=sac_model,contract=task))
            restored,_=restore_snapshot(checkpoint,sac.state)
            self.assertTrue(tree_equal(sac.state,restored))

    def test_strict_critic_only_preserves_actor_optimizer_and_heads(self):
        encoder = TinyEncoder()
        obs = {'state': np.ones((4,), np.float32)}
        agent = SACAgent.create(jax.random.PRNGKey(43), obs, np.zeros(2, np.float32),
            actor_def=Policy(encoder, MLP([8, 8], activate_final=True), 2,
                             tanh_squash_distribution=True),
            critic_def=Critic(encoder, ensemblize(partial(MLP, hidden_dims=[8, 8]), 2)()),
            temperature_def=GeqLagrangeMultiplier(init_value=.01),
            image_keys=('state',), augmentation_function=None,
            strict_optimizer_selection=True)
        self.assertIn('encoder', agent.state.params['modules_actor'])
        self.assertNotIn('encoder', agent.state.params['modules_critic'])
        obs = {'state': np.ones((4, 4), np.float32)}
        batch = freeze(dict(observations=obs, next_observations=obs,
            actions=np.zeros((4, 2), np.float32), rewards=np.ones(4, np.float32),
            masks=np.zeros(4, np.float32)))
        # Establish nonzero Adam momentum first; zero-gradient updates would
        # otherwise keep moving the actor on the next critic-only update.
        agent, _ = agent.update(batch)
        updated, _ = agent.update(batch, networks_to_update=frozenset({'critic'}))
        for key in ('actor', 'temperature'):
            self.assertTrue(tree_equal(agent.state.opt_states[key], updated.state.opt_states[key]))
        for key, params in agent.state.params['modules_actor'].items():
            if key != 'encoder':
                self.assertTrue(tree_equal(params, updated.state.params['modules_actor'][key]))
        self.assertGreater(parameter_delta(agent.state.params['modules_actor']['encoder'],
                                           updated.state.params['modules_actor']['encoder']), 0.)
        self.assertEqual(int(updated.state.step), int(agent.state.step) + 1)


if __name__ == '__main__':
    unittest.main()
