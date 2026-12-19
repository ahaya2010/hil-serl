"""No hardware: zero-noise action, gradient, optimizer and restore invariants."""
import os
import tempfile
import unittest
from pathlib import Path
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import jax
import numpy as np
from flax.core import freeze
from luoshi_env.deterministic_sac_diagnostic import DeterministicSACDiagnostic
from serl_launcher.utils.offline_training import tree_equal, parameter_delta, save_snapshot, restore_snapshot


class DeterministicDiagnosticTests(unittest.TestCase):
    def test_zero_noise_and_updates(self):
        import flax.linen as nn
        from functools import partial
        from serl_launcher.networks.actor_critic_nets import Policy, Critic, ensemblize
        from serl_launcher.networks.mlp import MLP
        from serl_launcher.networks.lagrange import GeqLagrangeMultiplier

        class Encoder(nn.Module):
            def __call__(self, obs, **kwargs):
                return obs['state']

        obs = {'state': np.ones((2, 4), np.float32)}
        agent = DeterministicSACDiagnostic.create(
            jax.random.PRNGKey(43), {k: v[0] for k, v in obs.items()},
            np.zeros(6, np.float32), image_keys=('state',),
            actor_def=Policy(Encoder(), MLP([16, 16], activate_final=True),
                             6, tanh_squash_distribution=True),
            critic_def=Critic(Encoder(), ensemblize(partial(MLP, hidden_dims=[16, 16]), 2)()),
            temperature_def=GeqLagrangeMultiplier(init_value=.01),
            augmentation_function=None, backup_entropy=False)
        mode = np.asarray(agent.sample_actions(obs, argmax=True))
        for seed in range(5):
            np.testing.assert_array_equal(mode, agent.sample_actions(obs, seed=jax.random.PRNGKey(seed)))
        batch = freeze(dict(observations=obs, next_observations=obs, actions=mode,
                           rewards=np.array([0., 1.], np.float32), masks=np.array([1., 0.], np.float32)))
        actions, _ = agent._compute_next_actions(batch, jax.random.PRNGKey(2))
        np.testing.assert_array_equal(agent.forward_policy(obs, rng=jax.random.PRNGKey(2)).mode(), actions)
        warmed, _ = agent.update(batch, networks_to_update=frozenset({'critic'}))
        self.assertTrue(tree_equal(agent.state.params['modules_actor'], warmed.state.params['modules_actor']))
        trained, metrics = warmed.update(batch)
        self.assertGreater(parameter_delta(warmed.state.params['modules_actor'], trained.state.params['modules_actor']), 0)
        for updated in (warmed, trained):
            self.assertTrue(tree_equal(agent.state.params['modules_temperature'], updated.state.params['modules_temperature']))
            self.assertTrue(tree_equal(agent.state.opt_states['temperature'], updated.state.opt_states['temperature']))
            self.assertTrue(tree_equal(agent.state.params['modules_actor']['Dense_1'], updated.state.params['modules_actor']['Dense_1']))
        self.assertEqual(float(metrics['actor']['temperature']), 0.)
        self.assertEqual(float(metrics['actor']['effective_action_std']), 0.)
        self.assertNotIn('entropy', metrics['actor'])
        self.assertTrue(all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(metrics)))
        regularized = warmed.replace(config=dict(warmed.config, bc_actor_weight=10.))
        bc_batch = batch.copy(add_or_replace={'bc_mask': np.array([1., 0.], np.float32)})
        bc_trained, bc_metrics = regularized.update(bc_batch)
        actor_metrics = bc_metrics['actor']
        self.assertAlmostEqual(float(actor_metrics['actor_loss']),
                               float(actor_metrics['q_loss'] + actor_metrics['bc_weighted_loss']), places=6)
        self.assertEqual(float(actor_metrics['bc_weight']), 10.)
        self.assertEqual(float(actor_metrics['bc_fraction']), .5)
        self.assertTrue(tree_equal(warmed.state.params['modules_actor']['Dense_1'], bc_trained.state.params['modules_actor']['Dense_1']))
        with tempfile.TemporaryDirectory() as directory:
            cp = save_snapshot(Path(directory), trained.state, {'diagnostic_only': True})
            state, _ = restore_snapshot(cp, agent.state)
            restored = agent.replace(state=state)
            np.testing.assert_array_equal(trained.sample_actions(obs), restored.sample_actions(obs))

    def test_bc_mask_and_gradient(self):
        import jax.numpy as jnp
        from luoshi_env.actor_regularization import masked_action_mse, human_action_mask
        pred = jnp.array([[.2, -.2], [.8, -.8]])
        target = jnp.zeros_like(pred)
        mask = jnp.array([1., 0.])
        loss, grad = jax.value_and_grad(masked_action_mse)(pred, target, mask)
        self.assertAlmostEqual(float(loss), .04, places=6)
        np.testing.assert_allclose(grad[0], [.2, -.2])
        np.testing.assert_array_equal(grad[1], [0., 0.])
        changed = target.at[1].set(jnp.array([99., -99.]))
        self.assertEqual(float(loss), float(masked_action_mse(pred, changed, mask)))
        self.assertEqual(float(masked_action_mse(pred, target, jnp.zeros(2))), 0.)
        rows = [dict(infos=dict(episode_id='e', step=i, action_source=source))
                for i, source in enumerate(['human', 'policy', 'human'])]
        self.assertEqual(human_action_mask(rows, {('e', 0), ('e', 1)}), [1., 0., 0.])


if __name__ == '__main__':
    unittest.main()
