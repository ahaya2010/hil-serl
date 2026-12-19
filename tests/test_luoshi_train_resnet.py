"""Backbone opt-in preserves inference/weights and enables critic gradients."""
import unittest

import jax
import numpy as np
from flax import serialization
from flax.traverse_util import flatten_dict

from luoshi_env.learning import batch
from luoshi_env.model_inputs import fit_inputs
from luoshi_env.policies import create_agent
from serl_launcher.utils.offline_training import tree_equal


def backbone_leaves(params):
    return {path: value for path, value in flatten_dict(params).items()
            if 'pretrained_encoder' in path}


class TrainResnetTests(unittest.TestCase):
    def test_real_shared_encoder_critic_update_and_restore(self):
        task = dict(images={'wrist_left': {}}, state_shape=[1, 23],
                    image_shape=[1, 128, 128, 3], action_shape=[6])
        obs = dict(state=np.zeros((1, 23), np.float32),
                   wrist_left=np.random.default_rng(4).integers(0, 255, (1, 128, 128, 3), dtype=np.uint8))
        row = dict(observations=obs, next_observations=obs,
                   actions=np.full(6, .01, np.float32), rewards=np.float32(1),
                   masks=np.float32(0), dones=True)
        model = dict(kind='sac', seed=43, encoder='resnet-pretrained',
                     architecture='shared-sac-v2', image_keys=['wrist_left'],
                     inputs=fit_inputs([row], 'no-dq', 'both', 1),
                     sac=dict(actor_hidden_dims=[512, 512, 512], actor_lr=1e-6,
                              critic_lr=1e-6, temperature_lr=3e-4, temperature_init=.01,
                              discount=.98, tau=.005, target_entropy=-18,
                              fixed_temperature=.01, fixed_std=.0001))
        frozen = create_agent(task, model)
        thawed = create_agent(task, dict(model, sac=dict(model['sac'], train_resnet=True)))
        # Old snapshots have the same state schema, no reinitialization needed.
        thawed = thawed.replace(state=serialization.from_bytes(
            thawed.state, serialization.to_bytes(frozen.state)))
        self.assertTrue(tree_equal(thawed.state, frozen.state))
        data = batch([row, row])
        np.testing.assert_allclose(frozen.sample_actions(data['observations'], argmax=True),
                                   thawed.sample_actions(data['observations'], argmax=True), atol=1e-6)
        for agent, should_change in ((frozen, False), (thawed, True)):
            initial = backbone_leaves(agent.state.params)
            self.assertTrue(initial)
            updated, _ = agent.update(data, networks_to_update=frozenset({'critic'}))
            final = backbone_leaves(updated.state.params)
            change = max(float(np.max(np.abs(np.asarray(final[k])-np.asarray(v))))
                         for k, v in initial.items())
            self.assertEqual(change > 0, should_change)
            for name, value in agent.state.params['modules_actor'].items():
                if name != 'encoder':
                    self.assertTrue(tree_equal(value, updated.state.params['modules_actor'][name]))
            self.assertTrue(tree_equal(agent.state.opt_states['actor'], updated.state.opt_states['actor']))
            self.assertTrue(tree_equal(agent.state.opt_states['temperature'], updated.state.opt_states['temperature']))
        print('ResNet parameters:', sum(x.size for x in backbone_leaves(frozen.state.params).values()))


if __name__ == '__main__':
    unittest.main()
