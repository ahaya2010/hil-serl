"""Synthetic-only numerical smoke test for the upstream classifier adapter."""
import tempfile
import unittest
from pathlib import Path
import numpy as np


class VisualModelTest(unittest.TestCase):
    def test_head_learns_and_snapshot_restores(self):
        from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
        configure_tensorflow_cpu()
        import jax
        import jax.numpy as jnp
        import optax
        from serl_launcher.networks.reward_classifier import create_classifier
        from serl_launcher.utils.offline_training import save_snapshot,restore_snapshot,tree_equal,parameter_delta,json_value
        import json
        images=np.random.default_rng(4).integers(0,256,(2,1,128,128,3),dtype=np.uint8)
        obs={'scene':images,'wrist_left':images[:, :, ::-1].copy()}
        state=create_classifier(jax.random.PRNGKey(1),{k:v[0] for k,v in obs.items()},list(obs))
        initial=state.params
        @jax.jit
        def step(state):
            def loss(params):
                logits=state.apply_fn({'params':params},obs,train=True,rngs={'dropout':jax.random.PRNGKey(2)}).reshape(-1)
                return optax.sigmoid_binary_cross_entropy(logits,jnp.array([0.,1.])).mean()
            value,grad=jax.value_and_grad(loss)(state.params)
            return state.apply_gradients(grads=grad),value
        state,loss=step(state)
        self.assertTrue(np.isfinite(float(loss)))
        self.assertGreater(parameter_delta(initial,state.params),0)
        before=initial['encoder_def']['encoder_scene']['pretrained_encoder']
        after=state.params['encoder_def']['encoder_scene']['pretrained_encoder']
        self.assertEqual(parameter_delta(before,after),0)
        self.assertGreater(parameter_delta(initial['encoder_def'],state.params['encoder_def']),0)
        json.dumps(json_value({'scalar':loss,'nested':state.params['Dense_1']}))
        with tempfile.TemporaryDirectory() as d:
            path=save_snapshot(Path(d),state,{'synthetic_test_only':True})
            restored,_=restore_snapshot(path,state)
            self.assertTrue(tree_equal(restored,state))

if __name__=='__main__':unittest.main()
