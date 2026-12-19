"""NLL must match squashed policy training, not a direction or success metric."""
import unittest
import distrax
import jax.numpy as jnp
import numpy as np
from luoshi_env.policy_likelihood import action_nll


class PolicyLikelihoodTests(unittest.TestCase):
    def test_matches_change_of_variables_and_sums_axes(self):
        scale=jnp.array([.1,.2]);actions=jnp.array([[.01,-.03],[.02,.04]])
        gaussian=distrax.MultivariateNormalDiag(jnp.zeros(2),scale)
        dist=distrax.Transformed(gaussian,distrax.Block(distrax.Tanh(),ndims=1))
        expected=-gaussian.log_prob(jnp.arctanh(actions))+jnp.log1p(-actions**2).sum(-1)
        actual=action_nll(dist,actions)
        np.testing.assert_allclose(actual,expected,atol=1e-6)
        self.assertEqual(actual.shape,(2,))
        self.assertLess(float(actual[0]),0.)

    def test_exact_boundaries_remain_finite(self):
        dist=distrax.Transformed(distrax.MultivariateNormalDiag(jnp.zeros(2),jnp.ones(2)),
                                distrax.Block(distrax.Tanh(),ndims=1))
        result=action_nll(dist,jnp.array([[1.,-1.]]))
        self.assertTrue(np.isfinite(np.asarray(result)).all())


if __name__=='__main__':
    unittest.main()
