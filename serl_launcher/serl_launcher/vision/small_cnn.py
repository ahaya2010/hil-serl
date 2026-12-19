"""Trainable spatial encoder for small objects in calibrated 128px views."""

import flax.linen as nn
import jax.numpy as jnp


class SmallSpatialEncoder(nn.Module):
    """Retain a 16x16 feature grid before the learned projection."""

    @nn.compact
    def __call__(self, image, train=False, encode=True):
        if not encode:
            raise ValueError('SmallSpatialEncoder expects RGB pixels')
        x = image.astype(jnp.float32) / 255. - .5
        for features, kernel in ((16, 5), (32, 3), (32, 3)):
            x = nn.Conv(features, (kernel, kernel), strides=(2, 2), padding='SAME')(x)
            x = nn.relu(x)
        x = x.reshape((*x.shape[:-3], -1))
        x = nn.Dense(256)(x)
        return nn.tanh(nn.LayerNorm()(x))
