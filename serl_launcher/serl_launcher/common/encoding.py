from typing import Dict, Iterable, Optional, Tuple

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
from einops import rearrange, repeat


class EncodingWrapper(nn.Module):
    """
    Encodes observations into a single flat encoding, adding additional
    functionality for adding proprioception and stopping the gradient.

    Args:
        encoder: The encoder network.
        use_proprio: Whether to concatenate proprioception (after encoding).
    """

    encoder: nn.Module
    use_proprio: bool
    proprio_latent_dim: int = 64
    enable_stacking: bool = False
    image_keys: Iterable[str] = ("image",)
    proprio_mean: Optional[Tuple[float, ...]] = None
    proprio_scale: Optional[Tuple[float, ...]] = None
    framewise_history: bool = False

    @nn.compact
    def __call__(
        self,
        observations: Dict[str, jnp.ndarray],
        train=False,
        stop_gradient=False,
        is_encoded=False,
    ) -> jnp.ndarray:
        # encode images with encoder
        encoded = []
        for image_key in self.image_keys:
            image = observations[image_key]
            if self.framewise_history and not is_encoded:
                # Share the RGB encoder over time; keep pretrained 3-channel kernels.
                if image.ndim == 5:
                    batch, history = image.shape[:2]
                    frames = image.reshape((batch * history,) + image.shape[2:])
                    value = self.encoder[image_key](frames, train=train, encode=True)
                    value = value.reshape(batch, -1)
                elif image.ndim == 4:
                    value = self.encoder[image_key](image, train=train, encode=True).reshape(-1)
                else:
                    raise ValueError('Framewise history requires THWC or BTHWC images')
                encoded.append(jax.lax.stop_gradient(value) if stop_gradient else value)
                continue
            if not is_encoded:
                if self.enable_stacking:
                    # Combine stacking and channels into a single dimension
                    if len(image.shape) == 4:
                        image = rearrange(image, "T H W C -> H W (T C)")
                    if len(image.shape) == 5:
                        image = rearrange(image, "B T H W C -> B H W (T C)")

            image = self.encoder[image_key](image, train=train, encode=not is_encoded)

            if stop_gradient:
                image = jax.lax.stop_gradient(image)

            encoded.append(image)

        encoded = jnp.concatenate(encoded, axis=-1)

        if self.use_proprio:
            # project state to embeddings as well
            state = observations["state"]
            if self.proprio_mean is not None:
                from serl_launcher.utils.proprioception import scaled_features
                state = scaled_features(state, self.proprio_mean, self.proprio_scale, jnp)
            if self.enable_stacking:
                # Combine stacking and channels into a single dimension
                if len(state.shape) == 2:
                    state = rearrange(state, "T C -> (T C)")
                    encoded = encoded.reshape(-1)
                if len(state.shape) == 3:
                    state = rearrange(state, "B T C -> B (T C)")
            state = nn.Dense(
                self.proprio_latent_dim, kernel_init=nn.initializers.xavier_uniform()
            )(state)
            state = nn.LayerNorm()(state)
            state = nn.tanh(state)
            encoded = jnp.concatenate([encoded, state], axis=-1)

        return encoded
