"""Box outer approximation of sampled data for the samplers."""
import jax.numpy as jnp


def calculate_box_outer_approximation(data, config, ndim=3):
    """
    Box outer approximation of the given data, padded by
    config.samplers.vol_scale relative to the data range, with a floor of
    config.samplers.vol_floor relative to the data magnitude, and held at
    zero from below when config.samplers.nonnegative is set.
    """

    if ndim == 3:
        # reshape data to account for the uncertainty parameters
        if data.ndim < 3:
            data = jnp.expand_dims(data, axis=-1)
        data = jnp.vstack([data[:,i,:].reshape(data.shape[0], data.shape[2]) for i in range(data.shape[1])])

    data_range = jnp.max(data, axis=0) - jnp.min(data, axis=0)

    # increment/decrement applied to each face of the box; the floor keeps near-constant dimensions open
    delta = jnp.maximum(config.samplers.vol_scale / 2 * data_range,
                        config.samplers.get('vol_floor', 0.0) * jnp.mean(jnp.abs(data), axis=0))

    min_value = jnp.min(data - delta, axis=0)
    max_value = jnp.max(data + delta, axis=0)
    if config.samplers.get('nonnegative', False):
        min_value = jnp.maximum(min_value, 0.0)

    return [min_value.reshape(1,-1), max_value.reshape(1,-1)]
