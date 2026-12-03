"""Trained surrogate networks rebuilt as CasADi Functions from their serialised form."""
import casadi as ca
import numpy as np
from flax.serialization import msgpack_restore

from mu_F.surrogate.nn_utils import SOFTMIN_BETA

_ACTIVATIONS = {'tanh': ca.tanh, 'relu': lambda x: ca.fmax(x, 0), 'identity': lambda x: x,
                'sigmoid': lambda x: 1 / (1 + ca.exp(-x)), 'gelu': lambda x: 0.5 * x * (1 + ca.erf(x / np.sqrt(2)))}


def casadi_regressor(serialised, name):
    """
    The regressor build_ann rebuilds, as a CasADi Function z -> y: standardise, dense layers,
    soft-min over the read-outs, de-standardise.
    """
    layers = msgpack_restore(serialised['serialized_params'])['params']
    n_layers = len(layers)
    x_in, y_out = serialised['standardisation_metrics_input'], serialised['standardisation_metrics_output']
    afs = _layer_activations(serialised['activation_function'], len(serialised['hidden_units']),
                             serialised.get('output_activation', 'identity'))

    z = ca.SX.sym('z', int(np.asarray(layers['layers_0']['kernel']).shape[0]))
    h = (z - np.asarray(x_in.mean).reshape(-1)) / np.asarray(x_in.std).reshape(-1)
    for i in range(n_layers - 1):
        h = afs[i](_dense(layers[f'layers_{i}'], h))
    h = _soft_min_read_outs(_dense(layers[f'layers_{n_layers - 1}'], h),
                            int(serialised['output_units']), int(serialised.get('read_outs', 1)))
    y = afs[-1](h) * np.asarray(y_out.std).reshape(-1) + np.asarray(y_out.mean).reshape(-1)
    return ca.Function(name, [z], [y])


def _dense(layer, h):
    """One flax Dense layer, kernel (in, out)."""
    return ca.mtimes(np.asarray(layer['kernel']).T, h) + np.asarray(layer['bias']).reshape(-1)


def _soft_min_read_outs(h, n_out, read_outs):
    """Combine each output's read-outs by the network's sharp soft-min, as NeuralNetworkEstimator does."""
    if read_outs == 1:
        return h
    blocks = [h[j * read_outs:(j + 1) * read_outs] for j in range(n_out)]
    return ca.vertcat(*[-ca.logsumexp(-SOFTMIN_BETA * b) / SOFTMIN_BETA for b in blocks])


def _layer_activations(hidden, n_hidden, output):
    """Per-layer activations: the hidden list (or one name broadcast), then the output activation."""
    names = [hidden] * n_hidden if isinstance(hidden, str) else list(hidden)
    return [_ACTIVATIONS[str(a)] for a in names] + [_ACTIVATIONS[str(output)]]
