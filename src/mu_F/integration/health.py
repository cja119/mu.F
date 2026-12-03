"""Health checks of a characterised node and of a rollout, with the remedy each failed check calls for."""
import logging

import numpy as np


# ---------------------------------------------------------------------------
# Node checks
# ---------------------------------------------------------------------------

def node_checks(cfg, graph, node, previous_evidence, margin_losses):
    """
    Rows (check, item, miss, text) for one characterised node: SQP convergence, feasible volume,
    input box, integration failures, margin-network fit and cost-to-go direction.
    """
    h = cfg.healing
    return (_sqp_rows(graph, node, float(h.sqp_min))
            + [_volume_row(graph, node, previous_evidence, float(h.volume_drop)),
               _box_row(graph, node, float(h.collapse_min)),
               _integration_row(cfg, graph, node, float(h.fail_max)),
               _margin_fit_row(cfg, graph, node, margin_losses, float(h.margin_outlier)),
               _direction_row(graph, node, float(h.sign_min))])


def resolve_tweaks(cfg, rows):
    """Config changes a re-solve of the node needs, keyed by dotted path."""
    missed = {r['check'] for r in rows if r['miss']}
    tweaks = {}
    if 'sqp' in missed:
        tweaks.update({'solvers.n_starts': 2 * int(cfg.solvers.n_starts), 'solvers.max_iter': 2 * int(cfg.solvers.max_iter)})
    if 'volume' in missed:
        tweaks.update({'samplers.ns.n_live': 2 * int(cfg.samplers.ns.n_live),
                       'samplers.ns.final_sample_live': 2 * int(cfg.samplers.ns.final_sample_live)})
    if 'integration' in missed:
        tweaks['model.integration.max_steps'] = 4 * int(cfg.model.integration.max_steps)
    return tweaks


def retrain_targets(rows):
    """Surrogates whose fit failed its check and is retrained from another initialisation."""
    return [r['item'] for r in rows if r['miss'] and r['check'] in ('fit', 'direction')]


def margin_loss(cfg, graph, node):
    """Pinball loss of the node's margin network on its own training data."""
    import jax
    import jax.numpy as jnp
    data, net = graph.nodes[node]['margin_training'], graph.nodes[node]['margin_surrogate']
    X, y = np.asarray(data.X, dtype=float), np.asarray(data.y, dtype=float).reshape(-1)
    pred = np.concatenate([np.asarray(jax.vmap(net)(jnp.asarray(X[i:i + 20000]))).reshape(-1)
                           for i in range(0, len(X), 20000)])
    tau, r = float(cfg.surrogate.margin_tau), y - pred
    return float(np.mean(np.maximum(tau * r, (tau - 1.0) * r)))


def node_evidence(graph, node):
    """Evidence of the node's characterised feasible set, from the DEUS log-evidence estimate."""
    return float(np.exp(graph.nodes[node]['log_evidence']['mean']))


def report(rows, title):
    """Log the rows and append them to health.md in the run directory."""
    text = f'## {title}\n' + '\n'.join(f"{'MISS' if r['miss'] else ' ok '}  {r['check']:12s} {r['item']:8s} {r['text']}"
                                        for r in rows)
    logging.info('HEALTH\n' + text)
    with open('health.md', 'a') as f:
        f.write(text + '\n\n')


def misses(rows):
    """Number of failed checks."""
    return sum(r['miss'] for r in rows)


def widen_box(cfg, graph, node):
    """Open each collapsed dimension of the node's input box to the configured floor around its centre."""
    pred = next(iter(graph.predecessors(node)))
    lo, hi = _box(graph, node)
    floor = max(float(cfg.samplers.get('vol_floor', 0.0)), float(cfg.healing.collapse_min))
    mid, half = 0.5 * (hi + lo), np.maximum(0.5 * (hi - lo), floor * np.abs(0.5 * (hi + lo)))
    new_lo = np.maximum(mid - half, 0.0) if cfg.samplers.get('nonnegative', False) else mid - half
    graph.edges[(pred, node)]['input_data_bounds'] = [new_lo.reshape(1, -1), (mid + half).reshape(1, -1)]


# ---------------------------------------------------------------------------
# Rollout checks
# ---------------------------------------------------------------------------

def rollout_outside(graph, rollout):
    """Per node, the rollout state wherever it left the node's input box: {node: state}."""
    states, outside = rollout['states'][0], {}
    for node in graph.nodes:
        if graph.in_degree(node) == 0 or node >= len(states):
            continue
        lo, hi = _box(graph, node)
        if np.any((states[node] < lo) | (states[node] > hi)):
            outside[node] = states[node]
    return outside


# ---------------------------------------------------------------------------
# Private
# ---------------------------------------------------------------------------

def _row(check, item, miss, text):
    """One report line."""
    return dict(check=check, item=item, miss=bool(miss), text=text)


def _box(graph, node):
    """The node's input box as flat (lo, hi), or None at a root."""
    if graph.in_degree(node) == 0:
        return None
    pred = next(iter(graph.predecessors(node)))
    return [np.ravel(np.asarray(b, dtype=float)) for b in graph.edges[(pred, node)]['input_data_bounds']]


def _sqp_rows(graph, node, sqp_min):
    """Converged share of each SQP evaluator's solves at the node."""
    from mu_F.integration.utils import _sqp_evaluators_for_node
    rows = []
    for label, ev in _sqp_evaluators_for_node(graph, node):
        rate = ev.n_sqp_converged / max(ev.n_sqp_calls, 1)
        rows.append(_row('sqp', label, ev.n_sqp_calls and rate < sqp_min, f'{100 * rate:.1f}% of {ev.n_sqp_calls} converged'))
    return rows


def _volume_row(graph, node, previous_evidence, volume_drop):
    """Evidence of the node's feasible set against the previous node's."""
    evidence = node_evidence(graph, node)
    ratio = evidence / previous_evidence if previous_evidence else None
    return _row('volume', 'DS', ratio is not None and ratio < volume_drop,
                f'evidence {evidence:.3g}' + (f' ({ratio:.2f}x previous node)' if ratio else ''))


def _box_row(graph, node, collapse_min):
    """Input-box dimensions thinner than collapse_min of their magnitude."""
    box = _box(graph, node)
    if box is None:
        return _row('box', 'inputs', False, 'root node')
    lo, hi = box
    thin = np.where((hi - lo) < collapse_min * np.abs(0.5 * (hi + lo)))[0].tolist()
    return _row('box', 'inputs', thin, f'collapsed in dimensions {thin}' if thin else 'no collapsed dimension')


def _integration_row(cfg, graph, node, fail_max):
    """Share of the node's sampled points lost to failed integrations, unconverged solves aside."""
    from mu_F.integration.utils import _sqp_evaluators_for_node
    non_finite, total = graph.nodes[node].get('non_finite_rows', (0, 1))
    discarded = (sum(ev.n_sqp_calls - ev.n_sqp_converged for _, ev in _sqp_evaluators_for_node(graph, node))
                 if cfg.solvers.get('discard_unconverged', False) else 0)
    rate = max(non_finite - discarded, 0) / max(total, 1)
    return _row('integration', 'model', rate > fail_max, f'{100 * rate:.2f}% of {total} points failed')


def _margin_fit_row(cfg, graph, node, margin_losses, margin_outlier):
    """Margin-network loss against the median of the nodes characterised so far."""
    loss = margin_loss(cfg, graph, node)
    median = float(np.median(margin_losses)) if len(margin_losses) >= 3 else None
    return _row('fit', 'margin', median is not None and loss > margin_outlier * median,
                f'pinball loss {loss:.4g}' + (f' ({loss / median:.2f}x median of earlier nodes)' if median else ''))


def _direction_row(graph, node, sign_min):
    """Share of training neighbourhoods where the cost-to-go's slope in the control has the data's sign."""
    import jax
    import jax.numpy as jnp
    data, net = graph.nodes[node]['ctg_func_training'], graph.nodes[node]['ctg_surrogate']
    y = np.asarray(data.y, dtype=float).reshape(-1)
    X = np.asarray(data.X, dtype=float).reshape(len(y), -1)
    pred = np.asarray(jax.vmap(net)(jnp.asarray(X))).reshape(-1)
    hits = []
    for idx in _neighbourhoods(X):
        slope, se = _control_slope(X[idx], y[idx])
        if abs(slope) > 2 * se:
            hits.append(np.sign(_control_slope(X[idx], pred[idx])[0]) == np.sign(slope))
    agree = float(np.mean(hits)) if hits else 1.0
    return _row('direction', 'ctg', agree < sign_min, f'control-slope sign agreement {agree:.2f}')


def _neighbourhoods(X, n_states=200, k=300, seed=0):
    """Indices of the k nearest training points in the non-control inputs around random training states."""
    Z = X[:, 1:] / np.maximum(X[:, 1:].std(0), 1e-12)
    centres = np.random.default_rng(seed).choice(len(X), min(n_states, len(X)), replace=False)
    return [np.argsort(((Z - Z[c]) ** 2).sum(1))[:k] for c in centres]


def _control_slope(X, y):
    """Coefficient on the control (first input) of a linear fit in all inputs, with its standard error."""
    A = np.column_stack([np.ones(len(X)), X])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    s2 = ((y - A @ c) ** 2).sum() / max(len(y) - A.shape[1], 1)
    return c[1], float(np.sqrt(s2 * np.linalg.pinv(A.T @ A)[1, 1]))
