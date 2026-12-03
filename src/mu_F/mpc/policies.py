"""Timed rollout policy: solves a CasadiProblem at each node and records every solve for the benchmark."""
import json
import logging

import numpy as np

from mu_F.samplers.utils import evaluation_aux_values, resolve_aux_override


class CasadiPolicy:
    """Rollout policy over a per-node CasADi problem.

    Called by ApplyDecomposition._rollout with the node and its true state; solves the problem, keeps
    each solve's status and solver wall time, and writes them once the rollout has finished.

    """

    # ---- External Methods ----

    def __init__(self, cfg, problem, name):
        self.cfg = cfg
        self.problem = problem
        self.name = name
        self.solves = []

    def __call__(self, node, state):
        """Decision for the node from its true state, shaped (1, n_design) for the rollout."""
        x = np.asarray(state, dtype=float).reshape(-1)
        controls, status, wall = self.problem.solve(int(node), x, self._aux(node))
        self.solves.append({'node': int(node), 'status': status, 'wall_time': wall})
        logging.info(f"{self.name} node {node}: {status} in {wall:.3f} s, applying u = {np.round(controls, 4).tolist()}")
        return np.asarray(controls, dtype=float).reshape(1, -1)

    def report(self):
        """Log and save the accumulated solve time and every solve's status."""
        total = float(sum(s['wall_time'] for s in self.solves))
        logging.info(f"{self.name} total solve time {total:.2f} s over {len(self.solves)} solves")
        with open(f'{self.name}_timing.json', 'w') as f:
            json.dump({'total_wall_time': total, 'solves': self.solves}, f, indent=2)

    # ---- Private Methods ----

    def _aux(self, node):
        """The aux the rollout applies at this node: aux_override, else its evaluation value."""
        aux = resolve_aux_override(self.cfg)
        return np.asarray(aux if aux is not None else evaluation_aux_values(self.cfg, node), dtype=float).reshape(-1)
