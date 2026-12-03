"""Per-node control problems in CasADi, solved by IPOPT: the MPC's physical horizon or the decomposition's learned tail."""
import time
from abc import ABC, abstractmethod

import casadi as ca
import numpy as np
from omegaconf import OmegaConf

from mu_F.mpc.networks import casadi_regressor


class CasadiProblem(ABC):
    """Interface of the problem a CasadiPolicy solves at each node.

    Implementations build their NLPs from the hydra config (and the graph), outside the timed region,
    and report the controls to apply with IPOPT's status and the solver wall time; opts is the solver
    block, cfg.solvers unless given.

    """

    # ---- External Methods ----

    def __init__(self, cfg, opts=None):
        self.cfg = cfg
        self.opts = cfg.solvers if opts is None else opts
        self.ipopt = {'ipopt': OmegaConf.to_container(self.opts.ipopt), 'print_time': False}

    # ---- Base Methods ----

    @abstractmethod
    def solve(self, node, x, a):
        """(controls (n_u,), solver status, solver wall time) at the node from state x and aux a."""


class ShrinkingHorizonOCP(CasadiProblem):
    """MPC: optimal control from the node to the end of the horizon on the case study's CasADi model.

    Each stage is one CVODES integration whose states on a grid enforce the path constraints pointwise;
    stages are tied by multiple-shooting defects. One NLP is built per remaining horizon length and
    cached, and each solve is warm-started from the previous solution shifted by one stage.

    """

    # ---- External Methods ----

    def __init__(self, cfg, model, opts=None):
        super().__init__(cfg, opts)
        self.model = model
        self.n_stages = int(cfg.case_study.num_nodes)
        # [lo, hi] per control, whether or not make_markov has expanded the bounds per node
        self.u_bounds = np.asarray(OmegaConf.to_container(cfg.case_study.KS_bounds.design_args[0]), dtype=float).reshape(-1, 2)
        self.x_bounds = np.asarray(OmegaConf.to_container(cfg.case_study.edge_clip, resolve=True), dtype=float)   # (n_x, 2)
        self.stage = self._stage_integrator(model, int(self.opts.n_grid), OmegaConf.to_container(self.opts.integrator))
        self.solvers, self.lbg, self.ubg = {}, {}, {}
        self.guess = None

    def solve(self, node, x, a):
        """First-stage controls of the OCP from the node to the end."""
        n = self.n_stages - node
        solver = self._solver(n)
        x0 = np.asarray(x, dtype=float)[:self.model.n_x]
        p = np.concatenate([x0, a, *[self.model.disturbance(k) for k in range(node, self.n_stages)]])
        lbw, ubw = self._variable_bounds(n)
        w0 = self._warm_start(n, x0, a, node)

        start = time.perf_counter()
        sol = solver(x0=w0, p=p, lbx=lbw, ubx=ubw, lbg=self.lbg[n], ubg=self.ubg[n])
        wall = time.perf_counter() - start

        self.guess = self._split(np.asarray(sol['x']).reshape(-1), n)
        return self.guess[0][:, 0], solver.stats()['return_status'], wall

    def roll_forward(self, U, x0, a, first_stage):
        """States (n_x, n) at the end of each stage under the controls U (n_u, n), from x0."""
        states, x = [], np.asarray(x0, dtype=float)
        for k in range(U.shape[1]):
            p = np.concatenate([U[:, k], a, self.model.disturbance(first_stage + k)])
            x = np.asarray(self.stage(x0=x, p=p)['xf'])[:, -1]
            states.append(x)
        return np.asarray(states).T

    # ---- Private Methods ----

    @staticmethod
    def _stage_integrator(model, n_grid, cvodes_opts):
        """CVODES over one stage, returning the states on n_grid points and the accumulated reward."""
        x, u = ca.SX.sym('x', model.n_x), ca.SX.sym('u', model.n_u)
        a, w = ca.SX.sym('a', model.n_a), ca.SX.sym('w', model.n_w)
        dae = {'x': x, 'p': ca.vertcat(u, a, w), 'ode': model.rhs(x, u, a, w), 'quad': model.reward(x)}
        grid = np.linspace(0.0, 1.0, n_grid + 1)[1:]
        return ca.integrator('stage', 'cvodes', dae, 0.0, grid, cvodes_opts)

    def _solver(self, n):
        """IPOPT for an n-stage horizon, built once: controls U, shooting states X, parameters [x0, a, disturbances]."""
        if n in self.solvers:
            return self.solvers[n]
        m = self.model

        U, X = ca.MX.sym('U', m.n_u, n), ca.MX.sym('X', m.n_x, n - 1)
        x0, a, W = ca.MX.sym('x0', m.n_x), ca.MX.sym('a', m.n_a), ca.MX.sym('W', m.n_w, n)
        g_grid = m.g.map(int(self.opts.n_grid))

        cost, path, defects = 0, [], []
        for k in range(n):
            out = self.stage(x0=x0 if k == 0 else X[:, k - 1], p=ca.vertcat(U[:, k], a, W[:, k]))
            cost += out['qf'][-1]
            path.append(ca.vec(g_grid(out['xf'])))
            if k < n - 1:
                defects.append(out['xf'][:, -1] - X[:, k])

        g = ca.vertcat(*path, *defects)
        nlp = {'x': ca.vertcat(ca.vec(U), ca.vec(X)), 'p': ca.vertcat(x0, a, ca.vec(W)), 'f': cost, 'g': g}
        self.solvers[n] = ca.nlpsol(f'mpc_{n}', 'ipopt', nlp, self.ipopt)

        # path constraints g <= 0, defects == 0
        n_path = sum(int(p.shape[0]) for p in path)
        self.lbg[n] = np.concatenate([-np.inf * np.ones(n_path), np.zeros(g.shape[0] - n_path)])
        self.ubg[n] = np.zeros(g.shape[0])
        return self.solvers[n]

    def _split(self, w, n):
        """Decision vector into controls (n_u, n) and shooting states (n_x, n - 1), both column-major as in the NLP."""
        m = self.model
        return w[:m.n_u * n].reshape(n, m.n_u).T, w[m.n_u * n:].reshape(n - 1, m.n_x).T

    def _variable_bounds(self, n):
        """Control box from the case study, shooting states held inside the physical limits."""
        lb = np.concatenate([np.tile(self.u_bounds[:, 0], n), np.tile(self.x_bounds[:, 0], n - 1)])
        ub = np.concatenate([np.tile(self.u_bounds[:, 1], n), np.tile(self.x_bounds[:, 1], n - 1)])
        return lb, ub

    def _warm_start(self, n, x0, a, first_stage):
        """Previous solution shifted by one stage, else a constant control rolled forward for the shooting states."""
        if self.guess is not None and self.guess[0].shape[1] == n + 1:
            U, X = self.guess[0][:, 1:], self.guess[1][:, 1:]
        else:
            U = np.full((self.model.n_u, n), float(self.opts.initial_u))
            X = self.roll_forward(U, x0, a, first_stage)[:, :-1]
        return np.concatenate([U.T.reshape(-1), X.T.reshape(-1)])


class SurrogateProblem(CasadiProblem):
    """Decomposition: the node's trained networks rebuilt in CasADi, standing in for the rest of the horizon.

    Mirrors the JAX rollout's warm-started solve: the most-feasible control under the margin gate, then
    the cost-to-go minimum under the gate from the best Sobol-screened starts plus that control, keeping
    the most-feasible control if no start ends viable.

    """

    # ---- External Methods ----

    def __init__(self, cfg, graph):
        super().__init__(cfg)
        self.graph = graph
        self.n_starts = int(self._knob('n_starts'))
        self.n_sobol = int(self._knob('n_sobol_screen'))
        self.penalty = float(self._knob('screen_penalty', 1000.0))
        self.problems = {}

    def solve(self, node, x, a):
        """Best viable cost-to-go minimum under the gate over the screened starts and the most-feasible control."""
        pb = self._problem(node)
        p = np.concatenate([x[:pb['n_in']], a])                              # a root node takes no inputs
        bounds = dict(lbx=pb['lbu'], ubx=pb['ubu'])

        start = time.perf_counter()
        margin, score = (np.asarray(f(pb['pool'].T, p)).reshape(-1) for f in (pb['margin_pool'], pb['score_pool']))
        u_gate = np.asarray(pb['gate'](x0=pb['pool'][margin.argmax()], p=p, **bounds)['x']).reshape(-1)
        starts = [pb['pool'][i] for i in np.argsort(score)[:self.n_starts - 1]] + [u_gate]
        best, status = None, 'no viable start'
        for u0 in starts:
            sol = pb['ctg'](x0=u0, p=p, lbg=0.0, ubg=np.inf, **bounds)
            if pb['ctg'].stats()['success'] and (best is None or float(sol['f']) < best[1]):
                best, status = (np.asarray(sol['x']).reshape(-1), float(sol['f'])), pb['ctg'].stats()['return_status']
        wall = time.perf_counter() - start

        return (best[0] if best is not None else u_gate), status, wall

    # ---- Private Methods ----

    def _knob(self, name, default=None):
        """Rollout solver setting as the JAX rollout resolves it: solvers.current_cost.<name>, then solvers.<name>."""
        s = self.cfg.solvers
        sub = s.get('current_cost', None) or {}
        return sub.get(name, s.get(name, default))

    def _problem(self, node):
        """The node's NLPs and screening pool over its control box, built once; parameters are [state, aux]."""
        if node in self.problems:
            return self.problems[node]
        from mu_F.constraints.evaluators.base import precompute_sobol_pool
        nd = self.graph.nodes[node]
        n_u, n_in, n_a = int(nd['n_design_args']), int(nd['n_input_args']), int(self.graph.graph['n_aux_args'])
        bounds = np.asarray(nd['KS_bounds'], dtype=float).reshape(-1, 2)

        u, p = ca.SX.sym('u', n_u), ca.SX.sym('p', n_in + n_a)
        z = ca.vertcat(u, p)                                                 # [design | inputs | aux]
        b = float(np.ravel(np.asarray(nd['margin_backoff']))[0])
        margin = float(nd['margin_scale']) * ca.sinh(casadi_regressor(nd['margin_surrogate_serialised'], f'margin_{node}')(z) - b)
        ctg = casadi_regressor(nd['ctg_surrogate_serialised'], f'ctg_{node}')(z)
        score = ctg + self.penalty * ca.fmax(0.0, -margin)                   # the JAX screener's L1 merit

        self.problems[node] = {
            'gate': ca.nlpsol(f'gate_{node}', 'ipopt', {'x': u, 'p': p, 'f': -margin}, self.ipopt),
            'ctg': ca.nlpsol(f'ctg_{node}', 'ipopt', {'x': u, 'p': p, 'f': ctg, 'g': margin}, self.ipopt),
            'margin_pool': ca.Function(f'margin_pool_{node}', [u, p], [margin]).map(self.n_sobol),
            'score_pool': ca.Function(f'score_pool_{node}', [u, p], [score]).map(self.n_sobol),
            'pool': np.asarray(precompute_sobol_pool([bounds[:, 0], bounds[:, 1]], n_u, self.n_sobol)).reshape(self.n_sobol, n_u),
            'lbu': bounds[:, 0], 'ubu': bounds[:, 1], 'n_in': n_in,
        }
        return self.problems[node]
