"""Closed-loop benchmark controllers solved in CasADi: the MPC, and the decomposition's networks on the same apparatus."""
import networkx as nx

from mu_F.integration.orchestrator import ApplyDecomposition
from mu_F.mpc.models import models
from mu_F.mpc.policies import CasadiPolicy
from mu_F.mpc.problems import ShrinkingHorizonOCP, SurrogateProblem


class ModelPredictiveControl:
    """Closed-loop MPC on the true system.

    Runs the decomposition's rollout pass with the shrinking-horizon OCP as its policy, so the plant
    step, constraint evaluation and saved trajectories are the rollout's own; one OCP is solved per node.

    """

    # ---- External Methods ----

    def __init__(self, cfg, graph, max_devices=1):
        self.cfg = cfg
        self.graph = graph
        self.max_devices = max_devices

    def run(self):
        """Roll the true system forward under the MPC policy and record each node's solve time."""
        problem = ShrinkingHorizonOCP(self.cfg, models[self.cfg.case_study.case_study](self.cfg))
        order = list(nx.topological_sort(self.graph))
        return ApplyDecomposition(self.cfg, self.graph, order, mode='rollout', max_devices=self.max_devices,
                                  policy=CasadiPolicy(self.cfg, problem, 'mpc')).run()


def decomposition_policy(cfg, graph):
    """The decomposition's rollout decision on the CasADi apparatus; read by the rollout's casadi backend."""
    return CasadiPolicy(cfg, SurrogateProblem(cfg, graph), 'decomposition')
