"""Diffrax-based integration of the case-study ODE dynamics."""

from typing import List

import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap
import time
import logging
from omegaconf import DictConfig, OmegaConf

from functools import partial
import diffrax
from diffrax import ODETerm, SaveAt, diffeqsolve, DirectAdjoint, RecursiveCheckpointAdjoint, ConstantStepSize
from diffrax import Tsit5

from mu_F.unit_evaluators.ode import case_studies
from mu_F.unit_evaluators.explicit_fn import path_constraints, _MONO_METHODS
from mu_F._types import typecheck, Design, State, Aux, DDParams, Uncertain


@typecheck
def unit_dynamics(design_params: Design, u: State, aux: Aux,
                  decision_dependent: DDParams, uncertainty_params: Uncertain,
                  cfg, node, graph=None):
    """
    Integrate a system of ODEs whose initial conditions are the input args.
    Design, decision-dependent and uncertainty params are passed to the field;
    redefine per case study if these assumptions do not hold.
    """
    # one (design, scenario) point: glue the per-element vectors into the field's param row
    params = jnp.concatenate([design_params, decision_dependent, aux, uncertainty_params])[None, :]  # (1, U+D+A+Z)

    # defining the dynamics; pointwise margins are read from the states, so the field's G block is not integrated
    pointwise = _pointwise(cfg)
    if cfg.case_study.eval_cost:
        field = partial(case_studies[cfg.case_study.case_study](cfg), node=node)
        term = ODETerm(_without_constraints(field, cfg) if pointwise else field)
        sizes = cfg.case_study.sizes
        pad = int(sizes.G_SIZE) + int(sizes.L_SIZE) + int(sizes.PHI_SIZE)
        u = jnp.concatenate([u, jnp.zeros(u.shape[:-1] + (pad,))], axis=-1) # Path constraints + stage cost both start at 0.
    else:
        term = ODETerm(case_studies[cfg.case_study.case_study][node])

    # defining the diffrax solver
    solver = dispatcher[cfg.model.integration.scheme]

    # defining saveat: the endpoint, or the whole stage on a grid when margins are pointwise
    saveat = SaveAt(ts=_stage_grid(cfg)) if pointwise else SaveAt(t1=True)

    # define step size controller for solver
    step_size_controller = dispatcher[cfg.model.integration.step_size_controller]

    # adjoint method (config-driven): recursive checkpointing gives the smoother
    # gradient an NLP wants; direct (default) is robust to adaptive stepping.
    adjoint = adjoint_dispatcher[cfg.model.integration.get('adjoint', 'direct')]

    try:
        start = time.time()
        sol = diffeqsolve(
        term,
        solver,
        cfg.model.integration.t0,
        cfg.model.integration.tf,
        cfg.model.integration.dt0,
        y0=u,
        args=params,
        max_steps=cfg.model.integration.max_steps,
        stepsize_controller=step_size_controller,
        saveat=saveat,
        adjoint=adjoint,
        throw=False,
    )
        out = _pointwise_margin_state(cfg, sol.ys) if pointwise else sol.ys[-1, :]

        # a failed integration returns NaN, which the sampler discards
        return jnp.where(sol.result == diffrax.RESULTS.successful, out, jnp.nan)
    except:
        try:
            if pointwise:
                return _pointwise_margin_state(cfg, diffeqsolve(
                    term, solver, cfg.model.integration.t0, cfg.model.integration.tf,
                    cfg.model.integration.dt0, y0=u, args=params,
                    max_steps=cfg.model.integration.max_steps * 500,
                    stepsize_controller=step_size_controller, saveat=saveat, adjoint=adjoint,
                ).ys)
            return diffeqsolve(
            term,
            solver,
            cfg.model.integration.t0,
            cfg.model.integration.tf,
            cfg.model.integration.dt0,
            y0=u,
            args=params,
            max_steps=cfg.model.integration.max_steps * 500,
            stepsize_controller=step_size_controller,
            saveat=saveat,
            adjoint=adjoint,
            )

        except: # case study specific splodge
            return diffeqsolve(
            term,
            solver,
            cfg.model.integration.t0,
            cfg.model.integration.tf,
            cfg.model.integration.dt0,
            y0=jnp.hstack([u.reshape(1,-1), jnp.zeros(1).reshape(1,1)]).squeeze(),
            args=params,
            max_steps=cfg.model.integration.max_steps,
            stepsize_controller=step_size_controller,
            saveat=saveat,
            adjoint=adjoint,
        ).ys[
            :, :
        ][-1,:]  # t x n_components
    finally:
        logging.info(f"Integration took {time.time() - start} seconds")

def _pointwise(cfg):
    """
    Decomposition margins as the worst constraint value over the stage; the gradient-based
    monolithic keeps the accumulated violation the field integrates.
    """
    return bool(cfg.model.get('pointwise_margins', False)) and cfg.get('method', '') not in _MONO_METHODS


def _without_constraints(field, cfg):
    """Field with its G block zeroed: the decomposition reads its margins from the saved states instead."""
    f, n_g = int(cfg.case_study.sizes.F_SIZE), int(cfg.case_study.sizes.G_SIZE)
    return lambda t, y, args: field(t, y, args).at[..., f:f + n_g].set(0.0)


def _stage_grid(cfg):
    """Uniform grid over the stage on which the pointwise margins are read."""
    t0, tf = float(cfg.model.integration.t0), float(cfg.model.integration.tf)
    return jnp.linspace(t0, tf, int(cfg.model.get('pointwise_n_save', 101)))


def _pointwise_margin_state(cfg, ys):
    """Endpoint state with its G block replaced by the margins -max_t g(x(t)) over the saved grid."""
    g = path_constraints[cfg.case_study.case_study](cfg)
    f, n_g, n_x = (int(cfg.case_study.sizes.F_SIZE), int(cfg.case_study.sizes.G_SIZE),
                   int(cfg.case_study.sizes.X_SIZE))
    g_max = jnp.max(jax.vmap(g)(ys[:, :n_x]), axis=0)                    # (G,), NaN marks a failed point
    return ys[-1, :].at[f:f + n_g].set(-g_max)


# defining the dispatcher for the dynamics

dispatcher = {
    "tsit5": Tsit5(),
    "dopri8": diffrax.Dopri8(),
    "Kvaerno5": diffrax.Kvaerno5(),
    "pid": diffrax.PIDController(rtol=1e-2, atol=1e-2),
    "constant": ConstantStepSize(),          # fixed-dt: smooth integral for the NLP
}

# adjoint methods selectable via cfg.model.integration.adjoint
adjoint_dispatcher = {
    "direct": DirectAdjoint(),
    "recursive": RecursiveCheckpointAdjoint(),
}

