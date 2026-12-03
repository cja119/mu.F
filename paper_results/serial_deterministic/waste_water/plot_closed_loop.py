""" 3x2 comparison of the closed-loop MPC and decomposition runs on the JAX plant, one figure per trajectory and alpha."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
METHODS = [('mpc', 'MPC'), ('decomposition', 'Decomposition')]
ALPHAS = ['050', '075', '100']
# influent scenario of each trajectory: (day_offset, c_in)
TRAJECTORIES = {'trajectory_1': (0, 55.0), 'trajectory_2': (30, 95.0)}


def apply_style(mode='whole_page'):
    """rcParams; returns the figure width for the mode."""
    base, fig_w = (8, 3.46) if mode == 'single_column' else (10, 6.50)
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': base, 'axes.labelsize': base, 'xtick.labelsize': base - 1, 'ytick.labelsize': base - 1,
        'axes.titlesize': base, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
    return fig_w


# ---------------------------------------------------------------------------
# Closed-loop series
# ---------------------------------------------------------------------------

def load_cfg(trajectory, alpha):
    """The waste-water config the closed-loop runs used, with the trajectory's influent and the run's alpha."""
    from hydra import initialize_config_dir, compose
    day_offset, c_in = TRAJECTORIES[trajectory]
    with initialize_config_dir(config_dir=os.path.join(ROOT, 'src', 'mu_F', 'config'), version_base=None):
        return compose('integrator', overrides=['case_study=waste_water', 'model=waste_water', f'aux_override=[{alpha}]',
                                                f'model.day_offset={day_offset}', f'model.c_in={c_in}'])


def series(cfg, run_dir):
    """Daily series of one closed-loop run, with COD and pH backed out of the plant's pointwise margins."""
    r = np.load(os.path.join(run_dir, 'rollout_trajectories_iterate_0.npz'))
    states, d, cost, margin = r['states'][0], r['decisions'][0, :, 0], r['costs'][0], r['constraints'][0]   # margin (n, 5)
    m = cfg.model
    days = np.arange(len(d) + 1)
    return dict(days=days, d=np.append(d, d[-1]),
                cod=np.append(float(m.cod_max) * (1.0 - margin[:, 0]), np.nan),           # worst COD each day
                ph=np.append(float(m.ph_min) * (1.0 + margin[:, 3]), np.nan),             # lowest pH each day
                s2=states[:, 4], x2=states[:, 1], state_days=days[:-1],
                ch4=np.concatenate([[0.0], -float(m.q_m_ref) * np.cumsum(cost)]))


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def draw(ax, style, data, key):
    """One run on one panel: D and the daily worst COD and pH as held steps, states at the day starts."""
    if key in ('d', 'cod', 'ph'):
        ax.step(data['days'], data[key], where='post', **style)
    elif key == 'ch4':
        ax.plot(data['days'], data['ch4'], **style)
    else:
        ax.plot(data['state_days'], data[key], **style)


def figure(trajectory, tag):
    """Build the 3x2 figure of the methods run so far for one trajectory and alpha, saved beside the runs."""
    cfg = load_cfg(trajectory, int(tag) / 100)
    m = cfg.model
    styles = [dict(color='black', ls='-', lw=1.0), dict(color='black', ls='--', lw=1.0)]
    runs = [(label, style, os.path.join(HERE, trajectory, method, f'alpha{tag}'))
            for (method, label), style in zip(METHODS, styles)]
    runs = [(label, style, d) for label, style, d in runs if os.path.exists(os.path.join(d, 'rollout_trajectories_iterate_0.npz'))]
    solutions = [series(cfg, d) for _, _, d in runs]

    fig = plt.figure(figsize=(apply_style('whole_page'), 3.70))
    box_w, box_h, col_x, row_y = 0.215, 0.375, [0.085, 0.415, 0.755], [0.555, 0.115]

    # (label, col, row, key, ylabel, limits)
    panels = [
        ('a', 0, 0, 'd',   r'Dilution rate $D$ (d$^{-1}$)',     []),
        ('b', 1, 0, 'cod', r'Daily max COD (g L$^{-1}$)',        [float(m.cod_max)]),
        ('c', 2, 0, 'ph',  r'Daily min pH (--)',                 [float(m.ph_min)]),
        ('d', 0, 1, 's2',  r'VFA $S_2$ (mmol L$^{-1}$)',         []),
        ('e', 1, 1, 'x2',  r'Methanogens $X_2$ (g L$^{-1}$)',    []),
        ('f', 2, 1, 'ch4', r'Cumulative CH$_4$ (mmol L$^{-1}$)', []),
    ]
    for lab, ci, ri, key, ylab, limits in panels:
        ax = fig.add_axes([col_x[ci], row_y[ri], box_w, box_h])
        for hl in limits:
            ax.axhline(hl, ls='-.', color='0.35', lw=0.5)
        for data, (_, style, _) in zip(solutions, runs):
            draw(ax, style, data, key)
        ax.set_ylabel(ylab)
        ax.margins(x=0.02)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.30 * (hi - lo))
        ax.text(0.04, 0.93, f'({lab})', transform=ax.transAxes, va='top', fontsize=8)
        if ri == 1:
            ax.set_xlabel('Time (days)')
        else:
            ax.set_xticklabels([])

    handles = [Line2D([0], [0], label=label, **style) for label, style, _ in runs]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.53, 0.99),
               fontsize=7, handlelength=2.4, columnspacing=1.4)

    path = os.path.join(HERE, trajectory, f'ww_{"_vs_".join(l.lower() for l, _, _ in runs)}_alpha{tag}_pse')
    fig.savefig(path + '.png', dpi=600, bbox_inches='tight')
    fig.savefig(path + '.pdf', bbox_inches='tight')


if __name__ == '__main__':
    trajectory = sys.argv[1]
    for tag in (sys.argv[2:] or ALPHAS):
        figure(trajectory, tag)
