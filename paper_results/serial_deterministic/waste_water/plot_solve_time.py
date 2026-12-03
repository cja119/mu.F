"""log-scale plot of the per-node closed-loop solve time of the decomposition and the MPC, with error bars over the runs."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_closed_loop import HERE, ALPHAS, apply_style

# (method, legend label, marker style)
METHODS = [('decomposition', 'Decomposition', dict(marker='o', mfc='black', ls='-')),
           ('mpc', 'MPC', dict(marker='s', mfc='white', ls='--')),
           ('mpc_h5', 'MPC (5-node horizon)', dict(marker='^', mfc='white', ls=':'))]


def solve_times(trajectories, method):
    """Solver wall time in ms of every node in every run of the method, (n_runs, n_nodes)."""
    runs = []
    for trajectory in trajectories:
        for tag in ALPHAS:
            # the receding-horizon runs reuse the MPC policy, so they write mpc_timing.json
            name = 'mpc' if method.startswith('mpc') else method
            with open(os.path.join(HERE, trajectory, method, f'alpha{tag}', f'{name}_timing.json')) as f:
                solves = json.load(f)['solves']
            runs.append([1e3 * s['wall_time'] for s in sorted(solves, key=lambda s: s['node'])])
    return np.asarray(runs)


def figure(trajectories):
    """Median solve time per node on a log axis, error bars spanning the interquartile range of the runs, saved beside the runs."""
    fig, ax = plt.subplots(figsize=(apply_style('whole_page'), 2.40))

    for method, label, style in METHODS:
        t = solve_times(trajectories, method)
        nodes = np.arange(t.shape[1])
        q25, median, q75 = np.percentile(t, [25, 50, 75], axis=0)
        ax.errorbar(nodes, median, yerr=[median - q25, q75 - median], color='black', lw=1.0, ms=3.5, mew=0.6,
                    elinewidth=0.6, capsize=1.5, capthick=0.6, label=label, **style)

    ax.set_yscale('log')
    ax.set_xlabel('Node')
    ax.set_ylabel('Solution time (ms)')
    ax.margins(x=0.02)
    ax.legend(loc='upper right', fontsize=7, handlelength=2.4)

    path = os.path.join(HERE, f'ww_solve_time_{"_".join(trajectories)}_pse')
    fig.savefig(path + '.png', dpi=600, bbox_inches='tight')
    fig.savefig(path + '.pdf', bbox_inches='tight')


if __name__ == '__main__':
    figure(sys.argv[1:] or ['trajectory_1'])
