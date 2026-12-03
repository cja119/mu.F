"""Healing run: backward passes under a watchdog, rollouts at each alpha, and box widening between rounds."""
import glob
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np

MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'main.py')


class HealingRun:
    """Decomposition run that heals itself across rounds.

    Each round runs the backward pass (with per-node healing on) under a watchdog that restarts a stalled
    solve from the last saved node with the next sampler seed, then rolls out at each alpha; a rollout
    state outside its node's box widens that box and the next round resumes from the highest such node.

    """

    # ---- External Methods ----

    def __init__(self, base, overrides):
        self.base = os.path.abspath(base)
        self.overrides = list(overrides) + ['method=decomposition', 'healing.enabled=true']
        self.cfg = self._compose(self.overrides)
        self.h = self.cfg.healing

    def run(self):
        """Rounds of backward pass, rollouts and widening until every rollout stays inside its boxes."""
        resume = self.cfg.get('resume_graph', None)
        for r in range(int(self.h.rounds)):
            round_dir = f'{self.base}_round{r}'
            if self._backward(round_dir, resume) != 0:
                print(f'round {r}: backward pass failed, stopping', flush=True)
                return
            outside = self._rollouts(round_dir)
            if not outside:
                print(f'round {r}: every rollout stays inside its boxes, done', flush=True)
                return
            resume = self._widened_seed(round_dir, outside, f'{self.base}_round{r + 1}_seed.pickle')
            print(f'round {r}: rollout states outside the boxes of nodes {sorted(outside)}, resuming from the widened graph', flush=True)

    # ---- Private Methods ----

    @staticmethod
    def _compose(overrides):
        """The run's composed config, for the healing settings and the box padding."""
        from hydra import initialize_config_dir, compose
        with initialize_config_dir(config_dir=os.path.join(os.path.dirname(MAIN), 'config'), version_base=None):
            return compose('integrator', overrides=overrides)

    def _backward(self, round_dir, resume):
        """Backward pass under the watchdog; a stall restarts from the last saved node with the next sampler seed."""
        seed = int(self.cfg.samplers.get('prng_seed', 1989))
        for attempt in range(int(self.h.max_restarts) + 1):
            extra = [f'++samplers.prng_seed={seed}'] + ([f'resume_graph={resume}'] if resume else [])
            code = self._main(round_dir, extra, watch=True)
            if code != 'stall':
                return code
            os.replace(round_dir + '.log', f'{round_dir}.stall{attempt}.log')
            resume, seed = self._latest_saved(round_dir) or resume, seed + 1
            self._note(round_dir, f'stall: a solve never returned; restarting from {resume} with sampler seed {seed}')
        return 'stall'

    def _rollouts(self, round_dir):
        """Roll out at each alpha on the round's graph; returns {node: [states outside its box]}."""
        import cloudpickle as pickle
        from mu_F.integration.health import rollout_outside

        graph_path = os.path.join(round_dir, 'graph_backward_iterate_0.pickle')
        graph = pickle.load(open(graph_path, 'rb'))
        dirs = [round_dir] + [f'{round_dir}_alpha{int(round(100 * a)):03d}' for a in self.h.rollout_alphas]
        for alpha, d in zip(self.h.rollout_alphas, dirs[1:]):
            self._main(d, [f'aux_override=[{alpha}]', f'resume_graph={graph_path}'])

        outside = {}
        for d in dirs:
            for node, x in rollout_outside(graph, np.load(os.path.join(d, 'rollout_trajectories_iterate_0.npz'))).items():
                outside.setdefault(node, []).append(x)
        return outside

    def _widened_seed(self, round_dir, outside, path):
        """Graph saved above the highest offending node, its offending boxes widened to hold the rollout states."""
        import cloudpickle as pickle
        top = max(outside)
        above = os.path.join(round_dir, f'graph_backward_iterate_0_node_{top + 1}.pickle')
        graph = pickle.load(open(above if os.path.exists(above) else self._latest_saved(round_dir), 'rb'))
        for n in graph.nodes:
            if n <= top:
                graph.nodes[n]['margin_surrogate'] = None
        for node, states in outside.items():
            pred = next(iter(graph.predecessors(node)))
            lo, hi = self._widened(*[np.ravel(np.asarray(b, dtype=float)) for b in graph.edges[(pred, node)]['input_data_bounds']],
                                   np.vstack(states))
            graph.edges[(pred, node)]['input_data_bounds'] = [lo.reshape(1, -1), hi.reshape(1, -1)]
        pickle.dump(graph, open(path, 'wb'))
        return path

    def _widened(self, lo, hi, X):
        """Box grown to hold the states X with the run's padding beyond them."""
        s = self.cfg.samplers
        pad = np.maximum(float(s.vol_scale) / 2 * (hi - lo), float(s.get('vol_floor', 0.0)) * np.abs(X).max(0))
        lo, hi = np.minimum(lo, X.min(0) - pad), np.maximum(hi, X.max(0) + pad)
        return (np.maximum(lo, 0.0) if s.get('nonnegative', False) else lo), hi

    def _main(self, run_dir, extra, watch=False):
        """One main.py run in its own hydra directory; its exit code, or 'stall' when the watchdog killed it."""
        cmd = [sys.executable, MAIN, *self.overrides, *extra, f'hydra.run.dir={run_dir}']
        with open(run_dir + '.log', 'w') as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                time.sleep(30)
                if watch and self._stalled(proc, run_dir + '.log'):
                    proc.kill()
                    proc.wait()
                    return 'stall'
            return proc.returncode

    def _stalled(self, proc, log_path):
        """Silent past stall_seconds, with two stack dumps two minutes apart both inside a constraint evaluator."""
        if time.time() - os.path.getmtime(log_path) < float(self.h.stall_seconds):
            return False
        if not self._in_evaluator(proc, log_path):
            return False
        time.sleep(120)
        return self._in_evaluator(proc, log_path)

    @staticmethod
    def _in_evaluator(proc, log_path):
        """Dump the run's stack and check its main thread is blocked inside a constraint evaluator."""
        proc.send_signal(signal.SIGUSR1)
        time.sleep(5)
        text = open(log_path).read()
        return 'constraints/evaluators/' in text[text.rfind('most recent call first'):].split('\n\n')[0]

    @staticmethod
    def _latest_saved(round_dir):
        """Most recent node graph the backward pass saved (it runs from the last node down), or None."""
        saved = glob.glob(os.path.join(round_dir, 'graph_backward_iterate_0_node_*.pickle'))
        return min(saved, key=lambda p: int(re.search(r'node_(\d+)', p).group(1))) if saved else None

    @staticmethod
    def _note(round_dir, text):
        """Print a healing event and append it to the round's health.md."""
        print(text, flush=True)
        os.makedirs(round_dir, exist_ok=True)
        with open(os.path.join(round_dir, 'health.md'), 'a') as f:
            f.write(f'## {text}\n\n')


if __name__ == '__main__':
    HealingRun(sys.argv[1], sys.argv[2:]).run()
