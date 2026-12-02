"""Single-device comparison methods. Hidden target and distance never drive actions.

The objective is current mean shaped reward, a privileged scalar available to RL
at training time. This is a reward-oracle experiment, not laboratory deployment.
All objective calls, including finite differences, acquire a full measurement cycle.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr


class _BudgetReached(Exception):
    pass


def run_search(env, method='random', budget=100, seed=0):
    """Reset and optimize one device, returning JSON-compatible evaluation records.

    Requires B=1, no autoreset/early termination, and max_steps >= budget so
    optimization never silently switches devices. Budget counts queries; n_csd
    additionally includes the initial scan. BO uses a fixed RBF GP + expected
    improvement, a documented independent choice rather than a paper replica.
    """
    methods = ('random', 'nelder-mead', 'lbfgs', 'bo')
    if method not in methods:
        raise ValueError(f'method must be one of {methods}')
    if not isinstance(budget, int) or budget < 1:
        raise ValueError('budget must be a positive integer')
    cfg = env.config
    if cfg.num_envs != 1 or cfg.autoreset or cfg.terminate_radius is not None:
        raise ValueError('search needs num_envs=1, autoreset=False, terminate_radius=None')
    if cfg.max_steps < budget:
        raise ValueError('max_steps must cover the entire objective budget')
    rng = np.random.default_rng(seed)
    obs = env.reset(seed=seed)
    n = env.n_dots
    dim = 2*n-1 if cfg.use_barriers else n
    x0 = np.concatenate([obs['plunger_v'][0], obs['barrier_v'][0]])[:dim]
    xs, ys, records = [], [], []

    def objective(x):
        if len(records) >= budget:
            raise _BudgetReached
        x = np.clip(np.asarray(x, dtype=float), -1, 1)
        action = {'plunger': x[None, :n],
                  'barrier': x[None, n:] if cfg.use_barriers else obs['barrier_v'].copy()}
        result = env.step(action)
        rewards = [result.reward['plunger'].ravel()]
        if cfg.use_barriers:
            rewards.append(result.reward['barrier'].ravel())
        reward = float(np.concatenate(rewards).mean())
        xs.append(x.copy()); ys.append(reward)
        records.append({'query': len(records)+1, 'reward': reward,
                        'n_csd': int(result.info['n_csd'][0]),
                        'converged': result.info['converged'][0].tolist(),
                        'score': float(result.info['score'][0]),
                        'dist_frac': result.info['dist_frac'][0].tolist()})
        return -reward

    try:
        if method == 'random':
            objective(x0)
            while len(records) < budget:
                objective(rng.uniform(-1, 1, dim))
        elif method in ('nelder-mead', 'lbfgs'):
            # Exception enforces the hard limit even within numerical gradients.
            if method == 'nelder-mead':
                minimize(objective, x0, method='Nelder-Mead', bounds=[(-1, 1)]*dim,
                         options={'maxfev': budget, 'xatol': 1e-5, 'fatol': 1e-6})
            else:
                # Explicit finite-difference scale avoids sub-noise float32 probes.
                minimize(objective, x0, method='L-BFGS-B', bounds=[(-1, 1)]*dim,
                         options={'maxfun': budget, 'eps': .01, 'ftol': 1e-9})
        else:
            objective(x0)
            while len(records) < min(budget, 2*dim+1):
                objective(rng.uniform(-1, 1, dim))
            while len(records) < budget:
                x = np.asarray(xs); y = np.asarray(ys)
                candidates = rng.uniform(-1, 1, (1024, dim))
                # Include local proposals around incumbent; no target access.
                candidates[:256] = np.clip(x[np.argmax(y)] + rng.normal(0, .15, (256, dim)), -1, 1)
                y_std = max(float(y.std()), 1e-3)
                z = (y-y.mean())/y_std
                kernel = lambda a,b: np.exp(-.5*np.square(a[:,None]-b[None,:]).sum(-1)/.5**2)
                k = kernel(x,x) + np.eye(len(x))*1e-4
                factor = cho_factor(k)
                cross = kernel(x,candidates)
                mu = cross.T @ cho_solve(factor,z)
                sigma = np.sqrt(np.maximum(1-(cross*cho_solve(factor,cross)).sum(0),1e-12))
                improvement = mu-z.max()-.01
                q = improvement/sigma
                ei = improvement*ndtr(q)+sigma*np.exp(-q*q/2)/np.sqrt(2*np.pi)
                objective(candidates[np.argmax(ei)])
    except _BudgetReached:
        pass
    best = int(np.argmax(ys))
    return {'method': method, 'seed': seed, 'budget': budget,
            'reward_mode':getattr(env.config, 'reward_mode', 'gate'),
            'objective': 'current mean shaped reward over active agents (reward oracle)',
            'queries_used': len(records), 'best_reward': ys[best],
            'best_action': xs[best].tolist(), 'records': records}
