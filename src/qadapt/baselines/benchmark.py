"""Reproducible, reward-oracle multi-trial baseline runner (stage 2)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import json
import hashlib
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from qadapt.env import EnvConfig, make_env
from .search import run_search


def summarize(runs):
    groups = {}
    for run in runs:
        groups.setdefault((run['env']['n_dots'], run['method']), []).append(run)
    summaries = []
    for (n, method), trials in sorted(groups.items()):
        hits = np.asarray([[any(row['converged'][r] for row in t['records'])
                            for r in range(3)] for t in trials], dtype=float)
        summaries.append({'n_dots': n, 'method': method, 'trials': len(trials),
                          'success_rates_2_5_10pct': hits.mean(0).tolist(),
                          'mean_queries_used': float(np.mean([t['queries_used'] for t in trials])),
                          'mean_best_reward': float(np.mean([t['best_reward'] for t in trials])),
                          'mean_final_historical_score': float(np.mean([t['records'][-1]['score'] for t in trials]))})
    return summaries


def run_suite(output, kind='stub', dots=(2,4), seeds=(0,1,2), methods=('random','nelder-mead','lbfgs','bo'),
              budget=100, img_size=48, use_barriers=True, eval_protocol=False, eval_trials=100, eval_seed=0, reward_mode="gate", tunnel_coupling=False):
    """Write each trial immediately, preserving completed evidence if a later trial fails.

    Shared seeds match initial device sampling across methods, not all subsequent
    noisy observations. Early optimizer exits use only their actual query counts.
    No extrapolation or success claim is made from the historical score.
    """
    if reward_mode not in ("gate", "dot"):
        raise ValueError("reward_mode must be gate or dot")
    if eval_protocol:
        from qadapt.evaluation import eval_seeds
        seeds = eval_seeds(eval_trials,eval_seed)
    if not seeds or not dots or not methods:
        raise ValueError('at least one seed, dot count, and method are required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    packages = {}
    for name in ('numpy','scipy','qarray','torch'):
        try: packages[name] = version(name)
        except PackageNotFoundError: packages[name] = None
    try:
        revision = subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip())
    except (OSError,subprocess.CalledProcessError): revision,dirty = None,None
    source_root = Path(__file__).resolve().parents[1]
    def source_hashes():
        return {str(p.relative_to(source_root)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(source_root.rglob('*.py'))}
    initial_hashes = source_hashes()
    config = {'source_sha256':initial_hashes,'eval_protocol':eval_protocol,'eval_seed':eval_seed if eval_protocol else None,'kind':kind,'dots':list(dots),'seeds':list(seeds),'methods':list(methods),
              'budget':budget,'img_size':img_size,'use_barriers':use_barriers,'reward_mode':reward_mode,'tunnel_coupling':tunnel_coupling,
              'utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),
              'platform':platform.platform(),'packages':packages,'git_revision':revision,
              'git_dirty':dirty,'command':sys.argv,'status':'running',
              'interpretation':'reward-oracle baseline experiment; historical score is not simultaneous convergence'}
    (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    runs = []
    try:
        for n in dots:
            for method in methods:
                for seed in seeds:
                    cfg = EnvConfig(n_dots=n,num_envs=1,img_size=img_size,max_steps=budget,
                                    terminate_radius=None,autoreset=False,use_barriers=use_barriers,reward_mode=reward_mode,
                                    tunnel_coupling=tunnel_coupling)
                    start = time.monotonic()
                    result = run_search(make_env(kind,cfg),method,budget,seed)
                    result.update(env=asdict(cfg),kind=kind,seconds=time.monotonic()-start)
                    (output/f'n{n}-{method}-seed{seed}.json').write_text(json.dumps(result,indent=2)+'\n')
                    runs.append(result)
                    print(f'{kind} N={n} {method} seed={seed}: {result["queries_used"]} queries, reward={result["best_reward"]:.4f}',flush=True)
        summary = summarize(runs)
        (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        config['sources_changed_during_run'] = source_hashes() != initial_hashes
        config['status'] = 'complete'
        return runs, summary
    except Exception as exc:
        config.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--kind',choices=('stub','qarray'),default='stub')
    p.add_argument('--dots',nargs='+',type=int,default=[2,4])
    p.add_argument('--seeds',nargs='+',type=int,default=None)
    p.add_argument('--eval-protocol',action='store_true',help='Use device seeds from qadapt.evaluation.eval_seeds')
    p.add_argument('--eval-trials',type=int,default=100)
    p.add_argument('--eval-seed',type=int,default=0)
    p.add_argument('--methods',nargs='+',choices=('random','nelder-mead','lbfgs','bo'),default=['random','nelder-mead','lbfgs','bo'])
    p.add_argument('--budget',type=int,default=100)
    p.add_argument('--img-size',type=int,default=48)
    p.add_argument('--no-barriers',action='store_true')
    p.add_argument('--tunnel-coupling',action='store_true',help='Use the full-gate simulator tunnel-broadening variant')
    p.add_argument('--reward-mode',choices=('gate','dot'),default='gate')
    a = p.parse_args()
    if a.eval_protocol and a.seeds is not None:
        p.error('--seeds and --eval-protocol are mutually exclusive')
    run_suite(a.output,a.kind,a.dots,a.seeds or [0,1,2],a.methods,a.budget,a.img_size,not a.no_barriers,
              a.eval_protocol,a.eval_trials,a.eval_seed,a.reward_mode,a.tunnel_coupling)


if __name__ == '__main__': main()
