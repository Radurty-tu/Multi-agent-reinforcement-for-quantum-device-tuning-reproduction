"""Plot saved baseline development trials without treating historical score as convergence."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_run(directory):
    root=Path(directory)
    config=json.loads((root/'config.json').read_text())
    if config['status']!='complete' or config.get('sources_changed_during_run'):
        raise ValueError('only completed runs with unchanged sources can be plotted')
    groups={}
    for path in root.glob('n*-seed*.json'):
        trial=json.loads(path.read_text())
        groups.setdefault((trial['env']['n_dots'],trial['method']),[]).append(trial)
    dots=sorted({n for n,_ in groups})
    fig,axes=plt.subplots(len(dots),2,figsize=(10,3.8*len(dots)),squeeze=False)
    colors=dict(zip(('random','nelder-mead','lbfgs','bo'),plt.get_cmap('tab10').colors[:4]))
    for row,n in enumerate(dots):
        for (size,method),trials in sorted(groups.items()):
            if size!=n:continue
            shortest=min(len(t['records']) for t in trials)
            arrays=[[],[]]
            for trial in trials:
                rec=trial['records'];x=[r['n_csd'] for r in rec]
                historic=np.array([r['score'] for r in rec])
                joint=1-np.minimum.accumulate([np.mean(r['dist_frac']) for r in rec])
                for col,y in enumerate((historic,joint)):
                    axes[row,col].plot(x,y,color=colors[method],alpha=.2,linewidth=.8)
                    arrays[col].append(y[:shortest])
            x=[r['n_csd'] for r in trials[0]['records'][:shortest]]
            for col in range(2):
                mean=np.asarray(arrays[col]).mean(0)
                axes[row,col].plot(x,mean,color=colors[method],label=method,linewidth=2)
        for col,title in enumerate(('Per-agent historical score','Best simultaneous-state score')):
            ax=axes[row,col];ax.set_title(f'{n} dots · {title}');ax.set_xlabel('CSD acquisitions (including reset)')
            ax.set_ylabel('1 − normalized distance');ax.set_ylim(0,1.02);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f'Development baseline check · {config["kind"]} · {len(config["seeds"])} seeds · reward-oracle objectives\nThin lines: individual trials; thick lines: means over common measured queries. Neither score is a convergence rate.',fontsize=10)
    fig.tight_layout(rect=(0,0,1,.93))
    fig.savefig(root/'baseline_curves.png',dpi=150)
    plt.close(fig)
    return root/'baseline_curves.png'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory')
    print(plot_run(p.parse_args().directory))
