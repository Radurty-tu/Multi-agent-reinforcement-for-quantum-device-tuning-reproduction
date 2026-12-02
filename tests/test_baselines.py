import numpy as np
import pytest
from qadapt.env import EnvConfig, make_env
from qadapt.baselines import run_search


@pytest.mark.parametrize('method', ['random', 'nelder-mead', 'lbfgs', 'bo'])
@pytest.mark.parametrize('use_barriers', [False, True])
def test_search_budget_without_target_access(method, use_barriers):
    cfg = EnvConfig(n_dots=2, num_envs=1, img_size=16, max_steps=12,
                    terminate_radius=None, autoreset=False, use_barriers=use_barriers)
    env = make_env('stub', cfg)
    def forbidden():
        raise AssertionError('optimizer must not inspect target')
    env.ground_truth = forbidden
    result = run_search(env, method, budget=10, seed=3)
    assert 1 <= result['queries_used'] <= 10
    for i, record in enumerate(result['records'], start=1):
        assert record['query'] == i
        assert record['n_csd'] == i+1
    assert result['best_reward'] == max(r['reward'] for r in result['records'])
    assert np.all(np.abs(result['best_action']) <= 1)
    assert len(result['best_action']) == (3 if use_barriers else 2)


def test_random_search_is_seed_reproducible():
    cfg = EnvConfig(num_envs=1, img_size=16, terminate_radius=None, autoreset=False)
    a = run_search(make_env('stub', cfg), budget=8, seed=17)
    b = run_search(make_env('stub', cfg), budget=8, seed=17)
    assert a == b


@pytest.mark.parametrize('changes', [dict(autoreset=True), dict(num_envs=2),
                                      dict(terminate_radius=.02), dict(max_steps=2)])
def test_search_rejects_configs_that_change_device_mid_optimization(changes):
    args = dict(num_envs=1, autoreset=False, terminate_radius=None)
    args.update(changes)
    with pytest.raises(ValueError):
        run_search(make_env('stub', EnvConfig(**args)), budget=5)


def test_suite_persists_matched_trials_and_refuses_overwrite(tmp_path):
    import json
    from qadapt.baselines.benchmark import run_suite
    out=tmp_path/'suite'
    runs,summary=run_suite(out,kind='stub',dots=(2,),seeds=(5,6),methods=('random',),budget=3,img_size=16)
    assert len(runs)==2 and summary[0]['trials']==2
    assert json.loads((out/'config.json').read_text())['status']=='complete'
    assert len(list(out.glob('n2-random-seed*.json')))==2
    assert all(r['records'][-1]['n_csd']==4 for r in runs)
    with pytest.raises(FileExistsError):
        run_suite(out)


def test_suite_eval_protocol_uses_identical_evaluation_device_seeds(tmp_path):
    from qadapt.baselines.benchmark import run_suite
    from qadapt.evaluation import eval_seeds
    runs,_=run_suite(tmp_path/'matched',kind='stub',dots=(2,),methods=('random',),
                     budget=2,img_size=16,eval_protocol=True,eval_trials=2,eval_seed=9)
    assert [r['seed'] for r in runs]==eval_seeds(2,9)


def test_suite_reward_coordinate_option_reaches_actual_objective(tmp_path):
    import json
    pytest.importorskip("qarray")
    from qadapt.baselines.benchmark import run_suite
    outputs={}
    for mode in ('gate','dot'):
        outputs[mode]=run_suite(tmp_path/mode,kind='qarray',dots=(2,),seeds=(5,),
                                methods=('random',),budget=3,img_size=16,reward_mode=mode)[0][0]
        assert outputs[mode]['reward_mode']==mode
        assert outputs[mode]['env']['reward_mode']==mode
        assert json.loads((tmp_path/mode/'config.json').read_text())['reward_mode']==mode
    for a,b in zip(outputs['gate']['records'],outputs['dot']['records']):
        np.testing.assert_array_equal(a['dist_frac'],b['dist_frac'])
    assert any(abs(a['reward']-b['reward'])>1e-8 for a,b in zip(outputs['gate']['records'],outputs['dot']['records']))


def test_full_gate_suite_forwards_physics_to_real_simulator(tmp_path,monkeypatch):
    import json
    pytest.importorskip('qarray')
    from qadapt.baselines import benchmark
    original=benchmark.make_env
    seen=[]
    def spy(kind,cfg):
        seen.append((cfg.use_barriers,cfg.tunnel_coupling,cfg.reward_mode))
        return original(kind,cfg)
    monkeypatch.setattr(benchmark,'make_env',spy)
    runs,_=benchmark.run_suite(tmp_path/'full',kind='qarray',dots=(2,),seeds=(5,),
        methods=('random',),budget=2,img_size=16,use_barriers=True,reward_mode='dot',tunnel_coupling=True)
    assert seen==[(True,True,'dot')]
    assert runs[0]['env']['tunnel_coupling'] and runs[0]['env']['use_barriers']
    cfg=json.loads((tmp_path/'full/config.json').read_text())
    assert cfg['status']=='complete' and cfg['tunnel_coupling'] is True
    assert len(runs[0]['best_action'])==3
