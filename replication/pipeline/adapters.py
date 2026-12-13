"""Owner adapter registration and ordered task construction; no computation here."""
import importlib.util
import json
from pathlib import Path

from stage_resources import time_seconds

P = Path(__file__).resolve().parents[1]


def module(relative, name):
    spec = importlib.util.spec_from_file_location(name, P / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def historical_records(stage, validation, smoke):
    """Keep the full calendar in every subprocess. Select only the work item."""
    spec = json.loads((P / 'pipeline/stages.json').read_text())['stages'][stage]
    parents = spec['parents']
    result = []

    def add(phase, key, outputs, dependencies=()):
        payload = dict(stage=stage, months=validation, smoke=smoke, phase=phase, key=key)
        if phase in ('window', 'fold', 'convergence'):
            payload['month'] = 'P'+str(key) if phase == 'fold' else key
        driver = 'convergence_tasks' if phase in ('convergence', 'period') else 'historical'
        result.append(dict(id=phase if key is None else f'{phase}-{key[0] if isinstance(key, list) else key}', depends=list(dependencies),
                           commands=[[f'pipeline/{driver}.py']], payload=payload, outputs=outputs))

    data = 'data:derived/signal_dataset_v1/'
    ic = 'results/2026-12-02_ic_metrics'
    monthly = 'results/2026-12-02_monthly_consistency'
    conv = 'results/2026-12-03_convergence_monthly'
    window_outputs = dict(H4=parents[:2]+[data+'wf_v3_fast'], H8=parents,
                          H9=parents[:1 if smoke else 2],
                          C=[data+'wf_v6_collin_K5', ic+'/parts/months', monthly+'/parts/months'])
    for month in validation:
        add('window', month, window_outputs[stage])
    if stage == 'H9' and not smoke:
        for fold in range(3):
            add('fold', fold, [parents[2]])
    if stage == 'C':
        for month in [f'2020-{i:02d}' for i in range(1, 13)] + validation:
            add('convergence', month, [conv+'/parts/months'])
        if not smoke:
            # IC reads predictions directly. Convergence and monthly statistics
            # consume their own complete sets of monthly parts.
            daily = [t['id'] for t in result if t['payload']['phase'] == 'convergence']
            for phase, root, horizons, periods in [
                    ('ic', ic, [1, 5], ['P0', 'P1', 'P2', 'P2a', 'P2b', 'P2c']),
                    ('period', conv, [1, 5, 30], ['P0', 'P1', 'P2a', 'P2b', 'P2c'])]:
                for j, (h, period) in enumerate((h, p) for h in horizons for p in periods):
                    add(phase, list(range(3*j, 3*j+3)), [root+'/parts/periods'],
                        daily if phase == 'period' else [])
                    result[-1]['payload']['month'] = f'{period}_h{h}_'
            windows = [t['id'] for t in result if t['payload']['phase'] == 'window']
            for i in range(0, 72, 6):
                indices = list(range(i, i+6))
                add('stats', indices, [monthly+f'/parts/stats/{idx:02d}_'+suffix
                                       for idx in indices for suffix in
                                       ('monthly.csv', 'full.csv', 'period.csv', 'c1.csv',
                                        'c2.csv', 'c4.csv', 'timing.json')], windows)
    if stage in ('H4', 'C'):
        if stage == 'H4':
            outputs = [p+'/summary' for p in parents[:2]] + [parents[2], parents[4]]
        else:
            outputs = ['results/2026-12-02_collinearity']
            if not smoke:
                outputs += [parents[2], parents[5]] + [p+'/tables' for p in (ic, monthly, conv)]
                outputs += [conv+'/'+name for name in ('event_id_acceptance.json', 'sample_input_paths.txt',
                                                        'bridge_input_paths.txt', 'stageIII_acceptance.json')]
        add('merge', None, outputs, [t['id'] for t in result])
    return result


def records(stage, months, smoke):
    """Return explicit command vectors. A record may contain ordered commands."""
    validation = ['2021-01'] if smoke else [m for m in months if '2021-01' <= m < '2026']
    development = [m for m in months if m < '2026']
    if stage == 'F':
        from formation import records as formation_records
        return formation_records(months, smoke)
    if stage == 'DS' and not smoke:
        return [dict(id='0', commands=[['code/01_data/data_summary/preparation.py'],
                                       ['code/01_data/run_stage.py']],
                     payload=dict(stage=stage, months=months, smoke=smoke))]
    if stage in ['R', 'D', 'DA', 'funding', 'E_features', 'E_catalogue', 'E_outcomes', 'FE', 'DS']:
        tasks = ([dict(month=m) for m in months] if stage in ['D', 'E_features', 'E_outcomes'] else
                 [dict(market=mk, month=m) for mk in ['spot', 'perp'] for m in months] if stage == 'DA' else [{}])
        return [dict(id=str(k), commands=[['code/01_data/run_stage.py']],
                     payload=dict(stage=stage, months=months, smoke=smoke, **task)) for k, task in enumerate(tasks)]
    if stage in ['H4', 'H8', 'H9', 'C']:
        return historical_records(stage, validation, smoke)
    if stage in ['H13', 'H16', 'H17', 'M', 'replacement']:
        owner = module('code/03_features_models/final23_models/pipeline.py', 'w4_plan')
        plan = owner.commands(stage, smoke)
        if not smoke and stage == 'replacement':
            from replacement import records as replacement_records
            return replacement_records(plan, [f'{y}-{m:02d}' for y in range(2021, 2026) for m in range(1, 13)])
        if not smoke:
            return w4_records(stage,plan)
        # The owner's list is strictly ordered; preserve every edge. No guessed arrays.
        return [dict(id=str(k), depends=[] if k == 0 else [str(k-1)], commands=[
            ['code/03_features_models/final23_models/pipeline.py', '--stage', stage, '--step', str(k)] +
            (['--smoke'] if smoke else [])]) for k in range(len(plan))]
    if stage in ['G', 'H18', 'GM']:
        owner = module('code/03_features_models/general_v18/adapter.py', 'w5_plan')
        plan = owner.tasks(stage, development if stage == 'G' else validation)
        result = [dict(id=t['id'], depends=t['dependencies'], commands=[[str(Path(t['argv'][1]).relative_to('replication')), *t['argv'][2:]]],
                     outputs=t['outputs'], resources=dict(cpus=t['cpus'], mem=t['memory'], time_seconds=t['time_seconds'])) for t in plan]
        if stage == 'G' and smoke:
            padding_months=months+['2021-02']
            commands=[['code/01_data/run_stage.py','--stage','R','--months',*padding_months],
                      ['code/01_data/run_stage.py','--stage','D','--month','2021-02','--months',*padding_months],
                      ['code/01_data/run_stage.py','--stage','E_features','--month','2021-02','--months',*padding_months]]
            for task in result:task['depends']=['padding']
            result.insert(0,dict(id='padding',depends=[],commands=commands,
                                outputs=['data:derived/stage2_rms_full_v1/features/2021-02.parquet']))
        return result
    if stage == 'T':
        from trading_windows import records as trading_records
        return trading_records(development, smoke)
    if stage == 'O' and not smoke:
        from holdout import records as holdout_records
        selected = [m for m in months if m >= '2026']
        tasks = holdout_records(selected)
        # O_post runs finalize again after adding its own audited inputs.
        # Its final manifest and acceptance summary belong to O_post alone.
        tables = 'results/2026-12-06_oos2026_run/tables'
        last = tasks[-1]
        last['outputs'].remove(tables)
        tag = selected[0] + '_' + selected[-1]
        last['outputs'].extend(f'{tables}/{name}_{tag}.csv' for name in
                               ('monthly_metrics','paired_metrics','metric_reconciliation','delay_metrics'))
        last['outputs'].extend(f'{tables}/{name}_drill.csv' for name in
                               ('trading','net_identity','net_independent','any_positive_net'))
        return tasks
    if stage in ['O', 'O_post', 'O_descriptive', 'cumret']:
        modes = dict(O=['oos-core', 'oos-tables'], O_post=['oos-post'],
                     O_descriptive=['descriptive'], cumret=['cumret'])[stage]
        selected = [m for m in months if m >= '2026']
        return [dict(id='0', commands=[['code/04_trading/run_stage.py', mode] +
                     (['--smoke'] if smoke else []) + (['--months', *selected] if selected else []) for mode in modes],
                     requires_2026=stage in ['O', 'O_post', 'O_descriptive'])]
    if stage in ['Q1', 'Q2', 'MD']:
        owner = module('code/05_sensitivity/tasks.py', 'w7_plan')
        if smoke:
            if stage == 'Q1':
                return [dict(id='window', commands=[['code/05_sensitivity/referee_pkg1/fit.py', 'month', '2021-01']],
                             outputs=['data:derived/wf_v33_referee_pkg1/predictions/2021-01.parquet'])]
            if stage == 'MD':
                return [dict(id='window', commands=[['code/03_features_models/final23_diag/window.py', '0']],
                             outputs=['data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/2021-01_'+suffix
                                      for suffix in ['attrib.csv','coef.csv']])]
            return [dict(id='unavailable', requires_2026=True, commands=[])]
        result=[dict(id=t['id'], depends=t['depends_on'], commands=[t['argv']], env=t['env'], outputs=t['outputs'],
                     resources=dict(cpus=t['resources']['cpus'], mem=str(t['resources']['memory_gib'])+'G', time_seconds=time_seconds(stage))) for t in owner.tasks(stage)]
        if stage=='MD':
            add_attribution(result)
        if stage=='Q2':
            previous=[result[-1]['id']]
            for mode,count,arguments in [('fit',8,[]),('aggregate',2,['2021-2025','2026']),('finalize',1,[])]:
                current=[]
                for k in range(count):
                    name=f'Q2.ols-{mode}.{k}'
                    script='finalize' if mode=='finalize' else 'run'
                    args=[] if mode=='finalize' else [mode]+([arguments[k]] if arguments else [])
                    result.append(dict(id=name,depends=previous,commands=[['code/05_sensitivity/ols_groups/'+script+'.py',*args]],
                                       env={'SLURM_ARRAY_TASK_ID':str(k),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
                                       resources=dict(cpus=1,mem='8G',time_seconds=time_seconds(stage))))
                    current.append(name)
                previous=current
        return result
    if stage in ['S1', 'S2']:
        from sensitivity_tasks import records as sensitivity_records
        return sensitivity_records(stage, smoke)
    if stage in ['claims', 'L', 'A', 'PDF', 'comparison']:
        return [dict(id='0', internal=stage, commands=[])]
    raise ValueError('Unregistered stage: ' + stage)


def w4_records(stage,plan):
    """Keep selection/freeze/reducers singleton; each window owns all its steps."""
    result=[]
    previous=[]
    def phase(name,groups):
        nonlocal previous
        current=[]
        for k,indices in enumerate(groups):
            identity=f'{name}-{k}'
            result.append(dict(id=identity,depends=previous,commands=[
                ['code/03_features_models/final23_models/pipeline.py','--stage',stage,'--step',str(i)] for i in indices]))
            current.append(identity)
        previous=current
    def indices(script,mode=None):
        return [i for i,s in enumerate(plan) if s['script']==script+'.py' and (mode is None or s['args'] and s['args'][0]==mode)]
    if stage=='H13':
        phase('selection',[indices('selection')])
        groups=[]
        for k in range(60):
            group=[i for i,s in enumerate(plan) if s['script']=='fit.py' and s['args']==[str(k)] or
                   s['script']=='evaluate.py' and s['args']==['month',str(k)] or k==0 and s['script']=='check_pilot.py']
            groups.append(group)
        phase('window',groups)
        phase('period',[[i] for i in indices('evaluate','period')])
        phase('merge',[indices('merge')])
    elif stage=='H16':
        selected=indices('sel_job')
        phase('selection2020',[[selected[0]]])
        phase('path',[[i] for i in selected[1:]])
        phase('aggregate',[indices('aggregate')])
        phase('core-fit',[[i] for i in indices('core_fit')])
        phase('core-eval',[[i] for i in indices('core_eval')])
        phase('acceptance',[indices('acc_path')+indices('acc_alpha1se')])
    else:
        phase('architecture',[[i] for i in indices('select_arch')])
        phase('freeze',[indices('freeze')])
        groups=[]
        for k in range(60):
            groups.append([i for i,s in enumerate(plan) if s['script'] in ['fit_trees.py','fit_window.py'] and s['args']==[str(k)] or
                           s['script']=='eval_mlp.py' and s['args']==['month',str(k)]])
        phase('window',groups)
        phase('evaluate',[[i] for i,s in enumerate(plan) if s['script']=='eval_mlp.py' and s['args'][0]!='month'])
        phase('merge',[indices('merge_mlp' if stage=='H17' else 'merge')])
        if stage=='M':phase('acceptance',[indices('acceptance')])
    used=[int(command[-1]) for task in result for command in task['commands']]
    if sorted(used)!=list(range(len(plan))):raise ValueError('Incomplete or duplicated model stage command registration')
    return result


def levels(records):
    """Pack independent records into arrays without changing owner edges."""
    done = set()
    remaining = list(records)
    result = []
    while remaining:
        ready = [t for t in remaining if set(t.get('depends', [])) <= done]
        if not ready:
            raise ValueError('Task graph has a cycle or missing dependency')
        result.append(ready)
        done.update(t['id'] for t in ready)
        remaining = [t for t in remaining if t not in ready]
    return result


def add_attribution(result):
    """Build the historical 34-feature comparison before MD.extra."""
    extra = result.pop()
    code = 'code/03_features_models/final23_diag/attrib_v20/'
    root = 'data:derived/signal_dataset_v1/'
    tasks = root + 'wf_v20_attrib/tasks/'
    base = 'results/2026-12-04_feature_attribution/'
    windows = []
    files = []
    for k in range(60):
        month = f'{2021+k//12}-{1+k%12:02}'
        name = 'MD.attrib.' + month
        outputs = [tasks + month + suffix for suffix in ('_attrib.csv', '_norm_oos.npz', '_bps_oos.npz')]
        windows.append(name)
        files.extend(outputs)
        result.append(dict(id=name, depends=extra['depends'], commands=[[code+'window.py', str(k)]],
                           env=extra['env'], inputs=[root+d for d in ('dev', 'lockbox_2025', 'lags_v4/K5')],
                           outputs=outputs, resources=dict(cpus=1, mem='10G', time_seconds=time_seconds('MD'))))
    outputs = [base + path for path in ('feature_roles.csv', 'tables/w2020_summary.csv',
                                         'tables/pooled_oos_attribution.csv')]
    result.append(dict(id='MD.attrib.merge', depends=windows, commands=[[code+'aggregate.py']],
                       inputs=files, outputs=outputs, env=extra['env'], resources=extra['resources']))
    extra.update(depends=['MD.attrib.merge'], inputs=outputs)
    result.append(extra)
