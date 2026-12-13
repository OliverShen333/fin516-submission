"""general-model stage stage entry point and explicit task list; scheduling belongs to launcher."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
sys.dont_write_bytecode = True

PACKAGE = next(p for p in Path(__file__).resolve().parents if (p / 'config.py').is_file())
sys.path.insert(0, str(PACKAGE))

MODELS = PACKAGE / 'code/03_features_models'
MONTHS = [f'{y}-{m:02d}' for y in range(2020, 2026) for m in range(1, 13)]
ALL = MONTHS[12:]
NAMES = {'H18': ('general_v18', 'wf_v18_unified'),
         'tree': ('general23', 'wf_v23_general23'),
         'mlp': ('gmlp23', 'wf_v25_gmlp23')}


def run(package, script, *args, env=None):
    merged = dict(os.environ, **(env or {}))
    merged.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    logs = config.WORK_DIR / 'logs/general_models'
    logs.mkdir(parents=True, exist_ok=True)
    tag = '-'.join([package, script.removesuffix('.py'), *map(str, args)])
    command = [config.PYTHON, '-u', str(MODELS / package / script), *map(str, args)]
    subprocess.run(['/usr/bin/time', '-v', '-o', str(logs / f'{tag}.time'), *command],
                   env=merged, check=True)


def combos(kind):
    if kind == 'mlp':
        return [(h, a, s, m) for h in [1, 5] for a in ['cs', 'cp', 'rs', 'rp']
                for s in ['bps', 'norm'] for m in (['M1'] if a in ['cs', 'cp'] else ['M2'])
                if m != 'M2' or h == 5]
    return [(h, a, s, m) for h in [1, 5] for a in ['cs', 'cp', 'rs', 'rp']
            for s in ['bps', 'norm'] for m in
            (['L0', 'L1', 'L2', 'T1', 'T3'] if a in ['cs', 'cp'] else ['L3a', 'L3', 'T2'])]


def tasks(stage, months):
    """JSON records have argv, dependencies, outputs and per-task resources."""
    here = str(Path(__file__).relative_to(PACKAGE.parent))
    records = []

    def add(name, args, deps, outputs, cpus=4, memory='32G', seconds=10800):
        records.append(dict(id=name, argv=[os.environ.get('FIN516_PYTHON', sys.executable), here, *args], dependencies=deps,
                            outputs=outputs, cpus=cpus, memory=memory, time_seconds=seconds))

    if stage == 'G':
        for mo in months:
            add('G-' + mo, ['G', '--month', mo], [],
                [f'data:derived/general_dataset_v2_K5S/{mo}.parquet',
                 f'data:derived/general_dataset_v2_K5S/qc/{mo}.json'], 1, '8G', 1800)
            k = MONTHS.index(mo)
            records[-1]['input_months'] = [mo]
            records[-1]['padding_months'] = MONTHS[max(0, k-1):k] + MONTHS[k+1:k+2]
    elif stage == 'H18':
        for mo in months:
            add('H18-' + mo, ['H18', '--month', mo], [],
                [f'data:derived/signal_dataset_v1/wf_v18_unified/preds/{mo}.parquet',
                 f'data:derived/signal_dataset_v1/wf_v18_unified/timing/{mo}.json'] +
                [f'data:derived/signal_dataset_v1/wf_v18_unified/{folder}/{mo}.csv'
                 for folder in ['trials', 'coef', 'diag', 'importance', 'leakage', 'symmetry']], 8)
            k = ALL.index(mo)
            records[-1]['input_months'] = MONTHS[k:k+13]
    elif stage == 'GM':
        for scale in ['bps', 'norm']:
            add('select-' + scale, ['select', '--scale', scale], [],
                [f'results:2026-12-05_gmlp23/architecture_{scale}.json',
                 f'data:derived/signal_dataset_v1/wf_v25_gmlp23/selection/{scale}.json',
                 f'data:derived/signal_dataset_v1/wf_v25_gmlp23/inputs/selection_{scale}.json'])
            records[-1]['input_months'] = MONTHS[:12]
        for kind in ['tree', 'mlp']:
            fitids = []
            for mo in months:
                name = kind + '-' + mo
                fitids.append(name)
                base = f'data:derived/signal_dataset_v1/{NAMES[kind][1]}'
                outputs = [f'{base}/preds/{mo}.parquet', f'{base}/metrics/monthly/{mo}.csv',
                           f'{base}/metrics/monthly/{mo}_details.csv']
                if kind == 'tree':
                    outputs += [f'{base}/{folder}/{mo}.csv' for folder in
                                ['trials', 'coef', 'diag', 'importance', 'leakage', 'symmetry']]
                    outputs += [f'{base}/timing/{mo}.json']
                    if mo == '2021-01':
                        outputs += [f'{base}/checks/{mo}_{check}.json' for check in ['lstsq', 'v18_parity']]
                else:
                    outputs += [f'{base}/checks/{mo}.json', f'{base}/inputs/{mo}.json']
                    outputs += [f'{base}/weights/{mo}_{model}_h{h}_{scale}.npz' for model, h in
                                [('M1', 1), ('M1', 5), ('M2', 5)] for scale in ['bps', 'norm']]
                add(name, [kind, '--month', mo], ['select-bps', 'select-norm'] if kind == 'mlp' else [],
                    outputs)
                k = ALL.index(mo)
                records[-1]['input_months'] = MONTHS[k:k+13]
            posts = []
            for k, (h, _, _, model) in enumerate(combos(kind)):
                if model == 'T2' and h == 1:
                    continue
                name = f'{kind}-post-{k}'
                posts.append(name)
                deps = fitids + (['tree-reduce'] if kind == 'mlp' else [])
                base = f'data:derived/signal_dataset_v1/{NAMES[kind][1]}'
                outputs = [f'{base}/metrics/period/{k}.csv', f'{base}/metrics/period/{k}_details.csv',
                           f'{base}/cont/jump_{k}.csv', f'{base}/cont/curve_{k}.csv',
                           f'{base}/cont/event_vs_grid_{k}.csv', f'{base}/drivers/{k}.csv.gz']
                if kind == 'tree' or model == 'M1':
                    outputs.append(f'{base}/comparison/{k}.csv')
                add(name, ['post', '--kind', kind, '--index', str(k), '--months', ','.join(months)],
                    deps, outputs,
                    1, '8G' if len(months) == 1 else '32G', 3600 if len(months) == 1 else 10800)
            base = f'results:2026-12-05_{"general23" if kind == "tree" else "gmlp23"}/tables'
            outputs = [f'{base}/{name}.csv' for name in ['jump', 'curve_fine', 'event_vs_grid',
                                                        'gross_space', 'symmetry', 'leakage']]
            outputs += [f'{base}/{name}.csv.gz' for name in ['period_metrics', 'monthly_metrics',
                                                            'period_details', 'driver_metrics']]
            if kind == 'tree':
                outputs += [f'{base}/{name}.csv' for name in ['headline_wide', 'versus_v18',
                                                             'importance_by_bin', 'coef_summary',
                                                             'row_reconciliation']]
                outputs += [f'{base}/acceptance.json']
            else:
                outputs += [f'{base}/{name}.csv' for name in ['mlp_vs_t1', 'training_trials',
                                                             'training_windows', 'sampling',
                                                             'architecture_trials', 'summary']]
                outputs += [f'{base}/acceptance.json']
            add(kind + '-reduce', ['reduce', '--kind', kind, '--months', ','.join(months)],
                posts, outputs,
                1, '16G', 3600)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['G', 'H18', 'GM', 'tree', 'mlp', 'select', 'post', 'reduce'])
    parser.add_argument('--month')
    parser.add_argument('--months')
    parser.add_argument('--scale', choices=['bps', 'norm'])
    parser.add_argument('--kind', choices=['H18', 'tree', 'mlp'], default='tree')
    parser.add_argument('--index', type=int)
    parser.add_argument('--tasks', action='store_true')
    args = parser.parse_args()
    task = json.loads(os.environ.get('FIN516_TASK_JSON', '{}'))
    months = (args.months.split(',') if args.months else task.get('months')) or (MONTHS if args.stage == 'G' else ALL)
    if args.month:
        months = [args.month]
    allowed = MONTHS if args.stage == 'G' else ALL
    if not months or len(set(months)) != len(months) or any(m not in allowed for m in months):
        parser.error('Expected distinct development months in chronological order')
    if months != sorted(months):
        parser.error('Months must be chronological')
    if args.tasks:
        print(json.dumps(tasks(args.stage, months), indent=2))
        return
    missing = [key for key in ['FIN516_DATA_DIR', 'FIN516_RESULTS_DIR', 'FIN516_WORK_DIR']
               if not os.environ.get(key)]
    if missing:
        parser.error('Explicit writable roots are required: ' + ', '.join(missing))
    global config
    import config
    if config.RESULTS_DIR == PACKAGE / 'stored_results':
        parser.error('Numerical stages require a new results root')
    for directory in [config.DATA_DIR / 'derived/signal_dataset_v1', config.RESULTS_DIR,
                      config.WORK_DIR / 'logs/general_models']:
        directory.mkdir(parents=True, exist_ok=True)
    if args.stage == 'G':
        for mo in months:
            run('', 'general_build.py', MONTHS.index(mo))
    elif args.stage in NAMES:
        package, folder = NAMES[args.stage]
        for mo in months:
            k = ALL.index(mo)
            if args.stage == 'mlp':
                run(package, 'run.py', 'fit', k)
            else:
                env = dict(SLURM_ARRAY_TASK_ID=str(k), G23_ACCEPT='1' if k == 0 else '0',
                           V18_MODELS='L0,L1,L2,L3a,L3,T1,T2,T3', V18_TREE_H='5,1',
                           V18_T2_H='5', V18_MAXIT='300' if args.stage == 'H18' else '600',
                           V18_IMPORTANCE='1', V18_NOSAMPLE='0', G23_SCALES='bps,norm', G23_OLD='0',
                           V18_OUT='signal_dataset_v1/' + folder)
                run(package, 'fit18.py' if args.stage == 'H18' else 'fit23.py', k, env=env)
            if args.stage != 'H18':
                run(package, 'eval18.py', 'month', months.index(mo),
                    env={'V18_MONTHS': ','.join(months), 'V18_DIR': folder})
    elif args.stage == 'select':
        if not args.scale:
            parser.error('select requires --scale')
        run('gmlp23', 'run.py', 'select', args.scale)
    elif args.stage == 'post':
        if args.index is None:
            parser.error('post requires --index')
        package, folder = NAMES[args.kind]
        (config.DATA_DIR / 'derived/signal_dataset_v1' / folder / 'cont').mkdir(parents=True, exist_ok=True)
        env = {'V18_MONTHS': ','.join(months), 'SLURM_ARRAY_TASK_ID': str(args.index), 'V18_DIR': folder}
        if args.kind == 'mlp':
            run(package, 'post.py', args.index, env=env)
        else:
            run(package, 'eval18.py', 'period', args.index, env=env)
            run(package, 'cont18.py', args.index, env=env)
            if args.kind == 'tree':
                run(package, 'compare23.py', args.index, env=env)
                run(package, 'driver23.py', args.index, env=env)
    elif args.stage == 'reduce':
        package, folder = NAMES[args.kind]
        dated = {'H18': '2026-12-04_general_unified', 'tree': '2026-12-05_general23',
                 'mlp': '2026-12-05_gmlp23'}[args.kind]
        env = {'V18_MONTHS': ','.join(months), 'V18_DIR': folder,
               'V18_TABLES': str(config.RESULTS_DIR / dated / 'tables')}
        if args.kind == 'mlp':
            run(package, 'reduce.py', env=env)
            run(package, 'verify.py', env=env)
        else:
            run(package, 'merge18.py', env=env)
            run(package, 'analyze18.py', env=env)
            if args.kind == 'tree':
                run(package, 'verify.py', env=env)
    elif args.stage == 'GM':
        parser.error('GM must be scheduled from the explicit --tasks graph; nested submission is forbidden')


if __name__ == '__main__':
    main()
