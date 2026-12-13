"""Schedule the existing replacement commands without changing their step numbers."""
ROOT = 'data:derived/signal_dataset_v1/wf_v28_rerun23_models_features/'
RESULT = 'results/2026-12-05_rerun23_models_features'


def records(plan, months):
    steps = []
    previous = []

    def phase(indices, outputs=None):
        nonlocal previous
        current = []
        for group in indices:
            name = str(group[0])
            current.append(name)
            task = dict(id=name, depends=previous, commands=[
                ['code/03_features_models/final23_models/pipeline.py', '--stage', 'replacement',
                 '--step', str(i)] for i in group])
            if outputs is None:
                # These phases run alone. They produce a mix of tables, checks
                # and manifests under the same roots as earlier phases.
                task.update(outputs=[ROOT, RESULT], capture_changes=True)
            else:
                task.update(outputs=outputs(int(plan[group[0]]['args'][-1])))
            steps.append(task)
        previous = current

    def indices(script, mode=None):
        return [i for i, t in enumerate(plan) if t['script'] == script+'.py' and
                (mode is None or t['args'][0] == mode)]

    def legacy(k):
        files = [f'checks/B_path_{k+1}.csv', f'legacy/B/sel/win{k:02d}.pkl',
                 f'legacy/B/checks/inputs_win{k:02d}.json']
        if k:  # The pilot already owns January 2021 C.
            m = months[k]
            files += [f'legacy/C/input_manifests/{m}.json', f'legacy/C/timing/{m}.json']
            for h in (5, 60):
                files.append(f'checks/C_metrics_{m}_{h}.csv')
                files += [f'legacy/C/tasks/{m}_h{h}_{suffix}' for suffix in
                          ('main_preds.parquet', 'coef.csv', 'metrics.csv')]
                for scale in ('norm', 'bps'):
                    files += [f'legacy/C/diagnostics/{m}_h{h}_{scale}.{ext}' for ext in ('json', 'npz')]
                    files += [f'checks/C_diag_{m}_{h}_{scale}_{field}.csv' for field in ('corr', 'vif')]
        return [ROOT+p for p in files]

    def final(k):
        m = months[k]
        files = [f'checks/inputs_final23_{rule}_{m}.json' for rule in ('K1', 'K5')]
        files += [f'final23/B/sel/win{k:02d}.pkl', f'final23/trials_{m}.csv',
                  f'checks/final23_O23_{m}.csv', f'checks/final23_leakage_{m}.json',
                  f'final23_fit_{m}/fit_events']
        for h in (1, 5):
            files += [f'final23/{prefix}_{m}_h{h}.parquet' for prefix in ('A', 'D_K1')]
        for protocol, horizons in [('K5S', (1, 5)), ('K5_legacy_protocol', (5, 60))]:
            for h in horizons:
                files.append(f'final23/C_{protocol}_{m}_h{h}.parquet')
                files += [f'final23/C/{protocol}/diagnostics/{m}_h{h}_{scale}.{ext}'
                          for scale in ('norm', 'bps') for ext in ('json', 'npz')]
        return [ROOT+p for p in files]

    phase([indices('reproduce', 'pilot')])
    phase([[i] for i in indices('legacy_window')], legacy)
    phase([[i] for i in indices('reproduce', 'A')],
          lambda k: [ROOT+f'checks/A_metrics_{k}.csv', ROOT+f'legacy/A_metrics_{k}.csv'])
    phase([indices('legacy_tables')+indices('d_tolerance')+indices('finish_legacy')])
    phase([indices('final', 'select')])
    phase([[i] for i in indices('final', 'month')], final)
    phase([[i] for i in indices('aggregate', 'A')],
          lambda k: [ROOT+f'eval/A_{k}.csv', ROOT+f'eval/A_feature_delta_{k}.csv'])
    phase([list(range(indices('aggregate', 'B')[0], len(plan)))])
    used = [int(c[-1]) for t in steps for c in t['commands']]
    if used != list(range(len(plan))):
        raise ValueError('Replacement plan changed')
    return steps
