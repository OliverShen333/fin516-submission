"""Explicit native S1/S2 command order, retaining the original task indices."""
from stage_resources import time_seconds


def records(stage, smoke=False):
    result = []
    previous = []

    def phase(family, script, args=(), count=1, cpus=None):
        nonlocal previous
        cpus=cpus or (2 if stage=='S1' else 1)
        current = []
        for index in range(count):
            name = f'{family}.{script}.{len(result)}'
            result.append(dict(id=name, depends=list(previous), commands=[
                [f'code/05_sensitivity/{family}/{script}.py', *map(str, args)]],
                env=dict(SLURM_ARRAY_TASK_ID=str(index),OPENBLAS_NUM_THREADS=str(cpus),
                         OMP_NUM_THREADS=str(cpus),MKL_NUM_THREADS=str(cpus),NUMEXPR_NUM_THREADS='1'),
                resources=dict(cpus=cpus, mem='16G', time_seconds=time_seconds(stage))))
            current.append(name)
        previous = current

    if smoke:
        # These native reductions require multiyear period cells and 2026 forecasts.
        # The runtime emits an actionable unavailable report, never a success receipt.
        return [dict(id='full-calendar-required', commands=[], requires_full_calendar=True)]
    if stage == 'S1':
        phase('supp23', 'run', ['cache'])
        phase('supp23', 'run', ['pilot'])
        phase('supp23', 'run', ['fit'], 20)
        phase('supp23', 'aggregate', ['part'], 5)
        phase('supp23', 'composition', [], 2)
        phase('supp23', 'aggregate', ['finish'])
        for mode in ['A', 'C', 'D', 'E']:
            phase('rerun23_lead', 'legacy_gate', [mode])
            if mode == 'A':
                driver_gate(result[-1])
        phase('rerun23_lead', 'fit', ['Apilot'])
        phase('rerun23_lead', 'fit', ['A'], 30)
        phase('rerun23_lead', 'fit', ['Dpilot'])
        phase('rerun23_lead', 'fit', ['D'])
        for feature in ['legacy', 'final23']:
            phase('rerun23_lead', 'monthly', ['months', feature], 20)
            phase('rerun23_lead', 'monthly', ['stats', feature], 12)
            phase('rerun23_lead', 'monthly', ['merge', feature])
        phase('rerun23_lead', 'periods', ['part'], 4)
        phase('rerun23_lead', 'periods', ['merge'])
        phase('rerun23_lead', 'ic_increment')
        phase('rerun23_lead', 'legacy_gate', ['Efinal'])
        for mode in ['A', 'B', 'C', 'D', 'E']:
            phase('rerun23_lead', 'aggregate', [mode])
    elif stage == 'S2':
        phase('lead_ic2026', 'compute')
        phase('ic2124', 'compute', ['pilot'])
        phase('ic2124', 'compute', ['full'])
        for family in ['slopes_direct', 'role_lags']:
            phase(family, 'run', ['fit'], 8)
            phase(family, 'run', ['eval'], 8)
            phase(family, 'finalize')
        phase('pred_fall', 'compute', ['pilot'])
        phase('pred_fall', 'compute', ['full'])
        for script in ['diagnose_E', 'recover_E', 'supplement', 'finalize']:
            phase('pred_fall', script)
        phase('scale_diag', 'run', ['cuts'])
        phase('scale_diag', 'run', ['core'], 48)
        phase('scale_diag', 'table', ['fit2026'], 11)
        phase('scale_diag', 'table', ['table'], 12)
        phase('scale_diag', 'decompose', [], 2)
        phase('scale_diag', 'finalize')
        phase('scale_diag', 'verify')
        phase('leg_data', 'run', [], 79)
        phase('leg_data', 'finalize')
        phase('lead_d_base', 'compute', ['fit'], 71)
        phase('lead_d_base', 'compute', ['aggregate'])
        phase('block_sens', 'compute')
        phase('sensitivity', 'compute')
        phase('sensitivity', 'leader_P1')
        phase('ratio_robust', 'compute', ['pilot'])
        for period in ['P1','P2','P3a','P3b','P3c','2026']:
            phase('ratio_robust', 'compute', [period])
        phase('ratio_robust', 'finalize')
        # The paper-window P1 rewrite of the label tables (finish.py), the delivery audit (closeout.py) and the
        # reconciliation of ratio_robust with the rewritten tables run as one all-or-nothing step inside this task.
        # It keeps the recorded singleton index and receipt name, so no later S2 group shifts.
        result[-1]['commands'] = [['code/05_sensitivity/sensitivity/finish_chain.py']]
        phase('od_interact', 'run', ['fit'], 71)
        phase('od_interact', 'run', ['eval'], 10)
        phase('od_interact', 'finalize')
        phase('p2_spotled', 'run')
        phase('zero_share', 'count')
        phase('binance_tick', 'compute', ['--task','0','--days','1','--pilot'])
        phase('binance_tick', 'compute', [], 14)
        phase('binance_tick', 'assemble')
        phase('binance_tick', 'inspect_subtick')
        phase('binance_tick', 'assemble')
        phase('event_def_sens', 'pilot')
        phase('event_def_sens', 'event_def_pipeline', ['base'])
        phase('event_def_sens', 'models', ['base'], 71, 4)
        phase('event_def_sens', 'summarize', ['base'])
        phase('event_def_sens', 'cost')
        phase('event_def_sens', 'event_def_pipeline', ['variants'], 6)
        phase('event_def_sens', 'models', ['variants'], 72, 4)
        phase('event_def_sens', 'summarize', ['variants'], 6)
        phase('event_def_sens', 'boundary')
        phase('event_def_sens', 'finish')
        phase('ffill_entry', 'ffill_pipeline', ['build'], 24, 4)
        phase('ffill_entry', 'ffill_pipeline', ['fit'], 71, 4)
        phase('ffill_entry', 'evaluate', [], 9)
        phase('ffill_entry', 'finish')
    else:
        raise ValueError(stage)
    return result


def driver_gate(task):
    """Keep the existing singleton and its receipt key on partially run plans."""
    base = 'results/2026-12-02_driver_asymmetry/'
    data = 'data:derived/signal_dataset_v1/'
    wrapper = 'code/05_sensitivity/rerun23_lead/driver_tables.py'
    commands = [[wrapper, 'prepare']]
    outputs = [base + name for name in ('parts/event_counts.csv', 'qc/event_universe.json',
                                        'qc/subset_count_checks.csv')]
    for version, variant in [('A', 'K5'), ('A', 'K1'), ('B', 'K5')]:
        for h in ('1', '5', '10', '30', '60'):
            commands.append(['code/driver_v8/analyze.py', 'part', version, variant, h])
            tag = f'{version}_{variant}_h{h}'
            outputs.extend([base + f'parts/{tag}.csv', base + f'parts/{tag}_counts.csv',
                            base + f'qc/{tag}.json'])
    outputs.extend(base + 'tables/' + name + '.csv' for name in (
        'q_cutpoints', 'q_fixed_intervals', 'asymmetry_by_driver', 'asymmetry_by_driver_period',
        'asymmetry_by_q_bin', 'asymmetry_all', 'asymmetry_refit_by_driver', 'subset_counts',
        'verdict', 'headline'))
    outputs.extend(['results/2026-12-01_missing_data_rule/tables/asymmetry_absolute.csv',
                    data + 'wf_v28_rerun23_lead/checks/A_legacy_pass.json',
                    'results/2026-12-05_rerun23_lead_stability/qc/A_headline.csv'])
    task.update(commands=commands + [[wrapper, 'merge']] + task['commands'],
                inputs=[data + name for name in ('dev', 'lockbox_2025', 'wf_v4_K5/tasks',
                        'wf_v4_K1/tasks', 'wf_v8_perp_dom/tasks', 'wf_v8_spot_dom/tasks')],
                outputs=outputs, resources=dict(cpus=1, mem='4G', time_seconds=time_seconds('S1')))
    task['env'].update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
