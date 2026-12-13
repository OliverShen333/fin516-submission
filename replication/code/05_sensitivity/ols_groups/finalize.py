"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Assemble delivery and perform strict upstream reconciliation under Slurm."""
from run import *
import hashlib

def main():
    assert os.environ.get('SLURM_JOB_ID')
    sources = ['code/final23_models/common.py', 'code/final23_models/signal_wf_v9_original.py', 'code/final23_diag/evaluate.py', 'code/final23_diag/fast_bootstrap.py', 'code/referee_pkg1/fit.py', 'code/referee_pkg1/common_ref.py', 'code/referee_pkg1/evaluate_a.py', 'code/referee_pkg2/trees.py', 'code/referee_pkg2/c_tables.py', 'results/2026-12-06_referee_pkg1/tables/A_baselines.csv', 'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv', 'results/2026-12-05_final23_diag/tables/tree_group_retrain.csv', 'results/2026-12-05_final23_diag/tables/funding_ols_h5.csv', 'results/2026-12-06_referee_pkg2/tables/C_group_retrain_2026.csv']
    (RES / 'checks/source_manifest.json').write_text(json.dumps({p: hashlib.sha256((BASE / p).read_bytes()).hexdigest() for p in sources}, indent=2))
    samples = ['2021-2025', '2026']
    files = {'A': 'A_ols_group_removal.csv', 'B': 'B_ols_fine_removal.csv', 'C': 'C_ols_only_models.csv'}
    for (tag, name) in files.items():
        d = pd.concat([pd.read_csv(RES / 'parts' / f'{tag}_{s}.csv') for s in samples], ignore_index=True)
        d.to_csv(RES / 'tables' / name, index=False)
    a = pd.read_csv(RES / 'tables' / files['A'])
    c = pd.read_csv(RES / 'tables' / files['C'])
    b = pd.read_csv(RES / 'tables' / files['B'])
    for (d, expected, unit) in [(a, 80, 'group'), (b, 192, 'group'), (c, 720, 'model')]:
        assert len(d) == expected and (not d.duplicated(['sample', 'subset', 'target', 'scale', unit]).any())
        for lo in [col for col in d if col.endswith('_lo')]:
            hi = lo[:-3] + '_hi'
            assert np.isfinite(d[[lo, hi]].to_numpy()).all() and (d[lo] <= d[hi]).all(), lo
    ex = pd.concat([pd.read_csv(RES / 'parts' / f'extreme_{s}.csv') for s in samples], ignore_index=True)
    ex.to_csv(RES / 'tables/check_constant_extreme.csv', index=False)
    checks = []
    old = pd.read_csv(BASE / 'results/2026-12-06_referee_pkg1/tables/A_baselines.csv')
    old = old[(old.period == 'ALL') & old.model.isin(['dev_only', 'ret_only', 'dev_ret', 'O23'])]
    for (_, r) in c[(c['sample'] == '2021-2025') & c.model.isin(['dev_only', 'ret_only', 'dev_ret', 'O23'])].iterrows():
        role = {'cs': 'CS', 'cp': 'CP'}.get(r.target, r.target)
        z = old[(old.driver == r.subset) & (old.role == role) & (old.scale == r.scale) & (old.model == r.model)].iloc[0]
        for metric in ['ic', 'r2_centered', 'ic_lo', 'ic_hi', 'r2_centered_lo', 'r2_centered_hi']:
            err = abs(r[metric] - z[metric])
            checks.append(dict(source='pkg1', sample=r['sample'], subset=r.subset, target=r.target, scale=r.scale, model=r.model, metric=metric, new=r[metric], reference=z[metric], error=err, passed=err <= 1e-09))
        assert r.n == z.n
    old26 = pd.read_csv(BASE / 'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv')
    old26 = old26[(old26.protocol == 'A') & (old26.month == 'ALL') & (old26.horizon == 5) & (old26.model == 'O23')]
    for (_, r) in c[(c['sample'] == '2026') & (c.model == 'O23') & c.target.isin(['following', 'leading'])].iterrows():
        z = old26[(old26.driver == r.subset) & (old26.role == r.target) & (old26.scale == r.scale)].iloc[0]
        for metric in ['ic', 'r2_centered']:
            err = abs(r[metric] - z[metric])
            checks.append(dict(source='oos2026', sample=r['sample'], subset=r.subset, target=r.target, scale=r.scale, model=r.model, metric=metric, new=r[metric], reference=z[metric], error=err, passed=err <= 1e-09))
        assert r.n == z.n
    for (sample, path, subset) in [('2021-2025', 'results/2026-12-05_final23_diag/tables/tree_group_retrain.csv', 'ALL'), ('2026', 'results/2026-12-06_referee_pkg2/tables/C_group_retrain_2026.csv', 'combined')]:
        old = pd.read_csv(BASE / path, dtype={'period': str})
        for (_, r) in a[(a['sample'] == sample) & (a.subset == subset)].iterrows():
            z = old[(old.period == ('ALL' if sample == '2021-2025' else '2026')) & (old.target == f'Y_{r.target}_{r.scale}') & (old['drop'] == r.group)].iloc[0]
            checks.append(dict(source='tree_event_count', sample=sample, subset=subset, target=r.target, scale=r.scale, model=r.group, metric='n', new=r.n, reference=z.n, error=abs(r.n - z.n), passed=r.n == z.n))
    funding = pd.read_csv(BASE / 'results/2026-12-05_final23_diag/tables/funding_ols_h5.csv')
    for (_, r) in a[(a['sample'] == '2021-2025') & (a.subset == 'ALL') & (a.group == 'FUND')].iterrows():
        z = funding[(funding.period == 'ALL') & (funding.subset == 'ALL') & (funding.target == f'Y_{r.target}_{r.scale}')].iloc[0]
        pairs = [('delta_r2_pp', 'delta_r2', 100), ('delta_r2_pp_lo', 'delta_r2_lo', 100), ('delta_r2_pp_hi', 'delta_r2_hi', 100)] + [(k, k, 1) for k in ['ic_full', 'ic_drop', 'delta_ic', 'delta_ic_lo', 'delta_ic_hi']]
        for (newkey, oldkey, mult) in pairs:
            val = z[oldkey] * mult
            err = abs(r[newkey] - val)
            checks.append(dict(source='original_funding_ols_bootstrap', sample=r['sample'], subset=r.subset, target=r.target, scale=r.scale, model='FUND', metric=newkey, new=r[newkey], reference=val, error=err, passed=err <= 1e-09))
    checks = pd.DataFrame(checks)
    checks.to_csv(RES / 'tables/check_reconciliation.csv', index=False)
    audits = pd.DataFrame([q for m in MONTHS for q in json.loads((RES / 'checks' / f'fit_{m}.json').read_text())['audits']])
    audits.to_csv(RES / 'tables/check_monthly_prediction_parity.csv', index=False)
    counts = a.groupby(['sample', 'subset']).n.first().to_dict()
    assert checks.passed.all() and audits.passed.all()
if __name__ == '__main__':
    main()
