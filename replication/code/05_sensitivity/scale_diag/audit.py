"""Final Table 3 conditional-role and neural-net reference checks."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from run import *
import hashlib
assert os.environ.get('SLURM_JOB_ID');quota()
t=pd.read_csv(OUT/'tables/table3_legs_long.csv',float_precision='round_trip')
pm=pd.read_csv(BASE/'results/2026-12-05_final23_models/tables/period_metrics.csv',float_precision='round_trip')
legs=pd.read_csv(BASE/'results/2026-12-05_final23_models/tables/legs_metrics.csv',float_precision='round_trip')
oos=pd.read_csv(BASE/'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv',float_precision='round_trip')
sd=pd.read_csv(BASE/'results/2026-12-08_slopes_direct/tables/A_baselines.csv',float_precision='round_trip')
rl=pd.read_csv(BASE/'results/2026-12-08_role_lags/tables/A_role_lags.csv',float_precision='round_trip')
rows=[]
for _,r in t.iterrows():
    source=None;ref=None
    if r.model=='N23':
        source='period_metrics.csv N23' if r['sample']=='2021-2025' else 'OOS pooled_metrics.csv N23'
        if r['sample']=='2021-2025':
            z=legs if r.driver=='combined' else pm
            role=('spot_leg' if r.role=='CS' else 'perp_leg') if r.driver=='combined' else ('leading' if (r.role=='CS')==(r.driver=='spot_dominant') else 'following')
            ref=z[z.model.eq('N23')&z.period.eq('ALL')&z.month.eq('ALL')&z.horizon.eq(5)&z.driver.eq(r.driver)&z.role.eq(role)&z.scale.eq(r.scale)]
        elif r.driver!='combined':
            role='leading' if (r.role=='CS')==(r.driver=='spot_dominant') else 'following'
            ref=oos[oos.protocol.eq('A')&oos.model.eq('N23')&oos.horizon.eq(5)&oos.month.eq('ALL')&oos.driver.eq(r.driver)&oos.role.eq(role)&oos.scale.eq(r.scale)]
    elif r['sample']=='2021-2025' and r.driver!='combined' and r.model in ['dev_inter','ret_inter','dev_ret_inter','leader_lags_only','follower_lags_only']:
        z=rl if 'lags_only' in r.model else sd;source='role_lags' if z is rl else 'slopes_direct'
        role='leading' if (r.role=='CS')==(r.driver=='spot_dominant') else 'following'
        ref=z[z.model.eq(r.model)&z.period.eq('ALL')&z.horizon.eq(5)&z.driver.eq(r.driver)&z.role.eq(role)&z.scale.eq(r.scale)]
    if ref is None:continue
    assert len(ref)==1,(r['sample'],r.model,r.role,r.scale,r.driver,len(ref))
    q=ref.iloc[0]
    for metric in ['n','ic']:
        delta=r[metric]-q[metric];rows.append(dict(sample=r['sample'],model=r.model,role=r.role,scale=r.scale,driver=r.driver,source=source,metric=metric,diff=delta,passed=abs(delta)<1e-9))
save(pd.DataFrame(rows),'checks/table3_NN_and_role_mapping_reconciliation.csv')
assert rows and all(r['passed'] for r in rows),[r for r in rows if not r['passed']]
p=OUT/'checks/provenance.json';obj=json.loads(p.read_text())
obj['sha256']['code/scale_diag/audit.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
p.write_text(json.dumps(obj,indent=2))
print('FINAL_AUDIT_PASS',len(rows))
