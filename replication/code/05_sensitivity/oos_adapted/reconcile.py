"""Reuse frozen event-alignment checks on retained 2025 predictions and formal A/B."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys,json,hashlib,subprocess
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,_fin_config.resolve('repo', 'code/oos2026'))
from safety import BASE,ROOT,months_between,audit
import acceptance
import pandas as pd,numpy as np
R=BASE/'results/2026-12-06_oos2026_run';O=ROOT/'wf_v30_oos2026'
acceptance.audit=lambda output,label,sample,months,paths:audit(O,label,'oos2026',months,paths)
args=SimpleNamespace(result=R,output=ROOT/'wf_v29_oos2026_drill',sample='oos2026',months=months_between('2025-01','2025-11'))
acceptance.run(args)
rows=[]
for h in [1,5]:
    rows+=acceptance.compare(pd.read_parquet(O/'A/signal'/f'2026-01_h{h}.parquet'),pd.read_parquet(O/'B/signal'/f'2026-01_h{h}.parquet'),f'formal_first_AB_h{h}')
rows+=acceptance.compare(pd.read_parquet(O/'A/monthly/2026-01.parquet'),pd.read_parquet(O/'B/monthly/2026-01.parquet'),'formal_first_AB_delay')
pd.DataFrame(rows).to_csv(R/'tables/prediction_reconciliation_formal_AB.csv',index=False)
assert all(r['passed'] for r in rows)
rows=[]
for mo in months_between('2025-01','2025-11'):
    a=pd.read_parquet(O/'prepared/cache'/(mo+'.parquet'));b=pd.read_parquet(ROOT/'wf_v24_delay23/cache'/(mo+'.parquet'))
    rows+=acceptance.compare(a,b,'prepared_2025_'+mo)
pd.DataFrame(rows).to_csv(R/'tables/prepared_2025_reconciliation.csv',index=False)
assert all(r['passed'] for r in rows)
rows=[]
for p in sorted((BASE/'code/oos2026').glob('*')):
    if not p.is_file():continue
    frozen=subprocess.check_output(['git','-C',str(BASE),'show','32cad10:code/oos2026/'+p.name])
    rows.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),max_abs_error=0,passed=frozen==p.read_bytes()))
pd.DataFrame(rows).to_csv(R/'tables/frozen_code_checks.csv',index=False);assert all(r['passed'] for r in rows)
import test_numeric
test_numeric.RESULT=R;test_numeric.main()
print('RECONCILIATION_COMPLETE',flush=True)
