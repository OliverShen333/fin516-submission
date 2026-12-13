# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Post-hoc descriptive variant: 1-SE rule with SE of the paired fold difference err(alpha)-err(alpha_min). 2020, h=5, main version."""
import pickle,numpy as np,pandas as pd
from common import write_csv
from pathlib import Path
d=pickle.load(open(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v16_lasso/sel/sel2020.pkl'),'rb'));rows=[]
for (ver,scale),res in d.items():
 if ver!='main':continue
 for (h,t),r in res.items():
  e=r['fold_err'];al=r['alphas'];im=r['i_min'];diff=e-e[:,[im]];m=diff.mean(0);se=diff.std(0,ddof=1)/np.sqrt(e.shape[0])
  ok=[j for j in range(len(al)) if m[j]<=se[j]];j=min(ok);kept=sorted(o for o,v in r['nz'].items() if v[j])
  rows.append(dict(h=h,target=t,alpha_min=al[im],alpha_1se_registered=al[r['i_1se']],alpha_1se_paired=al[j],n_kept_registered=sum(v[r['i_1se']] for v in r['nz'].values()),n_kept_paired=len(kept),kept_paired='|'.join(kept),fold_err_ratio_max_over_min=float(e[:,im].max()/e[:,im].min()),mean_abs_se_registered=float(r['cv_se'][im]),mean_se_paired_at_alpha_max=float(se[0])))
write_csv(pd.DataFrame(rows),Path(_fin_config.resolve('repo', 'results/2026-12-04_lasso_path/tables/paired_se_variant_2020.csv')),index=False);print(pd.DataFrame(rows).drop(columns=['kept_paired']).to_string())
print(pd.DataFrame(rows)[['h','target','kept_paired']].to_string())
