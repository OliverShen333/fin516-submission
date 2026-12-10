"""Supplement: unconditional prediction mean, with explicit observation denominators."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from compute import *
rows=[]
matched=pd.read_csv(RES/'tables/monthly_returns.csv',dtype={'theta':str})
for month in MONTHS:
    d=read_month('monthly',month)
    for h in [5,1]:
        a=d[d.h==h]
        for model in ['T23','O23']:
            x=a[f'x_{model}_L1'].to_numpy();g=a.g_L1.to_numpy();ok=np.isfinite(g)
            ref=matched[(matched.month==month)&(matched.h==h)&(matched.model==model)&(matched.theta=='all')].iloc[0]
            assert len(a)==ref.n_events and ok.sum()==ref.n and abs(g[ok].mean()-ref.mean_g)<1e-9
            row=dict(month=month,h=h,model=model,n_events=len(a),n_prediction=int(np.isfinite(x).sum()),n_actual=int(ok.sum()),mean_x_all=float(np.mean(x[np.isfinite(x)])),mean_x_observed=ref.mean_x)
            for c in ['mean_g','mean_g_lo','mean_g_hi','mean_log','mean_log_lo','mean_log_hi']:row[c]=ref[c]
            rows.append(row)
write(pd.DataFrame(rows),'monthly_all_events.csv')
print('UNCONDITIONAL',len(rows),flush=True)
