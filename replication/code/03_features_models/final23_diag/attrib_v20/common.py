from pathlib import Path
import os,sys,json,time,ast,threading
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Lasso
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
import config
sys.path.insert(0,config.resolve('legacy','scripts'))
from signal_io import load_dev, DEV_MONTHS, ROOT
OUT=ROOT/'wf_v20_attrib'
RESULT=config.RESULTS_DIR/'2026-12-04_feature_attribution'
for directory in [OUT/'checks',OUT/'tasks',OUT/'timing',RESULT/'tables']:
 directory.mkdir(parents=True,exist_ok=True)
PARITY=True
RAW = ['event_id', 'month', 'day', 'start', 'sign', 'driver', 'sigma0', 'D', 'log_D', 'log_sigma0', 'q', 'spot_push_bps', 'perp_push_bps', 'formation_seconds', 'formation_has_gap', 'form_spot_imbalance', 'form_perp_imbalance', 'pre_vol_bps', 'pre_spot_quote_per_second', 'pre_perp_quote_per_second', 'pre_spot_imbalance', 'pre_perp_imbalance', 'pre_pair_active_pct', 'overlaps_prior_event', 'same_second_reversal', 'same_second_reentry', 'funding_valid', 'funding_bps', 'to_settlement_s']
GRP = {'DEV': ['log_D', 'log_sigma0', 'sign'], 'B': [f's{k}' for k in range(1, 6)] + [f'p{k}' for k in range(1, 6)], 'B1s': [f's{k}_1s' for k in range(1, 6)] + [f'p{k}_1s' for k in range(1, 6)], 'FORM': ['q', 'drv_spot', 'drv_perp', 'spot_push', 'perp_push', 'log_form_s', 'gap', 'form_spot_imb', 'form_perp_imb'], 'STATE': ['log_pre_vol', 'act_common', 'act_ratio', 'pre_spot_imb', 'pre_perp_imb', 'pair_active', 'overlaps_prior_event', 'same_second_reversal', 'same_second_reentry'], 'FUND': ['fund', 'fund_x_sign', 'near30', 'log_to_settle', 'fund_valid'], 'DRV': ['q', 'drv_spot', 'drv_perp'], 'ROLE': [f'ini{k}' for k in range(1, 6)] + [f'fol{k}' for k in range(1, 6)]}
def build(e, norm, h):
    nz = e.D.to_numpy() if norm else 1.0
    sg = e.sign.to_numpy()
    f = {}
    for k in range(1, 6):
        f[f's{k}'] = e[f's{k}_h{h}'].to_numpy() * sg / nz
        f[f'p{k}'] = e[f'p{k}_h{h}'].to_numpy() * sg / nz
        f[f's{k}_1s'] = e[f's{k}_h1'].to_numpy() * sg / nz
        f[f'p{k}_1s'] = e[f'p{k}_h1'].to_numpy() * sg / nz
    f['log_D'] = e.log_D
    f['log_sigma0'] = e.log_sigma0
    f['sign'] = e.sign
    f['q'] = e.q
    f['drv_spot'] = (e.driver == 'spot_dominant').astype(float)
    f['drv_perp'] = (e.driver == 'perp_dominant').astype(float)
    f['spot_push'] = e.spot_push_bps / nz
    f['perp_push'] = e.perp_push_bps / nz
    f['log_form_s'] = np.log1p(e.formation_seconds)
    f['gap'] = e.formation_has_gap.astype(float)
    f['form_spot_imb'] = e.form_spot_imbalance
    f['form_perp_imb'] = e.form_perp_imbalance
    sq = np.log1p(e.pre_spot_quote_per_second)
    pq = np.log1p(e.pre_perp_quote_per_second)
    f['log_pre_vol'] = np.log1p(e.pre_vol_bps)
    f['act_common'] = 0.5 * (sq + pq)
    f['act_ratio'] = pq - sq
    f['pre_spot_imb'] = e.pre_spot_imbalance
    f['pre_perp_imb'] = e.pre_perp_imbalance
    f['pair_active'] = e.pre_pair_active_pct
    for c in ['overlaps_prior_event', 'same_second_reversal', 'same_second_reentry']:
        f[c] = e[c].astype(float)
    fv = e.funding_valid.astype(bool)
    fb = np.where(fv, e.funding_bps, np.nan)
    f['fund'] = fb
    f['fund_x_sign'] = fb * e.sign
    f['near30'] = (e.to_settlement_s <= 1800).astype(float)
    f['log_to_settle'] = np.log1p(e.to_settlement_s)
    f['fund_valid'] = fv.astype(float)
    spotled = e.q.to_numpy(float) >= 0.5
    for k in range(1, 6):
        f[f'ini{k}'] = np.where(spotled, f[f's{k}_1s'], f[f'p{k}_1s'])
        f[f'fol{k}'] = np.where(spotled, f[f'p{k}_1s'], f[f's{k}_1s'])
    if not PARITY:
        f['log_age_max_s'] = np.log1p(e[f'age_max_s_h{h}'])
        f['log_age_max_p'] = np.log1p(e[f'age_max_p_h{h}'])
    return pd.DataFrame(f)
def solve_gram(G, b):
    """Minimum-norm solution of the normal equations via a symmetric eigen decomposition (equals the lstsq minimum-norm OLS solution when the
    design has exactly collinear columns, e.g. identical missing-value indicators). Near-singular but full-rank cases (condition > 1e9) are handled by the caller with lstsq."""
    (w, V) = np.linalg.eigh(G)
    cut = 1e-12 * w.max()
    keep = w > cut
    nz = w[keep]
    cond = w.max() / nz.min() if keep.any() else np.inf
    if cond > 1000000000.0:
        return (None, int((~keep).sum()))
    inv = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    return (V @ (inv * (V.T @ b)), int((~keep).sum()))
FULL=GRP['B1s']+GRP['DEV']+GRP['FORM']+GRP['STATE']+GRP['FUND']
GROUPS={'DEV':GRP['DEV'],'SPOT_LAGS':GRP['B1s'][:5],'PERP_LAGS':GRP['B1s'][5:],'DRV':GRP['DRV'],'FORM_REST':[c for c in GRP['FORM'] if c not in GRP['DRV']],'STATE':GRP['STATE'],'FUND':GRP['FUND'],'RECENT1S':['s1_1s','p1_1s']}
MONTHS=DEV_MONTHS[12:]
PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
def write_json(p,obj):
 with Path(p).open('w') as f:json.dump(obj,f,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))
def load(months,tag,selection=False):
 assert all('2020-01'<=m<='2025-12' for m in months)
 if selection:assert max(months)<='2020-12'
 write_json(OUT/'checks'/f'inputs_{tag}.json',{'months':months,'selection_2020_only':selection,'paths':[str(ROOT/('dev' if m<'2025' else 'lockbox_2025')/(m+'.parquet')) for m in months]+[str(ROOT/'lags_v4/K5'/(m+'.parquet')) for m in months]})
 print('READ_MONTHS',tag,months,'MAX',max(months),flush=True)
 e=load_dev(RAW,months)
 cols=['event_id']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+[f'{n}_h{h}' for h in [1,5] for n in ['ys','yp','hist_ok']]
 lag=pd.concat([pd.read_parquet(ROOT/'lags_v4/K5'/f'{m}.parquet',columns=cols) for m in months],ignore_index=True)
 e=e.merge(lag,on='event_id',validate='one_to_one');raw_ends=e.groupby('month').start.max().to_dict()
 eligible=e.hist_ok_h1.to_numpy(bool)&(e.start.to_numpy()+5<=int(pd.Timestamp('2025-12-31 23:59:59',tz='UTC').timestamp()))
 e=e.loc[eligible].reset_index(drop=True);e.attrs['raw_month_ends']=raw_ends
 assert e.event_id.is_unique
 assert np.isfinite(e[[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]]).all().all()
 return e
def trainmask(e,months):
 m=e.month.isin(months).to_numpy();cut=max(e.attrs.get('raw_month_ends',{}).get(month,int(e.loc[e.month==month,'start'].max())) for month in months)-3600
 return m&(e.start.to_numpy()<=cut)
def targets(e,h):
 s=e.sign.to_numpy();cs=s*e[f'ys_h{h}'].to_numpy();cp=-s*e[f'yp_h{h}'].to_numpy()
 return {'Y_cs_norm':cs/e.D.to_numpy(),'Y_cp_norm':cp/e.D.to_numpy(),'Y_cs_bps':cs,'Y_cp_bps':cp}
class Prep:
 def fit(self,X,m):
  self.par={};self.names=['intercept'];self.owners=['intercept']
  for c in FULL:
   v=X[c].to_numpy(float)[m];fin=np.isfinite(v);med=np.median(v[fin]) if fin.any() else 0.;v=np.where(fin,v,med);lo,hi=np.quantile(v,[.005,.995]);v=np.clip(v,lo,hi);mu=v.mean();sd=v.std() or 1.;flag=(~fin).any() and c!='fund_valid'
   self.par[c]=(med,lo,hi,mu,sd,flag);self.names.append(c);self.owners.append(c)
   if flag:self.names.append('miss_'+c);self.owners.append(c)
  return self
 def transform(self,X,m):
  out=[np.ones(m.sum())]
  for c,(med,lo,hi,mu,sd,flag) in self.par.items():
   v=X[c].to_numpy(float)[m];miss=~np.isfinite(v);out.append((np.clip(np.where(miss,med,v),lo,hi)-mu)/sd)
   if flag:out.append(miss.astype(float))
  return np.column_stack(out)
 def indices(self,cols,Z):return [0]+[i for i in range(1,len(self.names)) if self.owners[i] in cols and Z[:,i].std()>1e-12]
def clipy(y):
 lo,hi=np.quantile(y,[.01,.99]);return np.clip(y,lo,hi)
