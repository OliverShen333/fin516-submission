# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from evaluate import moments,metrics,evaluate_cell
tm='2021-01';tag=os.environ.get('V13_TAG_PREFIX','pilot_')+tm;p=OUT/'tasks'/f'{tag}_h5.parquet';df=pd.read_parquet(p);checks=[]
for target,model in [('Y_cs_bps','M0'),('Y_cp_norm','M1')]:
 y=df[target+'_actual'].to_numpy();x=df[f'{target}__frozen__{model}'].to_numpy();l0=df[target+'_L0'].to_numpy()
 # Deliberately naive reference uses scalar Python sums, no evaluator helper.
 n=len(y);ym=sum(float(v) for v in y)/n;xm=sum(float(v) for v in x)/n
 cov=sum((float(a)-xm)*(float(b)-ym) for a,b in zip(x,y));xx=sum((float(v)-xm)**2 for v in x);yy=sum((float(v)-ym)**2 for v in y)
 ic=cov/(xx*yy)**.5;r2=1-sum((float(a)-float(b))**2 for a,b in zip(y,x))/yy
 actual=metrics(np.sum(np.column_stack(moments(y,x,l0)),axis=0));err=max(abs(ic-actual[0]),abs(r2-actual[2]));assert err<1e-9
 checks.append({'target':target,'model':model,'naive_ic':ic,'naive_r2_centered':r2,'max_abs_error':err,'pass':True})
parity=json.loads((OUT/'checks'/f'{tag}_parity.json').read_text());obj={'independent_checks':checks,'parity_all_pass':all(x['pass'] for x in parity),'max_ulp':max(x['max_ulp'] for x in parity),'n':len(df)};write_json(OUT/'checks'/f'{tag}_acceptance.json',obj)
print(json.dumps(checks,indent=1));print('PARITY_ALL_PASS',all(x['pass'] for x in parity),'MAX_ULP',max(x['max_ulp'] for x in parity))
assert all(x['pass'] for x in parity),'M0 1ulp acceptance failed; report unchanged'
rows=[]
for driver in ['spot_dominant','perp_dominant','combined']:
 dd=df[df.driver.isin(['spot_dominant','perp_dominant'])] if driver=='combined' else df[df.driver==driver]
 for role in ['leading','following']:
  for scale in ['norm','bps']:rows+=evaluate_cell(dd,5,'P0',tm,driver,role,scale,3)
write_csv(pd.DataFrame(rows),OUT/'checks'/f'{tag}_metrics.csv',index=False)
write_json(OUT/'checks'/'pilot_acceptance.json',{**obj,'bootstrap_metric_rows':len(rows),'full_chain_pass':True})
print('PILOT_FULL_CHAIN_PASS',len(rows),flush=True)
