"""Naive independent event sums and explicit sampled-day bootstrap."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys
from common import *
def raw(months,period=None,driver='combined',db='all',pilot=False):
 chunks=[];paths=[]
 for m in months:
  assert m in MONTHS
  ep=ROOT/('lockbox_2025' if m[:4]=='2025' else 'dev')/(m+'.parquet');lp=ROOT/'lags_v4/K5'/(m+'.parquet')
  a=pd.read_parquet(ep,columns=['event_id','day','driver','D','sign','start']);b=pd.read_parquet(lp,columns=['event_id','hist_ok_h1','ys_h5','yp_h5'])
  assert a.event_id.is_unique and b.event_id.is_unique
  d=a.join(b.set_index('event_id'),on='event_id',validate='one_to_one');d=d.loc[d.hist_ok_h1].copy()
  if pilot:d=d[d.day==d.day.min()]
  if period:
   lo,hi=PERIODS[period];d=d.loc[(d.day>=lo)&(d.day<hi)]
  d=d.loc[d.driver.isin(['spot_dominant','perp_dominant']) if driver=='combined' else d.driver==driver]
  if db=='>=1':d=d.loc[d.D>=1]
  if db=='<1':d=d.loc[d.D<1]
  cs=d.sign.astype(float)*d.ys_h5;cp=-d.sign.astype(float)*d.yp_h5
  d['L']=np.where(d.driver=='spot_dominant',cs,cp);d['F']=np.where(d.driver=='spot_dominant',cp,cs)
  chunks.append(d);paths += [str(ep),str(lp)]
 return pd.concat(chunks,ignore_index=True),paths
def naive(d):
 n=len(d);den=d.D.sum();l=d.L.sum();f=d.F.sum()
 return dict(n=n,sum_D=den,sum_L=l,sum_F=f,L_bps=l/n,F_bps=f/n,T_bps=(l+f)/n,L_ratio=l/den,F_ratio=f/den,T_ratio=(l+f)/den,F_positive_share=(d.F>0).mean(),L_negative_share=(d.L<0).mean())
def independent_interval(d,block=3):
 # Separate pandas groupby and explicit day concatenation, no common bootstrap helpers.
 by=d.groupby('day',sort=True)[['D','L','F']].sum().to_numpy();n=len(by);b=min(block,n);nb=int(np.ceil(n/b));rng=np.random.default_rng(20261752);vals=[]
 for i in range(9999):
  starts=rng.integers(0,n-b+1,size=nb);indices=[]
  for s in starts:indices.extend(range(s,s+b))
  picked=by[np.array(indices[:n])].sum(axis=0);vals.append(picked[2]/picked[0])
 return np.quantile(vals,[.025,.975])
def main(pilot=False):
 checks={};paths=[]
 if pilot:
  d,p=raw(['2023-05'],driver='perp_dominant',db='>=1',pilot=True);paths+=p
  tab=pd.read_csv(PART/'pilot/2023-05_monthly.csv');z=tab.query('horizon==5 and driver=="perp_dominant" and D_bin==">=1"').iloc[0]
 else:
  tab=pd.read_csv(TABLE/'monthly.csv');z=tab.query('month=="2023-05" and horizon==5 and driver=="perp_dominant" and D_bin==">=1"').iloc[0]
  d,p=raw(['2023-05'],driver='perp_dominant',db='>=1');paths+=p
 v=naive(d);diff={k:abs(v[k]-z[k]) for k in v};checks['monthly_naive']=dict(passed=max(diff.values())<1e-9,max_abs_diff=max(diff.values()),differences=diff,n=len(d))
 ci=independent_interval(d);err=float(np.max(np.abs(ci-z[['F_ratio_lo','F_ratio_hi']].to_numpy(float))))
 checks['bootstrap_naive']=dict(passed=err<1e-9,max_abs_diff=err,seed=20261752,block_days=3,reps=9999,independent_ci=ci.tolist(),production_ci=z[['F_ratio_lo','F_ratio_hi']].tolist())
 if not pilot:
  months=[m for m in MONTHS if '2022-07'<=m<='2023-03'];d,p=raw(months,period='P1');paths+=p
  z=pd.read_csv(TABLE/'period.csv').query('period=="P1" and horizon==5 and driver=="combined" and D_bin=="all"').iloc[0]
  v=naive(d);diff={k:abs(v[k]-z[k]) for k in v};checks['period_naive']=dict(passed=max(diff.values())<1e-9,max_abs_diff=max(diff.values()),differences=diff,n=len(d))
  audits=[json.loads(f.read_text()) for f in (PART/'months').glob('*_audit.json')]
  checks['merge_complete']=dict(passed=len(audits)==72 and all(a['missing']==0 and a['duplicates']==0 and a['raw_n']==a['matched'] for a in audits),months=len(audits),eligible_events=sum(a['eligible_n'] for a in audits),raw_events=sum(a['raw_n'] for a in audits))
  ids=pd.concat([pd.read_parquet(a['events'],columns=['event_id']) for a in audits],ignore_index=True).event_id
  checks['global_event_uniqueness']=dict(passed=bool(ids.is_unique),raw_event_rows=len(ids),unique_event_ids=int(ids.nunique()))
  # Exact monthly comparison with existing all-event composition, and driver/D counts.
  old=OUT.parent/'2026-12-02_monthly_consistency/tables'
  oldfiles=list(old.glob('*composition*'));assert oldfiles
  prev=pd.read_csv(oldfiles[0]);cur=pd.read_csv(TABLE/'composition.csv');result=[]
  end=int(pd.Timestamp('2025-12-31 23:59:59',tz='UTC').timestamp())
  for m in MONTHS[12:]:
   dd,_=readmonth(m)
   for h in [1,5]:
    for drv in ['spot_dominant','perp_dominant','balanced']:
     new=int(cur.loc[(cur.month==m)&(cur.driver==drv),'n'].iloc[0]);oo=prev.loc[(prev.month==m)&(prev.horizon==h)&(prev.driver==drv)];assert len(oo)==1
     prior=int(oo.n.iloc[0]);extra=int(((dd.start+h>end)&(dd.driver==drv)).sum())
     result.append(dict(month=m,horizon=h,driver=drv,new_n=new,old_n=prior,calendar_boundary_n=extra,difference=new-prior,passed=new-prior==extra))
  put(result,TABLE/'event_count_parity.csv');q=pd.DataFrame(result)
  checks['monthly_count_parity']=dict(passed=bool(q.passed.all()),cells=len(q),total_difference=int(q.difference.sum()),boundary_by_horizon=q.groupby('horizon').difference.sum().to_dict())
  counts=tab.groupby(['month','period','driver','D_bin']).n.agg(['min','max']);checks['same_events_all_h']=dict(passed=bool(counts['min'].eq(counts['max']).all()),cells=len(counts))
  for a in audits:paths.extend([a['events'],a['targets']])
  ip=sorted(set(paths));checks['no_2026_inputs']=dict(passed=not any('/2026-' in p or 'lockbox_2026' in p or 'ext2026' in p for p in ip),input_paths=len(ip));(OUT/'input_paths.txt').write_text('\n'.join(ip)+'\n')
 out=dict(checks=checks,failures=[k for k,v in checks.items() if not v['passed']]);js(out,OUT/('pilot_acceptance_retry1.json' if pilot else 'acceptance.json'));print(json.dumps(out,ensure_ascii=False,indent=2,default=lambda v:v.item()),flush=True)
 if out['failures']:raise SystemExit(1)
if __name__=='__main__':main('--pilot' in sys.argv)
