# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from run import OUT,RES,js
T=RES/'tables'
CL=['[0,1)','[1,2)','[2,3)','[3,4)','[4,6)','[6,inf)']
T.mkdir(parents=True,exist_ok=True)
def save(df,name):
 p=T/name
 temporary=p.with_name('.'+p.name+'.tmp')
 df.to_csv(temporary,index=False,compression='gzip' if p.name.endswith('.gz') else None)
 temporary.replace(p)
 return df
def cat(pattern):
 fs=sorted(OUT.glob(pattern));assert fs,pattern;return pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
def filter_(d,**kw):
 for k,v in kw.items():d=d[d[k]==v]
 return d
def main():
 pm=save(cat('metrics/period/[0-9]*.csv').query('metric==metric'),'period_metrics.csv.gz')
 # details are separately saved; exclude their rows from metric concatenation.
 mm=save(cat('metrics/monthly/[0-9]*.csv').query('metric==metric'),'monthly_metrics.csv.gz')
 save(cat('drivers/*.gz'),'driver_metrics.csv.gz');save(cat('comparison/*.csv'),'mlp_vs_t1.csv')
 jump=save(cat('cont/jump_*.csv'),'jump.csv');events=save(cat('cont/event_vs_grid_*.csv'),'event_vs_grid.csv');save(cat('cont/curve_*.csv'),'curve_fine.csv')
 details=save(cat('metrics/period/*_details.csv'),'period_details.csv.gz')
 checks=[json.loads(p.read_text()) for p in sorted((OUT/'checks').glob('202[1-5]-*.json'))];assert len(checks)==len(os.environ.get('V18_MONTHS', ','.join(f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13))).split(','))
 nets=[dict(month=c['audit']['month'],model=n['model'],horizon=n['h'],scale=n['scale'],failed=n['failed'],seconds=n['seconds'],seed=s['seed'],best_epoch=s['best_epoch'],epochs_run=s['epochs_run'],extended=s['extended']) for c in checks for n in c['networks'] for s in n['seeds']]
 save(pd.DataFrame(nets),'training_trials.csv');save(pd.DataFrame([c['audit']|{'wall':c['wall'],'rss_kib':c['rss']} for c in checks]),'training_windows.csv')
 sampling=pd.DataFrame([{'month':c['audit']['month'],**b} for c in checks for b in c['audit']['sample_bins']]);sampling['ratio']=sampling.kept/sampling.total;save(sampling,'sampling.csv')
 ar=[]
 for scale in ['bps','norm']:
  for row in json.loads((OUT/'selection'/f'{scale}.json').read_text()):ar.append(dict(scale=scale,**row))
 save(pd.DataFrame(ar),'architecture_trials.csv')
 old=pd.read_csv(RES.parent/'2026-12-05_general23/tables/period_metrics.csv.gz');combined=save(pd.concat([pm,old],ignore_index=True),'with_g23.csv.gz')
 oldj=pd.read_csv(RES.parent/'2026-12-05_general23/tables/jump.csv');allj=pd.concat([jump,oldj],ignore_index=True)
 olde=pd.read_csv(RES.parent/'2026-12-05_general23/tables/event_vs_grid.csv')
 comparable_j=filter_(oldj,horizon=5,scale='bps',width='w025',metric='ic',param='jump_at_4');comparable_j=comparable_j[comparable_j.model.isin(['T1','T2'])]
 comparable_e=filter_(olde,horizon=5,scale='bps',metric='ic');comparable_e=comparable_e[comparable_e.model.isin(['T1','T2'])]
 g23_j_count=int(((comparable_j.ci_lo>0)|(comparable_j.ci_hi<0)).sum());g23_e_count=int(((comparable_e.ci_lo>0)|(comparable_e.ci_hi<0)).sum())
 save(pd.DataFrame([dict(key='jump_excludes_zero',value=g23_j_count),dict(key='event_excludes_zero',value=g23_e_count)]),'g23_matching_summary.csv')
 h=filter_(combined,scope='period',period='ALL',horizon=5,scale='bps',subset='grid5',axis='zc',metric='ic');save(h,'h5_ic_comparison.csv')
 winners=[]
 for leg in ['cs','cp','rs','rp']:
  for bn in CL:
   q=filter_(h,leg=leg,bin=bn);best=q.loc[q.value.idxmax()]
   winners.append(dict(leg=leg,bin=bn,best_model=best.model,best_ic=best.value))
 save(pd.DataFrame(winners),'bin_winners.csv')
 delta=pd.read_csv(T/'mlp_vs_t1.csv');d=filter_(delta,horizon=5,scale='bps',subset='grid5',axis='zc',metric='ic')
 assert len(d)==12 and set(d['bin'])==set(CL), 'Headline requires both legs and all six bins'
 j=filter_(jump,horizon=5,scale='bps',width='w025',metric='ic',param='jump_at_4');e=filter_(events,horizon=5,scale='bps',metric='ic')
 monotone=0
 for leg in ['cs','cp']:
  v=filter_(h,model='M1',leg=leg).set_index('bin').reindex(CL).value.to_numpy();monotone+=int((np.diff(v)>=0).all())
 assert all(np.isfinite(filter_(h,model='M1',leg=a).value).all() for a in ['cs','cp'])
 summary=pd.DataFrame([dict(key='positive_delta',value=int((d['diff']>0).sum())),dict(key='clear_positive_delta',value=int((d.ci_lo>0).sum())),dict(key='delta_min',value=d['diff'].min()),dict(key='delta_max',value=d['diff'].max()),dict(key='jump_excludes_zero',value=int(((j.ci_lo>0)|(j.ci_hi<0)).sum())),dict(key='event_excludes_zero',value=int(((e.ci_lo>0)|(e.ci_hi<0)).sum())),dict(key='monotone_repair_legs',value=monotone),dict(key='failed_windows',value=sum(n['failed'] for c in checks for n in c['networks'])),dict(key='sample_ratio_mid',value=float(sampling[sampling.bin=='[1,2)'].kept.sum()/sampling[sampling.bin=='[1,2)'].total.sum()))]);save(summary,'summary.csv')

 gross=filter_(details,scope='period',period='ALL',subset='grid5',axis='zc').copy()
 gross['row_share']=gross.groupby(['horizon','leg','scale','model'])['n'].transform(lambda x:x/x.sum())
 gross['rows_per_day']=gross.n/gross.days_total
 gross['top_rows_per_day']=gross.top_n/gross.days_total
 save(gross,'gross_space.csv')

if __name__=='__main__':main()
