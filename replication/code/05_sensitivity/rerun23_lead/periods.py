# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import types,copy
from ic_increment import evaluate as ic_evaluate
def run(feature,h):
 assert (WORK/'checks/A_legacy_pass.json').exists();src=(BASE/'code/driver_v8/analyze.py').read_text().replace("OUT=BASE/'results/2026-12-02_driver_asymmetry'",f'OUT=Path({str(WORK/"legacy_A")!r})').replace("('diff',bs-bp)","('diff',bs-bp),('ratio',bs/bp)");mod=types.ModuleType('period_r2');exec(compile(src,'period_r2','exec'),mod.__dict__)
 r2=[];levels=[];directions=[]
 for fitgroup,folder in [('all','wf_v4_K5'),('perp_dominant','wf_v8_perp_dom'),('spot_dominant','wf_v8_spot_dom')]:
  frames=[]
  for m in VAL:
   path=WORK/'fits'/f'{m}_{fitgroup}_h{h}.parquet' if feature=='final23' else ROOT/folder/'tasks'/f'{m}_h{h}_main_preds.parquet';cols=['event_id','day']+[t+s for t in TARGETS for s in ['_actual','_L0','_B1s_own','_B1s']]
   if feature=='final23':cols.append('driver')
   d=pd.read_parquet(path,columns=cols)
   if feature=='legacy':
    if fitgroup=='all':
     n=len(d);d=d.merge(f23.load_dev(['event_id','driver'],[m]),on='event_id',validate='one_to_one');assert len(d)==n
    else:d['driver']=fitgroup
   frames.append(d)
  df=pd.concat(frames,ignore_index=True)
  for group in (['all','perp_dominant','spot_dominant'] if fitgroup=='all' else [fitgroup]):
   data=df if group=='all' or fitgroup!='all' else df.loc[df.driver==group];version='A' if fitgroup=='all' else 'B'
   for p in PERIODS:
    ss=data.loc[pmask(data,p)];meta=dict(feature_set=feature,version=version,subset=group,canonical_period=p,small_sample=len(ss)<1000,sample_note='small sample' if len(ss)<1000 else '')
    out,_=mod.evaluate(ss,h,'K5S' if feature=='final23' else 'K5',version,'period',group);li,di=ic_evaluate(ss,h,meta)
    aliases=([('paper5',p)] if p!='P2' else [])+([('legacy3',{'P0':'P1','P1':'P2','P2':'P3'}[p])] if p in ['P0','P1','P2'] else [])
    for scheme,label in aliases:
     rm=[dict(**r,**{k:v for k,v in meta.items() if k not in r},period_scheme=scheme,period=label) for r in out];lm=[dict(**r,period_scheme=scheme,period=label) for r in li];dm=[dict(**r,period_scheme=scheme,period=label) for r in di];r2+=rm;levels+=lm;directions+=dm
     if group=='all':
      r2.extend([{**r,'version':'B','all_B_equals_A':True} for r in rm]);levels.extend([{**r,'version':'B','all_B_equals_A':True} for r in lm]);directions.extend([{**r,'version':'B','all_B_equals_A':True} for r in dm])
 for name,rows in [('r2',r2),('ic_levels',levels),('ic_directions',directions)]:csv(rows,WORK/'parts'/f'A_period_{name}_{feature}_h{h}.csv')
 if feature=='legacy':
  new=pd.DataFrame(r2);new=new[(new.version=='A')&(new.period_scheme=='legacy3')&(new.subset!='all')].rename(columns={'subset':'driver'});old=pd.read_csv(BASE/'results/2026-12-02_driver_asymmetry/tables/asymmetry_by_driver_period.csv');old=old[(old.variant=='K5')&(old.horizon==h)]
  compare(new,old,['version','horizon','target_scale','driver','period'],['n','inc_spot','inc_perp','diff','ratio']+[c+s for c in ['inc_spot','inc_perp','diff'] for s in ['_ci_lo','_ci_hi']],f'A_period_independent_h{h}')
def merge():
 from aggregate import diff
 for name,cols in [('r2',['inc_spot','inc_perp','diff','ratio']),('ic_levels',['base_ic','full_ic','delta_ic']),('ic_directions',['delta_ic_spot','delta_ic_perp','diff','ratio'])]:
  d=pd.concat([pd.read_csv(WORK/'parts'/f'A_period_{name}_{feature}_h{h}.csv') for feature in ['legacy','final23'] for h in [1,5]],ignore_index=True);csv(d,RESULT/'tables'/f'A_period_{name}.csv');keys=['version','horizon','target_scale','subset','period_scheme','period']+(['target'] if name=='ic_levels' else []);diff(d[d.feature_set=='legacy'],d[d.feature_set=='final23'],keys,cols,f'A_period_{name}_delta')
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID');paths=init_audit();t0=time.perf_counter();mode=sys.argv[1]
 if mode=='merge':merge()
 else:
  k=int(os.environ['SLURM_ARRAY_TASK_ID']);run(['legacy','final23'][k//2],[1,5][k%2])
 audited_done(paths,'A_period_'+mode+'_'+os.environ.get('SLURM_ARRAY_TASK_ID','0'),t0)
