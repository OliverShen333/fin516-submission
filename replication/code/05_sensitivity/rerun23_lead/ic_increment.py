# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
def evaluate(df,h,meta):
 levels=[];dirs=[]
 for scale in ['norm','bps']:
  arrays=[]
  for leg in ['cs','cp']:
   t=f'Y_{leg}_{scale}';y=df[t+'_actual'].to_numpy(float);b=df[t+'_B1s_own'].to_numpy(float);f=df[t+'_B1s'].to_numpy(float);arrays.extend([np.ones(len(y)),y,y*y,b,b*b,b*y,f,f*f,f*y])
  _,a=f23.daily(df,arrays)
  def values(s):
   outputs=[]
   for j in [0,9]:
    n,y,yy,b,bb,by,f,ff,fy=np.moveaxis(s[...,j:j+9],-1,0);bc=rc.corr(n,b,y,bb,yy,by);fc=rc.corr(n,f,y,ff,yy,fy);outputs.extend([bc,fc,fc-bc])
   return np.stack(outputs,axis=-1)
  v=values(a.sum(0));bs=np.concatenate([values(z) for z in samples(a,h,7)]);ci=np.quantile(bs,[.025,.975],axis=0)
  for j,leg in [(0,'cs'),(3,'cp')]:
   target=f'Y_{leg}_{scale}';actual=df[target+'_actual'].to_numpy(float)
   for k,suffix in [(0,'_B1s_own'),(1,'_B1s')]:assert abs(v[j+k]-np.corrcoef(actual,df[target+suffix].to_numpy(float))[0,1])<1e-12
  for j,leg in [(0,'cs'),(3,'cp')]:
   row=dict(**meta,horizon=h,target_scale=scale,target=f'Y_{leg}_{scale}',n=len(df),bootstrap_seed=20261202+10*h)
   for k,col in enumerate(['base_ic','full_ic','delta_ic']):row[col]=v[j+k];row[col+'_ci_lo']=ci[0,j+k];row[col+'_ci_hi']=ci[1,j+k]
   levels.append(row)
  delta=bs[:,2]-bs[:,5];ratio=bs[:,2]/bs[:,5];dlo,dhi=np.quantile(delta,[.025,.975]);rlo,rhi=np.quantile(ratio,[.025,.975]);dirs.append(dict(**meta,horizon=h,target_scale=scale,n=len(df),delta_ic_spot=v[2],delta_ic_perp=v[5],diff=v[2]-v[5],diff_ci_lo=dlo,diff_ci_hi=dhi,ratio=v[2]/v[5],ratio_ci_lo=rlo,ratio_ci_hi=rhi,ratio_denominator_ci_contains_zero=ci[0,5]<=0<=ci[1,5],verdict='spot ΔIC larger' if dlo>0 else 'perp ΔIC larger' if dhi<0 else 'interval includes zero'))
 return levels,dirs
def main():
 lev=[];directions=[];sample_checks=[];metadata_cache={};old=ROOT/'wf_v4_K5/tasks'
 for feature in ['legacy','final23']:
  for h in [1,5]:
   for fitgroup,folder in [('all','wf_v4_K5'),('perp_dominant','wf_v8_perp_dom'),('spot_dominant','wf_v8_spot_dom')]:
    frames=[]
    for m in VAL:
     path=WORK/'fits'/f'{m}_{fitgroup}_h{h}.parquet' if feature=='final23' else ROOT/folder/'tasks'/f'{m}_h{h}_main_preds.parquet'
     cols=['event_id','day']+[t+s for t in TARGETS for s in ['_actual','_B1s_own','_B1s']]
     if feature=='final23' and fitgroup=='all':cols.append('driver')
     d=pd.read_parquet(path,columns=cols)
     if fitgroup=='all':
      n_before=len(d)
      if feature=='legacy':
       if m not in metadata_cache:metadata_cache[m]=f23.load_dev(['event_id','driver'],[m])
       meta=metadata_cache[m];d=d.merge(meta,on='event_id',validate='one_to_one')
      else:meta=d[['event_id','driver']]
      assert len(d)==n_before,(feature,h,m,n_before,len(d))
      sample_checks.append(dict(feature_set=feature,horizon=h,month=m,n_prediction=n_before,n_matched=len(d),n_metadata=len(meta)))
     frames.append(d)
    df=pd.concat(frames,ignore_index=True)
    groups=['all','perp_dominant','spot_dominant'] if fitgroup=='all' else [fitgroup]
    for group in groups:
     sub=df if group=='all' or fitgroup!='all' else df.loc[df.driver==group];meta=dict(feature_set=feature,version='A' if fitgroup=='all' else 'B',subset=group,definition='18→23' if feature=='final23' else '5→10 lags; newly recomputed; no old IC increment table')
     l,r=evaluate(sub,h,meta);lev+=l;directions+=r
     if group=='all':
      for target in [lev,directions]:
       current=l if target is lev else r
       target.extend([{**row,'version':'B','all_B_equals_A':True} for row in current])
 levels=pd.DataFrame(lev);dirs=pd.DataFrame(directions);assert len(levels)==96 and len(dirs)==48
 csv(levels,RESULT/'tables/A_ic_levels.csv');csv(dirs,RESULT/'tables/A_ic_directions.csv')
 csv(sample_checks,RESULT/'tables/A_ic_sample_checks.csv')
 from aggregate import diff
 diff(levels[levels.feature_set=='legacy'],levels[levels.feature_set=='final23'],['version','horizon','target_scale','target','subset'],['base_ic','full_ic','delta_ic'],'A_ic_levels_delta')
 diff(dirs[dirs.feature_set=='legacy'],dirs[dirs.feature_set=='final23'],['version','horizon','target_scale','subset'],['delta_ic_spot','delta_ic_perp','diff','ratio'],'A_ic_directions_delta')
 savejson(RESULT/'qc/A_ic_legacy_table_search.json',dict(legacy_driver_tables='R2 increments only',legacy_ic_metrics='FULL1s metrics only; no B1s_own→B1s IC increment table',old_increment_parity_applicable=False,legacy_IC_values='new recomputation from saved legacy predictions',feature_set='legacy'))
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID');paths=init_audit();t0=time.perf_counter();main();audited_done(paths,'A_IC_final23',t0)
