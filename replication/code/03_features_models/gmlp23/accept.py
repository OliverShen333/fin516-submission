"""Independent arithmetic and repeat-run checks; thresholds frozen before training."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
from common import *
from run import OUT,RES,js
def forward(x,d,seed):
 x=np.asarray(x,np.float32);j=0
 while f'W{j}_s{seed}' in d:
  x=x@d[f'W{j}_s{seed}'].T+d[f'b{j}_s{seed}']
  if f'W{j+1}_s{seed}' in d:x=x/(1+np.exp(-x))
  j+=1
 return x.astype(float)*d['sd']+d['mu']
def weights(path):
 d=np.load(path);parts=[];mirrorerr=0.
 for i in range(len(d['seeds'])):
  p=forward(d['B'],d,i)
  if d['BM'].size:
   m=forward(d['BM'],d,i);p=.5*(p-m);pm=.5*(m-forward(d['B'],d,i));mirrorerr=max(mirrorerr,float(np.max(abs(p+pm))))
  parts.append(p)
 err=float(np.max(abs(np.mean(parts,axis=0)-d['pred'])))
 return dict(file=str(path),numpy_error=err,numpy_pass=err<1e-5,mirror_error=mirrorerr,mirror_pass=mirrorerr<1e-9)
def cells(folder,table):
 p=pd.read_parquet(folder/'2021-01.parquet');m=pd.read_csv(table);rows=[]
 for leg in ['cs','cp']:
  mask=p.grid5.to_numpy(bool)&(abs(p.z.to_numpy())>=4)&(abs(p.z.to_numpy())<6)
  key=f'h5_{leg}_bps';y=p.loc[mask,key+'_y'].to_numpy(float);x=p.loc[mask,key+'_M1'].to_numpy(float)
  ic=float(np.corrcoef(x,y)[0,1]);r2=float(1-((x-y)**2).sum()/((y-y.mean())**2).sum())
  s=m[(m.horizon==5)&(m.leg==leg)&(m.scale=='bps')&(m.model=='M1')&(m.subset=='grid5')&(m.axis=='zc')&(m.bin=='[4,6)')]
  ie=abs(ic-float(s[s.metric=='ic'].value.iloc[0]));re=abs(r2-float(s[s.metric=='r2_centered'].value.iloc[0]));rows.append(dict(leg=leg,ic=ic,r2=r2,ic_error=ie,r2_error=re,passed=ie<1e-9 and re<1e-9))
 return rows
def pilot():
 import eval18
 eval18.PART=OUT/'pilot_metrics';os.environ['GM_PRED_SUBDIR']='pilotA';eval18.month(0)
 a=pd.read_parquet(OUT/'pilotA/2021-01.parquet');b=pd.read_parquet(OUT/'pilotB/2021-01.parquet')
 same=all(bool(_parity.close(a[c],b[c],column=c).all()) if pd.api.types.is_numeric_dtype(a[c]) else a[c].equals(b[c]) for c in a)
 result=dict(deterministic_bitwise=same,weights=weights(OUT/'weights/pilotA2021-01_M1_h5_bps.npz'),cells=cells(OUT/'pilotA',OUT/'pilot_metrics/monthly/2021-01.csv'))
 result['passed']=same and result['weights']['numpy_pass'] and all(c['passed'] for c in result['cells']);js(RES/'tables/pilot_acceptance.json',result);assert result['passed'],result
def final():
 checks=[json.loads(p.read_text()) for p in sorted((OUT/'checks').glob('202[1-5]-*.json'))];assert len(checks)==60
 ws=[weights(p) for p in sorted((OUT/'weights').glob('202[1-5]-*.npz'))];rows=[]
 for c in checks:
  a=c['audit'];assert a['purge']>=3600 and a['inner_purge']>=3600
  g=pd.read_parquet(OUT.parent/'wf_v23_general23/preds'/f"{a['month']}.parquet",columns=['grid5','event'])
  rows.append(dict(month=a['month'],grid5=a['grid5'],event=a['event'],g23_grid5=int(g.grid5.sum()),g23_event=int(g.event.sum()),passed=a['grid5']==int(g.grid5.sum()) and a['event']==int(g.event.sum())))
 naive=cells(OUT/'preds',OUT/'metrics/monthly/2021-01.csv')
 pa=np.load(OUT/'weights/pilotA2021-01_M1_h5_bps.npz');pb=np.load(OUT/'weights/pilotB2021-01_M1_h5_bps.npz')
 repeat=all(_parity.matches(pa[k],pb[k]) for k in pa.files)
 result=dict(weights=ws,cells=naive,rows=rows,repeat_weights_bitwise=repeat,failures=[dict(month=c['audit']['month'],network=n) for c in checks for n in c['networks'] if n['failed']],months=len(checks))
 result['passed']=repeat and all(w['numpy_pass'] and w['mirror_pass'] for w in ws) and all(r['passed'] for r in rows+naive) and not result['failures']
 js(RES/'tables/acceptance.json',result)
 if not result['passed']:raise AssertionError('See preserved acceptance.json')
if __name__=='__main__':globals()[sys.argv[1]]()
