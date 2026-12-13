# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from stage2_rms_full import *
F=R/'derived/stage3_formation_v1';V=P/'formation';F.mkdir(parents=True,exist_ok=True);V.mkdir(parents=True,exist_ok=True)
AF=['anchor_clock','anchor_spot','anchor_perp','anchor_basis','anchor_mu','anchor_sigma']
LABELS={'spot_push':'Spot pushes; perpetual offsets or stays flat','perp_push':'Perpetual pushes; spot offsets or stays flat','joint_push':'Both markets push','price_opposes':'Price spread moves in the opposite direction','price_flat':'Price spread stays flat','anchor_unavailable':'No eligible observation at the formation anchor'}
def monthly():
 mo=MONTHS[int(os.environ['SLURM_ARRAY_TASK_ID'])];d=pd.read_parquet(O/'features'/(mo+'.parquet'));n=len(d);clock=d.clock.to_numpy();b=d.basis.to_numpy();mu=d.mu.to_numpy();valid=np.isfinite(b);pref=np.r_[0,np.cumsum(~valid)];reset=d.reset.to_numpy();lastreset=np.maximum.accumulate(np.where(reset,np.arange(n),-1));states={};checks=0
 for half in [2,3]:
  sig=d['sigma'+str(half)].to_numpy();normal=d['eligible'+str(half)].to_numpy()&(abs(b-mu)<=2*sig);prev=np.r_[-1,np.maximum.accumulate(np.where(normal,np.arange(n),-1))[:-1]];e=pd.read_parquet(O/'outcomes'/mo/f'events_rms{half}.parquet');ix=np.searchsorted(clock,e.start.to_numpy());a=prev[ix];local=(a>=0)&(a>=lastreset[ix]);carry=(a<0)&(lastreset[ix]<0);safe=np.maximum(a,0);e['anchor_status']=np.where(local,'local',np.where(carry,'carry_needed','anchor_unavailable'))
  arrays=[clock,d.spot.to_numpy(),d.perp.to_numpy(),b,mu,sig]
  for name,val in zip(AF,arrays):e[name]=np.where(local,val[safe],np.nan)
  e['formation_missing_seconds']=np.where(local,pref[ix]-pref[safe+1],np.where(carry,pref[ix],np.nan));e['month']=mo;_atomic_frame(e,'to_parquet',F/f'{mo}_rms{half}.parquet', index=False)
  # Independently search historical normal points for 30 fixed sampled events/month.
  for k in np.unique(np.r_[0,len(e)-1,np.random.default_rng(912+MONTHS.index(mo)).integers(0,len(e),30)]):
   j=ix[k];candidates=np.flatnonzero(normal[:j]&(np.arange(j)>=lastreset[j]));ref=candidates[-1] if len(candidates) else -1;assert (ref==a[k]) if local[k] else ref<0;checks+=1
  z=np.flatnonzero(normal&(np.arange(n)>=lastreset[-1]));state=dict(mode='carry',missing_month=int(pref[-1]))
  if len(z):
   j=int(z[-1]);state=dict(mode='set',anchor={name:float(val[j]) for name,val in zip(AF,arrays)},missing_after=int(pref[-1]-pref[j+1]))
  elif reset.any():state=dict(mode='clear')
  states[str(half)]=state
 _atomic_text(F/f'{mo}_state.json',json.dumps(dict(month=mo,states=states,checks=checks),indent=2));print('FORMATION',mo,len(e),checks,flush=True)

def aggregate():
 allframes=[];qc=0
 for half in [2,3]:
  state=None;missing=0;frames=[]
  for mo in MONTHS:
   e=pd.read_parquet(F/f'{mo}_rms{half}.parquet');carry=e.anchor_status.eq('carry_needed')
   if state is not None:
    for col,val in state.items():e.loc[carry,col]=val
    e.loc[carry,'formation_missing_seconds']+=missing;e.loc[carry,'anchor_status']='cross_month'
   else:e.loc[carry,'anchor_status']='anchor_unavailable'
   st=json.loads((F/f'{mo}_state.json').read_text());qc+=st['checks'];st=st['states'][str(half)]
   if st['mode']=='set':state=st['anchor'];missing=st['missing_after']
   elif st['mode']=='clear':state=None;missing=0
   elif state is not None:missing+=st['missing_month']
   frames.append(e)
  e=pd.concat(frames,ignore_index=True).sort_values('start');good=e.anchor_clock.notna();sg=e.sign;e['formation_seconds']=e.start-e.anchor_clock
  e['spot_push_bps']=-sg*1e4*np.log(e.spot0/e.anchor_spot);e['perp_push_bps']=sg*1e4*np.log(e.perp0/e.anchor_perp);e['center_push_bps']=-sg*(e.mu0-e.anchor_mu);e['anchor_residual_bps']=sg*(e.anchor_basis-e.anchor_mu);e['initial_deviation_bps']=abs(e.basis0-e.mu0);e['price_push_bps']=e.spot_push_bps+e.perp_push_bps
  err=e.spot_push_bps+e.perp_push_bps+e.center_push_bps+e.anchor_residual_bps-e.initial_deviation_bps
  assert abs(err[good]).max()<1e-7;assert (e.loc[good,'formation_seconds']>=1).all();assert (abs(e.loc[good,'anchor_basis']-e.loc[good,'anchor_mu'])<=2*e.loc[good,'anchor_sigma']+1e-8).all()
  eps=1e-8;s=e.spot_push_bps;p=e.perp_push_bps;net=s+p;e['group']=np.select([~good,net < -eps,abs(net)<=eps,(s>eps)&(p>eps),(s>eps)&(p<=eps),(p>eps)&(s<=eps)],['anchor_unavailable','price_opposes','price_flat','joint_push','spot_push','perp_push'],default='rounding_boundary')
  e['formation_has_gap']=e.formation_missing_seconds>0;e['center_abs_share']=abs(e.center_push_bps)/(abs(s)+abs(p)+abs(e.center_push_bps));e['center_dominant']=e.center_abs_share>=.5;e['spot_positive_share']=s.clip(lower=0)/(s.clip(lower=0)+p.clip(lower=0));e['overlaps_prior_event']=e.anchor_clock<e.end.shift(1);e['same_second_reversal']=e.start.eq(e.end.shift(1));e['driver']=np.where(e.spot_positive_share>=2/3,'spot_dominant',np.where(e.spot_positive_share<=1/3,'perp_dominant','balanced'));e['same_second_reentry']=e.same_second_reversal;e['same_second_reversal']=e.same_second_reentry&(e.sign==-e.sign.shift(1));_atomic_frame(e,'to_parquet',F/f'formation_rms{half}.parquet', index=False);allframes.append(e)
 e=pd.concat(allframes,ignore_index=True);rows=[]
 for (half,group),g in e.groupby(['half','group']):
  rows.append(dict(half=half,group=group,label=LABELS.get(group,group),events=len(g),pct=100*len(g)/sum(e.half==half),median_formation_s=g.formation_seconds.median(),p90_formation_s=g.formation_seconds.quantile(.9),median_abs_deviation_bps=g.initial_deviation_bps.median(),median_spot_push_bps=g.spot_push_bps.median(),median_perp_push_bps=g.perp_push_bps.median(),median_center_push_bps=g.center_push_bps.median(),gap_pct=100*g.formation_has_gap.mean(),center_dominant_pct=100*g.center_dominant.mean(),overlap_prior_pct=100*g.overlaps_prior_event.mean(),same_second_reversal_pct=100*g.same_second_reversal.mean()))
 summary=pd.DataFrame(rows);_atomic_frame(summary,'to_csv',V/'groups.csv', index=False);year=e.assign(year=e.day.str[:4]).groupby(['half','year','group']).size().rename('events').reset_index();year['pct']=100*year.events/year.groupby(['half','year']).events.transform('sum');_atomic_frame(year,'to_csv',V/'annual_groups.csv', index=False)
 sensitivity=[]
 for half in [2,3]:
  z=e[(e.half==half)&e.group.isin(['spot_push','perp_push','joint_push'])]
  for cut in [.5,.6,2/3,.75]:
   label=np.where(z.spot_positive_share>=cut,'spot_dominant',np.where(z.spot_positive_share<=1-cut,'perp_dominant','balanced'))
   for gr in ['spot_dominant','perp_dominant','balanced']:sensitivity.append(dict(half=half,cut=cut,group=gr,events=int(sum(label==gr)),denominator=len(z)))
 _atomic_frame(pd.DataFrame(sensitivity),'to_csv',V/'dominance_sensitivity.csv', index=False)
 validation=dict(status='computed; visual review pending',months=len(MONTHS),populations={str(h):int(sum(e.half==h)) for h in [2,3]},direct_anchor_searches=qc//2,max_identity_error_bps=float(abs(e.spot_push_bps+e.perp_push_bps+e.center_push_bps+e.anchor_residual_bps-e.initial_deviation_bps).max()),cross_month_anchors=int(sum(e.anchor_status=='cross_month')),unavailable=int(sum(e.group=='anchor_unavailable')),rounding_boundary=int(sum(e.group=='rounding_boundary')));_atomic_text(V/'validation.json',json.dumps(validation,indent=2));print(summary.to_string(index=False),flush=True);print(validation,flush=True)

if __name__=='__main__':{'monthly':monthly,'aggregate':aggregate}[sys.argv[1]]()
