"""Formation aggregate for 2026 with cross-month anchor carry from 2020-2025. Replays all 83 months in memory,
reproduces the stored 2020-2025 final formation file (assert), and writes only 2026 rows to stage3_formation_v1/ext2026/."""
import ext2026_common
from stage_io import frame as _atomic_frame, text as _atomic_text
import numpy as np,pandas as pd,json
import stage3_formation as sf
F=sf.F;MONTHS=sf.MONTHS;O=sf.O;EXT=F/'ext2026';EXT.mkdir(parents=True,exist_ok=True)
# real closures of events carried across 2025-12 -> 2026
def patch_carried(e,half):
    p=O/'catalogues'/f'rms{half}'/'2025-12'/'2026-01.parquet'
    if p.exists():
        c=pd.read_parquet(p).set_index('event_id').end
        m=e.event_id.isin(c.index);e.loc[m,'end']=e.loc[m,'event_id'].map(c).to_numpy()
    return e
report={}
for half in [2,3]:
    state=None;missing=0;frames=[]
    for mo in MONTHS:
        e=pd.read_parquet(F/f'{mo}_rms{half}.parquet');carry=e.anchor_status.eq('carry_needed')
        if state is not None:
            for col,val in state.items():e.loc[carry,col]=val
            e.loc[carry,'formation_missing_seconds']+=missing;e.loc[carry,'anchor_status']='cross_month'
        else:e.loc[carry,'anchor_status']='anchor_unavailable'
        st=json.loads((F/f'{mo}_state.json').read_text())['states'][str(half)]
        if st['mode']=='set':state=st['anchor'];missing=st['missing_after']
        elif st['mode']=='clear':state=None;missing=0
        elif state is not None:missing+=st['missing_month']
        frames.append(e)
    e=pd.concat(frames,ignore_index=True).sort_values('start').reset_index(drop=True);e=patch_carried(e,half)
    good=e.anchor_clock.notna();sg=e.sign;e['formation_seconds']=e.start-e.anchor_clock
    e['spot_push_bps']=-sg*1e4*np.log(e.spot0/e.anchor_spot);e['perp_push_bps']=sg*1e4*np.log(e.perp0/e.anchor_perp);e['center_push_bps']=-sg*(e.mu0-e.anchor_mu);e['anchor_residual_bps']=sg*(e.anchor_basis-e.anchor_mu);e['initial_deviation_bps']=abs(e.basis0-e.mu0);e['price_push_bps']=e.spot_push_bps+e.perp_push_bps
    err=e.spot_push_bps+e.perp_push_bps+e.center_push_bps+e.anchor_residual_bps-e.initial_deviation_bps
    assert abs(err[good]).max()<1e-7;assert (e.loc[good,'formation_seconds']>=1).all();assert (abs(e.loc[good,'anchor_basis']-e.loc[good,'anchor_mu'])<=2*e.loc[good,'anchor_sigma']+1e-8).all()
    eps=1e-8;s=e.spot_push_bps;p=e.perp_push_bps;net=s+p;e['group']=np.select([~good,net<-eps,abs(net)<=eps,(s>eps)&(p>eps),(s>eps)&(p<=eps),(p>eps)&(s<=eps)],['anchor_unavailable','price_opposes','price_flat','joint_push','spot_push','perp_push'],default='rounding_boundary')
    e['formation_has_gap']=e.formation_missing_seconds>0;e['center_abs_share']=abs(e.center_push_bps)/(abs(s)+abs(p)+abs(e.center_push_bps));e['center_dominant']=e.center_abs_share>=.5;e['spot_positive_share']=s.clip(lower=0)/(s.clip(lower=0)+p.clip(lower=0));e['overlaps_prior_event']=e.anchor_clock<e.end.shift(1);e['same_second_reversal']=e.start.eq(e.end.shift(1))
    # finishing step (as stage3_formation_finish.py)
    e['driver']=np.where(e.spot_positive_share>=2/3,'spot_dominant',np.where(e.spot_positive_share<=1/3,'perp_dominant','balanced'));e['same_second_reentry']=e.same_second_reversal;e['same_second_reversal']=e.same_second_reentry&(e.sign==-e.sign.shift(1))
    # reproduce stored 2020-2025 final file
    ref=pd.read_parquet(F/f'formation_rms{half}.parquet').set_index('event_id');old=e[e.month<'2026'].set_index('event_id')
    assert len(ref)==len(old)==len(old.index.intersection(ref.index)),(len(ref),len(old))
    cols=['anchor_clock','spot_push_bps','perp_push_bps','center_push_bps','anchor_residual_bps','formation_seconds','group','formation_has_gap','overlaps_prior_event','same_second_reversal','same_second_reentry','driver','anchor_status','formation_missing_seconds','spot_positive_share']
    r=ref.loc[old.index,cols];o=old[cols];mism={}
    for c in cols:
        a=r[c];b=o[c]
        if a.dtype.kind=='f':ok=np.allclose(a.to_numpy(float),b.to_numpy(float),atol=1e-9,equal_nan=True)
        else:ok=bool((a.fillna('NA').astype(str).to_numpy()==b.fillna('NA').astype(str).to_numpy()).all())
        mism[c]=ok;assert ok,(half,c)
    new=e[e.month>='2026'].copy();_atomic_frame(new,'to_parquet',EXT/f'formation_rms{half}.parquet', index=False)
    report[str(half)]=dict(events_2026=len(new),reproduced_2020_2025=len(old),columns_checked=cols,unavailable_2026=int((new.group=='anchor_unavailable').sum()),cross_month_2026=int((new.anchor_status=='cross_month').sum()),max_identity_err_bps=float(abs(err[good]).max()),drivers={k:int(v) for k,v in new.driver.value_counts().items()})
_atomic_text(EXT/'validation.json',json.dumps(report,indent=2));print(json.dumps(report,indent=2))
