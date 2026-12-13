# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
from common_ref import *
DELAY=f.ROOT/'wf_v24_delay23'
THETAS=['all','0','0.25','0.5','1','2','3','5']
COSTS=[0,1,2,3,3.4,4,6,8,11.4,16,20,28]

def selected_ci(d,m,g):
    # Preserve every signal day, including days with no selected trades.
    _,di=np.unique(d.day.astype(str),return_inverse=True);nd=di.max()+1
    a=np.column_stack([np.bincount(di[m],minlength=nd),np.bincount(di[m],weights=g[m],minlength=nd)])
    bs=np.concatenate(list(boot(a,20262405)));ok=bs[:,0]>0
    return (np.quantile(bs[ok,1]/bs[ok,0],[.025,.975]) if ok.any() else [np.nan,np.nan]),int(ok.sum())

def overlap(d,h):
    # Half-open [start+1,start+1+h) positions. Touching endpoints do not overlap.
    st=np.sort(d.start.to_numpy()+1); n=len(st)
    if not n:return np.nan,np.nan
    duplicate=pd.Series(st).duplicated(keep=False).to_numpy()
    adjacent=np.diff(st)<h
    both=np.r_[False,adjacent]|np.r_[adjacent,False]
    return float(duplicate.mean()),float(both.mean())

def load(months,h):
    parts=[]
    for mo in months:
        cols=['event_id','h','month','day','start','driver','D','g_L0','g_L1','g_L2','x_T23_L1','x_T23_L2','x_T23_x0']
        d=pd.read_parquet(DELAY/'monthly'/f'{mo}.parquet',columns=cols,filters=[('h','==',h)])
        rc=['event_id','Y_cs_bps_actual','Y_cp_bps_actual','Y_cs_bps__frozen__T23','Y_cp_bps__frozen__T23']
        ref=pd.read_parquet(SRC/'tasks'/f'{mo}_h{h}_trees.parquet',columns=rc)
        assert d.event_id.tolist()==ref.event_id.tolist()
        spot=d.driver.to_numpy()=='spot_dominant'
        d['y_follow_log']=np.where(spot,ref.Y_cp_bps_actual,ref.Y_cs_bps_actual)
        d['x_follow_L0']=np.where(spot,ref.Y_cp_bps__frozen__T23,ref.Y_cs_bps__frozen__T23)
        xx=ref.Y_cs_bps__frozen__T23.to_numpy()+ref.Y_cp_bps__frozen__T23.to_numpy()
        assert _parity.matches(d.x_T23_x0.to_numpy(),xx)
        parts.append(d)
    return pd.concat(parts,ignore_index=True)

def main(pilot=False):
    assert_job();months=['2021-01','2025-12'] if pilot else MONTHS
    bridge=[];breakeven=[];capacity=[];checks=[]
    for h in [5,1]:
        d=load(months,h);nonbal=d.driver.isin(['spot_dominant','perp_dominant']).to_numpy()
        valid=np.isfinite(d[['g_L0','g_L1','g_L2']].to_numpy()).all(1)
        common=nonbal&valid;z=d[common]
        definitions=[('a','x_follow_L0','y_follow_log','Original T23 L0 follower forecast; oriented log return over [t,t+h]'),('b','x_T23_x0','g_L0','Original T23 L0 physical-leg forecast sum; oriented simple-return sum over [t,t+h]'),('c','x_T23_L1','g_L1','Refit L1 T23 physical-leg forecast sum; oriented simple-return sum over [t+1,t+1+h]'),('d','x_T23_L2','g_L2','Refit L2 T23 physical-leg forecast sum; oriented simple-return sum over [t+2,t+2+h]'),('e','x_T23_x0','g_L1','Fixed original T23 L0 physical-leg forecast sum; oriented simple-return sum over [t+1,t+1+h]')]
        for row,x,y,definition in definitions:
            ic=np.corrcoef(z[x],z[y])[0,1]
            bridge.append(dict(h=h,row=row,model='T23',predictor=x,target=y,target_definition=definition,n=len(z),pooled_ic=ic,n_signal=len(d),n_nonbalanced=int(nonbal.sum()),n_valid_L012_all=int(valid.sum()),n_valid_L012_nonbalanced=int(common.sum()),valid_entry_share_all_signals=common.mean(),valid_entry_share_nonbalanced=common.sum()/nonbal.sum(),balanced_excluded=True,common_event_ids_identical=True))
        g=d.g_L1.to_numpy();x=d.x_T23_L1.to_numpy();ok=np.isfinite(g)
        for theta in THETAS:
            sel=x>=(-np.inf if theta=='all' else float(theta));m=sel&ok;v=g[m]
            ci,nboot=selected_ci(d,m,g)
            for cost in COSTS:
                breakeven.append(dict(h=h,L=1,model='T23',theta=theta,kappa_bp=cost,n=int(m.sum()),n_selected=int(sel.sum()),n_signal=len(d),mean_g=float(v.mean()) if len(v) else np.nan,positive_g_share=float(np.mean(v>0)) if len(v) else np.nan,mean_net=float(v.mean()-cost) if len(v) else np.nan,breakeven_cost_bp=float(v.mean()) if len(v) else np.nan,mean_g_lo=ci[0],mean_g_hi=ci[1],mean_net_lo=ci[0]-cost,mean_net_hi=ci[1]-cost,bootstrap_valid_reps=nboot,bootstrap_seed=20262405,bootstrap_reps=9999,block_days=7,balanced_included=True))
        # Rank within each signal month, before entry availability is applied.
        for fraction in [.1,.01,.001]:
            chosen=np.zeros(len(d),bool);rank_counts=[]
            for mo,ix in d.groupby('month',sort=True).indices.items():
                ix=np.asarray(ix);finite=ix[np.isfinite(x[ix])];count=int(np.ceil(fraction*len(finite)))
                order=np.lexsort((d.event_id.to_numpy()[finite],d.start.to_numpy()[finite],-x[finite]))
                chosen[finite[order[:count]]]=True;rank_counts.append(dict(month=mo,n_month=len(ix),n_finite_forecast=len(finite),n_rank_selected=count))
            m=chosen&ok;v=g[m];s=d[m];ci,nboot=selected_ci(d,m,g)
            same,over=overlap(s,h);counts=s.groupby('day').size()
            capacity.append(dict(h=h,L=1,model='T23',top_fraction=fraction,n=int(m.sum()),n_rank_selected=int(chosen.sum()),n_signal=len(d),active_days=s.day.nunique(),signal_days=d.day.nunique(),mean_g=float(v.mean()) if len(v) else np.nan,mean_g_lo=ci[0],mean_g_hi=ci[1],max_single_day_share=float(counts.max()/len(s)) if len(s) else np.nan,same_entry_second_overlap_share=same,holding_interval_overlap_share=over,bootstrap_valid_reps=nboot,bootstrap_seed=20262405,bootstrap_reps=9999,block_days=7,balanced_included=True,rank_rule='ceil(fraction * finite predictions each month); descending x_T23_L1; ties start then event_id; valid entry applied after ranking'))
            save(rank_counts,WORK/'checks'/f'{"pilot_" if pilot else ""}capacity_h{h}_{fraction}.json')
        if pilot:
            ref=pd.read_csv(RES.parent/'2026-12-05_net_returns_grid/tables/monthly_reconciliation.csv',dtype={'theta':str})
            for mo in months:
                q=d[d.month==mo]
                for theta in ['all','0','1','2']:
                    r=ref[(ref.month==mo)&(ref.h==h)&(ref.model=='T23')&(ref.theta==theta)].iloc[0]
                    sel=(q.x_T23_L1>=(-np.inf if theta=='all' else float(theta)))&np.isfinite(q.g_L1);v=q.g_L1[sel]
                    err=float(v.mean()-r.mean_g) if len(v) else np.nan
                    checks.append(dict(month=mo,h=h,theta=theta,n=len(v),n_reference=r.n,n_error=len(v)-r.n,mean_g_error=err,passed=len(v)==r.n and (abs(err)<1e-9 or (not len(v) and pd.isna(r.mean_g)))))
        print('C_H',h,len(d),len(z),flush=True)
    prefix='pilot_' if pilot else ''
    for name,rows in [('C1_bridge',bridge),('C2_breakeven',breakeven),('C3_capacity',capacity)]:
        save(pd.DataFrame(rows),WORK/'parts'/f'{prefix}{name}.csv')
    if pilot:
        save(pd.DataFrame(checks),WORK/'parts'/'C_pilot_reconciliation.csv')
        assert all(c['passed'] for c in checks),checks
    else:
        new=pd.DataFrame(breakeven);new=new[new.kappa_bp==0]
        old=pd.read_csv(RES.parent/'2026-12-05_net_returns_grid/tables/gross_net_grid.csv',dtype={'theta':str})
        old=old[(old.model=='T23')&(old.L==1)&(old.scenario=='retail_dated')]
        ck=new.merge(old[['h','theta','n','mean_g']],on=['h','theta'],suffixes=('','_reference'),validate='one_to_one')
        ck['n_error']=ck.n-ck.n_reference;ck['mean_g_error']=ck.mean_g-ck.mean_g_reference
        ck['passed']=(ck.n_error==0)&((ck.mean_g_error.abs()<1e-9)|(ck.mean_g.isna()&ck.mean_g_reference.isna()))
        save(ck,WORK/'parts'/'C_grid_reconciliation.csv')
        assert ck.passed.all()

if __name__=='__main__':main('--pilot' in sys.argv)
