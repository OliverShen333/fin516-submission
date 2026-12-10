"""Descriptive exact covariance decomposition and fixed-prediction rescaling."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from run import *
def decompose(k):
    quota();sample=['2021-2025','2026'][k];d=load(sample);covs=[];cross=[]
    for period,(lo,hi) in PERIODS.items():
        if (period=='OOS2026')!=(sample=='2026'):continue
        allp=d[d.day.ge(lo)&d.day.lt(hi)]
        for driver in GROUPS:
            q=allp if driver=='combined' else allp[allp.driver.eq(driver)]
            q=q.reset_index(drop=True);months,mi=np.unique(q.month,return_inverse=True)
            for model,role,scale in itertools.product(['O23','T23'],ROLES,['bps','norm']):
                x=arr(q,role,scale,model);y=arr(q,role,scale);base=rowbase(sample,period,driver,role,scale,model,q)
                ma=daily(mi,len(months),x,y);mx=ma[:,1]/ma[:,0];my=ma[:,2]/ma[:,0]
                wx=x-mx[mi];wy=y-my[mi];bx=mx[mi]-x.mean();by=my[mi]-y.mean()
                vc=float(np.mean(wx*wy));bc=float(np.mean(bx*by));tc=float(np.mean((x-x.mean())*(y-y.mean())))
                vx=float(np.mean(wx**2));vy=float(np.mean(wy**2));vx_b=float(np.mean(bx**2));vy_b=float(np.mean(by**2))
                ic=(vc+bc)/np.sqrt((vx+vx_b)*(vy+vy_b));within=vc/np.sqrt(vx*vy)
                assert abs(tc-vc-bc)<1e-9 and abs(ic-np.corrcoef(x,y)[0,1])<1e-10
                covs.append(dict(**base,total_covariance=tc,within_month_covariance=vc,between_month_covariance=bc,between_covariance_share=bc/tc,within_variance_prediction=vx,between_variance_prediction=vx_b,within_variance_actual=vy,between_variance_actual=vy_b,between_actual_variance_share=vy_b/(vy+vy_b),between_prediction_variance_share=vx_b/(vx+vx_b),reconstructed_pooled_ic=ic,within_month_ic=within,ic_reconstruction_error=ic-np.corrcoef(x,y)[0,1]))
                other='norm' if scale=='bps' else 'bps';xp=arr(q,role,other,model)*(q.D.to_numpy() if scale=='bps' else 1/q.D.to_numpy())
                pt,_,_=summarize(q,xp,y,boot=False)
                for j,method in enumerate(['pooled','within_month_demeaned','monthly_mean']):cross.append(dict(**base,prediction_training_scale=other,evaluation_scale=scale,rescaling='multiply_D' if scale=='bps' else 'divide_D',ic_method=method,ic=pt[j],inference='point_estimate_only'))
    save(pd.DataFrame(covs),f'parts/covariance_{k}.csv');save(pd.DataFrame(cross),f'parts/cross_scale_{k}.csv')
if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID');decompose(int(os.environ['SLURM_ARRAY_TASK_ID']))
