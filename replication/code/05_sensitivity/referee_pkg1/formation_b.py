# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common_ref import *

def main(pilot=False):
    assert_job();months=['2021-01','2025-12'] if pilot else MONTHS
    cols=['event_id','month','day','start','driver','sign','D','spot_push_bps','perp_push_bps','center_push_bps','anchor_residual_bps','formation_seconds','formation_has_gap','q']
    e=pd.concat([pd.read_parquet(f.ROOT/('dev' if m<'2025' else 'lockbox_2025')/f'{m}.parquet',columns=cols) for m in months],ignore_index=True)
    e['W_S']=e.spot_push_bps;e['W_P']=e.perp_push_bps;e['price_push']=e.W_S+e.W_P
    e['anchor_offset']=e.anchor_residual_bps+e.center_push_bps
    e['center_move']=-e.sign*e.center_push_bps
    e['price_share_D']=e.price_push/e.D
    e['identity_residual']=e.D-e.price_push-e.anchor_offset
    rows=[];edges=[]
    for period,(a,b) in PERIODS.items():
        z=e[(e.day.astype(str)>=a)&(e.day.astype(str)<b)]
        for driver in ['spot_dominant','perp_dominant','balanced','combined']:
            d=z if driver=='combined' else z[z.driver==driver]
            if not len(d):continue
            meta=dict(period=period,driver=driver,n=len(d))
            for c in ['D','W_S','W_P','price_push','anchor_offset','center_move','price_share_D','formation_seconds','identity_residual']:
                v=d[c].to_numpy();ok=np.isfinite(v);v=v[ok];q=np.quantile(v,[.1,.5,.9]) if len(v) else [np.nan]*3
                rows.append(dict(**meta,quantity=c,n_finite=len(v),mean=np.mean(v) if len(v) else np.nan,p10=q[0],p50=q[1],p90=q[2],max_abs=np.max(abs(v)) if len(v) else np.nan))
            missing=~np.isfinite(d.formation_seconds.to_numpy())|~np.isfinite(d.anchor_offset.to_numpy())
            for c,mask in [('W_S_nonpositive',d.W_S<=0),('W_P_nonpositive',d.W_P<=0),('both_nonpositive',(d.W_S<=0)&(d.W_P<=0)),('q_undefined',~np.isfinite(d.q)),('anchor_missing',missing),('formation_has_gap',d.formation_has_gap.fillna(False).astype(bool)),('identity_residual_over_1e-7',d.identity_residual.abs()>1e-7)]:
                edges.append(dict(**meta,case=c,count=int(np.sum(mask)),share=float(np.mean(mask))))
    prefix='B_pilot' if pilot else 'B'
    save(pd.DataFrame(rows),WORK/'parts'/f'{prefix}_formation_decomposition.csv')
    save(pd.DataFrame(edges),WORK/'parts'/f'{prefix}_edge_cases.csv')
    print('B_DONE',len(e),e.identity_residual.abs().max(),flush=True)

if __name__=='__main__':main('--pilot' in sys.argv)
