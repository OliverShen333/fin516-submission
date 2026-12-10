"""Exercise all aggregation branches on the two numerical parity pilot months."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from evaluate import *

def main():
    rows=[];ics_rows=[]
    for mo in ['2021-01','2026-01']:
        ref=pd.read_parquet(refpred(mo),filters=[('h','==',5)])
        for mode in ['exact','ffill']:
            d=pd.read_parquet(OUT/'monthly'/f'{mode}_{mo}.parquet')
            for model in ['O23','T23']:
                for L in [1,2]:
                    g=grid(d,model,L,SEED);g['month']=mo;g['mode']=mode;rows.append(g)
                    i=ics(d,ref,model,L);i['month']=mo;i['mode']=mode;ics_rows.append(i)
                    assert (g[g.theta=='all'].n==len(d)).all() if mode=='ffill' else True
                    if mode=='exact':
                        z=grid(ref,model,L,SEED)
                        assert g.n.tolist()==z.n.tolist()
                        assert np.allclose(g['mean'],z['mean'],atol=1e-9,rtol=0,equal_nan=True)
                        assert np.allclose(g.lo,z.lo,atol=1e-9,rtol=0,equal_nan=True)
                        assert np.allclose(g.hi,z.hi,atol=1e-9,rtol=0,equal_nan=True)
    pd.concat(rows).to_csv(RES/'tables/pilot_grid.csv',index=False)
    pd.concat(ics_rows).to_csv(RES/'tables/pilot_ic.csv',index=False)
    (RES/'pilot_acceptance.json').write_text(json.dumps(dict(passed=True,months=['2021-01','2026-01'],exact_grid_tolerance=1e-9,ffill_all_events_retained=True),indent=2))

if __name__=='__main__':main()
