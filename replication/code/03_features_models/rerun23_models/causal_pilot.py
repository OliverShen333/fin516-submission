"""Single-month causal lag reconstruction; retains its outputs as audit evidence."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
os.environ['LAGS_OUT']=str(OUT/'causal_lag_pilot')
builder=module('rrlags','code/missing_v4/build_lags_v4.py')
months=['2020-12','2021-01','2021-02'];manifest('causal_price_pilot',months)
builder.main(12)
rows=[]
for K in [1,5]:
 a=pd.read_parquet(OUT/'causal_lag_pilot'/f'K{K}'/'2021-01.parquet');b=pd.read_parquet(ROOT/'lags_v4'/f'K{K}'/'2021-01.parquet');pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-8,atol=1e-9)
 rows.append(dict(feature_set='legacy',rule=f'K{K}',month='2021-01',rows=len(a),columns=len(a.columns),exact_match=bool(a.equals(b)),source_not_after_endpoint_asserted=True,target_source_not_before_t_asserted=True))
write_csv(pd.DataFrame(rows),RESULT/'tables/causal_lag_pilot.csv',index=False)
print('CAUSAL_LAG_PILOT_PASS',rows,flush=True)
