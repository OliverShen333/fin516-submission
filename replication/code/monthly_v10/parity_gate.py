# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.monthly_v10.common import *
fine=pd.concat([pd.read_csv(PART/'months'/f'{m}_fine.csv') for m in MONTHS],ignore_index=True)
fine=fine.loc[(fine.period=='P0')&(fine.horizon==5)&(fine.D_bin=='1–2')&fine.target.isin(['Y_cp_bps','Y_cp_norm'])]
fine=fine.groupby(['period','horizon','driver','D_bin','target'])[['n','sse','l0_sse']].sum().reset_index();fine['r2_new']=1-fine.sse/fine.l0_sse
old=pd.read_csv(OUT.parent/'2026-12-02_regime_variation/tables/stratified_r2.csv');old=old.loc[old.layer=='FULL1s']
got=fine.merge(old,on=['period','horizon','driver','D_bin','target'],suffixes=('_new','_old'));got['abs_diff']=abs(got.r2_new-got.r2)
assert len(got)==4 and got.abs_diff.max()<1e-9 and np.array_equal(got.n_new,got.n_old)
put(got,OUT/'initial_parity_gate.csv');print(got[['driver','target','r2','r2_new','abs_diff']].to_string(index=False),flush=True)
