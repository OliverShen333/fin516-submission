# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
old=pd.read_csv(HOME/'results/2026-12-01_missing_data_rule/tables/r2_by_target_age.csv')
keys=['variant','horizon','target','leg','layer','target_age_group','group_priority']
rows=[]
for h in [1,5]:
 initial=pd.read_csv(OUT/'checks'/f'D_age_h{h}.csv');initial_lookup={(r.column,int(r.row)):r for r in initial.itertuples()}
 new=pd.read_csv(RESULT/'tables'/f'legacy_D_age_h{h}.csv').drop(columns='feature_set');ref=old[old.horizon==h];z=new.merge(ref,on=keys,suffixes=('_new','_old'),validate='one_to_one');assert len(z)==len(new)==len(ref)
 for i,r in z.iterrows():
  for col in ['n','sse','sst','pooled_oos_r2']:
   x=float(r[col+'_new']);y=float(r[col+'_old']);roundtrip=0. if np.isnan(x) and np.isnan(y) else abs(x-y);original=initial_lookup[(col,i)];absolute=float(original.abs_error);relative=absolute/max(abs(y),np.finfo(float).tiny);passed=relative<=1e-12 if col in ['sse','sst'] else absolute<=1e-9
   rows.append(dict(feature_set='legacy',**{k:r[k] for k in keys},column=col,serialized_new_value=x,serialized_old_value=y,abs_error=absolute,rel_error=relative,csv_roundtrip_abs_error=roundtrip,original_abs_pass=bool(original.passed),approved_pass=passed,tolerance_kind='relative_1e-12' if col in ['sse','sst'] else 'absolute_1e-9',abs_error_source=f'checks/D_age_h{h}.csv; column={col}; row={i}'))
df=pd.DataFrame(rows);df.to_csv(RESULT/'tables/D_age_tolerance_supplement_raw.csv',index=False);assert df.approved_pass.all();assert sum(~df.original_abs_pass)==5;print('D_APPROVED_RAW',len(df),'original_fail',sum(~df.original_abs_pass),'max_abs',df.abs_error.max(),'max_rel',df.rel_error.max(),flush=True)
