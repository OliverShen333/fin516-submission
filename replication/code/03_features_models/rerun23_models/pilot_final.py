# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from final import select2020,month
for name in ['B_table_path_coefficients_2020','B_table_cv_curves_2020','B_table_core_criteria','C_table_vif_by_feature','C_table_condition_numbers']:
 assert pd.read_csv(OUT/'checks'/(name+'.csv')).passed.all()
assert pd.read_csv(RESULT/'tables/D_age_tolerance_supplement_raw.csv').approved_pass.all()
assert pd.read_csv(OUT/'checks/final23_O23_2021-01.csv').passed.all()
select2020()
os.environ['RR1_COMPONENTS']='BCD'
month(0)
print('FINAL23_ALL_COMPONENTS_PILOT_PASS',flush=True)
