# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
checks=[]
for m in DEV_MONTHS[:13]:checks+=json.loads((OUT/'checks'/f'build_{m}.json').read_text())['checks']
checks+=json.loads((OUT/'checks/pilot_2021-01_fit.json').read_text())['checks']
df=pd.DataFrame(checks)
assert df[df.check!='L0_simple_target_original'].passed.all(),df[~df.passed].to_string()
assert (OUT/'pilot/2021-01.parquet').exists()
print(df.groupby('check').agg(count=('passed','size'),passed=('passed','sum'),max_error=('max_abs_error','max')).to_string(),flush=True)
with (OUT/'checks/pilot_gate.json').open('x') as f:json.dump(dict(passed=True,raw_simple_failures=int((~df[df.check=='L0_simple_target_original'].passed).sum())),f)
