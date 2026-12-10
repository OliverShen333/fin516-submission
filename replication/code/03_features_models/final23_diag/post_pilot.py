# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from evaluate import main as evaluate_main
from repair_ale import repair
def main():
 evaluate_main();month=MONTHS[0];frame=pd.read_csv(OUT/'tasks'/f'{predtag(month)}_shapes.csv');fixed,audit=repair(frame);audit.to_csv(OUT/'checks/ale_pilot.csv',index=False);assert audit.centering_error.max()<1e-10 and audit.ols_contrast_error.max()<1e-10
 ev=pd.read_csv(OUT/'tasks'/f'eval_{month}.csv');assert len(ev)==84 and np.isfinite(ev[['delta_r2','delta_ic']]).all().all();assert (ev.delta_r2_lo<=ev.delta_r2_hi).all() and (ev.delta_ic_lo<=ev.delta_ic_hi).all();write_json(OUT/'checks/post_pilot_complete.json',dict(completed=True,comparison_cells=len(ev),ale_cells=len(audit),ale_centering_max=audit.centering_error.max(),ale_ols_max=audit.ols_contrast_error.max()));print('POST_PILOT_PASS',len(ev),len(audit),flush=True)
if __name__=='__main__':main()
