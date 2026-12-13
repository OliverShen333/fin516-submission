"""RMS2/RMS3 event catalogue for 2026, continuing the state from 2020-2025.
Replays 2020-01..2025-12 in memory (verifying opened/closed counts against the stored catalogue_monthly_state.csv),
then writes 2026 closures only. Existing 2020-2025 catalogue files stay untouched."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
import ext2026_common
import numpy as np,pandas as pd,json
import stage2_rms_full as s
O=s.O;MONTHS=s.MONTHS
old=pd.read_csv(O/'catalogue_monthly_state.csv')
state={h:np.array([0.,0.,0.,0.,0.,0.,0.,0.,0.,-1.]) for h in [2,3]};stats=[];checked=0
for mo in MONTHS:
    d=pd.read_parquet(O/'features'/(mo+'.parquet'));cl=d.clock.to_numpy();b=d.basis.to_numpy();mu=d.mu.to_numpy();reset=d.reset.to_numpy()
    for h in [2,3]:
        rows,state[h],opened,active,activevalid=s.catalogue_step(cl,b,mu,d['sigma'+str(h)].to_numpy(),d['eligible'+str(h)].to_numpy(),reset,d.spot.to_numpy(),d.perp.to_numpy(),state[h])
        rec=dict(month=mo,half=h,opened=opened,closed=len(rows),active_grid_points=active,active_valid_grid_points=activevalid,carried_active_end=bool(state[h][0]),carried_start=int(state[h][2]) if state[h][0] else -1)
        if mo<'2026':
            o=old[(old.month==mo)&(old.half==h)].iloc[0]
            for k in ['opened','closed','active_grid_points','active_valid_grid_points','carried_active_end','carried_start']:assert o[k]==rec[k],(mo,h,k,o[k],rec[k])
            checked+=1
        else:
            s.write_closed(rows,h,mo)
        stats.append(rec)
    print('CATALOGUE',mo,stats[-2:],flush=True)
last=int(cl[-1])
for h in [2,3]:
    st=state[h]
    if st[0]:s.write_closed([(st[2],float(last),st[3],st[4],st[5],st[6],st[7],st[8],st[9],3.,0.,0.,float(len(d)-1))],h,'end_of_dataset_2026')
_atomic_frame(pd.DataFrame([r for r in stats if r['month']>='2026']),'to_csv',O/'catalogue_monthly_state_2026.csv', index=False)
_atomic_text(O/'catalogue_validation_2026.json',json.dumps(dict(months_replayed=len(MONTHS),months_checked_against_stored=checked,months_written=11,last_clock=last,continuous_across_months=True),indent=2));print('DONE',checked)
