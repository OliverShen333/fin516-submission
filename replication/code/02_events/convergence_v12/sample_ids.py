"""Exact old/new event-ID parity supplements monthly count parity."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
def main():
 rows=[];paths=[];end=int(pd.Timestamp('2025-12-31 23:59:59',tz='UTC').timestamp())
 for m in MONTHS[12:]:
  d,a=readmonth(m);paths += [a['events'],a['targets']]
  for h in [1,5]:
   path=ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h{h}_main_preds.parquet';paths.append(str(path))
   p=pd.read_parquet(path,columns=['event_id','driver','D','Y_cs_bps_actual','Y_cp_bps_actual']);assert p.event_id.is_unique
   expected=d.loc[d.start+h<=end].set_index('event_id');actual=p.set_index('event_id');exact=set(expected.index)==set(actual.index);q=expected.reindex(actual.index)
   driver=bool((q.driver==actual.driver).all());den=bool(np.array_equal(q.D,actual.D))
   cs=q.sign.to_numpy(float)*q[f'ys_h{h}'].to_numpy(float);cp=-q.sign.to_numpy(float)*q[f'yp_h{h}'].to_numpy(float)
   precision=max(float(np.max(np.abs(cs-actual.Y_cs_bps_actual.to_numpy(float)),initial=0)),float(np.max(np.abs(cp-actual.Y_cp_bps_actual.to_numpy(float)),initial=0)))
   rows.append(dict(month=m,horizon=h,new_n=len(d),old_n=len(p),calendar_boundary_n=int((d.start+h>end).sum()),exact_event_ids=exact,driver_exact=driver,D_exact=den,float32_actual_max_abs_bp=precision,passed=exact and driver and den))
 put(rows,TABLE/'event_id_parity.csv');js(dict(passed=all(r['passed'] for r in rows),cells=len(rows),calendar_boundary_n=sum(r['calendar_boundary_n'] for r in rows),max_actual_precision_diff_bp=max(r['float32_actual_max_abs_bp'] for r in rows)),OUT/'event_id_acceptance.json')
 with (OUT/'sample_input_paths.txt').open('x') as f:f.write('\n'.join(sorted(set(paths)))+'\n')
 print('sample IDs checked',len(rows),flush=True)
if __name__=='__main__':main()
