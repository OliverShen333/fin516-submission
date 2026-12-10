"""Prepared only: append p89 diagnostic rows, holding flock across read/check/append.

Can run from code/od_interact or from paper/ledger; never updates existing rows.
No invocation is part of this diagnostic task.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import csv
import fcntl
import math
from pathlib import Path

BASE=Path(_fin_config.resolve('repo', ''))
P=BASE/'paper/ledger'
SOURCE='results/2026-12-08_od_interact/tables/od_interact_legs.csv'

def main():
    result=list(csv.DictReader((BASE/SOURCE).open()))
    assert len(result)==70
    rows=[]
    for r in result:
        for metric,key in [('ic','ic'),('delta','delta_vs_O23'),('share','share_of_gap_closed')]:
            if not r[key] or not math.isfinite(float(r[key])):continue
            v=float(r[key]);lo,hi=(r['lo'],r['hi']) if metric=='ic' else (r['delta_lo'],r['delta_hi']) if metric=='delta' else ('','')
            rows.append(dict(id=f"p89.od.{r['model']}.{r['leg']}.{r['sample']}.{metric}",section='p89',statement=f"Normalized h=5 {metric} for {r['model']}, {r['leg']} leg, {r['sample']}; delta versus O23; share=(IC_model-IC_O23)/(IC_T23-IC_O23).",value=repr(v),unit='fraction' if metric=='share' else 'correlation',ci_lo=lo,ci_hi=hi,sample=r['sample'],horizon='5',model=r['model'],scale='norm',period='ALL' if r['sample']=='2021-2025' else 'OOS2026' if r['sample']=='2026' else r['sample'],source_path=SOURCE,source_cell=f"model={r['model']}; leg={r['leg']}; sample={r['sample']}; column={key}",estimator='event-pooled Pearson; paired noncircular 7 observed-day block bootstrap; reps=9999; seed=20261552; share point estimate suppressed for gap<=0.01',evidence_level='evidence',status='current',display=f'{v:.3f}',fmt='f3',macro=f'{v:.3f}'))
    ids=[r['id'] for r in rows];assert len(ids)==len(set(ids))
    with (P/'.ledger.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with (P/'ledger.csv').open(newline='') as fh:
            reader=csv.DictReader(fh);cols=reader.fieldnames;cur=list(reader)
        assert not any(r['id'].startswith('p89.') for r in cur),'p89 rows already exist; refuse duplicate append'
        assert not set(ids)&{r['id'] for r in cur}
        with (P/'ledger.csv').open('a',newline='') as fh:
            writer=csv.DictWriter(fh,fieldnames=cols)
            for row in rows:writer.writerow({c:row.get(c,'') for c in cols})
        print(len(rows),'rows appended')

if __name__=='__main__':main()
