"""Append validated sensitivity rows to the paper ledger; prepared only, NOT RUN.

Run explicitly only after all seven variants and the baseline gates are complete.
Uses flock and append-only writes; existing IDs are rejected without modification.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import csv, fcntl, math
from pathlib import Path

BASE=Path(_fin_config.resolve('repo', ''))
SOURCE=BASE/'results/2026-12-08_event_def_sens/tables/event_def_sens_summary.csv'
LEDGER=BASE/'paper/ledger/ledger.csv'

def main():
    gate=BASE/'results/2026-12-08_event_def_sens/tables/baseline_ic_parity.csv'
    with gate.open(newline='') as f:checks=list(csv.DictReader(f))
    assert len(checks)==8 and all(r['passed']=='True' for r in checks),'Baseline IC gate incomplete'
    with SOURCE.open(newline='') as f:rows=list(csv.DictReader(f))
    assert {r['variant'] for r in rows}=={'base','A','B','C','D','E','F'},'Incomplete variants'
    staged=[]
    for r in rows:
        value=float(r['value']);assert math.isfinite(value)
        sample=r['sample/period'];stat=r['statistic'];identifier=f"p93.evsens.{r['variant']}.{sample}.{stat}"
        assert all(ch.isalnum() or ch in '._-' for ch in identifier)
        count=stat.endswith('events')
        if count:assert value.is_integer()
        display=f'{int(value):,}' if count else format(value,'.3f')
        staged.append(dict(id=identifier,section='p93',statement=f"Event-definition sensitivity {r['variant']}: {stat}, {sample}.",value=r['value'],unit='count' if count else 'bp' if stat=='D_median' else 'correlation' if stat.endswith('_ic') else 'fraction',ci_lo=r['lo'],ci_hi=r['hi'],sample=sample,horizon='5',scale='bps',period=sample,source_path=str(SOURCE.relative_to(BASE)),source_cell=f"variant={r['variant']}; sample/period={sample}; statistic={stat}",estimator=f"seed={r['seed']}; reps={r['reps']}; n={r['n']}",evidence_level='evidence',status='current',fmt='int' if count else 'f3',display=display,macro=display.replace(',','{,}')))
    assert len({r['id'] for r in staged})==len(staged)
    with (LEDGER.parent/'.ledger.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with LEDGER.open(newline='') as f:
            reader=csv.DictReader(f);fields=reader.fieldnames;existing={r['id'] for r in reader}
        assert not existing.intersection(r['id'] for r in staged),'Existing p93 ID: refusing append'
        with LEDGER.open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction='raise',lineterminator='\n')
            writer.writerows({k:r.get(k,'') for k in fields} for r in staged);f.flush()
            import os
            os.fsync(f.fileno())
        fcntl.flock(lock,fcntl.LOCK_UN)

if __name__=='__main__':main()
