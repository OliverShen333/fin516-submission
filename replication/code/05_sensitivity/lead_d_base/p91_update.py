"""Prepared only; append p91 rows under flock. This task does not execute this file."""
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
SOURCE='results/2026-12-08_lead_d_base/tables/lead_d_base.csv'
def main():
    data=list(csv.DictReader((BASE/SOURCE).open()))
    assert len(data)==96
    rows=[]
    def add(r,leg,metric,value,lo='',hi=''):
        if not value or not math.isfinite(float(value)):return
        group=r['event_type'].split('_')[0];v=float(value)
        rows.append(dict(id=f"p91.leadD.{r['base']}.{r['period']}.{group}.{leg}.{metric}",section='p91',
            statement=f"IC {metric}: {r['base']}, {r['period']}, {group}-dominant events, {leg}; h=5, bp; refit within event type.",
            value=repr(v),unit='ratio' if metric=='ratio' else 'correlation',ci_lo=lo,ci_hi=hi,
            sample='2026 out of sample' if r['period']=='2026' else '2021-2025 walk-forward',horizon='5',scale='bps',
            model=r['base'],target=leg,period=r['period'],source_path=SOURCE,
            source_cell=f"base={r['base']}; period={r['period']}; event_type={r['event_type']}; leg={r['leg']}; metric={metric}",
            estimator='event-pooled Pearson IC increment; paired 7 observed-day noncircular block bootstrap; reps=9999; seed=20261553',
            caveat='Ratio suppressed when perp-target IC gain <=0.01; diff=spot-target gain minus perp-target gain.',
            evidence_level='evidence',status='current',display=f'{v:.3f}',fmt='f3',macro=f'{v:.3f}'))
    for r in data:
        add(r,r['leg'],'gain',r['gain'],r['lo'],r['hi'])
        if r['leg']=='spot':
            add(r,'diff','diff',r['diff_spot_minus_perp'],r['diff_lo'],r['diff_hi'])
            add(r,'diff','ratio',r['ratio'])
    ids=[r['id'] for r in rows];assert len(ids)==len(set(ids))
    p=BASE/'paper/ledger'
    with (p/'.ledger.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with (p/'ledger.csv').open(newline='') as fh:
            reader=csv.DictReader(fh);cols=reader.fieldnames;old=list(reader)
        assert not any(r['id'].startswith('p91.leadD.') for r in old),'Refuse duplicate p91 append'
        assert not set(ids)&{r['id'] for r in old}
        with (p/'ledger.csv').open('a',newline='') as fh:
            writer=csv.DictWriter(fh,fieldnames=cols)
            for r in rows:writer.writerow({c:r.get(c,'') for c in cols})
            fh.flush()
        print(len(rows),'rows appended')
if __name__=='__main__':main()
