"""PREPARED ONLY, NOT RUN. Append p90 forward-filled robustness cells under flock.

May be copied to paper/ledger after independent review; existing rows are never changed.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import csv,fcntl,math,os
from pathlib import Path
BASE=Path(_fin_config.resolve('repo', ''))
SOURCE='results/2026-12-08_ffill_entry/tables/'

def main():
    rows=[]
    def add(r,suffix,value,source,cell,unit='bp',lo='',hi=''):
        if not value or not math.isfinite(float(value)):return
        v=float(value)
        count=unit=='count';display=f'{int(v):,}' if count else f'{v:.6f}'
        rows.append(dict(id=f"p90.ffill.{r['sample']}.{r['model']}.L{r['L']}.h5.{suffix}",section='p90',statement='Forward-filled entry robustness; '+cell,value=repr(v),unit=unit,ci_lo=lo,ci_hi=hi,sample=r['sample'],horizon='5',scale='bps',model=r['model'],target=r.get('target','two-leg simple gross return'),period=r['sample'],source_path=SOURCE+source,source_cell=cell,estimator='12-month monthly refit; noncircular 7 observed-day blocks; reps=9999; seed=20261553',caveat='VWAP proxy; fixed thresholds; no threshold optimization',evidence_level='evidence' if float(r.get('n',0))>=1000 else 'disclosure',status='current',display=display,fmt='int' if count else 'f6',macro=display.replace(',','{,}') if count else display))
    with (BASE/SOURCE/'gross_net_grid.csv').open() as f:
        for r in csv.DictReader(f):
            if r['mode']!='ffill' or r['scope']!='all' or r['scenario'] not in ['gross','retail_dated','VIP9_dated']:continue
            kind={'gross':'gross','retail_dated':'net_retail','VIP9_dated':'net_vip'}[r['scenario']]
            cell='; '.join(f'{k}={r[k]}' for k in ['sample','model','L','theta','scenario','scope','mode'])
            for metric in ['mean','lo','hi','n']:
                add(r,f"{r['theta']}.{kind}.{metric}",r[metric],'gross_net_grid.csv',cell+'; column='+metric,'count' if metric=='n' else 'bp',r['lo'] if metric=='mean' else '',r['hi'] if metric=='mean' else '')
    with (BASE/SOURCE/'ic.csv').open() as f:
        for r in csv.DictReader(f):
            if r['mode']!='ffill':continue
            cell='; '.join(f'{k}={r[k]}' for k in ['sample','model','L','subset','target','mode'])
            for label,key in [('mean','ic'),('lo','lo'),('hi','hi'),('n','n')]:
                add(r,f"ic.{r['subset']}.{r['target']}.{label}",r[key],'ic.csv',cell+'; column='+key,'count' if key=='n' else 'correlation',r['lo'] if key=='ic' else '',r['hi'] if key=='ic' else '')
    ids=[r['id'] for r in rows];assert len(ids)==len(set(ids))
    ledger=BASE/'paper/ledger'
    with (ledger/'.ledger.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with (ledger/'ledger.csv').open(newline='') as f:
            reader=csv.DictReader(f);cols=reader.fieldnames;current=list(reader)
        assert not set(ids)&{r['id'] for r in current},'Refuse duplicate IDs; no existing row will be modified'
        with (ledger/'ledger.csv').open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=cols)
            for row in rows:writer.writerow({c:row.get(c,'') for c in cols})
            f.flush();os.fsync(f.fileno())
    print(len(rows),'rows appended')

if __name__=='__main__':main()
