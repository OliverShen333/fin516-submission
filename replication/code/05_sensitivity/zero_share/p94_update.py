"""Append p94 zero-accounting rows under flock; prepared only, NOT executed.

Works here or after copying to paper/ledger/p94_update.py. Invoke with --apply
to append; without --apply it only prints the proposed row count.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import argparse
import csv
import fcntl
import math
import os
from pathlib import Path

BASE = _fin_config.REPO_DIR
SOURCE = 'results/2026-12-08_zero_share/tables/zero_share.csv'
STATS = ['n','n_zero_nofill','share_zero_nofill','n_zero_true','share_zero_true','hit_denominator','hit_denominator_share']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    with (BASE/SOURCE).open(newline='') as f:
        source=list(csv.DictReader(f))
    assert len(source)==48
    pending=[]
    for row in source:
        n=int(row['n']);nf=int(row['n_zero_nofill']);nt=int(row['n_zero_true']);hd=int(row['hit_denominator'])
        assert n>0 and min(nf,nt,hd)>=0 and n==nf+nt+hd
        for stat,num in [('share_zero_nofill',nf),('share_zero_true',nt),('hit_denominator_share',hd)]:
            assert math.isclose(float(row[stat]),num/n,rel_tol=1e-14,abs_tol=1e-15)
        suffix={'combined':'','spot_dominant':'_spotled','perp_dominant':'_perpled'}[row['event_type']]
        for stat in STATS:
            value=float(row[stat]);count=stat in ['n','n_zero_nofill','n_zero_true','hit_denominator']
            display=str(int(value)) if count else f'{100*value:.4f}%'
            pending.append(dict(id=f"p94.zero.{row['sample']}.h{row['h']}.{row['leg']}.{stat}{suffix}",
                section='p94',statement=f"{stat}: {row['sample']}, h={row['h']}, {row['leg']} leg, {row['event_type']} events.",
                value=repr(value),unit='count' if count else 'fraction',sample=row['sample'],horizon=row['h'],scale='bps',period=row['sample'],
                source_path=SOURCE,source_cell=f"sample={row['sample']}; h={row['h']}; leg={row['leg']}; event_type={row['event_type']}; col={stat}",
                estimator='Direct K5S event count; hit denominator=sum(actual target != 0); no-fill=tzero; true-zero=(actual == 0) & ~tzero',
                notes='Balanced events excluded, identical p85 evaluation sample; both kinds of zero are excluded from the hit-rate denominator.',
                evidence_level='evidence',status='current',display=display,fmt='int' if count else 'pct4',macro=display.replace('%',r'\%')))
    assert len({r['id'] for r in pending})==len(pending)
    if not args.apply:
        print(f'{len(pending)} proposed rows; no writes (use --apply after review).')
        return
    ledger=BASE/'paper/ledger'
    with (ledger/'.ledger.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # Reread after locking to avoid racing another append-only updater.
        with (ledger/'ledger.csv').open(newline='') as f:
            reader=csv.DictReader(f);cols=reader.fieldnames;existing=list(reader)
        assert cols and len({r['id'] for r in existing})==len(existing)
        by_id={r['id']:r for r in existing}; additions=[]
        for row in pending:
            normalized={c:row.get(c,'') for c in cols}
            if row['id'] in by_id:
                assert by_id[row['id']]==normalized, f"Conflicting existing id: {row['id']}"
            else:
                additions.append(normalized)
        if additions:
            with (ledger/'ledger.csv').open('a',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=cols)
                writer.writerows(additions)
                f.flush();os.fsync(f.fileno())
        print(f'{len(additions)} rows appended; {len(pending)-len(additions)} identical rows already present.')

if __name__=='__main__': main()
