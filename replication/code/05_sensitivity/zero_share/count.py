"""Read-only K5S zero accounting. All numerical work requires Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time
import numpy as np
import pandas as pd

BASE = Path(_fin_config.resolve('repo', ''))
OUT = BASE/'results/2026-12-08_zero_share'
ROOT = Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
PERIODS = {'P1':('2021-01-01','2022-07-08'), 'P2':('2022-07-08','2023-03-22'),
 'P3':('2023-03-22','2026-01-01'), 'P3a':('2023-03-22','2024-01-01'),
 'P3b':('2024-01-01','2025-01-01'), 'P3c':('2025-01-01','2026-01-01'),
 '2021-2025':('2021-01-01','2026-01-01'), '2026':('2026-01-01','2026-12-01')}
DRIVERS = ['spot_dominant','perp_dominant']

def quota():
    used = int(subprocess.check_output(['du','-sx','-B1',_fin_config.resolve('user', '')]).split()[0])
    assert used <= 9*1024**3, f'HOME ABOVE 9 GiB: {used}; STOP'
    return used

def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Slurm required'
    begin = time.time(); home_before = quota(); counts = []; checks = []; manifests = []
    def read(path, columns):
        stat = path.stat()
        manifests.append(dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, columns=columns))
        return pd.read_parquet(path, columns=columns)
    for month in pd.period_range('2021-01','2026-11',freq='M').astype(str):
        old = month < '2026'
        lagpath = ROOT/('lags_v4/K5' if old else 'wf_v30_oos2026/lags/K5')/f'{month}.parquet'
        cols = ['event_id','hist_ok_h1']+[f'{name}_{a}_h{h}' for h in [1,5] for a in 'sp' for name in ['tage','tzero']]+[f'y{a}_h{h}' for h in [1,5] for a in 'sp']
        lag = read(lagpath, cols)
        raw = read(ROOT/('dev' if month<'2025' else 'lockbox_'+month[:4])/f'{month}.parquet', ['event_id','start','driver'])
        raw = raw.merge(lag,on='event_id',validate='one_to_one')
        cutoff = int(pd.Timestamp('2025-12-31 23:59:59' if old else '2026-11-30 23:59:59',tz='UTC').timestamp())
        eligible = raw.hist_ok_h1 & (raw.start+5<=cutoff) & raw.driver.isin(DRIVERS)
        selected = raw.loc[eligible].copy()
        selected['day'] = pd.to_datetime(selected.start,unit='s',utc=True).dt.strftime('%Y-%m-%d')
        for h in [1,5]:
            frozenpath = ROOT/('wf_v21_final23/tasks' if old else 'wf_v30_oos2026/A/signal')/(f'{month}_h{h}_trees.parquet' if old else f'{month}_h{h}.parquet')
            frozen = read(frozenpath,['event_id','driver','sign','Y_cs_bps_actual','Y_cp_bps_actual'])
            frozen = frozen[frozen.driver.isin(DRIVERS)]
            assert selected.event_id.is_unique and frozen.event_id.is_unique
            assert set(selected.event_id)==set(frozen.event_id), (month,h,'eligibility mismatch')
            d = selected.merge(frozen,on=['event_id','driver'],validate='one_to_one')
            for leg,a,target,mult in [('spot','s','cs',1),('perp','p','cp',-1)]:
                y = d[f'y{a}_h{h}'].to_numpy()
                nofill = d[f'tzero_{a}_h{h}'].to_numpy(bool)
                age = d[f'tage_{a}_h{h}'].to_numpy()
                assert np.isfinite(y).all()
                assert np.array_equal(nofill,age==h)
                assert (age<=h).all() and (y[nofill]==0).all()
                assert np.array_equal(y*d.sign.to_numpy()*mult,d[f'Y_{target}_bps_actual'].to_numpy())
                d['nofill']=nofill; d['truezero']=(y==0)&~nofill; d['nonzero']=y!=0
                for sample,(lo,hi) in PERIODS.items():
                    q = d[d.day.ge(lo)&d.day.lt(hi)]
                    if q.empty: continue
                    types = ['combined']+DRIVERS if sample in ['2021-2025','2026'] else ['combined']
                    for event_type in types:
                        z = q if event_type=='combined' else q[q.driver.eq(event_type)]
                        counts.append(dict(sample=sample,h=h,leg=leg,event_type=event_type,n=len(z),
                          n_zero_nofill=int(z.nofill.sum()),n_zero_true=int(z.truezero.sum()),hit_denominator=int(z.nonzero.sum())))
            checks.append(dict(month=month,h=h,n=len(d),eligible_event_ids_equal=True,targets_equal=True,nofill_age_identity=True))
        print(month,len(selected),flush=True)
    keys=['sample','h','leg','event_type']
    out=pd.DataFrame(counts).groupby(keys,sort=False,as_index=False).sum()
    out['share_zero_nofill']=out.n_zero_nofill/out.n
    out['share_zero_true']=out.n_zero_true/out.n
    out['hit_denominator_share']=out.hit_denominator/out.n
    assert (out.n==out.n_zero_nofill+out.n_zero_true+out.hit_denominator).all()
    assert len(out)==48
    out=out[keys+['n','n_zero_nofill','share_zero_nofill','n_zero_true','share_zero_true','hit_denominator','hit_denominator_share']]
    out.to_csv(OUT/'tables/zero_share.csv',index=False,float_format='%.17g')
    pd.DataFrame(checks).to_csv(OUT/'checks/monthly_checks.csv',index=False)
    reconcile(out)
    paths=[BASE/'code/zero_share/count.py',BASE/'code/zero_share/run.sbatch',BASE/'code/missing_v4/build_lags_v4.py',BASE/'code/final23_models/common.py',BASE/'code/final23_models/evaluate.py',BASE/'code/leg_data/run.py',BASE/'code/oos2026/fit.py']
    provenance=dict(job=os.environ['SLURM_JOB_ID'],seconds=time.time()-begin,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
       home_before_bytes=home_before,home_after_bytes=quota(),numpy=np.__version__,pandas=pd.__version__,inputs=manifests,
       source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (OUT/'checks/provenance.json').write_text(json.dumps(provenance,indent=2))

def reconcile(out):
    ledger={r['id']:r for r in csv.DictReader((BASE/'paper/ledger/ledger.csv').open())}
    aliases={'P1':'P0','P2':'P1','P3a':'P2a','P3b':'P2b','P3c':'P2c','2021-2025':'ALL'}
    rows=[]
    def add(r,ref,src,kind):
        rows.append(dict(sample=r['sample'],h=r['h'],leg=r['leg'],event_type=r['event_type'],n=r['n'],reference_n=ref,difference=r['n']-ref,passed=r['n']==ref,reference=src,reference_kind=kind))
    for r in out.to_dict('records'):
        sample=r['sample'];h=r['h'];typ=r['event_type']
        if sample in aliases:
            rid=f'p35.model.{aliases[sample]}_{typ}_leading_bps_{h}_O23.n'
            assert rid in ledger, rid
            add(r,int(float(ledger[rid]['value'])),rid,'ledger count')
        elif sample=='P3':
            ids=[f'p35.model.{p}_combined_leading_bps_{h}_O23.n' for p in ['P2a','P2b','P2c']]
            add(r,sum(int(float(ledger[i]['value'])) for i in ids),' + '.join(ids),'sum of disjoint ledger counts')
        elif typ=='combined':
            add(r,int(float(ledger['p58.oos.n']['value'])),'p58.oos.n','ledger h5 count; common h1/h5 eligibility verified')
        # Reconcile every cell to the p85 source tables as well (same sample for h1).
        table='two_by_two_legs_wide.csv' if typ!='combined' else 'table2_legs_wide.csv' if sample in ['2021-2025','2026'] else 'period_legs_wide.csv'
        ref=pd.read_csv(BASE/'results/2026-12-08_leg_data/tables'/table)
        period='ALL' if sample=='2021-2025' else 'OOS2026' if sample=='2026' else sample
        q=ref[ref.period.eq(period)&ref.driver.eq(typ)&ref.model.eq('O23')&ref.scale.eq('bps')]
        assert len(q)==1,(sample,typ,table,len(q))
        add(r,int(q.iloc[0][r['leg']+'_leg_n']),f'p85 source: {table}; period={period}; driver={typ}; O23; bps','p85 h5 source count; common h1/h5 eligibility verified')
    rec=pd.DataFrame(rows);rec.to_csv(OUT/'tables/count_reconciliation.csv',index=False)
    assert rec.passed.all(),rec[~rec.passed]

if __name__=='__main__': main()
