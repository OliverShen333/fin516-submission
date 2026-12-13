"""Fixed T23 h=5 L=1 event sums; read predictions only, never fit models."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import argparse, hashlib, json, math, os, sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE=Path(_fin_config.resolve('repo', ''))
OUT=BASE/'results/2026-12-06_cumret'
ROOT=Path(_fin_config.resolve('data', ''))
DEV=ROOT/'derived/signal_dataset_v1/wf_v24_delay23/monthly'
OOS=ROOT/'derived/signal_dataset_v1/wf_v30_oos2026/A/monthly'
TMP=ROOT/'cumret_2026-12-06'
THETA=[0.5,1.,2.]
ZERO0=pd.Timestamp('2022-07-08 14:00',tz='UTC').timestamp()
ZERO1=pd.Timestamp('2023-03-22',tz='UTC').timestamp()

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'All computation must run under Slurm'
    dest=OUT/('tables/pilot' if args.pilot else 'tables');dest.mkdir(parents=True,exist_ok=True)
    TMP.mkdir(parents=True,exist_ok=True)
    months=['2021-01'] if args.pilot else [f'{y}-{m:02d}' for y in range(2021,2027) for m in range(1,12 if y==2026 else 13)]
    frames=[];manifest=[];schema=[];anomalies=[]
    for mo in months:
        p=(DEV if mo<'2026' else OOS)/f'{mo}.parquet'
        names=pq.read_schema(p).names
        required=['event_id','h','start','g_L1','x_T23_L1']
        assert set(required)<=set(names),(p,names)
        before=sha(p)
        d=pd.read_parquet(p,columns=required);d=d[d.h==5].copy()
        assert d.event_id.is_unique
        observed_month=pd.to_datetime(d.start,unit='s',utc=True).dt.strftime('%Y-%m')
        for _,r in d.loc[observed_month!=mo].iterrows():
            anomalies.append(dict(path=str(p),file_month=mo,event_id=r.event_id,start=r.start,event_time_utc=pd.Timestamp(r.start,unit='s',tz='UTC').isoformat(),actual_month=pd.Timestamp(r.start,unit='s',tz='UTC').strftime('%Y-%m'),g_L1=r.g_L1,x_T23_L1=r.x_T23_L1,action='retained upstream event unchanged'))
        d['month']=mo;frames.append(d)
        manifest.append(dict(path=str(p),sha_before=before,sha_after=sha(p)))
        schema.append(dict(path=str(p),columns=names))
    pd.DataFrame(anomalies,columns=['path','file_month','event_id','start','event_time_utc','actual_month','g_L1','x_T23_L1','action']).to_csv(dest/'boundary_anomalies.csv',index=False)
    all_events=pd.concat(frames,ignore_index=True)
    assert not all_events.duplicated(['month','event_id']).any()
    all_events['entry']=all_events.start+1
    all_events['year']=pd.to_datetime(all_events.entry,unit='s',utc=True).dt.year
    all_events['cost_bp']=np.where((all_events.entry>=ZERO0)&(all_events.entry<ZERO1),3.4,11.4)
    selected=[];rows=[];ident=[]
    for theta in THETA:
        d=all_events[(all_events.x_T23_L1>=theta)&np.isfinite(all_events.g_L1)].copy()
        d=d.sort_values(['start','month','event_id'],kind='stable');d['theta']=theta
        d['net_reference_bp']=d.g_L1-d.cost_bp
        d['cum_gross_bp']=d.g_L1.cumsum();d['cum_net_reference_bp']=d.net_reference_bp.cumsum()
        selected.append(d)
        for year in ([2021] if args.pilot else range(2021,2027)):
            z=d[d.year==year];n=len(z);total=math.fsum(z.g_L1)
            rows.append(dict(theta=theta,year=year,n=n,gross_sum_bp=total,mean_g=total/n if n else np.nan,net_reference_sum_bp=math.fsum(z.net_reference_bp)))
        n=len(d);total=math.fsum(d.g_L1);mean=total/n if n else np.nan;end=float(d.cum_gross_bp.iloc[-1]) if n else 0.
        ident.append(dict(theta=theta,n=n,curve_end_bp=end,event_sum_bp=total,mean_g=mean,n_times_mean_bp=n*mean if n else 0.,curve_sum_error_bp=end-total,identity_pass=bool(np.isclose(end,total,atol=1e-9,rtol=0))))
    yearly=pd.DataFrame(rows);yearly.to_csv(dest/'cum_by_year.csv',index=False)
    ids=pd.DataFrame(ident);ids.to_csv(dest/'terminal_reconciliation.csv',index=False)
    assert ids.identity_pass.all()
    events=pd.concat(selected,ignore_index=True)
    events.to_parquet(TMP/('pilot_selected_events.parquet' if args.pilot else 'selected_events.parquet'),index=False)
    checks=[]
    if not args.pilot:
        ref=pd.read_csv(BASE/'results/2026-12-05_net_returns_grid/tables/gross_net_by_year.csv')
        ref=ref[(ref.model=='T23')&(ref.h==5)&(ref.L==1)&(ref.scenario=='VIP9_dated')]
        ref=ref.assign(theta=pd.to_numeric(ref.theta,errors='coerce'),year=pd.to_numeric(ref.group))
        grid=pd.read_csv(BASE/'results/2026-12-05_net_returns_grid/tables/gross_net_grid.csv')
        oos=pd.read_csv(BASE/'results/2026-12-06_oos2026_run/tables/trading_drill.csv')
        oos=oos[(oos.scope=='pooled')&(oos.model=='T23')&(oos.h==5)&(oos.L==1)&(oos.scenario=='gross')].copy()
        oos['theta']=pd.to_numeric(oos.theta,errors='coerce')
        for row in rows:
            source=(ref[(ref.theta==row['theta'])&(ref.year==row['year'])] if row['year']<2026 else oos[oos.theta==row['theta']])
            assert len(source)==1
            r=source.iloc[0];target=float(r.mean_g if row['year']<2026 else r['mean'])
            err=row['mean_g']-target
            ok=row['n']==int(r.n) and bool(np.isclose(row['mean_g'],target,atol=1e-9,rtol=0,equal_nan=True))
            checks.append(dict(**row,source_n=int(r.n),source_mean_g=target,n_error=row['n']-int(r.n),mean_error=err,passed=ok))
        for theta in THETA:
            z=events[(events.theta==theta)&(events.year<2026)]
            r=grid[(grid.model=='T23')&(grid.h==5)&(grid.L==1)&(pd.to_numeric(grid.theta,errors='coerce')==theta)&(grid.scenario=='VIP9_dated')].iloc[0]
            assert len(z)==r.n and abs(z.g_L1.mean()-r.mean_g)<=1e-9
        pd.DataFrame(checks).to_csv(dest/'source_reconciliation.csv',index=False)
        assert all(r['passed'] for r in checks)
        plot(events)
    assert all(r['sha_before']==r['sha_after'] for r in manifest)
    pd.DataFrame(manifest).to_csv(dest/'input_hashes.csv',index=False)
    (dest/'schemas.json').write_text(json.dumps(schema,indent=2))
    summary=dict(job=os.environ['SLURM_JOB_ID'],pilot=args.pilot,months=len(months),input_events=len(all_events),source_checks=len(checks),source_failures=sum(not r['passed'] for r in checks),max_mean_error=max((abs(r['mean_error']) for r in checks if np.isfinite(r['mean_error'])),default=0),event_file=str(TMP/('pilot_selected_events.parquet' if args.pilot else 'selected_events.parquet')))
    (dest/'runtime.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary));print(yearly.to_string(index=False));print(ids.to_string(index=False))

def plot(events):
    sys.path.insert(0,str(_fin_config.PACKAGE_DIR/'code/06_paper_assets/figures'))  # the layout's paper/ is the writable run directory and holds no shipped file
    import figstyle
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    figstyle.apply()
    fg=OUT/'figures';fg.mkdir(exist_ok=True)
    for net in [False,True]:
        fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
        for ax,theta in zip(axes,THETA):
            d=events[events.theta==theta];col='cum_net_reference_bp' if net else 'cum_gross_bp'
            dev=d[d.year<2026];oos=d[d.year==2026]
            x0=pd.Timestamp('2021-01-01',tz='UTC');cut=pd.Timestamp('2026-01-01',tz='UTC');x1=pd.Timestamp('2026-12-01',tz='UTC')
            # Step functions show every event, no resampling, decimation or smoothing.
            ax.step([x0]+pd.to_datetime(dev.start,unit='s',utc=True).tolist()+[cut],[0.]+dev[col].tolist()+[float(dev[col].iloc[-1]) if len(dev) else 0.],where='post',color='C0',lw=1,label='2021–2025')
            baseline=float(dev[col].iloc[-1]) if len(dev) else 0.
            ax.step([cut]+pd.to_datetime(oos.start,unit='s',utc=True).tolist()+[x1],[baseline]+oos[col].tolist()+[float(oos[col].iloc[-1]) if len(oos) else baseline],where='post',color='C1',lw=1,label='2026 out of sample')
            if net:
                ax.step([x0]+pd.to_datetime(d.start,unit='s',utc=True).tolist()+[x1],[0.]+d.cum_gross_bp.tolist()+[float(d.cum_gross_bp.iloc[-1]) if len(d) else 0.],where='post',color='0.4',ls=':',lw=.9,label='Gross, identical events')
            ax.axvspan(pd.Timestamp(ZERO0,unit='s',tz='UTC'),pd.Timestamp(ZERO1,unit='s',tz='UTC'),color='0.9',zorder=0)
            ax.axvline(cut,color='0.35',ls='--',lw=.8);ax.axhline(0,color='0.6',lw=.5)
            final=float(d[col].iloc[-1]) if len(d) else 0.
            ax.set_title(f'θ = {theta:g} bp   |   N = {len(d):,}   |   total = {final:,.6f} bp',loc='left')
            ax.set_ylabel('Cumulative net (bp)' if net else 'Cumulative gross (bp)')
            ax.ticklabel_format(axis='y',style='plain',useOffset=False)
            ax.legend(loc='best');ax.set_xlim(x0,x1)
            if not len(oos):ax.text(.99,.08,'2026: N = 0; cumulative value carried forward',transform=ax.transAxes,ha='right',fontsize=7)
        axes[-1].xaxis.set_major_locator(mdates.YearLocator());axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        axes[-1].set_xlabel('Event trigger date (UTC)')
        fig.suptitle('T23, h = 5 seconds, entry delay = 1 second' + (' — net reference' if net else ' — cumulative gross event returns'),fontsize=11)
        fig.text(.5,.018,'Single-leg nominal bp; overlapping events counted individually; no capital constraint or compounding.\nGray band: spot zero-fee window. Net reference deducts 3.4 bp inside / 11.4 bp outside at each entry.',ha='center',fontsize=7)
        fig.tight_layout(rect=[0,.055,1,.96])
        stem='cum_net_reference' if net else 'cum_gross'
        fig.savefig(fg/f'{stem}.png',dpi=180)
        if not net:fig.savefig(fg/f'{stem}.pdf')
        plt.close(fig)

if __name__=='__main__':main()
