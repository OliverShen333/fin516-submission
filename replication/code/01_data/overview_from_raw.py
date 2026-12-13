"""Rebuild the three data inputs consumed from the original overview report.

Inputs are freshly constructed RMS features and final RMS2 formation rows.
Fee windows use 30 whole UTC days, exclude the announcement day, and assign
the event second as start-1, preserving the original descriptive definition.
"""
from stage_io import frame as _atomic_frame, text as _atomic_text
import json
import numpy as np
import pandas as pd
from raw_inputs import config


def build():
    derived = config.DATA_DIR / 'derived'
    formation = pd.read_parquet(derived / 'stage3_formation_v1/formation_rms2.parquet')
    formation = formation.loc[formation.month < '2026'].copy()
    months = sorted(formation.month.unique())
    calendar, paired = 0, 0
    provenance = []
    for month in months:
        path = derived / 'stage2_rms_full_v1/features' / (month + '.parquet')
        data = pd.read_parquet(path, columns=['clock', 'spot', 'perp'])
        both = np.isfinite(data.spot) & np.isfinite(data.perp)
        calendar += len(data)
        paired += int(both.sum())
        provenance.append(dict(month=month, calendar_seconds=len(data), both_vwap_seconds=int(both.sum()), source=str(path)))
    out = config.RESULTS_DIR / '2026-12-01_research_overview/data'
    out.mkdir(parents=True, exist_ok=True)
    _atomic_frame(pd.DataFrame(dict(sample=['Calendar seconds', 'Both-market VWAP'], seconds=[calendar, paired])),'to_csv',out / 'F01_coverage.csv', index=False)
    monthly = formation.groupby('month').agg(perp_events=('driver', lambda x: int(x.eq('perp_dominant').sum())), all_events=('event_id', 'size')).reset_index()
    monthly['perp_share_pct'] = 100 * monthly.perp_events / monthly.all_events
    _atomic_frame(monthly,'to_csv',out / 'F06_monthly_driver.csv', index=False)
    rows = []
    times = formation.start.to_numpy() - 1
    for date in ['2022-07-08', '2023-03-22']:
        switch = int(pd.Timestamp(date, tz='UTC').timestamp())
        for side, lo, hi in [('pre', switch-30*86400, switch), ('post', switch+86400, switch+31*86400)]:
            mask = (times >= lo) & (times < hi)
            total = int(mask.sum())
            count = int(formation.loc[mask, 'driver'].eq('perp_dominant').sum())
            rows.append(dict(half=2, cut=2/3, event_date=date, window_days=30, side=side, group='perp_dominant', events=count, total=total, pct=100*count/total if total else np.nan))
    _atomic_frame(pd.DataFrame(rows),'to_csv',out / 'fee_windows.csv', index=False)
    _atomic_text(out / 'provenance.json',json.dumps(dict(months=months, events=len(formation), coverage=provenance), indent=2)+'\n')


if __name__ == '__main__':
    build()
