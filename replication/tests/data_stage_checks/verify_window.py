"""Check every event/lag file needed by a downstream model window."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-root',type=Path,required=True)
parser.add_argument('--months',nargs='+',required=True)
parser.add_argument('--reference-overview',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args = parser.parse_args()
signal = args.data_root/'derived/signal_dataset_v1'
reference = pd.read_csv(args.reference_overview).set_index('month')
rows = []
for month in args.months:
    source = signal/('dev' if month<'2025' else 'lockbox_2025')/(month+'.parquet')
    events = pd.read_parquet(source,columns=['event_id','driver'])
    assert events.event_id.is_unique
    assert len(events)==int(reference.loc[month,'all_events'])
    assert int(events.driver.eq('perp_dominant').sum())==int(reference.loc[month,'perp_events'])
    identifiers = events.event_id.to_numpy()
    old = pd.read_parquet(signal/'lags_v3'/(month+'.parquet'),columns=['event_id'])
    assert np.array_equal(identifiers,old.event_id)
    histories = {}
    for cap in [1,5]:
        data = pd.read_parquet(signal/f'lags_v4/K{cap}'/(month+'.parquet'),
                               columns=['event_id']+[f'hist_ok_h{h}' for h in [1,5,10,30,60]])
        assert np.array_equal(identifiers,data.event_id)
        histories[cap] = data.drop(columns='event_id').to_numpy(bool)
    assert (~histories[1]|histories[5]).all()
    qc = json.loads((signal/'lags_v4/qc'/(month+'.json')).read_text())
    assert qc['events']==len(events) and all(qc['checks'].values())
    rows.append(dict(month=month,events=len(events),perp_events=int(events.driver.eq('perp_dominant').sum()),
                     K1_hist_h1=int(histories[1][:,0].sum()),K5_hist_h1=int(histories[5][:,0].sum()),passed=True))
report = dict(months=args.months,rows=rows,events=sum(r['events'] for r in rows),
              data_bytes=sum(p.stat().st_size for p in args.data_root.rglob('*') if p.is_file()))
args.out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
