"""Build settled eight-hour funding observations directly from raw ZIP archives."""
from stage_io import frame as _atomic_frame, text as _atomic_text
import argparse
import json
import zipfile
import numpy as np
import pandas as pd
from raw_inputs import config, manifest, raw_path, checksum


def build(through='2026-11'):
    frames, audit = [], []
    for row in manifest(through):
        if row['dataset'] != 'binance_funding':
            continue
        path = raw_path(row)
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith('.csv')]
            assert len(names) == 1
            with archive.open(names[0]) as stream:
                frame = pd.read_csv(stream)
        stamps = pd.to_datetime(frame.calc_time, unit='ms', utc=True)
        assert stamps.dt.strftime('%Y-%m').eq(row['date']).all()
        frame['source_month'] = row['date']
        frames.append(frame)
        audit.append(dict(month=row['date'], rows=len(frame), path=str(path), sha256=checksum(path)))
    data = pd.concat(frames, ignore_index=True).sort_values('calc_time').reset_index(drop=True)
    assert data.calc_time.is_unique and np.isfinite(data.last_funding_rate).all()
    assert data.funding_interval_hours.eq(8).all()
    slots = data.calc_time.to_numpy() // 28800000
    assert np.array_equal(slots, np.arange(slots[0], slots[-1]+1))
    data['funding_bps'] = data.last_funding_rate * 10000
    dev = config.DATA_DIR / 'derived/stage3_funding_v1'
    dev.mkdir(parents=True, exist_ok=True)
    _atomic_frame(data.loc[data.source_month < '2026'],'to_parquet',dev / 'funding.parquet', index=False)
    ext = config.DATA_DIR / 'derived/signal_dataset_v1/ext2026'
    ext.mkdir(parents=True, exist_ok=True)
    _atomic_frame(data,'to_parquet',ext / 'funding_ext2026.parquet', index=False)
    _atomic_text(ext / 'funding_sources.json',json.dumps(audit, indent=2) + '\n')
    print(json.dumps(dict(settlements=len(data), months=len(audit))))
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through', default='2026-11')
    build(parser.parse_args().through)
