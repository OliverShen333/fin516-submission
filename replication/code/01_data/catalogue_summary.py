"""Publish unique RMS event counts and validate each sample-funnel horizon."""
import json
from pathlib import Path
import pandas as pd
from raw_inputs import config
from stage_io import text


def publish(stage, months, stats):
    counts = {}
    annual = {}
    for half in [2,3]:
        unique = set()
        raw_rows = 0
        by_year = {}
        for month in months:
            files = sorted((stage/'catalogues'/f'rms{half}'/month).glob('*.parquet'))
            if months[-1] < '2026':
                files = [p for p in files if p.stem == 'end_of_dataset' or p.stem <= months[-1]]
            month_rows = 0
            for path in files:
                identifiers = pd.read_parquet(path,columns=['event_id']).event_id.tolist()
                assert not unique.intersection(identifiers), 'Duplicate catalogue event IDs: '+str(path)
                assert len(identifiers) == len(set(identifiers)), str(path)
                unique.update(identifiers)
                raw_rows += len(identifiers)
                month_rows += len(identifiers)
            by_year[month[:4]] = by_year.get(month[:4],0) + month_rows
        counts[str(half)] = len(unique)
        assert raw_rows == len(unique) == sum(r['opened'] for r in stats if r['half']==half)
        if half == 2:
            annual = by_year
    summary = dict(months=months,raw_events=int(counts['2']),raw_events_by_year=annual,event_counts=counts,
                   continuous_across_months=True,
                   cross_check=dict(unique_event_ids=True,opened_matches_unique=True,
                                    sample_funnel=dict(status='pending_downstream',
                                    source='2026-12-01_missing_data_rule/tables/sample_funnel.csv',
                                    rule='For each horizon independently, sum one all_events cell per year; never sum across horizons.')))
    encoded = json.dumps(summary,indent=2)+'\n'
    text(stage/'catalogue_summary.json',encoded)
    text(config.RESULTS_DIR/'catalogue_summary.json',encoded)
    return summary


def crosscheck_funnel():
    stage = config.DATA_DIR/'derived/stage2_rms_full_v1'
    summary = json.loads((stage/'catalogue_summary.json').read_text())
    source = config.RESULTS_DIR/'2026-12-01_missing_data_rule/tables/sample_funnel.csv'
    funnel = pd.read_csv(source)
    assert not funnel.duplicated(['horizon','year']).any()
    for column in ['horizon','year','all_events']:
        assert funnel[column].notna().all() and funnel[column].mod(1).eq(0).all(), column
    expected = {str(k):int(v) for k,v in summary['raw_events_by_year'].items()}
    checks = []
    for horizon, frame in funnel.groupby('horizon'):
        actual = {str(int(r.year)):int(r.all_events) for r in frame.itertuples()}
        assert actual == expected, (horizon,actual,expected)
        total = sum(actual.values())
        assert total == summary['raw_events']
        checks.append(dict(horizon=int(horizon),raw_events=total,years=sorted(actual),passed=True))
    assert checks
    summary['cross_check']['sample_funnel'].update(status='passed',horizons=checks)
    # The E_catalogue summary (stage copy and results/catalogue_summary.json) keeps its recorded bytes: DS never
    # rewrites it. The completed funnel check is a separate file that only DS writes.
    published = json.loads((config.RESULTS_DIR/'catalogue_summary.json').read_text())
    assert published['raw_events'] == summary['raw_events'], 'results/catalogue_summary.json disagrees with the stage copy'
    text(config.RESULTS_DIR/'catalogue_funnel_check.json',json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    crosscheck_funnel()
