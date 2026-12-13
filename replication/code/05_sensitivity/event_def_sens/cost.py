"""Measured baseline cost and conservative complete seven-variant projection."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import json
from event_def_pipeline import OUT,RES

def main():
    timings=[json.loads(p.read_text()) for p in (OUT/'base/model_checks').glob('*_timing.json')]
    assert len(timings)==71
    ds=json.loads((OUT/'base/dataset_timing.json').read_text())
    hours=sum(t['seconds']*t['cpus']/3600 for t in timings)+ds['seconds']*4/3600
    size=sum(p.stat().st_size for p in (OUT/'base').rglob('*') if p.is_file())/1024**3
    result=dict(baseline_core_hours=hours,baseline_scratch_GiB=size,model_months=len(timings),model_seconds_min=min(t['seconds'] for t in timings),model_seconds_max=max(t['seconds'] for t in timings),seven_sets_central_core_hours=7*hours,seven_sets_conservative_core_hours=21*hours,seven_sets_central_scratch_GiB=7*size,seven_sets_conservative_scratch_GiB=21*size,assumption='Central projection scales measured baseline by 7; conservative projection allows 3x work/storage per set for changed event rates. Models retain all parameters and six existing grid candidates.',within_budget=bool(21*hours<=1500 and 21*size<=300))
    (RES/'cost_estimate.json').write_text(json.dumps(result,indent=2))
    with (RES/'README.md').open('a') as f:f.write(f'\n## Measured cost gate\n\nBaseline: {hours:.3f} allocated core-hours and {size:.3f} GiB scratch. Seven sets at baseline event density: {7*hours:.3f} core-hours and {7*size:.3f} GiB. A conservative threefold allowance for changed event density gives {21*hours:.3f} core-hours and {21*size:.3f} GiB, compared with the 1,500-core-hour and 300-GiB escalation thresholds. See cost_estimate.json.\n')
    print(json.dumps(result),flush=True)
    assert result['within_budget'],'COST GATE EXCEEDED: stop and ask coordinator'

if __name__=='__main__':main()
