"""Inventory stage receipts and the explicit calendar limits of the model smoke."""
import argparse
import json
from pathlib import Path
from adapters import records as task_records

P=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-root',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
graph=json.loads((P/'pipeline/stages.json').read_text())
calendar_stages={
 'O':'Generated 2025 training and January-November 2026 features/lags are required.',
 'O_post':'Full O predictions, development coefficient/stability/period tables and C regime composition are required.',
 'O_descriptive':'Full 2025 legacy reference and 2026 evaluation predictions are required.',
 'Q2':'Generated 2025-2026 inputs, OOS predictions and complete S1 period tables are required.',
 'S1':'H9 LOO folds and complete development period/horizon fits are required.',
 'S2':'Complete 2021-2026 forecasts, period cells and all seven event definitions are required.',
 'DS':'The native data-summary producer requires all 83 months, full H4 funnel and O outputs.',
 'cumret':'The native cumulative-return calculation includes 2026 O predictions.',
 'claims':'Full-calendar result tables are required to verify all empirical assertions.',
 'L':'All registered source cells and full unique-event counts are required; a model window cannot fill the register.',
 'A':'A complete recomputed ledger and all figure/table sources are required.',
 'PDF':'A complete result-driven paper build is required; the separate stored replay proves rendering only.',
 'comparison':'Full output/reference cell comparison requires the complete generated result tree.'}
rows=[]
for stage in graph['stage_order']:
    receipts=sorted((args.run_root/'work/receipts').glob(stage+'.*.json'))
    failures=sorted((args.run_root/'work/failures').glob(stage+'.*.json'))
    if stage in calendar_stages:
        status='not_run_full_calendar_required';reason=calendar_stages[stage]
    elif receipts:
        months=[f'2020-{k:02d}' for k in range(1,13)]+['2021-01']
        expected=1 if stage in ['init','environment'] else len(task_records(stage,months,True))
        status='completed_smoke' if len(receipts)==expected else 'partial_smoke'
        reason=None if len(receipts)==expected else f'Expected {expected} task receipts; found {len(receipts)}.'
    elif stage in ['R','D','DA','funding','E_features','E_catalogue','E_outcomes','F']:
        status='explicit_generated_input_handoff';reason='Consumed the hashed generated thirteen-month root; upstream stages were not rebuilt by this downstream smoke.'
    else:
        status='pending_or_failed';reason='Inspect task submissions and failure reports.'
    rows.append(dict(stage=stage,status=status,reason=reason,receipt_files=[p.name for p in receipts],
                     failure_reports=[p.name for p in failures]))
report=dict(calendar='2020-01 through 2021-01, plus February price padding',
            independent_blank_run=False,full_scale_run=False,stages=rows)
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({row['stage']:row['status'] for row in rows},indent=2))
