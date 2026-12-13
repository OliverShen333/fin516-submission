"""Summarize receipt output sizes and conservative terminal-pruning liveness."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    stages = {}
    unique = {}
    for receipt in sorted((args.run_root/'work/receipts').glob('*.json')):
        item = json.loads(receipt.read_text())
        stage = stages.setdefault(item['stage'], dict(files={}, elapsed_task_seconds=0))
        stage['elapsed_task_seconds'] += item['elapsed_s']
        stage['files'].update(item['outputs'])
        unique.update(item['outputs'])
    for stage in stages.values():
        outputs = stage.pop('files')
        stage.update(receipt_bytes=sum(p['bytes'] for p in outputs.values()),
                     receipt_files=len(outputs), last_consumer='comparison',
                     liveness_policy='Conservative retention: downstream tools have shared-root reads')
    data = args.run_root/'data'
    owned = [p for p in data.rglob('*') if p.is_file() and not p.is_symlink()
             and not any(parent.is_symlink() for parent in p.parents)]
    result = dict(stages=stages, receipt_unique_bytes=sum(p['bytes'] for p in unique.values()),
                  generated_data_bytes=sum(p.stat().st_size for p in owned),
                  stage_sizes_overlap=True, pruning='Only after successful final comparison',
                  prefix_full_estimated_bytes=8681000000 * 83 / 13,
                  prefix_estimate_scope='Flat monthly extrapolation; excludes model and sensitivity caches',
                  peak_upper_bound=None,
                  quota_plan='Obtain additional scratch quota or validate a streaming graph before full run')
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
