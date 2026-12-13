"""Exact MLP architecture/epoch/seed comparison with explicit reference roots."""
import argparse
import json
from pathlib import Path


def compare(new, reference, new_results, reference_results, month):
    rows = []
    for scale in ['bps', 'norm']:
        a = json.loads((new_results/f'architecture_{scale}.json').read_text())
        b = json.loads((reference_results/f'architecture_{scale}.json').read_text())
        for key in ['hidden', 'dropout', 'weight_decay']:
            rows.append(dict(check=f'{scale}:{key}', new=a[key], reference=b[key], passed=a[key] == b[key]))
    a = json.loads((new/'checks'/f'{month}.json').read_text())
    b = json.loads((reference/'checks'/f'{month}.json').read_text())
    for key in ['train_months', 'inner_train_months', 'inner_val_months', 'purge', 'inner_purge',
                'grid5', 'event', 'n_train', 'n_inner', 'n_inner_val', 'sample_bins']:
        rows.append(dict(check=key, passed=a['audit'][key] == b['audit'][key]))
    canonical = lambda obj: {(r['model'], r['h'], r['scale']): r for r in obj['networks']}
    aa, bb = canonical(a), canonical(b)
    rows.append(dict(check='network_set', passed=set(aa) == set(bb)))
    for key in aa.keys() & bb.keys():
        for field in ['seed', 'extended', 'best_epoch', 'epochs_run']:
            va = [s[field] for s in aa[key]['seeds']]
            vb = [s[field] for s in bb[key]['seeds']]
            rows.append(dict(check=str(key)+':'+field, new=va, reference=vb, passed=va == vb))
    return dict(passed=all(r['passed'] for r in rows), checks=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['new', 'reference', 'new-results', 'reference-results', 'output']:
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--month', required=True)
    args = parser.parse_args()
    result = compare(args.new, args.reference, args.new_results, args.reference_results, args.month)
    args.output.write_text(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
