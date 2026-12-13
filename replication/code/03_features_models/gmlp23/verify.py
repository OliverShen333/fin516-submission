"""Independent stored-weight forwards and structural training acceptance."""
from common import *
from run import OUT, RES
from accept import weights


def main():
    months = os.environ.get('V18_MONTHS', ','.join(f'{y}-{m:02d}' for y in range(2021, 2026) for m in range(1, 13))).split(',')
    rows = []
    checks = []
    for mo in months:
        check = json.loads((OUT/'checks'/f'{mo}.json').read_text())
        audit = check['audit']
        if audit['purge'] < 3600 or audit['inner_purge'] < 3600:
            raise AssertionError('Invalid purge: ' + mo)
        expected = {(m, h, s) for m, h in [('M1', 1), ('M1', 5), ('M2', 5)] for s in ['bps', 'norm']}
        found = {(n['model'], n['h'], n['scale']) for n in check['networks']}
        if found != expected:
            raise AssertionError('Incomplete production window: ' + mo)
        for net in check['networks']:
            if net['failed'] or [s['seed'] for s in net['seeds']] != list(range(20261204, 20261209)):
                raise AssertionError('Failed network or changed seeds: ' + mo)
        for model, h, scale in sorted(expected):
            row = weights(OUT/'weights'/f'{mo}_{model}_h{h}_{scale}.npz')
            row.update(month=mo, model=model, horizon=h, scale=scale)
            rows.append(row)
        checks.append(audit)
    table = RES/'tables'
    table.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table/'symmetry.csv', index=False)
    pd.DataFrame(checks).to_csv(table/'leakage.csv', index=False)
    passed = all(r['numpy_pass'] and r['mirror_pass'] for r in rows)
    result = dict(passed=passed, months=months, weights=rows,
                  deterministic_repeat='Requires two separately fitted locked windows; not inferred from weights')
    temporary = table/'acceptance.json.tmp'
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(table/'acceptance.json')
    if not passed:
        raise AssertionError('See generated acceptance.json')


if __name__ == '__main__':
    main()
