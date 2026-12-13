"""Boundary and clean event-window splits with explicit destination."""
def run(T):
    import sys as _fin_sys
    from pathlib import Path as _FinPath
    _fin_package = next((p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file()))
    _fin_sys.path.insert(0, str(_fin_package))
    import config as _fin_config
    'Post-hoc split (LOGIC S7): event windows containing the 2022-07 or 2023-03 boundary month vs clean windows; M3 separated.'
    import csv
    from pathlib import Path
    IDX = {f'{y}-{m:02d}': (y - 2021) * 12 + m - 1 for y in range(2021, 2026) for m in range(1, 13)}
    b = [IDX['2022-07'], IDX['2023-03']]
    near = lambda i: any((i - 3 <= x <= i + 3 for x in b))
    d = list(csv.DictReader(open(T / 'event_window_deltas.csv')))
    n = list(csv.DictReader(open(T / 'null_month_deltas.csv')))
    
    def grp(x):
        if x['event_id'] in ('E14', 'E22'):
            return 'A boundary events (E14, E22)'
        return 'B event windows containing a boundary month' if near(IDX[x['date'][:7]]) else 'C clean event windows'
    rows = []
    
    def add(name, cells):
        k = sum((c['flag'] == 'change' for c in cells))
        rows.append(dict(group=name, n_cells=len(cells), n_flag=k, share=round(k / len(cells), 4) if cells else ''))
    add('A boundary events (E14, E22)', [x for x in d if grp(x).startswith('A')])
    add('B event windows containing a boundary month', [x for x in d if grp(x).startswith('B')])
    add('C clean event windows: other series', [x for x in d if grp(x).startswith('C') and (not x['series'].startswith('M3'))])
    add('C clean event windows: M3', [x for x in d if grp(x).startswith('C') and x['series'].startswith('M3')])
    nc = [x for x in n if not near(IDX[x['month']])]
    add('Clean random months: other series', [x for x in nc if not x['series'].startswith('M3')])
    add('Clean random months: M3', [x for x in nc if x['series'].startswith('M3')])
    add('All random months: all series', n)
    with open(T / 'clean_vs_random.csv', 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(rows)
