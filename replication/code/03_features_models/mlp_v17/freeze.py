"""Freeze the winning architecture computed from each 2020 selection grid."""
from common import *

architecture = {}
for scale in ('norm', 'bps'):
    grid = pd.read_csv(OUT / 'selection' / f'arch_{scale}.csv')
    selected = grid.loc[grid.selected]
    assert len(selected) == 1
    row = selected.iloc[0]
    architecture[scale] = dict(hidden=list(map(int, row.hidden.split('-'))),
                               dropout=float(row.dropout),
                               weight_decay=float(row.weight_decay),
                               selection_val_mse=float(row.val_mse))
architecture['note'] = ('selected on 2020 only (train 2020-01..09, val 2020-10..12), '
                        'h=5 targets, seed 20261204; frozen for all windows and both h')
write_json(RESULT / 'architecture_frozen.json', architecture)
