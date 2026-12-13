"""Test command of writes exclusive month records; with FIN516_FAIL=1 it fails after the second one."""
import os
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for index, name in enumerate(['month_a.json', 'month_b.json', 'month_c.json']):
    if os.environ.get('FIN516_FAIL') == '1' and index == 2:
        raise AssertionError('first attempt stops after two month records')
    with (out/name).open('x') as stream:
        stream.write('{}\n')
