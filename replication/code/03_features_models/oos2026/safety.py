"""Fail-closed sample authorization. No data imports or I/O before validation."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import argparse
import calendar
import json
import re
import subprocess
from pathlib import Path

BASE = Path(_fin_config.resolve('repo', ''))
ROOT = Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
COMMIT = 'dbb40b511d7b6e2f20d45a2e90a2fe0320791a4a'
RESULT = BASE / 'results/2026-12-05_oos2026_drill'
SCRATCH = ROOT / 'wf_v29_oos2026_drill'

def months_between(start, end):
    sy, sm = map(int, start.split('-')); ey, em = map(int, end.split('-'))
    return [f'{n // 12:04d}-{n % 12 + 1:02d}' for n in range(sy*12+sm-1, ey*12+em)]

def previous(month, n=12):
    y, m = map(int, month.split('-')); stop = y*12+m-1
    return [f'{i//12:04d}-{i%12+1:02d}' for i in range(stop-n, stop)]

def validate(sample, months, *, token_path=None):
    if sample not in ('pseudo2025', 'oos2026'):
        raise ValueError('DENIED: unknown sample')
    allowed = set(months_between('2020-01', '2025-12') if sample == 'pseudo2025'
                  else months_between('2025-01', '2026-11'))
    if not months or any(not re.fullmatch(r'\d{4}-\d{2}', m) or m not in allowed for m in months):
        raise ValueError(f'DENIED: input month outside {sample} whitelist: {months}')
    if sample == 'oos2026':
        p = token_path if token_path is not None else BASE/'docs/.oos_unseal_token'
        if not p.is_file():
            raise ValueError('DENIED: missing unseal token')
        if p.read_text() != COMMIT:
            raise ValueError('DENIED: wrong unseal token')
        r = subprocess.run(['git', '-C', str(BASE), 'cat-file', '-e', COMMIT+'^{commit}'], capture_output=True)
        if r.returncode:
            raise ValueError('DENIED: frozen protocol commit unavailable')

def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--sample', choices=['pseudo2025', 'oos2026'], default='pseudo2025')
    p.add_argument('--months', default=','.join(months_between('2025-01','2025-11')))
    p.add_argument('--output', type=Path, default=SCRATCH)
    p.add_argument('--result', type=Path, default=RESULT)
    return p

def authorize(args, training=True):
    args.months = args.months.split(',') if isinstance(args.months,str) else args.months
    if len(args.months)!=len(set(args.months)) or args.months!=sorted(args.months):
        raise ValueError('DENIED: test months must be unique and increasing')
    allmonths = sorted(set(args.months + [m for tm in args.months for m in (previous(tm) if training else [])]))
    validate(args.sample, allmonths)
    if args.sample == 'oos2026':
        if args.output == SCRATCH:args.output=ROOT/'wf_v29_oos2026'
        if args.result == RESULT:args.result=BASE/'results/2026-12-05_oos2026'
    (args.result/'tables').mkdir(parents=True,exist_ok=True)
    return args

def audit(output, label, sample, months, paths):
    validate(sample, months)
    paths = [str(p) for p in paths]
    if sample == 'pseudo2025' and any('lockbox_2026' in p or 'ext2026' in p or re.search(r'/2026-\d\d(?:[_.\/]|$)',p) for p in paths):
        raise ValueError('DENIED: sealed data path')
    d = output/'inputs'; d.mkdir(parents=True, exist_ok=True)
    (d/(label+'.json')).write_text(json.dumps(dict(sample=sample,months=months,paths=paths),indent=2))
