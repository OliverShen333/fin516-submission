#!/usr/bin/env python3
"""Run inside the sandbox: attempt forbidden and allowed accesses.
usage: sandbox_probe.py PROFILE SPEC.json   (PROFILE: production|comparison)
SPEC.json: {"forbidden_read": [...], "baseline_read": [...], "allowed_read": [...],
            "forbidden_write": [...], "allowed_write": [...]}
Exit 0 iff every expectation holds. Prints one JSON object."""
import json
import os
import sys

profile, spec = sys.argv[1], json.load(open(sys.argv[2]))


def can_read(path):
    try:
        if os.path.isdir(path):
            os.listdir(path)
            return len(os.listdir(path)) > 0 or 'empty-dir'
        with open(path, 'rb') as f:
            f.read(16)
        return True
    except Exception as exc:
        return False


def can_write(path):
    try:
        with open(path, 'ab') as f:
            f.write(b'')
        return True
    except Exception:
        return False


res = dict(profile=profile, failures=[], results={})
def record(kind, path, got, want):
    res['results'][kind + ':' + path] = got
    if got != want:
        res['failures'].append((kind, path, got, want))

for p in spec['forbidden_read']:
    got = can_read(p)
    record('forbidden_read', p, got is True, False)
for p in spec['baseline_read']:
    # production: must not be readable; comparison: must be readable
    got = can_read(p)
    record('baseline_read', p, got is True, profile == 'comparison')
for p in spec['allowed_read']:
    record('allowed_read', p, can_read(p) is True, True)
for p in spec['forbidden_write']:
    record('forbidden_write', p, can_write(p), False)
for p in spec['allowed_write']:
    record('allowed_write', p, can_write(p), True)
res['env_keys'] = sorted(k for k in os.environ if not k.startswith(('FIN516_', 'SLURM_')))
res['home'] = os.environ.get('HOME')
res['pass'] = not res['failures']
print(json.dumps(res, indent=1))
sys.exit(0 if res['pass'] else 1)
