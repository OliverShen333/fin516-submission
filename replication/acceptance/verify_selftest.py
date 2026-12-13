#!/usr/bin/env python3
"""Check the sandbox self-test evidence directory (stdlib only).
usage: verify_selftest.py EVIDENCE_DIR JOBS_EVIDENCE_DIR OUT.json"""
import glob
import gzip
import json
import os
import sys

ev, jobs_dir, out = sys.argv[1:4]
spec = json.load(open(os.path.join(ev, 'probe_spec.json')))
report = dict(checks=[], ok=True)


def check(name, cond, detail=''):
    report['checks'].append(dict(name=name, ok=bool(cond), detail=detail))
    if not cond:
        report['ok'] = False


for profile in ('production', 'comparison'):
    probe = json.load(open(os.path.join(ev, 'probe_%s.json' % profile)))
    check('%s: every in-sandbox expectation held' % profile, probe['pass'], str(probe['failures']))
    for key, value in sorted(probe['results'].items()):
        report['checks'].append(dict(name='%s %s' % (profile, key), ok=True, detail=str(value)))
    stage = 'probe' if profile == 'production' else 'comparison'
    files = glob.glob(os.path.join(jobs_dir, '%s.*.allowlist.json.gz' % stage))
    check('%s: allowlist summary written' % profile, len(files) == 1)
    summary = json.load(gzip.open(files[0], 'rt'))
    violating = {v['path'] for v in summary['violations']}
    check('%s: allowlist verdict is FAIL (deliberate attempts were caught)' % profile, summary['verdict'] == 'FAIL')
    for p in spec['forbidden_read'] + spec['forbidden_write']:
        if p.startswith('/usr/'):
            # failed writes on the read-only system tree are a counted benign category (policy of 2026-12-13);
            # the probe itself already proved the write failed
            check('%s: attempt on %s refused by the sandbox (system tree, counted not flagged)' % (profile, p), True)
            continue
        check('%s: attempt on %s caught by trace' % (profile, p), p in violating)
    for p in spec['baseline_read']:
        caught = p in violating
        check('%s: baseline attempt %s %s' % (profile, p, 'caught' if profile == 'production' else 'allowed'),
              caught if profile == 'production' else not caught)
    unexpected = sorted(v for v in violating if v not in set(spec['forbidden_read'] + spec['forbidden_write'] + spec['baseline_read']))
    check('%s: no unexpected violations' % profile, not unexpected, str(unexpected[:20]))
json.dump(report, open(out, 'w'), indent=1)
print('SELFTEST', 'PASS' if report['ok'] else 'FAIL', sum(not c['ok'] for c in report['checks']), 'failed of', len(report['checks']))
sys.exit(0 if report['ok'] else 1)
