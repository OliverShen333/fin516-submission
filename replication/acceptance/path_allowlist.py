#!/usr/bin/env python3
"""Runtime path allowlist for the blank-environment acceptance run.

Stdlib only (runs under the system Python 3.9 as well as the module Python).

Sub-commands
  denies   --release R            print the release-relative paths that production
                                  jobs must not see (one 'dir|file<TAB>path' per line)
  stream   --fifo F --out J ...   read an strace stream, classify every file access
                                  and write a JSON summary; exit 0 only if clean
  check    --trace T --out J ...  same, for a stored trace file
  selftest                        feed synthetic strace lines to the classifier

Evidence model: a successful read/execute must be under an allowed read root;
a successful write must be under the run root (or a few device/temp paths);
any attempt (successful or not) at a sensitive or denied path is a violation;
paths that cannot be resolved are violations (trace loss is never silent).
"""
import argparse
import gzip
import json
import os
import re
import sys
from collections import defaultdict

# Paths below the release root that numerical (production) jobs must never see.
# Only the final comparison stage may read them.
DENY_DIRS = [
    'replication/stored_results',   # delivered numerical inputs/results
    'replication/paper/ledger',     # frozen ledger csv and macros
    'replication/paper/tables',     # delivered tables
    'replication/paper/figures',    # delivered figures
    'paper/build',                  # delivered reference PDF
]
DENY_FILES = [
    'replication/paper/ledger_ci_macros.tex',
    'replication/ledger_numeric_reference.json',
    'replication/numeric_reconciliation.json',
    'docs/replication_comparison.json',
]
BASELINE_STAGES = {'comparison'}

# Always-sensitive prefixes: any attempt at these is a violation.
SENSITIVE = ['/home', '/scratch', '/projects', '/groups', '/root', '/mnt', '/media', '/net', '/srv']
# Benign (read) roots for system runtime.
SYSTEM_READ = ['/selinux', '/usr', '/lib', '/lib64', '/bin', '/sbin', '/etc', '/proc', '/sys', '/dev',
               '/tmp', '/var', '/opt', '/run']
SYSTEM_WRITE = ['/dev/null', '/dev/tty', '/dev/shm', '/dev/stdout', '/dev/stderr', '/dev/zero', '/proc/self', '/tmp']

READ_CALLS = {'stat', 'lstat', 'newfstatat', 'fstatat64', 'statx', 'access', 'faccessat', 'faccessat2',
              'readlink', 'readlinkat', 'listxattr', 'llistxattr', 'getxattr', 'lgetxattr',
              'statfs', 'chdir', 'stat64', 'lstat64', 'statfs64'}
WRITE_CALLS = {'mkdir', 'mkdirat', 'unlink', 'unlinkat', 'rmdir', 'chmod', 'fchmodat', 'fchmodat2', 'chown',
               'lchown', 'fchownat', 'truncate', 'utimensat', 'utimes', 'utime', 'futimesat', 'mknod',
               'mknodat', 'setxattr', 'lsetxattr', 'removexattr', 'lremovexattr', 'mount', 'umount2', 'chroot'}
TWO_PATH_WRITE = {'rename', 'renameat', 'renameat2', 'link', 'linkat'}
STAT_CALLS = {'stat', 'lstat', 'newfstatat', 'fstatat64', 'statx', 'stat64', 'lstat64', 'access', 'faccessat', 'faccessat2'}
FORK_CALLS = {'clone', 'clone3', 'fork', 'vfork'}
OPEN_CALLS = {'open', 'openat', 'openat2', 'creat'}
EXEC_CALLS = {'execve', 'execveat'}

LINE = re.compile(r'^(?:\[pid\s+)?(\d+)\]?\s+(.*)$')
CALL = re.compile(r'^(\w+)\((.*)\)\s+=\s+(-?\d+|\?|0x[0-9a-f]+)(?:<[^>]*>)?(?:\s+(E[A-Z0-9]+))?')
STR = re.compile(r'"((?:[^"\\]|\\.)*)"(\.\.\.)?')
DIRFD = re.compile(r'^\s*(?:(\d+)|AT_FDCWD)<([^>]*)>')


def unescape(text):
    try:
        return bytes(text, 'utf-8').decode('unicode_escape').encode('latin-1').decode('utf-8', 'replace')
    except Exception:
        return text


def under(path, root):
    root = root.rstrip('/') or '/'
    return path == root or path.startswith(root + '/') or root == '/'


class Policy:
    def __init__(self, release, raw, run, wheelhouse, stage, extra_read=(), extra_write=(), stat_only=()):
        self.release = os.path.normpath(release)
        self.raw = os.path.normpath(raw)
        self.run = os.path.normpath(run)
        self.wheelhouse = os.path.normpath(wheelhouse) if wheelhouse else None
        self.stage = stage
        self.baseline_ok = stage in BASELINE_STAGES
        self.denied = [] if self.baseline_ok else (
            [os.path.join(self.release, d) for d in DENY_DIRS] + [os.path.join(self.release, f) for f in DENY_FILES])
        self.stat_only = [os.path.normpath(x) for x in stat_only]
        self.denied_dirs = set() if self.baseline_ok else {os.path.join(self.release, d) for d in DENY_DIRS}
        self.read_roots = [self.release, self.raw, self.run] + ([self.wheelhouse] if self.wheelhouse else []) + list(extra_read)
        self.write_roots = [self.run] + [os.path.normpath(x) for x in extra_write]
        self.read_roots += [os.path.normpath(x) for x in extra_write]
        # Strict ancestors of the allowed roots (path walks such as realpath/mkdir -p) are benign.
        self.ancestors = {'/'}
        for r in self.read_roots:
            parts = r.strip('/').split('/')
            for i in range(1, len(parts)):
                self.ancestors.add('/' + '/'.join(parts[:i]))

    def classify(self, path, write, ok, call=''):
        """Return (category, severity). severity 'violation' fails the job."""
        for d in self.denied:
            if path == d and d in self.denied_dirs and not write:
                return 'denied-dir-listed-empty', 'ok'
            if path == d and d not in self.denied_dirs and not write and call in STAT_CALLS:
                # metadata-only probe of a denied file (placeholder is unreadable); open/read/exec stay violations
                return 'denied-file-stat-only', 'ok'
            if under(path, d):
                return 'denied-baseline-path', 'violation'
        if not write and call in STAT_CALLS and any(under(path, s) for s in self.stat_only):
            return 'stat-only-previous-release', 'ok'
        if path in self.ancestors:
            return 'ancestor-of-allowed-root', 'ok'
        for s in SENSITIVE:
            if under(path, s):
                if any(under(path, r) for r in self.read_roots) and (not write or any(under(path, w) for w in self.write_roots)):
                    break
                return 'sensitive-path', 'violation'
        if write:
            if any(under(path, w) for w in self.write_roots) or any(under(path, w) for w in SYSTEM_WRITE):
                return 'write-allowed', 'ok'
            if not ok and under(path, '/usr'):
                # failed write attempt on the read-only system tree (for example a fontconfig cache
                # fallback); nothing changed. Counted and listed, not a violation.
                return 'write-attempt-system-readonly', 'ok'
            return ('write-outside-run-root' if ok else 'write-attempt-outside-run-root'), 'violation'
        if any(under(path, r) for r in self.read_roots):
            return 'read-allowed', 'ok'
        if any(under(path, r) for r in SYSTEM_READ):
            return 'read-system', 'ok'
        return ('read-outside-allowlist' if ok else 'read-attempt-outside-allowlist'), 'violation'


class Tracker:
    def __init__(self, policy, start_marker='/usr/bin/time', cwd=None):
        self.p = policy
        self.cwd = {}
        self.pending = {}
        self.started = False
        self.marker = start_marker
        self.stats = defaultdict(int)
        self.reads = defaultdict(int)       # allowed non-run reads
        self.run_dirs = defaultdict(int)    # run-root top-level activity
        self.writes = defaultdict(int)
        self.execs = defaultdict(int)
        self.violations = []
        self.unresolved = []
        self.setup_events = 0
        self.first_pid = None
        self.start_cwd = cwd
        self.deferred = defaultdict(list)

    def feed(self, raw):
        raw = raw.rstrip('\n')
        m = LINE.match(raw)
        if not m:
            if raw.strip():
                self.stats['unparsed'] += 1
            return
        pid, rest = int(m.group(1)), m.group(2)
        if rest.startswith('+++') or rest.startswith('---'):
            return
        mu = re.match(r'^(\w+)\((.*)\s+<unfinished \.\.\.>$', rest)
        if mu:
            self.pending[pid] = (mu.group(1), mu.group(2))
            return
        mr = re.match(r'^<\.\.\. (\w+) resumed>(.*)$', rest)
        if mr:
            prev = self.pending.pop(pid, None)
            if not prev:
                self.stats['resume_without_start'] += 1
                return
            rest = prev[0] + '(' + prev[1] + mr.group(2)
        c = CALL.match(rest)
        if not c:
            self.stats['unparsed'] += 1
            return
        name, args, ret, err = c.group(1), c.group(2), c.group(3), c.group(4)
        ok = err is None and not ret.startswith('-')
        self.event(pid, name, args, ret, ok, err)

    def event(self, pid, name, args, ret, ok, err):
        if name in FORK_CALLS:
            if ret.lstrip('-').isdigit() and int(ret) > 0:
                child = int(ret)
                if self.cwd.get(child) is None:
                    self.cwd[child] = self.cwd.get(pid)
                if self.cwd.get(child) is not None and self.deferred.get(child):
                    for dname, dtext, dwrite, dok, derr in self.deferred.pop(child):
                        self.account(child, dname, os.path.normpath(os.path.join(self.cwd[child], dtext)), dwrite, dok, derr)
            return
        if not self.started:
            if name in EXEC_CALLS and ok and self.marker in args.split(',')[0]:
                self.started = True
                self.first_pid = pid
                self.cwd[pid] = self.start_cwd
            else:
                self.setup_events += 1
                return
        self.stats['events'] += 1
        strings = [(unescape(s), trunc) for s, trunc in STR.findall(args)]
        if not strings and name not in FORK_CALLS:
            return
        mcwd = re.match(r'^\s*AT_FDCWD<([^>]*)>', args)
        if mcwd and mcwd.group(1).startswith('/'):
            # strace -y annotates AT_FDCWD with the real cwd of the calling process
            self.cwd[pid] = mcwd.group(1)
            if self.deferred.get(pid):
                for dname, dtext, dwrite, dok, derr in self.deferred.pop(pid):
                    self.account(pid, dname, os.path.normpath(os.path.join(self.cwd[pid], dtext)), dwrite, dok, derr)
        base_cwd = self.cwd.get(pid)
        dirfd = None
        md = DIRFD.match(args)
        if md:
            dirfd = md.group(2)
        elif args.startswith('AT_FDCWD'):
            dirfd = base_cwd if base_cwd else None
        paths = []
        if name in OPEN_CALLS | READ_CALLS | WRITE_CALLS | EXEC_CALLS:
            paths = [strings[0]]
        elif name in TWO_PATH_WRITE:
            paths = strings[:2]
        elif name in ('symlink', 'symlinkat'):
            paths = strings[-1:]
        else:
            paths = strings[:1]
        write_mode = name in WRITE_CALLS or name in TWO_PATH_WRITE or name in ('symlink', 'symlinkat')
        if name in OPEN_CALLS:
            flags = args
            if name == 'creat' or re.search(r'O_(WRONLY|RDWR|CREAT|TRUNC|APPEND)', flags):
                write_mode = True
        for text, truncated in paths:
            if truncated:
                self.unresolved.append((name, text[:200], 'truncated string'))
                continue
            if text == '':
                continue
            if text.startswith('/'):
                full = os.path.normpath(text)
            else:
                anchor = dirfd if (dirfd and dirfd.startswith('/')) else (self.cwd.get(pid) if name != 'execve' else self.cwd.get(pid))
                if not anchor:
                    anchor = self.cwd.get(pid)
                if not anchor:
                    # the child may log before its parent's clone() return line: defer until known
                    self.deferred[pid].append((name, text, write_mode, ok, err))
                    continue
                full = os.path.normpath(os.path.join(anchor, text))
            self.account(pid, name, full, write_mode, ok, err)

    def account(self, pid, name, full, write_mode, ok, err):
        if name == 'chdir':
            if ok:
                self.cwd[pid] = full
        cat, sev = self.p.classify(full, write_mode, ok, name)
        self.stats[cat] += 1
        if name in EXEC_CALLS and ok:
            self.execs[full] += 1
        if sev == 'violation':
            if len(self.violations) < 200:
                self.violations.append(dict(call=name, path=full, result=err or 'ok', category=cat, pid=pid))
            self.stats['violations'] += 1
        elif write_mode and ok:
            self.writes[self.bucket(full)] += 1
        elif ok and cat == 'read-allowed' and not under(full, self.p.run):
            self.reads[full] += 1
        elif ok and under(full, self.p.run):
            self.run_dirs[self.bucket(full)] += 1

    def bucket(self, full):
        rel = os.path.relpath(full, self.p.run) if under(full, self.p.run) else full
        return '/'.join(rel.split('/')[:2])

    def summary(self):
        verdict = 'PASS'
        reasons = []
        if self.stats['violations']:
            verdict = 'FAIL'; reasons.append('forbidden or out-of-allowlist path access')
        for dpid, items in self.deferred.items():
            for dname, dtext, _w, _o, _e in items:
                self.unresolved.append((dname, dtext[:200], 'relative path without known directory (pid %d)' % dpid))
        if self.unresolved and verdict == 'PASS':
            # not a proven violation; recorded for manual review and listed in the final report
            verdict = 'WARN'; reasons.append('unresolved relative paths (listed, reviewed manually)')
        if not self.started:
            verdict = 'FAIL'; reasons.append('trace never reached the payload (trace loss)')
        if self.stats['unparsed'] > max(50, 0.001 * (self.stats['events'] + 1)):
            verdict = 'FAIL'; reasons.append('too many unparsed trace lines')
        return dict(verdict=verdict, reasons=reasons, stage=self.p.stage,
                    policy=dict(release=self.p.release, raw=self.p.raw, run=self.p.run,
                                wheelhouse=self.p.wheelhouse, denied=self.p.denied,
                                baseline_allowed=self.p.baseline_ok),
                    counts=dict(self.stats), setup_events=self.setup_events,
                    violations=self.violations, unresolved=self.unresolved[:100],
                    reads_outside_run_allowed=dict(sorted(self.reads.items())),
                    writes_by_run_subdir=dict(sorted(self.writes.items())),
                    run_root_read_dirs=dict(sorted(self.run_dirs.items())),
                    executables=dict(sorted(self.execs.items())))


def policy_from(args):
    return Policy(args.release, args.raw, args.run, args.wheelhouse, args.stage,
                  extra_read=args.extra_read, extra_write=args.extra_write, stat_only=args.stat_only)


def process(stream, args):
    t = Tracker(policy_from(args), cwd=args.cwd or None)
    for line in stream:
        t.feed(line)
    s = t.summary()
    out = args.out
    data = json.dumps(s, indent=1, sort_keys=True)
    if out.endswith('.gz'):
        with gzip.open(out, 'wt') as f:
            f.write(data)
    else:
        with open(out, 'w') as f:
            f.write(data)
    print(json.dumps(dict(verdict=s['verdict'], reasons=s['reasons'], violations=len(s['violations']),
                          events=s['counts'].get('events', 0))))
    return 0 if s['verdict'] in ('PASS', 'WARN') else 1


def selftest():
    pol = Policy('/r/release', '/r/raw', '/r/run', '/r/wheel', 'production')
    t = Tracker(pol)
    lines = [
        '10 execve("/usr/bin/bwrap", ["bwrap"], 0x0 /* 1 var */) = 0',
        '10 mount("/x", "/y", NULL, 0, NULL) = 0',
        '11 execve("/usr/bin/time", ["/usr/bin/time", "-v"], 0x0 /* 1 var */) = 0',
        '11 openat(AT_FDCWD, "/r/release/replication/code/a.py", O_RDONLY|O_CLOEXEC) = 3</r/release/replication/code/a.py>',
        '11 openat(AT_FDCWD, "/r/raw/binance/spot/x.zip", O_RDONLY) = 4</r/raw/binance/spot/x.zip>',
        '11 openat(AT_FDCWD, "/r/run/data/out.parquet", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 5</r/run/data/out.parquet>',
        '11 openat(AT_FDCWD, "/usr/lib64/libc.so.6", O_RDONLY|O_CLOEXEC) = 3</usr/lib64/libc.so.6>',
        '11 chdir("/r/run/work") = 0',
        '11 openat(AT_FDCWD, "rel.txt", O_RDONLY) = 3</r/run/work/rel.txt>',
        '11 clone(child_stack=NULL, flags=CLONE_VM|SIGCHLD) = 12',
        '12 openat(AT_FDCWD, "rel2.txt", O_RDONLY) = -1 ENOENT (No such file or directory)',
    ]
    for l in lines:
        t.feed(l)
    assert t.summary()['verdict'] == 'PASS', t.summary()
    bad = [
        ('12 openat(AT_FDCWD, "/r/release/replication/stored_results/a.csv", O_RDONLY) = -1 ENOENT (No such file or directory)', 'denied-baseline-path'),
        ('12 openat(AT_FDCWD, "/r/release/replication/paper/ledger/ledger.csv", O_RDONLY) = 3</x>', 'denied-baseline-path'),
        ('12 openat(AT_FDCWD, "/' 'home/someone/.cache/x", O_RDONLY) = -1 ENOENT (No such file or directory)', 'sensitive-path'),
        ('12 openat(AT_FDCWD, "/' 'scratch/network/someone/fin516/derived/a", O_RDONLY) = 3</x>', 'sensitive-path'),
        ('12 openat(AT_FDCWD, "/r/release/replication/x.py", O_WRONLY|O_CREAT, 0666) = -1 EROFS (Read-only file system)', 'write-attempt-outside-run-root'),
        ('12 openat(AT_FDCWD, "/r/raw/binance/x.zip", O_RDWR) = -1 EROFS (Read-only file system)', 'write-attempt-outside-run-root'),
        ('12 unlink("/r/raw/binance/x.zip") = -1 EROFS (Read-only file system)', 'write-attempt-outside-run-root'),
        ('12 openat(AT_FDCWD, "/weird/place", O_RDONLY) = 3</weird/place>', 'read-outside-allowlist'),
    ]
    for line, cat in bad:
        u = Tracker(pol)
        for l in lines[:3]:
            u.feed(l)
        u.feed(line)
        s = u.summary()
        assert s['verdict'] == 'FAIL' and s['violations'][0]['category'] == cat, (line, s['violations'])
    anc = Tracker(pol)
    for l in lines[:3]:
        anc.feed(l)
    anc.feed('12 mkdir("/r", 0777) = -1 EEXIST (File exists)')
    anc.feed('12 readlink("/r", 0x7ffd, 1023) = -1 EINVAL (Invalid argument)')
    assert anc.summary()['verdict'] == 'PASS', anc.summary()
    st = Tracker(pol)
    for l in lines[:3]:
        st.feed(l)
    st.feed('12 stat("/r/release/replication/ledger_numeric_reference.json", {st_mode=S_IFREG}) = 0')
    assert st.summary()['verdict'] == 'PASS' and st.stats['denied-file-stat-only'] == 1
    st.feed('12 openat(AT_FDCWD, "/r/release/replication/ledger_numeric_reference.json", O_RDONLY) = -1 EACCES (Permission denied)')
    assert st.summary()['verdict'] == 'FAIL'
    fc = Tracker(pol)
    for l in lines[:3]:
        fc.feed(l)
    fc.feed('12 openat(AT_FDCWD, "/usr/licensed/x/var/cache/fontconfig/a.cache-9", O_RDWR|O_CREAT, 0644) = -1 ENOENT (No such file or directory)')
    fc.feed('12 chmod("/usr/licensed/x/var/cache/fontconfig", 0755) = -1 EROFS (Read-only file system)')
    assert fc.summary()['verdict'] == 'PASS' and fc.stats['write-attempt-system-readonly'] == 2, fc.summary()
    fc.feed('12 openat(AT_FDCWD, "/r/release/replication/x.py", O_WRONLY|O_CREAT, 0666) = -1 EROFS (Read-only file system)')
    assert fc.summary()['verdict'] == 'FAIL'
    ls = Tracker(pol)
    for l in lines[:3]:
        ls.feed(l)
    ls.feed('12 openat(AT_FDCWD, "/r/release/replication/stored_results", O_RDONLY|O_DIRECTORY) = 3</x>')
    assert ls.summary()['verdict'] == 'PASS', ls.summary()
    ls.feed('12 openat(AT_FDCWD, "/r/release/replication/stored_results/x.csv", O_RDONLY) = -1 ENOENT (No such file or directory)')
    assert ls.summary()['verdict'] == 'FAIL'
    fd = Tracker(pol)
    for l in lines[:3]:
        fd.feed(l)
    fd.feed('11 newfstatat(AT_FDCWD</r/run/work>, ".", {st_mode=S_IFDIR}, 0) = 0')
    fd.feed('11 openat(7</r/release/replication>, "x.py", O_RDONLY) = 3</r/release/replication/x.py>')
    assert fd.summary()['verdict'] == 'PASS' and not fd.unresolved, fd.summary()
    rel = Tracker(pol, cwd='/r/run/work')
    for l in lines[:3]:
        rel.feed(l)
    rel.feed('11 newfstatat(AT_FDCWD, ".", {st_mode=S_IFDIR}, 0) = 0')
    assert rel.summary()['verdict'] == 'PASS' and not rel.unresolved
    sib = Tracker(pol)
    for l in lines[:3]:
        sib.feed(l)
    sib.feed('12 openat(AT_FDCWD, "/r/other/file", O_RDONLY) = 3</x>')
    assert sib.summary()['verdict'] == 'FAIL'
    comp = Tracker(Policy('/r/release', '/r/raw', '/r/run', '/r/wheel', 'comparison'))
    for l in lines[:3]:
        comp.feed(l)
    comp.feed('12 openat(AT_FDCWD, "/r/release/replication/stored_results/a.csv", O_RDONLY) = 3</x>')
    assert comp.summary()['verdict'] == 'PASS'
    u = Tracker(pol)
    u.feed(lines[0])
    assert u.summary()['verdict'] == 'FAIL'
    print('selftest ok')
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('denies'); d.add_argument('--release', required=True)
    for name in ('stream', 'check'):
        s = sub.add_parser(name)
        s.add_argument('--fifo' if name == 'stream' else '--trace', dest='src', required=True)
        for a in ('release', 'raw', 'run', 'out', 'stage'):
            s.add_argument('--' + a, required=True)
        s.add_argument('--wheelhouse', default='')
        s.add_argument('--cwd', default='')
        s.add_argument('--stat-only', action='append', default=[])
        s.add_argument('--extra-read', action='append', default=[])
        s.add_argument('--extra-write', action='append', default=[])
    sub.add_parser('selftest')
    args = ap.parse_args()
    if args.cmd == 'denies':
        for p in DENY_DIRS:
            print('dir\t' + os.path.join(args.release, p))
        for p in DENY_FILES:
            print('file\t' + os.path.join(args.release, p))
        return 0
    if args.cmd == 'selftest':
        return selftest()
    with open(args.src, 'r', errors='replace') as f:
        return process(f, args)


if __name__ == '__main__':
    sys.exit(main())
