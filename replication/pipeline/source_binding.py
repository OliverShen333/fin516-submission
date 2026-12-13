"""Launcher side of the source binding: drift analysis, stale-stage planning and work/source_change_log.json.

Rules (see source_scope.py for the hashes):

* an infrastructure change never rejects a receipt; it is only logged;
* a numerical drift of a completed stage stops the launch, naming the stage and every
  downstream stage, unless the stage is rebuilt (--rerun-stages) or the drift is adopted
  (--adopt-source-change with a reason, recorded in the log);
* --rerun-stages A,B marks those stages and everything downstream of them stale: their
  tasks are submitted again. Nothing is deleted or cancelled by the launcher.
"""
import json
import os
import time
from pathlib import Path

import source_scope

LOG_NAME = 'source_change_log.json'


def load_receipts(receipt_dir):
    """{stage: [(path, receipt)]} of every successful task receipt in a receipts directory."""
    found = {}
    for path in sorted(Path(receipt_dir).glob('*.json')):
        try:
            receipt = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if receipt.get('status') == 'succeeded' and 'stage' in receipt:
            found.setdefault(receipt['stage'], []).append((path, receipt))
    return found


def read_log(root):
    path = Path(root)/'work'/LOG_NAME
    if path.is_file():
        return json.loads(path.read_text())
    return dict(version=1, infrastructure=None, adopted=[], events=[])


def write_log(root, log):
    path = Path(root)/'work'/LOG_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.'+path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(log, indent=2)+'\n')
    tmp.replace(path)


def analyze(package, root, graph, selected, rerun, adopt, reason, receipts=None, log=None):
    """Decide what is stale. Returns a dict; raises nothing (the caller reports `blocked`).

    graph: stages.json 'stages'; selected: stages of this launch; rerun: requested stage names.
    """
    receipts = load_receipts(Path(root)/'work/receipts') if receipts is None else receipts
    log = read_log(root) if log is None else log
    adopted = {(a['stage'], a['drift_id']) for a in log.get('adopted', [])}
    cache = {}
    drift, older, current_format = {}, {}, {}
    for stage, items in receipts.items():
        if stage not in selected:
            continue
        for path, receipt in items:
            found = source_scope.receipt_drift(stage, receipt, package, cache)
            if 'numerical_source' not in receipt:
                older[stage] = older.get(stage, 0)+1
            else:
                current_format[stage] = current_format.get(stage, 0)+1
            if found:
                entry = drift.setdefault(stage, {}).setdefault(found['drift_id'], dict(found, receipts=0))
                entry['receipts'] += 1
    rerun_all = source_scope.downstream(graph, rerun) & set(selected)
    unadopted = {s: {i: d for i, d in ids.items() if (s, i) not in adopted} for s, ids in drift.items()}
    unadopted = {s: ids for s, ids in unadopted.items() if ids}
    open_drift = {s: ids for s, ids in unadopted.items() if s not in rerun_all}
    to_adopt = open_drift if adopt else {}
    blocked = {} if adopt else open_drift
    affected = {s: sorted(source_scope.downstream(graph, [s]) & set(selected)) for s in blocked}
    stale = set(rerun_all)
    infrastructure = source_scope.infrastructure_source(package, cache)
    previous = log.get('infrastructure')
    if previous is None:
        # No log yet (a root started by an earlier release): derive the baseline from the newest
        # older-format receipt, whose whole-tree map contains the infrastructure files too.
        baseline, recorded_from_current = None, False
        numerical = source_scope.all_numerical_files(package)
        for items in receipts.values():
            for _, receipt in items:
                if 'infrastructure_source' in receipt:
                    baseline = {k: v for k, v in receipt['infrastructure_source']['files'].items() if k.endswith('.py')}
                    recorded_from_current = True
                elif 'source_sha256' in receipt and not (baseline and recorded_from_current):
                    baseline = {k: v for k, v in receipt['source_sha256'].items() if k.endswith('.py') and k not in numerical}
        current_py = {k: v for k, v in infrastructure['files'].items() if k.endswith('.py')}
        changed = source_scope.changed_files(baseline, current_py) if baseline is not None else []
        infra_event = dict(kind='infrastructure', old_sha256=None, new_sha256=infrastructure['sha256'], files=changed,
                           note='baseline derived from the receipts' if baseline is not None else 'initial')
    elif previous['sha256'] != infrastructure['sha256']:
        infra_event = dict(kind='infrastructure', old_sha256=previous['sha256'], new_sha256=infrastructure['sha256'],
                           files=source_scope.changed_files(previous.get('files', {}), infrastructure['files']), note='changed since the last launch')
    else:
        infra_event = None
    return dict(drift=drift, older=older, current_format=current_format, stale=stale, rerun_requested=set(rerun),
                blocked=blocked, affected=affected, to_adopt=to_adopt, reason=reason,
                infrastructure=infrastructure, infrastructure_event=infra_event, receipts_scanned=sum(len(v) for v in receipts.values()))


def blocked_message(analysis):
    lines = []
    for stage, ids in sorted(analysis['blocked'].items()):
        files = sorted({f for d in ids.values() for f in d['files']})
        lines.append(f'  {stage}: {sum(d["receipts"] for d in ids.values())} receipt(s); changed numerical files: {", ".join(files[:8])}'
                     +(' ...' if len(files) > 8 else '')+f'; stale if rebuilt: {", ".join(analysis["affected"][stage])}')
    return ('Numerical source drifted in completed stage(s); the receipts no longer match the code that will run.\n'+'\n'.join(lines)+
            '\nRebuild with --rerun-stages <stage,...> (the stage and everything downstream are submitted again), or keep the existing receipts with '
            '--adopt-source-change --source-change-reason "<why this change cannot alter their numbers>".')


def summary(analysis):
    """A JSON-serializable report of the analysis (printed to stderr by the launcher)."""
    return dict(receipts_scanned=analysis['receipts_scanned'],
                older_format_receipts_accepted=analysis['older'],
                current_format_receipts=analysis['current_format'],
                numerical_drift={s: {i: dict(format=d['format'], files=d['files'], receipts=d['receipts']) for i, d in ids.items()}
                                 for s, ids in analysis['drift'].items()},
                blocked_stages=sorted(analysis['blocked']),
                adopt=sorted(analysis['to_adopt']),
                stale_stages=sorted(analysis['stale']),
                infrastructure_event=analysis['infrastructure_event'])


def record(root, analysis, adopted_by):
    """Append the events of a real (non dry-run) launch to work/source_change_log.json."""
    log = read_log(root)
    now = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    if analysis['infrastructure_event']:
        log['events'].append(dict(analysis['infrastructure_event'], time=now))
    for stage, ids in analysis['to_adopt'].items():
        for drift_id, detail in ids.items():
            log['adopted'].append(dict(stage=stage, drift_id=drift_id))
            log['events'].append(dict(kind='numerical_adopted', time=now, stage=stage, drift_id=drift_id, format=detail['format'],
                                      old_sha256=detail['old'], new_sha256=detail['new'], files=detail['files'],
                                      receipts=detail['receipts'], reason=analysis['reason'], by=adopted_by))
    if analysis['stale']:
        log['events'].append(dict(kind='stages_marked_stale', time=now, rerun_requested=sorted(analysis['rerun_requested']),
                                  stale_stages=sorted(analysis['stale']),
                                  drift={s: sorted(ids) for s, ids in analysis['drift'].items()}, by=adopted_by))
    for stage, count in sorted(analysis['older'].items()):
        if not any(e.get('kind') == 'older_format_receipts_accepted' and e.get('stage') == stage and e.get('receipts') == count for e in log['events']):
            log['events'].append(dict(kind='older_format_receipts_accepted', time=now, stage=stage, receipts=count,
                                      note='whole-tree source hash; numerical files of the stage compared per file'))
    log['infrastructure'] = analysis['infrastructure']
    write_log(root, log)
    return log
