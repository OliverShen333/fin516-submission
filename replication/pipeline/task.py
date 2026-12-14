"""Execute one allocated task; publish a receipt only after successful outputs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import fcntl
import shutil

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
from pipeline.protocol import PATH as PROTOCOL_PATH, SETTINGS
from pipeline.receipt_outputs import before_outputs, collect_outputs, file_version, verify_prerequisites
from pipeline.aside import Leftovers, earlier_attempt, summary as aside_summary
from pipeline.source_scope import numerical_source, infrastructure_source
from pipeline.writable_copy import copytree_writable


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def initialize():
    import config
    config.prepare_layout()
    source = os.environ.get('FIN516_INPUT_DATA')
    if source:
        source = Path(source).resolve()
        if not source.is_dir():
            raise FileNotFoundError('Generated smoke input directory absent: '+str(source))
        hashes = {}
        for path in sorted(source.rglob('*')):
            if path.is_file():
                if not path.resolve().is_relative_to(source):
                    raise ValueError('Input link escapes generated root: '+str(path))
                dest = config.DATA_DIR/path.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    dest.symlink_to(path)
                hashes[str(path.relative_to(source))] = digest(path)
        atomic(config.WORK_DIR/'input_data.json', dict(source=str(source), files=hashes, smoke=True))


def environment():
    subprocess.run([sys.executable, str(P/'pipeline/environment_smoke.py')], check=True)


def rooted(value):
    roots = {k:Path(os.environ['FIN516_'+v+'_DIR']) for k,v in [('data','DATA'),('results','RESULTS'),('work','WORK'),('paper','PAPER')]}
    if ':' in value:
        kind, rel = value.split(':', 1)
        return roots[kind]/rel
    return Path(os.environ['FIN516_RUN_ROOT'])/value


def assets(stage):
    root = Path(os.environ['FIN516_RUN_ROOT'])
    results = root/'results'
    if stage=='claims':
        return [['pipeline/claim_checks.py','--results',str(results),'--output',str(results/'claim_checks.json')]]
    if stage == 'L':
        manuscript=root/'manuscript_source'
        copytree_writable(P/'paper', manuscript, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('ledger','tables','figures','build','ledger_ci_macros.tex','__pycache__'))
        return [['recompute_ledger.py', '--results', str(results), '--specs', str(P/'ledger_specs.json'), '--protocol', str(PROTOCOL_PATH), '--out', str(results/'ledger'),'--paper',str(manuscript)]]
    if stage == 'A':
        return [['rebuild.py', '--mode', 'rerun', '--results', str(results), '--protocol', str(PROTOCOL_PATH), '--output', str(root/'render')]]
    if stage == 'PDF':
        if not (root/'render/paper/build/main.pdf').is_file():
            raise FileNotFoundError('Asset build did not create render/paper/build/main.pdf')
        return []
    if stage == 'comparison':
        return [['compare_results.py', '--reference', str(P/'stored_results'), '--new', str(results), '--out', str(root/'work/comparison'),
                 '--reference-inventory'],
                ['compare_paper_build.py','--pdf-only',str(P.parent/'paper/build/main.pdf'),str(root/'render/paper/build/main.pdf'),str(root/'work/pdf_comparison')],
                # Informational third layer: reads the two comparisons above, never changes the cell comparison verdict.
                ['code/06_paper_assets/paper_precision.py','--reference-paper',str(P/'paper'),'--new-paper',str(root/'render/paper'),
                 '--pdf-comparison',str(root/'work/pdf_comparison/comparison.json'),'--comparison-dir',str(root/'work/comparison')]]
    raise ValueError(stage)


def comparison_version(path):
    return file_version(path) if path.is_file() else None


def comparison_summary(path):
    summary = json.loads(path.read_text())['summary']
    status = 'FAIL' if summary['failed'] else 'PASS'
    if summary['status'] != status or not 0 <= summary['failed'] <= summary['cells']:
        raise RuntimeError(f'Invalid cell comparison summary: {path}')
    return summary


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Task execution requires Slurm')
    task = json.loads(Path(sys.argv[1]).read_text())[int(os.environ.get('SLURM_ARRAY_TASK_ID', '0'))]
    root = Path(os.environ['FIN516_RUN_ROOT'])
    work, stage = root/'work', task['stage']
    label = task['node']+'.'+task['id'].replace('/', '_')
    start = time.monotonic()
    record = dict(stage=stage, task=task, job_id=os.environ['SLURM_JOB_ID'], array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID', os.environ['SLURM_JOB_ID']), smoke=task['smoke'], protocol=SETTINGS, protocol_sha256=digest(PROTOCOL_PATH))
    record['configuration']={k:v for k,v in os.environ.items() if k.startswith('FIN516_')}
    record['configuration_sha256']=hashlib.sha256(json.dumps(record['configuration'],sort_keys=True).encode()).hexdigest()
    record['numerical_source']=numerical_source(stage)
    record['infrastructure_source']=infrastructure_source()
    try:
        lockpath=work/'task-locks'/(stage+'.'+task['id'].replace('/','_')+'.lock')
        lockpath.parent.mkdir(parents=True,exist_ok=True)
        task_lock=lockpath.open('a')
        try:fcntl.flock(task_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another task already owns these outputs: '+stage+'.'+task['id'])
        dependencies = {}
        for dep in task['prerequisites']:
            files = sorted((work/'receipts').glob(dep+'.*.json'))
            if not files and os.environ.get('FIN516_INPUT_DATA') and dep in ['F','D','DA','R','funding','E_outcomes','E_catalogue']:
                files = [work/'input_data.json']
            if not files:
                raise FileNotFoundError('No successful prerequisite receipt for '+dep)
            verify_prerequisites(root, files, digest)
            dependencies.update({str(p.relative_to(work)):digest(p) for p in files})
        record['input_receipts'] = dependencies
        if task.get('requires_2026') and task['smoke']:
            raise FileNotFoundError('Requires generated 2025 training and 2026 evaluation inputs; the 13-month 2020-2021 smoke cannot supply them')
        if task.get('requires_full_calendar'):
            raise FileNotFoundError('Native reduction requires full-calendar period cells and 2026 forecasts; execute the full DAG after the model-window smoke')
        for parent in task.get('parents', []):
            path = rooted(parent)
            if stage not in ['L','A']:
                (path.parent if path.suffix else path).mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, **task.get('env', {}))
        env['FIN516_TASK_JSON'] = json.dumps(task.get('payload', {}))
        env['FIN516_PYTHON'] = sys.executable
        if stage in ['Q1','Q2','MD']:
            sys.path.insert(0,str(P/'code/05_sensitivity'))
            from tasks import initialize as initialize_w7
            initialize_w7()
        if stage in ['S1','S2']:
            for target in task.get('parents',[]):
                parent=rooted(target)
                base=parent.parent if parent.name in ['tables','parts'] else parent
                for child in ['tables','parts','checks','qc','report','logs','monthly','predictions']:
                    (base/child).mkdir(parents=True,exist_ok=True)
        # A failed earlier attempt leaves files that no receipt owns, and exclusive writers would stop on them.
        # Move them aside (never delete) before this attempt writes; files of live neighbours stay (pipeline/aside.py).
        if earlier_attempt(task, work):
            moved = Leftovers(root, rooted=rooted, actor='task', job_id=os.environ['SLURM_JOB_ID']).clear(
                [task], 'leftovers of an earlier attempt without a receipt, moved at the start of the retry')
            if moved['tasks']:
                record['aside'] = aside_summary(moved)
        before = before_outputs(task, rooted)
        commands = task['commands']
        if task.get('internal') == 'init':
            initialize()
        elif task.get('internal') == 'environment':
            environment()
        else:
            if task.get('internal'):
                commands = assets(task['internal'])
            comparison = task.get('internal') == 'comparison'
            if comparison:
                directory = work/'comparison'
                comparison_json = directory/'comparison.json'
                required = [directory/name for name in ('comparison.json', 'report.txt', 'cells.csv.gz',
                                                        'paper_precision.json', 'paper_precision.txt')]
                required.append(work/'pdf_comparison/comparison.json')
                versions = {path: comparison_version(path) for path in required}
            for index, command in enumerate(commands):
                log = work/'logs'/(label+f'.{index}.log')
                log.parent.mkdir(parents=True, exist_ok=True)
                argv = [sys.executable, str(P/command[0]), *command[1:]]
                with log.open('w') as stream:
                    result = subprocess.run(['/usr/bin/time','-v',*argv], env=env, stdout=stream, stderr=subprocess.STDOUT)
                if comparison and index == 0 and result.returncode in (0, 1):
                    # The cell comparator writes its summary after closing the cell tables.
                    # Exit 1 is a finding only when this attempt wrote the full report.
                    for path in required[:3]:
                        if comparison_version(path) == versions[path]:
                            raise RuntimeError(f'Comparison did not write {path}; inspect {log}')
                    summary = comparison_summary(comparison_json)
                    if result.returncode == int(summary['failed'] > 0):
                        record['comparison'] = {key: summary[key] for key in ('status', 'cells', 'failed')}
                        continue
                if result.returncode or (comparison and index == 0):
                    raise RuntimeError(f'Unexpected command exit {result.returncode}; inspect {log}: {argv}')
            if comparison:
                for path in required:
                    if comparison_version(path) == versions[path]:
                        raise RuntimeError(f'Comparison did not write {path}')
        outputs = collect_outputs(task, root, rooted, digest, before)
        if task.get('internal') == 'comparison':
            for path in required:
                if path.relative_to(root).as_posix() not in outputs:
                    raise RuntimeError(f'Comparison output not captured in receipt: {path}')
        final_numerical = numerical_source(stage)
        record.update(status='succeeded', elapsed_s=time.monotonic()-start, outputs=outputs, lock_sha256=digest(P/'requirements.lock'),
                      final_infrastructure_sha256=infrastructure_source()['sha256'])
        record['source_changed_during_task']=record['numerical_source']['sha256']!=final_numerical['sha256']
        if record['source_changed_during_task'] and not task['smoke']:
            raise RuntimeError('Numerical source changed during production task; use an immutable release checkout')
        if stage not in ['init','environment']:
            record['environment_sha256'] = digest(work/'environment.json')
        record['requirements_sha256'] = digest(P/'requirements.txt')
        atomic(work/'receipts'/(label+'.json'), record)
        (work/'failures'/(label+'.json')).unlink(missing_ok=True)
    except Exception as exc:
        record.update(status='failed', elapsed_s=time.monotonic()-start, reason=str(exc), traceback=traceback.format_exc())
        atomic(work/'failures'/(label+'.json'), record)
        raise
    print(json.dumps(dict(task=label, status=record['status'], elapsed_s=record['elapsed_s'])), flush=True)


if __name__ == '__main__':
    main()
