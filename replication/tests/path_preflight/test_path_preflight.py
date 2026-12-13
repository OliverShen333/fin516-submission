"""every directory a task writes into is declared or created.

Synthetic packages for the scanner itself, the real task graph for the declarations, the real pipeline/task.py in a
subprocess for the wrapper, and the real launcher main() with the fake scheduler for the refusal.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
sys.path.insert(0, str(PACKAGE / 'tests/dependency_resolution'))
sys.path.insert(0, str(PACKAGE / 'pipeline'))
import path_preflight as pp  # noqa: E402

STAGES = json.loads((PACKAGE / 'pipeline/stages.json').read_text())
NEW_PARENTS = ['data:derived/ffill_entry_20261208/cache', 'data:derived/signal_dataset_v1/wf_v32_sensitivity']


def without(parents):
    document = json.loads(json.dumps(STAGES))
    document['stages']['S2']['parents'] = [p for p in document['stages']['S2']['parents'] if p not in parents]
    return json.dumps(document)


class SyntheticPackage(unittest.TestCase):
    """The scanner on small scripts written in the style of the real ones."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / 'source_map.json').write_text('{}')
        (self.tmp / 'code').mkdir()

    def scan(self, text, name='a.py', **options):
        (self.tmp / 'code' / name).write_text(textwrap.dedent(text))
        scanner = pp.Scanner(self.tmp, **options)
        return pp.scan_script(scanner, 'code/' + name)

    def paths(self, ops, kind):
        return sorted({o['path'] for o in ops if o['kind'] == kind})

    def test_constants_fstrings_parent_and_aliases(self):
        ops = self.scan("""
            from pathlib import Path
            import config as _fin_config
            ROOT = Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
            BASE = Path(_fin_config.resolve('repo', ''))
            WORK = ROOT / 'wf_x'
            OUT = BASE / 'results/2026-01_fam'
            def go(month):
                df.to_parquet(WORK / f'events_{month}.parquet')
                df.to_csv(OUT / 'tables' / 'a.csv')
                (OUT / 'r.json').write_text('{}')
                with open(WORK.parent / 'm.txt', 'w') as f: pass
        """)
        self.assertEqual(self.paths(ops, 'write'), [
            '{data}/derived/signal_dataset_v1/m.txt', '{data}/derived/signal_dataset_v1/wf_x/events_*.parquet',
            '{results}/2026-01_fam/r.json', '{results}/2026-01_fam/tables/a.csv'])

    def test_helper_arguments_loops_and_numpy_shutil_savefig(self):
        ops = self.scan("""
            import shutil, numpy as np
            from pathlib import Path
            OUT = Path(config.resolve('results', 'fam'))
            def save(d, name):
                d.to_csv(OUT / name)
            def init():
                for p in [OUT, OUT / 'checks', OUT / 'logs']:
                    p.mkdir(parents=True, exist_ok=True)
            save(df, 'tables/x.csv')
            np.save(OUT / 'parts' / 'm.npy', 1)
            shutil.copy(OUT / 'a', OUT / 'copy' / 'a')
            fig.savefig(OUT / 'figures' / 'f.png')
            init()
        """)
        writes = self.paths(ops, 'write')
        for expected in ('{results}/fam/tables/x.csv', '{results}/fam/parts/m.npy', '{results}/fam/copy/a', '{results}/fam/figures/f.png'):
            self.assertIn(expected, writes)
        self.assertEqual(self.paths(ops, 'mkdir_parents'), ['{results}/fam', '{results}/fam/checks', '{results}/fam/logs'])

    def test_a_code_computed_segment_never_proves_a_named_directory(self):
        self.assertFalse(pp.covered('{data}/derived/signal_dataset_v1/wf_v32_sensitivity', ['{data}/derived/signal_dataset_v1/*']))
        self.assertTrue(pp.covered('{data}/derived/x/*/events', ['{data}/derived/x/*/events']))
        self.assertTrue(pp.covered('{data}/derived', ['{data}/derived/x/y']))
        self.assertFalse(pp.covered('{data}/derived/x/y', ['{data}/derived']))

    def test_options_and_root_replacements(self):
        ops = self.scan("""
            from pathlib import Path
            import config
            def build(results, output):
                (Path(output) / 'tables').mkdir()
                (Path(config.PAPER_DIR) / 'tables' / 't.tex').write_text('')
                (Path(output) / 'build_manifest.json').write_text('')
        """, cli={'output': '{run}/render'}, roots={'{paper}': '{run}/render/paper'})
        self.assertEqual(self.paths(ops, 'write'), ['{run}/render/build_manifest.json', '{run}/render/paper/tables/t.tex'])
        self.assertEqual(self.paths(ops, 'mkdir'), ['{run}/render/tables'])

    def test_unrooted_and_unknown_paths_are_not_reported(self):
        ops = self.scan("""
            def f(path, x):
                x.to_csv('out.csv')
                open(path, 'w').write('')
        """)
        self.assertEqual(self.paths(ops, 'write'), [])


class RealGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = pp.analyse(PACKAGE)

    def test_no_undeclared_write_in_the_real_graph(self):
        self.assertEqual([(f['stage'], f['directory'], f['file'], f['line']) for f in pp.undeclared(self.result)], [])

    def test_static_checks_pass(self):
        self.assertEqual(pp.static_checks(PACKAGE), [])

    def test_the_failure_16_shape_is_found_when_the_declaration_is_missing(self):
        result = pp.analyse(PACKAGE, report={'S2'}, graph_text=without(NEW_PARENTS))
        found = {(f['directory'], f['file'].split('/')[-1]) for f in pp.undeclared(result)}
        self.assertIn(('{data}/derived/signal_dataset_v1/wf_v32_sensitivity', 'compute.py'), found)
        self.assertIn(('{data}/derived/ffill_entry_20261208/cache', 'ffill_pipeline.py'), found)
        self.assertEqual({d for d, _ in found}, {'{data}/derived/signal_dataset_v1/wf_v32_sensitivity', '{data}/derived/ffill_entry_20261208/cache'})
        message = pp.refusal_message(pp.undeclared(result))
        self.assertIn('compute.py:74 writes {data}/derived/signal_dataset_v1/wf_v32_sensitivity/events.parquet', message)
        self.assertIn('stages.json', message)

    def test_removing_any_other_s2_data_parent_is_found_too(self):
        for parent, directory in [('data:ratio_robust_20261206', '{data}/ratio_robust_20261206/parts'),
                                  ('results/2026-12-08_p2_spotled', '{results}/2026-12-08_p2_spotled/tables'),
                                  ('results/2026-12-06_binance_tick', '{results}/2026-12-06_binance_tick/parts')]:
            result = pp.analyse(PACKAGE, report={'S2'}, graph_text=without([parent]))
            self.assertIn(directory, {f['directory'] for f in pp.undeclared(result)}, parent)

    def test_the_remaining_families_write_where_the_declarations_say(self):
        wanted = {
            'sensitivity': {'{data}/derived/signal_dataset_v1/wf_v32_sensitivity', '{results}/2026-12-06_sensitivity/tables'},
            # ratio_robust/finalize.py runs as a subprocess of sensitivity/finish_chain.py; its tables directory is checked below.
            'ratio_robust': {'{data}/ratio_robust_20261206/parts'},
            'ffill_entry': {'{data}/derived/ffill_entry_20261208/cache', '{data}/derived/ffill_entry_20261208/monthly',
                            '{data}/derived/ffill_entry_20261208/checks', '{results}/2026-12-08_ffill_entry/tables'},
            'zero_share': {'{results}/2026-12-08_zero_share/tables', '{results}/2026-12-08_zero_share/checks'},
            'binance_tick': {'{results}/2026-12-06_binance_tick/parts', '{results}/2026-12-06_binance_tick/tables'}}
        for family, directories in wanted.items():
            seen = {f['directory'] for f in self.result['findings'] if f['stage'] == 'S2' and f['script'].split('/')[-2] == family}
            self.assertLessEqual(directories, seen, family)
        self.assertIn('results/2026-12-06_ratio_robust/tables', json.loads((PACKAGE / 'pipeline/stages.json').read_text())['stages']['S2']['parents'])
        declared = {f['directory']: f['how'] for f in self.result['findings'] if f['stage'] == 'S2'}
        self.assertEqual(declared['{data}/derived/signal_dataset_v1/wf_v32_sensitivity'], 'declared')
        self.assertEqual(declared['{data}/derived/ffill_entry_20261208/cache'], 'declared')

    def test_wf_v9_original_is_a_code_file_name_and_never_a_directory(self):
        for finding in self.result['findings']:
            self.assertNotIn('wf_v9_original', finding['directory'])
        offenders = []
        for path in (PACKAGE / 'code').rglob('*.py'):
            for number, line in enumerate(path.read_text().splitlines(), 1):
                text = line.replace('signal_wf_v9_original', '')
                if 'wf_v9_original' in text:
                    offenders.append(f'{path.relative_to(PACKAGE)}:{number}')
        self.assertEqual(offenders, [])

    def test_no_script_reads_a_code_file_the_package_does_not_ship(self):
        self.assertEqual(pp.missing_code_reads(self.result, PACKAGE), [])
        optional = dict(pp.OPTIONAL_CODE_READS)
        self.assertEqual(set(optional), {'code/zero_share/run.sbatch'})
        # The reader must tolerate the absent file: it records it instead of reading it blindly.
        source = (PACKAGE / 'code/05_sensitivity/zero_share/count.py').read_text()
        self.assertIn('for p in paths if p.is_file()}', source)
        self.assertIn('sources_not_in_package', source)
        mapped = json.loads((PACKAGE / 'source_map.json').read_text())
        self.assertNotIn('code/zero_share/run.sbatch', mapped)
        result = pp.analyse(PACKAGE, report={'S2'})
        original = pp.OPTIONAL_CODE_READS.copy()
        try:
            pp.OPTIONAL_CODE_READS.clear()
            found = pp.missing_code_reads(result, PACKAGE)
        finally:
            pp.OPTIONAL_CODE_READS.update(original)
        self.assertTrue(any('code/zero_share/run.sbatch' in line for line in found))

    def test_cumret_declares_the_directories_its_script_creates(self):
        how = {f['directory']: f['how'] for f in self.result['findings'] if f['stage'] == 'cumret'}
        self.assertEqual(how['{results}/2026-12-06_cumret/figures'], 'declared')
        self.assertEqual(how['{data}/cumret_2026-12-06'], 'declared')
        self.assertEqual(how['{results}/2026-12-06_cumret/tables'], 'declared')

    def test_final_stages_are_modelled(self):
        stages = {f['stage'] for f in self.result['findings']}
        self.assertTrue({'cumret', 'claims', 'L', 'A', 'comparison'} <= stages)
        directories = {(f['stage'], f['directory']) for f in self.result['findings']}
        self.assertIn(('A', '{run}/render/paper/tables'), directories)
        self.assertIn(('L', '{results}'), directories)

    def test_remaining_stage_reads_have_a_producer(self):
        report = pp.reads_report(self.result, stages={'S2'})
        missing = {(r['path']) for r in report if r['how'] == 'MISSING' and r['script'].split('/')[-2] in
                   {'sensitivity', 'ratio_robust', 'od_interact', 'p2_spotled', 'zero_share', 'binance_tick', 'event_def_sens', 'ffill_entry'}}
        # Alternatives of a conditional path expression combine into impossible names (a 2025 file name below a 2026 directory).
        impossible = {p for p in missing if any(token in p for token in ('A/signal', 'wf_v21_final23/tasks', 'wf_v13_main/checks', 'lockbox_', '/dev/', 'lags/K5', 'lags_v4'))}
        self.assertEqual(missing - impossible, set())
        reads = {r['path'] for r in report if r['script'].endswith('ratio_robust/compute.py')}
        self.assertIn('{data}/derived/signal_dataset_v1/wf_v32_sensitivity/events.parquet', reads)
        produced = [r for r in report if r['path'].endswith('wf_v32_sensitivity/events.parquet')]
        self.assertTrue(produced and all(r['how'] == 'plan' for r in produced))


class WrapperEndToEnd(unittest.TestCase):
    """The real pipeline/task.py: a failure with the old declaration, success with the new one."""

    def run_task(self, parents):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        root = tmp / 'run'
        for kind in ('data/derived/signal_dataset_v1', 'results', 'work', 'paper'):
            (root / kind).mkdir(parents=True)
        (root / 'work/environment.json').write_text('{}')
        task = dict(id='sensitivity.compute.0', depends=[], commands=[['tests/path_preflight/writer.py']], stage='S2', node='S2.0', smoke=False,
                    prerequisites=[], parents=parents, months=[], payload={})
        taskfile = root / 'work/tasks/S2.0.json'
        taskfile.parent.mkdir(parents=True)
        taskfile.write_text(json.dumps([task]))
        env = {k: v for k, v in os.environ.items() if not k.startswith('FIN516_')}
        env.update(SLURM_JOB_ID='4242', FIN516_RUN_ROOT=str(root), FIN516_DATA_DIR=str(root / 'data'), FIN516_RESULTS_DIR=str(root / 'results'),
                   FIN516_WORK_DIR=str(root / 'work'), FIN516_PAPER_DIR=str(root / 'paper'), FIN516_PACKAGE_DIR=str(PACKAGE), PYTHONPATH='')
        done = subprocess.run([sys.executable, str(PACKAGE / 'pipeline/task.py'), str(taskfile)], env=env, capture_output=True, text=True, cwd=str(PACKAGE))
        return root, done

    def test_old_declaration_fails_like_failure_16(self):
        root, done = self.run_task([p for p in STAGES['stages']['S2']['parents'] if p not in NEW_PARENTS])
        self.assertNotEqual(done.returncode, 0)
        self.assertTrue((root / 'work/failures/S2.0.sensitivity.compute.0.json').is_file())
        log = (root / 'work/logs/S2.0.sensitivity.compute.0.0.log').read_text()
        self.assertIn('FileNotFoundError', log)
        self.assertIn('wf_v32_sensitivity', log)

    def test_new_declaration_creates_the_directories_and_the_receipt_lists_the_files(self):
        root, done = self.run_task(STAGES['stages']['S2']['parents'])
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        receipt = json.loads((root / 'work/receipts/S2.0.sensitivity.compute.0.json').read_text())
        outputs = sorted(receipt['outputs'])
        self.assertIn('data/derived/signal_dataset_v1/wf_v32_sensitivity/events.parquet', outputs)
        self.assertIn('data/derived/ffill_entry_20261208/cache/dev_2021-01.parquet', outputs)
        self.assertIn('data/ratio_robust_20261206/parts/pilot_done.json', outputs)


class Launcher(unittest.TestCase):
    """The real launcher main() with the fake scheduler: refuse before any sbatch."""

    def setUp(self):
        import fake_cluster as fc
        self.fc, self.ir = fc, fc.ir
        from fake_cluster import Base
        self.base = Base('setUp')
        self.base.setUp()
        self.addCleanup(self.base.tearDown)
        self.root = Path(self.base.tmp) / 'run'
        (self.root / 'work/receipts').mkdir(parents=True)
        (self.root / 'work/job_index.json').write_text('{}')

    def launch(self, dry_run, found):
        self.base.shim.load()
        argv = ['integrated_runner.py', '--run-root', str(self.root), '--raw-root', self.base.tmp, '--only', 'S2', '--max-array-tasks', '8', '--resume',
                *(['--dry-run'] if dry_run else [])]
        records = lambda stage, months, smoke: [dict(id='sensitivity.compute.0', commands=[['code/placeholder.py']], depends=[])]
        submitted = []
        real_run = self.ir.subprocess.run

        def run(cmd, *a, **k):
            if cmd and cmd[0] == 'sbatch':
                submitted.append(cmd)
            return real_run(cmd, *a, **k)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(self.ir.os.environ, self.base.shim.env()), mock.patch.object(sys, 'argv', argv),\
                mock.patch.object(self.ir, 'records', records), mock.patch.object(self.ir.subprocess, 'run', run),\
                mock.patch.object(self.ir.path_preflight, 'analyse_once', lambda package, report=None: found),\
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                self.ir.main()
                error = None
            except RuntimeError as exc:
                error = str(exc)
        return error, submitted, err.getvalue()

    def test_a_real_launch_refuses_and_a_dry_run_warns(self):
        found = pp.analyse(PACKAGE, report={'S2'}, graph_text=without(NEW_PARENTS))
        error, submitted, _ = self.launch(False, found)
        self.assertIn('Undeclared output directories', error)
        self.assertIn('wf_v32_sensitivity', error)
        self.assertEqual(submitted, [])
        error, _, err = self.launch(True, found)
        self.assertIsNone(error)
        self.assertIn('path-preflight: WARNING a real launch would refuse', err)

    def test_the_real_graph_passes_the_launcher_check(self):
        clean = pp.analyse(PACKAGE, report={'S2'})
        error, submitted, err = self.launch(False, clean)
        self.assertIsNone(error)
        self.assertIn('path-preflight: every directory written by the pending stages (S2) is declared or created', err)
        self.assertTrue(submitted)


class SourceScope(unittest.TestCase):
    def test_the_preflight_and_the_stage_declaration_are_infrastructure_not_numerical(self):
        import source_scope
        numerical = source_scope.all_numerical_files(PACKAGE)
        for relative in ('pipeline/path_preflight.py', 'pipeline/stages.json', 'pipeline/static_gate.py', 'pipeline/integrated_runner.py',
                         'tests/path_preflight/test_path_preflight.py'):
            self.assertNotIn(relative, numerical)
        infrastructure = source_scope.infrastructure_source(PACKAGE)['files']
        self.assertIn('pipeline/path_preflight.py', infrastructure)
        self.assertIn('pipeline/stages.json', infrastructure)


if __name__ == '__main__':
    unittest.main()
