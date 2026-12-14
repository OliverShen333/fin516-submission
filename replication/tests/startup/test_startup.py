"""Exercise blank-run startup, frozen archives, and run-scoped Slurm monitoring."""
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PACKAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PACKAGE), str(PACKAGE/'pipeline')]
import download_raw
import environment_smoke
import integrated_runner
import run_all
from storage_preflight import budgets, missing_raw_bytes


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.args = ['--workdir', str(self.root/'work')]

class StartupTests(WorkspaceTest):
    def test_subset_guard_and_month_prefix(self):
        for args in (['--smallest', '0'], ['--limit-files', '-1'], ['--months', ''],
                     ['--datasets', 'missing'], ['--from-stage', 'pipeline', '--smallest', '1']):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_all.parse(self.args + args)
        parsed = run_all.parse(self.args + ['--months', '2026-11', '--datasets', 'binance_spot_aggTrades'])
        self.assertTrue(parsed.download_only)
        self.assertEqual(len(run_all.selected_rows(parsed)), 30)

    def test_roots_cannot_overlap(self):
        for args in (['--run-root', str(self.root/'work/raw/nested')],
                     ['--raw-root', str(self.root/'work/release/unpacked')],
                     ['--run-root', str(PACKAGE/'runs')]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_all.parse(self.args + args)

    def test_config_only_preflight_does_not_create_workdir(self):
        cfg = self.root/'config'
        cfg.write_text(f'export FIN516_WORKDIR="{self.root / "configured root"}"\n')
        env = dict(os.environ, FIN516_PYTHON=sys.executable, FIN516_PYTHON_MODULE='')
        env.pop('FIN516_WORKDIR', None)
        bin_dir = self.root/'bin'
        bin_dir.mkdir()
        for name in ('sbatch', 'squeue', 'sacct'):
            tool = bin_dir/name
            tool.symlink_to('/bin/true')
        env['PATH'] = str(bin_dir)+os.pathsep+env['PATH']
        result = subprocess.run(['bash', str(PACKAGE/'run_all.sh'), '--config', str(cfg),
                                 '--to-stage', 'preflight', '--skip-space-check'], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('configured root', result.stdout)
        self.assertFalse((self.root/'configured root').exists())

    def test_help_ignores_unavailable_module(self):
        env = dict(os.environ, FIN516_PYTHON_MODULE='no-such-module')
        result = subprocess.run(['bash', str(PACKAGE/'run_all.sh'), '--help'], env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--config', result.stdout)

    def test_exit_status_is_documented_in_help(self):
        with contextlib.redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit) as stop:
            run_all.parse(['--help'])
        self.assertEqual(stop.exception.code, 0)
        text = output.getvalue()
        for fragment in ('Exit status:', '  0  ', '  1  ', '  2  ', 'PASS', '--allow-overcommit'):
            self.assertIn(fragment, text)

    def test_overcommit_flag_requires_local(self):
        with contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as stop:
            run_all.parse(self.args + ['--allow-overcommit'])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn('--allow-overcommit require --local', error.getvalue())
        self.assertTrue(run_all.parse(self.args + ['--local', '--allow-overcommit']).allow_overcommit)

    def test_main_returns_the_report_status(self):
        for code in (0, 2):
            with self.subTest(code=code), mock.patch.object(run_all, 'preflight'), \
                    mock.patch.object(run_all, 'wait_and_report', return_value=code):
                self.assertEqual(run_all.main(self.args + ['--from-stage', 'finish']), code)

    def test_local_budget_above_the_detected_limit_is_refused_unless_allowed(self):
        arguments = self.args + ['--local', '--local-cpus', '100000', '--from-stage', 'finish', '--dry-run']
        with mock.patch.object(run_all, 'preflight'):
            with self.assertRaisesRegex(ValueError, 'CPUs budget 100000 exceeds the detected limit'):
                run_all.main(arguments)
            self.assertEqual(run_all.main(arguments + ['--allow-overcommit']), 0)

    def test_initial_environment_is_installed_on_login_and_reused(self):
        args = run_all.parse(self.args)
        args.workdir.mkdir()
        calls = []

        def command(argv, **options):
            calls.append(argv)
            if 'venv' in argv:
                python = run_all.venv_python(args)
                python.parent.mkdir(parents=True)
                python.symlink_to(sys.executable)
            return subprocess.CompletedProcess(argv, 0, '', '')

        with mock.patch.object(run_all, 'run', side_effect=command):
            run_all.environment_step(args, install=True)
            run_all.environment_step(args, install=False)
        self.assertIn(str(PACKAGE/'requirements.txt'), calls[1])
        self.assertEqual(calls[-1][-1], '--versions-only')
        self.assertTrue(run_all.environment_ready(args))

    def test_default_launcher_plan_is_visible_without_raw_archives(self):
        args = run_all.parse(self.args + ['--dry-run'])
        node = dict(node='init.0', tasks=1, resources={}, dependencies=[])
        result = subprocess.CompletedProcess([], 0, json.dumps(node), '')
        with mock.patch.object(run_all, 'run', return_value=result) as launch, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(run_all.launcher_plan(args, run_all.settings()), [node])
        self.assertIn('--dry-run', launch.call_args.args[0])
        self.assertIn('init.0', output.getvalue())
        self.assertFalse(args.workdir.exists())

    def test_status_uses_recorded_roots(self):
        args = run_all.parse(self.args)
        run_all.save_state(args, dict(raw_root=str(self.root/'custom raw'),
                                     run_root=str(self.root/'other run')))
        status = run_all.parse(self.args + ['--status'])
        self.assertEqual(status.run_root, self.root/'other run')
        self.assertEqual(status.raw_root, self.root/'custom raw')

    def test_release_digest_covers_exec_modes_and_directory_links(self):
        executable = self.root/'program'
        executable.write_text('exit 0')
        first = run_all.tree_digest(self.root)
        executable.chmod(0o755)
        second = run_all.tree_digest(self.root)
        self.assertNotEqual(first, second)
        (self.root/'directory').mkdir()
        (self.root/'shortcut').symlink_to('directory', target_is_directory=True)
        self.assertNotEqual(second, run_all.tree_digest(self.root))

    def test_quota_budget_groups_roots_on_same_device(self):
        with mock.patch('storage_preflight.quota_limits', return_value={'device': 2}), \
                mock.patch('storage_preflight.free_gib', return_value=(2, 'quota')):
            group, = list(budgets([(self.root/'work', 1), (self.root/'raw', 2)]))
        self.assertEqual(group[1:], (3, 2, 'quota'))

    def test_pins_are_exact_and_checked(self):
        pins = dict(line.split('==') for line in (PACKAGE/'requirements.txt').read_text().splitlines()
                    if line.strip() and not line.startswith('--'))
        for package, value in {'numpy': '2.3.5', 'pandas': '2.3.3', 'scipy': '1.16.3',
                               'pyarrow': '21.0.0', 'torch': '2.15.0+cpu',
                               'scikit-learn': '1.7.2', 'matplotlib': '3.10.6'}.items():
            self.assertEqual(pins[package], value)
        with mock.patch.object(environment_smoke, 'version', side_effect=lambda name: pins.get(name)):
            self.assertEqual(environment_smoke.installed_versions(), pins)
        pins['torch'] = '2.15.0'
        with mock.patch.object(environment_smoke, 'version', side_effect=lambda name: pins.get(name)):
            with self.assertRaisesRegex(RuntimeError, 'torch'):
                environment_smoke.installed_versions()

    def test_missing_paper_font_is_attributable(self):
        def lookup(command, **_):
            if command[-1] == 'lmr10.pfb':
                return subprocess.CompletedProcess(command, 1, '', '')
            return subprocess.CompletedProcess(command, 0, 'found', '')

        with mock.patch.object(environment_smoke.shutil, 'which', return_value='tool'), \
                mock.patch.object(environment_smoke.subprocess, 'check_output', return_value='version\n'), \
                mock.patch.object(environment_smoke.subprocess, 'run', side_effect=lookup):
            with self.assertRaisesRegex(RuntimeError, 'missing lmr10.pfb'):
                environment_smoke.paper_toolchain()


class RawDownloadTests(WorkspaceTest):
    class Response(io.BytesIO):
        def __init__(self, data, status, content_range=None):
            super().__init__(data)
            self.status = status
            self.headers = {'Content-Range': content_range}

    def test_changed_upstream_never_becomes_final(self):
        path = self.root/'archive.zip'
        row = self.row(b'true')
        with mock.patch.object(download_raw, 'ATTEMPTS', 1), mock.patch.object(download_raw.time, 'sleep'), \
                mock.patch.object(download_raw.urllib.request, 'urlopen', return_value=self.Response(b'fake', 200)):
            problem = download_raw.fetch(row, path, download_raw.Progress(1, 4, True))
        self.assertIn(row['sha256'], problem)
        self.assertFalse(path.exists())
        self.assertFalse(path.with_suffix('.zip.part').exists())
        path.write_bytes(b'fake')
        with mock.patch.object(download_raw.urllib.request, 'urlopen') as urlopen:
            self.assertIn('Move it', download_raw.fetch(row, path, download_raw.Progress(1, 4, True)))
        urlopen.assert_not_called()
        self.assertEqual(path.read_bytes(), b'fake')

    def test_invalid_range_restarts_and_verifies(self):
        path = self.root/'archive.zip'
        path.with_suffix('.zip.part').write_bytes(b'tr')
        row = self.row(b'true')
        self.assertEqual(missing_raw_bytes(self.root, row), 2)
        with mock.patch.object(download_raw.time, 'sleep'), \
                mock.patch.object(download_raw.urllib.request, 'urlopen', side_effect=[
                    self.Response(b'xx', 206, 'bytes 0-1/4'), self.Response(b'true', 200)]) as urlopen:
            self.assertIsNone(download_raw.fetch(row, path, download_raw.Progress(1, 4, True)))
        self.assertEqual(urlopen.call_args_list[0].args[0].get_header('Range'), 'bytes=2-')
        self.assertIsNone(urlopen.call_args_list[1].args[0].get_header('Range'))
        self.assertEqual(path.read_bytes(), b'true')

    def test_stage_r_uses_frozen_daily_names_and_sizes(self):
        with mock.patch.object(sys, 'path', [str(PACKAGE/'code/01_data'), *sys.path]):
            import raw_inputs
        prefix = Path('binance/spot')
        daily = str(prefix/'daily/2026-11-01.zip')
        month = prefix/'monthly/2026-11.zip'
        row = dict(self.row(b'true'), path=daily, date='2026-11-01',
                   dataset='binance_spot_aggTrades', logical_month='2026-11')
        archive = self.root/daily
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b'true')
        (self.root/month).parent.mkdir(parents=True)
        (self.root/month).write_bytes(b'extra')
        (self.root/'raw_data_manifest.json').write_text(json.dumps([row]))
        with mock.patch.object(raw_inputs, 'PACKAGE', self.root), \
                mock.patch.object(raw_inputs.config, 'DATA_DIR', self.root/'derived'), \
                mock.patch.object(raw_inputs, 'raw_root', return_value=self.root):
            raw_inputs.make_manifest('2026-11')
            manifest = json.loads((self.root/'derived/manifests/through_2026-11.json').read_text())
            self.assertEqual([record['path'] for record in manifest], [daily])
            archive.write_bytes(b'fake')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                raw_inputs.make_manifest('2026-11')
            archive.write_bytes(b'too long')
            with self.assertRaisesRegex(ValueError, 'registered byte count'):
                raw_inputs.make_manifest('2026-11')

    @staticmethod
    def row(data):
        return dict(path='archive.zip', url='https://example.org/archive.zip',
                    size=len(data), sha256=hashlib.sha256(data).hexdigest())


class MonitorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.work = self.root/'work'
        (self.work/'receipts').mkdir(parents=True)
        (self.work/'failures').mkdir()
        self.write('submission.json', [dict(node='R.0', job_id='100', tasks=2,
                                            task_ids=['old', 'retry'], array_indices=[1])])
        self.write('receipts/R.0.old.json', dict(status='succeeded', job_id='99'))
        self.write('failures/R.0.retry.json', dict(job_id='99', reason='earlier error'))
        args = run_all.parse(['--workdir', str(self.root/'outer'), '--run-root', str(self.root/'run')])
        args.run_root = self.root
        args.poll_seconds = 1
        self.args = args
        self.bin = self.root/'bin'
        self.bin.mkdir()
        self.env = mock.patch.dict(os.environ, PATH=str(self.bin)+os.pathsep+os.environ['PATH'])
        self.env.start()
        self.addCleanup(self.env.stop)

    def write(self, relative, value):
        (self.work/relative).write_text(json.dumps(value))

    def shim(self, name, output='', status=0):
        path = self.bin/name
        path.write_text(f'#!{sys.executable}\nimport sys\nprint({output!r}, file=sys.{"stderr" if status else "stdout"})\nsys.exit({status})\n')
        path.chmod(0o755)

    def launch_init(self, *arguments):
        with mock.patch.object(sys, 'argv', ['launcher', '--run-root', str(self.root/'new run'),
                                             '--raw-root', str(self.root/'raw, data'),
                                             '--through', 'init', *arguments]), \
                mock.patch.object(integrated_runner.path_preflight, 'analyse_once', return_value={}), \
                mock.patch.object(integrated_runner.path_preflight, 'undeclared', return_value=[]), \
                mock.patch.object(integrated_runner.import_resolution, 'launch_findings', return_value=[]):
            integrated_runner.main()

    def test_launcher_honors_request_caps_with_shared_python(self):
        self.shim('squeue')
        self.shim('sbatch', '101')
        interpreter = '/opt/shared env/bin/python'
        with mock.patch.dict(os.environ, FIN516_VENV_PYTHON=interpreter):
            self.launch_init('--max-task-memory-gib', '1', '--max-task-minutes', '2')
        work = self.root/'new run/work'
        node, = json.loads((work/'submission.json').read_text())
        self.assertEqual(node['resources'], dict(cpus=1, mem='1G', time='00:02:00'))
        script = (work/'tasks/init.0.sbatch').read_text()
        self.assertIn(interpreter, script)
        self.assertNotIn('module load', script)
        self.assertIn('NUMBA_CACHE_DIR', script)

    def test_resume_rejects_same_size_changed_output(self):
        self.shim('squeue')
        root = self.root/'new run'
        work = root/'work'
        (work/'receipts').mkdir(parents=True)
        (work/'proof.txt').write_text('fake')
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        receipt = dict(task={'commands': []},
                       protocol_sha256=digest(PACKAGE/'pipeline/protocol.json'),
                       lock_sha256=digest(PACKAGE/'requirements.lock'),
                       outputs={'work/proof.txt': {'bytes': 4, 'sha256': hashlib.sha256(b'real').hexdigest()}})
        (work/'receipts/init.0.0.json').write_text(json.dumps(receipt))
        with self.assertRaisesRegex(RuntimeError, 'Receipt output SHA256 changed'):
            self.launch_init('--resume', '--smoke')

    def test_submit_limit_wait_can_be_bounded_to_zero(self):
        self.shim('squeue')
        self.shim('sbatch', 'QOSGrpSubmitJobsLimit', status=1)
        with self.assertRaisesRegex(RuntimeError, 'Slurm submit limit for init.0'):
            self.launch_init('--submit-limit-wait-seconds', '0')

    def test_retry_retains_old_success_and_ignores_old_failure(self):
        self.write('receipts/R.0.extra.json', dict(status='succeeded', job_id='100'))
        by_stage, failures, missing, jobs = run_all.pipeline_progress(self.root)
        self.assertEqual((by_stage['R']['done'], by_stage['R']['total']), (1, 2))
        self.assertEqual(failures, [])
        self.assertEqual(missing, {'100': ['R.0.retry']})
        self.assertEqual(jobs, {'100': 'R.0'})
        self.write('receipts/R.0.retry.json', dict(status='succeeded', array_job_id='100', job_id='101'))
        self.assertFalse(run_all.pipeline_progress(self.root)[2])

    def test_accounting_failure_terminates_even_with_unrelated_job_running(self):
        self.shim('squeue', '200|fin516-other|RUNNING|node1')
        self.shim('sacct', '100_1|OUT_OF_MEMORY|0:125')
        with self.assertRaisesRegex(SystemExit, 'R.0, job 100_1: OUT_OF_MEMORY'):
            run_all.wait_and_report(self.args)

    def test_missing_receipt_waits_for_shared_filesystem_visibility(self):
        self.shim('squeue')
        self.shim('sacct', '100|COMPLETED|0:0')

        def publish(_):
            self.write('receipts/R.0.retry.json', dict(status='succeeded', job_id='100'))

        with mock.patch.object(run_all.time, 'sleep', side_effect=publish) as wait:
            run_all.wait_and_report(self.args)
        wait.assert_called_once()

    def test_missing_receipt_after_grace_is_an_error(self):
        self.shim('squeue')
        self.shim('sacct', '100|COMPLETED|0:0')
        with mock.patch.object(run_all.time, 'monotonic', side_effect=[0, 61]), \
                mock.patch.object(run_all.time, 'sleep'):
            with self.assertRaisesRegex(SystemExit, 'job 100: left Slurm without receipts'):
                run_all.wait_and_report(self.args)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(run_all.status(self.args), 1)
        self.assertIn('Jobs left the queue without receipts: R.0 (100)', output.getvalue())

    def test_impossible_dependency_is_reported(self):
        self.shim('squeue', '100_[1]|fin516-R.0|PENDING|DependencyNeverSatisfied')
        self.shim('sacct')
        with self.assertRaisesRegex(SystemExit, 'DependencyNeverSatisfied'):
            run_all.wait_and_report(self.args)

    def test_queue_error_terminates_with_attributable_message(self):
        self.shim('squeue', 'controller unavailable', status=1)
        with self.assertRaisesRegex(SystemExit, 'squeue failed.*controller unavailable'):
            run_all.wait_and_report(self.args)

    def test_published_pdf_requires_same_size_hash_match(self):
        pdf = self.root/'render/paper/build/main.pdf'
        pdf.parent.mkdir(parents=True)
        pdf.write_bytes(b'wrong')
        rel = pdf.relative_to(self.root).as_posix()
        self.write('receipts/PDF.0.0.json', dict(outputs={rel: {'sha256': hashlib.sha256(b'right').hexdigest()}}))
        with self.assertRaisesRegex(SystemExit, 'SHA256 does not match'):
            run_all.recorded_hash(self.root, 'PDF', pdf)
        pdf.write_bytes(b'right')
        self.assertEqual(run_all.recorded_hash(self.root, 'PDF', pdf), hashlib.sha256(b'right').hexdigest())

    def final_plan(self, *, pdf_receipt=True, comparison_receipt=True, failed=1, verdict='FAIL'):
        self.write('submission.json', [dict(node=node, job_id=str(job), task_ids=['0'])
                                       for node, job in [('PDF.0', 200), ('comparison.0', 201)]])
        self.shim('squeue')
        final = run_all.final_outputs(self.root)
        pdf = final['pdf']
        comparison = final['comparison']
        pdf.parent.mkdir(parents=True)
        pdf.write_bytes(b'rebuilt')
        if pdf_receipt:
            self.final_receipt('PDF', '200', [pdf])
        if comparison_receipt:
            comparison.mkdir()
            (comparison/'comparison.json').write_text(json.dumps(dict(summary=dict(
                status='FAIL' if failed else 'PASS', failed=failed, informational=2, cells=3))))
            (comparison/'report.txt').write_text('One difference\n')
            (comparison/'paper_precision.json').write_text(json.dumps(dict(verdict=verdict)))
            (comparison/'paper_precision.txt').write_text(f'Paper-precision verdict: {verdict}\n')
            with gzip.open(comparison/'cells.csv.gz', 'wt') as handle:
                handle.write('status,source,reference,new\nPASS,a,1,1\nFAIL,a,2,3\nPASS,a,word,word\n')
            self.final_receipt('comparison', '201', comparison.iterdir())

    def final_receipt(self, stage, job, files):
        self.write(f'receipts/{stage}.0.0.json', dict(status='succeeded', job_id=job, outputs={
            path.relative_to(self.root).as_posix(): {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in files}))

    def test_paper_difference_is_disclosed_and_published_atomically(self):
        self.final_plan()
        for status, local in ((False, False), (True, False), (False, True), (True, True)):
            self.args.local = local
            with self.subTest(status=status, local=local), contextlib.redirect_stdout(io.StringIO()) as output:
                if status:
                    self.assertEqual(run_all.status(self.args), 0)
                else:
                    self.assertEqual(run_all.wait_and_report(self.args), 2)
                self.assertIn('Completed with paper differences.', output.getvalue())
                self.assertIn('3 (2 identical, 0 within tolerance or normalized, 0 informational, 1 failed)', output.getvalue())
                self.assertIn('1 cell differs outside its class tolerance', output.getvalue())
        self.assertEqual((self.args.workdir/'output/main.pdf').read_bytes(), b'rebuilt')

    def test_exit_status_follows_cells_and_paper_precision(self):
        for failed, verdict, code, message in ((0, 'PASS', 0, 'Completed with a matching paper.'),
                                               (0, 'FAIL', 2, 'Completed with paper differences.'),
                                               (1, 'PASS', 2, 'Completed with paper differences.'),
                                               (3, 'FAIL', 2, 'Completed with paper differences.')):
            with self.subTest(failed=failed, verdict=verdict):
                self.setUp()
                self.final_plan(failed=failed, verdict=verdict)
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(run_all.wait_and_report(self.args), code)
                self.assertIn(message, output.getvalue())
                self.assertNotIn('FAILED', output.getvalue().split('Paper-precision')[0])
                self.assertEqual((self.args.workdir/'output/main.pdf').read_bytes(), b'rebuilt')

    def test_stage_selection_without_comparison_exits_zero(self):
        self.write('receipts/R.0.retry.json', dict(status='succeeded', job_id='100'))
        self.assertEqual(run_all.report_completed(self.args, {}), 0)

    def test_failed_comparison_does_not_publish_stale_outputs(self):
        self.final_plan(comparison_receipt=False)
        run_all.final_outputs(self.root)['pdf'].write_bytes(b'stale')
        self.shim('sacct', '201|FAILED|1:0')
        with self.assertRaisesRegex(SystemExit, 'comparison.0, job 201: FAILED'):
            run_all.wait_and_report(self.args)
        self.assertEqual(run_all.status(self.args), 1)
        self.assertFalse((self.args.workdir/'output/main.pdf').exists())

    def test_comparison_failure_still_publishes_verified_pdf(self):
        self.final_plan(comparison_receipt=False)
        self.shim('sacct', '201|FAILED|1:0')
        with self.assertRaisesRegex(SystemExit, 'comparison.0, job 201: FAILED'):
            run_all.wait_and_report(self.args)
        self.assertEqual((self.args.workdir/'output/main.pdf').read_bytes(), b'rebuilt')

    def test_failed_pdf_does_not_publish_existing_pdf(self):
        self.final_plan(pdf_receipt=False)
        self.shim('sacct', '200|FAILED|1:0')
        with self.assertRaisesRegex(SystemExit, 'PDF.0, job 200: FAILED'):
            run_all.wait_and_report(self.args)
        self.assertEqual(run_all.status(self.args), 1)
        self.assertFalse((self.args.workdir/'output/main.pdf').exists())

    def test_partial_run_does_not_publish_stale_pdf(self):
        self.write('receipts/R.0.retry.json', dict(status='succeeded', job_id='100'))
        self.shim('squeue', '200|fin516-other|RUNNING|node1')
        with mock.patch.object(run_all, 'report') as report:
            run_all.wait_and_report(self.args)
        report.assert_not_called()


if __name__ == '__main__':
    unittest.main()
