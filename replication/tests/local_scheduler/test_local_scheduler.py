"""Exercise the local scheduler through its executable commands."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

SCHEDULER = Path(__file__).resolve().parents[2] / 'local_scheduler'


class LocalScheduler(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.state = self.root / 'run/.local-scheduler'
        self.env = dict(os.environ, FIN516_LOCAL_STATE=str(self.state),
                        PATH=str(SCHEDULER / 'bin') + os.pathsep + os.environ['PATH'],
                        FIN516_LOCAL_CPUS='2', FIN516_LOCAL_MEM_GIB='2',
                        SAMPLE='copied', SLURM_ARRAY_TASK_ID='999')
        for name in ('sbatch', 'squeue', 'sacct', 'scancel', 'sinfo', 'scontrol'):
            self.assertTrue((SCHEDULER / 'bin' / name).is_file(), f'Missing local shim: {name}')
        self.addCleanup(self.cleanup_daemon)
        self.start()

    def start(self):
        self.daemon = subprocess.Popen(
            [sys.executable, str(SCHEDULER / 'service.py'), str(self.state)],
            cwd=self.root, env=self.env, stdout=subprocess.DEVNULL)
        self.wait_for(lambda: self.command('sinfo', '-h', '-o', '%P', check=False).stdout)

    def cleanup_daemon(self):
        if self.daemon.poll() is None:
            self.daemon.terminate()
        self.daemon.wait(timeout=10)

    def command(self, *args, check=True):
        command = [str(SCHEDULER / 'bin' / args[0]), *args[1:]]
        return subprocess.run(command, check=check, env=self.env, cwd=self.root,
                              capture_output=True, text=True, timeout=10)

    def wait_for(self, condition):
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            if result := condition():
                return result
            time.sleep(.04)
        self.fail('Scheduler condition did not become true')

    def submit(self, script='true', *options):
        return self.command('sbatch', '--parsable', *options, '--wrap', script).stdout.strip()

    def accounting(self, job, fields='JobID,State,ExitCode', *options):
        return self.command('sacct', '-X', '-n', '-P', '-j', job, '-o', fields,
                            *options).stdout.splitlines()

    def state_is(self, job, expected):
        return self.accounting(job, 'State') == [expected]

    def wait_state(self, job, expected):
        self.wait_for(lambda: self.state_is(job, expected))

    def release(self):
        (self.root / 'release').touch()

    def test_array_throttle_and_formats(self):
        job = self.submit('while ! test -e release; do sleep .03; done',
                          '--array=0-2%1', '--job-name=array')
        self.wait_for(lambda: self.accounting(job, 'State') == ['RUNNING', 'PENDING', 'PENDING'])
        self.assertEqual(self.command('squeue', '-h', '-j', job, '-o', '%i|%j|%T|%R').stdout.splitlines(),
                         [f'{job}_0|array|RUNNING|local',
                          f'{job}_1|array|PENDING|JobArrayTaskLimit',
                          f'{job}_2|array|PENDING|JobArrayTaskLimit'])
        self.assertIn('ArrayTaskThrottle=1',
                      self.command('scontrol', '--oneliner', 'show', 'job', job).stdout)
        self.assertEqual(self.command('sinfo', '-h', '-o', '%P|%C').stdout.strip(), 'local*|1/1/0/2')
        self.release()
        self.wait_for(lambda: self.accounting(job) == [f'{job}_{i}|COMPLETED|0:0' for i in range(3)])
        self.assertEqual(self.command('squeue', '-h', '-j', job, '-o', '%T').stdout, '')
        fields = 'JobID%64,JobName,State%32,ExitCode,Elapsed,AllocCPUS,MaxRSS'
        for index, row in enumerate(self.accounting(job, fields)):
            self.assertRegex(row, rf'^{job}_{index}[|]array[|]COMPLETED[|]0:0[|]00:00:[0-9][0-9][|]1[|][0-9]+K$')

    def test_afterok_graph_and_impossible_dependencies(self):
        raw = self.submit('while ! test -e release; do sleep .03; done', '--array=0-1%1')
        features = self.submit('true', f'--dependency=afterok:{raw}', '--array=0-1%2',
                               '--kill-on-invalid-dep=yes')
        join = self.submit('true', f'--dependency=afterok:{features}:{raw}', '--kill-on-invalid-dep=yes')
        self.wait_state(join, 'PENDING')
        self.assertEqual(self.command('squeue', '-h', '-j', join, '-o', '%E').stdout.strip(),
                         f'afterok:{features}:{raw}')
        self.release()
        self.wait_state(join, 'COMPLETED')
        failed = self.submit('exit 23')
        cancel = self.submit('touch should-not-run', f'--dependency=afterok:{failed}', '--kill-on-invalid-dep=yes')
        held = self.submit('touch should-not-run', f'--dependency=afterok:{failed}', '--kill-on-invalid-dep=no')
        self.wait_for(lambda: self.accounting(failed) == [f'{failed}|FAILED|23:0'])
        self.wait_state(cancel, 'CANCELLED')
        self.wait_for(lambda: 'DependencyNeverSatisfied' in
                      self.command('squeue', '-h', '-j', held, '-o', '%A|%r').stdout)
        self.assertFalse((self.root / 'should-not-run').exists())

    def test_cancel_by_name_and_array_task_id(self):
        job = self.submit('sleep 60', '--array=0,3-5:2%1', '-J', 'cancel-me')
        self.wait_state(f'{job}_0', 'RUNNING')
        self.command('scancel', f'{job}_0')
        self.wait_state(f'{job}_0', 'CANCELLED')
        self.command('scancel', '--name=cancel-me')
        self.wait_for(lambda: self.accounting(job, 'State') == ['CANCELLED'] * 3)

    def test_timeout_kills_process_group(self):
        job = self.submit('sleep 2 && touch survived', '-t', '00:00:01')
        self.wait_state(job, 'TIMEOUT')
        time.sleep(1.2)
        self.assertFalse((self.root / 'survived').exists())

    def test_cpu_and_memory_accounting(self):
        blocker = self.submit('while ! test -e release; do sleep .03; done', '-c', '1', '--mem=1400M')
        self.wait_state(blocker, 'RUNNING')
        cpu = self.submit('true', '--cpus-per-task=2', '--mem=100M')
        mem = self.submit('true', '--mem=1G')
        fits = self.submit('true', '--mem=100M')
        self.wait_state(fits, 'COMPLETED')
        for job in (cpu, mem):
            self.wait_state(job, 'PENDING')
            self.assertEqual(self.command('squeue', '-h', '-j', job, '-o', '%R').stdout.strip(), 'Resources')
        for option in ('--cpus-per-task=3', '--mem=3G'):
            job = self.submit('touch should-not-run', option, '-e', 'too-large-%j.err')
            self.wait_state(job, 'FAILED')
            self.assertIn('local capacity', (self.root / f'too-large-{job}.err').read_text())
        self.release()
        for job in (blocker, cpu, mem):
            self.wait_state(job, 'COMPLETED')

    def test_restart_preserves_completed_and_pending(self):
        done = self.submit('true')
        self.wait_state(done, 'COMPLETED')
        active = self.submit('touch active; sleep 3; touch orphan', '-c', '2')
        self.wait_for((self.root / 'active').is_file)
        pending = self.submit('true')
        child = self.submit('true', f'--dependency=afterok:{active}', '--kill-on-invalid-dep=yes')
        self.wait_state(pending, 'PENDING')
        os.kill(self.daemon.pid, signal.SIGKILL)
        self.daemon.wait(timeout=10)
        self.start()
        self.wait_state(active, 'FAILED')
        self.wait_state(child, 'CANCELLED')
        self.wait_state(pending, 'COMPLETED')
        self.wait_state(done, 'COMPLETED')
        self.assertGreater(int(self.submit()), int(child))
        time.sleep(3)
        self.assertFalse((self.root / 'orphan').exists())

    def test_script_directives_and_environment(self):
        script = self.root / 'task.bash'
        script.write_text(
            '#!/bin/bash\n#SBATCH -c 1\n#SBATCH --mem=300M\n#SBATCH --time=1\n'
            'test -d "$SLURM_TMPDIR" && touch "$SLURM_TMPDIR/scratch" || exit 9\n'
            'printf "%s\\n" "$SLURM_JOB_ID|$SLURM_ARRAY_JOB_ID|$SLURM_ARRAY_TASK_ID|'
            '$SLURM_CPUS_PER_TASK|$SLURM_MEM_PER_NODE|$SLURM_SUBMIT_DIR|$SAMPLE|$1"\n'
            'printf "stderr\\n" >&2\n')
        job = self.command('sbatch', '--parsable', '-J', 'env', '--array=2,5%1', '-c', '2',
                           '-o', '%x-%A_%a-%j.out', '-e', '%A_%a.err', '--export=ALL,SAMPLE=explicit',
                           str(script), 'script argument').stdout.strip()
        self.wait_for(lambda: self.accounting(job, 'State') == ['COMPLETED'] * 2)
        for index in (2, 5):
            output, = self.root.glob(f'env-{job}_{index}-*.out')
            jid = output.stem.split('-')[-1]
            self.assertEqual(output.read_text().strip(),
                             f'{jid}|{job}|{index}|2|300|{self.root}|explicit|script argument')
            self.assertEqual((self.root / f'{job}_{index}.err').read_text(), 'stderr\n')
        isolated = self.submit('echo "${SAMPLE:-unset}:${SLURM_ARRAY_TASK_ID:-unset}"',
                               '--export=NONE', '-o', 'clean-%j.out')
        self.wait_state(isolated, 'COMPLETED')
        self.assertEqual((self.root / f'clean-{isolated}.out').read_text(), 'unset:unset\n')

    def test_run_all_status_and_clean_stop(self):
        done = self.submit()
        self.wait_state(done, 'COMPLETED')
        active = self.submit('sleep 60', '-c', '2')
        self.wait_state(active, 'RUNNING')
        pending = self.submit()
        command = ['bash', str(SCHEDULER.parent / 'run_all.sh'), '--workdir', str(self.root), '--local',
                   '--run-root', str(self.state.parent), '--raw-root', str(self.root / 'raw')]
        env = dict(self.env, FIN516_PYTHON=sys.executable)
        info = subprocess.check_output([*command, '--status'], text=True, env=env)
        self.assertIn('1 queued, 1 running, 1 done', info)
        subprocess.run([*command, '--stop'], env=env, check=True, capture_output=True)
        self.daemon.wait(timeout=10)
        self.wait_state(active, 'CANCELLED')
        self.wait_state(pending, 'PENDING')
        self.start()
        self.wait_state(pending, 'COMPLETED')


if __name__ == '__main__':
    unittest.main()
