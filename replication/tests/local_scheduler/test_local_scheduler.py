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
from unittest import mock

SCHEDULER = Path(__file__).resolve().parents[2] / 'local_scheduler'
sys.path.insert(0, str(SCHEDULER))
import cgroups
import common
import service


class LocalLimits(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.proc = self.root/'proc'
        self.cgroup = self.root/'cgroup'
        for patch in (mock.patch.object(common.sys, 'platform', 'linux'),
                      mock.patch.object(common.os, 'sched_getaffinity', return_value=set(range(8)), create=True),
                      mock.patch.object(common.os, 'sysconf',
                                        side_effect={'SC_PHYS_PAGES': 2**20, 'SC_PAGE_SIZE': 4096}.__getitem__)):
            patch.start()
            self.addCleanup(patch.stop)

    def write(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(text))

    def test_v2_nested_limits_and_physical_minimum(self):
        self.write(self.proc/'self/cgroup', '0::/outer/inner\n')
        self.write(self.cgroup/'memory.max', 8 * 2**30)
        self.write(self.cgroup/'cpu.max', 'max 100000')
        self.assertEqual(common.machine_capacity(self.proc, self.cgroup), (8, 4096))
        self.write(self.cgroup/'outer/memory.max', 2 * 2**30)
        self.write(self.cgroup/'outer/cpu.max', '250000 100000')
        self.write(self.cgroup/'outer/inner/memory.max', 'max')
        self.write(self.cgroup/'outer/inner/cpu.max', '500000 100000')
        cpu, memory = common.machine_limits(self.proc, self.cgroup)
        self.assertEqual(cpu, (2.5, str(self.cgroup/'outer/cpu.max')))
        self.assertEqual(memory, (2 * 2**30, str(self.cgroup/'outer/memory.max')))
        self.assertEqual(common.machine_capacity(self.proc, self.cgroup), (2, 2048))
        self.write(self.cgroup/'outer/inner/cpu.max', '50000 100000')
        self.assertEqual(common.machine_capacity(self.proc, self.cgroup), (1, 2048))

    def test_v1_mount_roots_and_nested_limits(self):
        self.write(self.proc/'self/cgroup', '5:memory:/users/account/job\n4:cpu,cpuacct:/account/job\n')
        mounts = (f'42 23 0:42 /users {self.cgroup}/ram rw - cgroup cgroup rw,memory\n'
                  f'43 23 0:43 / {self.cgroup}/processors rw - cgroup cgroup rw,cpu,cpuacct\n')
        self.write(self.proc/'self/mountinfo', mounts)
        self.write(self.cgroup/'ram/memory.limit_in_bytes', 9223372036854771712)
        self.write(self.cgroup/'ram/account/memory.limit_in_bytes', 2**30)
        self.write(self.cgroup/'ram/account/job/memory.limit_in_bytes', 2 * 2**30)
        for directory, quota in [('account', 350000), ('account/job', -1)]:
            self.write(self.cgroup/f'processors/{directory}/cpu.cfs_quota_us', quota)
            self.write(self.cgroup/f'processors/{directory}/cpu.cfs_period_us', 100000)
        self.assertEqual(common.machine_capacity(self.proc), (3, 1024))

    def test_v1_injectable_hierarchy_root_and_overrides(self):
        self.write(self.proc/'self/cgroup', '5:memory:/team/leaf\n4:cpu,cpuacct:/team/leaf\n')
        self.write(self.cgroup/'memory/team/leaf/memory.limit_in_bytes', 2**30)
        self.write(self.cgroup/'cpu,cpuacct/team/cpu.cfs_quota_us', 100000)
        self.write(self.cgroup/'cpu,cpuacct/team/cpu.cfs_period_us', 100000)
        detected = common.machine_capacity
        state = common.memory_state
        with mock.patch.object(common, 'machine_capacity', side_effect=lambda: detected(self.proc, self.cgroup)), \
                mock.patch.object(common, 'memory_state', side_effect=lambda: state(self.proc, self.cgroup)):
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(common.capacity(), (1, 921))
            with mock.patch.dict(os.environ, FIN516_LOCAL_CPUS='4', FIN516_LOCAL_MEM_GIB='2.5'):
                self.assertEqual(common.capacity(allow_overcommit=True), (4, 2560))
                self.assertEqual(common.capacity(1, 1024), (1, 1024))
                with self.assertRaisesRegex(ValueError, 'CPUs budget 4 exceeds the detected limit 1'):
                    common.capacity()

    def test_requests_above_the_hard_limit_need_the_overcommit_flag(self):
        self.write(self.proc/'self/cgroup', '0::/job\n')
        self.write(self.cgroup/'job/memory.max', 2**30)
        self.write(self.cgroup/'job/cpu.max', '200000 100000')
        detected = common.machine_capacity
        state = common.memory_state
        with mock.patch.object(common, 'machine_capacity', side_effect=lambda: detected(self.proc, self.cgroup)), \
                mock.patch.object(common, 'memory_state', side_effect=lambda: state(self.proc, self.cgroup)), \
                mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(common.capacity(2, 1024), (2, 1024))
            with self.assertRaisesRegex(ValueError, r'memory budget 1025 MiB exceeds the detected limit 1024 MiB.*--allow-overcommit'):
                common.capacity(None, 1025)
            with self.assertRaisesRegex(ValueError, 'CPUs budget 3 exceeds the detected limit 2'):
                common.capacity(3, None)
            self.assertEqual(common.capacity(3, 4096, allow_overcommit=True), (3, 4096))
            os.environ['FIN516_LOCAL_MEM_GIB'] = '8'
            with self.assertRaisesRegex(ValueError, 'exceeds the detected limit'):
                common.capacity()

    def test_budget_is_90_percent_of_remaining_v2_memory(self):
        self.write(self.proc/'self/cgroup', '0::/outer/inner\n')
        self.write(self.cgroup/'outer/memory.max', 2**30)
        self.write(self.cgroup/'outer/memory.current', 2**28)
        self.write(self.cgroup/'outer/inner/memory.max', 'max')
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual((state['limit'], state['current'], state['remaining']), (2**30, 2**28, 3 * 2**28))
        self.assertEqual(state['budget'], 3 * 2**28 * 9 // 10)
        self.assertEqual(state['source'], str(self.cgroup/'outer/memory.max'))

    def test_nested_levels_use_the_smallest_remaining_memory(self):
        self.write(self.proc/'self/cgroup', '0::/outer/inner\n')
        self.write(self.cgroup/'outer/memory.max', 2**31)
        self.write(self.cgroup/'outer/memory.current', 2**30 + 2**29)
        self.write(self.cgroup/'outer/inner/memory.max', 2**30)
        self.write(self.cgroup/'outer/inner/memory.current', 2**28)
        # The outer level has 512 MiB left and the inner level has 768 MiB left.
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual((state['limit'], state['current'], state['remaining']), (2**31, 2**30 + 2**29, 2**29))
        self.assertEqual(state['source'], str(self.cgroup/'outer/memory.max'))
        self.assertEqual(state['budget'], 2**29 * 9 // 10)
        self.write(self.cgroup/'outer/memory.current', 0)
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual((state['limit'], state['current'], state['remaining']), (2**30, 2**28, 3 * 2**28))
        self.assertEqual(state['source'], str(self.cgroup/'outer/inner/memory.max'))
        self.assertEqual(state['budget'], 3 * 2**28 * 9 // 10)

    def test_v1_usage_in_bytes_and_unreadable_usage(self):
        self.write(self.proc/'self/cgroup', '5:memory:/job\n')
        self.write(self.cgroup/'memory/job/memory.limit_in_bytes', 2**30)
        self.write(self.cgroup/'memory/job/memory.usage_in_bytes', 2**29)
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual((state['limit'], state['current'], state['budget']), (2**30, 2**29, 2**29 * 9 // 10))
        self.write(self.cgroup/'memory/job/memory.usage_in_bytes', 'not a number')
        self.assertIsNone(cgroups.current_usage(self.cgroup/'memory/job/memory.limit_in_bytes'))
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual((state['remaining'], state['current']), (2**30, 0))  # no meminfo: the host estimate is all of RAM, capped by the limit

    def test_unreadable_or_malformed_usage_is_never_zero(self):
        self.write(self.proc/'self/cgroup', '0::/job\n')
        self.write(self.cgroup/'job/memory.max', 2**31)
        self.write(self.proc/'meminfo', 'MemTotal: 4194304 kB\nMemAvailable: 524288 kB\n')  # 512 MiB available
        limit_file = self.cgroup/'job/memory.max'
        self.assertIsNone(cgroups.current_usage(limit_file))  # memory.current is missing
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual(state['remaining'], 2**29)
        self.assertEqual(state['budget'], 2**29 * 9 // 10)
        for text in ('max', '', 'not a number', '12abc'):
            self.write(self.cgroup/'job/memory.current', text)
            self.assertIsNone(cgroups.current_usage(limit_file), text)
            self.assertEqual(common.memory_state(self.proc, self.cgroup)['remaining'], 2**29, text)
        self.write(self.cgroup/'job/memory.current', 2**30)
        self.assertEqual(cgroups.current_usage(limit_file), 2**30)
        # With a readable usage of 1 GiB and 512 MiB available on the host, the host value is smaller.
        self.assertEqual(common.memory_state(self.proc, self.cgroup)['remaining'], 2**29)

    def test_unknown_usage_with_ample_host_memory_is_capped_by_the_limit(self):
        self.write(self.proc/'self/cgroup', '0::/job\n')
        self.write(self.cgroup/'job/memory.max', 2**30)
        self.write(self.cgroup/'job/memory.current', 'garbage')
        self.write(self.proc/'meminfo', 'MemTotal: 4194304 kB\nMemAvailable: 3145728 kB\n')
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual(state['remaining'], 2**30)
        self.assertEqual(state['budget'], 2**30 * 9 // 10)

    def test_nested_level_with_unknown_usage_does_not_hide_a_known_level(self):
        self.write(self.proc/'self/cgroup', '0::/outer/inner\n')
        self.write(self.cgroup/'outer/memory.max', 2**31)
        self.write(self.cgroup/'outer/memory.current', 2**31 - 2**27)  # 128 MiB left
        self.write(self.cgroup/'outer/inner/memory.max', 2**30)
        self.write(self.proc/'meminfo', 'MemTotal: 4194304 kB\nMemAvailable: 3145728 kB\n')
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual(state['remaining'], 2**27)
        self.assertEqual(state['source'], str(self.cgroup/'outer/memory.max'))

    def test_host_memory_available_below_the_cgroup_remaining_sets_the_budget(self):
        self.write(self.proc/'self/cgroup', '0::/job\n')
        self.write(self.cgroup/'job/memory.max', 2**31)
        self.write(self.cgroup/'job/memory.current', 2**28)  # 1.75 GiB left
        self.write(self.proc/'meminfo', 'MemTotal: 4194304 kB\nMemAvailable: 1048576 kB\n')  # 1 GiB available
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual(state['remaining'], 2**30)
        self.assertEqual(state['budget'], 2**30 * 9 // 10)

    def test_request_between_remaining_and_limit_warns_and_continues(self):
        import contextlib, io
        self.write(self.proc/'self/cgroup', '0::/job\n')
        self.write(self.cgroup/'job/memory.max', 2**31)
        self.write(self.cgroup/'job/memory.current', 2**30)  # 1 GiB left, 2 GiB limit
        self.write(self.cgroup/'job/cpu.max', 'max 100000')
        detected, state = common.machine_capacity, common.memory_state
        with mock.patch.object(common, 'machine_capacity', side_effect=lambda: detected(self.proc, self.cgroup)), \
                mock.patch.object(common, 'memory_state', side_effect=lambda: state(self.proc, self.cgroup)), \
                mock.patch.dict(os.environ, {}, clear=True):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(common.capacity(1, 1024), (1, 1024))
            self.assertEqual(err.getvalue(), '')  # equal to the remaining memory: no warning
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(common.capacity(1, 1536), (1, 1536))
            lines = err.getvalue().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn('1536 MiB', lines[0]); self.assertIn('1024 MiB', lines[0])
            os.environ['FIN516_LOCAL_MEM_GIB'] = '1.5'
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(common.capacity(1), (1, 1536))
            self.assertEqual(len(err.getvalue().splitlines()), 1)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaisesRegex(ValueError, '--allow-overcommit'):
                    common.capacity(1, 4096)
            self.assertEqual(err.getvalue(), '')
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(common.capacity(1, 4096, allow_overcommit=True), (1, 4096))
            self.assertEqual(err.getvalue(), '')  # above the hard limit: the overcommit path stays quiet

    def test_without_a_limit_the_budget_follows_available_physical_memory(self):
        self.write(self.proc/'self/cgroup', '0::/job\n')
        self.write(self.cgroup/'job/memory.max', 'max')
        self.write(self.proc/'meminfo', 'MemTotal: 4194304 kB\nMemAvailable: 1048576 kB\n')
        state = common.memory_state(self.proc, self.cgroup)
        self.assertEqual((state['limit'], state['source'], state['current']), (4 * 2**30, 'physical RAM', 3 * 2**30))
        self.assertEqual(state['budget'], 2**30 * 9 // 10)
        (self.proc/'meminfo').unlink()
        self.assertEqual(common.memory_state(self.proc, self.cgroup)['budget'], 4 * 2**30 * 9 // 10)

    def test_description_shows_limit_usage_and_budget(self):
        self.write(self.proc/'self/cgroup', '0::/job\n')
        self.write(self.cgroup/'job/memory.max', 2**31)
        self.write(self.cgroup/'job/memory.current', 2**30)
        text = common.machine_description(self.proc, self.cgroup)
        self.assertIn('memory limit 2.00 GiB', text)
        self.assertIn('in use 1.00 GiB', text)
        self.assertIn('default budget 0.90 GiB', text)

    def test_fake_proc_warns_once_and_can_enforce(self):
        def process(pid, parent, group, pages):
            stat = ['S', str(parent), str(group), *(['0'] * 18), str(pages)]
            self.write(self.proc/f'{pid}/stat', f'{pid} (command (with parentheses)) ' + ' '.join(stat))

        process(10, 1, 10, 9000)  # Worker RSS is excluded.
        process(11, 10, 10, 2048)
        process(12, 11, 12, 2048)  # Descendants can start a new process group.
        process(13, 1, 13, 9000)
        self.assertEqual(service.task_rss(service.process_snapshot(self.proc), 10), 16384)
        for enforce in (False, True):
            state = self.root/f'state-{enforce}'
            state.mkdir()
            with mock.patch.dict(os.environ, FIN516_LOCAL_ENFORCE_MEMORY=str(int(enforce))):
                scheduler = service.Scheduler(state, 2, 128, proc_root=self.proc)
            job = dict(id=1, name='sample', memory=10, cwd=str(state), output='task.log')
            task = dict(id=1, index=None)
            child = mock.Mock(pid=10)
            child.poll.return_value = None
            scheduler.running[1] = job, task, child, 100
            with mock.patch.object(scheduler, 'interrupt') as interrupt, mock.patch('sys.stderr') as log:
                scheduler.check_memory(10)
                scheduler.check_memory(12)
                line = (state/'task.log').read_text().strip()
                self.assertIn('sample (1) exceeded requested memory (requested 10 MiB, observed 16.0 MiB RSS)', line)
                self.assertEqual(line.count('WARNING'), 1)
                self.assertEqual(sum(line in str(call) for call in log.write.call_args_list), 1)
                if enforce:
                    interrupt.assert_called_once_with(1, 'FAILED', 'exceeded requested memory', 16384)
                else:
                    interrupt.assert_not_called()


class LocalScheduler(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.state = self.root / 'run/.local-scheduler'
        self.env = dict(os.environ, FIN516_LOCAL_STATE=str(self.state),
                        PATH=str(SCHEDULER / 'bin') + os.pathsep + os.environ['PATH'],
                        FIN516_LOCAL_CPUS='2', FIN516_LOCAL_MEM_GIB='2', FIN516_LOCAL_ENFORCE_MEMORY='0',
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
        self.assertIn('Detected limits:', info)
        self.assertIn('Local budget   : 2 CPUs, 2.00 GiB RAM. Memory enforcement: off.', info)
        subprocess.run([*command, '--stop'], env=env, check=True, capture_output=True)
        self.daemon.wait(timeout=10)
        self.wait_state(active, 'CANCELLED')
        self.wait_state(pending, 'PENDING')
        self.start()
        self.wait_state(pending, 'COMPLETED')

    def test_memory_enforcement_is_reported_as_a_task_failure(self):
        self.cleanup_daemon()
        self.env['FIN516_LOCAL_ENFORCE_MEMORY'] = '1'
        self.start()
        job = self.submit('sleep 5; touch survived', '--mem=1M', '-J', 'session-memory')
        self.wait_state(job, 'FAILED')
        self.assertEqual(self.accounting(job, 'State,Reason'), ['FAILED|exceeded requested memory'])
        self.assertIn('exceeded requested memory', (self.root/f'slurm-{job}.out').read_text())
        self.assertFalse((self.root/'survived').exists())


if __name__ == '__main__':
    unittest.main()
