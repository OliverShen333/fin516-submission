#!/usr/bin/env python3
"""Run and account for jobs submitted to the local scheduler."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import time

from common import (ACTIVE, capacity, enforce_memory, load_jobs, machine_description,
                    matches, output_path, task_label, write_json)


def process_snapshot(proc_root):
    """Map PID to parent, process group and RSS in KiB."""
    processes = {}
    page_kib = os.sysconf('SC_PAGE_SIZE') // 1024
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return processes
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
            processes[int(entry.name)] = int(fields[1]), int(fields[2]), int(fields[21]) * page_kib
        except (OSError, IndexError, ValueError):
            continue
    return processes


def task_rss(processes, pid):
    children = {}
    group = {pid}
    for child, (parent, process_group, _) in processes.items():
        children.setdefault(parent, []).append(child)
        if process_group == pid:
            group.add(child)
    pending = list(group)
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in group:
                group.add(child)
                pending.append(child)
    # Exclude the scheduler worker itself from the task's memory use.
    group.remove(pid)
    return sum(processes[child][2] for child in group)


def finish(task, state, reason, code=0, sig=0, rss=None):
    task.update(state=state, reason=reason, exit_code=f'{code}:{sig}', ended=time.time(), rss=rss)


def job_view(job):
    # Keep the submitted environment and script private to the daemon.
    return {key: job[key] for key in ('id', 'name', 'partition', 'user', 'tasks',
                                      'dependencies', 'cpus', 'throttle')}


class Scheduler:
    def __init__(self, state, cpus, memory, proc_root=Path('/proc')):
        self.state = state
        self.cpus = cpus
        self.memory = memory
        self.jobs = load_jobs(state)
        self.next_id = 1 + max((task['id'] for job in self.jobs.values() for task in job['tasks']), default=0)
        self.running = {}
        self.proc_root = proc_root
        self.enforce_memory = enforce_memory()
        self.detected = machine_description()
        self.next_sample = 0
        self.memory_warnings = set()
        self.temporary = state / 'tmp'
        self.temporary.mkdir(exist_ok=True)
        self.stopping = False
        for job in self.jobs.values():
            interrupted = [task for task in job['tasks'] if task['state'] == 'RUNNING']
            for task in interrupted:
                shutil.rmtree(self.temporary / str(task['id']), ignore_errors=True)
                finish(task, 'FAILED', 'DaemonInterrupted', 1)
            if interrupted:
                self.save(job)

    def save(self, job):
        write_json(self.state / f"{job['id']}.json", job)

    def submit(self, spec):
        indices = spec.pop('indices')
        shell_script = spec.pop('script')
        for dependency in spec['dependencies']:
            parent = self.jobs.get(int(dependency.split('_', 1)[0]))
            if parent is None or not any(matches(parent, task, {dependency}) for task in parent['tasks']):
                raise ValueError(f'Batch job submission failed: Job dependency problem ({dependency})')

        number = self.next_id
        tasks = [dict(id=number + offset, index=index, state='PENDING', reason='Priority',
                      started=None, ended=None, exit_code='0:0', rss=None)
                 for offset, index in enumerate(indices)]
        job = dict(spec, id=number, tasks=tasks)
        if shell_script is not None:
            script = self.state / f'{number}.script'
            script.write_text(shell_script)
            script.chmod(0o700)
            job['command'].insert(0, str(script))
            if not shell_script.startswith('#!'):
                job['command'].insert(0, '/bin/bash')

        if job['cpus'] > self.cpus or job['memory'] > self.memory:
            message = (f"Job {number} requests {job['cpus']} CPUs and {job['memory']} MiB, "
                       f"which exceeds local capacity ({self.cpus} CPUs and {self.memory} MiB).")
            # Also return the diagnostic in the submit command's stderr.
            for task in tasks:
                finish(task, 'FAILED', 'Resources', 1)
                try:
                    with output_path(job, task, 'error').open('a') as stream:
                        print(message, file=stream)
                except OSError as exc:
                    print(f'{message} {exc}', file=sys.stderr)
        else:
            message = ''
        self.save(job)
        self.jobs[number] = job
        self.next_id += len(tasks)
        return number, message

    def unresolved(self, job):
        waiting = []
        for dependency in job['dependencies']:
            parent = self.jobs[int(dependency.split('_', 1)[0])]
            states = {task['state'] for task in parent['tasks'] if matches(parent, task, {dependency})}
            if states - ACTIVE - {'COMPLETED'}:
                return None
            if states & ACTIVE:
                waiting.append(dependency)
        return waiting

    def launch(self, job, task):
        worker = Path(__file__).with_name('worker.py')
        temporary = self.temporary / str(task['id'])
        try:
            temporary.mkdir()
            process = subprocess.Popen([sys.executable, '-B', str(worker)],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       start_new_session=True)
        except OSError as exc:
            print(f"Could not start job {task_label(job, task)}: {exc}", file=sys.stderr)
            finish(task, 'FAILED', 'LaunchFailed', 1)
            self.save(job)
            shutil.rmtree(temporary, ignore_errors=True)
            return False
        task.update(state='RUNNING', reason='local', started=time.time())
        self.running[task['id']] = job, task, process, time.monotonic() + job['seconds']
        self.save(job)
        try:
            payload = dict(job, host=socket.gethostname(), tmpdir=str(temporary))
            process.stdin.write(json.dumps([payload, task]).encode() + b'\n')
            process.stdin.flush()
        except BrokenPipeError:
            self.interrupt(task['id'], 'FAILED', 'LaunchFailed')
            return False
        return True

    def collect(self, identifier, state=None, reason=None, rss=None):
        job, task, process, _ = self.running.pop(identifier)
        self.memory_warnings.discard(identifier)
        raw = process.stdout.read()
        process.stdout.close()
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        if state is None:
            code, rss = json.loads(raw) if raw else (process.returncode or 1, None)
            state = 'COMPLETED' if code == 0 else 'FAILED'
            finish(task, state, 'None' if code == 0 else 'NonZeroExitCode',
                   max(0, code), max(0, -code), rss)
        else:
            finish(task, state, reason, sig=signal.SIGKILL, rss=rss)
        self.save(job)
        shutil.rmtree(self.temporary / str(identifier), ignore_errors=True)

    def interrupt(self, identifier, state, reason, rss=None):
        _, _, process, _ = self.running[identifier]
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        self.collect(identifier, state, reason, rss)

    def check_memory(self, now):
        if not self.running or now < self.next_sample:
            return
        self.next_sample = now + 1
        processes = process_snapshot(self.proc_root)
        for identifier, (job, task, process, _) in list(self.running.items()):
            if identifier in self.memory_warnings:
                continue
            rss = task_rss(processes, process.pid)
            requested = job['memory']
            if rss * 4 <= requested * 1024 * 5 or process.poll() is not None:
                continue
            self.memory_warnings.add(identifier)
            message = (f"WARNING: {job['name']} ({task_label(job, task)}) exceeded requested memory "
                       f"(requested {requested} MiB, observed {rss / 1024:.1f} MiB RSS).")
            print(message, file=sys.stderr, flush=True)
            try:
                with output_path(job, task, 'output').open('a') as stream:
                    print(message, file=stream)
            except OSError as exc:
                print(f'Local scheduler could not write task log: {exc}', file=sys.stderr, flush=True)
            if self.enforce_memory:
                self.interrupt(identifier, 'FAILED', 'exceeded requested memory', rss)

    def update(self, launch=True):
        now = time.monotonic()
        for identifier, (_, _, process, deadline) in list(self.running.items()):
            if process.poll() is not None:
                self.collect(identifier)
            elif now >= deadline:
                self.interrupt(identifier, 'TIMEOUT', 'TimeLimit')
        self.check_memory(now)
        free_cpus = self.cpus - sum(job['cpus'] for job, *_ in self.running.values())
        free_memory = self.memory - sum(job['memory'] for job, *_ in self.running.values())
        for job in self.jobs.values():
            pending = [task for task in job['tasks'] if task['state'] == 'PENDING']
            if not pending:
                continue
            waiting = self.unresolved(job)
            active = sum(task['state'] == 'RUNNING' for task in job['tasks'])
            changed = False
            for task in pending:
                if job['cpus'] > self.cpus or job['memory'] > self.memory:
                    finish(task, 'FAILED', 'Resources', 1)
                    changed = True
                    continue
                if waiting is None and job['kill_invalid']:
                    finish(task, 'CANCELLED', 'DependencyNeverSatisfied')
                    changed = True
                    continue
                changed |= task.get('waiting') != waiting
                task['waiting'] = waiting
                if waiting is None:
                    reason = 'DependencyNeverSatisfied'
                elif waiting:
                    reason = 'Dependency'
                elif active >= job['throttle']:
                    reason = 'JobArrayTaskLimit'
                elif job['cpus'] > free_cpus or job['memory'] > free_memory:
                    reason = 'Resources'
                elif launch:
                    if self.launch(job, task):
                        active += 1
                        free_cpus -= job['cpus']
                        free_memory -= job['memory']
                    continue
                else:
                    reason = 'Priority'
                changed |= task['reason'] != reason
                task['reason'] = reason
            if changed:
                self.save(job)

    def cancel(self, ids, name):
        ids = set(ids)
        for job in self.jobs.values():
            if name and job['name'] != name:
                continue
            changed = False
            for task in job['tasks']:
                if not matches(job, task, ids) or task['state'] not in ACTIVE:
                    continue
                if task['state'] == 'RUNNING':
                    self.interrupt(task['id'], 'CANCELLED', 'Cancelled')
                else:
                    finish(task, 'CANCELLED', 'Cancelled')
                    changed = True
            if changed:
                self.save(job)

    def respond(self, values):
        op = values['op']
        if op == 'submit':
            return self.submit(values['spec'])
        if op == 'jobs':
            ids = set(values['ids'])
            return [job_view(job) for job in self.jobs.values()
                    if (not values['user'] or job['user'] == values['user'])
                    and any(matches(job, task, ids) and (not values['active_only'] or task['state'] in ACTIVE)
                            for task in job['tasks'])]
        if op == 'cancel':
            self.cancel(values['ids'], values['name'])
        elif op == 'info':
            return dict(capacity=[self.cpus, self.memory],
                        detected=self.detected, enforce_memory=self.enforce_memory,
                        used_cpus=sum(job['cpus'] for job, *_ in self.running.values()))
        elif op == 'stop':
            self.stopping = True
        else:
            raise ValueError(f'Unsupported scheduler operation: {op}')
        return None

    def close(self):
        for identifier in list(self.running):
            self.interrupt(identifier, 'CANCELLED', 'DaemonStopped')
        self.update(launch=False)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(5)
        try:
            line = self.rfile.readline()
            if not line:
                return
            try:
                response = {'value': self.server.scheduler.respond(json.loads(line))}
            except (KeyError, ValueError) as exc:
                response = {'error': str(exc)}
            self.wfile.write(json.dumps(response).encode() + b'\n')
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass


def serve(state, cpus, memory):
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (state / 'daemon.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        scheduler = Scheduler(state, cpus, memory)
        print(f'Local scheduler detected {scheduler.detected}', flush=True)
        print(f'Local scheduler budget: {cpus} CPUs, {memory / 1024:.2f} GiB RAM. '
              f'Memory enforcement: {"on" if scheduler.enforce_memory else "off"}.', flush=True)

        def stop(signum, frame):
            scheduler.stopping = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        # The private node-local socket keeps its pathname short regardless of the run root.
        with tempfile.TemporaryDirectory(prefix='fin516-local-', dir='/tmp') as directory:
            address = str(Path(directory) / 'scheduler.sock')
            with socketserver.UnixStreamServer(address, Handler) as server:
                server.timeout = .10
                server.scheduler = scheduler
                endpoint = state / 'endpoint.json'
                write_json(endpoint, dict(host=socket.gethostname(), socket=address, pid=os.getpid()))
                try:
                    while not scheduler.stopping:
                        scheduler.update()
                        server.handle_request()
                finally:
                    endpoint.unlink(missing_ok=True)
                    scheduler.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('state', type=Path)
    parser.add_argument('--cpus', type=int)
    parser.add_argument('--memory', type=int)
    args = parser.parse_args()
    serve(args.state, *capacity(args.cpus, args.memory, allow_overcommit=True))
