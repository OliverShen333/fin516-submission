#!/usr/bin/env python3
"""Raise Slurm array throttles for the current user's FIN516 jobs."""
import argparse
from dataclasses import dataclass, field
import fcntl
import json
import logging
import os
from pathlib import Path
import pwd
import re
import subprocess
import time


STAGES = """
init environment R D DA funding E_features E_catalogue E_outcomes F H4 H8
H9 C H13 H16 H17 G H18 M GM FE T O Q1 replacement S1 MD O_post
O_descriptive Q2 DS S2 cumret claims L A PDF comparison prune
""".split()
STAGE_PRIORITY = {name: index for index, name in enumerate(STAGES)}
JOB_NAME = re.compile(r"fin516-([A-Za-z0-9_]+)\.(\d+)")
ARRAY_ID = re.compile(r"(\d+)_(?:\[([^\]]+)\]|(\d+))")
ALLOCATION_STATES = {
    "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "STOPPED",
    "RESIZING", "SIGNALING", "STAGE_OUT",
}
BLOCKED_REASONS = {"Dependency", "DependencyNeverSatisfied", "JobHeldUser", "JobHeldAdmin"}
LOG = logging.getLogger("fin516.rebalance")


@dataclass
class Array:
    job_id: str
    name: str
    partition: str
    running: int = 0
    ready: int = 0
    cpus: int = 0
    limits: set = field(default_factory=set)

    @property
    def existing_slots(self):
        # A missing or inconsistent %N is ambiguous. Budget the ready tasks
        # as unrestricted and skip changes to the array until the next sample.
        if len(self.limits) != 1 or None in self.limits:
            return self.ready
        return min(self.ready, max(0, next(iter(self.limits)) - self.running))

    @property
    def priority(self):
        stage, group = JOB_NAME.fullmatch(self.name).groups()
        return STAGE_PRIORITY.get(stage, len(STAGES)), stage, int(group), int(self.job_id)


def command(*args):
    env = dict(os.environ, SLURM_BITSTR_LEN="0")
    return subprocess.run(args, text=True, capture_output=True, check=True,
                          timeout=20, env=env).stdout


def pending_spec(spec):
    indices, percent, throttle = spec.partition("%")
    count = 0
    for span in indices.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+)(?::([1-9]\d*))?)?", span)
        if not match:
            raise ValueError(f"Invalid array task range {span!r}")
        first, last, stride = match.groups()
        first, last, stride = int(first), int(last or first), int(stride or 1)
        if last < first:
            raise ValueError(f"Invalid array task range {span!r}")
        count += (last - first) // stride + 1
    return count, int(throttle) if percent else None


def queue_snapshot(user):
    arrays = {}
    running_jobs = running_cpus = 0
    output = command("squeue", "--noheader", "--all", "--user", user, "--states=all",
                     "--format=%i|%T|%C|%j|%P|%r")
    for line in output.splitlines():
        job, state, cpus, name, partition, reason = map(str.strip, line.split("|", 5))
        active = state in ALLOCATION_STATES
        if active:
            running_jobs += 1
            running_cpus += int(cpus)
        if not JOB_NAME.fullmatch(name) or not (active or state == "PENDING"):
            continue
        match = ARRAY_ID.fullmatch(job)
        if not match:
            continue
        job_id, spec, task = match.groups()
        array = arrays.setdefault(job_id, Array(job_id, name, partition))
        if active:
            array.running += 1
            continue
        count, throttle = pending_spec(spec or task)
        array.ready += count if reason not in BLOCKED_REASONS else 0
        array.cpus = max(array.cpus, int(cpus))
        if spec is not None:
            array.limits.add(throttle)
    return running_jobs, running_cpus, arrays


def idle_snapshot():
    idle = {}
    output = command("sinfo", "--noheader", "--format=%P|%C")
    for line in output.splitlines():
        partition, cpus = line.split("|")
        _, available, _, _ = map(int, cpus.split("/"))
        idle[partition.strip().rstrip("*")] = available
    return idle


def current_throttles(array):
    output = command("scontrol", "--oneliner", "show", "job", array.job_id)
    limits = set()
    for line in output.splitlines():
        fields = line.split()
        if f"ArrayJobId={array.job_id}" not in fields or f"JobName={array.name}" not in fields:
            continue
        match = re.search(r"\bArrayTaskThrottle=([1-9]\d*)\b", line)
        if match:
            limits.add(int(match[1]))
    return limits


def plan_updates(arrays, running_jobs, running_cpus, idle, args, selected=None):
    jobs = args.max_jobs - args.reserve_jobs - running_jobs
    cpus = args.max_cpus - running_cpus
    partition_cpus = {key: value - args.min_idle_cores for key, value in idle.items()}
    candidates = []
    limits = {}
    for array in sorted(arrays.values(), key=lambda array: array.priority):
        if not array.ready:
            continue
        slots = array.existing_slots
        jobs -= slots
        cpus -= slots * array.cpus
        for partition in array.partition.split(","):
            if partition in partition_cpus:
                partition_cpus[partition] -= slots * array.cpus
        if (len(array.limits) == 1 and None not in array.limits and array.cpus > 0
                and array.partition in partition_cpus
                and (selected is None or selected.get(array.job_id) == array.name)):
            candidates.append(array)
            limits[array.job_id] = next(iter(array.limits))

    # Give each eligible array one slot per pass, with earlier stages winning
    # ties. Spend both budgets for every slot, including mixed CPU demands.
    while jobs > 0 and candidates:
        next_pass = []
        for array in candidates:
            current = limits[array.job_id]
            target = max(current, array.running) + 1
            ceiling = array.running + array.ready
            if args.max_per_array is not None:
                ceiling = min(ceiling, args.max_per_array)
            if (target > ceiling or jobs <= 0 or array.cpus > cpus
                    or array.cpus > partition_cpus[array.partition]):
                continue
            limits[array.job_id] = target
            jobs -= 1
            cpus -= array.cpus
            partition_cpus[array.partition] -= array.cpus
            next_pass.append(array)
        candidates = next_pass
    return [(arrays[job], limit) for job, limit in limits.items()
            if limit > next(iter(arrays[job].limits))]


def locked(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def tick(args, selected=None):
    # Serialize updates among cooperating rebalancers for this user.
    # Dry runs only query the scheduler and never need the update lock.
    if args.dry_run:
        return sample(args, selected)
    configured = os.environ.get("FIN516_REBALANCE_LOCK")
    path = Path(configured).expanduser() if configured else Path.home() / ".fin516-rebalance.lock"
    with path.open("a") as file:
        if locked(file):
            return sample(args, selected)
    return None


def sample(args, selected):
    running_jobs, running_cpus, arrays = queue_snapshot(pwd.getpwuid(os.getuid()).pw_name)
    idle = idle_snapshot()
    for array in arrays.values():
        if not array.ready or (len(array.limits) == 1 and None not in array.limits):
            continue
        # Slurm can omit %N from the compressed squeue row while tasks start.
        # Recover the limit from the controller, or budget the array as open.
        try:
            array.limits = current_throttles(array)
        except (OSError, subprocess.SubprocessError) as error:
            LOG.info("Could not read throttle for %s: %s", array.job_id,
                     getattr(error, "stderr", None) or error)
    changes = plan_updates(arrays, running_jobs, running_cpus, idle, args, selected)
    LOG.info("running_jobs=%d running_cpus=%d idle_cores=%s arrays=%d proposed_changes=%d",
             running_jobs, running_cpus, idle, len(arrays), len(changes))
    for array, limit in changes:
        update = ("scontrol", "update", f"JobId={array.job_id}", f"ArrayTaskThrottle={limit}")
        details = f"{array.name} %{next(iter(array.limits))} -> %{limit}: {' '.join(update)}"
        if args.dry_run:
            LOG.info("Dry run: %s", details)
            continue
        try:
            # A manual update may have happened since squeue was sampled.
            # Slurm has no conditional update, so check the current value just
            # before writing. The user lock covers all cooperating processes.
            if current_throttles(array) != array.limits:
                LOG.info("Skipped %s because the throttle changed since sampling", array.job_id)
                continue
            LOG.info("Requesting %s", details)
            command(*update)
        except (OSError, subprocess.SubprocessError) as error:
            # Recalculate from a fresh snapshot after an ambiguous update.
            LOG.warning("Update failed for %s: %s", array.job_id,
                        getattr(error, "stderr", None) or error)
            break
        LOG.info("Applied %s", details)
    return arrays


def run_cycle(args):
    if args.run_root is None:
        tick(args)
        return True
    work = args.run_root / "work"
    # Check the launcher lock before reading the index so an exiting launcher
    # has already published its last submission when we decide to stop.
    with (work / "launcher.lock").open() as file:
        submitting = not locked(file)
    config = json.loads((work / "rebalance.json").read_text())
    if not config["enabled"]:
        return False
    args.max_jobs = config["max_jobs"]
    args.max_cpus = config["max_cpus"]
    args.max_per_array = config["max_per_array"]
    args.reserve_jobs = min(config["reserve_jobs"], args.max_jobs - 1)
    try:
        entries = json.loads((work / "job_index.json").read_text())
    except FileNotFoundError:
        return submitting
    selected = {str(entry["job_id"]): f"fin516-{node}" for node, entry in entries.items()
                if entry["tasks"] > 1}
    if not selected:
        return submitting
    arrays = tick(args, selected)
    return submitting or arrays is None or any(
        selected.get(job_id) == array.name for job_id, array in arrays.items())


def run_loop(args):
    try:
        while True:
            try:
                if not run_cycle(args):
                    return 0
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                if isinstance(error, FileNotFoundError) and args.run_root and not args.run_root.exists():
                    return 0
                LOG.warning("Could not sample Slurm: %s", getattr(error, "stderr", None) or error)
                if args.once:
                    return 1
            if args.once:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interval", type=float, default=60, help="Seconds between samples")
    ap.add_argument("--max-jobs", type=int, default=32)
    ap.add_argument("--max-cpus", type=int, default=80)
    ap.add_argument("--reserve-jobs", type=int, default=2)
    ap.add_argument("--min-idle-cores", type=int, default=8)
    ap.add_argument("--max-per-array", type=int)
    ap.add_argument("--log", type=Path, default=Path.home() / "fin516-rebalance.log")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true", help="Sample the queue once and exit")
    ap.add_argument("--run-root", type=Path, help=argparse.SUPPRESS)
    return ap


def main():
    ap = parser()
    args = ap.parse_args()
    if not 0 < args.interval < float("inf") or min(args.max_jobs, args.max_cpus) < 1:
        ap.error("Interval and capacity limits must be positive")
    if (not 0 <= args.reserve_jobs < args.max_jobs or args.min_idle_cores < 0
            or (args.max_per_array is not None and args.max_per_array < 1)):
        ap.error("Invalid reserve or per-array ceiling")
    handlers = [logging.FileHandler(args.log.expanduser())]
    if args.run_root is None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)
    if args.run_root is None:
        return run_loop(args)
    with (args.run_root / "work/rebalance.lock").open("a") as file:
        if locked(file):
            LOG.info("Watching FIN516 jobs indexed by %s", args.run_root)
            return run_loop(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
