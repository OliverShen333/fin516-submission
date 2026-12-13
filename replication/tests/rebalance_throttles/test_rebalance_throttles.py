"""Exercise the rebalancer against simulated Slurm commands."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PACKAGE = Path(__file__).resolve().parents[2]
SCRIPT = PACKAGE / "pipeline/rebalance_throttles.py"
sys.path.insert(0, str(SCRIPT.parent))
import integrated_runner as launcher
import rebalance_throttles as rebalance


SHIM = '''
import json
import os
from pathlib import Path
import sys

root = Path(os.environ["FAKE_SLURM"])
name = Path(sys.argv[0]).name
args = sys.argv[1:]
with (root / "calls").open("a") as stream:
    stream.write(name + " " + " ".join(args) + "\\n")
if name == "squeue":
    assert os.environ["SLURM_BITSTR_LEN"] == "0"
    assert "--user" in args
    print((root / "queue").read_text(), end="")
elif name == "sinfo":
    print((root / "idle").read_text(), end="")
elif args[:3] == ["--oneliner", "show", "job"]:
    limits = json.loads((root / "limits").read_text())
    if args[3] in limits:
        line = next(row for row in (root / "queue").read_text().splitlines()
                    if row.startswith(args[3] + "_"))
        job_name = line.split("|")[3]
        print(f"ArrayJobId={args[3]} ArrayTaskThrottle={limits[args[3]]} JobName={job_name}")
else:
    assert name == "scontrol" and args[0] == "update" and len(args) == 3
    job = args[1].split("=")[1]
    throttle = args[2].split("=")[1]
    limits_file = root / "limits"
    limits = json.loads(limits_file.read_text())
    old = limits[job]
    assert int(throttle) > old
    limits[job] = int(throttle)
    limits_file.write_text(json.dumps(limits))
    queue = root / "queue"
    lines = queue.read_text().splitlines()
    lines = [line.replace(f"%{old}]", f"%{throttle}]")
             if line.startswith(f"{job}_[") else line for line in lines]
    queue.write_text("\\n".join(lines) + "\\n")
'''


class SlurmTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        bindir = self.root / "bin"
        bindir.mkdir()
        for name in ("squeue", "scontrol", "sinfo"):
            file = bindir / name
            file.write_text(f"#!{sys.executable}\n" + SHIM)
            file.chmod(0o700)
        self.env = dict(os.environ, PATH=str(bindir), HOME=str(self.root), FAKE_SLURM=str(self.root))
        self.log = self.root / "rebalance.log"

    def seed(self, queue, limits, idle="all*|10/64/0/74\ngpu|1/100/0/101\n"):
        (self.root / "queue").write_text(queue)
        (self.root / "limits").write_text(json.dumps(limits))
        (self.root / "idle").write_text(idle)
        (self.root / "calls").write_text("")

    def run_script(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--once", "--log", str(self.log), *args],
            env=self.env, text=True, capture_output=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return (self.root / "calls").read_text().splitlines()

    def assert_updates(self, calls, *expected):
        updates = [line for line in calls if line.startswith("scontrol update")]
        self.assertEqual(updates, [
            f"scontrol update JobId={job} ArrayTaskThrottle={target}" for job, target in expected
        ])

    def test_four_cpu_tasks_budget_existing_openings_and_other_allocations(self):
        self.seed(
            "50|RUNNING|10|unrelated|all|None\n51|COMPLETING|5|other|all|None\n"
            "10_0|RUNNING|4|fin516-D.0|all|None\n"
            "10_[1-10%2]|PENDING|4|fin516-D.0|all|JobArrayTaskLimit\n"
            "11_[0-10%1]|PENDING|4|fin516-DA.0|all|Priority\n"
            "12_[0-10%1]|PENDING|4|another-array|all|Priority\n",
            {"10": 2, "11": 1, "12": 1},
        )
        calls = self.run_script("--max-cpus", "35", "--max-jobs", "9")
        self.assert_updates(calls, ("10", 3), ("11", 2))
        self.assertIn("Applied fin516-D.0", self.log.read_text())
        # Existing open slots count again even if Slurm has started no new
        # tasks since the update. Do not approve another round.
        calls = self.run_script("--max-cpus", "35", "--max-jobs", "9")
        self.assert_updates(calls[-2:])

    def test_round_robin_and_stage_priority_with_job_reserve(self):
        self.seed(
            "10_[0-20%1]|PENDING|1|fin516-DA.0|all|Priority\n"
            "11_[0-20%1]|PENDING|1|fin516-D.1|all|Priority\n"
            "12_[0-20%1]|PENDING|1|fin516-D.0|all|Priority\n",
            {"10": 1, "11": 1, "12": 1},
        )
        calls = self.run_script("--max-jobs", "9", "--reserve-jobs", "2")
        self.assert_updates(calls, ("12", 3), ("11", 2), ("10", 2))

    def test_never_lower_existing_limit_and_count_strided_pending_tasks(self):
        self.seed(
            "10_[4-5%8]|PENDING|1|fin516-D.0|all|Priority\n"
            "11_0|RUNNING|1|fin516-D.1|all|None\n"
            "11_1|RUNNING|1|fin516-D.1|all|None\n"
            "11_[2-8:2,10%1]|PENDING|1|fin516-D.1|all|JobArrayTaskLimit\n",
            {"10": 8, "11": 1},
        )
        calls = self.run_script()
        self.assert_updates(calls, ("11", 7))

    def test_respects_partition_reserve_and_ignores_blocked_arrays(self):
        self.seed(
            "10_[0-20%1]|PENDING|4|fin516-D.0|all|Priority\n"
            "11_[0-20%1]|PENDING|1|fin516-R.0|all|Dependency\n"
            "12_[0-20%1]|PENDING|1|fin516-D.1|gpu|Priority\n",
            {"10": 1, "11": 1, "12": 1},
            idle="all*|10/15/0/25\ngpu|1/100/0/101\n",
        )
        self.assert_updates(self.run_script(), ("12", 21))

    def test_dry_run_logs_proposed_command_without_calling_scontrol(self):
        self.seed("10_[0-5%1]|PENDING|1|fin516-D.0|all|Priority\n", {"10": 1})
        calls = self.run_script("--dry-run")
        self.assertTrue(all(not line.startswith("scontrol") for line in calls))
        self.assertIn("Dry run: fin516-D.0 %1 -> %6", self.log.read_text())

    def test_missing_limit_and_manual_raise_are_skipped(self):
        self.seed(
            "10_[0-4]|PENDING|1|fin516-D.0|all|Priority\n"
            "11_[0-10%1]|PENDING|1|fin516-D.1|all|Priority\n",
            {"11": 5},
        )
        calls = self.run_script()
        self.assert_updates(calls)
        self.assertIn("throttle changed since sampling", self.log.read_text())

    def test_recovers_throttle_when_squeue_omits_it(self):
        self.seed("10_[0-5]|PENDING|1|fin516-D.0|all|Priority\n", {"10": 1})
        calls = self.run_script("--dry-run")
        self.assertIn("scontrol --oneliner show job 10", calls)
        self.assert_updates(calls)
        self.assertIn("Dry run: fin516-D.0 %1 -> %6", self.log.read_text())

    def test_managed_uses_run_job_ids_and_applies_launcher_caps(self):
        self.seed(
            "10_[0-10%1]|PENDING|1|fin516-D.0|all|Priority\n"
            "11_[0-10%1]|PENDING|1|fin516-D.0|all|Priority\n"
            "12_[0-10%1]|PENDING|1|fin516-D.2|all|Priority\n",
            {"10": 1, "11": 1, "12": 1},
        )
        work = self.root / "work"
        work.mkdir()
        (work / "launcher.lock").touch()
        (work / "job_index.json").write_text(json.dumps({
            "D.0": {"tasks": 11, "job_id": "11"},
            "R.0": {"tasks": 11, "job_id": "12"},
        }))
        config = dict(enabled=True, max_jobs=32, max_cpus=80, max_per_array=3, reserve_jobs=2)
        path = work / "rebalance.json"
        path.write_text(json.dumps(config))
        self.assert_updates(self.run_script("--run-root", str(self.root)), ("11", 3))
        config["enabled"] = False
        path.write_text(json.dumps(config))
        (self.root / "calls").write_text("")
        self.assertEqual(self.run_script("--run-root", str(self.root)), [])

    def test_launcher_passes_background_configuration(self):
        work = self.root / "work"
        work.mkdir()
        args = mock.Mock(rebalance=True, max_concurrent_jobs=20, max_concurrent_cpus=64, max_running=8)
        with mock.patch.object(launcher.subprocess, "Popen") as popen:
            launcher.configure_rebalancer(self.root, args, has_arrays=True)
            popen.assert_called_once()
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            self.assertIn(str(self.root), popen.call_args.args[0])
        config = work / "rebalance.json"
        self.assertEqual(json.loads(config.read_text()), dict(
            enabled=True, max_jobs=20, max_cpus=64, max_per_array=8, reserve_jobs=2))
        args.rebalance = False
        with mock.patch.object(launcher.subprocess, "Popen") as popen:
            launcher.configure_rebalancer(self.root, args, has_arrays=True)
            popen.assert_not_called()
        self.assertFalse(json.loads(config.read_text())["enabled"])

    def test_priority_matches_pipeline_graph(self):
        graph = json.loads((PACKAGE / "pipeline/stages.json").read_text())
        self.assertEqual(rebalance.STAGES, graph["stage_order"] + ["prune"])


if __name__ == "__main__":
    unittest.main()
