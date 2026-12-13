"""Check categorical contracts across independently shipped estimators."""
import ast
import csv
import json
import tempfile

import pandas as pd
from pathlib import Path
import unittest

CODE = Path(__file__).resolve().parents[2] / "code"


def values(path, function, target):
    tree = ast.parse((CODE / path).read_text())
    body = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == function)
    assignments = [node.value for node in ast.walk(body)
                   if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == target for t in node.targets)]
    if len(assignments) != 1:
        raise AssertionError(f"Expected one assignment to {function}.{target} in {path}")
    expression = assignments[0]
    if isinstance(expression, ast.Compare):
        expression = expression.comparators[-1]
    return {node.value for node in ast.walk(expression)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)}


class TestLabels(unittest.TestCase):
    def test_composition(self):
        for path in ("regime_v9/composition.py", "05_sensitivity/supp23/composition_kernels.py"):
            with self.subTest(path=path, field="detected"):
                self.assertEqual(values(path, "part", "detected"), {"change"})
            with self.subTest(path=path, field="label"):
                self.assertEqual(values(path, "part", "label"), {
                    "primarily relationship change", "primarily composition change",
                    "both", "not applicable",
                })

    def test_change_producer(self):
        self.assertEqual(values("regime_v9/common.py", "r1", "label"), {"change", "no change"})

    def test_event_groups(self):
        lead = CODE / "05_sensitivity/rerun23_lead"
        source = "2026-12-05_rerun23_lead_stability/tables/E_clean_vs_random.csv"
        with (CODE.parent / "stored_results" / source).open() as stream:
            reference = [r["group"] for r in csv.DictReader(stream)]
        specs = json.loads((CODE.parent / "ledger_specs.json").read_text())
        selectors = [r["expression"]["filters"] for r in specs["entries"]
                     if r.get("source") == source]
        self.assertEqual(len(selectors), 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tables").mkdir()
            # Exercise the actual split and export without loading research paths.
            ns = dict(pd=pd, WORK=root, RESULT=root, __file__=str(lead / "event_splits.py"))
            for filename in ("event_splits.py", "aggregate.py"):
                tree = ast.parse((lead / filename).read_text())
                tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
                exec(compile(tree, filename, "exec"), ns)
            for cohort in ("legacy", "final23"):
                folder = root / ("E_" + cohort) / "tables"
                folder.mkdir(parents=True)
                (folder.parent / "events.csv").write_text("event_id\nE14\n")
                (folder / "event_window_deltas.csv").write_text(
                    "event_id,date,series,flag\nE14,2022-07-01,M3,change\n"
                    "E01,2021-02-01,M1,change\nE02,2021-02-01,M3,weak\n")
                (folder / "null_month_deltas.csv").write_text(
                    "month,series,flag\n2021-02,M1,change\n2021-02,M3,no change\n")
                ns["run"](folder)
            ns["csv"] = lambda df, path: df.to_csv(path, index=False)
            ns["e"]()
            frame = pd.read_csv(root / "tables/E_clean_vs_random.csv")
            for filters in selectors:
                with self.subTest(filters=filters):
                    rows = frame.loc[(frame[list(filters)] == pd.Series(filters)).all(axis=1)]
                    self.assertEqual(rows.share.tolist(), [1.0])
            self.assertEqual(frame.group.tolist(), reference)
