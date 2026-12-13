"""Deterministic interface checks for the launcher launcher graph."""
import json
import unittest
from pathlib import Path

P = Path(__file__).resolve().parents[2]


class PipelineContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = json.loads((P / "pipeline/stages.json").read_text())["stages"]

    def test_catalogue_is_singleton_after_all_features(self):
        self.assertEqual(self.graph["E_catalogue"]["tasks"], "singleton")
        self.assertEqual(self.graph["E_catalogue"]["depends"], ["E_features"])

    def test_graph_has_no_cycles_or_missing_edges(self):
        visiting, complete = set(), set()

        def visit(name):
            self.assertIn(name, self.graph)
            self.assertNotIn(name, visiting, f"cycle at {name}")
            if name in complete:
                return
            visiting.add(name)
            for dependency in self.graph[name].get("depends", []):
                visit(dependency)
            visiting.remove(name)
            complete.add(name)

        for stage in self.graph:
            visit(stage)

    def test_outputs_have_one_owner(self):
        owners = {}
        for stage, spec in self.graph.items():
            for output in spec.get("parents", []):
                if stage == "init":
                    continue
                self.assertNotIn(output, owners, f"{output}: {owners.get(output)} and {stage}")
                owners[output] = stage

    def test_all_declared_arrays_have_task_list_rule(self):
        for stage, spec in self.graph.items():
            if spec["tasks"] == "array":
                self.assertIn("task_list", spec, stage)


if __name__ == "__main__":
    unittest.main()
