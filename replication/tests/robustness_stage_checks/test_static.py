"""Lightweight source and task-contract checks; no numerical execution."""
import ast
import importlib.util
from pathlib import Path
import unittest
import tempfile

PACKAGE=Path(__file__).resolve().parents[2]


class SourceContract(unittest.TestCase):
    def test_preflight_missing_and_escaped_inputs(self):
        path=PACKAGE/'code/05_sensitivity/preflight.py'
        spec=importlib.util.spec_from_file_location('w7_preflight',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'source';source.mkdir()
            result=module.inspect('Q1','2021-01',source)
            self.assertEqual(result['required'],29)
            self.assertEqual(len(result['missing']),29)
            rel=result['missing'][0]
            target=Path(folder)/'outside';target.write_text('no numerical data')
            link=source/rel;link.parent.mkdir(parents=True);link.symlink_to(target)
            result=module.inspect('Q1','2021-01',source)
            self.assertEqual(result['escaped'],[rel])
            self.assertFalse(result['ready'])

    def test_explicit_production_sources(self):
        paths=list((PACKAGE/'code/03_features_models/final23_diag').glob('*.py'))
        paths += [p for p in (PACKAGE/'code/05_sensitivity').rglob('*.py')
                  if not {'models_v13','oos_adapted'}.intersection(p.parts)]
        for path in paths:
            source=path.read_text()
            tree=ast.parse(source)
            self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                                 and n.func.id in ['exec','eval'] for n in ast.walk(tree)),str(path))
            self.assertNotRegex(source,'/'+'(?:home|scratch)/',str(path))
            self.assertFalse(any('\u4e00'<=c<='\u9fff' for c in source),str(path))

    def test_declared_task_dependencies_and_outputs(self):
        path=PACKAGE/'code/05_sensitivity/tasks.py'
        spec=importlib.util.spec_from_file_location('w7_tasks',path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for stage in ['Q1','Q2','MD']:
            plan=module.tasks(stage)
            seen=set()
            outputs=set()
            for task in plan:
                self.assertNotIn(task['id'],seen)
                self.assertTrue(set(task['depends_on'])<=seen)
                seen.add(task['id'])
                self.assertTrue((PACKAGE/task['argv'][0]).is_file())
                self.assertTrue(all(isinstance(a,str) for a in task['argv']))
                self.assertTrue(task['outputs'])
                self.assertFalse(outputs.intersection(task['outputs']))
                outputs.update(task['outputs'])


if __name__=='__main__':unittest.main()
