"""Low-cost source/interface tests; no numerical workload on the login node."""
import ast
import importlib.util
from pathlib import Path
import re
import unittest

PACKAGE=Path(__file__).resolve().parents[2]
BASE=PACKAGE/'code/03_features_models'


class SourceChecks(unittest.TestCase):
    def test_ports_parse_and_have_no_personal_paths(self):
        for name in ('models_v13','lasso_v16','mlp_v17','final23_models','rerun23_models'):
            for path in (BASE/name).glob('*.py'):
                source=path.read_text()
                ast.parse(source,filename=str(path))
                self.assertIsNone(re.search(r'[\u4e00-\u9fff]',source),path)
                for prefix in ('home','scratch'):
                    self.assertNotIn('/'+prefix+'/',source,path)

    def test_stage_plans(self):
        path=BASE/'final23_models/pipeline.py'
        spec=importlib.util.spec_from_file_location('w4_pipeline',path)
        driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
        for stage in ('H13','H16','H17','M','replacement'):
            for smoke in (False,True):
                plan=driver.commands(stage,smoke)
                for step in plan:
                    self.assertTrue((BASE/step['package']/step['script']).is_file(),step)
                if smoke:
                    self.assertFalse(any(s['script'] in ('merge.py','merge_mlp.py','delivery.py') for s in plan))
        full=driver.commands('M')
        self.assertEqual(sum(s['script']=='fit_trees.py' for s in full),60)
        self.assertEqual(sum(s['script']=='fit_window.py' for s in full),60)
        self.assertEqual(sum(s['script']=='select_arch.py' for s in full),2)
        self.assertEqual(full[-2]['script'],'merge.py')
        self.assertEqual(full[-1]['script'],'acceptance.py')


if __name__=='__main__':unittest.main()
