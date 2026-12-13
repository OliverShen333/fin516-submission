"""Copies out of the immutable (read-only) release tree must be writable. Execute under Slurm."""
import ast
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE))
from pipeline.writable_copy import copytree_writable, copyfile_writable, make_writable


def lock(root):
    """Give a tree the modes of the immutable release checkout (a-w)."""
    for current, directories, files in os.walk(root):
        for name in files:
            Path(current, name).chmod(0o444)
    for current, directories, files in os.walk(root, topdown=False):
        Path(current).chmod(0o555)


def unlock(root):
    if Path(root).exists():
        make_writable(root)


class WritableCopyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        (self.source / 'sub/deep').mkdir(parents=True)
        (self.source / 'a.tex').write_text('a')
        (self.source / 'sub/deep/b.tex').write_text('b')
        (self.source / 'link.tex').symlink_to('a.tex')
        lock(self.source)

    def tearDown(self):
        unlock(self.root)
        self.temp.cleanup()

    def test_plain_copytree_would_be_read_only(self):
        plain = self.root / 'plain'
        shutil.copytree(self.source, plain)
        self.assertFalse(os.access(plain, os.W_OK))
        unlock(plain)

    def test_copy_is_writable_everywhere(self):
        target = copytree_writable(self.source, self.root / 'copy')
        for current, directories, files in os.walk(target):
            for name in [*directories, *files]:
                path = Path(current, name)
                if not path.is_symlink():
                    self.assertTrue(path.stat().st_mode & stat.S_IWUSR, path)
        (target / 'sub/deep/new').mkdir()
        (target / 'sub/deep/b.tex').write_text('changed')
        (target / 'tables').mkdir()
        self.assertEqual((self.source / 'sub/deep/b.tex').read_text(), 'b')
        self.assertFalse(os.access(self.source, os.W_OK))

    def test_ignore_and_existing_read_only_destination(self):
        first = copytree_writable(self.source, self.root / 'copy', ignore=shutil.ignore_patterns('sub'))
        self.assertFalse((first / 'sub').exists())
        lock(first)
        again = copytree_writable(self.source, first, dirs_exist_ok=True)
        self.assertTrue((again / 'sub/deep/b.tex').is_file())
        (again / 'sub/deep/c').write_text('c')

    def test_copyfile_replaces_read_only_destination(self):
        target = self.root / 'out'
        target.mkdir()
        (target / 'x').write_text('old')
        lock(target)
        copyfile_writable(self.source / 'a.tex', target / 'x')
        (target / 'x').write_text('new')

    def test_stage_l_manuscript_copy_can_be_repeated_over_a_read_only_copy(self):
        os.environ['FIN516_RUN_ROOT'] = str(self.root / 'run')
        os.environ.setdefault('SLURM_JOB_ID', '1')
        (self.root / 'run').mkdir()
        task = importlib.import_module('pipeline.task')
        first = task.assets('L')
        manuscript = self.root / 'run/manuscript_source'
        (manuscript / 'tables').mkdir()
        self.assertTrue((manuscript / 'main.tex').is_file() and not (manuscript / 'ledger').exists())
        lock(manuscript)  # what an immutable run leaves behind
        second = task.assets('L')
        self.assertEqual(first, second)
        (manuscript / 'sections/extra').write_text('writable again')


class ReadOnlyLeftoverTests(unittest.TestCase):
    """acceptance run left render/paper as a read-only partial copy: the aside step and the next build must cope with it."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        unlock(self.root)
        self.temp.cleanup()

    def test_move_out_of_a_read_only_directory(self):
        from pipeline import aside
        (self.root / 'render/paper/sections').mkdir(parents=True)
        (self.root / 'render/paper/main.tex').write_text('m')
        (self.root / 'render/paper/sections/s.tex').write_text('s')
        lock(self.root / 'render')
        aside.move(self.root / 'render/paper/sections/s.tex', self.root / 'aside/x/s.tex')
        aside.move(self.root / 'render/paper/main.tex', self.root / 'aside/x/main.tex')
        self.assertEqual((self.root / 'aside/x/s.tex').read_text(), 's')
        self.assertFalse((self.root / 'render/paper/main.tex').exists())

    def test_empty_directory_skeleton_is_removed_but_files_are_kept(self):
        from pipeline.writable_copy import remove_empty_tree
        (self.root / 'render/paper/sections').mkdir(parents=True)
        lock(self.root / 'render')
        self.assertTrue(remove_empty_tree(self.root / 'render'))
        self.assertEqual(list((self.root / 'render').iterdir()), [])
        (self.root / 'render/paper').mkdir()
        (self.root / 'render/paper/keep.tex').write_text('k')
        self.assertFalse(remove_empty_tree(self.root / 'render'))
        self.assertTrue((self.root / 'render/paper/keep.tex').is_file())


class ShippedCopyPatternTests(unittest.TestCase):
    """Every copy of a tree or file in shipped code is either writable by construction or reviewed."""
    # Reviewed: both copy files produced by the run itself (never the immutable release) and neither
    # writes next to the copy.
    REVIEWED = {('pipeline/aside.py', 'copy2'), ('code/04_trading/delay23/pilot_check.py', 'copy2')}
    FORBIDDEN = {'copytree', 'copy2', 'copy', 'copymode', 'copystat'}

    def test_no_mode_preserving_copy_outside_the_helper(self):
        found = set()
        for path in PACKAGE.rglob('*.py'):
            relative = path.relative_to(PACKAGE).as_posix()
            if relative.startswith(('tests/', 'wheelhouse')) or relative == 'pipeline/writable_copy.py':
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in self.FORBIDDEN\
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == 'shutil':
                    found.add((relative, node.func.attr))
        self.assertEqual(found - self.REVIEWED, set(), 'Use pipeline.writable_copy for copies out of the release tree')

    def test_the_three_known_copy_sites_use_the_helper(self):
        for relative in ['rebuild.py', 'code/06_paper_assets/build_new_results.py', 'pipeline/task.py']:
            self.assertIn('writable', (PACKAGE / relative).read_text(), relative)


class ReadOnlyPackageBuildTests(unittest.TestCase):
    class Stop(Exception):
        pass

    def read_only_package(self, root):
        package = root / 'release/replication'
        shutil.copytree(PACKAGE, package, ignore=shutil.ignore_patterns('__pycache__', 'wheelhouse', 'tests', '_work', '.git'))
        lock(root / 'release')
        self.assertFalse(os.access(package / 'paper', os.W_OK))
        return package

    def test_failure_20_paper_copy_is_writable_when_the_package_is_a_minus_w(self):
        """mkdir run2/render/paper/tables failed because the copy kept the 0555 modes."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = self.read_only_package(root)
            try:
                spec = importlib.util.spec_from_file_location('build_new_results_ro', package / 'code/06_paper_assets/build_new_results.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                recompute_ledger = importlib.import_module('recompute_ledger')
                sys.modules.pop('recompute_ledger', None)

                def stop(*arguments, **options):
                    raise self.Stop()
                saved = dict(os.environ)
                sys.path.insert(0, str(package))
                try:
                    sys.modules['recompute_ledger'] = importlib.import_module('recompute_ledger')
                    with unittest.mock.patch.object(sys.modules['recompute_ledger'], 'recompute', stop), self.assertRaises(self.Stop):
                        module.build(root / 'results', root / 'out', package / 'pipeline/protocol.json')
                finally:
                    sys.path.remove(str(package))
                    sys.modules.pop('recompute_ledger', None)
                    sys.modules.pop('pipeline', None)
                    os.environ.clear()
                    os.environ.update(saved)
                paper = root / 'out/paper'
                self.assertTrue((paper / 'tables').is_dir() and (paper / 'figures').is_dir())
                self.assertTrue(os.access(paper, os.W_OK) and os.access(paper / 'sections', os.W_OK) and os.access(paper / 'main.tex', os.W_OK))
                (paper / 'build').mkdir()
                (paper / 'sections/extra.tex').write_text('x')
            finally:
                unlock(root / 'release')

    def test_rerun_leaves_a_retry_possible_after_the_aside_step(self):
        """Output that holds only the directory skeleton of an earlier failed copy is reused, files still stop the build."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'out/paper/sections').mkdir(parents=True)
            lock(root / 'out')
            from pipeline.writable_copy import remove_empty_tree
            self.assertTrue(remove_empty_tree(root / 'out'))
            unlock(root)

    @unittest.skipUnless(os.environ.get('FIN516_TEST_RERUN_RESULTS') and shutil.which('pdflatex') and shutil.which('bibtex'),
                         'Set FIN516_TEST_RERUN_RESULTS to a finished rerun results tree (read only) and load LaTeX')
    def test_paper_assets_build_from_a_package_with_mode_a_minus_w(self):
        """Full build (ledger, figures, tables, PDF) from a package copy with mode a-w."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = self.read_only_package(root)
            try:
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HOME=str(root / 'home'))
                (root / 'home').mkdir()
                results = env.pop('FIN516_TEST_RERUN_RESULTS')
                for name in list(env):
                    if name.startswith('FIN516_'):
                        del env[name]
                output = root / 'out'
                run = subprocess.run([sys.executable, str(package / 'rebuild.py'), '--mode', 'rerun', '--results', results,
                                      '--output', str(output)], env=env, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr[-3000:])
                self.assertTrue((output / 'paper/build/main.pdf').is_file())
                self.assertTrue((output / 'paper/tables').is_dir() and (output / 'paper/figures').is_dir())
            finally:
                unlock(root / 'release')


if __name__ == '__main__':
    unittest.main()
