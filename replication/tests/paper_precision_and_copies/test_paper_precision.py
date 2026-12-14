"""The informational paper-precision layer: four conditions, documented classes, no effect on the comparison verdict."""
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / 'code/06_paper_assets'))
import paper_precision

FIGURE = b'%PDF-1.4\n/CreationDate (D:2026) /ID [<aa> <bb>]\nbody\n'
CELL_FIELDS = ['status', 'source', 'key', 'column', 'reference', 'new']


def make_pair(root, rebuilt_macro='1.5', table='x', figure=FIGURE):
    for name, macro, content, fig in (('old', '1.5', 'x', FIGURE), ('new', rebuilt_macro, table, figure)):
        base = root / name
        (base / 'ledger').mkdir(parents=True)
        (base / 'tables').mkdir()
        (base / 'figures').mkdir()
        (base / 'sections').mkdir()
        (base / 'ledger/ledger_macros.tex').write_text('\\gdef\\csname led:a\\endcsname{%s}\n' % macro)
        (base / 'tables/t.tex').write_text(content)
        (base / 'figures/f.pdf').write_bytes(fig)
        (base / 'main.tex').write_text('')
        (base / 'sections/s.tex').write_text('\\input{tables/t}\n\\includegraphics[width=1cm]{figures/f.pdf}\n')
    pdf = root / 'pdf.json'
    pdf.write_text(json.dumps(dict(pages=[2, 2], text_different_pages=[], page_pixels={'1': dict(same_shape=True, changed_pixels=0), '2': dict(same_shape=True, changed_pixels=0)})))
    return root / 'old', root / 'new', pdf


def write_cells(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    with gzip.open(directory / 'cells.csv.gz', 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, CELL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (directory / 'comparison.json').write_text(json.dumps(dict(summary=dict(status='FAIL', failed=3))))


class PaperPrecisionTests(unittest.TestCase):
    def run_layer(self, **options):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, new, pdf = make_pair(root, **options)
            comparison = root / 'comparison'
            write_cells(comparison, [])
            return paper_precision.build(old, new, pdf, comparison, PACKAGE / 'code/06_paper_assets/comparison_known_classes.json')

    def test_identical_paper_passes_with_label(self):
        result = self.run_layer()
        self.assertEqual(result['verdict'], 'PASS')
        self.assertIn('INFORMATIONAL', result['label'])
        self.assertEqual([c['checked'] for c in result['conditions']], [1, 1, 1, 2])

    def test_each_condition_fails_with_the_exact_item(self):
        self.assertEqual(self.run_layer(rebuilt_macro='1.6')['conditions'][0]['failures'][0]['item'], 'led:a')
        self.assertEqual(self.run_layer(table='y')['conditions'][1]['failures'][0]['item'], 'tables/t')
        changed = self.run_layer(figure=b'%PDF-1.4\n/CreationDate (D:2027) /ID [<cc> <dd>]\nother\n')
        self.assertEqual(changed['conditions'][2]['failures'][0]['item'], 'figures/f.pdf')
        self.assertEqual(changed['verdict'], 'FAIL')

    def test_timestamps_and_ids_are_ignored_for_figures(self):
        result = self.run_layer(figure=b'%PDF-1.4\n/CreationDate (D:2099) /ID [<ee> <ff>]\nbody\n')
        self.assertTrue(result['conditions'][2]['passed'])

    def test_pdf_text_and_pixel_differences_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, new, pdf = make_pair(root)
            pdf.write_text(json.dumps(dict(pages=[2, 3], text_different_pages=[1], page_pixels={'1': dict(same_shape=True, changed_pixels=4)})))
            comparison = root / 'c'
            write_cells(comparison, [])
            result = paper_precision.build(old, new, pdf, comparison, PACKAGE / 'code/06_paper_assets/comparison_known_classes.json')
        self.assertFalse(result['conditions'][3]['passed'])
        self.assertEqual({item['item'] for item in result['conditions'][3]['failures']}, {'page count', 'text', 'pixels'})

    def test_known_classes_are_counted_and_unclassified_is_reported(self):
        rows = [dict(status='FAIL', source='2026-12-06_data_summary/coverage_source_rows.csv', key='k', column='month', reference='1', new=''),
                dict(status='FAIL', source='2026-12-05_final23_diag/tables/funding_ols_h5.csv', key='k', column='valid_r2_draws', reference='', new='9999'),
                dict(status='FAIL', source='2026-12-05_final23_diag/tables/funding_ols_h5.csv', key='k', column='valid_r2_draws', reference='5', new='9999'),
                dict(status='PASS', source='other.csv', key='k', column='c', reference='1', new='1')]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, new, pdf = make_pair(root)
            comparison = root / 'c'
            write_cells(comparison, rows)
            result = paper_precision.build(old, new, pdf, comparison, PACKAGE / 'code/06_paper_assets/comparison_known_classes.json')
        known = result['known_failure_classes']
        self.assertEqual({c['id']: c['cells'] for c in known['classes']}, {'A_run_path_in_row_key': 1, 'B_blank_versus_9999_draw_counter': 1, 'C_html_versus_txt_registry': 0})
        self.assertEqual((known['failures'], known['unclassified_failures']), (3, 1))
        self.assertEqual(result['comparison_verdict']['status'], 'FAIL')

    def test_informational_cells_are_counted_per_class(self):
        rows = [dict(status='INFO', source='2026-12-05_final23_diag/tables/funding_ols_h5.csv', key='k', column='valid_r2_draws', reference='', new='9999'),
                dict(status='INFO', source='2026-12-04_binance_fees/evidence/source_registry.json', key='/A0/evidence', column='value', reference='a.html', new='a.txt'),
                dict(status='INFO', source='timings.csv', key='k', column='wall_s', reference='1', new='2'),
                dict(status='FAIL', source='2026-12-06_data_summary/coverage_source_rows.csv', key='k', column='month', reference='1', new='')]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, new, pdf = make_pair(root)
            comparison = root / 'c'
            write_cells(comparison, rows)
            result = paper_precision.build(old, new, pdf, comparison, PACKAGE / 'code/06_paper_assets/comparison_known_classes.json')
            text = paper_precision.text_report(result)
        known = result['known_failure_classes']
        self.assertEqual({c['id']: (c['cells'], c['informational']) for c in known['classes']},
                         {'A_run_path_in_row_key': (1, 0), 'B_blank_versus_9999_draw_counter': (0, 1), 'C_html_versus_txt_registry': (0, 1)})
        self.assertEqual((known['failures'], known['informational'], known['unclassified_failures']), (1, 3, 0))
        self.assertIn('informational cells: 3', text)

    def test_script_writes_both_files_next_to_comparison_and_exits_zero_on_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, new, pdf = make_pair(root, rebuilt_macro='9')
            comparison = root / 'comparison'
            write_cells(comparison, [])
            before = (comparison / 'comparison.json').read_bytes()
            run = subprocess.run([sys.executable, str(PACKAGE / 'code/06_paper_assets/paper_precision.py'), '--reference-paper', str(old),
                                  '--new-paper', str(new), '--pdf-comparison', str(pdf), '--comparison-dir', str(comparison)],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads((comparison / 'paper_precision.json').read_text())['verdict'], 'FAIL')
            text = (comparison / 'paper_precision.txt').read_text()
            self.assertIn('Paper-precision verdict: FAIL', text)
            self.assertEqual((comparison / 'comparison.json').read_bytes(), before)

    def test_layer_does_not_touch_compare_results(self):
        source = (PACKAGE / 'code/06_paper_assets/paper_precision.py').read_text()
        self.assertNotIn('import compare_results', source)
        self.assertNotIn('from compare_results', source)

    def test_classification_file_is_machine_readable(self):
        document = json.loads((PACKAGE / 'code/06_paper_assets/comparison_known_classes.json').read_text())
        self.assertEqual([c['id'] for c in document['classes']], ['A_run_path_in_row_key', 'B_blank_versus_9999_draw_counter', 'C_html_versus_txt_registry'])
        self.assertIn('is not a tolerance', document['purpose'])


if __name__ == '__main__':
    unittest.main()
