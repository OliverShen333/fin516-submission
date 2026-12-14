"""The single rule set of comparison_tolerances.json: base classes, extension classes and their gates.

Synthetic cases always run. The pair copies (11 reference/new file pairs) run when
REPRO_EARLYCHECK_STAGE points at the directory that holds them (11 pair folders, each with ref/ and new/).
"""
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE))
from compare_results import compare, DEFAULT_TOLERANCES

STAGE = Path(os.environ.get('REPRO_EARLYCHECK_STAGE', 'early-check-stage-not-set'))
HEADER = ['period', 'horizon', 'metric', 'value', 'ci_lo', 'ci_hi', 'n', 'bootstrap_reps', 'block_days', 'seed', 'unit']


def write(path, rows, header=HEADER):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        w = csv.writer(stream); w.writerow(header); w.writerows(rows)


def row(period='P0', metric='r2_train', value='0.5', lo='1.0', hi='2.0', n='100', reps='9999', block='7', seed='1', unit='dimensionless', horizon='1'):
    return [period, horizon, metric, value, lo, hi, n, reps, block, seed, unit]


def cells(out):
    with gzip.open(Path(out)/'cells.jsonl.gz', 'rt') as stream:
        return [json.loads(line) for line in stream]


def summary(out): return json.loads((Path(out)/'comparison.json').read_text())


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.a = self.root/'a'; self.b = self.root/'b'

    def tearDown(self): self.tmp.cleanup()

    def run_pair(self, ref_rows, new_rows, header=HEADER, name='t.csv', **kw):
        write(self.a/name, ref_rows, header); write(self.b/name, new_rows, header)
        out = self.root/'out'
        rc = compare(self.a, self.b, out, **kw)
        return rc, out


class RuleFile(unittest.TestCase):
    def test_one_file_holds_base_and_extension_classes(self):
        rules = json.loads(DEFAULT_TOLERANCES.read_text())
        for name in ('exact', 'analytic', 'neural', 'funding', 'ci_correlation', 'ci_returns_bp', 'ci_ratio', 'ci_other',
                     'float32_locked_fit_predictions_reference_ulp_or_analytic_floor', 'ci_float64_bootstrap',
                     'informational_runtime', 'provenance_counter', 'rounding_diagnostic',
                     'informational_draw_counter', 'informational_provenance_text', 'run_path_normalization'):
            self.assertIn(name, rules)
        self.assertEqual((rules['analytic']['atol'], rules['analytic']['rtol']), (1e-9, 1e-8))
        self.assertEqual((rules['ci_float64_bootstrap']['atol'], rules['ci_float64_bootstrap']['rtol']), (1e-9, 1e-8))
        self.assertTrue(all('note' in rules[name] for name in ('ci_float64_bootstrap', 'informational_runtime', 'provenance_counter', 'rounding_diagnostic')))

    def test_the_file_is_the_only_rule_document(self):
        self.assertEqual(sorted(p.name for p in DEFAULT_TOLERANCES.parent.glob('comparison_tolerances*.json')), ['comparison_tolerances.json'])

    def test_a_changed_rule_changes_the_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            rules = json.loads(DEFAULT_TOLERANCES.read_text()); rules['analytic'] = dict(atol=1e-3, rtol=0)
            changed = Path(tmp)/'rules.json'; changed.write_text(json.dumps(rules))
            a = Path(tmp)/'a'; b = Path(tmp)/'b'; write(a/'t.csv', [row()]); write(b/'t.csv', [row(value='0.50000001')])
            self.assertEqual(compare(a, b, Path(tmp)/'o1', changed), 0)
            self.assertEqual(compare(a, b, Path(tmp)/'o2'), 1)


class Bootstrap(Base):
    def test_summation_noise_passes_in_the_bootstrap_class(self):
        rc, out = self.run_pair([row()], [row(lo='1.0000000005', hi='2.000000001')])
        s = summary(out)['summary']
        self.assertEqual(rc, 0); self.assertEqual(s['failed'], 0); self.assertEqual(s['status'], 'PASS')
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['status'], c['tolerance'], c['gate']), ('PASS', 'ci_float64_bootstrap', 'gate ok'))
        self.assertEqual((c['atol'], c['rtol']), (1e-09, 1e-08))

    def test_class_counts_and_notes_are_reported(self):
        rc, out = self.run_pair([row()], [row(lo='1.0000000005', hi='2.000000001')])
        report = summary(out)
        self.assertEqual(report['summary']['class_counts']['ci_float64_bootstrap'], 2)
        notes = {n['tolerance']: n for n in report['class_notes']}
        self.assertEqual(notes['ci_float64_bootstrap']['cells'], 2); self.assertTrue(notes['ci_float64_bootstrap']['note'])
        text = (out/'report.txt').read_text()
        self.assertIn('ci_float64_bootstrap (2 cells)', text); self.assertIn('0 differ outside their class tolerance', text)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ['cells.csv.gz', 'cells.jsonl.gz', 'comparison.json', 'report.txt'])

    def test_difference_above_the_band_fails(self):
        rc, out = self.run_pair([row()], [row(lo='1.00000002')])
        self.assertEqual(rc, 1); self.assertEqual(summary(out)['summary']['failed'], 1)

    def test_different_seed_falls_back_to_exact(self):
        rc, out = self.run_pair([row()], [row(lo='1.0000000005', seed='2')])
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['status'], c['tolerance']), ('FAIL', 'exact')); self.assertIn('seed differs', c['gate'])
        self.assertEqual(rc, 2)  # the seed cell itself is exact and differs too

    def test_other_gate_columns_fall_back(self):
        for field, value in [('reps', '999'), ('block', '14'), ('n', '101')]:
            rc, out = self.run_pair([row()], [row(lo='1.0000000005', **{field: value})])
            c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
            self.assertEqual((c['status'], c['tolerance']), ('FAIL', 'exact'), field)

    def test_missing_gate_column_falls_back(self):
        header = [h for h in HEADER if h != 'seed']
        keep = lambda r: [v for h, v in zip(HEADER, r) if h != 'seed']
        rc, out = self.run_pair([keep(row())], [keep(row(lo='1.0000000005'))], header=header)
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['status'], c['tolerance']), ('FAIL', 'exact')); self.assertIn('missing', c['gate'])

    def test_changed_row_order_falls_back_to_exact(self):
        r1, r2 = row(period='P0'), row(period='P1')
        n1, n2 = row(period='P0', lo='1.0000000005'), row(period='P1')
        rc, out = self.run_pair([r1, r2], [n2, n1])
        c = [x for x in cells(out) if x['column'] == 'ci_lo' and x['status'] == 'FAIL'][0]
        self.assertEqual((c['status'], c['tolerance']), ('FAIL', 'exact')); self.assertIn('row order changed', c['gate'])
        self.assertEqual(rc, 1)

    def test_sign_change_fails_both(self):
        rc, out = self.run_pair([row(lo='1e-12')], [row(lo='-1e-12')])
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['status'],), ('FAIL',)); self.assertTrue(c['sign_changed']); self.assertEqual(rc, 1)

    def test_ci_ratio_stays_exact(self):
        rc, out = self.run_pair([row(metric='some_ratio')], [row(metric='some_ratio', lo='1.0000000005')])
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['tolerance'], c['status']), ('ci_ratio', 'FAIL')); self.assertEqual(rc, 1)

    def test_correlation_and_returns_classes_unchanged(self):
        rc, out = self.run_pair([row(metric='ic', lo='0.5')], [row(metric='ic', lo='0.5004')])
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['status'], c['tolerance']), ('PASS', 'ci_correlation')); self.assertEqual(rc, 0)

    def test_point_value_keeps_analytic_rule(self):
        rc, out = self.run_pair([row()], [row(value='0.50000001')])
        self.assertEqual(rc, 1)


ACC = ['validation_months', 'm0_parity_pass', 'max_m0_ulp', 'max_m0_pre_serialization_abs', 'max_m0_pre_serialization_relative',
       'max_m0_float64_reference_abs', 'max_m0_float64_reference_relative', 'candidate_count', 'model_fit_calls',
       'selection_fit_calls_including_pilot', 'wall_max_s', 'rss_max_mb']
ACC_REF = ['60', 'False', '842.0', '9.44e-07', '9.8e-05', '1.41e-09', '9.8e-05', '16824', '65854', '16368', '4384.14', '3779.56']


class Diagnostics(Base):
    def acceptance(self, **new):
        ref = dict(zip(ACC, ACC_REF)); mine = dict(ref, **new)
        return self.run_pair([[ref[c] for c in ACC]], [[mine[c] for c in ACC]], header=ACC, name='acceptance_summary.csv')

    def by_column(self, out): return {c['column']: c for c in cells(out)}

    def test_runtime_columns_are_info_and_listed(self):
        rc, out = self.acceptance(wall_max_s='3782.72', rss_max_mb='3846.74')
        c = self.by_column(out)
        for name in ('wall_max_s', 'rss_max_mb'):
            self.assertEqual((c[name]['status'], c[name]['tolerance']), ('INFO', 'informational_runtime'))
            self.assertTrue(c[name]['delta'] and c[name]['reference'] and c[name]['new'])
        self.assertEqual(rc, 0); self.assertEqual(summary(out)['summary']['informational'], 3)  # wall, rss and the (identical) provenance counter; the M0 diagnostics pass and are not INFO

    def test_provenance_counter_is_info_with_explanation(self):
        rc, out = self.acceptance(selection_fit_calls_including_pilot='14880')
        c = self.by_column(out)['selection_fit_calls_including_pilot']
        self.assertEqual((c['status'], c['tolerance']), ('INFO', 'provenance_counter'))
        self.assertEqual(rc, 0)
        notes = {n['tolerance']: n for n in summary(out)['class_notes']}
        self.assertIn('248', notes['provenance_counter']['note'])

    def test_other_calls_counters_are_exact(self):
        rc, out = self.acceptance(model_fit_calls='65855')
        c = self.by_column(out)['model_fit_calls']
        self.assertEqual((c['status'], c['tolerance']), ('FAIL', 'exact')); self.assertEqual(rc, 1)

    def test_m0_diagnostics_one_sided(self):
        rc, out = self.acceptance(max_m0_ulp='9.0', max_m0_pre_serialization_relative='6.2e-07', max_m0_float64_reference_relative='6.2e-07')
        c = self.by_column(out)
        self.assertEqual((c['max_m0_ulp']['status'], c['max_m0_ulp']['tolerance']), ('PASS', 'rounding_diagnostic'))
        self.assertEqual(rc, 0)
        rc, out = self.acceptance(max_m0_ulp='843.0')
        self.assertEqual((self.by_column(out)['max_m0_ulp']['status'], rc), ('FAIL', 1))

    def test_m0_parity_flag_and_protocol_values_stay_strict(self):
        rc, out = self.acceptance(m0_parity_pass='True')
        self.assertEqual((self.by_column(out)['m0_parity_pass']['status'], rc), ('FAIL', 1))
        rc, out = self.acceptance(validation_months='61')
        self.assertEqual(rc, 1)

    def test_printed_macro_and_display_stay_strict(self):
        header = ['id', 'value', 'macro', 'display']
        rc, out = self.run_pair([['k1', '1', '\\v{1.23}', '1.23']], [['k1', '1', '\\v{1.24}', '1.24']], header=header, name='table.csv')
        self.assertEqual(rc, 2)


COVERAGE = ['period', 'month', 'source', 'source_rows']
COVERAGE_2026 = ['month', 'path', 'source_rows']
DRAWS = ['period', 'h', 'n', 'valid_r2_draws', 'valid_ic_draws']


class InformationalClasses(Base):
    def report(self, out): return (Path(out)/'report.txt').read_text()

    def test_run_root_prefix_is_normalized_in_an_identity_column(self):
        name = '2026-12-06_data_summary/coverage_source_rows.csv'
        ref = [['2020', '2020-01', '${FIN516_DATA_DIR}/derived/features/2020-01.parquet', '10'],
               ['2020', '2020-02', '${FIN516_DATA_DIR}/derived/features/2020-02.parquet', '20']]
        new = [[a, b, '/mnt/run7/data/derived/features/' + b + '.parquet', d] for a, b, _, d in ref]
        rc, out = self.run_pair(ref, new, header=COVERAGE, name=name)
        self.assertEqual(rc, 0)
        found = cells(out)
        self.assertEqual(len(found), 8)  # no cell is dropped: 2 rows x 4 columns, the path column included
        self.assertTrue(all(c['status'] == 'PASS' for c in found))
        self.assertEqual(summary(out)['summary']['informational'], 0)

    def test_run_root_prefix_is_normalized_in_a_path_column(self):
        name = '2026-12-06_data_summary/coverage_source_rows_2026.csv'
        rc, out = self.run_pair([['2026-01', '${FIN516_DATA_DIR}/derived/f/2026-01.parquet', '5']],
                                [['2026-01', '/tmp/other/derived/f/2026-01.parquet', '5']], header=COVERAGE_2026, name=name)
        self.assertEqual(rc, 0)
        self.assertEqual({c['column'] for c in cells(out)}, {'month', 'path', 'source_rows'})

    def test_path_below_the_root_must_still_match(self):
        name = '2026-12-06_data_summary/coverage_source_rows_2026.csv'
        rc, out = self.run_pair([['2026-01', '${FIN516_DATA_DIR}/derived/f/2026-01.parquet', '5']],
                                [['2026-01', '/tmp/other/derived/g/2026-01.parquet', '5']], header=COVERAGE_2026, name=name)
        self.assertEqual(rc, 1)

    def test_other_files_are_not_normalized(self):
        rc, out = self.run_pair([['2026-01', '${FIN516_DATA_DIR}/derived/a', '5']],
                                [['2026-01', '/tmp/other/derived/a', '5']], header=COVERAGE_2026, name='unrelated.csv')
        self.assertEqual(rc, 1)

    def test_blank_versus_filled_draw_counter_is_informational(self):
        name = '2026-12-05_final23_diag/tables/funding_ols_h5.csv'
        rc, out = self.run_pair([['2021-01', '5', '100', '', ''], ['2021-02', '5', '90', '9999', '9999']],
                                [['2021-01', '5', '100', '9999', '9999'], ['2021-02', '5', '90', '9999', '9999']],
                                header=DRAWS, name=name)
        self.assertEqual(rc, 0)
        info = [c for c in cells(out) if c['status'] == 'INFO']
        self.assertEqual({(c['column'], c['tolerance']) for c in info},
                         {('valid_r2_draws', 'informational_draw_counter'), ('valid_ic_draws', 'informational_draw_counter')})
        self.assertEqual(summary(out)['summary']['failed'], 0)
        self.assertEqual(summary(out)['summary']['informational'], 2)
        self.assertIn('Informational cells: 2', self.report(out))

    def test_summary_lists_informational_cells_on_their_own_line(self):
        import contextlib, io
        sys.path.insert(0, str(PACKAGE/'code/06_paper_assets'))
        import summarize_comparison
        name = '2026-12-05_final23_diag/tables/funding_ols_h5.csv'
        rc, out = self.run_pair([['2021-01', '5', '100', '', '']], [['2021-01', '5', '100', '9999', '9999']], header=DRAWS, name=name)
        with contextlib.redirect_stdout(io.StringIO()) as text:
            summarize_comparison.main([str(out/'cells.csv.gz'), '--summary-only'])
        self.assertIn('informational cells: 2 ', text.getvalue())
        self.assertIn('informational_draw_counter: 2', text.getvalue())

    def summary_text(self, out):
        import contextlib, io
        sys.path.insert(0, str(PACKAGE/'code/06_paper_assets'))
        import summarize_comparison
        with contextlib.redirect_stdout(io.StringIO()) as text:
            summarize_comparison.main([str(Path(out)/'cells.csv.gz'), '--summary-only'])
        return text.getvalue()

    def test_summary_counts_follow_the_status_column(self):
        name = '2026-12-05_final23_diag/tables/funding_ols_h5.csv'
        header = ['period', 'h', 'n', 'valid_r2_draws', 'valid_ic_draws', 'coef', 'beta_x']
        ref = [['2021-01', '5', '100', '', '', '1.0', '2.0'],
               ['2021-02', '5', '90', '9999', '9999', '1.0', '2.0']]
        new = [['2021-01', '5', '100', '9999', '9999', '1.0000000005', '2.5'],
               ['2021-02', '5', '90', '9999', '9999', '1.0', '2.0']]
        rc, out = self.run_pair(ref, new, header=header, name=name)
        self.assertEqual(rc, 1)
        by = {}
        for c in cells(out):
            by.setdefault(c['status'], []).append(c)
        self.assertEqual({k: len(v) for k, v in by.items()}, {'PASS': 11, 'INFO': 2, 'FAIL': 1})
        text = self.summary_text(out)
        self.assertIn('Cells compared   : 14 (10 identical, 1 within tolerance or normalized, 2 informational, 1 failed)', text)
        self.assertIn('PASS, identical  : 10', text)
        self.assertIn('not byte-identical (within tolerance or normalized): 1', text)
        self.assertIn('informational cells: 2 ', text)
        self.assertIn('informational_draw_counter: 2', text)
        self.assertIn('FAIL             : 1', text)
        self.assertNotIn('differing)', text.splitlines()[0])

    def test_draw_counter_only_blank_to_9999_is_informational(self):
        name = '2026-12-05_final23_diag/tables/funding_ols_h5.csv'
        for old, value, status in (('', '9999', 'INFO'), ('', '1234', 'FAIL'), ('', '0', 'FAIL'), ('9998', '9999', 'FAIL')):
            rc, out = self.run_pair([['2021-01', '5', '100', old, '9999']], [['2021-01', '5', '100', value, '9999']],
                                    header=DRAWS, name=name)
            c = [x for x in cells(out) if x['column'] == 'valid_r2_draws'][0]
            self.assertEqual(c['status'], status, (old, value))
            self.assertEqual(rc, 0 if status == 'INFO' else 1)

    def test_draw_counter_expected_values_come_from_the_rule_file(self):
        spec = json.loads(DEFAULT_TOLERANCES.read_text())['informational_draw_counter']
        self.assertEqual((spec['reference'], spec['new']), ('', '9999'))
        known = json.loads((DEFAULT_TOLERANCES.parent/'comparison_known_classes.json').read_text())
        draw = [c for c in known['classes'] if c['id'].startswith('B_')][0]
        for match in draw['match']:
            self.assertEqual((match['reference'], match['new']), (spec['reference'], spec['new']))
            self.assertIn(match['source'], spec['sources'])

    def test_a_different_filled_counter_still_fails(self):
        name = '2026-12-05_final23_diag/tables/funding_ols_h5.csv'
        rc, out = self.run_pair([['2021-02', '5', '90', '9998', '9999']], [['2021-02', '5', '90', '9999', '9999']],
                                header=DRAWS, name=name)
        self.assertEqual((rc, summary(out)['summary']['informational']), (1, 0))

    def test_draw_counter_outside_the_two_files_is_not_informational(self):
        rc, out = self.run_pair([['2021-01', '5', '100', '', '']], [['2021-01', '5', '100', '9999', '9999']],
                                header=DRAWS, name='other_table.csv')
        self.assertEqual(rc, 2)  # both draw columns fail

    def test_registry_evidence_and_note_text_are_informational(self):
        name = '2026-12-04_binance_fees/evidence/source_registry.json'
        reference = {'A0': {'evidence': 'evidence/s.html', 'note': 'short', 'title': 'T'}}
        rebuilt = {'A0': {'evidence': 'evidence/s.txt', 'note': 'a longer note', 'title': 'T'}}
        for side, value in (('a', reference), ('b', rebuilt)):
            path = (self.a if side == 'a' else self.b)/name
            path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))
        out = self.root/'out'
        self.assertEqual(compare(self.a, self.b, out), 0)
        self.assertEqual({c['key'] for c in cells(out) if c['status'] == 'INFO'}, {'/A0/evidence', '/A0/note'})
        self.assertEqual(summary(out)['summary']['informational'], 2)

    def test_registry_title_change_still_fails(self):
        name = '2026-12-04_binance_fees/evidence/source_registry.json'
        for side, title in (('a', 'T'), ('b', 'U')):
            path = (self.a if side == 'a' else self.b)/name
            path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps({'A0': {'title': title}}))
        self.assertEqual(compare(self.a, self.b, self.root/'out'), 1)


@unittest.skipUnless(STAGE.is_dir(), 'early-check stage copies not available')
class EarlyCheckPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.out = {}
        cls.pairs = sorted(p for p in STAGE.iterdir() if (p/'ref').is_dir())
        for pair in cls.pairs:
            out = Path(cls.tmp.name)/pair.name
            compare(pair/'ref', pair/'new', out)
            cls.out[pair.name] = summary(out)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_eleven_pairs(self): self.assertEqual(len(self.pairs), 11)

    def test_every_pair_is_within_tolerance(self):
        self.assertEqual({k: v['summary']['failed'] for k, v in self.out.items() if v['summary']['failed']}, {})

    def test_expected_class_counts_and_informational_items(self):
        acc = self.out['2026-12-03_models_pruning__tables_acceptance_summary.csv']['summary']
        self.assertEqual(acc['class_counts'].get('informational_runtime'), 2)
        self.assertEqual(acc['class_counts'].get('provenance_counter'), 1)
        self.assertEqual(acc['class_counts'].get('rounding_diagnostic'), 5)
        self.assertEqual(acc['informational'], 3)
        ic = self.out['2026-12-02_ic_metrics__tables_period_metrics.csv']
        self.assertEqual(ic['summary']['class_counts']['ci_float64_bootstrap'], 4320)

    def test_extension_classes_carry_their_notes(self):
        for v in self.out.values():
            self.assertTrue(all(n['note'] for n in v['class_notes']))


if __name__ == '__main__': unittest.main()
