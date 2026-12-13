"""Policy v4 as a second verdict next to the frozen v3 verdict.

Synthetic cases always run. The early-check pairs (copies of 11 delivered/new file pairs)
run when REPRO_EARLYCHECK_STAGE points at the stage directory (11 pair folders, each with ref/ and new/).
"""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE))
from compare_results import compare, DEFAULT_TOLERANCES, DEFAULT_TOLERANCES_V4

V3_SHA = 'f4ff62bf7101036347a5df53ce7df06f7f6cccafd948d551c271e7bd7daa616e'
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


class Hashes(unittest.TestCase):
    def test_v3_file_is_unchanged(self):
        self.assertEqual(hashlib.sha256(DEFAULT_TOLERANCES.read_bytes()).hexdigest(), V3_SHA)
        self.assertEqual(json.loads(DEFAULT_TOLERANCES_V4.read_text())['extends_sha256'], V3_SHA)

    def test_v4_refuses_a_modified_v3_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp)/'v3.json'; changed.write_text(DEFAULT_TOLERANCES.read_text().replace('"policy_version": 3', '"policy_version": 3 '))
            a = Path(tmp)/'a'; b = Path(tmp)/'b'; write(a/'t.csv', [row()]); write(b/'t.csv', [row()])
            with self.assertRaises(ValueError): compare(a, b, Path(tmp)/'o', changed)
            self.assertEqual(compare(a, b, Path(tmp)/'o3', changed, policy='v3'), 0)


class Bootstrap(Base):
    def test_summation_noise_fails_v3_passes_v4(self):
        rc, out = self.run_pair([row()], [row(lo='1.0000000005', hi='2.000000001')])
        s = summary(out)['summary']
        self.assertEqual(rc, 2); self.assertEqual(s['policies']['v3']['failed'], 2); self.assertEqual(s['policies']['v4']['failed'], 0)
        self.assertEqual(s['project_verdict'], 'FAIL')
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['v3_status'], c['v4_status'], c['v4_class'], c['v4_gate']), ('FAIL', 'PASS', 'ci_float64_bootstrap', 'gate ok'))
        self.assertTrue(c['v4_justification'])

    def test_accept_v4_lists_each_failure_with_class_and_justification(self):
        rc, out = self.run_pair([row()], [row(lo='1.0000000005', hi='2.000000001')], accept_v4=True)
        self.assertEqual(rc, 0)
        report = summary(out)
        self.assertEqual(report['summary']['project_verdict'], 'PASS_ACCEPTED_BY_V4')
        self.assertEqual(report['summary']['v3_failures_accepted_by_v4'], 2)
        self.assertEqual(report['accepted_v3_failures_by_class'][0]['v4_class'], 'ci_float64_bootstrap')
        with gzip.open(out/'accepted_v3_failures.csv.gz', 'rt') as stream: accepted = list(csv.DictReader(stream))
        self.assertEqual(len(accepted), 2)
        self.assertTrue(all(r['v4_class'] == 'ci_float64_bootstrap' and r['v4_justification'] for r in accepted))
        self.assertIn('v3 (primary)', (out/'report.txt').read_text().replace('Policy v3 (primary)', 'v3 (primary)'))

    def test_policy_v3_alone_is_the_old_behaviour(self):
        rc, out = self.run_pair([row()], [row(lo='1.0000000005')], policy='v3')
        self.assertEqual(rc, 1); self.assertNotIn('v4', summary(out)['summary']['policies'])

    def test_difference_above_the_band_still_fails_v4(self):
        rc, out = self.run_pair([row()], [row(lo='1.00000002')], policy='both', accept_v4=True)
        self.assertEqual(rc, 1); self.assertEqual(summary(out)['summary']['policies']['v4']['failed'], 1)

    def test_different_seed_falls_back_to_exact(self):
        rc, out = self.run_pair([row()], [row(lo='1.0000000005', seed='2')], accept_v4=True)
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['v4_status'], c['v4_class']), ('FAIL', 'exact')); self.assertIn('seed differs', c['v4_gate'])
        self.assertEqual(rc, 2)  # seed itself is exact too; ci_lo not accepted

    def test_other_gate_columns_fall_back(self):
        for field, value in [('reps', '999'), ('block', '14'), ('n', '101')]:
            rc, out = self.run_pair([row()], [row(lo='1.0000000005', **{field: value})], accept_v4=True)
            c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
            self.assertEqual((c['v4_status'], c['v4_class']), ('FAIL', 'exact'), field)

    def test_missing_gate_column_falls_back(self):
        header = [h for h in HEADER if h != 'seed']
        keep = lambda r: [v for h, v in zip(HEADER, r) if h != 'seed']
        rc, out = self.run_pair([keep(row())], [keep(row(lo='1.0000000005'))], header=header, accept_v4=True)
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['v4_status'], c['v4_class']), ('FAIL', 'exact')); self.assertIn('missing', c['v4_gate'])

    def test_changed_row_order_falls_back_to_exact(self):
        r1, r2 = row(period='P0'), row(period='P1')
        n1, n2 = row(period='P0', lo='1.0000000005'), row(period='P1')
        rc, out = self.run_pair([r1, r2], [n2, n1], accept_v4=True)
        c = [x for x in cells(out) if x['column'] == 'ci_lo' and x['v3_status'] == 'FAIL'][0]
        self.assertEqual((c['v4_status'], c['v4_class']), ('FAIL', 'exact')); self.assertIn('row order changed', c['v4_gate'])
        self.assertEqual(rc, 1)

    def test_sign_change_fails_both(self):
        rc, out = self.run_pair([row(lo='1e-12')], [row(lo='-1e-12')], accept_v4=True)
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['v3_status'], c['v4_status']), ('FAIL', 'FAIL')); self.assertTrue(c['sign_changed']); self.assertEqual(rc, 1)

    def test_ci_ratio_stays_exact(self):
        rc, out = self.run_pair([row(metric='some_ratio')], [row(metric='some_ratio', lo='1.0000000005')], accept_v4=True)
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['tolerance'], c['v4_class'], c['v4_status']), ('ci_ratio', 'ci_ratio', 'FAIL')); self.assertEqual(rc, 1)

    def test_correlation_and_returns_classes_unchanged(self):
        rc, out = self.run_pair([row(metric='ic', lo='0.5')], [row(metric='ic', lo='0.5004')], accept_v4=True)
        c = [x for x in cells(out) if x['column'] == 'ci_lo'][0]
        self.assertEqual((c['v3_status'], c['v4_status'], c['v4_class']), ('PASS', 'PASS', 'ci_correlation')); self.assertEqual(rc, 0)

    def test_point_value_keeps_analytic_rule(self):
        rc, out = self.run_pair([row()], [row(value='0.50000001')], accept_v4=True)
        self.assertEqual(rc, 1)


ACC = ['validation_months', 'm0_parity_pass', 'max_m0_ulp', 'max_m0_pre_serialization_abs', 'max_m0_pre_serialization_relative',
       'max_m0_float64_reference_abs', 'max_m0_float64_reference_relative', 'candidate_count', 'model_fit_calls',
       'selection_fit_calls_including_pilot', 'wall_max_s', 'rss_max_mb']
ACC_REF = ['60', 'False', '842.0', '9.44e-07', '9.8e-05', '1.41e-09', '9.8e-05', '16824', '65854', '16368', '4384.14', '3779.56']


class Diagnostics(Base):
    def acceptance(self, **new):
        ref = dict(zip(ACC, ACC_REF)); mine = dict(ref, **new)
        return self.run_pair([[ref[c] for c in ACC]], [[mine[c] for c in ACC]], header=ACC, name='acceptance_summary.csv', accept_v4=True)

    def by_column(self, out): return {c['column']: c for c in cells(out)}

    def test_runtime_columns_are_info_and_listed(self):
        rc, out = self.acceptance(wall_max_s='3782.72', rss_max_mb='3846.74')
        c = self.by_column(out)
        for name in ('wall_max_s', 'rss_max_mb'):
            self.assertEqual((c[name]['v3_status'], c[name]['v4_status'], c[name]['v4_class']), ('FAIL', 'INFO', 'informational_runtime'))
            self.assertTrue(c[name]['delta'] and c[name]['reference'] and c[name]['new'])
        self.assertEqual(rc, 0); self.assertEqual(summary(out)['summary']['policies']['v4']['info'], 3)  # wall, rss and the (identical) provenance counter; M0 diagnostics are v4-pass, not INFO

    def test_provenance_counter_is_info_with_explanation(self):
        rc, out = self.acceptance(selection_fit_calls_including_pilot='14880')
        c = self.by_column(out)['selection_fit_calls_including_pilot']
        self.assertEqual((c['v3_status'], c['v4_status'], c['v4_class']), ('FAIL', 'INFO', 'provenance_counter'))
        self.assertIn('248', c['v4_explanation']); self.assertEqual(rc, 0)

    def test_other_calls_counters_are_exact(self):
        rc, out = self.acceptance(model_fit_calls='65855')
        c = self.by_column(out)['model_fit_calls']
        self.assertEqual((c['v4_status'], c['v4_class']), ('FAIL', 'exact')); self.assertEqual(rc, 1)

    def test_m0_diagnostics_one_sided(self):
        rc, out = self.acceptance(max_m0_ulp='9.0', max_m0_pre_serialization_relative='6.2e-07', max_m0_float64_reference_relative='6.2e-07')
        c = self.by_column(out)
        self.assertEqual((c['max_m0_ulp']['v3_status'], c['max_m0_ulp']['v4_status'], c['max_m0_ulp']['v4_class']), ('FAIL', 'PASS', 'rounding_diagnostic'))
        self.assertEqual(rc, 0)
        rc, out = self.acceptance(max_m0_ulp='843.0')
        self.assertEqual((self.by_column(out)['max_m0_ulp']['v4_status'], rc), ('FAIL', 1))

    def test_m0_parity_flag_and_protocol_values_stay_strict(self):
        rc, out = self.acceptance(m0_parity_pass='True')
        self.assertEqual((self.by_column(out)['m0_parity_pass']['v4_status'], rc), ('FAIL', 1))
        rc, out = self.acceptance(validation_months='61')
        self.assertEqual(rc, 1)

    def test_printed_macro_and_display_stay_strict(self):
        header = ['id', 'value', 'macro', 'display']
        rc, out = self.run_pair([['k1', '1', '\\v{1.23}', '1.23']], [['k1', '1', '\\v{1.24}', '1.24']], header=header, name='table.csv', accept_v4=True)
        self.assertEqual(rc, 2)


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

    def test_v3_reproduces_2569_failures(self):
        failures = {k: v['summary']['policies']['v3']['failed'] for k, v in self.out.items()}
        self.assertEqual(sum(failures.values()), 2569)
        self.assertEqual(failures['2026-12-02_ic_metrics__tables_period_metrics.csv'], 2563)
        self.assertEqual(failures['2026-12-03_models_pruning__tables_acceptance_summary.csv'], 6)

    def test_v4_has_no_failure_and_the_expected_info_items(self):
        self.assertEqual(sum(v['summary']['policies']['v4']['failed'] for v in self.out.values()), 0)
        acc = self.out['2026-12-03_models_pruning__tables_acceptance_summary.csv']['summary']['policies']['v4']
        self.assertEqual(acc['class_counts'].get('informational_runtime'), 2)
        self.assertEqual(acc['class_counts'].get('provenance_counter'), 1)
        self.assertEqual(acc['class_counts'].get('rounding_diagnostic'), 5)
        self.assertEqual(acc['info'], 3)
        ic = self.out['2026-12-02_ic_metrics__tables_period_metrics.csv']
        self.assertEqual(ic['summary']['v3_failures_accepted_by_v4'], 2563)
        self.assertEqual(ic['summary']['policies']['v4']['class_counts']['ci_float64_bootstrap'], 4320)

    def test_all_6_plus_2563_v3_failures_are_accepted_with_justification(self):
        self.assertEqual(sum(v['summary']['v3_failures_accepted_by_v4'] for v in self.out.values()), 2569)
        for v in self.out.values():
            self.assertTrue(all(a['v4_justification'] for a in v['first_accepted_v3_failures']))


if __name__ == '__main__': unittest.main()
