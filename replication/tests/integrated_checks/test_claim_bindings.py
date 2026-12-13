"""Check manuscript closure and reject independent empirical-claim mutations."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd

P=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('claim_checks',P/'pipeline/claim_checks.py')
claims=importlib.util.module_from_spec(spec);spec.loader.exec_module(claims)


class Bindings(unittest.TestCase):
    def test_every_ledger_input_has_a_producer(self):
        module_spec=importlib.util.spec_from_file_location('audit_ledger_inputs',P/'pipeline/audit_ledger_inputs.py')
        module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        result=module.audit()
        owners={row['source']:row['stage'] for row in result['inputs']}
        self.assertEqual(owners['2026-12-05_final23_models/tables/feature_loss_summary.csv'],'M')
        self.assertEqual(owners['2026-12-05_delay23/tables/acceptance_numbers.csv'],'T')
        self.assertEqual(owners['2026-12-08_block_sens/tables/block_leg_metrics.csv'],'S2')
        self.assertEqual(owners['catalogue_summary.json'],'E_catalogue')

    def test_all_inventory_lines_are_classified_and_bound(self):
        d=json.loads((P/'pipeline/numeric_literal_classification.json').read_text())
        ids={r['id'] for r in json.loads((P/'ledger_specs.json').read_text())['entries']}
        self.assertEqual(len(d['entries']),d['inventory_lines'])
        for entry in d['entries']:
            self.assertNotEqual(entry['classification'],'review_required')
            self.assertLessEqual(set(entry['ledger_keys']),ids)
            if entry['classification']=='empirical_claim':
                self.assertTrue(entry['ledger_keys'] or entry['checks'])

    def test_monthly_sign_and_funding_limit_mutations_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            monthly=root/'2026-12-08_leg_data/tables/monthly_legs_wide.csv'
            funding=root/'2026-12-05_final23_diag/tables/funding_ols_h5.csv'
            monthly.parent.mkdir(parents=True);funding.parent.mkdir(parents=True)
            m=pd.DataFrame([dict(sample='2026',model='T23',scale='bps',driver='combined',
                                 month=f'2026-{k:02d}',spot_leg_ic=.2,perp_leg_ic=.1) for k in range(1,12)])
            f=pd.DataFrame([dict(period='ALL',h=5,model='OLS',drop='FUND',subset='ALL',
                                 target='Y_'+leg+'_'+scale,delta_ic=.0002,delta_r2=.00001)
                            for leg in ['cs','cp'] for scale in ['bps','norm']])
            def evaluate():
                m.to_csv(monthly,index=False);f.to_csv(funding,index=False)
                with self.assertRaises(RuntimeError):claims.check(root,root/'checks.json')
                return {r['id']:r['passed'] for r in json.loads((root/'checks.json').read_text())['checks']}
            before=evaluate()
            self.assertTrue(before['positive_months']);self.assertTrue(before['funding'])
            m.loc[0,'spot_leg_ic']=-.01
            f.loc[0,'delta_ic']=.002
            after=evaluate()
            self.assertFalse(after['positive_months']);self.assertFalse(after['funding'])


if __name__=='__main__':unittest.main()
