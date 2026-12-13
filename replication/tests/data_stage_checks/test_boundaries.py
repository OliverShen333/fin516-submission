"""Deterministic generated-input boundary, timestamp and duplicate tests (Slurm)."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PACKAGE), str(PACKAGE/'code/02_events/legacy'),str(PACKAGE/'code/01_data')]
os.environ.setdefault('FIN516_WORK_DIR', tempfile.mkdtemp(prefix='fin516-tests-'))


class BoundaryTests(unittest.TestCase):
    def test_catalogue_funnel_is_checked_separately_by_horizon(self):
        import catalogue_summary as summary
        parent = Path(os.environ['FIN516_WORK_DIR'])/'funnel_test'
        parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            data = Path(tmp)/'data'
            results = Path(tmp)/'results'
            stage = data/'derived/stage2_rms_full_v1'
            months = ['2020-01','2020-02']
            for half in [2,3]:
                for month in months:
                    path = stage/'catalogues'/f'rms{half}'/month/(month+'.parquet')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    ids = [f'rms{half}_{month}_1']
                    if half == 2 and month == '2020-01':
                        ids.append('rms2_extra')
                    pd.DataFrame(dict(event_id=ids)).to_parquet(path,index=False)
            with patch.object(summary.config,'DATA_DIR',data), patch.object(summary.config,'RESULTS_DIR',results):
                result = summary.publish(stage,months,[dict(half=2,opened=3),dict(half=3,opened=2)])
                self.assertEqual(result['raw_events'],3)
                funnel = results/'2026-12-01_missing_data_rule/tables/sample_funnel.csv'
                funnel.parent.mkdir(parents=True)
                table = pd.DataFrame(dict(horizon=[1,5],year=[2020,2020],all_events=[3,3]))
                table.to_csv(funnel,index=False)
                owner_bytes = (results/'catalogue_summary.json').read_bytes()
                stage_bytes = (stage/'catalogue_summary.json').read_bytes()
                summary.crosscheck_funnel()
                saved = json.loads((results/'catalogue_funnel_check.json').read_text())
                self.assertEqual(saved['cross_check']['sample_funnel']['status'],'passed')
                self.assertEqual(saved['raw_events'],3)
                # E_catalogue is the only writer of catalogue_summary.json; DS leaves its bytes alone
                self.assertEqual((results/'catalogue_summary.json').read_bytes(),owner_bytes)
                self.assertEqual((stage/'catalogue_summary.json').read_bytes(),stage_bytes)
                self.assertEqual(json.loads(owner_bytes)['cross_check']['sample_funnel']['status'],'pending_downstream')
                table.loc[1,'all_events']=4
                table.to_csv(funnel,index=False)
                with self.assertRaises(AssertionError):
                    summary.crosscheck_funnel()

    def test_atomic_output_failure_preserves_previous_file(self):
        from stage_io import frame, exclusive_file
        parent = Path(os.environ['FIN516_WORK_DIR'])/'atomic_test'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            target = Path(tmp)/'data.csv'
            target.write_text('previous\n')
            class BrokenWriter:
                def to_csv(self, path):
                    Path(path).write_text('partial\n')
                    raise RuntimeError('injected write failure')
            with self.assertRaises(RuntimeError):
                frame(BrokenWriter(),'to_csv',target)
            self.assertEqual(target.read_text(),'previous\n')
            self.assertEqual(list(Path(tmp).iterdir()),[target])
            with self.assertRaises(FileExistsError):
                with exclusive_file(target) as stream:
                    stream.write('replacement\n')
            self.assertEqual(target.read_text(),'previous\n')

    def test_descriptive_range_classification_from_generated_tables(self):
        spec = importlib.util.spec_from_file_location('oos_ranges', PACKAGE/'code/01_data/oos_descriptive.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        parent = Path(os.environ['FIN516_WORK_DIR'])/'generated_descriptive'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            module.R = Path(tmp)
            module.T = module.R/'tables/oos2026'
            module.REF = module.R/'reference_v2'
            module.T.mkdir(parents=True)
            module.REF.mkdir()
            definitions = [('lead','A_period_r2', ['inc_spot','inc_perp','diff','ratio'], {}),
                           ('ic_levels','A_period_ic_levels',['base_ic','full_ic','delta_ic'], {'target':'spot'}),
                           ('ic_directions','A_period_ic_directions',['delta_ic_spot','delta_ic_perp','diff','ratio'], {})]
            for name, oldname, metrics, extra in definitions:
                keys = dict(horizon=5, target_scale='bp', subset='all', **extra)
                current = dict(sample='overall', **keys, **{k:[0.,2.,4.,2.][i] for i,k in enumerate(metrics)})
                pd.DataFrame([current]).to_csv(module.T/(name+'.csv'), index=False)
                old = [dict(period=p, **keys, **{k:v for k in metrics}) for p,v in [('P2c',1.),('P3',3.)]]
                pd.DataFrame(old).to_csv(module.REF/(oldname+'.csv'), index=False)
                pd.DataFrame([dict(current, sample='2025-01')]).to_csv(module.REF/(name+'_monthly.csv'), index=False)
            pd.DataFrame([dict(month='2025-01',driver='perp_dominant',n=2)]).to_csv(module.REF/'composition.csv',index=False)
            pd.DataFrame([dict(sample='P3',driver='perp_dominant',n=4)]).to_csv(module.REF/'composition_P3.csv',index=False)
            pd.DataFrame([dict(sample='overall',driver='perp_dominant',n=1,denominator=2,share=.5)]).to_csv(module.T/'composition.csv',index=False)
            metrics = ['L_bps','F_bps','L_ratio','F_ratio']
            for period,value in [('P2c',1.),('P3',3.)]:
                pd.DataFrame([dict(driver='perp_dominant',horizon=5,**{k:value for k in metrics})]).to_csv(module.REF/f'catch_{period}.csv',index=False)
            row = dict(sample='overall',driver='perp_dominant',horizon=5,**{k:2. for k in metrics})
            pd.DataFrame([row]).to_csv(module.T/'catchup.csv',index=False)
            pd.DataFrame([dict(row, month='2025-01',period='P2c')]).to_csv(module.REF/'catch_monthly.csv',index=False)
            module.compare_tables()
            ranges = pd.read_csv(module.R/'tables/range_comparisons.csv')
            lead = ranges[ranges.analysis.eq('lead')].set_index('metric')
            self.assertEqual(lead.loc['inc_spot','comparison'], 'below')
            self.assertEqual(lead.loc['inc_perp','comparison'], 'within range')
            self.assertEqual(lead.loc['diff','comparison'], 'above')
            self.assertEqual(len(ranges), 17)

    def test_catalogue_carries_active_and_armed_state(self):
        from stage2_rms_full import catalogue_step
        clock = np.arange(1735689500, 1735689800, dtype=np.int64)
        basis = np.resize(np.array([0., 1., 5., 6., 4., 1., -5., -6., -1.]), len(clock))
        arrays = [clock, basis, np.zeros(len(clock)), np.ones(len(clock)),
                  np.ones(len(clock), dtype=bool), np.zeros(len(clock), dtype=bool),
                  np.full(len(clock), 100.), 100*np.exp(basis/10000)]
        initial = np.array([0., 0., 0., 0., 0., 0., 0., 0., 0., -1.])
        whole = catalogue_step(*arrays, initial.copy())
        for split in [2, 3, 99, 100, 101, 299]:
            first = catalogue_step(*(a[:split] for a in arrays), initial.copy())
            second = catalogue_step(*(a[split:] for a in arrays), first[1])
            rows = list(first[0]) + list(second[0])
            # close_month_row is local to the closure month; all event fields match.
            np.testing.assert_array_equal(np.asarray(rows)[:, :12], np.asarray(whole[0])[:, :12])
            np.testing.assert_array_equal(second[1], whole[1])
            self.assertEqual(first[2]+second[2], whole[2])

    def test_millisecond_microsecond_boundary_and_exact_duplicates(self):
        parent = Path(os.environ['FIN516_WORK_DIR']) / 'generated_boundary'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            root = Path(tmp)
            records = []
            for month in ['2024-12', '2025-01', '2026-02']:
                start = pd.Timestamp(month+'-01', tz='UTC').value // 1000
                for market in ['spot', 'perp']:
                    times = [start, start+100000, start+100000, start+1000000, start+1100000]
                    unit = 1 if market == 'spot' and month >= '2025-01' else 1000
                    rows = [[aid, price, 1., aid, aid, timestamp//unit, maker]
                            for aid, price, timestamp, maker in zip([1,2,2,3,4], [100,101,101,102,103], times, [True,False,False,True,False])]
                    if month == '2026-02':
                        rows.insert(4, rows[0].copy())
                    rel = f'{market}/{month}.zip'
                    target = root/'raw'/rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(target, 'w') as archive:
                        archive.writestr(f'BTCUSDT-aggTrades-{month}.csv', pd.DataFrame(rows).to_csv(index=False, header=False))
                    records.append(dict(dataset=f'binance_{market}_aggTrades', date=month, path=rel))
            manifests = root/'data/manifests'
            manifests.mkdir(parents=True)
            (manifests/'all.json').write_text(json.dumps(records))
            (manifests/'through_2026-11.json').write_text(json.dumps(records))
            env = dict(os.environ, FIN516_RAW_ROOT=str(root/'raw'), FIN516_RAW_DIR=str(root/'raw'), FIN516_DATA_DIR=str(root/'data'),
                       FIN516_WORK_DIR=str(root/'work'), FIN516_RESULTS_DIR=str(root/'results'), FIN516_CHUNK_ROWS='2')
            for month in ['2024-12', '2025-01', '2026-02']:
                constructor = 'ext2026_prices.py' if month >= '2026' else 'all_month_prices.py'
                subprocess.run([sys.executable, str(PACKAGE/'code/01_data/legacy'/constructor), month], env=env, check=True)
                tables = []
                for market in ['spot', 'perp']:
                    frame = pd.read_parquet(root/f'data/derived/all_months_v1/prices/{month}/{market}.parquet')
                    self.assertEqual(frame.agg_count.sum(), 4)
                    np.testing.assert_array_equal(frame.agg_count.iloc[:2], [2, 2])
                    np.testing.assert_array_equal(frame.vwap1.iloc[:2], [100.5, 102.5])
                    self.assertTrue(frame.vwap1.iloc[2:].isna().all())
                    expected = pd.Timestamp(month+'-01', tz='UTC').value//1000 + 999999
                    self.assertEqual(frame.grid_us.iloc[0], expected)
                    self.assertEqual(frame.last_us.iloc[0], expected-899999)
                    tables.append(frame)
                pd.testing.assert_frame_equal(tables[0], tables[1], check_exact=True)


if __name__ == '__main__':
    unittest.main()
