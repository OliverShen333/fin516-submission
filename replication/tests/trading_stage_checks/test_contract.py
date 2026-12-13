"""Independent numerical and provenance checks; run inside Slurm."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PACKAGE=Path(__file__).resolve().parents[2]


def _prepare_layout():
    """Create the code compatibility layout the research modules import from (idempotent)."""
    os.environ.setdefault('FIN516_WORK_DIR', tempfile.mkdtemp(prefix='fin516-tests-'))
    sys.path.insert(0, str(PACKAGE))
    import config
    config.prepare_layout()


_prepare_layout()

sys.path.insert(0,str(PACKAGE/'code/03_features_models/oos2026'))
sys.path.insert(0,str(PACKAGE))
import safety


class Authorization(unittest.TestCase):
    def test_rerun_has_no_git_or_token_dependency(self):
        with patch('subprocess.run',side_effect=AssertionError('git called')):
            safety.validate('oos2026',['2025-01','2026-11'],mode='rerun',token_path=Path('/missing'))

    def test_historical_still_requires_token(self):
        with self.assertRaisesRegex(ValueError,'missing unseal token'):
            safety.validate('oos2026',['2026-01'],mode='historical',token_path=Path('/missing'))

    def test_whitelist(self):
        for sample,months in [('pseudo2025',['2026-01']),('oos2026',['2024-12']),('oos2026',['2026-12']),('oos2026',[])]:
            with self.assertRaises(ValueError):safety.validate(sample,months)

    def test_rule_tampering_fails(self):
        original=safety.hashlib.sha256
        class WrongHash:
            def hexdigest(self):return 'wrong'
        with patch.object(safety.hashlib,'sha256',return_value=WrongHash()):
            with self.assertRaisesRegex(ValueError,'hash mismatch'):safety.frozen_spec()


class Numerics(unittest.TestCase):
    def test_prediction_output_is_not_overwritten(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'nested/predictions.parquet'
            safety.atomic_parquet(pd.DataFrame({'event_id':[1],'prediction':[2.]}),path)
            with self.assertRaises(FileExistsError):
                safety.atomic_parquet(pd.DataFrame({'event_id':[1],'prediction':[9.]}),path)
            self.assertEqual(pd.read_parquet(path).prediction.iloc[0],2.)
            self.assertEqual(len(list(path.parent.iterdir())),1)

    def test_metrics_and_weighted_medians(self):
        import numpy as np
        from scipy.stats import pearsonr,spearmanr
        from metrics import moments,values
        from trading import weighted_medians
        x=np.array([1.,1.,3.,4.,6.]);y=np.array([5.,2.,2.,1.,3.])
        actual=values(np.asarray(moments(y,x,np.zeros(5))).sum(1))
        expected=[pearsonr(x,y).statistic,spearmanr(x,y).statistic,1-((y-x)**2).sum()/((y-y.mean())**2).sum(),1-((y-x)**2).sum()/(y*y).sum()]
        np.testing.assert_allclose(actual[:4],expected,atol=1e-12,rtol=0)
        v=np.array([-4.,-1.,0.,2.,9.]);di=np.array([0,0,1,1,2]);weights=np.array([[2,0,1],[0,2,1],[0,0,0],[1,1,1]],dtype=np.int16)
        prefix=np.zeros((5,3),np.int32);prefix[np.arange(5),di]=1;np.cumsum(prefix,axis=0,out=prefix)
        actual=weighted_medians(prefix,weights,v)
        expected=[np.median(np.repeat(v,w[di])) if np.sum(w[di]) else np.nan for w in weights]
        np.testing.assert_allclose(actual,expected,atol=0,rtol=0,equal_nan=True)

    def test_fee_boundaries_and_identity(self):
        import numpy as np
        import pandas as pd
        import trading
        t=pd.to_datetime(['2022-07-08 13:59:59+00:00','2022-07-08 14:00:00+00:00','2023-03-21 23:59:59+00:00','2023-03-22 00:00:00+00:00']).astype('int64')//10**9
        d=pd.DataFrame({'start':t})
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fees=root/'results/2026-12-05_delay23/tables';fees.mkdir(parents=True)
            pd.DataFrame({'scenario':['retail_outside','retail_zero','VIP9_outside','VIP9_zero'],'cost_bp':[28.,8.,11.4,3.4]}).to_csv(fees/'cost_scenarios.csv',index=False)
            pd.DataFrame({'group':['zero_fee','pre_zero_documented','post_zero_documented'],'retail_dated_cost_bp':[8.,28.,28.],'VIP9_dated_cost_bp':[3.4,11.4,11.4]}).to_csv(fees/'period_cost_side_by_side.csv',index=False)
            window=root/'results/2026-12-04_binance_fees/tables';window.mkdir(parents=True)
            pd.DataFrame([{'venue':'spot','pair_scope':'BTCUSDT','start':'2022-07-08 14:00:00+00:00','end':'2023-03-22 00:00:00+00:00'}]).to_csv(window/'zero_fee_windows.csv',index=False)
            with patch.object(trading,'BASE',root):
                c=trading.costs(d,0)
                np.testing.assert_array_equal(c['retail_dated'][0],[28,8,8,28])
                np.testing.assert_array_equal(c['VIP9_dated'][0],[11.4,3.4,3.4,11.4])
                self.assertEqual(trading.costs(d,1)['retail_dated'][0][0],8)
        gross=np.array([1.,2.,-1.,4.]);cost=c['VIP9_dated'][0]
        self.assertAlmostEqual((gross-cost).mean(),gross.mean()-cost.mean(),places=12)

    def test_exact_entry_backward_exit(self):
        import numpy as np
        # Entry at second 1 is unavailable; second 2 enters exactly. The
        # second-4 missing exit uses second 3, never the second-5 quote.
        prices=np.array([[100.,100.],[np.nan,100.],[101.,100.],[102.,99.],[np.nan,np.nan],[900.,900.]])
        valid=np.isfinite(prices)&(prices>0)
        last=np.maximum.accumulate(np.where(valid,np.arange(6)[:,None],-1),axis=0)
        self.assertFalse(valid[1].all())
        np.testing.assert_array_equal(last[4],[3,3])
        for sign in [-1,1]:
            vector=sign*((prices[last[4,0],0]-prices[2,0])/prices[2,0]-(prices[last[4,1],1]-prices[2,1])/prices[2,1])*1e4
            self.assertAlmostEqual(vector,sign*(1/101+1/100)*1e4,places=10)


if __name__=='__main__':unittest.main()
