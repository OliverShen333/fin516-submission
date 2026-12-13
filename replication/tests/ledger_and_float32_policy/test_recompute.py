"""Small independent mutation fixtures; execute under Slurm."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

PACKAGE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PACKAGE))
from recompute_ledger import Computer,recompute,used_keys
from compare_results import compare,category


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.protocol=self.root/'protocol.json';self.protocol.write_text('{"methods":{"purge_s":3600}}')
        self.cell=dict(source='input.csv',op='cell',column='point',filters={'sample':'A'})
        self.specs=[dict(id='point',unit='correlation',expression=self.cell,
                        ci=[dict(self.cell,column='lo'),dict(self.cell,column='hi')],format=dict(kind='f',digits=3)),
                    dict(id='den',unit='count',expression=dict(self.cell,column='den'),format=dict(kind='f',digits=0)),
                    dict(id='ratio',unit='ratio',expression=dict(op='div',args=[{'ref':'point'},{'ref':'den'}]),format=dict(kind='f',digits=3))]
        self.write()

    def tearDown(self):self.temp.cleanup()

    def write(self,point='0.4',lo='0.3',hi='0.5',den='2',duplicate=False):
        text='sample,point,lo,hi,den\n'+','.join(['A',point,lo,hi,den])+'\n'
        if duplicate:text+=','.join(['A',point,lo,hi,den])+'\n'
        (self.root/'input.csv').write_text(text)

    def compute(self):return Computer(self.root,self.specs,self.protocol)

    def test_point_ci_and_denominator_propagate(self):
        a=self.compute();self.assertEqual(str(a.compute('ratio')['value']),'0.2')
        self.write(point='0.6')
        b=self.compute();self.assertEqual(str(b.compute('point')['value']),'0.6')
        self.assertEqual(str(b.compute('ratio')['value']),'0.3')
        self.write(lo='0.2')
        self.assertEqual(str(self.compute().compute('point')['ci_lo']),'0.2')
        self.assertEqual(str(self.compute().compute('point')['ci_hi']),'0.5')
        self.write(hi='0.7')
        self.assertEqual(str(self.compute().compute('point')['ci_hi']),'0.7')
        self.assertEqual(str(self.compute().compute('point')['ci_lo']),'0.3')
        self.write(den='4');self.assertEqual(str(self.compute().compute('ratio')['value']),'0.1')

    def test_zero_duplicate_missing_nonfinite_and_reversed_fail(self):
        for kwargs in [dict(den='0'),dict(duplicate=True),dict(point='NaN'),dict(lo='0.6')]:
            self.write(**kwargs)
            with self.assertRaises(ValueError):self.compute().compute('ratio')
        (self.root/'input.csv').unlink()
        with self.assertRaises(ValueError):self.compute().compute('point')

    def test_cycles_and_escape_fail(self):
        self.specs[0]['expression']={'ref':'ratio'}
        with self.assertRaises(ValueError):self.compute().compute('point')
        self.specs[0]['expression']=dict(self.cell,source='../outside.csv')
        with self.assertRaises(ValueError):self.compute().compute('point')

    def test_atomic_output_and_macros(self):
        layout={'ledger_macros.tex':[dict(id='point',prefix=r'\csname point\endcsname{',suffix='}\n')]}
        specpath=self.root/'specs.json';specpath.write_text(json.dumps(dict(schema_version=1,entries=self.specs,macro_files=layout)))
        recompute(self.root,specpath,self.root/'ledger',self.protocol)
        self.assertIn('0.400',(self.root/'ledger/ledger_macros.tex').read_text())
        self.assertTrue((self.root/'ledger/computation_hashes.json').is_file())
        with self.assertRaises(FileExistsError):recompute(self.root,specpath,self.root/'ledger',self.protocol)
        self.write(point='0.6')
        recompute(self.root,specpath,self.root/'changed',self.protocol)
        self.assertIn('0.600',(self.root/'changed/ledger_macros.tex').read_text())
        self.write(den='0')
        with self.assertRaises(ValueError):recompute(self.root,specpath,self.root/'bad',self.protocol)
        self.assertFalse((self.root/'bad').exists())

    def test_comparison_detects_changed_count_and_ci(self):
        a=self.root/'a';b=self.root/'b';a.mkdir();b.mkdir()
        (a/'ledger.csv').write_text('id,value,ci_lo,ci_hi,unit\nresult.n,10,,,count\nresult.ic,0.4,0.3,0.5,correlation\n')
        (b/'ledger.csv').write_text('id,value,ci_lo,ci_hi,unit\nresult.n,11,,,count\nresult.ic,0.4,0.2,0.5,correlation\n')
        self.assertEqual(compare(a,b,self.root/'comparison'),2)

    def test_macro_wrapper_closure(self):
        (self.root/'sections').mkdir()
        (self.root/'sections/section.tex').write_text(r'\providecommand{\stackci}[1]{\num{#1}\numci{#1}}'+'\n'+r'\stackci{extra.key} \num{direct.key} % \num{comment.key}')
        self.assertEqual(used_keys(self.root),{'extra.key','direct.key'})

    def test_json_constants_and_missing_keys_compare_exactly(self):
        a=self.root/'a';b=self.root/'b';a.mkdir();b.mkdir()
        (a/'protocol.json').write_text('{"purge_s":3600,"layers":[12,4]}')
        (b/'protocol.json').write_text('{"purge_s":3601,"layers":[12]}')
        self.assertEqual(compare(a,b,self.root/'comparison'),2)

    def test_endpoint_classes_do_not_apply_blanket_ratio_tolerance(self):
        self.assertEqual(category('block.csv','lo',{'statistic':'lead_ratio'}),'ci_ratio')
        self.assertEqual(category('metrics.csv','ic_lo',{}),'ci_correlation')
        self.assertEqual(category('metrics.csv','r2_lo',{}),'ci_other')
        self.assertEqual(category('trading.csv','lo',{}),'ci_returns_bp')


if __name__=='__main__':unittest.main()
