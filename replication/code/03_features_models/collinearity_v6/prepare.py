"""Copy v4 source and inject new layers/diagnostics without touching original."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import shutil
HERE=Path(__file__).parent
SRC=HERE.parent/'missing_v4'
shutil.copy2(SRC/'signal_wf_v4.py',HERE/'signal_wf_v4_original.py')
shutil.copy2(SRC/'aggregate_v4.py',HERE/'aggregate_v4_original.py')
s=(SRC/'signal_wf_v4.py').read_text()
s=s.replace("HOR=[1,5,10,30,60]", "HOR=[int(x) for x in os.environ.get('COLLIN_HORIZONS','5,60').split(',')]")
s=s.replace('for h in HOR for a in', 'for h in [1,5,10,30,60] for a in').replace('for h in HOR for n in', 'for h in [1,5,10,30,60] for n in')
s=s.replace('    e=load_dev(RAW,tr+[tm]);', '''    assert all(m in DEV_MONTHS and m<'2026-01' for m in tr+[tm])
    manifest=OUT/'input_manifests';manifest.mkdir(exist_ok=True)
    (manifest/f'{tm}.json').write_text(json.dumps({'months':tr+[tm],'events':[str(ROOT/('dev' if m<'2025' else 'lockbox_2025')/f'{m}.parquet') for m in tr+[tm]],'lags':[str(LAGS/f'{m}.parquet') for m in tr+[tm]]},indent=1))
    e=load_dev(RAW,tr+[tm]);''')
anchor='def build(e,norm,h):'
injection='''from diagnostics import diagnose
CGROUPS={'DEV':GRP['DEV'],'SPOT_LAGS':GRP['B1s'][:5],'PERP_LAGS':GRP['B1s'][5:],'DRV':GRP['DRV'],'FORM_REST':[c for c in GRP['FORM'] if c not in GRP['DRV']],'STATE':GRP['STATE'],'FUND':GRP['FUND']}
_base_layer_groups=layer_groups
def layer_groups(own,own1s=(),oth1s=()):
    r=_base_layer_groups(own,own1s,oth1s)
    full=r['FULL1s']
    assert len(sum(CGROUPS.values(),[]))==len(set(sum(CGROUPS.values(),[])))==len(full)
    assert set(sum(CGROUPS.values(),[]))==set(full)
    for g,cols in CGROUPS.items():
        r['DROP_'+g]=[c for c in full if c not in cols]
        r['ADD_'+g]=list(dict.fromkeys(GRP['B1s']+cols))
        assert not (set(r['DROP_'+g])&set(cols))
    r['DROP_RECENT1S']=[c for c in full if c not in ['s1_1s','p1_1s']]
    return r
LAYERS=['B1s','FULL1s']+['DROP_'+g for g in CGROUPS]+['ADD_'+g for g in CGROUPS]+['DROP_RECENT1S']
ONLY=set(os.environ['WF_LAYERS'].split(',')) if os.environ.get('WF_LAYERS') else set(LAYERS)
'''
s=s.replace(anchor,injection+'\n'+anchor)
needle='                colidx={n:i for i,n in enumerate(names)}'
s=s.replace(needle,needle+'''\n                if os.environ.get('COLLIN_DIAG','1')=='1':
                    diagnose(Ztr,names,layer_groups([])['FULL1s'],CGROUPS,tm,h,'norm' if norm else 'bps',OUT)
''')
# Do not write extra target's predictions or coefficients. Its internal fit is retained for parity.
s=s.replace("            for c in preds:\n", "            preds=preds.drop(columns=[c for c in preds if c.startswith('Y_diff_norm')])\n            for c in preds:\n")
s=s.replace("pd.DataFrame(res).assign(", "pd.DataFrame([r for r in res if r['target']!='Y_diff_norm']).assign(")
s=s.replace("pd.DataFrame(coef).to_csv(", "pd.DataFrame([r for r in coef if r['target']!='Y_diff_norm']).to_csv(")
(HERE/'signal_wf_v6.py').write_text(s)
