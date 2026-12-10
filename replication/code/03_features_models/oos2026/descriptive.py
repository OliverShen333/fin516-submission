"""OOS descriptive extension: frozen legacy fits and estimators, gated I/O.

Stages are disjoint one-shot computations. December 2025 is reference-only.
The frozen upstream sources and safety.py are never modified.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from safety import BASE, ROOT, COMMIT, authorize, audit, months_between, parser, previous, validate

RESULT = BASE / 'results/2026-12-06_oos2026_desc'
WORK = ROOT / 'wf_v31_oos2026_desc'
RR = BASE / 'results/2026-12-05_rerun23_lead_stability/tables'
CONV = BASE / 'results/2026-12-03_convergence_monthly/tables'
TARGETS = ['Y_cs_norm', 'Y_cp_norm', 'Y_cs_bps', 'Y_cp_bps']
GROUPS = ['all', 'perp_dominant', 'spot_dominant']


def put(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    if path.suffix == '.json':
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    elif path.suffix == '.parquet':
        obj.to_parquet(path, index=False)
    else:
        obj.to_csv(path, index=False)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def functions(path, names, ns):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)


def primitives():
    global np, pd, lead, ic, cv
    import numpy as np
    import pandas as pd
    ns = dict(np=np, pd=pd, TARGETS=TARGETS, LAYERS=['L0','B1s_own','B1s'])
    functions(BASE/'code/final23_models/common.py', ['daily'], ns)
    functions(BASE/'code/regime_v9/common.py', ['corr'], ns)
    functions(BASE/'code/rerun23_lead/common.py', ['samples'], ns)
    ns.update(f23=SimpleNamespace(daily=ns['daily']), rc=SimpleNamespace(corr=ns['corr']))
    functions(BASE/'code/rerun23_lead/ic_increment.py', ['evaluate'], ns)
    ic = ns['evaluate']
    source = ast.parse((BASE/'code/driver_v8/analyze.py').read_text().replace("('diff',bs-bp)", "('diff',bs-bp),('ratio',bs/bp)"))
    exec(compile(ast.Module(body=[n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in ['evaluate','verdict']], type_ignores=[]), 'frozen_RR2_lead', 'exec'), ns)
    lead = ns['evaluate']
    cv = dict(np=np, pd=pd, COLS=['n','sum_D','sum_L','sum_F','F_pos','L_neg'],
              METRICS=['L_bps','F_bps','T_bps','L_ratio','F_ratio','T_ratio','F_positive_share','L_negative_share'], REPS=9999, _weights={})
    functions(BASE/'code/convergence_v12/common.py', ['daily','values','weights','summarize'], cv)


def guarded_io(args):
    original = pd.read_parquet
    paths = []
    allowed_sources=None
    if args.sample=='oos2026':
        import csv
        with (BASE/'results/2026-12-06_oos2026_run/tables/input_manifest.csv').open() as f:
            allowed_sources={p for row in csv.DictReader(f) for p in row['paths'].split(';')}
    def read(p, *a, **kw):
        p = Path(p)
        if args.sample=='oos2026' and p.parent==ROOT/'lags_v4/K5' and p.name.startswith('2026-'):
            p=ROOT/'wf_v30_oos2026/lags/K5'/p.name
        if ROOT in p.parents:
            if allowed_sources is not None and args.output not in p.parents and str(p) not in allowed_sources:
                raise ValueError('DENIED: path absent from prior audited input manifest: '+str(p))
            ms = re.findall(r'(?<!\d)(20\d\d-\d\d)(?!\d)', p.name)
            if ms:
                validate(args.sample, ms)
            if args.sample == 'pseudo2025' and any(t in str(p) for t in ['lockbox_2026','ext2026','wf_v30_oos2026']):
                raise ValueError('DENIED: sealed path '+str(p))
        paths.append(str(p))
        return original(p, *a, **kw)
    pd.read_parquet = read
    return paths


def events(args, months, columns=None):
    validate(args.sample, months)
    ps = [ROOT/('dev' if m<'2025' else 'lockbox_'+m[:4])/(m+'.parquet') for m in months]
    audit(args.output, 'events_'+months[0]+'_'+months[-1], args.sample, months, ps)
    return pd.concat([pd.read_parquet(p, columns=columns) for p in ps], ignore_index=True)


def fit(args):
    """Execute original K5 fitting body; only dates, output, and two layers differ."""
    tm = args.months[args.index]
    dest = args.output/'fits'/tm
    dest.mkdir(parents=True, exist_ok=True)
    token = dest/'started.json'
    put(dict(sample=args.sample, month=tm, job=os.environ['SLURM_JOB_ID']), token)
    src = (BASE/'code/missing_v4/signal_wf_v4.py').read_text()
    src = src.replace("OUTDIR=os.environ.get('WF_OUT','wf_v4_K5');OUT=ROOT/OUTDIR;OUT.mkdir(exist_ok=True)", 'OUT=DESCRIPTIVE_DEST')
    src = src.replace('HOR=[1,5,10,30,60]', 'HOR=[1,5]')
    src = src.replace("k=int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1]!='task' else int(os.environ['SLURM_ARRAY_TASK_ID'])", 'k=0')
    src = src.replace("pd.Period(DEV_MONTHS[-1],freq='M')", "pd.Period(DESCRIPTIVE_END,freq='M')")
    tree = ast.parse(src)
    tree.body = [n for n in tree.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='main')]
    ns = dict(DESCRIPTIVE_DEST=dest, DESCRIPTIVE_END='2025-12' if args.sample=='pseudo2025' else '2026-11')
    exec(compile(tree, 'frozen_legacy_K5_fit', 'exec'), ns)
    ns.update(DEV_MONTHS=previous(tm)+[tm], load_dev=lambda columns, months: events(args, months, columns), ONLY={'B1s_own','B1s'})
    ns['main']()
    metadata = events(args,[tm],['event_id','driver','D'])
    checks=[]
    for h in [1,5]:
        d=pd.read_parquet(dest/'tasks'/f'{tm}_h{h}_main_preds.parquet')
        d=d.merge(metadata,on='event_id',validate='one_to_one')
        if args.sample=='pseudo2025':
            old=pd.read_parquet(ROOT/'wf_v4_K5/tasks'/f'{tm}_h{h}_main_preds.parquet',columns=['event_id']+[t+s for t in TARGETS for s in ['_actual','_L0','_B1s_own','_B1s']])
            checks += compare(d,old,['event_id'],[t+s for t in TARGETS for s in ['_actual','_L0','_B1s_own','_B1s']],tm+f'_h{h}')
        put(d,args.output/'predictions'/f'{tm}_h{h}.parquet')
    put(checks,args.output/'checks'/f'fit_{tm}.json')
    assert all(r['passed'] for r in checks),checks


def compare(new, old, keys, cols, label):
    z=new.merge(old,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    assert len(z)==len(new)==len(old),(label,len(z),len(new),len(old))
    rows=[]
    for c in cols:
        a=pd.to_numeric(z[c+'_new'],errors='coerce').to_numpy(float); b=pd.to_numeric(z[c+'_old'],errors='coerce').to_numpy(float)
        err=np.abs(a-b)
        rows.append(dict(check=label,column=c,cells=len(z),max_abs_diff=float(np.nanmax(err)) if np.isfinite(err).any() else 0.,passed=bool(np.isclose(a,b,rtol=0,atol=1e-9,equal_nan=True).all())))
    return rows


def evaluate(data,h,label):
    r=[]; levels=[]; directions=[]
    for group in GROUPS:
        d=data if group=='all' else data[data.driver==group]
        meta=dict(sample=label,feature_set='legacy',version='A',subset=group)
        out,_=lead(d,h,'K5','A','sample',group)
        r.extend(dict(row,sample=label,feature_set='legacy') for row in out)
        a,b=ic(d,h,meta);levels+=a;directions+=b
    return r,levels,directions


def reference(args):
    assert args.sample=='pseudo2025'
    out=args.result/'reference_v2'; out.mkdir(parents=True,exist_ok=True)
    put(dict(job=os.environ['SLURM_JOB_ID'],sample=args.sample),out/'started.json')
    checks=[]
    for name in ['A_period_r2','A_period_ic_levels','A_period_ic_directions']:
        d=pd.read_csv(RR/(name+'.csv'))
        d=d[(d.feature_set=='legacy')&(d.version=='A')&(((d.period_scheme=='paper5')&(d.period=='P2c'))|((d.period_scheme=='legacy3')&(d.period=='P3')))]
        put(d,out/(name+'.csv'))
    refs=[[],[],[]]
    for h in [1,5]:
        frames=[]
        for tm in months_between('2025-01','2025-12'):
            p=ROOT/'wf_v4_K5/tasks'/f'{tm}_h{h}_main_preds.parquet'
            d=pd.read_parquet(p,columns=['event_id','day']+[t+s for t in TARGETS for s in ['_actual','_L0','_B1s_own','_B1s']])
            d=d.merge(events(args,[tm],['event_id','driver']),on='event_id',validate='one_to_one')
            frames.append(d)
            rr=evaluate(d,h,tm)
            for dst,x in zip(refs,rr):dst.extend(x)
        pooled=evaluate(pd.concat(frames,ignore_index=True),h,'P2c')
        for name,rows in zip(['A_period_r2','A_period_ic_levels','A_period_ic_directions'],pooled):
            old=pd.read_csv(out/(name+'.csv'));old=old[(old.period=='P2c')&(old.horizon==h)]
            keys=['horizon','target_scale','subset']+(['target'] if 'levels' in name else [])
            cols=([c for c in ['inc_spot','inc_perp','diff','ratio'] for c in [c,c+'_ci_lo',c+'_ci_hi']] if name.endswith('r2') else
                  ([c+s for c in ['base_ic','full_ic','delta_ic'] for s in ['','_ci_lo','_ci_hi']] if 'levels' in name else ['delta_ic_spot','delta_ic_perp']+[c+s for c in ['diff','ratio'] for s in ['','_ci_lo','_ci_hi']]))
            checks+=compare(pd.DataFrame(rows),old,keys,cols,'P2c_'+name+f'_h{h}')
    for name,x in zip(['lead','ic_levels','ic_directions'],refs):put(pd.DataFrame(x),out/(name+'_monthly.csv'))
    counts=pd.read_csv(CONV/'composition.csv'); put(counts,out/'composition.csv')
    monthly=pd.read_csv(CONV/'monthly.csv');put(monthly[(monthly.D_bin=='all')&monthly.horizon.isin([1,5])],out/'catch_monthly.csv')
    period=pd.read_csv(CONV/'period.csv');put(period[(period.period=='P2c')&(period.D_bin=='all')&period.horizon.isin([1,5])],out/'catch_P2c.csv')
    # P3 spans a partial month; daily upstream sufficient statistics preserve its exact event slice.
    days=[]
    for tm in months_between('2023-03','2025-12'):
        p=BASE/'results/2026-12-03_convergence_monthly/parts/months'/f'{tm}_daily.parquet'
        d=pd.read_parquet(p);days.append(d[(d.day>='2023-03-22')&(d.D_bin=='all')&d.horizon.isin([1,5])])
    d=pd.concat(days,ignore_index=True)
    p3=[cv['summarize'](x.sort_values('day'),int(h),7,dict(period='P3',horizon=h,driver=g,D_bin='all')) for (h,g),x in d.groupby(['horizon','driver'])]
    put(pd.DataFrame(p3),out/'catch_P3.csv')
    # Counts in the partial start month come from the same h1-qualified event universe.
    e=events(args,['2023-03'],['event_id','day','driver'])
    l=pd.read_parquet(ROOT/'lags_v4/K5/2023-03.parquet',columns=['event_id','hist_ok_h1'])
    e=e.merge(l,on='event_id',validate='one_to_one');e=e[e.hist_ok_h1&(e.day>='2023-03-22')]
    c=counts[counts.month>='2023-04'].groupby('driver',as_index=False).n.sum();c['n']+=c.driver.map(e.driver.value_counts()).fillna(0).to_numpy();c['sample']='P3'
    put(c,out/'composition_P3.csv')
    put(pd.DataFrame(checks),out/'acceptance.csv')
    assert all(r['passed'] for r in checks),checks
    manifest=dict(protocol_commit=COMMIT,sample='pseudo2025',note='December 2025 reference-only; no published A monthly table; monthly reference recomputed from saved legacy predictions',sha256={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    put(manifest,out/'manifest.json')


def verify_reference(args):
    p=args.result/'reference_v2/manifest.json'; m=json.loads(p.read_text())
    assert m['sample']=='pseudo2025' and m['protocol_commit']==COMMIT
    for name,h in m['sha256'].items():assert digest(p.parent/name)==h,name


def summarize(args):
    verify_reference(args)
    put(dict(sample=args.sample,job=os.environ['SLURM_JOB_ID']),args.output/'summary_started.json')
    table=args.result/'tables'/args.sample;checks=[];rows=[[],[],[]]
    for h in [1,5]:
        frames=[]
        for tm in args.months:
            d=pd.read_parquet(args.output/'predictions'/f'{tm}_h{h}.parquet');frames.append(d)
            out=evaluate(d,h,tm)
            for dst,x in zip(rows,out):dst.extend(x)
        out=evaluate(pd.concat(frames,ignore_index=True),h,'overall')
        for dst,x in zip(rows,out):dst.extend(x)
    for name,x in zip(['lead','ic_levels','ic_directions'],rows):
        data=pd.DataFrame(x);put(data,table/(name+'.csv'))
        if args.sample=='pseudo2025':
            ref=pd.read_csv(args.result/'reference_v2'/(name+'_monthly.csv'));ref=ref[ref['sample'].isin(args.months)]
            keys=['sample','horizon','target_scale','subset']+(['target'] if name=='ic_levels' else [])
            cols=[c for c in data.columns if c in ref.columns and (c.startswith(('inc_','diff','ratio','base_ic','full_ic','delta_ic'))) and c not in ['ratio_denominator_ci_contains_zero']]
            checks+=compare(data[data['sample']!='overall'],ref,keys,cols,'monthly_'+name)
    counts=[];catch=[]
    for tm in args.months:
        e=events(args,[tm],['event_id','month','day','sign','driver','D'])
        l=pd.read_parquet(ROOT/'lags_v4/K5'/(tm+'.parquet'),columns=['event_id','hist_ok_h1','ys_h1','yp_h1','ys_h5','yp_h5'])
        e=e.merge(l,on='event_id',validate='one_to_one');e=e[e.hist_ok_h1].copy()
        for g in ['perp_dominant','spot_dominant','balanced']:
            n=int(e.driver.eq(g).sum());counts.append(dict(sample=tm,driver=g,n=n,denominator=len(e),share=n/len(e)))
        for h in [1,5]:
            cs=e.sign.to_numpy(float)*e[f'ys_h{h}'].to_numpy(float);cp=-e.sign.to_numpy(float)*e[f'yp_h{h}'].to_numpy(float)
            spot=e.driver.eq('spot_dominant');e[f'L{h}']=np.where(spot,cs,cp);e[f'F{h}']=np.where(spot,cp,cs)
            for g in GROUPS[1:]:
                d=cv['daily'](e[e.driver==g],h); d['sample']=tm;d['horizon']=h;d['driver']=g;catch.append(d)
    c=pd.DataFrame(counts)
    for g,d in c.groupby('driver'):
        c=pd.concat([c,pd.DataFrame([dict(sample='overall',driver=g,n=int(d.n.sum()),denominator=int(d.denominator.sum()),share=d.n.sum()/d.denominator.sum())])],ignore_index=True)
    put(c,table/'composition.csv')
    days=pd.concat(catch,ignore_index=True);out=[]
    for (h,g),d in days.groupby(['horizon','driver']):
        out.append(cv['summarize'](d.sort_values('day'),int(h),7,dict(sample='overall',horizon=h,driver=g,D_bin='all')))
        for tm,x in d.groupby('sample'):
            out.append(cv['summarize'](x,int(h),3,dict(sample=tm,horizon=h,driver=g,D_bin='all')))
    catch=pd.DataFrame(out);put(catch,table/'catchup.csv')
    if args.sample=='pseudo2025':
        old=pd.read_csv(args.result/'reference_v2/composition.csv');old=old[old.month.isin(args.months)].rename(columns={'month':'sample'})
        checks+=compare(c[c['sample']!='overall'],old,['sample','driver'],['n'],'composition')
        old=pd.read_csv(args.result/'reference_v2/catch_monthly.csv');old=old[old.month.isin(args.months)&old.driver.isin(GROUPS[1:])&(old.period=='P2c')].rename(columns={'month':'sample'})
        cols=[k+s for k in cv['METRICS'] for s in ['','_lo','_hi']]+cv['COLS']
        checks+=compare(catch[catch['sample']!='overall'],old,['sample','horizon','driver'],cols,'catchup_monthly')
    for tm in args.months:
        checks+=json.loads((args.output/'checks'/f'fit_{tm}.json').read_text())
    put(pd.DataFrame(checks),table/'acceptance.csv')
    assert all(r['passed'] for r in checks),checks
    put(dict(passed=True,cells=sum(r['cells'] for r in checks),max_abs_diff=max((r['max_abs_diff'] for r in checks),default=0)),args.output/'ACCEPTED.json')


def main():
    p=parser(__doc__);p.set_defaults(output=WORK,result=RESULT)
    p.add_argument('--stage',choices=['fit','reference','summarize'],required=True);p.add_argument('--index',type=int)
    args=authorize(p.parse_args())
    assert os.environ.get('SLURM_JOB_ID'),'Slurm required'
    args.output=args.output/args.sample
    primitives();paths=guarded_io(args)
    try:
        globals()[args.stage](args)
    finally:
        observed=[m for path in paths for m in re.findall(r'(?<!\d)(20\d\d-\d\d)(?!\d)',Path(path).name)]
        audit(args.output,args.stage+('_'+str(args.index) if args.index is not None else ''),args.sample,sorted(set(args.months+[m for tm in args.months for m in previous(tm)]+observed)),paths)


if __name__=='__main__':main()
