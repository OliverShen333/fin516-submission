"""Compare result CSV cells and JSON leaves, without refreshing a baseline."""
from pathlib import Path
import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import gzip
import json
import re
import struct

PACKAGE = Path(__file__).resolve().parent
DEFAULT_TOLERANCES = PACKAGE / 'code/06_paper_assets/comparison_tolerances.json'
DEFAULT_TOLERANCES_V4 = PACKAGE / 'code/06_paper_assets/comparison_tolerances_v4.json'
V4_CLASSES = ('ci_float64_bootstrap', 'informational_runtime', 'provenance_counter', 'rounding_diagnostic')
FLOAT32_RULE = 'float32_locked_fit_predictions_reference_ulp_or_analytic_floor'
IDENTITY = {'id','month','year','period','sample','sample/period','model','scale','target','role','driver',
            'h','horizon','L','theta','scenario','scope','group','group_type','metric','statistic','feature',
            'drop','subset','scheme','version','variant','D_bin','D_quartile','bin','axis','leg','reference',
            'base','event_type','block_days','param','width','row','case','threshold','quantile','top_fraction',
            'source','target_D_distribution','comparison','bins','layer','predictor','component','term',
            'market','date','start_utc','end_exclusive_utc','target_scale','normalization','kind','name',
            'protocol','key','feature_set','rule','entry','quantity','half','cut','event_date','window_days','side',
            'feature1','feature2','event_id','account','analysis','kappa_bp','z_bin','mode','bin_variable',
            'bin_scheme','quartile','ic_method','variable','reference_sample'}


def numeric(value):
    try: return Decimal(value)
    except (InvalidOperation, TypeError): return None


def float32_ulp_distance(a,b):
    """Count adjacent finite IEEE binary32 values; both signed zeros are equal."""
    def ordered(value):
        bits=struct.unpack('>I',struct.pack('>f',float(value)))[0]
        if bits & 0x7f800000 == 0x7f800000:raise ValueError('Nonfinite float32 prediction')
        magnitude=bits & 0x7fffffff
        return 0x80000000-magnitude if bits & 0x80000000 else 0x80000000+magnitude
    return abs(ordered(a)-ordered(b))


def float32_reference_ulp(value):
    """Spacing at the reference magnitude, including zero and max finite binary32."""
    bits=struct.unpack('>I',struct.pack('>f',abs(float(value))))[0]
    if bits & 0x7f800000 == 0x7f800000:raise ValueError('Nonfinite float32 reference')
    reference=struct.unpack('>f',struct.pack('>I',bits))[0]
    neighbor_bits=bits-1 if bits==0x7f7fffff else bits+1
    neighbor=struct.unpack('>f',struct.pack('>I',neighbor_bits))[0]
    return Decimal.from_float(abs(neighbor-reference))


def category(path, column, row, unit='', repeat=False):
    if repeat: return 'exact'
    text = ' '.join([column, row.get('id',''),row.get('metric',''),row.get('statistic','')]).lower()
    if column in IDENTITY or unit in ('count','events','seconds') or re.search(r'(^|[._])(n|count|seed|reps|days|events|eligible|purge|window)([._]|$)', text): return 'exact'
    if column in ('coef','coefficient','beta','intercept') or 'coef' in Path(path).stem:return 'analytic'
    if 'funding_stats' in path or row.get('id','').startswith('p81.'): return 'funding'
    if column in ('ci_lo','ci_hi','lo','hi') or re.search(r'_(lo|hi)$', column):
        if 'ratio' in text or unit == 'ratio' or 'ratio' in Path(path).stem: return 'ci_ratio'
        if 'r2' in text: return 'ci_other'
        if any(k in text for k in ['mean','median','return','spread']) or unit == 'bp' or any(k in Path(path).stem for k in ['gross','trading']): return 'ci_returns_bp'
        if unit == 'correlation' or 'ic' in text or 'corr' in text or 'ic' in row: return 'ci_correlation'
        return 'ci_other'
    if any(k in row.get('model','').upper() for k in ['N23','MLP','NN']) or '.NN.' in row.get('id','') or 'gmlp' in path or 'mlp_v' in path: return 'neural'
    return 'analytic'


def load_v4_rules(v3_rules, tolerances_v4):
    """Policy v4 document merged over the v3 rules. v3 is never edited; the declared base hash is reported."""
    document = json.loads(Path(tolerances_v4).read_text())
    if document.get('policy_version') != 4: raise ValueError('Not a policy v4 document')
    merged = dict(v3_rules)
    for name in V4_CLASSES: merged[name] = document[name]
    return document, merged


def _tokens(column): return [t for t in re.split(r'[._]', column.lower()) if t]


def v4_special_class(rules4, path, column, a, b, unit):
    """Name of a v4-only class that claims this cell, else None. Order: counter, diagnostic, runtime."""
    if column in IDENTITY or a is None or b is None: return None
    if column in rules4['provenance_counter']['columns']: return 'provenance_counter'
    if column in rules4['rounding_diagnostic']['columns']: return 'rounding_diagnostic'
    spec = rules4['informational_runtime']; tokens = _tokens(column)
    if set(tokens) & set(spec['excluded_tokens']): return None
    if Path(path).name in spec['files'] and numeric(a) is not None and numeric(b) is not None: return 'informational_runtime'
    if set(tokens) & set(spec['name_tokens']): return 'informational_runtime'
    if spec['seconds_token'] in tokens and unit == spec['seconds_token_requires_unit']: return 'informational_runtime'
    return None


def ci_gate(rules4, ctx, column):
    """None when the bootstrap gate holds, else the reason it fails (the cell then falls back to exact)."""
    gate = rules4['ci_float64_bootstrap']['gate']
    if ctx is None: return 'no row context'
    if not ctx['order_same']: return 'row order changed'
    ar, br = ctx['ar'], ctx['br']
    for name in gate['equal_columns']:
        names = gate['reps_column_names'] if name == 'reps' else [name]
        found = [c for c in names if c in ctx['columns_ref'] and c in ctx['columns_new']]
        if not found: return f'gate column {name} is missing'
        for c in found:
            if ar.get(c) != br.get(c): return f'{c} differs ({ar.get(c)} -> {br.get(c)})'
    for c in ctx['identity']:
        if ar.get(c) != br.get(c): return f'identity column {c} differs'
    return None


def decide(a, b, tolerance, one_sided=False):
    """Numeric acceptance of one cell: (passed, delta, sign_changed, reason). Text cells compare equal."""
    x, y = numeric(a), numeric(b)
    if a is None or b is None: return False, '', False, 'Missing value'
    if x is None or y is None or not x.is_finite() or not y.is_finite(): return a == b, '', False, ''
    band = Decimal(str(tolerance['atol'])) + Decimal(str(tolerance['rtol'])) * abs(x)
    passed = (y - x <= band) if one_sided else abs(y - x) <= band
    sign = (x < 0 < y) or (y < 0 < x)
    return passed and not sign, str(y - x), sign, 'Sign changed; explicit review required' if sign else ''


def v4_evaluate(rules4, merged, path, column, a, b, v3_rule, v3_passed, ctx, repeat):
    """Policy v4 verdict of one cell. Outside the four v4 classes it equals the v3 verdict."""
    out = dict(status='PASS' if v3_passed else 'FAIL', cls=v3_rule, reason='', justification='', gate='', explanation='')
    if repeat or v3_rule == FLOAT32_RULE or column in ('macro', 'display'): return out
    unit = ctx['ar'].get('unit', '') if ctx else ''
    special = v4_special_class(rules4, path, column, a, b, unit)
    if special == 'provenance_counter':
        spec = rules4[special]; passed, delta, sign, reason = decide(a, b, merged['exact'])
        return dict(out, status='INFO', cls=special, justification=spec['justification'], explanation=spec['explanation'],
                    reason='' if passed else 'Provenance counter differs (informational)')
    if special == 'informational_runtime':
        return dict(out, status='INFO', cls=special, justification=rules4[special]['justification'], reason='Run-time or memory measurement (informational)')
    if special == 'rounding_diagnostic':
        spec = rules4[special]; passed, delta, sign, reason = decide(a, b, spec, one_sided=True)
        return dict(out, status='PASS' if passed else 'FAIL', cls=special, reason=reason or ('' if passed else 'New diagnostic is larger than the reference beyond the analytic tolerance'),
                    justification=spec['justification'] if (passed and a != b) else '')
    text = ' '.join([column, ctx['ar'].get('id', ''), ctx['ar'].get('metric', ''), ctx['ar'].get('statistic', '')]).lower() if ctx else column.lower()
    if v3_rule == 'analytic' and set(rules4['exact_counter_tokens']) & set(re.split(r'[._ ]', text)):
        passed, delta, sign, reason = decide(a, b, merged['exact'])
        return dict(out, status='PASS' if passed else 'FAIL', cls='exact', reason=reason or ('' if passed else 'Counter must be exact'))
    if v3_rule == 'ci_other' and column in rules4['ci_float64_bootstrap']['columns']:
        why = ci_gate(rules4, ctx, column)
        if why:
            passed, delta, sign, reason = decide(a, b, merged['exact'])
            return dict(out, status='PASS' if passed else 'FAIL', cls='exact', gate='gate failed: '+why, reason=reason or ('' if passed else 'Bootstrap gate failed; exact required: '+why))
        spec = rules4['ci_float64_bootstrap']; passed, delta, sign, reason = decide(a, b, spec)
        return dict(out, status='PASS' if passed else 'FAIL', cls='ci_float64_bootstrap', gate='gate ok', reason=reason,
                    justification=spec['justification'] if (passed and a != b) else '')
    return out


def load(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream); rows = list(reader); columns = reader.fieldnames
    keys = [k for k in columns if k in IDENTITY]
    # A schema must identify a row independently of measured values. Ambiguity is a failure.
    indexed = {}
    for row in rows:
        key = json.dumps([row[k] for k in keys], separators=(',',':'))
        if key in indexed: raise ValueError(f'Nonunique identity columns {keys} in {path}')
        indexed[key] = row
    return columns, keys, indexed


def compare(reference, new, out, tolerances=DEFAULT_TOLERANCES, repeat=False, reference_pdf=None, float32_predictions=None,
            policy='both', tolerances_v4=DEFAULT_TOLERANCES_V4, accept_v4=False, reference_inventory=False):
    """Compare two result trees under policy v3 (primary), v4 (second verdict) or both in one pass.

    Returns the number of failures that decide the exit status: v3 failures (policy v3 or both), v4 failures
    (policy v4), or with accept_v4 only the v3 failures that v4 does not pass with a recorded justification."""
    if policy not in ('v3','v4','both'):raise ValueError('policy must be v3, v4 or both')
    reference,new,out = map(Path,(reference,new,out));out.mkdir(parents=True,exist_ok=True)
    rules=json.loads(Path(tolerances).read_text()); failures=[];count=0;failed=0;ulp_only_passes=0;floor_passes=0
    v3_sha=hashlib.sha256(Path(tolerances).read_bytes()).hexdigest()
    rules4=merged=None;failed4=0;info4=0;accepted_count=0;failures4=[];accepted_sample=[];class_counts={};accepted_classes={}
    if policy!='v3':
        rules4,merged=load_v4_rules(rules,tolerances_v4)
        if v3_sha!=rules4['extends_sha256']:raise ValueError('Policy v4 extends a different v3 file: '+rules4['extends_sha256']+' != '+v3_sha)
    accepted_stream=gzip.open(out/'accepted_v3_failures.csv.gz','wt',encoding='utf-8',newline='') if policy!='v3' else None
    accepted_writer=None
    declarations=json.loads(Path(float32_predictions).read_text()) if float32_predictions else {'schema_version':1,'files':{}}
    if declarations.get('schema_version') != 1:raise ValueError('Unsupported prediction declaration schema')
    prediction_files=declarations['files']
    for path,spec in prediction_files.items():
        if Path(path).is_absolute() or '..' in Path(path).parts:raise ValueError('Prediction paths must be relative')
        if spec.get('dtype')!='float32' or not re.fullmatch('[0-9a-f]{64}',spec.get('locked_fit_sha256','')):
            raise ValueError('Float32 rule requires explicit dtype and locked fit SHA256 provenance')
        if Path(path).suffix=='.csv' and not spec.get('columns'):raise ValueError('Declare prediction columns explicitly')
        if set(spec.get('columns',[])) & {'ic','rank_ic','r2','r2_train','r2_centered','value','coef','coefficient','beta','intercept','macro','display','ci_lo','ci_hi','mean','mean_g','mean_net'}:
            raise ValueError('Prediction ULP rule cannot be applied to coefficients, metrics or printed table cells')
        if any(c in IDENTITY or c.endswith(('_lo','_hi')) or re.search(r'(^|_)(ic|r2|rank_ic|coef|coefficient|beta|intercept|mean|median|std|count|n)(_|$)',c) for c in spec.get('columns',[])):
            raise ValueError('Prediction ULP rule cannot be applied to identity, metric or interval columns')
    json_stream=gzip.open(out/'cells.jsonl.gz','wt',encoding='utf-8')
    csv_stream=gzip.open(out/'cells.csv.gz','wt',encoding='utf-8',newline='')
    writer=None
    ref_files={str(p.relative_to(reference)):p for p in reference.rglob('*') if p.is_file() and p.suffix in ('.csv','.json')}
    new_files={str(p.relative_to(new)):p for p in new.rglob('*') if p.is_file() and p.suffix in ('.csv','.json')}
    for path in prediction_files:
        if Path(path).suffix not in ('.csv','.npy'):raise ValueError('Prediction declarations support CSV columns or NPY arrays')
        if (reference/path).is_file():ref_files[path]=reference/path
        if (new/path).is_file():new_files[path]=new/path
    if reference_inventory and not ref_files:
        raise ValueError('Reference inventory has no comparable files: ' + str(reference))
    def emit(path,key,column,a,b,rule='exact',reason='',ctx=None):
        nonlocal count,failed,writer,ulp_only_passes,floor_passes,failed4,info4,accepted_count,accepted_writer
        tolerance=rules[rule];x,y=numeric(a),numeric(b);delta='';passed=False;sign_changed=False;ulp_distance=None;ulp_only=False;floor_pass=False;reference_ulp=None;prediction_delta=None
        if a is not None and b is not None:
            if x is not None and y is not None and x.is_finite() and y.is_finite():
                delta=str(y-x);passed=abs(y-x)<=Decimal(str(tolerance['atol']))+Decimal(str(tolerance['rtol']))*abs(x)
                if rule==FLOAT32_RULE:
                    ulp_distance=float32_ulp_distance(a,b)
                    reference_ulp=float32_reference_ulp(a)
                    a32=struct.unpack('>f',struct.pack('>f',float(a)))[0]
                    b32=struct.unpack('>f',struct.pack('>f',float(b)))[0]
                    prediction_delta=abs(b32-a32)
                    ulp_ok=prediction_delta<=float(reference_ulp)*tolerance['max_float32_ulps']
                    floor_ok=Decimal.from_float(prediction_delta)<=Decimal(str(tolerance['absolute_floor']))
                    passed=ulp_ok or floor_ok
                    # Exclusive counts: differences within the analytic floor are
                    # floor passes; ULP-only means the ULP rule was necessary.
                    floor_pass=floor_ok and x!=y
                    ulp_only=ulp_ok and not floor_ok and x!=y
                    if ulp_only:reason='ULP-only prediction pass; downstream metrics and printed digits retain original gates'
                    if floor_pass:reason='Absolute-floor prediction pass; downstream metrics and printed digits retain original gates'
                sign_changed=(x<0<y or y<0<x)
                if sign_changed and rule!=FLOAT32_RULE:passed=False;reason='Sign changed; explicit review required'
            else: passed=a==b
        if rule==FLOAT32_RULE and (x is None or y is None or not x.is_finite() or not y.is_finite()):
            passed=False;reason='Nonfinite or nonnumeric float32 prediction'
        if column in ('macro','display'):
            passed=a is not None and b is not None and a==b
            if not passed:reason='Printed digit or formatting changed; explicit review required'
        ulp_only=ulp_only and passed
        floor_pass=floor_pass and passed
        ulp_only_passes+=int(ulp_only)
        floor_passes+=int(floor_pass)
        record=dict(status='PASS' if passed else 'FAIL',source=path,key=key,column=column,
                            reference=a,new=b,delta=delta,tolerance=rule,atol=tolerance['atol'],rtol=tolerance['rtol'],
                            absolute_floor=tolerance.get('absolute_floor'),
                            printed_changed=(a!=b),sign_changed=sign_changed,reason=reason,
                            float32_ulp_distance=ulp_distance,ulp_only_pass=ulp_only,
                            float32_reference_ulp=str(reference_ulp) if reference_ulp is not None else None,absolute_floor_pass=floor_pass,
                            float32_abs_delta=prediction_delta,
                            provenance=dict(reference=str(reference/path),new=str(new/path),locked_fit_sha256=prediction_files.get(path,{}).get('locked_fit_sha256')))
        v3_status=record['status']
        v4=dict(status='',cls='',reason='',justification='',gate='',explanation='')
        if policy!='v3':
            v4=v4_evaluate(rules4,merged,path,column,a,b,rule,passed,ctx,repeat)
            class_counts[v4['cls']]=class_counts.get(v4['cls'],0)+1
        record.update(v3_status=v3_status if policy!='v4' else '',v4_status=v4['status'],v4_class=v4['cls'],
                      v4_atol=merged[v4['cls']].get('atol','') if v4['cls'] else '',v4_rtol=merged[v4['cls']].get('rtol','') if v4['cls'] else '',
                      v4_reason=v4['reason'],v4_gate=v4['gate'],v4_justification=v4['justification'],v4_explanation=v4['explanation'],
                      accepted_by_v4=False)
        if policy=='v4':record['status']=v4['status']
        count+=1
        accepted=(policy!='v4' and not passed and v4['status'] in ('PASS','INFO') and bool(v4['justification']))
        record['accepted_by_v4']=accepted
        counted_failure=(not passed) if policy!='v4' else v4['status']=='FAIL'
        if policy!='v3':
            if v4['status']=='FAIL':
                failed4+=1
                if len(failures4)<30:failures4.append(record)
            if v4['status']=='INFO':info4+=1
        if accepted:
            accepted_count+=1;accepted_classes[(v4['cls'],v4['justification'])]=accepted_classes.get((v4['cls'],v4['justification']),0)+1
            if len(accepted_sample)<30:accepted_sample.append({k:record[k] for k in ('source','key','column','reference','new','delta','v4_class','v4_justification')})
            row=dict(source=path,key=key,column=column,reference=a,new=b,delta=delta,v3_reason=record['reason'],v4_class=v4['cls'],v4_status=v4['status'],v4_gate=v4['gate'],v4_justification=v4['justification'])
            if accepted_writer is None:accepted_writer=csv.DictWriter(accepted_stream,fieldnames=list(row));accepted_writer.writeheader()
            accepted_writer.writerow(row)
        if counted_failure:
            failed+=1
            if len(failures)<30:failures.append(record)
        json_stream.write(json.dumps(record,separators=(',',':'))+'\n')
        if writer is None:
            writer=csv.DictWriter(csv_stream,fieldnames=list(record));writer.writeheader()
        writer.writerow(record)
    for path in sorted(prediction_files.keys()-ref_files.keys()-new_files.keys()):
        emit(path,'','__file__',None,None,reason='Declared prediction input is missing from both roots')
    unreferenced = sorted(new_files.keys() - ref_files.keys() - prediction_files.keys())
    compared_paths = ref_files.keys() | new_files.keys()
    if reference_inventory:
        compared_paths = ref_files.keys() | (prediction_files.keys() & new_files.keys())
    for path in sorted(compared_paths):
        if path not in ref_files or path not in new_files:
            emit(path,'','__file__','present' if path in ref_files else None,'present' if path in new_files else None,reason='Missing or extra file');continue
        try:
            if path.endswith('.npy'):
                import numpy as np
                a=np.load(ref_files[path],allow_pickle=False,mmap_mode='r');b=np.load(new_files[path],allow_pickle=False,mmap_mode='r')
                if a.dtype!=np.dtype('float32') or b.dtype!=np.dtype('float32') or a.shape!=b.shape:
                    raise ValueError('Prediction arrays must have matching shapes and float32 dtypes')
                for index in np.ndindex(a.shape):
                    emit(path,json.dumps(index),'prediction',repr(float(a[index])),repr(float(b[index])),'exact' if repeat else FLOAT32_RULE)
                continue
            if path.endswith('.json'):
                def flatten(value,key=''):
                    if isinstance(value,dict):return {k:v for sub,item in value.items() for k,v in flatten(item,key+'/'+sub).items()}
                    if isinstance(value,list):return {k:v for i,item in enumerate(value) for k,v in flatten(item,key+'/'+str(i)).items()}
                    return {key:json.dumps(value,sort_keys=True) if not isinstance(value,str) else value}
                a=flatten(json.loads(ref_files[path].read_text()));b=flatten(json.loads(new_files[path].read_text()))
                for key in sorted(a.keys()|b.keys()):
                    emit(path,key,'value',a.get(key),b.get(key),'exact')
                continue
            ac,ak,a=load(ref_files[path]);bc,bk,b=load(new_files[path])
            if ak!=bk: raise ValueError(f'Identity schema changed: {ak} != {bk}')
            order_same=list(a)==list(b)
            for key in sorted(a.keys()|b.keys()):
                ar,br=a.get(key,{}),b.get(key,{})
                columns = {'value','ci_lo','ci_hi','macro','unit','id'} & (set(ac)|set(bc)) if path.endswith('ledger.csv') else set(ac)|set(bc)
                for column in sorted(columns):
                    rule=category(path,column,ar,ar.get('unit',''),repeat)
                    if not repeat and column in prediction_files.get(path,{}).get('columns',[]):rule=FLOAT32_RULE
                    emit(path,key,column,ar.get(column),br.get(column),rule,
                         ctx=dict(ar=ar,br=br,order_same=order_same,columns_ref=ac,columns_new=bc,identity=ak))
        except Exception as exc: emit(path,'','__schema__','valid',None,reason=str(exc))
    json_stream.close();csv_stream.close()
    if accepted_stream:accepted_stream.close()
    v4_sha=hashlib.sha256(Path(tolerances_v4).read_bytes()).hexdigest() if policy!='v3' else None
    v3_failed_all=failed if policy!='v4' else None
    unaccepted=(failed-accepted_count) if policy!='v4' else None
    if policy=='v4':exit_count=failed
    elif accept_v4:exit_count=unaccepted
    else:exit_count=failed
    primary='v4' if policy=='v4' else 'v3'
    status='PASS' if not failed else 'FAIL'
    policies={}
    if policy!='v4':policies['v3']=dict(status='PASS' if not failed else 'FAIL',failed=failed,tolerance_sha256=v3_sha,role='primary')
    if policy!='v3':
        policies['v4']=dict(status='PASS' if not failed4 else 'FAIL',failed=failed4,info=info4,class_counts=class_counts,
                            tolerance_sha256=v4_sha,extends_sha256=rules4['extends_sha256'],role='second verdict' if policy=='both' else 'only verdict')
    if policy=='both':
        project=('PASS' if not failed else ('PASS_ACCEPTED_BY_V4' if accept_v4 and not unaccepted else 'FAIL'))
    else:project=status
    summary=dict(status=status,cells=count,failed=failed,policy=policy,primary_policy=primary,policies=policies,
                 accept_v4=bool(accept_v4),v3_failures_accepted_by_v4=accepted_count if policy!='v4' else None,
                 unaccepted_failures=exit_count,project_verdict=project,
                 ulp_only_prediction_passes=ulp_only_passes,
                 absolute_floor_prediction_passes=floor_passes,
                 prediction_declarations_sha256=hashlib.sha256(Path(float32_predictions).read_bytes()).hexdigest() if float32_predictions else None,
                 tolerance_sha256=v3_sha,tolerance_v4_sha256=v4_sha,repeat=repeat,
                 reference_pdf_sha256=hashlib.sha256(Path(reference_pdf).read_bytes()).hexdigest() if reference_pdf else None)
    accepted_summary=[dict(v4_class=k[0],v4_justification=k[1],cells=n) for k,n in sorted(accepted_classes.items())]
    (out/'comparison.json').write_text(json.dumps(dict(summary=summary,cells_jsonl='cells.jsonl.gz',cells_csv='cells.csv.gz',
        reference_inventory=reference_inventory,
        unreferenced_generated_files=unreferenced if reference_inventory else [],
        accepted_v3_failures_csv='accepted_v3_failures.csv.gz' if policy!='v3' else None,
        accepted_v3_failures_by_class=accepted_summary,first_accepted_v3_failures=accepted_sample,
        first_failures=failures,first_v4_failures=failures4),indent=2)+'\n')
    lines=[f"{status}: {count} cells compared, {failed} failures.",f"Tolerance SHA256: {v3_sha}"]
    if policy!='v3':
        lines+= [f"Policy v3 (primary): {policies['v3']['status']}, {failed} failures." if policy=='both' else '',
                 f"Policy v4 ({policies['v4']['role']}): {policies['v4']['status']}, {failed4} failures, {info4} informational cells, class counts {json.dumps(class_counts,sort_keys=True)}.",
                 f"Policy v4 SHA256: {v4_sha} (extends v3 {rules4['extends_sha256']})"]
        lines=[l for l in lines if l]
    if policy=='both':
        lines.append(f"v3 failures passed by v4 with a recorded justification: {accepted_count} of {failed}"+(' (accepted: --accept-v4)' if accept_v4 else ' (not accepted: --accept-v4 not given)')+'.')
        lines.append(f"Project verdict: {project}.")
        lines+= [f"  accepted by {a['v4_class']} ({a['cells']} cells): {a['v4_justification']}" for a in accepted_summary]
    if reference_inventory:
        lines.append(f'Generated files without a delivered reference: {len(unreferenced)} (listed in comparison.json).')
    lines.append(f'ULP-only prediction passes: {ulp_only_passes}')
    lines.append(f'Absolute-floor prediction passes: {floor_passes}')
    lines += [f"{r['source']} {r['key']} {r['column']}: {r['reference']} -> {r['new']} ({r['reason'] or r['tolerance']})" for r in failures]
    (out/'report.txt').write_text('\n'.join(lines)+'\n');print(lines[0])
    if policy!='v3':print(*[l for l in lines[2:] if l.startswith(('Policy','v3 failures','Project'))],sep='\n')
    return exit_count


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['reference','new','out']:parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--tolerances',type=Path,default=DEFAULT_TOLERANCES)
    parser.add_argument('--repeat',action='store_true');parser.add_argument('--reference-pdf',type=Path)
    parser.add_argument('--float32-predictions',type=Path,help='Explicit JSON declarations with dtype, prediction columns and locked_fit_sha256')
    parser.add_argument('--policy',choices=['v3','v4','both'],default='both',help='Policy v3 is the primary verdict; v4 is a second, separately labelled verdict. Default: both in one pass')
    parser.add_argument('--tolerances-v4',type=Path,default=DEFAULT_TOLERANCES_V4)
    parser.add_argument('--accept-v4',action='store_true',help='Exit status ignores v3 failures that v4 passes with a recorded justification; they are listed in accepted_v3_failures.csv.gz')
    parser.add_argument('--reference-inventory', action='store_true',
                        help='Grade delivered files and declared predictions. List other generated files in the report.')
    args=parser.parse_args();raise SystemExit(bool(compare(args.reference,args.new,args.out,args.tolerances,args.repeat,args.reference_pdf,args.float32_predictions,
                                                           args.policy,args.tolerances_v4,args.accept_v4,args.reference_inventory)))
