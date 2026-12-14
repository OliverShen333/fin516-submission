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


def _tokens(column): return [t for t in re.split(r'[._]', column.lower()) if t]


def special_class(rules, path, column, a, b, unit, key=''):
    """Name of an extension class that claims this cell, else None. Order: counter, diagnostic, runtime."""
    if column in IDENTITY or a is None or b is None: return None
    spec = rules.get('informational_draw_counter')
    if (spec and path in spec['sources'] and column in spec['columns']
            and a == spec['reference'] and b == spec['new']): return 'informational_draw_counter'
    spec = rules.get('informational_provenance_text')
    if (spec and path in spec['sources'] and column in spec['columns']
            and re.search(spec['key_pattern'], key)): return 'informational_provenance_text'
    if column in rules['provenance_counter']['columns']: return 'provenance_counter'
    if column in rules['rounding_diagnostic']['columns']: return 'rounding_diagnostic'
    spec = rules['informational_runtime']; tokens = _tokens(column)
    if set(tokens) & set(spec['excluded_tokens']): return None
    if Path(path).name in spec['files'] and numeric(a) is not None and numeric(b) is not None: return 'informational_runtime'
    if set(tokens) & set(spec['name_tokens']): return 'informational_runtime'
    if spec['seconds_token'] in tokens and unit == spec['seconds_token_requires_unit']: return 'informational_runtime'
    return None


def ci_gate(rules, ctx, column):
    """None when the bootstrap gate holds, else the reason it fails (the cell then falls back to exact)."""
    gate = rules['ci_float64_bootstrap']['gate']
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


def evaluate(rules, path, column, a, b, rule, passed, ctx, repeat, key=''):
    """Verdict of one cell: status PASS, INFO or FAIL and the class that applied (the base class unless an extension class claims the cell)."""
    out = dict(status='PASS' if passed else 'FAIL', cls=rule, reason='', gate='')
    if repeat or rule == FLOAT32_RULE or column in ('macro', 'display'): return out
    unit = ctx['ar'].get('unit', '') if ctx else ''
    special = special_class(rules, path, column, a, b, unit, key)
    if special in ('informational_draw_counter', 'informational_provenance_text'):
        if a == b: return out
        return dict(out, status='INFO', cls=special, reason='Provenance or counter text differs (informational)')
    if special == 'provenance_counter':
        spec = rules[special]; passed, delta, sign, reason = decide(a, b, rules['exact'])
        return dict(out, status='INFO', cls=special,
                    reason='' if passed else 'Provenance counter differs (informational)')
    if special == 'informational_runtime':
        return dict(out, status='INFO', cls=special, reason='Run-time or memory measurement (informational)')
    if special == 'rounding_diagnostic':
        spec = rules[special]; passed, delta, sign, reason = decide(a, b, spec, one_sided=True)
        return dict(out, status='PASS' if passed else 'FAIL', cls=special, reason=reason or ('' if passed else 'New diagnostic is larger than the reference beyond the analytic tolerance'))
    text = ' '.join([column, ctx['ar'].get('id', ''), ctx['ar'].get('metric', ''), ctx['ar'].get('statistic', '')]).lower() if ctx else column.lower()
    if rule == 'analytic' and set(rules['exact_counter_tokens']) & set(re.split(r'[._ ]', text)):
        passed, delta, sign, reason = decide(a, b, rules['exact'])
        return dict(out, status='PASS' if passed else 'FAIL', cls='exact', reason=reason or ('' if passed else 'Counter must be exact'))
    if rule == 'ci_other' and column in rules['ci_float64_bootstrap']['columns']:
        why = ci_gate(rules, ctx, column)
        if why:
            passed, delta, sign, reason = decide(a, b, rules['exact'])
            return dict(out, status='PASS' if passed else 'FAIL', cls='exact', gate='gate failed: '+why, reason=reason or ('' if passed else 'Bootstrap gate failed; exact required: '+why))
        spec = rules['ci_float64_bootstrap']; passed, delta, sign, reason = decide(a, b, spec)
        return dict(out, status='PASS' if passed else 'FAIL', cls='ci_float64_bootstrap', gate='gate ok', reason=reason)
    return out


def normalize_run_path(rules, relative, column, value):
    """Replace the run-root prefix of a data path so that two runs compare on the path below the root."""
    spec = rules.get('run_path_normalization')
    if not spec or value is None or column not in spec['columns'].get(relative, ()): return value
    return re.sub(spec['pattern'], lambda _: spec['replacement'], value, count=1)


def load(path, rules=None, relative=''):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream); rows = list(reader); columns = reader.fieldnames
    if rules:
        for row in rows:
            for column in columns:
                row[column] = normalize_run_path(rules, relative, column, row[column])
    keys = [k for k in columns if k in IDENTITY]
    # A schema must identify a row independently of measured values. Ambiguity is a failure.
    indexed = {}
    for row in rows:
        key = json.dumps([row[k] for k in keys], separators=(',',':'))
        if key in indexed: raise ValueError(f'Nonunique identity columns {keys} in {path}')
        indexed[key] = row
    return columns, keys, indexed


def compare(reference, new, out, tolerances=DEFAULT_TOLERANCES, repeat=False, reference_pdf=None, float32_predictions=None,
            reference_inventory=False):
    """Compare two result trees cell by cell under the rule set in comparison_tolerances.json.

    Returns the number of cells that differ outside their class tolerance (0 when every cell is within tolerance)."""
    reference,new,out = map(Path,(reference,new,out));out.mkdir(parents=True,exist_ok=True)
    rules=json.loads(Path(tolerances).read_text()); failures=[];count=0;failed=0;info=0;ulp_only_passes=0;floor_passes=0;class_counts={}
    tolerance_sha=hashlib.sha256(Path(tolerances).read_bytes()).hexdigest()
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
        nonlocal count,failed,info,writer,ulp_only_passes,floor_passes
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
        final=evaluate(rules,path,column,a,b,rule,passed,ctx,repeat,key)
        cls=final['cls'];status=final['status'];spec=rules[cls]
        if final['reason']:reason=final['reason']
        elif cls!=rule:reason=''
        class_counts[cls]=class_counts.get(cls,0)+1
        record=dict(status=status,source=path,key=key,column=column,
                            reference=a,new=b,delta=delta,tolerance=cls,atol=spec.get('atol',''),rtol=spec.get('rtol',''),
                            absolute_floor=spec.get('absolute_floor'),
                            printed_changed=(a!=b),sign_changed=sign_changed,reason=reason,gate=final['gate'],
                            float32_ulp_distance=ulp_distance,ulp_only_pass=ulp_only,
                            float32_reference_ulp=str(reference_ulp) if reference_ulp is not None else None,absolute_floor_pass=floor_pass,
                            float32_abs_delta=prediction_delta,
                            provenance=dict(reference=str(reference/path),new=str(new/path),locked_fit_sha256=prediction_files.get(path,{}).get('locked_fit_sha256')))
        count+=1
        if status=='INFO':info+=1
        if status=='FAIL':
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
            ac,ak,a=load(ref_files[path],rules,path);bc,bk,b=load(new_files[path],rules,path)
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
    status='PASS' if not failed else 'FAIL'
    summary=dict(status=status,cells=count,failed=failed,informational=info,class_counts=class_counts,
                 ulp_only_prediction_passes=ulp_only_passes,
                 absolute_floor_prediction_passes=floor_passes,
                 prediction_declarations_sha256=hashlib.sha256(Path(float32_predictions).read_bytes()).hexdigest() if float32_predictions else None,
                 tolerance_sha256=tolerance_sha,repeat=repeat,
                 reference_pdf_sha256=hashlib.sha256(Path(reference_pdf).read_bytes()).hexdigest() if reference_pdf else None)
    class_notes=[dict(tolerance=name,cells=class_counts[name],note=rules[name]['note']) for name in sorted(class_counts) if 'note' in rules[name]]
    (out/'comparison.json').write_text(json.dumps(dict(summary=summary,cells_jsonl='cells.jsonl.gz',cells_csv='cells.csv.gz',
        reference_inventory=reference_inventory,
        unreferenced_generated_files=unreferenced if reference_inventory else [],
        class_notes=class_notes,first_failures=failures),indent=2)+'\n')
    lines=[f"{status}: {count} cells compared, {failed} differ outside their class tolerance.",f"Tolerance SHA256: {tolerance_sha}",
           f"Cells per class: {json.dumps(class_counts,sort_keys=True)}.",
           f"Informational cells: {info} (listed, never counted as differing)."]
    lines+= [f"  {n['tolerance']} ({n['cells']} cells): {n['note']}" for n in class_notes]
    if reference_inventory:
        lines.append(f'Generated files without a delivered reference: {len(unreferenced)} (listed in comparison.json).')
    lines.append(f'ULP-only prediction passes: {ulp_only_passes}')
    lines.append(f'Absolute-floor prediction passes: {floor_passes}')
    lines += [f"{r['source']} {r['key']} {r['column']}: {r['reference']} -> {r['new']} ({r['reason'] or r['tolerance']})" for r in failures]
    (out/'report.txt').write_text('\n'.join(lines)+'\n');print(lines[0]);print(lines[2])
    return failed


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['reference','new','out']:parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--tolerances',type=Path,default=DEFAULT_TOLERANCES)
    parser.add_argument('--repeat',action='store_true');parser.add_argument('--reference-pdf',type=Path)
    parser.add_argument('--float32-predictions',type=Path,help='Explicit JSON declarations with dtype, prediction columns and locked_fit_sha256')
    parser.add_argument('--reference-inventory', action='store_true',
                        help='Grade delivered files and declared predictions. List other generated files in the report.')
    args=parser.parse_args();raise SystemExit(bool(compare(args.reference,args.new,args.out,args.tolerances,args.repeat,args.reference_pdf,args.float32_predictions,
                                                           args.reference_inventory)))
