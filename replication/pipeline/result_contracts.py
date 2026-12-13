"""Check dated result readers against the full-calendar producer graph."""
import json
from pathlib import Path
import re

from adapters import records

P = Path(__file__).resolve().parents[1]
PATH = re.compile(r'2026-12-\d\d_\w+/[\w./-]+\.(?:csv(?:\.gz)?|parquet|json)')
DRIVER = '2026-12-02_driver_asymmetry/tables/'
ATTR = '2026-12-04_feature_attribution/'
PREP = '2026-12-06_oos2026_run/tables/preparation_structure.csv'


def readers():
    # Include paths specified in metadata and paths assembled under local aliases.
    found = set()
    for path in [P/'ledger_specs.json', P/'stored_results_inventory.json',
                 P/'pipeline/claim_checks.py', *sorted((P/'code').rglob('*.py'))]:
        if path.name == 'check18.py' and path.parent.name == 'general23':
            continue  # Unscheduled standalone diagnostic.
        text = path.read_text()
        found.update(PATH.findall(text))
        for var, parent in re.findall(r"(\w+)\s*=\s*[^;\n]*?[\x22'](?:results/)?(2026-12-\d\d_\w+(?:/tables)?)[\x22']", text):
            for suffix in re.findall(r"(?:read_csv|read_parquet|read|table)\(\s*"+re.escape(var)+r"\s*/\s*['\x22]([\w./-]+\.(?:csv|parquet|json))['\x22]", text):
                found.add(parent+'/'+suffix)
    found.update(DRIVER+name+'.csv' for name in (
        'headline', 'q_cutpoints', 'asymmetry_all', 'asymmetry_by_driver',
        'asymmetry_by_driver_period', 'asymmetry_by_q_bin', 'asymmetry_refit_by_driver'))
    found.update(ATTR+'tables/'+name+'.csv' for name in ('w2020_summary','pooled_oos_attribution'))
    return found


def check(errors):
    graph = json.loads((P/'pipeline/stages.json').read_text())['stages']
    contracts = json.loads((P/'pipeline/result_writers.json').read_text())
    def ancestors(stage):
        seen = set()
        pending = [stage]
        while pending:
            for dep in graph[pending.pop()]['depends']:
                if dep not in seen:
                    seen.add(dep)
                    pending.append(dep)
        return seen
    for stage, required in [('Q2', {'O_descriptive','MD','O_post'}), ('S1', {'C','H4','H8'}),
                            ('O_post', {'MD','S1'}), ('DS', {'O','O_descriptive'})]:
        for missing in required - ancestors(stage):
            errors.append(f'{stage} reads results before {missing}')
    for path in sorted(readers() | contracts.keys()):
        if path not in contracts:
            errors.append('No result producer registered for '+path)
            continue
        stage, source, marker = contracts[path]
        if stage not in ancestors('L') or not (P/source).is_file() or marker not in (P/source).read_text():
            errors.append(f'Missing {stage} writer for {path} in {source}')
    # Verify the actual task sequences as well as the file contracts for
    # cross-stage exports that were absent in earlier full-calendar plans.
    months = [f'{y}-{m:02}' for y in range(2020, 2027) for m in range(1, 13) if (y,m)<(2026,12)]
    tasks = {s:records(s,months,False) for s in ('S1','S2','MD','DS','Q1','Q2')}
    commands = {s:[(Path(c[0]).name,*c[1:]) for t in ts for c in t['commands']] for s,ts in tasks.items()}
    modes = [c[1:] for t in tasks['S2'] for c in t['commands'] if c[0].endswith('ic2124/compute.py')]
    if modes != [['pilot'], ['full']]:
        errors.append('S2 needs the ic2124 pilot before the full estimate')
    for path, (stage, source, marker) in contracts.items():
        if stage in tasks and stage != 'DS':
            if not any(c[0] == source for t in tasks[stage] for c in t['commands']):
                errors.append(f'{stage} never runs {source} to produce {path}')
    for consumer in ('supp23/aggregate.py', 'referee_pkg2/e_pilot.py'):
        if 'wf_v4_K5/summary/pooled_r2.csv' not in (P/'code/05_sensitivity'/consumer).read_text():
            errors.append(f'{consumer} must use the H4 K5 summary')
    expected = [('driver_tables.py','prepare')] + [
        ('analyze.py','part',v,k,h) for v,k in [('A','K5'),('A','K1'),('B','K5')]
        for h in ('1','5','10','30','60')] + [('driver_tables.py','merge'),('legacy_gate.py','A')]
    seq = commands['S1']
    if not any(seq[i:i+len(expected)] == expected for i in range(len(seq))):
        errors.append('Missing ordered S1 driver producers before A')
    for s, prefix in [('S1',DRIVER), ('MD',ATTR)]:
        outputs = {p.removeprefix('results/') for t in tasks[s] for p in t.get('outputs', [])}
        for path in contracts:
            if path.startswith(prefix) and path not in outputs:
                errors.append(f'{s} lacks declared output {path}')
    if commands['DS'][:2] != [('preparation.py',), ('run_stage.py',)] or 'results/'+PREP not in graph['DS']['parents']:
        errors.append('DS lacks preparation_structure.csv before summary')
    if len([t for t in tasks['MD'] if t['id'].startswith('MD.attrib.')]) != 61:
        errors.append('MD needs 60 attribution windows and the merge')
    if not any(t['id']=='Q2.ols-finalize.0' for t in tasks['Q2']):
        errors.append('Missing OLS group reduction after Q2')
