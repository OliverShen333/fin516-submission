"""Bounded filesystem-only delivery audit of the sensitivity tables; no estimation."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import csv,hashlib,json,os
OUT=Path(_fin_config.resolve('repo', ''))/'results/2026-12-06_sensitivity';T=OUT/'tables'
WORK=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v32_sensitivity'))
rows=list(csv.DictReader((T/'input_manifest.csv').open()))
changed=[]
for row in rows:
 st=Path(row['path']).stat()
 if st.st_size!=int(row['size_bytes']) or st.st_mtime_ns!=int(row['mtime_ns']):changed.append(row['path'])
assert not changed,changed
sets={r['source_set'] for r in csv.DictReader((T/'source_sets.csv').open())}
counts={}
for name in ['label_composition','label_catchup','label_tree_ic','block_model_metrics','block_lead_ratio']:
 rs=list(csv.DictReader((T/(name+'.csv')).open()));counts[name]=len(rs)
 assert all(r['source_set'] in sets for r in rs)
 keys={n for n in rs[0] if n in ['threshold','period','driver','role','metric','scale','block_days']}
 assert len({tuple(r[k] for k in sorted(keys)) for r in rs})==len(rs),(name,'duplicate cells')
assert counts==dict(label_composition=108,label_catchup=72,label_tree_ic=64,block_model_metrics=30,block_lead_ratio=30),counts
periods={r['period'] for r in csv.DictReader((T/'label_catchup.csv').open())}
assert {'P1','P1_legacy2020'}<=periods,periods
summary=dict(input_files_unchanged=len(rows),source_sets=len(sets),table_rows=counts,jobs=[json.loads((WORK/'COMPLETED.json').read_text())['job'],os.environ.get('SLURM_JOB_ID','')],completed=True)
(T/'delivery_audit.json').write_text(json.dumps(summary,indent=2))
readme=(OUT/'README.md').read_text()
marker='\nDelivery audit:'
readme=readme.split(marker)[0]
readme+=marker+' the size and mtime_ns of '+str(len(rows))+' input files read are unchanged since they were read; every source_set of the five main result tables resolves and no cell key is duplicated. Row counts and audit results are in tables/delivery_audit.json; tables/file_manifest.csv lists every file of this delivery with its SHA256 (except itself).\n'
(OUT/'README.md').write_text(readme)
code=list(csv.DictReader((T/'code_manifest.csv').open()));known={r['path'] for r in code}
for p in [Path(__file__)]:
 if str(p) not in known:code.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
with (T/'code_manifest.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['path','sha256']);w.writeheader();w.writerows(code)
files=[]
for p in sorted(OUT.rglob('*')):
 if p.is_file() and p.name!='file_manifest.csv':files.append(dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
with (T/'file_manifest.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader();w.writerows(files)
print(json.dumps(summary))
