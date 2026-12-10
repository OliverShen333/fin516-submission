"""Finalize only accounting/file hashes after the completed statistical acceptance."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,json,hashlib,subprocess
from io import StringIO
from pathlib import Path
import pandas as pd
from legacy import BASE,RESULT
assert os.environ.get('SLURM_JOB_ID')
for name,expected in json.loads((RESULT/'tables/E_protected_file_hashes.json').read_text()).items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
jobfile=RESULT/'jobs.txt';ids=jobfile.read_text().split();ids.append(os.environ['SLURM_JOB_ID']);jobfile.write_text('\n'.join(dict.fromkeys(ids))+'\n')
account=subprocess.check_output(['sacct','-P','-j',','.join(ids),'-o','JobID,JobName,Partition,QOS,State,ExitCode,Elapsed,AllocCPUS,ReqMem,MaxRSS,Submit,Start,End'],text=True)
pd.read_csv(StringIO(account),sep='|').to_csv(RESULT/'tables/slurm_accounting.csv',index=False)
manifest=[]
for folder in [BASE/'code/referee_pkg2',RESULT]:
 for p in sorted(folder.rglob('*')):
  if p.is_file() and '__pycache__' not in str(p) and p.name not in ['file_manifest.csv','WAIT_LOG.md']:manifest.append(dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
pd.DataFrame(manifest).to_csv(RESULT/'file_manifest.csv',index=False)
print('METADATA_PASS',len(manifest),'protected files unchanged')
