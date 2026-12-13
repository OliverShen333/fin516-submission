# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from pathlib import Path
import pandas as pd,numpy as np,zipfile,json
R=Path(_fin_config.resolve('data', ''));r=json.loads((R/'manifests/2026.json').read_text())[1];p=R/'raw'/r['path'];maxid=-1;tail=pd.DataFrame();transitions=[];duplicate_rows=[];seen=0
with zipfile.ZipFile(p) as z:
 with z.open(z.namelist()[0]) as f:
  for d in pd.read_csv(f,header=None,dtype=str,chunksize=250000):
   ids=d[0].to_numpy(np.int64);prev=np.r_[maxid,np.maximum.accumulate(ids)[:-1]];mask=ids<=prev
   for j in np.flatnonzero(np.diff(np.r_[maxid,ids])<0):transitions.append({'row':int(seen+j),'new_id':int(ids[j]),'previous_id':int(maxid if j==0 else ids[j-1]),'timestamp':d.iloc[j,5]})
   if mask.any():
    combined=pd.concat([tail,d],ignore_index=True);first=combined.drop_duplicates(subset=[0],keep='first').set_index(0)
    for _,row in d.loc[mask].iterrows():
     reference=first.loc[row[0]];equal=all(str(row[k])==str(reference[k]) for k in d.columns if k!=0);duplicate_rows.append({'id':row[0],'exact_match':equal})
   maxid=max(maxid,int(ids.max()));tail=pd.concat([tail,d],ignore_index=True).tail(10000);seen+=len(d)
result={'rows':seen,'descending_transitions':transitions,'repeated_id_rows':len(duplicate_rows),'all_repeated_rows_exact':all(x['exact_match'] for x in duplicate_rows),'first_repeated_ids':duplicate_rows[:5],'last_repeated_ids':duplicate_rows[-5:]};out=R/'manifests/2026/spot_feb_duplicate_audit.json';_atomic_text(out,json.dumps(result,indent=2));print(json.dumps(result,indent=2))
