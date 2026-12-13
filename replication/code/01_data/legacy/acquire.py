#!/usr/bin/env python3
"""Acquire immutable raw archives; atomic completion receipts support restart.
Binance: exchange SHA256 + ZIP metadata/header. Bybit: ZIP/GZIP full CRC.
No archive extraction or deletion of existing completed data.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
import argparse, concurrent.futures, datetime, gzip, hashlib, json, os, pathlib, time, zipfile
import requests
ROOT=pathlib.Path(_fin_config.resolve('data', ''))       # receipts: ROOT/manifests/results
RAW=pathlib.Path(_fin_config.resolve('raw', ''))          # archives: FIN516_RAW_DIR (default replication/raw)
DEFAULT_MANIFEST=_fin_package/'raw_data_manifest.json'
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic_json(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp');_atomic_text(tmp,json.dumps(obj,indent=2));tmp.replace(path)
def fetch(row):
 dest=RAW/row['path'];receipt=ROOT/'manifests'/'results'/(row['path']+'.json')
 if receipt.exists() and dest.exists():
  old=json.loads(receipt.read_text())
  if old.get('status')=='verified' and dest.stat().st_size==row['size'] and old.get('size')==row['size']:
   return {'dataset':row['dataset'],'date':row['date'],'status':'already_verified'}
 dest.parent.mkdir(parents=True,exist_ok=True);partial=dest.with_name(dest.name+'.part')
 if dest.exists():
  raise RuntimeError(f'Existing unverified destination: {dest}; refusing overwrite')
 started=time.monotonic();error=None
 for attempt in range(1,5):
  try:
   offset=partial.stat().st_size if partial.exists() else 0
   if offset>row['size']:raise ValueError('Partial exceeds expected size')
   if offset<row['size']:
    headers={'Range':f'bytes={offset}-'} if offset else {}
    with requests.get(row['url'],headers=headers,stream=True,timeout=(20,120)) as r:
     r.raise_for_status()
     if offset and r.status_code==206:
      if not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise ValueError('Wrong Content-Range')
      mode='ab'
     elif r.status_code==200:mode='wb'
     else:raise ValueError(f'Unexpected HTTP {r.status_code}')
     with partial.open(mode) as f:
      for chunk in r.iter_content(2**20):
       if chunk:f.write(chunk)
   if partial.stat().st_size!=row['size']:raise ValueError('Size mismatch')
   sha=hashlib.sha256()
   with partial.open('rb') as f:
    for block in iter(lambda:f.read(8*2**20),b''):sha.update(block)
   digest=sha.hexdigest();verification='local_SHA256'
   if row['dataset'].startswith('binance'):
    cs=requests.get(row['url']+'.CHECKSUM',timeout=(20,60));cs.raise_for_status()
    expected=cs.text.split()[0].lower()
    if digest!=expected:raise ValueError('Exchange SHA256 mismatch; retain partial for investigation')
    verification='exchange_SHA256'
   preview=[];members=[]
   if dest.name.endswith('.zip'):
    with zipfile.ZipFile(partial) as z:
     members=[{'name':x.filename,'bytes':x.file_size} for x in z.infolist()]
     if not row['dataset'].startswith('binance'):
      bad=z.testzip()
      if bad:raise ValueError(f'ZIP CRC failed: {bad}')
      verification+='+full_ZIP_CRC'
     if not members:raise ValueError('Empty ZIP')
     with z.open(members[0]['name']) as f:
      for _ in range(3):preview.append(f.readline(20000).decode('utf-8',errors='replace').rstrip())
   elif dest.name.endswith('.gz'):
    with gzip.open(partial,'rb') as f:
     for _ in range(3):preview.append(f.readline(20000).decode('utf-8',errors='replace').rstrip())
     while f.read(8*2**20):pass
    verification+='+full_GZIP_CRC'
   partial.replace(dest)
   result={**row,'status':'verified','sha256':digest,'verification':verification,'members':members,'preview':preview,'verified_at':now(),'seconds':round(time.monotonic()-started,2)}
   atomic_json(receipt,result)
   print(json.dumps({k:result[k] for k in ['dataset','date','status','seconds']}),flush=True)
   return result
  except Exception as e:
   error=f'{type(e).__name__}: {e}'
   print(json.dumps({'dataset':row['dataset'],'date':row['date'],'attempt':attempt,'error':error}),flush=True)
   if 'mismatch' in error.lower() or 'crc' in error.lower():break
   time.sleep(min(2**attempt,15))
 result={**row,'status':'failed','error':error,'at':now()};atomic_json(receipt,result);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',default=str(DEFAULT_MANIFEST),help='JSON list with dataset,date,url,size,path (default: shipped raw_data_manifest.json)');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--workers',type=int,default=2,help='simultaneous downloads (keep at 8 or fewer)');p.add_argument('--pilot',action='store_true');a=p.parse_args()
 rows=json.loads(pathlib.Path(a.manifest).read_text())
 if a.pilot:
  selected=[]
  for ds in sorted(set(r['dataset'] for r in rows)):
   rr=[r for r in rows if r['dataset']==ds]
   selected.append(min(rr,key=lambda r:r['size']))
  rows=selected
 else:
  rows=sorted(rows,key=lambda r:(0 if ('1m' in r['dataset'] or 'funding' in r['dataset']) else 1,r['date'],r['dataset']))[a.shard::a.shards]
 with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:results=list(ex.map(fetch,rows))
 failures=sum(r['status']=='failed' for r in results)
 print(json.dumps({'completed_at':now(),'files':len(results),'failures':failures}),flush=True)
 raise SystemExit(1 if failures else 0)
if __name__=='__main__':main()
