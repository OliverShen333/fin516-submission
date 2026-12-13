"""Bounded afterok pipeline; blocked main command waits rather than polling jobs."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import json,subprocess,sys
from pathlib import Path
B=_fin_config.REPO_DIR;S=B/'code/rerun23_lead/run.sbatch';W=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v28_rerun23_lead'))
jobs={'legacy_gates':3509377,'legacy_B_months':3509382,'legacy_C_retry':3509404,'A_pilot':3509405,'D_pilot':3509406,'D_full':3509407,'A_fits':3509408,'legacy_B_stats':3509409,'aggregate_C':3509438,'aggregate_D':3509439,'legacy_B_merge':3509468,'aggregate_A':3509474}
def submit(name,args,dep=None,array=None,wait=False):
 q=subprocess.check_output(['squeue','-r','-h','-u',__import__('getpass').getuser(),'-o','%j'],text=True).splitlines();n=sum(x=='rr2' for x in q);extra=1 if array is None else int(array.split('-')[1].split('%')[0])+1
 assert n+extra<=45,(name,n,extra)
 cmd=['sbatch','--parsable']+(['--wait'] if wait else [])+(['--array='+array] if array else [])+(['--dependency=afterok:'+str(dep)] if dep else [])+[str(S)]+args
 if wait:
  p=subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True);jid=int(p.stdout.readline().strip().split(';')[0]);jobs[name]=jid;(W/'jobs.json').write_text(json.dumps(jobs,indent=2));print(name,jid,flush=True);ret=p.wait(timeout=3600);assert ret==0,(name,ret)
 else:
  jid=int(subprocess.check_output(cmd,text=True).strip().split(';')[0]);jobs[name]=jid;(W/'jobs.json').write_text(json.dumps(jobs,indent=2));print(name,jid,flush=True)
 return jid
if __name__=='__main__':
 m=submit('final_B_months',['monthly.py','months','final23'],jobs['legacy_B_merge'],'0-19%16')
 s=submit('final_B_stats',['monthly.py','stats','final23'],m,'0-11%12')
 merge=submit('final_B_merge',['monthly.py','merge','final23'],s)
 events=submit('final_E',['legacy_gate.py','Efinal'],merge)
 submit('aggregate_B',['aggregate.py','B'],merge)
 submit('aggregate_E',['aggregate.py','E'],events,wait=True)
