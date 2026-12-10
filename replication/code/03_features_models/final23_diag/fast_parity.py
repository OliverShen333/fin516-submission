# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from predict import select_tree,select_tree_warm
def main():
 e=load(DEV_MONTHS[:13],'fast_parity');itr=trainmask(e,DEV_MONTHS[:10]);iv=e.month.isin(DEV_MONTHS[10:12]).to_numpy();X=build(e,True,1);prep=Prep().fit(X,itr);A=prep.transform(X,itr)[:,1:];B=prep.transform(X,iv)[:,1:];raw=targets(e,5)['Y_cs_norm'];y=clipy(raw[itr]);z=raw[iv];t=time.perf_counter();a,aa=select_tree_warm(A[:4000],y[:4000],B[:1000],z[:1000]);warm_s=time.perf_counter()-t;t=time.perf_counter();b,bb=select_tree(A[:4000],y[:4000],B[:1000],z[:1000]);fast_s=time.perf_counter()-t;err=np.max(abs(np.array(aa)-np.array(bb)));assert a==b and err<1e-12
 write_json(OUT/'checks/fast_parity.json',dict(params_same=a==b,max_grid_error=err,warm_s=warm_s,fast_s=fast_s,pass_=err<1e-12))
 t=time.perf_counter();par,trials=select_tree(A,y,B,z);write_json(OUT/'checks/fast_full_benchmark.json',dict(n_train=len(A),n_valid=len(B),wall_s=time.perf_counter()-t,params=par,trials=trials));print('BENCHMARK',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
