# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Architecture selection on 2020 only (months<=2020-12). usage: select_arch.py <norm|bps>   (one task per scale)"""
from mlp import *
def main():
 scale=sys.argv[1];t0=time.perf_counter();months=DEV_MONTHS[:12];assert max(months)<='2020-12'
 e=load(months,'mlp_selection_'+scale,True);trm=months[:9];vam=months[9:];tr=trainmask(e,trm);va=e.month.isin(vam).to_numpy();assert e.start[tr].max()+3600<=e.start[va].min()
 frozen=json.loads((OLD/'features_pruned.json').read_text())['features'];X=build(e,scale=='norm',1);p=Prep().fit(X,tr);A=p.transform(X,tr);B=p.transform(X,va);ci=cols_for(p,A,frozen)
 tg=targets(e,5);Y=np.column_stack([tg['Y_cs_'+scale],tg['Y_cp_'+scale]]);Yc,mu,sd=std_targets(Y,tr)
 Xt=torch.tensor(A[:,ci],dtype=torch.float32);Xv=torch.tensor(B[:,ci],dtype=torch.float32);Yt=torch.tensor((Yc-mu)/sd,dtype=torch.float32);Yv=torch.tensor((Y[va]-mu)/sd,dtype=torch.float32)
 print('SEL',scale,'ntrain',len(Xt),'nval',len(Xv),'din',len(ci),flush=True);rows=[]
 for hidden,drop,wd in GRID:
  t1=time.perf_counter();net,info=train_one(Xt,Yt,Xv,Yv,hidden,drop,wd,SEEDS[0])
  rows.append(dict(scale=scale,hidden='-'.join(map(str,hidden)),dropout=drop,weight_decay=wd,val_mse=info['best_val'],best_epoch=info['best_epoch'],epochs_run=info['epochs_run'],train_s=time.perf_counter()-t1,seed=SEEDS[0],horizon=5,n_train=len(Xt),n_val=len(Xv)));print(rows[-1],flush=True)
 d=pd.DataFrame(rows);best=int(d.val_mse.values.argmin());d['selected']=False;d.loc[best,'selected']=True
 (OUT/'selection').mkdir(exist_ok=True);path=OUT/'selection'/f'arch_{scale}.csv';assert not path.exists();write_csv(d,path,index=False);print('SELECTED',scale,d.iloc[best].to_dict(),'wall',time.perf_counter()-t0,flush=True)
if __name__=='__main__':main()
