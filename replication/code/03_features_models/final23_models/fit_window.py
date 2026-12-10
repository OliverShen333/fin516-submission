"""One validation month: train MLPs (frozen architecture), predict, save. usage: fit_window.py [k]; env V17_TAG_PREFIX, V17_HS (default '1,5')"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from mlp import *
import resource
NSUB=1024
def main():
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);tm=MONTHS[k];tag=os.environ.get('V17_TAG_PREFIX','')+tm;hs=[int(x) for x in os.environ.get('V17_HS','1,5').split(',')];t0=time.perf_counter()
 assert not (OUT/'timing'/f'{tag}_mlp.json').exists()
 months=DEV_MONTHS[k:12+k];assert tm>months[-1] and tm<='2025-12'
 e=load(months+[tm],tag);tr=trainmask(e,months);te=(e.month==tm).to_numpy();itr=trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy()
 assert not (tr&te).any() and not (itr&iv).any() and not (iv&te).any()
 assert e.start[tr].max()+3600<=e.start[te].min();assert e.start[itr].max()+3600<=e.start[iv].min();assert not e.month[iv].isin([tm]).any()
 assert set(e.month[itr])<=set(months[:10]) and set(e.month[iv])<=set(months[10:]) and set(e.month[tr])<=set(months)
 frozen=FULL;arch=json.loads((RESULT/'architecture_frozen.json').read_text())
 ids=e.event_id[te].to_list();log=[];leak=[]
 for h in hs:
  oldids=pd.read_parquet(task_file(tm,f'h{h}.parquet'),columns=['event_id']).event_id.to_list();assert ids==oldids
  tg=targets(e,h);out=pd.DataFrame({'event_id':ids})
  for scale in ['norm','bps']:
   a=arch[scale];hidden=a['hidden'];drop=a['dropout'];wd=a['weight_decay'];X=build(e,scale=='norm',1)
   p=Prep().fit(X,tr);q=Prep().fit(X,itr);A=p.transform(X,tr);B=p.transform(X,te);C=q.transform(X,itr);D=q.transform(X,iv);cp=cols_for(p,A,frozen);cq=cols_for(q,C,frozen)
   leak.append(dict(h=h,scale=scale,preprocessing_months=months,inner_preprocessing_months=months[:10],inner_validation_months=months[10:],validation_month=tm,preprocessing_latest=int(e.start[tr].max()),validation_earliest=int(e.start[te].min()),purge_s=int(e.start[te].min()-e.start[tr].max()),inner_purge_s=int(e.start[iv].min()-e.start[itr].max()),n_train=int(tr.sum()),n_inner_train=int(itr.sum()),n_inner_val=int(iv.sum()),n_val=int(te.sum()),din=len(cp)))
   Y=np.column_stack([tg['Y_cs_'+scale],tg['Y_cp_'+scale]]);assert np.isfinite(Y[tr|te]).all()
   Yc1,mu1,sd1=std_targets(Y,itr);Yc2,mu2,sd2=std_targets(Y,tr)
   Xi=torch.tensor(C[:,cq],dtype=torch.float32);Yi=torch.tensor((Yc1-mu1)/sd1,dtype=torch.float32);Xv=torch.tensor(D[:,cq],dtype=torch.float32);Yv=torch.tensor((Y[iv]-mu1)/sd1,dtype=torch.float32)
   Xt=torch.tensor(A[:,cp],dtype=torch.float32);Yt=torch.tensor((Yc2-mu2)/sd2,dtype=torch.float32);Xb=torch.tensor(B[:,cp],dtype=torch.float32)
   for kind in ['mse']:
    t1=time.perf_counter();preds=[];recs=[];save={}
    for si,seed in enumerate(SEEDS):
     import mlp as mlpcore
     mlpcore.MAX_EPOCHS=60
     _,info=train_one(Xi,Yi,Xv,Yv,hidden,drop,wd,seed,kind)
     extended=bool(h==1 and scale=='bps' and info['epochs_run']>=60)
     if extended:
      mlpcore.MAX_EPOCHS=120
      _,info=train_one(Xi,Yi,Xv,Yv,hidden,drop,wd,seed,kind)
     info['extended_120']=extended
     E=max(1,info['best_epoch'])
     net,_=train_one(Xt,Yt,None,None,hidden,drop,wd,seed,kind,fixed_epochs=E);ps=predict_t(net,Xb).numpy();preds.append(ps)
     for i,(W,b) in enumerate(state_to_params(net.state_dict())):save[f'W{i}_s{si}']=W;save[f'b{i}_s{si}']=b
     recs.append(dict(seed=seed,extended_120=extended,stage1_best_epoch=info['best_epoch'],stage1_epochs_run=info['epochs_run'],stage1_best_val=info['best_val'],stage2_epochs=E,stage1_nonfinite=bool(info['best_epoch']==0)))
    P=np.mean(preds,axis=0).astype(np.float64)*sd2+mu2;sufx='__mlp' if kind=='mse' else '__mlphuber'
    out['Y_cs_'+scale+sufx]=P[:,0];out['Y_cp_'+scale+sufx]=P[:,1]
    nonfinite=not np.isfinite(P).all();stds=np.nanstd(P,axis=0);flat=bool((stds<1e-8).any() or not np.isfinite(stds).all())
    log.append(dict(month=tm,h=h,scale=scale,loss=kind,hidden=hidden,dropout=drop,weight_decay=wd,seeds=recs,pred_std_cs=float(stds[0]),pred_std_cp=float(stds[1]),failed=bool(nonfinite or flat),nonfinite=bool(nonfinite),constant=flat,seconds=time.perf_counter()-t1))
    write_json(OUT/'checks'/f'{tag}_h{h}_{scale}_{kind}_network.json',log[-1])
    np.savez_compressed(OUT/'weights'/f'{tag}_h{h}_{scale}_{kind}.npz',hidden=np.array(hidden),mu=mu2,sd=sd2,Bsub=B[:NSUB][:,cp].astype(np.float32),pred_seeds_sub=np.stack([x[:NSUB] for x in preds]),pred_final_sub=P[:NSUB],**save)
    print('NET',tag,h,scale,kind,'failed',log[-1]['failed'],'epochs',[r['stage2_epochs'] for r in recs],'s',round(log[-1]['seconds'],1),flush=True)
  path=OUT/'tasks'/f'{tag}_h{h}_mlp.parquet';assert not path.exists();out.to_parquet(path,index=False,compression='zstd')
 write_json(OUT/'checks'/f'{tag}_mlp_leakage.json',leak);write_json(OUT/'checks'/f'{tag}_log.json',log)
 write_json(OUT/'timing'/f'{tag}_mlp.json',{'wall_s':time.perf_counter()-t0,'rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'threads':THREADS,'month':tm,'hs':hs})
 print('DONE',tag,round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':main()
