"""Small schematics for definition cards (toy data, fixed seed)."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys,numpy as np
import matplotlib.pyplot as plt
import report_figs as rf
from pathlib import Path
FIG=Path(_fin_config.resolve('repo', 'results/2026-12-05_general23/report/figures'))
def d_unified(ax,T,k):
    rf.flow_boxes(ax,T,k,[(.02,.62,.46,.3,'event seconds\n(|z|>=4 trigger)','a2'),(.02,.12,.46,.3,'all grid5 seconds\n(|z| 0 to 6+)','a1'),(.58,.37,.4,.3,'one model\ntrained on all','accent')],[((.48,.77),(.58,.56)),((.48,.27),(.58,.48))])
def d_strat(ax,T,k):
    r=np.random.default_rng(1);x=r.normal(size=60);bins=[(-3,-1,'a1',.4),(-1,1,'comb',1.0),(1,3,'a2',1.8)]
    for lo,hi,c,s in bins:
        m=(x>=lo)&(x<hi);ax.scatter(x[m],s*x[m]*.5+r.normal(scale=.5,size=m.sum()),s=9,color=T[c]);xs=np.array([lo,hi]);ax.plot(xs,s*xs*.5,color=T[c],lw=2.2)
    ax.set_xticks([]);ax.set_yticks([]);ax.text(.03,.93,'slope differs by bin',transform=ax.transAxes,fontsize=8.5*k,fontweight='bold',va='top',color=T['ink'])
def d_sym(ax,T,k):
    r=np.random.default_rng(2);x=r.normal(size=40);y=.8*x+r.normal(scale=.5,size=40)
    ax.scatter(x,y,s=9,color=T['a1']);ax.scatter(-x,-y,s=9,color=T['a2'],marker='s');ax.plot([-3,3],[-2.4,2.4],color=T['ink2'],lw=2);ax.axhline(0,color=T['muted'],lw=.8);ax.axvline(0,color=T['muted'],lw=.8)
    ax.set_xticks([]);ax.set_yticks([]);ax.text(.03,.93,'mirror rows: (x,y) and (-x,-y)',transform=ax.transAxes,fontsize=8.5*k,fontweight='bold',va='top',color=T['ink'])
def d_jump(ax,T,k):
    z=np.linspace(3,5,40);y=.2+.05*(z-3)+np.where(z>=4,.06,0)
    ax.plot(z[z<4],y[z<4],color=T['a1'],lw=2.4);ax.plot(z[z>=4],y[z>=4],color=T['a1'],lw=2.4);ax.axvline(4,color=T['muted'],ls=':');ax.annotate('jump',xy=(4,.27),xytext=(4.2,.2),arrowprops=dict(arrowstyle='->',color=T['a2']),color=T['a2'],fontsize=9*k)
    ax.set_xlabel('|z|');ax.set_ylabel('IC');ax.set_yticks([]);ax.text(.03,.93,'toy: step of +0.06 at |z|=4',transform=ax.transAxes,fontsize=8.5*k,fontweight='bold',va='top',color=T['ink'])
def d_select(ax,T,k):
    ax.bar([0,1],[.30,.38],color=[T['a1'],T['a2']],width=.55);ax.set_xticks([0,1]);ax.set_xticklabels(['grid5 sec.\n|z| in [4,4.5)','event sec.\n|z| in [4,4.5)']);ax.set_yticks([]);ax.set_ylabel('IC');ax.text(.03,.93,'toy: gap = selection effect',transform=ax.transAxes,fontsize=8.5*k,fontweight='bold',va='top',color=T['ink'])
def main():
    for n,f,t in [('D1',d_unified,'Unified model'),('D2',d_strat,'Stratified OLS'),('D3',d_sym,'Symmetric augmentation'),('D4',d_jump,'Threshold jump'),('D5',d_select,'Event selection effect')]:
        rf.save_all(lambda T,mob,f=f,t=t:rf.schematic(T,mob,f,t),n,FIG)
if __name__=='__main__':main()
