# Resolve every runtime root through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Derived tables for the report: headline bins, gross-return space, selection effect, importance, coefficient curves, sample-selection summaries."""
import os
import numpy as np,pandas as pd
from pathlib import Path
RES=Path(_fin_config.resolve('repo', 'results/2026-12-04_general_unified'));T=Path(os.environ['V18_TABLES']) if os.environ.get('V18_TABLES') else RES/'tables'
def main():
    pm=pd.read_csv(T/'period_metrics.csv');pdt=pd.read_csv(T/'period_details.csv')
    # wide headline: ALL period, h5/h1, per model, leg, scale, subset, axis, bin
    keys=['period','horizon','leg','scale','model','subset','axis','bin']
    w=pm[pm.scope=='period'].pivot_table(index=keys,columns='metric',values='value',aggfunc='first')
    lo=pm[pm.scope=='period'].pivot_table(index=keys,columns='metric',values='ci_lo',aggfunc='first').add_suffix('_lo')
    hi=pm[pm.scope=='period'].pivot_table(index=keys,columns='metric',values='ci_hi',aggfunc='first').add_suffix('_hi')
    nn=pm.groupby(keys).n.first()
    H=w.join(lo).join(hi).join(nn).reset_index();H.to_csv(T/'headline_wide.csv',index=False)
    # gross-return space: bins x models, period ALL
    d=pdt[(pdt.scope=='period')&(pdt.period=='ALL')&(pdt.axis.isin(['zc','zf','all']))].copy()
    base=d[(d.subset=='grid5')&(d.axis=='all')].groupby(['horizon','leg','scale','model']).n.first().rename('n_all_grid5')
    d=d.merge(base.reset_index(),on=['horizon','leg','scale','model'],how='left')
    d['row_share']=d.n/d.n_all_grid5;d['rows_per_day']=d.n/d.days_total;d['top_group_rows_per_day']=.2*d.rows_per_day
    cols=['horizon','leg','scale','model','subset','axis','bin','n','days_total','row_share','rows_per_day','top_group_rows_per_day','top_mean_bp','quintile_spread','ic']
    g=d[cols];ci=pm[(pm.period=='ALL')&(pm.metric=='top_mean_bp')][['horizon','leg','scale','model','subset','axis','bin','ci_lo','ci_hi']].rename(columns={'ci_lo':'top_mean_bp_lo','ci_hi':'top_mean_bp_hi'})
    g=g.merge(ci,on=['horizon','leg','scale','model','subset','axis','bin'],how='left');g.to_csv(T/'gross_space.csv',index=False)
    # tree importance: n-weighted relative MSE increase by group x bin
    im=pd.read_csv(T/'importance_raw.csv.gz');base=im[im.group=='__baseline__'].groupby(['horizon','scale','leg','bin']).apply(lambda x:pd.Series(dict(base_sse=(x.n*x.base_mse).sum(),n=x.n.sum(),var_sse=(x.n*x.var_y).sum())),include_groups=False).reset_index()
    inc=im[im.group!='__baseline__'].assign(sse_inc=lambda x:x.n*x.mse_increase).groupby(['horizon','scale','leg','bin','group']).sse_inc.sum().reset_index()
    nrep=im[im.group!='__baseline__'].groupby(['horizon','scale','leg','bin','group']).repeat.nunique().rename('nrep').reset_index()
    out=inc.merge(base,on=['horizon','scale','leg','bin']).merge(nrep,on=['horizon','scale','leg','bin','group'])
    out['sse_inc']=out.sse_inc/out.nrep;out['rel_mse_increase']=out.sse_inc/out.base_sse;out['delta_r2_pp']=100*out.sse_inc/out.var_sse
    out.to_csv(T/'importance_by_bin.csv',index=False)
    # coefficient curves: mean/sd across months
    co=pd.read_csv(T/'coef.csv.gz');cs=co.groupby(['model','scale','horizon','leg','bin','term']).coef.agg(['mean','std','min','max','count']).reset_index();cs.to_csv(T/'coef_summary.csv',index=False)
    print('analyze done')
if __name__=='__main__':main()
