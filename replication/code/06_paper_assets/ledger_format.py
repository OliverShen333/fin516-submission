"""Published numeric formatters, including the p96 three-decimal quartile rule."""
def f(v, rid, unit):
    v = float(v)
    if rid.startswith('p96.quartile.'):
        return f'{v:.3f}'.replace('-', '$-$')
    if rid.startswith(('p81.', 'p82.')):
        return f'{v:,.0f}' if unit == 'count' else f'{v:.2f}'.replace('-', '$-$')
    if rid.startswith(('p50.', 'p51.', 'p52.', 'p53.', 'p54.', 'p55.', 'p56.', 'p57.', 'p58.', 'p59.', 'p60.', 'p61.', 'p62.', 'p63.', 'p64.', 'p65.', 'p66.', 'p67.', 'p68.', 'p69.', 'p70.', 'p71.', 'p72.', 'p73.', 'p74.', 'p75.', 'p76.', 'p77.', 'p78.', 'p79.', 'p80.', 'p84.', 'p85.', 'p86.', 'p87.', 'p88.', 'p89.', 'p90.', 'p91.', 'p92.', 'p93.', 'p94.', 'p95.')): return f2(v, rid, unit)
    if unit == 'correlation' or rid.endswith('.ic') or rid.endswith('.rank_ic') or 'max_abs_delta_ic' in rid:
        return f'{v:.3f}'.replace('-', '$-$')
    if rid.endswith(('.r2_train', '.r2_centered')):
        return (f'{100*v:.1f}'.replace('-', '$-$')) + r'\%'
    return f'{100*v:.1f}'.replace('-', '$-$')

def f2(v, rid, unit):
    neg = lambda s: s.replace('-', '$-$')
    last = rid.split('.')[-1]
    if rid.startswith('p84.') or rid.startswith('p86.'): return neg(f'{v:.3f}')
    if rid.startswith(('p87.', 'p88.', 'p91.')): return neg(f'{v:.2f}' if last == 'ratio' else f'{v:.3f}')
    if rid.startswith('p90.'): return (f'{v:,.0f}' if last == 'n' else neg(f'{v:.3f}'))
    if rid.startswith('p92.'): return f'{v:.0f}'
    if rid.startswith('p95.'): return neg(f'{v:.3f}')
    if rid.startswith('p94.'):
        if last.startswith('n') and 'share' not in last or last.startswith('hit_denominator') and 'share' not in last: return f'{v:,.0f}'
        return f'{100*v:.4f}' + r'\%' if 'nofill' in last else f'{100*v:.2f}' + r'\%'
    if rid.startswith('p93.'):
        if last == 'perp_share': return f'{100*v:.1f}' + r'\%'
        if last.endswith('events'): return f'{v:,.0f}'
        if last == 'D_median': return f'{v:.2f}'
        return neg(f'{v:.3f}')
    if rid.startswith('p89.'): return f'{100*v:.0f}' + r'\%' if last == 'share' else neg(f'{v:.3f}')
    if rid.startswith('p85.'): return f'{v:.0f}' if last in ('n_months', 'n_pos', 'n_tree_above_ols') else (neg(f'{100*v:.1f}') + r'\%' if last == 'r2' else neg(f'{v:.3f}'))
    if rid.startswith('p80.'): return f'{100*v:.1f}' + r'\%'
    if rid.startswith('p79.'):
        if last == 'ic': return neg(f'{v:.3f}')
        if last == 'pp': return neg(f'{v:.1f}')
        if last in ('total', 'within', 'comp'): return neg(f'{v:.3f}')
    if 'delta_ic' in rid or 'max_abs_delta_ic' in rid or last in ('diff_ic',): return neg(f'{v:.4f}')
    if last in ('ic', 'rank_ic') or last.endswith('_ic'): return neg(f'{v:.3f}')
    if last in ('max_bp', 'min_bp'): return f'{v:.3f}'
    if last in ('max_over_d10', 'max_over_d50'): return f'{100*v:.1f}' + r'\%'
    if last == 'above05_share': return f'{100*v:.2f}' + r'\%'
    if last.endswith('share') or last in ('coverage', 'share', 'retained_share') or 'coverage' in rid or 'K1_retained_share' in rid: return f'{100*v:.1f}' + r'\%'
    if last in ('r2_train', 'r2_centered', 'loo_r2', 'rolling_r2', 'ic2'): return neg(f'{100*v:.1f}') + r'\%'
    if rid.startswith(('p63.', 'p64.', 'p65.', 'p66.', 'p67.', 'p68.', 'p69.', 'p70.', 'p71.', 'p72.', 'p73.', 'p74.', 'p75.', 'p76.', 'p77.', 'p78.', 'p79.', 'p80.')) and last in ('all_events', 'signal_events'): return f'{v:,.0f}'
    if rid.startswith(('p63.', 'p64.', 'p65.', 'p66.', 'p67.', 'p68.', 'p69.', 'p70.', 'p71.', 'p72.', 'p73.', 'p74.', 'p75.', 'p76.', 'p77.', 'p78.', 'p79.', 'p80.')) and last.startswith('D_q'): return f'{v:.2f}'
    if rid.startswith('p66.') and last.startswith('basis_q'): return neg(f'{v:.2f}')
    if rid.startswith('p68.') and last.endswith('_catch'): return f'{100*v:.1f}' + r'\%'
    if rid.startswith('p67.') and last.endswith('_records'): return f'{v/1e6:.2f}'
    if rid.startswith('p67.') and last.endswith('_usdt'): return f'{v/1000:.1f}'
    if last == 'hit': return f'{100*v:.1f}' + r'\%'
    if last.startswith('share_') or ((rid.startswith('p59.oos.conv') or rid.startswith(('p60.conv', 'p69.conv'))) and last[:2] in ('F_', 'L_')): return neg(f'{100*v:.1f}') + r'\%'
    if last in ('std', 'max_jump', 'calibration', 'spread', 'ic_min', 'ic_max'): return neg(f'{v:.3f}')
    if last == 'ratio': return neg(f'{v:.2f}')
    if 'slope' in last: return neg(f'{v:.4f}')
    if last in ('inc_spot', 'inc_perp', 'diff'): return neg(f'{v:.1f}')
    if last in ('mean_g', 'mean_net', 'mean_cost', 'median_g', 'median_net'): return neg(f'{v:.2f}')
    if unit == 'count' or last in ('n', 'vif_ge10_features') or 'condition' in last or last.startswith('n_'): return f'{v:,.0f}'
    return neg(f'{v:.4g}')
