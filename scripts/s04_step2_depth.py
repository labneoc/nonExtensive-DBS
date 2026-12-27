# =============================================================================
# nonExtensive-DBS :: s04_step2_depth.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 2. Depth profiles of q, residual q, T, power, MUA and NRMS around STN entry and exit.

Reads  : ANALYSIS/tables/s02_analysis_table.csv (sp band, saturation-masked, >20% masked excluded)
Writes : ANALYSIS/tables/s04_*.csv, ANALYSIS/logs/s04.log

(1) Profiles: each variable vs depth relative to entry (dorsal border) and to exit (ventral border),
    LMM  v ~ C(rel_mm) + (1|patient)  -> marginal profile with CIs.
(2) Border sharpness and position, per trajectory: sigmoid fit
        v(d) = a + b / (1 + exp(-(d - d0)/s))
    entry window: entry-6 mm .. min(exit, entry+3 mm); exit window: max(entry, exit-3 mm) .. exit+5 mm.
    d0 relative to the labelled border (negative = the variable changes before the label, dorsally),
    s = transition width (mm). Variables standardised within trajectory so b is in SD units.
    Paired comparison vs NRMS within trajectory: LMM (d0_v - d0_NRMS) ~ 1 + (1|patient).
(3) Ventral border by what lies below: exit into class2_ventral vs exit into class 0.
"""
import warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's04.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
pd.set_option('display.width', 220)

D = pd.read_csv(A / 'tables' / 's02_analysis_table.csv')
TR = pd.read_csv(A.parent / 'ANALYSIS_READY' / 'metadata' / 'trajectories_276.csv')
ok_tr = TR[(TR.has_STN) & (~TR.stn_interrupted)].traj_id
D = D[D.traj_id.isin(ok_tr)].copy()
D['rel_in'] = D.depth_rel_entry_um / 1000.0
D['rel_out'] = D.depth_rel_exit_um / 1000.0
VARS = ['lNRMS', 'lP', 'lmua', 'qglob', 'qres', 'lT']
P('trajectories with an uninterrupted STN:', D.traj_id.nunique(), ' recordings', len(D), ' patients', D.patient.nunique())

# (1) profiles -------------------------------------------------------------
prof = []
for ref, lo, hi in [('rel_in', -6, 3), ('rel_out', -3, 5)]:
    S = D[(D[ref] >= lo) & (D[ref] <= hi) & (np.isclose(D[ref] % 1, 0))].copy()
    S['bin'] = S[ref].round().astype(int)
    for v in VARS:
        Sv = S.dropna(subset=[v])
        m = smf.mixedlm(f'{v} ~ C(bin) - 1', Sv, groups=Sv['patient']).fit(reml=True)
        ci = m.conf_int()
        for k in m.params.index:
            if not k.startswith('C(bin)'):
                continue
            b = int(k.split('[')[1].rstrip(']'))
            prof.append(dict(ref=ref, var=v, rel_mm=b, est=m.params[k], lo=ci.loc[k, 0], hi=ci.loc[k, 1],
                             n=int((Sv.bin == b).sum()), frac_STN=float((Sv[Sv.bin == b].group == 'STN').mean()),
                             frac_class2=float((Sv[Sv.bin == b].group == 'class2_ventral').mean())))
PR = pd.DataFrame(prof); PR.to_csv(A / 'tables' / 's04_profiles.csv', index=False, float_format='%.5g')
P('\n(1) LMM profiles written: s04_profiles.csv'); P(PR.pivot_table(index=['ref', 'rel_mm'], columns='var', values='est').round(3).to_string())

# (2) sigmoid borders --------------------------------------------------------
def sig(d, a, b, d0, s):
    return a + b / (1 + np.exp(-(d - d0) / s))

def fit_border(d, v, sign):
    v = (v - v.mean()) / (v.std() if v.std() > 0 else 1)
    v = sign * v                                         # orient so that the step is upward into the region
    try:
        p, _ = curve_fit(sig, d, v, p0=[v.min(), v.max() - v.min(), 0.0, 0.5],
                         bounds=([-10, 0, -4, 0.05], [10, 20, 4, 4]), maxfev=20000)
        res = v - sig(d, *p); r2 = 1 - (res ** 2).sum() / ((v - v.mean()) ** 2).sum()
        return p[2], p[3], p[1], r2
    except Exception:
        return np.nan, np.nan, np.nan, np.nan

# expected direction of change entering STN (from step 1 group medians): sign of (STN - outside)
dirs = {}
for v in VARS:
    g = D.groupby('group')[v].median(); dirs[v] = 1.0 if g['STN'] >= g['outside'] else -1.0
P('\nsign of STN - outside per variable:', dirs)
rows = []
for tid, g in D.groupby('traj_id'):
    g = g.sort_values('depth_um')
    for border, ref, lo, hi_fn in [('entry', 'rel_in', -6, lambda g: min(3.0, (g.depth_rel_entry_um - g.depth_rel_exit_um).iloc[0] / 1000.0)),
                                   ('exit', 'rel_out', None, None)]:
        if border == 'entry':
            w = g[(g[ref] >= -6) & (g[ref] <= hi_fn(g))]; sgn = 1
        else:
            ext = (g.depth_rel_entry_um - g.depth_rel_exit_um).iloc[0] / 1000.0   # = exit - entry (>=0)
            w = g[(g[ref] >= max(-3.0, -ext)) & (g[ref] <= 5)]; sgn = -1         # leaving STN: step is downward
        if len(w) < 6 or w.group.eq('STN').sum() < 2 or (~w.group.eq('STN')).sum() < 3:
            continue
        below = 'class2' if (border == 'exit' and (w.group == 'class2_ventral').any()) else 'class0'
        for v in VARS:
            ww = w.dropna(subset=[v])
            if len(ww) < 6:
                continue
            d0, s, b, r2 = fit_border(ww[ref].values, ww[v].values, sgn * dirs[v])
            rows.append(dict(traj_id=tid, patient=g.patient.iloc[0], border=border, below=below, var=v,
                             d0_mm=d0, width_mm=s, step_sd=b, r2=r2, n=len(ww)))
B = pd.DataFrame(rows); B.to_csv(A / 'tables' / 's04_border_fits.csv', index=False, float_format='%.5g')
good = B[(B.r2 >= 0.5) & (B.step_sd > 0.5)]
P('\n(2) border fits: total', len(B), ' kept (R2>=0.5, step>0.5 SD):', len(good))
P(good.groupby(['border', 'var']).agg(n=('d0_mm', 'size'), d0_med=('d0_mm', 'median'), width_med=('width_mm', 'median'),
                                      step_med=('step_sd', 'median')).round(3).to_string())
P('  fraction of trajectories with a usable border fit, by variable:')
P((good.groupby(['border', 'var']).size() / B.groupby(['border', 'var']).size()).round(3).unstack().to_string())

cmp = []
for border in ['entry', 'exit']:
    W = good[good.border == border].pivot_table(index=['traj_id', 'patient'], columns='var', values=['d0_mm', 'width_mm'])
    for v in VARS:
        if v == 'lNRMS':
            continue
        for q in ['d0_mm', 'width_mm']:
            if (q, v) not in W or (q, 'lNRMS') not in W:
                continue
            dd = (W[(q, v)] - W[(q, 'lNRMS')]).dropna().reset_index(); dd.columns = ['traj_id', 'patient', 'diff']
            if dd.patient.nunique() < 8:
                continue
            m = smf.mixedlm('diff ~ 1', dd, groups=dd['patient']).fit(reml=True); ci = m.conf_int().loc['Intercept']
            cmp.append(dict(border=border, var=v, quantity=q, n_traj=len(dd), n_pat=dd.patient.nunique(),
                            diff_vs_NRMS=m.params['Intercept'], lo=ci[0], hi=ci[1], p=m.pvalues['Intercept']))
C = pd.DataFrame(cmp); C.to_csv(A / 'tables' / 's04_border_vs_nrms.csv', index=False, float_format='%.4g')
P('\nPaired vs NRMS within trajectory (LMM, patient random intercept). d0: negative = earlier (dorsal) / '
  'width: negative = sharper'); P(C.round(4).to_string(index=False))

# (3) ventral border: what lies below
E = good[good.border == 'exit']
P('\n(3) exit border by tissue below:'); P(E.groupby(['var', 'below']).agg(n=('d0_mm', 'size'), d0=('d0_mm', 'median'),
                                                                         width=('width_mm', 'median'), step=('step_sd', 'median')).round(3).to_string())
P('done')
