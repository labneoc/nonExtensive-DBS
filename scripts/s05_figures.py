# =============================================================================
# nonExtensive-DBS :: s05_figures.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Figures for steps 1-2 (reads ANALYSIS/tables, writes ANALYSIS/figures)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
A = Path(__file__).resolve().parents[1]; T = A / 'tables'; FG = A / 'figures'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
COL = {'outside': '#8c8c8c', 'STN': '#1f5fa8', 'class2_ventral': '#d9822b'}
LAB = {'outside': 'outside', 'STN': 'STN', 'class2_ventral': 'class 2 (ventral)'}
D = pd.read_csv(T / 's02_analysis_table.csv')

fig, ax = plt.subplots(2, 3, figsize=(10, 6.2))
# a, b: distributions with shuffled surrogate
for k, (col, scol, ttl, logy) in enumerate([('qres', 'qres_shuf', 'residual q (50 ms) vs shuffled', False),
                                            ('Tbcs_sp_S1', 'Tbcs_shuf_sp_S1', r'$T_{BCS}$ (ms) vs shuffled', True)]):
    a = ax[0, k]
    for i, g in enumerate(['outside', 'STN', 'class2_ventral']):
        r = D.loc[D.group == g, col].dropna(); s = D.loc[D.group == g, scol].dropna()
        bp = a.boxplot([r, s], positions=[i * 3, i * 3 + 1], widths=0.7, showfliers=False, patch_artist=True)
        for j, b in enumerate(bp['boxes']):
            b.set_facecolor(COL[g]); b.set_alpha(1.0 if j == 0 else 0.3)
        for m in bp['medians']:
            m.set_color('k')
    a.set_xticks([0.5, 3.5, 6.5]); a.set_xticklabels([LAB[g] for g in ['outside', 'STN', 'class2_ventral']])
    if logy:
        a.set_yscale('log')
    else:
        for qq, ls in [(7 / 5, ':'), (5 / 3, '--')]:
            a.axhline(qq, color='k', lw=0.6, ls=ls)
        a.text(7.7, 5 / 3, '5/3', fontsize=7, va='center'); a.text(7.7, 7 / 5, '7/5', fontsize=7, va='center')
        a.axhline(1.01, color='r', lw=0.6); a.text(7.7, 1.01, 'Gaussian\nceiling', fontsize=6, color='r', va='bottom')
    a.set_title(('a  ' if k == 0 else 'b  ') + ttl + '\n(solid = real, pale = time-shuffled)', loc='left', fontsize=9)
# c: LOPO AUC
a = ax[0, 2]
L1 = pd.read_csv(T / 's02_lopo_sp_S1.csv').set_index('features')
L2 = pd.read_csv(T / 's02_lopo_sp_S1_class2_vs_ventraloutside.csv').set_index('features')
feats = ['power', 'power+mua', 'NRMS', 'qres+T', 'power+mua+qres+T']
x = np.arange(len(feats))
for off, L, c, lab in [(-0.18, L1, COL['STN'], 'STN vs outside'), (0.18, L2, COL['class2_ventral'], 'class 2 vs ventral outside')]:
    v = L.loc[feats]
    a.errorbar(x + off, v.AUC, yerr=[v.AUC - v.lo, v.hi - v.AUC], fmt='o', color=c, ms=4, capsize=2, label=lab)
a.set_xticks(x); a.set_xticklabels(['power\n500-3k', '+MUA', 'NRMS', r'$q_{res}$+T', 'power+MUA\n+$q_{res}$+T'], fontsize=7)
a.axhline(0.5, color='k', lw=0.5); a.set_ylim(0.45, 1); a.set_ylabel('AUC, leave-one-patient-out')
a.legend(fontsize=7, frameon=False, loc='lower left'); a.set_title('c  between-patient AUC (46 patients)', loc='left', fontsize=9)
# d: power-matched
a = ax[1, 0]
PM = pd.read_csv(T / 's02_power_matched.csv').dropna(subset=['dqres'])
a.errorbar(10 ** PM.lP_med, PM.dqres, yerr=[PM.dqres - PM.lo, PM.hi - PM.dqres], fmt='o-', color=COL['STN'], ms=4, capsize=2)
a.axhline(0, color='k', lw=0.5); a.set_xscale('log')
a.set_xlabel(r'power 500-3000 Hz ($\mu V^2$), decile median'); a.set_ylabel(r'$\Delta q_{res}$ (STN - outside)')
a.set_title('d  residual q at matched power', loc='left', fontsize=9)
# e, f: depth profiles (z within variable, LMM estimates)
PR = pd.read_csv(T / 's04_profiles.csv')
for k, ref in enumerate(['rel_in', 'rel_out']):
    a = ax[1, 1 + k]
    for v, c, lab in [('lNRMS', 'k', 'NRMS'), ('lP', '#7f7f7f', 'power'), ('qres', COL['STN'], r'$q_{res}$'),
                      ('lT', '#c03d3d', r'$-\log T_{BCS}$')]:
        s = PR[(PR.ref == ref) & (PR['var'] == v)].sort_values('rel_mm')
        sg = -1 if v == 'lT' else 1
        e = sg * s.est; lo, hi = sg * s.lo, sg * s.hi
        mu, sd = e.mean(), e.std()
        a.plot(s.rel_mm, (e - mu) / sd, '-o', color=c, ms=3, label=lab)
        a.fill_between(s.rel_mm, (np.minimum(lo, hi) - mu) / sd, (np.maximum(lo, hi) - mu) / sd, color=c, alpha=0.12, lw=0)
    a.axvline(0, color='k', lw=0.5, ls='--')
    a.set_xlabel('depth relative to labelled STN ' + ('entry' if ref == 'rel_in' else 'exit') + ' (mm)')
    a.set_ylabel('standardised LMM estimate')
    a.set_title(('e  dorsal border' if k == 0 else 'f  ventral border'), loc='left', fontsize=9)
    if k == 0:
        a.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(FG / 'fig_step1_step2.png'); fig.savefig(FG / 'fig_step1_step2.pdf')
print('ok')
