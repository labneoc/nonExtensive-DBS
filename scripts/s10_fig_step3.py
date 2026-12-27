# =============================================================================
# nonExtensive-DBS :: s10_fig_step3.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Figure for step 3 (reads tables/s08_table.csv, built with the per-recording Poisson reference of s22)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
A = Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
COL = {'outside': '#8c8c8c', 'STN': '#1f5fa8', 'class2_ventral': '#d9822b'}
K = pd.read_csv(A / 'tables' / 's08_table.csv')
fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
a = ax[0]
for g in ['outside', 'STN', 'class2_ventral']:
    s = K[K.group == g]; a.scatter(10 ** s.lT_B, 10 ** s.lT, s=3, alpha=0.25, color=COL[g], label=g.replace('_', ' ').replace('class2 ventral', 'class 2'), rasterized=True)
lim = [1, 300]; a.plot(lim, lim, 'k-', lw=0.8, label='identity')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(1, 30); a.set_ylim(1, 300)
a.set_xlabel(r'$T_{Poisson}$: own spikes at random times (ms)'); a.set_ylabel(r'$T_{BCS}$ observed (ms)')
a.legend(fontsize=6, frameon=False, markerscale=3, loc='upper left')
a.set_title('a  T against a per-recording Poisson reference', loc='left', fontsize=9)
a = ax[1]
data = [K.loc[K.group == g, 'dT'].dropna() for g in ['outside', 'STN', 'class2_ventral']]
bp = a.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
for b, g in zip(bp['boxes'], ['outside', 'STN', 'class2_ventral']):
    b.set_facecolor(COL[g])
for m in bp['medians']: m.set_color('k')
a.axhline(0, color='k', lw=0.6); a.set_xticklabels(['outside', 'STN', 'class 2'])
a.set_ylabel(r'$\log_{10}(T_{obs}/T_{Poisson})$'); a.set_title('b  lengthening of T by spike timing', loc='left', fontsize=9)
a = ax[2]
data = [K.loc[K.group == g, 'fano50'].dropna() for g in ['outside', 'STN', 'class2_ventral']]
bp = a.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
for b, g in zip(bp['boxes'], ['outside', 'STN', 'class2_ventral']):
    b.set_facecolor(COL[g])
for m in bp['medians']: m.set_color('k')
a.axhline(1, color='k', lw=0.6, ls=':'); a.set_yscale('log'); a.set_xticklabels(['outside', 'STN', 'class 2'])
a.set_ylabel('Fano factor of spike counts, 50 ms'); a.set_title('c  intermittency of firing', loc='left', fontsize=9)
fig.tight_layout(); fig.savefig(A / 'figures' / 'fig_step3_T_mechanism.png'); fig.savefig(A / 'figures' / 'fig_step3_T_mechanism.pdf'); print('ok')
