# =============================================================================
# nonExtensive-DBS :: s20_fig_bcs.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Figure of the Beck-Cohen-Swinney tests (s18): a timescale separation, b family of f(beta),
c q predicted from f(beta) vs q_glob, d residual q against window length. Writes figures/s20_bcs.png/.pdf."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
A = Path(__file__).resolve().parents[1]
D = pd.read_csv(A / 'tables' / 's18_table.csv')
C = {'outside': '#8c8c8c', 'STN': '#1f5fa8', 'class2_ventral': '#d9822b'}
L = {'outside': 'outside', 'STN': 'STN', 'class2_ventral': 'class 2'}
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
f, ax = plt.subplots(1, 4, figsize=(11, 2.8))
for g in C:
    s = D[D.group == g]
    ax[0].hist(np.log10(s.sep), bins=40, histtype='step', color=C[g], density=True, label=L[g])
    ok = s.snr_1T > 1
    ax[1].hist(s.rfam_1T[ok].clip(-12, 4), bins=np.linspace(-12, 4, 41), histtype='step', color=C[g], density=True)
    ax[2].scatter(s.qpred_gamma_1T, s.qglob, s=2, color=C[g], alpha=.3, lw=0)
    m = [s.qres_1T.median(), s.qres_2T.median(), s.qres_5ms.median(), s.qres.median()]
    x = [10 ** s.lT.median(), 2 * 10 ** s.lT.median(), 5, 50]
    o = np.argsort(x); ax[3].plot(np.array(x)[o], np.array(m)[o], 'o-', color=C[g])
ax[0].axvline(1, ls=':', c='k'); ax[0].set_xlabel('log$_{10}$(T / τ)'); ax[0].set_ylabel('density'); ax[0].legend(frameon=False)
ax[0].set_title('a  timescale separation', loc='left')
for v, t in [(-1, 'Gamma'), (0, 'lognormal'), (1, 'inv-Gamma')]:
    ax[1].axvline(v, ls=':', c='k')
ax[1].text(.03, .97, 'dotted: Gamma (−1),\nlognormal (0),\ninverse Gamma (+1);\nvalues < −12 at −12', transform=ax[1].transAxes, ha='left', va='top', fontsize=6)
ax[1].set_xlabel('r = κ$_3$/|ψ$_2$(k)| of log β (noise-corrected)'); ax[1].set_title('b  distribution of β at T', loc='left')
ax[2].plot([1, 2], [1, 2], 'k:'); ax[2].set_xlim(1, 2); ax[2].set_ylim(1, 2)
ax[2].set_xlabel('q predicted from Gamma f(β)'); ax[2].set_ylabel('q$_{glob}$ measured'); ax[2].set_title('c  q from β', loc='left')
ax[3].set_xscale('log'); ax[3].axhline(1.01, ls=':', c='k'); ax[3].set_xlabel('standardisation window (ms)'); ax[3].set_ylabel('median q$_{res}$')
ax[3].set_title('d  residual q vs window', loc='left')
f.tight_layout(); f.savefig(A / 'figures' / 's20_bcs.png', dpi=200); f.savefig(A / 'figures' / 's20_bcs.pdf')
