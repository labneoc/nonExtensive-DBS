# =============================================================================
# nonExtensive-DBS :: s21c_saturation_bilateral.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Two checks on the T contrast (4470-recording set, STN vs outside).
1. Saturation. Saturation is more frequent inside the STN. If the masked samples leave residual
   distortion, the STN effect on log T should grow with the amount of saturation. Tests:
   (a) LMM lT ~ STN * log10(1 + saturated samples) + lP + lmua; (b) STN effect by saturation stratum
   (none / low / high); (c) STN effect in saturated recordings restricted to the power range of the
   unsaturated ones (does lower amplitude alone explain the smaller contrast without saturation?);
   (d) within unsaturated recordings, STN effect by power tertile.
2. Bilateral agreement: Spearman rho(left, right) of power- and MUA-adjusted patient medians of log T,
   inside vs outside the STN, and a patient-bootstrap CI of the difference.
Writes logs/s21c.log.
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
from scipy import stats
from pathlib import Path
warnings.filterwarnings('ignore')
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's21c.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
RNG = np.random.default_rng(213); NB = 2000

D = pd.read_csv(A / 'tables' / 's12_table_v2.csv').dropna(subset=['qres', 'lT', 'lP', 'lmua'])
S = D[D.group.isin(['STN', 'outside'])].copy(); S['y'] = (S.group == 'STN').astype(int)
S['lsat'] = np.log10(1 + S.n_clip_samples); S['sat'] = (S.n_clip_samples > 0).astype(int)
P(f'STN vs outside: {len(S)} recordings, {S.patient.nunique()} patients')
P('fraction with any saturation: ' + ', '.join(f'{g} {S[S.group == g].sat.mean():.3f}' for g in ['STN', 'outside']))
P('median log10 power, unsaturated vs saturated: ' +
  ', '.join(f'{g} {S[(S.group == g) & (S.sat == 0)].lP.median():.3f} vs {S[(S.group == g) & (S.sat == 1)].lP.median():.3f}' for g in ['STN', 'outside']))

def eff(df, f='lT ~ y + lP + lmua', term='y'):
    m = smf.mixedlm(f, df, groups=df['patient']).fit(reml=True); ci = m.conf_int()
    return m.params[term], ci.loc[term, 0], ci.loc[term, 1], m.pvalues[term], len(df)
def show(label, r):
    P(f'   {label:58s} n={r[4]:4d}  {r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}] p={r[3]:.2g}')

P('\n1. Saturation')
P(' (a) interaction STN x log10(1 + saturated samples), adjusted for log power and log MUA')
m = smf.mixedlm('lT ~ y * lsat + lP + lmua', S, groups=S['patient']).fit(reml=True); ci = m.conf_int()
for t in ['y', 'lsat', 'y:lsat']:
    P(f'   {t:8s} {m.params[t]:+.4f} [{ci.loc[t, 0]:+.4f}, {ci.loc[t, 1]:+.4f}] p={m.pvalues[t]:.2g}')
P(' (b) STN effect on log T by saturation stratum')
sat = S[S.sat == 1]; med = sat.n_clip_samples.median()
show('no saturation', eff(S[S.sat == 0]))
show(f'saturated, below median ({med:.0f} samples)', eff(sat[sat.n_clip_samples <= med]))
show('saturated, above median', eff(sat[sat.n_clip_samples > med]))
show('all saturated', eff(sat))
P(' (c) saturated recordings restricted to the power range of unsaturated recordings (per group, 5th-95th pct)')
keep = []
for g in ['STN', 'outside']:
    lo, hi = S[(S.group == g) & (S.sat == 0)].lP.quantile([.05, .95])
    keep.append(sat[(sat.group == g) & sat.lP.between(lo, hi)])
show('saturated, power-matched', eff(pd.concat(keep)))
P(' (d) unsaturated recordings by tertile of log power (STN effect)')
U = S[S.sat == 0].copy(); U['tert'] = pd.qcut(U.lP, 3, labels=False)
for t in range(3):
    u = U[U.tert == t]
    if u.y.sum() >= 20:
        show(f'tertile {t + 1} (n STN {int(u.y.sum())})', eff(u))
P(' (e) all recordings, STN effect with log power x STN interaction (does the contrast grow with power?)')
m = smf.mixedlm('lT ~ y * lP + lmua', S, groups=S['patient']).fit(reml=True); ci = m.conf_int()
for t in ['y', 'y:lP']:
    P(f'   {t:8s} {m.params[t]:+.4f} [{ci.loc[t, 0]:+.4f}, {ci.loc[t, 1]:+.4f}] p={m.pvalues[t]:.2g}')

P('\n2. Bilateral agreement of adjusted log T: inside vs outside the STN')
H = {}
for g in ['STN', 'outside']:
    G = D[D.group == g].copy(); G['lT_adj'] = smf.ols('lT ~ lP + lmua', G).fit().resid
    H[g] = G.groupby(['patient', 'side']).lT_adj.median().unstack('side').dropna()
pats = sorted(set(H['STN'].index) & set(H['outside'].index))
rho = {g: stats.spearmanr(H[g].loc[pats].iloc[:, 0], H[g].loc[pats].iloc[:, 1])[0] for g in H}
bs = []
for _ in range(NB):
    pp = RNG.choice(pats, len(pats))
    r = [stats.spearmanr(H[g].loc[pp].iloc[:, 0], H[g].loc[pp].iloc[:, 1])[0] for g in ['STN', 'outside']]
    bs.append(r[0] - r[1])
bs = np.array(bs)
P(f'   patients with both sides in both groups: {len(pats)}')
P(f'   rho STN {rho["STN"]:.3f}, outside {rho["outside"]:.3f}; difference {rho["STN"] - rho["outside"]:+.3f} '
  f'[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]; bootstrap fraction <= 0: {(bs <= 0).mean():.3f}')
P('done')
