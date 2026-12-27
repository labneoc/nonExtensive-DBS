# =============================================================================
# nonExtensive-DBS :: s13b_trait_control.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 5b. Control for the bilateral patient trait found in s13 (STN q_res and T agree between
hemispheres after power/MUA adjustment). Both hemispheres were recorded in one surgery ('trial' = 'LR'),
so a session-wide factor (amplifier, electrode batch, anaesthesia, arousal) could create the agreement.
Refuting control: the same left-right agreement outside the STN. If it is as large outside, the trait is
session-wide, not nuclear. Second control: STN value minus the outside value of the same hemisphere.
Writes logs/s13b.log, tables/s13b_trait.csv.
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
from pathlib import Path
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's13b.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
D = pd.read_csv(A / 'tables' / 's12_table_v2.csv').dropna(subset=['qres', 'lT', 'lP', 'lmua'])
rows = []
def agree(df, y, label):
    H = df.groupby(['patient', 'side'])[y].median().unstack('side').dropna()
    r, p = stats.spearmanr(H['LEFT'], H['RIGHT'])
    rng = np.random.default_rng(3); bs = []
    for b in range(2000):
        i = rng.integers(0, len(H), len(H)); bs.append(stats.spearmanr(H['LEFT'].values[i], H['RIGHT'].values[i])[0])
    rows.append(dict(set=label, y=y, n=len(H), rho=r, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=p))
for grp in ['STN', 'outside', 'class2_ventral']:
    G = D[D.group == grp].copy()
    for y in ['qres', 'lT', 'lP']:
        if y != 'lP':
            G[y + '_adj'] = smf.ols(f'{y} ~ lP + lmua', G).fit().resid; agree(G, y + '_adj', grp)
        else:
            agree(G, y, grp)
# STN minus outside, same hemisphere, adjusted within each group
adj = []
for grp in ['STN', 'outside']:
    G = D[D.group == grp].copy()
    for y in ['qres', 'lT']:
        G[y + '_adj'] = smf.ols(f'{y} ~ lP + lmua', G).fit().resid
    adj.append(G.groupby(['patient', 'side'])[['qres_adj', 'lT_adj']].median().add_suffix('_' + grp))
M = pd.concat(adj, axis=1).dropna()
for y in ['qres_adj', 'lT_adj']:
    M[y + '_diff'] = M[y + '_STN'] - M[y + '_outside']
    H = M[y + '_diff'].unstack('side').dropna(); r, p = stats.spearmanr(H['LEFT'], H['RIGHT'])
    rows.append(dict(set='STN minus outside', y=y, n=len(H), rho=r, lo=np.nan, hi=np.nan, p=p))
    r2, p2 = stats.spearmanr(M[y + '_STN'], M[y + '_outside'])
    P(f'   within hemisphere, STN vs outside {y}: rho = {r2:.3f} p = {p2:.2g} (n = {len(M)} hemispheres)')
T = pd.DataFrame(rows); T.to_csv(A / 'tables' / 's13b_trait.csv', index=False, float_format='%.4g')
P('Left-right agreement of patient medians (Spearman, 95% CI by patient bootstrap); _adj = residual of y ~ lP + lmua within the group:')
P(T.round(3).to_string(index=False))
