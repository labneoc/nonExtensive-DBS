# =============================================================================
# nonExtensive-DBS :: s09_halfmm_border.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 3d. Is the dorsal lead of T over NRMS an artefact of 1 mm label quantisation?
Re-fit borders on the trajectories recorded at 0.5 mm steps (labels then fix the entry to +-0.25 mm).
Same sigmoid as s04. Writes tables/s09_halfmm_*.csv, logs/s09.log"""
import warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit
warnings.filterwarnings('ignore')
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's09.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
D = pd.read_csv(A / 'tables' / 's02_analysis_table.csv')
TR = pd.read_csv(A.parent / 'ANALYSIS_READY' / 'metadata' / 'trajectories_276.csv')
H = TR[TR.half_mm_steps & TR.has_STN & ~TR.stn_interrupted]
P('half-mm trajectories with STN:', len(H), ' patients', H.patient.nunique())
D = D[D.traj_id.isin(H.traj_id)].copy(); D['rel_in'] = D.depth_rel_entry_um / 1000
P('recordings:', len(D), ' depth steps in these trajectories (mm):', sorted(np.unique(np.diff(np.sort(D.depth_um.unique())) / 1000))[:5])

def sig(d, a, b, d0, s):
    return a + b / (1 + np.exp(-(d - d0) / s))
VARS = {'lNRMS': 1, 'lP': 1, 'qres': 1, 'lT': -1, 'lmua': 1}
rows = []
for tid, g in D.groupby('traj_id'):
    ext = (g.depth_rel_entry_um - g.depth_rel_exit_um).iloc[0] / 1000
    w = g[(g.rel_in >= -6) & (g.rel_in <= min(3, ext))]
    if len(w) < 6 or (w.group == 'STN').sum() < 2:
        continue
    step = np.median(np.diff(np.sort(w.depth_um))) / 1000
    for v, sg in VARS.items():
        ww = w.dropna(subset=[v]); y = sg * (ww[v] - ww[v].mean()) / ww[v].std(); d = ww.rel_in.values
        try:
            p, _ = curve_fit(sig, d, y, p0=[y.min(), y.max() - y.min(), 0, 0.5], bounds=([-10, 0, -4, 0.05], [10, 20, 4, 4]), maxfev=20000)
            r2 = 1 - ((y - sig(d, *p)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            rows.append(dict(traj_id=tid, patient=g.patient.iloc[0], step_mm=step, var=v, d0=p[2], width=p[3], step_sd=p[1], r2=r2))
        except Exception:
            pass
F = pd.DataFrame(rows); F.to_csv(A / 'tables' / 's09_halfmm_fits.csv', index=False, float_format='%.4g')
good = F[(F.r2 >= 0.5) & (F.step_sd > 0.5)]
P(good.groupby('var').agg(n=('d0', 'size'), d0_med=('d0', 'median'), width_med=('width', 'median')).round(3).to_string())
W = good.pivot_table(index='traj_id', columns='var', values='d0')
for v in ['lT', 'qres', 'lP', 'lmua']:
    d = (W[v] - W['lNRMS']).dropna()
    if len(d) < 3:
        P(v, 'too few'); continue
    rng = np.random.default_rng(5); bs = [np.median(rng.choice(d.values, d.size)) for _ in range(4000)]
    P(f'  d0({v}) - d0(NRMS): median {d.median():+.3f} mm [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}], '
      f'n={d.size} trajectories, {int((d < 0).sum())} earlier / {int((d > 0).sum())} later')
# 0.5 mm profile around entry (median across trajectories of within-trajectory z)
for v in VARS:
    D[v + '_z'] = D.groupby('traj_id')[v].transform(lambda s: (s - s.mean()) / s.std()) * VARS[v]
S = D[(D.rel_in >= -4) & (D.rel_in <= 2)].copy(); S['bin'] = (S.rel_in * 2).round() / 2
PR = S.groupby('bin')[[v + '_z' for v in VARS]].median()
PR['n'] = S.groupby('bin').size(); PR.to_csv(A / 'tables' / 's09_halfmm_profile.csv', float_format='%.4g')
P('\n0.5 mm profile around labelled entry (median within-trajectory z; lT sign-flipped):'); P(PR.round(2).to_string())
