# =============================================================================
# nonExtensive-DBS :: s13_step5_clinical_anchor.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 5. Clinical anchor with the data that exist.

The deposit (Ciecierski & Mandat) has no clinical variables: no UPDRS, age, sex, disease duration,
medication state, outcome or final lead position. Its metadata are patient, trial, side, electrode,
depth, length, class (raw_all.feather; doc/mer_dataset.ipynb). 'trial' is 'LR' for all 46 patients.
What can be tested without inventing relevance:
  A. Is STN q_res / T / n_eff a patient-level trait? Variance decomposition patient / hemisphere / trajectory.
     A trait is a precondition for any clinical marker.
  B. Hemisphere: left vs right inside STN, within patient, adjusted for power and MUA.
  C. Electrode position (Anterior / Central / Medial / Lateral) inside STN, adjusted.
  D. Length of STN traversed by the trajectory (exit - entry), the quantity surgeons use to pick the
     lead track, vs trajectory-median q_res and T inside STN.
  E. Model recalibration: is the step-4 misprediction of T and q_res a constant offset? Affine
     recalibration learnt leave-one-patient-out.
Reads tables/s12_table_v2.csv. Writes logs/s13.log, tables/s13_*.csv, figures/fig_step5_anchor.png.
"""
import warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
import statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings('ignore')
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's13.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
pd.set_option('display.width', 200)

D = pd.read_csv(A / 'tables' / 's12_table_v2.csv')
D['hemi'] = D.patient.astype(str) + '_' + D.side
D['neff'] = 2 / (D.qres - 1) - 1
S = D[D.group == 'STN'].dropna(subset=['qres', 'lT', 'lP', 'lmua']).copy()
P(f'STN recordings: {len(S)}  patients: {S.patient.nunique()}  hemispheres: {S.hemi.nunique()}  trajectories: {S.traj_id.nunique()}')

# ---------- A. variance decomposition (nested random intercepts) ----------
P('\nA. Variance decomposition inside STN, y ~ lP + lmua + (1|patient) + (1|hemisphere) + (1|trajectory):')
rows = []
for y in ['qres', 'lT', 'qglob', 'lP']:
    cov = '' if y == 'lP' else ' + lP + lmua'
    m = smf.mixedlm(f'{y} ~ 1{cov}', S, groups='patient', re_formula='1',
                    vc_formula={'hemi': '0 + C(hemi)', 'traj': '0 + C(traj_id)'}).fit(reml=True)
    vp = float(m.cov_re.iloc[0, 0]); vc = dict(zip(m.model.exog_vc.names, m.vcomp)); vr = m.scale
    tot = vp + vc['hemi'] + vc['traj'] + vr
    rows.append(dict(y=y, patient=vp / tot, hemisphere=vc['hemi'] / tot, trajectory=vc['traj'] / tot, recording=vr / tot))
VD = pd.DataFrame(rows); VD.to_csv(A / 'tables' / 's13_variance.csv', index=False, float_format='%.4g')
P(VD.round(3).to_string(index=False))
# split-half reliability of the patient mean (left vs right hemisphere means)
H = S.groupby(['patient', 'side'])[['qres', 'lT', 'qglob', 'lP']].median().unstack('side').dropna()
P(f'\n   hemisphere-to-hemisphere agreement of patient medians (n = {len(H)} patients with STN on both sides):')
for y in ['qres', 'lT', 'qglob', 'lP']:
    r, p = stats.spearmanr(H[(y, 'LEFT')], H[(y, 'RIGHT')])
    P(f'   {y:6s} Spearman rho(L,R) = {r:.3f}  p = {p:.2g}')
# the same after removing power: residuals of y ~ lP + lmua
for y in ['qres', 'lT']:
    S[y + '_adj'] = smf.ols(f'{y} ~ lP + lmua', S).fit().resid
Ha = S.groupby(['patient', 'side'])[['qres_adj', 'lT_adj']].median().unstack('side').dropna()
for y in ['qres_adj', 'lT_adj']:
    r, p = stats.spearmanr(Ha[(y, 'LEFT')], Ha[(y, 'RIGHT')])
    P(f'   {y:8s} (power- and MUA-adjusted) rho(L,R) = {r:.3f}  p = {p:.2g}')

# ---------- B. hemisphere ----------
P('\nB. Right minus left inside STN, LMM y ~ side + lP + lmua + (1|patient):')
rows = []
for y in ['qres', 'lT', 'qglob', 'lP', 'lmua']:
    cov = '' if y in ('lP', 'lmua') else ' + lP + lmua'
    m = smf.mixedlm(f'{y} ~ C(side, Treatment("LEFT")){cov}', S, groups='patient').fit(reml=True)
    k = [c for c in m.params.index if 'RIGHT' in c][0]; ci = m.conf_int().loc[k]
    rows.append(dict(y=y, d=m.params[k], lo=ci[0], hi=ci[1], p=m.pvalues[k]))
TB = pd.DataFrame(rows); TB.to_csv(A / 'tables' / 's13_side.csv', index=False, float_format='%.4g')
P(TB.round(4).to_string(index=False))

# ---------- C. electrode position ----------
P('\nC. Electrode position inside STN, LMM y ~ electrode + lP + lmua + (1|patient), reference Central:')
rows = []
for y in ['qres', 'lT', 'lP']:
    cov = '' if y == 'lP' else ' + lP + lmua'
    m = smf.mixedlm(f'{y} ~ C(electrode, Treatment("Central")){cov}', S, groups='patient').fit(reml=True)
    ci = m.conf_int()
    for k in [c for c in m.params.index if 'electrode' in c]:
        rows.append(dict(y=y, electrode=k.split('T.')[-1].rstrip(']'), d=m.params[k], lo=ci.loc[k, 0], hi=ci.loc[k, 1], p=m.pvalues[k]))
TC = pd.DataFrame(rows); TC.to_csv(A / 'tables' / 's13_electrode.csv', index=False, float_format='%.4g')
P(S.electrode.value_counts().to_dict()); P(TC.round(4).to_string(index=False))

# ---------- D. STN length traversed ----------
P('\nD. STN length traversed by the trajectory vs trajectory medians inside STN:')
Tj = S.groupby('traj_id').agg(patient=('patient', 'first'), hemi=('hemi', 'first'), qres=('qres', 'median'),
                               lT=('lT', 'median'), lP=('lP', 'median'), lmua=('lmua', 'median'),
                               entry=('stn_entry_um', 'first'), exit=('stn_exit_um', 'first'), n=('qres', 'size'))
Tj['len_mm'] = (Tj.exit - Tj.entry) / 1000
Tj = Tj[Tj.n >= 2]
P(f'   trajectories with >= 2 STN recordings: {len(Tj)}; STN length median {Tj.len_mm.median():.1f} mm [IQR {Tj.len_mm.quantile(.25):.1f}-{Tj.len_mm.quantile(.75):.1f}]')
rows = []
for y in ['qres', 'lT', 'lP']:
    rho, p = stats.spearmanr(Tj.len_mm, Tj[y])
    cov = '' if y == 'lP' else ' + lP + lmua'
    m = smf.mixedlm(f'{y} ~ len_mm{cov}', Tj, groups='patient').fit(reml=True)
    ci = m.conf_int().loc['len_mm']
    rows.append(dict(y=y, rho=rho, p_rho=p, slope_per_mm=m.params['len_mm'], lo=ci[0], hi=ci[1], p=m.pvalues['len_mm']))
    # within-hemisphere: does the longest STN track of a hemisphere have the extreme value?
TD = pd.DataFrame(rows); TD.to_csv(A / 'tables' / 's13_stnlength.csv', index=False, float_format='%.4g')
P(TD.round(4).to_string(index=False))
# within hemisphere: rank of the longest-STN trajectory
w = []
for h, g in Tj.groupby('hemi'):
    if len(g) < 2 or g.len_mm.nunique() < 2: continue
    top = g.len_mm.idxmax()
    w.append(dict(hemi=h, k=len(g), qres_rank=(g.qres.rank(pct=True)[top]), lT_rank=(g.lT.rank(pct=True)[top]),
                  lP_rank=(g.lP.rank(pct=True)[top])))
W = pd.DataFrame(w)
P(f'   within-hemisphere percentile rank of the longest-STN track (n = {len(W)} hemispheres; 0.5+ expected '
  f'under no relation is the mean of uniform ranks): qres {W.qres_rank.mean():.3f}, lT {W.lT_rank.mean():.3f}, power {W.lP_rank.mean():.3f}')
# null expectation of the mean percentile rank, by permutation within hemisphere
rng = np.random.default_rng(5); nulls = []
groups = [g for h, g in Tj.groupby('hemi') if len(g) >= 2 and g.len_mm.nunique() >= 2]
for b in range(2000):
    vals = []
    for g in groups:
        r = g.qres.rank(pct=True).values; vals.append(r[rng.integers(len(r))])
    nulls.append(np.mean(vals))
nulls = np.array(nulls)
for y in ['qres', 'lT', 'lP']:
    obs = W[f'{y}_rank'].mean()
    P(f'   {y}: observed mean rank {obs:.3f}; permutation null {nulls.mean():.3f} [95% {np.percentile(nulls, 2.5):.3f}, {np.percentile(nulls, 97.5):.3f}]'
      f'  two-sided p = {min(1, 2 * min((nulls >= obs).mean(), (nulls <= obs).mean())):.3f}')

# ---------- E. LOPO affine recalibration of the step-4 predictions ----------
P('\nE. Leave-one-patient-out affine recalibration of the model predictions (obs ~ a + b*pred learnt on other patients):')
rows = []
for obs, pred in [('lT', 'pred_lT'), ('qres', 'pred_qres'), ('qglob', 'pred_qglob')]:
    Z = D.dropna(subset=[obs, pred]); out = pd.Series(np.nan, index=Z.index)
    for p in Z.patient.unique():
        tr, te = Z[Z.patient != p], Z[Z.patient == p]
        b, a = np.polyfit(tr[pred], tr[obs], 1); out[te.index] = a + b * te[pred]
    r2 = 1 - ((Z[obs] - out) ** 2).sum() / ((Z[obs] - Z[obs].mean()) ** 2).sum()
    r2raw = 1 - ((Z[obs] - Z[pred]) ** 2).sum() / ((Z[obs] - Z[obs].mean()) ** 2).sum()
    b, a = np.polyfit(Z[pred], Z[obs], 1)
    rows.append(dict(observable=obs, R2_raw=r2raw, R2_LOPO_recal=r2, slope_all=b, intercept_all=a))
TE = pd.DataFrame(rows); TE.to_csv(A / 'tables' / 's13_recalibration.csv', index=False, float_format='%.4g')
P(TE.round(3).to_string(index=False))

# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
cols = ['#1f4e9c', '#d98b2b', '#8c8c8c', '#5a5a5a']
VD.set_index('y')[['patient', 'hemisphere', 'trajectory', 'recording']].plot.barh(stacked=True, ax=ax[0], color=cols, width=.7)
ax[0].set_xlabel('share of variance inside STN'); ax[0].set_title('a  where the variance sits', loc='left', fontsize=10)
ax[0].legend(fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=4); ax[0].set_ylabel('')
rT = stats.spearmanr(Ha[('lT_adj', 'LEFT')], Ha[('lT_adj', 'RIGHT')])[0]
ax[1].scatter(Ha[('lT_adj', 'LEFT')], Ha[('lT_adj', 'RIGHT')], s=14, c='#1f4e9c')
lim = [Ha['lT_adj'].min().min() - .02, Ha['lT_adj'].max().max() + .02]; ax[1].plot(lim, lim, 'k-', lw=.6)
ax[1].set_xlabel('left STN log$_{10}$ T, adjusted for power and MUA'); ax[1].set_ylabel('right STN, adjusted')
ax[1].set_title(f'b  one point per patient, rho = {rT:.2f}', loc='left', fontsize=10)
ax[2].scatter(Tj.len_mm, Tj.lT, s=8, c='#1f4e9c', alpha=.6)
ax[2].set_xlabel('STN length traversed (mm)'); ax[2].set_ylabel('trajectory median log$_{10}$ T (ms)')
ax[2].set_title('c  STN length vs T', loc='left', fontsize=10)
fig.tight_layout(); fig.savefig(A / 'figures' / 'fig_step5_anchor.png', dpi=200); fig.savefig(A / 'figures' / 'fig_step5_anchor.pdf')
P('done')
