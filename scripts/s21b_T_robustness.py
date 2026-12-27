# =============================================================================
# nonExtensive-DBS :: s21b_T_robustness.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Robustness of the variance timescale T as a marker of the STN (STN vs outside).
1. Does T add to location beyond a richer baseline: power, MUA, NRMS, whole-record kurtosis, aperiodic
   exponents (300-3000 and 30-300 Hz), band-power ratios, and spike clustering (Fano factor, burst fraction, CV)?
2. Does the STN contrast in T hold across analysis choices: broad band, no saturation handling, recordings
   with no saturation, recordings with no dropouts, MUA threshold 3.5 or 5.5 sigma as covariate?
3. Is the contrast consistent across patients and hemispheres?
Writes logs/s21b.log and tables/s21b_*.csv.
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from pathlib import Path
warnings.filterwarnings('ignore')
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's21b.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
RNG = np.random.default_rng(21); NB = 1000

D = pd.read_csv(A / 'tables' / 's12_table_v2.csv').dropna(subset=['qres', 'lT', 'lP', 'lmua'])
D = D.merge(pd.read_csv(A / 'tables' / 's21a_extra_features.csv'), on='rec_id', how='left')
D['lkurt'] = np.log10(D.kurt_sp_S1)
D['r_hfo'] = np.log10(D.pow_200_400 / D.pow500_3k); D['r_beta'] = np.log10(D.pow_beta / D.pow500_3k)
D['lfano'] = np.log10(D.fano50); D['lcv'] = np.log10(D.cv_isi)
for k in (3.5, 5.5):
    D[f'lmua{str(k).replace(".", "")}'] = np.log10(D[f'mua_{k}'] + 1)
D['lT_bb'] = np.where(D.Tflag_bb_S1 == 'ok', np.log10(D.Tbcs_bb_S1), np.nan)
D['lT_S0'] = np.where(D.Tflag_sp_S0 == 'ok', np.log10(D.Tbcs_sp_S0), np.nan)
D['lP_S0'] = np.log10(D.pow500_3k_S0)
S = D[D.group.isin(['STN', 'outside'])].copy(); S['y'] = (S.group == 'STN').astype(int)
P(f'STN vs outside: {len(S)} recordings ({int(S.y.sum())} STN), {S.patient.nunique()} patients')

def lopo(Dm, cols):
    pr = pd.Series(np.nan, index=Dm.index)
    for p in Dm.patient.unique():
        tr, te = Dm.patient != p, Dm.patient == p
        mu, sd = Dm.loc[tr, cols].mean(), Dm.loc[tr, cols].std()
        clf = LogisticRegression(C=1e6, max_iter=10000).fit((Dm.loc[tr, cols] - mu) / sd, Dm.y[tr])
        pr[te] = clf.predict_proba((Dm.loc[te, cols] - mu) / sd)[:, 1]
    return pr
def gain(Dm, base, extra):
    p0, p1 = lopo(Dm, base), lopo(Dm, base + extra)
    pats = Dm.patient.unique(); idx = {p: np.where(Dm.patient.values == p)[0] for p in pats}; y = Dm.y.values; g = []
    for _ in range(NB):
        ii = np.concatenate([idx[p] for p in RNG.choice(pats, pats.size)])
        if y[ii].min() == y[ii].max(): continue
        g.append(roc_auc_score(y[ii], p1.values[ii]) - roc_auc_score(y[ii], p0.values[ii]))
    a0, a1 = roc_auc_score(y, p0), roc_auc_score(y, p1)
    return a0, a1, a1 - a0, np.percentile(g, 2.5), np.percentile(g, 97.5), p0, p1

# ---------- 1. richer baseline ----------
P('\n1. Gain of log T over increasingly rich baselines (LOPO AUC, patient-bootstrap 95% CI)')
B0 = ['lP', 'lmua']
B1 = B0 + ['lNRMS', 'lkurt', 'slope_300_3000', 'slope_30_300', 'r_hfo', 'r_beta']
B2 = B1 + ['lfano', 'burst_frac', 'lcv']
rows = []
Sm = S.dropna(subset=B2 + ['lT']).copy()
P(f'   complete cases {len(Sm)} ({Sm.patient.nunique()} patients)')
P('   Spearman with log T: ' + ', '.join(f'{c} {Sm[[c, "lT"]].corr("spearman").iloc[0, 1]:+.2f}' for c in B2))
for name, base in [('power+MUA', B0), ('+ NRMS, kurtosis, aperiodic exponents, band ratios', B1),
                   ('+ Fano factor, burst fraction, CV', B2)]:
    a0, a1, g, lo, hi, _, _ = gain(Sm, base, ['lT'])
    P(f'   {name:55s} AUC {a0:.4f} -> with T {a1:.4f}; gain {g:+.4f} [{lo:+.4f}, {hi:+.4f}]')
    rows.append(dict(baseline=name, auc_base=a0, auc_T=a1, gain=g, lo=lo, hi=hi))
pd.DataFrame(rows).to_csv(A / 'tables' / 's21b_baseline.csv', index=False, float_format='%.4g')
L = smf.mixedlm('lT ~ y + ' + ' + '.join(B2), Sm, groups=Sm['patient']).fit(reml=True)
P(f'   LMM log T, STN effect adjusted for all baseline features: {L.params["y"]:+.4f} '
  f'[{L.conf_int().loc["y", 0]:+.4f}, {L.conf_int().loc["y", 1]:+.4f}] p={L.pvalues["y"]:.2g}')

# ---------- 2. analysis choices ----------
P('\n2. STN contrast in log T (LMM, patient intercept, adjusted for log power and log MUA) and AUC gain over power + MUA')
rows = []
def contrast(df, lt, lp, lm, label):
    s = df.dropna(subset=[lt, lp, lm]).copy()
    m = smf.mixedlm(f'{lt} ~ y + {lp} + {lm}', s, groups=s['patient']).fit(reml=True); ci = m.conf_int()
    s2 = s.rename(columns={lt: 'TT', lp: 'PP', lm: 'MM'})
    a0, a1, g, lo, hi, _, _ = gain(s2, ['PP', 'MM'], ['TT'])
    P(f'   {label:48s} n={len(s):4d}  STN {m.params["y"]:+.4f} [{ci.loc["y",0]:+.4f}, {ci.loc["y",1]:+.4f}]  '
      f'gain {g:+.4f} [{lo:+.4f}, {hi:+.4f}]')
    rows.append(dict(choice=label, n=len(s), coef=m.params['y'], lo=ci.loc['y', 0], hi=ci.loc['y', 1], gain=g, glo=lo, ghi=hi))
contrast(S, 'lT', 'lP', 'lmua', 'reference (300-3000 Hz, masked, MUA 4.5 sigma)')
contrast(S, 'lT_bb', 'lP', 'lmua', 'broad band 5-5000 Hz')
contrast(S, 'lT_S0', 'lP_S0', 'lmua', 'no saturation handling')
contrast(S[S.n_clip_samples == 0], 'lT', 'lP', 'lmua', 'recordings with no saturation')
contrast(S[S.flat_frac.fillna(0) == 0] if 'flat_frac' in S else S, 'lT', 'lP', 'lmua', 'recordings with no dropouts')
contrast(S, 'lT', 'lP', 'lmua35', 'MUA threshold 3.5 sigma')
contrast(S, 'lT', 'lP', 'lmua55', 'MUA threshold 5.5 sigma')
pd.DataFrame(rows).to_csv(A / 'tables' / 's21b_choices.csv', index=False, float_format='%.4g')

# ---------- 3. consistency across patients ----------
P('\n3. Consistency across patients and hemispheres')
S['lT_adj'] = smf.ols('lT ~ lP + lmua', S).fit().resid
rows = []
for unit in ['patient', ['patient', 'side']]:
    lab = 'patients' if unit == 'patient' else 'hemispheres'
    for y in ['lT', 'lT_adj']:
        M = S.groupby(unit if isinstance(unit, list) else [unit]).apply(
            lambda g: g.loc[g.y == 1, y].median() - g.loc[g.y == 0, y].median()).dropna()
        w = stats.wilcoxon(M)
        P(f'   {lab:11s} {y:6s}: STN - outside median < 0 in {int((M < 0).sum())} of {len(M)}; '
          f'median difference {M.median():+.3f} [IQR {M.quantile(.25):+.3f}, {M.quantile(.75):+.3f}]; Wilcoxon p={w.pvalue:.2g}')
        rows.append(dict(unit=lab, y=y, n=len(M), n_neg=int((M < 0).sum()), med=M.median(), q1=M.quantile(.25), q3=M.quantile(.75), p=w.pvalue))
pd.DataFrame(rows).to_csv(A / 'tables' / 's21b_consistency.csv', index=False, float_format='%.4g')
a0, a1, g, lo, hi, p0, p1 = gain(S, ['lP', 'lmua'], ['lT'])
pa = []
for p, gp in S.groupby('patient'):
    if gp.y.nunique() == 2:
        pa.append(dict(patient=p, auc_T=roc_auc_score(gp.y, -gp.lT), auc_base=roc_auc_score(gp.y, p0[gp.index]),
                       auc_full=roc_auc_score(gp.y, p1[gp.index])))
PA = pd.DataFrame(pa); PA['gain'] = PA.auc_full - PA.auc_base
P(f'   within-patient AUC of T alone: median {PA.auc_T.median():.3f} [IQR {PA.auc_T.quantile(.25):.3f}-{PA.auc_T.quantile(.75):.3f}], '
  f'> 0.5 in {int((PA.auc_T > .5).sum())} of {len(PA)}')
P(f'   held-out gain of adding T to power + MUA, per patient: > 0 in {int((PA.gain > 0).sum())}, = 0 in {int((PA.gain == 0).sum())}, '
  f'< 0 in {int((PA.gain < 0).sum())} of {len(PA)}; median {PA.gain.median():+.3f}')
PA.to_csv(A / 'tables' / 's21b_per_patient.csv', index=False, float_format='%.4g')
