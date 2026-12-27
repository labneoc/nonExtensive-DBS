# =============================================================================
# nonExtensive-DBS :: s18_bcs_tests.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Tests of the Beck-Cohen-Swinney (BCS) construction on the per-recording output of s17.

A. Timescale separation: T_BCS against the relaxation time tau of the band-passed signal.
B. Family of f(beta): noise-corrected cumulants of log(beta) at window T. For Gamma(k), log beta has
   variance psi1(k) and third cumulant psi2(k) < 0; lognormal gives 0; inverse-Gamma gives -psi2(k) > 0.
   r = kappa3_real / |psi2(k)|, with k from psi1(k) = kappa2_real: Gamma -1, lognormal 0, inverse-Gamma +1.
C. q predicted from f(beta) (Gamma and lognormal, simulated at the record length, same estimator) vs q_glob.
D. Residual q with windows matched to T (1T, 2T) and fixed 5 ms, minus the same on a Gaussian surrogate:
   STN contrast (LMM, patient intercept, adjusted for log power and log MUA), LOPO AUC, left-right agreement.
E. Gaps: AUC gain over power + MUA; nested patient/trajectory random effects for the original contrasts.
Writes logs/s18.log and tables/s18_*.csv.
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
from scipy import stats, special
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from pathlib import Path
warnings.filterwarnings('ignore')
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's18.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
RNG = np.random.default_rng(18); NB = 1000
GR = ['outside', 'STN', 'class2_ventral']

B = pd.read_csv(A / 'tables' / 's17_bcs_4650.csv')
D = pd.read_csv(A / 'tables' / 's12_table_v2.csv').dropna(subset=['qres', 'lT', 'lP', 'lmua'])
D = D.drop(columns=['flat_frac'], errors='ignore').merge(B.drop(columns=['T_ms']), on='rec_id', how='left')
P(f'records {len(D)}  patients {D.patient.nunique()}  groups {D.group.value_counts().to_dict()}')
P(f'dropout-masked fraction > 0 in {np.mean(D.flat_frac > 0):.3f} of recordings (median among them {D.flat_frac[D.flat_frac > 0].median():.4f})')

def pboot(df, col, fn=np.median, nb=NB):
    """statistic over recordings, 95% CI by resampling patients"""
    pats = df.patient.unique(); g = {p: df.loc[df.patient == p, col].values for p in pats}; bs = []
    for _ in range(nb):
        v = np.concatenate([g[p] for p in RNG.choice(pats, pats.size)]); v = v[np.isfinite(v)]
        if v.size: bs.append(fn(v))
    v = df[col].values; v = v[np.isfinite(v)]
    return fn(v), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def describe(col, label, fn=np.median, fmt='{:.3f}'):
    out = []
    for g in GR:
        m, lo, hi = pboot(D[D.group == g], col, fn)
        out.append(f'{g} ' + fmt.format(m) + ' [' + fmt.format(lo) + ', ' + fmt.format(hi) + ']')
    P(f'  {label}: ' + ' | '.join(out))

# ---------------- A. timescale separation ----------------
P('\nA. Timescale separation (T_BCS vs relaxation time of the 300-3000 Hz signal)')
D['T_ms'] = 10 ** D.lT
D['sep'] = D.T_ms / D.tau_e_ms
describe('tau_e_ms', 'tau (1/e of autocorrelation, ms), median [patient-bootstrap 95% CI]')
describe('tau_env_ms', 'tau (1/e of autocorrelation envelope, ms)')
describe('sep', 'T / tau', fmt='{:.1f}')
P(f'  T / tau > 10 in {np.mean(D.sep > 10):.3f} of recordings; minimum {D.sep.min():.1f}; '
  f'T / tau_env > 5 in {np.mean(D.T_ms / D.tau_env_ms > 5):.3f}')

# ---------------- B. family of f(beta) ----------------
P('\nB. Distribution of the local inverse variance beta (noise-corrected cumulants of log beta)')
def psi(n, x):
    return special.polygamma(n, x)
def k_of(v):
    from scipy.optimize import brentq
    if not np.isfinite(v) or v <= 0: return np.nan
    try: return np.exp(brentq(lambda lk: psi(1, np.exp(lk)) - v, np.log(1e-3), np.log(1e7)))
    except ValueError: return np.nan
for w in ['1T', '4T']:
    k2d, k2n = D[f'vlog_data_{w}'], D[f'vlog_noise_{w}']
    k3d = D[f'skew_data_{w}'] * k2d ** 1.5; k3n = D[f'skew_noise_{w}'] * k2n ** 1.5
    D[f'k2r_{w}'] = k2d - k2n; D[f'k3r_{w}'] = k3d - k3n
    D[f'snr_{w}'] = D[f'k2r_{w}'] / k2n
    kk = D[f'k2r_{w}'].apply(k_of)
    D[f'rfam_{w}'] = D[f'k3r_{w}'] / np.abs(psi(2, kk))
    ok = D[f'snr_{w}'] > 1   # fluctuation variance at least equal to sampling-noise variance
    P(f'  window {w}: recordings with real log-variance >= sampling noise: {ok.mean():.3f} '
      f"({ {g: round(float(ok[D.group == g].mean()), 3) for g in GR} })")
    for g in GR:
        s = D[ok & (D.group == g)]
        m, lo, hi = pboot(s, f'rfam_{w}')
        fr = [np.mean(s[f'rfam_{w}'] < -0.5), np.mean(s[f'rfam_{w}'].abs() <= 0.5), np.mean(s[f'rfam_{w}'] > 0.5)]
        P(f'    {g:15s} n={len(s):4d}  r median {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  '
          f'fraction Gamma-like (r<-0.5) {fr[0]:.3f}, lognormal-like (|r|<=0.5) {fr[1]:.3f}, inverse-Gamma-like (r>0.5) {fr[2]:.3f}')
aic = D[['aic_gamma', 'aic_invgamma', 'aic_lognorm']].dropna()
win = aic.idxmin(axis=1).str.replace('aic_', '')
P('  raw-beta AIC winner at 4T (not noise-corrected; noise is itself Gamma-like): '
  + str({g: win[D.loc[aic.index, 'group'] == g].value_counts(normalize=True).round(3).to_dict() for g in GR}))

# ---------------- C. q predicted from f(beta) ----------------
P('\nC. q predicted from the distribution of beta at window T vs measured q_glob')
rows = []
for col in ['qpred_gamma_1T', 'qpred_lognorm_1T', 'qpred_gamma_4T', 'qpred_lognorm_4T']:
    s = D.dropna(subset=[col, 'qglob'])
    r = stats.pearsonr(s[col], s.qglob)[0]; rho = stats.spearmanr(s[col], s.qglob)[0]
    r2 = 1 - np.sum((s.qglob - s[col]) ** 2) / np.sum((s.qglob - s.qglob.mean()) ** 2)
    D[f'd_{col}'] = D.qglob - D[col]
    bias = {g: pboot(D[D.group == g].dropna(subset=[col]), f'd_{col}') for g in GR}
    P(f'  {col}: n={len(s)} r={r:.3f} rho={rho:.3f} R2(identity)={r2:.3f}  q_glob - predicted, median: '
      + ' | '.join(f'{g} {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]' for g, b in bias.items()))
    rows.append(dict(pred=col, n=len(s), r=r, rho=rho, R2=r2, **{f'bias_{g}': b[0] for g, b in bias.items()}))
pd.DataFrame(rows).to_csv(A / 'tables' / 's18_qpred.csv', index=False, float_format='%.4g')
describe('qth_gamma_1T', 'q from Gamma formula 1+2/(2k+1) (no estimator)')

# ---------------- D. matched-window residual q ----------------
P('\nD. Residual q with windows matched to T (data minus Gaussian surrogate at the same window)')
for w in ['1T', '2T', '5ms']:
    D[f'dq_{w}'] = D[f'qres_{w}'] - D[f'qres_sur_{w}']
D['dq_50ms'] = D.qres - 1.01   # original: surrogate (phase-randomised) gives 1.010
for w in ['1T', '2T', '5ms', '50ms']:
    describe(f'dq_{w}', f'excess q_res, window {w}')
    describe(f'qres_{w}' if w != '50ms' else 'qres', f'q_res, window {w}')
P('  surrogate q_res at 1T, median by group: ' + str(D.groupby('group').qres_sur_1T.median().round(3).to_dict()))
for w in ['1T', '2T']:
    D[f'neff_{w}'] = 2 / (D[f'qres_{w}'] - 1) - 1
    describe(f'neff_{w}', f'n_eff = 2/(q_res-1)-1, window {w}', fmt='{:.1f}')

def lmm(Dm, resp, rhs, vc=False):
    if vc:
        m = smf.mixedlm(f'{resp} ~ {rhs}', Dm, groups=Dm['patient'], re_formula='1',
                        vc_formula={'traj': '0 + C(traj_id)'}).fit(reml=True)
    else:
        m = smf.mixedlm(f'{resp} ~ {rhs}', Dm, groups=Dm['patient']).fit(reml=True)
    ci = m.conf_int()
    return m.params, ci, m.pvalues

S = D[D.group.isin(['STN', 'outside'])].copy(); S['y'] = (S.group == 'STN').astype(int)
P('  STN effect, LMM (patient intercept), adjusted for log power and log MUA:')
rows = []
for resp in ['dq_1T', 'dq_2T', 'dq_5ms', 'qres', 'lT']:
    s = S.dropna(subset=[resp])
    pa, ci, pv = lmm(s, resp, 'y + lP + lmua'); pu, cu, _ = lmm(s, resp, 'y')
    sd = s[resp].std()
    P(f'    {resp:7s} n={len(s)} unadjusted {pu["y"]:+.4f} [{cu.loc["y",0]:+.4f}, {cu.loc["y",1]:+.4f}] | adjusted '
      f'{pa["y"]:+.4f} [{ci.loc["y",0]:+.4f}, {ci.loc["y",1]:+.4f}] p={pv["y"]:.2g}  (adjusted / SD = {pa["y"]/sd:+.2f})')
    rows.append(dict(resp=resp, n=len(s), unadj=pu['y'], adj=pa['y'], lo=ci.loc['y', 0], hi=ci.loc['y', 1], p=pv['y'], adj_sd=pa['y'] / sd))
# does matched-window q_res depend on T itself? (residual window-size artefact check)
for w in ['1T', '2T']:
    s = S.dropna(subset=[f'dq_{w}'])
    pa, ci, pv = lmm(s, f'dq_{w}', 'y + lP + lmua + lT')
    P(f'    dq_{w} adjusted also for log T: STN {pa["y"]:+.4f} [{ci.loc["y",0]:+.4f}, {ci.loc["y",1]:+.4f}] p={pv["y"]:.2g}; '
      f'log T coefficient {pa["lT"]:+.4f}')
    rows.append(dict(resp=f'dq_{w}|lT', n=len(s), adj=pa['y'], lo=ci.loc['y', 0], hi=ci.loc['y', 1], p=pv['y']))
pd.DataFrame(rows).to_csv(A / 'tables' / 's18_lmm.csv', index=False, float_format='%.4g')

P('  Spearman correlations among STN/outside recordings: '
  + ', '.join(f'{a}~{b} {S[[a, b]].corr("spearman").iloc[0, 1]:+.3f}'
              for a, b in [('dq_1T', 'lT'), ('dq_2T', 'lT'), ('qres', 'lT'), ('dq_1T', 'qres'), ('dq_2T', 'qres')]))

# LOPO AUC
def lopo(Dm, cols):
    pr = pd.Series(np.nan, index=Dm.index)
    for p in Dm.patient.unique():
        tr, te = Dm.patient != p, Dm.patient == p
        mu, sd = Dm.loc[tr, cols].mean(), Dm.loc[tr, cols].std()
        clf = LogisticRegression(C=1e6, max_iter=5000).fit((Dm.loc[tr, cols] - mu) / sd, Dm.y[tr])
        pr[te] = clf.predict_proba((Dm.loc[te, cols] - mu) / sd)[:, 1]
    return pr
def lopo_table(Dm, sets, bases):
    PR = {k: lopo(Dm, v) for k, v in sets.items()}
    pats = Dm.patient.unique(); idx = {p: np.where(Dm.patient.values == p)[0] for p in pats}
    y = Dm.y.values; bs = {k: [] for k in sets}; gs = {(k, b): [] for k in sets for b in bases}
    for _ in range(NB):
        ii = np.concatenate([idx[p] for p in RNG.choice(pats, pats.size)])
        if y[ii].min() == y[ii].max(): continue
        a0 = {b: roc_auc_score(y[ii], PR[b].values[ii]) for b in bases}
        for k in sets:
            a = roc_auc_score(y[ii], PR[k].values[ii]); bs[k].append(a)
            for b in bases: gs[(k, b)].append(a - a0[b])
    rows = []
    for k in sets:
        a = roc_auc_score(y, PR[k]); r = dict(features=k, AUC=a, lo=np.percentile(bs[k], 2.5), hi=np.percentile(bs[k], 97.5))
        for b in bases:
            r[f'gain_vs_{b}'] = a - roc_auc_score(y, PR[b])
            r[f'lo_{b}'] = np.percentile(gs[(k, b)], 2.5); r[f'hi_{b}'] = np.percentile(gs[(k, b)], 97.5)
        rows.append(r)
    return pd.DataFrame(rows)
Sm = S.dropna(subset=['lP', 'lmua', 'qres', 'lT', 'dq_1T', 'dq_2T', 'dq_5ms']).copy()
SETS = {'power': ['lP'], 'power+mua': ['lP', 'lmua'], 'power+mua+T': ['lP', 'lmua', 'lT'],
        'power+mua+qres50': ['lP', 'lmua', 'qres'], 'power+mua+qres1T': ['lP', 'lmua', 'dq_1T'],
        'power+mua+qres2T': ['lP', 'lmua', 'dq_2T'], 'power+mua+qres5ms': ['lP', 'lmua', 'dq_5ms'],
        'power+mua+T+qres50': ['lP', 'lmua', 'lT', 'qres'], 'power+mua+T+qres1T': ['lP', 'lmua', 'lT', 'dq_1T'],
        'power+mua+T+qres2T': ['lP', 'lmua', 'lT', 'dq_2T']}
P(f'\n  LOPO AUC, STN vs outside (n={len(Sm)}, {Sm.patient.nunique()} patients); gains with patient-bootstrap 95% CI:')
T = lopo_table(Sm, SETS, ['power', 'power+mua', 'power+mua+T'])
T.to_csv(A / 'tables' / 's18_lopo.csv', index=False, float_format='%.4g')
P(T.round(4).to_string(index=False))

# left-right agreement within STN
P('\n  Left-right agreement of patient medians, adjusted for log power and log MUA within the group (Spearman, patient-bootstrap CI):')
rows = []
for grp in ['STN', 'outside']:
    G = D[D.group == grp].copy()
    for y in ['qres', 'lT', 'dq_1T', 'dq_2T', 'dq_5ms']:
        g = G.dropna(subset=[y]).copy(); g['adj'] = smf.ols(f'{y} ~ lP + lmua', g).fit().resid
        H = g.groupby(['patient', 'side']).adj.median().unstack('side').dropna()
        r, p = stats.spearmanr(H['LEFT'], H['RIGHT']); bs = []
        for _ in range(2000):
            i = RNG.integers(0, len(H), len(H)); bs.append(stats.spearmanr(H['LEFT'].values[i], H['RIGHT'].values[i])[0])
        rows.append(dict(group=grp, y=y, n=len(H), rho=r, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=p))
LR = pd.DataFrame(rows); LR.to_csv(A / 'tables' / 's18_leftright.csv', index=False, float_format='%.4g'); P(LR.round(3).to_string(index=False))

# ---------------- E. nested random effects for the original contrasts ----------------
P('\nE. Original contrasts with nested random effects (patient intercept + trajectory variance component):')
for resp in ['qres', 'lT', 'dq_2T']:
    s = S.dropna(subset=[resp])
    pa, ci, pv = lmm(s, resp, 'y + lP + lmua', vc=True)
    P(f'    {resp:6s} STN adjusted {pa["y"]:+.4f} [{ci.loc["y",0]:+.4f}, {ci.loc["y",1]:+.4f}] p={pv["y"]:.2g}')
D.to_csv(A / 'tables' / 's18_table.csv', index=False, float_format='%.6g')
P('\nwritten tables/s18_*.csv')
