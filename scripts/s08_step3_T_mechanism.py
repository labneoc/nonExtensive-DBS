# =============================================================================
# nonExtensive-DBS :: s08_step3_T_mechanism.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 3c. What sets T? Per-recording Poisson reference, spike-train statistics, location.

The Poisson reference is computed per recording by s22_spike_surrogate_T.py: the recording's own
detected spike waveforms are re-inserted at uniformly random (Poisson) times into the recording's own
background (T_B), or into a phase-randomised, stationary copy of that background (T_P).
dT = log10(T_obs / T_B) is the lengthening of T due to the timing of the detected spikes.

Reads  : tables/s02_analysis_table.csv, s06_bursts_4650.csv, s22_spike_surrogate.csv
Writes : tables/s08_*.csv, logs/s08.log
"""
import warnings, numpy as np, pandas as pd
from pathlib import Path
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's08.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
pd.set_option('display.width', 200)
RNG = np.random.default_rng(31)

D = pd.read_csv(A / 'tables' / 's02_analysis_table.csv')
B = pd.read_csv(A / 'tables' / 's06_bursts_4650.csv')
D = D.merge(B, on='rec_id', how='left')
S = pd.read_csv(A / 'tables' / 's22_spike_surrogate.csv')
S = S[(S.f_obs == 'ok') & (S.f_B == 'ok') & (S.f_P == 'ok')]
D = D[(D.rate > 0) & D.amp_med_sigma.notna()].merge(S[['rec_id', 'T_obs', 'T_B', 'T_P']], on='rec_id', how='left')
assert np.allclose(np.log10(D.T_obs.dropna()), D.lT[D.T_obs.notna()], atol=1e-4)
D['lT_B'] = np.log10(D.T_B); D['lT_P'] = np.log10(D.T_P)
D['dT'] = D.lT - D.lT_B          # log10(T_obs / T_B): lengthening due to the timing of detected spikes
D['dT_P'] = D.lT - D.lT_P        # log10(T_obs / T_P): against Poisson spikes on a stationary Gaussian background
D['dBP'] = D.lT_B - D.lT_P       # log10(T_B / T_P): effect of the real (non-stationary, non-Gaussian) background
K_all = D.dropna(subset=['lT', 'burst_frac', 'fano50', 'cv_isi', 'count_acf_int_2_100ms']).copy()   # 4470, used by s12
K = K_all.dropna(subset=['lT_B']).copy()
P('spike-train set:', len(K_all), '; with a valid surrogate T:', len(K))
P('recordings with T, surrogate T and spike-train stats:', len(K), K.group.value_counts().to_dict())

def pboot_median(s, pat, n=2000):
    """median of s with a patient-cluster bootstrap 95% CI"""
    s = np.asarray(s); pat = np.asarray(pat); ps = np.unique(pat); ix = {p: np.where(pat == p)[0] for p in ps}
    b = [np.median(s[np.concatenate([ix[p] for p in RNG.choice(ps, ps.size)])]) for _ in range(n)]
    return np.median(s), np.percentile(b, 2.5), np.percentile(b, 97.5)
P('\n1. Per-recording Poisson reference. Ratios as 10**median(log10 ratio) [patient-bootstrap 95% CI] (IQR):')
rows = []
for g in ['STN', 'class2_ventral', 'outside']:
    s = K[K.group == g]
    for col, lab in [('dT', 'T_obs/T_B'), ('dT_P', 'T_obs/T_P'), ('dBP', 'T_B/T_P')]:
        m, lo, hi = pboot_median(s[col], s.patient)
        q1, q3 = s[col].quantile([.25, .75])
        pm = s.groupby('patient')[col].median()
        rows.append(dict(group=g, ratio=lab, n=len(s), median=10 ** m, lo=10 ** lo, hi=10 ** hi, q1=10 ** q1, q3=10 ** q3,
                         frac_above1=(s[col] > 0).mean(), patients_above1=f'{(pm > 0).sum()}/{pm.size}'))
R1 = pd.DataFrame(rows); R1.to_csv(A / 'tables' / 's08_poisson_ratios.csv', index=False, float_format='%.4g')
P(R1.round(3).to_string(index=False))
P('   median T (ms): obs', K.groupby('group').T_obs.median().round(2).to_dict(), ' T_B', K.groupby('group').T_B.median().round(2).to_dict(),
  ' T_P', K.groupby('group').T_P.median().round(2).to_dict())
r = np.corrcoef(K.lT, K.lT_B)[0, 1]
P(f'   r(log T_obs, log T_B) = {r:.3f}; r(log T_obs, log T_P) = {np.corrcoef(K.lT, K.lT_P)[0, 1]:.3f}')
P('   median detected rate (Hz):', K.groupby('group').rate.median().round(1).to_dict(),
  ' amp/sigma:', K.groupby('group').amp_med_sigma.median().round(2).to_dict())
# how much of the STN-outside contrast in log T survives when spike times are randomised?
Dm0 = K[K.group.isin(['STN', 'outside'])].copy(); Dm0['y'] = (Dm0.group == 'STN').astype(int)
for col in ['lT', 'lT_B', 'lT_P', 'dT']:
    mm = smf.mixedlm(f'{col} ~ y + lP + lmua', Dm0, groups=Dm0['patient']).fit(); ci = mm.conf_int().loc['y']
    P(f'   LMM {col:5s} ~ STN + log power + log MUA + (1|patient): STN {mm.params["y"]:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] p={mm.pvalues["y"]:.2g}')

# 2. burst statistics by group
cols = ['rate', 'cv_isi', 'lv', 'burst_frac', 'burst_rate', 'burst_dur_ms', 'fano10', 'fano50', 'fano200',
        'count_acf_int_2_100ms', 'amp_med_sigma']
P('\n2. Spike-train statistics, median by group:'); P(K.groupby('group')[cols].median().round(3).T.to_string())

# 3. what explains the excess dT? LMM with patient intercept, standardised predictors
Z = K.copy()
for c in ['burst_frac', 'fano50', 'cv_isi', 'count_acf_int_2_100ms', 'lP']:
    Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
m = smf.mixedlm('dT ~ burst_frac + fano50 + cv_isi + count_acf_int_2_100ms', Z, groups=Z['patient']).fit()
P('\n3. LMM excess log10(T_obs/T_B) ~ standardised burst statistics + (1|patient):')
P(pd.DataFrame(dict(coef=m.params, lo=m.conf_int()[0], hi=m.conf_int()[1], p=m.pvalues)).round(4).to_string())

# 4. out-of-patient prediction of log T: Poisson only vs Poisson + burst stats
def lopo_r2(cols):
    pr = pd.Series(np.nan, index=K.index)
    for p in K.patient.unique():
        tr, te = K.patient != p, K.patient == p
        mdl = LinearRegression().fit(K.loc[tr, cols], K.lT[tr]); pr[te] = mdl.predict(K.loc[te, cols])
    return 1 - ((K.lT - pr) ** 2).sum() / ((K.lT - K.lT.mean()) ** 2).sum()
K['lrate'] = np.log10(K.rate + 1); K['lamp'] = np.log10(K.amp_med_sigma)
rows = []
for name, c in [('Poisson-timing reference T_B (rescaled)', ['lT_B']),
                ('rate + amplitude', ['lrate', 'lamp']),
                ('rate + amplitude + burst stats', ['lrate', 'lamp', 'burst_frac', 'fano50', 'cv_isi', 'count_acf_int_2_100ms']),
                ('T_B + burst stats', ['lT_B', 'burst_frac', 'fano50', 'cv_isi', 'count_acf_int_2_100ms']),
                ('power + rate', ['lP', 'lrate'])]:
    rows.append(dict(model=name, LOPO_R2=lopo_r2(c)))
R2 = pd.DataFrame(rows); R2.to_csv(A / 'tables' / 's08_T_prediction_r2.csv', index=False, float_format='%.4g')
P('\n4. Out-of-patient R2 for log10 T_BCS:'); P(R2.round(3).to_string(index=False))

# 5. location: which part of T carries the STN information, the Poisson part or the excess?
Dm = K[K.group.isin(['STN', 'outside'])].copy(); Dm['y'] = (Dm.group == 'STN').astype(int)
def lopo_auc(cols, Dm):
    pr = pd.Series(np.nan, index=Dm.index)
    for p in Dm.patient.unique():
        tr, te = Dm.patient != p, Dm.patient == p
        mu, sd = Dm.loc[tr, cols].mean(), Dm.loc[tr, cols].std()
        c = LogisticRegression(C=1e6, max_iter=5000).fit((Dm.loc[tr, cols] - mu) / sd, Dm.y[tr])
        pr[te] = c.predict_proba((Dm.loc[te, cols] - mu) / sd)[:, 1]
    return pr
sets = {'power+mua': ['lP', 'lmua'], 'power+mua+T': ['lP', 'lmua', 'lT'], 'power+mua+T_B': ['lP', 'lmua', 'lT_B'],
        'power+mua+dT': ['lP', 'lmua', 'dT'], 'power+mua+burst stats': ['lP', 'lmua', 'burst_frac', 'fano50', 'cv_isi', 'count_acf_int_2_100ms'],
        'power+mua+burst stats+T': ['lP', 'lmua', 'burst_frac', 'fano50', 'cv_isi', 'count_acf_int_2_100ms', 'lT']}
PRs = {k: lopo_auc(v, Dm) for k, v in sets.items()}
pats = Dm.patient.unique(); idx = {p: np.where(Dm.patient.values == p)[0] for p in pats}; y = Dm.y.values
bs = {k: [] for k in sets}
for b in range(1000):
    ii = np.concatenate([idx[p] for p in RNG.choice(pats, pats.size)])
    a0 = roc_auc_score(y[ii], PRs['power+mua'].values[ii])
    for k in sets:
        bs[k].append(roc_auc_score(y[ii], PRs[k].values[ii]) - a0)
L = pd.DataFrame([dict(features=k, AUC=roc_auc_score(y, PRs[k]), gain_vs_power_mua=np.median(bs[k]),
                       lo=np.percentile(bs[k], 2.5), hi=np.percentile(bs[k], 97.5)) for k in sets])
L.to_csv(A / 'tables' / 's08_location_T_parts.csv', index=False, float_format='%.4g')
P('\n5. STN vs outside, LOPO AUC: which part of T locates?'); P(L.round(4).to_string(index=False))
m = smf.mixedlm('dT ~ y + lP + lmua', Dm, groups=Dm['patient']).fit(); ci = m.conf_int().loc['y']
P(f'   LMM excess dT ~ STN + log power + log MUA: STN {m.params["y"]:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] p={m.pvalues["y"]:.2g}')
K_all.drop(columns=['T_obs']).to_csv(A / 'tables' / 's08_table.csv', index=False, float_format='%.6g')
P('done')
