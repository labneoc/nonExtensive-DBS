# =============================================================================
# nonExtensive-DBS :: s12_model_inference.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 4b. Fit the intermittent shot-noise model to each recording using spike-train statistics only,
then predict the superstatistical observables (q_glob, q_res50, T_BCS) the model implies, and compare
with what was measured. q and T are never used in the fit, so their prediction is out of sample by
construction; no parameter is tuned on the data (the library is data-independent).

Inference: nearest-neighbour approximate Bayesian computation (ABC) in the standardised space of
summaries S = (log rate, log amp/sigma, log Fano50, log Fano200, CV ISI, burst fraction, count-ACF integral);
k = 25 nearest library members; posterior median of parameters and of predicted observables.
Reads tables/s08_table.csv (data, sp band, masked) and tables/s11_library.csv.
Writes tables/s12_*.csv, logs/s12.log, figures/fig_step4_model.png
"""
import warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import statsmodels.formula.api as smf, sys
warnings.filterwarnings('ignore')
V = 'v2' if '--v2' in sys.argv else 'v1'
SUF = '' if V == 'v1' else '_v2'
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / f's12{SUF}.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
pd.set_option('display.width', 200)
K = 25

L = pd.read_csv(A / 'tables' / f's11_library{SUF}.csv')
L = L[L.get('error', pd.Series(np.nan, index=L.index)).isna() & (L.T_flag == 'ok')].copy()
D = pd.read_csv(A / 'tables' / 's08_table.csv')

def summ(df):
    return np.c_[np.log10(df.rate), np.log10(df.amp_med_sigma), np.log10(df.fano50), np.log10(df.fano200),
                 df.cv_isi, df.burst_frac, df.count_acf_int_2_100ms]
L = L[np.isfinite(summ(L)).all(1)]
D = D[np.isfinite(summ(D)).all(1)].copy()
SL, SD = summ(L), summ(D)
mu, sd = SL.mean(0), SL.std(0)
ZL, ZD = (SL - mu) / sd, (SD - mu) / sd
tree = cKDTree(ZL)
dist, idx = tree.query(ZD, K)
# coverage: is the recording inside the library cloud? compare its NN distance with library self-distances
dl, _ = tree.query(ZL, K + 1); ref = np.percentile(dl[:, -1], 95)
D['abc_dist'] = dist[:, -1]; D['covered'] = D.abc_dist <= ref
P('library members used:', len(L), ' recordings:', len(D), ' covered by the library (k-NN distance <= library 95th pct):',
  f'{D.covered.mean():.3f}', D.groupby('group').covered.mean().round(3).to_dict())

for c in ['lam_on', 'tau_on', 'duty', 'r_off', 'A'] + (['c'] if V == 'v2' else []):
    v = np.log10(L[c].values) if c != 'r_off' else L[c].values
    m = np.median(v[idx], 1)
    D['post_' + c] = 10 ** m if c != 'r_off' else m
    D['post_' + c + '_iqr'] = np.subtract(*np.percentile(v[idx], [75, 25], 1))
D['pred_lT'] = np.median(np.log10(L.T_bcs.values)[idx], 1)
D['pred_qres'] = np.median(L.qres50.values[idx], 1)
D['pred_qglob'] = np.median(L.q_glob.values[idx], 1)

# --- test 1: does the model predict the superstatistical observables? ---
rows = []
for obs, pred in [('lT', 'pred_lT'), ('qres', 'pred_qres'), ('qglob', 'pred_qglob')]:
    for sub, S in [('all', D), ('covered', D[D.covered])]:
        S = S.dropna(subset=[obs, pred])
        r = np.corrcoef(S[obs], S[pred])[0, 1]
        r2 = 1 - ((S[obs] - S[pred]) ** 2).sum() / ((S[obs] - S[obs].mean()) ** 2).sum()
        # patient-cluster bootstrap CI of r
        pats = S.patient.unique(); rng = np.random.default_rng(1); bs = []
        g = {p: S[S.patient == p] for p in pats}
        for b in range(1000):
            s = pd.concat([g[p] for p in rng.choice(pats, pats.size)]); bs.append(np.corrcoef(s[obs], s[pred])[0, 1])
        rows.append(dict(observable=obs, subset=sub, n=len(S), r=r, r_lo=np.percentile(bs, 2.5), r_hi=np.percentile(bs, 97.5),
                         R2_identity=r2, bias=(S[pred] - S[obs]).median()))
T1 = pd.DataFrame(rows); T1.to_csv(A / 'tables' / f's12_prediction{SUF}.csv', index=False, float_format='%.4g')
P('\n1. Model prediction of observables never used in the fit (R2_identity = 1 - SSE/SST on the identity line):')
P(T1.round(3).to_string(index=False))
P('\n   group medians, observed vs model-predicted:')
P(D.groupby('group').agg(T_obs=('lT', lambda s: 10 ** s.median()), T_pred=('pred_lT', lambda s: 10 ** s.median()),
                         qres_obs=('qres', 'median'), qres_pred=('pred_qres', 'median'),
                         qglob_obs=('qglob', 'median'), qglob_pred=('pred_qglob', 'median')).round(3).to_string())

# --- test 2: circuit parameters by group (LMM on log parameter, patient intercept) ---
P('\n2. Posterior circuit parameters, median [IQR across recordings] by group:')
for c in ['lam_on', 'tau_on', 'duty', 'A', 'r_off'] + (['c'] if V == 'v2' else []):
    P(f'   {c:7s}', ' | '.join(f'{g}: {D.loc[D.group == g, "post_" + c].median():.3g} '
                                 f'[{D.loc[D.group == g, "post_" + c].quantile(.25):.3g}-{D.loc[D.group == g, "post_" + c].quantile(.75):.3g}]'
                                 for g in ['outside', 'STN', 'class2_ventral']))
D['grp'] = pd.Categorical(D.group, ['STN', 'outside', 'class2_ventral'])
rows = []
for c in ['lam_on', 'tau_on', 'duty', 'A'] + (['c'] if V == 'v2' else []):
    D['y_' + c] = np.log10(D['post_' + c])
    m = smf.mixedlm(f'y_{c} ~ C(grp) + lP', D, groups=D['patient']).fit(); ci = m.conf_int()
    for t in ['C(grp)[T.outside]', 'C(grp)[T.class2_ventral]']:
        rows.append(dict(param=c, contrast=t.split('.')[-1].rstrip(']') + ' - STN', dlog10=m.params[t], lo=ci.loc[t, 0], hi=ci.loc[t, 1],
                         ratio=10 ** m.params[t], p=m.pvalues[t]))
T2 = pd.DataFrame(rows); T2.to_csv(A / 'tables' / f's12_params_lmm{SUF}.csv', index=False, float_format='%.4g')
P('   LMM log10(parameter) ~ group + log power + (1|patient), reference STN:'); P(T2.round(4).to_string(index=False))

# --- test 3: do the model's circuit parameters locate the STN as well as q and T did? ---
Dm = D[D.group.isin(['STN', 'outside'])].dropna(subset=['lP', 'lmua', 'lT', 'qres']).copy(); Dm['y'] = (Dm.group == 'STN').astype(int)
for c in ['lam_on', 'tau_on', 'duty', 'A'] + (['c'] if V == 'v2' else []):
    Dm['l' + c] = np.log10(Dm['post_' + c])
def lopo(cols):
    pr = pd.Series(np.nan, index=Dm.index)
    for p in Dm.patient.unique():
        tr, te = Dm.patient != p, Dm.patient == p
        m_, s_ = Dm.loc[tr, cols].mean(), Dm.loc[tr, cols].std()
        c = LogisticRegression(C=1e6, max_iter=5000).fit((Dm.loc[tr, cols] - m_) / s_, Dm.y[tr])
        pr[te] = c.predict_proba((Dm.loc[te, cols] - m_) / s_)[:, 1]
    return roc_auc_score(Dm.y, pr)
rows = [dict(features=k, AUC=lopo(v)) for k, v in
        {'power+mua': ['lP', 'lmua'], 'power+mua+q_res+T': ['lP', 'lmua', 'qres', 'lT'],
         'power+mua+model params': ['lP', 'lmua', 'llam_on', 'ltau_on', 'lduty', 'lA'] + (['lc'] if V == 'v2' else []),
         'model params alone': ['llam_on', 'ltau_on', 'lduty', 'lA'],
         'power+mua+duty+tau_on': ['lP', 'lmua', 'lduty', 'ltau_on']}.items()]
T3 = pd.DataFrame(rows); T3.to_csv(A / 'tables' / f's12_location_params{SUF}.csv', index=False, float_format='%.4g')
P('\n3. STN vs outside, LOPO AUC with model parameters:'); P(T3.round(4).to_string(index=False))
D.to_csv(A / 'tables' / f's12_table{SUF}.csv', index=False, float_format='%.6g')

# --- figure ---
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
COL = {'outside': '#8c8c8c', 'STN': '#1f5fa8', 'class2_ventral': '#d9822b'}
fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
for k, (obs, pred, lab, tr) in enumerate([('lT', 'pred_lT', r'$T_{BCS}$ (ms)', lambda v: 10 ** v),
                                          ('qres', 'pred_qres', r'$q_{res}$ (50 ms)', lambda v: v),
                                          ('qglob', 'pred_qglob', r'$q_{glob}$', lambda v: v)]):
    a = ax[k]
    for g in ['outside', 'STN', 'class2_ventral']:
        s = D[(D.group == g) & D.covered]
        a.scatter(tr(s[pred]), tr(s[obs]), s=3, alpha=0.25, color=COL[g], rasterized=True, label=g.replace('_', ' '))
    lo, hi = np.nanpercentile(tr(D[[obs, pred]].values), [0.5, 99.5])
    a.plot([lo, hi], [lo, hi], 'k-', lw=0.8)
    if k == 0:
        a.set_xscale('log'); a.set_yscale('log'); a.legend(fontsize=6, frameon=False, markerscale=3)
    rr = T1[(T1.observable == obs) & (T1.subset == 'covered')].iloc[0]
    a.set_title(f'{"abc"[k]}  {lab}: r = {rr.r:.2f}', loc='left', fontsize=9)
    a.set_xlabel('predicted by model fitted to spike trains'); a.set_ylabel('measured')
a = ax[3]
for i, (c, lab) in enumerate([('duty', 'duty (fraction active)'), ('tau_on', r'$\tau_{on}$ (ms)'), ('lam_on', r'$\lambda_{on}$ (Hz)')]):
    for j, g in enumerate(['outside', 'STN', 'class2_ventral']):
        v = D.loc[D.group == g, 'post_' + c]
        rel = v.median() / D['post_' + c].median()
        a.errorbar(i + (j - 1) * 0.22, rel, yerr=[[rel - v.quantile(.25) / D['post_' + c].median()], [v.quantile(.75) / D['post_' + c].median() - rel]],
                   fmt='o', color=COL[g], ms=4, capsize=2)
a.set_yscale('log'); a.axhline(1, color='k', lw=0.5); a.set_xticks(range(3)); a.set_xticklabels(['duty', r'$\tau_{on}$', r'$\lambda_{on}$'])
a.set_ylabel('relative to overall median'); a.set_title('d  inferred circuit parameters', loc='left', fontsize=9)
fig.tight_layout(); fig.savefig(A / 'figures' / f'fig_step4_model{SUF}.png'); fig.savefig(A / 'figures' / f'fig_step4_model{SUF}.pdf')
P('done')
