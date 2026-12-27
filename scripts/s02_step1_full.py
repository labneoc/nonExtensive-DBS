# =============================================================================
# nonExtensive-DBS :: s02_step1_full.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 1 on all 4650 recordings: do residual q and T carry location information beyond power?

Reads  : ANALYSIS/tables/s01b_features_4650.csv
Writes : ANALYSIS/tables/s02_*.csv, ANALYSIS/logs/s02.log, ANALYSIS/tables/s02_analysis_table.csv
Inference unit = patient (46): GEE with patient clusters, LMM with patient random intercept,
leave-one-patient-out (LOPO) prediction, patient-cluster bootstrap (2000) for CIs.
"""
import sys, warnings, numpy as np, pandas as pd
from pathlib import Path
import statsmodels.api as sm, statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's02.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
RNG = np.random.default_rng(20261221)
NB = 2000

F = pd.read_csv(A / 'tables' / 's01b_features_4650.csv')
P('rows', len(F), ' errors', int(F.get('error', pd.Series(dtype=str)).notna().sum()))
F['group'] = F['class'].map({0: 'outside', 1: 'STN', 2: 'class2_ventral'})
F['excl_mask20'] = F.masked_frac > 0.20
P('excluded (>20% masked):', int(F.excl_mask20.sum()), F[F.excl_mask20].group.value_counts().to_dict())

# NRMS: RMS(300-3000) / median RMS of the 4 most dorsal recordings of the trajectory (all class 0)
def nrms(g):
    g = g.sort_values('depth_um'); ref = g[g['class'] == 0].head(4).rms_sp.median()
    return g.rms_sp / ref
F['nrms'] = F.groupby('traj_id', group_keys=False).apply(nrms)

def build(F, band='sp', var='S1'):
    t = f'{band}_{var}'
    D = F[~F.excl_mask20].copy() if var == 'S1' else F.copy()
    D['lP'] = np.log10(D.pow500_3k if var == 'S1' else D.pow500_3k_S0)
    D['lmua'] = np.log10(D.mua_rate_hz + 1)
    D['qres'] = D[f'qres50_{t}']
    D['qres_shuf'] = D[f'qres50_shuf_{t}']
    D['qglob'] = D[f'q_glob_{t}']
    D['lT'] = np.where(D[f'Tflag_{t}'] == 'ok', np.log10(D[f'Tbcs_{t}']), np.nan)
    D['lNRMS'] = np.log10(D.nrms)
    return D

D = build(F)
P('\nanalysis set (sp, S1):', len(D), D.group.value_counts().to_dict(), ' patients', D.patient.nunique())
P('T_bcs flag:', F['Tflag_sp_S1'].value_counts().to_dict())

# ---------- A. descriptives and surrogate controls ----------
def med_iqr(s):
    s = s.dropna(); return f'{s.median():.3f} [{s.quantile(.25):.3f}-{s.quantile(.75):.3f}] n={s.size}'
P('\nA. Descriptives by group (sp band, S1). Patient-level medians follow in table s02_patient_medians.csv')
for col in ['qglob', 'qres', 'qres_shuf', 'qres50_phase_sp_S1', 'Tbcs_sp_S1', 'Tbcs_shuf_sp_S1', 'Tenv_sp_S1',
            'envrho2_sp_S1', 'pow500_3k', 'mua_rate_hz', 'nrms', 'qres50_bb_S1', 'qres50_sp_S0', 'masked_frac']:
    P(f'  {col:22s}', ' | '.join(f'{g}: {med_iqr(D.loc[D.group == g, col])}' for g in ['outside', 'STN', 'class2_ventral']))
D['neff'] = 2 / (D.qres - 1) - 1
P('  n_eff = 2/(q_res-1)-1 (median):', D.groupby('group').neff.median().round(1).to_dict(),
  ' (q_res at the grid floor 1.01 gives n=199: an upper bound, not a value)')
P('  fraction q_res < shuffled q_res:', D.groupby('group').apply(lambda g: (g.qres < g.qres_shuf).mean()).round(3).to_dict())
PM = D.groupby(['patient', 'group'])[['qglob', 'qres', 'qres_shuf', 'lT', 'lP', 'lmua']].median().reset_index()
PM.to_csv(A / 'tables' / 's02_patient_medians.csv', index=False, float_format='%.5g')

# ---------- helpers ----------
def gee(Dm, f, y='y'):
    m = smf.gee(f, groups='patient', data=Dm, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = m.conf_int()
    return pd.DataFrame(dict(OR_per_SD=np.exp(m.params), lo=np.exp(ci[0]), hi=np.exp(ci[1]), p=m.pvalues)).iloc[1:]

def zs(Dm, cols):
    Z = Dm.copy()
    for c in cols:
        Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
    return Z

def lopo(Dm, cols):
    pr = pd.Series(np.nan, index=Dm.index)
    for p in Dm.patient.unique():
        tr, te = Dm.patient != p, Dm.patient == p
        mu, sd = Dm.loc[tr, cols].mean(), Dm.loc[tr, cols].std()
        clf = LogisticRegression(C=1e6, max_iter=5000).fit((Dm.loc[tr, cols] - mu) / sd, Dm.y[tr])
        pr[te] = clf.predict_proba((Dm.loc[te, cols] - mu) / sd)[:, 1]
    return pr

def lopo_table(Dm, sets, base='power', base2='power+mua'):
    """LOPO AUC per feature set; gains (patient-bootstrap CI) against `base` and, if present, `base2`."""
    PR = {k: lopo(Dm, v) for k, v in sets.items()}
    pats = Dm.patient.unique(); idx = {p: np.where(Dm.patient.values == p)[0] for p in pats}
    bases = [b for b in (base, base2) if b in sets]
    y = Dm.y.values; bs = {k: [] for k in sets}; gs = {(k, b): [] for k in sets for b in bases}
    for b in range(NB):
        ii = np.concatenate([idx[p] for p in RNG.choice(pats, pats.size)])
        if y[ii].min() == y[ii].max():
            continue
        a0 = {bb: roc_auc_score(y[ii], PR[bb].values[ii]) for bb in bases}
        for k in sets:
            a = roc_auc_score(y[ii], PR[k].values[ii]); bs[k].append(a)
            for bb in bases: gs[(k, bb)].append(a - a0[bb])
    rows = []
    for k in sets:
        a = roc_auc_score(y, PR[k]); r = dict(features=k, AUC=a, lo=np.percentile(bs[k], 2.5), hi=np.percentile(bs[k], 97.5))
        for bb, tag in zip(bases, ['', '_b2']):
            r['gain' + tag] = a - roc_auc_score(y, PR[bb])
            r['gain' + tag + '_lo'] = np.percentile(gs[(k, bb)], 2.5); r['gain' + tag + '_hi'] = np.percentile(gs[(k, bb)], 97.5)
        rows.append(r)
    return pd.DataFrame(rows), PR

def lmm(Dm, resp, rhs):
    m = smf.mixedlm(f'{resp} ~ {rhs}', Dm, groups=Dm['patient']).fit(reml=True)
    ci = m.conf_int()
    return pd.DataFrame(dict(coef=m.params, lo=ci[0], hi=ci[1], p=m.pvalues)).drop(index=['Group Var'], errors='ignore')

SETS = {'power': ['lP'], 'power+mua': ['lP', 'lmua'], 'power+mua+qres': ['lP', 'lmua', 'qres'],
        'power+mua+T': ['lP', 'lmua', 'lT'], 'power+mua+qres+T': ['lP', 'lmua', 'qres', 'lT'],
        'NRMS': ['lNRMS'], 'NRMS+qres+T': ['lNRMS', 'qres', 'lT'],
        'qres': ['qres'], 'T': ['lT'], 'qres+T': ['qres', 'lT'], 'qglob': ['qglob']}

def h1(D, tag, contrast=('STN', 'outside')):
    Dm = D[D.group.isin(contrast)].dropna(subset=['lP', 'lmua', 'qres', 'lT', 'lNRMS', 'qglob']).copy()
    Dm['y'] = (Dm.group == contrast[0]).astype(int)
    P(f'\n=== H1 [{tag}] {contrast[0]} vs {contrast[1]}: n={len(Dm)} ({int(Dm.y.sum())} vs {int((1-Dm.y).sum())}), '
      f'patients={Dm.patient.nunique()}')
    P('  Spearman: qres~lP %.3f  lT~lP %.3f  qres~lT %.3f  qres~lmua %.3f  lP~lmua %.3f' % tuple(
        Dm[[a, b]].corr('spearman').iloc[0, 1] for a, b in
        [('qres', 'lP'), ('lT', 'lP'), ('qres', 'lT'), ('qres', 'lmua'), ('lP', 'lmua')]))
    Z = zs(Dm, ['lP', 'lmua', 'qres', 'lT'])
    out = []
    for name, f in [('power', 'y ~ lP'), ('power+mua+qres+T', 'y ~ lP + lmua + qres + lT'),
                    ('power+mua+qres', 'y ~ lP + lmua + qres'), ('power+mua+T', 'y ~ lP + lmua + lT')]:
        g = gee(Z, f); g.insert(0, 'model', name); out.append(g)
    G = pd.concat(out); G.to_csv(A / 'tables' / f's02_gee_{tag}.csv', float_format='%.4g')
    P('  GEE logistic, OR per SD (patient-clustered):'); P(G.round(4).to_string())
    for resp in ['qres', 'lT']:
        L0 = lmm(Dm, resp, 'y'); L1 = lmm(Dm, resp, 'y + lP + lmua')
        P(f'  LMM {resp}: STN effect unadjusted {L0.loc["y","coef"]:+.4f} [{L0.loc["y","lo"]:+.4f},{L0.loc["y","hi"]:+.4f}]'
          f'  | adjusted for log power + log MUA {L1.loc["y","coef"]:+.4f} [{L1.loc["y","lo"]:+.4f},{L1.loc["y","hi"]:+.4f}] p={L1.loc["y","p"]:.2g}')
    T, PR = lopo_table(Dm, SETS)
    T.to_csv(A / 'tables' / f's02_lopo_{tag}.csv', index=False, float_format='%.4g')
    P('  LOPO AUC (pooled held-out, patient-bootstrap CI); gain vs power alone, gain_b2 vs power + MUA:'); P(T.round(4).to_string(index=False))
    return Dm, T

Dm, _ = h1(D, 'sp_S1')

# ---------- power-matched contrast ----------
Dm['Pdec'] = pd.qcut(Dm.lP, 10, labels=False)
rows = []
for d, g in Dm.groupby('Pdec'):
    gi, go = g[g.y == 1], g[g.y == 0]
    if len(gi) < 10 or len(go) < 10:
        rows.append(dict(decile=d, lP_med=g.lP.median(), n_STN=len(gi), n_out=len(go))); continue
    diff = gi.qres.median() - go.qres.median(); pats = g.patient.unique(); bs = []
    for b in range(1000):
        s = pd.concat([g[g.patient == p] for p in RNG.choice(pats, pats.size)])
        a, c = s[s.y == 1].qres, s[s.y == 0].qres
        if len(a) and len(c):
            bs.append(a.median() - c.median())
    dT = gi.lT.median() - go.lT.median()
    rows.append(dict(decile=d, lP_med=g.lP.median(), n_STN=len(gi), n_out=len(go), pat_STN=gi.patient.nunique(),
                     pat_out=go.patient.nunique(), dqres=diff, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                     dlog10T=dT))
PMt = pd.DataFrame(rows); PMt.to_csv(A / 'tables' / 's02_power_matched.csv', index=False, float_format='%.4g')
P('\nPower-matched (deciles of log power 500-3000 Hz): STN - outside median q_res'); P(PMt.round(4).to_string(index=False))

# ---------- border zone: outside records within 3 mm dorsal of entry vs STN ----------
Db = D[(D.group == 'STN') | ((D.group == 'outside') & (D.depth_rel_entry_um >= -3000) & (D.depth_rel_entry_um < 0))]
h1(Db, 'sp_S1_dorsalborder')

# ---------- H2: three groups ----------
D3 = D.dropna(subset=['qres', 'lT', 'lP', 'lmua']).copy()
D3['group'] = pd.Categorical(D3.group, ['STN', 'outside', 'class2_ventral'])
for resp in ['qres', 'lT', 'lP', 'lmua']:
    rhs = 'C(group)' if resp in ('lP', 'lmua') else 'C(group) + lP + lmua'
    L = lmm(D3, resp, rhs); L.to_csv(A / 'tables' / f's02_h2_lmm_{resp}.csv', float_format='%.4g')
    P(f'\nH2 LMM {resp} ~ {rhs} + (1|patient) [reference = STN]'); P(L.round(4).to_string())
h1(D, 'sp_S1_STN_vs_class2', contrast=('STN', 'class2_ventral'))
# class2 vs ventral outside (below STN exit, class 0)
Dv = D[(D.group == 'class2_ventral') | ((D.group == 'outside') & (D.depth_rel_exit_um > 0))]
h1(Dv, 'sp_S1_class2_vs_ventraloutside', contrast=('class2_ventral', 'outside'))

# ---------- sensitivity: saturation handling and band ----------
P('\n=== Sensitivity ===')
for band, var, sub in [('sp', 'S0', None), ('sp', 'S1', 'noclip'), ('bb', 'S1', None)]:
    Ds = build(F, band, var)
    if sub == 'noclip':
        Ds = Ds[Ds.n_clip_samples == 0]
    tag = f'{band}_{var}' + (f'_{sub}' if sub else '')
    h1(Ds, tag)

D.to_csv(A / 'tables' / 's02_analysis_table.csv', index=False, float_format='%.6g')
P('\ndone')
