# =============================================================================
# nonExtensive-DBS :: s17_bcs_full.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Complete Beck-Cohen-Swinney (BCS) analysis per recording (Beck, Cohen & Swinney 2005, PRE 72, 056133).

For each recording of the step-1 set (sp band 300-3000 Hz, saturation mask as in s01b):
  1. tau  : the signal's own relaxation time (1/e time of the autocorrelation of the band-passed signal).
     Samples saturated (|x| >= 249.5 uV) or in dropouts (runs of identical values >= 1 ms) are masked, +-5 ms.
  2. beta : local inverse variance in non-overlapping windows of length T (T = T_BCS from s01b) and 4T.
     Sampling noise: the same windows on a phase-randomised Gaussian surrogate of the same recording
     (same spectrum, no variance fluctuation) give the spread of log(variance) expected from noise alone.
     var_real = var(log s2)_data - var(log s2)_surrogate.
  3. Family of f(beta): maximum-likelihood fits of Gamma, inverse-Gamma and lognormal to beta/<beta> at 4T
     (AIC), and skewness of log(beta) in data minus surrogate (Gamma: negative, lognormal: 0, inverse-Gamma: positive).
  4. Predicted q: a Gaussian mixture with f(beta) Gamma (shape k from var_real = trigamma(k)) or lognormal
     (variance var_real) is simulated with the record's length and fitted with the same q estimator.
  5. Residual q with windows matched to T (1T, 2T) and at a fixed 5 ms, on data and on the surrogate.
Writes tables/s17_parts/<traj>.csv, then tables/s17_bcs_4650.csv.
Usage: python s17_bcs_full.py [--workers 8]
"""
import os, sys, time, zlib, argparse, numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
from scipy import signal as sg, stats, special, optimize
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qstat import qstat_fit_q

FS = 24000.0
ROOT = Path(os.environ.get("NEDBS_ROOT", r"C:\PROJECT_TSALLIS_DBS"))
A = Path(__file__).resolve().parents[1]
SIG = ROOT / 'ANALYSIS_READY' / 'signals' / 'by_trajectory'
OUT = A / 'tables' / 's17_parts'
SOS = sg.butter(4, [300, 3000], 'bandpass', fs=FS, output='sos')
CLIP, DIL = 249.5, int(0.005 * FS)


def dilate(m, k):
    c = np.convolve(m.astype(np.int32), np.ones(2 * k + 1, np.int32), 'same')
    return c > 0


def win_var(x, mask, n):
    w = x.size // n
    y = x[:w * n].reshape(w, n)
    if mask is not None:
        y = y[~mask[:w * n].reshape(w, n).any(1)]
    return y


def qres(y):
    sd = y.std(1, keepdims=True); ok = sd[:, 0] > 0
    z = ((y[ok] - y[ok].mean(1, keepdims=True)) / sd[ok]).ravel()
    return qstat_fit_q(z)['q'] if z.size > 1000 else np.nan


def tau_relax(x):
    x = x - x.mean(); n = 1 << int(np.ceil(np.log2(2 * x.size)))
    X = np.fft.rfft(x, n); ac = np.fft.irfft(X * np.conj(X), n)[:2400]; ac /= ac[0]
    j = np.argmax(ac < np.exp(-1))
    t_e = (j - 1 + (ac[j - 1] - np.exp(-1)) / (ac[j - 1] - ac[j])) / FS * 1000 if j > 0 else np.nan
    env = np.abs(sg.hilbert(ac))  # envelope of the oscillatory autocorrelation
    k = np.argmax(env < np.exp(-1))
    return t_e, (k / FS * 1000 if k > 0 else np.nan)


def k_from_var(v):
    if not np.isfinite(v) or v <= 0:
        return np.nan
    f = lambda lk: special.polygamma(1, np.exp(lk)) - v
    try:
        return float(np.exp(optimize.brentq(f, np.log(1e-3), np.log(1e6))))
    except ValueError:
        return np.nan


def mixture_q(kind, par, n, rng):
    if kind == 'gamma':
        b = rng.gamma(par, 1 / par, n)
    else:
        b = np.exp(rng.normal(-par / 2, np.sqrt(par), n))
    x = rng.standard_normal(n) / np.sqrt(b)
    return qstat_fit_q((x - x.mean()) / x.std())['q']


def fam_aic(b):
    b = b / b.mean(); out = {}
    for name, d in [('gamma', stats.gamma), ('invgamma', stats.invgamma), ('lognorm', stats.lognorm)]:
        try:
            p = d.fit(b, floc=0); out[name] = 2 * 2 - 2 * d.logpdf(b, *p).sum()
        except Exception:
            out[name] = np.nan
    return out


def one(x, T_ms, rng):
    r = {}
    raw = np.abs(x) >= CLIP
    # signal dropouts: runs of identical samples lasting >= 1 ms (found in some recordings)
    same = np.r_[False, np.diff(x) == 0]
    e = np.flatnonzero(np.diff(np.r_[0, same.astype(np.int8), 0]))
    flat = np.zeros(x.size, bool)
    for s0, s1 in zip(e[::2], e[1::2]):
        if s1 - s0 >= 24:
            flat[max(s0 - 1, 0):s1] = True
    r['flat_frac'] = flat.mean()
    mask = dilate(raw | flat, DIL); mk = mask if mask.any() else None
    sp = sg.sosfiltfilt(SOS, x)
    spz = np.where(mask, 0.0, sp)
    X = np.fft.rfft(spz); ph = rng.uniform(0, 2 * np.pi, X.size); ph[0] = 0
    sur = np.fft.irfft(np.abs(X) * np.exp(1j * ph), sp.size)
    r['tau_e_ms'], r['tau_env_ms'] = tau_relax(spz)
    if not np.isfinite(T_ms):
        return r
    nT = max(int(round(T_ms * FS / 1000)), 8)
    for lab, m in [('1T', 1), ('4T', 4)]:
        yd = win_var(sp, mk, nT * m); ys = win_var(sur, None, nT * m)
        if yd.shape[0] < 20:
            continue
        ld = np.log(yd.var(1)); ls = np.log(ys.var(1))
        r[f'nwin_{lab}'] = yd.shape[0]
        r[f'vlog_data_{lab}'] = ld.var(); r[f'vlog_noise_{lab}'] = ls.var()
        r[f'vlog_real_{lab}'] = ld.var() - ls.var()
        r[f'skew_data_{lab}'] = stats.skew(-ld); r[f'skew_noise_{lab}'] = stats.skew(-ls)  # skew of log beta
        if lab == '4T':
            for k, v in fam_aic(1 / yd.var(1)).items():
                r[f'aic_{k}'] = v
    n = int(np.sum(~mask)) if mk is not None else sp.size
    for lab in ['1T', '4T']:
        v = r.get(f'vlog_real_{lab}', np.nan)
        k = k_from_var(v); r[f'k_gamma_{lab}'] = k
        r[f'qpred_gamma_{lab}'] = mixture_q('gamma', k, n, rng) if np.isfinite(k) else np.nan
        r[f'qpred_lognorm_{lab}'] = mixture_q('lognorm', v, n, rng) if np.isfinite(v) and v > 0 else np.nan
        r[f'qth_gamma_{lab}'] = 1 + 2 / (2 * k + 1) if np.isfinite(k) else np.nan
    for lab, nw in [('1T', nT), ('2T', 2 * nT), ('5ms', int(0.005 * FS))]:
        yd = win_var(sp, mk, nw); ys = win_var(sur, None, nw)
        r[f'qres_{lab}'] = qres(yd) if yd.shape[0] >= 4 else np.nan
        r[f'qres_sur_{lab}'] = qres(ys) if ys.shape[0] >= 4 else np.nan
    return r


def do_traj(args):
    tid, Tmap = args
    dst = OUT / f'{tid}.csv'
    if dst.exists():
        return tid, 0.0
    t0 = time.time(); z = np.load(SIG / f'{tid}.npz'); rows = []
    rng = np.random.default_rng(zlib.crc32(('s17' + tid).encode()))
    for i in range(z['rec_id'].size):
        rid = int(z['rec_id'][i])
        if rid not in Tmap:
            continue
        x = z['data'][i, :int(z['n_samples'][i])].astype(np.float64)
        r = dict(rec_id=rid, T_ms=Tmap[rid])
        try:
            r.update(one(x, Tmap[rid], rng))
        except Exception as e:
            r['error'] = repr(e)
        rows.append(r)
    pd.DataFrame(rows).to_csv(dst, index=False, float_format='%.6g')
    return tid, time.time() - t0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--only', default='')
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(A / 'tables' / 's02_analysis_table.csv')
    jobs = []
    for tid, g in S.groupby('traj_id'):
        if a.only and tid not in a.only.split(','):
            continue
        jobs.append((tid, dict(zip(g.rec_id.astype(int), g.Tbcs_sp_S1))))
    t0 = time.time()
    with Pool(a.workers) as p:
        for k, (tid, dt) in enumerate(p.imap_unordered(do_traj, jobs), 1):
            if k % 20 == 0 or k == len(jobs):
                print(f'{k}/{len(jobs)} {tid} {dt:.0f}s elapsed {time.time() - t0:.0f}s', flush=True)
    if not a.only:
        pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('*.csv'))]).to_csv(A / 'tables' / 's17_bcs_4650.csv', index=False)
        print('written')
