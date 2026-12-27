# =============================================================================
# nonExtensive-DBS :: s01b_features_4650.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 1b. Per-recording features for all 4650 recordings (Ciecierski & Mandat deposit).

Reads  : ANALYSIS_READY/signals/by_trajectory/*.npz, ANALYSIS_READY/metadata/recordings_4650.csv (read only)
Writes : ANALYSIS/tables/s01b_parts/<traj_id>.csv, then ANALYSIS/tables/s01b_features_4650.csv
Usage  : python s01b_features_4650.py [--only P07_LEFT_Central,...] [--workers 8]

Per recording (see PLAN_PROCESSING.md):
  trim zero padding; saturation mask |x|>=249.5 uV and signal dropouts (runs of identical samples >= 1 ms), dilated by +-5 ms (3 ms transient + filter settling);
  bands  sp = 300-3000 Hz (primary), bb = 5-5000 Hz (secondary), zero-phase Butterworth order 4 (SOS);
  variants S0 = no handling, S1 = masked samples/windows excluded;
  q_glob, q_res at 10/50/200 ms and at k*T (k=12.4), T_bcs (window-averaged kurtosis crossing 3),
  T_env (1/e decay of the autocorrelation of the 1 ms power envelope), shuffled-surrogate q_res50 and T,
  phase-randomised surrogate (20% of recordings), physiological covariates.
q estimator = qstat_fit_q (scripts/qstat.py).
"""
import argparse, os, sys, time, zlib, numpy as np, pandas as pd
from pathlib import Path
from scipy import signal as sg
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qstat import qstat_fit_q

FS = 24000.0
ROOT = Path(os.environ.get("NEDBS_ROOT", r"C:\PROJECT_TSALLIS_DBS"))  # folder holding ANALYSIS_READY/
A = Path(__file__).resolve().parents[1]  # this repository
SIG = ROOT / 'ANALYSIS_READY' / 'signals' / 'by_trajectory'
OUT = A / 'tables' / 's01b_parts'
CLIP = 249.5
DIL = int(0.005 * FS)
SOS = {'sp': sg.butter(4, [300, 3000], 'bandpass', fs=FS, output='sos'),
       'bb': sg.butter(4, [5, 5000], 'bandpass', fs=FS, output='sos'),
       'p500': sg.butter(4, [500, 3000], 'bandpass', fs=FS, output='sos'),
       'beta': sg.butter(4, [13, 30], 'bandpass', fs=FS, output='sos'),
       'hfo': sg.butter(4, [200, 400], 'bandpass', fs=FS, output='sos')}
DMS = np.unique(np.round(np.logspace(np.log10(0.25), np.log10(500), 50) / 1000 * FS).astype(int))
DMS = DMS[DMS >= 5]
DMS_MS = DMS / FS * 1000
KMED = 50.0 / 4.026


def flat_mask(x, min_len=24):
    """Signal dropouts: runs of identical consecutive samples lasting >= 1 ms (24 samples)."""
    same = np.r_[False, np.diff(x) == 0]
    e = np.flatnonzero(np.diff(np.r_[0, same.astype(np.int8), 0]))
    f = np.zeros(x.size, bool)
    for s0, s1 in zip(e[::2], e[1::2]):
        if s1 - s0 >= min_len:
            f[max(s0 - 1, 0):s1] = True
    return f


def dilate(m, k):
    if not m.any():
        return m
    c = np.convolve(m.astype(np.int8), np.ones(2 * k + 1, np.int8), 'same')
    return c > 0


def windows(x, mask, win):
    """Non-overlapping windows of length win; drop windows containing masked samples."""
    w = x.size // win
    if w < 1:
        return None
    y = x[:w * win].reshape(w, win)
    if mask is not None:
        ok = ~mask[:w * win].reshape(w, win).any(1)
        y = y[ok]
    return y if y.shape[0] >= 4 else None


def q_resid(x, mask, win):
    y = windows(x, mask, max(int(win), 24))
    if y is None:
        return np.nan, 0
    sd = y.std(1, keepdims=True); ok = sd[:, 0] > 0
    z = ((y[ok] - y[ok].mean(1, keepdims=True)) / sd[ok]).ravel()
    return qstat_fit_q(z)['q'], z.size


def kappa_T(x, mask):
    """BCS timescale: first crossing of window-averaged kurtosis through 3 (log-interpolated)."""
    kb = np.full(DMS.size, np.nan)
    for i, n in enumerate(DMS):
        y = windows(x, mask, n)
        if y is None or y.shape[0] < 8:
            continue
        y = y - y.mean(1, keepdims=True); s2 = y * y
        m2 = s2.mean(1); m4 = (s2 * s2).mean(1); ok = m2 > 0
        kb[i] = (m4[ok] / m2[ok] ** 2).mean()
    m = np.isfinite(kb); d = DMS_MS[m]; k = kb[m]
    if d.size < 2:
        return np.nan, 'empty', kb
    if k[0] >= 3:
        return d[0], 'censored_low', kb
    j = np.where(k >= 3)[0]
    if j.size == 0:
        return np.nan, 'censored_high', kb
    j = j[0]; x0, x1 = np.log10(d[j - 1]), np.log10(d[j]); y0, y1 = k[j - 1] - 3, k[j] - 3
    return 10 ** (x0 + (0 - y0) * (x1 - x0) / (y1 - y0)), 'ok', kb


def T_env(x, mask, binw=24, maxlag_ms=500):
    """1/e decay time of the autocorrelation of the 1 ms power envelope (masked bins excluded)."""
    nb = x.size // binw
    e = (x[:nb * binw].reshape(nb, binw) ** 2).mean(1)
    w = np.ones(nb)
    if mask is not None:
        w = (~mask[:nb * binw].reshape(nb, binw).any(1)).astype(float)
    if w.sum() < 100:
        return np.nan, np.nan
    mu = (e * w).sum() / w.sum(); ed = (e - mu) * w
    L = int(maxlag_ms); nfft = 1 << int(np.ceil(np.log2(2 * nb)))
    fe = np.fft.rfft(ed, nfft); fw = np.fft.rfft(w, nfft)
    num = np.fft.irfft(fe * np.conj(fe), nfft)[:L + 1]
    den = np.fft.irfft(fw * np.conj(fw), nfft)[:L + 1]
    acf = num / np.maximum(den, 1); acf = acf / acf[0]
    # lags 0-1 ms carry the spike waveform itself (nugget); the slow layer is read from lag 2 ms on:
    # rho2 = fraction of envelope variance correlated beyond 2 ms; tau = lag where acf falls to rho2/e
    rho2 = acf[2]
    if not rho2 > 0:
        return np.nan, rho2
    lev = rho2 * np.exp(-1)
    j = np.where(acf[2:] < lev)[0]
    if j.size == 0:
        return np.nan, rho2
    j = j[0] + 2
    a0, a1 = acf[j - 1], acf[j]
    return (j - 1 + (a0 - lev) / (a0 - a1)) * binw / FS * 1000, rho2


def phase_randomise(x, rng):
    X = np.fft.rfft(x); ph = rng.uniform(0, 2 * np.pi, X.size); ph[0] = 0
    if x.size % 2 == 0:
        ph[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), x.size)


def block(xb, mask, rng, tag, do_phase):
    """All superstatistical measures for one band signal and one mask variant."""
    r = {}
    xu = xb if mask is None else xb[~mask]
    r[f'q_glob_{tag}'] = qstat_fit_q(xu)['q'] if xu.size > 2400 else np.nan
    r[f'kurt_{tag}'] = float(((xu - xu.mean()) ** 4).mean() / xu.var() ** 2) if xu.size > 2400 else np.nan
    for wms in (10, 50, 200):
        r[f'qres{wms}_{tag}'], n = q_resid(xb, mask, wms / 1000 * FS)
        if wms == 50:
            r[f'nres50_{tag}'] = n
    T, flag, _ = kappa_T(xb, mask)
    r[f'Tbcs_{tag}'] = T; r[f'Tflag_{tag}'] = flag
    r[f'qresKT_{tag}'] = q_resid(xb, mask, KMED * T / 1000 * FS)[0] if flag == 'ok' else np.nan
    r[f'Tenv_{tag}'], r[f'envrho2_{tag}'] = T_env(xb, mask)
    xs = rng.permutation(xu)                      # time-shuffled surrogate of the usable samples
    r[f'qres50_shuf_{tag}'] = q_resid(xs, None, 0.05 * FS)[0]
    Ts, fs_, _ = kappa_T(xs, None); r[f'Tbcs_shuf_{tag}'] = Ts; r[f'Tflag_shuf_{tag}'] = fs_
    r[f'Tenv_shuf_{tag}'], r[f'envrho2_shuf_{tag}'] = T_env(xs, None)
    if do_phase:
        xp = phase_randomise(np.where(mask, 0.0, xb) if mask is not None else xb, rng)
        r[f'qres50_phase_{tag}'] = q_resid(xp, mask, 0.05 * FS)[0]
        Tp, fp, _ = kappa_T(xp, mask); r[f'Tbcs_phase_{tag}'] = Tp; r[f'Tflag_phase_{tag}'] = fp
    return r


def one_recording(x, rng, do_phase):
    r = {}
    raw = np.abs(x) >= CLIP
    r['n_clip_samples'] = int(raw.sum())
    r['clip_events'] = int((np.diff(np.r_[0, raw.astype(np.int8)]) == 1).sum())
    flat = flat_mask(x)
    r['flat_frac'] = float(flat.mean())
    mask = dilate(raw | flat, DIL)
    r['masked_frac'] = float(mask.mean())
    mk = mask if mask.any() else None
    xf = {k: sg.sosfiltfilt(s, x) for k, s in SOS.items()}
    u = ~mask
    sp = xf['sp']
    sig = np.median(np.abs(sp[u] - np.median(sp[u]))) / 0.6745
    r['sigma_mad_sp'] = sig
    r['rms_sp'] = float(np.sqrt((sp[u] ** 2).mean()))
    r['rms_sp_S0'] = float(np.sqrt((sp ** 2).mean()))
    r['pow500_3k'] = float((xf['p500'][u] ** 2).mean())
    r['pow500_3k_S0'] = float((xf['p500'] ** 2).mean())
    r['pow_beta'] = float((xf['beta'][u] ** 2).mean())
    r['pow_200_400'] = float((xf['hfo'][u] ** 2).mean())
    r['rms_bb'] = float(np.sqrt((xf['bb'][u] ** 2).mean()))
    # multi-unit rate proxy: negative crossings of -4.5 sigma_MAD, 1 ms dead time, masked samples excluded
    thr = -4.5 * sig
    cr = np.where((sp[1:] < thr) & (sp[:-1] >= thr) & u[1:])[0]
    if cr.size:
        keep = [cr[0]]
        for c in cr[1:]:
            if c - keep[-1] > 24:
                keep.append(c)
        cr = np.array(keep)
    r['mua_rate_hz'] = cr.size / (u.sum() / FS)
    r['usable_s'] = u.sum() / FS
    r.update(block(sp, mk, rng, 'sp_S1', do_phase))
    r.update(block(sp, None, rng, 'sp_S0', False))
    r.update(block(xf['bb'], mk, rng, 'bb_S1', False))
    return r


def do_traj(args):
    tid, meta = args
    dst = OUT / f'{tid}.csv'
    if dst.exists():
        return tid, 'cached', 0.0
    t0 = time.time()
    z = np.load(SIG / f'{tid}.npz')
    rows = []
    rng = np.random.default_rng(zlib.crc32(tid.encode()))
    for i in range(z['rec_id'].size):
        rid = int(z['rec_id'][i]); n = int(z['n_samples'][i])
        x = z['data'][i, :n].astype(np.float64)
        do_phase = rng.random() < 0.2
        r = dict(rec_id=rid, traj_id=tid, depth_um=int(z['depth_um'][i]), cls=int(z['cls'][i]),
                 n_samples=n, phase_done=do_phase)
        try:
            r.update(one_recording(x, rng, do_phase))
        except Exception as e:  # keep going, record the failure
            r['error'] = repr(e)
        rows.append(r)
    pd.DataFrame(rows).to_csv(dst, index=False, float_format='%.6g')
    return tid, 'done', time.time() - t0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(ROOT / 'ANALYSIS_READY' / 'metadata' / 'recordings_4650.csv')
    tids = sorted(M.traj_id.unique())
    if a.only:
        tids = a.only.split(',')
    jobs = [(t, None) for t in tids]
    t0 = time.time()
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for k, (tid, st, dt) in enumerate(pool.imap_unordered(do_traj, jobs), 1):
                print(f'{k:3d}/{len(jobs)} {tid} {st} {dt:.0f}s  elapsed {time.time() - t0:.0f}s', flush=True)
    else:
        for k, j in enumerate(jobs, 1):
            tid, st, dt = do_traj(j)
            print(f'{k:3d}/{len(jobs)} {tid} {st} {dt:.0f}s', flush=True)
    if not a.only:
        parts = [pd.read_csv(OUT / f'{t}.csv') for t in tids]
        F = pd.concat(parts).merge(M, on=['rec_id', 'traj_id', 'depth_um', 'n_samples'], how='left')
        F.to_csv(A / 'tables' / 's01b_features_4650.csv', index=False, float_format='%.6g')
        print('wrote', len(F), 'rows')
