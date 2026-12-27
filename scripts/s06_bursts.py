# =============================================================================
# nonExtensive-DBS :: s06_bursts.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 3a. Spike-train and burst statistics per recording (all 4650).

Same preprocessing as s01b (300-3000 Hz, saturation and dropout mask +-5 ms). Events = negative crossings of
-4.5 sigma_MAD with 1 ms dead time (multi-unit). Per recording:
  rate, CV and LV (local variation, Shinomoto 2003) of ISIs, burst fraction (spikes in runs of >=3 with
  ISI <= 10 ms), burst rate and mean burst duration, Fano factor of counts in 10/50/200 ms bins,
  spike peak amplitude / sigma (median), count-autocorrelation 1/e time (1 ms bins).
Writes ANALYSIS/tables/s06_bursts_4650.csv
"""
import sys, zlib, time, numpy as np, pandas as pd
import os
from pathlib import Path
from scipy import signal as sg
FS = 24000.0
ROOT = Path(os.environ.get("NEDBS_ROOT", r"C:\PROJECT_TSALLIS_DBS"))  # folder holding ANALYSIS_READY/
A = Path(__file__).resolve().parents[1]  # this repository
SIG = ROOT / 'ANALYSIS_READY' / 'signals' / 'by_trajectory'
SOS = sg.butter(4, [300, 3000], 'bandpass', fs=FS, output='sos')
DIL = int(0.005 * FS)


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
    return np.convolve(m.astype(np.int8), np.ones(2 * k + 1, np.int8), 'same') > 0


def detect(sp, u, k=4.5):
    sig = np.median(np.abs(sp[u] - np.median(sp[u]))) / 0.6745
    thr = -k * sig
    cr = np.where((sp[1:] < thr) & (sp[:-1] >= thr) & u[1:])[0]
    keep = []
    for c in cr:
        if not keep or c - keep[-1] > 24:
            keep.append(c)
    t = np.array(keep, int)
    amp = np.array([-sp[c:c + 24].min() for c in t]) / sig if t.size else np.array([])
    return t, amp, sig


def train_stats(t, u):
    r = {}
    dur = u.sum() / FS
    r['rate'] = t.size / dur
    r['amp_med_sigma'] = np.nan
    if t.size < 10:
        return r
    isi = np.diff(t) / FS
    # discard ISIs that span masked samples
    ok = np.array([u[a:b].all() for a, b in zip(t[:-1], t[1:])])
    isi = isi[ok]
    if isi.size < 5:
        return r
    r['cv_isi'] = isi.std() / isi.mean()
    i1, i2 = isi[:-1], isi[1:]
    r['lv'] = 3 * np.mean(((i1 - i2) / (i1 + i2)) ** 2)
    # bursts: runs of >=3 spikes with consecutive ISI <= 10 ms
    short = np.diff(t) / FS <= 0.010
    nb = 0; nsp = 0; durs = []
    j = 0
    while j < short.size:
        if short[j]:
            k = j
            while k < short.size and short[k]:
                k += 1
            n = k - j + 1
            if n >= 3:
                nb += 1; nsp += n; durs.append((t[k] - t[j]) / FS * 1000)
            j = k
        else:
            j += 1
    r['burst_frac'] = nsp / t.size
    r['burst_rate'] = nb / (u.sum() / FS)
    r['burst_dur_ms'] = np.mean(durs) if durs else np.nan
    for b in (10, 50, 200):
        w = int(b / 1000 * FS); nw = u.size // w
        okw = u[:nw * w].reshape(nw, w).all(1)
        c = np.bincount(t[t < nw * w] // w, minlength=nw)[okw]
        r[f'fano{b}'] = c.var() / c.mean() if c.mean() > 0 else np.nan
    # count ACF 1/e time (1 ms bins), masked bins excluded via weights
    w = 24; nb_ = u.size // w
    c = np.bincount(t[t < nb_ * w] // w, minlength=nb_).astype(float)
    wt = u[:nb_ * w].reshape(nb_, w).all(1).astype(float)
    mu = (c * wt).sum() / wt.sum(); cd = (c - mu) * wt
    nfft = 1 << int(np.ceil(np.log2(2 * nb_)))
    num = np.fft.irfft(np.abs(np.fft.rfft(cd, nfft)) ** 2, nfft)[:301]
    den = np.fft.irfft(np.abs(np.fft.rfft(wt, nfft)) ** 2, nfft)[:301]
    acf = num / np.maximum(den, 1); acf /= acf[0]
    # excess correlation beyond 2 ms (dead time), integrated up to 100 ms = burst/rate-fluctuation persistence
    r['count_acf_int_2_100ms'] = float(acf[2:101].sum())
    r['count_acf_5ms'] = float(acf[5])
    return r


def do_traj(tid):
    z = np.load(SIG / f'{tid}.npz'); rows = []
    for i in range(z['rec_id'].size):
        n = int(z['n_samples'][i]); x = z['data'][i, :n].astype(np.float64)
        mask = dilate((np.abs(x) >= 249.5) | flat_mask(x), DIL); u = ~mask
        sp = sg.sosfiltfilt(SOS, x)
        t, amp, sig = detect(sp, u)
        r = dict(rec_id=int(z['rec_id'][i]), n_events=t.size)
        r.update(train_stats(t, u))
        r['amp_med_sigma'] = float(np.median(amp)) if amp.size else np.nan
        r['amp_p90_sigma'] = float(np.percentile(amp, 90)) if amp.size else np.nan
        rows.append(r)
    return rows


if __name__ == '__main__':
    M = pd.read_csv(ROOT / 'ANALYSIS_READY' / 'metadata' / 'recordings_4650.csv')
    tids = sorted(M.traj_id.unique())
    from multiprocessing import Pool
    t0 = time.time(); out = []
    with Pool(8) as p:
        for k, rows in enumerate(p.imap_unordered(do_traj, tids), 1):
            out += rows
            if k % 25 == 0:
                print(k, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(out).sort_values('rec_id').to_csv(A / 'tables' / 's06_bursts_4650.csv',
                                                   index=False, float_format='%.6g')
    print('done', len(out))
