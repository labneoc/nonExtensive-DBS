# =============================================================================
# nonExtensive-DBS :: s21a_extra_features.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Extra per-recording features for the robustness tests of T (s21b), same mask as s01b
(saturation and dropouts, +-5 ms):
  - aperiodic exponent: slope of log PSD vs log frequency (Welch, 0.5 s Hann segments over unmasked
    stretches) in 300-3000 Hz and in 30-300 Hz;
  - band-power ratios: log10 P(200-400)/P(500-3000) and log10 P(13-30)/P(500-3000) are formed in s21b
    from s01b columns;
  - multi-unit rate at thresholds -3.5, -4.5 and -5.5 sigma_MAD (1 ms dead time).
Writes tables/s21a_extra_features.csv.
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
from scipy import signal as sg
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s01b_features_4650 as F1
A = Path(__file__).resolve().parents[1]
FS = 24000.0
SOS = sg.butter(4, [300, 3000], 'bandpass', fs=FS, output='sos')
SOSB = sg.butter(4, [5, 5000], 'bandpass', fs=FS, output='sos')
NSEG = 12000

def psd_unmasked(x, u):
    """Welch PSD averaged over 0.5 s segments that contain no masked sample."""
    n = x.size // NSEG; P = []
    w = sg.get_window('hann', NSEG)
    for i in range(n):
        s = slice(i * NSEG, (i + 1) * NSEG)
        if u[s].all():
            f, p = sg.periodogram(x[s] - x[s].mean(), FS, window=w); P.append(p)
    return (f, np.mean(P, 0)) if P else (None, None)

def slope(f, p, lo, hi):
    k = (f >= lo) & (f <= hi)
    return np.polyfit(np.log10(f[k]), np.log10(p[k]), 1)[0]

def rate(sp, u, k):
    sig = np.median(np.abs(sp[u] - np.median(sp[u]))) / 0.6745; thr = -k * sig
    cr = np.where((sp[1:] < thr) & (sp[:-1] >= thr) & u[1:])[0]
    if cr.size:
        keep = [cr[0]]
        for c in cr[1:]:
            if c - keep[-1] > 24: keep.append(c)
        cr = np.array(keep)
    return cr.size / (u.sum() / FS)

def do_traj(tid):
    z = np.load(F1.SIG / f'{tid}.npz'); rows = []
    for i in range(z['rec_id'].size):
        x = z['data'][i, :int(z['n_samples'][i])].astype(np.float64)
        mask = F1.dilate((np.abs(x) >= F1.CLIP) | F1.flat_mask(x), F1.DIL); u = ~mask
        r = dict(rec_id=int(z['rec_id'][i]))
        bb = sg.sosfiltfilt(SOSB, x); f, p = psd_unmasked(bb, u)
        r['slope_300_3000'] = slope(f, p, 300, 3000) if f is not None else np.nan
        r['slope_30_300'] = slope(f, p, 30, 300) if f is not None else np.nan
        sp = sg.sosfiltfilt(SOS, x)
        for k in (3.5, 4.5, 5.5):
            r[f'mua_{k}'] = rate(sp, u, k) if u.sum() > FS else np.nan
        rows.append(r)
    return rows

if __name__ == '__main__':
    M = pd.read_csv(F1.ROOT / 'ANALYSIS_READY' / 'metadata' / 'recordings_4650.csv')
    out = []
    with Pool(8) as p:
        for k, rows in enumerate(p.imap_unordered(do_traj, sorted(M.traj_id.unique())), 1):
            out += rows
            if k % 50 == 0: print(k, flush=True)
    pd.DataFrame(out).sort_values('rec_id').to_csv(A / 'tables' / 's21a_extra_features.csv', index=False, float_format='%.6g')
    print('done', len(out))
