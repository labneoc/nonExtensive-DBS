# =============================================================================
# nonExtensive-DBS :: s22_spike_surrogate_T.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Per-recording Poisson reference for T, built from the recording's own spikes.

Why per recording: T depends on spike rate, waveform and amplitude and on the background, and these
vary widely between recordings; a reference built from each recording's own data needs no model of them.

For each recording (300-3000 Hz, saturation and dropout mask as in s01b/s06):
  - spikes are detected as in s06 (-4.5 sigma_MAD, 1 ms dead time); each detected event is cut as a
    2 ms snippet (0.5 ms before to 1.5 ms after the threshold crossing);
  - background r: the signal with every snippet window replaced by Gaussian noise of SD sigma_MAD;
  - surrogate P (Poisson, stationary background): a phase-randomised copy of r (same spectrum, no
    variance fluctuation) into which the same snippets are written at uniformly random unmasked times;
  - surrogate B (Poisson spike times, real background): r itself with the snippets written at random times.
T is measured on the recording and on both surrogates with the same estimator and mask.
T_obs/T_P measures all temporal structure beyond Poisson-timed spikes of the recording's own rate and
waveforms; T_obs/T_B isolates the part due to the timing of the detected spikes; T_B/T_P the part due
to fluctuations of the background (sub-threshold activity).
Validation: the same procedure on simulated homogeneous Poisson shot noise must give T_P close to T.
Writes tables/s22_spike_surrogate.csv and tables/s22_validation.csv.
"""
import os, sys, time, zlib, numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
from scipy import signal as sg
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01b_features_4650 import kappa_T
from s06_bursts import detect, flat_mask, dilate
FS = 24000.0
ROOT = Path(os.environ.get("NEDBS_ROOT", r"C:\PROJECT_TSALLIS_DBS"))
A = Path(__file__).resolve().parents[1]
SIG = ROOT / 'ANALYSIS_READY' / 'signals' / 'by_trajectory'
SOS = sg.butter(4, [300, 3000], 'bandpass', fs=FS, output='sos')
DIL = int(0.005 * FS); PRE, POST = 12, 36


def surrogates(sp, mask, rng):
    """Return (T_obs, T_P, T_B, n_spikes, rate) for one band-passed signal and its mask (True = masked)."""
    u = ~mask if mask is not None else np.ones(sp.size, bool)
    t, amp, sig = detect(sp, u)
    t = t[(t - PRE >= 0) & (t + POST <= sp.size)]
    T_obs, f_obs, _ = kappa_T(sp, mask)
    out = dict(T_obs=T_obs, f_obs=f_obs, n_spk=t.size, rate=t.size / (u.sum() / FS), sig=sig)
    if t.size < 10:
        return out
    snip = np.stack([sp[c - PRE:c + POST] for c in t])
    win = np.zeros(sp.size, bool)
    for c in t:
        win[c - PRE:c + POST] = True
    r = sp.copy(); r[win] = sig * rng.standard_normal(win.sum())
    if mask is not None:
        r[mask] = sig * rng.standard_normal(mask.sum())
    # admissible start positions: the whole 2 ms window unmasked
    ok = u.copy()
    if mask is not None:
        ok = np.convolve(mask.astype(np.int8), np.ones(PRE + POST, np.int8), 'full')[PRE + POST - 1:] == 0
    pos = np.flatnonzero(ok[:sp.size - (PRE + POST)])

    def place(bg):
        y = bg.copy()
        st = np.sort(rng.choice(pos, t.size, replace=True))
        for s0, w in zip(st, snip[rng.permutation(t.size)]):
            y[s0:s0 + PRE + POST] = w
        return y
    X = np.fft.rfft(r); ph = rng.uniform(0, 2 * np.pi, X.size); ph[0] = 0
    if r.size % 2 == 0:
        ph[-1] = 0
    g = np.fft.irfft(np.abs(X) * np.exp(1j * ph), r.size)
    out['T_P'], out['f_P'], _ = kappa_T(place(g), mask)
    out['T_B'], out['f_B'], _ = kappa_T(place(r), mask)
    return out


def do_traj(tid):
    z = np.load(SIG / f'{tid}.npz'); rows = []
    rng = np.random.default_rng(zlib.crc32(tid.encode()))
    for i in range(z['rec_id'].size):
        n = int(z['n_samples'][i]); x = z['data'][i, :n].astype(np.float64)
        mask = dilate((np.abs(x) >= 249.5) | flat_mask(x), DIL)
        sp = sg.sosfiltfilt(SOS, x)
        r = dict(rec_id=int(z['rec_id'][i])); r.update(surrogates(sp, mask if mask.any() else None, rng))
        rows.append(r)
    return rows


def validate(args):
    """Simulated homogeneous Poisson shot noise (Gaussian background, biphasic spikes with lognormal amplitudes at Poisson times): T of the simulation vs T_P."""
    lam, Amp, rep = args
    rng = np.random.default_rng([int(lam * 10), int(Amp * 10), rep, 11]); N = 240000
    tt = np.arange(-12, 36) / FS * 1000
    W = -np.exp(-0.5 * (tt / 0.12) ** 2) + 0.35 * np.exp(-0.5 * ((tt - 0.45) / 0.25) ** 2); W /= np.abs(W).max()
    tk = rng.integers(0, N, rng.poisson(lam * N / FS)); a = Amp * np.exp(0.4 * rng.standard_normal(tk.size))
    s = np.zeros(N + 48); np.add.at(s, tk + 12, a)
    sp = sg.sosfiltfilt(SOS, rng.standard_normal(N + 48) + np.convolve(s, W, 'same'))[24:N + 24]
    o = surrogates(sp, None, rng); o.update(lam_true=lam, A=Amp, rep=rep)
    return o


if __name__ == '__main__':
    t0 = time.time()
    vjobs = [(l, a, r) for l in (3, 10, 30, 100) for a in (3, 5, 8, 16) for r in range(3)]
    with Pool(8) as p:
        V = pd.DataFrame(p.map(validate, vjobs))
    V.to_csv(A / 'tables' / 's22_validation.csv', index=False, float_format='%.5g')
    ok = V[(V.f_obs == 'ok') & (V.f_P == 'ok')]
    print(f'validation on simulated Poisson shot noise: n={len(ok)}; median log10(T_sim/T_P) = '
          f'{np.log10(ok.T_obs / ok.T_P).median():+.3f} [IQR {np.log10(ok.T_obs / ok.T_P).quantile(.25):+.3f}, '
          f'{np.log10(ok.T_obs / ok.T_P).quantile(.75):+.3f}]  ({time.time() - t0:.0f}s)', flush=True)
    M = pd.read_csv(ROOT / 'ANALYSIS_READY' / 'metadata' / 'recordings_4650.csv')
    tids = sorted(M.traj_id.unique()); out = []
    with Pool(8) as p:
        for k, rows in enumerate(p.imap_unordered(do_traj, tids), 1):
            out += rows
            if k % 25 == 0:
                print(k, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(out).sort_values('rec_id').to_csv(A / 'tables' / 's22_spike_surrogate.csv', index=False, float_format='%.6g')
    print('done', len(out), f'{time.time() - t0:.0f}s')
