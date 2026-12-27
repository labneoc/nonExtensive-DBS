# =============================================================================
# nonExtensive-DBS :: s11_model_library.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Step 4a. Library of an intermittent (two-state) shot-noise model, run through the data pipeline.

Version 2 (--v2): the ON state also raises the variance of the background multi-unit hash by a factor c
(c^2 in power), i.e. a two-level superstatistical background plus gated large spikes; r_off in [0, 1].

Generative model (units: background sigma before filtering = 1):
  - local population alternates ON / OFF episodes, exponential durations, mean tau_on and tau_off;
    duty = tau_on / (tau_on + tau_off)
  - during ON, spikes at Poisson rate lam_on; during OFF, at lam_on * r_off (r_off in [0, 0.2])
  - spike amplitude a ~ lognormal(median A, sd(log) 0.4), biphasic 1.2 ms template
  - Gaussian background; 10 s, 24 kHz; 300-3000 Hz filter; same detection and estimators as the data.
Circuit reading: lam_on = firing rate of the near units while active, tau_on = episode duration,
duty = fraction of time active, A = spike size relative to background (distance / number of near units).
Priors (log-uniform unless stated): lam_on 3-400 Hz, tau_on 3-1000 ms, duty 0.03-1 (uniform on log),
r_off 0-0.2 (uniform), A 1.5-30.
Writes tables/s11_library.csv
"""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
from scipy import signal as sg
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01b_features_4650 import kappa_T, q_resid
from s06_bursts import detect, train_stats
from qstat import qstat_fit_q
FS = 24000.0; N = 240000
SOS = sg.butter(4, [300, 3000], 'bandpass', fs=FS, output='sos')
tt = np.arange(-12, 36) / FS * 1000
W = -np.exp(-0.5 * (tt / 0.12) ** 2) + 0.35 * np.exp(-0.5 * ((tt - 0.45) / 0.25) ** 2)
W /= np.abs(W).max()


def simulate(p, rng):
    lam_on, tau_on, duty, r_off, A = p[:5]
    c = p[5] if len(p) > 5 else 1.0
    tau_off = tau_on * (1 - duty) / duty if duty < 0.999 else 0.0
    # on/off state sequence (ms resolution)
    state = np.zeros(N, bool); t = 0; on = rng.random() < duty
    while t < N:
        d = rng.exponential(tau_on if on else max(tau_off, 1e-3)) / 1000 * FS
        d = max(int(d), 1)
        if on:
            state[t:t + d] = True
        t += d; on = not on if tau_off > 0 else True
    rate = np.where(state, lam_on, lam_on * r_off) / FS
    spk = np.where(rng.random(N) < rate)[0]
    a = A * np.exp(0.4 * rng.standard_normal(spk.size))
    s = np.zeros(N + 48); np.add.at(s, spk + 12, a)
    bg = rng.standard_normal(N + 48)
    if c != 1.0:
        bg[24:N + 24] *= np.where(state, c, 1.0)
    x = bg + np.convolve(s, W, 'same')
    return sg.sosfiltfilt(SOS, x)[24:N + 24]


def features(x):
    u = np.ones(x.size, bool)
    t, amp, sig = detect(x, u)
    r = train_stats(t, u)
    r['amp_med_sigma'] = float(np.median(amp)) if amp.size else np.nan
    T, fl, _ = kappa_T(x, None)
    r['T_bcs'] = T; r['T_flag'] = fl
    r['qres50'] = q_resid(x, None, 0.05 * FS)[0]
    r['q_glob'] = qstat_fit_q(x)['q']
    return r


V2 = '--v2' in sys.argv


def one(seed):
    rng = np.random.default_rng(seed)
    if V2:
        p = (10 ** rng.uniform(np.log10(3), np.log10(400)), 10 ** rng.uniform(np.log10(3), np.log10(1000)),
             10 ** rng.uniform(np.log10(0.03), 0), rng.uniform(0, 1), 10 ** rng.uniform(np.log10(1.5), np.log10(30)),
             10 ** rng.uniform(0, np.log10(6)))
        r = dict(seed=seed, lam_on=p[0], tau_on=p[1], duty=p[2], r_off=p[3], A=p[4], c=p[5])
        try:
            r.update(features(simulate(p, rng)))
        except Exception as e:
            r['error'] = repr(e)
        return r
    p = (10 ** rng.uniform(np.log10(3), np.log10(400)), 10 ** rng.uniform(np.log10(3), np.log10(1000)),
         10 ** rng.uniform(np.log10(0.03), 0), rng.uniform(0, 0.2), 10 ** rng.uniform(np.log10(1.5), np.log10(30)))
    r = dict(seed=seed, lam_on=p[0], tau_on=p[1], duty=p[2], r_off=p[3], A=p[4])
    try:
        r.update(features(simulate(p, rng)))
    except Exception as e:
        r['error'] = repr(e)
    return r


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    name = 's11_library_v2.csv' if V2 else 's11_library.csv'
    from multiprocessing import Pool
    t0 = time.time(); out = []
    with Pool(8) as pool:
        for k, r in enumerate(pool.imap_unordered(one, range(100000, 100000 + n), chunksize=8), 1):
            out.append(r)
            if k % 250 == 0:
                print(k, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(out).sort_values('seed').to_csv(Path(__file__).resolve().parents[1] / 'tables' / name,
                                                  index=False, float_format='%.6g')
    print('done', len(out), f'{time.time() - t0:.0f}s')
