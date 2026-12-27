# =============================================================================
# nonExtensive-DBS :: s03_null_ceiling.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Gaussian null ceiling for q_res (50 ms local z-scoring) and q_glob at the sample sizes of the deposit,
with the same estimator, for white Gaussian noise and for Gaussian noise passed through the 300-3000 Hz filter.
Writes ANALYSIS/tables/s03_null_ceiling.csv"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy import signal as sg
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qstat import qstat_fit_q
FS = 24000.0
sos = sg.butter(4, [300, 3000], 'bandpass', fs=FS, output='sos')
rng = np.random.default_rng(7)
rows = []
for N in (125000, 180000, 240000):
    for kind in ('white', 'filtered'):
        for r in range(200):
            x = rng.standard_normal(N)
            if kind == 'filtered':
                x = sg.sosfiltfilt(sos, x)
            w = int(0.05 * FS); y = x[:N // w * w].reshape(-1, w)
            z = ((y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)).ravel()
            rows.append(dict(N=N, kind=kind, q_glob=qstat_fit_q(x)['q'], q_res50=qstat_fit_q(z)['q']))
R = pd.DataFrame(rows)
S = R.groupby(['N', 'kind']).agg(q_glob_med=('q_glob', 'median'), q_glob_p95=('q_glob', lambda s: s.quantile(.95)),
                                  q_res50_med=('q_res50', 'median'), q_res50_p95=('q_res50', lambda s: s.quantile(.95)))
print(S)
S.to_csv(Path(__file__).resolve().parents[1] / 'tables' / 's03_null_ceiling.csv')
