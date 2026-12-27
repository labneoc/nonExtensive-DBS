# =============================================================================
# nonExtensive-DBS :: s19_dropout_recheck.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Signal dropouts (runs of identical samples lasting >= 1 ms) were not masked in s01b and s06.
For every recording that contains one (flat_frac > 0 in s17), recompute the s01b features and the s06
spike-train statistics with the dropouts added to the saturation mask (same +-5 ms dilation), using the
unchanged s01b/s06 code. Writes tables/s19_dropout_recheck.csv (new values, suffix _new) and logs/s19.log.
"""
import sys, zlib, numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s01b_features_4650 as F1
import s06_bursts as F6
A = Path(__file__).resolve().parents[1]

def flat_mask(x):
    same = np.r_[False, np.diff(x) == 0]
    e = np.flatnonzero(np.diff(np.r_[0, same.astype(np.int8), 0]))
    f = np.zeros(x.size, bool)
    for s0, s1 in zip(e[::2], e[1::2]):
        if s1 - s0 >= 24:
            f[max(s0 - 1, 0):s1] = True
    return f

def do_traj(args):
    tid, rids = args
    z = np.load(F1.SIG / f'{tid}.npz'); rows = []
    rng = np.random.default_rng(zlib.crc32(tid.encode()))
    o1, o6 = F1.dilate, F6.dilate
    for i in range(z['rec_id'].size):
        rid = int(z['rec_id'][i])
        if rid not in rids:
            continue
        x = z['data'][i, :int(z['n_samples'][i])].astype(np.float64); fl = flat_mask(x)
        F1.dilate = lambda m, k: o1(m | fl, k); F6.dilate = lambda m, k: o6(m | fl, k)
        try:
            r = dict(rec_id=rid, flat_frac=fl.mean())
            r.update(F1.one_recording(x, rng, False))
            mask = F6.dilate(np.abs(x) >= 249.5, F6.DIL); u = ~mask
            sp = F6.sg.sosfiltfilt(F6.SOS, x); t, amp, sig = F6.detect(sp, u)
            r['n_events'] = t.size; r.update(F6.train_stats(t, u))
        finally:
            F1.dilate, F6.dilate = o1, o6
        rows.append(r)
    return rows

if __name__ == '__main__':
    B = pd.read_csv(A / 'tables' / 's17_bcs_4650.csv')
    M = pd.read_csv(A / 'tables' / 's02_analysis_table.csv')[['rec_id', 'traj_id']]
    aff = M[M.rec_id.isin(B.rec_id[B.flat_frac > 0])]
    jobs = [(t, set(g.rec_id)) for t, g in aff.groupby('traj_id')]
    out = []
    with Pool(8) as p:
        for rows in p.imap_unordered(do_traj, jobs):
            out += rows
    pd.DataFrame(out).sort_values('rec_id').to_csv(A / 'tables' / 's19_dropout_recheck.csv', index=False, float_format='%.6g')
    print('recomputed', len(out))
