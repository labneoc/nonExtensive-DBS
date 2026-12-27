# =============================================================================
# nonExtensive-DBS :: organize_signals.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
r"""organize_signals.py — splits raw_all.npz (Ciecierski & Mandat deposit) into one file per trajectory.

Usage (Anaconda Prompt, from C:\PROJECT_TSALLIS_DBS\ANALYSIS_READY):
    python scripts\organize_signals.py

Reads   : ..\RAW DATA\raw_data\raw_all.npz   (never modified)
          metadata\recordings_4650.csv       (row k of the csv, sorted by rec_id, = row k of the npz)
Writes  : signals\by_trajectory\<traj_id>.npz  (276 files)
          metadata\recording_qc_4650.csv     (light per-recording QC)
          metadata\manifest_signals.csv       (sha256 of every file written)
Needs   : Python 3, numpy, pandas. Reads the npz as a stream, row by row, so it uses < 1 GB of RAM.

Each trajectory file holds:
    data       float32 [n_recordings, 240000]  microvolts, zero-padded to 240000 as in the deposit
    n_samples  int32   [n]   true length of each recording (samples beyond it are padding)
    depth_um   int32   [n]   depth from planned target, negative = dorsal
    cls        int8    [n]   0 outside STN, 1 STN, 2 class2_ventral (undocumented, below STN exit)
    rec_id     int32   [n]   row index in raw_all.npz / raw_all.feather
Rows are ordered by depth (dorsal to ventral).
"""
import argparse, hashlib, os, sys, zipfile
import numpy as np, pandas as pd

def stream_rows(npz_path):
    zf = zipfile.ZipFile(npz_path)
    f = zf.open('data.npy')
    ver = np.lib.format.read_magic(f)
    shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if ver == (1, 0)
                             else np.lib.format.read_array_header_2_0(f))
    if fortran: raise SystemExit('unexpected Fortran order')
    nbytes = shape[1] * dtype.itemsize
    for k in range(shape[0]):
        buf = f.read(nbytes)
        if len(buf) != nbytes: raise SystemExit('truncated at row %d' % k)
        yield k, np.frombuffer(buf, dtype=dtype).astype(np.float32)
    zf.close()

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default=os.path.join(here, '..', 'RAW DATA', 'raw_data', 'raw_all.npz'))
    ap.add_argument('--meta', default=os.path.join(here, 'metadata', 'recordings_4650.csv'))
    ap.add_argument('--out', default=here)
    a = ap.parse_args()
    M = pd.read_csv(a.meta).sort_values('rec_id').reset_index(drop=True)
    outdir = os.path.join(a.out, 'signals', 'by_trajectory'); os.makedirs(outdir, exist_ok=True)
    need = M.groupby('traj_id').size().to_dict()
    buf = {}; qc = []; written = []
    for k, x in stream_rows(a.npz):
        r = M.iloc[k]
        n = int(r.n_samples); s = x[:n].astype(np.float64)
        if np.any(x[n:] != 0): print('warning: non-zero padding in rec_id', r.rec_id)
        c = np.abs(s) >= 249.5
        qc.append(dict(rec_id=int(r.rec_id), mean_uv=s.mean(), sd_uv=s.std(),
                       mad_sigma_uv=np.median(np.abs(s - np.median(s))) / 0.6745, max_abs_uv=np.abs(s).max(),
                       n_clipped_samples=int(c.sum()), clip_events=int((np.diff(np.r_[0, c.astype(int)]) == 1).sum()),
                       row_sum_check=float(x.sum(dtype=np.float64))))
        t = r.traj_id
        buf.setdefault(t, []).append((int(r.depth_um), x, n, int(r['class']), int(r.rec_id)))
        if len(buf[t]) == need[t]:
            rows = sorted(buf.pop(t), key=lambda z: z[0])
            p = os.path.join(outdir, t + '.npz')
            np.savez_compressed(p, data=np.stack([z[1] for z in rows]),
                                depth_um=np.array([z[0] for z in rows], np.int32),
                                n_samples=np.array([z[2] for z in rows], np.int32),
                                cls=np.array([z[3] for z in rows], np.int8),
                                rec_id=np.array([z[4] for z in rows], np.int32))
            written.append(p)
            print('%3d/%d  %s' % (len(written), len(need), t), flush=True)
    if buf: raise SystemExit('incomplete trajectories: %s' % list(buf))
    md = os.path.join(a.out, 'metadata'); os.makedirs(md, exist_ok=True)
    pd.DataFrame(qc).to_csv(os.path.join(md, 'recording_qc_%d.csv' % len(M)), index=False)
    pd.DataFrame(dict(file=[os.path.relpath(p, a.out) for p in written],
                      sha256=[sha256(p) for p in written])).to_csv(os.path.join(md, 'manifest_signals.csv'), index=False)
    print('done: %d trajectory files' % len(written))

if __name__ == '__main__':
    main()
