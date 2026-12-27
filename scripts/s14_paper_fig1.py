# =============================================================================
# nonExtensive-DBS :: s14_paper_fig1.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Figure 1 of the paper: record-selection flow (a), and the superstatistical decomposition shown on
one outside and one STN recording of the same trajectory (b-d).
The two example recordings are chosen automatically: same trajectory, no saturated samples, residual q
closest to the group medians. Counts in the flow diagram are computed from the tables, not typed.
Writes figures/paper_fig1.png/.pdf and logs/s14.log.
"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
from scipy import signal as sg
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01b_features_4650 import SIG, SOS, windows
from qstat import qstat_fit_q
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's14.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
FS = 24000
C = {'outside': '#7f7f7f', 'STN': '#1f5fa8', 'class2_ventral': '#d98b2b'}

F = pd.read_csv(A / 'tables' / 's01b_features_4650.csv')
S2 = pd.read_csv(A / 'tables' / 's02_analysis_table.csv')
B = pd.read_csv(A / 'tables' / 's06_bursts_4650.csv')
S12 = pd.read_csv(A / 'tables' / 's12_table_v2.csv')
m = S2.merge(B[['rec_id', 'n_events']], on='rec_id')
n_few = int((m.n_events < 10).sum()); n_cens = int(((m.n_events >= 10) & m.lT.isna()).sum())
cnt = dict(total=len(F), pts=F.patient.nunique(), hemi=(F.patient.astype(str) + F.side).nunique(), traj=F.traj_id.nunique(),
           short=int((F.n_samples < 240000).sum()), clip=int((F.n_clip_samples > 0).sum()),
           masked=int((F.masked_frac > 0.2).sum()), s1=len(S2), few=n_few, cens=n_cens, s3=len(S12))
g1 = S2.group.value_counts(); g3 = S12.group.value_counts()
P('flow counts:', cnt); P('step-1 groups:', g1.to_dict()); P('step-3/5 groups:', g3.to_dict())

# ---- choose example recordings ----
med = S2.groupby('group').qres.median()
cand = S2[(S2.n_clip_samples == 0) & S2.group.isin(['outside', 'STN'])].copy()
medP = S2.groupby('group').lP.median()
cand['dev'] = (cand.qres - cand.group.map(med)).abs() / S2.qres.std() + (cand.lP - cand.group.map(medP)).abs() / S2.lP.std()
best = None
for tid, g in cand.groupby('traj_id'):
    if set(g.group) >= {'outside', 'STN'}:
        o = g[g.group == 'outside'].nsmallest(1, 'dev'); s = g[g.group == 'STN'].nsmallest(1, 'dev')
        sc = o.dev.iloc[0] + s.dev.iloc[0]
        if best is None or sc < best[0]: best = (sc, tid, int(o.rec_id.iloc[0]), int(s.rec_id.iloc[0]))
_, tid, rid_o, rid_s = best
P('example trajectory', tid, 'outside rec', rid_o, 'STN rec', rid_s)
Z = np.load(SIG / f'{tid}.npz')
def get(rid):
    k = int(np.where(Z['rec_id'] == rid)[0][0]); x = Z['data'][k, :int(Z['n_samples'][k])].astype(float)
    return sg.sosfiltfilt(SOS['sp'], x), int(Z['depth_um'][k])
ex = {'outside': get(rid_o), 'STN': get(rid_s)}

fig = plt.figure(figsize=(12, 7.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1.15, 1, 1], hspace=.45, wspace=.32)

# ---- a: flow diagram ----
ax = fig.add_subplot(gs[:, 0]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_title('a  record selection', loc='left', fontsize=10)
boxes = [
    (0.88, f"Deposit (Ciecierski & Mandat, 2023)\n{cnt['total']} recordings, {cnt['pts']} patients,\n{cnt['hemi']} hemispheres, {cnt['traj']} trajectories"),
    (0.66, f"Trim zero padding ({cnt['short']} recordings)\nmask saturation ±250 µV, ±5 ms\n({cnt['clip']} recordings with any)"),
    (0.42, f"Superstatistical analysis (steps 1-2, 5)\nn = {cnt['s1']}: outside {g1['outside']}, STN {g1['STN']},\nclass 2 {g1['class2_ventral']}"),
    (0.14, f"Spike-train and model analysis (steps 3-5)\nn = {cnt['s3']}: outside {g3['outside']}, STN {g3['STN']},\nclass 2 {g3['class2_ventral']}"),
]
for y, t in boxes:
    ax.add_patch(FancyBboxPatch((0.04, y - 0.075), 0.92, 0.15, boxstyle='round,pad=0.01', fc='#f2f2f2', ec='k', lw=.7))
    ax.text(0.5, y, t, ha='center', va='center', fontsize=7.6)
for y0, y1 in [(0.805, 0.735), (0.585, 0.495), (0.345, 0.215)]:
    ax.annotate('', (0.5, y1), (0.5, y0), arrowprops=dict(arrowstyle='->', lw=.8))
ax.text(0.54, 0.54, f"excluded: >20% masked\n(n = {cnt['masked']})", fontsize=7, ha='left', va='center', color='#a03030')
ax.text(0.54, 0.28, f"excluded: <10 spikes\n(n = {cnt['few']}),\ncensored T (n = {cnt['cens']})",
        fontsize=7, ha='left', va='center', color='#a03030')

# ---- b: traces with local SD, common microvolt scale ----
ax = fig.add_subplot(gs[0, 1:]); seg = slice(2 * FS, int(2.6 * FS)); tt = np.arange(seg.stop - seg.start) / FS * 1000
amp = max(np.percentile(np.abs(x[seg]), 99.9) for x, _ in ex.values()); gap = 2.2 * amp; off = 0
for grp, (x, dep) in ex.items():
    y = x[seg]
    ax.plot(tt, np.clip(y, -amp, amp) + off, color=C[grp], lw=.4)
    w = 1200; n = y.size // w; sd = y[:n * w].reshape(n, w).std(1)
    ax.step(np.r_[np.arange(n) * w / FS * 1000, n * w / FS * 1000], np.r_[sd, sd[-1]] * 3 + off + amp * .55, where='post', color='k', lw=.9)
    ax.text(605, off, f"{'outside STN' if grp == 'outside' else 'STN'}\n(depth {dep / 1000:+.1f} mm)", fontsize=8, va='center', color=C[grp])
    off -= gap
ax.plot([0, 0], [off + gap * .45, off + gap * .45 + 50], 'k-', lw=1.5); ax.text(4, off + gap * .45 + 25, '50 µV', fontsize=7, va='center')
ax.set_xlim(-5, 680); ax.set_yticks([]); ax.set_xlabel('time (ms)')
ax.set_title('b  300–3000 Hz signal, common scale; black: SD in 50 ms windows (×3)', loc='left', fontsize=10)
for s_ in ['top', 'right', 'left']: ax.spines[s_].set_visible(False)

# ---- c, d: histograms ----
def hist(ax, z, col, lab):
    h, e = np.histogram(z, bins=np.linspace(-9, 9, 121), density=True); c = (e[1:] + e[:-1]) / 2
    ax.semilogy(c[h > 0], h[h > 0], '.', ms=2.5, color=col, label=lab)
xx = np.linspace(-9, 9, 400)
axc = fig.add_subplot(gs[1, 1]); axd = fig.add_subplot(gs[1, 2])
rng = np.random.default_rng(7)
for grp, (x, dep) in ex.items():
    zg = (x - x.mean()) / x.std(); qg = qstat_fit_q(zg)['q']
    y = windows(x, None, 1200); zr = ((y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)).ravel(); qr = qstat_fit_q(zr)['q']
    xs = rng.permutation(x); ys = windows(xs, None, 1200)
    zs = ((ys - ys.mean(1, keepdims=True)) / ys.std(1, keepdims=True)).ravel(); qs = qstat_fit_q(zs)['q']
    nm = 'outside' if grp == 'outside' else 'STN'
    hist(axc, zg, C[grp], f'{nm}: q = {qg:.2f}')
    hist(axd, zr, C[grp], f'{nm}: $q_{{res}}$ = {qr:.2f} (shuffled {qs:.2f})')
    P(f'{grp}: global q {qg:.3f}  residual q {qr:.3f}  shuffled residual q {qs:.3f}')
for ax, t in [(axc, 'c  whole record, standardised once'), (axd, 'd  standardised in each 50 ms window')]:
    ax.semilogy(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), 'k--', lw=.7, label='Gaussian')
    ax.set_ylim(1e-6, 1); ax.set_xlim(-9, 9); ax.set_xlabel('amplitude (SD units)'); ax.set_ylabel('probability density')
    ax.set_title(t, loc='left', fontsize=10); ax.legend(fontsize=6.5, frameon=False, loc='upper left', handletextpad=.2, borderaxespad=.1)
    ax.spines[['top', 'right']].set_visible(False)
fig.savefig(A / 'figures' / 'paper_fig1.png', dpi=300, bbox_inches='tight'); fig.savefig(A / 'figures' / 'paper_fig1.pdf', bbox_inches='tight')
P('done')
