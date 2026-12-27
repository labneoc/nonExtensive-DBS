# =============================================================================
# nonExtensive-DBS :: s23_size_vs_duration.py
# Author : Bruno Duarte Gomes (ORCID 0000-0002-3646-7847)
#          Laboratório de Neurofisiologia Eduardo Oswaldo Cruz,
#          Instituto de Ciências Biológicas, Universidade Federal do Pará,
#          Belém, Pará, Brazil
# Repository: https://github.com/labneoc/nonExtensive-DBS
# =============================================================================
"""Size versus duration of the variance fluctuations.

q_glob depends only on the marginal distribution; under superstatistics it is set by how widely the
local inverse variance beta ranges (variance of log beta), not by how long each level lasts (T).
This script checks, per recording, which of the two each index follows and which one locates the STN.
Reads tables/s02_analysis_table.csv and tables/s17_bcs_4650.csv. Writes logs/s23.log.
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
A = Path(__file__).resolve().parents[1]
log = open(A / 'logs' / 's23.log', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()
D = pd.read_csv(A / 'tables' / 's02_analysis_table.csv').merge(pd.read_csv(A / 'tables' / 's17_bcs_4650.csv'), on='rec_id')
D['q_glob'] = D.q_glob_sp_S1; D['q_res50'] = D.qres50_sp_S1
D = D.dropna(subset=['lT'])
P('recordings', len(D), D.group.value_counts().to_dict())
cols = {'q_glob': 'q_glob', 'q_res50': 'q_res (50 ms)', 'lT': 'log10 T', 'vlog_real_1T': 'var log beta at T (noise-corrected)',
        'vlog_real_4T': 'var log beta at 4T (noise-corrected)'}
P('\nmedian by group and STN-vs-outside AUC (recording level, direction-free):')
for c, lab in cols.items():
    s = D[D.group.isin(['STN', 'outside'])].dropna(subset=[c]); a = roc_auc_score(s.group == 'STN', s[c])
    P(f'  {lab:38s}', D.groupby('group')[c].median().round(3).to_dict(), f'AUC {max(a, 1 - a):.3f} ({"higher" if a > .5 else "lower"} in STN)')
P('\nSpearman correlations across recordings:')
for a, b in [('q_glob', 'vlog_real_1T'), ('q_glob', 'vlog_real_4T'), ('q_glob', 'lT'), ('q_res50', 'lT'),
             ('q_res50', 'vlog_real_1T'), ('vlog_real_1T', 'lT'), ('q_glob', 'q_res50')]:
    s = D.dropna(subset=[a, b]); P(f'  rho({a}, {b}) = {spearmanr(s[a], s[b])[0]:+.3f}  n={len(s)}')
P('done')
