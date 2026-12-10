#!/usr/bin/env python3
"""Summarise external cohorts: AUROC and AUPRC with stratified bootstrap 95% intervals, and paired AUROC differences.

Inputs: <scores-dir>/<cohort>_hlagroove.csv (from code/score_external_hlagroove.py) and, optionally, <ref-dir>/<cohort>_ref.csv from
scripts/score_external_reference_tools.py (columns mixmhc3_rank, nmp42_rank_el; lower rank = better, so the negative is used as the score).
Rows are merged on (mhc, pep) with the reference scores de-duplicated, so the row count must not change (checked).
Prints one table (also written to --out as CSV) and the same table without test peptides that occur in the training pool of baselines_el.csv.
Bootstrap: 2,000 resamples, rows resampled within each label, seed 1.
Usage: python scripts/summarize_external_cohorts.py --scores-dir hlagroove_scores --ref-dir ref_scores --data-dir <dir with baselines_el.csv> --out external_summary.csv cohort1 cohort2 ...
"""
import argparse, os, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument('--scores-dir', required=True); ap.add_argument('--ref-dir'); ap.add_argument('--data-dir'); ap.add_argument('--out', required=True)
ap.add_argument('--n-boot', type=int, default=2000); ap.add_argument('cohorts', nargs='+')
a = ap.parse_args()
std = lambda s: re.sub(r'^HLA-?([ABC])\*?(\d+):(\d+)$', r'HLA-\1\2:\3', str(s).strip())
tp = {}
if a.data_dir:
    b = pd.read_csv(os.path.join(a.data_dir, 'baselines_el.csv')); b['m'] = b['mhc'].map(std); b['pep'] = b['pep'].astype(str).str.upper()
    par = b['prot'].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
    tp = {(r.m, r.pep) for r in b[par == 0].itertuples()}
rng = np.random.default_rng(1); out = []

def boot(y, S, idx):
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]; res = {k: [] for k in S}
    for _ in range(a.n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for k, s in S.items(): res[k].append(roc_auc_score(y[i], s[i]))
    return {k: np.array(v) for k, v in res.items()}

for name in a.cohorts:
    d = pd.read_csv(os.path.join(a.scores_dir, name + '_hlagroove.csv')); d['m'] = d['mhc'].map(std); d['pep'] = d['pep'].astype(str).str.upper()
    n0 = len(d); cols = {'HLAGroove': 'hlagroove_score'}
    if a.ref_dir:
        r = pd.read_csv(os.path.join(a.ref_dir, name + '_ref.csv')); r['m'] = r['mhc'].map(std); r['pep'] = r['pep'].astype(str).str.upper()
        keep = [c for c in ('mixmhc3_rank', 'nmp42_rank_el') if c in r]
        r = r[['m', 'pep'] + keep].drop_duplicates(['m', 'pep']); d = d.merge(r, on=['m', 'pep'], how='left'); assert len(d) == n0
        if 'mixmhc3_rank' in keep: d['MixMHCpred 3.0'] = -d['mixmhc3_rank']; cols['MixMHCpred 3.0'] = 'MixMHCpred 3.0'
        if 'nmp42_rank_el' in keep: d['NetMHCpan-4.2'] = -d['nmp42_rank_el']; cols['NetMHCpan-4.2'] = 'NetMHCpan-4.2'
    d['in_train'] = [(m, p) in tp for m, p in zip(d.m, d.pep)]
    for setname, dd in (('all', d), ('without training-pool peptides', d[~d.in_train])):
        dd = dd.dropna(subset=list(cols.values())).reset_index(drop=True); y = dd['label'].astype(int).values
        S = {k: dd[c].values for k, c in cols.items()}; B = boot(y, S, None)
        for k, s in S.items():
            lo, hi = np.percentile(B[k], [2.5, 97.5])
            row = dict(cohort=name, rows=setname, n=len(dd), ligands=int(y.sum()), method=k, AUROC=roc_auc_score(y, s), AUROC_lo=lo, AUROC_hi=hi, AUPRC=average_precision_score(y, s))
            if k != 'HLAGroove':
                dlt = B['HLAGroove'] - B[k]; row.update(diff_vs_HLAGroove=roc_auc_score(y, S['HLAGroove']) - roc_auc_score(y, s), diff_lo=np.percentile(dlt, 2.5), diff_hi=np.percentile(dlt, 97.5))
            out.append(row)
o = pd.DataFrame(out); o.to_csv(a.out, index=False)
print(o.round(4).to_string(index=False))
