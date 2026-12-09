#!/usr/bin/env python3
"""Build results/TableS14_Reference_Tool_Rerun.csv: reported versus recomputed AUROC, AUPRC and MCC of NetMHCpan-4.2 and MixMHCpred 3.0.

Inputs: the evaluation CSVs written by evaluate_reference_scores.py (--out) for each tool, the external-cohort score files from
score_external_reference_tools.py, and the reported tables in results/. MixMHCpred 3.0 is scored by -%Rank, NetMHCpan-4.2 by -%Rank_EL.
"""
import argparse, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument('--results-dir', required=True)
ap.add_argument('--mm-eval', required=True); ap.add_argument('--nmp-eval', required=True)
ap.add_argument('--mm-flu', required=True); ap.add_argument('--nmp-flu', required=True)
ap.add_argument('--mm-stab', required=True); ap.add_argument('--nmp-stab', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args(); R = a.results_dir
t2 = pd.read_csv(f'{R}/Table2_Three_Tiers_Panel.csv'); s8 = pd.read_csv(f'{R}/TableS8_All24_Tiers.csv')
t6 = pd.read_csv(f'{R}/Table6_CEDAR_and_Stability.csv'); t7 = pd.read_csv(f'{R}/Table7_Influenza_A.csv')
tools = {'NetMHCpan-4.2': (a.nmp_eval, a.nmp_flu, a.nmp_stab, 'nmp42_rank_el'), 'MixMHCpred 3.0': (a.mm_eval, a.mm_flu, a.mm_stab, 'mixmhc3_rank')}
rows = []
for tool, (ev, flu, stab, col) in tools.items():
    e = pd.read_csv(ev)
    for panel, rep in (('Six-allele panel', t2), ('All 24 alleles', s8)):
        for tier in ('Standard', 'Anchor-matched', 'Rare-anchor'):
            r = rep[(rep.Model == tool) & (rep.Tier == tier)].iloc[0]; n = e[(e.Panel == panel) & (e.Tier == tier)].iloc[0]
            rows.append([tool, panel, tier, r.AUROC, n.AUROC, r.AUPRC, n.AUPRC, r['MCC'], n['MCC']])
    f = pd.read_csv(flu); r = t7[(t7.Model == tool) & (t7.Tier == 'Standard')].iloc[0]
    rows.append([tool, 'Influenza A (HLA-A*11:01)', 'Standard', r.AUROC, round(roc_auc_score(f.label, -f[col]), 4), r.AUPRC, round(average_precision_score(f.label, -f[col]), 4), r['MCC'], None])
    s = pd.read_csv(stab); y = (s.label > 0.5).astype(int); r = t6[(t6.Model == tool) & t6.Cohort.str.startswith('pMHC_Thermal')].iloc[0]
    rows.append([tool, 'Thermal stability (17 alleles)', '-', r.AUROC, round(roc_auc_score(y, -s[col]), 4), r.AUPRC, round(average_precision_score(y, -s[col]), 4), r['MCC'], None])
out = pd.DataFrame(rows, columns=['Tool', 'Set', 'Tier', 'AUROC reported', 'AUROC rerun', 'AUPRC reported', 'AUPRC rerun', 'MCC reported', 'MCC rerun'])
out['Tool'] = out['Tool'].replace({'NetMHCpan-4.2': 'NetMHCpan-4.2 (4.2f)', 'MixMHCpred 3.0': 'MixMHCpred 3.0'})
out.to_csv(a.out, index=False); print(out.to_string())
