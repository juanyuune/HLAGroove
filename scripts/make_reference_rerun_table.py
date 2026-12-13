#!/usr/bin/env python3
"""Build results/TableS14_Reference_Tool_Rerun.csv: reported versus recomputed AUROC, AUPRC and MCC of NetMHCpan-4.2 and MixMHCpred 3.0.
Inputs: the evaluation CSVs written by evaluate_reference_scores.py (--out) for each tool, the external-cohort score files from
score_external_reference_tools.py, and the reported tables in results/.
MixMHCpred 3.0 is scored by -%Rank, NetMHCpan-4.2 by -%Rank_EL.
"""
import argparse

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

TIERS = ("Standard", "Anchor-matched", "Rare-anchor")
STABLE_ABOVE = 0.5          # a stability complex is stable when its label exceeds this
TOOL_LABELS = {"NetMHCpan-4.2": "NetMHCpan-4.2 (4.2f)", "MixMHCpred 3.0": "MixMHCpred 3.0"}


def parse_args():
    parser = argparse.ArgumentParser(description="Reported versus recomputed metrics of the reference tools (Table S14).")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--mm-eval", required=True)
    parser.add_argument("--nmp-eval", required=True)
    parser.add_argument("--mm-flu", required=True)
    parser.add_argument("--nmp-flu", required=True)
    parser.add_argument("--mm-stab", required=True)
    parser.add_argument("--nmp-stab", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def tier_rows(tool, evaluation, reported_tables):
    """Reported versus recomputed metrics for each panel and tier."""
    rows = []
    for panel, reported_table in reported_tables:
        for tier in TIERS:
            reported = reported_table[(reported_table.Model == tool) & (reported_table.Tier == tier)].iloc[0]
            rerun = evaluation[(evaluation.Panel == panel) & (evaluation.Tier == tier)].iloc[0]
            rows.append([tool, panel, tier, reported.AUROC, rerun.AUROC, reported.AUPRC, rerun.AUPRC, reported["MCC"], rerun["MCC"]])
    return rows


def main():
    args = parse_args()
    results = args.results_dir
    table2 = pd.read_csv(f"{results}/Table2_Three_Tiers_Panel.csv")
    table_s8 = pd.read_csv(f"{results}/TableS8_All24_Tiers.csv")
    table7 = pd.read_csv(f"{results}/Table7_External_Cohorts.csv")
    table8 = pd.read_csv(f"{results}/Table8_Influenza_A.csv")
    reported_tables = (("Six-allele panel", table2), ("All 24 alleles", table_s8))
    # tool: (evaluation CSV, influenza scores, stability scores, rank column)
    tools = {
        "NetMHCpan-4.2": (args.nmp_eval, args.nmp_flu, args.nmp_stab, "nmp42_rank_el"),
        "MixMHCpred 3.0": (args.mm_eval, args.mm_flu, args.mm_stab, "mixmhc3_rank"),
    }

    rows = []
    for tool, (eval_file, flu_file, stab_file, column) in tools.items():
        rows.extend(tier_rows(tool, pd.read_csv(eval_file), reported_tables))

        flu = pd.read_csv(flu_file)
        reported = table8[(table8.Model == tool) & (table8.Tier == "Standard")].iloc[0]
        rows.append([tool, "Influenza A (HLA-A*11:01)", "Standard", reported.AUROC, round(roc_auc_score(flu.label, -flu[column]), 4),
                     reported.AUPRC, round(average_precision_score(flu.label, -flu[column]), 4), reported["MCC"], None])

        stab = pd.read_csv(stab_file)
        y = (stab.label > STABLE_ABOVE).astype(int)
        reported = table7[(table7.Model == tool) & table7.Cohort.str.startswith("pMHC_Stab")].iloc[0]
        rows.append([tool, "Peptide-HLA stability (17 alleles)", "-", reported.AUROC, round(roc_auc_score(y, -stab[column]), 4),
                     reported.AUPRC, round(average_precision_score(y, -stab[column]), 4), reported["MCC"], None])

    out = pd.DataFrame(rows, columns=["Tool", "Set", "Tier", "AUROC reported", "AUROC rerun", "AUPRC reported", "AUPRC rerun",
                                      "MCC reported", "MCC rerun"])
    out["Tool"] = out["Tool"].replace(TOOL_LABELS)
    out.to_csv(args.out, index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
