#!/usr/bin/env python3
"""Summarise external cohorts: AUROC and AUPRC with stratified bootstrap 95% intervals, and paired AUROC differences.
Inputs: <scores-dir>/<cohort>_hlagroove.csv (code/score_external_hlagroove.py) and, optionally, <ref-dir>/<cohort>_ref.csv from scripts/score_external_reference_tools.py
(columns mixmhc3_rank, nmp42_rank_el; a lower rank is better, so its negative is the score). Rows are merged on (mhc, pep) with the reference scores de-duplicated; the row count must not change (checked).
Prints one table (also written to --out as CSV), then the same table without test peptides that occur in the training pool of baselines_el.csv.
Bootstrap: 2,000 resamples, rows resampled within each label, seed 1.
Usage: python scripts/summarize_external_cohorts.py --scores-dir hlagroove_scores --ref-dir ref_scores --data-dir DIR --out external_summary.csv cohort1 cohort2 ...
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 1
REFERENCE_TOOLS = {"MixMHCpred 3.0": "mixmhc3_rank", "NetMHCpan-4.2": "nmp42_rank_el"}   # method name: rank column of the reference file


def parse_args():
    parser = argparse.ArgumentParser(description="Bootstrap summary of the external cohorts.")
    parser.add_argument("--scores-dir", required=True)
    parser.add_argument("--ref-dir")
    parser.add_argument("--data-dir", help="Directory with baselines_el.csv (for the rows without training-pool peptides).")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("cohorts", nargs="+")
    return parser.parse_args()


def standard_allele(name):
    """HLA-A*02:01 and HLA-A02:01 both become HLA-A02:01."""
    return re.sub(r"^HLA-?([ABC])\*?(\d+):(\d+)$", r"HLA-\1\2:\3", str(name).strip())


def training_pairs(data_dir):
    """Set of (allele, peptide) pairs of the training pool (even source-protein parity)."""
    if not data_dir:
        return set()
    base = pd.read_csv(os.path.join(data_dir, "baselines_el.csv"))
    base["m"] = base["mhc"].map(standard_allele)
    base["pep"] = base["pep"].astype(str).str.upper()
    parity = base["prot"].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
    return {(row.m, row.pep) for row in base[parity == 0].itertuples()}


def bootstrap_aucs(y, scores, n_boot, rng):
    """AUROC of every method on n_boot resamples; rows are resampled within each label."""
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    aucs = {method: [] for method in scores}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for method, s in scores.items():
            aucs[method].append(roc_auc_score(y[idx], s[idx]))
    return {method: np.array(v) for method, v in aucs.items()}


def load_cohort(name, args):
    """Cohort scores (plus reference scores, if given); returns the table and the method -> score column map."""
    cohort = pd.read_csv(os.path.join(args.scores_dir, name + "_hlagroove.csv"))
    cohort["m"] = cohort["mhc"].map(standard_allele)
    cohort["pep"] = cohort["pep"].astype(str).str.upper()
    n_rows = len(cohort)
    columns = {"HLAGroove": "hlagroove_score"}
    if args.ref_dir:
        ref = pd.read_csv(os.path.join(args.ref_dir, name + "_ref.csv"))
        ref["m"] = ref["mhc"].map(standard_allele)
        ref["pep"] = ref["pep"].astype(str).str.upper()
        present = [c for c in REFERENCE_TOOLS.values() if c in ref]
        ref = ref[["m", "pep"] + present].drop_duplicates(["m", "pep"])
        cohort = cohort.merge(ref, on=["m", "pep"], how="left")
        assert len(cohort) == n_rows
        for method, rank_column in REFERENCE_TOOLS.items():
            if rank_column in present:
                cohort[method] = -cohort[rank_column]
                columns[method] = method
    return cohort, columns


def summarise(name, set_name, table, columns, n_boot, rng):
    """One result row per method for one set of rows."""
    table = table.dropna(subset=list(columns.values())).reset_index(drop=True)
    y = table["label"].astype(int).values
    scores = {method: table[column].values for method, column in columns.items()}
    boot = bootstrap_aucs(y, scores, n_boot, rng)
    rows = []
    for method, s in scores.items():
        lo, hi = np.percentile(boot[method], [2.5, 97.5])
        row = dict(cohort=name, rows=set_name, n=len(table), ligands=int(y.sum()), method=method,
                   AUROC=roc_auc_score(y, s), AUROC_lo=lo, AUROC_hi=hi, AUPRC=average_precision_score(y, s))
        if method != "HLAGroove":
            delta = boot["HLAGroove"] - boot[method]
            row.update(diff_vs_HLAGroove=roc_auc_score(y, scores["HLAGroove"]) - roc_auc_score(y, s),
                       diff_lo=np.percentile(delta, 2.5), diff_hi=np.percentile(delta, 97.5))
        rows.append(row)
    return rows


def main():
    args = parse_args()
    pool = training_pairs(args.data_dir)
    rng = np.random.default_rng(SEED)
    results = []
    for name in args.cohorts:
        cohort, columns = load_cohort(name, args)
        cohort["in_train"] = [(m, p) in pool for m, p in zip(cohort.m, cohort.pep)]
        for set_name, table in (("all", cohort), ("without training-pool peptides", cohort[~cohort.in_train])):
            results.extend(summarise(name, set_name, table, columns, args.n_boot, rng))
    out = pd.DataFrame(results)
    out.to_csv(args.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
