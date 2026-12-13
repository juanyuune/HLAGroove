#!/usr/bin/env python3
"""Audit and prepare the single-allele influenza A and B scan files as external presentation cohorts.
Input files (columns mhc, pep, left, right, label, ...) are the public MUNIS influenza files; the rule is the one of Table 7: peptide length 8-14.
Per file it prints and saves: rows, ligands, duplicate (mhc, pep) rows, pairs carrying both labels, and the peptides that also occur in the training
pool for the same allele (pool = even source-protein parity of baselines_el.csv). Writes OUT/<name>.csv (mhc, pep, left, right, label) and OUT/cohort_audit.csv.
Rows are kept as they are (no deduplication): duplicates differ in flanks, and the scoring scripts handle repeated (mhc, pep) rows by exact merging.
Usage: python scripts/prepare_external_cohorts.py --data-dir <MUNIS dir with baselines_el.csv> --out external_cohorts flu_a02_test.csv flu_a24_a_test.csv ...
"""
import argparse
import os
import re

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Audit and prepare external influenza cohorts.")
    parser.add_argument("--data-dir", required=True, help="MUNIS directory with baselines_el.csv.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-len", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=14)
    parser.add_argument("files", nargs="+")
    return parser.parse_args()


def standard_allele(name):
    """HLA-A*02:01 and HLA-A02:01 both become HLA-A02:01."""
    return re.sub(r"^HLA-?([ABC])\*?(\d+):(\d+)$", r"HLA-\1\2:\3", str(name).strip())


def training_peptides(data_dir):
    """Allele -> set of peptides of the training pool (even source-protein parity)."""
    base = pd.read_csv(os.path.join(data_dir, "baselines_el.csv"))
    base["mhc_std"] = base["mhc"].map(standard_allele)
    base["pep"] = base["pep"].astype(str).str.strip().str.upper()
    parity = base["prot"].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
    return base[parity == 0].groupby("mhc_std")["pep"].apply(set).to_dict()


def prepare_file(path, args, pool):
    """Write the cleaned cohort and return its audit row."""
    name = os.path.splitext(os.path.basename(path))[0]
    cohort = pd.read_csv(path)
    cohort["pep"] = cohort["pep"].astype(str).str.strip().str.upper()
    cohort["mhc_std"] = cohort["mhc"].map(standard_allele)
    rows_in_file = len(cohort)
    cohort = cohort[cohort.pep.str.len().between(args.min_len, args.max_len)].reset_index(drop=True)
    for col in ("left", "right"):
        if col not in cohort:
            cohort[col] = ""
    labels_per_pair = cohort.groupby(["mhc_std", "pep"])["label"].nunique()
    unique_pairs = cohort.drop_duplicates(["mhc_std", "pep"])
    in_pool = int(sum(row.pep in pool.get(row.mhc_std, ()) for row in unique_pairs.itertuples()))
    cohort[["mhc", "pep", "left", "right", "label"]].to_csv(os.path.join(args.out, name + ".csv"), index=False)
    return dict(
        file=name,
        alleles=";".join(sorted(cohort.mhc_std.unique())),
        rows_in_file=rows_in_file,
        rows_kept=len(cohort),
        ligands=int(cohort.label.sum()),
        duplicate_mhc_pep_rows=int(cohort.duplicated(["mhc_std", "pep"]).sum()),
        pairs_with_both_labels=int((labels_per_pair > 1).sum()),
        unique_pairs=int(len(labels_per_pair)),
        unique_pairs_also_in_training_pool=in_pool,
        allele_in_training_pool=bool(all(m in pool for m in cohort.mhc_std.unique())),
    )


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    pool = training_peptides(args.data_dir)
    audit = pd.DataFrame([prepare_file(path, args, pool) for path in args.files])
    audit.to_csv(os.path.join(args.out, "cohort_audit.csv"), index=False)
    print(audit.T.to_string())


if __name__ == "__main__":
    main()
