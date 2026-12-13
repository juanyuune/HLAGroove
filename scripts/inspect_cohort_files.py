#!/usr/bin/env python3
"""Print the layout of candidate external-cohort CSV files, so that a cohort definition can be written from facts.
Usage: python scripts/inspect_cohort_files.py hiv_test.csv elispot_test.csv flu_a02_test.csv ...
Per file: shape, columns, first 3 rows, number of alleles (column mhc), peptide-length counts, and the distinct values (up to 12)
of every column whose name contains label, frequency, response, spot, immunogen or class. Nothing is modified or written.
"""
import os
import sys

import pandas as pd

KEYWORDS = ("label", "frequency", "response", "spot", "immunogen", "class")


def describe(path):
    print("=" * 70)
    print(os.path.basename(path))
    data = pd.read_csv(path)
    print("shape", data.shape)
    print("columns", list(data.columns))
    print(data.head(3).to_string())
    if "mhc" in data:
        print("alleles", data["mhc"].nunique(), data["mhc"].value_counts().head(8).to_dict())
    if "pep" in data:
        duplicates = int(data.duplicated(["mhc", "pep"]).sum()) if "mhc" in data else "n/a"
        print("lengths", data["pep"].astype(str).str.len().value_counts().sort_index().to_dict(), "duplicate (mhc,pep):", duplicates)
    for column in data.columns:
        if any(k in column.lower() for k in KEYWORDS):
            values = data[column].dropna()
            print(f"[{column}] dtype {data[column].dtype} n_unique {values.nunique()} min {values.min()} max {values.max()} values",
                  sorted(values.unique())[:12])


def main():
    for path in sys.argv[1:]:
        describe(path)


if __name__ == "__main__":
    main()
