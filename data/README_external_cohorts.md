# External cohorts

| Set | In this repository | How to reproduce |
|---|---|---|
| Influenza A (HLA-A*11:01) | no (public MUNIS files) | `code/verify_influenza.py --data-dir ...` |
| Thermal stability (370 complexes, 188 positives) | no | `code/verify_stability.py --data-dir ...` (8-11-mers, label > 0.5) |
| NCI CEDAR neoantigens (1,649 pairs, 1,264 positives, 56 alleles) | **no** | The filtered cohort file used for Table 6 was not available when this release was checked. Put it in a CSV with columns `mhc, pep, label` (optional `left, right`) and run `code/verify_cedar_or_external.py --data-dir ... --cohort-file cedar.csv`. Expected: AUROC 0.8116, AUPRC 0.9329, sensitivity 0.731, specificity 0.7429, MCC 0.4131, and 0.5065 on the 37 alleles absent from training. Until this is done, the CEDAR rows of Table 6 are taken from the evaluation package. |

`code/hybrid_check.py` also needs `munis_el.csv` (the MUNIS scores of every benchmark pair, from the MUNIS study data); it is not included in this repository.

`scripts/inspect_cohort_files.py` prints the columns, label values, allele counts and peptide lengths of candidate cohort CSV files (read-only); run it before defining a new external cohort.
