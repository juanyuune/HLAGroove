# External cohorts

None of the external cohort files is stored in this repository. The stability set and the first influenza A scan (set a, HLA-A*11:01) come from the public MUNIS data deposit (Mendeley Data, doi: 10.17632/5w2zg5jn27.1, CC BY 4.0 as stated on the deposit page); this was inferred from the matching file formats and the MUNIS score file for the same windows and was not checked against the deposit file by file. The source and licence of the four further influenza A scan files are not documented and must be confirmed by the authors before they are redistributed.

| Set | Rows used | How to reproduce |
|---|---|---|
| Influenza A, HLA-A*11:01, set a (Table 7) | 40,109 windows, 158 ligands | `code/verify_influenza.py --data-dir ...` |
| Peptide-HLA thermal stability (Table 6) | 370 complexes, 188 positives (8-11-mers, label > 0.5) | `code/verify_stability.py --data-dir ...` |
| Influenza A scans: HLA-A*02:01 (`flu_a02_test.csv`), HLA-A*24:02 (`flu_a24_a_test.csv`, `flu_a24_b_test.csv`), HLA-A*11:01 set b (`flu_a11_b_test.csv`) (Table 6) | 34,915 / 31,960 / 38,112 / 38,780 windows of 8-14 residues; 72 / 58 / 54 / 114 ligands | see below |

Columns of the scan files: `mhc, pep, prot, left, right, label, immunogenic`; `label` = 1 marks a ligand (the `immunogenic` column is not used).

```bash
# 1. audit and prepare (length 8-14; counts, duplicates, overlap with the training pool)
python scripts/prepare_external_cohorts.py --data-dir DIR_WITH_baselines_el.csv --out external_cohorts flu_a02_test.csv flu_a24_a_test.csv flu_a24_b_test.csv flu_a11_b_test.csv
# 2. HLAGroove scores (threshold written to hlagroove_scores/threshold.txt; expected 0.3848)
python code/score_external_hlagroove.py --data-dir DIR_WITH_baselines_el.csv --out-dir hlagroove_scores external_cohorts/*.csv
# 3. reference tools (not included; windows with a non-standard residue stay unscored)
python scripts/score_external_reference_tools.py --csv external_cohorts/flu_a02_test.csv --min-len 8 --max-len 14 --mixmhc-dir mixmhc --nmhome NMHOME --platform-dir NMHOME/Linux_x86_64 --out ref_scores/flu_a02_test_ref.csv   # repeat per cohort
# 4. summary with bootstrap intervals
python scripts/summarize_external_cohorts.py --scores-dir hlagroove_scores --ref-dir ref_scores --data-dir DIR_WITH_baselines_el.csv --out external_summary.csv flu_a02_test flu_a24_a_test flu_a24_b_test flu_a11_b_test
```

The output of step 4 is `results/external_cohort_summary.csv`; the audit of step 1 is `results/external_cohort_audit.csv`. The bootstrap resamples windows within each label (2,000 resamples, seed 1); windows from one protein are not independent, so the intervals may be too narrow.
