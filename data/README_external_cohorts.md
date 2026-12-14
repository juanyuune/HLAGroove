# External cohorts

None of the external cohort files is stored in this repository. The stability set and the five influenza scans are files of the public MUNIS data deposit (Mendeley Data, doi: 10.17632/5w2zg5jn27.1, CC BY 4.0 as stated on the deposit page; folder `Datasets`): `stability_test.csv`, `flu_a02_test.csv`, `flu_a11_a_test.csv`, `flu_a11_b_test.csv`, `flu_a24_a_test.csv` and `flu_a24_b_test.csv`. The SHA-256 checksums of the copies used here are identical to those listed on the deposit page (checked 11 Dec 2026):

| File | SHA-256 |
|---|---|
| `flu_a02_test.csv` | `fe2de53dad2d0514ca39ddbdbd04486c347a6d5bc4a643ea0a06db404264693c` |
| `flu_a11_a_test.csv` | `165ad7c8272cd325257f2d82f90a0bf11134722219b122fb42eaf9b761441d9b` |
| `flu_a11_b_test.csv` | `38083b5842bb182b6301e226f2a3b48dca1e6edc239ffe5afd4bb37adac2fbb5` |
| `flu_a24_a_test.csv` | `d03f66c1268f22592b60e9d37cf2a52b16656b50a3e85f34695268a6538c33a7` |
| `flu_a24_b_test.csv` | `75af28682699547b32b237b77c56a9f8ae73d2a014fa5883946917bc7e32f1c8` |
| `stability_test.csv` | `1c69b849647f7b20cece6cd49385c99f949e890e352e63f94079fcefadb04c60` |

The files are not redistributed here. The MUNIS paper describes the influenza files as five immunopeptidomic datasets of influenza A and B viruses for HLA-A*02:01, HLA-A*11:01 and HLA-A*24:02; the five files hold 473 labelled ligands over all peptide lengths (8-15), while the paper states 524 presented peptides for the five datasets, a difference we did not resolve.

| Set | Rows used | How to reproduce |
|---|---|---|
| Influenza A, HLA-A*11:01, set a (Table 8) | 40,109 windows, 158 ligands | `code/verify_influenza.py --data-dir ...` |
| Peptide-HLA stability assay (Table 7) | 370 complexes, 188 positives (8-11-mers, label > 0.5) | `code/verify_stability.py --data-dir ...` |
| Four further influenza scans (Table 7): HLA-A*02:01 (`flu_a02_test.csv`, influenza B), HLA-A*24:02 (`flu_a24_a_test.csv`, influenza A; `flu_a24_b_test.csv`, influenza B), HLA-A*11:01 set b (`flu_a11_b_test.csv`, influenza B) | 34,915 / 31,960 / 38,112 / 38,780 windows of 8-14 residues; 72 / 58 / 54 / 114 ligands | see below |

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

The output of step 4 is `results/external_cohort_summary.csv`; the audit of step 1 is `results/external_cohort_audit.csv`. The window counts above and in Table 1 are those of the audit (after the length filter). Table 7 counts the windows that carry a score from all three predictors: `scripts/summarize_external_cohorts.py` drops rows without a reference-tool score, and windows with a non-standard residue are left unscored by the reference tools (step 3). The two counts differ by 77 windows in three of the four scans (34,915 vs 34,838; 38,112 vs 38,035; 38,780 vs 38,703); the counts of non-standard residues in these files were not tabulated for this release. The bootstrap resamples windows within each label (2,000 resamples, seed 1); windows from one protein are not independent, so the intervals may be too narrow.

Virus assignment of the four further scans: `flu_a24_a` and the first HLA-A*11:01 scan (set a) share one set of viral proteins and match an influenza A nucleoprotein sequence; `flu_a02`, `flu_a24_b` and `flu_a11_b` share another set (identical 5-residue sequence content) that includes the influenza B matrix protein 2 (BM2). The protein accessions were not mapped to strains.
