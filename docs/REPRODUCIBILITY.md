# Reproducibility notes

Details for readers who want to rerun individual tables. The main instructions are in the [README](../README.md).

## File-by-file list


| Path | Content |
|---|---|
| `code/hlagroove_mcnn_v5_model.py` | Model definition |
| `code/reproduce_hlagroove_mcnn_v5_2.py` | Evaluation of the five fold checkpoints, and training |
| `code/smoke_test.py` | 10-second check: parameter count, forward pass, checkpoint loading (also run by `.github/workflows/smoke.yml`) |
| `code/homology_audit.py` | Reproduces the homology audit (identity, shared 7-mers, identical flanks; Table S1) |
| `scripts/check_external_overlap.py` | Counts peptide-allele pairs, peptides and source proteins shared by the stability set and the first influenza A scan with the training pool (no training or scoring) |
| `code/verify_influenza.py` | Scores the influenza A set with the shipped checkpoint (Table 8, HLAGroove row) |
| `code/verify_stability.py` | Scores the stability-assay set (Table 7, HLAGroove row) |
| `code/retrain_low_memory.py` | Retraining with lower memory use, a `--seed` option and switches for the Table 4 module ablations (`--kernels`, `--no-se`, `--no-contact`, `--no-flank-gate`) |
| `code/verify_external_cohort.py`, `code/score_external_hlagroove.py` | Score external cohort CSVs (columns mhc, pep, label; optional left, right) with the shipped checkpoint; the second writes one score per row |
| `scripts/prepare_external_cohorts.py`, `scripts/summarize_external_cohorts.py`, `scripts/inspect_cohort_files.py` | Audit and prepare the influenza A and B scans (length filter, duplicates, overlap with the training pool); summarise AUROC and AUPRC with bootstrap intervals and paired differences; print the layout of a candidate cohort file |
| `code/anchor_only_baseline.py` | Refits the anchor-only baseline (P2 and P-omega log-odds per allele) and prints its Standard and Anchor-matched AUROC |
| `code/imgt_10286_groove34.csv` | 34-residue groove sequences of 10,284 IPD-IMGT/HLA class I alleles (the file name keeps an earlier count); extracted from IPD-IMGT/HLA, release not recorded, see `NOTICE.md` |
| `scripts/run_mixmhcpred3.py`, `scripts/run_netmhcpan42.py`, `scripts/score_external_reference_tools.py` | Run MixMHCpred 3.0 and NetMHCpan-4.2 on the benchmark, the influenza A scan and the stability set (the tools are not included) |
| `scripts/summarize_runs.py`, `scripts/summarize_scan.py` | Summarise the logs of the ablation runs (mean and standard deviation over seeds) and of the kernel-width scan |
| `scripts/evaluate_reference_scores.py`, `scripts/make_reference_rerun_table.py` | Three-tier evaluation of a tool's scores with the manuscript protocol, and the comparison of Table S14 |
| `weights/weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt` | Five fold models (list of state dictionaries) |
| `results/` | Every table of the manuscript as CSV (`Table1`–`Table8`, `TableS1`–`TableS14`) and `All_Tables.xlsx` |
| `notebooks/` | Notebook that builds the model, prints its parameter count and shows result tables; it does not retrain |


## Scripts for the other tables

`python code/smoke_test.py` runs without data. `python code/homology_audit.py --data-dir ...` reproduces 152 ligands at identity >= 0.75, 75 sharing a 7-mer, 201 pairs (25 ligands) with an identical flank pair, and a purged subset of 98,439 pairs and 3,126 ligands (94.41%). `python code/verify_influenza.py --data-dir ...` reproduces the influenza A HLAGroove row of Table 8.

`python code/verify_stability.py --data-dir ...` reproduces the stability-assay HLAGroove row of Table 7 (8-11-mers, label > 0.5: 370 complexes, 188 positives). A retraining with seed 42 (`code/retrain_low_memory.py`; the original `--mode train` needs more than 8 GB of RAM) gave all six tier AUROCs within 0.002 of the shipped checkpoint (`results/retrain_seed42_check_output.txt`).


## Reproducibility status

Rerun for this release with the scripts in this repository:
- Three-tier evaluation of the shipped checkpoints (Tables 2 and S8), homology audit (S1), anchor-only baseline, influenza A and stability-assay rows of HLAGroove (Tables 8 and 7).
- Module ablation with five new seeds (`scripts/run_ablations.sh`; Table S12, logs in `results/ablation_rerun_logs/`). CUDA kernels are not fully deterministic, so a rerun can differ in the third decimal.
- Kernel-width scan (`scripts/run_kernel_scan.sh`; Table S11), input and loss variants (`scripts/run_input_loss_variants.sh`; Table S10).
- Logit blend with MUNIS (`code/hybrid_check.py`; Table S4, 'Hybrid'): blend weight 0.55, anchor-matched AUROC 0.8998 on the panel and 0.8910 over 24 alleles, equal to the values in Table S4.
- Reference tools (Table S14; scores in `results/reference_tool_scores/`, versions in `results/reference_tool_versions.txt`): MixMHCpred 3.0 reproduces every reported value; NetMHCpan-4.2 (version 4.2f) agrees in AUROC to within 0.0012 on the benchmark and 0.0001 on influenza A, and is 0.0105 higher on the 370-complex stability set. Its MCC with a threshold chosen on the training pool is 0.02-0.04 higher than the reported MCC, so the original threshold rule for that tool is not the one used here.
- Four further influenza scans (one influenza A, three influenza B; Table 7; `results/external_cohort_summary.csv`, `results/external_cohort_audit.csv`): scored on 10 December 2026 with the shipped checkpoint (threshold 0.3848), MixMHCpred 3.0 (commit c29e4db) and NetMHCpan-4.2 (version 4.2e, a native x86-64 copy; Table S14 used 4.2f). The cohort files are not redistributed; `data/README_external_cohorts.md` lists the commands.
- Reference predictors and paired bootstrap (1,000 protein-clustered resamples, seed 42): recomputed outside the repository; identical on the six-allele panel and within 0.002 on all 24 alleles.
- Anchor-only baseline (`code/anchor_only_baseline.py`): agrees with the tables to four decimals on the Anchor-matched tier and within 0.0001 on the Standard tier.

Taken from the original analysis (the underlying files are not in this repository):
- The versions and run dates of the original NetMHCpan-4.2 and MixMHCpred 3.0 runs.
