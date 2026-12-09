# HLAGroove-MCNN

Code, checkpoints and result tables for **HLAGroove-MCNN: a groove-sequence convolutional network for HLA class I antigen presentation, evaluated with anchor-matched decoys**.

Authors: Juan Peter Timothy Yuune, Van The Le, Dinh-Quy Nguyen, Duc-Loc Nguyen, Yu-Yen Ou (corresponding author: yien@saturn.yzu.edu.tw), Yuan Ze University, Taiwan.

The model reads a peptide and the 34 contact residues of the HLA groove as one 52 × 48 tensor, applies multi-window convolutions, and adds a gate for the five flanking residues on each side of the peptide (HLAGroove-MCNN+Gate, 846,845 parameters, no protein language model).

## Repository layout

| Path | Content |
|---|---|
| `code/hlagroove_mcnn_v5_model.py` | Model definition |
| `code/reproduce_hlagroove_mcnn_v5_2.py` | Evaluation of the five fold checkpoints, and training |
| `code/smoke_test.py` | 10-second check: parameter count, forward pass, checkpoint loading (also run by `.github/workflows/smoke.yml`) |
| `code/homology_audit.py` | Reproduces the homology audit (identity, shared 7-mers, identical flanks; Table S1) |
| `code/verify_influenza.py` | Scores the influenza A set with the shipped checkpoint (Table 7, HLAGroove row) |
| `code/verify_stability.py` | Scores the thermal-stability set (Table 6, HLAGroove row) |
| `code/retrain_low_memory.py` | Retraining with lower memory use, a `--seed` option and switches for the Table 4 module ablations (`--kernels`, `--no-se`, `--no-contact`, `--no-flank-gate`) |
| `code/verify_cedar_or_external.py` | Scores any external cohort CSV (columns mhc, pep, label; optional left, right) with the shipped checkpoint; for the CEDAR set once the file is available |
| `code/anchor_only_baseline.py` | Refits the anchor-only baseline (P2 and P-omega log-odds per allele) and prints its Standard and Anchor-matched AUROC |
| `code/imgt_10286_groove34.csv` | 34-residue groove sequences of 10,284 IPD-IMGT/HLA class I alleles (the file name keeps an earlier count); extracted from IPD-IMGT/HLA, release not recorded, see `NOTICE.md` |
| `weights/weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt` | Five fold models (list of state dictionaries) |
| `results/` | Every table of the manuscript as CSV (`Table1`–`Table7`, `TableS1`–`TableS13`) and `All_Tables.xlsx` |
| `notebooks/` | Notebook that builds the model, prints its parameter count and shows result tables; it does not retrain |

## Requirements

Python 3 with PyTorch, NumPy, pandas and scikit-learn (`requirements.txt`, unpinned). Versions of the original training runs were not recorded. The evaluation was checked with Python 3.13.18, PyTorch 2.15.0 (CPU), NumPy 2.5.3, pandas 3.0.5 and scikit-learn 1.9.1.

## Data

The benchmark is the public MUNIS 24-allele MS-EL set (Mendeley Data, doi: 10.17632/5w2zg5jn27.1). It is **not included** here. The script expects a directory with `baselines_el.csv` (peptide, allele, label, source protein, flanks, `no_overlap` and the reference-tool scores) and optionally `common_hla_sequence.csv`; check the file names against the Mendeley record before use. The dataset is published under CC BY 4.0 (checked on the Mendeley record); credit the original authors if you redistribute any part of it.

## Usage

```
python code/reproduce_hlagroove_mcnn_v5_2.py --data-dir /path/to/data --mode eval
python code/reproduce_hlagroove_mcnn_v5_2.py --data-dir /path/to/data --mode train
```

`eval` loads the checkpoints, sets the threshold on out-of-fold training scores and prints sensitivity, specificity, accuracy, MCC, AUROC and AUPRC for the standard, anchor-matched and rare-anchor tiers, on the six-allele panel and on all 24 alleles. Its output for the shipped checkpoint agrees with the HLAGroove-MCNN+Gate rows of `results/Table2_Three_Tiers_Panel.csv` and `results/TableS8_All24_Tiers.csv` (see `results/reproduction_check_eval_output.txt`; a CPU run takes about five minutes).

`train` trains five protein-disjoint folds with seed 42 and unweighted binary cross-entropy and saves to `--output` (default `weights_retrained_5fold.pt`; the shipped checkpoint is never overwritten). Training was **not** re-run for this release.

`python code/smoke_test.py` runs without data. `python code/homology_audit.py --data-dir ...` reproduces 152 ligands at identity >= 0.75, 75 sharing a 7-mer, 201 pairs (25 ligands) with an identical flank pair, and a purged subset of 98,439 pairs and 3,126 ligands (94.41%). `python code/verify_influenza.py --data-dir ...` reproduces the influenza A HLAGroove row of Table 7.

`python code/verify_stability.py --data-dir ...` reproduces the thermal-stability HLAGroove row of Table 6 (8-11-mers, label > 0.5: 370 complexes, 188 positives). A retraining with seed 42 (`code/retrain_low_memory.py`; the original `--mode train` needs more than 8 GB of RAM) gave all six tier AUROCs within 0.002 of the shipped checkpoint (`results/retrain_seed42_check_output.txt`).

### What was recomputed and what comes from the original analysis

Provided as tables from the original analysis by the authors, and not regenerated by the scripts in this repository: non-anchor controls, bootstrap intervals, the reference predictors, the reference-tool rows and the CEDAR set of Table 6, the corpus-scaling analysis and the larger-model hybrid on influenza A. Those tables in `results/` come from the original analysis. For this release the following were repeated:

- **Reference predictors and paired bootstrap.** Tier and control AUROCs and the paired bootstrap (1,000 protein-clustered resamples, seed 42) were recomputed outside the repository and agree with the tables (bootstrap: identical on the six-allele panel, within 0.002 on all 24 alleles).
- **Network variants (Table 4).** The six variants were retrained with five new seeds on a GPU (`results/TableS12_Ablation_Rerun_5seed.csv`, logs in `results/ablation_rerun_logs/`). Means are within 0.003 AUROC of the original five-seed table, with the same ordering.
- **Kernel-width scan (Table 5).** The 22 non-contact configurations were trained once more with `scripts/run_kernel_scan.sh` (`results/TableS11_Kernel_Scan_Rerun.csv`, logs in `results/kernel_scan_logs/`). The ordering is the same; all-24 anchor-matched AUROC is 0.0007-0.0049 lower than Table 5.
- **Input and loss variants.** The peptide-only and full-chain inputs and the allele-balanced and hard-negative losses were trained with five seeds with `scripts/run_input_loss_variants.sh` (`results/TableS10_Input_and_Loss_Rerun.csv`, logs in `results/input_loss_rerun_logs/`). The order matches Table 4; loss weighting changes the AUROC by about 0.001.
- **Hybrid with MUNIS (Table S3).** The logit blend was recomputed by `code/hybrid_check.py` from the shipped checkpoints and the MUNIS scores in `munis_el.csv` (blend weight 0.55; anchor-matched AUROC 0.8998 on the panel and 0.8910 over 24 alleles, equal to Table S3; `results/hybrid_check_output.txt`).
- **Anchor-only baseline.** Refitted by `code/anchor_only_baseline.py`; it agrees with the tables to four decimals on the Anchor-matched tier and within 0.0001 on the Standard tier.

## Results not regenerated by the repository scripts

The experiments below were carried out in the original analysis, and their results are given in the tables of `results/`. Where we repeated an experiment for this release it is stated above. For reference:

1. `bash scripts/run_ablations.sh /path/to/data` trains the six network variants with seeds 42, 100, 200, 300 and 400 (30 trainings) and prints mean and standard deviation. It was run end to end on one GPU for this release; the logs are in `results/ablation_rerun_logs/`. CUDA kernels are not fully deterministic, so a rerun can differ in the third decimal.
2. The CEDAR cohort (original analysis; the cohort file is not in this repository): see `data/README_external_cohorts.md`.
3. The scores of NetMHCpan-4.2 and MixMHCpred 3.0 come from the evaluation package; their versions and run dates are not recorded in the package.

## Licence and citation

Code is released under the MIT licence (`LICENSE`). The result tables, logs and trained weights are released under CC BY 4.0. Third-party data and tools, and the status of the IPD-IMGT/HLA extract, are described in `NOTICE.md`. A machine-readable citation is in `CITATION.cff`; the full reference will be added when the manuscript is published.
