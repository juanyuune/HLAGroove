#!/usr/bin/env bash
# Input variants of Table 4 (peptide only, full 365-residue chain) and loss variants of Table S4
# (allele-balanced, hard-negative weighted), five seeds each (20 trainings).
# The input variants use the network without SE, contact module and gate (734,355 parameters);
# the loss variants use the full model (846,845 parameters).
# The uniform-loss reference is runs/full_seed*.log of scripts/run_ablations.sh.
# Usage: bash scripts/run_input_loss_variants.sh /path/to/data_dir [seeds]      e.g.  ... data_ablation "42 100 200 300 400"
set -e
DATA=${1:?data dir}
SEEDS=${2:-"42 100 200 300 400"}
NAMES="peptide_only full_chain loss_allele loss_hard"
FINISHED_MARKER="Six-allele panel | Rare-anchor"   # last tier line a finished run prints

# Switches of each variant (see the header of code/retrain_low_memory.py)
declare -A SWITCHES
SWITCHES[peptide_only]="--input none --no-se --no-contact --no-flank-gate"
SWITCHES[full_chain]="--input full365 --no-se --no-contact --no-flank-gate"
SWITCHES[loss_allele]="--loss allele"
SWITCHES[loss_hard]="--loss hard"

mkdir -p runs2
for name in $NAMES; do
  for seed in $SEEDS; do
    out=runs2/${name}_seed${seed}
    # skip runs that finished earlier, so the script can be restarted
    [ -f "$out.log" ] && grep -q "$FINISHED_MARKER" "$out.log" && continue
    python code/retrain_low_memory.py --data-dir "$DATA" --seed "$seed" --output "$out.pt" ${SWITCHES[$name]} > "$out.log" 2>&1
    rm -f "$out.pt" "$out.pt.partial" "$out.pt.te.npy"
  done
done
python scripts/summarize_runs.py runs2
