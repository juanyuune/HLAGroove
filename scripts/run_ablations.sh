#!/usr/bin/env bash
# Runs the six network variants of Tables 4 and S12 that differ only in the network
# (the last is the full model), five seeds each (30 trainings).
# Each training takes about 70 min on 2 CPU cores; on a GPU it is much faster (check that torch sees the GPU).
# Usage: bash scripts/run_ablations.sh /path/to/data_dir   (data_dir holds baselines_el.csv and common_hla_sequence.csv)
set -e
DATA=${1:?data dir}
SEEDS="42 100 200 300 400"
NAMES="k135_se k2-32_se k2-32_nose k4-24_contact k2-32_contact full"
FINISHED_MARKER="Six-allele panel | Rare-anchor"   # last tier line a finished run prints

# Switches of each variant (see the header of code/retrain_low_memory.py)
declare -A SWITCHES
SWITCHES[k135_se]="--kernels 1,3,5 --no-contact --no-flank-gate"
SWITCHES[k2-32_se]="--no-contact --no-flank-gate"
SWITCHES[k2-32_nose]="--no-se --no-contact --no-flank-gate"
SWITCHES[k4-24_contact]="--kernels 4,8,16,24 --no-flank-gate"
SWITCHES[k2-32_contact]="--no-flank-gate"
SWITCHES[full]=""

mkdir -p runs
for name in $NAMES; do
  for seed in $SEEDS; do
    out=runs/${name}_seed${seed}
    # skip runs that finished earlier, so the script can be restarted
    [ -f "$out.log" ] && grep -q "$FINISHED_MARKER" "$out.log" && continue
    python code/retrain_low_memory.py --data-dir "$DATA" --seed "$seed" --output "$out.pt" ${SWITCHES[$name]} > "$out.log" 2>&1
    rm -f "$out.pt.partial" "$out.pt.te.npy"
  done
done
python scripts/summarize_runs.py runs
