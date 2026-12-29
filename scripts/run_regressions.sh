#!/usr/bin/env bash
# run_regressions.sh — rebuild the SST indices and rerun every regression experiment, one after another.
# No network training. Run on profx after any change to how the indices are computed:
#
#   conda activate arcticwatch
#   bash scripts/run_regressions.sh 2>&1 | tee $SLOWDOWN_DATA_ROOT/results/logs/regressions_$(date +%Y%m%d_%H%M).log
#
# A step that fails is reported and the next one still runs.
set -uo pipefail
cd "$(dirname "$0")/.."
: "${SLOWDOWN_DATA_ROOT:?set SLOWDOWN_DATA_ROOT first}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1          # show progress lines as they are printed
D=$SLOWDOWN_DATA_ROOT/cesm2le/slowdowns
LBL=$D/cesm2le_sie_slowdown_relative_SEP_w10_s1_group_1990-2100.nc          # window starts in the input year
LBL1=$D/cesm2le_sie_slowdown_relative_SEP_w10_s1_group_off1_1990-2100.nc    # window starts one year later

step() { echo; echo "######## $(date '+%H:%M')  $1"; shift; "$@" || echo "!!!!!!!! FAILED: $*"; }

# ---- the indices (model, then observed Niño 3.4 for both SST products) ----
if [ "${SKIP_INDICES:-0}" != 1 ]; then                 # SKIP_INDICES=1 goes straight to the regressions
step "indices, CESM2-LE"            python scripts/02_cesm2le_climate_indices.py --index nino34 ipo arctic_sst amo
step "indices, observed (ERSST)"    python scripts/02_ersst_climate_indices.py --index nino34
step "indices, observed (OISST)"    python scripts/02_ersst_climate_indices.py --index nino34 --product oisst
fi

# ---- experiments 6 and 10: table of logistic scores beside each finished network run ----
for T in rel_base rel_openwater rel_lag1 off1 off1_aux off1_pacific; do
  S=$SLOWDOWN_DATA_ROOT/results/tvt_splits/$T/cesm2le_sst_jja_slowdown_split0.nc
  read -r Y0 Y1 < <(python -c "import xarray as xr; a=xr.open_dataset('$S').attrs['target_years'].split('-'); print(a[0], a[1])")
  case $T in off1*) L=$LBL1 ;; *) L=$LBL ;; esac
  step "experiments 6 and 10: $T ($Y0-$Y1)" python scripts/07_baselines.py --labels-file "$L" --demean group \
       --start-year "$Y0" --end-year "$Y1" --cnn-tag "$T" --tag "$T" --no-fig
done

# ---- experiment 12: what the indices add beyond extent, for 10, 5 and 3 year trends ----
for w in 10 5 3; do
  step "experiment 12: $w yr" python scripts/09_residual_analysis.py \
       --labels-file "$D/cesm2le_sie_slowdown_relative_SEP_w${w}_s1_group_off1_1990-2100.nc" --end-year 2029
done

# ---- experiment 15: slowdowns and rapid loss, for 3, 5 and 10 year trends ----
for w in 3 5 10; do
  for v in slowdown riles; do
    t=slow; [ $v = riles ] && t=rile
    step "experiment 15: $v, $w yr" python scripts/07_baselines.py \
         --labels-file "$D/cesm2le_sie_slowdown_relative_SEP_w${w}_s1_group_off1_1990-2100.nc" --label-var $v \
         --demean group --start-year 1990 --end-year 2029 --tag ${t}_w${w}_off1 --no-cnn --no-fig
  done
done
step "experiment 15: figure" python scripts/09_rile_compare.py --windows 3 5 10

# ---- experiment 17: the observed record ----
step "experiment 17: ERSST"            python scripts/10_obs_baseline_predict.py --labels-file "$LBL1" --forced linear --tag off1_aux --product ersst
step "experiment 17: OISST"            python scripts/10_obs_baseline_predict.py --labels-file "$LBL1" --forced linear --tag off1_aux --product oisst
step "experiment 17: model threshold"  python scripts/10_obs_baseline_predict.py --labels-file "$LBL1" --forced linear --tag off1_aux --product ersst --label-sigma model

# ---- experiments 14 and 16 ----
step "experiment 14" python scripts/09_sensitivity_sweep.py
step "experiment 16" python scripts/09_interannual_check.py

# ---- Table S1 (rows for unfinished network runs print "pending") ----
step "Table S1" python scripts/make_table_s1.py
echo; echo "######## $(date '+%H:%M')  all done"
