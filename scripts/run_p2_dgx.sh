#!/usr/bin/env bash
# P2: ontology ablation on PTB-XL (families MI, HYP, CD; ablated + full
# vocabulary; four conditions; five seeds), then the seed-and-patient
# hierarchical bootstrap with the same script as the ECG arm of Table 3.
#
# From paper1_nature/ on the DGX, after copying run_ecg_p2_ablation.py and
# run_p2_dgx.sh next to run_ecg_domainC.py (E9/E9b-patched):
#   bash run_p2_dgx.sh smoke                       # ~5 min, 1 fold, 1500 records
#   nohup bash run_p2_dgx.sh run > p2.log 2>&1 &   # PAR seeds in parallel on one GPU
#   bash run_p2_dgx.sh status
#   bash run_p2_dgx.sh bootstrap
# Per seed: 3 families x (1 B2 + 2 vocabularies x 3 conditions) x 5 fold groups
# = 105 train/eval calls, ~1.2 min each on the A100 -> ~2.2 h/seed. The ECG
# pipeline is GPU-light (small 1-D CNN), so PAR=3 seeds in parallel is safe
# (each process holds the 21,799 waveforms, ~1 GB RAM) -> ~4-5 h wall.
set -uo pipefail
log(){ echo "[p2] $(date '+%F %T') $*"; }

NB=/home/rapids/notebooks/slima/paper1_nature
cd "$NB"; source env.sh 2>/dev/null || true
C=${C:-/home/rapids/notebooks/slima/data/translatability/ecg/derived}
OUT=${OUT:-domainC_p2}
SEEDS=${SEEDS:-"42 43 44 45 46"}
FAMILIES=${FAMILIES:-"MI HYP CD"}
PAR=${PAR:-3}
N_BOOT=${N_BOOT:-2000}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
PY=${PY:-python}

n_fam=$(echo $FAMILIES | wc -w)
PER_SEED=$(( n_fam * 2 * 4 * 5 ))     # files per complete seed: families x variants x conditions x folds

complete(){ [ -d "$C/$OUT/oof/seed$1" ] && [ "$(ls "$C/$OUT/oof/seed$1" 2>/dev/null | wc -l)" -ge "$PER_SEED" ]; }

case "${1:-run}" in
  smoke)
    $PY -u run_ecg_p2_ablation.py --smoke --families MI --seed 42 2>&1 | tee p2_smoke.log
    ls "$C/${OUT}_smoke/oof/seed42" | head; ls "$C/${OUT}_smoke/oof/seed42" | wc -l   # expect 8
    ;;
  run)
    log "start families=[$FAMILIES] seeds=[$SEEDS] PAR=$PAR out=$C/$OUT"
    running=0
    for s in $SEEDS; do
      if complete "$s"; then log "seed $s complete, skip"; continue; fi
      log "seed $s"
      $PY -u run_ecg_p2_ablation.py --seed "$s" --families $FAMILIES --out-name "$OUT" \
          > "p2_seed$s.log" 2>&1 &
      running=$((running+1))
      if [ "$running" -ge "$PAR" ]; then wait -n; running=$((running-1)); fi
    done
    wait
    for s in $SEEDS; do complete "$s" && log "seed $s OK" || log "seed $s INCOMPLETE (see p2_seed$s.log)"; done
    log "all done"
    ;;
  status)
    for s in $SEEDS; do
      n=$(ls "$C/$OUT/oof/seed$s" 2>/dev/null | wc -l)
      echo "seed $s: $n / $PER_SEED oof files$(complete "$s" && echo '  complete')"
      [ -f "p2_seed$s.log" ] && grep -E "^  ->|=== family" "p2_seed$s.log" | tail -4
    done
    ;;
  bootstrap)
    for s in $SEEDS; do complete "$s" || { log "seed $s incomplete; bootstrap refused"; exit 1; }; done
    $PY bootstrap_crossdomain_contrasts.py --oof-dir "$C/$OUT/oof" --n-boot "$N_BOOT" | tee "$C/$OUT/bootstrap_p2.log"
    log "outputs: $C/$OUT/bootstrap_{contrasts,aurocs}.csv  bootstrap_contrasts.md  results_seed*.json  choquet_interactions_*_seed*.csv"
    ;;
  *) echo "usage: bash run_p2_dgx.sh [smoke|run|status|bootstrap]"; exit 2 ;;
esac
