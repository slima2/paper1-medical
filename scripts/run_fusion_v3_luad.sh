#!/usr/bin/env bash
# Re-train the two fusion columns (PI = proposed_abmil_concat, FC =
# proposed_fuzzy_choquet) of the LUAD robustness experiment with the v3 runner,
# reusing the exact arguments of every v4 unit (read from its run_config.json)
# so that the outer folds, inner early-stop splits and unit seeds are identical
# to the published B2/B3 arms. Layout mirrors v4:
#   results_luad_fusion_v3/<protocol>/seed_<s>/<gene>/{oof,metrics_*.json,run_config.json}
# One worker per visible GPU (round-robin), resumable (the runner validates JSON/OOF pairs).
#
#   cd /home/rapids/notebooks/slima/paper1_nature/luad_controls
#   python make_runner_v3.py "pattern_informed_abmil_benchmark_v2 (3).py" pattern_informed_abmil_benchmark_v3_record.py
#   nohup bash run_fusion_v3_luad.sh > fusion_v3.log 2>&1 &
#   bash run_fusion_v3_luad.sh status
#
# CHOQUET_MODE=bag (default, validated on P1) or tile (record integral on
# calibrated tile memberships); OUT can be overridden to keep both.
set -uo pipefail
log(){ echo "[fusion-v3] $(date '+%F %T') $*"; }

HERE=/home/rapids/notebooks/slima/paper1_nature/luad_controls
V4=${V4:-$HERE/results_luad_robustness_v4}
RUNNER=${RUNNER:-$HERE/pattern_informed_abmil_benchmark_v3_record.py}
PY=/home/rapids/notebooks/slima/venvs/luad_controls/bin/python
[ -x "$PY" ] || PY=python
export CHOQUET_MODE=${CHOQUET_MODE:-bag}
OUT=${OUT:-$HERE/results_luad_fusion_v3_${CHOQUET_MODE}}
# default: every GPU nvidia-smi can see (one worker per GPU); override with GPUS="0 1"
GPUS=${GPUS:-$(nvidia-smi -L 2>/dev/null | awk '{printf "%d ", NR-1}')}
GPUS=${GPUS:-0}
# The pipeline is CPU/Python-bound (batch_size=1 bags, ~2% GPU utilisation per
# process, ~1.6 GB). Repeat an index to run several workers on the same GPU,
# e.g. GPUS="0 0 0 0"; each worker is pinned to a few CPU threads so they do
# not contend. Units are disjoint directories, so this is safe with --resume.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
PROTOCOLS=${PROTOCOLS:-"patient site"}
SEEDS=${SEEDS:-"42 142 242 342 442"}
GENES=${GENES:-"TP53 EGFR KRAS STK11 KEAP1 RBM10"}
CONDS="proposed_abmil_concat proposed_fuzzy_choquet"

cd "$HERE"
[ -f "$RUNNER" ] || { echo "missing $RUNNER (run make_runner_v3.py on the DGX runner first)"; exit 1; }

units(){ for p in $PROTOCOLS; do for s in $SEEDS; do for g in $GENES; do echo "$p $s $g"; done; done; done; }

complete(){  # unit complete when both conditions have 5 OOF files
  local d="$1"; local n
  n=$(ls "$d"/oof/oof_proposed_abmil_concat_*_fold*.csv "$d"/oof/oof_proposed_fuzzy_choquet_*_fold*.csv 2>/dev/null | wc -l)
  [ "$n" -ge 10 ]
}

run_unit(){  # gpu protocol seed gene
  local gpu=$1 p=$2 s=$3 g=$4
  local src="$V4/$p/seed_$s/$g" dst="$OUT/$p/seed_$s/$g"
  [ -f "$src/run_config.json" ] || { log "no v4 config for $p/$s/$g, skip"; return; }
  if complete "$dst"; then log "skip $p/$s/$g (complete)"; return; fi
  mkdir -p "$dst"
  # exact arguments of the v4 unit
  # exact arguments of the v4 unit (same flags run_luad_robustness.py passed,
  # plus the hyper-parameters recorded in run_config.json so v3 cannot drift)
  read -r DATA SLIDES FP NF EP LR HID ATT DO IVF CMT < <("$PY" - "$src/run_config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
print(c["data_dir"], c["slide_list"], c.get("cohort_fingerprint") or "-", c.get("n_folds", 5),
      c.get("abmil_epochs", 50), c.get("abmil_lr", 1e-4), c.get("abmil_hidden", 256),
      c.get("abmil_attn_dim", 128), c.get("abmil_dropout", 0.25), c.get("inner_val_frac", 0.15),
      c.get("choquet_max_tiles", 512))
EOF
)
  FPARG=(); [ "$FP" != "-" ] && FPARG=(--cohort_fingerprint "$FP")
  log "GPU $gpu: $p seed=$s gene=$g"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$RUNNER" \
    --data_dir "$DATA" --results_dir "$dst" --slide_list "$SLIDES" "${FPARG[@]}" \
    --genes "$g" --seed "$s" --n_folds "$NF" --split_mode "$p" \
    --abmil_epochs "$EP" --abmil_lr "$LR" --abmil_hidden "$HID" --abmil_attn_dim "$ATT" \
    --abmil_dropout "$DO" --inner_val_frac "$IVF" --choquet_max_tiles "$CMT" \
    --conditions $CONDS --resume > "$dst/worker.log" 2>&1
  log "DONE GPU $gpu: $p seed=$s gene=$g (exit $?)"
}

case "${1:-run}" in
  status)
    tot=0; done_=0
    while read -r p s g; do tot=$((tot+1)); complete "$OUT/$p/seed_$s/$g" && done_=$((done_+1)); done < <(units)
    echo "$done_ / $tot units complete in $OUT (CHOQUET_MODE=$CHOQUET_MODE)"
    ;;
  run)
    log "start CHOQUET_MODE=$CHOQUET_MODE OUT=$OUT RUNNER=$RUNNER GPUS=$GPUS"
    # round-robin the unit list over the GPUs; each GPU runs its share sequentially
    mapfile -t U < <(units)
    i=0
    for gpu in $GPUS; do
      (
        j=$i; n=$(echo $GPUS | wc -w)
        while [ $j -lt ${#U[@]} ]; do
          set -- ${U[$j]}; run_unit "$gpu" "$1" "$2" "$3"; j=$((j+n))
        done
      ) &
      i=$((i+1))
    done
    wait
    log "all done"
    ;;
  *) echo "usage: bash run_fusion_v3_luad.sh [run|status]"; exit 2 ;;
esac
