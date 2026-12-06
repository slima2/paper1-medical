#!/usr/bin/env bash
# P1: semi-synthetic LUAD test. Real embeddings and pattern probabilities,
# label injected with a known atom configuration, the unmodified benchmark run
# over the four conditions, and the LUAD adjudication rule applied to the
# pooled OOF. Answers: on these features and at this n, does the rule read
# regime (ii) when (ii) is put there, and how do the contrast half-widths
# shrink with n.
#
# Upload to paper1_nature/luad_controls/ (next to the runner):
#   semisynthetic_luad_cohort.py  run_semisynthetic_benchmark.py
#   run_synthetic_pid_benchmark.py  synthetic_pid_cohort.py  run_p1_dgx.sh
#
#   cd /home/rapids/notebooks/slima/paper1_nature/luad_controls
#   bash run_p1_dgx.sh calibrate      # CPU, a minute: pick --effect
#   bash run_p1_dgx.sh smoke          # GPU, ~10 min: one config, 2 folds
#   nohup bash run_p1_dgx.sh full > p1.log 2>&1 &     # ~1 day
#   bash run_p1_dgx.sh analyse
#
# Idempotent: cohorts and complete fold outputs are skipped on relaunch.
set -uo pipefail
log(){ echo "[p1] $(date '+%F %T') $*"; }

HERE=/home/rapids/notebooks/slima/paper1_nature/luad_controls
RUNNER=${RUNNER:-"$HERE/pattern_informed_abmil_benchmark_v2 (3).py"}
RUNNER_V3="$HERE/pattern_informed_abmil_benchmark_v3.py"   # make_runner_v3.py output
DATA=/home/rapids/notebooks/slima/data
# The paper's cohort is the 458-slide / 444-patient list (luad_cohort_slides.txt,
# the one build_tumor_control.py calls "the paper's own 458-slide cohort"); the
# 505-slide inventory is the fallback. Override with SLIDES=... if needed.
SLIDES=${SLIDES:-$(find /home/rapids/notebooks/slima -maxdepth 4 -name luad_cohort_slides.txt 2>/dev/null | head -1)}
[ -n "$SLIDES" ] || SLIDES="/home/rapids/notebooks/slima/TGCA MAF/luad_slide_ids_available.txt"
PY=/home/rapids/notebooks/slima/venvs/luad_controls/bin/python
[ -x "$PY" ] || PY=python
WORK=${WORK:-/home/rapids/notebooks/slima/semisynthetic}
EFFECT=${EFFECT:-1.5}      # beta on the label-side score (UE, R, R_UE, UP_UE, SX)
SHIFT=${SHIFT:-0.6}        # mixing weight lambda towards the injected pattern (UP, UP_UE, S)
WITNESS=${WITNESS:-0.2}   # fraction of tiles that receive it in a carrier bag
PENETRANCE=${PENETRANCE:-0.7}   # fraction of y=1 patients that carry the injected morphology
FALSE=${FALSE:-0.05}            # fraction of y=0 patients that carry it anyway
PATTERNS=${PATTERNS:-"lepidic cribriform"}   # the two lowest-baseline patterns (0.015, 0.023)
PREV=${PREV:-0.30}
# shellcheck disable=SC2206
COMMON=(--effect "$EFFECT" --inject-shift "$SHIFT" --witness-rate "$WITNESS"
        --inject-patterns $PATTERNS --penetrance "$PENETRANCE" --false-carrier "$FALSE"
        --prevalence "$PREV")

cd "$HERE"
log "slide list: $SLIDES ($(grep -c . "$SLIDES") ids)"
case "${1:-}" in
  calibrate)
    for c in UE R UP UP_UE S SX EMPTY; do
      $PY semisynthetic_luad_cohort.py --data-dir "$DATA" --slide-list "$SLIDES" \
        --cache "$WORK/bag_features.pkl" --config $c "${COMMON[@]}" --calibrate
    done
    log "EFFECT sets the label-side configs: aim for H linear AUROC 0.65-0.72 on UE."
    log "PENETRANCE/FALSE cap the injected ones (0.5/0.1 -> carrier AUROC 0.70);"
    log "SHIFT/WITNESS only need to make a carrier bag detectable (UP: P linear"
    log "close to the carrier AUROC; S: min(a,b) oracle close to it, a+b ~ 0.50)."
    ;;
  smoke)
    $PY run_semisynthetic_benchmark.py --benchmark "$RUNNER" --data-dir "$DATA" \
      --slide-list "$SLIDES" --work "${WORK}_smoke" --configs UP_UE --seeds 0 \
      --n-patients 444 --n-folds 2 --no-sweep "${COMMON[@]}"
    ;;
  full)
    log "start  effect=$EFFECT shift=$SHIFT witness=$WITNESS penetrance=$PENETRANCE/$FALSE patterns=$PATTERNS prevalence=$PREV"
    $PY run_semisynthetic_benchmark.py --benchmark "$RUNNER" --data-dir "$DATA" \
      --slide-list "$SLIDES" --work "$WORK" "${COMMON[@]}"
    log "done"
    ;;
  analyse)
    $PY run_semisynthetic_benchmark.py --work "$WORK" --analyse-only
    ;;
  fix)
    # v3 heads (z-scored pattern channel in PI; ECDF memberships + linear Choquet
    # head in FC) on the two regime-(ii) configs only, n=444, 5 seeds. Cohorts are
    # regenerated under ${WORK}_v3 with the same seeds, so labels and injections
    # are identical to the v2 run and the comparison is head-only.
    [ -f "$RUNNER_V3" ] || { echo "missing $RUNNER_V3: run make_runner_v3.py first"; exit 1; }
    log "start v3  effect=$EFFECT shift=$SHIFT witness=$WITNESS penetrance=$PENETRANCE/$FALSE patterns=$PATTERNS"
    $PY run_semisynthetic_benchmark.py --benchmark "$RUNNER_V3" --data-dir "$DATA" \
      --slide-list "$SLIDES" --work "${WORK}_v3" --configs UP_UE S --no-sweep "${COMMON[@]}"
    log "done v3"
    ;;
  analyse-fix)
    $PY run_semisynthetic_benchmark.py --work "${WORK}_v3" --configs UP_UE S --no-sweep --analyse-only
    ;;
  *)
    echo "usage: bash run_p1_dgx.sh {calibrate|smoke|full|analyse|fix|analyse-fix}"; exit 2 ;;
esac
