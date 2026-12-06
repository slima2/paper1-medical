#!/usr/bin/env bash
# E4: the four conditions again with UNI2-h (1536-d) in place of CTransPath
# (512-d), to test whether the encoder is the ceiling.
#
# Run on the DGX from paper1_nature/ after uploading this file. It does not
# care whether it and its helpers sit in paper1_nature/ or in a scripts/
# subdirectory; it resolves everything relative to itself.
#     bash run_e4_dgx.sh preflight              # minutes, no GPU, do this first
#     nohup bash run_e4_dgx.sh run > run_e4.log 2>&1 &
#     tail -f run_e4.log
#
# Every stage is resumable: extraction skips slides that already have an
# embeddings.npy, and the launcher is invoked with --resume, so an interrupted
# job can be relaunched with the same command.
#
# THE INVARIANT THIS SCRIPT EXISTS TO PROTECT. E4 is only interpretable if it
# differs from the published run in exactly one thing: the encoder. Same tiles,
# same vocabulary channel, same labels, same folds, same seeds, same runner.
# preflight refuses to proceed unless it can verify each of those, because a
# UNI2-h number computed with a drifted runner cannot be compared against the
# published table and the GPU days would be wasted.
set -uo pipefail
log(){ echo "[e4] $(date '+%F %T') $*"; }
die(){ log "FATAL $*"; exit 1; }

NB=/home/rapids/notebooks/slima/paper1_nature
LC=$NB/luad_controls                                   # where the published run lives
VENV=/home/rapids/notebooks/slima/venvs/luad_controls/bin/activate
REF=/home/rapids/notebooks/slima/data                  # CTransPath cohort
OUT=/home/rapids/notebooks/slima/data_uni2h            # UNI2-h cohort
MODEL=/home/rapids/notebooks/slima/models/uni2-h
SLIDES="/home/rapids/notebooks/slima/TGCA MAF/luad_slide_ids_available.txt"
ROOT="$NB/results_luad_e4_uni2h"
# A unit of the published v4 run: its run_config.json records the data_dir and
# slide_list that produced Table 2, which is what REF/SLIDES must equal.
V4_CONFIG="$LC/results_luad_robustness_v4/patient/seed_42/TP53/run_config.json"
# The 458 slides the runner actually scores: SLIDES (505 ids) restricted to
# those with labels and both channels on disk. Derived by preflight, used to
# restrict extraction to the cohort (the other ~230 dirs are not in the paper).
COHORT="$NB/e4_cohort_slides.txt"

# Helpers may live next to this script, in luad_controls/ (the DGX layout),
# or under scripts/; find them rather than assuming.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
find_helper(){
  local name="$1" c
  for c in "$HERE/$name" "$LC/$name" "$NB/$name" "$NB/scripts/$name" \
           "$HERE/luad_controls/$name" "$HERE/../$name"; do
    [ -f "$c" ] && { echo "$c"; return 0; }
  done
  return 1
}

# Set TILES before running, or export it in the environment. `preflight`
# prints the candidates it can find if this is wrong, which is the whole
# reason the discover step exists.
TILES="${TILES:-}"

# The runner that produced the published Table 2 (fusion v3, bag mode). If the
# file on the DGX does not hash to this, stop: see the invariant above.
RUNNER_SHA=1f6c1d20b675993d8b8eb371a384b6aa5021e36d07cf587418fb8b15a9b00bd8
EXTRACT=$(find_helper extract_uni2h_features.py            || echo "")
RUNNER=$(find_helper pattern_informed_abmil_benchmark_v3_record.py || echo "")
# run_luad_robustness.py is the launcher of the published four-condition run.
# NOT run_luad_baselines.py: that copy has CONDITIONS cut down to B0/B1.
LAUNCHER=$(find_helper run_luad_robustness.py              || echo "")
BOOT=$(find_helper bootstrap_luad_contrasts.py             || echo "")

SEEDS="42 142 242 342 442"      # the published seeds, so folds match patient for patient
N_BOOT=2000
N_SLIDES=458

if [ -f "$VENV" ]; then
  # shellcheck disable=SC1090
  source "$VENV"
elif [ -n "${VIRTUAL_ENV:-}" ]; then
  log "no venv at $VENV, but \$VIRTUAL_ENV is already $VIRTUAL_ENV; using it"
else
  die "no venv at $VENV and none active; activate one first"
fi
cd "$NB" 2>/dev/null || log "warning: $NB not found, staying in $PWD"


preflight(){
  local bad=0
  log "--- helper scripts (resolved relative to $HERE)"
  local n v
  for n in EXTRACT RUNNER LAUNCHER BOOT; do
    v="${!n}"
    [ -n "$v" ] && log "ok  $n = $v" || { log "MISSING $n"; bad=1; }
  done
  [ -n "$EXTRACT" ] || log "     upload extract_uni2h_features.py next to this script"
  [ -n "$LAUNCHER" ] || log "     run_luad_baselines.py is the v4 launcher; it should"
  [ -n "$LAUNCHER" ] || log "     already be on the DGX from the published run"

  log "--- environment"
  python -c "import torch,timm,numpy,pandas;print('torch',torch.__version__,
    'timm',timm.__version__,'cuda',torch.cuda.is_available(),
    'gpus',torch.cuda.device_count())" || { log "MISSING torch/timm"; bad=1; }

  # The architecture is hardcoded in extract_uni2h_features.py (TIMM_KWARGS),
  # so the .bin on its own is enough: no config.json, no HF licence step.
  log "--- UNI2-h weights"
  if [ -f "$MODEL/pytorch_model.bin" ]; then
    local sz; sz=$(stat -c%s "$MODEL/pytorch_model.bin")
    log "ok  $MODEL/pytorch_model.bin ($(numfmt --to=iec "$sz" 2>/dev/null || echo "$sz B"))"
    # ViT-g/14 at embed_dim 1536 is ~1.1 GB in fp16, ~2.2 GB in fp32. Anything
    # in the kilobytes is a git-lfs pointer, not weights.
    if [ "$sz" -lt 500000000 ]; then
      log "SUSPECT that is far too small for ViT-giant; likely an LFS pointer"
      log "     head -c 200: $(head -c 200 "$MODEL/pytorch_model.bin" | tr -d '\0')"
      bad=1
    fi
  else
    log "MISSING $MODEL/pytorch_model.bin"
    bad=1
  fi

  log "--- runner identity (the invariant)"
  if [ -n "$RUNNER" ] && [ -f "$RUNNER" ]; then
    local got; got=$(sha256sum "$RUNNER" | cut -d' ' -f1)
    if [ "$got" = "$RUNNER_SHA" ]; then
      log "ok  runner matches the published run"
    else
      log "MISMATCH runner sha256"
      log "     expected $RUNNER_SHA"
      log "     got      $got"
      log "     E4 would differ from the published table in TWO things, not one."
      bad=1
    fi
  else
    log "cannot verify: pattern_informed_abmil_benchmark_v3_record.py not found."
    log "     It produced the published Table 2. Without it E4 is not comparable."
    bad=1
  fi

  log "--- reference cohort (tiles and vocabulary must be the published ones)"
  [ -f "$REF/labels.csv" ] || { log "MISSING $REF/labels.csv"; bad=1; }
  [ -f "$SLIDES" ] || { log "MISSING slide list $SLIDES"; bad=1; }
  # The published run_config.json is the ground truth for data_dir/slide_list.
  if [ -f "$V4_CONFIG" ]; then
    local v4d v4s
    read -r v4d v4s < <(python - "$V4_CONFIG" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); print(c["data_dir"], c["slide_list"])
PY
)
    [ "$v4d" = "$REF" ] && log "ok  v4 data_dir   = $v4d" \
      || { log "MISMATCH v4 data_dir=$v4d but REF=$REF"; bad=1; }
    [ "$v4s" = "$SLIDES" ] && log "ok  v4 slide_list = $v4s" \
      || { log "MISMATCH v4 slide_list=$v4s but SLIDES=$SLIDES"; bad=1; }
  else
    log "warning: $V4_CONFIG not found; cannot cross-check REF/SLIDES against the v4 run"
  fi
  # $REF/slides holds the whole inventory (~687 dirs). The runner scores
  # SLIDES ∩ labels.csv ∩ {dirs with embeddings.npy and pattern_probs.npy};
  # that intersection is the 458 of the paper. Reproduce it exactly.
  if [ -f "$REF/labels.csv" ] && [ -f "$SLIDES" ]; then
    python - "$REF" "$SLIDES" "$COHORT" <<'PY' || bad=1
import sys, pathlib, pandas as pd, numpy as np
ref, lst, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
allowed = {l.strip() for l in lst.read_text().splitlines() if l.strip()}
labels = set(pd.read_csv(ref / "labels.csv")["slide_id"].astype(str))
dirs = {d.name for d in (ref / "slides").iterdir() if d.is_dir()}
both = {s for s in dirs if (ref/"slides"/s/"embeddings.npy").exists()
                        and (ref/"slides"/s/"pattern_probs.npy").exists()}
cohort = sorted(allowed & labels & both)
print(f"[e4] inventory {len(dirs)} dirs | both channels {len(both)} | "
      f"slide list {len(allowed)} | labelled {len(labels)} | cohort {len(cohort)}")
out.write_text("\n".join(cohort) + "\n")
# row counts tell us what the tile images must reproduce, slide by slide
rows = []
for s in cohort[:5]:
    e = np.load(ref/"slides"/s/"embeddings.npy", mmap_mode="r").shape
    p = np.load(ref/"slides"/s/"pattern_probs.npy", mmap_mode="r").shape
    rows.append(f"{s}: embeddings {e} pattern_probs {p}")
print("[e4] first slides:\n      " + "\n      ".join(rows))
print("[e4] files in one slide dir: " +
      ", ".join(sorted(f.name for f in (ref/"slides"/cohort[0]).iterdir())))
sys.exit(0 if len(cohort) == 458 else 1)
PY
    local n; n=$(wc -l < "$COHORT" 2>/dev/null || echo 0)
    [ "$n" -eq "$N_SLIDES" ] && log "ok  cohort of $n slides written to $COHORT" \
      || { log "EXPECTED $N_SLIDES slides in the cohort, derived $n"; bad=1; }
  fi

  log "--- tiles"
  if [ -z "$TILES" ]; then
    log "TILES is not set. Looking for directories of tile images on this host"
    log "     (directories holding the most png/jpg files; may take a minute):"
    find /home/rapids/notebooks/slima -maxdepth 6 -type f \
         \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.tif' \) \
         -printf '%h\n' 2>/dev/null | sort | uniq -c | sort -rn | head -15
    log "     and any h5/coordinate stores (tiles may be stored as arrays, not files):"
    find /home/rapids/notebooks/slima -maxdepth 6 -type f \
         \( -iname '*.h5' -o -iname '*coord*' -o -iname '*tile*' -o -iname '*patch*' \) \
         2>/dev/null | head -15
    log "     rerun as:  TILES=/the/right/one bash $0 preflight"
    bad=1
  elif [ ! -d "$TILES" ]; then
    log "TILES=$TILES is not a directory"; bad=1
  elif [ -z "$EXTRACT" ]; then
    log "cannot run --discover without extract_uni2h_features.py"; bad=1
  else
    log "ok  $TILES"
    log "--- discover (tile counts must equal pattern_probs rows, slide by slide)"
    python "$EXTRACT" --discover --slide-list "$COHORT" \
      --tiles-root "$TILES" --reference "$REF" || bad=1
    log "     read the discover output above: any slide with a tile/prob"
    log "     mismatch is REFUSED at extraction, and a cohort short of"
    log "     $N_SLIDES slides is not comparable to the published table."
  fi

  [ "$bad" -eq 0 ] && log "PREFLIGHT OK -- safe to run" \
                   || { log "PREFLIGHT FAILED -- fix the above before running"; return 1; }
}


run(){
  [ -n "$TILES" ] || die "TILES is not set; run preflight first"

  # 1. embeddings (resumable: existing embeddings.npy are skipped)
  if [ -f "$OUT/.extract_done" ]; then
    log "extraction already complete, skip"
  else
    log "extracting UNI2-h features -> $OUT"
    python -u "$EXTRACT" --slide-list "$COHORT" \
      --tiles-root "$TILES" --reference "$REF" --out "$OUT" \
      --model-dir "$MODEL" --batch-size 256 --fp16 \
      || die "extraction reported failures; nothing downstream is comparable"
    touch "$OUT/.extract_done"
  fi

  # 2. the vocabulary channel and labels are NOT re-derived: they are the
  #    published ones, linked in. That is what makes this an encoder contrast.
  log "assembling cohort (labels copied, pattern channel symlinked)"
  cp -n "$REF/labels.csv" "$OUT/labels.csv"
  cmp -s "$REF/labels.csv" "$OUT/labels.csv" || die "labels.csv differs from the reference"
  while read -r s; do
    [ -n "$s" ] || continue
    [ -d "$OUT/slides/$s" ] || die "no UNI2-h embeddings for cohort slide $s"
    ln -sf "$REF/slides/$s/pattern_probs.npy"  "$OUT/slides/$s/"
    ln -sf "$REF/slides/$s/pattern_labels.npy" "$OUT/slides/$s/"
  done < "$COHORT"
  local n; n=$(ls -d "$OUT"/slides/*/ 2>/dev/null | wc -l)
  [ "$n" -eq "$N_SLIDES" ] || die "cohort has $n slides, expected $N_SLIDES"
  python - "$OUT" <<'PY' || die "embedding dimension is not 1536"
import sys, numpy as np, pathlib
root = pathlib.Path(sys.argv[1]) / "slides"
dims = {np.load(p / "embeddings.npy", mmap_mode="r").shape[1]
        for p in sorted(root.iterdir())}
print(f"[e4] embedding dims across cohort: {dims}")
sys.exit(0 if dims == {1536} else 1)
PY

  # 3. four conditions x 5 seeds x 2 protocols, same folds as the published run
  log "preflight of the launcher on the first three slides"
  python "$LAUNCHER" preflight --root "$ROOT" --runner "$RUNNER" \
    --data-dir "$OUT" --slide-list "$SLIDES" --stage first3 \
    || die "launcher preflight"

  log "launching the full grid (6 genes x 4 conditions x 5 folds x 5 seeds x 2 protocols)"
  python "$LAUNCHER" run --root "$ROOT" --runner "$RUNNER" \
    --data-dir "$OUT" --slide-list "$SLIDES" \
    --seeds $SEEDS --protocols patient site --resume \
    || die "run interrupted; relaunch the same command to resume"

  # 4. same bootstrap as the published table
  log "hierarchical bootstrap"
  python "$BOOT" --results-dir "$ROOT" --multi-seed \
    --required-seeds 5 --n-boot $N_BOOT --out-dir "$NB/bootstrap_e4_uni2h" \
    | tee "$NB/bootstrap_e4_uni2h.log"

  log "DONE. Download to paper1_medical/data/ as e4_uni2h_*:"
  log "  $NB/bootstrap_e4_uni2h/pooled_oof_aurocs_by_seed.csv"
  log "  $NB/bootstrap_e4_uni2h/hierarchical_contrasts.csv"
  log "then locally:  python scripts/readjudicate_e4.py"
}


case "${1:-}" in
  preflight) preflight ;;
  run)       preflight && run || die "preflight failed, nothing launched" ;;
  *) echo "usage: TILES=/path/to/tiles bash $0 {preflight|run}"; exit 2 ;;
esac
