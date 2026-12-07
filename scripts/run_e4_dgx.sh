#!/usr/bin/env bash
# E4: the four conditions again with UNI2-h (1536-d) in place of CTransPath
# (512-d), to test whether the encoder is the ceiling.
#
# Run on the DGX from paper1_nature/ after uploading this file together with
# extract_embeddings_multi.py. Helpers are resolved relative to this file,
# paper1_nature/ and paper1_nature/luad_controls/ (where the published run lives).
#     bash run_e4_dgx.sh preflight              # ~10 min, two slides on GPU
#     nohup bash run_e4_dgx.sh run > run_e4.log 2>&1 &
#     tail -f run_e4.log
#
# Every stage is resumable: extraction skips slides that already have an
# embeddings.npy, the launcher skips complete (protocol, seed, gene) units and
# passes --resume to the runner for partial ones, so an interrupted job can be
# relaunched with the same command.
#
# THE INVARIANT THIS SCRIPT EXISTS TO PROTECT. E4 is only interpretable if it
# differs from the published run in exactly one thing: the encoder. Same tiles,
# same vocabulary channel, same labels, same folds, same seeds, same runner.
# preflight refuses to proceed unless it can verify each of those, because a
# UNI2-h number computed with a drifted runner cannot be compared against the
# published table and the GPU days would be wasted.
#
# HOW THE TILES ARE REPRODUCED. No tile was ever written to disk: each
# data/slides/<id>/ holds the three .npy (and, for the frozen sections, the
# .svs), and the published embeddings were computed from the WSI directly.
# pattern_probs.npy was built by prepare_benchmark_inputs.py from the per-tile
# CSVs of the original inference (<slide>_tiles_224_v2.csv), row for row in
# file order, and those CSVs carry the (x, y) of every kept tile. They are the
# manifest: extract_embeddings_multi.py --coords_dir reads exactly those
# regions of the .svs in that order, with no discard rule, so count and order
# agree by construction. It still asserts the count against pattern_probs.npy
# and refuses to write a slide that disagrees. (Re-tiling with the background
# rule alone keeps ~0.5-2% more tiles, because the original inference also ran
# tile-level blur/pen/artefact checks; that is what the first trial showed.)
set -uo pipefail
log(){ echo "[e4] $(date '+%F %T') $*"; }
die(){ log "FATAL $*"; exit 1; }

NB=/home/rapids/notebooks/slima/paper1_nature
LC=$NB/luad_controls                                   # where the published run lives
VENV=/home/rapids/notebooks/slima/venvs/luad_controls/bin/activate
REF=/home/rapids/notebooks/slima/data                  # CTransPath cohort (+ the .svs)
OUT=/home/rapids/notebooks/slima/data_uni2h            # UNI2-h cohort
MODEL=/home/rapids/notebooks/slima/models/uni2-h
ROOT="$NB/results_luad_e4_uni2h"
# A unit of the published v4 run: its run_config.json records the data_dir and
# slide_list that produced Table 2. SLIDES is taken from there (the published
# list is luad_controls/luad_cohort_slides.txt, 458 ids; the 505-id
# luad_slide_ids_available.txt in "TGCA MAF" is NOT the cohort of the paper).
V4_CONFIG="$LC/results_luad_robustness_v4/patient/seed_42/TP53/run_config.json"
SLIDES="${SLIDES:-$LC/luad_cohort_slides.txt}"
# The slides the runner actually scores: SLIDES restricted to those with
# labels and both channels on disk. Derived by preflight exactly as the runner
# derives it; extraction is restricted to it (data/slides holds 687 dirs).
COHORT="$NB/e4_cohort_slides.txt"
# GPUs for extraction (one worker process per GPU). Default: all visible.
NUM_GPUS="${NUM_GPUS:-}"
# Where the .svs live. The frozen-section slides (BS1/TS1) sit inside their
# data/slides/<id>/ dir; the diagnostic slides (DX1) are in the GDC download
# that the original extractor read (extract_embeddings.py --svs_dir). Add
# roots with EXTRA_SVS="/a /b" if preflight still reports missing slides.
GDC_SVS="/home/rapids/notebooks/slima/TGCA LUAD LUSC/TCGA LUAD LUSC"
SVS_ROOTS=("$REF/slides")
[ -d "$GDC_SVS" ] && SVS_ROOTS+=("$GDC_SVS")
for d in ${EXTRA_SVS:-}; do [ -d "$d" ] && SVS_ROOTS+=("$d"); done
SVS_MAP="$NB/e4_svs_paths.tsv"      # slide_id <tab> path, written by preflight
# The tile manifest. pattern_probs.npy was written by prepare_benchmark_inputs.py
# from the per-tile CSVs of the original inference, row for row and in file
# order; those CSVs carry the (x, y) of every kept tile. Extraction reads
# exactly those regions in that order, so count and order agree by
# construction (a plain background rule keeps a few more tiles, because the
# original inference also ran tile-level blur/pen/artefact checks).
# The diagnostic (DX1) and frozen-section (BS1/TS1) slides were inferred in
# different runs, so the CSVs live in more than one directory. COORDS is a
# space-separated list; preflight also scans outputs/ for any other directory
# holding *_tiles_224_*.csv and reports which cohort slides each one covers.
OUTPUTS=/home/rapids/notebooks/slima/outputs
# diagnostic slides (DX1): inference_results_v2_ctranspath_fast/<id>_tiles_224_v2.csv
# frozen sections (BS/TS): inference_pipeline_6gpu/<id>_tiles.csv (336 = the .svs in data/slides)
COORDS="${COORDS:-$OUTPUTS/inference_results_v2_ctranspath_fast $OUTPUTS/inference_pipeline_6gpu}"
COORDS_DIRS=()
for d in $COORDS; do [ -d "$d" ] && COORDS_DIRS+=("$d"); done
for d in "$OUTPUTS"/*/; do
  d="${d%/}"
  case " ${COORDS_DIRS[*]} " in *" $d "*) continue;; esac
  # any per-tile CSV at the top level (224-px or unsized name) makes it a candidate
  { ls "$d"/*_tiles_224_*.csv >/dev/null 2>&1 || ls "$d"/*_tiles.csv >/dev/null 2>&1; } && COORDS_DIRS+=("$d")
done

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

# The runner that produced the published Table 2 (fusion v3, bag mode). If the
# file on the DGX does not hash to this, stop: see the invariant above.
RUNNER_SHA=1f6c1d20b675993d8b8eb371a384b6aa5021e36d07cf587418fb8b15a9b00bd8
EXTRACT=$(find_helper extract_embeddings_multi.py          || echo "")
RUNNER=$(find_helper pattern_informed_abmil_benchmark_v3_record.py || echo "")
# run_luad_robustness.py is the launcher of the published four-condition run.
# NOT run_luad_baselines.py: that copy has CONDITIONS cut down to B0/B1.
LAUNCHER=$(find_helper run_luad_robustness.py              || echo "")
BOOT=$(find_helper bootstrap_luad_contrasts.py             || echo "")

SEEDS="42 142 242 342 442"      # the published seeds, so folds match patient for patient
N_BOOT=2000
TRAIN_GPUS="${TRAIN_GPUS:-0}"    # the launcher defaults to GPUs 0 1; this DGX node has one H100
# `train` shards: one launcher per (TRAIN_PROTOCOLS, TRAIN_SEEDS) slice. Each
# (protocol, seed, gene) writes its own directory, so shards never overlap as
# long as their slices are disjoint. Each runner holds the fold's bags in RAM
# (~70 GB float32 for 11M tiles x 1536), so the shard count is bounded by RAM.
TRAIN_SEEDS="${TRAIN_SEEDS:-$SEEDS}"
TRAIN_PROTOCOLS="${TRAIN_PROTOCOLS:-patient site}"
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

# The published run_config.json is the ground truth for the slide list.
if [ -f "$V4_CONFIG" ]; then
  SLIDES=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["slide_list"])' "$V4_CONFIG")
fi

# cohort slides that already have a UNI2-h embeddings.npy
n_extracted(){
  local n=0 s
  while read -r s; do
    [ -n "$s" ] && [ -f "$OUT/slides/$s/embeddings.npy" ] && n=$((n+1))
  done < "$COHORT"
  echo "$n"
}


preflight(){
  local bad=0
  log "--- helper scripts (resolved relative to $HERE)"
  local n v
  for n in EXTRACT RUNNER LAUNCHER BOOT; do
    v="${!n}"
    [ -n "$v" ] && log "ok  $n = $v" || { log "MISSING $n"; bad=1; }
  done
  [ -n "$EXTRACT" ] || log "     upload extract_embeddings_multi.py next to this script"

  log "--- environment"
  python -c "import torch,timm,numpy,pandas;print('torch',torch.__version__,
    'timm',timm.__version__,'cuda',torch.cuda.is_available(),
    'gpus',torch.cuda.device_count())" || { log "MISSING torch/timm"; bad=1; }
  # tiles are cut from the .svs at extraction time, so openslide is required
  if python -c "import openslide;print('openslide',openslide.__version__)" 2>/dev/null; then
    :
  else
    log "MISSING openslide in this venv. Install into the venv:"
    log "     pip install openslide-python openslide-bin"
    log "     (openslide-bin ships libopenslide; no apt needed)"
    bad=1
  fi

  # The architecture is hardcoded in the extractor (build_uni2h), so the .bin
  # on its own is enough: no config.json, no HF licence step.
  log "--- UNI2-h weights"
  if [ -f "$MODEL/pytorch_model.bin" ]; then
    local sz; sz=$(stat -c%s "$MODEL/pytorch_model.bin")
    log "ok  $MODEL/pytorch_model.bin ($(numfmt --to=iec "$sz" 2>/dev/null || echo "$sz B"))"
    if [ "$sz" -lt 500000000 ]; then
      log "SUSPECT that is far too small for ViT-giant; likely an LFS pointer"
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
    bad=1
  fi

  log "--- reference cohort (vocabulary channel and labels must be the published ones)"
  [ -f "$REF/labels.csv" ] || { log "MISSING $REF/labels.csv"; bad=1; }
  [ -f "$SLIDES" ] || { log "MISSING slide list $SLIDES"; bad=1; }
  if [ -f "$V4_CONFIG" ]; then
    local v4d
    v4d=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["data_dir"])' "$V4_CONFIG")
    [ "$v4d" = "$REF" ] && log "ok  v4 data_dir   = $v4d" \
      || { log "MISMATCH v4 data_dir=$v4d but REF=$REF"; bad=1; }
    log "ok  v4 slide_list = $SLIDES"
  else
    log "warning: $V4_CONFIG not found; using SLIDES=$SLIDES unverified"
  fi
  # $REF/slides holds the whole inventory (687 dirs). The runner scores
  # SLIDES ∩ labels.csv ∩ {dirs with embeddings.npy and pattern_probs.npy}.
  if [ -f "$REF/labels.csv" ] && [ -f "$SLIDES" ]; then
    log "    .svs roots: ${SVS_ROOTS[*]}"
    python - "$REF" "$SLIDES" "$COHORT" "$SVS_MAP" "${SVS_ROOTS[@]}" <<'PY' || bad=1
import sys, pathlib, pandas as pd, numpy as np
ref, lst, out, svs_map = (pathlib.Path(a) for a in sys.argv[1:5])
roots = [pathlib.Path(r) for r in sys.argv[5:]]
allowed = {l.strip() for l in lst.read_text().splitlines() if l.strip()}
labels = set(pd.read_csv(ref / "labels.csv")["slide_id"].astype(str))
dirs = {d.name for d in (ref / "slides").iterdir() if d.is_dir()}
both = {s for s in dirs if (ref/"slides"/s/"embeddings.npy").exists()
                        and (ref/"slides"/s/"pattern_probs.npy").exists()}
cohort = sorted(allowed & labels & both)
print(f"[e4] inventory {len(dirs)} dirs | both channels {len(both)} | "
      f"slide list {len(allowed)} | labelled {len(labels)} | cohort {len(cohort)}")
out.write_text("\n".join(cohort) + "\n")
# resolve every cohort slide to a .svs across the roots (first root wins)
lookup = {}
for r in roots:
    found = sorted(r.rglob("*.svs"))
    print(f"[e4] {len(found):>5} .svs under {r}")
    for p in found:
        lookup.setdefault(p.stem, p)
# the two published channels must already agree row for row (the contract)
no_svs, disagree, rows = [], [], 0
for s in cohort:
    d = ref / "slides" / s
    if s not in lookup:
        no_svs.append(s)
    e = np.load(d / "embeddings.npy", mmap_mode="r").shape[0]
    p = np.load(d / "pattern_probs.npy", mmap_mode="r").shape[0]
    rows += p
    if e != p:
        disagree.append((s, e, p))
print(f"[e4] tiles in the cohort: {rows:,} (mean {rows/len(cohort):,.0f} per slide)")
svs_map.write_text("".join(f"{s}\t{lookup[s]}\n" for s in cohort if s in lookup))
print(f"[e4] {len(cohort)-len(no_svs)}/{len(cohort)} cohort slides resolved to a .svs")
if no_svs:
    kinds = {}
    for s in no_svs:
        k = s.split('.')[0].split('-')[-1]; kinds[k] = kinds.get(k, 0) + 1
    print(f"[e4] {len(no_svs)} cohort slides WITHOUT a .svs (by slide type: {kinds}),")
    print(f"     e.g. {no_svs[:3]}")
    print("     Find them with:  find /home/rapids/notebooks/slima -name '" + no_svs[0] + ".svs' 2>/dev/null")
    print("     then rerun with  EXTRA_SVS=/that/root bash run_e4_dgx.sh preflight")
if disagree:
    print(f"[e4] {len(disagree)} slides where published embeddings and pattern rows "
          f"differ, e.g. {disagree[:3]}")
sys.exit(0 if len(cohort) == 458 and not no_svs and not disagree else 1)
PY
    local n; n=$(wc -l < "$COHORT" 2>/dev/null || echo 0)
    [ "$n" -eq "$N_SLIDES" ] && log "ok  cohort of $n slides written to $COHORT" \
      || { log "EXPECTED $N_SLIDES slides in the cohort, derived $n"; bad=1; }
  fi

  log "--- tile manifest (the per-tile CSVs that pattern_probs.npy was built from)"
  if [ "${#COORDS_DIRS[@]}" -gt 0 ] && [ -s "$COHORT" ]; then
    log "    manifest dirs: ${COORDS_DIRS[*]}"
    python - "$REF" "$COHORT" "${COORDS_DIRS[@]}" <<'PY' || bad=1
import sys, pathlib, numpy as np, pandas as pd
ref, cohort = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
dirs = [pathlib.Path(d) for d in sys.argv[3:]]
ids = [l.strip() for l in cohort.read_text().splitlines() if l.strip()]
def find(s):
    for d in dirs:
        hits = (sorted(d.glob(f"{s}_tiles_*_v*.csv")) or sorted(d.glob(f"{s}_tiles_*.csv"))
                or sorted(d.glob(f"{s}_tiles.csv")))
        if hits:
            return hits[0]
    return None
XY = (("x", "y"), ("tile_x", "tile_y"), ("x0", "y0"), ("col_px", "row_px"))
def step(v):
    import math
    u = sorted(set(int(x) for x in v)); g = 0
    for a, b in zip(u, u[1:]): g = math.gcd(g, b - a)
    return g
missing, nocols, mismatch, badstep, ok = [], [], [], [], 0
shown = set()
per_dir = {d: [0, 0] for d in dirs}      # covered, row-exact
for s in ids:
    h = find(s)
    if h is None:
        missing.append(s); continue
    per_dir[h.parent][0] += 1
    df = pd.read_csv(h)
    if h.parent not in shown:
        print(f"[e4] columns ({h.name}): {list(df.columns)}")
        print(df.head(3).to_string()); shown.add(h.parent)
    cols = next(((cx, cy) for cx, cy in XY if cx in df.columns and cy in df.columns), None)
    if cols is None:
        nocols.append(h.name); continue
    n = int(np.load(ref/"slides"/s/"pattern_probs.npy", mmap_mode="r").shape[0])
    if len(df) != n:
        mismatch.append((s, len(df), n)); continue
    # unsized file names: the grid step of the coordinates must be 224
    if "_tiles_224" not in h.name and len(df) > 1:
        import math
        g = math.gcd(step(df[cols[0]]), step(df[cols[1]]))
        if g != 224:
            badstep.append((s, g)); continue
    per_dir[h.parent][1] += 1
    ok += 1
for d, (c, e) in per_dir.items():
    print(f"[e4] {d}: covers {c} cohort slides, {e} row-exact")
print(f"[e4] cohort slides with a manifest whose rows equal pattern_probs: {ok}/{len(ids)}")
if nocols:   print(f"[e4] {len(nocols)} CSVs without x/y columns, e.g. {nocols[:2]}")
if mismatch: print(f"[e4] {len(mismatch)} row-count mismatches, e.g. {mismatch[:3]}")
if badstep:  print(f"[e4] {len(badstep)} manifests whose coordinate grid step is not 224 px, e.g. {badstep[:3]}")
if missing:
    kinds = {}
    for s in missing:
        k = s.split('.')[0].split('-')[-1]; kinds[k] = kinds.get(k, 0) + 1
    print(f"[e4] {len(missing)} without a CSV (by slide type {kinds}), e.g. {missing[:2]}")
    print("     Their inference CSVs are elsewhere. Locate one with:")
    print(f"     find /home/rapids/notebooks/slima -name '{missing[0]}_tiles_*' 2>/dev/null")
    print("     then rerun with  COORDS=\"<dir1> <dir2>\" bash run_e4_dgx.sh preflight")
sys.exit(0 if ok == len(ids) else 1)
PY
  else
    log "MISSING manifest dirs (set COORDS=\"/dir1 /dir2\" to the per-tile CSV directories)"
    bad=1
  fi

  log "--- trial extraction (two slides on GPU; proves the tiling reproduces the counts)"
  if [ "$bad" -eq 0 ]; then
    local before after
    before=$(n_extracted)
    if [ "$before" -ge 2 ]; then
      log "ok  $before cohort slides already extracted in $OUT; trial not needed"
    else
      python -u "$EXTRACT" --encoder uni2h \
        --svs_dir "${SVS_ROOTS[@]}" --reference_dir "$REF" --out_dir "$OUT" \
        --uni2h_dir "$MODEL" --slide_list "$COHORT" --coords_dir "${COORDS_DIRS[@]}" --num_gpus 1 --max_slides 2 \
        > "$NB/e4_trial.log" 2>&1
      log "    trial exit $? -- last lines of $NB/e4_trial.log:"
      grep -v -E '^\s*$|Warning|warn\(' "$NB/e4_trial.log" | tail -25
      after=$(n_extracted)
      if [ "$after" -ge 2 ]; then
        log "ok  trial wrote $after slide(s) with matching tile counts"
      else
        log "TRIAL FAILED: no slide written. A [REFUSED] line above means the"
        log "     re-tiling does not reproduce pattern_probs.npy for that slide;"
        log "     an [ERR] line means openslide could not read the .svs."
        bad=1
      fi
    fi
  else
    log "skipped (fix the failures above first)"
  fi

  [ "$bad" -eq 0 ] && log "PREFLIGHT OK -- safe to run" \
                   || { log "PREFLIGHT FAILED -- fix the above before running"; return 1; }
}


run(){
  # 1. embeddings (resumable: existing embeddings.npy are skipped)
  if [ -f "$OUT/.extract_done" ]; then
    log "extraction already complete, skip"
  else
    log "extracting UNI2-h features -> $OUT (${NUM_GPUS:-all} GPU(s))"
    python -u "$EXTRACT" --encoder uni2h \
      --svs_dir "${SVS_ROOTS[@]}" --reference_dir "$REF" --out_dir "$OUT" \
      --uni2h_dir "$MODEL" --slide_list "$COHORT" --coords_dir "${COORDS_DIRS[@]}" \
      ${NUM_GPUS:+--num_gpus "$NUM_GPUS"}
    local n; n=$(n_extracted)
    [ "$n" -eq "$N_SLIDES" ] \
      || die "extracted $n/$N_SLIDES cohort slides; grep REFUSED/ERR in the log, then relaunch to resume"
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
  python - "$OUT" "$COHORT" <<'PY' || die "embedding dimension is not 1536 everywhere"
import sys, numpy as np, pathlib
root = pathlib.Path(sys.argv[1]) / "slides"
ids = [l.strip() for l in open(sys.argv[2]) if l.strip()]
dims = {np.load(root / s / "embeddings.npy", mmap_mode="r").shape[1] for s in ids}
print(f"[e4] embedding dims across cohort: {dims}")
sys.exit(0 if dims == {1536} else 1)
PY

  # 3. four conditions x 5 seeds x 2 protocols, same folds as the published run.
  #    The runner restricts itself to SLIDES ∩ labels ∩ dirs with both
  #    channels, which in $OUT is exactly the 458 (nothing else was extracted).
  log "preflight of the launcher (seeds 42/142/242)"
  python "$LAUNCHER" preflight --root "$ROOT" --runner "$RUNNER" \
    --data-dir "$OUT" --slide-list "$SLIDES" --stage first3 --gpus $TRAIN_GPUS \
    || die "launcher preflight"

  train
  bootstrap
}

train(){
  log "training protocols=[$TRAIN_PROTOCOLS] seeds=[$TRAIN_SEEDS] (6 genes x 4 conditions x 5 folds each)"
  python "$LAUNCHER" run --root "$ROOT" --runner "$RUNNER" \
    --data-dir "$OUT" --slide-list "$SLIDES" \
    --seeds $TRAIN_SEEDS --protocols $TRAIN_PROTOCOLS --gpus $TRAIN_GPUS \
    || die "run interrupted; relaunch the same command to resume"
  log "shard protocols=[$TRAIN_PROTOCOLS] seeds=[$TRAIN_SEEDS] complete"
}

bootstrap(){
  # 4. same bootstrap as the published table; needs all 1200 units
  python "$LAUNCHER" status --root "$ROOT" --runner "$RUNNER" \
    --data-dir "$OUT" --slide-list "$SLIDES" --seeds $SEEDS 2>/dev/null \
    | grep -q "^TOTAL 1200/1200" || die "grid incomplete; see: bash $0 status"
  log "hierarchical bootstrap"
  python "$BOOT" --results-dir "$ROOT" --multi-seed \
    --required-seeds 5 --n-boot $N_BOOT --out-dir "$NB/bootstrap_e4_uni2h" \
    | tee "$NB/bootstrap_e4_uni2h.log"

  log "DONE. Download to paper1_medical/data/ as e4_uni2h_*:"
  log "  $NB/bootstrap_e4_uni2h/luad_pooled_oof_aurocs_by_seed.csv"
  log "  $NB/bootstrap_e4_uni2h/luad_hierarchical_contrasts.csv"
  log "then locally:  python scripts/readjudicate_e4.py"
}


case "${1:-}" in
  preflight) preflight ;;
  status)    log "$(n_extracted)/$N_SLIDES cohort slides extracted in $OUT"
             [ -d "$ROOT" ] && python "$LAUNCHER" status --root "$ROOT" --runner "$RUNNER" \
               --data-dir "$OUT" --slide-list "$SLIDES" --seeds $SEEDS 2>/dev/null ;;
  run)       preflight && run || die "preflight failed, nothing launched" ;;
  train)     train ;;
  bootstrap) bootstrap ;;
  *) echo "usage: bash $0 {preflight|status|run|train|bootstrap}"; exit 2 ;;
esac
