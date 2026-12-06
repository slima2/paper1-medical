#!/usr/bin/env python
"""Build a merged results tree for bootstrap_luad_contrasts.py --multi-seed.

B2 and B3 come from the published v4 run, PI and FC from the v3 fusion re-run,
unit by unit (<protocol>/seed_<s>/<gene>/). bootstrap_luad_contrasts.py checks
that every metrics JSON carries the run_fingerprint of its unit receipt and
that script_sha256 / method_fingerprint are unique across the tree, so the
merged tree gets its own receipt:

    method_fingerprint = sha256("v4:" + v4.method_fingerprint + "|v3:" + v3.method_fingerprint)
    script_sha256      = sha256("v4:" + v4.script_sha256      + "|v3:" + v3.script_sha256)
    run_fingerprint    = sha256(method_fingerprint + ":" + protocol + ":" + seed)

Metrics JSONs are copied with run_fingerprint rewritten to the merged value and
the original kept under source_run_fingerprint / source_run; OOF CSVs are
symlinked untouched. Both source receipts are embedded in run_config.json
under "merged_from", and merge_manifest.json lists every file and its origin.
The cohort fingerprint must be identical in both sources. unit_seed receipts
match by construction (both runs derive them from seed, protocol, gene, fold,
condition).

    python merge_fusion_tree.py --v4 results_luad_robustness_v4 \
        --v3 results_luad_fusion_v3_bag --out results_luad_v4_fusion_v3_bag
    python bootstrap_luad_contrasts.py --results-dir results_luad_v4_fusion_v3_bag \
        --multi-seed --out-dir bootstrap_v4_fusion_v3_bag
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

V4_CONDS = ("baseline2_abmil_embeddings", "baseline3_abmil_patterns")
V3_CONDS = ("proposed_abmil_concat", "proposed_fuzzy_choquet")
PROV_KEYS = ("script_sha256", "method_fingerprint", "cohort_fingerprint", "run_fingerprint",
             "script_path", "results_dir")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def copy_metrics(src: Path, dst: Path, run_fp: str, origin: str) -> None:
    m = json.loads(src.read_text(encoding="utf-8"))
    m["source_run_fingerprint"] = m.get("run_fingerprint", "")
    m["source_run"] = origin
    m["run_fingerprint"] = run_fp
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(m), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v4", type=Path, required=True)
    ap.add_argument("--v3", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-complete", action="store_true",
                    help="skip units whose v3 half is incomplete instead of failing")
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    manifest, skipped, units = [], [], []
    method_fps, script_shas = set(), set()
    for cfg4_path in sorted(args.v4.glob("*/seed_*/*/run_config.json")):
        unit = cfg4_path.parent
        rel = unit.relative_to(args.v4)             # protocol/seed_s/gene
        gene = unit.name
        v3_unit = args.v3 / rel
        cfg3_path = v3_unit / "run_config.json"
        cfg4 = json.loads(cfg4_path.read_text(encoding="utf-8"))
        n_folds = int(cfg4.get("n_folds", 5))
        files = []   # (base, relname, origin)
        for cond in V4_CONDS:
            for f in range(n_folds):
                files.append((unit, f"oof/oof_{cond}_{gene}_fold{f}.csv", "v4"))
                files.append((unit, f"metrics_{cond}_{gene}_fold{f}.json", "v4"))
        for cond in V3_CONDS:
            for f in range(n_folds):
                files.append((v3_unit, f"oof/oof_{cond}_{gene}_fold{f}.csv", "v3"))
                files.append((v3_unit, f"metrics_{cond}_{gene}_fold{f}.json", "v3"))
        missing = [str(b / n) for b, n, _ in files if not (b / n).exists()]
        if not cfg3_path.exists():
            missing.append(str(cfg3_path))
        if missing:
            if args.require_complete:
                skipped.append({"unit": str(rel), "missing": len(missing)})
                continue
            raise SystemExit(f"{rel}: {len(missing)} files missing, e.g. {missing[0]}")

        cfg3 = json.loads(cfg3_path.read_text(encoding="utf-8"))
        for key in ("split_mode", "seed", "n_folds", "cohort_fingerprint", "slide_list"):
            if cfg4.get(key) != cfg3.get(key):
                raise SystemExit(f"{rel}: {key} differs between v4 ({cfg4.get(key)}) "
                                 f"and v3 ({cfg3.get(key)})")
        if cfg4.get("genes") != cfg3.get("genes"):
            raise SystemExit(f"{rel}: genes differ ({cfg4.get('genes')} vs {cfg3.get('genes')})")
        # source metrics must themselves be valid against their own receipts
        for b, n, origin in files:
            if n.endswith(".json"):
                m = json.loads((b / n).read_text(encoding="utf-8"))
                expect = (cfg4 if origin == "v4" else cfg3).get("run_fingerprint")
                if m.get("run_fingerprint") != expect:
                    raise SystemExit(f"{rel}: {n} does not match its {origin} receipt")

        method_fp = sha(f"v4:{cfg4['method_fingerprint']}|v3:{cfg3['method_fingerprint']}")
        script_sha = sha(f"v4:{cfg4['script_sha256']}|v3:{cfg3['script_sha256']}")
        run_fp = sha(f"{method_fp}:{cfg4['split_mode']}:{cfg4['seed']}")
        method_fps.add(method_fp); script_shas.add(script_sha)

        out_unit = args.out / rel
        for b, n, origin in files:
            if n.endswith(".json"):
                copy_metrics(b / n, out_unit / n, run_fp, origin)
            else:
                link(b / n, out_unit / n)
            manifest.append({"unit": str(rel), "file": n, "from": origin,
                             "source": str((b / n).resolve())})
        merged = dict(cfg4)
        merged.update({
            "method_fingerprint": method_fp,
            "script_sha256": script_sha,
            "run_fingerprint": run_fp,
            "results_dir": str(out_unit.resolve()),
            "script_path": "merge_fusion_tree.py",
            "merged_tree": True,
            "merged_conditions": {"v4": list(V4_CONDS), "v3": list(V3_CONDS)},
            "merged_from": {
                "v4": {k: cfg4.get(k) for k in PROV_KEYS},
                "v3": {k: cfg3.get(k) for k in PROV_KEYS
                       + ("choquet_mode", "runner_variant", "choquet_max_tiles")},
            },
        })
        out_unit.mkdir(parents=True, exist_ok=True)
        (out_unit / "run_config.json").write_text(json.dumps(merged, indent=1), encoding="utf-8")
        for extra in ("unit_manifest.csv", "fold_audit.csv"):
            if (unit / extra).exists():
                shutil.copy2(unit / extra, out_unit / extra)
        units.append(str(rel))

    if len(method_fps) > 1 or len(script_shas) > 1:
        print(f"WARNING: {len(method_fps)} method fingerprints / {len(script_shas)} script "
              f"hashes across units; bootstrap_luad_contrasts.py will refuse the tree.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "merge_manifest.json").write_text(json.dumps(
        {"v4": str(args.v4.resolve()), "v3": str(args.v3.resolve()),
         "v4_conditions": V4_CONDS, "v3_conditions": V3_CONDS,
         "method_fingerprints": sorted(method_fps), "script_sha256": sorted(script_shas),
         "units": units, "skipped": skipped, "files": manifest}, indent=1),
        encoding="utf-8")
    print(f"merged {len(units)} units into {args.out}; skipped {len(skipped)}; "
          f"method fingerprints: {len(method_fps)}, script hashes: {len(script_shas)}")


if __name__ == "__main__":
    main()
