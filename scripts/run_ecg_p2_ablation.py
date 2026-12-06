#!/usr/bin/env python
"""P2: ontology ablation on PTB-XL (DGX plan, 8-nov-2026).

A diagnostic family F in {MI, HYP, CD, STTC} is removed from the 71-statement
source vocabulary and the superclass "any statement of F present" becomes the
target. The encoder (B2) still sees F in the raw 12-lead signal; the vocabulary
arm (B3) has lost F but keeps the correlated statements of the other families
(ST-T changes, conduction, hypertrophy...). The target is real, its position in
the ontology is known by construction, and n ~ 21,800 records / 18,900
patients, so every contrast is read at full power. For each family two
vocabularies are run:

    <F>_ablated  F's statement columns zeroed (test: what the rule reads when
                 the vocabulary has lost the atom but the signal has not)
    <F>_full     untouched vocabulary (positive control: the label is a
                 function of the vocabulary, so B3 and PI must saturate and
                 PI-B2 must read (ii-a) by construction)

B2 does not depend on the vocabulary, so it is trained once per family and its
OOF file is written under both target names (identical predictions; the
bootstrap treats targets independently).

This is a wrapper around the E9/E9b-patched run_ecg_domainC.py (imported as a
module: load_waveforms, train_eval, FOLD_GROUPS, resolve_root), so the four
conditions, the fold groups and the optimisation are byte-for-byte the ECG arm
of the paper. Put it next to run_ecg_domainC.py in paper1_nature/.

Outputs (DATA_ROOT/translatability/ecg/derived/domainC_p2/):
    oof/seed<S>/oof_<cond>_<F>_<variant>_fold<k>.csv   (bootstrap_crossdomain_contrasts.py layout)
    results_seed<S>.json, choquet_interactions_<target>_seed<S>.csv, p2_receipt_seed<S>.json

    python run_ecg_p2_ablation.py --smoke
    python run_ecg_p2_ablation.py --seed 42 --families MI HYP CD
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ecg_domainC as base  # noqa: E402  (E9/E9b-patched runner of record)

FAMILIES = ("MI", "HYP", "CD", "STTC")
KEY_COLS = ["patient_id", "strat_fold", "age", "sex", "filename_lr", "filename_hr"]


def family_map(ptbxl_dir: Path) -> pd.Series:
    """SCP code -> diagnostic_class (NORM, MI, STTC, CD, HYP) for diagnostic statements."""
    scp = pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1.0]
    return diag["diagnostic_class"].astype(str)


def family_labels(ptbxl_dir: Path, filenames: pd.Series, fam_of: pd.Series,
                  min_likelihood: float) -> pd.DataFrame:
    """One binary column per family, aligned to `filenames` (filename_lr).

    Follows the PTB-XL benchmark aggregation (Strodthoff et al. 2020): a record
    is positive for family F if any SCP code of F is present in scp_codes with
    likelihood >= min_likelihood (0 keeps every present code, as the benchmark).
    """
    db = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    db = db.set_index("filename_lr")
    codes = db["scp_codes"].apply(ast.literal_eval)
    out = {}
    for fam in FAMILIES:
        members = set(fam_of[fam_of == fam].index)
        out[fam] = codes.apply(
            lambda d: int(any(k in members and v >= min_likelihood for k, v in d.items()))
        )
    lab = pd.DataFrame(out)
    missing = ~filenames.isin(lab.index)
    if missing.any():
        sys.exit(f"{int(missing.sum())} records of the membership parquet are not in ptbxl_database.csv")
    return lab.loc[filenames.to_numpy()].reset_index(drop=True)


def ablate(P: np.ndarray, stmt_cols: list[str], fam_of: pd.Series, fam: str) -> tuple[np.ndarray, list[str]]:
    cols = [c for c in stmt_cols if fam_of.get(c) == fam]
    if not cols:
        sys.exit(f"no vocabulary column belongs to family {fam}; statement columns: {stmt_cols}")
    idx = [stmt_cols.index(c) for c in cols]
    Pa = P.copy()
    Pa[:, idx] = 0.0
    return Pa, cols


def write_oof(path: Path, keys: pd.DataFrame, te_mask: np.ndarray, target: str, cond: str,
              fold: int, y: np.ndarray, prob: np.ndarray) -> None:
    assert len(prob) == int(te_mask.sum()), (len(prob), int(te_mask.sum()))
    pd.DataFrame({
        "record_id": keys.index.to_numpy()[te_mask].astype(str),
        "patient_id": keys["patient_id"].to_numpy()[te_mask].astype(int).astype(str),
        "target": target, "condition": cond, "fold": int(fold),
        "label": y[te_mask].astype(int), "prob": np.asarray(prob, dtype=float),
    }).to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--families", nargs="+", default=["MI", "HYP", "CD"], choices=FAMILIES)
    ap.add_argument("--variants", nargs="+", default=["ablated", "full"], choices=("ablated", "full"))
    ap.add_argument("--seed", type=int, default=base.SEED)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-likelihood", type=float, default=0.0,
                    help="SCP likelihood threshold for a code to count (0 = benchmark aggregation)")
    ap.add_argument("--out-name", default="domainC_p2")
    ap.add_argument("--smoke", action="store_true", help="1 fold group, 1500 records, 3 epochs")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  seed: {args.seed}")

    ecg_root = base.resolve_root(args.data_root)
    ptbxl_dir = ecg_root / "ptb-xl"
    memb_path = ecg_root / "derived" / "scp_membership.parquet"
    if not memb_path.exists():
        sys.exit(f"missing {memb_path}")
    out_dir = ecg_root / "derived" / (args.out_name + ("_smoke" if args.smoke else ""))
    oof_dir = out_dir / "oof" / f"seed{args.seed}"
    oof_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(memb_path)
    stmt_cols = [c for c in df.columns if c not in KEY_COLS]
    keys = df[KEY_COLS].copy()
    fam_of = family_map(ptbxl_dir)
    in_vocab = {f: [c for c in stmt_cols if fam_of.get(c) == f] for f in FAMILIES}
    print("vocabulary columns per family:", {f: len(v) for f, v in in_vocab.items()},
          f"of {len(stmt_cols)} statements")

    if args.smoke:
        df = df.iloc[:1500].copy(); keys = keys.iloc[:1500].copy()
        folds_to_run = [5]
        args.epochs = min(args.epochs, 3)
    else:
        folds_to_run = list(base.FOLD_GROUPS)
    limit = 1500 if args.smoke else None

    print(f"loading {len(df)} waveforms from {ptbxl_dir} ...")
    X = base.load_waveforms(ptbxl_dir, keys["filename_lr"], limit)
    P = df[stmt_cols].to_numpy(dtype=np.float32)[: len(X)]
    keys = keys.iloc[: len(X)].copy()
    Y = family_labels(ptbxl_dir, keys["filename_lr"], fam_of, args.min_likelihood)
    Xt = torch.from_numpy(X)

    results, interactions = {}, {}
    receipt = {
        "seed": args.seed, "families": args.families, "variants": args.variants,
        "min_likelihood": args.min_likelihood, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "fold_groups": {str(k): v for k, v in base.FOLD_GROUPS.items()},
        "n_records": int(len(X)), "n_statements": len(stmt_cols),
        "ablated_columns": {}, "prevalence": {},
        "base_runner_sha256": hashlib.sha256((HERE / "run_ecg_domainC.py").read_bytes()).hexdigest(),
        "this_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    t_start = time.time()
    for fam in args.families:
        y = Y[fam].to_numpy(dtype=np.float32)
        yt = torch.from_numpy(y)
        receipt["prevalence"][fam] = {"prev": float(y.mean()), "n_pos": int(y.sum())}
        print(f"\n=== family {fam}: prev {y.mean():.3f}, n_+={int(y.sum())}, "
              f"{len(in_vocab[fam])} vocabulary columns ===")
        P_by_variant = {}
        if "ablated" in args.variants:
            Pa, cols = ablate(P, stmt_cols, fam_of, fam)
            receipt["ablated_columns"][fam] = cols
            P_by_variant["ablated"] = torch.from_numpy(Pa)
        if "full" in args.variants:
            P_by_variant["full"] = torch.from_numpy(P)
        targets = {v: f"{fam}_{v}" for v in P_by_variant}
        per = {t: {c: [] for c in ["B2", "B3", "PI", "FC"]} for t in targets.values()}
        inter_acc = {t: None for t in targets.values()}

        for gf in folds_to_run:
            te_mask = keys["strat_fold"].isin(base.FOLD_GROUPS[gf]).to_numpy()
            tr_mask = ~te_mask
            # B2 once per family (vocabulary-free), written under every target name
            t0 = time.time()
            auroc, _, prob = base.train_eval(
                "B2", Xt[tr_mask], P_by_variant[next(iter(P_by_variant))][tr_mask], yt[tr_mask],
                Xt[te_mask], P_by_variant[next(iter(P_by_variant))][te_mask], yt[te_mask],
                args.epochs, args.batch_size, args.lr, device)
            for t in targets.values():
                per[t]["B2"].append(float(auroc))
                write_oof(oof_dir / f"oof_B2_{t}_fold{gf}.csv", keys, te_mask, t, "B2", gf, y, prob)
            print(f"  fold{gf} B2: AUROC {auroc:.3f} ({time.time()-t0:.0f}s)", flush=True)
            for v, Pt in P_by_variant.items():
                t = targets[v]
                for c in ("B3", "PI", "FC"):
                    t0 = time.time()
                    auroc, inter, prob = base.train_eval(
                        c, Xt[tr_mask], Pt[tr_mask], yt[tr_mask],
                        Xt[te_mask], Pt[te_mask], yt[te_mask],
                        args.epochs, args.batch_size, args.lr, device)
                    per[t][c].append(float(auroc))
                    write_oof(oof_dir / f"oof_{c}_{t}_fold{gf}.csv", keys, te_mask, t, c, gf, y, prob)
                    print(f"  fold{gf} {c} [{v}]: AUROC {auroc:.3f} ({time.time()-t0:.0f}s)", flush=True)
                    if c == "FC" and inter is not None:
                        inter_acc[t] = inter if inter_acc[t] is None else inter_acc[t] + inter

        for t in targets.values():
            means = {c: float(np.mean(v)) for c, v in per[t].items()}
            results[t] = {"mean": means, "sd": {c: float(np.std(v)) for c, v in per[t].items()},
                          "folds": per[t], "signature": base.regime_signature(means)
                          if hasattr(base, "regime_signature") else None}
            print(f"  -> {t}: " + "  ".join(f"{c} {m:.3f}" for c, m in means.items())
                  + f"  | PI-B2 {means['PI']-means['B2']:+.3f}  FC-PI {means['FC']-means['PI']:+.3f}")
            if inter_acc[t] is not None:
                I = inter_acc[t] / len(folds_to_run)
                pairs = [(stmt_cols[a], stmt_cols[b], float(I[a, b]))
                         for a in range(len(stmt_cols)) for b in range(a + 1, len(stmt_cols))]
                pairs.sort(key=lambda r: abs(r[2]), reverse=True)
                interactions[t] = pairs[:25]
                pd.DataFrame(pairs[:25], columns=["stmt_a", "stmt_b", "interaction"]).to_csv(
                    out_dir / f"choquet_interactions_{t}_seed{args.seed}.csv", index=False)

    tag = f"_seed{args.seed}" + ("_smoke" if args.smoke else "")
    (out_dir / f"results{tag}.json").write_text(json.dumps(results, indent=2))
    receipt["wall_seconds"] = round(time.time() - t_start)
    (out_dir / f"p2_receipt{tag}.json").write_text(json.dumps(receipt, indent=2))
    print(f"\nwrote {out_dir}/results{tag}.json and {oof_dir} ({receipt['wall_seconds']}s)")


if __name__ == "__main__":
    main()
