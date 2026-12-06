#!/usr/bin/env python
"""Late-fusion diagnostic on existing OOF predictions (no training).

P1 showed that on the real LUAD features the concat head (PI) and the Choquet
head (FC) read almost none of the vocabulary channel even when B3 reads it at
0.82: the rank average of the B2 and B3 OOF scores (LF) reached 0.87 where PI
gave 0.79 and FC 0.75. This script applies the same parameter-free late fusion
to any results directory written by pattern_informed_abmil_benchmark_v2, so
the real LUAD targets can be checked for additive complementarity with a
reader that is known to extract it.

LF is a diagnostic, not a model: it combines two already-trained arms with a
fixed rule (per-fold percentile ranks, averaged), so it has no fitted
parameters and no leakage beyond what B2 and B3 already have.

    python late_fusion_oof.py --results /path/to/results --genes TP53 EGFR KRAS

Finds oof_<condition>_<gene>_fold<k>.csv at any depth below --results (the
LUAD layout is <results>/<protocol>/seed_<s>/<gene>/oof/...; point --results at
one protocol directory), pools folds and seeds per gene, and reports point
AUROC for B2, B3, PI, FC, LF plus patient-bootstrap CIs for LF-B2,
LF-max(B2,B3) and LF-PI.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

CONDS = {"B2": "baseline2_abmil_embeddings", "B3": "baseline3_abmil_patterns",
         "PI": "proposed_abmil_concat", "FC": "proposed_fuzzy_choquet"}


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load(results: Path, gene: str) -> dict[str, pd.DataFrame] | None:
    out = {}
    for short, long in CONDS.items():
        # any depth: results/oof/..., results/oof/seed*/..., results/<protocol>/seed_*/<gene>/oof/...
        files = sorted(set(glob.glob(str(results / "**" / f"oof_{long}_{gene}_fold*.csv"), recursive=True)))
        if not files:
            return None
        frames = []
        for f in files:
            p = Path(f)
            seed = next((part for part in p.parts if part.startswith("seed")), "seed0")
            fold = p.stem.rsplit("fold", 1)[1]
            frames.append(pd.read_csv(f).assign(unit=f"{seed}_f{fold}"))
        out[short] = pd.concat(frames, ignore_index=True)
    return out


def table(oof: dict) -> pd.DataFrame:
    """One row per (slide, unit) with label, the four scores and their per-unit ranks."""
    m = None
    for c, f in oof.items():
        f = f[["slide_id", "unit", "label", "prob"]].rename(columns={"prob": c})
        m = f if m is None else m.merge(f, on=["slide_id", "unit", "label"], how="inner")
    for c in CONDS:
        m[f"r_{c}"] = m.groupby("unit")[c].rank(pct=True)
    m["LF"] = (m["r_B2"] + m["r_B3"]) / 2
    m["pid"] = m["slide_id"].str[:12]
    return m


def bootstrap(m: pd.DataFrame, n_boot: int, rng) -> dict:
    codes, pids = pd.factorize(m["pid"])
    rows_of = [np.flatnonzero(codes == i) for i in range(len(pids))]
    keys = ["B2", "B3", "PI", "FC", "LF"]
    y = m["label"].to_numpy()
    cols = {k: m[k].to_numpy(dtype=float) for k in keys}
    point = {k: auroc(y, cols[k]) for k in keys}
    point["max23"] = max(point["B2"], point["B3"])
    draws = {k: [] for k in keys + ["max23"]}
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(pids), len(pids))])
        d = {k: auroc(y[idx], cols[k][idx]) for k in keys}
        d["max23"] = max(d["B2"], d["B3"])
        for k in d:
            draws[k].append(d[k])
    draws = {k: np.asarray(v) for k, v in draws.items()}
    out = {"point": point, "ci": {}}
    for name, (a, b) in {"LF-B2": ("LF", "B2"), "LF-max(B2,B3)": ("LF", "max23"),
                         "LF-PI": ("LF", "PI"), "PI-B2": ("PI", "B2")}.items():
        d = draws[a] - draws[b]
        out["ci"][name] = (point[a] - point[b], float(np.nanpercentile(d, 2.5)),
                           float(np.nanpercentile(d, 97.5)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--genes", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(12345)
    rows = []
    for gene in args.genes:
        oof = load(args.results, gene)
        if oof is None:
            print(f"[missing] {gene}")
            continue
        m = table(oof)
        b = bootstrap(m, args.n_boot, rng)
        row = {"gene": gene, "n_slides": m["slide_id"].nunique(),
               "n_patients": m["pid"].nunique(), "units": m["unit"].nunique()}
        row.update({f"auroc_{k}": round(v, 4) for k, v in b["point"].items() if k != "max23"})
        for name, (p, lo, hi) in b["ci"].items():
            row[name] = round(p, 4); row[f"{name}_lo"] = round(lo, 4); row[f"{name}_hi"] = round(hi, 4)
        rows.append(row)
        print(f"{gene:8s} B2 {row['auroc_B2']:.3f}  B3 {row['auroc_B3']:.3f}  PI {row['auroc_PI']:.3f}  "
              f"FC {row['auroc_FC']:.3f}  LF {row['auroc_LF']:.3f} | "
              f"LF-max(B2,B3) {row['LF-max(B2,B3)']:+.3f} [{row['LF-max(B2,B3)_lo']:+.3f}, {row['LF-max(B2,B3)_hi']:+.3f}]"
              f"  LF-PI {row['LF-PI']:+.3f} [{row['LF-PI_lo']:+.3f}, {row['LF-PI_hi']:+.3f}]")
    if rows and args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
