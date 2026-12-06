"""Do the learned Choquet interactions reproduce across seeds in LUAD?

The paper reads the sign of an interaction index directly, on the grounds
that it is a parameter of the fitted measure rather than a difference
between AUROCs, so the patient bootstrap has nothing to say about it. That
is true and it is not sufficient: a parameter still has to be identified.
The PTB-XL ontology ablation shows it is not, wherever the vocabulary
channel saturates. This asks the same question of the cohort the paper is
actually about, using the measures the published v3 run already wrote --
no retraining, and nothing read that is not already on disk.

Each run writes best_val.fuzzy_interactions per gene, protocol, seed and
fold. A seed's index is the mean over its folds; the question is whether
the seeds then agree on the sign.

    python luad_interaction_stability.py \
        --results-root .../results_luad_v4_fusion_v3_bag [--out stability.csv]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

PATH = re.compile(
    r"(?P<protocol>patient|site)[/\\]seed_(?P<seed>\d+)[/\\](?P<gene>[A-Z0-9]+)[/\\]"
    r"metrics_proposed_fuzzy_choquet_(?P=gene)_fold(?P<fold>\d+)\.json$")

# "mucinous" is not one of the six ANORAK growth patterns. If it appears as a
# key, the run wrote the pre-correction alphabetical names and its pair labels
# are a permutation of the real ones, so nothing below can be read by name.
LEGACY_MARKER = "mucinous"


def canonical(key: str) -> str:
    for sep in ("\u00d7", "x", "*", "_"):
        if sep in key:
            parts = [p.strip() for p in key.split(sep) if p.strip()]
            if len(parts) == 2:
                return " \u00d7 ".join(sorted(parts))
    return key


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("luad_interaction_stability.csv"))
    args = ap.parse_args()

    # (protocol, gene, pair, seed) -> the folds of that seed
    folds: dict[tuple, list[float]] = defaultdict(list)
    n_files = 0
    for f in sorted(args.results_root.rglob("metrics_proposed_fuzzy_choquet_*.json")):
        m = PATH.search(str(f))
        if not m:
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        best = d.get("best_val", d)
        inter = best.get("fuzzy_interactions")
        if not inter:
            continue
        if any(LEGACY_MARKER in k for k in inter):
            raise SystemExit(
                f"{f} uses the pre-correction pattern names; its pair labels are "
                "permuted and cannot be read by name (relabel first)")
        n_files += 1
        for k, val in inter.items():
            folds[(m["protocol"], m["gene"], canonical(k), int(m["seed"]))].append(
                float(val))

    if not n_files:
        raise SystemExit(f"no metrics file with a fuzzy measure under {args.results_root}")

    seed_level = pd.DataFrame(
        [{"protocol": p, "gene": g, "pair": pr, "seed": s,
          "index": sum(v) / len(v), "n_folds": len(v)}
         for (p, g, pr, s), v in folds.items()])

    rows = []
    for (p, g, pr), b in seed_level.groupby(["protocol", "gene", "pair"]):
        pos = int((b["index"] > 0).sum())
        n = len(b)
        rows.append({
            "protocol": p, "gene": g, "pair": pr,
            "mean_index": b["index"].mean(), "sd_across_seeds": b["index"].std(),
            "n_seeds": n, "seeds_positive": pos,
            "sign_agreement": max(pos, n - pos),
            "unanimous": max(pos, n - pos) == n,
        })
    out = pd.DataFrame(rows)
    out["abs_mean"] = out["mean_index"].abs()
    out = out.sort_values(["protocol", "gene", "abs_mean"], ascending=[True, True, False])
    out.to_csv(args.out, index=False)

    n_seeds = int(out["n_seeds"].max())
    print(f"{n_files} metrics files, {n_seeds} seeds, "
          f"{out['pair'].nunique()} pairs per gene and protocol\n")

    print("strongest pair per gene and protocol, and whether the seeds agree on it")
    for (p, g), b in out.groupby(["protocol", "gene"]):
        top = b.iloc[0]
        mark = "unanimous" if top.unanimous else \
            f"SPLIT {top.seeds_positive}/{top.n_seeds} positive"
        print(f"  {p:<8}{g:<7}{top.pair:<28}{top.mean_index:+.4f}"
              f"  sd {top.sd_across_seeds:.4f}  {mark}")

    tot = len(out)
    una = int(out["unanimous"].sum())
    print(f"\nacross all {tot} gene x protocol x pair cells, the {n_seeds} seeds "
          f"agree on the sign in {una} ({una / tot:.0%})")

    kras = out[(out["gene"] == "KRAS")
               & (out["pair"].str.contains("lepidic")
                  & out["pair"].str.contains("solid"))]
    if len(kras):
        print("\nthe pair the KRAS read names:")
        for r in kras.itertuples():
            mark = "unanimous" if r.unanimous else \
                f"SPLIT {r.seeds_positive}/{r.n_seeds} positive"
            print(f"  {r.protocol:<8}{r.pair}  {r.mean_index:+.4f}"
                  f"  sd {r.sd_across_seeds:.4f}  {mark}")
        print("  The published read does not rest on this sign alone; the "
              "conditional co-activation test is what decides it, and it fails.")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
