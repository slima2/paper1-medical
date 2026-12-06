#!/usr/bin/env python3
"""Check that pattern_probs.npy has the canonical column order on every slide.

Canonical order (model output index, the one every result must respect):

    0 micropapillary  1 cribriform  2 papillary  3 lepidic  4 solid  5 acinar

The per-tile CSVs that pattern_probs.npy was built from come in two flavours:

    diagnostic (DX1)  inference_results_v2_ctranspath_fast/<id>_tiles_224_v2.csv
                      columns named with WRONG_ID2LABEL (alphabetical names) but
                      written in model-output order, i.e. positionally canonical
                      (PATTERN_REMAP_4_apr_2026)
    frozen (BS/TS)    inference_pipeline_6gpu/<id>_tiles.csv
                      correct names, canonical order

prepare_benchmark_inputs.py selected the probability columns BY NAME in the
alphabetical order, which is harmless for the first flavour and would permute
the second. This script finds, for each slide, which CSV column each column of
pattern_probs.npy equals, translates it to the true class, and reports whether
the slide is canonical.

    python audit_pattern_order.py \
        --reference /home/rapids/notebooks/slima/data \
        --slide-list e4_cohort_slides.txt \
        --coords-dir /home/rapids/notebooks/slima/outputs/inference_results_v2_ctranspath_fast \
                     /home/rapids/notebooks/slima/outputs/inference_pipeline_6gpu \
        --out pattern_order_audit.csv

Exit code 0 only if every slide is canonical.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL = ["micropapillary", "cribriform", "papillary", "lepidic", "solid", "acinar"]

# WRONG_ID2LABEL name -> true class, for the diagnostic CSVs only
NAME_REMAP = {
    "acinar": "micropapillary",
    "lepidic": "cribriform",
    "micropapillary": "papillary",
    "mucinous": "lepidic",
    "papillary": "solid",
    "solid": "acinar",
}


def find_csv(dirs, s):
    for d in dirs:
        hits = (sorted(d.glob(f"{s}_tiles_*_v*.csv")) or sorted(d.glob(f"{s}_tiles_*.csv"))
                or sorted(d.glob(f"{s}_tiles.csv")))
        if hits:
            return hits[0]
    return None


def true_class(csv_name: str, col: str) -> str:
    name = col[len("prob_"):]
    return NAME_REMAP.get(name, name) if "_tiles_224_v" in csv_name else name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--slide-list", type=Path, required=True)
    ap.add_argument("--coords-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("pattern_order_audit.csv"))
    ap.add_argument("--atol", type=float, default=1e-3)
    args = ap.parse_args()

    ids = [l.strip() for l in args.slide_list.read_text().splitlines() if l.strip()]
    rows = []
    for i, s in enumerate(ids, 1):
        kind = s.split(".")[0].split("-")[-1]
        P = np.load(args.reference / "slides" / s / "pattern_probs.npy")
        csv = find_csv(args.coords_dir, s)
        if csv is None:
            rows.append(dict(slide_id=s, kind=kind, status="NO_CSV")); continue
        df = pd.read_csv(csv)
        cols = [c for c in df.columns if c.startswith("prob_")]
        if len(df) != P.shape[0]:
            rows.append(dict(slide_id=s, kind=kind, status="ROWS_DIFFER")); continue
        order = []
        for j in range(P.shape[1]):
            m = [c for c in cols if np.allclose(P[:, j], df[c].to_numpy(np.float32), atol=args.atol)]
            order.append(true_class(csv.name, m[0]) if len(m) == 1 else
                         ("?" if not m else "ambiguous:" + "|".join(m)))
        status = "canonical" if order == CANONICAL else "PERMUTED"
        rows.append(dict(slide_id=s, kind=kind, csv=csv.name, status=status,
                         order=",".join(order)))
        if i % 50 == 0:
            print(f"  {i}/{len(ids)}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"\ncanonical: {CANONICAL}")
    print(out.groupby(["kind", "status"]).size().to_string())
    bad = out[out.status != "canonical"]
    if len(bad):
        print(f"\n{len(bad)} non-canonical slides. Distinct orders found:")
        for o, n in Counter(bad.get("order", pd.Series(dtype=str)).fillna(bad.status)).most_common():
            print(f"  {n:4d}  {o}")
    print(f"\nper-slide detail: {args.out}")
    return 0 if bad.empty else 1


if __name__ == "__main__":
    sys.exit(main())
