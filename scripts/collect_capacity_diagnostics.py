"""Collect the fuzzy-measure capacity diagnostics of every FC-MIL fold.

The record runner writes, for each fitted fuzzy measure, g(empty), g(N) and
the total monotonicity violation over the 192 covering edges of the subset
lattice (FuzzyMeasure.capacity_diagnostics). This script gathers them from
the per-fold metrics JSONs into one CSV and prints a per-encoder summary.

    python3 collect_capacity_diagnostics.py /home/rapids/notebooks/slima \
        p1_fc_capacity_diagnostics.csv

Standard library only, so it runs on the DGX without a virtualenv.
"""
import csv
import json
import os
import re
import statistics
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "p1_fc_capacity_diagnostics.csv"
NAME = re.compile(r"^metrics_proposed_fuzzy_choquet_(\w+)_fold(\d+)\.json$")
UNIT = re.compile(r"/(patient|site)/seed_(\d+)/(\w+)$")
FIELDS = ("fuzzy_capacity_empty", "fuzzy_capacity_full",
          "fuzzy_monotonicity_violation")

rows = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in ("oof", ".git", "__pycache__")]
    for fn in filenames:
        m = NAME.match(fn)
        if not m:
            continue
        path = os.path.join(dirpath, fn)
        try:
            with open(path, encoding="utf-8") as fh:
                met = json.load(fh)
        except (OSError, ValueError):
            continue
        if not all(k in met for k in FIELDS):
            continue
        u = UNIT.search(dirpath.replace("\\", "/"))
        rows.append({
            "encoder": "uni2h" if "uni2h" in dirpath.lower() else "ctranspath",
            "results_root": dirpath.split("/patient/")[0].split("/site/")[0],
            "protocol": u.group(1) if u else "",
            "seed": u.group(2) if u else "",
            "gene": m.group(1),
            "fold": int(m.group(2)),
            "choquet_mode": met.get("choquet_mode", ""),
            "g_empty": met["fuzzy_capacity_empty"],
            "g_full": met["fuzzy_capacity_full"],
            "monotonicity_violation": met["fuzzy_monotonicity_violation"],
            "run_fingerprint": met.get("run_fingerprint", ""),
            "path": path,
        })

if not rows:
    sys.exit(f"no FC-MIL metrics with capacity diagnostics under {ROOT}")

with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (r["results_root"], r["protocol"],
                                            r["seed"], r["gene"], r["fold"])))


def q(xs):
    xs = sorted(xs)
    return (f"median {statistics.median(xs):.4f} "
            f"[{xs[0]:.4f}, {xs[-1]:.4f}]")


print(f"{len(rows)} folds -> {OUT}")
for root in sorted({r["results_root"] for r in rows}):
    sub = [r for r in rows if r["results_root"] == root]
    viol = [r["monotonicity_violation"] for r in sub]
    print(f"\n{root}  ({sub[0]['encoder']}, mode={sub[0]['choquet_mode']}, "
          f"{len(sub)} folds)")
    print("  g(empty)              ", q([r["g_empty"] for r in sub]))
    print("  g(N)                  ", q([r["g_full"] for r in sub]))
    print("  monotonicity violation", q(viol))
    print(f"  folds with violation > 0: {sum(v > 0 for v in viol)}/{len(viol)}"
          f"; > 1e-3: {sum(v > 1e-3 for v in viol)}/{len(viol)}")
