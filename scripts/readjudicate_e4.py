"""Re-adjudicate the LUAD table against a stronger encoder (E4, UNI2-h).

Run after the DGX job lands, with the two E4 CSVs in data/:
    data/e4_uni2h_pooled_oof_aurocs_by_seed.csv
    data/e4_uni2h_hierarchical_contrasts.csv

    python scripts/readjudicate_e4.py

The question E4 asks is whether the encoder was the ceiling. The question it
can accidentally answer is whether the paper's central claim still holds, so
this script reports both and names the sentences that would have to change.
Three things can break, in increasing order of how much rewriting they cost:

  1. TP53 crosses 0.70 and the Conclusive band is no longer empty.
  2. A fusion contrast that was unresolved now excludes zero, which would
     fill a regime cell the paper reports as empty.
  3. The B3-B2 reads flip, which would move a gene between regimes.

Nothing here edits the manuscript. It prints a verdict and exits non-zero if
the paper as written no longer matches the data, so it can gate a rebuild.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GENES = ["TP53", "EGFR", "STK11", "KEAP1", "KRAS", "RBM10"]
CONDITIONS = ["B2", "B3", "PI", "FC"]
CONCLUSIVE = 0.70   # Methods, eq:conclusive_verdict
MARGIN = 0.02       # equivalence margin

OLD_AUROC = DATA / "luad_pooled_oof_aurocs_by_seed.csv"
OLD_CONTRAST = DATA / "luad_hierarchical_contrasts.csv"
NEW_AUROC = DATA / "e4_uni2h_pooled_oof_aurocs_by_seed.csv"
NEW_CONTRAST = DATA / "e4_uni2h_hierarchical_contrasts.csv"


def means(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    return (d.groupby(["protocol", "gene", "condition"])["pooled_oof_auroc"]
             .agg(["mean", "std", "count"]).round(4))


def best(m: pd.DataFrame, gene: str) -> tuple[float, str, str]:
    """Highest mean AUROC for a gene over conditions and protocols."""
    rows = [(m.loc[(p, gene, c), "mean"], p, c)
            for p in ("patient", "site") for c in CONDITIONS
            if (p, gene, c) in m.index]
    return max(rows)


def main() -> int:
    missing = [p.name for p in (NEW_AUROC, NEW_CONTRAST) if not p.exists()]
    if missing:
        print("E4 results are not here yet. Expected in data/:")
        for n in missing:
            print(f"  {n}")
        print("\nOn the DGX these are produced by scripts/run_e4_dgx.sh as")
        print("  bootstrap_e4_uni2h/luad_pooled_oof_aurocs_by_seed.csv")
        print("  bootstrap_e4_uni2h/luad_hierarchical_contrasts.csv")
        return 0

    old, new = means(OLD_AUROC), means(NEW_AUROC)
    oc = pd.read_csv(OLD_CONTRAST).set_index(["protocol", "gene", "contrast"])
    nc = pd.read_csv(NEW_CONTRAST).set_index(["protocol", "gene", "contrast"])
    breaks: list[str] = []

    # --- what the encoder actually bought -------------------------------
    print("=" * 72)
    print("B2 (embedding alone): CTransPath 512-d -> UNI2-h 1536-d")
    print("=" * 72)
    print(f"{'gene':<8}{'protocol':<10}{'old':>8}{'new':>8}{'delta':>9}")
    for g in GENES:
        for p in ("patient", "site"):
            if (p, g, "B2") not in new.index:
                continue
            o, n = old.loc[(p, g, "B2"), "mean"], new.loc[(p, g, "B2"), "mean"]
            print(f"{g:<8}{p:<10}{o:>8.3f}{n:>8.3f}{n - o:>+9.3f}")

    # --- 1. the Conclusive band -----------------------------------------
    print("\n" + "=" * 72)
    print(f"Is the Conclusive band still empty?  (threshold {CONCLUSIVE})")
    print("=" * 72)
    crossed = []
    for g in GENES:
        b, p, c = best(new, g)
        flag = "  <-- CROSSES" if b >= CONCLUSIVE else ""
        print(f"{g:<8}best {b:.3f}  ({c}, {p}-preserved){flag}")
        if b >= CONCLUSIVE:
            crossed.append((g, b, c, p))
    if crossed:
        breaks.append(
            f"The Conclusive band is no longer empty: "
            + ", ".join(f"{g} at {b:.3f} ({c}, {p})" for g, b, c, p in crossed)
            + ". Sentences to rewrite: Abstract ('no target reaches'), "
              "Results verdict paragraph, Discussion opening, and the "
              "Conclusive column of tab_pid_regimes_SR.")
    else:
        print("\nEmpty. The central claim survives a stronger encoder, which "
              "is the stronger result:\nthe ceiling was not the encoder.")

    # --- 2. fusion contrasts that now resolve ---------------------------
    print("\n" + "=" * 72)
    print("Fusion contrasts: does any now exclude zero?")
    print("=" * 72)
    for con in ("PI-B2", "FC-B2", "FC-PI"):
        for p in ("patient", "site"):
            for g in GENES:
                if (p, g, con) not in nc.index:
                    continue
                r, o = nc.loc[(p, g, con)], oc.loc[(p, g, con)]
                res_new = r.ci_lo > 0 or r.ci_hi < 0
                res_old = o.ci_lo > 0 or o.ci_hi < 0
                if res_new or res_old:
                    was = "resolved" if res_old else "unresolved"
                    now = "RESOLVES" if res_new else "unresolved"
                    print(f"{con:<7}{g:<8}{p:<10}{o.point:+.3f} -> "
                          f"{r.point:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                          f"   was {was}, now {now}")
                    if res_new and not res_old:
                        breaks.append(
                            f"{con} on {g} ({p}-preserved) now excludes zero "
                            f"({r.point:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]). "
                            "A regime cell the paper reports as empty may be "
                            "occupied; re-read the (ii) criteria in Methods.")
                    if res_old and not res_new:
                        breaks.append(
                            f"{con} on {g} ({p}-preserved) NO LONGER excludes "
                            "zero. If this is EGFR FC-B2, the one resolved "
                            "fusion contrast in the paper is gone and Results, "
                            "Discussion and audit_claims.py all cite it.")

    # --- 3. the channel ordering ----------------------------------------
    print("\n" + "=" * 72)
    print("B3-B2: does any gene change regime?")
    print("=" * 72)
    for p in ("patient", "site"):
        for g in GENES:
            if (p, g, "B3-B2") not in nc.index:
                continue
            r, o = nc.loc[(p, g, "B3-B2")], oc.loc[(p, g, "B3-B2")]
            res_new, res_old = r.ci_hi < 0 or r.ci_lo > 0, o.ci_hi < 0 or o.ci_lo > 0
            mark = "" if res_new == res_old else "   <-- CHANGED"
            print(f"{g:<8}{p:<10}{o.point:+.3f} -> {r.point:+.3f} "
                  f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]{mark}")
            if res_new != res_old:
                breaks.append(
                    f"B3-B2 on {g} ({p}-preserved) changed resolution status; "
                    "the regime assignment and Table 1 bolding both depend on it.")

    # --- verdict ---------------------------------------------------------
    print("\n" + "=" * 72)
    if not breaks:
        print("VERDICT: nothing in the manuscript has to change.")
        print("A 1536-d encoder trained on far more slides does not lift any")
        print("target over the threshold, so 'the cohort, not the encoder, is")
        print("the binding constraint' stops being an argument and becomes a")
        print("measurement. That belongs in Results and in the cover letter.")
        return 0
    print(f"VERDICT: {len(breaks)} thing(s) in the manuscript no longer match.")
    for i, b in enumerate(breaks, 1):
        print(f"\n{i}. {b}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
