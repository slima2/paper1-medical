"""Which statement pairs the Choquet head conjugates, pooled over seeds.

P2 withholds a statement family and asks the four conditions to predict that
family's presence, so for once the answer the interpretability layer ought to
give is known in advance. The `full` arm should name the withheld family's own
statements; the `ablated` arm has to reach for something else, and what it
reaches for is the result. On CD seed 42 the full arm's four strongest pairs
were LAFB, IVCD, IRBBB and 1AVB -- the CD family exactly -- while the ablated
arm moved to abnormal-QRS conjunctions (IMI x ABQRS, ASMI x ABQRS), the
mechanistic signature of conduction delay, alongside a NORM x SR term that
reads the family off its absence rather than off morphology.

One seed proves nothing, so this pools the five and reports how many of them
agree on the sign. Pairs that flip sign across seeds are noise no matter how
large their mean.

Pooling alone only describes what the head conjugated. What makes this a
validation is that the withheld family's membership is known: each run receipt
records the exact statement columns `ablate()` zeroed, so the pairs can be
scored against it instead of read as a narrative. Two things follow, and they
are not the same claim:

    full arm     the label is a function of the intact vocabulary, so the head
                 should name the family's own statements. The fraction of its
                 strongest pairs that do is the one measurement of the
                 interpretability layer against external truth this project
                 can make.
    ablated arm  those columns are zeroed, so the head cannot name them. A
                 single own-family statement here is leakage, not a finding,
                 and it would invalidate the arm. Checked as a tripwire.

    python summarise_p2_interactions.py --dir .../domainC_p2 [--top 8]

Writes p2_interaction_summary.csv and p2_interaction_validation.csv.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

NAME = re.compile(r"choquet_interactions_(?P<family>[A-Z]+)_"
                  r"(?P<variant>ablated|full)_seed(?P<seed>\d+)\.csv$")


def family_membership(d: Path) -> dict[str, set[str]]:
    """Statement columns owned by each family, from the run receipts.

    Taking it from the receipts rather than re-deriving it from
    scp_statements.csv means the ground truth scored against is byte-identical
    to the set the run actually removed.
    """
    members: dict[str, set[str]] = {}
    for f in sorted(d.glob("p2_receipt_seed*.json")):
        receipt = json.loads(f.read_text())
        for fam, cols in receipt.get("ablated_columns", {}).items():
            if fam in members and members[fam] != set(cols):
                raise SystemExit(
                    f"receipts disagree on which columns family {fam} owns; "
                    f"{f.name} is not comparable to the earlier seeds")
            members[fam] = set(cols)
    if not members:
        raise SystemExit(f"no p2_receipt_seed*.json with ablated_columns under {d}")
    return members


def statement_labels(scp_path: Path, members: dict[str, set[str]]) -> dict[str, str]:
    """Every statement's role, not just the diagnostic families.

    Without this, PTB-XL's form statements (QWAVE, ABQRS, NDT, VCLVH) and its
    rhythm statements (SR, AFIB, SBRAD) are indistinguishable from each other
    and from anything else, because neither carries a diagnostic_class. That
    distinction is the whole reading of the ablated arms: a head that reaches
    for the form-level signature of the family it lost is doing something very
    different from one that reads the family off the absence of NORM.
    """
    scp = pd.read_csv(scp_path, index_col=0)

    def flag(row, col) -> bool:
        try:
            return float(row.get(col, 0) or 0) == 1.0
        except (TypeError, ValueError):
            return False

    labels: dict[str, str] = {}
    for code, row in scp.iterrows():
        if flag(row, "diagnostic"):
            labels[str(code)] = str(row["diagnostic_class"])
        elif flag(row, "form"):
            labels[str(code)] = "form"
        elif flag(row, "rhythm"):
            labels[str(code)] = "rhythm"
        else:
            labels[str(code)] = "other"

    for fam, cols in members.items():
        derived = {c for c in scp.index.astype(str) if labels.get(c) == fam}
        if derived != set(cols):
            raise SystemExit(
                f"family {fam} per scp_statements.csv is {sorted(derived)} but the "
                f"receipts zeroed {sorted(cols)}; the two disagree, so the ground "
                f"truth is not well defined")
    return labels


def validate(g: pd.DataFrame, members: dict[str, set[str]],
             labels: dict[str, str] | None, top: int) -> pd.DataFrame:
    """Score each arm's strongest pairs against the withheld family.

    Read `pairs_naming_own_family`, not `own_slot_fraction`. The head conjugates
    each family statement with a near-universal partner (SR, NORM), so a pair
    that names the family perfectly still fills only one of its two slots: the
    slot fraction is capped near 50% by construction and is not a measure of
    concentration.
    """
    def owner(stmt: str) -> str:
        if labels is not None:
            return labels.get(stmt, "other")
        for fam, cols in members.items():
            if stmt in cols:
                return fam
        return "other"

    rows = []
    for (family, variant), block in g.groupby(["family", "variant"]):
        top_pairs = block.reindex(
            block["mean"].abs().sort_values(ascending=False).index).head(top)
        slots = [s for pair in top_pairs["pair"] for s in pair.split(" x ")]
        owners = [owner(s) for s in slots]
        own = sum(o == family for o in owners)
        names_own = [p for p in top_pairs["pair"]
                     if any(owner(s) == family for s in p.split(" x "))]
        names_form = [p for p in top_pairs["pair"]
                      if any(owner(s) == "form" for s in p.split(" x "))]
        stable_own = [p for p in top_pairs.loc[top_pairs["stable"], "pair"]
                      if any(owner(s) == family for s in p.split(" x "))]
        rows.append({
            "family": family, "variant": variant,
            "pairs_scored": len(top_pairs),
            "pairs_naming_own_family": len(names_own),
            "pairs_naming_form": len(names_form),
            "stable_pairs": int(top_pairs["stable"].sum()),
            "stable_pairs_naming_own_family": len(stable_own),
            "statement_slots": len(slots),
            "slots_in_own_family": own,
            "own_slot_fraction": own / len(slots) if slots else float("nan"),
            "composition": json.dumps(pd.Series(owners).value_counts().to_dict(),
                                      sort_keys=True),
            "examples_naming_own": "; ".join(names_own[:4]),
            "examples_naming_form": "; ".join(names_form[:4]),
        })
    return pd.DataFrame(rows).sort_values(["family", "variant"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--scp-statements", type=Path,
                    help="PTB-XL scp_statements.csv, so form and rhythm "
                         "statements are separable from the diagnostic families")
    args = ap.parse_args()

    frames = []
    for f in sorted(args.dir.glob("choquet_interactions_*.csv")):
        m = NAME.search(f.name)
        if not m:
            continue
        d = pd.read_csv(f)
        d["family"] = m["family"]
        d["variant"] = m["variant"]
        d["seed"] = int(m["seed"])
        # the pair is unordered; sort it so the same pair pools across seeds
        d["pair"] = [" x ".join(sorted((str(a), str(b))))
                     for a, b in zip(d["stmt_a"], d["stmt_b"])]
        frames.append(d)
    if not frames:
        raise SystemExit(f"no choquet_interactions_*.csv under {args.dir}")
    df = pd.concat(frames, ignore_index=True)

    g = (df.groupby(["family", "variant", "pair"])["interaction"]
           .agg(mean="mean", sd="std", n="count",
                pos=lambda s: int((s > 0).sum()))
           .reset_index())
    g["agree"] = g[["pos", "n"]].apply(lambda r: max(r["pos"], r["n"] - r["pos"]), axis=1)
    # Each file holds only its run's strongest pairs, so a pair missing from a
    # seed means it fell below that seed's cut, not that it was measured and
    # agreed. Unanimity therefore only counts when every seed reported the pair.
    seeds_per_arm = (df.groupby(["family", "variant"])["seed"].nunique()
                       .rename("n_seeds_arm"))
    g = g.merge(seeds_per_arm, on=["family", "variant"], how="left")
    g["stable"] = (g["agree"] == g["n"]) & (g["n"] == g["n_seeds_arm"])
    g.to_csv(args.dir / "p2_interaction_summary.csv", index=False)

    for (family, variant), block in g.groupby(["family", "variant"]):
        top = block.reindex(block["mean"].abs().sort_values(ascending=False).index)
        n_arm = int(block["n_seeds_arm"].max())
        print(f"\n=== {family} {variant} === "
              f"({n_arm} seeds; * = reported by all {n_arm} and same sign in each)")
        for r in top.head(args.top).itertuples():
            flag = "*" if r.stable else " "
            sd = "   n/a" if pd.isna(r.sd) else f"{r.sd:6.3f}"
            print(f"  {flag} {r.pair:<28}{r.mean:+.3f}  sd {sd}"
                  f"  seeds reporting {r.n}/{n_arm}  sign agrees {r.agree}/{r.n}")

    print(f"\nwrote {args.dir / 'p2_interaction_summary.csv'}")

    members = family_membership(args.dir)
    print("\nground truth from the receipts, statements per family: "
          + ", ".join(f"{f} {len(c)}" for f, c in sorted(members.items())))
    # domainC_p2/ sits at <ecg root>/derived/, so the ontology is two levels up
    scp_path = args.scp_statements
    if scp_path is None:
        guess = args.dir.resolve().parent.parent / "ptb-xl" / "scp_statements.csv"
        if guess.exists():
            scp_path = guess
            print(f"found the ontology next to the run: {scp_path}")
    labels = None
    if scp_path:
        labels = statement_labels(scp_path, members)
        print(f"roles for {len(labels)} statements from {scp_path.name}; "
              "form and rhythm statements are now separable from unlabelled ones")
    else:
        print("no --scp-statements: form and rhythm statements cannot be told "
              "apart and all fall under `other`, so the ablated arms are not "
              "fully readable")
    v = validate(g, members, labels, args.top)
    v.to_csv(args.dir / "p2_interaction_validation.csv", index=False)

    print(f"\n=== scored against the withheld family (top {args.top} pairs per arm) ===")
    leaks, controls = [], []
    for r in v.itertuples():
        print(f"  {r.family:<4} {r.variant:<8} "
              f"pairs naming own family {r.pairs_naming_own_family}/{r.pairs_scored}"
              f"  (stable {r.stable_pairs_naming_own_family}/{r.stable_pairs})"
              f"  naming a form statement {r.pairs_naming_form}/{r.pairs_scored}"
              f"  composition {r.composition}")
        if r.variant == "ablated" and r.slots_in_own_family:
            leaks.append(f"{r.family} ({r.examples_naming_own})")
        if r.variant == "full":
            controls.append(r)

    print()
    if leaks:
        print("LEAKAGE: the ablated arm named statements that were zeroed -- "
              + "; ".join(leaks))
        print("  The arm is not interpretable as an ablation until this is explained.")
    else:
        print("tripwire clean: no ablated arm names a statement it had removed.")

    print("\npositive controls (the label is a function of the intact vocabulary,"
          " so the head should name the family):")
    for r in controls:
        frac = r.pairs_naming_own_family / r.pairs_scored
        verdict = ("recovers its own family" if frac > 0.5
                   else "does NOT concentrate on its own family")
        note = ""
        if r.stable_pairs == 0:
            note = ("  [no pair is reported by every seed, so this arm is "
                    "seed-unstable and the read is weak either way]")
        print(f"  {r.family}_full: {r.pairs_naming_own_family}/{r.pairs_scored} "
              f"of its strongest pairs name a {r.family} statement "
              f"({frac:.0%}) -- {verdict}.{note}")
        if r.examples_naming_own:
            print(f"      {r.examples_naming_own}")

    print("\nablated arms, what the head reaches for once the atom is gone:")
    for r in v[v["variant"] == "ablated"].itertuples():
        print(f"  {r.family}_ablated: {r.pairs_naming_form}/{r.pairs_scored} "
              f"of its strongest pairs name a form statement."
              + (f"  {r.examples_naming_form}" if r.examples_naming_form else ""))

    print(f"\nwrote {args.dir / 'p2_interaction_validation.csv'}")
    print("\nTwo separate questions. The full arms ask whether the layer names "
          "the structure it claims to read. The ablated arms ask what it "
          "substitutes when that structure is unavailable: a form-level "
          "signature is a mechanistic substitution, a NORM or rhythm pair is "
          "the family read off its own absence.")


if __name__ == "__main__":
    main()
