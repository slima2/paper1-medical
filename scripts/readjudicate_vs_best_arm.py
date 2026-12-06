"""Re-read the regimes against the better single arm instead of against B2.

The rule of record decides (ii) from PI-B2 and FC-PI and never looks at B3
(bootstrap_crossdomain_contrasts.py, the block that sets `read`). That is safe
only while the encoder is the stronger arm, which held in LUAD and in the
glioma and ECG arms of Table 3. The P2 ontology ablation broke it: zeroing a
statement family leaves a vocabulary that still reads the withheld family at
0.94-0.97 while the waveform encoder sits at 0.89, so B3 becomes the strong
arm. PI then clears B2 while sitting *below* B3, and the rule calls it additive
complementarity. Four of the six P2 cells read (ii) that way.

Complementarity has to mean the fusion beats what you would already have
without fusing, so every decider here is referred to

    BEST = the single arm, B2 or B3, with the larger pooled OOF AUROC

fixed from the point estimate per target, not chosen inside each draw, so no
draw selects its own reference. The resampling, the pooling and the margin are
the originals: this imports load/wide/bootstrap from the script of record
rather than reimplementing them, so the only thing that changes is which
contrast the verdict reads.

    python readjudicate_vs_best_arm.py --oof-dir .../domainC_p2/oof

Prints both verdicts side by side and writes readjudicated_contrasts.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bootstrap_crossdomain_contrasts import aurocs, bootstrap, load, wide


def interval(d: np.ndarray, margin: float) -> dict:
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0),
            "equivalent": bool(lo > -margin and hi < margin)}


def verdict_of_record(c: dict) -> str:
    """The rule as published, reproduced here so the two can be compared."""
    read = "no regime from contrasts"
    if c["PI-B2"]["excludes_zero"] and c["PI-B2"]["point"] > 0 \
            and not c["PI-B2"]["equivalent"]:
        read = "(ii-a) additive complementarity"
    if c["FC-PI"]["excludes_zero"] and c["FC-PI"]["point"] > 0 \
            and not c["FC-PI"]["equivalent"]:
        read = "(ii-b) candidate"
    if c["PI-B2"]["equivalent"] and c["FC-B2"]["equivalent"]:
        read = "(i)/(iii) equivalence established"
    return read


def verdict_vs_best(c: dict, best: str) -> str:
    pi, fc, fcpi = c[f"PI-{best}"], c[f"FC-{best}"], c["FC-PI"]
    pi_gain = pi["excludes_zero"] and pi["point"] > 0
    fc_gain = fc["excludes_zero"] and fc["point"] > 0
    fc_over_pi = fcpi["excludes_zero"] and fcpi["point"] > 0

    if fc_over_pi and fc_gain:
        return "(ii-b) synergy: FC clears PI and the better single arm"
    if pi_gain and not fc_over_pi:
        return "(ii-a) additive complementarity over the better single arm"
    if fc_gain and not pi_gain:
        # CD_ablated lands here: FC-B2 = +0.013 [+0.004, +0.024] clears the
        # better arm, PI does not move, and FC-PI = +0.008 touches zero. The
        # gain is real and the Choquet head carries all of it, but the data
        # cannot say whether it is additive information PI failed to use or a
        # conjunction only a non-additive aggregator can express. Both rules
        # called this "no regime" because each hangs (ii-a) on PI.
        return "(ii) fusion gain, carried by FC alone; additive vs synergy unresolved"
    if pi["equivalent"] and fc["equivalent"]:
        return "(i)/(iii) equivalence to the better single arm"
    if (pi["excludes_zero"] and pi["point"] < 0) or \
            (fc["excludes_zero"] and fc["point"] < 0):
        return "fusion LOSES to the better single arm"
    return "no regime from contrasts"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--margin", type=float, default=0.02)
    args = ap.parse_args()

    out_dir = args.out_dir or args.oof_dir.parent
    df = load(args.oof_dir)
    rows, summary = [], []

    for target in sorted(df["target"].unique()):
        block, conds, seeds = wide(df, target)
        if not {"B2", "B3", "PI", "FC"} <= set(conds):
            print(f"[{target}] skipped, needs all four conditions")
            continue
        y = block["label"].to_numpy()
        P = {c: block[c].to_numpy() for c in conds}
        point = aurocs(y, P, np.arange(len(block)))
        boot = bootstrap(block, conds, seeds, args.n_boot, args.seed)

        best = "B3" if point["B3"] > point["B2"] else "B2"
        pairs = [("PI", "B2"), ("FC", "B2"), ("PI", "B3"), ("FC", "B3"),
                 ("FC", "PI"), ("B3", "B2")]
        c = {}
        for a, b in pairs:
            iv = interval(boot[a].to_numpy() - boot[b].to_numpy(), args.margin)
            iv["point"] = point[a] - point[b]
            c[f"{a}-{b}"] = iv
            rows.append(dict(target=target, contrast=f"{a}-{b}", **iv,
                             best_arm=best, margin=args.margin))

        old, new = verdict_of_record(c), verdict_vs_best(c, best)
        summary.append((target, best, point, c, old, new))

        print(f"\n=== {target} ===")
        print("  " + "  ".join(f"{k} {point[k]:.3f}" for k in ("B2", "B3", "PI", "FC"))
              + f"   better single arm: {best}")
        for key in (f"PI-{best}", f"FC-{best}", "FC-PI"):
            iv = c[key]
            print(f"  {key:<8}{iv['point']:+.3f} [{iv['lo']:+.3f}, {iv['hi']:+.3f}]"
                  f"  excludes0={iv['excludes_zero']}  equiv={iv['equivalent']}")
        print(f"  rule of record : {old}")
        print(f"  against {best:<3}    : {new}")
        if old != new:
            print("  ^ the verdict changes")

    pd.DataFrame(rows).to_csv(out_dir / "readjudicated_contrasts.csv", index=False)

    print(f"\n{'target':<16}{'best':<6}{'rule of record':<36}against the better arm")
    for target, best, _, _, old, new in summary:
        print(f"{target:<16}{best:<6}{old:<36}{new}")
    print(f"\nwrote {out_dir / 'readjudicated_contrasts.csv'}")


if __name__ == "__main__":
    main()
