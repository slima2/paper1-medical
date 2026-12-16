"""Conditional (regime ii-b) contrast on KRAS for any pattern pair.

Per-slide co-activation is min(f_j, f_k) over the hard pattern assignment,
averaged to the patient and cut into equal terciles. Within each tercile the
FC-PI AUROC difference is bootstrapped hierarchically (seeds resampled before
patients; sites resampled under the site-preserved protocol), and the
high-low difference is the elementwise difference of the two independent
stratum draws.

Inputs
  data/luad_slide_pattern_fractions.csv   (scripts/dump_slide_pattern_fractions.py)
  the patient-level OOF of the run of record (fusion_v3, five seeds)

  python scripts/stratified_pair_contrast.py --pair micropapillary solid
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OOF = ROOT / "data" / "luad_multiseed_patient_oof.csv"
DEFAULT_FRAC = ROOT / "data" / "luad_slide_pattern_fractions.csv"
SEEDS = [42, 142, 242, 342, 442]
STRATA = ["low", "mid", "high"]


def auc(y, p):
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan


def patient_coactivation(frac: pd.DataFrame, a: str, b: str) -> pd.Series:
    per_slide = np.minimum(frac[f"f_{a}"], frac[f"f_{b}"])
    return per_slide.groupby(frac["patient_id"]).mean()


def seed_arrays(oof: pd.DataFrame, protocol: str, patients: list[str]):
    sub = oof[(oof.gene == "KRAS") & (oof.protocol == protocol)]
    arrays = {}
    y = sites = None
    for seed in SEEDS:
        s = sub[sub.seed == seed]
        probs = s.pivot(index="patient_id", columns="condition_short", values="prob").loc[patients]
        arrays[seed] = {c: probs[c].to_numpy() for c in ("FC", "PI")}
        first = s.groupby("patient_id").first().loc[patients]
        if y is None:
            y, sites = first.label.to_numpy(int), first.site.to_numpy()
    return arrays, y, sites


def hierarchical(arrays, y, sites, idx_pool, rng, n_boot, by_site):
    y_s, sites_s = y[idx_pool], sites[idx_pool]
    members = {s: idx_pool[np.flatnonzero(sites_s == s)] for s in np.unique(sites_s)}
    keys = list(members)
    draws = []
    while len(draws) < n_boot:
        seeds = rng.choice(SEEDS, size=len(SEEDS), replace=True)
        if by_site:
            pick = rng.choice(len(keys), size=len(keys), replace=True)
            idx = np.concatenate([members[keys[i]] for i in pick])
        else:
            idx = rng.choice(idx_pool, size=idx_pool.size, replace=True)
        if np.unique(y[idx]).size < 2:
            continue
        draws.append(np.mean([auc(y[idx], arrays[int(s)]["FC"][idx])
                              - auc(y[idx], arrays[int(s)]["PI"][idx]) for s in seeds]))
    point = np.mean([auc(y_s, arrays[s]["FC"][idx_pool]) - auc(y_s, arrays[s]["PI"][idx_pool])
                     for s in SEEDS])
    return float(point), np.asarray(draws)


def summ(point, draws):
    return {"point": point, "boot_mean": float(draws.mean()),
            "ci_lo": float(np.percentile(draws, 2.5)), "ci_hi": float(np.percentile(draws, 97.5)),
            "se": float((np.percentile(draws, 97.5) - np.percentile(draws, 2.5)) / (2 * 1.959964))}


def cochran_armitage(pos, tot):
    pos, tot = np.asarray(pos, float), np.asarray(tot, float)
    w = np.arange(len(pos), dtype=float)
    p = pos.sum() / tot.sum()
    t = np.sum(w * (pos - tot * p))
    var = p * (1 - p) * (np.sum(tot * w**2) - np.sum(tot * w) ** 2 / tot.sum())
    z = t / np.sqrt(var)
    return float(z), float(2 * norm.sf(abs(z)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, required=True)
    ap.add_argument("--oof", type=Path, default=DEFAULT_OOF)
    ap.add_argument("--fractions", type=Path, default=DEFAULT_FRAC)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260416)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    a, b = args.pair

    oof = pd.read_csv(args.oof, dtype={"patient_id": str, "site": str})
    frac = pd.read_csv(args.fractions, dtype={"patient_id": str})
    coact = patient_coactivation(frac, a, b)
    patients = sorted(set(coact.index) & set(oof.loc[oof.gene == "KRAS", "patient_id"]))
    n_cohort = oof.loc[oof.gene == "KRAS", "patient_id"].nunique()
    if len(patients) != n_cohort:
        raise SystemExit(f"pattern fractions cover {len(patients)} of {n_cohort} cohort "
                         "patients; check the slide-to-patient mapping")
    coact = coact.loc[patients]
    ranks = coact.rank(method="first")
    stratum = pd.qcut(ranks, 3, labels=STRATA)

    rng = np.random.default_rng(args.seed)
    out = {"pair": [a, b], "n_patients": len(patients), "n_slides": int(frac.patient_id.isin(patients).sum()),
           "strata": {}, "high_minus_low": {}}

    arrays_p, y, sites = seed_arrays(oof, "patient", patients)
    for s in STRATA:
        m = (stratum == s).to_numpy()
        out["strata"][s] = {"n": int(m.sum()), "pos": int(y[m].sum()),
                            "prevalence": float(y[m].mean()),
                            "range": [float(coact[m].min()), float(coact[m].max())]}

    boot_auc = []
    x = coact.to_numpy()
    while len(boot_auc) < args.n_boot:
        idx = rng.integers(0, len(y), len(y))
        if np.unique(y[idx]).size == 2:
            boot_auc.append(auc(y[idx], x[idx]))
    out["coact_auroc"] = {"point": auc(y, x), "ci_lo": float(np.percentile(boot_auc, 2.5)),
                          "ci_hi": float(np.percentile(boot_auc, 97.5))}

    lo, hi = out["strata"]["low"], out["strata"]["high"]
    rr = hi["prevalence"] / lo["prevalence"]
    se_log = np.sqrt(1 / hi["pos"] - 1 / hi["n"] + 1 / lo["pos"] - 1 / lo["n"])
    out["risk_ratio_high_low"] = {"rr": rr, "ci_lo": float(rr * np.exp(-1.959964 * se_log)),
                                  "ci_hi": float(rr * np.exp(1.959964 * se_log))}
    z, pval = cochran_armitage([out["strata"][s]["pos"] for s in STRATA],
                               [out["strata"][s]["n"] for s in STRATA])
    out["cochran_armitage"] = {"z": z, "p": pval}

    for protocol, by_site in (("patient", False), ("site", True)):
        arrays, y, sites = seed_arrays(oof, protocol, patients)
        draws = {}
        for s in STRATA:
            pool = np.flatnonzero((stratum == s).to_numpy())
            point, d = hierarchical(arrays, y, sites, pool, rng, args.n_boot, by_site)
            draws[s] = (point, d)
            out["strata"][s][f"fc_pi_{protocol}"] = summ(point, d)
        diff = draws["high"][1] - draws["low"][1]
        out["high_minus_low"][protocol] = summ(draws["high"][0] - draws["low"][0], diff)

    for protocol in ("patient", "site"):
        se = out["high_minus_low"][protocol]["se"]
        mde = 2.801582 * se
        out["high_minus_low"][protocol]["mde80_n444"] = mde
        out["high_minus_low"][protocol]["n_required"] = {
            str(d): 444 * (mde / d) ** 2 for d in (0.02, 0.03, 0.05, 0.08, 0.10)}
        out["high_minus_low"][protocol]["mde80_at_n"] = {
            str(n): mde * np.sqrt(444 / n) for n in (1000, 2000, 5000, 10000)}

    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
