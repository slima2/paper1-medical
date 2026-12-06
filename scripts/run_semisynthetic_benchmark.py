#!/usr/bin/env python3
"""Drive the semi-synthetic LUAD test end to end and read the regimes.

For every (config, n_patients, seed): build the cohort with
semisynthetic_luad_cohort.py (real features, injected label), run the
unmodified benchmark over its four conditions, then apply the LUAD
adjudication rule to the pooled out-of-fold predictions with a patient
bootstrap. Reports, per n, the confusion matrix of injected against read
regime and the mean contrast half-widths, which is the empirical power curve
the manuscript's Eqs. (design n, equivalence n) predict analytically.

    RUNNER="/home/rapids/notebooks/slima/paper1_nature/luad_controls/pattern_informed_abmil_benchmark_v2 (3).py"
    DATA=/home/rapids/notebooks/slima/data
    SLIDES="/home/rapids/notebooks/slima/TGCA MAF/luad_slide_ids_available.txt"

    # smoke: one config, one seed, two folds
    python run_semisynthetic_benchmark.py --benchmark "$RUNNER" --data-dir $DATA \
        --slide-list "$SLIDES" --work /home/rapids/notebooks/slima/semisynthetic_smoke \
        --configs UP_UE --seeds 0 --n-patients 444 --n-folds 2

    # full
    nohup python run_semisynthetic_benchmark.py --benchmark "$RUNNER" --data-dir $DATA \
        --slide-list "$SLIDES" --work /home/rapids/notebooks/slima/semisynthetic \
        > semisynthetic.log 2>&1 &

    python run_semisynthetic_benchmark.py --work /home/rapids/notebooks/slima/semisynthetic --analyse-only

Resumable: existing cohorts and complete fold outputs are skipped.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_synthetic_pid_benchmark as base  # noqa: E402
from semisynthetic_luad_cohort import CONFIGS, GENE, TRUTH  # noqa: E402

base.GENE = GENE  # the OOF file names carry the gene column
CONDITIONS = base.CONDITIONS

DEFAULT_CONFIGS = ["EMPTY", "UE", "R", "UP_UE", "S"]
# The n sweep is run on the two configurations that carry the paper's open
# question (does the rule read (ii) when (ii) is there) with three seeds; the
# full cohort gets every configuration and five seeds.
SWEEP_CONFIGS = ["UP_UE", "S"]
SWEEP_N = [150, 300]
SWEEP_SEEDS = [0, 1, 2]


def tag(config: str, n: int, seed: int) -> str:
    return f"{config}_n{n}_s{seed}"


def cohort_dir(work: Path, config: str, n: int, seed: int) -> Path:
    return work / "cohorts" / tag(config, n, seed)


def results_dir(work: Path, config: str, n: int, seed: int) -> Path:
    return work / "results" / tag(config, n, seed)


def units(args) -> list[tuple[str, int, int]]:
    out = [(c, args.n_patients, s) for c in args.configs for s in args.seeds]
    if not args.no_sweep:
        out += [(c, n, s) for c in SWEEP_CONFIGS if c in args.configs
                for n in SWEEP_N for s in SWEEP_SEEDS]
    return out


def generate(work: Path, config: str, n: int, seed: int, args) -> None:
    out = cohort_dir(work, config, n, seed)
    if (out / "ground_truth.json").exists():
        print(f"  [skip] cohort {out.name} exists")
        return
    cmd = [sys.executable, str(HERE / "semisynthetic_luad_cohort.py"),
           "--data-dir", str(args.data_dir), "--config", config,
           "--seed", str(seed), "--out", str(out),
           "--n-patients", str(n), "--effect", str(args.effect),
           "--inject-shift", str(args.inject_shift),
           "--witness-rate", str(args.witness_rate),
           "--inject-patterns", *args.inject_patterns,
           "--penetrance", str(args.penetrance),
           "--false-carrier", str(args.false_carrier),
           "--prevalence", str(args.prevalence),
           "--require-label", args.require_label,
           "--cache", str(work / "bag_features.pkl")]
    if args.slide_list:
        cmd += ["--slide-list", str(args.slide_list)]
    subprocess.run(cmd, check=True)


def run_benchmark(work: Path, config: str, n: int, seed: int, args) -> None:
    res = results_dir(work, config, n, seed)
    expected = [res / "oof" / f"oof_{cond}_{GENE}_fold{f}.csv"
                for cond in CONDITIONS.values() for f in range(args.n_folds)]
    if all(p.exists() for p in expected):
        print(f"  [skip] results {res.name} complete")
        return
    res.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(args.benchmark),
           "--data_dir", str(cohort_dir(work, config, n, seed)),
           "--results_dir", str(res), "--genes", GENE, "--seed", str(seed),
           "--n_folds", str(args.n_folds), "--split_mode", args.protocol,
           "--conditions", *CONDITIONS.values(), "--resume"]
    print("  " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def pooled_oof(res: Path, n_folds: int):
    out = {}
    for short, long in CONDITIONS.items():
        frames = [pd.read_csv(p).assign(fold=f) for f in range(n_folds)
                  if (p := res / "oof" / f"oof_{long}_{GENE}_fold{f}.csv").exists()]
        if not frames:
            return None
        out[short] = pd.concat(frames, ignore_index=True)
    return out


def late_fusion_auroc(oof: dict, conds=("B2", "B3")) -> float:
    """Diagnostic: AUROC of the per-fold rank average of the B2 and B3 OOF
    scores. If this exceeds max(B2, B3) while PI does not, the additive
    complementarity is in the features and the concat head is what fails to
    read it; if it does not, the two channels are not complementary."""
    frames = []
    for c in conds:
        f = oof[c].drop_duplicates("slide_id")[["slide_id", "fold", "label", "prob"]].copy()
        f["rank"] = f.groupby("fold")["prob"].rank(pct=True)
        frames.append(f.set_index("slide_id")[["label", "rank"]].rename(columns={"rank": c}))
    m = pd.concat(frames, axis=1, join="inner")
    m = m.loc[:, ~m.columns.duplicated()]
    score = m[list(conds)].mean(axis=1).to_numpy()
    return float(base.auroc(m["label"].to_numpy(), score))


def stratified_fc_pi(oof: dict, latents: pd.DataFrame) -> dict:
    """FC-PI inside the high and low co-activation strata (the (ii-b) read)."""
    g = latents.set_index("patient_id")["g"]
    out = {}
    for name, val in (("high", 1), ("low", 0)):
        res = {}
        for c in ("FC", "PI"):
            f = oof[c].drop_duplicates("slide_id").copy()
            f["pid"] = f["slide_id"].str[:12]
            f = f[f["pid"].map(g) == val]
            res[c] = base.auroc(f["label"].to_numpy(), f["prob"].to_numpy())
        out[f"FC-PI_{name}"] = round(res["FC"] - res["PI"], 4)
    return out


def analyse(work: Path, args) -> None:
    rows = []
    rng = np.random.default_rng(12345)
    for config, n, seed in units(args):
        res = results_dir(work, config, n, seed)
        oof = pooled_oof(res, args.n_folds)
        if oof is None:
            print(f"  [missing] {res.name}")
            continue
        truth_path = cohort_dir(work, config, n, seed) / "ground_truth.json"
        gt = json.loads(truth_path.read_text()) if truth_path.exists() else {}
        b = base.bootstrap_contrasts(oof, rng)
        row = {"config": config, "n_patients": n, "seed": seed,
               "truth": TRUTH[config], "beta": gt.get("beta"),
               "prevalence": round(gt.get("prevalence", float("nan")), 3),
               "read_collided": base.read_regime(b, use_b3_level=False),
               "read_with_b3": base.read_regime(b, use_b3_level=True),
               **{f"auroc_{c}": round(v, 4) for c, v in b["point"].items()},
               "auroc_LF": round(late_fusion_auroc(oof), 4)}
        for name, (p, lo, hi) in b["ci"].items():
            row[name] = round(p, 4)
            row[f"{name}_lo"] = round(lo, 4)
            row[f"{name}_hi"] = round(hi, 4)
            row[f"{name}_halfwidth"] = round((hi - lo) / 2, 4)
        lat = cohort_dir(work, config, n, seed) / "latents.csv"
        if config == "SX" and lat.exists():
            row.update(stratified_fc_pi(oof, pd.read_csv(lat)))
        rows.append(row)
    if not rows:
        print("nothing to analyse")
        return
    df = pd.DataFrame(rows)
    out = work / "semisynthetic_regime_reads.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}\n")

    pd.set_option("display.width", 200)
    print("Per-condition AUROC by configuration and n (mean over seeds); LF = rank "
          "average of the B2 and B3 OOF scores (late-fusion diagnostic, not a condition)")
    print(df.groupby(["config", "n_patients"])[[f"auroc_{c}" for c in CONDITIONS] + ["auroc_LF"]]
          .mean().round(3))
    print("\nContrast half-widths by n (mean over configs and seeds): the empirical "
          "counterpart of the n^-1/2 rescaling")
    hw = [c for c in df.columns if c.endswith("_halfwidth")]
    print(df.groupby("n_patients")[hw].mean().round(3))
    for n, sub in df.groupby("n_patients"):
        print(f"\nConfusion matrix at n={n}, using the level of the vocabulary arm")
        print(pd.crosstab(sub["truth"], sub["read_with_b3"]))
        ok = int((sub["truth"] == sub["read_with_b3"]).sum())
        print(f"  recovered {ok}/{len(sub)} = {ok / len(sub):.0%}")
    if "FC-PI_high" in df.columns:
        s = df[df.config == "SX"]
        print("\nConfig SX, FC-PI by co-activation stratum (the cross-channel gate)")
        print(s.groupby("n_patients")[["FC-PI_high", "FC-PI_low", "FC-PI"]].mean().round(3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--benchmark", type=Path)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--slide-list", type=Path, default=None)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, choices=sorted(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-patients", type=int, default=444, help="full-cohort n (0 = all)")
    ap.add_argument("--no-sweep", action="store_true", help="skip the n=150/300 sweep")
    ap.add_argument("--effect", type=float, default=1.5)
    ap.add_argument("--inject-shift", type=float, default=0.5)
    ap.add_argument("--witness-rate", type=float, default=0.25)
    ap.add_argument("--inject-patterns", nargs=2, default=["lepidic", "cribriform"])
    ap.add_argument("--penetrance", type=float, default=0.5)
    ap.add_argument("--false-carrier", type=float, default=0.1)
    ap.add_argument("--require-label", default="TP53")
    ap.add_argument("--prevalence", type=float, default=0.30)
    ap.add_argument("--protocol", default="patient", choices=("patient", "site"))
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    if not args.analyse_only:
        if not (args.benchmark and args.data_dir):
            ap.error("--benchmark and --data-dir are required unless --analyse-only")
        for config, n, seed in units(args):
            print(f"[{tag(config, n, seed)}]", flush=True)
            generate(args.work, config, n, seed, args)
            run_benchmark(args.work, config, n, seed, args)
    analyse(args.work, args)


if __name__ == "__main__":
    main()
