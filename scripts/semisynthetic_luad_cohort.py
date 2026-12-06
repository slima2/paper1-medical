#!/usr/bin/env python3
"""Semi-synthetic LUAD cohorts: real tiles, real embeddings, real pattern
probabilities, and a label whose atom content is known by construction.

The pure synthetic cohorts of synthetic_pid_cohort.py have exact PID atoms but
Gaussian channels. Real CTransPath embeddings and ANORAK pattern simplices
have a covariance the synthetic ones lack: the embedding predicts the bag-mean
pattern vector almost exactly (ridge R^2 = 0.995 on the 505 LUAD slides), so
at the bag level the vocabulary carries *no* information the encoder lacks.
That is the empirical content of B3 - B2 < 0 on every LUAD gene, and it means
a vocabulary-unique atom cannot be carved out of the real pattern vector: it
has to be put in. This script therefore builds atoms two ways and keeps
everything else real:

  label-side (features untouched): the label is drawn from a score built on
  the real features, so what the channels carry about y is fixed by the
  real covariance.

      e   first principal direction of H - ridge(P -> H)   encoder-unique
      r   P[:, lepidic]                                      in both channels
      g   1[min(P_lepidic, P_solid) > median]                co-activation gate

      EMPTY   y independent of everything        -> every condition at chance
      UE      z = e                              -> (iii) out-of-ontology
      R       z = r                              -> (i) redundancy
      R_UE    z = (r + e)/sqrt2                  -> (i) as TP53/EGFR are read
      SX      z = (2g - 1) e                     -> cross-channel gate: e
                                                   predicts y in high co-
                                                   activation, anti-predicts
                                                   it in low; no marginal
                                                   signal in either channel

  injection (pattern files rewritten, embeddings untouched): in a witness
  fraction of tiles the pattern simplex is mixed towards a one-hot pattern,
  p <- (1 - lam) p + lam e_k, conditional on y and independent of H given y,
  so it is information about y that only the vocabulary channel carries.
  (Mixing rather than a logit shift: the real tile simplices are peaked, so
  a logit shift on a near-zero column moves nothing.) The injection is
  written into a *carrier* subset of patients, not into every positive:
  carriers are drawn with probability --penetrance among y=1 and
  --false-carrier among y=0, which is how a real morphological correlate of
  a mutation behaves (a subset of mutant tumours express it) and is what
  sets the achievable AUROC. With (0.5, 0.1) the carrier indicator has
  AUROC 0.70 against y, whatever the mixing strength.

      UP      y independent of H; y=1 bags get lepidic up / solid down
                                                 -> vocabulary-unique: B3 > B2
      UP_UE   y drawn from e, then the same injection
                                                 -> (ii-a): PI > max(B2, B3)
      S       y independent of H; y=1 bags carry BOTH a lepidic-shifted tile
              set and a solid-shifted one; y=0 bags carry one of the two
              doubled. Tile marginals and the bag-mean sum are identical
              across classes; only the bag-level conjunction differs, which
              is what the 2-additive interaction term of the Choquet head
              expresses and an attention-pooled linear head cannot.
                                                 -> (ii-b): FC > PI ~ B3 ~ B2

OUTPUT (exact layout the benchmark consumes)
--------------------------------------------
    <out>/labels.csv                     slide_id, patient_id, site, SEMI
    <out>/slides/<slide_id>/embeddings.npy       -> symlink to the real file
    <out>/slides/<slide_id>/pattern_probs.npy    symlink (label-side) or
                                                 rewritten copy (injection)
    <out>/slides/<slide_id>/pattern_labels.npy   idem
    <out>/ground_truth.json
    <out>/latents.csv                    patient_id, e, r, g, z, y

Usage
-----
    python semisynthetic_luad_cohort.py --data-dir $DATA --slide-list $SLIDES \
        --config UP_UE --calibrate                      # CPU, a minute
    python semisynthetic_luad_cohort.py --data-dir $DATA --slide-list $SLIDES \
        --config UP_UE --seed 0 --n-patients 444 --out /path/UP_UE_n444_s0
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

GENE = "SEMI"
# Column order of pattern_probs.npy after PATTERN_REMAP_4_apr_2026 (see
# dump_choquet_patterns.py): model index -> true ANORAK pattern.
TRUE_PATTERN_NAMES = ["micropapillary", "cribriform", "papillary",
                      "lepidic", "solid", "acinar"]
LEPIDIC = TRUE_PATTERN_NAMES.index("lepidic")
SOLID = TRUE_PATTERN_NAMES.index("solid")

LABEL_SIDE = {"EMPTY", "UE", "R", "R_UE", "SX"}
INJECTED = {"UP", "UP_UE", "S"}

CONFIGS: dict[str, dict] = {
    "EMPTY": {"atoms": {"R": 0, "U_P": 0, "U_E": 0, "S": 0},
              "expected_regime": "none (all conditions at chance)"},
    "UE": {"atoms": {"R": 0, "U_P": 0, "U_E": 1, "S": 0},
           "expected_regime": "(iii) out-of-ontology: B2 > B3 ~ chance, PI ~ FC ~ B2"},
    "R": {"atoms": {"R": 1, "U_P": 0, "U_E": 0, "S": 0},
          "expected_regime": "(i) redundancy: B2 ~ B3 ~ PI ~ FC above chance"},
    "R_UE": {"atoms": {"R": 1, "U_P": 0, "U_E": 1, "S": 0},
             "expected_regime": "(i) as instantiated: B2 > B3 > chance, PI ~ FC ~ B2"},
    "SX": {"atoms": {"R": 0, "U_P": 0, "U_E": 0, "S": 1},
           "expected_regime": "cross-channel synergy: all marginal reads near chance; "
                              "whether any head reads it is the question"},
    "UP": {"atoms": {"R": 0, "U_P": 1, "U_E": 0, "S": 0},
           "expected_regime": "vocabulary-unique: B3 > B2 ~ chance, PI ~ B3"},
    "UP_UE": {"atoms": {"R": 0, "U_P": 1, "U_E": 1, "S": 0},
              "expected_regime": "(ii-a) additive complementarity: PI > max(B2, B3)"},
    "S": {"atoms": {"R": 0, "U_P": 0, "U_E": 0, "S": 1},
          "expected_regime": "(ii-b) pattern-pair synergy: B2 ~ B3 ~ PI ~ chance, FC > PI, "
                             "FC-PI concentrated in the high co-activation stratum"},
}
# Truth labels in the vocabulary of run_synthetic_pid_benchmark.read_regime.
TRUTH = {"EMPTY": "empty / ceiling", "UE": "(iii) out-of-ontology",
         "R": "(i) redundancy", "R_UE": "(i) redundancy",
         "UP": "(ii-a) complementarity", "UP_UE": "(ii-a) complementarity",
         "S": "(ii-b) synergy", "SX": "(ii-b) synergy"}


def patient_of(slide_id: str) -> str:
    return slide_id[:12]


def site_of(slide_id: str) -> str:
    return slide_id.split("-")[1]


# ───────────────────────────── bag features ──────────────────────────────────

def load_bag_features(data_dir: Path, slide_list: Path | None, cache: Path | None,
                      require_label: str | None) -> pd.DataFrame:
    """Per-slide bag means of P and H. Cached, because the embeddings are large."""
    labels = pd.read_csv(data_dir / "labels.csv")
    if require_label and require_label in labels.columns:
        labels = labels[labels[require_label].notna()]
    ids = set(labels["slide_id"])
    if slide_list:
        ids &= {l.strip() for l in slide_list.read_text().splitlines() if l.strip()}
    if cache and cache.exists():
        df = pd.read_pickle(cache)
        missing = ids - set(df.slide_id)
        if not missing:
            df = df[df.slide_id.isin(ids)].reset_index(drop=True)
            multi = int((df.groupby("patient_id").size() > 1).sum())
            print(f"bag features: {len(df)} slides, {df.patient_id.nunique()} patients, "
                  f"{multi} with >1 slide (cache)")
            return df
        print(f"cache lacks {len(missing)} slides; rebuilding")
    rows = []
    for sid in sorted(ids):
        d = data_dir / "slides" / sid
        if not (d / "embeddings.npy").exists() or not (d / "pattern_probs.npy").exists():
            continue
        probs = np.load(d / "pattern_probs.npy", mmap_mode="r")
        emb = np.load(d / "embeddings.npy", mmap_mode="r")
        n = min(probs.shape[0], emb.shape[0])
        rows.append({"slide_id": sid, "patient_id": patient_of(sid),
                     "site": site_of(sid), "n_tiles": int(n),
                     "P": np.asarray(probs[:n], dtype=np.float64).mean(0),
                     "H": np.asarray(emb[:n], dtype=np.float64).mean(0)})
    df = pd.DataFrame(rows)
    multi = int((df.groupby("patient_id").size() > 1).sum())
    print(f"bag features: {len(df)} slides, {df.patient_id.nunique()} patients, "
          f"{multi} with >1 slide")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache)
    return df


def patient_matrices(bags: pd.DataFrame):
    g = bags.groupby("patient_id")
    pids = sorted(g.groups)
    P = np.vstack([np.mean(np.vstack(g.get_group(p)["P"].to_list()), 0) for p in pids])
    H = np.vstack([np.mean(np.vstack(g.get_group(p)["H"].to_list()), 0) for p in pids])
    return pids, P, H


def _ridge_residual(X, Y):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(X)
    model = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(Xs, Y)
    pred = model.predict(Xs)
    r2 = 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
    return Y - pred, float(model.alpha_), float(r2)


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def latent_scores(P, H, seed: int):
    H_res, a_h, r2_h = _ridge_residual(P, H)
    _, a_p, r2_p = _ridge_residual(H, P)
    U, S, Vt = np.linalg.svd(H_res - H_res.mean(0), full_matrices=False)
    k = seed % 3  # different seeds inject along different residual axes
    e = _z(H_res @ Vt[k])
    r = _z(P[:, LEPIDIC])
    coact = np.minimum(P[:, LEPIDIC], P[:, SOLID])
    g = (coact > np.median(coact)).astype(int)
    info = {"ridge_alpha_P_to_H": a_h, "r2_P_to_H": r2_h,
            "ridge_alpha_H_to_P": a_p, "r2_H_to_P": r2_p,
            "e_principal_axis": k, "e_variance_share": float(S[k] ** 2 / (S ** 2).sum()),
            "corr_e_r": float(np.corrcoef(e, r)[0, 1]),
            "corr_e_g": float(np.corrcoef(e, g)[0, 1])}
    return pd.DataFrame({"e": e, "r": r, "g": g}), info


def score(config: str, L: pd.DataFrame) -> np.ndarray | None:
    """Label-side score z, or None when y is independent of the features."""
    e, r, g = (L[c].to_numpy() for c in ("e", "r", "g"))
    return {"EMPTY": None, "UP": None, "S": None,
            "UE": e, "UP_UE": e, "R": r,
            "R_UE": (r + e) / np.sqrt(2), "SX": (2 * g - 1) * e}[config]


def draw_labels(z, beta: float, prevalence: float, rng, n: int):
    if z is None:
        return (rng.random(n) < prevalence).astype(int), float("nan")
    lo, hi = -20.0, 20.0
    for _ in range(100):
        a = (lo + hi) / 2
        if (1 / (1 + np.exp(-(a + beta * z)))).mean() > prevalence:
            hi = a
        else:
            lo = a
    prob = 1 / (1 + np.exp(-(a + beta * z)))
    return (rng.random(len(z)) < prob).astype(int), a


# ──────────────────────────────── injection ──────────────────────────────────

def _mix(p: np.ndarray, mask: np.ndarray, col: int, lam: float) -> None:
    """In place: p[mask] <- (1 - lam) p[mask] + lam * onehot(col)."""
    p[mask] *= (1.0 - lam)
    p[mask, col] += lam


def inject(probs: np.ndarray, config: str, carrier: int, rng, lam: float,
           witness_rate: float, variant: int | None = None,
           pair: tuple[int, int] = (LEPIDIC, SOLID)) -> np.ndarray:
    """Rewrite the pattern simplex of a witness fraction of tiles.

    UP / UP_UE: carrier bags have their witness tiles mixed towards pattern
       a; non-carriers are untouched.
    S: two disjoint witness sets A, B of rate/2 each. Carrier: A -> a, B -> b.
       Non-carrier: both sets -> the same pattern (variant 0: a, 1: b), so
       the per-tile marginal and the bag-mean a+b match carriers exactly and
       only the bag-level conjunction differs.
    """
    a, b = pair
    T = probs.shape[0]
    out = probs.astype(np.float64).copy()
    if config in ("UP", "UP_UE"):
        if carrier:
            _mix(out, rng.random(T) < witness_rate, a, lam)
    elif config == "S":
        u = rng.random(T)
        A = u < witness_rate / 2
        B = (u >= witness_rate / 2) & (u < witness_rate)
        if carrier:
            _mix(out, A, a, lam)
            _mix(out, B, b, lam)
        else:
            _mix(out, A | B, a if variant == 0 else b, lam)
    out /= out.sum(1, keepdims=True)
    return out.astype(np.float32)


def draw_carriers(y: np.ndarray, penetrance: float, false_rate: float, rng) -> np.ndarray:
    p = np.where(y == 1, penetrance, false_rate)
    return (rng.random(len(y)) < p).astype(int)


def carrier_auroc(penetrance: float, false_rate: float) -> float:
    """AUROC of the carrier indicator against y (ties count one half)."""
    return penetrance * (1 - false_rate) + 0.5 * (
        penetrance * false_rate + (1 - penetrance) * (1 - false_rate))


def injected_bag_means(bags: pd.DataFrame, data_dir: Path, config: str, carrier: dict,
                       variant: dict, rng, shift: float, witness_rate: float,
                       pair: tuple[int, int]):
    """Patient-level mean pattern vector after injection (for calibration)."""
    acc: dict[str, list] = {}
    for _, s in bags.iterrows():
        if s.patient_id not in carrier:
            continue
        probs = np.load(data_dir / "slides" / s.slide_id / "pattern_probs.npy")
        new = inject(probs, config, carrier[s.patient_id], rng, shift, witness_rate,
                     variant.get(s.patient_id), pair)
        acc.setdefault(s.patient_id, []).append(new.mean(0))
    pids = sorted(acc)
    return pids, np.vstack([np.mean(acc[p], 0) for p in pids])


# ──────────────────────────────── calibrate ──────────────────────────────────

def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def linear_cv_auroc(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05))
    return auroc(y, cross_val_predict(model, X, y, cv=5, method="predict_proba")[:, 1])


def calibrate(args, bags) -> None:
    pids, P, H = patient_matrices(bags)
    L, info = latent_scores(P, H, args.seed)
    rng = np.random.default_rng(args.seed)
    z = score(args.config, L)
    y_arr, a = draw_labels(z, args.effect, args.prevalence, rng, len(pids))
    y = dict(zip(pids, y_arr))
    variant = {p: int(v) for p, v in zip(pids, rng.integers(0, 2, len(pids)))}
    c_arr = draw_carriers(y_arr, args.penetrance, args.false_carrier, rng)
    carrier = dict(zip(pids, c_arr))
    print(f"\nconfig {args.config}  n={len(pids)}  beta={args.effect}  "
          f"shift={args.inject_shift}  witness={args.witness_rate}  "
          f"penetrance={args.penetrance}/{args.false_carrier}  "
          f"prevalence {y_arr.mean():.3f} (target {args.prevalence})")
    print(f"  atoms by construction: {CONFIGS[args.config]['atoms']}")
    print(f"  expected: {CONFIGS[args.config]['expected_regime']}")
    print("  latent diagnostics: " + ", ".join(
        f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items()))
    if z is not None:
        print(f"  oracle AUROC of z against y:            {auroc(y_arr, z):.3f}")
    print("  real bag-mean pattern probabilities: " + ", ".join(
        f"{n}={P[:, i].mean():.3f}" for i, n in enumerate(TRUE_PATTERN_NAMES)))
    if args.config in INJECTED:
        print(f"  carriers: {c_arr[y_arr == 1].mean():.2f} of y=1, "
              f"{c_arr[y_arr == 0].mean():.2f} of y=0; carrier-indicator AUROC "
              f"{auroc(y_arr, c_arr):.3f} (design {carrier_auroc(args.penetrance, args.false_carrier):.3f})"
              f"  <- ceiling for any read of the injected signal")
        ipids, Pi = injected_bag_means(bags, args.data_dir, args.config, carrier, variant,
                                       rng, args.inject_shift, args.witness_rate, args.pair)
        assert ipids == pids
        P_use = Pi
        for col in args.pair:
            print(f"  mean {TRUE_PATTERN_NAMES[col]:<8} y=1 vs y=0:          "
                  f"{Pi[y_arr == 1, col].mean():.3f} vs {Pi[y_arr == 0, col].mean():.3f}"
                  f"   (real {P[:, col].mean():.3f})")
    else:
        P_use = P
    for name, X in (("P (vocabulary)", P_use), ("H (embedding)", H),
                    ("concat", np.hstack([P_use, H]))):
        print(f"  bag-mean linear AUROC, {name:<16} {linear_cv_auroc(X, y_arr):.3f}")
    if args.config == "S":
        a, b = args.pair
        na, nb = TRUE_PATTERN_NAMES[a], TRUE_PATTERN_NAMES[b]
        conj = np.minimum(P_use[:, a], P_use[:, b])
        print(f"  oracle AUROC of min({na}, {nb}):  {auroc(y_arr, conj):.3f}   "
              f"<- what the 2-additive interaction can read")
        print(f"  oracle AUROC of {na} + {nb}:      "
              f"{auroc(y_arr, P_use[:, a] + P_use[:, b]):.3f}   <- what an additive head reads")
        print("  (a high real baseline of either pattern masks the conjunction in the\n"
              "   bag mean; pick the two lowest-baseline patterns with --inject-patterns)")
    if args.config == "SX":
        for gv in (1, 0):
            m = L["g"].to_numpy() == gv
            print(f"  oracle AUROC of e within g={gv}: {auroc(y_arr[m], L['e'].to_numpy()[m]):.3f}  (n={m.sum()})")


# ───────────────────────────────── write ─────────────────────────────────────

def write_cohort(args, bags) -> None:
    out = Path(args.out)
    (out / "slides").mkdir(parents=True, exist_ok=True)
    pids, P, H = patient_matrices(bags)
    L, info = latent_scores(P, H, args.seed)
    rng = np.random.default_rng(args.seed)

    keep = np.arange(len(pids))
    if args.n_patients and args.n_patients < len(pids):
        keep = np.sort(rng.choice(len(pids), size=args.n_patients, replace=False))
    z_all = score(args.config, L)
    z_keep = None if z_all is None else z_all[keep]
    y_arr, a = draw_labels(z_keep, args.effect, args.prevalence, rng, len(keep))
    kept_pids = [pids[i] for i in keep]
    y = dict(zip(kept_pids, y_arr))
    variant = {p: int(v) for p, v in zip(kept_pids, rng.integers(0, 2, len(kept_pids)))}
    c_arr = draw_carriers(y_arr, args.penetrance, args.false_carrier, rng)
    carrier = dict(zip(kept_pids, c_arr))

    rows = []
    for _, s in bags.iterrows():
        if s.patient_id not in y:
            continue
        real = (Path(args.data_dir) / "slides" / s.slide_id).resolve()
        d = out / "slides" / s.slide_id
        d.mkdir(exist_ok=True)
        for fn in ("embeddings.npy",) + (() if args.config in INJECTED
                                         else ("pattern_probs.npy", "pattern_labels.npy")):
            if not (d / fn).exists() and (real / fn).exists():
                try:
                    os.symlink(real / fn, d / fn)
                except OSError:  # no symlink privilege (Windows): copy instead
                    import shutil
                    shutil.copy2(real / fn, d / fn)
        if args.config in INJECTED and not (d / "pattern_probs.npy").exists():
            new = inject(np.load(real / "pattern_probs.npy"), args.config,
                         carrier[s.patient_id], rng, args.inject_shift, args.witness_rate,
                         variant[s.patient_id], args.pair)
            np.save(d / "pattern_probs.npy", new)
            np.save(d / "pattern_labels.npy", new.argmax(1).astype(np.int64))
        rows.append((s.slide_id, s.patient_id, s.site, int(y[s.patient_id])))
    pd.DataFrame(rows, columns=["slide_id", "patient_id", "site", GENE]) \
        .to_csv(out / "labels.csv", index=False)

    lat = L.iloc[keep].copy()
    lat.insert(0, "patient_id", kept_pids)
    lat["z"] = np.nan if z_keep is None else z_keep
    lat["variant"] = [variant[p] for p in kept_pids]
    lat["carrier"] = c_arr
    lat["y"] = y_arr
    lat.to_csv(out / "latents.csv", index=False)

    manifest = {
        "config": args.config, "mechanism": "injection" if args.config in INJECTED else "label-side",
        "atoms_by_construction": CONFIGS[args.config]["atoms"],
        "expected_regime": CONFIGS[args.config]["expected_regime"],
        "n_patients": int(len(keep)), "n_slides": len(rows),
        "beta": args.effect, "intercept": a,
        "inject_shift": args.inject_shift, "witness_rate": args.witness_rate,
        "inject_patterns": [TRUE_PATTERN_NAMES[i] for i in args.pair],
        "penetrance": args.penetrance, "false_carrier": args.false_carrier,
        "carrier_auroc_design": carrier_auroc(args.penetrance, args.false_carrier),
        "prevalence_target": args.prevalence, "prevalence": float(y_arr.mean()),
        "seed": args.seed, "data_dir": str(args.data_dir),
        "slide_list": str(args.slide_list) if args.slide_list else None,
        "require_label": args.require_label,
        "latent_diagnostics": info, "gene_column": GENE,
    }
    (out / "ground_truth.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(rows)} slides / {len(keep)} patients to {out}; "
          f"prevalence {y_arr.mean():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--slide-list", type=Path, default=None)
    ap.add_argument("--require-label", default="TP53",
                    help="keep only slides whose real label for this gene is present, "
                         "so the cohort is the one the paper analysed ('' = all)")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--out")
    ap.add_argument("--n-patients", type=int, default=0, help="0 = all")
    ap.add_argument("--effect", type=float, default=1.5, help="beta on the label-side score")
    ap.add_argument("--inject-shift", type=float, default=0.5,
                    help="mixing weight lambda in (0, 1] towards the injected pattern")
    ap.add_argument("--witness-rate", type=float, default=0.25,
                    help="fraction of tiles that receive the injection")
    ap.add_argument("--inject-patterns", nargs=2, default=["lepidic", "cribriform"],
                    metavar=("A", "B"), help="true ANORAK names; UP uses A, S uses the pair")
    ap.add_argument("--penetrance", type=float, default=0.5,
                    help="fraction of y=1 patients that carry the injected morphology")
    ap.add_argument("--false-carrier", type=float, default=0.1,
                    help="fraction of y=0 patients that carry it anyway")
    ap.add_argument("--prevalence", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calibrate", action="store_true")
    args = ap.parse_args()
    if args.cache is None:
        args.cache = args.data_dir.parent / "semisynthetic_bag_features.pkl"
    args.require_label = args.require_label or None
    try:
        args.pair = tuple(TRUE_PATTERN_NAMES.index(n) for n in args.inject_patterns)
    except ValueError:
        ap.error(f"--inject-patterns must be two of {TRUE_PATTERN_NAMES}")

    bags = load_bag_features(args.data_dir, args.slide_list, args.cache, args.require_label)
    if args.calibrate:
        calibrate(args, bags)
        return
    if not args.out:
        ap.error("--out is required unless --calibrate is given")
    write_cohort(args, bags)


if __name__ == "__main__":
    main()
