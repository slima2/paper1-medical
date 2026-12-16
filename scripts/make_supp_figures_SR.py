"""Build the Supplementary figures that replace the numerical Supplementary
Tables of the Scientific Reports build, plus the redrawn KRAS premise figure.

Values come from data/*.csv where a per-cell file exists; otherwise they are
the values of the table each figure replaces (tables/tab_<name>.tex, which
records its own provenance), and every plotted number is printed on the figure
so that nothing is lost in the conversion.

Run from paper1_medical/:  python scripts/make_supp_figures_SR.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_main_figures_SR import (BAND, COND_COL, COND_LABEL, CONDS, DATA,
                                  MARGIN, MM, OUT, RESOLVED, UNRESOLVED,
                                  panel_label, reference_lines)

GREY = "#5f6368"
LIGHT = "#dadce0"
BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#c5221f"
PROTO_COL = {"patient": BLUE, "site": ORANGE}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def ci_point(ax, y, p, lo, hi, color, marker="o", filled=None, ms=4,
             horizontal=True):
    resolved = lo > 0 or hi < 0
    filled = resolved if filled is None else filled
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, lw=1.0, zorder=2)
        ax.plot(p, y, marker, ms=ms, color=color,
                mfc=color if filled else "white", mew=0.9, zorder=3)
    else:
        ax.plot([y, y], [lo, hi], color=color, lw=1.0, zorder=2)
        ax.plot(y, p, marker, ms=ms, color=color,
                mfc=color if filled else "white", mew=0.9, zorder=3)


def fmt(v, d=3):
    s = f"{v:+.{d}f}"
    return s.replace("-", "\u2212")


# --------------------------------------------------------------------------
# KRAS premise (replaces the illustration-only Supplementary Fig. 2)
# --------------------------------------------------------------------------
def fig_kras_premise():
    fig = plt.figure(figsize=(180 * MM, 74 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.3], wspace=0.16)

    ax = fig.add_subplot(gs[0])
    amount = ["0%", ">5%", ">20%", ">50%"]
    rate = [26, 46, 55, 61]
    x = np.arange(len(amount))
    ax.bar(x, rate, color=["#c6dbef", "#6baed6", "#2171b5", "#08519c"],
           width=0.62, edgecolor="none")
    for xi, r in zip(x, rate):
        ax.text(xi, r + 1.5, f"{r}%", ha="center", va="bottom", fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels(amount)
    ax.set_xlabel("Amount of solid pattern in the tumour")
    ax.set_ylabel("KRAS-mutant (% of tumours)")
    ax.set_ylim(0, 92)
    ax.text(-0.45, 88, "Lepidic: opposite trend, goes with EGFR\n"
            "Mucinous: KRAS-enriched, not an ANORAK pattern\n"
            "No pattern pair is predicted",
            fontsize=5.8, color=GREY, va="top", linespacing=1.35)
    ax.set_title("What the literature reports\n"
                 "(Rekhtman et al. 2013, 180 resected LUAD)",
                 fontsize=6.8, linespacing=1.25, pad=4)
    panel_label(ax, "a", x=-0.14, y=1.08)

    ax = fig.add_subplot(gs[1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.0, 1.03, "What TCGA-LUAD can test, step by step",
            fontsize=7.2, fontweight="bold", va="bottom")
    rows = [
        ("1  Does the literature name a pattern pair?", "No",
         "solid growth on its own; mucin lies outside the vocabulary", GREY),
        ("2  Does the fitted measure name a stable pair?", "No",
         "micropapillary $\\times$ solid and cribriform $\\times$ micropapillary\n"
         "swap the top two places between protocols (Fig. S11)", ORANGE),
        ("3  Does stratifying on either pair add accuracy?", "No",
         "high $-$ low FC$-$PI unresolved for both; 0 of 30 intervals\n"
         "exclude zero across all 15 pairs (Fig. S10)", ORANGE),
        ("4  Could this cohort resolve such a gain?", "No",
         "smallest resolvable difference 0.166 AUROC; about 13,500\n"
         "patients for a 0.03 gain (Fig. S12)", GREY),
    ]
    h, gap = 0.215, 0.03
    y = 1.0
    for q, ans, body, col in rows:
        ax.add_patch(FancyBboxPatch((0.005, y - h), 0.99, h,
                                    boxstyle="round,pad=0.006,rounding_size=0.015",
                                    fc="white", ec=col, lw=0.8, clip_on=False))
        ax.text(0.03, y - 0.035, q, fontsize=6.6, fontweight="bold",
                color="#202124", va="top")
        ax.text(0.97, y - 0.035, ans, fontsize=6.6, fontweight="bold",
                color=col, va="top", ha="right")
        ax.text(0.03, y - 0.105, body, fontsize=6.1, color="#202124",
                va="top", linespacing=1.3)
        y -= h + gap
    panel_label(ax, "b", x=-0.03, y=1.03)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.84, bottom=0.16)
    save(fig, "fig_kras_premise")


# --------------------------------------------------------------------------
# CPTAC transfer and refit
# --------------------------------------------------------------------------
GENES = ["TP53", "EGFR", "KRAS", "STK11", "KEAP1", "RBM10"]


def fig_cptac_transfer():
    tcga = [0.661, 0.582, 0.517, 0.591, 0.488, 0.542]
    npos = [55, 36, 32, 20, 12, 5]
    cp = [(0.53, 0.42, 0.64), (0.57, 0.45, 0.70), (0.59, 0.48, 0.71),
          (0.46, 0.34, 0.59), (0.43, 0.23, 0.64), (0.40, 0.23, 0.55)]
    rein = [0.48, 0.57, 0.59, 0.48, 0.41, 0.51]
    slide = [0.49, 0.55, 0.57, 0.43, 0.50, 0.43]
    fig, ax = plt.subplots(figsize=(180 * MM, 70 * MM))
    reference_lines(ax)
    ax.axvspan(2.5, 5.5, color="#f1f3f4", zorder=0, lw=0)
    ax.text(4.0, 0.735, "below the $n_+$ = 32 estimation floor (underpowered)",
            ha="center", va="bottom", fontsize=6, color=GREY)
    for i in range(len(GENES)):
        ax.plot(i - 0.24, tcga[i], "D", ms=4, color=GREY, mew=0)
        m, lo, hi = cp[i]
        ax.plot([i - 0.06, i - 0.06], [lo, hi], color=BLUE, lw=1.0)
        ax.plot(i - 0.06, m, "o", ms=4.2, color=BLUE, mew=0)
        ax.plot(i + 0.12, rein[i], "o", ms=4, color=ORANGE, mfc="white",
                mew=0.9)
        ax.plot(i + 0.28, slide[i], "x", ms=4, color=GREY, mew=0.9)
        ax.text(i, 0.775, f"$n_+$ = {npos[i]}", ha="center", fontsize=6,
                color=GREY)
    ax.set_xticks(range(len(GENES)))
    ax.set_xticklabels(GENES, style="italic")
    ax.set_xlim(-0.6, 5.6)
    ax.set_ylim(0.2, 0.8)
    ax.set_ylabel("AUROC")
    ax.legend(handles=[
        Line2D([], [], marker="D", ls="", color=GREY, ms=4,
               label="TCGA (source cohort)"),
        Line2D([], [], marker="o", ls="-", color=BLUE, ms=4,
               label="CPTAC, frozen pipeline, patient level (95% CI)"),
        Line2D([], [], marker="o", ls="", color=ORANGE, mfc="white", ms=4,
               label="CPTAC after Reinhard stain normalisation"),
        Line2D([], [], marker="x", ls="", color=GREY, ms=4,
               label="CPTAC, slide level")],
        loc="upper center", ncol=4, frameon=False, fontsize=6,
        bbox_to_anchor=(0.5, -0.12))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.2)
    save(fig, "sfig_cptac_transfer")


def fig_cptac_refit():
    native = {"B2": 0.665, "B3": 0.667, "PI": 0.698, "FC": 0.669}
    fov = {"B2": 0.561, "B3": 0.570, "PI": 0.632, "FC": 0.538}
    fig = plt.figure(figsize=(180 * MM, 62 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax.axhspan(0.42, 0.64, color="#f1f3f4", zorder=0, lw=0)
    ax.axhline(0.53, color=GREY, lw=0.7, ls="-.", zorder=1)
    ax.axhline(0.661, color=GREY, lw=0.7, ls="--", zorder=1)
    ax.axhline(0.70, color=RED, lw=0.7, ls="--", zorder=1)
    ax.text(0.5, 0.521, "frozen transfer 0.53 [0.42, 0.64]", ha="center",
            va="top", fontsize=5.8, color=GREY)
    ax.text(1.5, 0.654, "TCGA 0.661", ha="center", va="top", fontsize=5.8,
            color=GREY)
    for i, c in enumerate(CONDS):
        ax.plot(i - 0.12, native[c], "o", ms=5, color=COND_COL[c], mew=0)
        ax.plot(i + 0.12, fov[c], "o", ms=5, color=COND_COL[c], mfc="white",
                mew=1.0)
        ax.text(i - 0.12, native[c] + 0.012, f"{native[c]:.3f}", ha="center",
                fontsize=5.6)
        ax.text(i + 0.12, fov[c] - 0.012, f"{fov[c]:.3f}", ha="center",
                va="top", fontsize=5.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels([COND_LABEL[c] for c in CONDS])
    ax.set_ylim(0.40, 0.74)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("Pooled out-of-fold AUROC, $TP53$")
    ax.set_title("Four conditions re-fitted inside CPTAC ($n$ = 106, $n_+$ = 55)",
                 fontsize=7)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=GREY, ms=4.5, label="native tiles"),
        Line2D([], [], marker="o", ls="", color=GREY, mfc="white", ms=4.5,
               label="FOV-matched tiles")], loc="lower left", frameon=False,
        fontsize=6)
    panel_label(ax, "a", x=-0.10)

    ax = fig.add_subplot(gs[1])
    ax.axvspan(-MARGIN, MARGIN, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=GREY, lw=0.6)
    rows = [("native", 0.032, -0.041, 0.102), ("FOV-matched", 0.073, -0.038, 0.174)]
    for k, (lbl, p, lo, hi) in enumerate(rows):
        y = 1 - k
        ci_point(ax, y, p, lo, hi, UNRESOLVED)
        ax.text(hi + 0.008, y, f"{fmt(p)} [{fmt(lo)}, {fmt(hi)}]",
                va="center", fontsize=5.8)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(-0.08, 0.33)
    ax.set_xlabel("PI$-$B2, $\\Delta$AUROC (95% CI)")
    ax.set_title("PI$-$B2: spans zero, no regime", fontsize=7)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    panel_label(ax, "b", x=-0.30)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.17)
    save(fig, "sfig_cptac_refit")


def fig_cptac_power():
    prev = [53.6, 34.5, 30.0, 18.2, 10.9, 4.5]
    npos = [59, 38, 33, 20, 12, 5]
    regime = ["(i) directional", "(i) contradicted (CTransPath)",
              "(ii-b) not supported", "(iii) directional",
              "(iii) encoder-dependent", "estimation floor"]
    fig, ax = plt.subplots(figsize=(120 * MM, 58 * MM))
    y = np.arange(len(GENES))[::-1]
    cols = [BLUE if n >= 32 else LIGHT for n in npos]
    ax.barh(y, npos, color=cols, height=0.6)
    ax.axvline(32, color=RED, ls="--", lw=0.8)
    ax.text(32.5, 5.45, "floor $n_+$ = 32", color=RED, fontsize=6, va="bottom")
    for yi, n, p, r in zip(y, npos, prev, regime):
        ax.text(max(n, 32) + 1, yi, f"{n}  ({p:.1f}%)", va="center",
                fontsize=6)
        ax.text(78, yi, r, va="center", fontsize=5.8, color=GREY)
    ax.set_yticks(y)
    ax.set_yticklabels(GENES, style="italic")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Positive patients in CPTAC-LUAD at $n$ = 110")
    ax.text(78, 5.6, "TCGA-LUAD read", fontsize=6, color=GREY,
            fontweight="bold", va="bottom")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.93, bottom=0.18)
    save(fig, "sfig_cptac_power")


def fig_mutation_prevalence():
    genes = ["TP53", "KRAS", "KEAP1", "EGFR", "STK11", "RBM10"]
    npos = [227, 126, 85, 71, 59, 32]
    prev = [49.6, 27.5, 18.6, 15.5, 12.9, 7.0]
    fig, ax = plt.subplots(figsize=(110 * MM, 50 * MM))
    y = np.arange(len(genes))[::-1]
    ax.barh(y, prev, color=BLUE, height=0.6)
    for yi, n, p in zip(y, npos, prev):
        ax.text(p + 0.8, yi, f"{p:.1f}%  ($n_+$ = {n} slides)", va="center",
                fontsize=6.2)
    ax.set_yticks(y)
    ax.set_yticklabels(genes, style="italic")
    ax.set_xlim(0, 75)
    ax.set_xlabel("Prevalence over the 458 analysed tumour slides (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95, bottom=0.2)
    save(fig, "sfig_mutation_prevalence")


# --------------------------------------------------------------------------
# KRAS conditional test and interaction indices
# --------------------------------------------------------------------------
KRAS_PAIRS = [("micropapillary", "solid"), ("cribriform", "micropapillary")]


def _kras_pair(a, b):
    import json
    return json.loads((DATA / "stratified" / f"kras_{a}_{b}.json").read_text())


def fig_kras_coactivation():
    res = [_kras_pair(a, b) for a, b in KRAS_PAIRS]
    names = [f"{a} $\\times$ {b}" for a, b in KRAS_PAIRS]
    strata = ["low", "mid", "high"]
    fig = plt.figure(figsize=(180 * MM, 135 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.7, 1.45], height_ratios=[1.35, 1],
                          wspace=0.62, hspace=0.62)

    ax = fig.add_subplot(gs[0, 0])
    w = 0.36
    pair_col = ["#1b9e77", "#7570b3"]
    for k, (r, col) in enumerate(zip(res, pair_col)):
        prev = [100 * r["strata"][s]["prevalence"] for s in strata]
        xs = np.arange(3) + (k - 0.5) * w
        ax.bar(xs, prev, width=w * 0.92, color=col, alpha=0.85)
        for xi, p in zip(xs, prev):
            ax.text(xi, p + 0.8, f"{p:.0f}", ha="center", fontsize=5.4)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{s.capitalize()}\ntercile" for s in strata])
    ax.set_ylim(0, 46)
    ax.set_ylabel("KRAS prevalence (%)")
    rr = [r["risk_ratio_high_low"] for r in res]
    ax.set_title("Does co-activation track KRAS?", fontsize=6.8)
    ax.legend(handles=[
        Patch(color=pair_col[0], label=f"mic $\\times$ sol, RR {rr[0]['rr']:.2f} "
              f"[{rr[0]['ci_lo']:.2f}, {rr[0]['ci_hi']:.2f}]"),
        Patch(color=pair_col[1], label=f"cri $\\times$ mic, RR {rr[1]['rr']:.2f} "
              f"[{rr[1]['ci_lo']:.2f}, {rr[1]['ci_hi']:.2f}]")],
        loc="upper left", frameon=False, fontsize=5.4)
    panel_label(ax, "a", x=-0.26)

    ax = fig.add_subplot(gs[0, 1])
    ax.axvspan(-MARGIN, MARGIN, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=GREY, lw=0.6)
    rows, ylab = [], []
    for name, r in zip(["mic $\\times$ sol", "cri $\\times$ mic"], res):
        for s in strata:
            rows.append({p: r["strata"][s][f"fc_pi_{p}"] for p in ("patient", "site")})
            ylab.append(f"{name}, {s}")
        rows.append(r["high_minus_low"])
        ylab.append(f"{name}, high $-$ low")
    n = len(rows)
    for k, row in enumerate(rows):
        yb = n - 1 - k
        for proto, dy in (("patient", 0.19), ("site", -0.19)):
            v = row[proto]
            ci_point(ax, yb + dy, v["point"], v["ci_lo"], v["ci_hi"],
                     PROTO_COL[proto], marker="o" if proto == "patient" else "s",
                     filled=False)
            ax.text(0.33, yb + dy, f"{fmt(v['point'])} [{fmt(v['ci_lo'])}, {fmt(v['ci_hi'])}]",
                    va="center", fontsize=5.2, color=PROTO_COL[proto])
    ax.axhline(3.5, color=LIGHT, lw=0.6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(ylab[::-1], fontsize=5.6)
    for t in ax.get_yticklabels():
        if "high $-$ low" in t.get_text():
            t.set_fontweight("bold")
    ax.set_xlim(-0.2, 0.52)
    ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.spines["bottom"].set_bounds(-0.2, 0.2)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("FC$-$PI, $\\Delta$AUROC (95% hierarchical CI)")
    ax.set_title("FC$-$PI by co-activation tercile: no stratum gains", fontsize=6.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    panel_label(ax, "b", x=-0.30)

    ax = fig.add_subplot(gs[1, :])
    t = pd.read_csv(DATA / "kras_conditional_contrast_all_pairs.csv").sort_values("patient")
    x = np.arange(len(t))
    ax.axhspan(-MARGIN, MARGIN, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color=GREY, lw=0.6)
    for proto, dx in (("patient", -0.15), ("site", 0.15)):
        ax.errorbar(x + dx, t[proto], yerr=[t[proto] - t[f"{proto}_lo"], t[f"{proto}_hi"] - t[proto]],
                    fmt="o" if proto == "patient" else "s", ms=3, mfc="white",
                    color=PROTO_COL[proto], lw=0.8, capsize=0)
    tested = {"micropapillary x solid", "cribriform x micropapillary"}
    ax.set_xticks(x)
    labs = [p.replace(" x ", " \u00d7 ") for p in t.pair]
    ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=5.6)
    for tl, p in zip(ax.get_xticklabels(), t.pair):
        if p in tested:
            tl.set_fontweight("bold")
    ax.set_ylabel("High $-$ low FC$-$PI\n$\\Delta$AUROC (95% CI)")
    ax.set_xlim(-0.6, len(t) - 0.4)
    ax.set_title("All 15 pairs: none of the 30 intervals excludes zero "
                 "(tested pairs in bold)", fontsize=6.8)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="-", color=BLUE, mfc="white", ms=4,
               label="patient-preserved"),
        Line2D([], [], marker="s", ls="-", color=ORANGE, mfc="white", ms=4,
               label="site-preserved")], loc="upper left", frameon=False,
        fontsize=6, ncol=2)
    panel_label(ax, "c", x=-0.07)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.17)
    save(fig, "sfig_kras_coactivation")


TESTED_PAIR = "micropapillary × solid"


def fig_kras_interactions():
    d = pd.read_csv(DATA / "luad_interaction_stability.csv")
    d = d[d.gene == "KRAS"].copy()
    d["neg"] = d.n_seeds - d.seeds_positive
    order = (d[d.protocol == "patient"].sort_values("mean_index").pair.tolist())
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 82 * MM), sharey=True)
    for ax, proto in zip(axes, ["patient", "site"]):
        s = d[d.protocol == proto].set_index("pair").loc[order]
        top = s.mean_index.idxmax()
        y = np.arange(len(order))
        cols = []
        for pair, r in s.iterrows():
            if pair == TESTED_PAIR:
                cols.append(ORANGE)
            elif pair == top:
                cols.append(RED)
            else:
                cols.append(BLUE if r.mean_index > 0 else "#9ecae1")
        ax.barh(y, s.mean_index, xerr=s.sd_across_seeds, color=cols,
                height=0.65, error_kw=dict(lw=0.6, capsize=0, ecolor=GREY))
        ax.axvline(0, color=GREY, lw=0.6)
        for yi, (pair, r) in zip(y, s.iterrows()):
            agree = max(r.seeds_positive, r.neg)
            ax.text(0.34, yi, f"{fmt(r.mean_index)}  {agree}/5", va="center",
                    ha="right", fontsize=5.6,
                    color="#202124" if r.unanimous else GREY)
        ax.set_xlim(-0.24, 0.35)
        ax.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
        ax.spines["bottom"].set_bounds(-0.24, 0.22)
        ax.text(0.34, len(order) - 0.3, "index  seeds", ha="right",
                fontsize=5.6, color=GREY)
        ax.set_title(f"{proto.capitalize()}-preserved folds", fontsize=7)
        ax.set_xlabel("Choquet interaction index (mean $\\pm$ SD, five seeds)")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order)
    axes[0].get_yticklabels()[order.index(TESTED_PAIR)].set_fontweight("bold")
    fig.legend(handles=[
        Patch(color=ORANGE, label="micropapillary \u00d7 solid, tested in Supplementary Fig. S10"),
        Patch(color=RED, label="largest positive index under that protocol")],
        loc="lower center", ncol=2, frameon=False, fontsize=6,
        bbox_to_anchor=(0.55, 0.0))
    fig.subplots_adjust(left=0.20, right=0.99, top=0.93, bottom=0.2, wspace=0.08)
    save(fig, "sfig_kras_interactions")


# --------------------------------------------------------------------------
# Power and threshold figures
# --------------------------------------------------------------------------
def fig_design_power():
    pairs = pd.read_csv(DATA / "kras_conditional_contrast_all_pairs.csv")
    se = {"patient": pairs.patient_se.median(), "site": pairs.site_se.median()}
    k = 2.801582
    fig = plt.figure(figsize=(180 * MM, 62 * MM))
    gs = fig.add_gridspec(1, 2, wspace=0.30)
    ax = fig.add_subplot(gs[0])
    deltas = np.array([0.02, 0.03, 0.05, 0.08, 0.10])
    tab = {p: [int(round(444 * (k * se[p] / d) ** 2, -2)) for d in deltas]
           for p in ("patient", "site")}
    kras = [int(round(0.279 * n, -1)) for n in tab["patient"]]
    for proto in ("patient", "site"):
        ax.plot(deltas, tab[proto], "o-", ms=3.5, lw=0.9,
                color=PROTO_COL[proto], label=f"patients, {proto}-preserved")
        for dx, n in zip(deltas, tab[proto]):
            above = proto == "site"
            ax.text(dx + 0.0015, n * (1.25 if above else 0.78), f"{n:,}",
                    ha="left", va="bottom" if above else "top", fontsize=5.4,
                    color=PROTO_COL[proto])
    ax.plot(deltas, kras, "s--", ms=3, lw=0.8, color=GREY,
            label="KRAS$^+$ patients (27.9%), patient-preserved")
    ax.axhline(444, color=RED, lw=0.7, ls=":")
    ax.text(0.021, 470, "this study, $n$ = 444", ha="left", va="bottom",
            fontsize=5.8, color=RED)
    ax.set_yscale("log")
    ax.set_xlabel("Target effect $\\delta$ (FC$-$PI, high $-$ low tercile)")
    ax.set_ylabel("Cohort size required (80% power)")
    ax.legend(frameon=False, fontsize=5.8, loc="upper right")
    ax.set_ylim(150, 200000)
    ax.set_xlim(0.015, 0.108)
    panel_label(ax, "a", x=-0.16)

    ax = fig.add_subplot(gs[1])
    n = np.logspace(np.log10(300), np.log10(12000), 200)
    for proto in ("patient", "site"):
        mde444 = k * se[proto]
        ax.plot(n, mde444 * np.sqrt(444 / n), color=PROTO_COL[proto], lw=1.0,
                label=f"{proto}-preserved")
        for nn in (444, 1000, 2000, 5000, 10000):
            v = mde444 * np.sqrt(444 / nn)
            ax.plot(nn, v, "o", ms=3, color=PROTO_COL[proto])
            ax.text(nn * (1.08 if proto == "site" else 0.93),
                    v + (0.005 if proto == "site" else -0.005),
                    f"{v:.3f}", fontsize=5.4, color=PROTO_COL[proto],
                    ha="left" if proto == "site" else "right",
                    va="bottom" if proto == "site" else "top")
    ax.axhspan(0.008, 0.046, color="#f1f3f4", lw=0, zorder=0)
    ax.text(310, 0.010, "range of published aggregator gains\n(0.008 to 0.046)",
            fontsize=5.6, color=GREY, va="bottom")
    ax.axvline(444, color=RED, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Cohort size (patients)")
    ax.set_ylabel("Smallest resolvable $\\delta$")
    ax.set_ylim(0, 0.2)
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    panel_label(ax, "b", x=-0.16)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.18)
    save(fig, "sfig_design_power")


def fig_literature_power_audit():
    # ratio is the unrounded value of the audit, not delta/mde of the rounded columns
    rows = [("ALK", 70, 0.009, 0.049, 0.18), ("BRAF", 100, 0.041, 0.044, 0.94),
            ("EGFR", 275, 0.015, 0.023, 0.65), ("ERBB2", 78, 0.046, 0.057, 0.81),
            ("KRAS", 184, 0.017, 0.033, 0.51), ("METex14", 88, 0.023, 0.047, 0.49),
            ("architecture (six-task mean)", 94, 0.014, 0.045, 0.31),
            ("tissue stratification (six-task mean)", 94, 0.008, 0.045, 0.18)]
    # 95% CI half-width of PI-B2 (luad_hierarchical_contrasts.csv) rescaled to
    # 80% power, the convention of the audited rows: x (1.96 + 0.84) / 1.96
    k = (1.959964 + 0.841621) / 1.959964
    ours = [("This work, TP53 (best powered)", 220, round(0.036999 * k, 3)),
            ("This work, RBM10 (worst)", 30, round(0.104703 * k, 3))]
    fig, ax = plt.subplots(figsize=(180 * MM, 72 * MM))
    labels = []
    y = len(rows) + len(ours) + 0.5
    for name, npos, delta, mde, ratio in rows:
        y -= 1
        ax.plot([0, mde], [y, y], color=LIGHT, lw=3.5, solid_capstyle="butt")
        ax.plot(mde, y, "|", ms=8, color=GREY, mew=1.2)
        ax.plot(delta, y, "o", ms=4.5, color=BLUE, mew=0)
        ax.text(0.162, y, f"\u0394 {delta:.3f}   MDE {mde:.3f}   "
                f"\u0394/MDE {ratio:.2f}", va="center", fontsize=5.8)
        labels.append((y, f"{name}  ($n^+$ = {npos})"))
    y -= 0.5
    ax.axhline(y + 0.25, color=LIGHT, lw=0.6)
    for name, npos, mde in ours:
        y -= 1
        ax.plot([0, mde], [y, y], color=LIGHT, lw=3.5, solid_capstyle="butt")
        ax.plot(mde, y, "|", ms=8, color=GREY, mew=1.2)
        ax.text(0.162, y, f"MDE {mde:.3f}", va="center", fontsize=5.8)
        labels.append((y, f"{name}  ($n^+$ = {npos})"))
    ax.set_yticks([l[0] for l in labels])
    ax.set_yticklabels([l[1] for l in labels], fontsize=6)
    ax.set_xlim(0, 0.215)
    ax.set_xticks([0, 0.05, 0.10, 0.15])
    ax.spines["bottom"].set_bounds(0, 0.155)
    ax.set_xlabel("AUROC difference")
    ax.text(0.0, len(rows) + len(ours) + 0.1,
            "Brattoli et al., AsymTransDec vs ABMIL, 1,223 WSI, 5-fold CV",
            fontsize=6.2, color=GREY, style="italic")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=BLUE, ms=4.5,
               label="\u0394, reported gain"),
        Line2D([], [], marker="|", ls="", color=GREY, ms=8, mew=1.2,
               label="MDE, smallest gain the design resolves (80% power)")],
        loc="upper center", frameon=False, fontsize=6, ncol=2,
        bbox_to_anchor=(0.35, -0.14))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.27, right=0.99, top=0.94, bottom=0.2)
    save(fig, "sfig_literature_power_audit")


def fig_controls():
    rows = [
        ("tumour vs normal", "B2", {"patient": [.980, .972, .977], "site": [.956, .982, .965]}),
        ("tumour vs normal", "B3", {"patient": [.775, .815, .810], "site": [.731, .788, .771]}),
        ("TP53", "B2", {"patient": [.636, .696, .684], "site": [.617, .657, .660]}),
        ("TP53", "B3", {"patient": [.529, .594, .595], "site": [.590, .594, .567]}),
        ("TP53 permuted", "B2", {"patient": [.508, .489, .493], "site": [.514, .463, .465]}),
        ("TP53 permuted", "B3", {"patient": [.476, .482, .504], "site": [.486, .512, .472]}),
        ("patient sex", "B2", {"patient": [.549, .506, .563], "site": [.525, .532, .531]}),
        ("patient sex", "B3", {"patient": [.467, .520, .496], "site": [.494, .481, .494]}),
    ]
    summary = {"patient": ["0.976 ± 0.004", "0.800 ± 0.022", "0.672 ± 0.032",
                           "0.573 ± 0.037", "0.496 ± 0.010", "0.487 ± 0.015",
                           "0.539 ± 0.029", "0.494 ± 0.027"],
               "site": ["0.968 ± 0.013", "0.763 ± 0.029", "0.645 ± 0.024",
                        "0.584 ± 0.014", "0.481 ± 0.029", "0.490 ± 0.021",
                        "0.530 ± 0.004", "0.489 ± 0.008"]}
    means = {p: [float(s.split(" ")[0]) for s in v] for p, v in summary.items()}
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 70 * MM), sharey=True)
    for ax, proto in zip(axes, ["patient", "site"]):
        reference_lines(ax, horizontal=False)
        for k, (tgt, cond, vals) in enumerate(rows):
            y = len(rows) - 1 - k
            v = np.array(vals[proto])
            ax.plot(v, [y] * 3, "o", ms=2.6, color=COND_COL[cond], alpha=0.55,
                    mew=0)
            ax.plot(means[proto][k], y, "|", ms=9, mew=1.6,
                    color=COND_COL[cond])
            ax.text(1.17, y, summary[proto][k].replace("-", "\u2212"),
                    va="center", ha="right", fontsize=5.8)
        for yb in (1.5, 3.5, 5.5):
            ax.axhline(yb, color=LIGHT, lw=0.5)
        ax.set_xlim(0.40, 1.18)
        ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.spines["bottom"].set_bounds(0.4, 1.0)
        ax.set_title(f"{proto.capitalize()}-preserved folds", fontsize=7)
        ax.set_xlabel("Pooled out-of-fold AUROC (three seeds; bar = mean)")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{t}, {c}" for t, c, _ in rows][::-1])
    fig.subplots_adjust(left=0.15, right=0.99, top=0.92, bottom=0.16,
                        wspace=0.06)
    save(fig, "sfig_controls")


def fig_threshold_sensitivity():
    genes = ["TP53", "EGFR", "STK11", "KEAP1", "KRAS", "RBM10"]
    best = {"patient": [.661, .582, .591, .488, .517, .542],
            "site": [.642, .584, .605, .488, .509, .525]}
    binding = {"patient": [.044, .117, .062, .081, .058, .093],
               "site": [.029, .088, .086, .066, .054, .177]}
    ncert = {"patient": [2382, None, 6684, None, 14223, 15957],
             "site": [1207, None, None, 21382, 3255, None]}
    fig = plt.figure(figsize=(180 * MM, 66 * MM))
    gs = fig.add_gridspec(1, 3, wspace=0.12)
    y = np.arange(len(genes))[::-1]
    ax = fig.add_subplot(gs[0])
    for cut, ls in ((0.60, ":"), (0.65, ":"), (0.70, "--"), (0.75, ":")):
        ax.axvline(cut, color=RED if cut == 0.70 else GREY, lw=0.7, ls=ls)
        ax.text(cut, 5.75, f"{cut:.2f}", ha="center", fontsize=5.6,
                color=RED if cut == 0.70 else GREY)
    for proto, dy in (("patient", 0.15), ("site", -0.15)):
        ax.plot(best[proto], y + dy, "o" if proto == "patient" else "s",
                ms=3.6, color=PROTO_COL[proto], mew=0, label=f"{proto}")
    ax.set_yticks(y)
    ax.set_yticklabels(genes, style="italic")
    ax.set_xlim(0.45, 0.78)
    ax.set_ylim(-0.6, 6.1)
    ax.set_xlabel("Best AUROC (CTransPath)")
    ax.set_title("Conclusive cut", fontsize=7, pad=10)
    ax.legend(frameon=True, fontsize=6, loc="lower right", framealpha=1,
              edgecolor="none")
    panel_label(ax, "a", x=-0.18, y=1.05)

    ax = fig.add_subplot(gs[1])
    for d, ls in ((0.01, ":"), (0.02, "--"), (0.03, ":"), (0.05, ":")):
        ax.axvline(d, color=RED if d == 0.02 else GREY, lw=0.7, ls=ls)
    ax.text(0.185, 5.75, "lines: $\\delta$ = 0.01, 0.02 (red), 0.03, 0.05",
            ha="right", fontsize=5.6, color=GREY)
    for proto, dy in (("patient", 0.15), ("site", -0.15)):
        ax.barh(y + dy, binding[proto], height=0.28, color=PROTO_COL[proto])
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(0, 0.19)
    ax.set_ylim(-0.6, 6.1)
    ax.set_xlabel("Binding max |CI| of PI$-$B2 and FC$-$B2")
    ax.set_title("Equivalence margin $\\delta$", fontsize=7, pad=10)
    panel_label(ax, "b", x=-0.05, y=1.05)

    ax = fig.add_subplot(gs[2])
    for proto, dy in (("patient", 0.15), ("site", -0.15)):
        for yi, v in zip(y, ncert[proto]):
            if v is None:
                ax.text(500, yi + dy, "never", va="center", fontsize=5.6,
                        color=PROTO_COL[proto], style="italic")
            else:
                ax.barh(yi + dy, v, height=0.28, color=PROTO_COL[proto],
                        left=1)
                ax.text(v * 1.1, yi + dy, f"{v:,}", va="center", fontsize=5.4)
    ax.axvline(444, color=RED, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(400, 80000)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_ylim(-0.6, 6.1)
    ax.set_xlabel("Patients to certify at $\\delta$ = 0.02")
    ax.set_title("Cohort that would decide", fontsize=7, pad=10)
    panel_label(ax, "c", x=-0.05, y=1.05)
    for a in fig.axes:
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.17)
    save(fig, "sfig_threshold_sensitivity")


# --------------------------------------------------------------------------
# Glioma, PTB-XL ablation, semi-synthetic benchmark
# --------------------------------------------------------------------------
def fig_glioma():
    rows = [("IDH\n($n \\leq$ 63)", [.856, .840, .895, .782], [.100, .120, .084, .183]),
            ("1p/19q\n($n \\leq$ 63)", [.601, .498, .741, .658], [.037, .136, .207, .121]),
            ("Sex control\n($n \\leq$ 63)", [.557, .304, .644, .579], [.128, .106, .212, .207]),
            ("MGMT\n($n$ = 577)", [.539, .519, .524, .551], [.013, .005, .022, .012])]
    fig, ax = plt.subplots(figsize=(180 * MM, 66 * MM))
    reference_lines(ax)
    ax.axvspan(-0.5, 2.5, color="#f5f5f5", zorder=0, lw=0)
    ax.text(1.0, 1.06, "TCGA-LGG pilot, expert VASARI: directional, not adjudicated",
            ha="center", fontsize=6, color=GREY)
    ax.text(3.0, 1.06, "BraTS 2021: Inconclusive", ha="center", fontsize=6,
            color=GREY)
    offs = np.linspace(-0.27, 0.27, 4)
    for i, (_, m, s) in enumerate(rows):
        for j, c in enumerate(CONDS):
            ax.errorbar(i + offs[j], m[j], yerr=s[j], fmt="o", ms=3.6,
                        color=COND_COL[c], mew=0, lw=0.8,
                        label=COND_LABEL[c] if i == 0 else None)
            ax.text(i + offs[j], 0.03, f"{m[j]:.3f}", rotation=90, ha="center",
                    va="bottom", fontsize=5.2, color=COND_COL[c])
    ax.set_xticks(range(4))
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("AUROC (mean $\\pm$ SD)")
    ax.legend(ncol=4, frameon=False, fontsize=6, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.25)
    save(fig, "sfig_glioma_domainb")


def fig_p2_ablation():
    fam = ["MI", "HYP", "CD"]
    lv = {("MI", "ablated"): [.899, .965, .923, .937], ("MI", "full"): [.899, 1.0, .931, .957],
          ("HYP", "ablated"): [.886, .945, .919, .935], ("HYP", "full"): [.886, 1.0, .944, .975],
          ("CD", "ablated"): [.897, .868, .902, .910], ("CD", "full"): [.897, 1.0, .931, .971]}
    pib2 = {("MI", "ablated"): (.024, .021, .027), ("MI", "full"): (.032, .024, .039),
            ("HYP", "ablated"): (.033, .029, .036), ("HYP", "full"): (.058, .054, .063),
            ("CD", "ablated"): (.005, -.004, .015), ("CD", "full"): (.035, .026, .046)}
    pimax = {("MI", "ablated"): -.043, ("MI", "full"): -.069, ("HYP", "ablated"): -.026,
             ("HYP", "full"): -.056, ("CD", "ablated"): .005, ("CD", "full"): -.069}
    counts = {("MI", "ablated"): (0, 3, 8), ("MI", "full"): (3, 3, 0),
              ("HYP", "ablated"): (0, 2, 0), ("HYP", "full"): (7, 2, 0),
              ("CD", "ablated"): (0, 4, 2), ("CD", "full"): (7, 1, 0)}
    keys = [(f, v) for f in fam for v in ("ablated", "full")]
    fig = plt.figure(figsize=(180 * MM, 70 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    offs = np.linspace(-0.27, 0.27, 4)
    for i, k in enumerate(keys):
        for j, c in enumerate(CONDS):
            ax.plot(i + offs[j], lv[k][j], "o", ms=3.4, color=COND_COL[c],
                    mew=0, label=COND_LABEL[c] if i == 0 else None)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{f}\n{v}" for f, v in keys], fontsize=5.8)
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel("Pooled AUROC (five seeds)")
    ax.legend(frameon=False, fontsize=5.6, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Levels: the vocabulary (B3) leads", fontsize=7)
    panel_label(ax, "a", x=-0.2)

    ax = fig.add_subplot(gs[1])
    ax.axvspan(-MARGIN, MARGIN, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=GREY, lw=0.6)
    for i, k in enumerate(keys):
        yy = len(keys) - 1 - i
        p, lo, hi = pib2[k]
        ci_point(ax, yy + 0.13, p, lo, hi, RESOLVED if (lo > 0 or hi < 0) else UNRESOLVED)
        ax.plot(pimax[k], yy - 0.13, "s", ms=3.6, color=RED, mew=0)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{f} {v}" for f, v in keys][::-1], fontsize=6)
    ax.set_xlim(-0.08, 0.08)
    ax.set_xlabel("$\\Delta$AUROC")
    ax.set_title("PI$-$B2 (circle) vs PI$-$max(B2, B3) (square)",
                 fontsize=6.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    panel_label(ax, "b", x=-0.30)

    ax = fig.add_subplot(gs[2])
    w = 0.26
    names = ["names the family", "names a form statement", "survives all 5 seeds"]
    cols = [BLUE, "#9ecae1", RED]
    for i, k in enumerate(keys):
        yy = len(keys) - 1 - i
        for j in range(3):
            ax.barh(yy + (1 - j) * w, counts[k][j], height=w, color=cols[j],
                    label=names[j] if i == 0 else None)
            ax.text(counts[k][j] + 0.15, yy + (1 - j) * w, str(counts[k][j]),
                    va="center", fontsize=5.2)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{f} {v}" for f, v in keys][::-1], fontsize=6)
    ax.set_xlim(0, 9.5)
    ax.set_xlabel("Of the 8 strongest pairs")
    ax.set_title("Is the withheld family named?", fontsize=6.6)
    ax.legend(frameon=False, fontsize=5.4, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    panel_label(ax, "c", x=-0.30)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.3)
    save(fig, "sfig_p2_ablation")


def fig_p1_semisynthetic():
    rows = [("none (label noise)", "original", (1, 1, 3), 2),
            ("(i) redundancy", "original", (0, 0, 5), 2),
            ("(iii) out-of-ontology", "original", (0, 1, 4), 2),
            ("(ii-a) additive", "original", (2, 0, 3), 0),
            ("(ii-b) synergistic", "original", (0, 0, 5), 1),
            ("(ii-a) additive", "first correction", (5, 0, 0), 0),
            ("(ii-b) synergistic", "first correction", (0, 2, 3), 1),
            ("(ii-a) additive", "corrected", (5, 0, 0), 0),
            ("(ii-b) synergistic", "corrected", (0, 5, 0), 1)]
    aurocs = [(.510, .490, .501, .499, .523), (.705, .712, .713, .693, .730),
              (.757, .524, .749, .753, .709), (.757, .817, .792, .746, .869),
              (.510, .571, .501, .499, .550), (.760, .820, .877, .767, .868),
              (.510, .568, .507, .523, .549), (.757, .817, .864, .822, .869),
              (.510, .571, .496, .655, .550)]
    fig = plt.figure(figsize=(180 * MM, 130 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15],
                          width_ratios=[0.8, 1.0, 1.0], hspace=0.5, wspace=0.3)
    ax = fig.add_subplot(gs[0, :])
    cols = [BLUE, "#CC79A7", LIGHT]
    lbls = ["read (ii-a)", "read (ii-b)", "no read"]
    for i, (cfg, heads, reads, correct) in enumerate(rows):
        y = len(rows) - 1 - i
        left = 0
        for j in range(3):
            ax.barh(y, reads[j], left=left, color=cols[j], height=0.65,
                    ec="black" if j == correct else "none", lw=0.9,
                    label=lbls[j] if i == 0 else None)
            if reads[j]:
                ax.text(left + reads[j] / 2, y, str(reads[j]), ha="center",
                        va="center", fontsize=5.6)
            left += reads[j]
        b2, b3, pi, fc, lf = aurocs[i]
        ax.text(5.15, y, f"{b2:.3f}  {b3:.3f}  {pi:.3f}  {fc:.3f}  {lf:.3f}",
                va="center", fontsize=5.4, family="DejaVu Sans Mono")
    ax.text(5.15, len(rows) - 0.35, "  B2     B3     PI     FC     LF",
            fontsize=5.4, family="DejaVu Sans Mono", color=GREY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{c} | {h}" for c, h, _, _ in rows][::-1], fontsize=5.8)
    ax.set_xlim(0, 8.2)
    ax.set_xticks(range(6))
    ax.spines["bottom"].set_bounds(0, 5)
    ax.set_xlabel("Seeds of five (outlined: the read the construction calls for)")
    ax.legend(frameon=False, fontsize=5.8, ncol=3, loc="lower left",
              bbox_to_anchor=(0.0, 1.0))
    ax.xaxis.set_label_coords(5 / 8.2 / 2, -0.12)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    panel_label(ax, "a", x=-0.2, y=1.06)

    ax = fig.add_subplot(gs[1, 0])
    n = np.array([150, 300, 444])
    hw = {"PI$-$B2": [.075, .052, .042], "FC$-$B2": [.069, .063, .043],
          "FC$-$PI": [.078, .057, .050], "B3$-$B2": [.117, .091, .070],
          "mean": [.085, .066, .051]}
    for k, v in hw.items():
        ax.plot(n, v, "o-" if k == "mean" else "o:", ms=3,
                lw=1.2 if k == "mean" else 0.7,
                color="#202124" if k == "mean" else GREY, label=k if k == "mean" else None)
    nn = np.linspace(150, 444, 50)
    ax.plot(nn, 0.085 * np.sqrt(150 / nn), color=RED, lw=0.9, ls="--",
            label="$n^{-1/2}$ from $n$ = 150")
    ax.axhline(MARGIN, color=BLUE, lw=0.7)
    ax.text(160, 0.022, "$\\pm$0.02 margin", fontsize=5.6, color=BLUE)
    ax.set_xlabel("Cohort size $n$")
    ax.set_ylabel("Contrast half-width")
    ax.set_ylim(0, 0.13)
    ax.legend(frameon=False, fontsize=5.6)
    panel_label(ax, "b", x=-0.3, y=1.06)

    genes = ["TP53", "EGFR", "KRAS", "STK11", "KEAP1", "RBM10"]
    c = {
        "PI-B2": {"original": [(-.003, -.029, .022), (-.010, -.051, .022), (-.002, -.045, .041), (-.008, -.045, .026), (-.001, -.042, .037), (-.004, -.045, .038), (-.013, -.065, .034), (-.012, -.060, .029), (-.042, -.096, .008), (-.010, -.040, .015), (.016, -.046, .081), (-.013, -.109, .127)],
                  "corrected": [(-.004, -.044, .030), (.002, -.021, .026), (-.019, -.070, .028), (-.023, -.063, .014), (-.006, -.047, .034), (.000, -.043, .044), (-.005, -.055, .042), (-.034, -.086, .021), (-.030, -.081, .024), (-.016, -.042, .014), (.004, -.055, .067), (-.006, -.106, .103)]},
        "FC-B2": {"original": [(-.015, -.042, .010), (-.004, -.033, .026), (-.015, -.073, .040), (-.027, -.098, .043), (-.011, -.057, .036), (-.005, -.050, .041), (.018, -.027, .064), (-.008, -.069, .053), (-.028, -.082, .034), (-.012, -.053, .033), (-.008, -.091, .076), (-.014, -.113, .127)],
                  "corrected": [(-.009, -.033, .015), (-.005, -.029, .021), (-.062, -.117, -.003), (-.035, -.088, .025), (-.012, -.058, .033), (.002, -.043, .054), (-.005, -.062, .054), (-.013, -.061, .037), (-.005, -.068, .066), (-.011, -.066, .046), (.005, -.082, .093), (-.060, -.177, .084)]},
    }
    for j, key in enumerate(["PI-B2", "FC-B2"]):
        ax = fig.add_subplot(gs[1, 1 + j])
        ax.axvspan(-MARGIN, MARGIN, color=BAND, lw=0, zorder=0)
        ax.axvline(0, color=GREY, lw=0.6)
        for gi, g in enumerate(genes):
            for pi_, proto in enumerate(("patient", "site")):
                y = (len(genes) - 1 - gi) * 1.0 + (0.2 if proto == "patient" else -0.2)
                for head, dy, col in (("original", 0.07, GREY), ("corrected", -0.07, BLUE)):
                    p, lo, hi = c[key][head][gi * 2 + pi_]
                    ci_point(ax, y + dy, p, lo, hi,
                             RESOLVED if (lo > 0 or hi < 0) else col,
                             marker="o" if proto == "patient" else "s", ms=3)
        ax.set_yticks(range(len(genes)))
        ax.set_yticklabels(genes[::-1] if j == 0 else [], style="italic")
        ax.set_xlim(-0.19, 0.14)
        ax.set_title(key.replace("-", "$-$") + " on the real labels", fontsize=7)
        ax.set_xlabel("$\\Delta$AUROC (95% hierarchical CI)")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        if j == 0:
            panel_label(ax, "c", x=-0.2, y=1.06)
    fig.legend(handles=[
        Line2D([], [], color=GREY, marker="o", ms=3, label="original heads"),
        Line2D([], [], color=BLUE, marker="o", ms=3, label="corrected heads"),
        Line2D([], [], color=RESOLVED, marker="o", ms=3, label="interval excludes 0"),
        Line2D([], [], color=GREY, marker="o", ls="", mfc="white", ms=3, label="patient-preserved"),
        Line2D([], [], color=GREY, marker="s", ls="", mfc="white", ms=3, label="site-preserved")],
        loc="lower center", ncol=5, frameon=False, fontsize=6)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.94, bottom=0.12)
    save(fig, "sfig_p1_semisynthetic")


if __name__ == "__main__":
    fig_kras_premise()
    fig_cptac_transfer()
    fig_cptac_refit()
    fig_cptac_power()
    fig_mutation_prevalence()
    fig_kras_coactivation()
    fig_kras_interactions()
    fig_design_power()
    fig_literature_power_audit()
    fig_controls()
    fig_threshold_sensitivity()
    fig_glioma()
    fig_p2_ablation()
    fig_p1_semisynthetic()
    print("wrote supplementary figures")
