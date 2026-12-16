"""Build the three results figures of the Scientific Reports article from
the same data files as the tables they replace (now Supplementary Tables):

  figures/fig_luad_results.pdf    Fig. 2  levels and all 48 LUAD contrasts
                                          (tab_mutation_luad, tab_luad_contrasts)
  figures/fig_crossdomain.pdf     Fig. 3  glioma, ECG and CPTAC levels and the
                                          12 cross-domain contrasts
                                          (tab_crossdomain_merged_SR,
                                          tab_crossdomain_contrasts_SR)
  figures/fig_encoder_kras.pdf    Fig. 4  CTransPath versus UNI2-h, and the
                                          KRAS pattern-pair interaction matrix
                                          (tab_e4_uni2h, tab_kras_interactions)

Run from paper1_medical/:  python scripts/make_main_figures_SR.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "figures"

MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 600,
})

GENES = ["TP53", "EGFR", "STK11", "KEAP1", "KRAS", "RBM10"]
CONDS = ["B2", "B3", "PI", "FC"]
COND_LABEL = {"B2": "B2 encoder", "B3": "B3 vocabulary",
              "PI": "PI-ABMIL", "FC": "FC-MIL"}
COND_COL = {"B2": "#0072B2", "B3": "#E69F00", "PI": "#009E73", "FC": "#CC79A7"}
PROTO_MARK = {"patient": "o", "site": "s"}
PROTO_LABEL = {"patient": "patient-preserved", "site": "site-preserved"}
CONTRASTS = [("PI-B2", "PI$-$B2\n(ii-a) additive gain"),
             ("FC-B2", "FC$-$B2\nequivalence gate"),
             ("FC-PI", "FC$-$PI\n(ii-b) non-additive gain"),
             ("B3-B2", "B3$-$B2\nwhat the vocabulary omits")]
MARGIN = 0.02
RESOLVED = "#202124"
UNRESOLVED = "#9aa0a6"
BAND = "#d6ecf7"


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom")


def reference_lines(ax, horizontal=True):
    line = ax.axhline if horizontal else ax.axvline
    line(0.5, color="#5f6368", lw=0.6, ls=":", zorder=0)
    line(0.70, color="#c5221f", lw=0.7, ls="--", zorder=0)


def forest_cell(ax, y, point, lo, hi, marker, ms=3.6):
    resolved = lo > 0 or hi < 0
    col = RESOLVED if resolved else UNRESOLVED
    ax.plot([lo, hi], [y, y], color=col, lw=1.1 if resolved else 0.8,
            solid_capstyle="butt", zorder=2)
    ax.plot(point, y, marker=marker, ms=ms, color=col,
            mfc=col if resolved else "white", mew=0.8, zorder=3)


def forest_axes(ax, title, xlim):
    ax.axvspan(-MARGIN, MARGIN, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color="#5f6368", lw=0.6, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_title(title, fontsize=6.8, linespacing=1.15)
    ax.set_xlabel("$\\Delta$AUROC")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


# --------------------------------------------------------------------------
# Fig. 2  LUAD
# --------------------------------------------------------------------------
def fig_luad():
    lv = pd.read_csv(DATA / "luad_pooled_oof_aurocs_by_seed.csv")
    agg = lv.groupby(["protocol", "gene", "condition"]).pooled_oof_auroc
    mean, sd = agg.mean(), agg.std(ddof=1)
    ct = pd.read_csv(DATA / "luad_hierarchical_contrasts.csv")

    fig = plt.figure(figsize=(180 * MM, 132 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.42)
    top = gs[0].subgridspec(1, 2, wspace=0.08)
    bot = gs[1].subgridspec(1, 4, wspace=0.10)

    offs = dict(zip(CONDS, np.linspace(-0.27, 0.27, 4)))
    for i, proto in enumerate(["patient", "site"]):
        ax = fig.add_subplot(top[i])
        reference_lines(ax)
        for c in CONDS:
            x = np.arange(len(GENES)) + offs[c]
            m = [mean[(proto, g, c)] for g in GENES]
            s = [sd[(proto, g, c)] for g in GENES]
            ax.errorbar(x, m, yerr=s, fmt=PROTO_MARK[proto], ms=3.4,
                        color=COND_COL[c], mfc=COND_COL[c], mew=0, lw=0.7,
                        capsize=0, label=COND_LABEL[c])
        ax.set_xticks(range(len(GENES)))
        ax.set_xticklabels(GENES, style="italic")
        ax.set_ylim(0.34, 0.74)
        ax.set_xlim(-0.6, len(GENES) - 0.4)
        ax.set_title(f"{PROTO_LABEL[proto].capitalize()} outer folds")
        if i == 0:
            ax.set_ylabel("Pooled out-of-fold AUROC\n(mean $\\pm$ SD, five seeds)")
            panel_label(ax, "a", x=-0.13)
            ax.text(len(GENES) - 0.45, 0.705, "Conclusive threshold 0.70",
                    ha="right", va="bottom", fontsize=6, color="#c5221f")
            ax.text(-0.55, 0.495, "chance", ha="left",
                    va="top", fontsize=6, color="#5f6368")
            ax.legend(ncol=4, loc="lower left", frameon=False,
                      handletextpad=0.2, columnspacing=0.9,
                      bbox_to_anchor=(0.0, -0.01))
        else:
            ax.set_yticklabels([])

    ypos = {}
    for gi, g in enumerate(GENES):
        base = (len(GENES) - 1 - gi) * 1.0
        ypos[(g, "patient")] = base + 0.17
        ypos[(g, "site")] = base - 0.17
    for j, (key, title) in enumerate(CONTRASTS):
        ax = fig.add_subplot(bot[j])
        xlim = (-0.20, 0.13)
        forest_axes(ax, title, xlim)
        for gi in range(0, len(GENES), 2):
            yb = (len(GENES) - 1 - gi)
            ax.axhspan(yb - 0.5, yb + 0.5, color="#f5f5f5", zorder=0, lw=0)
        for _, r in ct[ct.contrast == key].iterrows():
            forest_cell(ax, ypos[(r.gene, r.protocol)], r.point, r.ci_lo,
                        r.ci_hi, PROTO_MARK[r.protocol])
        ax.set_ylim(-0.6, len(GENES) - 0.4)
        ax.set_yticks(range(len(GENES)))
        if j == 0:
            ax.set_yticklabels(GENES[::-1], style="italic")
            panel_label(ax, "b", x=-0.20)
        else:
            ax.set_yticklabels([])
    handles = [
        Line2D([], [], marker="o", ls="-", color=RESOLVED, ms=3.6,
               label="interval excludes 0"),
        Line2D([], [], marker="o", ls="-", color=UNRESOLVED, mfc="white",
               ms=3.6, label="unresolved"),
        Line2D([], [], marker="o", ls="", color="#5f6368", mfc="white",
               ms=3.6, label="patient-preserved"),
        Line2D([], [], marker="s", ls="", color="#5f6368", mfc="white",
               ms=3.6, label="site-preserved"),
        Patch(color=BAND, label="$\\pm$0.02 equivalence margin"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.005), handletextpad=0.4,
               columnspacing=1.4)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.11)
    fig.savefig(OUT / "fig_luad_results.pdf")
    fig.savefig(OUT / "fig_luad_results.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. 3  Cross-domain
# --------------------------------------------------------------------------
CPTAC_REFIT = {"B2": 0.665, "B3": 0.667, "PI": 0.698, "FC": 0.669}
CPTAC_FROZEN = (0.53, 0.42, 0.64)  # tab_crossdomain_merged_SR, panel c


def fig_crossdomain():
    ecg = pd.read_csv(DATA / "ecg_bootstrap_aurocs.csv")
    gli = pd.read_csv(DATA / "glioma_mgmt_bootstrap_aurocs.csv")
    lev = pd.concat([gli, ecg])
    ecg_c = pd.read_csv(DATA / "ecg_bootstrap_contrasts.csv")
    gli_c = pd.read_csv(DATA / "glioma_mgmt_bootstrap_contrasts.csv")
    con = pd.concat([gli_c, ecg_c])
    luad = pd.read_csv(DATA / "luad_hierarchical_contrasts.csv")
    luad = luad[(luad.gene == "TP53") & (luad.protocol == "patient")]

    targets = [("mgmt", "Glioma MRI\nMGMT ($n$ = 577)"),
               ("sex", "ECG\nsex ($n$ = 18,869)"),
               ("age65", "ECG\nage $\\geq$ 65 ($n$ = 18,869)")]
    fig = plt.figure(figsize=(180 * MM, 118 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.55)
    ax = fig.add_subplot(gs[0])
    reference_lines(ax)
    offs = dict(zip(CONDS, np.linspace(-0.27, 0.27, 4)))
    for ti, (t, _) in enumerate(targets):
        for c in CONDS:
            r = lev[(lev.target == t) & (lev.condition == c)].iloc[0]
            ax.errorbar(ti + offs[c], r.auroc,
                        yerr=[[r.auroc - r.ci_lo], [r.ci_hi - r.auroc]],
                        fmt="o", ms=3.4, color=COND_COL[c], mew=0, lw=0.8,
                        label=COND_LABEL[c] if ti == 0 else None)
    xf = 3.0
    m, lo, hi = CPTAC_FROZEN
    ax.errorbar(xf - 0.2, m, yerr=[[m - lo], [hi - m]], fmt="D", ms=3.4,
                color="#5f6368", mew=0, lw=0.8)
    ax.text(xf - 0.26, 0.47, "frozen\nTCGA\npipeline", ha="right",
            va="center", fontsize=5.6, color="#5f6368", linespacing=1.0)
    for k, c in enumerate(CONDS):
        ax.plot(xf + 0.08 + 0.1 * k, CPTAC_REFIT[c], "o", ms=3.4,
                color=COND_COL[c], mew=0)
    ax.text(xf + 0.23, 0.645, "re-fitted\nin CPTAC", ha="center",
            va="top", fontsize=5.6, color="#5f6368", linespacing=1.0)
    ax.set_xticks(range(4))
    ax.set_xticklabels([lbl for _, lbl in targets]
                       + ["CPTAC-LUAD\n$TP53$ ($n$ = 106)"])
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0.40, 0.95)
    ax.set_ylabel("Pooled out-of-fold AUROC\n(95% hierarchical CI)")
    ax.legend(ncol=4, loc="lower left", frameon=False, handletextpad=0.2,
              columnspacing=0.9, bbox_to_anchor=(0.02, 1.0))
    ax.text(3.52, 0.705, "0.70", ha="right", va="bottom", fontsize=6,
            color="#c5221f")
    for ti, verdict in enumerate(["Inconclusive\nregime (iii) by level",
                                  "Conclusive\nregime (i) certified",
                                  "Conclusive\nregime (i) certified",
                                  "Inconclusive\nno regime"]):
        ax.text(ti, 0.405, verdict, ha="center", va="bottom", fontsize=5.8,
                color="#202124", linespacing=1.05,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    panel_label(ax, "a", x=-0.055)

    bot = gs[1].subgridspec(1, 4, wspace=0.10)
    rows = [("mgmt", "MGMT"), ("sex", "ECG sex"), ("age65", "ECG age"),
            ("luad", "LUAD $TP53$\n(reference)")]
    for j, (key, title) in enumerate(CONTRASTS):
        ax = fig.add_subplot(bot[j])
        xlim = (-0.30, 0.10) if key == "B3-B2" else (-0.08, 0.08)
        forest_axes(ax, title, xlim)
        for ri, (t, _) in enumerate(rows):
            y = len(rows) - 1 - ri
            if t == "luad":
                r = luad[luad.contrast == key].iloc[0]
            else:
                r = con[(con.target == t) & (con.contrast == key)].iloc[0]
            forest_cell(ax, y, r.point, r.ci_lo, r.ci_hi,
                        "D" if t == "luad" else "o")
            inside = r.ci_lo >= -MARGIN and r.ci_hi <= MARGIN
            if inside:
                ax.text(xlim[1], y, "equivalent", ha="right",
                        va="center", fontsize=5.4, color="#1a73e8")
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(range(len(rows)))
        if j == 0:
            ax.set_yticklabels([lbl for _, lbl in rows][::-1])
            panel_label(ax, "b", x=-0.30)
        else:
            ax.set_yticklabels([])
        ax.axhline(0.5, color="#dadce0", lw=0.6)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.935, bottom=0.09)
    fig.savefig(OUT / "fig_crossdomain.pdf")
    fig.savefig(OUT / "fig_crossdomain.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. 4  Encoder ablation and KRAS interactions
# --------------------------------------------------------------------------
PATTERNS = ["lepidic", "acinar", "papillary", "cribriform", "micropapillary",
            "solid"]


def fig_encoder_kras():
    old = pd.read_csv(DATA / "luad_pooled_oof_aurocs_by_seed.csv")
    new = pd.read_csv(DATA / "e4_uni2h_pooled_oof_aurocs_by_seed.csv")
    b2o = old[old.condition == "B2"].groupby(["protocol", "gene"]).pooled_oof_auroc.mean()
    b2n = new[new.condition == "B2"].groupby(["protocol", "gene"]).pooled_oof_auroc.mean()
    co = pd.read_csv(DATA / "luad_hierarchical_contrasts.csv")
    cn = pd.read_csv(DATA / "e4_uni2h_hierarchical_contrasts.csv")
    hw = co.merge(cn, on=["protocol", "gene", "contrast"], suffixes=("_c", "_u"))
    hw["w_c"] = (hw.ci_hi_c - hw.ci_lo_c) / 2
    hw["w_u"] = (hw.ci_hi_u - hw.ci_lo_u) / 2
    inter = pd.read_csv(DATA / "luad_interaction_stability.csv")
    inter = inter[inter.gene == "KRAS"]

    fig = plt.figure(figsize=(180 * MM, 66 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 1.1], wspace=0.42)

    ax = fig.add_subplot(gs[0])
    reference_lines(ax, horizontal=False)
    for gi, g in enumerate(GENES):
        for proto, dy in (("patient", 0.15), ("site", -0.15)):
            y = len(GENES) - 1 - gi + dy
            a, b = b2o[(proto, g)], b2n[(proto, g)]
            ax.annotate("", xy=(b, y), xytext=(a, y),
                        arrowprops=dict(arrowstyle="-|>", lw=0.8,
                                        color="#0072B2" if g == "KEAP1" else "#80868b",
                                        shrinkA=0, shrinkB=2, mutation_scale=6))
            ax.plot(a, y, PROTO_MARK[proto], ms=3.4, color="#80868b",
                    mfc="white", mew=0.8)
            ax.plot(b, y, PROTO_MARK[proto], ms=3.4, color="#0072B2", mew=0)
    ax.set_yticks(range(len(GENES)))
    ax.set_yticklabels(GENES[::-1], style="italic")
    ax.set_xlim(0.45, 0.76)
    ax.set_ylim(-0.6, len(GENES) - 0.4)
    ax.set_xlabel("Encoder-only AUROC (B2), mean of five seeds")
    ax.set_title("Encoder sets the level", fontsize=7)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color="#80868b", mfc="white",
               ms=3.4, label="CTransPath"),
        Line2D([], [], marker="o", ls="", color="#0072B2", ms=3.4,
               label="UNI2-h"),
        Line2D([], [], marker="o", ls="", color="#5f6368", mfc="white",
               ms=3.4, label="patient"),
        Line2D([], [], marker="s", ls="", color="#5f6368", mfc="white",
               ms=3.4, label="site")],
        loc="lower right", frameon=False, fontsize=5.8, handletextpad=0.2,
        borderaxespad=0.1)
    panel_label(ax, "a", x=-0.16)

    ax = fig.add_subplot(gs[1])
    lim = (0.0, 0.13)
    ax.plot(lim, lim, color="#5f6368", lw=0.6, ls="--", zorder=0)
    ax.axhspan(0, MARGIN, color=BAND, lw=0, zorder=0)
    ax.axvspan(0, MARGIN, color=BAND, lw=0, zorder=0)
    for proto in ("patient", "site"):
        d = hw[hw.protocol == proto]
        ax.plot(d.w_c, d.w_u, PROTO_MARK[proto], ms=3.0, color="#0072B2",
                mfc="none" if proto == "site" else "#0072B2", mew=0.7,
                alpha=0.85, ls="")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Interval half-width, CTransPath")
    ax.set_ylabel("Interval half-width, UNI2-h")
    ax.set_title("but not the width", fontsize=7)
    ax.text(0.127, 0.006, f"mean {hw.w_c.mean():.3f} vs {hw.w_u.mean():.3f}\n"
            f"48 contrasts", ha="right", va="bottom", fontsize=5.8,
            color="#202124")
    panel_label(ax, "b", x=-0.30)

    ax = fig.add_subplot(gs[2])
    n = len(PATTERNS)
    mat = np.full((n, n), np.nan)
    for _, r in inter.iterrows():
        p, q = [s.strip() for s in r.pair.split("×")]
        i, j = sorted((PATTERNS.index(p), PATTERNS.index(q)))
        if r.protocol == "patient":
            mat[i, j] = r.mean_index
        else:
            mat[j, i] = r.mean_index
    vmax = np.nanmax(np.abs(mat))
    im = ax.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(0, -vmax, vmax))
    for i in range(n):
        for j in range(n):
            if not np.isnan(mat[i, j]):
                v = mat[i, j]
                ax.text(j, i, f"{v:+.2f}".replace("+0", "+").replace("-0", "$-$"),
                        ha="center", va="center", fontsize=5.0,
                        color="white" if abs(v) > 0.6 * vmax else "#202124")
    mi, si = PATTERNS.index("micropapillary"), PATTERNS.index("solid")
    for (i, j) in ((mi, si), (si, mi)):
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                               ec="black", lw=1.2))
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    short = ["lep", "aci", "pap", "cri", "mic", "sol"]
    ax.set_xticklabels(short)
    ax.set_yticklabels(short)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("$KRAS$ pattern-pair interactions\n"
                 "upper: patient-preserved; lower: site-preserved",
                 fontsize=6.6, linespacing=1.3)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Choquet interaction index", fontsize=6)
    cb.ax.tick_params(labelsize=5.6, width=0.5)
    cb.outline.set_linewidth(0.5)
    panel_label(ax, "c", x=-0.12, y=1.10)

    fig.subplots_adjust(left=0.07, right=0.93, top=0.86, bottom=0.17)
    fig.savefig(OUT / "fig_encoder_kras.pdf")
    fig.savefig(OUT / "fig_encoder_kras.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_luad()
    fig_crossdomain()
    fig_encoder_kras()
    print("wrote fig_luad_results, fig_crossdomain, fig_encoder_kras")
