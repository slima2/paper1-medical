"""Draw the exact-value records of the main figures (formerly Supplementary
Tables S7-S11) as annotated matrices: every cell prints its value, interval
and seed count, and its colour encodes the value.

    sfig_luad_levels         LUAD levels, mean +- SD, and the B3-B2 interval
    sfig_luad_contrasts      the 48 LUAD contrasts of the regime rule
    sfig_e4_uni2h            UNI2-h encoder ablation: levels and 48 contrasts
    sfig_crossdomain_levels  MGMT, ECG and CPTAC levels with verdict/regime
    sfig_crossdomain_contrasts  the cross-domain contrasts

Run from paper1_medical/:  python scripts/make_record_figures_SR.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm, colors
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_main_figures_SR import DATA, MM, OUT, panel_label

GENES = ["TP53", "EGFR", "STK11", "KEAP1", "KRAS", "RBM10"]
NPOS = {"TP53": 220, "EGFR": 67, "STK11": 58, "KEAP1": 79, "KRAS": 124, "RBM10": 30}
CONDS = ["B2", "B3", "PI", "FC"]
COND_ROW = {"B2": "B2  encoder", "B3": "B3  vocabulary", "PI": "PI-ABMIL  concat",
            "FC": "FC-MIL  Choquet"}
CONTRASTS = [("PI-B2", "PI$-$B2\n(ii-a) additive"),
             ("FC-B2", "FC$-$B2\nequivalence gate"),
             ("FC-PI", "FC$-$PI\n(ii-b) non-additive"),
             ("B3-B2", "B3$-$B2\nwhat the vocabulary omits")]
PROTO = [("patient", "Patient-preserved outer folds"),
         ("site", "Site-preserved outer folds")]
MARGIN = 0.02
INK = "#202124"
GREY = "#5f6368"

LEVEL_CMAP = matplotlib.colormaps["YlGnBu"]
LEVEL_NORM = colors.Normalize(0.40, 0.95)
DIFF_CMAP = matplotlib.colormaps["RdBu"]
DIFF_NORM = colors.TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.16)

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.5, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def num(v, d=3, sign=False, lead=False):
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    if not lead:
        s = s.replace("0.", ".", 1)
    return s.replace("-", "\u2212")


def ink_on(rgba):
    r, g, b, _ = rgba
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else INK


def cell(ax, x, y, w, h, text, fill="white", bold=False, edge=None, size=5.6,
         color=None):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor="white", lw=1.2,
                           zorder=1))
    if edge:
        ax.add_patch(Rectangle((x + 0.03, y + 0.05), w - 0.06, h - 0.10, fill=False,
                               edgecolor=edge, lw=1.1, zorder=3))
    if color is None:
        color = ink_on(colors.to_rgba(fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", color=color, linespacing=1.15,
            zorder=4)


def grid_axes(ax, ncols, nrows):
    ax.set_xlim(0, ncols)
    ax.set_ylim(nrows, 0)
    ax.axis("off")


def row_label(ax, y, text, italic=False, size=6.4):
    ax.text(-0.08, y, text, ha="right", va="center", fontsize=size,
            style="italic" if italic else "normal", color=INK)


def col_header(ax, x, y, text, size=6.0, bold=True):
    ax.text(x, y, text, ha="center", va="bottom", fontsize=size,
            fontweight="bold" if bold else "normal", color=INK, linespacing=1.1)


def colorbar(fig, rect, cmap, norm, label, ticks):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal", ticks=ticks)
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.outline.set_linewidth(0.4)
    cb.set_label(label, fontsize=6, labelpad=2)
    cb.ax.xaxis.set_label_position("top")


def contrast_text(r):
    seeds = f"{int(r.positive_seeds)}/5"
    return (f"{num(r.point, sign=True)}  ({seeds})\n"
            f"[{num(r.ci_lo, sign=True)}, {num(r.ci_hi, sign=True)}]")


def contrast_grid(ax, ct, title_y=-0.95):
    """Six genes by four contrasts, the two protocols side by side."""
    grid_axes(ax, 8, len(GENES))
    for pi, (proto, ptitle) in enumerate(PROTO):
        x0 = pi * 4
        ax.text(x0 + 2, title_y - 0.55, ptitle, ha="center", va="bottom",
                fontsize=6.6, fontweight="bold", color=INK)
        ax.plot([x0 + 0.08, x0 + 3.92], [title_y - 0.5] * 2, color=GREY, lw=0.5)
        for ci, (key, lab) in enumerate(CONTRASTS):
            col_header(ax, x0 + ci + 0.5, -0.12, lab, size=5.4, bold=False)
            for gi, g in enumerate(GENES):
                r = ct[(ct.protocol == proto) & (ct.gene == g) &
                       (ct.contrast == key)].iloc[0]
                resolved = r.ci_lo > 0 or r.ci_hi < 0
                inside = -MARGIN < r.ci_lo and r.ci_hi < MARGIN
                txt = contrast_text(r) + ("\ninside \u00b10.02" if inside else "")
                cell(ax, x0 + ci, gi, 1, 1, txt,
                     fill=DIFF_CMAP(DIFF_NORM(r.point)), bold=resolved,
                     edge=INK if resolved else None, size=5.3)
    for gi, g in enumerate(GENES):
        row_label(ax, gi + 0.5, g, italic=True)
    ax.plot([4, 4], [0, len(GENES)], color="white", lw=4, zorder=5)


# --------------------------------------------------------------------------
def luad_levels(path):
    lv = pd.read_csv(DATA / path)
    g = lv.groupby(["protocol", "gene", "condition"]).pooled_oof_auroc
    return g.mean(), g.std(ddof=1)


def fig_luad_levels():
    mean, sd = luad_levels("luad_pooled_oof_aurocs_by_seed.csv")
    ct = pd.read_csv(DATA / "luad_hierarchical_contrasts.csv")
    fig = plt.figure(figsize=(180 * MM, 122 * MM))
    cols = GENES + ["Mean"]
    for pi, (proto, ptitle) in enumerate(PROTO):
        ax = fig.add_axes([0.17, 0.53 - pi * 0.43, 0.81, 0.315])
        grid_axes(ax, len(cols), 5)
        ax.text(len(cols) / 2, -1.05, ptitle, ha="center", va="bottom",
                fontsize=7, fontweight="bold", color=INK)
        for j, g in enumerate(GENES):
            col_header(ax, j + 0.5, -0.1,
                       f"$\\it{{{g}}}$\n$n_+$ = {NPOS[g]}", size=6, bold=False)
        col_header(ax, 6.5, -0.1, "Mean\n", size=6, bold=False)
        for i, c in enumerate(CONDS):
            row_label(ax, i + 0.5, COND_ROW[c])
            best = {g: max(CONDS, key=lambda k: mean[(proto, g, k)]) for g in GENES}
            for j, g in enumerate(GENES):
                m, s = mean[(proto, g, c)], sd[(proto, g, c)]
                cell(ax, j, i, 1, 1, f"{num(m)}\n\u00b1{num(s)}",
                     fill=LEVEL_CMAP(LEVEL_NORM(m)), bold=best[g] == c)
            mm = np.mean([mean[(proto, g, c)] for g in GENES])
            cell(ax, 6, i, 1, 1, num(mm), fill="#f1f3f4")
        row_label(ax, 4.5, "B3$-$B2 [95% CI]")
        for j, g in enumerate(GENES):
            r = ct[(ct.protocol == proto) & (ct.gene == g) &
                   (ct.contrast == "B3-B2")].iloc[0]
            resolved = r.ci_lo > 0 or r.ci_hi < 0
            cell(ax, j, 4, 1, 1,
                 f"{num(r.point, sign=True)}\n[{num(r.ci_lo, sign=True)}, "
                 f"{num(r.ci_hi, sign=True)}]",
                 fill=DIFF_CMAP(DIFF_NORM(r.point)), bold=resolved,
                 edge=INK if resolved else None, size=5.4)
        cell(ax, 6, 4, 1, 1, "", fill="white")
        ax.plot([0, 7], [4, 4], color=INK, lw=0.6, zorder=6)
        panel_label(ax, "ab"[pi], x=-0.2, y=1.28)
    colorbar(fig, [0.17, 0.035, 0.3, 0.016], LEVEL_CMAP, LEVEL_NORM,
             "Pooled out-of-fold AUROC (mean over five seeds)",
             [0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    colorbar(fig, [0.62, 0.035, 0.3, 0.016], DIFF_CMAP, DIFF_NORM,
             "B3$-$B2 ($\\Delta$AUROC)", [-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15])
    save(fig, "sfig_luad_levels")


def fig_luad_contrasts():
    ct = pd.read_csv(DATA / "luad_hierarchical_contrasts.csv")
    fig = plt.figure(figsize=(180 * MM, 82 * MM))
    ax = fig.add_axes([0.08, 0.24, 0.91, 0.56])
    contrast_grid(ax, ct)
    hw = ((ct.ci_hi - ct.ci_lo) / 2).mean()
    ax.text(4, len(GENES) + 0.55, f"Mean half-width of the 48 intervals: {num(hw)}",
            ha="center", va="top", fontsize=6, color=GREY)
    colorbar(fig, [0.35, 0.05, 0.3, 0.022], DIFF_CMAP, DIFF_NORM,
             "Point contrast ($\\Delta$AUROC); black outline and bold: interval excludes 0",
             [-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15])
    save(fig, "sfig_luad_contrasts")


def fig_e4_uni2h():
    m_ctp, _ = luad_levels("luad_pooled_oof_aurocs_by_seed.csv")
    m_uni, _ = luad_levels("e4_uni2h_pooled_oof_aurocs_by_seed.csv")
    ct = pd.read_csv(DATA / "e4_uni2h_hierarchical_contrasts.csv")
    ct_ctp = pd.read_csv(DATA / "luad_hierarchical_contrasts.csv")
    fig = plt.figure(figsize=(180 * MM, 150 * MM))

    ax = fig.add_axes([0.08, 0.6, 0.91, 0.28])
    grid_axes(ax, 8, len(GENES))
    heads = ["B2\nCTransPath", "B2\nUNI2-h", "best\nCTransPath", "best\nUNI2-h"]
    for pi, (proto, ptitle) in enumerate(PROTO):
        x0 = pi * 4
        ax.text(x0 + 2, -1.5, ptitle, ha="center", va="bottom", fontsize=6.6,
                fontweight="bold", color=INK)
        ax.plot([x0 + 0.08, x0 + 3.92], [-1.45] * 2, color=GREY, lw=0.5)
        for k, h in enumerate(heads):
            col_header(ax, x0 + k + 0.5, -0.12, h, size=5.6, bold=False)
        for gi, g in enumerate(GENES):
            vals = []
            for mtab in (m_ctp, m_uni):
                best = max(CONDS, key=lambda c: mtab[(proto, g, c)])
                vals.append((mtab[(proto, g, "B2")], best, mtab[(proto, g, best)]))
            entries = [(vals[0][0], ""), (vals[1][0], ""),
                       (vals[0][2], vals[0][1]), (vals[1][2], vals[1][1])]
            for k, (v, name) in enumerate(entries):
                txt = num(v) + (f"\n{name}" if name else "")
                cell(ax, x0 + k, gi, 1, 1, txt, fill=LEVEL_CMAP(LEVEL_NORM(v)),
                     bold=v >= 0.70, edge=INK if v >= 0.70 else None, size=5.6)
    for gi, g in enumerate(GENES):
        row_label(ax, gi + 0.5, g, italic=True)
    ax.plot([4, 4], [0, len(GENES)], color="white", lw=4, zorder=5)
    panel_label(ax, "a", x=-0.07, y=1.3)

    ax = fig.add_axes([0.08, 0.15, 0.91, 0.28])
    contrast_grid(ax, ct)
    hw_u = ((ct.ci_hi - ct.ci_lo) / 2).mean()
    hw_c = ((ct_ctp.ci_hi - ct_ctp.ci_lo) / 2).mean()
    ax.text(4, len(GENES) + 0.5,
            f"Mean half-width of the 48 intervals: {num(hw_c)} under CTransPath, "
            f"{num(hw_u)} under UNI2-h", ha="center", va="top", fontsize=6, color=GREY)
    panel_label(ax, "b", x=-0.07, y=1.3)
    colorbar(fig, [0.12, 0.035, 0.3, 0.013], LEVEL_CMAP, LEVEL_NORM,
             "a: AUROC (outlined: reaches 0.70)", [0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    colorbar(fig, [0.6, 0.035, 0.3, 0.013], DIFF_CMAP, DIFF_NORM,
             "b: point contrast (outlined: interval excludes 0)",
             [-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15])
    save(fig, "sfig_e4_uni2h")


# --------------------------------------------------------------------------
CPTAC_REFIT = {"B2": 0.665, "B3": 0.667, "PI": 0.698, "FC": 0.669}
GLIOMA_SEEDS_POS = {"PI-B2": 2, "FC-B2": 4, "FC-PI": 5, "B3-B2": 0}
XD_TARGETS = [("mgmt", "MGMT methylation\nglioma MRI, BraTS 2021, $n$ = 577", 2),
              ("sex", "Sex\nECG, PTB-XL, 18,869 patients", 3),
              ("age65", "Age $\\geq$ 65\nECG, PTB-XL, 18,869 patients", 3)]
VERDICT = {"mgmt": ("Inconclusive", "(iii) modality ceiling,\nread from levels"),
           "sex": ("Conclusive", "(i) encoder-saturated,\ncertified"),
           "age65": ("Conclusive", "(i) encoder-saturated,\ncertified")}


def fig_crossdomain_levels():
    lev = pd.concat([pd.read_csv(DATA / "glioma_mgmt_bootstrap_aurocs.csv"),
                     pd.read_csv(DATA / "ecg_bootstrap_aurocs.csv")])
    fig = plt.figure(figsize=(180 * MM, 78 * MM))
    ax = fig.add_axes([0.2, 0.08, 0.79, 0.74])
    xs = [0, 1, 2, 3, 4, 5.3, 7.2]
    grid_axes(ax, 7.2, 5)
    heads = ["B2\nencoder", "B3\nvocabulary", "PI\nconcat", "FC\nChoquet",
             "Verdict\n(level vs 0.70)", "Regime\n(from the contrasts)"]
    for k, h in enumerate(heads):
        col_header(ax, (xs[k] + xs[k + 1]) / 2, -0.1, h, size=6, bold=False)
    for i, (t, lab, d) in enumerate(XD_TARGETS):
        row_label(ax, i + 0.5, lab, size=6)
        rows = lev[lev.target == t].set_index("condition")
        best = rows.auroc.max()
        for k, c in enumerate(CONDS):
            r = rows.loc[c]
            txt = f"{r.auroc:.3f}\n[{r.ci_lo:.{d}f}, {r.ci_hi:.{d}f}]"
            cell(ax, xs[k], i, 1, 1, txt, fill=LEVEL_CMAP(LEVEL_NORM(r.auroc)),
                 bold=round(r.auroc, 3) == round(best, 3), size=5.6)
        v, reg = VERDICT[t]
        cell(ax, xs[4], i, xs[5] - xs[4], 1, v,
             fill="#e3f4ea" if v == "Conclusive" else "#f1f3f4", size=6,
             color="#1e6b3a" if v == "Conclusive" else INK, bold=True)
        cell(ax, xs[5], i, xs[6] - xs[5], 1, reg, fill="#f8f9fa", size=5.8)
    row_label(ax, 3.5, "CPTAC-LUAD $\\it{TP53}$, frozen\nTCGA pipeline ($n$ = 106)",
              size=6)
    cell(ax, 0, 3, 4, 1, "0.53 [0.42, 0.64]; 0.48 after Reinhard stain normalisation",
         fill="#f1f3f4", size=6)
    cell(ax, xs[4], 3, xs[5] - xs[4], 1, "Inconclusive", fill="#f1f3f4", size=6,
         bold=True)
    cell(ax, xs[5], 3, xs[6] - xs[5], 1, "not testable: one\ntransported predictor",
         fill="#f8f9fa", size=5.8)
    row_label(ax, 4.5, "CPTAC-LUAD $\\it{TP53}$,\nre-fitted inside CPTAC", size=6)
    for k, c in enumerate(CONDS):
        v = CPTAC_REFIT[c]
        cell(ax, xs[k], 4, 1, 1, f"{v:.3f}", fill=LEVEL_CMAP(LEVEL_NORM(v)),
             bold=c == "PI", size=6)
    cell(ax, xs[4], 4, xs[5] - xs[4], 1, "Inconclusive", fill="#f1f3f4", size=6,
         bold=True)
    cell(ax, xs[5], 4, xs[6] - xs[5], 1, "unresolved: PI$-$B2\nspans zero",
         fill="#f8f9fa", size=5.8)
    for y in (3,):
        ax.plot([0, 7.2], [y, y], color=INK, lw=0.6, zorder=6)
    save(fig, "sfig_crossdomain_levels")


def fig_crossdomain_contrasts():
    gli = pd.read_csv(DATA / "glioma_mgmt_bootstrap_contrasts.csv")
    gli["seeds_positive"] = gli.contrast.map(GLIOMA_SEEDS_POS)
    con = pd.concat([gli, pd.read_csv(DATA / "ecg_bootstrap_contrasts.csv")])
    fig = plt.figure(figsize=(180 * MM, 62 * MM))
    ax = fig.add_axes([0.2, 0.26, 0.79, 0.56])
    grid_axes(ax, 4, 3)
    for ci, (key, lab) in enumerate(CONTRASTS):
        col_header(ax, ci + 0.5, -0.1, lab, size=6, bold=False)
    for i, (t, lab, _) in enumerate(XD_TARGETS):
        row_label(ax, i + 0.5, lab, size=6)
        for ci, (key, _) in enumerate(CONTRASTS):
            r = con[(con.target == t) & (con.contrast == key)].iloc[0]
            resolved = r.ci_lo > 0 or r.ci_hi < 0
            inside = -MARGIN < r.ci_lo and r.ci_hi < MARGIN
            txt = (f"{num(r.point, sign=True, lead=True)}  ({int(r.seeds_positive)}/5)\n"
                   f"[{num(r.ci_lo, sign=True, lead=True)}, "
                   f"{num(r.ci_hi, sign=True, lead=True)}]")
            if inside:
                txt += "\ninside \u00b10.02: equivalent"
            cell(ax, ci, i, 1, 1, txt, fill=DIFF_CMAP(DIFF_NORM(r.point)),
                 bold=resolved or inside, edge=INK if resolved else
                 ("#1a73e8" if inside else None), size=5.8)
    colorbar(fig, [0.42, 0.07, 0.35, 0.03], DIFF_CMAP, DIFF_NORM,
             "Point contrast ($\\Delta$AUROC); black outline: excludes 0; "
             "blue outline: inside the $\\pm$0.02 margin",
             [-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15])
    save(fig, "sfig_crossdomain_contrasts")


if __name__ == "__main__":
    fig_luad_levels()
    fig_luad_contrasts()
    fig_e4_uni2h()
    fig_crossdomain_levels()
    fig_crossdomain_contrasts()
    print("wrote record figures")
