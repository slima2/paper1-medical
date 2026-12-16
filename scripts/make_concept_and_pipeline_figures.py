"""Main Fig. 1 (domain_translation_concept.png) and Supplementary Figs. S4-S5
(pipeline_glioma_domainB.png, pipeline_ecg_domainC.png).

Every number is transcribed from the tables of record:
  Fig. 1a  B2 AUROC, patient-preserved, tables/tab_mutation_luad.tex panel a;
  Fig. S4  MGMT levels, tables/tab_crossdomain_merged_SR.tex panel a;
  Fig. S5  sex and age levels, tables/tab_crossdomain_merged_SR.tex panel b.
No regime is drawn for a LUAD gene or for the glioma pilot, because none is
adjudicated (main Tables 3 and 5).

    python scripts/make_concept_and_pipeline_figures.py   (from paper1_medical/)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, BLUE_F = "#2f4f8f", "#dde8f8"
GOLD, GOLD_F = "#a0620a", "#fdf1cc"
GREY, GREY_F = "#5b6472", "#e4e8ee"
RED, RED_F = "#a33a3a", "#fbe9e9"
GREEN, GREEN_F = "#2e7d4f", "#e3f4ea"
INK = "#1f1f1f"


def box(ax, x, y, w, h, text, ec, fc, size=9, weight="normal", style="normal",
        color=INK, lw=1.4, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.8",
                                ec=ec, fc=fc, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size,
            weight=weight, style=style, color=color, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color=GREY, lw=1.6):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=13, color=color, lw=lw))


def check_fit(fig, ax, name, pad_px=4):
    """Warn when a text runs outside (or within pad_px of) the smallest box
    that contains its centre."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [p.get_window_extent(r) for p in ax.patches
             if isinstance(p, FancyBboxPatch)]
    bad = 0
    for t in ax.texts:
        if not t.get_text().strip():
            continue
        tb = t.get_window_extent(r)
        cx, cy = (tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2
        inside = [b for b in boxes if b.x0 <= cx <= b.x1 and b.y0 <= cy <= b.y1]
        if not inside:
            continue
        b = min(inside, key=lambda b: b.width * b.height)
        if (tb.x0 < b.x0 + pad_px or tb.x1 > b.x1 - pad_px
                or tb.y0 < b.y0 + pad_px or tb.y1 > b.y1 - pad_px):
            bad += 1
            print(f"  {name}: text does not fit its box: {t.get_text()!r}")
    if not bad:
        print(f"  {name}: all texts fit their boxes")


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * h / w)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------- Fig. 1
def fig1():
    fig, ax = canvas(12, 9.2)
    H = 100 * 9.2 / 12
    ax.text(1, H - 1.5, "a", size=15, weight="bold", va="top")
    ax.text(50, H - 1.5, "Histology-to-mutation prediction as an imperfect domain translation",
            ha="center", va="top", size=12.5, weight="bold")

    # source domain
    top = H - 6
    ax.add_patch(FancyBboxPatch((2, top - 33), 27, 33, boxstyle="round,pad=0.02,rounding_size=1",
                                ec=BLUE, fc="#eef3fb", lw=1.8))
    ax.text(15.5, top - 2.5, "SOURCE DOMAIN", ha="center", size=11, weight="bold", color=BLUE)
    ax.text(15.5, top - 5.6, "tissue morphology (H&E)", ha="center", size=9.5)
    ax.text(15.5, top - 6.9, "expert vocabulary:\n6 ANORAK growth patterns",
            ha="center", va="top", size=8, style="italic", linespacing=1.1)
    for i, p in enumerate(["lepidic", "acinar", "papillary", "micropapillary", "solid",
                           "cribriform"]):
        box(ax, 7, top - 13.2 - i * 3.3, 17, 2.5, p, BLUE, "white", size=8.5, lw=1)

    # translator
    box(ax, 37, top - 24, 24, 15,
        "TRANSLATOR\nmultiple-instance aggregator\n\nfour retrained conditions:\nB2, B3, PI-ABMIL, FC-MIL\n(panel b)",
        GREY, "#f2f2f2", size=9)
    arrow(ax, 29.5, top - 16.5, 36.5, top - 16.5)
    arrow(ax, 61.5, top - 16.5, 68.5, top - 16.5)
    ax.text(65, top - 14.5, "AUROC\nper target", ha="center", size=7.5, color=GREY)

    # target domain
    ax.add_patch(FancyBboxPatch((69, top - 33), 29, 33, boxstyle="round,pad=0.02,rounding_size=1",
                                ec=RED, fc="#fdf3f3", lw=1.8))
    ax.text(83.5, top - 2.5, "TARGET DOMAIN", ha="center", size=11, weight="bold", color=RED)
    ax.text(83.5, top - 5.6, "somatic driver mutations", ha="center", size=9.5)
    ax.text(83.5, top - 6.9, "encoder-only (B2) AUROC,\npatient-preserved",
            ha="center", va="top", size=8, style="italic", linespacing=1.1)
    genes = [("TP53", .661), ("EGFR", .582), ("STK11", .591), ("KRAS", .517),
             ("RBM10", .536), ("KEAP1", .488)]
    for i, (g, v) in enumerate(genes):
        y = top - 13.2 - i * 3.3
        box(ax, 72, y, 23, 2.5, "", GREY, "white", lw=1)
        ax.text(73.5, y + 1.25, g, va="center", size=9, weight="bold", style="italic")
        ax.text(93.5, y + 1.25, f"{v:.3f}", va="center", ha="right", size=9)
    ax.text(83.5, top - 32, "all six Inconclusive (< 0.70); no regime assigned",
            ha="center", size=7, color=RED)

    # panel b
    yb = top - 38
    ax.text(1, yb, "b", size=15, weight="bold", va="top")
    ax.text(50, yb, "The four conditions and the two channels they read",
            ha="center", va="top", size=12.5, weight="bold")
    r0 = yb - 6
    box(ax, 1, r0 - 3.2, 19, 6.4, "tile embeddings $\\mathbf{e}_i$\nCTransPath, fine-tuned\non ANORAK, 512-d",
        BLUE, BLUE_F, size=7.8)
    box(ax, 1, r0 - 25.2, 19, 6.4, "pattern probabilities $\\mathbf{p}_i$\nANORAK head, 6-d",
        GOLD, GOLD_F, size=7.8)
    rows = [
        ("B2", "gated attention over $\\mathbf{e}_i$", "encoder alone", BLUE, BLUE_F),
        ("B3", "gated attention over $\\mathbf{p}_i$", "vocabulary alone", GOLD, GOLD_F),
        ("PI-ABMIL", "gated attention over $[\\mathbf{e}_i;\\tilde{\\mathbf{p}}_i]$ (concatenated per tile)",
         "additive fusion", GREY, GREY_F),
        ("FC-MIL", "B2 branch on $\\mathbf{e}_i$  +  2-additive Choquet integral of the\nslide's ECDF-calibrated pattern memberships, own linear head",
         "non-additive fusion", GREY, GREY_F),
    ]
    for i, (name, desc, role, ec, fc) in enumerate(rows):
        y = r0 - 2.6 - i * 7.3
        box(ax, 27, y, 11, 5.2, name, ec, fc, size=9.5, weight="bold")
        box(ax, 40, y, 42, 5.2, desc, ec, "white", size=8)
        box(ax, 84, y, 14, 5.2, role, ec, fc, size=8, style="italic")
        ax.add_patch(FancyArrowPatch((38, y + 2.6), (40, y + 2.6), arrowstyle="-", color=GREY))
        ax.add_patch(FancyArrowPatch((82, y + 2.6), (84, y + 2.6), arrowstyle="-|>",
                                     mutation_scale=9, color=GREY))
    ys = [r0 - i * 7.3 for i in range(4)]
    for y in (ys[0], ys[2], ys[3]):
        arrow(ax, 20.3, r0, 26.7, y, color=BLUE, lw=1.1)
    for y in (ys[1], ys[2], ys[3]):
        arrow(ax, 20.3, r0 - 22, 26.7, y, color=GOLD, lw=1.1)
    ax.text(50, r0 - 30.6,
            "Regimes are read from differences between these four models (B3$-$B2, PI$-$B2, FC$-$B2, FC$-$PI), each with a "
            "hierarchical-bootstrap interval;\nin FC-MIL the two channels meet only at the classifier head, so FC$-$B2 is the "
            "contribution of the Choquet term alone.",
            ha="center", va="top", size=8, color=GREY, style="italic")
    check_fit(fig, ax, "Fig. 1")
    fig.savefig("figures/domain_translation_concept.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- pipelines
def pipeline(fname, title, inp, enc, enc_note, zdim, voc, voc_note, pdim, outcomes, footer):
    fig, ax = canvas(12, 6.2)
    H = 100 * 6.2 / 12
    ax.text(50, H - 1, title, ha="center", va="top", size=13, weight="bold")
    ax.text(50, H - 4.6, "Identical four-condition protocol to TCGA-LUAD; only the encoder "
            "$\\mathbf{E}$ and the source vocabulary $\\mathbf{P}$ change",
            ha="center", va="top", size=9, style="italic", color=GREY)
    yE, yP = 34, 14
    box(ax, 1, 12, 13, 26, inp, GREY, "#f2f4f7", size=8.5, weight="bold")
    ax.text(26, yE + 9, "encoder channel $\\mathbf{E}$", ha="center", size=9.5, weight="bold", color=BLUE)
    box(ax, 18, yE - 4, 16, 9, enc, BLUE, BLUE_F, size=8.5)
    ax.text(26, yE - 7, enc_note, ha="center", va="top", size=7, style="italic", color=BLUE)
    box(ax, 38, yE - 3, 8, 7, zdim, BLUE, BLUE_F, size=9, weight="bold")
    ax.text(26, yP - 8, "source vocabulary channel $\\mathbf{P}$", ha="center", size=9.5,
            weight="bold", color=GOLD)
    box(ax, 18, yP - 4, 16, 9, voc, GOLD, GOLD_F, size=8.5)
    ax.text(26, yP + 7.5, voc_note, ha="center", va="bottom", size=7, style="italic", color=GOLD)
    box(ax, 38, yP - 3, 8, 7, pdim, GOLD, GOLD_F, size=9, weight="bold")
    arrow(ax, 14.2, yE + 0.5, 17.8, yE + 0.5, BLUE)
    arrow(ax, 14.2, yP + 0.5, 17.8, yP + 0.5, GOLD)
    arrow(ax, 34.2, yE + 0.5, 37.8, yE + 0.5, BLUE)
    arrow(ax, 34.2, yP + 0.5, 37.8, yP + 0.5, GOLD)

    ax.add_patch(FancyBboxPatch((50, 6), 20, 38, boxstyle="round,pad=0.02,rounding_size=1",
                                ec="#9aa3b0", fc="white", lw=1.4))
    ax.text(60, 41.5, "four conditions", ha="center", size=9.5, weight="bold")
    conds = [("B2  encoder only  [$\\mathbf{z}$]", BLUE, BLUE_F),
             ("B3  vocabulary only  [$\\mathbf{P}$]", GOLD, GOLD_F),
             ("PI  concat fusion  [$\\mathbf{z}\\Vert\\mathbf{P}$]", GREY, GREY_F),
             ("FC  B2 + Choquet over $\\mathbf{P}$", GREY, GREY_F)]
    for i, (t, ec, fc) in enumerate(conds):
        box(ax, 52, 32 - i * 7.2, 16, 5.4, t, ec, fc, size=8)
    arrow(ax, 46.2, yE + 0.5, 51.5, 30, BLUE, 1.1)
    arrow(ax, 46.2, yP + 0.5, 51.5, 16, GOLD, 1.1)

    ax.text(85, 41.8, "target and outcome", ha="center", size=9.5, weight="bold",
            color=INK)
    n = len(outcomes)
    hgt = 34 / n
    for i, (t, ec, fc, ls) in enumerate(outcomes):
        y = 40 - (i + 1) * hgt + 1
        box(ax, 73, y, 25, hgt - 2, t, ec, fc, size=7.8, ls=ls)
        arrow(ax, 70.2, 25, 72.8, y + (hgt - 2) / 2, "#9aa3b0", 1.0)
    ax.text(50, 3, footer, ha="center", va="top", size=7.8, style="italic", color=GREY)
    check_fit(fig, ax, fname)
    fig.savefig(fname, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figs_pipelines():
    pipeline(
        "figures/pipeline_glioma_domainB.png",
        "Glioma: multiparametric MRI to genotype (VASARI vocabulary)",
        "Multi-\nparametric\nMRI\n\nT1 · T1c\nT2 · FLAIR",
        "Encoder $\\mathbf{E}$\n2.5D CNN + ABMIL\nover axial slices",
        "(the position of CTransPath + ABMIL in LUAD)", "$\\mathbf{z}$\n128-d",
        "VASARI features\n26 semantic\nMR features retained",
        "expert-scored on TCGA-LGG;\npropagated from that seed to BraTS", "$\\mathbf{P}$\n26-d",
        [("MGMT methylation\nBraTS 2021, $n$ = 577\nall conditions 0.52$-$0.55\n"
          "Inconclusive $\\cdot$ (iii) modality ceiling", RED, RED_F, "-"),
         ("IDH, 1p/19q (sex control)\nTCGA-LGG pilot, $n \\leq$ 63\n"
          "directional only;\nno regime drawn", GREY, "#f7f7f7", "--")],
        "MGMT is read from levels: every condition, the encoder alone included, sits at chance "
        "with 577 cases, so the verdict is resolved at full power.\nThe pilot is an illustration "
        "(Supplementary Note 1); its fold spread is too wide for any regime read.")
    pipeline(
        "figures/pipeline_ecg_domainC.png",
        "Electrocardiogram to physiological state (PTB-XL)",
        "12-lead ECG\nraw signal\n(100 Hz)",
        "Encoder $\\mathbf{E}$\n1D CNN over\nthe raw signal",
        "(the position of CTransPath embeddings in LUAD)", "$\\mathbf{z}$\n128-d",
        "SCP-ECG statements\n71 graded,\nsupplied per record",
        "(the position of the ANORAK patterns in LUAD)", "$\\mathbf{P}$\n71-d",
        [("Sex\nAUROC 0.884$-$0.888 $\\cdot$ Conclusive\n(i) encoder saturation, certified",
          GREEN, GREEN_F, "-"),
         ("Age $\\geq$ 65\nAUROC 0.825$-$0.828 $\\cdot$ Conclusive\n(i) encoder saturation, certified",
          GREEN, GREEN_F, "-")],
        "21,799 records from 18,869 patients. Both fusion-versus-encoder contrasts lie inside "
        "$\\pm$0.02 (half-widths about 0.008),\nwhile the statement channel alone trails "
        "(B3 0.612 and 0.732): the equivalence signature of regime (i).")


if __name__ == "__main__":
    fig1()
    figs_pipelines()
    print("wrote figures/domain_translation_concept.png, pipeline_glioma_domainB.png, "
          "pipeline_ecg_domainC.png")
