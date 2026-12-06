"""Check each numeric sentence in Results against Table 1 as printed.

Table 1 (tables/tab_mutation_luad.tex) is rebuilt below from the two files
scripts/make_mutation_luad_table.py typesets it from, rounded to the three
decimals it prints. Every assertion the prose makes about it is then
re-derived, so a mismatch means the prose and the table disagree, not that
someone misread one of them. The values were transcribed by hand until the
fusion heads were retrained, at which point the audit was checking the
superseded table against a copy of itself.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AUROC = ROOT / "data" / "luad_pooled_oof_aurocs_by_seed.csv"
CONTRASTS = ROOT / "data" / "luad_hierarchical_contrasts.csv"

GENES = ["TP53", "EGFR", "STK11", "KEAP1", "KRAS", "RBM10"]

# n_+ as printed in the Table 1 header (patient level).
N_POS = {"TP53": 220, "EGFR": 67, "STK11": 58,
         "KEAP1": 79, "KRAS": 124, "RBM10": 30}


def _levels(protocol: str) -> dict:
    df = pd.read_csv(AUROC)
    df = df[df.protocol == protocol]
    g = df.groupby(["gene", "condition"])["pooled_oof_auroc"]
    mean, sd = g.mean().round(3), g.std(ddof=1).round(3)
    return {c: {gene: (mean[gene, c], sd[gene, c]) for gene in GENES}
            for c in ["B2", "B3", "PI", "FC"]}


def _b3b2(protocol: str) -> dict:
    df = pd.read_csv(CONTRASTS)
    df = df[(df.protocol == protocol) & (df.contrast == "B3-B2")]
    df = df.set_index("gene")
    out = {}
    for gene in GENES:
        r = df.loc[gene]
        lo, hi = round(r.ci_lo, 3), round(r.ci_hi, 3)
        out[gene] = (round(r.point, 3), (lo, hi), lo > 0 or hi < 0)
    return out


PATIENT, SITE = _levels("patient"), _levels("site")
B3B2_PATIENT, B3B2_SITE = _b3b2("patient"), _b3b2("site")

# The one fusion contrast that resolves, and it resolves against fusion.
_con = pd.read_csv(CONTRASTS)
FC_B2_EGFR = _con[(_con.protocol == "patient") & (_con.gene == "EGFR") &
                  (_con.contrast == "FC-B2")].iloc[0]

CONCLUSIVE_THRESHOLD = 0.70  # Methods, eq:conclusive_verdict

checks: list[tuple[str, bool, str]] = []


def check(claim: str, ok: bool, detail: str) -> None:
    checks.append((claim, ok, detail))


def best(gene: str, table) -> tuple[str, float]:
    c = max(table, key=lambda k: table[k][gene][0])
    return c, table[c][gene][0]


# --- RESULTS L37-39 -------------------------------------------------------
clears = [g for g in GENES
          if PATIENT["B2"][g][0] > .60 or SITE["B2"][g][0] > .60]
clears_both = [g for g in GENES
               if PATIENT["B2"][g][0] > .60 and SITE["B2"][g][0] > .60]
check("'TP53 is the only gene whose embedding baseline clears 0.60 "
      "under BOTH protocols'",
      clears_both == ["TP53"],
      f"clears bajo ambos: {clears_both} "
      f"(bajo al menos uno seria {clears}, por eso 'either' era ambiguo)")

low = [g for g in GENES if PATIENT["B2"][g][0] <= .52]
low_site = [g for g in GENES if SITE["B2"][g][0] <= .52]
low_best = [g for g in GENES if best(g, PATIENT)[1] <= .52]
check("'two of six sit at or below 0.52'",
      len(low) == 2 and len(low_site) == 2 and len(low_best) == 2,
      f"B2 paciente: {len(low)} {low}; B2 sitio: {len(low_site)} {low_site}; "
      f"mejor condicion: {len(low_best)} {low_best}")

# --- RESULTS L40-42: which genes resolve B3-B2 ----------------------------
res_p = [g for g in GENES if B3B2_PATIENT[g][1][1] < 0]
res_s = [g for g in GENES if B3B2_SITE[g][1][1] < 0]
check("'B3-B2 resolves on TP53 and EGFR under both protocols, STK11 "
      "under one'",
      res_s == ["TP53", "EGFR"] and res_p == ["TP53", "EGFR", "STK11"],
      f"paciente: {res_p}; sitio: {res_s}")

bold_p = [g for g in GENES if B3B2_PATIENT[g][2]]
bold_s = [g for g in GENES if B3B2_SITE[g][2]]
check("pie de Tabla 1: bold = TP53/EGFR/STK11 en (a), solo TP53/EGFR en (b)",
      bold_p == res_p and bold_s == res_s,
      f"negrita en panel a: {bold_p}; en panel b: {bold_s}; "
      f"coinciden con los intervalos que excluyen cero")

# --- RESULTS L72-78 y L97-98: controles -----------------------------------
SEX_CONTROL = 0.588   # "A positive control, patient sex, returns 0.588"
EGFR_B2 = PATIENT["B2"]["EGFR"][0]
check("'EGFR at 0.582 sits marginally BELOW the 0.588 the demographic "
      "control returns'",
      EGFR_B2 < SEX_CONTROL,
      f"EGFR B2 = {EGFR_B2:.3f} vs control de sexo = {SEX_CONTROL:.3f} "
      f"-> diferencia {EGFR_B2 - SEX_CONTROL:+.3f}")

# --- RESULTS L89-91 -------------------------------------------------------
check("'on TP53 fusion moves the AUROC by <=0.01 under BOTH protocols'",
      all(abs(t[c]["TP53"][0] - t["B2"]["TP53"][0]) <= .01
          for t in (PATIENT, SITE) for c in ("PI", "FC")),
      "; ".join(f"{n} {c}-B2={t[c]['TP53'][0] - t['B2']['TP53'][0]:+.3f}"
                for n, t in (("paciente", PATIENT), ("sitio", SITE))
                for c in ("PI", "FC")))

check("'EGFR fails the read: FC sits 0.062 below B2, interval excluding "
      "zero, five seeds negative'",
      FC_B2_EGFR.ci_hi < 0 and abs(round(FC_B2_EGFR.point, 3) + .062) < 1e-9
      and FC_B2_EGFR.positive_seeds == 0,
      f"FC-B2 = {FC_B2_EGFR.point:+.3f} "
      f"[{FC_B2_EGFR.ci_lo:+.3f}, {FC_B2_EGFR.ci_hi:+.3f}], "
      f"semillas positivas {FC_B2_EGFR.positive_seeds}/"
      f"{FC_B2_EGFR.n_seeds}")

check("'the pattern channel alone falls 0.082 and 0.102 below the embedding'",
      abs(B3B2_PATIENT["TP53"][0] + .082) < 1e-9
      and abs(B3B2_PATIENT["EGFR"][0] + .102) < 1e-9,
      f"TP53 {B3B2_PATIENT['TP53'][0]}, EGFR {B3B2_PATIENT['EGFR'][0]}")

# --- RESULTS L141-152 -----------------------------------------------------
check("'STK11 (best 0.591)'", abs(best("STK11", PATIENT)[1] - .591) < 1e-9,
      f"mejor paciente = {best('STK11', PATIENT)}")
check("'RBM10 (best 0.542)'", abs(best("RBM10", PATIENT)[1] - .542) < 1e-9,
      f"mejor paciente = {best('RBM10', PATIENT)}")
check("'STK11 B3 falling 0.092 below B2'",
      abs(B3B2_PATIENT["STK11"][0] + .092) < 1e-9,
      f"{B3B2_PATIENT['STK11'][0]}")

# --- RESULTS L236-246 -----------------------------------------------------
gap_best = abs(best("KEAP1", PATIENT)[1] - best("RBM10", PATIENT)[1])
gap_b2 = abs(PATIENT["B2"]["KEAP1"][0] - PATIENT["B2"]["RBM10"][0])
check("'KEAP1 and RBM10 sit within 0.05 AUROC of each other'",
      gap_best <= .05 or gap_b2 <= .05,
      f"mejor condicion: {gap_best:.3f}; solo B2: {gap_b2:.3f}")

keap = [PATIENT[c]["KEAP1"][0] for c in PATIENT] + \
       [SITE[c]["KEAP1"][0] for c in SITE]
check("'KEAP1: both channels at or below 0.49 under both protocols'",
      max(keap) <= .49, f"maximo KEAP1 en cualquier condicion = {max(keap):.3f}")

sds = [PATIENT[c]["RBM10"][1] for c in PATIENT] + \
      [SITE[c]["RBM10"][1] for c in SITE]
check("'RBM10 across-seed spread of +-0.031 to +-0.055'",
      abs(min(sds) - .031) < 1e-9 and abs(max(sds) - .055) < 1e-9,
      f"rango observado {min(sds):.3f}-{max(sds):.3f}")

check("'RBM10 pattern does not exceed embedding (0.490 against 0.536)'",
      PATIENT["B3"]["RBM10"][0] == .490 and PATIENT["B2"]["RBM10"][0] == .536,
      f"B3={PATIENT['B3']['RBM10'][0]}, B2={PATIENT['B2']['RBM10'][0]}")

check("'FC-MIL scores 0.505 on KRAS'",
      PATIENT["FC"]["KRAS"][0] == .505, f"{PATIENT['FC']['KRAS'][0]}")

# --- verdicto Conclusive contra el criterio de Metodos --------------------
conclusive = [g for g in GENES
              if max(best(g, PATIENT)[1], best(g, SITE)[1])
              >= CONCLUSIVE_THRESHOLD]
check(f"la banda Conclusive de LUAD esta vacia (criterio: mean AUROC "
      f">= {CONCLUSIVE_THRESHOLD})",
      conclusive == [],
      f"genes que alcanzan el umbral: "
      f"{conclusive if conclusive else 'ninguno'}; "
      f"maximo del estudio = {max(best(g, PATIENT)[1] for g in GENES):.3f} "
      f"(TP53 B2, paciente)")

# --- unidades -------------------------------------------------------------
check("'1,200 gene-condition-fold units'",
      5 * 2 * 6 * 4 * 5 == 1200, f"5x2x6x4x5 = {5 * 2 * 6 * 4 * 5}")

# --- medida de Choquet de KRAS -------------------------------------------
# El manuscrito citaba indices de la tirada anterior junto a AUROC de la
# actual, y nada lo detectaba porque el valor vivia solo en el .tex. Estas
# cuatro comprobaciones leen la medida publicada.
_INT = pd.read_csv(ROOT / "data" / "luad_interaction_stability.csv")
_KRAS = _INT[_INT.gene == "KRAS"]
_EXPECTED = _KRAS[_KRAS.pair.str.contains("lepidic")
                  & _KRAS.pair.str.contains("solid")].set_index("protocol")
_TOP = {p: _KRAS[_KRAS.protocol == p].sort_values("mean_index").iloc[-1]
        for p in ("patient", "site")}

check("'the fitted measure gives the predicted pair a NEGATIVE index "
      "under both protocols, -0.053 and -0.039'",
      abs(round(_EXPECTED.loc["patient"].mean_index, 3) + .053) < 1e-9
      and abs(round(_EXPECTED.loc["site"].mean_index, 3) + .039) < 1e-9,
      f"lepidic x solid: paciente {_EXPECTED.loc['patient'].mean_index:+.4f}, "
      f"sitio {_EXPECTED.loc['site'].mean_index:+.4f}")

check("'all five seeds agreeing' sobre el par esperado",
      bool(_EXPECTED["unanimous"].all()),
      "; ".join(f"{p} {int(_EXPECTED.loc[p].sign_agreement)}/"
                f"{int(_EXPECTED.loc[p].n_seeds)}" for p in _EXPECTED.index))

check("'the pair it does select changes with the protocol' (criterio ii-b)",
      _TOP["patient"].pair != _TOP["site"].pair,
      f"mayor I_jk positivo: paciente '{_TOP['patient'].pair}' "
      f"{_TOP['patient'].mean_index:+.3f}, sitio '{_TOP['site'].pair}' "
      f"{_TOP['site'].mean_index:+.3f}")

_UNA = int(_INT.unanimous.sum())
check("Metodos: 'the five seeds agree on the sign in 162 of 180 (90%)'",
      _UNA == 162 and len(_INT) == 180,
      f"{_UNA} de {len(_INT)} celdas gen x protocolo x par "
      f"({_UNA / len(_INT):.0%})")

# El barrido sigue los \input del build SR en vez de confiar en el sufijo
# _SR del nombre: tab_ecg_domainc.tex no lo lleva y si entra en el PDF.
def _sr_sources(seed=("main_SR.tex", "supplementary_SR.tex")) -> list[Path]:
    seen, stack = {}, [ROOT / s for s in seed]
    while stack:
        p = stack.pop()
        if not p.exists() or p in seen:
            continue
        seen[p] = text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"\\(?:input|include)\{([^}]+)\}", text):
            ref = m.group(1)
            stack.append(ROOT / (ref if ref.endswith(".tex") else ref + ".tex"))
    return list(seen)


# El +0.032 de PI-B2 en el brazo de glioma es legitimo, asi que el barrido
# busca el modo de fallo concreto: un valor del indice en la misma linea que
# el par que lo nombra.
_SRC = _sr_sources()
_stale = [f"{p.name}:{i}" for p in _SRC
          for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
          if ("lepidic" in line or "lep}" in line) and "0.032" in line]
check("ningun indice de la medida anterior sobrevive en el build SR",
      not _stale,
      f"{len(_SRC)} ficheros .tex en el build; lineas con un par de "
      f"patrones y el valor antiguo: {_stale if _stale else 'ninguna'}")

# --- n_+ de RBM10: suelo de estimacion ------------------------------------
ESTIMATION_FLOOR = 32  # Methods: umbral fijo de positivos
check("RBM10 cae por debajo del suelo de estimacion a nivel de paciente",
      N_POS["RBM10"] < ESTIMATION_FLOOR,
      f"n_+ paciente = {N_POS['RBM10']} < suelo {ESTIMATION_FLOOR}; "
      f"su recuento de portaobjetos (32) coincide con el valor del suelo "
      f"por casualidad, aclarado en tab_mutation_prevalence")

if __name__ == "__main__":
    ok = sum(1 for _, o, _ in checks if o)
    print(f"{ok}/{len(checks)} afirmaciones concuerdan con la Tabla 1\n")
    for claim, o, detail in checks:
        mark = "OK  " if o else "FALLA"
        print(f"[{mark}] {claim}")
        print(f"        {detail}")
