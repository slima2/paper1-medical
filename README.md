# A translatability verdict for cross-domain medical prediction that reports what a scarce cohort can adjudicate/bolola brat jan  /bolola

Manuscript source, tables, figures, analysis scripts and released bootstrap
outputs for the article submitted to *Scientific Reports* (transferred from
*Communications Medicine*, COMMSMED-26-3259-T). The system the article
evaluates (LCHAI v2: pipeline, microservices, per-slide tooling, deployment)
lives in a separate repository, <https://github.com/slima2/lchai>.

## Layout

| Path | Contents |
|---|---|
| `main_SR.tex`, `preamble_SR.tex`, `sections/*_SR.tex` | Article (Introduction, Results, Discussion, Methods, Data and Code availability, back matter) |
| `supplementary_SR.tex`, `sections/09_supplementary_SR.tex` | Supplementary Information (Figures S1–S9, Tables S1–S23, Notes 1–8) |
| `tables/` | Every display table of the article and the SI as a standalone `.tex` |
| `figures/` | Figure files used by the two documents, plus the `gen_*.py` scripts that generate the schematic figures |
| `shared/references.bib` | Bibliography |
| `data/` | Released bootstrap outputs (see below) |
| `scripts/` | Acquisition, preparation, training and analysis scripts (see below) |
| `build_SR.ps1` | Builds `main_SR.pdf` and `supplementary_SR.pdf` (the two documents cross-reference each other through `xr-hyper`, so they are compiled alternately) |
| `wordcount_sr.py`, `check_citations.py`, `make_SR_bundle.py` | Journal-limit checks, citation audit, submission bundle |

## Released data (`data/`)

All cohorts are public (TCGA-LUAD, CPTAC-LUAD, TCGA-LGG/GBM with VASARI
scores, BraTS 2021, PTB-XL); the files here are the resampling outputs
behind the article's intervals, so every contrast can be re-read without
retraining.

- `luad_hierarchical_contrasts.csv`: the 48 between-condition contrasts of
  Table 3 (six genes x four contrasts x two outer protocols), with 95%
  hierarchical bootstrap intervals over five seeds and patients (or sites).
- `glioma_mgmt_bootstrap_{aurocs,contrasts}.csv`,
  `ecg_bootstrap_{aurocs,contrasts}.csv`: pooled out-of-fold AUROC per
  condition and the four contrasts per target for Tables 3 and 4
  (BraTS 2021 MGMT; PTB-XL sex and age >= 65), from 2,000 hierarchical draws
  over five seeds (42–46) and patients. The `.md` files are the same tables
  rendered for reading.
- `{glioma_mgmt,ecg}_results_seed*.json`: per-seed fold means and SDs behind
  Supplementary Tables S18 and S20.
- `luad_pooled_oof_aurocs_by_seed.csv`: pooled out-of-fold AUROC per
  protocol x seed x gene x condition for the LUAD arm (the level numbers of
  Table 2 and the verdict of Methods, eq. "conclusive verdict").
  `luad_hierarchical_contrasts_fusionv2_superseded.csv` is the earlier
  fusion-head run kept for the record (Supplementary Note 7).
- `p1_semisynthetic_reads_v3heads.csv` (and `_v2heads`, `_v3heads_zeroinit`):
  the semi-synthetic LUAD benchmark (Supplementary Note 7, Table S22):
  regime read per configuration x cohort size x seed, with the four
  contrasts and their intervals. `p1_ground_truth_*.json` record the
  injected atoms; `p1_runner_sha256.txt` the runner hashes.
- `ecg_p2_bootstrap_{aurocs,contrasts}.csv`,
  `ecg_p2_interaction_validation.csv`, `luad_interaction_stability.csv`:
  the PTB-XL equivalence certification and the interaction-stability
  checks on both domains (Supplementary Note 6, Tables S7 and S21).
- `e4_uni2h_pooled_oof_aurocs_by_seed.csv`, `e4_uni2h_hierarchical_contrasts.csv`,
  `e4_uni2h_seed_contrasts.csv`, `e4_uni2h_multiseed_patient_oof.csv`: the
  encoder ablation (Supplementary Note 8, Table S23), the four conditions
  retrained with UNI2-h in place of CTransPath and everything else fixed, in
  the same formats as the `luad_*` files. `e4_uni2h_bootstrap_receipt.json`
  records the runner sha256 of every unit (identical to the published run).

## Scripts (`scripts/`)

Acquisition and preparation for the two cross-domain instantiations:
`download_glioma.sh`, `fetch_vasari.py`, `build_glioma_labels.py`,
`prepare_glioma_slices.py`, `propagate_vasari.py` (glioma MRI, domain B);
`download_ecg.sh`, `build_ptbxl_vocabulary.py` (PTB-XL, domain C);
`download_cptac_wsi.sh`, `fetch_cptac_labels.py`, `extract_cptac_features.py`,
`run_cptac_inference.py`, `run_cptac_domainA_v2.py`, `eval_cptac_transfer.py`
(CPTAC-LUAD transfer). Runners: `run_glioma_domainB.py`, `run_ecg_domainC.py`;
`patch_oof_crossdomain.py` and `patch_seed_crossdomain.py` add out-of-fold
prediction export and a `--seed` argument to them, and `run_e9b_dgx.sh` runs
the five-seed protocol end to end. Bootstraps: `bootstrap_crossdomain_contrasts.py`
(cross-domain arms), `make_contrasts_table.py` (renders Table 3 from
`data/luad_hierarchical_contrasts.csv`). Controls and audits:
`build_tumor_control.py`, `verify_controls.py`, `threshold_sensitivity.py`,
`literature_power_audit.py`, `audit_*.py`. LUAD fusion heads and their
validation: `pattern_informed_abmil_benchmark_v3.py` (the runner with the
calibrated fusion heads), `make_runner_v3.py` (derives it from the v2 runner
on the DGX), `run_fusion_v3_luad.sh` (re-trains the two fusion columns with
the published folds), `semisynthetic_luad_cohort.py`,
`run_semisynthetic_benchmark.py`, `run_p1_dgx.sh` (semi-synthetic benchmark,
Note 7), `run_ecg_p2_ablation.py`, `summarise_p2_interactions.py`,
`run_p2_dgx.sh` (PTB-XL equivalence certification, Note 6),
`luad_interaction_stability.py`, `late_fusion_oof.py`, `merge_fusion_tree.py`,
`readjudicate_vs_best_arm.py`. Table renderers: `make_mutation_luad_table.py`,
`make_kras_interactions_table.py`, `make_p1_semisynthetic_table.py`,
`make_p2_ablation_table.py`, `make_e4_table.py`. Encoder ablation (UNI2-h, Note 8):
`extract_embeddings_multi.py` (reads the 224-px tiles of each WSI at the
coordinates of the original inference manifest, in its order, and refuses any
slide whose tile count disagrees with `pattern_probs.npy`), `run_e4_dgx.sh`
(launcher; `train` shards the grid, `bootstrap` adjudicates it),
`readjudicate_e4.py` (compares every regime-relevant number with the
CTransPath run).
Synthetic validation of the regime rule (not reported in the article):
`synthetic_pid_cohort.py`, `run_synthetic_pid_benchmark.py`. Credentials
are never stored in the
repository: copy `env.sh.example` to `env.sh` and export the variables it
lists.

## Building

Requires a TeX distribution with `latexmk` (tested with MiKTeX) and Python 3
for the checks.

```powershell
.\build_SR.ps1          # main_SR.pdf and supplementary_SR.pdf
.\build_SR.ps1 -Clean   # discard auxiliary files first
```

## Licence

Scripts and build tooling are released under the MIT licence (see `LICENSE`).
Manuscript text, tables, figures and bibliography are (c) the authors, all
rights reserved pending publication.
