"""Per-slide hard-assignment pattern fractions for the LUAD cohort.

Writes one row per slide with the fraction of tiles whose argmax ANORAK
pattern is each of the six growth patterns. This is the only input the
stratified pair contrast needs from the server; everything else is in the
patient-level OOF file of the run of record.

  python3 dump_slide_pattern_fractions.py \
      --data_dir /home/rapids/notebooks/slima/data \
      --slide_list "/home/rapids/notebooks/slima/TGCA MAF/luad_slide_ids_available.txt" \
      --out luad_slide_pattern_fractions.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Column order of pattern_probs.npy / pattern_labels.npy (FuzzyArcLoss V2 id2label).
PATTERN_NAMES = ["micropapillary", "cribriform", "papillary", "lepidic", "solid", "acinar"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--slide_list", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("luad_slide_pattern_fractions.csv"))
    args = p.parse_args()

    labels = pd.read_csv(args.data_dir / "labels.csv").set_index("slide_id")
    print("labels.csv columns:", list(labels.columns))
    pid_col = next((c for c in labels.columns
                    if c.lower() in ("patient_id", "case_id", "submitter_id", "patient",
                                     "case_submitter_id", "bcr_patient_barcode")), None)
    site_col = next((c for c in labels.columns if c.lower() in ("site", "tss", "site_id")), None)
    allowed = None
    if args.slide_list is not None and args.slide_list.exists():
        allowed = {l.strip() for l in args.slide_list.read_text().splitlines() if l.strip()}

    rows = []
    for d in sorted((args.data_dir / "slides").iterdir()):
        sid = d.name
        if not d.is_dir() or sid not in labels.index:
            continue
        if allowed is not None and sid not in allowed:
            continue
        if not (d / "embeddings.npy").exists() or not (d / "pattern_probs.npy").exists():
            continue
        if (d / "pattern_labels.npy").exists():
            hard = np.load(d / "pattern_labels.npy").astype(np.int64)
            source = "labels"
        else:
            hard = np.argmax(np.load(d / "pattern_probs.npy"), axis=1)
            source = "argmax"
        counts = np.bincount(hard, minlength=len(PATTERN_NAMES))[: len(PATTERN_NAMES)]
        pid = str(labels.at[sid, pid_col]) if pid_col else sid[:12]
        row = {"slide_id": sid, "patient_id": pid, "n_tiles": int(hard.size),
               "source": source}
        if site_col:
            row["site"] = labels.at[sid, site_col]
        row.update({f"f_{name}": counts[i] / max(hard.size, 1)
                    for i, name in enumerate(PATTERN_NAMES)})
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print("patient id column:", pid_col or "first 12 characters of slide_id")
    print(out[["slide_id", "patient_id"]].head(5).to_string(index=False))
    print(f"{len(out)} slides, {out.patient_id.nunique()} patients -> {args.out.resolve()}")


if __name__ == "__main__":
    main()
