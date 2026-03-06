"""Create 80/20 train/val split for PanopTILs dataset.

Splits by TCGA patient case to prevent data leakage (different ROIs from the
same slide / patient always stay in the same split).

PanopTILs filenames follow the convention:
    TCGA-XX-YYYY-…_left-XXXXX_top-YYYYY_…

Usage:
    python -m scripts.split_panoptils \
        --data-dir data/panoptils_raw \
        --output-dir data/panoptils_raw \
        --val-fraction 0.2 \
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def extract_patient_id(stem: str) -> str:
    """Extract the TCGA patient ID (e.g. TCGA-XX-YYYY) from a filename stem."""
    parts = stem.split("-")
    # Standard TCGA barcode: TCGA-<TSS>-<Patient>
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])
    # Fallback: use the entire stem as its own patient
    return stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Split PanopTILs into train/val")
    parser.add_argument("--data-dir", type=str, default="data/panoptils_raw")
    parser.add_argument("--output-dir", type=str, default="data/panoptils_raw")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rgbs_dir = data_dir / "rgbs"

    # Gather all stems
    stems = sorted(p.stem for p in rgbs_dir.glob("*.png"))
    print(f"Total images: {len(stems)}")

    # Group by patient
    patient_to_stems: dict[str, list[str]] = defaultdict(list)
    for stem in stems:
        pid = extract_patient_id(stem)
        patient_to_stems[pid].append(stem)

    patients = sorted(patient_to_stems.keys())
    print(f"Unique patients: {len(patients)}")

    # Shuffle patients and split
    random.seed(args.seed)
    random.shuffle(patients)

    n_val = max(1, int(len(patients) * args.val_fraction))
    val_patients = set(patients[:n_val])
    train_patients = set(patients[n_val:])

    train_stems = sorted(s for p in train_patients for s in patient_to_stems[p])
    val_stems = sorted(s for p in val_patients for s in patient_to_stems[p])

    print(f"Train: {len(train_stems)} images ({len(train_patients)} patients)")
    print(f"Val:   {len(val_stems)} images ({len(val_patients)} patients)")

    # Write split files
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "train_stems.json").write_text(json.dumps(train_stems, indent=2))
    (out_dir / "val_stems.json").write_text(json.dumps(val_stems, indent=2))

    print(f"\nSaved: {out_dir / 'train_stems.json'}")
    print(f"Saved: {out_dir / 'val_stems.json'}")


if __name__ == "__main__":
    main()
