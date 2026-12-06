"""
Compute and cache a lung mask for every image in cov_caldas_master_frontal.csv.

Run this ONCE before using IMAGE_PIPELINE=masked (training then reuses the
cached masks instead of running the segmentation model every epoch).

Model: torchxrayvision PSPNet (ChestX-Det), Left Lung + Right Lung channels.
    pip install torchxrayvision
The first run downloads the model weights (needs internet).

Outputs
  data/processed/lung_masks_v2/<image-name>.png   cached masks (derived files)
  reports/eda/lung_mask_quality.csv            lung-area fraction per image
  reports/eda/lung_mask_samples/               overlays to inspect by eye

IMPORTANT: look at the overlays and the failure counts by class. If mask
failures are concentrated in one class they become a new shortcut.

Usage (project root):
    python src/data_processing/precompute_lung_masks.py
    python src/data_processing/precompute_lung_masks.py --limit 40   # quick test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def find_project_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "processed").exists():
            return parent
    raise RuntimeError("Could not locate project root (no data/processed folder).")


ROOT = find_project_root()
sys.path.insert(0, str(ROOT / "src" / "utils"))
import image_io  # noqa: E402

TABLE = ROOT / "data" / "processed" / "cov_caldas_master_frontal.csv"
OUT = ROOT / "reports" / "eda"


def overlay(base, mask):
    """Grayscale image with the lung mask edge drawn in white."""
    g = (np.clip(base, 0, 1) * 255).astype(np.uint8)
    m = mask.astype(np.uint8)
    edge = (m != np.roll(m, 1, 0)) | (m != np.roll(m, 1, 1))
    rgb = np.stack([g, g, g], -1)
    rgb[edge] = [255, 60, 60]
    return Image.fromarray(rgb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N images per class")
    ap.add_argument("--samples", type=int, default=6, help="overlay images per class")
    args = ap.parse_args()

    df = pd.read_csv(TABLE)
    if args.limit:
        df = df.groupby("stage1_label", group_keys=False).head(args.limit)
    print(f"{len(df)} images; masks cached in {image_io.MASK_DIR}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lung_mask_samples").mkdir(exist_ok=True)
    rows, shown = [], {}
    for i, r in enumerate(df.itertuples(index=False), 1):
        base = image_io._prepare_512(r.image_path)
        mask, variant = image_io.get_lung_mask_ex(r.image_path, base)
        frac = float(mask.mean())
        rows.append({"image": Path(r.image_path).name, "patient_id": r.patient_id,
                     "stage1_label": r.stage1_label, "split": r.split,
                     "lung_area_fraction": round(frac, 4),
                     "variant": variant,
                     "failed": frac < image_io.MIN_LUNG_FRAC})
        if shown.get(r.stage1_label, 0) < args.samples:
            overlay(base, mask).save(OUT / "lung_mask_samples" /
                                     f"{r.stage1_label}_{shown.get(r.stage1_label, 0)}.png")
            shown[r.stage1_label] = shown.get(r.stage1_label, 0) + 1
        if i % 200 == 0:
            print(f"  {i}/{len(df)}", flush=True)

    q = pd.DataFrame(rows)
    q.to_csv(OUT / "lung_mask_quality.csv", index=False)
    print("\n=== Lung area fraction by class (typical lungs: roughly 0.25-0.55 of the crop) ===")
    print(q.groupby("stage1_label")["lung_area_fraction"].describe().round(3).to_string())
    print("\n=== Failed masks (area < "
          f"{image_io.MIN_LUNG_FRAC}) by class ===")
    print(q.groupby("stage1_label")["failed"].agg(["sum", "count"]).to_string())
    print("\n=== Which input variant produced the mask (fresh runs only; 'cached' = from an earlier run) ===")
    print(q.groupby(["stage1_label", "variant"]).size().to_string())
    print(f"\nSaved: {OUT / 'lung_mask_quality.csv'}")
    print(f"Look at the overlays in: {OUT / 'lung_mask_samples'}")


if __name__ == "__main__":
    main()
