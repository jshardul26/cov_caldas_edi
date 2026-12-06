"""
Why did the lung segmentation fail on some images, and can a simple change fix it?

Reads reports/eda/lung_mask_quality.csv (made by precompute_lung_masks.py),
takes the images whose lung mask failed (area < MIN_LUNG_FRAC), and re-runs
the segmentation model on each with a few input variants:

  baseline            current setting (threshold 0.5)
  threshold 0.3       accept lower-confidence lung pixels
  inverted            gray levels flipped (some DICOMs are stored inverted)
  equalized input     histogram-equalized image fed to the model
  inverted+equalized  both

It prints, by class, how many failures each variant recovers (lung area
between MIN_LUNG_FRAC and 0.65 of the crop), summarizes who the failures are
(age, view), and saves side-by-side overlays so you can look at them.
Nothing is changed or deleted; this is a diagnostic only.

Usage (project root):
    python src/eda/diagnose_failed_masks.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


def find_project_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "processed").exists():
            return parent
    raise RuntimeError("Could not locate project root (no data/processed folder).")


ROOT = find_project_root()
sys.path.insert(0, str(ROOT / "src" / "utils"))
import image_io  # noqa: E402

QUALITY = ROOT / "reports" / "eda" / "lung_mask_quality.csv"
TABLE = ROOT / "data" / "processed" / "cov_caldas_master_frontal.csv"
OUT_DIR = ROOT / "reports" / "eda" / "failed_mask_variants"
MAX_OK = 0.65   # a "lung" covering more than this of the crop is suspicious


def equalize(b):
    img = Image.fromarray((np.clip(b, 0, 1) * 255).astype(np.uint8))
    return np.asarray(ImageOps.equalize(img), dtype=np.float32) / 255.0


VARIANTS = {
    "baseline (thr 0.5)": (lambda b: b, 0.5),
    "threshold 0.3": (lambda b: b, 0.3),
    "inverted": (lambda b: 1.0 - b, 0.5),
    "equalized input": (equalize, 0.5),
    "inverted+equalized": (lambda b: equalize(1.0 - b), 0.5),
}


def outline(base, mask):
    g = (np.clip(base, 0, 1) * 255).astype(np.uint8)
    m = mask.astype(np.uint8)
    edge = (m != np.roll(m, 1, 0)) | (m != np.roll(m, 1, 1))
    rgb = np.stack([g, g, g], -1)
    rgb[edge] = [255, 60, 60]
    return Image.fromarray(rgb).resize((256, 256))


def main():
    q = pd.read_csv(QUALITY)
    m = pd.read_csv(TABLE)
    m["image"] = m["image_path"].map(lambda p: Path(p.replace("\\", "/")).name)
    d = q.merge(m[["image", "image_path", "age", "view"]], on="image", how="left")
    failed = d[d["failed"]].reset_index(drop=True)
    print(f"{len(failed)} failed of {len(d)} images in the quality table")
    if failed.empty:
        print("No failures to diagnose.")
        return

    print("\n=== Who fails? ===")
    print("By class and view:")
    print(failed.groupby(["stage1_label", "view"]).size().to_string())
    print("\nAge of failed images, by class:")
    print(failed.groupby("stage1_label")["age"].describe().round(1).to_string())
    print("\nAge exactly 0 or missing, among ALL images vs failed, by class:")
    d["age0_or_nan"] = d["age"].isna() | (d["age"] <= 0)
    print(pd.DataFrame({
        "all_images": d.groupby("stage1_label")["age0_or_nan"].sum(),
        "failed_images": d[d["failed"]].groupby("stage1_label")["age0_or_nan"].sum(),
    }).fillna(0).astype(int).to_string())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in failed.iterrows():
        base = image_io._prepare_512(r["image_path"])
        panels, res = [outline(base, np.zeros((512, 512), bool))], {}
        for name, (fn, thr) in VARIANTS.items():
            prob = image_io._predict_lung_prob(fn(base).astype(np.float32))
            mask = prob > thr
            res[name] = float(mask.mean())
            panels.append(outline(base, mask))
        rows.append({"image": r["image"], "stage1_label": r["stage1_label"], **res})
        if i < 6:
            strip = Image.new("RGB", (256 * len(panels), 256))
            for k, p in enumerate(panels):
                strip.paste(p, (256 * k, 0))
            strip.save(OUT_DIR / f"{r['stage1_label']}_{i}.png")

    res = pd.DataFrame(rows)
    names = list(VARIANTS)
    print("\n=== Recovery: failed images whose lung area becomes "
          f"{image_io.MIN_LUNG_FRAC}-{MAX_OK} of the crop ===")
    table = []
    for name in names:
        ok = (res[name] >= image_io.MIN_LUNG_FRAC) & (res[name] <= MAX_OK)
        row = {"variant": name}
        for cls, g in res.assign(ok=ok).groupby("stage1_label"):
            row[f"{cls}_recovered"] = f"{int(g.ok.sum())}/{len(g)}"
        table.append(row)
    print(pd.DataFrame(table).to_string(index=False))
    res.to_csv(ROOT / "reports" / "eda" / "failed_mask_variants.csv", index=False)
    print(f"\nPanels (original | {' | '.join(names)}) saved in: {OUT_DIR}")
    print("Look at them: a recovered mask only counts if the outline really follows the lungs.")


if __name__ == "__main__":
    main()
