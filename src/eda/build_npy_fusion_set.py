"""Join NPY Processed images with metadata (sex, age, scanner, date) for CNN + fusion training.

HOW THE JOIN WORKS (the NPY files have no names, so the link is the row position)
  NPY row  ->  row of the authors' Seed1 table (frontal rows, file order; offset 0 negative, -13 positive,
               both verified by verify_npy_order.py)
  table row -> `filepath` = DICOM path = (subject/session/series/DICOM/<uid>.dcm)
  DICOM path -> header read by probe_xnat_part.py (manufacturer, patient_sex, patient_age, study_date)
  patient_id = class + subject folder number; split = the authors' partition (tr/dev/te, patient-level).

LIMIT: headers exist only for the XNAT pieces already probed (.003 of each class), so only those rows
get metadata. Rows without a header are NOT used here (no guessing). Probe .001/.002 and pass them with
extra --pos-inventory / --neg-inventory files to enlarge the set.

SCANNER: taken from the DICOM header (manufacturer), exact. Only GE rows are kept.

Outputs (default ge_npy_fusion/): 16-bit PNGs + data/processed/cov_caldas_master_frontal.csv with the
columns train_cnn.py and train_stage1_dl.py already read (image_path, patient_id, age, sex,
stage1_label, split, ...), and copies of src/utils, src/models so nothing needs editing.
Then, from that folder:
    python src/models/cnn/train_cnn.py                       (image only)
    python src/models/train_stage1_dl.py --model mlp         (metadata only)
    python src/models/train_stage1_dl.py --model fusion      (image + metadata)

Usage (repo root):
    python -W ignore src/eda/build_npy_fusion_set.py ^
      --pos-zip "D:\\EDI PROJECT 5\\data\\raw\\POSITIVE - NPY Processed.zip" ^
      --neg-zip "D:\\EDI PROJECT 5\\data\\raw\\NEGATIVE - NPY Processed.zip" ^
      --pos-table <...\\tables\\positive\\SES_Positive_info_Seed1.csv> ^
      --neg-table <...\\tables\\negative\\SES_Negative_info_Seed1.csv> ^
      --pos-inventory reports/eda/xnat_probe_POSITIVE_-_XNAT.zip.003.csv ^
      --neg-inventory reports/eda/xnat_probe_NEGATIVE_-_XNAT.zip.003.csv --dry-run
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_npy_scanner import key_of, load_npy, scanner_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PART = {"tr": "train", "dev": "val", "te": "test"}


def parse_age(v):
    m = re.match(r"^\s*(\d+)\s*([DWMY]?)", str(v or ""))
    if not m:
        return np.nan
    return int(m.group(1)) / {"D": 365.0, "W": 52.0, "M": 12.0, "Y": 1.0}[m.group(2) or "Y"]


def join_class(label, table_path, inv_paths, offset, n_npy):
    t = pd.read_csv(table_path)
    t["key"] = t["filepath"].astype(str).str.replace("\\", "/", regex=False)
    fr = t[t["projection"] == "F"].reset_index(drop=True)
    fr["npy_idx"] = np.arange(len(fr)) + offset
    inv = pd.concat([pd.read_csv(p, dtype=str) for p in inv_paths], ignore_index=True)
    inv["key"] = inv["name"].map(key_of)
    inv["scanner"] = inv["manufacturer"].map(scanner_of)
    inv = inv.dropna(subset=["key"]).drop_duplicates("key")
    d = fr.merge(inv[["key", "scanner", "model", "patient_sex", "patient_age", "study_date", "view_position"]],
                 on="key", how="inner")
    d = d[(d["npy_idx"] >= 0) & (d["npy_idx"] < n_npy) & (d["partition"].isin(PART))].copy()
    d["stage1_label"] = label
    d["split"] = d["partition"].map(PART)
    d["patient_id"] = label[:3] + "_" + d["subject"].astype(str).str.zfill(6)
    d["age"] = d["patient_age"].map(parse_age)
    d["sex"] = d["patient_sex"]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-zip", required=True)
    ap.add_argument("--neg-zip", required=True)
    ap.add_argument("--pos-table", required=True)
    ap.add_argument("--neg-table", required=True)
    ap.add_argument("--pos-inventory", nargs="+", required=True)
    ap.add_argument("--neg-inventory", nargs="+", required=True)
    ap.add_argument("--pos-offset", type=int, default=-13)
    ap.add_argument("--neg-offset", type=int, default=0)
    ap.add_argument("--scanner", default="GE", choices=["GE", "Agfa"])
    ap.add_argument("--out", default=str(ROOT / "ge_npy_fusion"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    arrays = {"positive": load_npy(a.pos_zip, "X_SES_COVID_POSITIVE_224_Normal"),
              "negative": load_npy(a.neg_zip, "X_SES_COVID_NEGATIVE_224_Normal")}
    parts = []
    for label, tab, inv, off in (("positive", a.pos_table, a.pos_inventory, a.pos_offset),
                                 ("negative", a.neg_table, a.neg_inventory, a.neg_offset)):
        d = join_class(label, tab, inv, off, len(arrays[label]))
        print(f"[{label}] rows joined to a DICOM header: {len(d)}; scanner {d['scanner'].value_counts(dropna=False).to_dict()}")
        parts.append(d[d["scanner"] == a.scanner])
    df = pd.concat(parts, ignore_index=True)

    print(f"\n== {a.scanner}-only, frontal, header-joined ==")
    print(df.groupby(["stage1_label", "split"]).agg(images=("npy_idx", "size"), patients=("patient_id", "nunique"),
                                                    age_known=("age", lambda s: int(s.notna().sum()))).to_string())
    print("\nsex by class\n" + pd.crosstab(df["stage1_label"], df["sex"].fillna("<missing>")).to_string())
    df["quarter"] = pd.to_datetime(df["study_date"], format="%Y%m%d", errors="coerce").dt.to_period("Q")
    print("\nimages per quarter\n" + pd.crosstab(df["quarter"], df["stage1_label"]).to_string())
    miss = [s for s in ("train", "val", "test") for c in ("positive", "negative")
            if not ((df["split"] == s) & (df["stage1_label"] == c)).any()]
    if miss:
        print("\nWARNING: a class is missing from some split; the training scripts will refuse to run.")
    if a.dry_run:
        print("\ndry run: nothing written")
        return

    from PIL import Image
    gmax = max(float(arrays[c][df[df["stage1_label"] == c]["npy_idx"].values].max()) for c in arrays)
    scale = 16383.0 / gmax if gmax > 16383 else 1.0
    out = Path(a.out)
    rows = []
    for r in df.itertuples():
        d = out / "data" / "processed" / "images" / r.stage1_label
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{r.stage1_label[:3]}_{r.npy_idx:05d}.png"
        im = np.clip(np.rint(arrays[r.stage1_label][r.npy_idx].astype(np.float64) * scale), 0, 16383).astype(np.uint16)
        Image.fromarray(im).save(p)
        rows.append({"image_path": str(p), "source": "cov_caldas_npy_" + a.scanner.lower(),
                     "patient_id": r.patient_id, "age": r.age, "age_is_estimated": False, "sex": r.sex,
                     "stage1_label": r.stage1_label, "split": r.split,
                     "view": str(r.view_position).lower(), "model": r.model,
                     "study_date": r.study_date, "inverted": False, "dicom_name": r.key})
    proc = out / "data" / "processed"
    pd.DataFrame(rows).to_csv(proc / "cov_caldas_master_frontal.csv", index=False)
    for rel in ("src/utils", "src/models/cnn"):
        (out / rel).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "src/utils").glob("*.py"):
        shutil.copy(f, out / "src/utils" / f.name)
    shutil.copy(ROOT / "src/models/cnn/train_cnn.py", out / "src/models/cnn/train_cnn.py")
    shutil.copy(ROOT / "src/models/train_stage1_dl.py", out / "src/models/train_stage1_dl.py")
    print(f"\nwritten {len(rows)} images. Next:  cd \"{out}\"")
    print("  python src/models/cnn/train_cnn.py ; python src/models/train_stage1_dl.py --model mlp ; "
          "python src/models/train_stage1_dl.py --model fusion")


if __name__ == "__main__":
    main()
