"""Build a GE-ONLY image set from the authors' NPY Processed files and write it in the format
train_cnn.py already reads (same columns as build_ge_only_set.py).

GE-only logic
  * NEGATIVE NPY = frontal rows of the authors' negative table = GE only (checked: 0 Agfa in table).
  * POSITIVE NPY mixes GE and Agfa. A gray-level detector (detect_npy_scanner.py logic) is refitted
    on the 509 rows whose scanner is known from DICOM headers; every positive image with
    p_agfa >= --max-p-agfa (default 0.2) is DROPPED. Agfa images are never kept.
  * Sanity check printed: the same detector applied to the NEGATIVE images should flag ~0.
    If it flags many, the detector is reading class, not scanner: do not train.

Split = the authors' own Seed-1 train/dev/test arrays (patient-level by their design).
NPY has no patient id, age, sex, date or view. With --tables-dir (the folder holding the authors'
Info_<Pos|Neg>_<Train|Dev|Test>_Seed1.tsv files) the patient id is read from those tables by row
position: exact for negatives when the row counts match; for positives 13 rows are missing from the
NPY, so ids are APPROXIMATE (linear alignment; flagged id_exact=False). Without --tables-dir each image
gets its own pseudo id. Age/sex baselines cannot be computed on this set either way.

Usage (repo root, venv active):
    python -W ignore src/eda/build_ge_only_npy.py ^
      --pos-zip "D:\\EDI PROJECT 5\\data\\raw\\POSITIVE - NPY Processed.zip" ^
      --neg-zip "D:\\EDI PROJECT 5\\data\\raw\\NEGATIVE - NPY Processed.zip" ^
      --inventory reports/eda/xnat_probe_POSITIVE_-_XNAT.zip.003.csv ^
      --table "D:\\EDI PROJECT 5\\data\\raw\\cov_caldas_extra\\tables\\positive\\SES_Positive_info_Seed1.csv" ^
      --dry-run
Remove --dry-run to write PNGs. Output: ge_experiment_npy/ (separate from the frozen MIDS split).
Needs: numpy, pandas, scikit-learn, pillow.
"""
import argparse
import io
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_npy_scanner import image_features, known_labels, load_npy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
SPLIT_WORD = {"Train": "train", "Dev": "val", "Test": "test"}


def seed_arrays(zip_path, tag, seed):
    """Return {split: array} for the 224 px Seed<seed> arrays of one class (tag = Pos or Neg)."""
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for i in z.infolist():
            f = i.filename
            if not f.endswith(".npy") or f"Seed{seed}" not in f or "224" not in f.split("/")[-1]:
                continue
            for word, split in SPLIT_WORD.items():
                if f"X_{tag}_{word}_" in f.split("/")[-1]:
                    print(f"reading {f.split('/')[-1]}")
                    out[split] = np.load(io.BytesIO(z.read(i)))
    if set(out) != set(SPLIT_WORD.values()):
        sys.exit(f"Missing Seed{seed} arrays for {tag}; found {sorted(out)}")
    return out


def seed_ids(tables_dir, tag, seed, split, n_npy):
    """Subject ids for the rows of one Seed array, read from the authors' Info tsv by row position.
    Returns (ids, exact, note). exact=True only if the table row count equals the array length."""
    word = {v: k for k, v in SPLIT_WORD.items()}[split]
    hits = list(Path(tables_dir).rglob(f"Info_{tag}_{word}_Seed{seed}.tsv"))
    if not hits:
        return None, False, "table file not found"
    t = pd.read_csv(hits[0], sep="\t")
    subj = "subject" if "subject" in t.columns else None
    if subj is None:
        return None, False, f"no subject column in {hits[0].name}: {list(t.columns)}"
    full = t
    if "projection" in t.columns:
        front = t[t["projection"] == "F"]
        if len(front) == n_npy or abs(len(front) - n_npy) < abs(len(t) - n_npy):
            t = front
    t = t.reset_index(drop=True)
    ids = t[subj].astype(str).str.zfill(6).tolist()
    if len(ids) == n_npy:
        return [f"{tag.lower()}_{i}" for i in ids], True, f"exact ({n_npy} rows)"
    if len(ids) < n_npy:
        return None, False, f"table has fewer rows ({len(ids)}) than the array ({n_npy})"
    pos = np.rint(np.linspace(0, len(ids) - 1, n_npy)).astype(int)
    return [f"{tag.lower()}_{ids[i]}" for i in pos], False, \
        f"approximate: table {len(ids)} rows vs array {n_npy} ({len(ids) - n_npy} missing)"


def feats_of(arr):
    return pd.DataFrame([image_features(arr[i]) for i in range(len(arr))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-zip", required=True)
    ap.add_argument("--neg-zip", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--table", required=True, help="SES_Positive_info_Seed1.csv")
    ap.add_argument("--offset", type=int, default=-13)
    ap.add_argument("--seed", type=int, default=1, help="authors' split seed (1, 2 or 3)")
    ap.add_argument("--max-p-agfa", type=float, default=0.2)
    ap.add_argument("--tables-dir", default=None,
                    help="folder with the authors' Info_*_Seed1.tsv files; gives real patient ids")
    ap.add_argument("--out", default=str(ROOT / "ge_experiment_npy"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    # 1. refit detector on rows with a known scanner (positive Normal array)
    normal = load_npy(a.pos_zip, "X_SES_COVID_POSITIVE_224_Normal")
    lab = known_labels(a.table, a.inventory, a.offset, len(normal))
    print("known-scanner rows:", lab["scanner"].value_counts().to_dict())
    kf = feats_of(normal[lab["npy_idx"].values])
    cols = list(kf.columns)
    y = (lab["scanner"] == "Agfa").astype(int).values
    det = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                 random_state=SEED, n_jobs=-1).fit(kf[cols].values, y)
    del normal

    # 2. authors' seeded arrays
    pos = seed_arrays(a.pos_zip, "Pos", a.seed)
    neg = seed_arrays(a.neg_zip, "Neg", a.seed)

    rows, keep_imgs, id_map = [], {}, {}
    rep = []
    for label, data in (("positive", pos), ("negative", neg)):
        for split, arr in data.items():
            p = det.predict_proba(feats_of(arr)[cols].values)[:, 1]
            keep = p < a.max_p_agfa if label == "positive" else np.ones(len(arr), bool)
            rep.append({"class": label, "split": split, "images": len(arr),
                        "flagged_agfa(p>=0.5)": int((p >= 0.5).sum()),
                        "uncertain(0.2-0.5)": int(((p >= 0.2) & (p < 0.5)).sum()),
                        "kept": int(keep.sum())})
            keep_imgs[(label, split)] = (arr, np.where(keep)[0], p)
            if a.tables_dir:
                ids, exact, note = seed_ids(a.tables_dir, "Pos" if label == "positive" else "Neg",
                                            a.seed, split, len(arr))
                print(f"  ids {label}/{split}: {note}")
                id_map[(label, split)] = (ids, exact)
    rep = pd.DataFrame(rep)
    print("\n== per class and split ==\n" + rep.to_string(index=False))
    neg_flag = rep[rep["class"] == "negative"]["flagged_agfa(p>=0.5)"].sum()
    print(f"\nSANITY: detector flags {neg_flag} of {rep[rep['class']=='negative']['images'].sum()} "
          f"negatives as Agfa (expected ~0; they are GE-only).")
    if neg_flag > 0.05 * rep[rep["class"] == "negative"]["images"].sum():
        print("  WARNING: many negatives flagged. The detector may be reading class/time, not scanner.")
    t = rep[rep["split"] == "test"].set_index("class")["kept"].to_dict()
    print("test images kept per class:", t)
    if a.tables_dir:
        print("\n== patients (kept images) ==")
        by_split = {}
        for (label, split), (arr, idx, p) in keep_imgs.items():
            ids, exact = id_map.get((label, split), (None, False))
            if ids is None:
                print(f"  {label}/{split}: no ids, pseudo ids will be used")
                continue
            kept = [ids[i] for i in idx]
            by_split[(label, split)] = set(kept)
            print(f"  {label}/{split}: {len(kept)} images, {len(set(kept))} patients, exact={exact}")
        for label in ("positive", "negative"):
            for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
                if (label, x) in by_split and (label, y) in by_split:
                    n = len(by_split[(label, x)] & by_split[(label, y)])
                    print(f"  patient overlap {label} {x}/{y}: {n}  (expected 0)")
    if a.dry_run:
        print("\ndry run: nothing written")
        return

    # 3. write 16-bit PNGs (common scale to the 14-bit range) and tables
    from PIL import Image
    gmax = max(float(arr.max()) for arr, _, _ in keep_imgs.values())
    scale = 16383.0 / gmax if gmax > 16383 else 1.0
    print(f"\nglobal max {gmax:.0f}; scale factor {scale:.4f} (same for both classes)")
    out = Path(a.out)
    proc = out / "data" / "processed"
    out_rows = []
    for (label, split), (arr, idx, p) in keep_imgs.items():
        d = out / "data" / "processed" / "images" / label
        d.mkdir(parents=True, exist_ok=True)
        ids, exact = id_map.get((label, split), (None, False))
        for i in idx:
            path = d / f"{label[:3]}_seed{a.seed}_{split}_{i:05d}.png"
            im = np.clip(np.rint(arr[i].astype(np.float64) * scale), 0, 16383).astype(np.uint16)
            Image.fromarray(im).save(path)
            out_rows.append({"image_path": str(path), "source": "cov_caldas_npy_ge_only",
                             "patient_id": ids[i] if ids is not None else f"{label[:3]}_{split}_{i:05d}",
                             "id_exact": bool(exact) if ids is not None else False, "age": np.nan,
                             "age_is_estimated": False, "sex": np.nan, "stage1_label": label,
                             "split": split, "view": "frontal", "model": np.nan,
                             "study_date": np.nan, "inverted": False, "p_agfa": round(float(p[i]), 4)})
    table = pd.DataFrame(out_rows)
    proc.mkdir(parents=True, exist_ok=True)
    table.to_csv(proc / "cov_caldas_master_frontal.csv", index=False)
    for rel in ["src/utils", "src/models/cnn"]:
        (out / rel).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "src/utils").glob("*.py"):
        shutil.copy(f, out / "src/utils" / f.name)
    tc = ROOT / "src/models/cnn/train_cnn.py"
    if tc.exists():
        shutil.copy(tc, out / "src/models/cnn/train_cnn.py")
    print(f"written {len(table)} images; table: {proc / 'cov_caldas_master_frontal.csv'}")
    print(f'train with:  cd "{out}" ; python src/models/cnn/train_cnn.py')
    print("Report every result next to: no age/sex baseline, unknown study dates; positive ids approximate.")


if __name__ == "__main__":
    main()
