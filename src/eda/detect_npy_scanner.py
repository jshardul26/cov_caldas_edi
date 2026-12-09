"""Detect the scanner (GE 14-bit vs Agfa 8-bit) of every NPY positive image from gray-level
statistics only, with no extra download.

Idea: Agfa CR85 images are 8-bit, GE Optima images are 14-bit. Even after the authors'
resize/rescale to uint16, the histogram keeps traces of that (number of distinct gray levels,
gaps between used levels, low-bit patterns, noise level). We:
  1. attach a known scanner to the NPY rows whose DICOM is inside the downloaded piece
     (table frontal-row rank + constant offset, verified by verify_npy_order.py: -13 for positives),
  2. check how well gray-level features predict that scanner on rows the model has not seen
     (GroupKFold by subject folder, so one patient is never in train and test),
  3. only if that check is good, predict the scanner of ALL NPY rows and save it.

Usage (repo root, venv active):
    python -W ignore src/eda/detect_npy_scanner.py ^
      --npy-zip "D:\\EDI PROJECT 5\\data\\raw\\POSITIVE - NPY Processed.zip" ^
      --inventory reports/eda/xnat_probe_POSITIVE_-_XNAT.zip.003.csv ^
      --table "D:\\EDI PROJECT 5\\data\\raw\\cov_caldas_extra\\tables\\positive\\SES_Positive_info_Seed1.csv"

Writes: reports/eda/npy_scanner_detector_<label>.csv (one row per NPY image) and prints a report.
Changes no other file. Needs: numpy, pandas, scikit-learn.
"""
import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
KEY_RE = re.compile(r"(\d{6}/\d{6}/[^/]+/DICOM/[^/]+\.dcm)$", re.IGNORECASE)
SEED = 42


def key_of(name):
    m = KEY_RE.search(str(name).replace("\\", "/"))
    return m.group(1) if m else None


def scanner_of(manufacturer):
    s = str(manufacturer).upper()
    if "AGFA" in s:
        return "Agfa"
    if "GE" in s:
        return "GE"
    return None


def load_npy(npy_zip, pattern):
    with zipfile.ZipFile(npy_zip) as z:
        names = [i.filename for i in z.infolist()
                 if i.filename.endswith(".npy") and pattern in i.filename and "Seed" not in i.filename]
        if len(names) != 1:
            sys.exit(f"Expected exactly one array matching '{pattern}' without 'Seed', found: {names}")
        print(f"reading {names[0]} ...")
        return np.load(io.BytesIO(z.read(names[0])))


def image_features(a):
    """Gray-level statistics of one 2-D uint16 image. No lung modelling."""
    v = a.astype(np.int64).ravel()
    u = np.unique(v)
    nz = u[u > 0]
    span = int(u.max() - u.min()) + 1
    gaps = np.diff(u) if len(u) > 1 else np.array([0])
    f = a.astype(np.float64)
    p1, p99 = np.percentile(f, [1, 99])
    lap = (f[1:-1, 1:-1] * 4 - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:])
    hist, _ = np.histogram(f, bins=256)
    pr = hist[hist > 0] / hist.sum()
    coarse, _ = np.histogram(f, bins=4096, range=(f.min(), f.max() + 1))
    return {
        "n_unique": len(u),
        "unique_ratio": len(u) / span,
        "max": float(f.max()),
        "min": float(f.min()),
        "p1": p1,
        "p99": p99,
        "mean": f.mean(),
        "std": f.std(),
        "zero_frac": float((v == 0).mean()),
        "entropy": float(-(pr * np.log2(pr)).sum()),
        "lap_std_norm": float(lap.std() / max(p99 - p1, 1.0)),
        "occupied_bins_4096": float((coarse > 0).mean()),
        "gap_median": float(np.median(gaps)),
        "gap_max": float(gaps.max()),
        "gcd_nonzero": float(np.gcd.reduce(nz)) if len(nz) else 0.0,
        "lsb_mean": float((v & 1).mean()),
        "low2_zero_frac": float(((v & 3) == 0).mean()),
        "low4_zero_frac": float(((v & 15) == 0).mean()),
    }


def known_labels(table_path, inventory_path, offset, n_npy):
    """NPY row index -> (scanner, subject) for rows whose DICOM header has been read."""
    t = pd.read_csv(table_path)
    t["key"] = t["filepath"].astype(str).str.replace("\\", "/", regex=False)
    frontal = t[t["projection"] == "F"].reset_index(drop=True)
    rank = {k: i for i, k in enumerate(frontal["key"])}
    inv = pd.read_csv(inventory_path, dtype=str)
    inv["key"] = inv["name"].map(key_of)
    inv["scanner"] = inv["manufacturer"].map(scanner_of)
    inv = inv.dropna(subset=["key", "scanner"])
    inv = inv[inv["key"].isin(rank)].copy()
    inv["npy_idx"] = inv["key"].map(rank) + offset
    inv = inv[(inv["npy_idx"] >= 0) & (inv["npy_idx"] < n_npy)]
    inv["subject"] = inv["key"].str.split("/").str[0]
    return inv.drop_duplicates("npy_idx")[["npy_idx", "scanner", "subject"]].reset_index(drop=True)


def best_threshold(y, p):
    """Threshold maximising sensitivity + specificity (Youden) on out-of-fold scores."""
    best = (0.5, -1.0, 0.0, 0.0)
    for th in np.unique(np.round(p, 4)):
        pred = p >= th
        sens = pred[y == 1].mean() if (y == 1).any() else 0.0
        spec = (~pred[y == 0]).mean() if (y == 0).any() else 0.0
        if sens + spec > best[1]:
            best = (float(th), sens + spec, float(sens), float(spec))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy-zip", required=True)
    ap.add_argument("--inventory", required=True, help="xnat_probe_*.csv from probe_xnat_part.py")
    ap.add_argument("--table", required=True, help="SES_<Class>_info_Seed1.csv")
    ap.add_argument("--label", default="positive")
    ap.add_argument("--offset", type=int, default=-13,
                    help="NPY index = frontal-row rank + offset (positive -13, negative 0)")
    ap.add_argument("--pattern", default=None,
                    help="substring of the full-array name; default X_SES_COVID_<LABEL>_224_Normal")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pattern = args.pattern or f"X_SES_COVID_{args.label.upper()}_224_Normal"
    arr = load_npy(args.npy_zip, pattern)
    n = len(arr)
    print(f"array shape {arr.shape}, dtype {arr.dtype}")

    lab = known_labels(args.table, args.inventory, args.offset, n)
    print(f"rows with a known scanner: {len(lab)}  {lab['scanner'].value_counts().to_dict()}")
    if lab["scanner"].nunique() < 2 or lab["scanner"].value_counts().min() < 20:
        sys.exit("Need at least 20 images of each scanner to validate a detector.")

    print("computing features for all images ...")
    feats = pd.DataFrame([image_features(arr[i]) for i in range(n)])
    feats.insert(0, "npy_idx", np.arange(n))

    d = lab.merge(feats, on="npy_idx")
    y = (d["scanner"] == "Agfa").astype(int).values
    cols = [c for c in feats.columns if c != "npy_idx"]
    X = d[cols].values

    print("\n== single-feature AUC for Agfa (0.5 = useless, 1.0 or 0.0 = perfect) ==")
    uni = {c: roc_auc_score(y, d[c]) for c in cols}
    for c, a in sorted(uni.items(), key=lambda kv: -abs(kv[1] - 0.5)):
        print(f"  {c:22s} {a:.3f}")

    print("\n== out-of-fold detector (RandomForest, GroupKFold by subject) ==")
    groups = d["subject"].values
    k = min(args.folds, len(np.unique(groups)))
    oof = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        m = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, oof)
    th, _, sens, spec = best_threshold(y, oof)
    print(f"  AUC {auc:.4f}   threshold {th:.3f}   Agfa recall {sens:.3f}   GE recall {spec:.3f}")

    final = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1).fit(X, y)
    imp = pd.Series(final.feature_importances_, index=cols).sort_values(ascending=False)
    print("  top features:", ", ".join(f"{c} {v:.2f}" for c, v in imp.head(5).items()))

    out = feats[["npy_idx"]].copy()
    out["p_agfa"] = final.predict_proba(feats[cols].values)[:, 1]
    out["pred_scanner"] = np.where(out["p_agfa"] >= th, "Agfa", "GE")
    out = out.merge(lab[["npy_idx", "scanner"]].rename(columns={"scanner": "known_scanner"}),
                    on="npy_idx", how="left")
    # honest scores for known rows: replace in-sample probability with the out-of-fold one
    oof_map = dict(zip(d["npy_idx"], oof))
    out["p_agfa_oof"] = out["npy_idx"].map(oof_map)
    path = Path(args.out) if args.out else ROOT / "reports" / "eda" / f"npy_scanner_detector_{args.label}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)

    unk = out[out["known_scanner"].isna()]
    print(f"\nPredicted Agfa among rows with unknown scanner: {(unk['pred_scanner'] == 'Agfa').sum()} of {len(unk)}")
    print(f"Predicted Agfa among all {n} rows: {(out['pred_scanner'] == 'Agfa').sum()}")
    print(f"saved {path}")
    print("\nVerdict:")
    if auc >= 0.99 and min(sens, spec) >= 0.97:
        print("  Detector is reliable on piece .003. Use pred_scanner to keep GE-only NPY positives,")
        print("  but spot-check the uncertain rows (0.2 < p_agfa < 0.8) and the other pieces' share.")
    elif auc >= 0.95:
        print("  Usable only as a filter that drops uncertain rows; do not trust it for a final label.")
    else:
        print("  Gray-level features do not separate scanners after the authors' preprocessing.")
        print("  Download positive .001 + .002 and label rows from DICOM headers instead.")
    print("  Caveat: validation rows come from the LAST piece only; other pieces may differ.")


if __name__ == "__main__":
    main()
