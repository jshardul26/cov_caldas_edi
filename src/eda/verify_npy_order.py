"""Check whether the rows of an NPY 'Complete' array follow the rows of the authors' Table (frontal rows only).

Why: the NPY arrays carry no patient, scanner or date. If array row k is the k-th frontal row of the Table, every NPY
image can be tied to a DICOM path, and so to its scanner and study date. This script tests that with real pixels.

How: take up to N Table rows whose DICOM file is inside the XNAT piece on disk, resize its pixels to 224x224,
and find which NPY row correlates best with it (sign-insensitive, so polarity and scaling do not matter).
If best-match row == expected row for most samples, the order is confirmed.

    python src/eda/verify_npy_order.py --label negative ^
        --npy-zip "D:\\EDI PROJECT 5\\data\\raw\\NEGATIVE - NPY Processed.zip" ^
        --part "D:\\EDI PROJECT 5\\data\\raw\\cov_caldas_extra\\xnat\\NEGATIVE - XNAT.zip.003"
    (same with --label positive and the POSITIVE files)

Reads only; writes nothing. Prints a short summary. Needs pydicom, Pillow, numpy, pandas.
"""
import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ge_only_set import open_archive  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KEY = re.compile(r"(\d{6}/\d{6}/[^/]+/DICOM/[^/]+\.dcm)$", re.I)


def load_npy(zpath, member_suffix):
    with zipfile.ZipFile(zpath) as z:
        names = [i.filename for i in z.infolist() if i.filename.endswith(member_suffix) and "Train, Validation" not in i.filename]
        if not names:
            sys.exit(f"no member ending in {member_suffix} in {zpath}")
        with z.open(names[0]) as f:
            return np.load(io.BytesIO(f.read())), names[0]


def to_224(arr):
    from PIL import Image
    a = arr.astype(np.float32)
    im = Image.fromarray(a, mode="F").resize((224, 224), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def norm(v):
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["negative", "positive"])
    ap.add_argument("--npy-zip", required=True)
    ap.add_argument("--part", required=True, help="the XNAT piece on disk (.zip.003)")
    ap.add_argument("--table", default=None)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    import pydicom

    cap = a.label.capitalize()
    tp = a.table or str(next((ROOT / "data/raw/cov_caldas_extra/tables").rglob(f"SES_{cap}_info_Seed1.csv")))
    t = pd.read_csv(tp)
    t["key"] = t["filepath"].astype(str).str.replace("\\", "/", regex=False)
    f_rows = t[t["projection"] == "F"].reset_index(drop=True)
    print(f"table rows {len(t)}, frontal rows {len(f_rows)}")

    npy, member = load_npy(a.npy_zip, f"X_SES_COVID_{a.label.upper()}_224_Normal.npy")
    print(f"NPY {member.split('/')[-1]}: shape {npy.shape}")
    if len(npy) != len(f_rows):
        print(f"NOTE: array has {len(npy)} rows but the table has {len(f_rows)} frontal rows; "
              f"{len(f_rows) - len(npy)} rows are missing from the array, so the expected index may drift.")

    zf, avail = open_archive([a.part])
    info = {}
    for i in zf.infolist():
        m = KEY.search(i.filename.replace("\\", "/"))
        if m and i.header_offset >= avail:
            info[m.group(1)] = i
    cand = [(k, key) for k, key in enumerate(f_rows["key"]) if key in info]
    print(f"frontal table rows whose DICOM is inside the downloaded piece: {len(cand)}")
    if not cand:
        sys.exit("nothing to compare")
    step = max(1, len(cand) // a.n)
    sample = cand[::step][: a.n]

    flat = np.stack([norm(x.astype(np.float32).ravel()) for x in npy]) if len(npy) * 50176 * 4 < 1.5e9 else None
    if flat is None:
        sys.exit("array too large to hold normalised in memory")
    exact, offs, corrs = 0, [], []
    for k, key in sample:
        try:
            ds = pydicom.dcmread(io.BytesIO(zf.read(info[key])), force=True)
            img = to_224(ds.pixel_array)
        except Exception as e:  # noqa: BLE001
            print("  skip", key.split("/")[-1][:30], type(e).__name__)
            continue
        v = norm(img.ravel())
        c = np.abs(flat @ v)
        j = int(np.argmax(c))
        corrs.append(float(c[j]))
        offs.append(j - k)
        exact += int(j == k)
    n = len(offs)
    if not n:
        sys.exit("no image could be read")
    print(f"\ncompared {n} rows: best match is the EXPECTED row in {exact} ({exact / n:.0%})")
    print(f"best correlation: median {np.median(corrs):.3f}, min {min(corrs):.3f}")
    vals, cnt = np.unique(offs, return_counts=True)
    print("offset of best match minus expected row (value: count):", dict(zip(vals.tolist()[:15], cnt.tolist()[:15])))
    print("\nReading: 100% exact -> row order = frontal table rows (scanner and date can be attached).")
    print("A constant non-zero offset, or offsets that grow, -> the array skips some table rows; report it.")
    print("Low correlations (< 0.8) with scattered offsets -> the array order is NOT the table order, or preprocessing differs.")


if __name__ == "__main__":
    main()
