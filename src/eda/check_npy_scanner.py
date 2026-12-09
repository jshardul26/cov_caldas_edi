"""Are Agfa images inside the NPY arrays? (uses only the XNAT piece already on disk)

For EVERY frontal table row whose DICOM is in the piece on disk, read the scanner (Manufacturer tag) and the pixels,
and look for that image in the NPY 'Complete' 224 array (best pixel correlation, sign-insensitive).
A row counts as FOUND in the array when the best correlation is >= 0.90.
Prints, per scanner: rows checked, rows found in the array, and the median offset of the match.

    python src/eda/check_npy_scanner.py --label positive ^
        --npy-zip "D:\\EDI PROJECT 5\\data\\raw\\POSITIVE - NPY Processed.zip" ^
        --part "D:\\EDI PROJECT 5\\data\\raw\\cov_caldas_extra\\xnat\\POSITIVE - XNAT.zip.003"

Reads only; writes reports/eda/npy_scanner_<label>.csv (one row per checked file).
"""
import argparse
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ge_only_set import open_archive  # noqa: E402
from verify_npy_order import load_npy, norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KEY = re.compile(r"(\d{6}/\d{6}/[^/]+/DICOM/[^/]+\.dcm)$", re.I)


def to_224(arr):
    from PIL import Image
    return np.asarray(Image.fromarray(arr.astype(np.float32)).resize((224, 224), Image.BILINEAR), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["negative", "positive"])
    ap.add_argument("--npy-zip", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--limit", type=int, default=0, help="check only this many rows (0 = all)")
    a = ap.parse_args()
    import pydicom

    cap = a.label.capitalize()
    tp = next((ROOT / "data/raw/cov_caldas_extra/tables").rglob(f"SES_{cap}_info_Seed1.csv"))
    t = pd.read_csv(tp)
    t["key"] = t["filepath"].astype(str).str.replace("\\", "/", regex=False)
    f_rows = t[t["projection"] == "F"].reset_index(drop=True)
    npy, _ = load_npy(a.npy_zip, f"X_SES_COVID_{a.label.upper()}_224_Normal.npy")
    print(f"table frontal rows {len(f_rows)}; NPY rows {len(npy)}")
    flat = np.stack([norm(x.astype(np.float32).ravel()) for x in npy])

    zf, avail = open_archive([a.part])
    info = {}
    for i in zf.infolist():
        m = KEY.search(i.filename.replace("\\", "/"))
        if m and i.header_offset >= avail:
            info[m.group(1)] = i
    cand = [(k, key) for k, key in enumerate(f_rows["key"]) if key in info]
    if a.limit:
        cand = cand[:: max(1, len(cand) // a.limit)][: a.limit]
    print(f"frontal table rows with DICOM on disk: {len(cand)}")

    rows = []
    for n, (k, key) in enumerate(cand, 1):
        try:
            ds = pydicom.dcmread(io.BytesIO(zf.read(info[key])), force=True)
            man = str(ds.get((0x0008, 0x0070), "")).upper()
            scanner = "GE" if "GE" in man else ("Agfa" if "AGFA" in man else (man or "missing"))
            v = norm(to_224(ds.pixel_array).ravel())
        except Exception:  # noqa: BLE001
            continue
        c = np.abs(flat @ v)
        j = int(np.argmax(c))
        rows.append(dict(row=k, scanner=scanner, best_corr=float(c[j]), npy_row=j, offset=j - k,
                         subject=int(str(key).split("/")[0]), study_date=str(ds.get((0x0008, 0x0020), ""))))
        if n % 100 == 0:
            print(f"  {n}/{len(cand)}", flush=True)
    d = pd.DataFrame(rows)
    d["found"] = d["best_corr"] >= 0.90
    out = ROOT / "reports/eda" / f"npy_scanner_{a.label}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(f"\nchecked {len(d)} rows; saved {out}")
    g = d.groupby("scanner").agg(rows=("row", "size"), found_in_npy=("found", "sum"), median_corr=("best_corr", "median"),
                                 median_offset=("offset", "median"))
    print(g.to_string())
    print("\nfound = best pixel correlation >= 0.90. 'found_in_npy' for Agfa > 0 means Agfa images ARE in the NPY array.")


if __name__ == "__main__":
    main()
