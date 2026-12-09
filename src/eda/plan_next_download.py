"""Predict, WITHOUT downloading more, which pieces of the XNAT archives hold studies from which quarter.

Why: the GE-only dry run showed that, in the two pieces on disk, GE negatives are all from mid-2021
while positives are from Oct 2020 to Mar 2021 (no quarter where both classes have images).
The zip central directory (stored in the last piece) lists EVERY file name and its position in the
archive, so if the session number in the path grows with study date, we can estimate the date of
every file in the archive and see which piece to download to get time-matched negatives.

    python src/eda/plan_next_download.py --neg-part "<NEGATIVE .zip.003>" --pos-part "<POSITIVE .zip.003>"

Needs the two inventories written by probe_xnat_part.py (reports/eda/xnat_probe_*.csv).
Prints tables only; writes nothing. The date model is an estimate, and its quality is printed first.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ge_only_set import open_archive  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KEY = re.compile(r"(\d{6})/(\d{6})/")
GIB = 2 ** 30


def analyse(label, part, inv_csv, table_csv, piece_gib):
    zf, avail = open_archive([part])
    ents = []
    for i in zf.infolist():
        if i.is_dir() or not i.filename.lower().endswith(".dcm"):
            continue
        m = KEY.search(i.filename.replace("\\", "/"))
        ents.append((i.filename, i.header_offset, int(m.group(2)) if m else None))
    e = pd.DataFrame(ents, columns=["name", "offset", "session"])
    print(f"\n######## {label}: {len(e)} files in the whole archive; {int(e['session'].isna().sum())} with an odd name")
    odd = e[e["session"].isna()]["name"].head(5).tolist()
    if odd:
        print("example odd names:")
        for n in odd:
            print("   ", n)
    b2 = avail - int(piece_gib * GIB)
    e["piece"] = np.where(e["offset"] >= avail, 3, np.where(e["offset"] >= b2, 2, 1))

    inv = pd.read_csv(inv_csv, dtype=str)
    m = inv["name"].str.replace("\\", "/", regex=False).str.extract(KEY)
    inv["session"] = pd.to_numeric(m[1], errors="coerce")
    inv["date"] = pd.to_datetime(inv["study_date"], format="%Y%m%d", errors="coerce")
    k = inv.dropna(subset=["session", "date"]).copy()
    k["t"] = k["date"].astype("datetime64[ns]").astype("int64") // 86_400_000_000_000
    rho = k["session"].corr(k["t"], method="spearman")
    print(f"session number vs study date on the {len(k)} files we have: Spearman rho = {rho:.3f}")
    g = k.groupby("session")["t"].median().sort_index()
    if len(g) < 20 or abs(rho) < 0.8:
        print("  -> session number does NOT track date well enough; no prediction is made for this archive.")
        return
    xs, ys = g.index.values.astype(float), g.values.astype(float)
    if rho < 0:
        ys = ys[::-1].copy()
        xs = xs[::-1].copy()
    order = np.argsort(xs)
    pred_known = np.interp(k["session"].values.astype(float), xs[order], ys[order])
    err = np.abs(pred_known - k["t"].values)
    print(f"  fitted-date error on known files: median {np.median(err):.0f} days, 90th percentile {np.percentile(err, 90):.0f} days")
    lo, hi = int(xs.min()), int(xs.max())
    ok = e["session"].notna()
    e.loc[ok, "pred_t"] = np.interp(e.loc[ok, "session"].values.astype(float), xs[order], ys[order])
    e["quarter"] = pd.to_datetime(e["pred_t"], unit="D").dt.to_period("Q").astype(str).where(ok)
    print(f"  sessions on disk cover {lo}..{hi}; files outside this range are clamped to its ends (less reliable)")
    outside = int(((e["session"] < lo) | (e["session"] > hi)).sum())
    print(f"  files outside the covered range: {outside}")
    if table_csv is not None and Path(table_csv).exists():
        t = pd.read_csv(table_csv)
        tset = {str(x).replace("\\", "/") for x in t["filepath"]}
        key = e["name"].map(lambda n: re.search(r"(\d{6}/\d{6}/[^/]+/DICOM/[^/]+\.dcm)$", n.replace("\\", "/"), re.I))
        e["in_table"] = key.map(lambda m_: bool(m_) and m_.group(1) in tset)
        print("\nfiles IN the authors' table, by piece and PREDICTED quarter:")
        print(pd.crosstab(e[e["in_table"]]["quarter"], e[e["in_table"]]["piece"]).to_string())
    print("\nALL files, by piece and PREDICTED quarter:")
    print(pd.crosstab(e["quarter"], e["piece"]).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-part", required=True)
    ap.add_argument("--pos-part", required=True)
    ap.add_argument("--neg-inv", default=str(ROOT / "reports/eda/xnat_probe_NEGATIVE_-_XNAT.zip.003.csv"))
    ap.add_argument("--pos-inv", default=str(ROOT / "reports/eda/xnat_probe_POSITIVE_-_XNAT.zip.003.csv"))
    ap.add_argument("--neg-table", default=str(ROOT / "data/raw/cov_caldas_extra/tables/negative/Tables/SES_Negative_info_Seed1.csv"))
    ap.add_argument("--pos-table", default=None)
    a = ap.parse_args()
    analyse("NEGATIVE", a.neg_part, a.neg_inv, a.neg_table, 4.88)
    analyse("POSITIVE", a.pos_part, a.pos_inv, a.pos_table, 4.88)
    print("\nPieces: 1 = .zip.001, 2 = .zip.002, 3 = .zip.003 (already on disk). Quarters are ESTIMATES from session numbers.")


if __name__ == "__main__":
    main()
