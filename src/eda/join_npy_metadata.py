"""Join the processed NPY images to DICOM header metadata (view only, diagnostics + fusion input).

How the join works
  NPY row k  ->  k-th frontal (projection == F) row of the authors' SES_<Class>_info_Seed1.csv
             ->  that row's DICOM `filepath`
             ->  header fields read earlier by probe_xnat_part.py (reports/eda/xnat_probe_*.csv)

Negatives: row order was verified (40/40 pixel matches), so the mapping is exact.
Positives: NPY has 13 fewer rows than the frontal table rows; the dropped rows are not
           identified, so positive mapping is APPROXIMATE (npy_index = table_index - 13).
           Column `mapping` says which.

Only the pieces you probed have headers (so far the last piece of each archive).
Rows without a header keep metadata = NaN; coverage is printed.

Run from the repo root:
  python src/eda/join_npy_metadata.py
Writes reports/eda/npy_metadata_join.csv   (nothing else is modified)
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY_RE = re.compile(r"(\d{6}/\d{6}/[^/]+/DICOM/[^/]+\.dcm)$", re.IGNORECASE)
POS_OFFSET = 13


def find_table(cls):
    base = ROOT / "data/raw/cov_caldas_extra/tables" / cls
    hits = list(base.rglob(f"SES_{cls.capitalize()}_info_Seed1.csv"))
    if not hits:
        raise SystemExit(f"table not found under {base}")
    return hits[0]


def load_inventory(cls):
    frames = []
    for p in sorted((ROOT / "reports/eda").glob("xnat_probe_*.csv")):
        if cls.upper() not in p.name.upper():
            continue
        d = pd.read_csv(p, dtype=str)
        d["key"] = d["name"].astype(str).str.replace("\\", "/", regex=False).map(
            lambda s: (KEY_RE.search(s).group(1) if KEY_RE.search(s) else None))
        frames.append(d.dropna(subset=["key"]))
        print(f"  inventory {p.name}: {len(frames[-1])} keyed headers")
    if not frames:
        return pd.DataFrame(columns=["key"])
    return pd.concat(frames).drop_duplicates("key")


def build(cls):
    t = pd.read_csv(find_table(cls))
    t["filepath"] = t["filepath"].astype(str).str.replace("\\", "/", regex=False)
    f = t[t["projection"].astype(str).str.upper() == "F"].reset_index(drop=True)
    f["table_index"] = range(len(f))
    if cls == "negative":
        f["npy_index"] = f["table_index"]
        f["mapping"] = "exact"
    else:
        f["npy_index"] = f["table_index"] - POS_OFFSET
        f["mapping"] = "approx"
        f = f[f["npy_index"] >= 0]
    inv = load_inventory(cls)
    f = f.merge(inv.drop(columns=["name", "in_table"], errors="ignore"),
                left_on="filepath", right_on="key", how="left")
    f["class"] = cls
    f["has_header"] = f["manufacturer"].notna()
    return f


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    out = []
    for cls in ("negative", "positive"):
        print(cls)
        out.append(build(cls))
    df = pd.concat(out, ignore_index=True)
    keep = ["class", "npy_index", "mapping", "partition", "subject", "session", "filepath",
            "has_header", "manufacturer", "model", "view_position", "bits_stored",
            "photometric", "study_date", "patient_age", "patient_sex"]
    df = df[[c for c in keep if c in df.columns]]
    df["age_num"] = pd.to_numeric(df["patient_age"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    df["quarter"] = pd.to_datetime(df["study_date"].astype(str), format="%Y%m%d", errors="coerce").dt.to_period("Q").astype(str)
    out_path = ROOT / "reports/eda/npy_metadata_join.csv"
    df.to_csv(out_path, index=False)

    print("\n== coverage (frontal rows) ==")
    g = df.groupby("class").agg(rows=("npy_index", "size"), with_header=("has_header", "sum"),
                                with_age=("age_num", lambda s: s.notna().sum()),
                                with_sex=("patient_sex", lambda s: s.notna().sum()))
    print(g.to_string())
    h = df[df.has_header]
    print("\n== manufacturer x class (rows with header) ==")
    print(pd.crosstab(h["manufacturer"].fillna("?"), h["class"]).to_string())
    print("\n== study quarter x class (rows with header) ==")
    print(pd.crosstab(h["quarter"], h["class"]).to_string())
    print("\n== view x class ==")
    print(pd.crosstab(h["view_position"].fillna("?"), h["class"]).to_string())
    print("\n== sex x class ==")
    print(pd.crosstab(h["patient_sex"].fillna("?"), h["class"]).to_string())
    a = h.dropna(subset=["age_num"])
    if len(a):
        print("\n== age (rows with age) ==")
        print(a.groupby("class")["age_num"].describe().round(1).to_string())
    print(f"\nsaved {out_path}")
    print("Positive mapping is approximate; do not train on it before it is pixel-verified.")


if __name__ == "__main__":
    main()
