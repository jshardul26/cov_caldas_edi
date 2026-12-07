"""Test whether the SAME people appear in both the positive and the negative Cov-Caldas archives.

Idea: if a subject folder number means the same person in both archives, then
  * the recorded sex must agree (about 100% of shared numbers),
  * where age is present on both sides, age difference must match the date gap,
  * positive studies should tend to come BEFORE the negative ones (recovered patients).
If numbering is independent, sex agreement is only about 50% and the date order is random.

    python src/eda/check_same_patients.py

Uses the two Tables (subject lists of the whole collection) and the two xnat_probe_*.csv
inventories (headers of the files on disk). Prints only; writes nothing.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "data/raw/cov_caldas_extra/tables"
INV = ROOT / "reports/eda"
KEY = re.compile(r"(\d{6})/(\d{6})/")


def age_years(v):
    m = re.match(r"^\s*(\d+)\s*([DWMY]?)", str(v) if pd.notna(v) else "")
    if not m:
        return np.nan
    return int(m.group(1)) / {"D": 365.0, "W": 52.0, "M": 12.0, "Y": 1.0}[m.group(2) or "Y"]


def load_inv(name):
    d = pd.read_csv(INV / name, dtype=str)
    m = d["name"].str.replace("\\", "/", regex=False).str.extract(KEY)
    d["subject"] = pd.to_numeric(m[0], errors="coerce")
    d["date"] = pd.to_datetime(d["study_date"], format="%Y%m%d", errors="coerce")
    d["age"] = d["patient_age"].map(age_years)
    return d.dropna(subset=["subject"])


def whole_archive_overlap(neg_part, pos_part):
    from build_ge_only_set import open_archive

    def subjects(part):
        zf, _ = open_archive([part])
        out = {}
        for i in zf.infolist():
            m = KEY.search(i.filename.replace("\\", "/"))
            if m and i.filename.lower().endswith(".dcm"):
                out.setdefault(int(m.group(1)), 0)
                out[int(m.group(1))] += 1
        return out

    n, p = subjects(neg_part), subjects(pos_part)
    both = set(n) & set(p)
    lo, hi = min(set(n) | set(p)), max(set(n) | set(p))
    exp = len(n) * len(p) / float(hi - lo + 1)
    print("== WHOLE archives (zip file lists): subject numbers")
    print(f"negative {len(n)}, positive {len(p)}, in both {len(both)}; chance expectation if independent over {lo}..{hi}: {exp:.0f}")
    if both:
        print("files held by the shared numbers: negative", sum(n[s] for s in both), ", positive", sum(p[s] for s in both))
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-part", default=None)
    ap.add_argument("--pos-part", default=None)
    a = ap.parse_args()
    if a.neg_part and a.pos_part:
        whole_archive_overlap(a.neg_part, a.pos_part)
    tn = pd.read_csv(next((TAB / "negative").rglob("SES_Negative_info_Seed1.csv")))
    tp = pd.read_csv(next((TAB / "positive").rglob("SES_Positive_info_Seed1.csv")))
    sn, sp = set(tn["subject"]), set(tp["subject"])
    both = sn & sp
    lo, hi = int(min(sn | sp)), int(max(sn | sp))
    exp = len(sn) * len(sp) / float(hi - lo + 1)
    print("== subject numbers in the two Tables (whole collection)")
    print(f"negative subjects {len(sn)}, positive subjects {len(sp)}, numbers in both {len(both)}")
    print(f"if the two numberings were independent over {lo}..{hi}, about {exp:.0f} would coincide by chance")

    neg, pos = load_inv("xnat_probe_NEGATIVE_-_XNAT.zip.003.csv"), load_inv("xnat_probe_POSITIVE_-_XNAT.zip.003.csv")
    shared = sorted(set(neg["subject"]) & set(pos["subject"]))
    print(f"\n== files on disk: subject numbers present in both inventories: {len(shared)}")
    if not shared:
        print("none; nothing to compare. A different piece may be needed.")
        return

    def mode(s):
        s = s.dropna()
        return s.mode().iloc[0] if len(s) else None

    sx = pd.DataFrame({"neg": neg.groupby("subject")["patient_sex"].agg(mode),
                       "pos": pos.groupby("subject")["patient_sex"].agg(mode)}).loc[shared].dropna()
    agree = float((sx["neg"] == sx["pos"]).mean()) if len(sx) else float("nan")
    print(f"sex agreement over {len(sx)} shared numbers: {agree:.2f}  (about 1.00 = same people, about 0.50 = unrelated numbering)")

    rows = []
    for s in shared:
        n, p = neg[neg["subject"] == s], pos[pos["subject"] == s]
        rows.append(dict(subject=s, first_pos=p["date"].min(), first_neg=n["date"].min(),
                         pos_ge=("GE" in " ".join(p["manufacturer"].dropna()).upper()),
                         neg_ge=("GE" in " ".join(n["manufacturer"].dropna()).upper()),
                         age_pos=p["age"].median(), age_neg=n["age"].median()))
    r = pd.DataFrame(rows)
    r["gap_days"] = (r["first_neg"] - r["first_pos"]).dt.days
    print("\n== date order for shared numbers (negative minus positive, days)")
    print(r["gap_days"].describe().round(0).to_string())
    print("share where the positive study is EARLIER than the negative:", round(float((r["gap_days"] > 0).mean()), 2))
    a = r.dropna(subset=["age_pos", "age_neg", "gap_days"])
    if len(a):
        diff = (a["age_neg"] - a["age_pos"]) - a["gap_days"] / 365.25
        print(f"age check on {len(a)} numbers: share where age difference matches the date gap within 1.5 years: {float((diff.abs() <= 1.5).mean()):.2f}")
    print("GE on both sides:", int((r["pos_ge"] & r["neg_ge"]).sum()), "of", len(r))
    print("\nsample of shared numbers:")
    print(r.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
