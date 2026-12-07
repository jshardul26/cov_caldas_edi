"""Inspect the Cov-Caldas Figshare 'Tables' files and cross-check them against our MIDS release.

Run from the repo root:
    python src/eda/check_figshare_tables.py
Optional: --tables-dir data/raw/cov_caldas_extra/tables

Prints diagnostics only; writes nothing and changes no frozen file.
Questions it answers:
  1. How many rows per class / seed / partition / projection?
  2. Do train / dev / test share subjects (leakage inside the authors' own split)?
  3. Do the table subject numbers match our patient_ids, and does membership in the
     NEGATIVE table line up with GE vs AGFA in our DICOM metadata table?
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def read_table(path, sep):
    df = pd.read_csv(path, sep=sep)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    return df


def find(base, name):
    hits = list(Path(base).rglob(name))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables-dir", default=str(ROOT / "data/raw/cov_caldas_extra/tables"))
    a = ap.parse_args()
    base = Path(a.tables_dir)

    ses = {}
    for cls, word in (("negative", "Negative"), ("positive", "Positive")):
        p = find(base / cls, f"SES_{word}_info_Seed1.csv")
        if p is None:
            print(f"[missing] SES_{word}_info_Seed1.csv under {base / cls}")
            continue
        ses[cls] = read_table(p, ",")
        d = ses[cls]
        print(f"\n== {cls}: {len(d)} rows, {d['subject'].nunique()} subjects, "
              f"{d['session'].nunique()} sessions")
        print("partition:", d["partition"].value_counts(dropna=False).to_dict())
        print("projection:", d["projection"].fillna("<blank>").value_counts().to_dict())

    print("\n== Authors' train/dev/test files (rows, subjects) and subject overlap")
    for seed in (1, 2, 3):
        for cls, short in (("negative", "Neg"), ("positive", "Pos")):
            parts = {}
            for part in ("Train", "Dev", "Test"):
                p = find(base / cls, f"Info_{short}_{part}_Seed{seed}.tsv")
                if p is not None:
                    parts[part] = read_table(p, "\t")
            if not parts:
                print(f"seed {seed} {cls}: files not found")
                continue
            rows = {k: len(v) for k, v in parts.items()}
            subs = {k: set(v["subject"]) for k, v in parts.items()}
            ov = {}
            keys = list(subs)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    ov[f"{keys[i]}&{keys[j]}"] = len(subs[keys[i]] & subs[keys[j]])
            print(f"seed {seed} {cls}: rows={rows} subject_overlap={ov}")

    if "negative" not in ses or "positive" not in ses:
        return

    master_p = ROOT / "data/processed/cov_caldas_master_frontal.csv"
    meta_p = ROOT / "reports/eda/cov_caldas_dicom_metadata_analysis.csv"
    if not master_p.exists():
        print("\n[skip] master table not found; cannot match to our images")
        return
    master = pd.read_csv(master_p)
    print("\n== Matching table subjects to our patient_ids")
    print("sample patient_id:", master["patient_id"].astype(str).head(3).tolist())
    print("sample table subject:", ses["negative"]["subject"].head(3).tolist())

    neg_subj = set(pd.to_numeric(ses["negative"]["subject"], errors="coerce").dropna().astype(int))
    pos_subj = set(pd.to_numeric(ses["positive"]["subject"], errors="coerce").dropna().astype(int))

    def numeric(pid, k):
        digits = re.findall(r"\d+", str(pid))
        if not digits:
            return None
        s = digits[-1]
        return int(s[-k:]) if k else int(s)

    best = None
    for k in (3, 4, 5, 6, 7, 0):
        ids = master["patient_id"].map(lambda x: numeric(x, k))
        in_neg = ids.isin(neg_subj)
        in_pos = ids.isin(pos_subj)
        n_neg = master["stage1_label"].astype(str).str.lower().isin(["negative", "0"])
        # our negatives that match NEG subjects and our positives that match POS subjects
        score = (in_neg & n_neg).sum() + (in_pos & ~n_neg).sum()
        print(f"last {k or 'all'} digits: negatives matched={int((in_neg & n_neg).sum())}/{int(n_neg.sum())}, "
              f"positives matched={int((in_pos & ~n_neg).sum())}/{int((~n_neg).sum())}")
        if best is None or score > best[0]:
            best = (score, k, ids, in_neg)
    _, k, ids, in_neg = best
    print(f"best id rule: last {k or 'all'} digits (a high match rate means the join is valid; "
          f"a low one means these numbers are not the same ID system)")

    if not meta_p.exists():
        print("[skip] DICOM metadata table not found")
        return
    meta = pd.read_csv(meta_p)
    if "image_path" not in meta.columns:
        print("[skip] DICOM metadata table has no image_path; rerun analyze_dicom_metadata.py")
        return
    m = master[["image_path", "patient_id", "stage1_label"]].copy()
    m["in_neg_table"] = in_neg.values
    m = m.merge(meta[["image_path", "manufacturer", "bits_stored"]], on="image_path", how="left")
    neg = m[m["stage1_label"].astype(str).str.lower().isin(["negative", "0"])]
    print("\n== Our NEGATIVE images: scanner (DICOM) vs membership in the authors' NEGATIVE table")
    print(pd.crosstab(neg["manufacturer"].fillna("<missing>"), neg["in_neg_table"]))
    print("If the NEGATIVE table is GE-only, GE rows should be True and AGFA rows False.")


if __name__ == "__main__":
    main()
