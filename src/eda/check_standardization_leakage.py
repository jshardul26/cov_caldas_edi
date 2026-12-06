"""
Does the image standard actually put the two classes on equal footing?

For every image in cov_caldas_master_frontal.csv this script builds simple
"trivial" features (gray-level statistics, border/centre brightness, a 16x16
thumbnail) from the image AFTER preprocessing, trains a Random Forest on the
TRAIN split and scores it on the TEST split (patient-level mean probability).

These features contain no lung-specific modelling, so a high AUC means the
preprocessed pixels still carry class-separating acquisition information.

It can run three pipelines side by side:
  legacy    previous pipeline (bit-depth harmonization + frozen percentiles)
  standard  standard_v2 pipeline from src/utils/image_io.py
  masked    standard_v2 restricted to the lungs (needs torchxrayvision and,
            ideally, masks cached by src/data_processing/precompute_lung_masks.py)

Reading the result:
  AUC near 1.0  -> scanner/acquisition footprint still separates the classes
  AUC near 0.5  -> that footprint is gone (equal footing for these features)
This tests only the features listed above; it cannot prove the absence of
every cue (e.g. subtle texture), and it cannot show the CNN learned COVID.

Usage (from the project root):
    python src/eda/check_standardization_leakage.py
    python src/eda/check_standardization_leakage.py --limit 300   # quick test
    python src/eda/check_standardization_leakage.py --pipelines masked
        (runs only the masked pipeline and merges it into the saved CSV)
    python src/eda/check_standardization_leakage.py --pipelines standard masked --eval-set age_matched
        (score only the age-matched TEST patients: if a cue is just age, its AUC falls)

Each AUC comes with a 95% bootstrap interval over patients; small test sets
(the age-matched one has about 44 patients) give wide intervals.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def find_project_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "processed").exists():
            return parent
    raise RuntimeError("Could not locate project root (no data/processed folder).")


ROOT = find_project_root()
sys.path.insert(0, str(ROOT / "src" / "utils"))
import image_io  # noqa: E402

TABLE = ROOT / "data" / "processed" / "cov_caldas_master_frontal.csv"
OUT_CSV = ROOT / "reports" / "eda" / "standardization_leakage_check.csv"
AGE_MATCHED_TEST = ROOT / "data" / "processed" / "cov_caldas_test_age_matched_FIXED.csv"


def features_from_pil(img):
    a = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = a.shape
    b = max(2, int(0.07 * min(h, w)))
    border = np.concatenate([a[:b].ravel(), a[-b:].ravel(),
                             a[:, :b].ravel(), a[:, -b:].ravel()])
    c0, c1 = h // 4, 3 * h // 4
    centre = a[c0:c1, w // 4:3 * w // 4]
    p = np.percentile(a, [1, 5, 25, 50, 75, 95, 99])
    glob = [a.mean(), a.std(), *p, float((a < 10).mean()), float((a > 245).mean())]
    edge = [a[:b].mean(), a[-b:].mean(), a[:, :b].mean(), a[:, -b:].mean(),
            border.mean(), centre.mean(), border.mean() / (centre.mean() + 1e-6)]
    thumb = np.asarray(img.convert("L").resize((16, 16), 2), dtype=np.float32).ravel()
    return glob, edge, list(thumb), float(a.std() < 1e-3)


def build(df, loader):
    G, E, T, F = [], [], [], []
    for i, p in enumerate(df["image_path"].values, 1):
        g, e, t, f = features_from_pil(loader(p))
        G.append(g); E.append(e); T.append(t); F.append(f)
        if i % 500 == 0:
            print(f"    {i}/{len(df)}", flush=True)
    return {"gray-level stats": np.array(G), "border/centre brightness": np.array(E),
            "16x16 thumbnail": np.array(T)}, np.array(F)


def bootstrap_ci(t, n_boot=500, seed=0):
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        b = t.iloc[rng.randint(0, len(t), len(t))]
        if b.y.nunique() == 2:
            vals.append(roc_auc_score(b.y, b.p))
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def evaluate(name, feats, df, eval_pids=None, eval_set="all"):
    y = (df["stage1_label"] == "positive").astype(int).values
    tr = (df["split"] == "train").values
    te = (df["split"] == "test").values
    if eval_pids is not None:
        te = te & df["patient_id"].isin(eval_pids).values
    sets = dict(feats)
    sets["ALL trivial features"] = np.hstack(list(feats.values()))
    rows = []
    for fname, X in sets.items():
        rf = RandomForestClassifier(300, random_state=0, n_jobs=-1,
                                    class_weight="balanced").fit(X[tr], y[tr])
        p = rf.predict_proba(X[te])[:, 1]
        t = pd.DataFrame({"pid": df["patient_id"].values[te], "y": y[te], "p": p})
        t = t.groupby("pid").agg(y=("y", "first"), p=("p", "mean"))
        lo, hi = bootstrap_ci(t)
        rows.append({"pipeline": name, "eval_set": eval_set, "features": fname,
                     "test_patient_AUC": round(roc_auc_score(t.y, t.p), 4),
                     "ci95": f"{lo:.2f}-{hi:.2f}",
                     "test_patients": len(t)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="use at most N images per split (quick test)")
    ap.add_argument("--pipelines", nargs="+", default=["legacy", "standard"],
                    choices=["legacy", "standard", "masked"])
    ap.add_argument("--eval-set", default="all", choices=["all", "age_matched"],
                    help="score all test patients, or only the age-matched test patients")
    args = ap.parse_args()

    df = pd.read_csv(TABLE)
    if args.limit:
        df = df.groupby("split", group_keys=False).apply(
            lambda g: g.sample(min(len(g), args.limit), random_state=0)
        ).reset_index(drop=True)
    print(f"Images: {len(df)}  "
          f"(train {int((df.split=='train').sum())}, test {int((df.split=='test').sum())})")

    eval_pids = None
    if args.eval_set == "age_matched":
        eval_pids = set(pd.read_csv(AGE_MATCHED_TEST)["patient_id"])
        print(f"Scoring only the age-matched test patients ({len(eval_pids)} listed)")

    results, flat_info = [], {}
    for k, name in enumerate(args.pipelines, 1):
        print(f"\n[{k}/{len(args.pipelines)}] {name} pipeline")
        if name == "legacy":
            stats = image_io._compute_normalization_stats(df[df["split"] == "train"])
            loader = lambda p: image_io.load_legacy_normalized_image(p, stats)  # noqa: E731
        elif name == "standard":
            loader = image_io.standardize_image
        else:
            image_io.FALLBACKS.clear()
            loader = image_io.standardize_masked
        feats, flat = build(df, loader)
        results += evaluate(name, feats, df, eval_pids, args.eval_set)
        flat_info[name] = df.assign(flat=flat).groupby("stage1_label")["flat"].sum().astype(int).to_dict()
        if name == "masked":
            fb = df.assign(fb=df["image_path"].map(lambda p: Path(p).stem in set(image_io.FALLBACKS)))
            print("  lung-mask failures (fell back to standard_v2), by class:",
                  fb.groupby("stage1_label")["fb"].sum().astype(int).to_dict())

    new = pd.DataFrame(results)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    if OUT_CSV.exists():
        old = pd.read_csv(OUT_CSV)
        if "eval_set" not in old:
            old["eval_set"] = "all"
        drop = old.pipeline.isin(args.pipelines) & (old.eval_set == args.eval_set)
        new = pd.concat([old[~drop], new], ignore_index=True)
    new.to_csv(OUT_CSV, index=False)

    print("\n=== Test AUC from trivial features (lower = more equal footing) ===")
    shown = new[new.eval_set == args.eval_set].copy()
    shown["AUC [95% CI]"] = shown.apply(
        lambda r: f"{r.test_patient_AUC:.3f} [{r.ci95}]", axis=1)
    print(f"(test patients scored: {int(shown.test_patients.iloc[0])}, eval set: {args.eval_set})")
    print(shown.pivot(index="features", columns="pipeline",
                      values="AUC [95% CI]").to_string())
    print(f"\nFlat/blank images after preprocessing, by class: {flat_info}")
    print(f"Saved: {OUT_CSV}")
    for name in args.pipelines:
        if name == "legacy":
            continue
        best = new[(new.pipeline == name) & (new.eval_set == args.eval_set)].test_patient_AUC.max()
        if best > 0.9:
            print(f"\nRESULT ({name}): still leaves class-separating cues (max AUC {best}). "
                  "Report this; escalate or treat as a documented limitation.")
        else:
            print(f"\nRESULT ({name}): trivial features drop to AUC {best}. These cues are "
                  "reduced; other cues (texture) may remain.")


if __name__ == "__main__":
    main()
