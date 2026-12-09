"""Bootstrap 95% confidence intervals for the image / metadata / fusion test AUCs, plus a paired
bootstrap of the fusion - image difference (same patients resampled together).

Run from the experiment folder (e.g. ge_npy_fusion):
    python bootstrap_ablation.py
It reads the prediction files the trainers already saved:
    reports/baselines/cov_caldas_cnn_test_predictions.csv      (image-only CNN)
    models/metadata_mlp/stage1/test_predictions.csv            (metadata-only MLP)
    models/fusion/stage1/test_predictions.csv                  (fusion)
Use --split val to do the same on the validation predictions.
Patients are resampled with replacement (stratified by class so both classes always appear).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

N_BOOT = 5000
SEED = 42


def load(path, prob_col):
    d = pd.read_csv(path)
    col = prob_col if prob_col in d.columns else "probability"
    return d.rename(columns={col: "p"})[["patient_id", "label", "p"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    root = Path.cwd()
    files = {
        "image CNN": root / "reports" / "baselines" / f"cov_caldas_cnn_{a.split}_predictions.csv",
        "metadata MLP": root / "models" / "metadata_mlp" / "stage1" / f"{a.split}_predictions.csv",
        "fusion": root / "models" / "fusion" / "stage1" / f"{a.split}_predictions.csv",
    }
    data = {}
    for name, f in files.items():
        if not f.exists():
            print(f"missing: {f}")
            continue
        data[name] = load(f, "probability_positive").set_index("patient_id")
    if not data:
        raise SystemExit("no prediction files found; run this from the experiment folder")

    common = sorted(set.intersection(*[set(d.index) for d in data.values()]))
    base = data[next(iter(data))].loc[common]
    y = base["label"].to_numpy().astype(int)
    P = {k: v.loc[common, "p"].to_numpy() for k, v in data.items()}
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    print(f"{a.split}: {len(common)} patients in common ({len(pos_idx)} positive, {len(neg_idx)} negative)\n")

    rng = np.random.default_rng(SEED)
    boot = {k: [] for k in P}
    diff = []
    for _ in range(a.n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx)), rng.choice(neg_idx, len(neg_idx))])
        for k in P:
            boot[k].append(roc_auc_score(y[idx], P[k][idx]))
        if "fusion" in P and "image CNN" in P:
            diff.append(boot["fusion"][-1] - boot["image CNN"][-1])

    rows = []
    for k in P:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        rows.append({"model": k, "AUC": round(roc_auc_score(y, P[k]), 3), "95% CI": f"{lo:.3f} to {hi:.3f}",
                     "PR-AUC": round(average_precision_score(y, P[k]), 3)})
    print(pd.DataFrame(rows).to_string(index=False))

    if diff:
        d0 = roc_auc_score(y, P["fusion"]) - roc_auc_score(y, P["image CNN"])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f"\nfusion - image CNN (paired): {d0:+.3f}, 95% CI {lo:+.3f} to {hi:+.3f}")
        print("  CI includes 0 -> the difference is not distinguishable from noise." if lo <= 0 <= hi
              else "  CI excludes 0 -> the difference is unlikely to be noise on this test set.")
    print("\nNote: resampling patients captures test-set size only; it does not capture training-run variance.")


if __name__ == "__main__":
    main()
