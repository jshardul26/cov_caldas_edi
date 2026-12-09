"""Patch a COPY of train_cnn.py (inside one experiment folder) for robust training.

Targets cues that survive in the pixels even without a date/scanner column:
exposure/contrast/sharpness drift between study periods and detector software
(strong brightness/contrast jitter, random blur, random crop), plus lower LR and
weight decay against the overfitting seen before (train AUC 0.997 vs val 0.92).
Usage:  python make_robust_cnn.py "<experiment folder>"
"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "src/models/cnn/train_cnn.py"
s = p.read_text(encoding="utf-8")
reps = [
 ('    T.RandomRotation(7),\n    T.ColorJitter(brightness=0.1, contrast=0.1),\n',
  '    T.RandomResizedCrop(CONFIG["img_size"], scale=(0.8, 1.0), ratio=(0.9, 1.1)),\n'
  '    T.RandomRotation(10),\n'
  '    T.ColorJitter(brightness=0.4, contrast=0.4),\n'
  '    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.5),\n'),
 ('"lr": 1e-4,', '"lr": 5e-5,'),
 ('        lr=CONFIG["lr"]\n    )', '        lr=CONFIG["lr"], weight_decay=1e-4\n    )'),
]
for a, b in reps:
    if a not in s:
        sys.exit(f"pattern not found, file unchanged: {a[:40]!r}")
    s = s.replace(a, b)
p.write_text(s, encoding="utf-8")
print("patched", p)
