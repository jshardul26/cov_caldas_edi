"""Build a same-scanner (GE-only) experiment set straight from the Cov-Caldas XNAT split zips.

Both classes go through the IDENTICAL code path: DICOM -> polarity fix -> 14-bit scale ->
area-average downscale -> 16-bit PNG. That is the format src/utils/image_io.py already reads
(uint16 = 14-bit), so the existing CNN code works unchanged on the output.

What it selects (all set by arguments, printed before anything is written):
  * scanner = GE (default), frontal views only (AP/PA),
  * study date inside the window where positives exist (auto: first to last positive date),
  * at most --cap images per patient, taken from different sessions first,
  * a patient-level, class-stratified split 70/15/15 (seed 42).

Use --dry-run first: it reads headers only and writes nothing.

    python src/eda/build_ge_only_set.py --neg-part "<NEGATIVE .zip.003>" --pos-part "<POSITIVE .zip.003>" --dry-run
    python src/eda/build_ge_only_set.py --neg-part ... --pos-part ...

Output goes to a separate folder (default <repo>/ge_experiment) so the frozen MIDS split,
checkpoints and reports are never touched. It also copies src/utils/*.py and
src/models/cnn/train_cnn.py into that folder, so training runs there with no code edits:
    cd ge_experiment ; python src/models/cnn/train_cnn.py
Needs: pip install pydicom pillow numpy pandas
"""
import argparse
import io
import re
import shutil
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUBJ_RE = re.compile(r"(\d{6})/(\d{6})/([^/]+)/")
TAGS = {
    "manufacturer": (0x0008, 0x0070), "model": (0x0008, 0x1090), "view": (0x0018, 0x5101),
    "bits": (0x0028, 0x0101), "photometric": (0x0028, 0x0004), "study_date": (0x0008, 0x0020),
    "age": (0x0010, 0x1010), "sex": (0x0010, 0x0040),
}


class SplitFile:
    def __init__(self, segments, total_len):
        self.segments, self.total_len, self.pos = segments, total_len, 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        new = off if whence == 0 else self.pos + off if whence == 1 else self.total_len + off
        if new < 0:
            raise OSError("negative seek")
        self.pos = new
        return new

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.total_len - self.pos
        n = max(0, min(n, self.total_len - self.pos))
        out, end = bytearray(n), self.pos + n
        for start, size, path in self.segments:
            lo, hi = max(self.pos, start), min(end, start + size)
            if lo < hi:
                with open(path, "rb") as f:
                    f.seek(lo - start)
                    out[lo - self.pos: hi - self.pos] = f.read(hi - lo)
        self.pos = end
        return bytes(out)

    def close(self):
        pass


def last_piece_start(path):
    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        tail_len = min(size, 1 << 20)
        f.seek(size - tail_len)
        tail = f.read(tail_len)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        sys.exit(f"No zip end record in {path}: it must be the LAST piece (.003)")
    eocd_rel = size - tail_len + i
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    j = tail.rfind(b"PK\x06\x06", 0, i)
    if j >= 0 and (cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF):
        cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
        return (cd_off + cd_size) - (size - tail_len + j), size
    return (cd_off + cd_size) - eocd_rel, size


def open_archive(parts):
    parts = [Path(p) for p in parts]
    for p in parts:
        if not p.exists():
            sys.exit(f"not found: {p}")
    base_last, size_last = last_piece_start(parts[-1])
    total, end, segs = base_last + size_last, base_last + size_last, []
    for p in reversed(parts):
        sz = p.stat().st_size
        segs.append((end - sz, sz, str(p)))
        end -= sz
    segs.reverse()
    zf = zipfile.ZipFile(SplitFile(segs, total))
    return zf, segs[0][0]


def parse_age(v):
    m = re.match(r"^\s*(\d+)\s*([DWMY]?)", str(v or ""))
    if not m:
        return np.nan
    n, u = int(m.group(1)), m.group(2) or "Y"
    return n / {"D": 365.0, "W": 52.0, "M": 12.0, "Y": 1.0}[u]


def inventory(parts, label):
    import pydicom
    zf, avail = open_archive(parts)
    rows, skipped = [], 0
    for info in zf.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".dcm") or info.header_offset < avail:
            continue
        try:
            with zf.open(info) as f:
                data = f.read(262144)
            ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True, force=True,
                                 specific_tags=list(TAGS.values()))
        except Exception:
            skipped += 1
            continue
        r = {k: (None if ds.get(t) is None else str(ds.get(t).value).strip()) for k, t in TAGS.items()}
        m = SUBJ_RE.search(info.filename.replace("\\", "/"))
        r.update(label=label, name=info.filename, subject=m.group(1) if m else None,
                 session=m.group(2) if m else None, series=m.group(3) if m else None)
        rows.append(r)
    print(f"[{label}] headers read: {len(rows)}; unreadable: {skipped}")
    return zf, pd.DataFrame(rows)


def select(df, a):
    df = df.copy()
    df["date"] = pd.to_datetime(df["study_date"], format="%Y%m%d", errors="coerce")
    df["scanner"] = df["manufacturer"].fillna("").map(
        lambda s: "GE" if "GE" in s.upper() else ("Agfa" if "AGFA" in s.upper() else "other"))
    df["view"] = df["view"].fillna("").str.upper()
    df["inverted"] = df["photometric"].fillna("").eq("MONOCHROME1")
    n0 = len(df)
    df = df[df["subject"].notna()]
    print(f"rows: {n0}; dropped (no subject folder in name): {n0 - len(df)}")
    df = df[(df["scanner"] == a.scanner) & df["view"].isin(["AP", "PA"]) & df["date"].notna()]
    if a.models:
        keep = [m.lower() for m in a.models]
        df = df[df["model"].fillna("").str.lower().map(lambda s: any(k in s for k in keep))]
    pos = df[df["label"] == "positive"]["date"]
    lo = pd.Timestamp(a.date_from) if a.date_from else pos.min()
    hi = pd.Timestamp(a.date_to) if a.date_to else pos.max()
    print(f"scanner={a.scanner}, frontal, date window {lo.date()} to {hi.date()}")
    df = df[df["date"].between(lo, hi)].copy()
    rng = np.random.RandomState(a.seed)
    picks = []
    for (_, _), g in df.groupby(["label", "subject"]):
        g = g.sample(frac=1.0, random_state=rng.randint(1 << 30))
        first = g.drop_duplicates("session")
        picks.append(pd.concat([first, g.drop(first.index)]).head(a.cap))
    return pd.concat(picks, ignore_index=True) if picks else df.iloc[0:0]


def assign_split(df, seed):
    rng = np.random.RandomState(seed)
    split = {}
    for label in ("negative", "positive"):
        subs = sorted(df[df["label"] == label]["subject"].unique())
        rng.shuffle(subs)
        n = len(subs)
        n_val, n_test = max(1, round(0.15 * n)), max(1, round(0.15 * n))
        for i, s in enumerate(subs):
            split[(label, s)] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    df["split"] = [split[(l, s)] for l, s in zip(df["label"], df["subject"])]
    df["patient_id"] = ["xnat_%s_%s" % (l, s) for l, s in zip(df["label"], df["subject"])]
    return df


def report(df):
    print("\n== selected images / patients per class and split")
    print(df.groupby(["label", "split"]).agg(images=("name", "size"), patients=("subject", "nunique")).to_string())
    print("\n== view by class\n" + pd.crosstab(df["label"], df["view"]).to_string())
    print("\n== scanner model by class\n" + pd.crosstab(df["label"], df["model"].fillna("<none>")).to_string())
    print("\n== inverted (MONOCHROME1) share by class\n" + df.groupby("label")["inverted"].mean().round(3).to_string())
    q = df["date"].dt.to_period("Q").astype(str)
    print("\n== images per quarter\n" + pd.crosstab(q, df["label"]).to_string())
    print("\n== sex by class\n" + pd.crosstab(df["label"], df["sex"].fillna("<missing>")).to_string())
    print("\nage present: %d of %d" % (int(df["age"].notna().sum()), len(df)))
    t = df[df["split"] == "test"]["label"].value_counts().to_dict()
    print("test split classes:", t, "(both classes must be present)")


def convert(zf, name, bits_hint=None):
    import pydicom
    from PIL import Image
    with zf.open(name) as f:
        ds = pydicom.dcmread(io.BytesIO(f.read()), force=True)
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim > 2:
        arr = arr[..., 0]
    slope, icpt = float(ds.get("RescaleSlope", 1) or 1), float(ds.get("RescaleIntercept", 0) or 0)
    arr = arr * slope + icpt
    bits = int(ds.get("BitsStored", 14))
    maxv = float(2 ** bits - 1)
    if str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = maxv - arr
    return np.clip(arr, 0, maxv) * (16383.0 / maxv), Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-part", nargs="+", required=True)
    ap.add_argument("--pos-part", nargs="+", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "ge_experiment"))
    ap.add_argument("--scanner", default="GE", choices=["GE", "Agfa"])
    ap.add_argument("--models", nargs="*", default=None, help="keep only these model-name substrings, e.g. XR220")
    ap.add_argument("--cap", type=int, default=2, help="max images per patient")
    ap.add_argument("--date-from", default=None)
    ap.add_argument("--date-to", default=None)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    try:
        import pydicom  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError:
        sys.exit("pip install pydicom pillow numpy pandas")

    zneg, dneg = inventory(a.neg_part, "negative")
    zpos, dpos = inventory(a.pos_part, "positive")
    sel = select(pd.concat([dneg, dpos], ignore_index=True), a)
    if sel.empty or sel["label"].nunique() < 2:
        sys.exit("selection is empty or has one class only; widen the window or lower the filters")
    sel = assign_split(sel, a.seed)
    report(sel)
    if a.dry_run:
        print("\n--dry-run: nothing written.")
        return

    out = Path(a.out_dir)
    img_dir = out / "data" / "images"
    proc = out / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    zips = {"negative": zneg, "positive": zpos}
    paths, failed = [], 0
    for n, (_, r) in enumerate(sel.iterrows(), 1):
        d = img_dir / r["label"]
        d.mkdir(parents=True, exist_ok=True)
        p = d / ("%s_%s_%s_%s.png" % (r["label"][:3], r["subject"], r["session"], r["series"]))
        try:
            arr, Image = convert(zips[r["label"]], r["name"])
            h, w = arr.shape
            if max(h, w) > a.max_side:
                s = a.max_side / float(max(h, w))
                arr = np.asarray(Image.fromarray(arr.astype(np.float32)).resize(
                    (max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.BOX))
            Image.fromarray(np.clip(np.rint(arr), 0, 16383).astype(np.uint16)).save(p)
            paths.append(str(p))
        except Exception as e:
            failed += 1
            paths.append(None)
            if failed <= 5:
                print("  failed:", r["name"], type(e).__name__, str(e)[:120])
        if n % 100 == 0:
            print("  %d/%d written" % (n, len(sel)), flush=True)
    sel["image_path"] = paths
    sel = sel[sel["image_path"].notna()].copy()
    print("written: %d; failed: %d" % (len(sel), failed))

    table = pd.DataFrame({
        "image_path": sel["image_path"], "source": "cov_caldas_xnat_" + a.scanner.lower(),
        "patient_id": sel["patient_id"], "age": sel["age"].map(parse_age), "age_is_estimated": False,
        "sex": sel["sex"], "stage1_label": sel["label"], "split": sel["split"],
        "view": sel["view"].str.lower(), "model": sel["model"], "study_date": sel["study_date"],
        "inverted": sel["inverted"], "dicom_name": sel["name"],
    })
    table.to_csv(proc / "cov_caldas_master_frontal.csv", index=False)
    table[table["view"] == "ap"].to_csv(proc / "cov_caldas_master_frontal_AP_ONLY.csv", index=False)
    table[table["view"] == "pa"].to_csv(proc / "cov_caldas_master_frontal_PA_ONLY.csv", index=False)
    for rel in ["src/utils", "src/models/cnn"]:
        (out / rel).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "src/utils").glob("*.py"):
        shutil.copy(f, out / "src/utils" / f.name)
    tc = ROOT / "src/models/cnn/train_cnn.py"
    if tc.exists():
        shutil.copy(tc, out / "src/models/cnn/train_cnn.py")
    print("\nsaved tables to", proc)
    print("train with:  cd \"%s\" ; python src/models/cnn/train_cnn.py" % out)


if __name__ == "__main__":
    main()
