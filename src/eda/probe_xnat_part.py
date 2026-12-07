"""Probe a Cov-Caldas XNAT DICOM archive (split zip) without extracting it.

The NEGATIVE/POSITIVE XNAT archives are ONE zip cut into raw pieces (.zip.001, .002, .003).
This script treats the pieces you give it as the LAST pieces of that archive, reads the zip's
central directory (stored at the very end, so the LAST piece alone is enough to list every file
in the whole archive), and reads DICOM headers only for files that lie fully inside the pieces
you downloaded. Nothing is extracted to disk.

Usage (from the repo root; pass pieces in order, oldest piece first):
    python src/eda/probe_xnat_part.py --parts "D:\\path\\NEGATIVE - XNAT.zip.003"
    python src/eda/probe_xnat_part.py --parts "...zip.001" "...zip.002" "...zip.003"

Needs: pip install pydicom
Writes: reports/eda/xnat_probe_<label>.csv (one row per header read). Changes no other file.
"""
import argparse
import io
import re
import struct
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY_RE = re.compile(r"(\d{6}/\d{6}/[^/]+/DICOM/[^/]+\.dcm)$", re.IGNORECASE)
TAGS = {
    "manufacturer": (0x0008, 0x0070),
    "model": (0x0008, 0x1090),
    "view_position": (0x0018, 0x5101),
    "bits_stored": (0x0028, 0x0101),
    "photometric": (0x0028, 0x0004),
    "study_date": (0x0008, 0x0020),
    "patient_age": (0x0010, 0x1010),
    "patient_sex": (0x0010, 0x0040),
}


class SplitFile:
    """Read-only virtual file made of contiguous pieces; unavailable bytes read as zeros."""

    def __init__(self, segments, total_len):
        self.segments = segments  # list of (abs_start, size, path)
        self.total_len = total_len
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        new = off if whence == 0 else self.pos + off if whence == 1 else self.total_len + off
        if new < 0:
            raise OSError("negative seek")
        self.pos = new
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.total_len - self.pos
        n = max(0, min(n, self.total_len - self.pos))
        out = bytearray(n)
        end = self.pos + n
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


def locate_last_piece(path):
    """Return the absolute start offset of the last piece inside the whole archive."""
    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        tail_len = min(size, 1 << 20)
        f.seek(size - tail_len)
        tail = f.read(tail_len)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise SystemExit("No zip end record found in the last piece. Is it the LAST piece (.003)?")
    eocd_rel = size - tail_len + i
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    j = tail.rfind(b"PK\x06\x06", 0, i)
    if j >= 0 and (cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF):
        rec = tail[j:j + 56]
        cd_size, cd_off = struct.unpack("<QQ", rec[40:56])
        rel = size - tail_len + j
        abs_rec = cd_off + cd_size
        return abs_rec - rel, size
    return (cd_off + cd_size) - eocd_rel, size


def read_header(zf, info, want_bytes=65536):
    import pydicom
    with zf.open(info) as f:
        data = f.read(want_bytes)
    ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True, force=True,
                         specific_tags=list(TAGS.values()))
    row = {}
    for k, tag in TAGS.items():
        v = ds.get(tag)
        row[k] = None if v is None else str(v.value).strip()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True, help="piece files, oldest first")
    ap.add_argument("--label", default=None)
    ap.add_argument("--max-files", type=int, default=600)
    ap.add_argument("--table", default=str(ROOT / "data/raw/cov_caldas_extra/tables/negative/Tables/SES_Negative_info_Seed1.csv"))
    a = ap.parse_args()
    try:
        import pydicom  # noqa: F401
    except ImportError:
        sys.exit("pydicom missing: pip install pydicom")

    parts = [Path(p) for p in a.parts]
    for p in parts:
        if not p.exists():
            sys.exit(f"not found: {p}")
    base_last, size_last = locate_last_piece(parts[-1])
    total_len = base_last + size_last
    segments, end = [], total_len
    for p in reversed(parts):
        sz = p.stat().st_size
        segments.append((end - sz, sz, str(p)))
        end -= sz
    segments.reverse()
    avail_start = segments[0][0]
    print(f"archive size inferred from the zip end record: {total_len/1e9:.2f} GB")
    print(f"bytes available: {sum(s[1] for s in segments)/1e9:.2f} GB (from offset {avail_start/1e9:.2f} GB)")
    if len(parts) > 1 and avail_start != 0:
        print("note: pieces given do not start at the beginning of the archive; files before that offset are skipped")

    zf = zipfile.ZipFile(SplitFile(segments, total_len))
    infos = [i for i in zf.infolist() if not i.is_dir()]
    dcm = [i for i in infos if i.filename.lower().endswith(".dcm")] or infos
    keys = {}
    for i in dcm:
        m = KEY_RE.search(i.filename.replace("\\", "/"))
        keys[i.filename] = m.group(1) if m else None
    print(f"\nWHOLE ARCHIVE (from the central directory): {len(infos)} files, {len(dcm)} DICOM")
    subj = {k.split("/")[0] for k in keys.values() if k}
    print(f"distinct subject folders: {len(subj)}; entries not matching the Tables path pattern: {sum(v is None for v in keys.values())}")

    in_table = None
    tp = Path(a.table)
    if tp.exists():
        import pandas as pd
        t = pd.read_csv(tp)
        tset = set(t["filepath"].astype(str).str.replace("\\", "/"))
        in_table = {fn: (k in tset) for fn, k in keys.items()}
        n_in = sum(in_table.values())
        print(f"entries whose path is in the Tables file ({tp.name}, {len(tset)} rows): {n_in}; not in table: {len(dcm) - n_in}; "
              f"table rows not found in this archive: {len(tset - {k for k in keys.values() if k})}")
    else:
        print(f"[skip] table not found at {tp}")

    ok = [i for i in dcm if i.header_offset >= avail_start]
    print(f"\nfiles that start inside the downloaded bytes: {len(ok)}")
    if not ok:
        print("nothing readable; download more pieces")
        return
    step = max(1, len(ok) // a.max_files)
    sample = ok[::step][: a.max_files]
    rows, fail = [], 0
    for n, info in enumerate(sample, 1):
        try:
            r = read_header(zf, info)
            r["name"] = info.filename
            r["in_table"] = None if in_table is None else in_table[info.filename]
            rows.append(r)
        except Exception:
            fail += 1
        if n % 100 == 0:
            print(f"  {n}/{len(sample)} read", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    label = a.label or parts[-1].name.replace(" ", "_")
    out = ROOT / "reports" / "eda" / f"xnat_probe_{label}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nheaders read: {len(df)} (failed/cut off at a piece boundary: {fail}); saved {out}")
    if df.empty:
        return
    for col in ("manufacturer", "model", "bits_stored", "view_position", "photometric"):
        print(f"\n{col}:\n{df[col].fillna('<missing>').value_counts().to_string()}")
    print("\nstudy_date present:", int(df['study_date'].notna().sum()),
          "| patient_age present:", int(df['patient_age'].notna().sum()),
          "| patient_sex present:", int(df['patient_sex'].notna().sum()))
    print("study_date range (sample):", df["study_date"].dropna().min(), "to", df["study_date"].dropna().max())
    if in_table is not None:
        print("\nmanufacturer x in_table:")
        print(pd.crosstab(df["manufacturer"].fillna("<missing>"), df["in_table"]).to_string())
    print("\nRead the manufacturer counts: they tell how many GE vs Agfa negatives this archive holds.")


if __name__ == "__main__":
    main()
