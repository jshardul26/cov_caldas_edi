"""
Shared image loader for Cov-Caldas / Stage 1.

THREE PIPELINES (select with the IMAGE_PIPELINE environment variable):

  standard  (DEFAULT, "standard_v2")
      One fixed recipe applied identically to EVERY image, whatever its
      size, bit depth or scanner. Needs no training-set statistics.
        1. bit-depth harmonization (uint8 /255, uint16 /16383)
        1b. auto-crop the empty (black) canvas around the image content, so the
            chest fills the frame whatever the original padding or zoom
        2. crop a fixed 5% margin on every side (removes frame / border cues)
        3. centre-crop to a square (no padding, no stretching)
        4. per-image robust rescale (0.5-99.5 percentile -> 0-1)
        5. resize to 224x224 (float, anti-aliased) and quantize to 256 levels
        6. histogram equalization (same gray-level distribution for all)
        7. return 3-channel PIL image

  masked    ("standard_v2 + lung mask")
      Same as standard, but only the LUNG region is kept: a pretrained chest
      X-ray segmentation model (torchxrayvision PSPNet, ChestX-Det) finds both
      lungs, the image is cropped to the lungs' bounding box, everything
      outside the lung mask is set to black, and the robust rescale and
      histogram equalization use lung pixels only. This removes borders,
      body outline, shoulders, spine and framing. Masks are cached in
      data/processed/lung_masks_v2/ (derived files; raw images are untouched).
      Needs:  pip install torchxrayvision
      PowerShell:   $env:IMAGE_PIPELINE = "masked"

  legacy
      The previous pipeline (bit-depth harmonization + frozen training-set
      percentile normalization). Use it to reproduce earlier results or to
      load checkpoints trained before the standard pipeline existed.

      PowerShell:   $env:IMAGE_PIPELINE = "legacy"

Raw images are never modified. The public API (load_normalized_image,
load_and_set_norm_stats, set/get_normalization_stats,
_compute_normalization_stats) is unchanged, so no other script needs editing.
"""

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

PIPELINE = os.environ.get("IMAGE_PIPELINE", "standard").strip().lower()
if PIPELINE not in ("standard", "masked", "legacy"):
    raise ValueError("IMAGE_PIPELINE must be 'standard', 'masked' or 'legacy'")

STANDARD_VERSION = "standard_v2"
OUT_SIZE = 224
CROP_FRAC = 0.05
PCT_LO, PCT_HI = 0.5, 99.5
AUTOCROP_THR = 0.03             # pixel value (0-1) that counts as image content
AUTOCROP_MIN_FRAC = 0.02        # a row/column needs this fraction of content pixels
MAX_LUNG_FRAC = 0.65            # a "lung" mask larger than this of the crop is implausible
MIN_SIDE_FRAC = 0.02            # each image half must hold this much lung (both lungs found)

MASKED_VERSION = "standard_v2_lungmask"
MASK_SIZE = 512                 # segmentation resolution
MIN_LUNG_FRAC = 0.05            # below this the mask is treated as a failure
MASK_DILATE = 9                 # px, small safety margin around the lungs
BBOX_MARGIN = 8                 # px around the lung bounding box
MASK_DIR = Path(os.environ.get(
    "LUNG_MASK_DIR",
    Path(__file__).resolve().parents[2] / "data" / "processed" / "lung_masks_v2"))

_NORM_STATS = None
_SEG = None                     # lazily loaded segmentation model
FALLBACKS = []                  # image stems where the lung mask failed


# --------------------------------------------------------------------------
# common loading
# --------------------------------------------------------------------------
def _to_common_scale(path):
    """
    Load an image and convert its native intensity representation to [0, 1].

    uint8:  native range = 0..255
    uint16: Cov-Caldas images use a 14-bit range stored in uint16 (0..16383)
    """
    with Image.open(path) as img:
        arr = np.asarray(img)

    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)

    original_dtype = arr.dtype
    arr = arr.astype(np.float32)

    if original_dtype == np.uint8:
        arr /= 255.0
    elif original_dtype == np.uint16:
        arr /= 16383.0
    else:
        raise ValueError(
            f"Unsupported image dtype {original_dtype} for {path}. "
            "Expected uint8 or uint16."
        )

    return np.clip(arr, 0.0, 1.0)


# --------------------------------------------------------------------------
# STANDARD pipeline
# --------------------------------------------------------------------------
def _autocrop_content(arr):
    """
    Crop away empty (black) canvas around the image content. A row/column is
    kept when at least AUTOCROP_MIN_FRAC of its pixels exceed AUTOCROP_THR.
    Images without padding are returned unchanged.
    """
    h, w = arr.shape
    content = arr > AUTOCROP_THR
    rows = np.where(content.mean(axis=1) >= AUTOCROP_MIN_FRAC)[0]
    cols = np.where(content.mean(axis=0) >= AUTOCROP_MIN_FRAC)[0]
    if len(rows) < 0.1 * h or len(cols) < 0.1 * w:   # nothing sensible found
        return arr
    return arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _margin_and_square(arr):
    """Auto-crop empty canvas, fixed margin crop, then centre-crop to a square."""
    arr = _autocrop_content(arr)
    h, w = arr.shape
    m = int(round(CROP_FRAC * min(h, w)))
    if h - 2 * m > 8 and w - 2 * m > 8:
        arr = arr[m:h - m, m:w - m]
    h, w = arr.shape
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    return arr[top:top + s, left:left + s]


def _robust_rescale(arr, values=None):
    """Per-image 0.5-99.5 percentile rescale to 0-1 (flat image stays flat)."""
    src = arr[::4, ::4] if values is None else values
    lo, hi = np.percentile(src, [PCT_LO, PCT_HI])
    if hi <= lo:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _resize_float(arr, size):
    """Anti-aliased float resize to size x size, clipped to 0-1."""
    img = Image.fromarray(arr.astype(np.float32), mode="F").resize(
        (size, size), Image.BICUBIC)
    return np.clip(np.asarray(img), 0.0, 1.0)


def standardize_image(path):
    """Apply the fixed standard_v2 recipe. Returns a 224x224 RGB PIL image."""
    arr = _margin_and_square(_to_common_scale(path))       # steps 2-3
    arr = _robust_rescale(arr)                              # step 4
    small = _resize_float(arr, OUT_SIZE)                    # step 5
    img8 = Image.fromarray((small * 255.0 + 0.5).astype(np.uint8), mode="L")
    img8 = ImageOps.equalize(img8)                          # step 6
    return img8.convert("RGB")


# --------------------------------------------------------------------------
# MASKED pipeline (standard_v2 restricted to the lungs)
# --------------------------------------------------------------------------
def _prepare_512(path):
    """standard_v2 steps 1-4 at 512x512 (the segmentation model's input)."""
    arr = _robust_rescale(_margin_and_square(_to_common_scale(path)))
    return _resize_float(arr, MASK_SIZE)


def _predict_lung_prob(base512):
    """
    base512: float32 [0,1], 512x512.  Returns a float32 512x512 map = the
    larger of the Left Lung (index 4) and Right Lung (index 5) probabilities
    of the torchxrayvision ChestX-Det PSPNet (sigmoid of the logits).
    """
    global _SEG
    import torch
    if _SEG is None:
        import torchxrayvision as xrv
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _SEG = (xrv.baseline_models.chestx_det.PSPNet().to(dev).eval(), dev)
    model, dev = _SEG
    x = torch.from_numpy(((base512 * 2.0 - 1.0) * 1024.0).astype(np.float32))
    x = x[None, None].to(dev)                    # model expects [-1024, 1024]
    with torch.no_grad():
        y = model(x)                             # [1, 14, 512, 512] logits
    p = torch.sigmoid(y[0, [4, 5]]).cpu().numpy()
    return p.max(axis=0).astype(np.float32)


def _predict_lung_mask(base512):
    """Bool lung mask: union of both lungs, probability > 0.5."""
    return _predict_lung_prob(base512) > 0.5


def _equalize_float(b):
    img = Image.fromarray((np.clip(b, 0, 1) * 255).astype(np.uint8))
    return np.asarray(ImageOps.equalize(img), dtype=np.float32) / 255.0


# Input variants tried, in this fixed order, until one gives a plausible mask.
# The rule looks only at the image, never at the label.
MASK_VARIANTS = (
    ("baseline", lambda b: b),
    ("equalized", _equalize_float),
    ("inverted", lambda b: 1.0 - b),
    ("inverted+equalized", lambda b: _equalize_float(1.0 - b)),
)


def _plausible(mask):
    """Lung area in a sensible range AND lung found in both image halves."""
    frac = mask.mean()
    if not (MIN_LUNG_FRAC <= frac <= MAX_LUNG_FRAC):
        return False
    half = MASK_SIZE // 2
    return (mask[:, :half].mean() >= MIN_SIDE_FRAC and
            mask[:, half:].mean() >= MIN_SIDE_FRAC)


def get_lung_mask_ex(path, base512=None):
    """
    Cached lung mask (bool, 512x512) plus the variant that produced it:
    one of MASK_VARIANTS' names, "cached", or "failed" (empty mask).
    """
    cache = MASK_DIR / (Path(path).stem + ".png")
    if cache.exists():
        return np.asarray(Image.open(cache)) > 127, "cached"
    if base512 is None:
        base512 = _prepare_512(path)
    mask, used = np.zeros((MASK_SIZE, MASK_SIZE), bool), "failed"
    for name, fn in MASK_VARIANTS:
        cand = _predict_lung_mask(fn(base512).astype(np.float32))
        if _plausible(cand):
            mask, used = cand, name
            break
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(cache)
    return mask, used


def get_lung_mask(path, base512=None):
    """Cached lung mask (bool, 512x512) for one image."""
    return get_lung_mask_ex(path, base512)[0]


def standardize_masked(path):
    """standard_v2 applied to the lungs only. Returns 224x224 RGB PIL image."""
    base = _prepare_512(path)
    mask = get_lung_mask(path, base)

    if mask.mean() < MIN_LUNG_FRAC:              # segmentation failed
        FALLBACKS.append(Path(path).stem)
        return standardize_image(path)

    m_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    mask = np.asarray(m_img.filter(ImageFilter.MaxFilter(MASK_DILATE))) > 127

    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - BBOX_MARGIN), min(MASK_SIZE, ys.max() + 1 + BBOX_MARGIN)
    x0, x1 = max(0, xs.min() - BBOX_MARGIN), min(MASK_SIZE, xs.max() + 1 + BBOX_MARGIN)
    crop, m = base[y0:y1, x0:x1], mask[y0:y1, x0:x1]

    crop = _robust_rescale(crop, values=crop[m])   # lung pixels only
    crop = crop * m                                # outside lungs = black

    side = max(crop.shape)                         # pad to square with black
    sq = np.zeros((side, side), np.float32)
    sm = np.zeros((side, side), bool)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    sq[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    sm[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = m

    small = _resize_float(sq, OUT_SIZE)
    msmall = Image.fromarray((sm * 255).astype(np.uint8), mode="L").resize(
        (OUT_SIZE, OUT_SIZE), Image.NEAREST)
    img8 = Image.fromarray((small * 255.0 + 0.5).astype(np.uint8), mode="L")
    img8 = ImageOps.equalize(img8, mask=msmall)
    out = np.where(np.asarray(msmall) > 127, np.asarray(img8), 0).astype(np.uint8)
    return Image.fromarray(out, mode="L").convert("RGB")


# --------------------------------------------------------------------------
# LEGACY pipeline (frozen training-set percentile normalization)
# --------------------------------------------------------------------------
def _compute_normalization_stats(train_df):
    """
    Legacy: compute (lo, hi) = 1st / 99th percentile of TRAINING images only,
    after native bit-depth harmonization.
    """
    all_pixels = []
    print("Computing normalization statistics from training images "
          "after bit-depth harmonization...")

    for i, path in enumerate(train_df["image_path"].values, 1):
        arr = _to_common_scale(path)
        all_pixels.append(arr[::4, ::4].ravel())
        if i % 500 == 0:
            print(f"  {i}/{len(train_df)}", flush=True)

    all_pixels = np.concatenate(all_pixels)
    lo = float(np.percentile(all_pixels, 1))
    hi = float(np.percentile(all_pixels, 99))
    print(f"Harmonized normalization range: [{lo:.6f}, {hi:.6f}]")
    return lo, hi


def load_legacy_normalized_image(path, stats):
    """Legacy loader with explicit (lo, hi) stats."""
    lo, hi = stats
    arr = _to_common_scale(path)
    if hi <= lo:
        hi = lo + 1e-6
    arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    arr = (arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


# --------------------------------------------------------------------------
# public API (unchanged signatures)
# --------------------------------------------------------------------------
def set_normalization_stats(lo, hi):
    """Freeze normalization statistics (only used by the legacy pipeline)."""
    global _NORM_STATS
    _NORM_STATS = (float(lo), float(hi))


def get_normalization_stats():
    """
    Return frozen statistics. Marker values identify the pipeline used for a
    checkpoint: (0.0, 1.0) = standard_v2, (0.0, 2.0) = standard_v2 + lung mask.
    """
    return _NORM_STATS


def load_normalized_image(path):
    """Load an image with the active pipeline; returns an RGB PIL image."""
    if PIPELINE == "standard":
        return standardize_image(path)
    if PIPELINE == "masked":
        return standardize_masked(path)

    if _NORM_STATS is None:
        raise RuntimeError(
            "Normalization statistics not set. "
            "Call load_and_set_norm_stats(train_df) first."
        )
    return load_legacy_normalized_image(path, _NORM_STATS)


def load_and_set_norm_stats(train_df):
    """
    Standard / masked pipeline: nothing to compute (marker stats only, instant).
    Legacy pipeline: compute and freeze stats from TRAINING DATA ONLY.
    """
    if PIPELINE == "standard":
        print(f"Image pipeline: {STANDARD_VERSION} "
              "(fixed recipe, no training-set statistics needed)")
        set_normalization_stats(0.0, 1.0)
        return
    if PIPELINE == "masked":
        print(f"Image pipeline: {MASKED_VERSION} (lung-only; masks cached in {MASK_DIR})")
        set_normalization_stats(0.0, 2.0)
        return
    lo, hi = _compute_normalization_stats(train_df)
    set_normalization_stats(lo, hi)
