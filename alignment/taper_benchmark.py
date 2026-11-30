#!/usr/bin/env python3
"""TAPER-HE registration benchmark: cohort, metrics, comparators, statistics.

One file replaces registration_benchmark.py, benchmark_structural_metrics.py and
registration_benchmark.ipynb.  It covers both panels (43ch, 60ch), all four arms
(taper_he, palom, deeperhistreg, valis), and writes exactly one results table.

Metric families
---------------
conventional_metrics
    Tissue dice, mask coverage, masked mutual information and Pearson r, all on a
    bounded thumbnail.  These are the measures a reader expects and they are
    reported precisely because they do NOT separate these methods: dice is
    invariant to rearrangement inside the tissue silhouette and pooled
    correlation survives locally plausible but globally misplaced blocks.
    One scorer is used for every arm so the comparison is symmetric.  Note that
    this is deliberately NOT the production QC path (he_codex_qc.evaluate_one),
    which only ever ran on TAPER and cannot score a comparator.

seam_metrics
    Grid-agnostic evidence for axis-aligned periodic steps, at full resolution.
    Row and column gradient profiles are detrended and reduced to outlier
    positions; the score asks whether those positions fall on a common lattice
    more often than chance.  The winning period is an output, not an input, so
    the detector recovers a blockwise method's block size instead of assuming it.

Two metric families were tried and dropped, recorded here so they are not rebuilt:
a periodogram of the raw gradient profile (tissue density dominates the spectrum)
and a per-tubule local offset with neighbour roughness (a clean null -- PALOM was
marginally the lowest, because a blockwise method aligns each block well locally
and pays only at the joins; local accuracy separates these methods no better than
global accuracy does).

Storage
-------
Comparator outputs and results live on lab_data, not on local NVMe.  Production
TAPER outputs stay where the downstream patch/train pipelines expect them and are
never written by this file.

Usage
-----
    python taper_benchmark.py --list
    python taper_benchmark.py --score --panel 43ch --workers 10
    python taper_benchmark.py --stats
    python taper_benchmark.py --plot
    python taper_benchmark.py --run valis --panel 43ch --regions 012523S1_Area1
"""

from __future__ import annotations

import argparse
import os
import importlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# --- storage -----------------------------------------------------------------
# Everything this file produces lives on lab_data.  Local NVMe holds only the
# source imagery and the production TAPER outputs, which are read, never written.
LAB_ROOT = Path("/home/arunavanag/lab_data/Users/AN/taper_benchmark")
RESULTS = LAB_ROOT / "results/metrics.parquet"

DATA_43 = Path("/media/arunavanag/data1/Lupus_Nephritis_43ch")
DATA_60 = Path("/media/arunavanag/data2/Lupus_Nephritis_60ch")
PATIENT_TABLE = Path("/home/arunavanag/AN/patient_data/lupus_patient.csv")

PANELS = {
    "43ch": {
        "data_root": DATA_43,
        "taper_dir": DATA_43 / "HE_images_normalized_aligned",
        # Every arm consumes the SAME normalized H&E that TAPER was given.
        # Comparators originally ran on raw DATA_43/HE_images, which confounded
        # the intensity metrics (Pearson r, mutual information) with a
        # preprocessing difference; those outputs were regenerated.
        # Read-only shared location: never write here.
        "raw_he_dir": Path("/home/arunavanag/lab_data/Lupus_Nephritis_43ch/HE_images_normalized"),
        "core": "register_he_to_codex_43",
    },
    "60ch": {
        "data_root": DATA_60,
        "taper_dir": DATA_60 / "HE_images_normalized_aligned",
        # The local raw H&E dir holds only 56 of 117 regions; the shared
        # normalized copy covers the whole cohort.  Read-only: never write here.
        "raw_he_dir": Path("/home/arunavanag/lab_data/Lupus_Nephritis_60ch/HE_images_normalized"),
        "core": "register_he_to_codex_60",
    },
}

# Comparator environments live outside the repo; a conda env inside a git tree is
# one `git add -A` away from disaster.
PALOM_VERSION = "2023.9.2"
PALOM_PYTHON = Path("/home/arunavanag/envs/palom2023/bin/python")
VALIS_PYTHON = Path("/home/arunavanag/envs/valis/bin/python")

# The TAPER arm under evaluation: the frozen production pipeline by default, or the
# development successor (taper_v2.py) with TAPER_ARM=taper_v2.  The comparator set and
# every pairwise statistic stay four-armed either way.
TAPER_ARM = os.environ.get("TAPER_ARM", "taper_he")
METHODS = (TAPER_ARM, "palom", "deeperhistreg", "valis")
ALL_ARMS = ("taper_he", "taper_v2", "palom", "deeperhistreg", "valis")
COMPARATORS = ("palom", "deeperhistreg", "valis")

# --- seam detector -----------------------------------------------------------
MIN_PERIOD = 128
MAX_PERIOD = 2048
DETREND_WINDOW = 129
SPIKE_Z = 6.0
GRID_TOLERANCE = 3
WHITE_LEVEL = 230
MIN_TISSUE_FRACTION = 0.02

CODEX_UM_PER_PIXEL = 0.1507
HE_NATIVE_UM_PER_PIXEL = 0.13

# --- sparse marker metrics ---------------------------------------------------
# DAPI and the multi-marker composite cover most of the tissue, so an overlap
# statistic against either measures the tissue silhouette rather than the
# registration -- which is why every arm ties on soft_dice.  A single sparse
# epithelial marker has a much larger dynamic range: a randomly placed image
# scores the marker-positive fraction, a correctly placed one scores well above
# it.  CD10 marks proximal tubule, MUC1 distal, so the two are spatially
# complementary and neither is dense.
METRIC_MARKERS = ("CD10", "MUC1")
# Fixed-side gate: computed from the CODEX image alone, so it can never depend
# on which arm produced the moving image.  Outside this band Otsu is not
# separating signal from background and the enrichment ratio is meaningless.
MARKER_MIN_FRAC = 0.01
MARKER_MAX_FRAC = 0.60
# Fixed physical scale for the marker metric, so a tubule is the same size in
# every region.  At 1.0 um/px a 37 um tubule spans ~37 px, enough to separate
# an epithelial wall from its lumen; the largest 43ch canvas becomes ~4900 px
# wide, which is still a cheap read.
MARKER_UM_PER_PIXEL = 1.0

# --- marker-to-lumen offset --------------------------------------------------
# Measured finer than the enrichment metric: the displacements visible by eye
# are a few microns, and 1.0 um/px cannot resolve them.
OFFSET_UM_PER_PIXEL = 0.5
OFFSET_PATCH_UM = 48.0          # ~1.3 tubule diameters, so a patch holds wall + lumen
OFFSET_MAX_UM = 20.0            # beyond this the match is not a local displacement
OFFSET_MIN_MARKER_FRAC = 0.02   # fixed-side gate: patch must contain marker ridge
OFFSET_MAX_MARKER_FRAC = 0.50   # ...but not be saturated by it
OFFSET_LARGE_UM = 10.0          # threshold for the "visibly misplaced" fraction
# Holes in the H&E tissue mask smaller than this are gaps between cells, not
# lumens.  Measured on one region: 20084 holes, median equivalent diameter
# 0.8 um, and only 2.6% reach 10 um -- but those 2.6% hold 82% of the hole
# area.  Without this filter the metric phase-correlates against a field of
# 20000 specks and cannot detect a 20 um displacement.
OFFSET_MIN_LUMEN_UM = 10.0


def region_id(sample: str, area: str) -> str:
    return f"{sample}_{area}"


def _core(panel: str):
    """Import the registration core for a panel (used for input discovery only)."""
    return importlib.import_module(PANELS[panel]["core"])


def method_dir(panel: str, method: str) -> Path:
    if method == "taper_he":
        return PANELS[panel]["taper_dir"]
    if method == "taper_v2":
        # development successor (taper_v2.py); outputs live in the benchmark tree
        return LAB_ROOT / panel / "taper_v2"
    name = f"palom_{PALOM_VERSION}" if method == "palom" else method
    return LAB_ROOT / panel / name


def output_path(panel: str, method: str, region: str) -> Path | None:
    path = method_dir(panel, method) / f"{region}.tif"
    return path if path.exists() else None


def patient_map() -> pd.DataFrame:
    """Region to patient, from the only correct mapping.

    The old benchmark ledger's `patient_id` column holds the SLIDE id and agrees
    with the true patient in 0 of 71 rows.  Six slides carry two patients, so
    grouping on slide merges two people into one analysis unit.
    """
    table = pd.read_csv(PATIENT_TABLE, dtype=str)
    table["region_id"] = table["slip_id"] + "_" + table["slip_area"]
    table = table[["region_id", "patient_id", "slip_id", "type"]].rename(
        columns={"slip_id": "slide_id"}
    )
    table = table.drop_duplicates(["region_id", "patient_id"])
    ambiguous = table.groupby("region_id").patient_id.nunique()
    table["patient_ambiguous"] = table.region_id.map(ambiguous > 1)
    return table.drop_duplicates("region_id")


def cohort(panel: str) -> pd.DataFrame:
    """Regions that have a TAPER output, joined to patient identity."""
    stems = sorted(p.stem for p in PANELS[panel]["taper_dir"].glob("*.tif"))
    frame = pd.DataFrame({"region_id": stems, "panel": panel})
    frame = frame.merge(patient_map(), on="region_id", how="left")
    frame["sample"] = frame.region_id.str.rsplit("_", n=1).str[0]
    frame["area"] = frame.region_id.str.rsplit("_", n=1).str[1]
    return frame.sort_values("region_id").reset_index(drop=True)


def available_cases(panel: str, methods: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    base = cohort(panel)
    for row in base.itertuples(index=False):
        for method in methods:
            path = output_path(panel, method, row.region_id)
            if path is None:
                continue
            rows.append(
                {
                    "panel": panel,
                    "region_id": row.region_id,
                    "sample": row.sample,
                    "area": row.area,
                    "method": method,
                    "output_path": str(path),
                    "patient_id": row.patient_id,
                    "slide_id": row.slide_id,
                    "type": row.type,
                    "patient_ambiguous": row.patient_ambiguous,
                }
            )
    return pd.DataFrame(rows)


_PAIRS_CACHE: dict[str, dict] = {}


def _pairs(panel: str) -> dict[str, tuple]:
    """Region to (sample, area, he, dapi, tissue_mask, markers).

    Both registration cores expose find_pairs with the same contract, so input
    discovery is one code path.  The 60ch core has no find_codex_dapi, which is
    why this must not reach for panel-specific helpers.
    """
    if panel not in _PAIRS_CACHE:
        core = _core(panel)
        found = core.find_pairs(
            core.DEFAULT_DAPI_DIR,
            core.DEFAULT_CODEX_DIR,
            PANELS[panel]["raw_he_dir"],
            core.DEFAULT_TISSUE_MASK_DIR,
        )
        _PAIRS_CACHE[panel] = {region_id(p[0], p[1]): p for p in found}
    return _PAIRS_CACHE[panel]


def fixed_inputs(panel: str, region: str) -> tuple[Path, Path]:
    """CODEX DAPI and tissue mask for a region."""
    pair = _pairs(panel).get(region)
    if pair is None:
        raise FileNotFoundError(f"fixed inputs missing for {panel} {region}")
    return Path(pair[3]), Path(pair[4])


def marker_inputs(panel: str, region: str) -> dict[str, Path]:
    """Single-channel CODEX marker images for a region.

    Resolved by name through find_codex_channel rather than read out of
    find_pairs' marker dict, because that dict is filtered by each core's own
    CODEX_MARKERS list: 43ch carries CD10 and MUC1, 60ch carries only Claudin1
    and CD298.  Looking the channel up directly keeps the metric independent of
    what a given registration core happened to need.  A marker the panel does
    not have is simply absent, and scores as NaN rather than failing the case.
    """
    pair = _pairs(panel).get(region)
    if pair is None:
        raise FileNotFoundError(f"fixed inputs missing for {panel} {region}")
    core = _core(panel)
    codex_sa_dir = core.DEFAULT_CODEX_DIR / pair[0] / pair[1]
    found: dict[str, Path] = {}
    for marker in METRIC_MARKERS:
        path = core.find_codex_channel(codex_sa_dir, marker)
        if path is not None:
            found[marker] = Path(path)
    return found


# ---------------------------------------------------------------------------
# Image IO helpers
# ---------------------------------------------------------------------------

def _thumbnail(image: np.ndarray, max_side: int = 2000) -> tuple[np.ndarray, float]:
    factor = max(1.0, max(image.shape[:2]) / float(max_side))
    if factor == 1.0:
        return image, factor
    thumb = cv2.resize(
        image,
        None,
        fx=1.0 / factor,
        fy=1.0 / factor,
        interpolation=cv2.INTER_AREA,
    )
    return thumb, factor


def _to_u8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(arr[finite], [1.0, 99.5])
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip(np.round((arr - lo) * (255.0 / (hi - lo))), 0, 255).astype(np.uint8)



def _load_he_rgb_light(path: Path) -> np.ndarray:
    image = np.asarray(tifffile.imread(path))
    image = np.squeeze(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    elif image.ndim == 3 and image.shape[0] in (3, 4) and image.shape[-1] not in (3, 4):
        image = np.moveaxis(image, 0, -1)
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"Unsupported H&E shape {image.shape}: {path}")
    image = image[..., :3]
    if image.dtype != np.uint8:
        image = np.stack([_to_u8(image[..., channel]) for channel in range(3)], axis=-1)
    return image


def _load_single_channel_light(path: Path) -> np.ndarray:
    image = np.squeeze(np.asarray(tifffile.imread(path)))
    if image.ndim == 3:
        image = image[..., 0] if image.shape[-1] in (3, 4) else image[0]
    if image.ndim != 2:
        raise ValueError(f"Unsupported single-channel shape {image.shape}: {path}")
    return image



def _vips_thumbnail(path: Path, max_side: int = 1536) -> np.ndarray:
    """Read a bounded-memory thumbnail from a large TIFF."""
    import pyvips

    image = pyvips.Image.thumbnail(
        str(path), max_side, height=max_side, size="down", auto_rotate=False
    )
    if image.bands > 3:
        image = image.extract_band(0, n=3)
    dtype = {
        "uchar": np.uint8, "char": np.int8,
        "ushort": np.uint16, "short": np.int16,
        "uint": np.uint32, "int": np.int32,
        "float": np.float32, "double": np.float64,
    }[image.format]
    array = np.frombuffer(image.write_to_memory(), dtype=dtype).copy()
    return array.reshape(image.height, image.width, image.bands)


def _vips_at_scale(path: Path, um_per_pixel: float) -> np.ndarray:
    """Read a large TIFF resampled to a fixed physical scale.

    _vips_thumbnail caps the long side, so its downscale factor tracks canvas
    size: across the 43ch cohort it ranges 4.8x to 54.3x, which scores large
    regions at a coarser resolution than small ones.  That is tolerable for a
    silhouette measure but fatal for a marker metric, because CD10 and MUC1 are
    apical membrane markers: at 1536 px a 37 um tubule spans 4-12 px and the
    wall, the brush border and the unstained lumen smear into one blob.
    Fixing um/px instead keeps a tubule the same size in every region.
    """
    import pyvips

    header = pyvips.Image.new_from_file(str(path), access="sequential")
    scale = CODEX_UM_PER_PIXEL / um_per_pixel
    width = max(1, int(round(header.width * scale)))
    height = max(1, int(round(header.height * scale)))
    image = pyvips.Image.thumbnail(
        str(path), width, height=height, size="force", auto_rotate=False
    )
    if image.bands > 3:
        image = image.extract_band(0, n=3)
    dtype = {
        "uchar": np.uint8, "char": np.int8,
        "ushort": np.uint16, "short": np.int16,
        "uint": np.uint32, "int": np.int32,
        "float": np.float32, "double": np.float64,
    }[image.format]
    array = np.frombuffer(image.write_to_memory(), dtype=dtype).copy()
    return array.reshape(image.height, image.width, image.bands)


def _normalize_u8(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros(values.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((values.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def _as_rgb_u8(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        array = array[..., None]
    if array.shape[2] == 1:
        gray = _normalize_u8(array[..., 0])
        return np.repeat(gray[..., None], 3, axis=2)
    rgb = array[..., :3]
    if rgb.dtype != np.uint8:
        rgb = _normalize_u8(rgb)
    return rgb



# ---------------------------------------------------------------------------
# Conventional metrics: the measures that do NOT separate these methods
# ---------------------------------------------------------------------------

def _mutual_information(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(a) & np.isfinite(b)
    if int(valid.sum()) < 100:
        return float("nan")
    av = np.clip(a[valid], 0, 1)
    bv = np.clip(b[valid], 0, 1)
    hist, _, _ = np.histogram2d(av, bv, bins=32, range=((0, 1), (0, 1)))
    total = hist.sum()
    if total <= 0:
        return float("nan")
    joint = hist / total
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    expected = pa @ pb
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log(joint[nz] / expected[nz])))



def _moving_tissue_mask(rgb: np.ndarray) -> np.ndarray:
    """Tissue mask of a registered H&E thumbnail.

    Shared by conventional_metrics and marker_metrics so the two families
    evaluate over provably the same pixels; two copies of this rule would
    silently diverge the moment one is tuned.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[..., 1]
    value = hsv[..., 2]
    moving_mask = (value > 24) & (value < 248) & ((saturation > 16) | (value < 215))
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(
        moving_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel
    ).astype(bool)


def conventional_metrics(output_path: Path, dapi_path: Path, mask_path: Path) -> dict:
    import pyvips

    header = pyvips.Image.new_from_file(str(output_path), access="sequential")
    full_shape = (header.height, header.width)
    rgb = _as_rgb_u8(_vips_thumbnail(output_path))
    height, width = rgb.shape[:2]
    dapi = _vips_thumbnail(dapi_path)
    fixed = _vips_thumbnail(mask_path)
    dapi = cv2.resize(dapi[..., 0], (width, height), interpolation=cv2.INTER_AREA)
    fixed = cv2.resize(fixed[..., 0], (width, height), interpolation=cv2.INTER_NEAREST)
    fixed_mask = fixed > 0

    moving_mask = _moving_tissue_mask(rgb)

    intersection = int((fixed_mask & moving_mask).sum())
    fixed_sum = int(fixed_mask.sum())
    moving_sum = int(moving_mask.sum())
    dice = 2.0 * intersection / max(fixed_sum + moving_sum, 1)
    coverage = intersection / max(fixed_sum, 1)

    dapi_float = _normalize_u8(dapi).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    nuclear = 1.0 - cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    eval_mask = fixed_mask & moving_mask
    mi = _mutual_information(dapi_float, nuclear, eval_mask)
    if int(eval_mask.sum()) >= 100:
        corr = float(np.corrcoef(dapi_float[eval_mask], nuclear[eval_mask])[0, 1])
    else:
        corr = float("nan")
    return {
        "soft_dice": dice,
        "mask_coverage": coverage,
        "masked_mi": mi,
        "corr": corr,
        "moving_mask_frac": moving_sum / moving_mask.size,
        "fixed_mask_frac": fixed_sum / fixed_mask.size,
        "metric_thumbnail_height": height,
        "metric_thumbnail_width": width,
        "metric_version": "conventional_v3",
    }


def _offset_columns(marker: str) -> tuple[str, ...]:
    key = marker.lower()
    return (
        f"{key}_offset_um",
        f"{key}_offset_p90_um",
        f"{key}_offset_frac_large",
        f"{key}_offset_n",
    )


def marker_offset_metrics(output_path: Path, marker_paths: dict, mask_path: Path,
                          shift_um: float = 0.0) -> dict:
    """Local displacement between a CODEX marker ridge and the H&E lumen edge.

    CD10 and MUC1 sit on the apical epithelial surface, which in H&E is exactly
    where the pale lumen meets stained epithelium.  Both signals therefore have
    a ridge at the same physical place, so the offset between them is the local
    registration error and needs no lumen segmentation: phase correlation of a
    marker patch against the H&E stain-gradient patch returns it directly, in
    microns, with subpixel precision.

    NEGATIVE RESULT, 2026-09-01.  This does not work and is not called during
    scoring.  Its shift control -- displace the H&E by a known amount and see
    whether the metric reports it back -- was run three times:

        pairing                          0 um   ->  20 um injected
        marker vs stain gradient         10.5       10.6   (flat)
        marker vs all tissue-mask holes  11.2       12.2   (flat)
        marker vs holes >= 10 um         12.9       14.3   (gain 0.07)

    Baseline on a well-aligned output should read 1-3 um, not 11-13.  The cause
    is the aperture problem: a 48 um patch holds a short arc of tubule wall, and
    phase correlation constrains displacement only perpendicular to that arc,
    so sliding along it is unconstrained and dominates the magnitude.  The
    baseline is about a quarter of the patch size, which is what unconstrained
    sliding produces.  Measuring |displacement| was therefore the wrong
    quantity; a signed distance along the wall normal would respect the
    geometry, and is unbuilt.  Do not re-run this expecting a different answer.

    An earlier attempt at a per-tubule offset was a documented null.  It
    correlated a synthetic ring, built from the lumen-filled tubule instance
    masks, against H&E darkness -- a positive-only template whose maximiser is
    simply the densest tissue nearby.  Two things differ here.  The template is
    the measured marker channel rather than a guess at where the wall is, and
    phase correlation uses only the cross-power phase, so a patch cannot score
    well merely by being dark.  Patch selection is on marker content in the
    CODEX image alone, so it cannot depend on which arm produced the H&E.
    """
    result: dict[str, float] = {}
    for marker in METRIC_MARKERS:
        for column in _offset_columns(marker):
            result[column] = float("nan")
    if not marker_paths:
        return result

    from scipy.ndimage import binary_fill_holes, label as ndimage_label

    rgb = _as_rgb_u8(_vips_at_scale(output_path, OFFSET_UM_PER_PIXEL))
    if shift_um:
        # Positive control: displace the H&E by a known amount.  A metric that
        # does not recover this cannot be trusted to report that two arms agree,
        # because a blind metric and a genuine tie look identical in the table.
        rgb = np.roll(rgb, int(round(shift_um / OFFSET_UM_PER_PIXEL)), axis=1)
    height, width = rgb.shape[:2]
    fixed = _vips_at_scale(mask_path, OFFSET_UM_PER_PIXEL)
    fixed = cv2.resize(fixed[..., 0], (width, height), interpolation=cv2.INTER_NEAREST)
    he_tissue = _moving_tissue_mask(rgb)
    tissue = (fixed > 0) & he_tissue
    if int(tissue.sum()) < 1000:
        return result

    # The lumen is unstained space enclosed by epithelium, so it is exactly a
    # hole in the H&E tissue mask -- that mask already rejects white pixels.
    # Pairing the marker against the boundary of these holes rather than
    # against the stain gradient is what makes the metric work: at 0.5 um/px
    # every nucleus and cell border is a strong gradient, so a generic edge map
    # is dominated by texture and phase correlation locks onto noise.  Verified
    # by the shift control, which was flat on the gradient pairing.
    lumen = binary_fill_holes(he_tissue) & ~he_tissue
    # Keep only holes big enough to be a lumen rather than an intercellular gap.
    labels, count = ndimage_label(lumen)
    if count:
        min_px = np.pi * (OFFSET_MIN_LUMEN_UM / 2.0) ** 2 / OFFSET_UM_PER_PIXEL ** 2
        sizes = np.bincount(labels.ravel())
        keep = np.zeros(sizes.size, dtype=bool)
        keep[1:] = sizes[1:] >= min_px
        lumen = keep[labels]
    if int(lumen.sum()) < 1000:
        return result
    lumen_f = cv2.GaussianBlur(lumen.astype(np.float32), (0, 0), 2.0)
    gx = cv2.Sobel(lumen_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lumen_f, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(gx, gy)

    patch = int(round(OFFSET_PATCH_UM / OFFSET_UM_PER_PIXEL))
    step = max(1, patch // 2)
    max_shift_px = OFFSET_MAX_UM / OFFSET_UM_PER_PIXEL
    large_px = OFFSET_LARGE_UM / OFFSET_UM_PER_PIXEL
    window = cv2.createHanningWindow((patch, patch), cv2.CV_32F)

    for marker, path in marker_paths.items():
        arr = _vips_at_scale(Path(path), OFFSET_UM_PER_PIXEL)
        arr = cv2.resize(arr[..., 0], (width, height), interpolation=cv2.INTER_AREA)
        arr_u8 = _normalize_u8(arr)
        values = arr_u8[tissue]
        if values.size < 1000 or int(values.max()) == int(values.min()):
            continue
        threshold, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        positive = (tissue & (arr_u8 > threshold)).astype(np.float32)
        marker_float = arr_u8.astype(np.float32) / 255.0

        offsets = []
        for top in range(0, height - patch + 1, step):
            for left in range(0, width - patch + 1, step):
                sl = (slice(top, top + patch), slice(left, left + patch))
                frac = float(positive[sl].mean())
                if not (OFFSET_MIN_MARKER_FRAC <= frac <= OFFSET_MAX_MARKER_FRAC):
                    continue
                a = np.ascontiguousarray(marker_float[sl], dtype=np.float32)
                b = np.ascontiguousarray(edge[sl], dtype=np.float32)
                if a.std() <= 0 or b.std() <= 0:
                    continue
                (dx, dy), _response = cv2.phaseCorrelate(a * window, b * window)
                shift = float(np.hypot(dx, dy))
                # A match beyond the search radius is not a local displacement;
                # counting it as one would let a single wild patch dominate the
                # median, so it is dropped rather than clipped.
                if shift <= max_shift_px:
                    offsets.append(shift)

        if len(offsets) < 20:
            continue
        arr_off = np.asarray(offsets, dtype=np.float64)
        key = marker.lower()
        result[f"{key}_offset_um"] = float(np.median(arr_off)) * OFFSET_UM_PER_PIXEL
        result[f"{key}_offset_p90_um"] = float(np.percentile(arr_off, 90)) * OFFSET_UM_PER_PIXEL
        result[f"{key}_offset_frac_large"] = float((arr_off > large_px).mean())
        result[f"{key}_offset_n"] = float(arr_off.size)
    return result


def _marker_columns(marker: str) -> tuple[str, ...]:
    key = marker.lower()
    return (f"{key}_frac", f"{key}_enrichment", f"{key}_corr", f"{key}_mi")


def marker_metrics(output_path: Path, marker_paths: dict, mask_path: Path) -> dict:
    """Agreement between registered H&E epithelium and a sparse CODEX marker.

    The headline column is enrichment: mean eosin optical density inside the
    marker-positive footprint over mean eosin outside it, within tissue.  Eosin
    is the counterpart because CD10 and MUC1 label tubular epithelium, which is
    eosinophilic; the hematoxylin channel used for the DAPI comparison is the
    wrong signal here.  Enrichment is a ratio, so it is free of any global
    intensity scale, and it needs no H&E segmentation.  A correctly placed
    image lands epithelium on marker-positive pixels and scores above 1; a
    misplaced one tends to 1 regardless of how well its tissue silhouette fits.
    """
    from skimage.color import rgb2hed

    result: dict[str, float] = {}
    for marker in METRIC_MARKERS:
        for column in _marker_columns(marker):
            result[column] = float("nan")
    if not marker_paths:
        return result

    rgb = _as_rgb_u8(_vips_at_scale(output_path, MARKER_UM_PER_PIXEL))
    height, width = rgb.shape[:2]
    fixed = _vips_at_scale(mask_path, MARKER_UM_PER_PIXEL)
    fixed = cv2.resize(fixed[..., 0], (width, height), interpolation=cv2.INTER_NEAREST)
    tissue = (fixed > 0) & _moving_tissue_mask(rgb)
    if int(tissue.sum()) < 100:
        return result
    result["marker_um_per_pixel"] = MARKER_UM_PER_PIXEL
    result["marker_eval_px"] = float(tissue.sum())

    eosin = rgb2hed(np.clip(rgb.astype(np.float32) / 255.0, 1e-6, 1.0))[..., 1]
    eosin = np.asarray(eosin, dtype=np.float32)
    finite = np.isfinite(eosin)
    if not finite.all():
        eosin = np.where(finite, eosin, 0.0)
    lo, hi = float(eosin.min()), float(eosin.max())
    eosin = (eosin - lo) / (hi - lo) if hi > lo else np.zeros_like(eosin)

    for marker, path in marker_paths.items():
        arr = _vips_at_scale(Path(path), MARKER_UM_PER_PIXEL)
        arr = cv2.resize(arr[..., 0], (width, height), interpolation=cv2.INTER_AREA)
        arr_u8 = _normalize_u8(arr)
        values = arr_u8[tissue]
        if values.size < 100 or int(values.max()) == int(values.min()):
            continue
        threshold, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        positive = tissue & (arr_u8 > threshold)
        frac = float(positive.sum()) / float(tissue.sum())
        key = marker.lower()
        result[f"{key}_frac"] = frac
        # Outside the band Otsu split noise, not signal.  Recording frac while
        # leaving the rest NaN keeps the reason for the gap auditable.
        if not (MARKER_MIN_FRAC <= frac <= MARKER_MAX_FRAC):
            continue

        negative = tissue & ~positive
        if int(negative.sum()) < 100:
            continue
        inside = float(eosin[positive].mean())
        outside = float(eosin[negative].mean())
        if outside > 0:
            result[f"{key}_enrichment"] = inside / outside

        marker_float = arr_u8.astype(np.float32) / 255.0
        result[f"{key}_mi"] = _mutual_information(marker_float, eosin, tissue)
        a = marker_float[tissue]
        b = eosin[tissue]
        if a.std() > 0 and b.std() > 0:
            result[f"{key}_corr"] = float(np.corrcoef(a, b)[0, 1])
    return result


# ---------------------------------------------------------------------------
# Seam metrics: full-resolution, period-discovering block-lattice detector
# ---------------------------------------------------------------------------

def _gradient_profiles(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean absolute step across each row boundary and each column boundary.

    Returns the two profiles together with the tissue pixel counts that formed
    them, so profiles resting on very little tissue can be dropped later.
    """
    if image.ndim == 3:
        gray = image.max(axis=2).astype(np.int16)
        tissue = ~np.all(image >= WHITE_LEVEL, axis=2)
    else:
        gray = image.astype(np.int16)
        tissue = image < WHITE_LEVEL

    row_valid = tissue[1:] & tissue[:-1]
    row_count = row_valid.sum(axis=1)
    row_step = np.abs(gray[1:] - gray[:-1])
    row_profile = (row_step * row_valid).sum(axis=1) / np.maximum(row_count, 1)

    col_valid = tissue[:, 1:] & tissue[:, :-1]
    col_count = col_valid.sum(axis=0)
    col_step = np.abs(gray[:, 1:] - gray[:, :-1])
    col_profile = (col_step * col_valid).sum(axis=0) / np.maximum(col_count, 1)

    return (
        row_profile.astype(np.float64),
        row_count.astype(np.float64),
        col_profile.astype(np.float64),
        col_count.astype(np.float64),
    )


def _grid_enrichment(profile: np.ndarray, count: np.ndarray, span: int) -> dict:
    """Do the sharp steps in this profile fall on a regular lattice?

    The profile is detrended against a local median and converted to a robust
    z-score, so the outlier set is the positions carrying a step much sharper
    than their neighbourhood.  For every candidate block size the number of
    outliers sitting on that lattice is compared with the number expected if
    the same outliers were scattered uniformly, as a Poisson deviate.  The
    reported score is the largest such deviate, and the reported period is the
    lattice that produced it.

    Tissue boundaries and staining edges produce outliers too, but they do not
    produce outliers at a constant spacing, so they raise the outlier count
    without raising the enrichment.
    """
    usable = count >= MIN_TISSUE_FRACTION * span
    if usable.sum() < 4 * MAX_PERIOD:
        return {"score": np.nan, "period": np.nan, "n_spikes": 0, "n_on_grid": 0}

    signal = np.where(usable, profile, 0.0)
    residual = signal - median_filter(signal, size=DETREND_WINDOW, mode="nearest")
    residual = np.where(usable, residual, 0.0)

    centre = np.median(residual[usable])
    mad = np.median(np.abs(residual[usable] - centre))
    if mad <= 0:
        return {"score": np.nan, "period": np.nan, "n_spikes": 0, "n_on_grid": 0}

    z = (residual - centre) / (1.4826 * mad)
    spikes = np.flatnonzero((z > SPIKE_Z) & usable)
    if len(spikes) < 4:
        return {"score": np.nan, "period": np.nan, "n_spikes": int(len(spikes)), "n_on_grid": 0}

    width = 2 * GRID_TOLERANCE + 1
    best_score, best_period, best_on = -np.inf, np.nan, 0
    for period in range(MIN_PERIOD, MAX_PERIOD + 1):
        offset = spikes % period
        on_grid = int(np.count_nonzero(np.minimum(offset, period - offset) <= GRID_TOLERANCE))
        if on_grid < 4:
            continue
        expected = len(spikes) * width / period
        score = (on_grid - expected) / np.sqrt(expected)
        # Ties favour the smallest period, so a grid is reported at its
        # fundamental rather than at one of its multiples.
        if score > best_score + 1e-9:
            best_score, best_period, best_on = float(score), float(period), on_grid

    if not np.isfinite(best_score):
        return {"score": np.nan, "period": np.nan, "n_spikes": int(len(spikes)), "n_on_grid": 0}
    return {
        "score": best_score,
        "period": best_period,
        "n_spikes": int(len(spikes)),
        "n_on_grid": int(best_on),
    }


def seam_metrics(path: Path) -> dict:
    """Axis-aligned periodic step artifact score for one registered image."""
    image = tifffile.imread(path)
    height, width = image.shape[:2]
    row_profile, row_count, col_profile, col_count = _gradient_profiles(image)
    del image

    rows = _grid_enrichment(row_profile, row_count, width)
    cols = _grid_enrichment(col_profile, col_count, height)

    # A real block grid is imposed on both axes at once, so the two axes recover
    # the same period.  Anatomy produces an enrichment score of similar size but
    # at unrelated periods, so axis agreement separates the two where the score
    # alone does not.
    period_rows, period_cols = rows["period"], cols["period"]
    if np.isfinite(period_rows) and np.isfinite(period_cols):
        larger = max(period_rows, period_cols)
        agreement = abs(period_rows - period_cols) / larger if larger > 0 else np.nan
        consistent = bool(agreement <= 0.02)
    else:
        agreement, consistent = np.nan, False

    scores = [value for value in (rows["score"], cols["score"]) if np.isfinite(value)]
    return {
        "seam_score": float(max(scores)) if scores else np.nan,
        "seam_period_mismatch": agreement,
        "seam_grid_consistent": consistent,
        "seam_score_rows": rows["score"],
        "seam_score_cols": cols["score"],
        "seam_period_rows": rows["period"],
        "seam_period_cols": cols["period"],
        "seam_spikes_rows": rows["n_spikes"],
        "seam_spikes_cols": cols["n_spikes"],
        "seam_on_grid_rows": rows["n_on_grid"],
        "seam_on_grid_cols": cols["n_on_grid"],
        "canvas_height": int(height),
        "canvas_width": int(width),
    }


# --------------------------------------------------------------------------
# VALIS comparator
# --------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Comparator runners
# ---------------------------------------------------------------------------

def _require_palom_version() -> None:
    """Fail before work starts if PALOM is not the frozen comparator release."""
    try:
        installed = importlib.metadata.version("palom")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"PALOM {PALOM_VERSION} is required. Run this command with {PALOM_PYTHON}."
        ) from exc
    if installed != PALOM_VERSION:
        raise RuntimeError(
            f"PALOM {PALOM_VERSION} is required, but this interpreter has {installed}. "
            f"Use {PALOM_PYTHON}."
        )


def _verify_palom_worker() -> None:
    if not PALOM_PYTHON.exists():
        raise FileNotFoundError(f"Frozen PALOM interpreter is missing: {PALOM_PYTHON}")
    check = subprocess.run(
        [
            str(PALOM_PYTHON), "-c",
            "import importlib.metadata; print(importlib.metadata.version('palom'))",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    installed = check.stdout.strip()
    if installed != PALOM_VERSION:
        raise RuntimeError(
            f"Frozen PALOM worker has {installed}, expected {PALOM_VERSION}: {PALOM_PYTHON}"
        )



def _run_palom_array(row: dict, out_dir: Path) -> Path:
    """PALOM array worker; called only by the frozen 2023.9.2 interpreter."""
    _require_palom_version()
    import dask.array as da
    import palom.align

    he_rgb = _load_he_rgb_light(Path(row["he_path"]))
    # DAPI is PALOM's fixed fluorescence structural channel.  Keeping this
    # adapter to a single channel avoids constructing a large synthetic RGB
    # target before ORB and matches PALOM's channel-to-channel design.
    ref_gray = _to_u8(_load_single_channel_light(Path(row["dapi_path"])))
    moving_gray = he_rgb[..., 1]
    ref_thumb, ref_factor = _thumbnail(ref_gray)
    moving_thumb, moving_factor = _thumbnail(moving_gray)

    ref_da = da.from_array(ref_gray, chunks=(1024, 1024))
    moving_da = da.from_array(moving_gray, chunks=(1024, 1024))
    aligner = palom.align.Aligner(
        ref_da,
        moving_da,
        ref_thumb,
        moving_thumb,
        ref_factor,
        moving_factor,
    )
    aligner.coarse_register_affine(n_keypoints=4000, plot_match_result=False)
    aligner.compute_shifts(mask=True)
    aligner.constrain_shifts()

    moving_rgb_da = da.from_array(
        np.moveaxis(he_rgb, -1, 0), chunks=(1, 1024, 1024)
    )
    warped_chw = palom.align.block_affine_transformed_moving_img(
        ref_da, moving_rgb_da, aligner.block_affine_matrices_da
    ).compute()
    warped = np.moveaxis(warped_chw, 0, -1)
    out_path = out_dir / f"{row['region_id']}.tif"
    tifffile.imwrite(
        out_path,
        warped,
        photometric="rgb",
        compression="deflate",
        tile=(512, 512),
        predictor=True,
    )
    return out_path


def _run_palom(row: dict, out_dir: Path) -> Path:
    """Dispatch PALOM to the frozen 2023.9.2 environment."""
    _verify_palom_worker()
    with tempfile.TemporaryDirectory(prefix="taper_palom_2023_") as tmpdir:
        spec_path = Path(tmpdir) / "worker.json"
        spec_path.write_text(json.dumps({"row": row, "out_dir": str(out_dir)}))
        subprocess.run(
            [str(PALOM_PYTHON), str(Path(__file__).resolve()),
             "--palom-worker-spec", str(spec_path)],
            check=True,
        )
    return out_dir / f"{row['region_id']}.tif"


def _run_deeperhistreg(row: dict, out_dir: Path) -> Path:
    import torch
    import register_he_to_codex_60_deeperhistreg_stiff as dhr

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable; refusing a CPU fallback because benchmark "
            "runtime and reliability must use one fixed device"
        )
    taper = _core("60ch")
    args = SimpleNamespace(
        sample=row["sample"],
        area=row["area"],
        he_dir=taper.DEFAULT_HE_DIR,
        dapi_dir=taper.DEFAULT_DAPI_DIR,
        codex_dir=taper.DEFAULT_CODEX_DIR,
        tissue_mask_dir=taper.DEFAULT_TISSUE_MASK_DIR,
        out_dir=out_dir,
        # Note: under target_mode="dapi" this marker list is ignored and the
        # target is DAPI replicated to three channels.  Matching TAPER's
        # DAPI+Claudin1+CD298 composite was tried (target_mode="structural",
        # markers=["Claudin1","CD298"]) on the reasoning that every method
        # should see the same structural reference.  It made DeeperHistReg
        # *worse* on 11 paired regions -- mean soft dice 0.761 -> 0.678, with
        # one region collapsing 0.928 -> 0.190 -- so the plain nuclear target
        # is kept.  DeeperHistReg is built for RGB histology, and marker
        # texture with no H&E counterpart appears to mislead its matching.
        markers=list(dhr.DEFAULT_MARKERS),
        overwrite=True,
        metrics_json=None,
        device="cuda:0",
        initial_size=2048,
        nonrigid_size=2048,
        nonrigid_alpha=6.0,
        nonrigid_iterations=20,
        nonrigid_used_levels=5,
        image_resample_ratio=0.2,
        target_mode="dapi",
        resize_final_to_dapi=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    # Not TemporaryDirectory: DeeperHistReg leaves a non-empty deeperhistreg_tmp
    # behind, and its removal fails on the CIFS share, which would turn a
    # successful registration into a reported failure.  Cleanup is best effort.
    work = tempfile.mkdtemp(prefix=f".dhr_{row['region_id']}_", dir=out_dir)
    try:
        input_pair = (
            row["sample"],
            row["area"],
            Path(row["he_path"]),
            Path(row["dapi_path"]),
            Path(row["tissue_mask_path"]),
            {name: Path(path) for name, path in row["marker_paths"].items()},
        )
        return Path(dhr.run_alignment(args, Path(work), input_pair=input_pair))
    finally:
        shutil.rmtree(work, ignore_errors=True)



def _valis_worker(spec: dict) -> None:
    """Register one H&E image onto its CODEX DAPI canvas with VALIS.

    Runs inside the VALIS interpreter.  VALIS discovers slides from a directory,
    so the pair is staged into a working directory with the DAPI image named as
    the reference.  Rigid and non-rigid registration are followed by the tiled
    micro-registration pass, which is the stage that makes VALIS a patchwise
    comparator rather than another global one.
    """
    import numpy as np
    import tifffile
    from valis import registration

    work = Path(spec["work_dir"])
    slides = work / "slides"
    if work.exists():
        shutil.rmtree(work)
    slides.mkdir(parents=True)

    # VALIS reads whole slides; stage single-plane copies it can open directly.
    reference = "codex_dapi.tiff"
    moving = "he.tiff"
    dapi = tifffile.imread(spec["dapi_path"])
    if dapi.ndim > 2:
        dapi = dapi[0] if dapi.shape[0] < dapi.shape[-1] else dapi[..., 0]
    tifffile.imwrite(slides / reference, dapi, bigtiff=True)
    del dapi
    tifffile.imwrite(slides / moving, tifffile.imread(spec["he_path"]), bigtiff=True)

    registrar = registration.Valis(
        str(slides),
        str(work / "valis_out"),
        reference_img_f=reference,
        align_to_reference=True,
        imgs_ordered=True,
    )
    registrar.register()
    registrar.register_micro(max_non_rigid_registration_dim_px=spec["micro_dim"])

    slide = registrar.get_slide(moving)
    warped = slide.warp_slide(level=0)
    array = np.ndarray(
        buffer=warped.write_to_memory(),
        dtype=np.uint8,
        shape=[warped.height, warped.width, warped.bands],
    )
    if array.shape[2] > 3:
        array = array[:, :, :3]
    tifffile.imwrite(spec["output_path"], array, bigtiff=True, compression="zlib")
    registration.kill_jvm()


def run_valis(panel: str, region: str, micro_dim: int = 3000) -> Path:
    """Produce the VALIS output for one region, in its own interpreter.

    VALIS 1.2.0 crashes on any CUDA machine (`.detach().numpy()` on GPU tensors
    at ten sites).  The env at VALIS_PYTHON carries a device-transfer patch,
    recorded in that env's PATCH_NOTE.txt.  The GPU is kept rather than forced to
    CPU because runtime is a reported outcome and a CPU run is not comparable.
    """
    row = _row_for(panel, region)
    he_path = Path(row["he_path"])
    dapi_path = Path(row["dapi_path"])

    out_dir = method_dir(panel, "valis")
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{region}.tif"

    work_root = LAB_ROOT / panel / "valis_work"
    work_root.mkdir(parents=True, exist_ok=True)
    spec = {
        "he_path": str(he_path),
        "dapi_path": str(dapi_path),
        "output_path": str(output),
        "work_dir": str(work_root / region),
        "micro_dim": micro_dim,
    }
    spec_path = work_root / f"{region}.json"
    spec_path.write_text(json.dumps(spec))

    subprocess.run(
        [str(VALIS_PYTHON), str(Path(__file__).resolve()),
         "--valis-worker-spec", str(spec_path)],
        check=True,
    )
    shutil.rmtree(Path(spec["work_dir"]), ignore_errors=True)
    spec_path.unlink(missing_ok=True)
    return output


# ---------------------------------------------------------------------------
# Input rows for the comparator runners
# ---------------------------------------------------------------------------


def _row_for(panel: str, region: str) -> dict:
    """Build the input record a comparator runner needs for one region."""
    pair = _pairs(panel).get(region)
    if pair is None:
        raise FileNotFoundError(f"inputs missing for {panel} {region}")
    sample, area, he_path, dapi_path, mask_path, markers = pair
    return {
        "sample": sample,
        "area": area,
        "region_id": region,
        "panel": panel,
        "he_path": str(he_path),
        "dapi_path": str(dapi_path),
        "tissue_mask_path": str(mask_path),
        "marker_paths": {name: str(path) for name, path in markers.items()},
    }


def run_method(panel: str, method: str, region: str) -> Path:
    """Produce one comparator output.  TAPER outputs are never written here."""
    if method in ("taper_he", "taper_v2"):
        raise ValueError("TAPER outputs come from the registration pipelines, not this file")
    out_dir = method_dir(panel, method)
    out_dir.mkdir(parents=True, exist_ok=True)
    if method == "valis":
        return run_valis(panel, region)
    row = _row_for(panel, region)
    if method == "palom":
        return _run_palom(row, out_dir)
    if method == "deeperhistreg":
        return _run_deeperhistreg(row, out_dir)
    raise ValueError(f"unknown method {method}")


# --- residual deformation ----------------------------------------------------
# The morphology-preservation endpoint.  Every other metric compares a
# registered output against the FIXED CODEX image, so it can only ask "is the
# tissue in the right place".  This one compares an output against its OWN
# source H&E -- same modality, same stain, same cells -- and so asks the
# orthogonal question: "is the tissue still the shape it was".  A method may
# score well on placement while having destroyed the morphology it placed,
# which is exactly the DeeperHistReg failure that dice, correlation, mutual
# information and marker enrichment all miss.
#
# Only the NON-AFFINE part counts.  A registration is entitled to rotate,
# scale, shear and translate the section; that is the job.  So the global
# affine is estimated and removed twice -- once by warping the source onto the
# output, once by least-squares fitting and subtracting the residual affine
# from the displacement field itself -- and what remains is deformation the
# transformation added on top of a legitimate pose change.
#
# Controls, 2026-09-01, region 02062026S1_Area1:
#
#     control                        |log J| median   bending energy
#     identity                            0.0000          0
#     pure affine (20 deg, 0.9x)          0.0019          4.0e-06
#     sinusoid, 2 um amplitude            0.0149          8.4e-04
#     sinusoid, 5 um                      0.0407          6.6e-03
#     sinusoid, 10 um                     0.1113          5.0e-02
#     swirl, k = 1 / 3 / 6           0.046/0.428/0.582    0.63/3.2/8.9
#
# An affine reads at the noise floor and both warp ladders are monotone, so the
# metric cannot manufacture deformation from a pose change and its scale is
# interpretable in microns of equivalent smooth warp.
#
# Confound check, 2026-09-01.  Within TAPER, abs_logJ_med vs deform_inliers has
# Spearman -0.79, which looks like "hard tissue inflates the metric".  It is
# the reverse: a pure-affine null run on the SOURCES of the five worst-matching
# TAPER regions reads 0.0015-0.0019 with ~4000 inliers, so the tissue matches
# fine -- it is the OUTPUTS that no affine of their source can explain.  Low
# inliers are an effect of real deformation, not a cause of a spurious one.
# Below ~100 inliers the fitted affine degrades and the magnitude (not the
# direction) becomes unreliable, so analyses gate on deform_inliers >= 100;
# on 60ch that drops 9/462 rows and changes no conclusion.  The flagged
# extremes are genuine registration failures (TAPER dice 0.38-0.54 where
# comparators score higher, corr ~ 0), so the tail is signal, not noise.
DEFORM_UM_PER_PIXEL = 1.0
HE_MEASURED_UM_PER_PIXEL = 0.136965


def _deform_gray(path: Path, um_per_pixel: float) -> np.ndarray:
    """Grayscale at a fixed physical scale, so a warp is the same size everywhere."""
    rgb = tifffile.imread(str(path))
    if rgb.ndim == 3 and rgb.shape[0] in (3, 4) and rgb.shape[-1] not in (3, 4):
        rgb = np.moveaxis(rgb, 0, -1)
    gray = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2GRAY)
    del rgb
    scale = um_per_pixel / DEFORM_UM_PER_PIXEL
    height, width = gray.shape
    return cv2.resize(
        gray,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _deform_tissue(gray: np.ndarray) -> np.ndarray:
    mask = (gray > 12) & (gray < 235)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)


def _deform_affine(source: np.ndarray, target: np.ndarray):
    """Same-modality global affine by ORB + RANSAC."""
    orb = cv2.ORB_create(nfeatures=20000, fastThreshold=5)
    kp_s, desc_s = orb.detectAndCompute(source, None)
    kp_t, desc_t = orb.detectAndCompute(target, None)
    if desc_s is None or desc_t is None:
        return None, 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(desc_s, desc_t), key=lambda m: m.distance)[:4000]
    if len(matches) < 12:
        return None, len(matches)
    pts_s = np.float32([kp_s[m.queryIdx].pt for m in matches])
    pts_t = np.float32([kp_t[m.trainIdx].pt for m in matches])
    affine, inliers = cv2.estimateAffine2D(
        pts_s, pts_t, method=cv2.RANSAC, ransacReprojThreshold=5.0,
        maxIters=8000, confidence=0.999,
    )
    return affine, int(inliers.sum()) if inliers is not None else 0


def deformation_metrics(output_path: Path, he_path: Path) -> dict:
    """Non-affine deformation an arm imposed on the H&E, against its own source."""
    keys = ("resid_disp_um", "resid_disp_p95_um", "abs_logJ_med", "abs_logJ_p95",
            "fold_frac", "bending_energy", "deform_inliers", "deform_eval_px")
    result: dict[str, float] = {key: float("nan") for key in keys}

    target = _deform_gray(Path(output_path), CODEX_UM_PER_PIXEL)
    source = _deform_gray(Path(he_path), HE_MEASURED_UM_PER_PIXEL)
    affine, inliers = _deform_affine(source, target)
    result["deform_inliers"] = float(inliers)
    if affine is None:
        return result
    warped = cv2.warpAffine(source, affine, (target.shape[1], target.shape[0]),
                            flags=cv2.INTER_LINEAR)
    mask = _deform_tissue(warped) & _deform_tissue(target)

    flow_solver = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_solver.setUseSpatialPropagation(True)
    flow = flow_solver.calc(warped, target, None)

    height, width = mask.shape
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    usable = mask & np.isfinite(flow).all(axis=-1)
    if usable.sum() < 500:
        return result
    design = np.stack([grid_x[usable], grid_y[usable],
                       np.ones(int(usable.sum()), np.float32)], axis=1)
    residual = flow.copy()
    for axis in range(2):
        coef, *_ = np.linalg.lstsq(design, flow[..., axis][usable], rcond=None)
        residual[..., axis] -= coef[0] * grid_x + coef[1] * grid_y + coef[2]

    dux_dy, dux_dx = np.gradient(residual[..., 0])
    duy_dy, duy_dx = np.gradient(residual[..., 1])
    jacobian = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
    valid = usable & np.isfinite(jacobian)
    if valid.sum() < 500:
        return result
    jac = jacobian[valid]
    abs_log_jac = np.abs(np.log(np.clip(jac, 1e-6, None)))
    magnitude = np.hypot(residual[..., 0], residual[..., 1])[valid]

    bending = 0.0
    for axis in range(2):
        grad_y, grad_x = np.gradient(residual[..., axis])
        grad_yy, _ = np.gradient(grad_y)
        _, grad_xx = np.gradient(grad_x)
        grad_xy, _ = np.gradient(grad_x)
        bending += float((grad_xx ** 2 + 2 * grad_xy ** 2 + grad_yy ** 2)[valid].mean())

    result.update({
        "resid_disp_um": float(np.median(magnitude)) * DEFORM_UM_PER_PIXEL,
        "resid_disp_p95_um": float(np.percentile(magnitude, 95)) * DEFORM_UM_PER_PIXEL,
        "abs_logJ_med": float(np.median(abs_log_jac)),
        "abs_logJ_p95": float(np.percentile(abs_log_jac, 95)),
        "fold_frac": float((jac <= 0).mean()),
        "bending_energy": bending,
        "deform_eval_px": float(valid.sum()),
    })
    return result


# --- boundary-normal marker offset --------------------------------------------
# The local-placement endpoint, and the successor to the two documented offset
# nulls above.  Their post-mortems both end at the same prescription: measure
# along the wall normal only, so that sliding along the wall -- which no
# cross-modality evidence constrains -- cannot contribute.  This implements it
# in 1-D: sample points on the skeleton of the marker band (CODEX side only,
# so the sample set cannot depend on which arm produced the H&E), take the
# local normal from the marker's structure tensor, and extract two profiles
# along that normal: blurred DAPI (fixed) and blurred H&E darkness (moving).
# The lag maximising their normalized cross-correlation, refined to subpixel
# with a parabola, is the signed local displacement in microns.  Using the
# whole profile rather than an edge position is what defeats the edge-dense
# tissue that killed the strongest-edge variant (flat at ~11 um = half the
# search window, the same signature as the 2-D null).
#
# Controls, 2026-09-01, region 02062026S1_Area1, MUC1:
#
#     injected shift      0 um    2 um    5 um    10 um
#     measured median     1.62    1.98    4.14    8.34
#
# Monotone with ~0.7 gain at 10 um (a rigid shift projects onto isotropic
# normals as ~2/pi of its magnitude, so unity gain is not the correct
# expectation), and the well-aligned baseline sits in the 1-3 um band the
# first null's post-mortem predicted.  On the same region the four arms read
# TAPER 1.62 / DHR 1.46 / PALOM 1.27 / VALIS 6.64 um: the endpoint owns the
# VALIS failure mode.  PALOM scoring lowest is expected and documented -- a
# blockwise method aligns well inside each block and pays only at the joins.
#
# Fairness: on 60ch neither MUC1 nor CD10 was an input to any arm.  On 43ch
# both sit in TAPER's registration composite, so the 43ch values are
# task-aligned for TAPER and are reported with that disclosure.
BOUNDARY_PROFILE_HALF_UM = 30.0
BOUNDARY_STEP_UM = 0.5
BOUNDARY_MAX_LAG_UM = 15.0
BOUNDARY_MAX_SAMPLES = 3000
BOUNDARY_MIN_NCC = 0.5


def _boundary_scaled(path: Path, um_per_pixel: float, rgb: bool = False) -> np.ndarray:
    img = tifffile.imread(str(path))
    if rgb:
        if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[-1] not in (3, 4):
            img = np.moveaxis(img, 0, -1)
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)
    elif img.ndim == 3:
        img = img[0] if img.shape[0] == 1 else img[..., 0]
    scale = um_per_pixel / MARKER_UM_PER_PIXEL
    height, width = img.shape
    return cv2.resize(img, (int(round(width * scale)), int(round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def _boundary_samples(marker: np.ndarray, fixed_tissue: np.ndarray, seed: int = 0):
    """Marker-skeleton points and unit normals; fixed-side inputs only."""
    from skimage.filters import threshold_otsu
    from skimage.morphology import skeletonize

    vals = marker[fixed_tissue & (marker > 0)]
    if vals.size < 1000:
        return None
    frac_positive = float((vals > threshold_otsu(vals)).mean()) * float(fixed_tissue.mean())
    if not (MARKER_MIN_FRAC <= frac_positive <= MARKER_MAX_FRAC):
        return None
    band = (marker > threshold_otsu(vals)) & fixed_tissue
    band = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(bool)
    ys, xs = np.nonzero(skeletonize(band))
    if ys.size < 200:
        return None
    keep = np.random.default_rng(seed).permutation(ys.size)[:BOUNDARY_MAX_SAMPLES]
    ys, xs = ys[keep], xs[keep]
    smooth = cv2.GaussianBlur(marker.astype(np.float32), (0, 0), 2.0)
    grad_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, 3)
    grad_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, 3)
    tens_xx = cv2.GaussianBlur(grad_x * grad_x, (0, 0), 3.0)[ys, xs]
    tens_yy = cv2.GaussianBlur(grad_y * grad_y, (0, 0), 3.0)[ys, xs]
    tens_xy = cv2.GaussianBlur(grad_x * grad_y, (0, 0), 3.0)[ys, xs]
    theta = 0.5 * np.arctan2(2 * tens_xy, tens_xx - tens_yy)
    return (xs.astype(np.float32), ys.astype(np.float32),
            np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32))


def _boundary_profiles(image: np.ndarray, samples, offsets: np.ndarray) -> np.ndarray:
    from scipy.ndimage import map_coordinates
    xs, ys, nx, ny = samples
    px = xs[:, None] + offsets[None, :] * nx[:, None]
    py = ys[:, None] + offsets[None, :] * ny[:, None]
    return map_coordinates(image, [py.ravel(), px.ravel()], order=1,
                           mode="nearest").reshape(px.shape)


def _boundary_lags(fixed_profiles: np.ndarray, moving_profiles: np.ndarray):
    """Best NCC lag per sample, in um, with its correlation quality."""
    max_lag = int(BOUNDARY_MAX_LAG_UM / BOUNDARY_STEP_UM)
    lags = np.arange(-max_lag, max_lag + 1)
    length = fixed_profiles.shape[1]

    def standardize(block):
        block = block - block.mean(axis=1, keepdims=True)
        spread = block.std(axis=1, keepdims=True)
        spread[spread < 1e-3] = np.inf
        return block / spread

    scores = np.empty((len(fixed_profiles), len(lags)), dtype=np.float32)
    for index, lag in enumerate(lags):
        fixed_part = fixed_profiles[:, max(0, lag):length + min(0, lag)]
        moving_part = moving_profiles[:, max(0, -lag):length + min(0, -lag)]
        scores[:, index] = (standardize(fixed_part) * standardize(moving_part)).mean(axis=1)
    best = scores.argmax(axis=1)
    quality = scores[np.arange(len(scores)), best]
    center = np.clip(best, 1, len(lags) - 2)
    left = scores[np.arange(len(scores)), center - 1]
    mid = scores[np.arange(len(scores)), center]
    right = scores[np.arange(len(scores)), center + 1]
    denom = left - 2 * mid + right
    frac = np.where(np.abs(denom) > 1e-9, 0.5 * (left - right) / denom, 0.0)
    return (lags[center] + np.clip(frac, -1, 1)) * BOUNDARY_STEP_UM, quality


def _boundary_offset_columns(marker: str) -> tuple[str, ...]:
    key = marker.lower()
    return (f"{key}_bnd_med_um", f"{key}_bnd_p90_um", f"{key}_bnd_usable", f"{key}_bnd_n")


def boundary_offset_metrics(output_path: Path, marker_paths: dict,
                            dapi_path: Path, mask_path: Path) -> dict:
    result: dict[str, float] = {}
    for marker in METRIC_MARKERS:
        for column in _boundary_offset_columns(marker):
            result[column] = float("nan")
    if not marker_paths:
        return result

    he_gray = _boundary_scaled(Path(output_path), CODEX_UM_PER_PIXEL, rgb=True)
    darkness = cv2.GaussianBlur(255.0 - he_gray.astype(np.float32), (0, 0), 2.0)
    dapi = cv2.GaussianBlur(
        _boundary_scaled(Path(dapi_path), CODEX_UM_PER_PIXEL).astype(np.float32), (0, 0), 2.0)
    fixed_mask = _boundary_scaled(Path(mask_path), CODEX_UM_PER_PIXEL) > 0
    height = min(darkness.shape[0], dapi.shape[0], fixed_mask.shape[0])
    width = min(darkness.shape[1], dapi.shape[1], fixed_mask.shape[1])
    offsets = np.arange(-BOUNDARY_PROFILE_HALF_UM, BOUNDARY_PROFILE_HALF_UM + 1e-6,
                        BOUNDARY_STEP_UM, dtype=np.float32)

    for marker, marker_path in marker_paths.items():
        if marker not in METRIC_MARKERS:
            continue
        band = _boundary_scaled(Path(marker_path), CODEX_UM_PER_PIXEL)[:height, :width]
        samples = _boundary_samples(band, fixed_mask[:height, :width])
        if samples is None:
            continue
        fixed_profiles = _boundary_profiles(dapi[:height, :width], samples, offsets)
        moving_profiles = _boundary_profiles(darkness[:height, :width], samples, offsets)
        lag_um, quality = _boundary_lags(fixed_profiles, moving_profiles)
        usable = quality > BOUNDARY_MIN_NCC
        key = marker.lower()
        result[f"{key}_bnd_usable"] = float(usable.mean())
        result[f"{key}_bnd_n"] = float(usable.sum())
        if usable.sum() < 100:
            continue
        distance = np.abs(lag_um[usable])
        result[f"{key}_bnd_med_um"] = float(np.median(distance))
        result[f"{key}_bnd_p90_um"] = float(np.percentile(distance, 90))
    return result


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _score_case(case: dict) -> dict:
    """Score one registered output with every metric family."""
    result = dict(case)
    try:
        dapi_path, mask_path = fixed_inputs(case["panel"], case["region_id"])
        result.update(conventional_metrics(Path(case["output_path"]), dapi_path, mask_path))
        markers = marker_inputs(case["panel"], case["region_id"])
        result.update(marker_metrics(Path(case["output_path"]), markers, mask_path))
        # marker_offset_metrics is deliberately NOT called here: it failed its
        # shift control three times (see its docstring) and reads at 0.5 um/px,
        # so scoring with it is slow and produces columns that mean nothing.
        result.update(seam_metrics(Path(case["output_path"])))
        result["status"] = "ok"
    except Exception as exc:  # recorded, never silently dropped
        result["status"] = f"error: {type(exc).__name__}: {exc}"
    return result


def score(panel: str, methods: tuple[str, ...], workers: int = 8,
          regions: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Score every available output and merge into the single results table."""
    cases = available_cases(panel, methods)
    if regions:
        cases = cases[cases.region_id.isin(regions)]
    if cases.empty:
        raise SystemExit(f"no outputs found for panel={panel} methods={methods}")
    print(f"scoring {len(cases)} cases ({panel}) on {workers} workers")

    rows = []
    records = cases.to_dict("records")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_score_case, case): case for case in records}
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            flag = "" if row["status"] == "ok" else f"  <- {row['status'][:60]}"
            print(f"  [{done}/{len(records)}] {row['method']:14s} {row['region_id']}{flag}")

    fresh = pd.DataFrame(rows)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    if RESULTS.exists():
        old = pd.read_parquet(RESULTS)
        key = ["panel", "region_id", "method"]
        old = old.merge(fresh[key], on=key, how="left", indicator=True)
        old = old[old._merge == "left_only"].drop(columns="_merge")
        # A row whose output file is gone is stale: the registration was
        # regenerated and this region now fails, or the output was removed.
        # Without this the table keeps results for images that no longer exist,
        # silently mixing provenance across a re-run.
        gone = ~old.output_path.map(lambda q: Path(q).exists())
        if gone.any():
            for _, row in old[gone].iterrows():
                print(f"  dropping stale row (output gone): {row.method} {row.region_id}")
            old = old[~gone]
        fresh = pd.concat([old, fresh], ignore_index=True)
    fresh = fresh.sort_values(["panel", "region_id", "method"]).reset_index(drop=True)
    fresh.to_parquet(RESULTS, index=False)
    print(f"wrote {len(fresh)} rows -> {RESULTS}")
    return fresh


def _deform_case(case: dict) -> dict:
    result = dict(case)
    try:
        result.update(deformation_metrics(Path(case["output_path"]), Path(case["he_path"])))
        result["deform_status"] = "ok"
    except Exception as exc:  # recorded, never silently dropped
        result["deform_status"] = f"error: {type(exc).__name__}: {exc}"
    return result


DEFORM_COLUMNS = ("resid_disp_um", "resid_disp_p95_um", "abs_logJ_med", "abs_logJ_p95",
                  "fold_frac", "bending_energy", "deform_inliers", "deform_eval_px",
                  "deform_status")


def score_deformation(panel: str, methods: tuple[str, ...], workers: int = 8,
                      regions: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Add the morphology-preservation columns to the existing results table.

    A separate pass from score(): it is the only metric family that reads the
    source H&E, and rerunning the fixed-image metrics to obtain it would cost
    hours for nothing.
    """
    table = pd.read_parquet(RESULTS)
    todo = table[(table.panel == panel) & (table.method.isin(methods))].copy()
    if regions:
        todo = todo[todo.region_id.isin(regions)]
    if todo.empty:
        raise SystemExit(f"no scored rows for panel={panel} methods={methods}")

    pairs = _pairs(panel)
    todo["he_path"] = todo.region_id.map(
        lambda region: str(pairs[region][2]) if region in pairs else None
    )
    missing = todo.he_path.isna()
    if missing.any():
        print(f"  {int(missing.sum())} rows have no source H&E and are skipped")
        todo = todo[~missing]
    print(f"deformation: {len(todo)} cases ({panel}) on {workers} workers")

    rows = []
    records = todo[["panel", "region_id", "method", "output_path", "he_path"]].to_dict("records")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_deform_case, case) for case in records]
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            flag = "" if row["deform_status"] == "ok" else f"  <- {row['deform_status'][:60]}"
            print(f"  [{done}/{len(records)}] {row['method']:14s} {row['region_id']}{flag}")

    fresh = pd.DataFrame(rows).drop(columns=["output_path", "he_path"])
    key = ["panel", "region_id", "method"]
    # Update in place, keyed by row: dropping the columns table-wide and
    # re-merging erases every panel that was not part of THIS pass.
    table = pd.read_parquet(RESULTS).set_index(key)
    fresh = fresh.set_index(key)
    for column in DEFORM_COLUMNS:
        if column not in table.columns:
            table[column] = pd.Series(index=table.index, dtype=fresh[column].dtype)
    table.loc[fresh.index, list(DEFORM_COLUMNS)] = fresh[list(DEFORM_COLUMNS)]
    table = table.reset_index().sort_values(key).reset_index(drop=True)
    table.to_parquet(RESULTS, index=False)
    print(f"wrote {len(table)} rows -> {RESULTS}")
    return table



MARKER_COLUMNS = ("cd10_frac", "cd10_enrichment", "cd10_corr", "cd10_mi",
                  "muc1_frac", "muc1_enrichment", "muc1_corr", "muc1_mi",
                  "marker_um_per_pixel", "marker_eval_px")


def _marker_case(case: dict) -> dict:
    result = dict(case)
    try:
        markers = marker_inputs(case["panel"], case["region_id"])
        _, mask_path = fixed_inputs(case["panel"], case["region_id"])
        result.update(marker_metrics(Path(case["output_path"]), markers, mask_path))
        result["refresh_status"] = "ok"
    except Exception as exc:
        result["refresh_status"] = f"error: {type(exc).__name__}: {exc}"
    return result


def score_markers(panel: str, methods: tuple[str, ...], workers: int = 8,
                  regions: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Recompute only the marker columns for already-scored rows.

    Exists because the 60ch channel resolver matched "CD10" to CD103 by prefix
    (fixed 2026-09-01 in register_he_to_codex_60.find_codex_channel), so every
    60ch cd10_* value needed regeneration without rerunning the other metric
    families.  43ch resolved exactly and was already correct.
    """
    table = pd.read_parquet(RESULTS)
    todo = table[(table.panel == panel) & (table.method.isin(methods))
                 & (table.status == "ok")].copy()
    if regions:
        todo = todo[todo.region_id.isin(regions)]
    if todo.empty:
        raise SystemExit(f"no scored rows for panel={panel} methods={methods}")
    print(f"marker refresh: {len(todo)} cases ({panel}) on {workers} workers")

    rows = []
    records = todo[["panel", "region_id", "method", "output_path"]].to_dict("records")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_marker_case, case) for case in records]
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            flag = "" if row["refresh_status"] == "ok" else f"  <- {row['refresh_status'][:60]}"
            print(f"  [{done}/{len(records)}] {row['method']:14s} {row['region_id']}{flag}")

    key = ["panel", "region_id", "method"]
    fresh = pd.DataFrame([r for r in rows if r["refresh_status"] == "ok"])
    fresh = fresh.set_index(key)
    table = pd.read_parquet(RESULTS).set_index(key)
    cols = [c for c in MARKER_COLUMNS if c in fresh.columns]
    table.loc[fresh.index, cols] = fresh[cols]
    table = table.reset_index().sort_values(key).reset_index(drop=True)
    table.to_parquet(RESULTS, index=False)
    print(f"wrote {len(table)} rows -> {RESULTS}")
    return table



BOUNDARY_COLUMNS = tuple(col for marker in METRIC_MARKERS
                         for col in _boundary_offset_columns(marker)) + ("boundary_status",)


def _boundary_case(case: dict) -> dict:
    result = dict(case)
    try:
        markers = marker_inputs(case["panel"], case["region_id"])
        dapi_path, mask_path = fixed_inputs(case["panel"], case["region_id"])
        result.update(boundary_offset_metrics(
            Path(case["output_path"]), markers, dapi_path, mask_path))
        result["boundary_status"] = "ok"
    except Exception as exc:
        result["boundary_status"] = f"error: {type(exc).__name__}: {exc}"
    return result


def score_boundary(panel: str, methods: tuple[str, ...], workers: int = 8,
                   regions: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Add the boundary-normal offset columns to the existing results table."""
    table = pd.read_parquet(RESULTS)
    todo = table[(table.panel == panel) & (table.method.isin(methods))
                 & (table.status == "ok")].copy()
    if regions:
        todo = todo[todo.region_id.isin(regions)]
    if todo.empty:
        raise SystemExit(f"no scored rows for panel={panel} methods={methods}")
    print(f"boundary: {len(todo)} cases ({panel}) on {workers} workers")

    rows = []
    records = todo[["panel", "region_id", "method", "output_path"]].to_dict("records")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_boundary_case, case) for case in records]
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            flag = "" if row["boundary_status"] == "ok" else f"  <- {row['boundary_status'][:60]}"
            print(f"  [{done}/{len(records)}] {row['method']:14s} {row['region_id']}{flag}")

    key = ["panel", "region_id", "method"]
    fresh = pd.DataFrame(rows).drop(columns=["output_path"]).set_index(key)
    table = pd.read_parquet(RESULTS).set_index(key)
    for column in BOUNDARY_COLUMNS:
        if column not in table.columns:
            table[column] = pd.Series(index=table.index, dtype=fresh[column].dtype)
    table.loc[fresh.index, list(BOUNDARY_COLUMNS)] = fresh[list(BOUNDARY_COLUMNS)]
    table = table.reset_index().sort_values(key).reset_index(drop=True)
    table.to_parquet(RESULTS, index=False)
    print(f"wrote {len(table)} rows -> {RESULTS}")
    return table



# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

# Every reported comparison is paired within patient.  Region-level tests
# overstate n: 57 regions come from 25 patients, and six slides carry two
# patients, so slide is not a valid grouping either.
STAT_METRICS = (
    "soft_dice", "corr", "masked_mi", "mask_coverage", "seam_score",
    "mask_coverage_bright", "soft_dice_bright",
    "cd10_enrichment", "cd10_corr", "cd10_mi",
    "muc1_enrichment", "muc1_corr", "muc1_mi",
    "cd10_offset_um", "cd10_offset_p90_um", "cd10_offset_frac_large",
    "muc1_offset_um", "muc1_offset_p90_um", "muc1_offset_frac_large",
    "abs_logJ_med", "abs_logJ_p95", "bending_energy",
    "resid_disp_um", "resid_disp_p95_um", "fold_frac",
    "cd10_bnd_med_um", "cd10_bnd_p90_um", "muc1_bnd_med_um", "muc1_bnd_p90_um",
)


def _bootstrap_ci(delta: np.ndarray, iterations: int = 10000,
                  seed: int = 20260901) -> tuple[float, float]:
    """Patient-bootstrap 95% CI for the median paired difference."""
    if delta.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, delta.size, size=(iterations, delta.size))
    medians = np.median(delta[draws], axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def stats(panel: str | None = None, metrics: tuple[str, ...] = STAT_METRICS,
          *, table: pd.DataFrame | None = None, matched_regions: bool = False,
          methods: tuple[str, ...] = METHODS) -> pd.DataFrame:
    """Patient-level paired comparisons with Holm correction across method pairs."""
    from itertools import combinations
    from scipy.stats import wilcoxon

    table = pd.read_parquet(RESULTS) if table is None else table.copy()
    table = table[table.status == "ok"]
    if panel:
        table = table[table.panel == panel]
    if "deform_inliers" in table.columns:
        # Reliability gate for the deformation family (see deformation_metrics).
        deform_cols = [c for c in DEFORM_COLUMNS if c in table.columns
                       and c not in ("deform_inliers", "deform_eval_px", "deform_status")]
        unreliable = table.deform_inliers.isna() | (table.deform_inliers < 100)
        table.loc[unreliable, deform_cols] = float("nan")

    rows = []
    for metric in metrics:
        if metric not in table.columns:
            continue
        usable = table.dropna(subset=[metric])
        per_patient = usable.groupby(["patient_id", "method"])[metric].median().unstack()
        present = [m for m in methods if m in per_patient.columns]
        raw = []
        for a, b in combinations(present, 2):
            paired = per_patient[[a, b]].dropna()
            unmatched = 0
            paired_region_count = 0
            if matched_regions:
                regional = usable.pivot(index=["patient_id", "region_id"],
                                        columns="method", values=metric)[[a, b]].dropna()
                paired_region_count = len(regional)
                sets = usable[usable.method.isin([a, b])].groupby(
                    ["patient_id", "method"]).region_id.agg(set).unstack().dropna()
                unmatched = int(sum(sets[a] != sets[b]))
                paired = regional.groupby(level="patient_id").median()
            if len(paired) < 5:
                continue
            delta = (paired[a] - paired[b]).to_numpy()
            stat, p = (0.0, 1.0) if np.all(delta == 0) else wilcoxon(delta)
            lo, hi = _bootstrap_ci(delta)
            raw.append(
                {
                    "metric": metric, "a": a, "b": b, "n_patients": len(paired),
                    "n_dropped": int(len(per_patient) - len(paired)),
                    "median_a": paired[a].median(), "median_b": paired[b].median(),
                    "median_delta": float(np.median(delta)),
                    "delta_lo": lo, "delta_hi": hi,
                    "a_lower": int((paired[a] < paired[b]).sum()),
                    "ties": int((delta == 0).sum()),
                    "p_raw": p,
                    "pairing": "matched_regions" if matched_regions else "legacy_patient",
                    "n_paired_regions": paired_region_count if matched_regions else np.nan,
                    "patients_with_different_region_sets": unmatched if matched_regions else np.nan,
                }
            )
        # Holm within a metric: the pairwise family is what multiplicity applies to.
        # The step-down is only valid with the running maximum -- without it an
        # adjusted p can fall below one that ranked ahead of it, which is not a
        # Holm correction at all.  Verified 2026-09-01 to change no conclusion at
        # alpha = 0.05 on either panel, but the unadjusted form is still wrong.
        running = 0.0
        for rank, row in enumerate(sorted(raw, key=lambda r: r["p_raw"])):
            running = max(running, min(1.0, row["p_raw"] * (len(raw) - rank)))
            row["p_holm"] = running
            rows.append(row)

    result = pd.DataFrame(rows)
    if not result.empty:
        # Sensitivity across ALL available endpoint/pair hypotheses in this
        # analysis, including diagnostics. It does not retroactively prespecify
        # endpoints or correct data-driven metric development.
        order = result.p_raw.sort_values().index
        result["p_holm_all_endpoints"] = np.nan
        running = 0.0
        for rank, index in enumerate(order):
            running = max(running, min(1.0, result.loc[index, "p_raw"] * (len(order) - rank)))
            result.loc[index, "p_holm_all_endpoints"] = running
        result = result.sort_values(["metric", "p_holm"]).reset_index(drop=True)
    return result


def reliability_table(table: pd.DataFrame, manifest: pd.DataFrame,
                      shared_exclusions: set[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Count absent outputs from a frozen manifest, never infer exclusion from
    all methods sharing an evaluator error. Exclusions require explicit review.
    'evaluable' means evaluator status ok, not anatomically acceptable.
    """
    shared_exclusions = shared_exclusions or set()
    if table.duplicated(["panel", "region_id", "method"]).any():
        raise ValueError("duplicate benchmark keys")
    rows = []
    for panel, base in manifest.groupby("panel"):
        for method in METHODS:
            records = table[(table.panel == panel) & (table.method == method)]
            joined = base[["region_id"]].merge(records, on="region_id", how="left")
            shared = joined.region_id.map(lambda r: (panel, r) in shared_exclusions)
            missing = joined.output_path.isna() | joined.output_path.eq("")
            ok = joined.status.eq("ok")
            unreadable = (joined["output_readable"].eq(False)
                          if "output_readable" in joined else
                          joined.status.fillna("").str.contains("incompatible keyframe", regex=False))
            rows.append(dict(panel=panel, method=method, regions_in_cohort=len(base),
                             outputs_scored=int((~missing).sum()),
                             evaluable=int((ok & ~shared).sum()),
                             data_exclusions=int(shared.sum()),
                             missing_outputs=int((missing & ~shared).sum()),
                             unreadable_outputs=int((unreadable & ~missing & ~shared).sum()),
                             evaluator_or_output_errors=int((~missing & ~ok & ~shared).sum()),
                             method_failures=int(((missing | unreadable) & ~shared).sum())))
    return pd.DataFrame(rows)


def describe(panel: str | None = None, iqr: bool = False,
             *, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-method summary of every metric, for the Results table.

    Patient-level throughout.  Regions are summarised to one value per patient
    first, and the reported figure is the median over patients -- the same unit
    the paired tests use.  A region-level median silently reweights patients by
    how many regions they contributed and does not match any reported p-value.
    """
    table = pd.read_parquet(RESULTS) if table is None else table.copy()
    table = table[table.status == "ok"]
    if panel:
        table = table[table.panel == panel]
    if table.empty:
        return pd.DataFrame()
    if "deform_inliers" in table.columns:
        # Same reliability gate as stats(), so the two never disagree.
        deform_cols = [c for c in DEFORM_COLUMNS if c in table.columns
                       and c not in ("deform_inliers", "deform_eval_px", "deform_status")]
        unreliable = table.deform_inliers.isna() | (table.deform_inliers < 100)
        table.loc[unreliable, deform_cols] = float("nan")
    cols = [c for c in STAT_METRICS if c in table.columns]
    per_patient = table.groupby(["panel", "method", "patient_id"])[cols].median()
    summary = per_patient.groupby(["panel", "method"]).median()
    if iqr:
        quartiles = per_patient.groupby(["panel", "method"]).quantile([0.25, 0.75]).unstack()
        for col in cols:
            summary[f"{col}_iqr"] = (
                quartiles[(col, 0.75)] - quartiles[(col, 0.25)]
            )
    counts = table.groupby(["panel", "method"]).agg(
        n=("region_id", "size"), patients=("patient_id", "nunique"),
    )
    summary = counts.join(summary)
    if "seam_grid_consistent" in table.columns:
        both = table.seam_score_rows.notna() & table.seam_score_cols.notna()
        summary["grid_consistent"] = (
            table[table.seam_grid_consistent].groupby(["panel", "method"]).size()
        )
        summary["grid_denominator"] = table[both].groupby(["panel", "method"]).size()
        summary[["grid_consistent", "grid_denominator"]] = (
            summary[["grid_consistent", "grid_denominator"]].fillna(0).astype(int)
        )
    return summary


def export_tables(out_dir: Path | None = None) -> None:
    """Manuscript tables as CSV: cohort/reliability, per-method summaries, tests.

    table1_reliability.csv   one row per panel x method: generated, evaluable,
                             failures split into data exclusions (a shared input
                             is unreadable, so no arm could be scored) and
                             method failures (this arm alone produced no usable
                             output).
    table2_metrics.csv       patient-level median and IQR for every metric.
    table3_tests.csv         every paired patient-level comparison with the
                             median difference, bootstrap CI, and Holm p.
    """
    out_dir = Path(out_dir) if out_dir else RESULTS.parent
    table = pd.read_parquet(RESULTS)

    manifest = pd.concat([cohort(panel) for panel in sorted(PANELS)], ignore_index=True)
    reliability_table(table, manifest).to_csv(out_dir / "table1_reliability.csv", index=False)

    describe(iqr=True).reset_index().to_csv(out_dir / "table2_metrics.csv", index=False)

    tests = pd.concat([stats(panel=panel).assign(panel=panel)
                       for panel in sorted(PANELS)], ignore_index=True)
    tests.to_csv(out_dir / "table3_tests.csv", index=False)
    for name in ("table1_reliability.csv", "table2_metrics.csv", "table3_tests.csv"):
        print(f"wrote {out_dir / name}")



# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--panel", default="43ch", choices=sorted(PANELS))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(ALL_ARMS))
    parser.add_argument("--regions", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--list", action="store_true", help="cohort and output coverage")
    parser.add_argument("--score", action="store_true", help="score outputs into the results table")
    parser.add_argument("--stats", action="store_true", help="patient-level paired comparisons")
    parser.add_argument("--boundary", action="store_true",
                        help="boundary-normal offset pass (local placement, in um)")
    parser.add_argument("--refresh-markers", action="store_true",
                        help="recompute only the marker columns for scored rows")
    parser.add_argument("--tables", action="store_true",
                        help="write manuscript tables as CSV next to the results parquet")
    parser.add_argument("--deform", action="store_true",
                        help="morphology-preservation pass against the source H&E")
    parser.add_argument("--run", choices=list(COMPARATORS), help="produce comparator outputs")
    # Worker hooks: comparators run in their own interpreters.
    parser.add_argument("--palom-worker-spec")
    parser.add_argument("--valis-worker-spec")
    args = parser.parse_args()

    if args.palom_worker_spec:
        spec = json.loads(Path(args.palom_worker_spec).read_text())
        _run_palom_array(spec["row"], Path(spec["out_dir"]))
        return 0
    if args.valis_worker_spec:
        _valis_worker(json.loads(Path(args.valis_worker_spec).read_text()))
        return 0

    if args.list:
        base = cohort(args.panel)
        print(f"{args.panel}: {len(base)} regions, "
              f"{base.patient_id.nunique()} patients, {base.slide_id.nunique()} slides")
        if base.patient_id.isna().any():
            print(f"  unmapped regions: {base[base.patient_id.isna()].region_id.tolist()}")
        for method in METHODS:
            have = sum(output_path(args.panel, method, r) is not None for r in base.region_id)
            print(f"  {method:14s} {have:3d}/{len(base)}  {method_dir(args.panel, method)}")
        return 0

    if args.run:
        regions = args.regions or cohort(args.panel).region_id.tolist()
        # PALOM and VALIS each run in their own subprocess, so a thread pool is
        # enough to parallelise them.  DeeperHistReg runs in-process on the GPU
        # and is forced serial: concurrent CUDA contexts would contend for the
        # one device and make the reported runtime meaningless.
        workers = 1 if args.run == "deeperhistreg" else max(1, args.workers)
        print(f"running {args.run} on {len(regions)} {args.panel} regions, {workers} workers")
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(run_method, args.panel, args.run, region): region
                for region in regions
            }
            for done, future in enumerate(as_completed(futures), start=1):
                region = futures[future]
                try:
                    future.result()
                    print(f"  [{done}/{len(regions)}] ok      {region}", flush=True)
                except Exception as exc:
                    failures.append(region)
                    print(f"  [{done}/{len(regions)}] FAILED  {region}  "
                          f"{type(exc).__name__}: {exc}", flush=True)
        print(f"done: {len(regions) - len(failures)} ok, {len(failures)} failed")
        if failures:
            print("failed regions: " + " ".join(failures))
        return 0

    if args.boundary:
        score_boundary(args.panel, tuple(args.methods), args.workers,
                       tuple(args.regions) if args.regions else None)
        return 0

    if args.refresh_markers:
        score_markers(args.panel, tuple(args.methods), args.workers,
                      tuple(args.regions) if args.regions else None)
        return 0

    if args.tables:
        export_tables()
        return 0

    if args.deform:
        score_deformation(args.panel, tuple(args.methods), args.workers,
                          tuple(args.regions) if args.regions else None)
        return 0

    if args.score:
        score(args.panel, tuple(args.methods), args.workers,
              tuple(args.regions) if args.regions else None)
        print()
        print(describe(args.panel).to_string())
        return 0

    if args.stats:
        print(describe(args.panel).to_string())
        print()
        table = stats(args.panel)
        print(table.to_string(index=False) if not table.empty else "no paired comparisons")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
