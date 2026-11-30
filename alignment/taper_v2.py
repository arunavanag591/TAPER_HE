"""TAPER v2: content-scored pose, coarse-to-fine tile correspondence, smooth field.

Development successor to the frozen 60ch pipeline (register_he_to_codex_60.py,
untouched).  Diagnosis on the worst frozen-arm regions (2026-09-27):
  * the mask-only affine leaves a length-scale error of 50-100 um along a
    3 mm strip, beyond what a 60-iteration B-spline recovers;
  * the frozen representations use a global min/max stretch, so a few
    extreme pixels squash the hematoxylin channel to ~0.1 and starve every
    similarity metric downstream.

Changes
1. Representations: DAPI and structural markers versus H&E darkness, stretched
   between the 0.5th and 99.5th percentile within tissue, then CLAHE.
2. Pose: every candidate-mask pair and both principal-axis directions are
   polished on masks (frozen code), then scored by the number of coarse
   tiles that find a confident correspondence, not by mask Dice alone.
3. Coarse-to-fine tile search (normalized cross-correlation, template in
   the H&E, search window in CODEX):
     A0  step 32, 2048 px tiles, +-617 um search  -> robust affine refit
     A1  step 16, 1024 px tiles, +-154 um search  -> robust affine refit
     A2  step  8, 1024 px tiles, +- 39 um search  -> robust affine refit
     B   step  4, 1024 px tiles, +- 29 um search  -> per-tile translations
   Each refit is applied only if re-measuring the same stage shows the tile
   shifts shrinking, and is iterated (up to three times) until they stop.
   The fixed representation is DAPI + structural markers, the moving one is
   H&E darkness (lumens, walls and nuclei); post-CODEX hematoxylin is too
   sparse to correlate with DAPI on its own.
   B's translations (PALOM-style placement) are turned into ONE continuous
   field by confidence-weighted kernel regression with outlier rejection,
   so there are no seams and little area change.
4. Guard: per tile (peak, tissue fraction, residual), then the frozen
   region-level guard (Dice, MAE, correlation) on the final field.

Outputs (benchmark tree, new arm)
    /home/arunavanag/lab_data/Users/AN/taper_benchmark/60ch/taper_v2/{region}.tif
    .../taper_v2/summary.csv     one row per region (pose, stages, gate, endpoints)
    .../taper_v2/qc/{region}.png overlays before/after and the tile field
    .../taper_v2/transforms/{region}.npz  pose and refit affines, field, decision
    .../taper_v2/stages/{pose,refit}/{region}.tif  with --stages: the pose-only and
    refit-only images of the SAME run (the Fig 1 ablation stages)

Usage
    python taper_v2.py --dev                 # development subset, with endpoints
    python taper_v2.py --regions A B --workers 4
    python taper_v2.py --all --workers 8 --stages     # paper arm + same-run ablation stages
    python taper_v2.py --ablation-tables              # stage offsets on common wall locations
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk
import tifffile
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.exposure import equalize_adapthist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import register_he_to_codex_60 as core  # noqa: E402

# every summary row records the code that produced it; a run that mixes versions is refused
CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]

PANEL = "60ch"
LAB_ROOT = Path("/home/arunavanag/lab_data/Users/AN/taper_benchmark")
OUT_DIR = LAB_ROOT / "60ch" / "taper_v2"
# structural CODEX channels for the fixed representation; the evaluation markers
# (CD10, MUC1) never enter registration on either panel
STRUCTURAL_MARKERS = {"60ch": ("Claudin1", "CD298"), "43ch": ("Claudin1", "CD138")}
LEDGER = Path("/home/arunavanag/lab_data/Users/AN/taper_benchmark/results/metrics.parquet")
UM_PER_PX = 0.1507

# --- pose ----------------------------------------------------------------
POSE_MIN_DICE = 0.45      # a hypothesis below this is never chosen on content
POSE_DICE_SLACK = 0.15    # content may override Dice only within this margin
POSE_SWEEP_DICE = 0.55    # rotation sweep when the best Dice is below this
POSE_SWEEP_DEG = 15
POSE_ROT_VARIANTS = (-10.0, -5.0, 5.0, 10.0)   # degrees about the CODEX centroid, scored by content

# --- tile search stages: step, tile (full-res px), search radius (px at step), min peak, RANSAC px
STAGES = {
    "A0": dict(step=32, tile=2048, radius=128, min_peak=0.25, ransac_px=8.0, stride_div=4),  # +-617 um
    "A1": dict(step=16, tile=1024, radius=64, min_peak=0.30, ransac_px=4.0, stride_div=2),   # +-154 um
    "A2": dict(step=8, tile=1024, radius=32, min_peak=0.30, ransac_px=3.0, stride_div=2),    # +- 39 um
    "B": dict(step=4, tile=1024, radius=48, min_peak=0.25, stride_div=2),                    # +- 29 um
}
MAX_PEAK = 0.98           # a saturated NCC peak is a flat-on-flat match, not tissue
REFIT_ORDER = ("A0", "A1", "A2")
MIN_TISSUE_FRAC = 0.5
MIN_AFFINE_INLIERS = 6
MIN_TRANSLATION_TILES = 10
REFIT_MAX_ITER = 3        # per stage, until the tile shifts stop shrinking

# --- field ---------------------------------------------------------------
KERNEL_SIGMA_FULL = 768   # kernel-regression bandwidth, full-res px
GRID_STEP = 16            # displacement-field grid spacing, full-res px
OUTLIER_MAD = 3.0
OUTLIER_FLOOR_UM = 1.5
MIN_TILES = 8
MIN_KEPT_FRAC = 0.15      # of all stage-B tiles
MAX_FIELD_P95_UM = 40.0
MAX_FIELD_LOGJ_P95 = 0.10  # the field itself may not change local area by more than ~10% (p95) or fold

# --- region-level guard (frozen thresholds) ------------------------------
GATE_DICE_DROP = 0.02
GATE_MAE_RISE = 0.01
GATE_CORR_DROP = 0.03

# Development subset: the 12 regions where the frozen arm trails PALOM most
# on the CD10 offset, the two lowest-coverage regions not already in that
# list, and one region where the frozen arm beats PALOM (must not regress).
DEV_REGIONS = [
    "02062026S3_Area3", "02242026S1_Area1", "02062026S3_Area4", "03062026S1_Area3",
    "11212024S2_Area2", "11212024S2_Area4", "03062026S2_Area6", "02242026S2_Area1",
    "03062026S4_Area3", "03062026S1_Area4", "04012026S2_Area3", "11212024S1_Area5",
    "04012026S2_Area2", "02242026S2_Area4",
    "07072025S1_Area1",
]


# ============================================================================
# inputs and representations
# ============================================================================
def region_inputs(region: str, panel: str = PANEL) -> dict:
    import importlib
    import taper_benchmark as bench
    mod = importlib.import_module(bench.PANELS[panel]["core"])
    sample, area = region.rsplit("_", 1)
    he_dir = Path(bench.PANELS[panel]["raw_he_dir"])
    he_path = next(iter(sorted(he_dir.glob(f"*{sample}*{area}*.tif"))), None)
    if he_path is None:
        raise FileNotFoundError(f"no H&E for {region}")
    mask_path = mod.find_tissue_mask(mod.DEFAULT_TISSUE_MASK_DIR, sample, area)
    codex_sa = mod.DEFAULT_CODEX_DIR / sample / area
    dapi_path = mod.DEFAULT_DAPI_DIR / f"DAPI_UV_1_LuN_{sample}_{area}.tif"
    if not dapi_path.exists() and hasattr(mod, "find_codex_dapi") and codex_sa.exists():
        found = mod.find_codex_dapi(codex_sa, sample, area)
        dapi_path = Path(found) if found else dapi_path
    markers = {}
    for marker in ("CD10", "MUC1", *STRUCTURAL_MARKERS[panel]):
        path = mod.find_codex_channel(codex_sa, marker) if codex_sa.exists() else None
        if path is not None:
            markers[marker] = Path(path)
    if mask_path is None or not dapi_path.exists():
        raise FileNotFoundError(f"missing mask or DAPI for {region}")
    return dict(region=region, panel=panel, sample=sample, area=area, he_path=he_path,
                dapi_path=Path(dapi_path), mask_path=Path(mask_path), markers=markers)


def robust01(arr: np.ndarray, mask: np.ndarray | None = None, lo=0.5, hi=99.5) -> np.ndarray:
    a = arr.astype(np.float32)
    ref = a[mask] if mask is not None and mask.any() else a
    lo_v, hi_v = np.percentile(ref, [lo, hi])
    if hi_v <= lo_v:
        return np.zeros_like(a)
    return np.clip((a - lo_v) / (hi_v - lo_v), 0, 1).astype(np.float32)


def clahe(a: np.ndarray) -> np.ndarray:
    return equalize_adapthist(np.clip(a, 0, 1), clip_limit=0.03).astype(np.float32)


HE_CODEX_AREA_RATIO = (0.1507 / 0.137) ** 2   # H&E px per CODEX px (both full-res)


def he_tissue_small(he_rgb: np.ndarray, step: int, target_px: float | None = None) -> np.ndarray:
    """H&E tissue mask at `step`.

    Two candidate rules: the evaluator's brightness/saturation rule, and a
    contrast rule relative to the slide background (mean RGB at least 0.03 below
    the 99th percentile), which is what pale post-CODEX H&E needs.  When the
    expected tissue area is known (from the CODEX mask), the rule whose area is
    closer to it wins; otherwise the brightness rule is used.
    """
    rgb8 = np.ascontiguousarray(he_rgb[::step, ::step, :])
    hsv = cv2.cvtColor(rgb8, cv2.COLOR_RGB2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    mean = rgb8.astype(np.float32).mean(-1) / 255.0
    kernel = np.ones((3, 3), np.uint8)
    bright = ((v > 24) & (v < 248) & ((s > 16) | (v < 215))).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    bg = float(np.percentile(mean[mean > 0.25], 99)) if (mean > 0.25).any() else 1.0
    contrast = ((mean < bg - 0.03) & (mean > 0.25)).astype(np.uint8)
    contrast = cv2.morphologyEx(contrast, cv2.MORPH_OPEN, kernel)
    if target_px is None:
        return bright.astype(np.float32)
    target = target_px / float(step * step)
    pick = min((bright, contrast), key=lambda m: abs(np.log((m.sum() + 1.0) / (target + 1.0))))
    return pick.astype(np.float32)


class Reps:
    """Per-step representations, built lazily from the full-resolution inputs."""

    def __init__(self, he_rgb: np.ndarray, dapi_full: np.ndarray, tissue_full: np.ndarray,
                 marker_full: dict | None = None):
        self.he_rgb, self.dapi_full, self.tissue_full = he_rgb, dapi_full, tissue_full
        self.marker_full = marker_full or {}
        self._cache: dict = {}

    def dapi(self, step: int) -> np.ndarray:
        key = ("dapi", step)
        if key not in self._cache:
            m = self.tissue_full[::step, ::step]
            self._cache[key] = clahe(robust01(self.dapi_full[::step, ::step], m))
        return self._cache[key]

    def comp(self, step: int) -> np.ndarray:
        """Fixed structural representation: mean of DAPI and the structural markers."""
        key = ("comp", step)
        if key not in self._cache:
            m = self.tissue_full[::step, ::step]
            acc = robust01(self.dapi_full[::step, ::step], m).astype(np.float64)
            for arr in self.marker_full.values():
                acc += robust01(arr[::step, ::step], m)
            self._cache[key] = clahe(acc / (1 + len(self.marker_full)))
        return self._cache[key]

    def dark(self, step: int) -> np.ndarray:
        """Moving structural representation: H&E darkness (lumens, walls and nuclei)."""
        key = ("dark", step)
        if key not in self._cache:
            g = 1.0 - self.he_rgb[::step, ::step, :].astype(np.float32).mean(-1) / 255.0
            self._cache[key] = clahe(robust01(g, self.he_mask(step) > 0))
        return self._cache[key]

    def hema(self, step: int) -> np.ndarray:
        key = ("hema", step)
        if key not in self._cache:
            rgb = self.he_rgb[::step, ::step, :].astype(np.float32) / 255.0
            hed = rgb2hed(np.clip(rgb, 1e-6, 1.0))[..., 0].astype(np.float32)
            self._cache[key] = clahe(robust01(hed, self.he_mask(step) > 0))
        return self._cache[key]

    def he_mask(self, step: int) -> np.ndarray:
        key = ("hemask", step)
        if key not in self._cache:
            target = float(self.tissue_full.sum()) * HE_CODEX_AREA_RATIO
            self._cache[key] = he_tissue_small(self.he_rgb, step, target_px=target)
        return self._cache[key]

    def fixed_mask(self, step: int) -> np.ndarray:
        return self.tissue_full[::step, ::step].astype(np.float32)


def masked_stats(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray) -> dict:
    m = (mask > 0) & (moving > 0)
    if m.sum() < 100:
        return dict(corr=float("nan"), mae=float("nan"), n=int(m.sum()))
    x, y = fixed[m], moving[m]
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt((xc * xc).sum() * (yc * yc).sum())
    return dict(corr=float((xc * yc).sum() / den) if den > 0 else float("nan"),
                mae=float(np.abs(x - y).mean()), n=int(m.sum()))


# ============================================================================
# affine bookkeeping (frozen convention: M maps H&E px -> CODEX px)
# ============================================================================
def _h(m2x3: np.ndarray) -> np.ndarray:
    h = np.eye(3)
    h[:2, :] = m2x3
    return h


def warp_moving(rep_moving: np.ndarray, matrix_full: np.ndarray, step: int, shape_hw, nearest=False):
    m = core.affine_for_equal_downsample(matrix_full, step)
    return core.warp_affine(rep_moving, m, shape_hw, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def compose_correction(matrix_full: np.ndarray, corr_2x3_at_step: np.ndarray, step: int) -> np.ndarray:
    """corr maps CODEX px -> affine-warped-H&E px (both at `step`).  New M = C^-1 M."""
    c = corr_2x3_at_step.astype(np.float64).copy()
    c[:, 2] *= step
    new = np.linalg.inv(_h(c)) @ _h(matrix_full)
    return new[:2, :]


# ============================================================================
# tile search
# ============================================================================
def _subpix(res: np.ndarray, py: int, px: int):
    def para(m, c, p):
        d = m - 2 * c + p
        return 0.0 if d >= 0 or abs(d) < 1e-9 else 0.5 * (m - p) / d
    sy = para(res[py - 1, px], res[py, px], res[py + 1, px]) if 0 < py < res.shape[0] - 1 else 0.0
    sx = para(res[py, px - 1], res[py, px], res[py, px + 1]) if 0 < px < res.shape[1] - 1 else 0.0
    return float(np.clip(sx, -1, 1)), float(np.clip(sy, -1, 1))


def ncc_tiles(fixed: np.ndarray, moving: np.ndarray, fmask: np.ndarray, mmask: np.ndarray,
              tile: int, radius: int, stride: int) -> pd.DataFrame:
    """Template = H&E tile at (y, x); search = CODEX window +-radius.

    Row = (cx, cy) fixed-grid location where the template was found, and the
    displacement d = moving_pos - fixed_pos (what a fixed->moving resampling
    transform must add), both in px at this step.
    """
    H, W = fixed.shape
    padded = np.pad(fixed, radius)          # search windows may reach past the canvas
    rows = []
    for y in range(0, H - tile + 1, stride):
        for x in range(0, W - tile + 1, stride):
            if fmask[y:y + tile, x:x + tile].mean() < MIN_TISSUE_FRAC:
                continue
            if mmask[y:y + tile, x:x + tile].mean() < MIN_TISSUE_FRAC:
                continue
            tpl = moving[y:y + tile, x:x + tile]
            if tpl.std() < 1e-3:
                continue
            win = padded[y:y + tile + 2 * radius, x:x + tile + 2 * radius]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            py, px = np.unravel_index(int(res.argmax()), res.shape)
            peak = float(res[py, px])
            if not np.isfinite(peak) or peak > MAX_PEAK:
                continue
            sx, sy = _subpix(res, py, px)
            fx, fy = px - radius + sx, py - radius + sy        # template found at fixed pos + (fx, fy)
            # the match must land on CODEX tissue, not on padding or background
            y0, x0 = int(round(y + fy)), int(round(x + fx))
            ya, yb, xa, xb = max(y0, 0), min(y0 + tile, H), max(x0, 0), min(x0 + tile, W)
            if (yb - ya) * (xb - xa) < 0.5 * tile * tile or fmask[ya:yb, xa:xb].mean() < MIN_TISSUE_FRAC:
                continue
            cx, cy = x + tile / 2 + fx, y + tile / 2 + fy      # fixed-grid location of the match
            rows.append((cx, cy, -fx, -fy, peak, x + tile / 2, y + tile / 2))
    return pd.DataFrame(rows, columns=["cx", "cy", "dx", "dy", "peak", "mx", "my"])


def run_stage(name: str, reps: Reps, matrix_full: np.ndarray) -> pd.DataFrame:
    cfg = STAGES[name]
    step = cfg["step"]
    tile = cfg["tile"] // step
    fixed = reps.comp(step)
    moving = warp_moving(reps.dark(step), matrix_full, step, fixed.shape)
    mmask = warp_moving(reps.he_mask(step), matrix_full, step, fixed.shape, nearest=True)
    tiles = ncc_tiles(fixed, moving, reps.fixed_mask(step), mmask, tile, cfg["radius"], tile // cfg["stride_div"])
    tiles["ok"] = tiles.peak >= cfg["min_peak"]
    tiles["step"] = step
    return tiles


def refit_affine(tiles: pd.DataFrame, matrix_full: np.ndarray, step: int, ransac_px: float):
    """Robust affine correction from confident tiles.  Returns (new_matrix, info)."""
    t = tiles[tiles.ok]
    info = dict(n_ok=int(len(t)), n_inliers=0, mode="none")
    if len(t) < 3:
        return matrix_full, info
    src = t[["cx", "cy"]].values.astype(np.float32)             # fixed
    dst = (t[["cx", "cy"]].values + t[["dx", "dy"]].values).astype(np.float32)  # affine-warped H&E
    corr, inl = None, None
    if len(t) >= MIN_AFFINE_INLIERS:
        corr, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_px,
                                         maxIters=5000, confidence=0.995, refineIters=20)
    if corr is not None and inl is not None and int(inl.sum()) >= MIN_AFFINE_INLIERS:
        info.update(n_inliers=int(inl.sum()), mode="affine")
    elif len(t) < MIN_TRANSLATION_TILES:
        return matrix_full, info
    else:
        med = np.median(t[["dx", "dy"]].values, axis=0)
        corr = np.array([[1, 0, med[0]], [0, 1, med[1]]], np.float64)
        info.update(n_inliers=int(len(t)), mode="translation")
    info["corr_shift_um"] = float(np.hypot(*np.median(t[["dx", "dy"]].values, axis=0)) * step * UM_PER_PX)
    return compose_correction(matrix_full, corr, step), info


# ============================================================================
# pose
# ============================================================================
def _seed_matrix(fixed_mask, moving_mask, flip_major: float, rot_deg: float = 0.0):
    center_f, basis_f, extents_f = core.pca_frame(fixed_mask)
    center_m, basis_m, extents_m = core.pca_frame(moving_mask)
    major = basis_m[:, 0] * flip_major
    minor = np.array([-major[1], major[0]])
    basis_m_c = np.column_stack([major, minor])
    scale = np.diag(extents_f / np.maximum(extents_m, 1e-6))
    affine = basis_f @ scale @ basis_m_c.T
    if rot_deg:
        th = np.deg2rad(rot_deg)
        affine = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ affine
    translation = center_f - affine @ center_m
    return np.hstack([affine, translation[:, None]])


def pose_hypotheses(fixed_cands, moving_cands, sweep: bool):
    rotations = list(np.arange(0.0, 360.0, POSE_SWEEP_DEG)) if sweep else [0.0]
    hyps = []
    for fname, fmask in fixed_cands.items():
        for mname, mmask in moving_cands.items():
            for flip in (1.0, -1.0):
                if sweep and flip < 0:
                    continue  # 180 deg is inside the sweep already
                for rot in rotations:
                    try:
                        seed = _seed_matrix(fmask, mmask, flip, rot)
                        pol = core.polish_affine_on_masks(fmask, mmask, seed)
                    except Exception:
                        continue
                    hyps.append(dict(fixed=fname, moving=mname, flip=int(flip), rot=float(rot),
                                     dice=float(pol["dice"]), matrix=np.asarray(pol["matrix"], float)))
    return hyps


def select_pose(inp: dict, reps: Reps) -> dict:
    fixed_shape = reps.tissue_full.shape[:2]
    fixed_step = core.choose_mask_step(fixed_shape)
    moving_step = core.choose_mask_step(reps.he_rgb.shape[:2])
    fixed_cands, _ = core.extract_fixed_mask_candidates_small(inp["mask_path"], fixed_step)
    moving_cands, _, _ = core.extract_he_mask_candidates_and_gray_small(reps.he_rgb, moving_step)

    hyps = pose_hypotheses(fixed_cands, moving_cands, sweep=False)
    best_dice = max(h["dice"] for h in hyps) if hyps else 0.0
    swept = False
    if best_dice < POSE_SWEEP_DICE:
        hyps += pose_hypotheses(fixed_cands, moving_cands, sweep=True)
        swept = True
        best_dice = max(h["dice"] for h in hyps)
    for h in hyps:
        h["matrix_full"] = core.scale_affine_to_fullres(h["matrix"], fixed_step, moving_step)
    eligible = [h for h in hyps if h["dice"] >= max(POSE_MIN_DICE, best_dice - POSE_DICE_SLACK)]
    if not eligible:
        eligible = [max(hyps, key=lambda h: h["dice"])]
    # de-duplicate near-identical matrices before the (cheap) content score
    uniq: list[dict] = []
    for h in sorted(eligible, key=lambda h: -h["dice"]):
        if not any(np.allclose(h["matrix_full"], u["matrix_full"], atol=1e-3) for u in uniq):
            uniq.append(h)
    # rotated variants: shape mismatch between modalities can leave the mask pose
    # several degrees off, beyond what tile correlation tolerates
    ys, xs = np.nonzero(reps.tissue_full[::16, ::16])
    c = np.array([xs.mean(), ys.mean()]) * 16.0
    variants = []
    for h in uniq:
        for rot in POSE_ROT_VARIANTS:
            th = np.deg2rad(rot)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            Rh = np.eye(3)
            Rh[:2, :2] = R
            Rh[:2, 2] = c - R @ c
            v = dict(h, rot=h["rot"] + rot, matrix_full=(Rh @ _h(h["matrix_full"]))[:2, :])
            variants.append(v)
    uniq = uniq + variants
    for h in uniq:
        tiles = run_stage("A0", reps, h["matrix_full"])
        h["n_ok"] = int(tiles.ok.sum())
        h["peak_med"] = float(tiles.peak.median()) if len(tiles) else 0.0
        h["tiles"] = tiles
    chosen = max(uniq, key=lambda h: (h["n_ok"], h["peak_med"], h["dice"]))
    dice_only = max(hyps, key=lambda h: h["dice"])
    return dict(chosen=chosen, n_hyps=len(hyps), n_scored=len(uniq), swept=swept, dice_only=dice_only)


# ============================================================================
# field
# ============================================================================
def kernel_field(tiles: pd.DataFrame, shape_at_step: tuple[int, int], step: int):
    """Confidence-weighted Nadaraya-Watson field on a GRID_STEP grid.

    Returns (field in full-res px, shape (gh, gw, 2)) and tiles with 'kept' and 'resid_um'.
    """
    g = GRID_STEP / step                   # step-px per grid cell
    gh, gw = int(shape_at_step[0] / g) + 1, int(shape_at_step[1] / g) + 1
    sigma_g = KERNEL_SIGMA_FULL / GRID_STEP
    t = tiles[tiles.ok].copy()
    t["resid_um"] = np.nan
    kept = np.ones(len(t), bool)
    gy_all = np.clip((t.cy.values / g).round().astype(int), 0, gh - 1)
    gx_all = np.clip((t.cx.values / g).round().astype(int), 0, gw - 1)

    def regress(sel: np.ndarray):
        num = np.zeros((gh, gw, 2), np.float64)
        den = np.zeros((gh, gw), np.float64)
        w = t.peak.values[sel]
        np.add.at(den, (gy_all[sel], gx_all[sel]), w)
        np.add.at(num, (gy_all[sel], gx_all[sel], 0), w * t.dx.values[sel])
        np.add.at(num, (gy_all[sel], gx_all[sel], 1), w * t.dy.values[sel])
        den_s = ndi.gaussian_filter(den, sigma_g, truncate=4.0)
        num_s = np.stack([ndi.gaussian_filter(num[..., k], sigma_g, truncate=4.0) for k in range(2)], -1)
        field = np.zeros_like(num_s)
        good = den_s > den_s.max() * 1e-4
        field[good] = num_s[good] / den_s[good][:, None]
        if good.any() and not good.all():
            idx = ndi.distance_transform_edt(~good, return_distances=False, return_indices=True)
            field = field[idx[0], idx[1]]
        return field

    field = None
    for _ in range(3):
        if kept.sum() < MIN_TILES:
            break
        field = regress(kept)
        pred = field[gy_all, gx_all]
        resid = np.hypot(t.dx.values - pred[:, 0], t.dy.values - pred[:, 1]) * step * UM_PER_PX
        t["resid_um"] = resid
        r = resid[kept]
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        new_kept = resid <= max(OUTLIER_MAD * mad, OUTLIER_FLOOR_UM)
        if new_kept.sum() < MIN_TILES or np.array_equal(new_kept, kept):
            break
        kept = new_kept
    t["kept"] = kept if field is not None else False
    if field is not None and kept.sum() >= MIN_TILES:
        field = regress(kept)
    tiles = tiles.merge(t[["cx", "cy", "kept", "resid_um"]], on=["cx", "cy"], how="left")
    tiles["kept"] = tiles["kept"].fillna(False).astype(bool)
    return (None if field is None else field * step), tiles


def field_jacobian_stats(field_full_px: np.ndarray) -> tuple[float, float]:
    """(p95 |log J|, folded fraction) of the field on its own grid."""
    dux_dx = np.gradient(field_full_px[..., 0], GRID_STEP, axis=1)
    dux_dy = np.gradient(field_full_px[..., 0], GRID_STEP, axis=0)
    duy_dx = np.gradient(field_full_px[..., 1], GRID_STEP, axis=1)
    duy_dy = np.gradient(field_full_px[..., 1], GRID_STEP, axis=0)
    J = (1 + dux_dx) * (1 + duy_dy) - dux_dy * duy_dx
    folded = float((J <= 0).mean())
    logj = np.abs(np.log(np.clip(J, 1e-6, None)))
    return float(np.percentile(logj, 95)), folded


def field_transform(field_full_px: np.ndarray) -> sitk.Transform:
    img = sitk.GetImageFromArray(np.ascontiguousarray(field_full_px.astype(np.float64)), isVector=True)
    img.SetSpacing((float(GRID_STEP), float(GRID_STEP)))
    return sitk.DisplacementFieldTransform(img)


# ============================================================================
# region
# ============================================================================
def stage_dirs(out_dir: Path) -> dict[str, Path]:
    """Where --stages writes the pose-only and refit-only images of the same run."""
    return {"pose": out_dir / "stages" / "pose", "refit": out_dir / "stages" / "refit"}


def process_region(region: str, out_dir: Path, evaluate: bool, sitk_threads: int | None,
                   stages: bool = False, panel: str = PANEL) -> dict:
    """Pose, affine refits and field in one execution.  With `stages`, the pose-only and
    refit-only affines of this execution are also written as full-resolution images."""
    t0 = time.time()
    if sitk_threads:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(sitk_threads))
    inp = region_inputs(region, panel)
    he_rgb = core.load_he_rgb(inp["he_path"])
    tissue = core.load_single_channel(inp["mask_path"]) > 0
    dapi_full = core.load_single_channel(inp["dapi_path"])
    marker_full = {m: core.load_single_channel(inp["markers"][m]) for m in STRUCTURAL_MARKERS[panel] if m in inp["markers"]}
    reps = Reps(he_rgb, dapi_full, tissue, marker_full)
    fixed_shape = tissue.shape[:2]
    row: dict = dict(region_id=region, canvas_h=fixed_shape[0], canvas_w=fixed_shape[1], code_sha256=CODE_SHA256)

    # --- pose (mask polish + coarse content score)
    pose = select_pose(inp, reps)
    ch = pose["chosen"]
    M = ch["matrix_full"]
    row.update(pose_fixed=ch["fixed"], pose_moving=ch["moving"], pose_flip=ch["flip"], pose_rot=ch["rot"],
               pose_dice=ch["dice"], pose_n_ok=ch["n_ok"], pose_peak_med=ch["peak_med"],
               pose_n_hyps=pose["n_hyps"], pose_n_scored=pose["n_scored"], pose_swept=pose["swept"],
               pose_changed_vs_dice=bool(not np.allclose(M, pose["dice_only"]["matrix_full"])),
               dice_only_dice=pose["dice_only"]["dice"])

    def mask_dice(matrix):
        fm = reps.fixed_mask(16)
        mm = warp_moving(reps.he_mask(16), matrix, 16, fm.shape, nearest=True)
        return float(core.soft_dice(fm, mm))

    # --- coarse-to-fine affine refits, each verified by re-measuring the tiles
    row["pose_matrix"] = np.array2string(M, precision=6, separator=",", max_line_width=1000)
    row["dice_pose"] = mask_dice(M)

    def shift_med(tiles):
        ok = tiles.ok
        return float((np.hypot(tiles.dx, tiles.dy)[ok] * tiles.step.iloc[0] * UM_PER_PX).median()) if ok.any() else float("nan")

    M_pose = M.copy()
    for name in REFIT_ORDER:
        cfg = STAGES[name]
        tiles = ch["tiles"] if name == "A0" else run_stage(name, reps, M)
        n_applied = 0
        for _ in range(REFIT_MAX_ITER):
            M_new, info = refit_affine(tiles, M, cfg["step"], cfg["ransac_px"])
            if info["mode"] == "none":
                break
            tiles_new = run_stage(name, reps, M_new)
            better = (int(tiles_new.ok.sum()) >= 0.8 * int(tiles.ok.sum()) and shift_med(tiles_new) < shift_med(tiles)) \
                or int(tiles_new.ok.sum()) > int(tiles.ok.sum())
            if not better:
                break
            M, tiles, n_applied = M_new, tiles_new, n_applied + 1
            if shift_med(tiles) < 0.5 * cfg["step"] * UM_PER_PX:
                break
        row.update({f"{name}_n_tiles": int(len(tiles)), f"{name}_n_ok": int(tiles.ok.sum()),
                    f"{name}_inliers": info.get("n_inliers", 0), f"{name}_mode": info.get("mode", "none"),
                    f"{name}_shift_um": shift_med(tiles), f"{name}_applied": n_applied,
                    f"{name}_peak_med": float(tiles.peak.median()) if len(tiles) else float("nan"),
                    f"{name}_dice": mask_dice(M)})
    row["affine_matrix"] = np.array2string(M, precision=6, separator=",", max_line_width=1000)

    # --- fine tiles and field
    step_b = STAGES["B"]["step"]
    tiles_b = run_stage("B", reps, M)
    field, tiles_b = kernel_field(tiles_b, reps.comp(step_b).shape, step_b)
    row.update(B_n_tiles=int(len(tiles_b)), B_n_ok=int(tiles_b.ok.sum()), B_n_kept=int(tiles_b.kept.sum()),
               B_peak_med=float(tiles_b.peak[tiles_b.ok].median()) if tiles_b.ok.any() else float("nan"),
               B_shift_med_um=float((np.hypot(tiles_b.dx, tiles_b.dy)[tiles_b.kept] * step_b * UM_PER_PX).median())
               if tiles_b.kept.any() else float("nan"),
               B_resid_med_um=float(tiles_b.resid_um[tiles_b.kept].median()) if tiles_b.kept.any() else float("nan"))

    # --- region-level guard on the final field, at the fine step
    fixed_b = reps.comp(step_b)
    fmask_b = reps.fixed_mask(step_b)
    hema_aff = warp_moving(reps.dark(step_b), M, step_b, fixed_b.shape)
    mmask_aff = warp_moving(reps.he_mask(step_b), M, step_b, fixed_b.shape, nearest=True)
    before = masked_stats(fixed_b, hema_aff, fmask_b)
    dice_aff = float(core.soft_dice(fmask_b, mmask_aff))
    accepted, reason, after, dice_loc = False, "too_few_tiles", before, dice_aff
    enough = field is not None and tiles_b.kept.sum() >= max(MIN_TILES, MIN_KEPT_FRAC * len(tiles_b))
    if enough and np.percentile(np.hypot(field[..., 0], field[..., 1]) * UM_PER_PX, 95) > MAX_FIELD_P95_UM:
        enough, reason = False, "field_too_large"
    if enough:
        logj95, folded = field_jacobian_stats(field)
        row.update(field_logj_p95=logj95, field_folded_frac=folded)
        if logj95 > MAX_FIELD_LOGJ_P95 or folded > 0:
            enough, reason = False, "field_distorting"
    if enough:
        ftx = field_transform(field)
        hema_loc = core.resample_array_with_transform(hema_aff, step_b, ftx, fixed_b.shape, step_b)
        mmask_loc = core.resample_array_with_transform(mmask_aff, step_b, ftx, fixed_b.shape, step_b,
                                                       interpolator=sitk.sitkNearestNeighbor)
        after = masked_stats(fixed_b, hema_loc, fmask_b)
        dice_loc = float(core.soft_dice(fmask_b, mmask_loc))
        corr_ok = not (np.isfinite(before["corr"]) and np.isfinite(after["corr"])) or \
            after["corr"] >= before["corr"] - GATE_CORR_DROP
        accepted = dice_loc >= dice_aff - GATE_DICE_DROP and after["mae"] <= before["mae"] + GATE_MAE_RISE and corr_ok
        reason = "accepted" if accepted else "guard_rejected"
    row.update(field_accepted=accepted, field_reason=reason, gate_dice_affine=dice_aff, gate_dice_local=dice_loc,
               gate_mae_affine=before["mae"], gate_mae_local=after["mae"],
               gate_corr_affine=before["corr"], gate_corr_local=after["corr"])
    if field is not None:
        mag = np.hypot(field[..., 0], field[..., 1]) * UM_PER_PX
        row.update(field_mag_med_um=float(np.median(mag)), field_mag_p95_um=float(np.percentile(mag, 95)))

    # --- full-resolution output: one resample through affine(field(p))
    affine_tx = core.affine_to_sitk_resample_transform(M)
    if accepted:
        tx = sitk.CompositeTransform(2)
        tx.AddTransform(affine_tx)
        tx.AddTransform(field_transform(field))
    else:
        tx = affine_tx
    warped = core.resample_rgb_fullres(he_rgb, fixed_shape, tx)
    out_path = out_dir / f"{region}.tif"
    tifffile.imwrite(str(out_path), warped, photometric="rgb")
    del warped
    row["output_path"] = str(out_path)
    tdir = out_dir / "transforms"
    tdir.mkdir(exist_ok=True)
    np.savez_compressed(tdir / f"{region}.npz", pose_matrix=M_pose, affine_matrix=M,
                        field=(field if field is not None else np.zeros((0, 0, 2))).astype(np.float32),
                        field_accepted=accepted, grid_step=GRID_STEP, code_sha256=CODE_SHA256)
    if stages:
        for name, matrix in (("pose", M_pose), ("refit", M)):
            d = stage_dirs(out_dir)[name]
            d.mkdir(parents=True, exist_ok=True)
            img = core.resample_rgb_fullres(he_rgb, fixed_shape, core.affine_to_sitk_resample_transform(matrix))
            tifffile.imwrite(str(d / f"{region}.tif"), img, photometric="rgb")
            del img
            row[f"{name}_output"] = str(d / f"{region}.tif")

    # --- QC figure
    try:
        save_qc(out_dir / "qc" / f"{region}.png", reps, M_pose, tx, tiles_b, field, step_b)
    except Exception as exc:  # QC must never fail the region
        row["qc_error"] = f"{type(exc).__name__}: {exc}"

    if evaluate:
        row.update(evaluate_output(inp, out_path))
    row["seconds"] = round(time.time() - t0, 1)
    return row


def evaluate_output(inp: dict, out_path: Path) -> dict:
    import taper_benchmark as bench
    res: dict = {}
    try:
        res.update(bench.conventional_metrics(out_path, inp["dapi_path"], inp["mask_path"]))
    except Exception as exc:
        res["conv_error"] = f"{type(exc).__name__}: {exc}"
    try:
        ev = {k: str(v) for k, v in inp["markers"].items()}
        res.update(bench.boundary_offset_metrics(out_path, ev, inp["dapi_path"], inp["mask_path"]))
    except Exception as exc:
        res["bnd_error"] = f"{type(exc).__name__}: {exc}"
    try:
        res.update(bench.deformation_metrics(out_path, inp["he_path"]))
    except Exception as exc:
        res["deform_error"] = f"{type(exc).__name__}: {exc}"
    try:
        res.update(bench.seam_metrics(out_path))
    except Exception as exc:
        res["seam_error"] = f"{type(exc).__name__}: {exc}"
    keep = ("mask_coverage", "soft_dice", "cd10_bnd_med_um", "cd10_bnd_n", "muc1_bnd_med_um", "muc1_bnd_n",
            "abs_logJ_med", "bending_energy", "fold_frac", "deform_inliers", "seam_score", "seam_grid_consistent",
            "conv_error", "bnd_error", "deform_error", "seam_error")
    return {k: res[k] for k in keep if k in res}


def save_qc(path: Path, reps: Reps, M_pose, tx_final, tiles_b, field, step_b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    s = 16
    d = reps.comp(s)
    h_pose = warp_moving(reps.dark(s), M_pose, s, d.shape)
    h_fin = core.resample_array_with_transform(reps.dark(s), s, tx_final, d.shape, s)
    fig, axes = plt.subplots(1, 4, figsize=(16, 9))
    axes[0].imshow(np.dstack([d, h_pose, d]))
    axes[0].set_title("pose affine: CODEX magenta / H&E darkness green", fontsize=9)
    axes[1].imshow(np.dstack([d, h_fin, d]))
    axes[1].set_title("final: CODEX magenta / H&E darkness green", fontsize=9)
    ax = axes[2]
    ax.imshow(d, cmap="gray")
    f = s / step_b
    kept, rej = tiles_b[tiles_b.kept], tiles_b[tiles_b.ok & ~tiles_b.kept]
    if len(kept):
        ax.quiver(kept.cx / f, kept.cy / f, kept.dx, -kept.dy, kept.peak, angles="xy", scale_units="xy",
                  scale=0.5 * f, width=0.006, cmap="autumn")
    if len(rej):
        ax.scatter(rej.cx / f, rej.cy / f, s=8, c="#3F7CAC", marker="x")
    ax.set_title(f"stage B tiles kept {len(kept)} / rejected {len(rej)} (arrows x2)", fontsize=9)
    ax = axes[3]
    if field is not None:
        mag = np.hypot(field[..., 0], field[..., 1]) * UM_PER_PX
        tm = cv2.resize(reps.fixed_mask(GRID_STEP), (mag.shape[1], mag.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        shown = np.where(tm, mag, np.nan)
        vmax = max(1.0, float(np.nanpercentile(shown, 99))) if tm.any() else 1.0
        im = ax.imshow(shown, cmap="magma", vmin=0, vmax=vmax)
        plt.colorbar(im, ax=ax, fraction=0.04, label="|d| (µm)")
    ax.set_title("residual field inside tissue (µm)", fontsize=9)
    for a in axes:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ============================================================================
# driver
# ============================================================================
def _run(args_tuple):
    region, out_dir, evaluate, sitk_threads, stages, panel = args_tuple
    try:
        return process_region(region, out_dir, evaluate, sitk_threads, stages, panel)
    except Exception as exc:
        return dict(region_id=region, error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-1500:])


def ledger_reference(regions: list[str], panel: str = PANEL) -> pd.DataFrame:
    """Frozen-arm and PALOM endpoint values for the same regions, from the paper ledger."""
    if not LEDGER.exists():
        return pd.DataFrame({"region_id": regions})
    d = pd.read_parquet(LEDGER)
    d = d[(d.panel == panel) & d.region_id.isin(regions)]
    cols = ["mask_coverage", "cd10_bnd_med_um", "muc1_bnd_med_um", "abs_logJ_med"]
    out = pd.DataFrame({"region_id": regions})
    for method, tag in (("taper_he", "v1"), ("palom", "palom")):
        sub = d[d.method == method].set_index("region_id")[cols].add_suffix(f"_{tag}")
        out = out.merge(sub, left_on="region_id", right_index=True, how="left")
    return out


def report(out_dir: Path) -> str:
    """Patient-level paired comparison of v2 against every ledger arm, Table-1 style."""
    import taper_benchmark as bench
    from scipy.stats import wilcoxon
    summ = pd.read_csv(out_dir / "summary.csv")
    summ = summ[summ.get("error", pd.Series(index=summ.index, dtype=object)).isna()] if "error" in summ else summ
    led = pd.read_parquet(LEDGER)
    led = led[led.panel == PANEL]
    pm = bench.patient_map()[["region_id", "patient_id"]]
    endpoints = [("cd10_bnd_med_um", "CD10 offset (um)", "lower"), ("muc1_bnd_med_um", "MUC1 offset (um)", "lower"),
                 ("abs_logJ_med", "median |log J|", "lower"), ("mask_coverage", "coverage", "higher"),
                 ("seam_score", "seam score", "lower")]
    # deformation reliability gate, as in the benchmark: fewer than 100 inliers -> not measurable
    for frame in (summ, led):
        if "deform_inliers" in frame.columns and "abs_logJ_med" in frame.columns:
            frame.loc[frame.deform_inliers.isna() | (frame.deform_inliers < 100), "abs_logJ_med"] = np.nan
    seam_path = out_dir / "seam.csv"
    if seam_path.exists() and "seam_score" not in summ.columns:
        summ = summ.merge(pd.read_csv(seam_path)[["region_id", "seam_score"]], on="region_id", how="left")
    elif seam_path.exists():
        extra = pd.read_csv(seam_path).set_index("region_id")["seam_score"]
        summ["seam_score"] = summ.seam_score.fillna(summ.region_id.map(extra))
    v2 = summ[["region_id"] + [e for e, _, _ in endpoints if e in summ.columns]].copy()
    v2["method"] = "taper_v2"
    frames = [v2] + [led[led.method == m][["region_id", "method"] + [e for e, _, _ in endpoints if e in led.columns]]
                     for m in bench.METHODS]
    table = pd.concat(frames, ignore_index=True).merge(pm, on="region_id", how="left")
    table = table[table.region_id.isin(v2.region_id)]
    lines = [f"TAPER v2 vs ledger arms on {v2.region_id.nunique()} regions, {table.patient_id.nunique()} patients",
             "regional median (IQR) per method, then patient-paired within-patient median difference (v2 - arm), Wilcoxon p, Holm over the 4 arms", ""]
    for col, label, better in endpoints:
        if col not in table.columns:
            continue
        lines.append(f"== {label} ({'lower' if better == 'lower' else 'higher'} is better)")
        for m in ["taper_v2", *bench.METHODS]:
            x = table[table.method == m][col].dropna()
            extra = f"  regions<0.5: {int((x < 0.5).sum())}" if col == "mask_coverage" else ""
            lines.append(f"  {m:14s} n={len(x):3d}  {x.median():.4f} ({x.quantile(.25):.4f}-{x.quantile(.75):.4f}){extra}")
        per = table.dropna(subset=[col]).groupby(["patient_id", "method"])[col].median().unstack()
        rows = []
        for m in bench.METHODS:
            if m not in per.columns or "taper_v2" not in per.columns:
                continue
            pair = per[["taper_v2", m]].dropna()
            d = pair["taper_v2"] - pair[m]
            p = wilcoxon(d).pvalue if (d != 0).any() and len(d) >= 6 else float("nan")
            rows.append((m, len(d), float(d.median()), int((d < 0).sum()) if better == "lower" else int((d > 0).sum()), p))
        ps = np.array([r[4] for r in rows], float)
        order = np.argsort(ps)
        holm = np.full(len(ps), np.nan)
        for rank, i in enumerate(order):
            if np.isfinite(ps[i]):
                holm[i] = min(1.0, ps[i] * (len(ps) - rank))
        holm = np.maximum.accumulate(holm[order])[np.argsort(order)] if len(ps) else holm
        for (m, n, md, nb, p), h in zip(rows, holm):
            lines.append(f"  v2 - {m:14s} patients={n:2d}  median diff={md:+.4f}  v2 better in {nb}/{n}  p={p:.2e}  Holm p={h:.2e}")
        lines.append("")
    text = "\n".join(lines)
    (out_dir / "report.txt").write_text(text)
    return text


def ablation_tables(out_dir: Path, cache_dir: Path, workers: int = 8) -> str:
    """Three-stage ablation of ONE execution (--stages): mask pose, tile affine refits,
    final output.  Offsets are nuclear-profile offsets at the fixed CODEX wall anchors
    accepted under all three stages (the same anchor code as the method comparison),
    region median with at least 100 common anchors, then patient-level paired tests
    with Holm over the six comparisons (three stage pairs x two markers).  Writes
    gate_ablation/{common_anchor_region_values,gate_tests,gate_decisions,retention}.csv,
    the layout build_figures.py reads for Fig 1d."""
    import taper_analysis as ta
    import taper_benchmark as bench
    from concurrent.futures import ProcessPoolExecutor, as_completed
    summ = pd.read_csv(out_dir / "summary.csv")
    manifest_path = cache_dir / "analysis" / "cohort_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} (run taper_analysis.py cohort first)")
    manifest = pd.read_csv(manifest_path)
    manifest = manifest[manifest.panel == PANEL]
    summ = summ[summ.region_id.isin(manifest.region_id)]
    if "error" in summ.columns and summ.error.notna().any():
        raise ValueError(f"regions with errors: {sorted(summ.region_id[summ.error.notna()])}")
    missing = set(manifest.region_id) - set(summ.region_id)
    for col in ("pose_output", "refit_output", "code_sha256"):
        if col not in summ.columns or summ[col].isna().any():
            raise ValueError(f"summary lacks {col}; rerun the arm with --stages")
    if missing or summ.code_sha256.nunique() != 1:
        raise ValueError(f"not one execution of one code version: missing={sorted(missing)}, "
                         f"code versions={summ.code_sha256.unique().tolist()}")
    out = cache_dir / "analysis" / "gate_ablation"
    anchor_dir = out / "anchors"
    anchor_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(PANEL, r.region_id, [dict(method="affine", output_path=r.pose_output),
                                   dict(method="refit", output_path=r.refit_output),
                                   dict(method="gated", output_path=r.output_path)], str(anchor_dir))
             for r in summ.itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(ta.anchor_region, t) for t in tasks]
        for f in as_completed(futures):
            status = f.result()
            if status.get("errors"):
                raise RuntimeError(f"anchors failed: {status}")
    modes = ("affine", "refit", "gated")
    rows, retention = [], []
    for r in summ.itertuples():
        z = pd.read_parquet(anchor_dir / f"{PANEL}_{r.region_id}.parquet")
        if z.empty:   # no marker wall samples in this region
            continue
        for marker, g in z.groupby("marker"):
            lag = g.pivot(index="anchor_id", columns="method", values="lag_um")
            acc = g.pivot(index="anchor_id", columns="method", values="accepted").fillna(False).astype(bool)
            common = acc[list(modes)].all(axis=1)
            for mode in modes:
                retention.append(dict(region_id=r.region_id, marker=marker, method=mode, n_fixed=len(lag),
                                      n_accepted=int(acc[mode].sum()), n_common=int(common.sum())))
                rows.append(dict(panel=PANEL, region_id=r.region_id, method=mode, marker=marker, status="ok",
                                 n_common=int(common.sum()),
                                 offset=float(lag.loc[common, mode].abs().median()) if common.sum() >= 100 else np.nan))
    d = pd.DataFrame(rows).merge(manifest[["region_id", "patient_id"]], on="region_id", how="left")
    d.to_csv(out / "common_anchor_region_values.csv", index=False)
    pd.DataFrame(retention).to_csv(out / "retention.csv", index=False)
    tests = pd.concat([bench.stats(PANEL, ("offset",), table=d[d.marker == m], matched_regions=True, methods=modes)
                       .assign(marker=m) for m in ("CD10", "MUC1")], ignore_index=True)
    order = tests.p_raw.sort_values().index
    running = 0.0
    for rank, i in enumerate(order):   # Holm over the six stage comparisons
        running = max(running, min(1.0, tests.loc[i, "p_raw"] * (len(order) - rank)))
        tests.loc[i, "p_holm_all_endpoints"] = running
    tests.to_csv(out / "gate_tests.csv", index=False)
    pd.DataFrame(dict(region_id=summ.region_id, accepted=summ.field_accepted.astype(bool),
                      reason=summ.field_reason)).to_csv(out / "gate_decisions.csv", index=False)
    (out / "protocol.json").write_text(pd.Series(dict(
        arm=str(out_dir), code_sha256=summ.code_sha256.iloc[0], n_regions=len(summ),
        stages="affine = mask pose, refit = after the tile affine refits, gated = final output",
        anchors="fixed CODEX wall anchors accepted under all three stages, >= 100 per region")).to_json(indent=2))
    cols = ["marker", "a", "b", "n_patients", "median_delta", "delta_lo", "delta_hi", "a_lower", "p_holm", "p_holm_all_endpoints"]
    return tests[cols].to_string(index=False) + f"\nfield kept in {int(summ.field_accepted.sum())}/{len(summ)} regions -> {out}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--report", action="store_true", help="patient-level comparison against the ledger arms")
    p.add_argument("--ablation-tables", action="store_true",
                   help="write Fig 1d ablation tables (pose / refit / final) into the TAPER_CACHE_DIR analysis cache")
    p.add_argument("--regions", nargs="+")
    p.add_argument("--dev", action="store_true", help=f"{len(DEV_REGIONS)}-region development subset")
    p.add_argument("--all", action="store_true", help="every region with a frozen-arm output")
    p.add_argument("--panel", choices=["60ch", "43ch"], default=PANEL)
    p.add_argument("--out_dir", type=Path, default=None, help="default: <benchmark>/<panel>/taper_v2")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sitk_threads", type=int, default=8)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--stages", action="store_true",
                   help="also write this run's pose-only and refit-only images to <out_dir>/stages/{pose,refit}/")
    a = p.parse_args()
    if a.out_dir is None:
        a.out_dir = LAB_ROOT / a.panel / "taper_v2"

    if a.report:
        print(report(a.out_dir))
        return 0
    if a.ablation_tables:
        import os
        cache = Path(os.environ.get("TAPER_CACHE_DIR", str(Path.home() / "AN/.cache/taper_v2")))
        print(ablation_tables(a.out_dir, cache, a.workers))
        return 0
    if a.regions:
        regions = a.regions
    elif a.dev:
        regions = DEV_REGIONS
    elif a.all:
        import taper_benchmark as bench
        regions = bench.cohort(a.panel).region_id.tolist()
    else:
        p.error("give --regions, --dev or --all")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = a.out_dir / "summary.csv"
    old = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    if not a.overwrite and len(old):
        done = set(old.region_id[old["error"].isna()]) if "error" in old.columns else set(old.region_id)
        regions = [r for r in regions if r not in done]
    print(f"{len(regions)} regions -> {a.out_dir}  code {CODE_SHA256}", flush=True)
    tasks = [(r, a.out_dir, not a.no_eval, a.sitk_threads, a.stages, a.panel) for r in regions]
    if a.workers > 1 and len(tasks) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for row in pool.imap_unordered(_run, tasks):
                _report(row)
                _write_summary(summary_path, row)
    else:
        for t in tasks:
            row = _run(t)
            _report(row)
            _write_summary(summary_path, row)
    return 0


def _report(row: dict):
    if "error" in row:
        print(f"[FAIL] {row['region_id']}: {row['error']}\n{row.get('trace', '')}", flush=True)
        return
    nan = float("nan")
    print(f"[ok] {row['region_id']} pose={row['pose_fixed']}/{row['pose_moving']} dice={row['pose_dice']:.3f} "
          f"A0={row['A0_mode']}x{row['A0_applied']}({row['A0_shift_um']:.0f}um) A1={row['A1_mode']}x{row['A1_applied']}({row['A1_shift_um']:.1f}um) "
          f"A2={row['A2_mode']}x{row['A2_applied']}({row['A2_shift_um']:.1f}um) "
          f"B={row['B_n_kept']}/{row['B_n_tiles']} peak={row['B_peak_med']:.2f} field={row['field_reason']} "
          f"cd10={row.get('cd10_bnd_med_um', nan):.2f} muc1={row.get('muc1_bnd_med_um', nan):.2f} "
          f"cov={row.get('mask_coverage', nan):.3f} logJ={row.get('abs_logJ_med', nan):.4f} {row['seconds']}s",
          flush=True)


def _write_summary(path: Path, row: dict):
    """Upsert one region row.  The file is re-read under a lock, so concurrent runs
    writing to the same arm no longer overwrite each other's rows."""
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        _write_summary_locked(path, old, [row])


def _write_summary_locked(path: Path, old: pd.DataFrame, rows: list[dict]):
    new = pd.DataFrame(rows).drop(columns=["trace"], errors="ignore")
    if len(old):
        old = old[~old.region_id.isin(new.region_id)]
    frame = pd.concat([old, new], ignore_index=True)
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith(("_v1", "_palom"))], errors="ignore")
    panel = "43ch" if "43ch" in str(path) else PANEL
    frame = frame.merge(ledger_reference(frame.region_id.tolist(), panel), on="region_id", how="left")
    frame.to_csv(path, index=False)


if __name__ == "__main__":
    sys.exit(main())
