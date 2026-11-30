#!/usr/bin/env python3
"""
Register H&E to 43-channel CODEX with a tissue-mask-first affine pipeline.

Why this exists:
  - ORB/feature matching is brittle for H&E vs CODEX.
  - Whole-section tissue silhouettes are much more reliable for coarse pose.
  - Once the section is in the right pose, the warped H&E is usually at least
    globally sensible even when image features are cross-modality.

Pipeline:
  1. Load CODEX tissue mask (fixed) and derive an H&E tissue mask (moving)
  2. Estimate an affine from mask geometry using PCA axes + section extents
  3. Polish that affine directly on the downsampled masks with soft Dice
  4. Run conservative local refinement with a multimodal mutual-information metric
  5. Warp full-resolution H&E into CODEX space and save QC

Dependencies:
  pip install tifffile numpy scipy scikit-image matplotlib opencv-python

Example:
  python register_he_to_codex_43.py \
    --sample 012523S1 --area Area1
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import tifffile
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from skimage.color import rgb2hed, rgb2hsv
from skimage.exposure import equalize_adapthist
from skimage.filters import threshold_otsu
from skimage.morphology import closing, disk, opening


DEFAULT_ROOT = Path("/media/arunavanag/data1/Lupus_Nephritis_43ch")
DEFAULT_HE_DIR = Path("/home/arunavanag/lab_data/Lupus_Nephritis_43ch/HE_images_normalized")
DEFAULT_DAPI_DIR = DEFAULT_ROOT / "Corrected_DAPI_composites"
DEFAULT_CODEX_DIR = DEFAULT_ROOT / "Normalized_composites"
DEFAULT_TISSUE_MASK_DIR = DEFAULT_ROOT / "tissue_composite_masks"
DEFAULT_OUT_DIR = DEFAULT_ROOT / "HE_images_normalized_aligned"

CODEX_MARKERS = ["CD10", "Claudin1", "MUC1", "CD138"]
NORMALIZED_HE_PREFIX_PRIORITY = {
    "blue_recolor_refnatural_b050_": 0,
    "reinhard_masked_": 1,
}
TRAILING_UNDERSCORE_HE_SAMPLE_AREAS = {("03232023S2", "Area2")}
DAPI_FALLBACK_SAMPLE_AREAS = {("112222S2", "Area1")}
CODEX_SHAPE_FIT_SAMPLE_AREAS = {
    ("112222S1", "Area1"),
    ("112222S1", "Area2"),
    ("112222S1", "Area3"),
}


def parse_sample_area(name: str):
    stem = Path(name).stem
    for prefix in NORMALIZED_HE_PREFIX_PRIORITY:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break

    match = re.search(r"(?:LuN_)?(.+?)_(Area\d+)$", stem)
    if match:
        return match.group(1), match.group(2)

    match = re.search(r"(?:LuN_)?(.+?)_(Area\d+)_+$", stem)
    if not match or (match.group(1), match.group(2)) not in TRAILING_UNDERSCORE_HE_SAMPLE_AREAS:
        return None, None
    return match.group(1), match.group(2)


def he_image_priority(path: Path):
    for prefix, priority in NORMALIZED_HE_PREFIX_PRIORITY.items():
        if path.stem.startswith(prefix):
            return priority
    return 0


def find_codex_channel(codex_sa_dir: Path, marker: str):
    marker_key = marker.lower().replace("-", "")
    for path in sorted(codex_sa_dir.glob("*.tif")):
        channel_key = path.name.split("_", 1)[0].lower().replace("-", "")
        if channel_key == marker_key:
            return path
    return None


def find_codex_dapi(codex_sa_dir: Path, sample: str, area: str, dataset_token: str = "LuN"):
    exact = codex_sa_dir / f"DAPI_UV_1_{dataset_token}_{sample}_{area}.tif"
    if exact.exists():
        return exact
    matches = sorted(codex_sa_dir.glob(f"DAPI*_{dataset_token}_{sample}_{area}.tif"))
    if matches:
        return matches[0]
    return None


def find_tissue_mask(tissue_mask_dir: Path, sample: str, area: str, dataset_token: str = "LuN"):
    exact = tissue_mask_dir / f"DAPI_UV_1_{dataset_token}_{sample}_{area}.tif"
    if exact.exists():
        return exact
    for path in tissue_mask_dir.glob(f"*{sample}_{area}.tif"):
        return path
    return None


def find_pairs(
    dapi_dir: Path,
    codex_dir: Path,
    he_dir: Path,
    tissue_mask_dir: Path,
    dataset_token: str = "LuN",
):
    pairs = []
    seen = set()
    for he_path in sorted(he_dir.glob("*.tif"), key=lambda p: (he_image_priority(p), p.name)):
        sample, area = parse_sample_area(he_path.name)
        if not sample:
            continue

        key = (sample, area)
        if key in seen:
            continue

        tissue_mask_path = find_tissue_mask(tissue_mask_dir, sample, area, dataset_token)
        if tissue_mask_path is None:
            continue

        codex_sa_dir = codex_dir / sample / area
        if not codex_sa_dir.exists():
            continue

        dapi_path = dapi_dir / f"DAPI_UV_1_{dataset_token}_{sample}_{area}.tif"
        if not dapi_path.exists() and (sample, area) in DAPI_FALLBACK_SAMPLE_AREAS:
            dapi_path = find_codex_dapi(codex_sa_dir, sample, area, dataset_token)
        if dapi_path is None or not dapi_path.exists():
            continue

        marker_paths = {}
        for marker in CODEX_MARKERS:
            path = find_codex_channel(codex_sa_dir, marker)
            if path is not None:
                marker_paths[marker] = path

        pairs.append((sample, area, he_path, dapi_path, tissue_mask_path, marker_paths))
        seen.add(key)
    return pairs


def load_single_channel(path: Path):
    arr = tifffile.imread(str(path))
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr[0]
        else:
            arr = arr[..., 0]
    return arr


def tiff_shape_hw(path: Path):
    with tifffile.TiffFile(str(path)) as tif:
        shape = tif.pages[0].shape
    if len(shape) == 2:
        return int(shape[0]), int(shape[1])
    if len(shape) == 3 and shape[0] in (1, 3, 4):
        return int(shape[1]), int(shape[2])
    if len(shape) >= 2:
        return int(shape[0]), int(shape[1])
    raise ValueError(f"Unexpected TIFF shape for {path}: {shape}")


def codex_shapes_need_fit(fixed_shape_hw, dapi_path: Path, marker_paths):
    expected = tuple(map(int, fixed_shape_hw))
    channel_shapes = {"DAPI": tiff_shape_hw(dapi_path)}
    for marker, path in sorted(marker_paths.items()):
        channel_shapes[marker] = tiff_shape_hw(path)
    needs_fit = any(shape != expected for shape in channel_shapes.values())
    return needs_fit, channel_shapes


def fit_to_shape(arr, target_shape_hw):
    if target_shape_hw is None:
        return arr

    target_h, target_w = map(int, target_shape_hw)
    arr = arr[:target_h, :target_w]
    pad_h = max(0, target_h - arr.shape[0])
    pad_w = max(0, target_w - arr.shape[1])
    if pad_h == 0 and pad_w == 0:
        return arr
    return np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant")


def load_he_rgb(path: Path):
    img = tifffile.imread(str(path))
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.ndim == 3 and img.shape[0] in (3, 4):
        img = np.transpose(img[:3], (1, 2, 0))
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    elif img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Unexpected H&E shape: {img.shape}")
    return img


def normalize01(arr):
    arr = arr.astype(np.float32)
    mn = float(arr.min())
    mx = float(arr.max())
    if mx <= mn:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)


def safe_otsu(arr, fallback_quantile=0.5):
    arr = np.asarray(arr, dtype=np.float32)
    values = arr[np.isfinite(arr)]
    if values.size == 0:
        return 0.0
    if np.allclose(values.min(), values.max()):
        return float(values.min())
    try:
        return float(threshold_otsu(values))
    except Exception:
        return float(np.quantile(values, fallback_quantile))


def label_areas(mask):
    labels, num = ndi.label(mask)
    if num == 0:
        return labels, np.array([], dtype=np.int64)
    areas = np.bincount(labels.ravel())[1:]
    return labels, areas


def keep_significant_components(mask, rel_min_area=0.01, abs_min_area=64):
    labels, areas = label_areas(mask)
    if areas.size == 0:
        return mask.astype(bool)
    keep_thresh = max(abs_min_area, int(np.ceil(areas.max() * rel_min_area)))
    keep = np.where(areas >= keep_thresh)[0] + 1
    return np.isin(labels, keep)


def keep_largest_component(mask):
    labels, areas = label_areas(mask)
    if areas.size == 0:
        return mask.astype(bool)
    keep = int(np.argmax(areas)) + 1
    return labels == keep


def mask_component_stats(mask):
    labels, areas = label_areas(mask)
    if areas.size == 0:
        return {
            "labels": labels,
            "areas": areas,
            "ids": [],
            "count": 0,
            "slices": [],
        }

    ids = (np.where(areas > 0)[0] + 1).tolist()
    return {
        "labels": labels,
        "areas": areas,
        "ids": ids,
        "count": len(ids),
        "slices": ndi.find_objects(labels),
    }


def boundary_points(mask):
    mask = mask.astype(bool)
    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.int32)
    eroded = ndi.binary_erosion(mask)
    boundary = mask & ~eroded
    pts = np.column_stack(np.where(boundary))
    if pts.size == 0:
        pts = np.column_stack(np.where(mask))
    return pts.astype(np.int32)


def bbox_gap_pixels(slice_a, slice_b):
    if slice_a is None or slice_b is None:
        return float("inf")

    y1a, y2a = slice_a[0].start, slice_a[0].stop - 1
    x1a, x2a = slice_a[1].start, slice_a[1].stop - 1
    y1b, y2b = slice_b[0].start, slice_b[0].stop - 1
    x1b, x2b = slice_b[1].start, slice_b[1].stop - 1

    dy = max(0, y1a - y2b - 1, y1b - y2a - 1)
    dx = max(0, x1a - x2b - 1, x1b - x2a - 1)
    return float(np.hypot(dx, dy))


def reconnect_nearby_components(mask, step: int,
                                max_bridge_fullres_px=320,
                                bridge_width_fullres_px=120):
    mask = mask.astype(bool)
    stats = mask_component_stats(mask)
    if stats["count"] <= 1:
        return mask, []

    max_gap = max(2, int(np.ceil(max_bridge_fullres_px / max(step, 1))))
    bridge_width = max(1, int(np.ceil(bridge_width_fullres_px / max(step, 1))))

    labels = stats["labels"]
    slices = stats["slices"]
    component_ids = stats["ids"]
    component_points = {}
    component_trees = {}
    candidate_edges = []

    for comp_id in component_ids:
        comp_mask = labels == comp_id
        pts_yx = boundary_points(comp_mask)
        pts_xy = pts_yx[:, ::-1].astype(np.float64)
        component_points[comp_id] = pts_xy
        component_trees[comp_id] = cKDTree(pts_xy)

    for idx_a, comp_a in enumerate(component_ids):
        slice_a = slices[comp_a - 1]
        pts_a = component_points[comp_a]
        if pts_a.shape[0] == 0:
            continue

        for comp_b in component_ids[idx_a + 1:]:
            slice_b = slices[comp_b - 1]
            if bbox_gap_pixels(slice_a, slice_b) > max_gap:
                continue

            tree_b = component_trees[comp_b]
            distances, indices = tree_b.query(pts_a, k=1)
            best_idx = int(np.argmin(distances))
            best_dist = float(distances[best_idx])
            if best_dist > max_gap:
                continue

            pt_a = component_points[comp_a][best_idx]
            pt_b = component_points[comp_b][int(indices[best_idx])]
            candidate_edges.append((best_dist, comp_a, comp_b, pt_a, pt_b))

    if not candidate_edges:
        return mask, []

    parent = {comp_id: comp_id for comp_id in component_ids}

    def find(comp_id):
        while parent[comp_id] != comp_id:
            parent[comp_id] = parent[parent[comp_id]]
            comp_id = parent[comp_id]
        return comp_id

    def union(comp_a, comp_b):
        root_a = find(comp_a)
        root_b = find(comp_b)
        if root_a == root_b:
            return False
        parent[root_b] = root_a
        return True

    bridged = mask.astype(np.uint8)
    bridges = []
    for distance, comp_a, comp_b, pt_a, pt_b in sorted(candidate_edges, key=lambda x: x[0]):
        if not union(comp_a, comp_b):
            continue
        x1, y1 = [int(v) for v in np.round(pt_a)]
        x2, y2 = [int(v) for v in np.round(pt_b)]
        cv2.line(bridged, (x1, y1), (x2, y2), color=1, thickness=bridge_width)
        bridges.append(
            {
                "component_a": int(comp_a),
                "component_b": int(comp_b),
                "distance_px": distance,
                "point_a_xy": [x1, y1],
                "point_b_xy": [x2, y2],
            }
        )

    if bridges:
        bridged = closing(bridged > 0, disk(max(1, bridge_width // 2)))
        bridged = ndi.binary_fill_holes(bridged)

    return bridged.astype(bool), bridges


def interval_gap(a_min, a_max, b_min, b_max):
    if a_max < b_min:
        return float(b_min - a_max)
    if b_max < a_min:
        return float(a_min - b_max)
    return 0.0


def component_projection_interval(mask, center, major, minor):
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    centered = pts - center
    proj_major = centered @ major
    proj_minor = centered @ minor
    return {
        "major_min": float(proj_major.min()),
        "major_max": float(proj_major.max()),
        "minor_min": float(proj_minor.min()),
        "minor_max": float(proj_minor.max()),
    }


def select_main_strip_components(mask, step: int):
    mask = mask.astype(bool)
    stats = mask_component_stats(mask)
    if stats["count"] <= 1:
        return mask.astype(np.float32), {
            "selected_component_ids": stats["ids"],
            "selected_component_count": stats["count"],
        }

    largest_id = int(np.argmax(stats["areas"])) + 1
    largest_mask = stats["labels"] == largest_id
    center_ref, basis_ref, extents_ref = pca_frame(largest_mask)
    major_ref = basis_ref[:, 0]
    minor_ref = basis_ref[:, 1]
    ref_interval = component_projection_interval(largest_mask, center_ref, major_ref, minor_ref)

    minor_tol = max(
        2.0,
        0.75 * float(extents_ref[1]),
        float(180.0 / max(step, 1)),
    )

    selected_ids = []
    selected_mask = np.zeros_like(mask, dtype=bool)
    for comp_id in stats["ids"]:
        comp_mask = stats["labels"] == comp_id
        comp_interval = component_projection_interval(comp_mask, center_ref, major_ref, minor_ref)
        if comp_interval is None:
            continue

        minor_gap = interval_gap(
            comp_interval["minor_min"],
            comp_interval["minor_max"],
            ref_interval["minor_min"],
            ref_interval["minor_max"],
        )
        if minor_gap <= minor_tol:
            selected_ids.append(int(comp_id))
            selected_mask |= comp_mask

    if not selected_ids:
        selected_ids = [largest_id]
        selected_mask = largest_mask

    return selected_mask.astype(np.float32), {
        "selected_component_ids": selected_ids,
        "selected_component_count": len(selected_ids),
    }


def prepare_tissue_mask_candidates(mask, step: int, cleanup_radius: int,
                                   rel_min_area=0.01, abs_min_area=64):
    raw = mask.astype(bool)
    significant = keep_significant_components(raw, rel_min_area=rel_min_area, abs_min_area=abs_min_area)
    if cleanup_radius > 0:
        significant = opening(significant, disk(max(1, cleanup_radius // 2)))
        significant = closing(significant, disk(cleanup_radius))

    significant = ndi.binary_fill_holes(significant)
    significant = keep_significant_components(significant, rel_min_area=rel_min_area, abs_min_area=abs_min_area)
    repaired_all, bridges = reconnect_nearby_components(significant, step=step)
    repaired_all = ndi.binary_fill_holes(repaired_all)
    repaired_all = keep_significant_components(
        repaired_all,
        rel_min_area=rel_min_area,
        abs_min_area=abs_min_area,
    )
    selected_union, selected_info = select_main_strip_components(repaired_all, step=step)
    selected_union = ndi.binary_fill_holes(selected_union > 0.5)
    largest_only = keep_largest_component(repaired_all)
    largest_only = ndi.binary_fill_holes(largest_only)

    candidates = {
        "largest": largest_only.astype(np.float32),
    }
    if selected_info["selected_component_count"] > 1:
        candidates["on_axis_union"] = selected_union.astype(np.float32)

    return candidates, {
        "raw_component_count": mask_component_stats(raw)["count"],
        "significant_component_count": mask_component_stats(significant)["count"],
        "repaired_component_count": mask_component_stats(repaired_all)["count"],
        "selected_component_count": int(selected_info["selected_component_count"]),
        "selected_component_ids": selected_info["selected_component_ids"],
        "candidate_names": list(candidates.keys()),
        "candidate_component_counts": {
            "largest": 1,
            "on_axis_union": int(selected_info["selected_component_count"]),
        },
        "bridges": bridges,
    }


def choose_mask_step(shape_hw, target_minor=350, target_major=4000):
    h, w = shape_hw
    step_minor = max(1, int(np.round(min(h, w) / target_minor)))
    step_major = max(1, int(np.ceil(max(h, w) / target_major)))
    return max(step_minor, step_major)


def extract_fixed_mask_candidates_small(tissue_mask_path: Path, step: int):
    mask = load_single_channel(tissue_mask_path) > 0
    mask = mask[::step, ::step]
    return prepare_tissue_mask_candidates(mask, step=step, cleanup_radius=2)


def extract_he_mask_candidates_and_gray_small(he_rgb, step: int):
    he_small = he_rgb[::step, ::step, :]
    rgb = he_small.astype(np.float32) / 255.0
    gray = rgb.mean(axis=2)
    sat = rgb2hsv(rgb)[..., 1]
    hed = rgb2hed(np.clip(rgb, 1e-6, 1.0))
    hematoxylin = normalize01(hed[..., 0])
    eosin = normalize01(hed[..., 1])

    gray_thr = min(0.98, safe_otsu(gray, 0.45) + 0.04)
    sat_thr = max(0.03, safe_otsu(sat, 0.60) * 0.80)
    hema_thr = max(0.08, safe_otsu(hematoxylin, 0.60) * 0.90)
    eosin_thr = max(0.08, safe_otsu(eosin, 0.60) * 0.90)

    mask = (
        ((gray < gray_thr) & (sat > sat_thr * 0.6))
        | (hematoxylin > hema_thr)
        | (eosin > eosin_thr)
    )
    mask &= gray < 0.995
    mask = opening(mask, disk(1))
    mask = closing(mask, disk(3))
    mask = ndi.binary_fill_holes(mask)
    candidates, mask_info = prepare_tissue_mask_candidates(mask, step=step, cleanup_radius=3)
    return candidates, gray.astype(np.float32), mask_info


def choose_mask_candidate(candidates, preferred_name: str):
    if preferred_name in candidates:
        return candidates[preferred_name]
    if "largest" in candidates:
        return candidates["largest"]
    first_key = next(iter(candidates))
    return candidates[first_key]


def pca_frame(binary_mask):
    ys, xs = np.where(binary_mask > 0)
    if xs.size < 10:
        raise ValueError("Not enough mask pixels for PCA")

    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    center = pts.mean(axis=0)
    centered = pts - center

    cov = np.cov(centered.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]

    major = vecs[:, 0] / np.linalg.norm(vecs[:, 0])
    minor = np.array([-major[1], major[0]])
    basis = np.column_stack([major, minor])

    proj_major = centered @ major
    proj_minor = centered @ minor
    extents = np.array([
        proj_major.max() - proj_major.min(),
        proj_minor.max() - proj_minor.min(),
    ])

    return center, basis, extents


def warp_affine(image, matrix_2x3, out_shape, interpolation=cv2.INTER_LINEAR):
    h, w = out_shape
    return cv2.warpAffine(
        image.astype(np.float32),
        matrix_2x3.astype(np.float32),
        (w, h),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def soft_dice(fixed, moving):
    inter = float((fixed * moving).sum())
    denom = float(fixed.sum() + moving.sum())
    if denom <= 0:
        return 0.0
    return 2.0 * inter / denom


def seed_affine_from_masks(fixed_mask_small, moving_mask_small):
    center_f, basis_f, extents_f = pca_frame(fixed_mask_small)
    center_m, basis_m, extents_m = pca_frame(moving_mask_small)

    best = None
    for flip_major in (1.0, -1.0):
        major = basis_m[:, 0] * flip_major
        minor = np.array([-major[1], major[0]])
        basis_m_candidate = np.column_stack([major, minor])

        scale = np.diag(extents_f / np.maximum(extents_m, 1e-6))
        affine_2x2 = basis_f @ scale @ basis_m_candidate.T
        translation = center_f - affine_2x2 @ center_m

        matrix = np.hstack([affine_2x2, translation[:, None]])
        warped = warp_affine(moving_mask_small, matrix, fixed_mask_small.shape)
        dice = soft_dice(fixed_mask_small, warped)

        if best is None or dice > best["dice"]:
            best = {
                "dice": dice,
                "matrix": matrix,
                "flip_major": int(flip_major),
            }

    return best


def polish_affine_on_masks(fixed_mask_small, moving_mask_small, seed_matrix, maxiter=80):
    fixed = fixed_mask_small.astype(np.float32)
    moving = moving_mask_small.astype(np.float32)
    seed_flat = seed_matrix.astype(np.float64).ravel()

    def loss(params):
        matrix = params.reshape(2, 3)
        warped = warp_affine(moving, matrix, fixed.shape)
        dice = soft_dice(fixed, warped)

        linear_delta = matrix[:, :2] - seed_matrix[:, :2]
        trans_delta = matrix[:, 2] - seed_matrix[:, 2]
        reg = 1e-4 * float((linear_delta ** 2).sum()) + 1e-6 * float((trans_delta ** 2).sum())
        return 1.0 - dice + reg

    result = minimize(
        loss,
        seed_flat,
        method="Powell",
        options={"maxiter": maxiter, "xtol": 1e-3, "ftol": 1e-4, "disp": False},
    )

    polished = result.x.reshape(2, 3)
    polished_dice = soft_dice(fixed, warp_affine(moving, polished, fixed.shape))
    seed_dice = soft_dice(fixed, warp_affine(moving, seed_matrix, fixed.shape))

    if not result.success or polished_dice < seed_dice:
        return {
            "success": False,
            "matrix": seed_matrix,
            "dice": seed_dice,
            "nit": int(getattr(result, "nit", 0)),
            "message": str(getattr(result, "message", "kept seed")),
        }

    return {
        "success": True,
        "matrix": polished,
        "dice": polished_dice,
        "nit": int(getattr(result, "nit", 0)),
        "message": str(getattr(result, "message", "")),
    }


def choose_best_coarse_masks(fixed_candidates, moving_candidates, fixed_mask_info, moving_mask_info):
    best = None

    for fixed_name, fixed_mask_small in fixed_candidates.items():
        for moving_name, moving_mask_small in moving_candidates.items():
            try:
                seed_info = seed_affine_from_masks(fixed_mask_small, moving_mask_small)
                polish_info = polish_affine_on_masks(
                    fixed_mask_small,
                    moving_mask_small,
                    seed_info["matrix"],
                )
            except Exception as exc:
                continue

            fixed_count = int(fixed_mask_info["candidate_component_counts"].get(fixed_name, 1))
            moving_count = int(moving_mask_info["candidate_component_counts"].get(moving_name, 1))
            score = (
                float(polish_info["dice"]),
                float(seed_info["dice"]),
                -float(fixed_count + moving_count),
            )

            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "fixed_name": fixed_name,
                    "moving_name": moving_name,
                    "fixed_mask": fixed_mask_small,
                    "moving_mask": moving_mask_small,
                    "seed_info": seed_info,
                    "polish_info": polish_info,
                }

    if best is None:
        raise RuntimeError("Could not find a valid coarse mask candidate pair")

    return best


def scale_affine_to_fullres(matrix_small, fixed_step: int, moving_step: int):
    scale = float(fixed_step) / float(moving_step)
    full = matrix_small.copy().astype(np.float64)
    full[:, :2] *= scale
    full[:, 2] *= float(fixed_step)
    return full


def inverse_affine(matrix_2x3):
    full = np.eye(3, dtype=np.float64)
    full[:2, :] = matrix_2x3
    inv = np.linalg.inv(full)
    return inv[:2, :]


def affine_to_sitk_resample_transform(matrix_2x3):
    inverse = inverse_affine(matrix_2x3)
    transform = sitk.AffineTransform(2)
    transform.SetMatrix([
        float(inverse[0, 0]),
        float(inverse[0, 1]),
        float(inverse[1, 0]),
        float(inverse[1, 1]),
    ])
    transform.SetTranslation([float(inverse[0, 2]), float(inverse[1, 2])])
    transform.SetCenter([0.0, 0.0])
    return transform


def build_codex_composite_small(dapi_path: Path, marker_paths, step: int, target_shape_hw=None):
    dapi = fit_to_shape(load_single_channel(dapi_path), target_shape_hw)
    composite = normalize01(dapi).astype(np.float32)
    count = 1

    for marker in CODEX_MARKERS:
        path = marker_paths.get(marker)
        if path is None:
            continue
        arr = fit_to_shape(load_single_channel(path), target_shape_hw)
        composite += normalize01(arr)
        count += 1

    composite /= count
    small = composite[::step, ::step]
    small = equalize_adapthist(np.clip(small, 0, 1), clip_limit=0.03).astype(np.float32)
    return small


def build_single_channel_small(path: Path, step: int, target_shape_hw=None):
    arr = fit_to_shape(load_single_channel(path), target_shape_hw)
    arr = normalize01(arr)
    arr = arr[::step, ::step]
    return equalize_adapthist(np.clip(arr, 0, 1), clip_limit=0.03).astype(np.float32)


def extract_he_visual_small(he_rgb, step: int):
    rgb = he_rgb[::step, ::step, :].astype(np.float32) / 255.0
    gray = 1.0 - rgb.mean(axis=2)
    gray = normalize01(gray)
    return equalize_adapthist(np.clip(gray, 0, 1), clip_limit=0.03).astype(np.float32)


def extract_hematoxylin_small(he_rgb, step: int):
    rgb = he_rgb[::step, ::step, :].astype(np.float32) / 255.0
    hematoxylin = normalize01(rgb2hed(np.clip(rgb, 1e-6, 1.0))[..., 0])
    return equalize_adapthist(np.clip(hematoxylin, 0, 1), clip_limit=0.03).astype(np.float32)


def extract_eosin_small(he_rgb, step: int):
    rgb = he_rgb[::step, ::step, :].astype(np.float32) / 255.0
    eosin = normalize01(rgb2hed(np.clip(rgb, 1e-6, 1.0))[..., 1])
    return equalize_adapthist(np.clip(eosin, 0, 1), clip_limit=0.03).astype(np.float32)


def build_he_refinement_small(he_rgb, step: int):
    he_visual = extract_he_visual_small(he_rgb, step)
    hematoxylin = extract_hematoxylin_small(he_rgb, step)
    eosin = extract_eosin_small(he_rgb, step)
    combined = normalize01(0.50 * hematoxylin + 0.30 * eosin + 0.20 * he_visual)
    return equalize_adapthist(np.clip(combined, 0, 1), clip_limit=0.03).astype(np.float32)


def affine_for_equal_downsample(matrix_full, step: int):
    matrix_small = matrix_full.copy().astype(np.float64)
    matrix_small[:, 2] /= float(step)
    return matrix_small


def sitk_image_from_array(arr, spacing: float):
    img = sitk.GetImageFromArray(arr.astype(np.float32))
    img.SetSpacing((float(spacing), float(spacing)))
    return img


def resample_array_with_transform(arr, moving_spacing: float, transform,
                                  reference_shape_hw, reference_spacing: float,
                                  interpolator=sitk.sitkLinear, default_value=0.0):
    moving = sitk_image_from_array(arr, moving_spacing)
    reference = sitk.Image(
        int(reference_shape_hw[1]),
        int(reference_shape_hw[0]),
        sitk.sitkFloat32,
    )
    reference.SetSpacing((float(reference_spacing), float(reference_spacing)))
    resampled = sitk.Resample(moving, reference, transform, interpolator, float(default_value))
    return sitk.GetArrayFromImage(resampled)


def masked_similarity_metrics(fixed, moving, mask):
    eval_mask = mask > 0.5
    eval_mask &= np.isfinite(fixed)
    eval_mask &= np.isfinite(moving)
    n = int(eval_mask.sum())
    if n < 100:
        return {"corr": float("nan"), "mae": float("inf"), "n": n}

    a = fixed[eval_mask].astype(np.float32).ravel()
    b = moving[eval_mask].astype(np.float32).ravel()
    if a.std() <= 1e-6 or b.std() <= 1e-6:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(a, b)[0, 1])
    mae = float(np.mean(np.abs(a - b)))
    return {"corr": corr, "mae": mae, "n": n}


def masked_mutual_information(fixed, moving, mask, bins=64):
    eval_mask = mask > 0.5
    eval_mask &= np.isfinite(fixed)
    eval_mask &= np.isfinite(moving)
    n = int(eval_mask.sum())
    if n < 256:
        return float("nan")

    a = normalize01(fixed[eval_mask].astype(np.float32).ravel())
    b = normalize01(moving[eval_mask].astype(np.float32).ravel())
    hist_2d, _, _ = np.histogram2d(
        a,
        b,
        bins=bins,
        range=[[0.0, 1.0], [0.0, 1.0]],
    )
    total = float(hist_2d.sum())
    if total <= 0:
        return float("nan")

    pxy = hist_2d / total
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    px_py = px @ py
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / np.maximum(px_py[nz], 1e-12))))


def compute_bspline_mesh_size(shape_hw, spacing: float):
    height_px, width_px = shape_hw
    width_phys = width_px * spacing
    height_phys = height_px * spacing
    mesh_x = max(2, int(round(width_phys / 2200.0)))
    mesh_y = max(4, int(round(height_phys / 3200.0)))
    return [mesh_x, mesh_y]


def run_local_refinement(dapi_path: Path, marker_paths, tissue_mask_path: Path, he_rgb, matrix_full,
                         local_step: int, enable: bool = True,
                         fixed_candidate_name: str = "largest",
                         moving_candidate_name: str = "largest",
                         align_codex_shapes: bool = False):
    target_shape_hw = load_single_channel(tissue_mask_path).shape[:2] if align_codex_shapes else None
    fixed_candidates, fixed_mask_info = extract_fixed_mask_candidates_small(tissue_mask_path, local_step)
    moving_candidates, _, moving_mask_info = extract_he_mask_candidates_and_gray_small(he_rgb, local_step)
    fixed_mask_small = choose_mask_candidate(fixed_candidates, fixed_candidate_name)
    moving_mask_raw_small = choose_mask_candidate(moving_candidates, moving_candidate_name)
    fixed_refine_small = build_codex_composite_small(
        dapi_path,
        marker_paths,
        local_step,
        target_shape_hw=target_shape_hw,
    )
    moving_refine_raw_small = build_he_refinement_small(he_rgb, local_step)
    he_visual_raw_small = extract_he_visual_small(he_rgb, local_step)
    hematoxylin_raw_small = extract_hematoxylin_small(he_rgb, local_step)
    dapi_small = build_single_channel_small(dapi_path, local_step, target_shape_hw=target_shape_hw)

    affine_small = affine_for_equal_downsample(matrix_full, local_step)
    moving_mask_affine_small = warp_affine(
        moving_mask_raw_small,
        affine_small,
        fixed_mask_small.shape,
        interpolation=cv2.INTER_NEAREST,
    )
    he_visual_affine_small = warp_affine(he_visual_raw_small, affine_small, fixed_mask_small.shape)
    hematoxylin_affine_small = warp_affine(
        hematoxylin_raw_small,
        affine_small,
        fixed_mask_small.shape,
    )
    moving_refine_affine_small = warp_affine(
        moving_refine_raw_small,
        affine_small,
        fixed_mask_small.shape,
    )

    identity = sitk.Transform(2, sitk.sitkIdentity)
    before_metrics = masked_similarity_metrics(dapi_small, hematoxylin_affine_small, fixed_mask_small)
    before_mi = masked_mutual_information(fixed_refine_small, moving_refine_affine_small, fixed_mask_small)
    affine_mask_dice = soft_dice(
        fixed_mask_small,
        (moving_mask_affine_small > 0.5).astype(np.float32),
    )

    local_info = {
        "accepted": False,
        "message": "disabled" if not enable else "identity",
        "metric_value": None,
        "mesh_size": None,
        "transform": identity,
        "dapi_small": dapi_small,
        "fixed_mask_small": fixed_mask_small,
        "fixed_mask_info": fixed_mask_info,
        "moving_mask_info": moving_mask_info,
        "fixed_candidate_name": fixed_candidate_name,
        "moving_candidate_name": moving_candidate_name,
        "moving_mask_affine_small": moving_mask_affine_small,
        "moving_refine_affine_small": moving_refine_affine_small,
        "he_visual_affine_small": he_visual_affine_small,
        "he_visual_local_small": he_visual_affine_small,
        "hematoxylin_affine_small": hematoxylin_affine_small,
        "hematoxylin_local_small": hematoxylin_affine_small,
        "before_mi": before_mi,
        "after_mi": before_mi,
        "affine_mask_dice": affine_mask_dice,
        "local_mask_dice": affine_mask_dice,
        "before_metrics": before_metrics,
        "after_metrics": before_metrics,
    }

    if not enable:
        return local_info

    try:
        fixed_img = sitk_image_from_array(fixed_refine_small, local_step)
        moving_img = sitk_image_from_array(moving_refine_affine_small, local_step)
        fixed_mask_img = sitk_image_from_array(fixed_mask_small, local_step)
        moving_mask_img = sitk_image_from_array((moving_mask_affine_small > 0.5).astype(np.float32), local_step)

        mesh_size = compute_bspline_mesh_size(dapi_small.shape, local_step)
        initial_tx = sitk.BSplineTransformInitializer(
            image1=fixed_img,
            transformDomainMeshSize=mesh_size,
            order=3,
        )

        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=64)
        reg.SetMetricFixedMask(fixed_mask_img)
        reg.SetMetricMovingMask(moving_mask_img)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsGradientDescent(
            learningRate=0.05,
            numberOfIterations=60,
            convergenceMinimumValue=1e-6,
            convergenceWindowSize=10,
        )
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel([4, 2, 1])
        reg.SetSmoothingSigmasPerLevel([4, 2, 1])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        reg.SetInitialTransformAsBSpline(initial_tx, inPlace=False, scaleFactors=[1, 2, 4])

        refined_tx = reg.Execute(fixed_img, moving_img)
        moving_refine_local_small = resample_array_with_transform(
            moving_refine_affine_small,
            moving_spacing=local_step,
            transform=refined_tx,
            reference_shape_hw=dapi_small.shape,
            reference_spacing=local_step,
        )
        hematoxylin_local_small = resample_array_with_transform(
            hematoxylin_affine_small,
            moving_spacing=local_step,
            transform=refined_tx,
            reference_shape_hw=dapi_small.shape,
            reference_spacing=local_step,
        )
        he_visual_local_small = resample_array_with_transform(
            he_visual_affine_small,
            moving_spacing=local_step,
            transform=refined_tx,
            reference_shape_hw=dapi_small.shape,
            reference_spacing=local_step,
        )
        moving_mask_local_small = resample_array_with_transform(
            (moving_mask_affine_small > 0.5).astype(np.float32),
            moving_spacing=local_step,
            transform=refined_tx,
            reference_shape_hw=dapi_small.shape,
            reference_spacing=local_step,
            interpolator=sitk.sitkNearestNeighbor,
        )
        after_metrics = masked_similarity_metrics(dapi_small, hematoxylin_local_small, fixed_mask_small)
        after_mi = masked_mutual_information(fixed_refine_small, moving_refine_local_small, fixed_mask_small)
        local_mask_dice = soft_dice(
            fixed_mask_small,
            (moving_mask_local_small > 0.5).astype(np.float32),
        )

        before_corr = before_metrics["corr"]
        after_corr = after_metrics["corr"]
        before_mae = before_metrics["mae"]
        after_mae = after_metrics["mae"]
        corr_ok = True
        if np.isfinite(before_corr) and np.isfinite(after_corr):
            corr_ok = after_corr >= before_corr - 0.03
        accepted = (
            np.isfinite(before_mi)
            and np.isfinite(after_mi)
            and after_mi > before_mi + 5e-4
            and local_mask_dice >= affine_mask_dice - 0.02
            and after_mae <= before_mae + 0.01
            and corr_ok
        )

        if accepted:
            local_info.update(
                {
                    "accepted": True,
                    "message": "accepted",
                    "metric_value": float(reg.GetMetricValue()),
                    "mesh_size": mesh_size,
                    "transform": refined_tx,
                    "he_visual_local_small": he_visual_local_small,
                    "hematoxylin_local_small": hematoxylin_local_small,
                    "after_mi": after_mi,
                    "local_mask_dice": local_mask_dice,
                    "after_metrics": after_metrics,
                }
            )
        else:
            local_info.update(
                {
                    "accepted": False,
                    "message": "rejected_no_multimodal_gain",
                    "metric_value": float(reg.GetMetricValue()),
                    "mesh_size": mesh_size,
                    "after_mi": after_mi,
                    "local_mask_dice": local_mask_dice,
                    "after_metrics": after_metrics,
                }
            )
    except Exception as exc:
        local_info["message"] = f"local_refine_failed: {exc}"

    return local_info


def make_checkerboard(a, b, block=32):
    h, w = a.shape
    yy, xx = np.indices((h, w))
    mask = ((yy // block) + (xx // block)) % 2 == 0
    out = np.zeros_like(a, dtype=np.float32)
    out[mask] = a[mask]
    out[~mask] = b[~mask]
    return out


def build_he_dapi_marker_overlay(he_gray_small, dapi_small=None, marker_small=None):
    he = normalize01(he_gray_small)
    rgb = np.stack([he, he, he], axis=-1)
    if marker_small is not None:
        rgb[:, :, 0] = np.clip(rgb[:, :, 0] + 0.85 * normalize01(marker_small), 0, 1)
    if dapi_small is not None:
        rgb[:, :, 2] = np.clip(rgb[:, :, 2] + 0.85 * normalize01(dapi_small), 0, 1)
    return np.clip(rgb, 0, 1)


def crop_with_pad(arr, cy: int, cx: int, crop_size: int):
    half = crop_size // 2
    y1 = cy - half
    y2 = y1 + crop_size
    x1 = cx - half
    x2 = x1 + crop_size

    pad_top = max(0, -y1)
    pad_left = max(0, -x1)
    pad_bottom = max(0, y2 - arr.shape[0])
    pad_right = max(0, x2 - arr.shape[1])

    y1 = max(0, y1)
    y2 = min(arr.shape[0], y2)
    x1 = max(0, x1)
    x2 = min(arr.shape[1], x2)
    cropped = arr[y1:y2, x1:x2]

    if pad_top or pad_left or pad_bottom or pad_right:
        pad_width = ((pad_top, pad_bottom), (pad_left, pad_right))
        if arr.ndim == 3:
            pad_width += ((0, 0),)
        cropped = np.pad(cropped, pad_width, mode="constant")
    return cropped


def pick_tissue_crop_centers(mask_small, n_crops=6):
    ys, xs = np.where(mask_small > 0.5)
    if ys.size == 0:
        return []

    y_min, y_max = int(ys.min()), int(ys.max())
    targets = np.linspace(y_min, y_max, num=n_crops + 2)[1:-1]
    centers = []
    for target in targets:
        band = np.abs(ys - target) <= max(10, (y_max - y_min) // (n_crops * 4 + 1))
        if not np.any(band):
            idx = int(np.argmin(np.abs(ys - target)))
            centers.append((int(ys[idx]), int(xs[idx])))
            continue
        centers.append((int(np.median(ys[band])), int(np.median(xs[band]))))
    return centers


def save_local_crop_qc(qc_dir: Path, sample: str, area: str, dapi_small, muc1_small,
                       he_affine_small, he_local_small, mask_small, local_info):
    centers = pick_tissue_crop_centers(mask_small, n_crops=6)
    if not centers:
        return

    crop_size = min(220, max(140, mask_small.shape[1] // 2))
    fig, axes = plt.subplots(2, len(centers), figsize=(3.1 * len(centers), 6.2))
    if len(centers) == 1:
        axes = np.array(axes).reshape(2, 1)

    for col, (cy, cx) in enumerate(centers):
        dapi_crop = crop_with_pad(dapi_small, cy, cx, crop_size)
        muc1_crop = crop_with_pad(muc1_small, cy, cx, crop_size) if muc1_small is not None else None
        before = build_he_dapi_marker_overlay(
            crop_with_pad(he_affine_small, cy, cx, crop_size),
            dapi_crop,
            muc1_crop,
        )
        after = build_he_dapi_marker_overlay(
            crop_with_pad(he_local_small, cy, cx, crop_size),
            dapi_crop,
            muc1_crop,
        )
        axes[0, col].imshow(before)
        axes[0, col].set_title(f"Affine {col + 1}", fontsize=10)
        axes[1, col].imshow(after)
        axes[1, col].set_title(f"Local {col + 1}", fontsize=10)

    for ax in axes.flat:
        ax.axis("off")

    title = (
        f"{sample} / {area} local comparison\n"
        f"mi {local_info['before_mi']:.4f} -> {local_info['after_mi']:.4f} "
        f"corr {local_info['before_metrics']['corr']:.3f} -> {local_info['after_metrics']['corr']:.3f} "
        f"mae {local_info['before_metrics']['mae']:.3f} -> {local_info['after_metrics']['mae']:.3f} "
        f"accepted={local_info['accepted']}"
    )
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(str(qc_dir / f"{sample}_{area}_qc_local_crops.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def resample_rgb_fullres(image_rgb, fixed_shape_hw, transform):
    fixed_h, fixed_w = fixed_shape_hw
    reference = sitk.Image(int(fixed_w), int(fixed_h), sitk.sitkFloat32)
    reference.SetSpacing((1.0, 1.0))

    warped_channels = []
    for channel in range(image_rgb.shape[2]):
        moving = sitk.GetImageFromArray(image_rgb[:, :, channel].astype(np.float32))
        moving.SetSpacing((1.0, 1.0))
        warped = sitk.Resample(
            moving,
            reference,
            transform,
            sitk.sitkLinear,
            0.0,
        )
        warped_channels.append(sitk.GetArrayFromImage(warped))
    return np.stack(warped_channels, axis=-1).astype(image_rgb.dtype)


def warp_he_fullres(he_rgb, fixed_shape_hw, matrix_full):
    affine_transform = affine_to_sitk_resample_transform(matrix_full)
    return resample_rgb_fullres(he_rgb, fixed_shape_hw, affine_transform)


def process_pair(sample: str, area: str, he_path: Path, dapi_path: Path,
                 tissue_mask_path: Path, marker_paths, out_dir: Path,
                 save_warped: bool, local_step: int, disable_local_refine: bool):
    print(f"\n{'=' * 60}")
    print(f"Processing: {sample} / {area}")
    print(f"{'=' * 60}")

    out_dir.mkdir(parents=True, exist_ok=True)
    qc_dir = out_dir / "qc_crops"
    qc_dir.mkdir(parents=True, exist_ok=True)

    he_rgb = load_he_rgb(he_path)
    fixed_tissue = load_single_channel(tissue_mask_path)
    fixed_shape_hw = fixed_tissue.shape[:2]
    codex_shape_mismatch, codex_channel_shapes = codex_shapes_need_fit(
        fixed_shape_hw,
        dapi_path,
        marker_paths,
    )
    align_codex_shapes = (sample, area) in CODEX_SHAPE_FIT_SAMPLE_AREAS or codex_shape_mismatch
    fixed_reference_shape = fixed_shape_hw if align_codex_shapes else None
    if (sample, area) in CODEX_SHAPE_FIT_SAMPLE_AREAS:
        print("  Applying scoped CODEX channel shape fit for this sample/area")
    elif codex_shape_mismatch:
        shape_summary = ", ".join(
            f"{name}={shape[0]}x{shape[1]}" for name, shape in sorted(codex_channel_shapes.items())
        )
        print(
            "  CODEX channel shapes differ from tissue mask; "
            f"fitting to {fixed_shape_hw[0]}x{fixed_shape_hw[1]} ({shape_summary})"
        )

    fixed_step = choose_mask_step(fixed_shape_hw)
    moving_step = choose_mask_step(he_rgb.shape[:2])
    print(f"  Fixed mask step: {fixed_step}")
    print(f"  Moving mask step: {moving_step}")

    fixed_candidates, fixed_mask_info = extract_fixed_mask_candidates_small(tissue_mask_path, fixed_step)
    moving_candidates, _, moving_mask_info = extract_he_mask_candidates_and_gray_small(he_rgb, moving_step)
    print(
        "  Fixed mask components: "
        f"{fixed_mask_info['raw_component_count']} -> {fixed_mask_info['repaired_component_count']} -> "
        f"{fixed_mask_info['selected_component_count']} "
        f"(bridges={len(fixed_mask_info['bridges'])})"
    )
    print(
        "  Moving mask components: "
        f"{moving_mask_info['raw_component_count']} -> {moving_mask_info['repaired_component_count']} -> "
        f"{moving_mask_info['selected_component_count']} "
        f"(bridges={len(moving_mask_info['bridges'])})"
    )
    mask_choice = choose_best_coarse_masks(
        fixed_candidates,
        moving_candidates,
        fixed_mask_info,
        moving_mask_info,
    )
    seed_info = mask_choice["seed_info"]
    polish_info = mask_choice["polish_info"]
    print(
        "  Coarse mask mode: "
        f"fixed={mask_choice['fixed_name']} moving={mask_choice['moving_name']}"
    )

    matrix_small = polish_info["matrix"]
    matrix_full = scale_affine_to_fullres(matrix_small, fixed_step, moving_step)
    local_info = run_local_refinement(
        dapi_path=dapi_path,
        marker_paths=marker_paths,
        tissue_mask_path=tissue_mask_path,
        he_rgb=he_rgb,
        matrix_full=matrix_full,
        local_step=local_step,
        enable=not disable_local_refine,
        fixed_candidate_name=mask_choice["fixed_name"],
        moving_candidate_name=mask_choice["moving_name"],
        align_codex_shapes=align_codex_shapes,
    )

    muc1_small = None
    if marker_paths.get("MUC1") is not None:
        muc1_small = build_single_channel_small(
            marker_paths["MUC1"],
            local_step,
            target_shape_hw=fixed_reference_shape,
        )

    save_local_crop_qc(
        qc_dir,
        sample,
        area,
        local_info["dapi_small"],
        muc1_small,
        local_info["he_visual_affine_small"],
        local_info["he_visual_local_small"],
        local_info["fixed_mask_small"],
        local_info,
    )

    print("  Warping full-resolution H&E ...")
    affine_warped_he = warp_he_fullres(he_rgb, fixed_shape_hw, matrix_full)
    if local_info["accepted"]:
        print("  Applying local refinement ...")
        warped_he = resample_rgb_fullres(
            affine_warped_he,
            fixed_shape_hw,
            local_info["transform"],
        )
    else:
        warped_he = affine_warped_he
    out_path = out_dir / f"{sample}_{area}.tif"
    tifffile.imwrite(str(out_path), warped_he)
    print(f"  Saved: {out_path}")

    print(f"  Seed Dice:  {seed_info['dice']:.4f}")
    print(f"  Final Dice: {polish_info['dice']:.4f}")
    print(f"  Local refine: {local_info['accepted']} ({local_info['message']})")
    print(f"  Local MI:   {local_info['before_mi']:.4f} -> {local_info['after_mi']:.4f}")
    print(
        "  Local corr: "
        f"{local_info['before_metrics']['corr']:.3f} -> {local_info['after_metrics']['corr']:.3f}"
    )
    print(f"  Done: {sample} / {area}")


def recommended_workers():
    cpu = os.cpu_count() or 1
    return max(1, min(4, cpu // 2 if cpu > 2 else cpu))


def default_sitk_threads(workers: int):
    if workers <= 1:
        return 0
    return 1


def run_pair_task(task):
    if task["sitk_threads"] and task["sitk_threads"] > 0:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(task["sitk_threads"]))

    sample = task["sample"]
    area = task["area"]
    key = f"{sample}_{area}"
    try:
        process_pair(
            sample=sample,
            area=area,
            he_path=Path(task["he_path"]),
            dapi_path=Path(task["dapi_path"]),
            tissue_mask_path=Path(task["tissue_mask_path"]),
            marker_paths={k: Path(v) for k, v in task["marker_paths"].items()},
            out_dir=Path(task["out_dir"]),
            save_warped=bool(task["save_warped"]),
            local_step=int(task["local_step"]),
            disable_local_refine=bool(task["disable_local_refine"]),
        )
        return {
            "key": key,
            "status": "OK",
            "success": True,
        }
    except Exception as exc:
        import traceback
        return {
            "key": key,
            "status": f"FAILED: {exc}",
            "success": False,
            "traceback": traceback.format_exc(),
        }


def main():
    parser = argparse.ArgumentParser(
        description="Register H&E to 43-channel CODEX with tissue-mask affine alignment and conservative multimodal local refinement"
    )
    parser.add_argument("--dapi_dir", type=Path, default=DEFAULT_DAPI_DIR)
    parser.add_argument("--codex_dir", type=Path, default=DEFAULT_CODEX_DIR)
    parser.add_argument("--he_dir", type=Path, default=DEFAULT_HE_DIR)
    parser.add_argument("--tissue_mask_dir", type=Path, default=DEFAULT_TISSUE_MASK_DIR)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--save_warped",
        action="store_true",
        help="Accepted for compatibility; aligned TIFFs are always saved.",
    )
    parser.add_argument("--local_step", type=int, default=10)
    parser.add_argument("--disable_local_refine", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sitk_threads", type=int, default=None)
    parser.add_argument("--sample", type=str, default=None)
    parser.add_argument("--area", type=str, default=None)
    parser.add_argument(
        "--dataset_token",
        type=str,
        default="LuN",
        help="Dataset token used in CODEX/DAPI filenames, e.g. LuN or ABMR.",
    )
    args = parser.parse_args()

    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.sitk_threads is None:
        args.sitk_threads = default_sitk_threads(args.workers)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs = find_pairs(
        args.dapi_dir,
        args.codex_dir,
        args.he_dir,
        args.tissue_mask_dir,
        dataset_token=args.dataset_token,
    )
    print(f"Found {len(pairs)} candidate pairs")

    if args.sample:
        pairs = [p for p in pairs if p[0] == args.sample]
    if args.area:
        pairs = [p for p in pairs if p[1] == args.area]

    print(f"Processing {len(pairs)} pairs")
    for sample, area, he_path, dapi_path, tissue_mask_path, marker_paths in pairs:
        print(f"  {sample}/{area}")

    print(f"Workers: {args.workers}")
    if args.sitk_threads:
        print(f"SimpleITK threads per worker: {args.sitk_threads}")

    results = {}
    tasks = []
    for sample, area, he_path, dapi_path, tissue_mask_path, marker_paths in pairs:
        tasks.append(
            {
                "sample": sample,
                "area": area,
                "he_path": str(he_path),
                "dapi_path": str(dapi_path),
                "tissue_mask_path": str(tissue_mask_path),
                "marker_paths": {k: str(v) for k, v in marker_paths.items()},
                "out_dir": str(args.out_dir),
                "save_warped": args.save_warped,
                "local_step": args.local_step,
                "disable_local_refine": args.disable_local_refine,
                "sitk_threads": args.sitk_threads,
            }
        )

    if args.workers == 1:
        for task in tasks:
            result = run_pair_task(task)
            if not result["success"]:
                print(result["traceback"])
            results[result["key"]] = result["status"]
    else:
        pending = list(tasks)
        running = []
        log_dir = Path(tempfile.gettempdir()) / "register_he_to_codex_43_logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        def launch_task(task):
            key = f"{task['sample']}_{task['area']}"
            log_path = log_dir / f"{key}.log"
            cmd = [
                sys.executable,
                __file__,
                "--dapi_dir", str(args.dapi_dir),
                "--codex_dir", str(args.codex_dir),
                "--he_dir", str(args.he_dir),
                "--tissue_mask_dir", str(args.tissue_mask_dir),
                "--out_dir", str(args.out_dir),
                "--local_step", str(args.local_step),
                "--workers", "1",
                "--sitk_threads", str(args.sitk_threads),
                "--dataset_token", args.dataset_token,
                "--sample", task["sample"],
                "--area", task["area"],
            ]
            if args.save_warped:
                cmd.append("--save_warped")
            if args.disable_local_refine:
                cmd.append("--disable_local_refine")

            log_handle = open(log_path, "w")
            proc = subprocess.Popen(
                cmd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                cwd=str(Path(__file__).resolve().parent.parent.parent.parent),
            )
            return {
                "key": key,
                "proc": proc,
                "log_path": log_path,
                "log_handle": log_handle,
            }

        while pending or running:
            while pending and len(running) < args.workers:
                running.append(launch_task(pending.pop(0)))

            still_running = []
            for item in running:
                ret = item["proc"].poll()
                if ret is None:
                    still_running.append(item)
                    continue

                item["log_handle"].close()
                if ret == 0:
                    status = "OK"
                else:
                    status = f"FAILED: exit code {ret} (see {item['log_path']})"
                print(f"Completed {item['key']}: {status}")
                results[item["key"]] = status
            running = still_running
            if pending or running:
                time.sleep(1.0)

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for key, value in results.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
