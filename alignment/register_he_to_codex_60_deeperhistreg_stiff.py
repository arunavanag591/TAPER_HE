#!/usr/bin/env python3
"""Stiff DeeperHistReg H&E/CODEX alignment for hard 60-channel cases.

This is a separate hard-case script. It leaves register_he_to_codex_60.py
untouched and writes the final TIFF using the same production naming convention:

  /media/arunavanag/data2/Lupus_Nephritis_60ch/HE_images_normalized_aligned/{sample}_{area}.tif

Scratch inputs/intermediates are removed automatically unless --keep-work is set.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from skimage.exposure import equalize_adapthist

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import register_he_to_codex_60 as base


DEFAULT_OUT_DIR = Path("/media/arunavanag/data2/Lupus_Nephritis_60ch/HE_images_normalized_aligned")
DEFAULT_MARKERS = ("CD298", "Claudin1", "MUC1", "COLIV", "CD10")


def robust01(arr: np.ndarray, p_low=1.0, p_high=99.5):
    arr = arr.astype(np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros(arr.shape, dtype=np.float32)
    lo, hi = np.percentile(arr[finite], [p_low, p_high])
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def eq01(arr: np.ndarray):
    return equalize_adapthist(robust01(arr), clip_limit=0.03).astype(np.float32)


def to_u8_rgb(rgb01: np.ndarray):
    return np.clip(np.round(rgb01 * 255.0), 0, 255).astype(np.uint8)


def find_pair(args):
    pairs = base.find_pairs(args.dapi_dir, args.codex_dir, args.he_dir, args.tissue_mask_dir)
    for sample, area, he_path, dapi_path, tissue_mask_path, _marker_paths in pairs:
        if sample == args.sample and area == args.area:
            return sample, area, he_path, dapi_path, tissue_mask_path
    raise FileNotFoundError(f"Could not find paths for {args.sample}_{args.area}")


def collect_marker_paths(codex_dir: Path, sample: str, area: str, markers: list[str]):
    codex_sa_dir = codex_dir / sample / area
    found = {}
    for marker in markers:
        path = base.find_codex_channel(codex_sa_dir, marker)
        if path is not None:
            found[marker] = path
    return found


def load_channel(path: Path):
    return eq01(base.load_single_channel(path))


def build_codex_target_rgb(dapi_path: Path, marker_paths: dict[str, Path], markers: list[str]):
    dapi = load_channel(dapi_path)
    marker_channels = []
    for marker in markers:
        path = marker_paths.get(marker)
        if path is not None:
            marker_channels.append(load_channel(path))
    marker_mean = np.mean(marker_channels, axis=0).astype(np.float32) if marker_channels else np.zeros_like(dapi)

    red_paths = [marker_paths.get("MUC1"), marker_paths.get("COLIV"), marker_paths.get("CD10")]
    red_channels = [load_channel(path) for path in red_paths if path is not None]
    red = np.mean(red_channels, axis=0).astype(np.float32) if red_channels else marker_mean

    green_paths = [marker_paths.get("CD298"), marker_paths.get("Claudin1")]
    green_channels = [load_channel(path) for path in green_paths if path is not None]
    green = np.mean(green_channels, axis=0).astype(np.float32) if green_channels else marker_mean

    structural = eq01(0.45 * dapi + 0.55 * marker_mean)
    return np.stack(
        [
            np.clip(0.30 * structural + 0.85 * red, 0, 1),
            np.clip(0.30 * structural + 0.85 * green, 0, 1),
            np.clip(0.45 * structural + 0.95 * dapi, 0, 1),
        ],
        axis=-1,
    ).astype(np.float32)


def configure_dhr_params(args):
    from deeperhistreg.dhr_pipeline import registration_params as rp

    params = rp.default_initial_nonrigid_fast()
    params["device"] = args.device
    params["echo"] = True
    image_resample_ratio = float(getattr(args, "image_resample_ratio", 1.0))
    params["loading_params"]["source_resample_ratio"] = image_resample_ratio
    params["loading_params"]["target_resample_ratio"] = image_resample_ratio
    params["preprocessing_params"]["initial_resolution"] = int(args.initial_size)

    params["initial_registration_params"]["device"] = args.device
    params["initial_registration_params"]["cuda"] = args.device != "cpu"
    params["initial_registration_params"]["registration_size"] = int(min(args.initial_size, 620))

    nonrigid = params["nonrigid_registration_params"]
    n_levels = int(nonrigid["num_levels"])
    nonrigid["device"] = args.device
    nonrigid["registration_size"] = int(args.nonrigid_size)
    nonrigid["used_levels"] = int(args.nonrigid_used_levels)
    nonrigid["iterations"] = [int(args.nonrigid_iterations)] * n_levels
    nonrigid["alphas"] = [float(args.nonrigid_alpha)] * n_levels
    return params


def move_required(src: Path, dst: Path, overwrite: bool):
    if dst.exists() and not overwrite:
        raise FileExistsError(f"{dst} exists. Re-run with --overwrite to replace it.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        src.replace(dst)
    except OSError:
        # Fallback for an explicit --work-dir on another filesystem.
        shutil.move(str(src), str(dst))
    print(f"Wrote: {dst}")


def check_shape_matches_dapi(output_tif: Path, dapi_path: Path):
    with tifffile.TiffFile(str(output_tif)) as tf:
        out_shape = tuple(tf.series[0].shape)
    with tifffile.TiffFile(str(dapi_path)) as tf:
        dapi_shape = tuple(tf.series[0].shape)
    if out_shape[:2] != dapi_shape[:2]:
        raise RuntimeError(f"Output shape {out_shape} does not match DAPI canvas {dapi_shape}")
    print(f"Shape OK: output {out_shape} matches DAPI canvas {dapi_shape}")


def resize_to_dapi_canvas(output_tif: Path, dapi_path: Path):
    """Resize a deliberately low-resolution DHR result to the CODEX canvas."""
    with tifffile.TiffFile(str(dapi_path)) as tf:
        height, width = tuple(tf.series[0].shape[:2])
    # DeeperHistReg may emit ImageJ TIFF metadata whose page keyframes are not
    # mutually compatible in current tifffile. OpenCV reliably decodes the
    # rendered RGB plane; rewrite it below as one standard benchmark TIFF.
    image = cv2.imread(str(output_tif), cv2.IMREAD_UNCHANGED)
    if image is None:
        image = tifffile.imread(str(output_tif))
    elif image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if tuple(image.shape[:2]) == (height, width):
        resized = image
    else:
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    tifffile.imwrite(
        str(output_tif),
        resized,
        photometric="rgb",
        compression="deflate",
        tile=(512, 512),
        predictor=True,
    )
    print(f"Resized DHR output {image.shape[:2]} -> {(height, width)}")


def remove_extra_dhr_files(work_dir: Path):
    for path in [
        work_dir / "source_he.tif",
        work_dir / "target_codex_structural.tif",
        work_dir / "deeperhistreg",
        work_dir / "deeperhistreg_tmp",
    ]:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()


def run_alignment(args, work_dir: Path, input_pair=None):
    from deeperhistreg.run import run_registration

    if input_pair is None:
        sample, area, he_path, dapi_path, _tissue_mask_path = find_pair(args)
        marker_paths = collect_marker_paths(args.codex_dir, sample, area, args.markers)
    else:
        sample, area, he_path, dapi_path, _tissue_mask_path, marker_paths = input_pair
        he_path = Path(he_path)
        dapi_path = Path(dapi_path)
        marker_paths = {name: Path(path) for name, path in marker_paths.items()}
    final_tif = args.out_dir / f"{sample}_{area}.tif"
    print(f"Sample: {sample}_{area}")
    print(f"H&E: {he_path}")
    print(f"DAPI: {dapi_path}")
    print(f"Markers: {', '.join(sorted(marker_paths)) if marker_paths else 'none'}")
    print(f"Final output: {final_tif}")
    print(f"Scratch work dir: {work_dir}")

    target_path = work_dir / "target_codex_structural.tif"
    if getattr(args, "target_mode", "structural") == "dapi":
        dapi = load_channel(dapi_path)
        target = np.repeat(dapi[..., None], 3, axis=-1)
    else:
        target = build_codex_target_rgb(dapi_path, marker_paths, args.markers)
    tifffile.imwrite(str(target_path), to_u8_rgb(target))

    dhr_out = work_dir / "deeperhistreg"
    dhr_tmp = work_dir / "deeperhistreg_tmp"
    dhr_out.mkdir(parents=True, exist_ok=True)
    dhr_tmp.mkdir(parents=True, exist_ok=True)
    started = time.time()
    run_registration(
        source_path=str(he_path),
        target_path=str(target_path),
        output_path=str(dhr_out),
        case_name=f"{sample}_{area}_deeperhistreg_stiff",
        temporary_path=str(dhr_tmp),
        registration_parameters=configure_dhr_params(args),
        save_displacement_field=False,
        copy_target=False,
        delete_temporary_results=False,
    )
    elapsed = time.time() - started

    warped = sorted(dhr_out.glob("warped_source*.tif*"))
    if not warped:
        raise RuntimeError(f"DeeperHistReg did not produce warped_source output in {dhr_out}")

    move_required(warped[0], final_tif, overwrite=args.overwrite)
    if getattr(args, "resize_final_to_dapi", False):
        resize_to_dapi_canvas(final_tif, dapi_path)
    check_shape_matches_dapi(final_tif, dapi_path)

    metrics = {
        "sample": sample,
        "area": area,
        "method": "deeperhistreg_initial_nonrigid_fast_stiff",
        "elapsed_sec": elapsed,
        "parameters": {
            "device": args.device,
            "initial_size": args.initial_size,
            "nonrigid_size": args.nonrigid_size,
            "nonrigid_alpha": args.nonrigid_alpha,
            "nonrigid_iterations": args.nonrigid_iterations,
            "nonrigid_used_levels": args.nonrigid_used_levels,
            "markers": args.markers,
            "image_resample_ratio": float(getattr(args, "image_resample_ratio", 1.0)),
            "target_mode": getattr(args, "target_mode", "structural"),
        },
        "output": str(final_tif),
    }
    if args.metrics_json:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(metrics, indent=2))
        print(f"Wrote metrics: {args.metrics_json}")
    return final_tif


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="09252025S1")
    parser.add_argument("--area", default="Area4")
    parser.add_argument("--he_dir", type=Path, default=base.DEFAULT_HE_DIR)
    parser.add_argument("--dapi_dir", type=Path, default=base.DEFAULT_DAPI_DIR)
    parser.add_argument("--codex_dir", type=Path, default=base.DEFAULT_CODEX_DIR)
    parser.add_argument("--tissue_mask_dir", type=Path, default=base.DEFAULT_TISSUE_MASK_DIR)
    parser.add_argument("--out_dir", type=Path, default=Path("/media/arunavanag/data2/Lupus_Nephritis_60ch/HE_images_normalized_aligned"))
    parser.add_argument("--markers", nargs="+", default=list(DEFAULT_MARKERS))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--copy-qc", action="store_true",
                        help="Deprecated compatibility flag; this self-contained runner only writes metrics when --metrics-json is provided.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--initial-size", type=int, default=2048)
    parser.add_argument("--nonrigid-size", type=int, default=2048)
    parser.add_argument("--nonrigid-alpha", type=float, default=6.0)
    parser.add_argument("--nonrigid-iterations", type=int, default=20)
    parser.add_argument("--nonrigid-used-levels", type=int, default=5)
    parser.add_argument("--image-resample-ratio", type=float, default=1.0)
    parser.add_argument("--target-mode", choices=["structural", "dapi"], default="structural")
    parser.add_argument("--resize-final-to-dapi", action="store_true")
    args = parser.parse_args()

    if args.work_dir is None:
        work_dir = args.out_dir / f".dhr_stiff_work_{args.sample}_{args.area}"
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir = args.work_dir
        if work_dir.exists() and args.overwrite:
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

    try:
        run_alignment(args, work_dir)
        print("Done.")
    finally:
        if args.keep_work:
            remove_extra_dhr_files(work_dir)
            print(f"Kept cleaned work directory: {work_dir}")
        else:
            shutil.rmtree(work_dir, ignore_errors=True)
            print(f"Removed work directory: {work_dir}")


if __name__ == "__main__":
    main()
