"""TAPER cohort statistics, anchors, gate ablation and mask sensitivity in one module.

Reads the frozen benchmark ledger written by taper_benchmark.py and re-derives every
table the paper and supplement quote. Nothing here runs registration or writes images.

    python taper_analysis.py cohort        # re-summarize the 115-region common cohort (paper tables)
    python taper_analysis.py prepare       # one-off: copy ledger, recheck the known exclusion, draw the reader roster
    python taper_analysis.py anchors       # one-off: fixed nuclear-profile anchors per region (slow)
    python taper_analysis.py stats         # statistics on --out without the common-cohort restriction
    python taper_analysis.py bright-mask   # one-off: bright-tissue mask sensitivity pass over all outputs
    python taper_analysis.py gate          # one-off: frozen-code three-condition refinement ablation (slow)

Stable locations: source code in Git, generated data outside the repository under
CACHE (override with TAPER_CACHE_DIR). SOURCE holds the frozen measurements and one-off
experiment records; ANALYSIS holds the common-cohort tables; RESULTS is the flat
figure/results folder that figure/build_figures.py publishes to.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import taper_benchmark as tb

# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
HERE = ROOT
CACHE = Path(os.environ.get("TAPER_CACHE_DIR", str(ROOT.parents[1] / ".cache/taper"))).expanduser()
SOURCE = CACHE / "source"
ANALYSIS = CACHE / "analysis"
RESULTS = ROOT / "figure/results"
DEFAULT_OUT = SOURCE
SEED = 20260908
KEY = ["panel", "region_id", "method"]


def publish(source, name=None):
    """Expose only current review deliverables in the flat results folder."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / (name or Path(source).name)
    shutil.copy2(source, target)
    return target


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Ledger preparation and reader roster (formerly taper_review.prepare)
# ---------------------------------------------------------------------------
def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics_corrected.parquet").exists():
        print("Prepared analysis already exists; use a new --out directory for a new rescore.")
        return
    original = out / "metrics_original.parquet"
    if not original.exists():
        original.write_bytes(tb.RESULTS.read_bytes())
        for name in ["table1_reliability.csv", "table2_metrics.csv", "table3_tests.csv"]:
            (out / ("original_" + name)).write_bytes((tb.RESULTS.parent / name).read_bytes())
    table = pd.read_parquet(original)
    assert not table.duplicated(KEY).any()
    # Frozen roster from all recorded arms, checked against discovery; do not
    # define a new cohort by which method produces a measurable endpoint.
    manifest = table.drop_duplicates(["panel", "region_id"])[
        ["panel", "region_id", "patient_id", "slide_id"]].copy()
    for panel in sorted(tb.PANELS):
        discovered = tb.cohort(panel)
        assert set(discovered.region_id) == set(manifest[manifest.panel == panel].region_id)
    assert manifest.patient_id.notna().all()
    manifest.to_csv(out / "cohort_manifest.csv", index=False)
    corrected = table.copy()
    audit = []
    target = table[(table.panel == "60ch") & (table.region_id == "04132026S2_Area3")]
    for index, row in target.iterrows():
        print("Rechecking evaluator exclusion", row.method, flush=True)
        fresh = tb._score_case(row.to_dict())
        if fresh["status"] == "ok":
            fresh.update(tb._boundary_case({k: fresh[k] for k in
                                           KEY + ["output_path"]}))
        for col, value in fresh.items():
            if col not in corrected:
                corrected[col] = np.nan
            corrected.at[index, col] = value
        audit.append(dict(method=row.method, region_id=row.region_id,
                          old_status=row.status, new_status=fresh["status"],
                          boundary_status=fresh.get("boundary_status", "not run")))
    corrected.to_parquet(out / "metrics_corrected.parquet", index=False)
    pd.DataFrame(audit).to_csv(out / "exclusion_audit.csv", index=False)
    (out / "provenance.json").write_text(json.dumps(dict(
        source_ledger=str(tb.RESULTS), source_sha256=digest(original),
        corrected_sha256=digest(out / "metrics_corrected.parquet"), seed=SEED,
        metric_version="conventional_v3; corrected evaluator exclusion only",
        benchmark_sha256=digest(HERE / "taper_benchmark.py"),
        review_sha256=digest(__file__),
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z")), indent=2))
    # One randomly selected region per patient, independent of method results.
    selected = (manifest[manifest.panel == "60ch"].sort_values("region_id")
                .groupby("patient_id", group_keys=False)
                .sample(n=1, random_state=SEED).sort_values("patient_id"))
    selected.to_csv(out / "reader_region_manifest.csv", index=False)
    forms = []
    for n, row in enumerate(selected.itertuples(), 1):
        for landmark in range(1, 11):
            forms.append(dict(case_id=f"R{n:03d}", region_id=row.region_id,
                              landmark_id=landmark, fixed_x_um="", fixed_y_um="",
                              source_he_x_um="", source_he_y_um="",
                              structure="", annotator="", annotation_status="pending"))
    pd.DataFrame(forms).to_csv(out / "landmark_annotation_form.csv", index=False)


# ---------------------------------------------------------------------------
# Fixed nuclear-profile anchors (formerly taper_review.anchors)
# ---------------------------------------------------------------------------
def anchor_region(task):
    panel, region, cases, cache = task
    cv2.setNumThreads(1)
    target = Path(cache) / f"{panel}_{region}.parquet"
    status_path = target.with_suffix(".json")
    if target.exists() and status_path.exists():
        return json.loads(status_path.read_text())
    errors, rows = {}, []
    try:
        dapi_path, mask_path = tb.fixed_inputs(panel, region)
        markers = tb.marker_inputs(panel, region)
        dapi = cv2.GaussianBlur(tb._boundary_scaled(dapi_path, tb.CODEX_UM_PER_PIXEL)
                              .astype(np.float32), (0, 0), 2.0)
        mask = tb._boundary_scaled(mask_path, tb.CODEX_UM_PER_PIXEL) > 0
        assert mask.shape == dapi.shape
        offsets = np.arange(-tb.BOUNDARY_PROFILE_HALF_UM,
                            tb.BOUNDARY_PROFILE_HALF_UM + 1e-6,
                            tb.BOUNDARY_STEP_UM, dtype=np.float32)
        fixed = {}
        for marker, path in markers.items():
            band = tb._boundary_scaled(path, tb.CODEX_UM_PER_PIXEL)
            assert band.shape == mask.shape
            samples = tb._boundary_samples(band, mask)
            if samples is not None:
                fixed[marker] = (samples, tb._boundary_profiles(dapi, samples, offsets))
        for case in cases:
            method = case["method"]
            try:
                gray = tb._boundary_scaled(Path(case["output_path"]),
                                           tb.CODEX_UM_PER_PIXEL, rgb=True)
                if gray.shape != mask.shape:
                    raise ValueError(f"canvas mismatch {gray.shape} != {mask.shape}")
                dark = cv2.GaussianBlur(255.0 - gray.astype(np.float32), (0, 0), 2.0)
                for marker, (samples, profiles) in fixed.items():
                    lag, quality = tb._boundary_lags(
                        profiles, tb._boundary_profiles(dark, samples, offsets))
                    rows.append(pd.DataFrame(dict(panel=panel, region_id=region,
                        method=method, marker=marker, anchor_id=np.arange(len(lag)),
                        x_um=samples[0], y_um=samples[1], lag_um=lag, ncc=quality,
                        accepted=quality > tb.BOUNDARY_MIN_NCC)))
            except Exception as exc:
                errors[method] = f"{type(exc).__name__}: {exc}"
        result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        result.to_parquet(target, index=False)
        status = dict(panel=panel, region_id=region, anchors_rows=len(result),
                      errors=errors, fixed_markers=list(fixed))
    except Exception as exc:
        status = dict(panel=panel, region_id=region, errors={"fixed": str(exc)}, anchors_rows=0)
    status_path.write_text(json.dumps(status, indent=2))
    return status


def anchors(out, workers, panel):
    cache = out / "anchors"
    cache.mkdir(exist_ok=True)
    table = pd.read_parquet(out / "metrics_corrected.parquet")
    table = table[(table.panel == panel) & (table.status == "ok")]
    tasks = [(panel, region, group[["method", "output_path"]].to_dict("records"), str(cache))
             for region, group in table.groupby("region_id")]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(anchor_region, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result(); results.append(r)
            print(f"anchors {i}/{len(tasks)} {r['region_id']} errors={r['errors']}", flush=True)
    (out / f"anchor_status_{panel}.json").write_text(json.dumps(results, indent=2))


# ---------------------------------------------------------------------------
# Statistics (formerly taper_review.binary_tests / anchor_tables / statistics)
# ---------------------------------------------------------------------------
def binary_tests(table, manifest):
    rows, counts = [], []
    rng = np.random.default_rng(SEED)
    for panel, base in manifest.groupby("panel"):
        pop = table[table.panel == panel]
        for threshold in [.4, .5, .6, .7]:
            for definition in ["coverage_readable", "missing_or_low_coverage"]:
                patient_values = {}
                for method in tb.METHODS:
                    z = base.merge(pop[pop.method == method],
                                   on=["panel", "region_id", "patient_id", "slide_id"], how="left")
                    measurable = z.status.eq("ok") & z.mask_coverage.notna()
                    failed = measurable & (z.mask_coverage < threshold)
                    if definition == "missing_or_low_coverage":
                        failed |= ~measurable
                        evaluable = pd.Series(True, index=z.index)
                    else:
                        evaluable = measurable
                    # A patient with no observed failure and an unmeasured region
                    # has unknown 'any-region failure' under coverage-only analysis.
                    pv = pd.DataFrame(dict(patient=z.patient_id, fail=failed,
                                           observed=evaluable)).groupby("patient").agg(
                                               fail=("fail", "any"), complete=("observed", "all"))
                    v = pv.fail.astype(float).where(pv.complete | pv.fail)
                    patient_values[method] = v
                    counts.append(dict(panel=panel, method=method, threshold=threshold,
                                       definition=definition, failed_regions=int(failed.sum()),
                                       evaluable_regions=int(evaluable.sum()),
                                       failed_patients=int(pv.fail.sum()),
                                       evaluable_patients=int(v.notna().sum()),
                                       unknown_patients=int(v.isna().sum())))
                for a, b in combinations(tb.METHODS, 2):
                    v = pd.concat([patient_values[a].rename(a), patient_values[b].rename(b)], axis=1).dropna()
                    aa, bb = v[a].to_numpy(), v[b].to_numpy()
                    a_only, b_only = int(((aa == 1) & (bb == 0)).sum()), int(((aa == 0) & (bb == 1)).sum())
                    d = aa - bb
                    draws = rng.integers(len(d), size=(10000, len(d)))
                    ci = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
                    rows.append(dict(panel=panel, threshold=threshold, definition=definition,
                                     a=a, b=b, n_patients=len(v), a_only=a_only, b_only=b_only,
                                     risk_difference=d.mean(), ci_low=ci[0], ci_high=ci[1],
                                     p_raw=binomtest(a_only, a_only+b_only).pvalue if a_only+b_only else 1.0))
    result = pd.DataFrame(rows)
    result["p_holm"] = np.nan
    for _, g in result.groupby(["panel", "threshold", "definition"]):
        running = 0.0
        for rank, idx in enumerate(g.p_raw.sort_values().index):
            running = max(running, min(1., result.loc[idx, "p_raw"]*(len(g)-rank)))
            result.loc[idx, "p_holm"] = running
    return pd.DataFrame(counts), result


def anchor_tables(out, table):
    details, retention, validation = [], [], []
    if not (out / "anchor_status_60ch.json").exists():
        print("Common-anchor tables deferred until the complete run manifest exists.", flush=True)
        return
    files = sorted((out / "anchors").glob("*.parquet"))
    for file in files:
        frame = pd.read_parquet(file)
        if frame.empty:
            continue
        for (panel, region, marker), z in frame.groupby(["panel", "region_id", "marker"]):
            key = marker.lower()
            for method, g in z.groupby("method"):
                valid = g[g.accepted]
                retention.append(dict(panel=panel, region_id=region, marker=marker, method=method,
                                      n_fixed=len(g), n_accepted=len(valid), retention=len(valid)/len(g)))
                old = table[(table.panel == panel) & (table.region_id == region) & (table.method == method)]
                newval = valid.lag_um.abs().median() if len(valid) >= 100 else np.nan
                original = old[f"{key}_bnd_med_um"].iloc[0]
                validation.append(dict(panel=panel, region_id=region, marker=marker, method=method,
                                       ledger=original, recomputed=newval,
                                       absolute_difference=abs(original-newval)))
            wide = z.pivot(index="anchor_id", columns="method", values="lag_um")
            accepted = z.pivot(index="anchor_id", columns="method", values="accepted")
            for a, b in combinations(tb.METHODS, 2):
                if a not in wide or b not in wide:
                    continue
                for selection in ["pair_common", "all_four_common"]:
                    required = [a,b] if selection == "pair_common" else list(tb.METHODS)
                    if not all(m in wide for m in required):
                        continue
                    keep = accepted[required].fillna(False).all(axis=1)
                    vals = wide.loc[keep, [a,b]].abs()
                    for method in [a,b]:
                        details.append(dict(panel=panel, region_id=region, marker=marker,
                                            a=a, b=b, selection=selection, method=method,
                                            n_fixed=len(wide), n_common=len(vals),
                                            offset=vals[method].median() if len(vals)>=100 else np.nan))
    if not details:
        return
    detail = pd.DataFrame(details).merge(table.drop_duplicates(["panel","region_id"])
                  [["panel","region_id","patient_id"]], on=["panel","region_id"])
    detail.to_csv(out / "anchor_common_region_values.csv", index=False)
    pd.DataFrame(retention).to_csv(out / "anchor_retention.csv", index=False)
    pd.DataFrame(validation).to_csv(out / "anchor_reproduction_check.csv", index=False)
    tests = []
    for (panel, marker, selection), g in detail.groupby(["panel", "marker", "selection"]):
        partial = []
        for (a,b), pair in g.groupby(["a","b"]):
            q = pair.rename(columns={"offset":"common_offset"}).assign(status="ok")
            stat = tb.stats(panel, ("common_offset",), table=q, matched_regions=True)
            partial.append(stat)
        combined = pd.concat(partial, ignore_index=True)
        if combined.empty:
            continue
        running = 0.
        for rank, idx in enumerate(combined.p_raw.sort_values().index):
            running = max(running,min(1.,combined.loc[idx,"p_raw"]*(len(combined)-rank)))
            combined.loc[idx,"p_holm"] = running
        tests.append(combined.assign(panel=panel, marker=marker, selection=selection))
    if tests:
        all_tests = pd.concat(tests, ignore_index=True)
        for _, g in all_tests.groupby(["panel", "selection"]):
            running = 0.
            for rank, idx in enumerate(g.p_raw.sort_values().index):
                running = max(running, min(1., all_tests.loc[idx, "p_raw"] * (len(g)-rank)))
                all_tests.loc[idx, "p_holm_all_endpoints"] = running
        all_tests.to_csv(out / "anchor_common_tests.csv", index=False)


PALOM_BLOCK_PX = 1024
BLOCK_PERIOD_TOL_PX = 20


def grid_table(table, manifest=None):
    """Periodic-grid detection per panel and method.

    ``consistent_regions`` needs a period on both axes agreeing within 2%; a
    narrow strip rarely yields a period across its short axis, so that count is
    a lower bound.  ``period_1024_either`` counts outputs whose recovered
    period on at least one axis lies within BLOCK_PERIOD_TOL_PX of the PALOM
    block size; ``either_period`` shows how often any period is recovered at
    all, which is high for every method because anatomy is periodic too.
    With ``manifest`` the table is restricted to the common cohort first."""
    near = lambda v: v.notna() & ((v - PALOM_BLOCK_PX).abs() <= BLOCK_PERIOD_TOL_PX)
    ok = table[table.status == "ok"]
    if manifest is not None:
        keys = set(zip(manifest.panel, manifest.region_id))
        ok = ok[[k in keys for k in zip(ok.panel, ok.region_id)]]
    grid = []
    for (panel, method), g in ok.groupby(["panel", "method"]):
        both = g.seam_period_rows.notna() & g.seam_period_cols.notna()
        either = g.seam_period_rows.notna() | g.seam_period_cols.notna()
        consistent = g.seam_grid_consistent.eq(True) & both
        block = near(g.seam_period_rows) | near(g.seam_period_cols)
        grid.append(dict(panel=panel, method=method, readable_regions=len(g),
                         score_measurable=int(g.seam_score.notna().sum()),
                         either_period=int(either.sum()), both_periods=int(both.sum()),
                         consistent_regions=int(consistent.sum()),
                         period_1024_either=int(block.sum()),
                         median_row_period=g.loc[consistent, "seam_period_rows"].median(),
                         median_col_period=g.loc[consistent, "seam_period_cols"].median()))
    return pd.DataFrame(grid)


def statistics(out):
    table = pd.read_parquet(out / "metrics_corrected.parquet")
    original = pd.read_parquet(out / "metrics_original.parquet")
    manifest = pd.read_csv(out / "cohort_manifest.csv", dtype={"patient_id":str})
    tb.reliability_table(table, manifest).to_csv(out / "table1_reliability.csv", index=False)
    tb.describe(iqr=True, table=table).reset_index().to_csv(out / "table2_metrics.csv", index=False)
    tests = []
    for panel in sorted(tb.PANELS):
        for label, source, matched in [("original", original, False),
                                        ("corrected", table, False),
                                        ("matched_regions", table, True)]:
            tests.append(tb.stats(panel, table=source, matched_regions=matched)
                         .assign(panel=panel, analysis=label))
    all_tests = pd.concat(tests, ignore_index=True)
    all_tests.to_csv(out / "table3_tests_all_versions.csv", index=False)
    all_tests[all_tests.analysis == "matched_regions"].to_csv(out / "table3_tests.csv", index=False)
    counts, binary = binary_tests(table, manifest)
    counts.to_csv(out / "table4_failure_counts.csv", index=False)
    binary.to_csv(out / "table5_failure_tests.csv", index=False)
    anchor_tables(out, table)
    # Metric-specific denominators and quartiles (generic describe counts are
    # overall row counts and must not be mistaken for each metric's n).
    desc = []
    for panel in sorted(tb.PANELS):
        for method in tb.METHODS:
            z = table[(table.panel == panel) & (table.method == method) & (table.status == "ok")]
            for metric in tb.STAT_METRICS:
                if metric not in z:
                    continue
                u = z.dropna(subset=[metric])
                if metric in tb.DEFORM_COLUMNS:
                    u = u[u.deform_inliers >= 100]
                patients = u.groupby("patient_id")[metric].median()
                if len(patients):
                    desc.append(dict(panel=panel, method=method, metric=metric,
                                     n_regions=len(u), n_patients=len(patients),
                                     median=patients.median(), q25=patients.quantile(.25),
                                     q75=patients.quantile(.75)))
    pd.DataFrame(desc).to_csv(out / "table2_endpoint_denominators.csv", index=False)
    grid_table(table, manifest).to_csv(out / "table7_grid_detection.csv", index=False)


# ---------------------------------------------------------------------------
# Bright-tissue mask sensitivity (formerly taper_mask_sensitivity)
# The historical HSV mask rejects all pixels with V >= 248, including saturated
# pink tissue. This sensitivity removes only that upper cap. It is a mask
# diagnostic, not independent anatomical ground truth or a tuned acceptance rule.
# ---------------------------------------------------------------------------
def bright_tissue_mask(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    saturation,value=hsv[...,1],hsv[...,2]
    mask=(value>24)&((saturation>16)|(value<215))
    return cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,
                            np.ones((3,3),np.uint8)).astype(bool)


def _bright_score(case):
    cv2.setNumThreads(1)
    row={k:case[k] for k in ["panel","region_id","method"]}
    try:
        _,mask_path=tb.fixed_inputs(case["panel"],case["region_id"])
        rgb=tb._as_rgb_u8(tb._vips_thumbnail(Path(case["output_path"])))
        h,w=rgb.shape[:2]
        fixed=cv2.resize(tb._vips_thumbnail(mask_path)[...,0],(w,h),interpolation=cv2.INTER_NEAREST)>0
        old=tb._moving_tissue_mask(rgb);new=bright_tissue_mask(rgb)
        row.update(mask_coverage_bright=float((fixed&new).sum()/max(fixed.sum(),1)),
                   soft_dice_bright=float(2*(fixed&new).sum()/max(fixed.sum()+new.sum(),1)),
                   added_pixels_inside_fixed=int((new&~old&fixed).sum()),
                   fixed_pixels=int(fixed.sum()),mask_sensitivity_status="ok")
    except Exception as e:row["mask_sensitivity_status"]=str(e)
    return row


def bright_mask(out=DEFAULT_OUT, workers=8):
    table=pd.read_parquet(out/"metrics_corrected.parquet")
    cases=table[table.status=="ok"].to_dict("records")
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(_bright_score,c) for c in cases]
        for i,f in enumerate(as_completed(futures),1):
            rows.append(f.result())
            if i%40==0:print(i,len(cases),flush=True)
    fresh=pd.DataFrame(rows)
    fresh.to_csv(out/"mask_sensitivity.csv",index=False)
    columns=[c for c in fresh if c not in KEY]
    table=table.drop(columns=[c for c in columns if c in table]).merge(fresh,on=KEY,how="left")
    table.to_parquet(out/"metrics_corrected.parquet",index=False)
    manifest=pd.read_csv(out/"cohort_manifest.csv")
    alt=table.copy();alt["mask_coverage"]=alt.mask_coverage_bright
    counts,tests=binary_tests(alt,manifest)
    counts.to_csv(out/"mask_sensitivity_flag_counts.csv",index=False)
    tests.to_csv(out/"mask_sensitivity_flag_tests.csv",index=False)


# ---------------------------------------------------------------------------
# Frozen-code three-condition refinement ablation (formerly taper_gate_ablation)
# Captures the proposed B-spline before the gate in a byte-frozen source copy and
# scores all three maps on the same 1 um grayscale grid. Never writes production images.
# ---------------------------------------------------------------------------
def gate_region(task):
    import SimpleITK as sitk
    region, snapshot, out, worker_count = task
    out=Path(out); target=out/f"{region}.json"
    if target.exists(): return json.loads(target.read_text())
    cv2.setNumThreads(1);sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    spec=importlib.util.spec_from_file_location("frozen_core",snapshot)
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    started=time.perf_counter()
    result=dict(region_id=region,status="pending",concurrent_workers=worker_count,sitk_threads=1)
    try:
        pair=tb._pairs("60ch")[region]
        sample,area,he_path,dapi_path,mask_path,markers=pair
        he=core.load_he_rgb(he_path)
        tissue=core.load_single_channel(mask_path)
        fs=core.choose_mask_step(tissue.shape);ms=core.choose_mask_step(he.shape[:2])
        fixed,fi=core.extract_fixed_mask_candidates_small(mask_path,fs)
        moving,_,mi=core.extract_he_mask_candidates_and_gray_small(he,ms)
        chosen=core.choose_best_coarse_masks(fixed,moving,fi,mi)
        affine=core.scale_affine_to_fullres(chosen["polish_info"]["matrix"],fs,ms)
        coarse_seconds=time.perf_counter()-started
        local=core.run_local_refinement(dapi_path,markers,mask_path,he,affine,10,
                    fixed_candidate_name=chosen["fixed_name"],moving_candidate_name=chosen["moving_name"])
        refine_seconds=time.perf_counter()-started-coarse_seconds
        candidate=local.get("candidate_transform")
        result.update(status="ok",accepted=bool(local["accepted"]),message=local["message"],
                      candidate_available=candidate is not None,coarse_seconds=coarse_seconds,
                      refine_seconds=refine_seconds,seed_dice=chosen["seed_info"]["dice"],
                      affine_dice=chosen["polish_info"]["dice"],
                      before_mi=float(local["before_mi"]),after_mi=float(local["after_mi"]),
                      before_corr=float(local["before_metrics"]["corr"]),
                      after_corr=float(local["after_metrics"]["corr"]),
                      before_mae=float(local["before_metrics"]["mae"]),
                      after_mae=float(local["after_metrics"]["mae"]),
                      affine_mask_dice=float(local["affine_mask_dice"]),
                      refined_mask_dice=float(local["local_mask_dice"]))
        # A single fixed grid for all outputs avoids full-slide export costs.
        # Physical coordinates here are native CODEX pixels, matching the core.
        fixed_mask=tb._boundary_scaled(mask_path,tb.CODEX_UM_PER_PIXEL)>0
        height,width=fixed_mask.shape
        gray=cv2.cvtColor(he,cv2.COLOR_RGB2GRAY)
        scale=tb.HE_MEASURED_UM_PER_PIXEL
        gray=cv2.resize(gray,(round(gray.shape[1]*scale),round(gray.shape[0]*scale)),interpolation=cv2.INTER_AREA)
        del he,tissue
        source=sitk.GetImageFromArray(gray.astype(np.float32));source.SetSpacing((1/scale,)*2)
        a3=np.eye(3);a3[:2]=affine
        inv=np.linalg.inv(a3)
        affine_tx=sitk.AffineTransform(2)
        affine_tx.SetMatrix(inv[:2,:2].ravel().tolist());affine_tx.SetTranslation(inv[:2,2].tolist())
        sitk.WriteTransform(affine_tx,str(out/f"{region}_affine.tfm"))
        if candidate is not None:sitk.WriteTransform(candidate,str(out/f"{region}_candidate.tfm"))
        dapi=cv2.GaussianBlur(tb._boundary_scaled(dapi_path,tb.CODEX_UM_PER_PIXEL).astype(np.float32),(0,0),2.)
        offsets=np.arange(-30,30.01,.5,dtype=np.float32)
        reference={}
        for marker,path in tb.marker_inputs("60ch",region).items():
            samples=tb._boundary_samples(tb._boundary_scaled(path,tb.CODEX_UM_PER_PIXEL),fixed_mask)
            if samples is not None:reference[marker]=(samples,tb._boundary_profiles(dapi,samples,offsets))
        frames=[]
        for mode,tx in [("affine",None),("always_refined",candidate),("gated",candidate if local["accepted"] else None)]:
            if mode=="always_refined" and candidate is None:continue
            transform=sitk.CompositeTransform(2);transform.AddTransform(affine_tx)
            if tx is not None:transform.AddTransform(tx)
            rendered=sitk.Resample(source,[width,height],transform,sitk.sitkLinear,
                                  [0.,0.],[1/tb.CODEX_UM_PER_PIXEL]*2,[1.,0.,0.,1.],255.,sitk.sitkFloat32)
            darkness=cv2.GaussianBlur(255.-sitk.GetArrayFromImage(rendered),(0,0),2.)
            for marker,(samples,profiles) in reference.items():
                lag,q=tb._boundary_lags(profiles,tb._boundary_profiles(darkness,samples,offsets))
                frames.append(pd.DataFrame(dict(region_id=region,mode=mode,marker=marker,
                                anchor_id=np.arange(len(q)),lag_um=lag,ncc=q)))
        if frames:pd.concat(frames,ignore_index=True).to_parquet(out/f"{region}_profiles.parquet",index=False)
        result["total_seconds"]=time.perf_counter()-started
    except Exception as exc:
        result.update(status="error",error=f"{type(exc).__name__}: {exc}",total_seconds=time.perf_counter()-started)
    target.write_text(json.dumps(result,indent=2))
    return result


def gate_run(root=DEFAULT_OUT, workers=4, limit=None):
    out=Path(root)/"gate_ablation";out.mkdir(exist_ok=True)
    snapshot=out/"core_snapshot.py"
    source=Path(tb.HERE/"register_he_to_codex_60.py").read_text()
    if not snapshot.exists():
        original=out/"core_original.py";original.write_text(source)
        needle="        if accepted:\n            local_info.update("
        assert source.count(needle)==1
        # Instrumentation only: retain the candidate even when rejected.
        instrumented=source.replace(needle,"        local_info['candidate_transform'] = refined_tx\n"+needle)
        snapshot.write_text(instrumented)
        (out/"protocol.json").write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            snapshot_sha256=hashlib.sha256(instrumented.encode()).hexdigest(),
            change="retain candidate_transform before the unchanged acceptance condition",
            evaluation_um_per_pixel=1.,local_step=10,sitk_threads=1,
            limitation="single-resampling grayscale evaluation; not production RGB export or expert anatomical validation"),indent=2))
    manifest=pd.read_csv(Path(root)/"cohort_manifest.csv")
    regions=sorted(manifest[manifest.panel=="60ch"].region_id)
    if limit:regions=regions[:limit]
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(gate_region,(r,str(snapshot),str(out),workers)) for r in regions]
        for n,j in enumerate(as_completed(jobs),1):
            r=j.result();records.append(r)
            print(n,len(regions),r["region_id"],r["status"],r.get("accepted"),r.get("error",""),flush=True)
    pd.DataFrame(records).to_csv(out/"gate_decisions.csv",index=False)
    gate_summarize(root)


def gate_summarize(root):
    out=Path(root)/"gate_ablation"
    manifest=pd.read_csv(Path(root)/"cohort_manifest.csv")
    manifest=manifest[manifest.panel=="60ch"]
    rows,retention=[],[]
    decision_files=[p for p in out.glob("*.json") if p.name not in ["protocol.json"]]
    decisions=[json.loads(p.read_text()) for p in decision_files]
    decisions=[r for r in decisions if "region_id" in r]
    if decisions:
        pd.DataFrame(decisions).sort_values("region_id").to_csv(out/"gate_decisions.csv",index=False)
    decision_map={r["region_id"]:r for r in decisions}
    consistency=[]
    for path in sorted(out.glob("*_profiles.parquet")):
        frame=pd.read_parquet(path)
        for (region,marker),z in frame.groupby(["region_id","marker"]):
            lag=z.pivot(index="anchor_id",columns="mode",values="lag_um")
            quality=z.pivot(index="anchor_id",columns="mode",values="ncc")
            selected="always_refined" if decision_map[region].get("accepted") else "affine"
            if selected in lag and "gated" in lag:
                equal=np.array_equal(lag[selected].to_numpy(),lag.gated.to_numpy())
                consistency.append(dict(region_id=region,marker=marker,selected=selected,
                                        exact_selected_profile_match=equal))
                if not equal:raise AssertionError(f"gate selected-map mismatch: {region} {marker}")
            modes=["affine","always_refined","gated"]
            if not all(m in lag for m in modes):continue
            common=quality[modes].gt(tb.BOUNDARY_MIN_NCC).all(axis=1)
            for mode in modes:
                keep=quality[mode]>tb.BOUNDARY_MIN_NCC
                retention.append(dict(region_id=region,marker=marker,mode=mode,
                    n_fixed=len(lag),n_accepted=int(keep.sum()),n_common=int(common.sum()),
                    retention=float(keep.mean())))
                rows.append(dict(region_id=region,method=mode,marker=marker,
                                 offset=lag.loc[common,mode].abs().median() if common.sum()>=100 else np.nan,
                                 status="ok",n_common=int(common.sum())))
    if not rows:return
    pd.DataFrame(consistency).to_csv(out/"selected_map_checks.csv",index=False)
    regional=pd.DataFrame(rows).merge(manifest,on="region_id")
    regional.to_csv(out/"common_anchor_region_values.csv",index=False)
    pd.DataFrame(retention).to_csv(out/"retention.csv",index=False)
    # Descriptive selected subset: no new hypothesis tests or causal inference.
    rejected={r["region_id"] for r in decisions if r.get("status")=="ok" and not r.get("accepted")}
    descriptive=[]
    for marker,z in regional[regional.region_id.isin(rejected)].groupby("marker"):
        wide=z.pivot(index=["patient_id","region_id"],columns="method",values="offset").dropna()
        patient=wide.groupby(level="patient_id").median()
        if patient.empty:continue
        delta=patient.always_refined-patient.gated
        descriptive.append(dict(marker=marker,n_regions=len(wide),n_patients=len(patient),
            median_always_minus_gated=delta.median(),q25=delta.quantile(.25),q75=delta.quantile(.75),
            gated_lower=int((delta>0).sum()),always_lower=int((delta<0).sum()),ties=int((delta==0).sum())))
    pd.DataFrame(descriptive).to_csv(out/"rejected_subset_descriptive.csv",index=False)
    tests=[]
    for marker,z in regional.groupby("marker"):
        stat=tb.stats("60ch",("offset",),table=z,matched_regions=True,
                      methods=("affine","always_refined","gated"))
        if not stat.empty:tests.append(stat.assign(marker=marker))
    if tests:
        combined=pd.concat(tests,ignore_index=True)
        running=0.
        for rank,idx in enumerate(combined.p_raw.sort_values().index):
            running=max(running,min(1.,combined.loc[idx,"p_raw"]*(len(combined)-rank)))
            combined.loc[idx,"p_holm_all_endpoints"]=running
        combined.to_csv(out/"gate_tests.csv",index=False)


# ---------------------------------------------------------------------------
# Common cohort re-summary (formerly taper_common_cohort)
# ---------------------------------------------------------------------------
def cohort():
    """Re-summarize cached measurements on the fixed four-method readable cohort."""
    OUT = ANALYSIS
    OUT.mkdir(exist_ok=True)
    table = pd.read_parquet(SOURCE/'metrics_corrected.parquet')
    main = table[table.panel.eq('60ch')]
    common = set.intersection(*(set(main.loc[main.method.eq(m) & main.status.eq('ok'), 'region_id']) for m in tb.METHODS))
    expected = {'taper_he': 115, 'taper_v2': 116}.get(tb.TAPER_ARM)
    if expected is None or len(common) != expected:
        raise ValueError(f"Unexpected {tb.TAPER_ARM} common cohort: {len(common)} regions (expected {expected})")
    print(f'common cohort: {len(common)} regions with status ok for every arm in {tb.METHODS}')
    manifest = pd.read_csv(SOURCE/'cohort_manifest.csv')
    manifest = manifest[manifest.panel.ne('60ch') | manifest.region_id.isin(common)]
    manifest.to_csv(OUT/'cohort_manifest.csv', index=False)
    for name in ['metrics_corrected.parquet', 'metrics_original.parquet']:
        frame = pd.read_parquet(SOURCE/name)
        frame = frame[frame.panel.ne('60ch') | frame.region_id.isin(common)]
        frame.to_parquet(OUT/name, index=False)
    for sub in ['anchors', 'gate_ablation']:
        (OUT/sub).mkdir(exist_ok=True)
    for region in sorted(common):
        for src in [SOURCE/'anchors'/f'60ch_{region}.parquet', SOURCE/'gate_ablation'/f'{region}.json', SOURCE/'gate_ablation'/f'{region}_profiles.parquet']:
            if src.exists():
                dest = OUT/src.parent.name/src.name
                if not dest.exists(): dest.symlink_to(src)
    (OUT/'anchor_status_60ch.json').write_text(json.dumps({'regions': sorted(common), 'source': str(SOURCE)}))
    for name in ['mask_audit.pdf', 'bright_mask_audit.pdf']:
        if (SOURCE/name).exists():   # one-off audit documents; absent in a fresh cache
            shutil.copy2(SOURCE/name, OUT/name)
    statistics(OUT)
    selected = pd.read_parquet(OUT/'metrics_corrected.parquet')
    bright = selected.copy()
    bright['mask_coverage'] = bright.mask_coverage_bright
    counts, tests = binary_tests(bright, manifest)
    counts.to_csv(OUT/'mask_sensitivity_flag_counts.csv', index=False)
    tests.to_csv(OUT/'mask_sensitivity_flag_tests.csv', index=False)
    if tb.TAPER_ARM == 'taper_he':
        gate_summarize(OUT)   # frozen-code three-condition ablation; taper_v2 writes its own tables (taper_v2.py --ablation-tables)
    checks = pd.read_csv(OUT/'anchor_reproduction_check.csv')
    assert checks.absolute_difference.dropna().eq(0).all()
    decisions = pd.read_csv(OUT/'gate_ablation/gate_decisions.csv')
    assert set(decisions.region_id) == common
    provenance = {'source': str(SOURCE), 'selection': '60ch region has status ok for every method', 'n_regions': len(common), 'n_patients': int(manifest.query('panel == "60ch"').patient_id.nunique()), 'excluded_region_ids': sorted(set(main.region_id)-common), 'source_ledger_sha256': hashlib.sha256((SOURCE/'metrics_corrected.parquet').read_bytes()).hexdigest(), 'anchor_reproduction_checks': int(checks.absolute_difference.notna().sum()), 'accepted': int(decisions.accepted.sum()), 'rejected': int((~decisions.accepted).sum())}
    (OUT/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(provenance, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["cohort", "prepare", "anchors", "stats", "bright-mask", "gate"])
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="SOURCE directory for prepare/anchors/stats/bright-mask/gate")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--panel", choices=list(tb.PANELS), default="60ch")
    p.add_argument("--limit", type=int, help="gate: first N regions only")
    a = p.parse_args()
    if a.stage == "cohort": cohort()
    elif a.stage == "prepare": prepare(a.out)
    elif a.stage == "anchors": anchors(a.out, a.workers, a.panel)
    elif a.stage == "stats": statistics(a.out)
    elif a.stage == "bright-mask": bright_mask(a.out, a.workers)
    elif a.stage == "gate": gate_run(a.out, a.workers, a.limit)


if __name__ == "__main__":
    main()
