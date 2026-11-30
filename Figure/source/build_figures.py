"""Every TAPER figure and the statistics report. Reads only cached measurements and the
registered source TIFFs; never runs registration or overwrites an image.

    python Figure/source/build_figures.py publication  # all eight manuscript figures + endpoint summary
    python Figure/source/build_figures.py report       # complete statistics PDF/HTML
    python Figure/source/build_figures.py field        # Supplementary Fig S2 only
    python Figure/source/build_figures.py all          # report + field

Each figure notebook writes one SVG into Figure/ or Figure/Supplement/ and
exports the corresponding PNG. Run from the repository root. Figure provenance
is written to results/figures/figure_provenance.json.
"""
import os
from pathlib import Path
import sys, json, hashlib, html, subprocess, time, shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd
import pyvips
from skimage.filters import threshold_otsu
from skimage.measure import find_contours
from figurefirst import mpl_functions

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figurefirst as pf

plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "svg.fonttype": "none"})

PAPER_FIGURES = Path(__file__).resolve().parents[1]
REPO = PAPER_FIGURES.parent
ROOT = REPO / "alignment"
sys.path.insert(0, str(ROOT))
import taper_benchmark as tb
from taper_analysis import ANALYSIS, SOURCE, bright_tissue_mask

OUT = ANALYSIS
RESULTS = REPO / "results/figures"

# =============================================================================
# Statistics report, Figure 4 and Figure 5
# =============================================================================
TAPER = os.environ.get("TAPER_ARM", "taper_he")   # which TAPER arm the figures show (see taper_benchmark.TAPER_ARM)
if TAPER == "taper_v2" and "TAPER_CACHE_DIR" not in os.environ:
    raise ValueError("Set TAPER_CACHE_DIR to the v2 cache before building figures")
if TAPER != tb.TAPER_ARM:
    raise ValueError("Figure arm and benchmark arm differ")
LABEL = {TAPER: "TAPER-HE", "palom": "PALOM", "valis": "VALIS", "deeperhistreg": "DeeperHistReg"}
COLOR = {TAPER: "#146c94", "palom": "#c44959", "valis": "#79599a", "deeperhistreg": "#b88227"}
NAMES = {"mask_coverage":"Whole-tissue coverage", "soft_dice":"Tissue Dice",
         "corr":"DAPI-H&E correlation", "masked_mi":"DAPI-H&E mutual information",
         "seam_score":"Periodic seam score", "abs_logJ_med":"Estimated median |log J|",
         "mask_coverage_bright":"Coverage with bright-tissue mask (sensitivity)",
         "soft_dice_bright":"Dice with bright-tissue mask (sensitivity)",
         "abs_logJ_p95":"Estimated 95th percentile |log J|", "bending_energy":"Estimated bending energy",
         "fold_frac":"Estimated nonpositive-J fraction", "resid_disp_um":"Median residual displacement (um)",
         "resid_disp_p95_um":"95th percentile residual displacement (um)",
         "cd10_bnd_med_um":"CD10-anchor median nuclear offset (um)",
         "muc1_bnd_med_um":"MUC1-anchor median nuclear offset (um)",
         "cd10_bnd_p90_um":"CD10-anchor 90th percentile offset (um)",
         "muc1_bnd_p90_um":"MUC1-anchor 90th percentile offset (um)"}


def fmt(x):
    if pd.isna(x): return "--"
    if x == 0: return "0"
    return f"{x:.3g}"


def ci(row):
    return f"{fmt(row.median_delta)} [{fmt(row.delta_lo)}, {fmt(row.delta_hi)}]"


def latex_table(frame, widths=None):
    return frame.to_latex(index=False, escape=True, longtable=True,
                          float_format=fmt,
                          column_format=widths or "l"*len(frame.columns))


def forest(tests):
    metrics = ["mask_coverage", "cd10_bnd_med_um", "muc1_bnd_med_um", "seam_score",
               "abs_logJ_med", "bending_energy", "fold_frac", "soft_dice"]
    fig, axes = plt.subplots(4, 2, figsize=(10, 11), constrained_layout=True)
    common=(pd.read_csv(OUT/"anchor_common_tests.csv")
            if (OUT/"anchor_common_tests.csv").exists() else None)
    for index, (ax, metric) in enumerate(zip(axes.ravel(), metrics)):
        g = tests[(tests.panel=="60ch") & (tests.metric==metric) & (tests.a==TAPER)]
        if common is not None and metric in ["cd10_bnd_med_um","muc1_bnd_med_um"]:
            marker=metric.split("_")[0].upper()
            g=common[(common.marker==marker)&(common.selection=="pair_common")&(common.a==TAPER)]
        for y, arm in enumerate(["palom", "valis", "deeperhistreg"]):
            r = g[g.b==arm].iloc[0]
            ax.plot([r.delta_lo,r.delta_hi],[y,y],color=COLOR[arm],lw=2)
            ax.plot(r.median_delta,y,"o",color=COLOR[arm])
        ax.axvline(0,color=".5",lw=.7)
        ax.set_yticks(range(3),["vs PALOM","vs VALIS","vs DeeperHistReg"])
        ax.invert_yaxis(); ax.set_title(chr(65+index)+"  "+NAMES[metric],fontsize=10,loc="left")
        ax.set_xlabel("TAPER minus comparator; native units",fontsize=8)
        ax.tick_params(labelsize=8);ax.spines[["top","right"]].set_visible(False)
        ax.margins(x=.15,y=.3)
    fig.suptitle("Same regions within paired patients | median difference and 95% CI\nLocal offsets use pair-common anchors; all-four sensitivity reported separately",fontsize=12)
    fig.savefig(OUT/"matched_effects.pdf");fig.savefig(OUT/"matched_effects.png",dpi=300);plt.close(fig)


def _abs_values(metric, marker=None):
    """One finite value per method/region, with the inferential reliability rules."""
    if metric == "common_offset":
        a = pd.read_csv(OUT/"anchor_common_region_values.csv")
        a = a[(a.panel=="60ch") & (a.selection=="all_four_common") & (a.marker==marker)]
        d = a.rename(columns={"offset":"value"})[["method","region_id","value"]]
    else:
        d = pd.read_parquet(OUT/"metrics_corrected.parquet")
        d = d[(d.panel=="60ch") & d.status.eq("ok")]
        if metric in {"abs_logJ_med", "abs_logJ_p95", "bending_energy", "fold_frac",
                      "resid_disp_um", "resid_disp_p95_um"}:
            d = d[d.deform_inliers >= 100]
        d = d.rename(columns={metric:"value"})[["method","region_id","value"]]
    d = d[np.isfinite(d.value)].copy()
    # Repeated comparator records are harmless only when their values agree.
    if (d.groupby(["method", "region_id"]).value.nunique() > 1).any():
        raise ValueError(f"Conflicting region values for {metric}/{marker}")
    return d.drop_duplicates(["method", "region_id"]).reset_index(drop=True)


ORDER = [TAPER, "palom", "valis", "deeperhistreg"]
SHORT = {TAPER: "TAPER-HE", "palom": "PALOM", "valis": "VALIS", "deeperhistreg": "DHR"}  # DHR is defined in the Fig 2 caption


def _ticks(lo, hi, n=4, log=False):
    """A few round ticks covering [lo, hi]; smart-bounded spines stop at the end ticks."""
    if log:
        return [10.**k for k in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)]
    t = np.asarray(MaxNLocator(nbins=n, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi))
    first = t[t <= lo + 1e-12].max()
    last = t[t >= hi - 1e-12].min()
    return [float(v) for v in t if first - 1e-12 <= v <= last + 1e-12]


def _pad(ticks, frac=.04):
    span = ticks[-1] - ticks[0]
    return ticks[0] - frac*span, ticks[-1] + frac*span


def _ptxt(p):
    """Two significant digits, keeping the trailing zero of values such as 0.10."""
    if p < 1e-3:
        return "p<0.001"
    return f"p={p:.2f}" if p >= .1 else f"p={p:.2g}"


def _strip_box(ax, frame, ylabel, log=False, yticks=None, show_n=True):
    """Regional values, one dot per region, with median and interquartile box."""
    rng = np.random.default_rng(0)
    for x, m in enumerate(ORDER):
        v = frame[frame.method==m].value.to_numpy()
        ax.scatter(x + rng.uniform(-.22,.22,len(v)), v, s=5, color=COLOR[m], alpha=.45, lw=0)
        q1,q2,q3 = np.percentile(v,[25,50,75])
        ax.plot([x-.3,x+.3],[q2,q2],color="black",lw=1.4)
        ax.plot([x-.3,x+.3,x+.3,x-.3,x-.3],[q1,q1,q3,q3,q1],color="black",lw=.5)
    n = frame.groupby("method").region_id.nunique()
    if log:
        ax.set_yscale("log"); ax.yaxis.set_minor_locator(NullLocator())
    values = frame.value.to_numpy()
    yticks = yticks or _ticks(values.min(), values.max(), log=log)
    ax.set_ylim((yticks[0], yticks[-1]) if log else _pad(yticks, .03))
    ax.set_xlim(-.6, len(ORDER) - .4)
    pf.plot_axis(ax, xticks=list(range(len(ORDER))), yticks=yticks)
    ax.set_xticklabels([f"{SHORT[m]}\nn={n.get(m,0)}" if show_n else SHORT[m] for m in ORDER])
    if log:
        ax.set_yticklabels([f"{t:g}" for t in yticks])
    ax.set_ylabel(ylabel)


def _fmt_ticks(ax, ticks, axis="x", log=False):
    """Plain tick labels (0 not 0.000) with a typographic minus; powers of ten on long log axes."""
    if log and np.log10(ticks[-1] / ticks[0]) > 4:
        labels = [rf"$10^{{{int(round(np.log10(t)))}}}$" for t in ticks]
    else:
        labels = [f"{t:g}".replace("-", "\u2212") for t in ticks]
    (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)(labels)


def _strip_rows(ax, frame, xlabel, xticks=None, ylabels=True, log=False):
    """Regional values as horizontal rows, one per method in ORDER, with median and IQR box.

    The per-method region count sits in a column to the right. Returns the small texts."""
    rng = np.random.default_rng(0)
    small = []
    for y, m in enumerate(ORDER):
        v = frame[frame.method==m].value.to_numpy()
        ax.scatter(v, y + rng.uniform(-.2, .2, len(v)), s=4, color=COLOR[m], alpha=.45, lw=0)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q2, q2], [y-.28, y+.28], color="black", lw=1.4)
        ax.plot([q1, q3, q3, q1, q1], [y-.28, y-.28, y+.28, y+.28, y-.28], color="black", lw=.5)
        small.append(ax.text(1.04, y, f"n={len(v)}", ha="left", va="center",
                             transform=blended_transform_factory(ax.transAxes, ax.transData)))
    values = frame.value.to_numpy()
    if log:
        ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator())
    xticks = xticks or _ticks(values.min(), values.max(), log=log)
    if log and len(xticks) > 6:
        xticks = xticks[::2] if (len(xticks) - 1) % 2 == 0 else xticks[::2] + [xticks[-1] * 10]
    ax.set_xlim((xticks[0], xticks[-1]) if log else _pad(xticks, .03)); ax.set_ylim(len(ORDER) - .4, -.6)
    if ylabels:
        pf.plot_axis(ax, xticks=xticks, yticks=list(range(len(ORDER))))
        ax.set_yticklabels([SHORT[m] for m in ORDER])
    else:
        pf.plot_axis(ax, spines=["bottom"], xticks=xticks)
    _fmt_ticks(ax, xticks, log=log)
    ax.set_xlabel(xlabel)
    return small


def _paired(ax, rows, xlabel, unit_note="", direction_note=True, show_stats=True,
            shade_lower=False, xticks=None, ylabels=True, stats_right=False, positions=None, n_rows=None):
    """Patient-paired effects, one row per comparator with median and 95% interval.

    rows: list of (label, comparator, median, lo, hi, n, p_holm, marker_style).
    With stats_right the paired-patient count and Holm p sit in a column to the
    right of the axis instead of inside the tick labels. positions/n_rows place the
    rows on a grid shared with neighbouring panels (Fig 2 puts TAPER-HE on row 0);
    without y labels only the bottom spine is drawn. Returns the small text
    artists so the caller can size them after set_fontsize.
    """
    small = []
    positions = list(positions if positions is not None else range(len(rows)))
    for y,(label, arm, med, lo, hi, n, p, style) in zip(positions, rows):
        ax.plot([lo,hi],[y,y],color=COLOR[arm],lw=2,solid_capstyle="butt")
        ax.plot(med,y,style,color=COLOR[arm],ms=5, mfc=COLOR[arm] if style=="o" else "white")
        if stats_right:
            small.append(ax.text(1.04, y, f"n={n}, {_ptxt(p)}", ha="left", va="center",
                                 transform=blended_transform_factory(ax.transAxes, ax.transData)))
    ax.axvline(0,color=".55",lw=.6,zorder=0)
    ax.set_ylim((n_rows or len(rows))-.4, -.6)
    values = [v for r in rows for v in r[3:5]] + [0.]
    xticks = xticks or _ticks(min(values), max(values))
    # Explicit ticks describe the scale but must not crop an estimate or interval.
    ax.set_xlim(*_pad([min(min(values), xticks[0]), max(max(values), xticks[-1])], .06))
    if ylabels:
        pf.plot_axis(ax, xticks=xticks, yticks=positions)
        if stats_right or not show_stats:
            ax.set_yticklabels([SHORT[r[1]] for r in rows])
        else:
            ax.set_yticklabels([f"{r[0]}\nn={r[5]}, {_ptxt(r[6])}" for r in rows])
    else:
        pf.plot_axis(ax, spines=["bottom"], xticks=xticks)
    _fmt_ticks(ax, xticks)
    ax.set_xlabel(xlabel)
    if shade_lower:
        ax.axvspan(ax.get_xlim()[0], 0, color=".92", zorder=0)
    if direction_note:
        small.append(ax.text(0.0, 1.02, "\u2190 lower for TAPER-HE", transform=ax.transAxes,
                             va="bottom", ha="left", color=".3"))
    if unit_note:
        small.append(ax.text(0.98, 0.02, unit_note, transform=ax.transAxes, ha="right", color=".4"))
    return small


SUPPLEMENT = PAPER_FIGURES / "Supplement"


def save_figure(fig, stem, folder=SUPPLEMENT):
    """One SVG per figure in the manuscript folder, plus the PNG exported from that SVG."""
    svg = folder / f"{stem}.svg"
    fig.savefig(svg, dpi=300)
    plt.close(fig)
    pf.export_cropped(svg, svg.with_suffix(".png"))


def record_provenance(figure, data):
    """Provenance for every figure in one file, one entry per figure."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "figure_provenance.json"
    entries = json.loads(path.read_text()) if path.exists() else {}
    entries[figure] = data
    path.write_text(json.dumps(entries, indent=2, default=str) + "\n")


def _row(frame, arm, style="o"):
    r = frame[frame.b==arm].iloc[0]
    return (f"vs {LABEL[arm]}", arm, r.median_delta, r.delta_lo, r.delta_hi, int(r.n_patients), float(r.p_holm), style)


def supporting_figure(tests):
    """Supplement: marker-tail offsets and reliability-filtered secondary distortion measures.

    Left: regional values on the four method rows. Right: patient-paired TAPER-HE
    minus comparator on the same rows (TAPER-HE is the reference row)."""
    t=tests[tests.panel.eq("60ch") & tests.a.eq(TAPER)]
    metrics=[("cd10_bnd_p90_um","CD10 90th percentile offset (\u00b5m)",False,[0,5,10,15],[-2,0,2]),
             ("muc1_bnd_p90_um","MUC1 90th percentile offset (\u00b5m)",False,[0,5,10,15],[-4,0,4]),
             ("bending_energy","Estimated bending energy",True,None,[-.08,-.04,0,.04]),
             ("fold_frac","Estimated nonpositive-J fraction",False,[0,.1,.2,.3],[-.002,-.001,0,.001])]
    fig,axes=plt.subplots(4,2,figsize=(6.5,7.1),layout="constrained",gridspec_kw={"width_ratios":[1,.8]})
    small,letters=[],[]
    for i,(metric,label,log,ticks,dticks) in enumerate(metrics):
        small+=_strip_rows(axes[i,0],_abs_values(metric),label,xticks=ticks,log=log)
        if i<2: axes[i,0].axvline(15,color=".4",ls="--",lw=.6,zorder=0)
        small+=_paired(axes[i,1],[_row(t[t.metric.eq(metric)],a) for a in ["palom","valis","deeperhistreg"]],
                       "TAPER-HE \u2212 comparator",direction_note=False,stats_right=True,ylabels=False,
                       positions=[1,2,3],n_rows=4,xticks=dticks)
        for k,ax in enumerate(axes[i]):
            letters.append(ax.text(-.02 if k else -.3,1.08,chr(97+2*i+k),transform=ax.transAxes,ha="left",va="bottom"))
    pf.finish(fig, letters=letters, small=small)
    save_figure(fig, "taper_supporting_effects")


def regional_main_endpoints():
    """Supplement: absolute regional values behind the main correspondence and distortion effects."""
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), layout="constrained")
    specs = [("CD10", "CD10 offset (\u00b5m)", False, [0, 5, 10, 15]),
             ("MUC1", "MUC1 offset (\u00b5m)", False, [0, 5, 10, 15]),
             (None, "Estimated median |log J|", True, None)]
    small, letters = [], []
    for k, (ax, (marker, label, log, ticks)) in enumerate(zip(axes, specs)):
        frame = (_abs_values("common_offset", marker) if marker else
                 _abs_values("abs_logJ_med"))
        small += _strip_rows(ax, frame, label, xticks=ticks, log=log, ylabels=k == 0)
        letters.append(ax.text(-.3 if k == 0 else -.05, 1.04, "abc"[k], transform=ax.transAxes, ha="left", va="bottom"))
    pf.finish(fig, letters=letters, small=small)
    save_figure(fig, "taper_regional_distributions")


def publication():
    """Build only current publication assets, without the historical report or 43ch work."""
    tests=pd.read_csv(OUT/"table3_tests.csv")
    rows=[]
    for metric,marker in [("mask_coverage",None),("common_offset","CD10"),("common_offset","MUC1"),
                          ("cd10_bnd_p90_um",None),("muc1_bnd_p90_um",None),("seam_score",None),
                          ("abs_logJ_med",None),("bending_energy",None),("fold_frac",None)]:
        for method,g in _abs_values(metric,marker).groupby("method"):
            q1,median,q3=np.percentile(g.value,[25,50,75])
            rows.append(dict(metric=metric,marker=marker or "",method=method,n_regions=len(g),q1=q1,median=median,q3=q3))
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS/"publication_endpoint_summary.csv",index=False)
    for name in ["taper_fig1.ipynb", "taper_fig2.ipynb", "taper_fig3.ipynb", "taper_fig4.ipynb",
                 "taper_supporting_effects.ipynb", "taper_four_method_field.ipynb",
                 "taper_integrity_diagnostic.ipynb", "taper_regional_distributions.ipynb"]:
        _run_figure_notebook(name)


def _run_figure_notebook(name):
    """Execute a dedicated source notebook without modifying its saved cells."""
    path = Path(__file__).resolve().parent / name
    notebook = json.loads(path.read_text())
    namespace = {"__name__": "__main__"}
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), f"{path}:cell{i}", "exec"), namespace)


def ablation_patients(marker, a="affine", b="gated"):
    """Per-patient medians of two v2 ablation conditions on matched regions.

    Reproduces the patient aggregation behind gate_ablation/gate_tests.csv."""
    d = pd.read_csv(OUT/"gate_ablation/common_anchor_region_values.csv")
    d = d[d.status.eq("ok") & np.isfinite(d.offset) & d.marker.eq(marker)]
    wide = d.pivot_table(index=["patient_id", "region_id"], columns="method", values="offset")
    return wide[[a, b]].dropna().groupby("patient_id").median()


def ablation_scatter(ax, marker, ticks=(0, 5, 10, 15)):
    """One dot per patient: v2 mask pose against final output (Fig 1d)."""
    p = ablation_patients(marker)
    gate = pd.read_csv(OUT/"gate_ablation/gate_tests.csv")
    row = gate[(gate.marker == marker) & (gate.a == "affine") & (gate.b == "gated")].iloc[0]
    delta = p.affine - p.gated
    assert len(p) == row.n_patients and np.isclose(delta.median(), row.median_delta)
    ax.plot([ticks[0], ticks[-1]], [ticks[0], ticks[-1]], color=".55", lw=.6, ls="--", zorder=0)
    ax.scatter(p.affine, p.gated, s=9, color=COLOR[TAPER], alpha=.8, lw=0, clip_on=False)
    ax.set_xlim(*_pad(list(ticks), .03)); ax.set_ylim(*_pad(list(ticks), .03))
    pf.plot_axis(ax, xticks=list(ticks), yticks=list(ticks))
    ax.set_xlabel("Mask pose (\u00b5m)")
    if marker == "CD10":
        ax.set_ylabel("Final offset (\u00b5m)")
    else:
        ax.tick_params(labelleft=False)
    ax.set_title(f"{marker} walls", pad=4)
    note = ax.text(.03, .99, f"{int((delta > 0).sum())}/{len(p)} lower\n\u0394 {row.median_delta:.2f} \u00b5m",
                   transform=ax.transAxes, va="top", ha="left", linespacing=1.15)
    return [note]


def gate_bars(ax):
    """Field decisions over the 116-region v2 common cohort (Fig 1d)."""
    g = pd.read_csv(OUT/"gate_ablation/gate_decisions.csv")
    counts = [int(g.accepted.sum()), int((~g.accepted).sum())]
    ax.bar([0, 1], counts, width=.6, color=[COLOR[TAPER], "#b8c9d4"])
    small = [ax.text(x, c + 2, str(c), ha="center", va="bottom") for x, c in enumerate(counts)]
    ax.set_xlim(-.6, 1.6); ax.set_ylim(0, max(counts) + 20)
    pf.plot_axis(ax, xticks=[0, 1], yticks=[0, 50, 100])
    ax.set_xticklabels(["Kept", "Affine"])
    ax.set_ylabel("Regions")
    ax.set_title("Field decisions", pad=8)
    return small


def v2_stage_counts():
    """Descriptive decisions from one final-arm run, restricted to its 60ch cohort."""
    if TAPER != "taper_v2":
        raise ValueError("The v2 workflow panel requires TAPER_ARM=taper_v2")
    manifest = pd.read_csv(OUT / "cohort_manifest.csv")
    region_ids = set(manifest.loc[manifest.panel.eq("60ch"), "region_id"])
    summary = pd.read_csv(tb.method_dir("60ch", TAPER) / "summary.csv")
    summary = summary[summary.region_id.isin(region_ids)]
    if len(summary) != len(region_ids) or summary.region_id.duplicated().any():
        raise ValueError("V2 summary does not match the fixed 60ch cohort")
    return summary


def report_v2():
    """Build a complete, page-fitting audit from the immutable v2 cache tables."""
    manifest = pd.read_csv(OUT / "cohort_manifest.csv")
    cohort = manifest[manifest.panel.eq("60ch")]
    if len(cohort) != 116 or cohort.patient_id.nunique() != 53:
        raise ValueError("The v2 report requires the 116-region, 53-patient cohort")
    summary = v2_stage_counts()
    if summary.code_sha256.nunique() != 1:
        raise ValueError("V2 summary mixes registration code versions")
    source = pd.read_parquet(OUT / "metrics_corrected.parquet")
    if TAPER not in set(source.loc[source.panel.eq("60ch") & source.status.eq("ok"), "method"]):
        raise ValueError("The cache contains no v2 rows")

    def table(frame, columns, widths=None):
        return latex_table(frame.loc[:, columns], widths=widths)

    def paired(frame, marker=False, selection=False):
        frame = frame.copy()
        frame["Comparison"] = frame.a.map(LABEL).fillna(frame.a) + " - " + frame.b.map(LABEL).fillna(frame.b)
        frame["Effect [95% CI]"] = frame.apply(ci, axis=1)
        frame["pH"] = frame.p_holm.map(fmt)
        frame["pA"] = frame.p_holm_all_endpoints.map(fmt)
        frame = frame.rename(columns={"n_patients": "Patients", "n_paired_regions": "Regions"})
        columns = (["marker"] if marker else []) + (["selection"] if selection else []) + ["Comparison", "Patients", "Regions", "Effect [95% CI]", "pH", "pA"]
        widths = ("l" if marker else "") + ("l" if selection else "") + "p{1.45in}rrp{1.55in}rr"
        return table(frame, columns, widths)

    anchors = pd.read_csv(OUT / "anchor_common_tests.csv")
    anchors = anchors[anchors.panel.eq("60ch")]
    tests = pd.read_csv(OUT / "table3_tests.csv")
    tests = tests[tests.panel.eq("60ch")]
    ablation = pd.read_csv(OUT / "gate_ablation/gate_tests.csv")
    decisions = pd.read_csv(OUT / "gate_ablation/gate_decisions.csv")
    if len(decisions) != 116 or int(decisions.accepted.sum()) != int(summary.field_accepted.sum()):
        raise ValueError("Ablation decisions do not match the run summary")
    counts = pd.read_csv(OUT / "table4_failure_counts.csv")
    counts = counts[counts.panel.eq("60ch")]
    binary = pd.read_csv(OUT / "table5_failure_tests.csv")
    binary = binary[binary.panel.eq("60ch")]
    bright_counts = pd.read_csv(OUT / "mask_sensitivity_flag_counts.csv")
    bright_counts = bright_counts[bright_counts.panel.eq("60ch")]
    bright_tests = pd.read_csv(OUT / "mask_sensitivity_flag_tests.csv")
    bright_tests = bright_tests[bright_tests.panel.eq("60ch")]
    denom = pd.read_csv(OUT / "table2_endpoint_denominators.csv")
    denom = denom[denom.panel.eq("60ch")]
    retention = pd.read_csv(OUT / "gate_ablation/retention.csv")
    checks = pd.read_csv(OUT / "anchor_reproduction_check.csv")
    finite = checks.absolute_difference.dropna()
    if len(finite) != 791 or not finite.eq(0).all():
        raise ValueError("The 791 finite anchor reproduction checks must be exact")
    regional_rows = []
    for metric, marker in [("mask_coverage", None), ("common_offset", "CD10"),
                           ("common_offset", "MUC1"), ("cd10_bnd_p90_um", None),
                           ("muc1_bnd_p90_um", None), ("seam_score", None),
                           ("abs_logJ_med", None), ("bending_energy", None),
                           ("fold_frac", None)]:
        for method, group in _abs_values(metric, marker).groupby("method"):
            if method not in ORDER:
                continue
            q1, median, q3 = np.percentile(group.value, [25, 50, 75])
            regional_rows.append(dict(Endpoint=metric, Marker=marker or "",
                                      Method=LABEL[method], Regions=len(group),
                                      Median=median, Q1=q1, Q3=q3))
    regional = pd.DataFrame(regional_rows)
    archived_hash = hashlib.sha256((ROOT / "taper_v2.py").read_bytes()).hexdigest()[:16]
    reasons = summary.field_reason.value_counts().rename_axis("Decision").reset_index(name="Regions")
    gate_retention = retention.groupby(["marker", "method"], as_index=False)[["n_fixed", "n_accepted", "n_common"]].sum()

    lines = [r"\documentclass[10pt,letterpaper]{article}",
             r"\usepackage[margin=0.65in]{geometry}",
             r"\usepackage[T1]{fontenc}\usepackage{lmodern,booktabs,longtable,array}",
             r"\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}\setlength{\tabcolsep}{3pt}",
             r"\begin{document}\small\emergencystretch=3em",
             r"{\LARGE\bfseries TAPER v2 statistical audit}\par",
             r"The fixed 60-channel comparison contains 116 regions from 53 patients. One additional processed region has no PALOM output and is outside the four-method cohort. Every number below is read from the current v2 analysis cache, and all stage comparisons use outputs saved by one registration execution.",
             r"The primary local-offset analysis uses wall locations accepted by all four methods. Method-specific and pair-common locations are sensitivity analyses. Effects are first method minus second; intervals are pointwise 95\% patient-bootstrap intervals. pH is Holm-adjusted within the endpoint or marker, and pA is adjusted across the broader family stated for each table.",
             r"\section*{Run and refinement decisions}",
             f"Registration code SHA256 prefix: {summary.code_sha256.iloc[0]}. Content ranking changed {int(summary.pose_changed_vs_dice.sum())} poses; at least one tile affine refit was applied in {int(summary[['A0_applied','A1_applied','A2_applied']].fillna(0).sum(axis=1).gt(0).sum())} regions; the continuous field was retained in {int(summary.field_accepted.sum())}.",
             table(reasons, ["Decision", "Regions"], "lr"),
             r"\section*{Same-run three-stage ablation}",
             r"All three outputs share the selected initial placement; the global-alignment and final outputs also share the refined affine. Paired median stage effects need not add. Fixed CODEX wall locations accepted under all three stages are evaluated, with at least 100 common locations per region. Six comparisons are Holm-adjusted across both markers (pA); pH adjusts the three stage pairs within each marker. This proxy endpoint shares DAPI information with registration.",
             paired(ablation, marker=True),
             r"\subsection*{Ablation wall-location retention}",
             table(gate_retention, ["marker", "method", "n_fixed", "n_accepted", "n_common"], "llrrr"),
             r"\section*{Primary all-four-common wall locations}",
             r"pH covers the six method pairs within each marker; pA covers the 12 marker/pair hypotheses in this anchor analysis.",
             paired(anchors[anchors.selection.eq("all_four_common")], marker=True),
             r"\section*{Pair-common anchor sensitivity}",
             paired(anchors[anchors.selection.eq("pair_common")], marker=True),
             r"\section*{Regional summaries behind manuscript Tables 1 and S2}",
             r"Each region contributes once. Median wall offsets use all-four-common locations; wall-offset 90th percentiles use method-specific locations. Distortion estimates require at least 100 affine inliers. These regional summaries differ from the patient summaries below.",
             table(regional, ["Endpoint", "Marker", "Method", "Regions", "Median", "Q1", "Q3"],
                   "p{1.5in}lp{1in}rrrr"),
             r"\section*{Endpoint-specific denominators and descriptive patient summaries}",
             r"The region and patient columns count finite measurements for each endpoint. Medians and quartiles summarize within-patient medians, using each method's measurable regions independently. They are neither regional summaries nor matched-region paired effects. Distortion estimates require at least 100 affine inliers.",
             table(denom.rename(columns={"method": "Method", "metric": "Endpoint", "n_regions": "Regions", "n_patients": "Patients", "median": "Median", "q25": "Q1", "q75": "Q3"}),
                   ["Endpoint", "Method", "Regions", "Patients", "Median", "Q1", "Q3"], "p{1.55in}p{1in}rrrrr"),
             r"\section*{All continuous endpoint comparisons}",
             r"This table includes every available endpoint and all six method pairs per endpoint, including method-specific wall-location analyses and diagnostics. pA is the Holm adjustment across the complete endpoint/pair family in this table; it differs from the 12-test primary anchor family."]
    for metric, group in tests.groupby("metric", sort=True):
        lines.extend([r"\subsection*{" + metric.replace("_", r"\_") + "}", paired(group)])

    def flags(frame):
        frame = frame.copy()
        frame["definition"] = frame.definition.map({"coverage_readable": "Observed", "missing_or_low_coverage": "Missing or low"})
        return table(frame.rename(columns={"threshold": "Cut", "definition": "Rule", "method": "Method", "failed_regions": "Flagged regions", "evaluable_regions": "Regions", "failed_patients": "Flagged patients", "evaluable_patients": "Patients", "unknown_patients": "Unknown"}),
                     ["Cut", "Rule", "Method", "Flagged regions", "Regions", "Flagged patients", "Patients", "Unknown"],
                     "rlp{1in}rrrrr")

    def risk(frame):
        z = frame.copy()
        z["definition"] = z.definition.map({"coverage_readable": "Observed", "missing_or_low_coverage": "Missing or low"})
        z["Comparison"] = z.a.map(LABEL).fillna(z.a) + " - " + z.b.map(LABEL).fillna(z.b)
        z["Risk difference, pp [95% CI]"] = z.apply(lambda r: f"{fmt(100*r.risk_difference)} [{fmt(100*r.ci_low)}, {fmt(100*r.ci_high)}]", axis=1)
        z["pH"] = z.p_holm.map(fmt)
        return table(z.rename(columns={"threshold": "Cut", "definition": "Rule", "n_patients": "Patients"}),
                     ["Cut", "Rule", "Comparison", "Patients", "Risk difference, pp [95% CI]", "pH"],
                     "rp{1.15in}p{1.4in}rp{1.5in}r")

    lines += [r"\section*{Coverage flags: original evaluator mask}",
              r"Coverage below each threshold is a mask-derived flag, not verified anatomical failure. Patient status is unknown when a patient has an unmeasured region and no observed flag.",
              flags(counts), r"\subsection*{Patient-paired original-mask risk}", risk(binary),
              r"\section*{Bright-tissue mask sensitivity}",
              r"This uniformly removes the original evaluator mask's upper HSV-value cap. Its flags still require anatomical interpretation.",
              flags(bright_counts), r"\subsection*{Patient-paired bright-mask risk}", risk(bright_tests),
              r"\section*{Numerical reproduction and provenance}",
              r"All 791 finite stored method-specific wall offsets across the comparator arms and the reported and superseded TAPER runs were reproduced exactly from cached profiles. This verifies computation, not anatomical correspondence.",
              r"Run decisions: 60ch/taper\_v2/summary.csv and gate\_ablation/gate\_decisions.csv. The analysis cache contains the fixed cohort manifest, the complete CSV tables above, the source ledger hash and the stage-output code hash. The 115-region seed-versus-polished Dice diagnostic belongs to the historical pipeline and is excluded here.",
              f"The recorded registration source hash is {summary.code_sha256.iloc[0]}, while the archived script SHA-256 prefix is {archived_hash}. The exact run snapshot has not been recovered. Regeneration of measurements from saved outputs does not establish registration equivalence of the archived script.",
              r"\end{document}"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    tex = RESULTS / "taper_complete_statistics.tex"
    tex.write_text("\n\n".join(lines) + "\n")
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                   cwd=RESULTS, check=True, stdout=subprocess.DEVNULL)
    print(RESULTS / "taper_complete_statistics.pdf")

def report():
    if TAPER == "taper_v2":
        return report_v2()
    tests=pd.read_csv(OUT/"table3_tests.csv")
    versions=pd.read_csv(OUT/"table3_tests_all_versions.csv")
    desc=pd.read_csv(OUT/"table2_endpoint_denominators.csv")
    reliability=pd.read_csv(OUT/"table1_reliability.csv")
    failure=pd.read_csv(OUT/"table4_failure_counts.csv")
    binary=pd.read_csv(OUT/"table5_failure_tests.csv")
    grid=pd.read_csv(OUT/"table7_grid_detection.csv")
    for frame in [failure, binary]:
        frame.drop(frame.index[(frame.panel == "60ch") & (frame.definition != "coverage_readable")], inplace=True)
    forest(tests)
    lines=[r"\documentclass[10pt,letterpaper]{article}",
           r"\usepackage[margin=0.65in]{geometry}",
           r"\usepackage[T1]{fontenc}\usepackage{lmodern,booktabs,longtable,array,graphicx,xcolor,hyperref,needspace}",
           r"\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=blue}",
           r"\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}",
           r"\begin{document}\emergencystretch=3em",
           r"{\LARGE\bfseries TAPER: complete statistical review}\par",
           r"{\large "+time.strftime("%-d %B %Y")+r" --- common-cohort matched comparisons}\par",
           r"\section*{Statistical archive}",
           r"The manuscript (main\_2.tex and supplement\_2.tex) is the reading document. This archive retains full tables, all method pairs, denominator checks and sensitivity analyses for audit.",
           r"\textbf{Methods question.} TAPER combines mask-based pose estimation with conditional continuous refinement to address block discontinuity and excessive nonaffine deformation while improving local correspondence. The evidence must be interpreted by those failure modes, not as a ranking on one metric.",
           r"\textbf{Evidence.} TAPER reduces PALOM's periodic seam signature (paired difference $-21.0$), has lower estimated absolute log Jacobian than DeeperHistReg (difference $-0.0193$), and improves nuclear-profile offsets with refinement (affine-minus-gated 2.89 micrometres for CD10 and 2.41 for MUC1). The reconstructed same-field comparison documents visibly distorted DeeperHistReg morphology that a periodic seam score does not measure.",
           r"\textbf{Limits retained.} PALOM has lower local offsets and estimated deformation; VALIS local comparisons depend on marker and anchor selection. Unresolved offsets do not imply anatomical equivalence. A low seam score cannot validate a distorted image. One selected field does not establish a cohort failure rate, and neither reconstructed deformation nor the nuclear-profile endpoint independently establishes anatomical accuracy or gate benefit.",
           r"\clearpage",
           r"This is an exploratory analysis of existing registered outputs, not a new validation cohort. All four methods and all available endpoints are retained. The historical Figure 2 preview is superseded for numerical reporting by this document; its original files and the original ledger are preserved.",
           r"\textbf{Analysis cohort.} The main analysis includes 115 regions from 53 patients with readable outputs from all four methods. All main-cohort comparisons and the ablation are restricted to this fixed set. Endpoint-specific measurability and anchor intersections can further reduce denominators. These conditional comparisons do not estimate output success rates.",
           r"\textbf{Scope.} Earlier 43-channel results are included separately for completeness (57 regions, 25 patients); they are not pooled with the main configuration or presented as independent external validation. The main cohort is conditional on readable outputs from all four methods.",
           r"\textbf{Mask audit changes the interpretation.} In 04012026S2\_Area2, all four H\&E outputs show approximate global tissue correspondence, but the old evaluator rejects bright pink tissue because its maximum RGB channel exceeds 247. It retains scanner-background rectangles instead. Consequently, old coverage thresholds must be interpreted as mask-derived flags, not verified gross-placement failures. A fixed sensitivity removes that upper brightness cap across every method and region; it is reported separately and is not anatomically validated ground truth.",
           r"\section*{How to read the statistics}",
           r"For each endpoint and method pair, intersect measurable regions first, then calculate one median per patient per method. The reported effect is the median of these within-patient differences; it is not the difference between the two cohort medians. Intervals use 10,000 patient bootstrap resamples. Wilcoxon signed-rank tests are two-sided; an all-zero difference returns $p=1$.",
           r"$p_H$ adjusts the six method pairs within an endpoint. $p_A$ is a broader Holm sensitivity across all available endpoint/pair tests within that panel, including diagnostics. The 95\% intervals are pointwise, not simultaneous, and concern a different estimand from the signed-rank test. Neither adjustment repairs outcome-driven endpoint development. All existing analyses remain exploratory.",
           r"Binary outcomes report paired risk differences (percentage points), patient-bootstrap intervals, and exact McNemar tests. Coverage-only patient status is unknown when a patient has an unmeasured region and no observed failure. For the separate earlier configuration, missing-or-low-coverage counts missing/unmeasurable outputs as flags. The 0.5 threshold and 0.4--0.7 sensitivity range were chosen after inspecting data.",
           r"\textbf{Measurement limits.} Nuclear-profile lag compares DAPI and H\&E darkness along marker-selected normals; it is not epithelial-boundary error or independent proof of structure identity. Seam score detects periodic gradients, not every discontinuity. Deformation is reconstructed using optical flow after affine removal and is not the saved transform or anatomical ground truth. Coverage is computed on thumbnails capped at 1536 pixels, giving region-dependent physical resolution.",
           r"\section*{Analysis denominators}"]
    display=reliability[["panel","method","regions_in_cohort","outputs_scored","evaluable",
                         "missing_outputs","unreadable_outputs"]].copy()
    display["method"]=display.method.map(LABEL)
    display.columns=["Panel","Method","Roster","Recorded","Evaluable","Missing","Unreadable"]
    lines.append(latex_table(display,"llrrrrr"))
    lines += [r"\newpage\section*{Native-unit effect overview}",
              r"Higher coverage/Dice indicates greater silhouette overlap. Lower lag indicates closer nuclear-profile agreement. Low seam and deformation measures have different meanings and cannot be combined into an overall ranking. Each interval is shown with equal visual weight, regardless of statistical significance.",
              r"\includegraphics[width=\textwidth,height=.84\textheight,keepaspectratio]{matched_effects.pdf}"]
    reconcile=[]
    for metric in ["mask_coverage","cd10_bnd_med_um","muc1_bnd_med_um","seam_score","abs_logJ_med","bending_energy","fold_frac"]:
        for arm in ["palom","valis","deeperhistreg"]:
            g=versions[(versions.panel=="60ch")&(versions.metric==metric)&(versions.a==TAPER)&(versions.b==arm)].set_index("analysis")
            reconcile.append([NAMES[metric]+" / "+LABEL[arm],fmt(g.loc["original","median_delta"]),
                              fmt(g.loc["corrected","median_delta"]),fmt(g.loc["matched_regions","median_delta"]),
                              fmt(g.loc["matched_regions","p_holm"]),fmt(g.loc["matched_regions","p_holm_all_endpoints"])])
    rec=pd.DataFrame(reconcile,columns=["Endpoint / comparator","Old effect","Corrected","Matched","pH","pA"])

    rec.to_csv(OUT/"table6_old_new_reconciliation.csv",index=False)
    if (OUT/"mask_audit.pdf").exists():
        lines += [r"\clearpage\section*{Evaluator-mask diagnostic}",
                  r"The same evaluator masks are displayed for all methods at regions selected by lowest, median-ranked and highest TAPER Dice. This checks the meaning of the silhouette endpoint without treating the selected examples as frequency estimates. Stored Dice values reproduce from the displayed masks. Green denotes overlap, blue CODEX-only tissue, and red H\&E-only tissue.",
                  r"\includegraphics[width=\textwidth,height=.84\textheight,keepaspectratio]{mask_audit.pdf}"]
    grid_display=grid.replace({"method":LABEL}).copy()
    grid_display.columns=["Panel","Method","Readable","Score n","Both n","Grid n","Row px","Col px"]
    for c in ["Row px","Col px"]:grid_display[c]=grid_display[c].map(lambda x:f"{x:g}" if pd.notna(x) else "--")
    lines += [r"\clearpage\section*{Grid recovery and its conditional denominator}",
              r"The grid-consistent count is conditional on recovery of both periods. It is not a cohort-wide anatomical-failure proportion. Total readable and score-measurable counts are supplied separately.",
              latex_table(grid_display,"llrrrrrr")]
    if (OUT/"anchor_common_tests.csv").exists():
        anchor=pd.read_csv(OUT/"anchor_common_tests.csv")
        retention=pd.read_csv(OUT/"anchor_retention.csv").merge(
            pd.read_csv(OUT/"cohort_manifest.csv"),on=["panel","region_id"])
        lines += [r"\Needspace{15\baselineskip}\section*{Common nuclear-profile anchors}",
                  r"Fixed anchors and normals are generated once per region using CODEX alone. The original NCC threshold ($>0.5$), sampling seed, profile spacing and minimum of 100 accepted anchors are unchanged. Pair-common uses anchors accepted by both compared methods; all-four-common uses the intersection across all four. Both analyses condition on measurable, relatively easy locations and must be read together with retention. Regions are also matched before patient aggregation."]
        for selection in ["pair_common","all_four_common"]:
            lines.append(r"\subsection*{"+selection.replace("_"," ")+"}")
            rows=[]
            for r in anchor[anchor.selection==selection].itertuples():
                rows.append([r.marker,LABEL[r.a]+" - "+LABEL[r.b],int(r.n_patients),int(r.n_paired_regions),ci(r),fmt(r.p_holm),fmt(r.p_holm_all_endpoints)])
            lines.append(latex_table(pd.DataFrame(rows,columns=["Anchor","Comparison","n","Regions","Difference [95% CI]","pH","pA"]),"lp{1.5in}rrp{1.8in}rr"))
        lines.append(r"For common-anchor analyses, pH adjusts six pairs within each marker and selection rule; pA adjusts twelve pairs across both markers within that selection rule. The pair-common and all-four-common analyses are separate sensitivity analyses, not additional independent replications.")
        pt=retention.groupby(["marker","method","patient_id"]).retention.median().reset_index()
        rt=pt.groupby(["marker","method"]).retention.agg(["median","min","max","count"]).reset_index()
        rt["method"]=rt.method.map(LABEL)
        lines += [r"\subsection*{Retention over the full fixed anchor set}",
                  r"Values below are patient medians of regional retention, followed by the range across patients. Exact region-level accepted and fixed counts are in anchor\_retention.csv.",
                  latex_table(rt.round(4),"llrrrr")]
        check=pd.read_csv(OUT/"anchor_reproduction_check.csv")
        maxdiff=check.absolute_difference.max()
        lines.append(f"Reproduction check against stored method-specific offsets: maximum absolute difference {fmt(maxdiff)} um over {check.absolute_difference.notna().sum()} comparable method/region/marker rows. This is implementation verification, not anatomical validation.")
    else:
        lines += [r"\section*{Common-anchor analysis}",r"Pending. Current local-offset comparisons still use method-specific accepted anchors."]
    if (OUT/"mask_sensitivity_flag_counts.csv").exists():
        maskcounts=pd.read_csv(OUT/"mask_sensitivity_flag_counts.csv")
        lines += [r"\clearpage\section*{Bright-tissue mask sensitivity}",
                  r"The old rule required HSV value below 248 even for saturated tissue. The sensitivity retains the original lower value threshold, saturation/darkness rule and morphological opening, removing only the upper value cap. It is applied uniformly to all available outputs, without method-specific thresholds. White and black backgrounds remain excluded in the synthetic color control. This corrects a demonstrated pixel-classification defect but does not validate anatomical placement or eliminate other artifacts.",
                  r"Old-mask tables follow for complete provenance. All thresholds and paired tests are shown below and saved in mask\_sensitivity\_flag\_counts.csv and mask\_sensitivity\_flag\_tests.csv."]
        if (OUT/"bright_mask_audit.pdf").exists():
            lines.append(r"\includegraphics[width=\textwidth]{bright_mask_audit.pdf}")
        masktests=pd.read_csv(OUT/"mask_sensitivity_flag_tests.csv")
        for frame in [maskcounts, masktests]:
            frame.drop(frame.index[(frame.panel == "60ch") & (frame.definition != "coverage_readable")], inplace=True)
        for panel in ["60ch","43ch"]:
            lines.append(r"\subsection*{"+panel+"}")
            z=maskcounts[maskcounts.panel==panel]
            rows=[[r.threshold,LABEL[r.method],r.definition.replace("coverage_readable","observed").replace("missing_or_low_coverage","incl. missing"),f"{r.failed_regions}/{r.evaluable_regions}",f"{r.failed_patients}/{r.evaluable_patients}",r.unknown_patients] for r in z.itertuples()]
            lines.append(latex_table(pd.DataFrame(rows,columns=["Cut","Method","Rule","Regions","Patients","Unknown"]),"rllllr"))
            z=masktests[masktests.panel==panel]
            rows=[[r.threshold,r.definition.replace("coverage_readable","observed").replace("missing_or_low_coverage","incl. missing"),LABEL[r.a]+" - "+LABEL[r.b],r.n_patients,f"{r.a_only}/{r.b_only}",f"{fmt(100*r.risk_difference)} [{fmt(100*r.ci_low)}, {fmt(100*r.ci_high)}]",fmt(r.p_raw),fmt(r.p_holm)] for r in z.itertuples()]
            lines.append(latex_table(pd.DataFrame(rows,columns=["Cut","Rule","Comparison","n","A/B only","Risk difference, pp [CI]","p","pH"]),"rp{.7in}p{1.4in}rrp{1.35in}rr"))
    gatepath=OUT/"gate_ablation"
    if (gatepath/"gate_tests.csv").exists():
        decisions=pd.read_csv(gatepath/"gate_decisions.csv")
        gatetests=pd.read_csv(gatepath/"gate_tests.csv")
        lines += [r"\clearpage\section*{Frozen-code refinement ablation}",
                  r"The 115 common regions were analyzed: 98 refinements were accepted and 17 rejected. The same affine and candidate B-spline produce affine-only, always-refined and gate-selected outputs. This prospective current-code experiment uses a one-micrometre grayscale grid and one direct resampling; it does not reconstruct historical production RGB exports. Nuclear profiles use common anchors across all three conditions, then matched regions within patients. The endpoint shares DAPI information with registration and is not independent anatomical validation.",
                  r"Effects are first condition minus second, in micrometres. $p_H$ adjusts three condition pairs within a marker; $p_A$ adjusts all six marker/pair tests. Gate-selected versus always-refined effects contain many exact ties. A zero median or non-significant test does not establish equivalence; a signed-rank result can differ from a bootstrap interval for the median."]
        rows=[[r.marker,r.a.replace("_"," ")+" - "+r.b.replace("_"," "),r.n_patients,r.n_paired_regions,ci(r),r.ties,fmt(r.p_raw),fmt(r.p_holm),fmt(r.p_holm_all_endpoints)] for r in gatetests.itertuples()]
        lines.append(latex_table(pd.DataFrame(rows,columns=["Marker","Comparison","n","Regions","Difference [95% CI]","Ties","p","pH","pA"]),"lp{1.4in}rrp{1.3in}rrrr"))
        retain=pd.read_csv(gatepath/"retention.csv")
        rr=retain.groupby(["marker","mode"])[["n_fixed","n_accepted","n_common"]].sum().reset_index()
        lines += [r"\subsection*{Anchor retention (counts over all regions)}",latex_table(rr)]
        rejected=gatepath/"rejected_subset_descriptive.csv"
        if rejected.exists():
            dr=pd.read_csv(rejected)
            rows=[[r.marker,r.n_regions,r.n_patients,fmt(r.median_always_minus_gated),f"[{fmt(r.q25)}, {fmt(r.q75)}]",r.gated_lower,r.always_lower,r.ties] for r in dr.itertuples()]
            lines += [r"\subsection*{Rejected cases: descriptive subset}",r"This subset is selected by the gate, not an independent test population. Differences are always-refined minus gated (micrometres); quartiles describe paired patient differences. Positive differences favor the gated affine output on this proxy endpoint.",latex_table(pd.DataFrame(rows,columns=["Marker","Regions","Patients","Median","Quartiles","Gated lower","Always lower","Ties"]),"lrrrlrrr")]
        checks=gatepath/"selected_map_checks.csv"
        if checks.exists():
            c=pd.read_csv(checks)
            lines.append(str(len(c))+r" region/marker checks exactly reproduce the profile measurements of the selected affine or refined map. This checks selection consistency, not anatomical accuracy.")
    lines += [r"\clearpage\section*{Old-mask flags and threshold sensitivity}",
              r"These are numerical low-coverage flags, not verified anatomical failures. Coverage-readable conditions on measurable outputs; missing-or-low-coverage includes missing/unmeasurable outputs as flags. The bright-tissue defect limits the anatomical interpretation of these historical measurements."]
    for panel in ["60ch","43ch"]:
        lines.append(r"\subsection*{"+panel+"}")
        for definition in failure.definition.unique():
            lines.append(r"\textbf{"+definition.replace("_"," ")+r"}\par")
            z=failure[(failure.panel==panel)&(failure.definition==definition)]
            rows=[[r.threshold,LABEL[r.method],f"{r.failed_regions}/{r.evaluable_regions}",
                   f"{r.failed_patients}/{r.evaluable_patients}",r.unknown_patients] for r in z.itertuples()]
            lines.append(latex_table(pd.DataFrame(rows,columns=["Threshold","Method","Regions","Patients","Unknown patients"]),"rlllr"))
        z=binary[binary.panel==panel]
        rows=[[r.threshold,r.definition.replace("coverage_readable","observed").replace("missing_or_low_coverage","incl. missing"),
               LABEL[r.a]+" - "+LABEL[r.b],r.n_patients,f"{r.a_only}/{r.b_only}",
               f"{fmt(100*r.risk_difference)} [{fmt(100*r.ci_low)}, {fmt(100*r.ci_high)}]",fmt(r.p_raw),fmt(r.p_holm)] for r in z.itertuples()]
        lines.append(latex_table(pd.DataFrame(rows,columns=["Cut","Rule","Comparison","n","A/B only","Risk difference, pp [CI]","p","pH"]),"rp{.7in}p{1.4in}rrp{1.35in}rr"))
    for panel in ["60ch","43ch"]:
        lines += [r"\clearpage\section*{Complete continuous results: "+panel+"}",
                  r"Descriptive medians and quartiles use all measurable regions for each method. Pairwise effects below each table use matched regions and may therefore involve different subsets. The comparison direction is always first method minus second. No endpoints or method pairs are removed because their results are unfavorable."]
        available=set(desc[desc.panel==panel].metric)
        absent=[m for m in tb.STAT_METRICS if m not in available]
        lines.append("Unavailable/retired columns (no test performed): "+", ".join(absent).replace("_",r"\_")+".")
        for metric in tb.STAT_METRICS:
            if metric not in available: continue
            name=NAMES.get(metric,metric.replace("_"," "))
            lines.append(r"\subsection*{"+name.replace("&",r"\&")+"}")
            z=desc[(desc.panel==panel)&(desc.metric==metric)]
            rows=[[LABEL[r.method],r.n_regions,r.n_patients,fmt(r.median),f"[{fmt(r.q25)}, {fmt(r.q75)}]"] for r in z.itertuples()]
            lines.append(latex_table(pd.DataFrame(rows,columns=["Method","Regions","Patients","Median","Quartiles"]),"lrrrr"))
            z=tests[(tests.panel==panel)&(tests.metric==metric)]
            rows=[[LABEL[r.a]+" - "+LABEL[r.b],r.n_patients,int(r.n_paired_regions),ci(r),fmt(r.p_raw),fmt(r.p_holm),fmt(r.p_holm_all_endpoints)] for r in z.itertuples()]
            lines.append(latex_table(pd.DataFrame(rows,columns=["Comparison","Patients","Regions","Difference [95% CI]","p","pH","pA"]),"p{1.7in}rrp{1.7in}rrr"))
    landmarks=OUT/"landmarks"
    if (landmarks/"tre_summary.csv").exists():
        summ=pd.read_csv(landmarks/"tre_summary.csv")
        summ["method"]=summ.method.map(LABEL)
        lines += [r"\clearpage\section*{Blinded landmark target registration error}",
                  r"Landmarks were placed on the fixed CODEX image and the native H\&E before any registered output was viewed, then each coded output was read at the same location (taper\_landmarks.py). TRE is the distance in micrometres between the registered click and the fixed landmark. Per-region medians and 90th percentiles are summarized per method for the primary reader; paired tests follow the same patient-level protocol as every other endpoint.",
                  latex_table(summ.round(2),"l"+"r"*(len(summ.columns)-1))]
        if (landmarks/"tre_tests.csv").exists():
            tt=pd.read_csv(landmarks/"tre_tests.csv")
            rows=[[r.metric.replace("_"," "),LABEL[r.a]+" - "+LABEL[r.b],int(r.n_patients),ci(r),fmt(r.p_raw),fmt(r.p_holm)] for r in tt.itertuples()]
            lines.append(latex_table(pd.DataFrame(rows,columns=["Endpoint","Comparison","n","Difference [95% CI]","p","pH"]),"lp{1.6in}rp{1.8in}rr"))
        if (landmarks/"reader_agreement.csv").exists():
            lines += [r"\subsection*{Inter-reader distance (noise floor, um)}", latex_table(pd.read_csv(landmarks/"reader_agreement.csv").round(2))]
        if (landmarks/"calibration.png").exists():
            lines += [r"\subsection*{Surrogate calibration}", r"Per-region automatic nuclear-profile offset against landmark TRE, one point per region and method; the identity line is drawn.", r"\includegraphics[width=.6\textwidth]{landmarks/calibration.png}"]
    lines += [r"\clearpage\section*{Work still required before stronger claims}",
              r"\begin{enumerate}\item Independent, blinded landmark and structure review. A fixed-seed manifest selects one region per patient; landmark forms must use this common-cohort roster and reserve ten landmarks per selected region. These are blank forms, not measured landmarks or a power calculation. Reviewers must choose correspondences without seeing method results, record missing/wrong-structure cases, and repeat a subset for observer variability.",
              r"\item Independent anatomical scoring of the completed three-condition refinement ablation: affine only, always-refined, and gate-selected. Always-refined versus gate-selected isolates the selection rule; affine versus gated alone does not. Score with independent anatomical outcomes before claiming gate benefit. Historical registered images are not overwritten.",
              r"\item Validate estimated deformation against known transforms and independent anatomy; evaluate the seam detector against blinded continuity labels, including nonperiodic tears. Low deformation alone is not evidence of correct registration.",
              r"\item Matched-hardware runtime measurements, figure provenance/scale bars, and final acquisition-roster verification.\end{enumerate}",
              r"\section*{Provenance and reproducibility}",
              r"Generated by figure/build\_figures.py report from versioned CSVs produced by taper\_analysis.py and taper\_benchmark.py. Exact source hashes are in provenance.json. The historical ledger and original CSVs are copied alongside the corrected ledger. New outputs do not replace the shared benchmark ledger.",
              r"The earlier review plans (31 August and 1 September), the 4 September Figure 2 preview, main\_2.tex, supplement\_2.tex, and the 8 September abstract comment were reconciled in STATISTICAL\_REVISION.md. Claims previously described as resolved remain open where independent validation or a component ablation is absent.",
              r"\end{document}"]
    tex=OUT/"taper_complete_statistics.tex"
    tex.write_text("\n\n".join(lines))
    subprocess.run(["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error",tex.name],cwd=OUT,check=True,stdout=subprocess.DEVNULL)
    # A standalone browseable companion with exact complete tables; no remote assets.
    RESULTS.mkdir(exist_ok=True,parents=True)
    sections=[("Analysis denominators",reliability),
              ("Endpoint-specific denominators and descriptions",desc),
              ("All matched continuous comparisons",tests),("Binary counts",failure),("Binary tests",binary)]
    if (OUT/"anchor_common_tests.csv").exists(): sections.append(("Common-anchor comparisons",anchor))
    for name,path in [("Bright-mask counts",OUT/"mask_sensitivity_flag_counts.csv"),("Bright-mask paired tests",OUT/"mask_sensitivity_flag_tests.csv"),("Rejected-case descriptive summary",OUT/"gate_ablation/rejected_subset_descriptive.csv"),("Gate decisions",OUT/"gate_ablation/gate_decisions.csv"),("Gate comparisons",OUT/"gate_ablation/gate_tests.csv"),("Gate anchor retention",OUT/"gate_ablation/retention.csv")]:
        if path.exists(): sections.append((name,pd.read_csv(path)))
    h=["<!doctype html><meta charset='utf-8'><title>TAPER complete statistics</title>",
       "<style>body{font:15px system-ui;max-width:1450px;margin:30px auto;padding:20px;color:#182b38}table{border-collapse:collapse;font-size:12px;display:block;overflow:auto}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}th{background:#edf3f7;position:sticky;top:0}section{margin:36px 0}a{color:#12678d}code{overflow-wrap:anywhere}</style>",
       "<h1>TAPER complete statistical review — "+time.strftime("%-d %B %Y")+"</h1><p>115 common regions / 53 patients in the main analysis. All four methods have readable outputs; endpoint-specific matched comparisons. Exploratory results, not independent anatomical validation.</p>",
       f"<p><a href='{html.escape(str(OUT/'taper_complete_statistics.pdf'))}'>Complete PDF with explanations and limitations</a></p>"]
    h.append("<section><h2>Statistical archive</h2><p>The manuscript is the reading document. This archive preserves every comparison for audit.</p></section>")
    for name,frame in sections:h.append("<section><h2>"+name+"</h2>"+frame.to_html(index=False,float_format=lambda x:f"{x:.6g}")+"</section>")
    h.append(f"<h2>Provenance</h2><p>Generated from <code>{OUT}</code>. Source hashes: provenance.json. Source/session route: <a href='../../01_Projects/Lupus_Nephritis_CODEX_HE_Alignment.md'>Alignment project</a>. No registered images were overwritten.</p>")
    (RESULTS/"taper_complete_statistics.html").write_text("\n".join(h))
    print(RESULTS/tex.with_suffix(".pdf").name)


# =============================================================================
# Four-method same-field figure
# =============================================================================
CASE_OUT=ANALYSIS/"case_02062026S1_Area1"
REGION='02062026S1_Area1'
ROI=(3800,24750,750,710) # x,y,width,height, full CODEX pixel coordinates
PIXEL_UM=.1507
WINDOW=(120.,250.)           # identical linear display window for every method (uint8 units)
HE_DISPLAY_BRIGHTNESS=.70     # same display-only dimming for all four H&E crops
MUC1_COLOR='#39ef70'          # green marker and contour remain legible on pink H&E
SEAM_X=4096-ROI[0]           # PALOM block boundary (1024-pixel period) inside the crop
ZOOM=160                     # zoom window edge in pixels (~24 um)
W2=(280,420)                  # VALIS border offset; the main Figure 3 window
METHODS=[TAPER,'palom','valis','deeperhistreg'];LABELS=['TAPER-HE','PALOM','VALIS','DeeperHistReg']

def _crop(path):
    image=pyvips.Image.new_from_file(str(path),access='random')
    return image.crop(*ROI).numpy().squeeze()

def _display(raw):
    rgb=raw[...,:3].astype(float)
    return HE_DISPLAY_BRIGHTNESS*np.clip((rgb-WINDOW[0])/(WINDOW[1]-WINDOW[0]),0,1)

def _marker_rgb(strength):
    rgb=np.zeros((*strength.shape,3))
    rgb[...,1]=strength*.94
    rgb[...,2]=strength*.30
    return rgb

def _scalebar(ax,width,height,um,label,scale=1.0):
    """White bar with a black halo at the lower right; returns the label for small sizing."""
    bar=um/PIXEL_UM
    x1=width-0.05*width; x0=x1-bar; y=height-0.07*height
    ax.plot([x0,x1],[y,y],color='black',lw=3*scale,solid_capstyle='butt');ax.plot([x0,x1],[y,y],color='white',lw=1.8*scale,solid_capstyle='butt')
    return ax.text((x0+x1)/2,y-0.035*height,label,color='white',ha='center',va='bottom',bbox=dict(facecolor='black',alpha=.6,pad=.8,edgecolor='none'))

def field():
    CASE_OUT.mkdir(parents=True,exist_ok=True)
    source={m:tb.output_path('60ch',m,REGION) for m in tb.METHODS}
    source['MUC1']=tb.marker_inputs('60ch',REGION)['MUC1']
    marker=_crop(source['MUC1']).astype(float)
    vmax=float(np.percentile(marker,99.5));strength=np.clip(marker/vmax,0,1)
    thr=float(threshold_otsu(marker[marker>0]))
    band=marker>thr
    contours=find_contours(band.astype(float),0.5)
    contours=[c for c in contours if len(c)>=40]
    # Zoom windows. W1: the PALOM block boundary where it crosses the lower MUC1 arm.
    rows=np.nonzero(band[:,SEAM_X-6:SEAM_X+7].any(1))[0]
    lower=rows[rows>ROI[3]//2]; y_seam=int(np.median(lower)) if lower.size else int(np.median(rows))
    W1=(max(0,SEAM_X-ZOOM//2), max(0,min(ROI[3]-ZOOM,y_seam-ZOOM//2)))
    # W2: the VALIS border offset on the lower-left arm (from the user's napari review).
    windows=[('W1',W1),('W2',W2)]   # both drawn on the locator row; only W1 gets a zoom row here (W2 is main Fig 3b)
    arrays={}
    fig,axes=plt.subplots(2,5,figsize=(6.5,2.86),constrained_layout=True)
    marker_rgb=_marker_rgb(strength)
    axes[0,0].imshow(marker_rgb);axes[0,0].set_title('Fixed MUC1')
    for k,(name,(x0,y0)) in enumerate(windows,1):
        axes[0,0].add_patch(Rectangle((x0,y0),ZOOM,ZOOM,fill=False,ec=['#ffd54f','#4fc3f7'][k-1],lw=1.5,ls='--'))
        if k==1:
            axes[k,0].imshow(marker_rgb[y0:y0+ZOOM,x0:x0+ZOOM])
    for i,(m,label) in enumerate(zip(METHODS,LABELS),1):
        raw=_crop(source[m]);arrays[m]=raw
        rgb=_display(raw)
        axes[0,i].imshow(rgb);axes[0,i].set_title(label)
        _draw_contours(axes[0,i],contours,lw=.7)
        for k,(name,(x0,y0)) in enumerate(windows,1):
            axes[0,i].add_patch(Rectangle((x0,y0),ZOOM,ZOOM,fill=False,ec=['#ffd54f','#4fc3f7'][k-1],lw=1.5,ls='--'))
            if k!=1: continue
            ax=axes[k,i];ax.imshow(rgb[y0:y0+ZOOM,x0:x0+ZOOM])
            _draw_contours(ax,contours,x0,y0,ZOOM,lw=1.0)
        # Annotations: block boundary in the PALOM W1 zoom; border offset in the VALIS W2 zoom.
        if m=='palom':
            sx=SEAM_X-W1[0]; ax=axes[1,i]
            ax.annotate('',xy=(sx,ZOOM*.22),xytext=(sx-38,ZOOM*.10),arrowprops=dict(arrowstyle='->',color='#ffd54f',lw=1.2))
            ax.annotate('',xy=(sx,ZOOM*.80),xytext=(sx-38,ZOOM*.92),arrowprops=dict(arrowstyle='->',color='#ffd54f',lw=1.2))
    for ax in axes.ravel(): pf.image_axis(ax)
    small=[_scalebar(ax,ROI[2],ROI[3],20,'20 µm') for ax in axes[0]]
    small+=[_scalebar(ax,ZOOM,ZOOM,5,'5 µm',scale=.8) for ax in axes[1].ravel()]
    rows=[axes[k,0].text(-.06,1.0,'ab'[k],transform=axes[k,0].transAxes,ha='right',va='top') for k in range(2)]
    pf.finish(fig,letters=rows,small=small)
    save_figure(fig, 'taper_four_method_field')
    metrics=pd.read_parquet(ANALYSIS/'metrics_corrected.parquet');metrics=metrics[(metrics.panel=='60ch')&(metrics.region_id==REGION)]
    cols=['method','seam_score','abs_logJ_med','bending_energy','fold_frac','cd10_bnd_med_um','muc1_bnd_med_um','deform_inliers']
    metrics[cols].to_csv(CASE_OUT/'whole_region_metrics.csv',index=False)
    provenance={'region_id':REGION,'roi_xywh_full_codex_pixels':ROI,'codex_pixel_um':PIXEL_UM,
      'selection':'User showed this distinctive MUC1 structure; located by visual matching of fixed MUC1. Crop borders reconstructed, not asserted identical to screenshot borders.',
      'source_screenshots':'Five user chat attachments re-shown 2026-09-09, previously described 2026-09-04; napari captures supplied 2026-09-10 (TAPERSTATS.pptx) guided the zoom windows.',
      'method_identity':'Paths match method-specific output paths in corrected benchmark ledger; source TIFF canvas 37121 x 5781.',
      'display':{'he':f'uint8 RGB, identical linear window {WINDOW[0]:.0f}-{WINDOW[1]:.0f} mapped to 0-1 for every method, multiplied by {HE_DISPLAY_BRIGHTNESS:.2f} for display only',
                 'marker_panel':'fixed MUC1 in green/cyan, ROI percentile99.5, clipped [0,1]',
                 'marker_vmax':vmax,'contour_color':MUC1_COLOR,
                 'contour':f'MUC1 > Otsu threshold {thr:.1f} on positive crop values; contours >= 40 points',
                 'scale_bar_um':{'whole':20,'zoom':5}},
      'zoom_windows_crop_xy':{'W1':{'xy':W1,'edge_px':ZOOM,'note':'PALOM block boundary at CODEX x=4096 crossing the lower MUC1 arm'},'W2':{'xy':W2,'edge_px':ZOOM,'note':'VALIS border offset on the lower-left arm'}},
      'sources':{m:{'path':str(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,'crop_sha256':hashlib.sha256((marker if m=='MUC1' else arrays[m]).tobytes()).hexdigest()} for m,p in source.items()},
      'metrics_scope':'Metrics in whole_region_metrics.csv describe the whole region, not its crop.'}
    record_provenance('Fig S2', provenance)
    print('W1',W1,'W2',W2,'thr',round(thr,1))


# =============================================================================
# Publication Figures 2-4: each pairs the visual question with the statistics
# that answer it. Reads registered outputs, CODEX inputs and cached tables only.
# =============================================================================
INTEGRITY_EXAMPLES = [   # Fig 2a rows, chosen by the authors: (panel, region, crop centre as CODEX x, y, square side px)
    ('43ch', '012523S4_Area1', (9605, 12106), 4096),     # several displaced PALOM blocks (field marked by the authors)
    ('60ch', '07072025S1_Area1', (1900, 39936), 1024),   # DeeperHistReg placement failure (coverage 0.04); keeps the PALOM corner (2048, 39936) and the VALIS edge at x 1493
]
TUBULE_XYWH=(3726,24685,726,927)      # crop around one CODEX-defined tubule in the field region, full CODEX pixels
TUBULE_MASK_DIR=Path('/media/arunavanag/data2/Lupus_Nephritis_60ch/structural_analysis_instances/tubules_tipsv2_binary')
TUBULE_MIN_AREA=2000                  # min_size of the tubule mask writer
BLOCK=1024                            # PALOM block size in CODEX pixels
GRID_COLOR='#ffd54f'; WIN_COLOR='#ffd54f'


def _he_display(raw):
    """Registered H&E as stored; canvas fill (near-black) is shown white so tissue placement is legible."""
    rgb = raw[..., :3].astype(float)/255.
    rgb[rgb.max(axis=2) < 3/255.] = 1.
    return rgb


def integrity_crops():
    """Fig 2a: CODEX DAPI and the four registered H&E outputs at one square crop per example region,
    with the PALOM block boundaries (multiples of BLOCK) that cross each crop, and provenance."""
    metrics = pd.read_parquet(ANALYSIS/'metrics_corrected.parquet')
    rows = []
    for panel, region, (cx, cy), size in INTEGRITY_EXAMPLES:
        x0, y0 = cx - size//2, cy - size//2
        inside = lambda lo: [int(v) for v in range(BLOCK * (lo // BLOCK + 1), lo + size, BLOCK) if 64 <= v - lo <= size - 64]
        crop = lambda path: pyvips.Image.new_from_file(str(path), access='random').crop(x0, y0, size, size).numpy().squeeze()
        dapi_path = tb.fixed_inputs(panel, region)[0]
        dapi = crop(dapi_path).astype(float)
        lo, hi = np.percentile(dapi, [1, 99.8])
        coverage = metrics[(metrics.panel == panel) & (metrics.region_id == region)].set_index('method').mask_coverage
        rows.append(dict(panel=panel, region_id=region, x0=x0, y0=y0, size=size,
                         col_boundaries=inside(x0), row_boundaries=inside(y0),
                         coverage=coverage.round(3).to_dict(),
                         sources={m: str(tb.output_path(panel, m, region)) for m in ORDER} | {'dapi': str(dapi_path)},
                         dapi=np.clip((dapi-lo)/(hi-lo), 0, 1),
                         he={m: _he_display(crop(tb.output_path(panel, m, region))) for m in ORDER}))
    return rows


def coverage_flags(ax, ylabels=True):
    """Regions with tissue coverage below 0.5, original evaluator mask (filled) and
    bright-tissue sensitivity mask (open) (Fig 2f). Rows follow ORDER."""
    def table(name):
        d = pd.read_csv(OUT/name)
        return d[(d.panel == '60ch') & (d.threshold == .5) & d.definition.eq('coverage_readable')].set_index('method')
    old, bright = table('table4_failure_counts.csv'), table('mask_sensitivity_flag_counts.csv')
    small = []
    for y, m in enumerate(ORDER):
        a, b_ = old.loc[m], bright.loc[m]
        pa, pb = 100*a.failed_regions/a.evaluable_regions, 100*b_.failed_regions/b_.evaluable_regions
        ax.plot([pb, pa], [y, y], color=COLOR[m], lw=.8, zorder=1)
        ax.plot(pb, y, 'o', mfc='white', mec=COLOR[m], mew=1, ms=5, zorder=2)
        ax.plot(pa, y, 'o', color=COLOR[m], ms=5, zorder=3)
        small.append(ax.text(pa + 1.6, y, f"{int(a.failed_regions)}/{int(a.evaluable_regions)}", va='center'))
    ax.set_ylim(len(ORDER) - .4, -.6); ax.set_xlim(-1.5, 31.5)
    if ylabels:
        pf.plot_axis(ax, xticks=[0, 10, 20, 30], yticks=list(range(len(ORDER))))
        ax.set_yticklabels([SHORT[m] for m in ORDER])
    else:
        pf.plot_axis(ax, spines=['bottom'], xticks=[0, 10, 20, 30])
    ax.set_xlabel('Coverage < 0.5 (% regions)')
    handles = [plt.Line2D([], [], marker='o', ls='', color='.35', ms=5, label='original mask'),
               plt.Line2D([], [], marker='o', ls='', mfc='white', mec='.35', ms=5, label='bright-tissue mask')]
    legend = ax.legend(handles=handles, frameon=False, loc='lower left', bbox_to_anchor=(-.05, 1.0),
                       handletextpad=.1, borderaxespad=0, labelspacing=.15, handlelength=1.2)
    return small + legend.get_texts()


def integrity_diagnostic_figure():
    """Supplement: patient-paired risk of at least one low-coverage region (original evaluator mask)."""
    binary = pd.read_csv(OUT/'table5_failure_tests.csv')
    binary = binary[(binary.panel == '60ch') & (binary.threshold == .5) &
                    binary.definition.eq('coverage_readable') & binary.a.eq(TAPER)]
    rows = []
    for m in ['palom', 'valis', 'deeperhistreg']:
        r = binary[binary.b.eq(m)].iloc[0]
        rows.append((f'vs {LABEL[m]}', m, 100*r.risk_difference,
                     100*r.ci_low, 100*r.ci_high, int(r.n_patients), r.p_holm, 'o'))
    fig, ax = plt.subplots(figsize=(5.2, 2.1), constrained_layout=True)
    small = _paired(ax, rows, 'TAPER-HE \u2212 comparator (percentage points)', stats_right=True)
    pf.finish(fig, small=small)
    save_figure(fig, 'taper_integrity_diagnostic')


def _field_arrays():
    """Shared crop, marker strength, contours and zoom windows of the matched field (same as field())."""
    source = {m: tb.output_path('60ch', m, REGION) for m in tb.METHODS}
    source['MUC1'] = tb.marker_inputs('60ch', REGION)['MUC1']
    marker = _crop(source['MUC1']).astype(float)
    vmax = float(np.percentile(marker, 99.5)); strength = np.clip(marker/vmax, 0, 1)
    thr = float(threshold_otsu(marker[marker > 0])); band = marker > thr
    contours = [c for c in find_contours(band.astype(float), .5) if len(c) >= 40]
    rows = np.nonzero(band[:, SEAM_X-6:SEAM_X+7].any(1))[0]
    lower = rows[rows > ROI[3]//2]; y_seam = int(np.median(lower)) if lower.size else int(np.median(rows))
    W1 = (max(0, SEAM_X-ZOOM//2), max(0, min(ROI[3]-ZOOM, y_seam-ZOOM//2)))
    he = {m: _display(_crop(source[m])) for m in METHODS}
    return strength, contours, W1, he


def _draw_contours(ax, contours, x0=0, y0=0, size=None, lw=.7):
    import matplotlib.patheffects as pe
    halo=[pe.Stroke(linewidth=lw+.65,foreground='#102819',alpha=.95),pe.Normal()]
    for c in contours:
        cc = c-np.array([y0, x0])
        if size is None:
            ax.plot(cc[:, 1], cc[:, 0], color=MUC1_COLOR, lw=lw,
                    path_effects=halo)
            continue
        inside = (cc[:, 0] >= 0) & (cc[:, 0] < size) & (cc[:, 1] >= 0) & (cc[:, 1] < size)
        if inside.any():
            ax.plot(np.where(inside, cc[:, 1], np.nan),
                    np.where(inside, cc[:, 0], np.nan), color=MUC1_COLOR,
                    lw=lw, path_effects=halo)


# =============================================================================
# Evaluator-mask diagnostics (one-off; outputs live in SOURCE and are copied by cohort())
# =============================================================================


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["report", "publication", "field", "all"])
    a = p.parse_args()
    if a.what in ("report", "all"): report()
    if a.what in ("field", "all"): field()
    if a.what == "publication": publication()


if __name__ == "__main__":
    main()
