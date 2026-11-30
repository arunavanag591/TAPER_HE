"""FigureFirst layout, style and export helpers shared by the TAPER paper figures.

Every main figure is an A4 Inkscape SVG whose user unit is one millimetre, the
same page the Clark-lab benchmarking figures use. The hidden ``figfirst`` layer
holds the named axes and is written only when the SVG does not exist yet (or
when a notebook asks for ``reset=True``), so axes moved in Inkscape survive later
runs. Matplotlib replaces only the generated ``fig1`` layer on each build.

Style: 9 pt body labels, 8 pt dense annotations, 14 pt bold lowercase panel letters, left and
bottom spines offset 5 pt with smart bounds and explicit ticks, 0.5 pt lines.
Layouts are written in A4 millimetres (the viewBox), but the page itself is
PAGE_SCALE x A4, so the widest layout (about 198 layout mm) stays under the
165 mm text width and the manuscript includes every figure at 100%: 9 pt in
code prints as 9 pt. PNG exports are cropped to the drawn content;
the SVG keeps the full page for editing.
"""
from pathlib import Path
import subprocess
import re
from xml.etree import ElementTree as ET

import numpy as np
import figurefirst.svg_to_axes as svg_to_axes
from figurefirst import mpl_functions
import matplotlib
from PIL import Image

# Keep labels as editable text in the Inkscape SVG.
matplotlib.rcParams.update({"svg.fonttype": "none",
                            "font.family": "sans-serif",
                            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                            "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                            "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})

FS, FS_SMALL, LETTER = 9, 8, 14
PAGE = (210, 297)                                # layout units: A4 millimetres
PAGE_SCALE = .82                                 # printed page size relative to A4
SPINES = dict(spine_locations={"left": 5, "bottom": 5}, smart_bounds=True,
              linewidth=.5, tick_length=3, direction="out")

FIG_NS = "http://flyranch.github.io/figurefirst/"
SVG_NS = "http://www.w3.org/2000/svg"
INK_NS = "http://www.inkscape.org/namespaces/inkscape"


def template(path, axes, page=PAGE, reset=False):
    """Write the named-axis A4 SVG once. ``axes`` maps name -> (x, y, w, h) in mm."""
    path = Path(path)
    if path.exists() and not reset:
        return
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("inkscape", INK_NS)
    ET.register_namespace("figurefirst", FIG_NS)
    width, height = page
    svg = ET.Element(f"{{{SVG_NS}}}svg", {
        "width": f"{width * PAGE_SCALE:g}mm", "height": f"{height * PAGE_SCALE:g}mm",
        "viewBox": f"0 0 {width} {height}", "version": "1.1"})
    guides = ET.SubElement(svg, f"{{{SVG_NS}}}g", {
        f"{{{INK_NS}}}groupmode": "layer", f"{{{INK_NS}}}label": "figfirst",
        "id": "figfirst", "style": "display:none"})
    group = ET.SubElement(guides, f"{{{SVG_NS}}}g", {"id": "fig1_guides"})
    ET.SubElement(group, f"{{{FIG_NS}}}figure", {f"{{{FIG_NS}}}name": "fig1"})
    for name, (x, y, w, h) in axes.items():
        rect = ET.SubElement(group, f"{{{SVG_NS}}}rect", {
            "id": f"guide_{name}", "x": f"{x:g}", "y": f"{y:g}",
            "width": f"{w:g}", "height": f"{h:g}",
            "style": "fill:#86b7e5;fill-opacity:0.25;stroke:#146c94;stroke-width:0.2"})
        ET.SubElement(rect, f"{{{FIG_NS}}}axis", {f"{{{FIG_NS}}}name": name})
    layer = ET.SubElement(svg, f"{{{SVG_NS}}}g", {
        f"{{{INK_NS}}}groupmode": "layer", f"{{{INK_NS}}}label": "fig1",
        "id": "fig1", "style": "display:inline"})
    ET.SubElement(layer, f"{{{FIG_NS}}}targetlayer", {f"{{{FIG_NS}}}name": "fig1"})
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


def load(path):
    return svg_to_axes.FigureLayout(
        str(path), autogenlayers=True, make_mplfigures=True, hide_layers=[])


def ax(layout, name):
    return layout.axes[("fig1", name)]


def image_axis(axis):
    mpl_functions.adjust_spines(axis, ["none"])


def plot_axis(axis, spines=("left", "bottom"), xticks=None, yticks=None):
    """Offset left/bottom spines that stop at the first and last explicit tick."""
    mpl_functions.adjust_spines(axis, list(spines), xticks=xticks, yticks=yticks, **SPINES)


def letter(fig, x, y, text):
    """Bold lowercase panel letter with its top-left corner at layout position (x, y) mm."""
    w, h = PAGE
    return fig.text(x / w, 1 - y / h, text, ha="left", va="top",
                    fontsize=LETTER, fontweight="bold")


def finish(fig, letters=(), small=(), sizes=()):
    """set_fontsize resets every text artist, so per-artist sizes go after it."""
    mpl_functions.set_fontsize(fig, FS)
    for t in small:
        t.set_fontsize(FS_SMALL)
    for t, size in sizes:
        t.set_fontsize(size)
    for t in letters:
        t.set_fontsize(LETTER)
        t.set_fontweight("bold")


def crop_png(png, margin_mm=1.5, dpi=300):
    """Trim a page export to its non-white content plus a margin; returns the pixel box."""
    image = Image.open(png).convert("RGB")
    a = np.asarray(image)
    ink = (a < 248).any(axis=2)
    ys, xs = np.nonzero(ink)
    pad = int(round(margin_mm / 25.4 * dpi))
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
           min(xs.max() + 1 + pad, a.shape[1]), min(ys.max() + 1 + pad, a.shape[0]))
    image.crop(box).save(png, dpi=(dpi, dpi))
    return box


def export(layout, svg_path, png_path, dpi=300):
    """Write the SVG (full page) and the content-cropped PNG exported from it."""
    svg_path, png_path = Path(svg_path), Path(png_path)
    layout.append_figure_to_layer(layout.figures["fig1"], "fig1", cleartarget=True)
    layout.write_svg(str(svg_path))
    resize_manual_labels(svg_path)
    export_cropped(svg_path, png_path, dpi)


def resize_manual_labels(svg_path):
    """Size labels in the preserved Inkscape text layer without moving its arrows."""
    from lxml import etree
    tree = etree.parse(str(svg_path), etree.XMLParser(huge_tree=True))
    ns = {"svg": SVG_NS, "ink": INK_NS}
    labels = tree.xpath('//svg:g[@ink:label="text"]//svg:text', namespaces=ns)
    if not labels:
        return
    size = FS_SMALL * 25.4 / 72 / PAGE_SCALE
    for label in labels:
        for node in [label, *label.xpath('.//svg:tspan', namespaces=ns)]:
            style = node.get("style", "")
            if "font-size:" in style:
                node.set("style", re.sub(r"font-size:[^;]+", f"font-size:{size:g}px", style))
    tree.write(str(svg_path), encoding="utf-8", xml_declaration=True)


def export_cropped(svg_path, png_path, dpi=300, area="--export-area-page"):
    """PNG exported from the SVG by Inkscape, cropped to the drawn content."""
    subprocess.run(["inkscape", str(svg_path), area, f"--export-dpi={dpi}",
                    "--export-background=white", "--export-background-opacity=1",
                    f"--export-filename={png_path}"], check=True, capture_output=True)
    crop_png(png_path, dpi=dpi)
