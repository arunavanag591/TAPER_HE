# Manuscript figures

The PNGs are the manuscript assets. The SVGs retain the editable layouts and embedded figure panels. The notebooks in [`source/`](source/) are the figure sources.

| Figure | Notebook |
|---|---|
| 1. Registration workflow | [`taper_fig1.ipynb`](source/taper_fig1.ipynb) |
| 2. Stage contributions and whole-region integrity | [`taper_fig2.ipynb`](source/taper_fig2.ipynb) |
| 3. Tubular-wall correspondence and area distortion | [`taper_fig3.ipynb`](source/taper_fig3.ipynb) |
| 4. A CODEX-defined tubule paired with H&E | [`taper_fig4.ipynb`](source/taper_fig4.ipynb) |
| S1. Tissue coverage diagnostic | [`taper_integrity_diagnostic.ipynb`](source/taper_integrity_diagnostic.ipynb) |
| S2. Matched field across four methods | [`taper_four_method_field.ipynb`](source/taper_four_method_field.ipynb) |
| S3. Regional distributions | [`taper_regional_distributions.ipynb`](source/taper_regional_distributions.ipynb) |
| S4. Supporting endpoints | [`taper_supporting_effects.ipynb`](source/taper_supporting_effects.ipynb) |

[`build_figures.py`](source/build_figures.py) runs the publication notebooks. [`paper_figurefirst.py`](source/paper_figurefirst.py) handles layout and SVG-to-PNG export. The Figure 1 and Figure 2 presentation builds reuse the images embedded in the committed SVGs. The remaining notebooks use the saved benchmark measurements, registered TIFFs, or original lab image paths. The private repository includes the figure sources and final assets. The benchmark cache and microscopy inputs are held separately.

Use the root Python requirements, PyVips with libvips, lxml, Pillow, Inkscape, and the [FigureFirst fork](https://github.com/arunavanag591/figurefirst/tree/f3ec5e43ec701ba6ddc36aba7eeb0e3f8d19cdc9). The checked environment used PyVips 3.1.1, lxml 4.9.4, and Pillow 12.2.0. Open a notebook from `Figure/source` or run the driver from the repository root. With the original lab inputs mounted, the following command rebuilds all eight SVG/PNG pairs in place and writes generated provenance under `results/figures`.

```sh
export TAPER_ARM=taper_v2
export TAPER_CACHE_DIR=/path/to/taper_v2_cache
python Figure/source/build_figures.py publication
```
