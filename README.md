# TAPER-HE

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24836032.svg)](https://doi.org/10.5281/zenodo.24836032)

TAPER-HE registers post-CODEX hematoxylin and eosin (H&E) images to CODEX images of the same tissue section. It uses tissue masks to propose global poses, refits the affine alignment using image tiles, and applies a continuous local correction when it passes checks on tissue agreement and deformation. The manuscript evaluates registration in 116 lupus nephritis biopsy regions from 53 patients.

## Software citation

The Zenodo DOI for this release is [10.5281/zenodo.24836032](https://doi.org/10.5281/zenodo.24836032).

## Contents

- [`alignment/taper_v2.py`](alignment/taper_v2.py) implements TAPER-HE. The two panel-specific `register_he_to_codex` scripts supply shared image, mask, and transform routines.
- [`alignment/taper_benchmark.py`](alignment/taper_benchmark.py) scores the registration outputs and includes the PALOM, VALIS, and DeeperHistReg comparison code. [`alignment/taper_analysis.py`](alignment/taper_analysis.py) builds the cohort, analysis tables, and sensitivity summaries. These scripts use the original lab paths, comparator environments, and saved benchmark data.
- [`Figure/`](Figure/) contains the four main and four supplementary manuscript figures in PNG and SVG. [`Figure/source/`](Figure/source/) contains their notebooks, build driver, and export helper. The microscopy panels are cropped paper illustrations. The underlying whole-slide images and per-region benchmark data are held separately.

## Register a single pair

Use Python 3.12 on Linux. Install the dependencies in a virtual environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This example uses the manuscript's 60ch configuration. Supply normalized RGB H&E and a CODEX DAPI image, tissue mask, Claudin1, and CD298 as TIFFs. The CODEX inputs should share a pixel grid. This configuration uses 0.1507 µm per CODEX pixel. Arrange the inputs under a directory of your choice using the following names for an example region called `Example_Area1`.

```text
inputs/
  he/Example_Area1.tif
  dapi/DAPI_UV_1_LuN_Example_Area1.tif
  masks/DAPI_UV_1_LuN_Example_Area1.tif
  codex/Example/Area1/Claudin1_channel.tif
  codex/Example/Area1/CD298_channel.tif
```

Run from the repository root. Adjust `inputs` and `results` to point to your directories.

```sh
PYTHONPATH=alignment python - <<'PY'
from pathlib import Path

import taper_benchmark as benchmark
import taper_v2 as taper

inputs = Path('inputs').resolve()
output = Path('results').resolve()
output.mkdir(parents=True, exist_ok=True)
benchmark.PANELS['60ch']['raw_he_dir'] = inputs / 'he'
taper.core.DEFAULT_DAPI_DIR = inputs / 'dapi'
taper.core.DEFAULT_TISSUE_MASK_DIR = inputs / 'masks'
taper.core.DEFAULT_CODEX_DIR = inputs / 'codex'

result = taper.process_region('Example_Area1', output, evaluate=False,
                              sitk_threads=4, stages=True, panel='60ch')
print(result['output_path'])
print(result['field_reason'])
PY
```

This writes the aligned RGB TIFF on the CODEX grid, the transforms, QC, and the initial and refined affine stage TIFFs. The example runs registration only. The cohort and comparator analyses require the saved benchmark inputs and their original environments.

## Relationship to the manuscript run

The archived `taper_v2.py` has SHA-256 `96cc84edacd3dc860c8fa0b464da5085e5c8b430dcc6be20bf1387ac7de5f1b1`. Supplement S7 reports `b268e780026b076d` as the source hash recorded by the cohort run. The exact run snapshot has not been recovered, and equivalence of this archived script remains unverified. The reported statistics used the saved outputs, transformations, and measurements from the cohort run.

This repository is a private working archive. A public software release, its license, and access to paired test images are pending.
