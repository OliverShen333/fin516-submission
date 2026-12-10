# Environment used for the verified paper build

Recorded on 2026-12-09. Path A used `anaconda3/2025.12`, Python 3.13.9 (Anaconda), numpy 2.3.5, pandas 2.3.3, matplotlib 3.10.6, pyarrow 21.0.0, scipy 1.16.3, scikit-learn 1.7.2, Pillow 12.0.0, requests 2.32.5 and numba 0.62.1. Exact Python package pins are in requirements.txt.

LaTeX: pdfTeX 3.14159265-2.6-1.40.21, TeX Live 2020; kpathsea 6.3.2. Ghostscript 9.54.0. The build uses Bash, BibTeX, git and tar. Required LaTeX packages: geometry, fontenc, inputenc, lmodern, amsmath, amssymb, booktabs, array, graphicx, longtable, natbib, xcolor, hyperref, microtype, float, placeins and caption.

Raw-pipeline neural networks also require CPU PyTorch. The original job interpreter recorded in the sources is no longer present, and its exact PyTorch version was not recovered. requirements.txt therefore pins the verified build environment; it does not assert a verified training environment. Re-estimation of the neural networks remains an open reproducibility gap. No GPU was used by the recorded model templates.
