# Runtime requirements

Use CPython 3.13 with `venv` and `ensurepip`. The reference interpreter is CPython 3.13.9 on Linux x86-64. Other Python versions and platforms depend on the availability of the pinned binary builds. Use `FIN516_PYTHON` to select the login interpreter, or set `FIN516_PYTHON_MODULE` to load a site module on login.

The launcher creates `<workdir>/venv` on storage shared by the login and compute nodes and installs [requirements.txt](requirements.txt) from the public PyPI and CPU PyTorch indexes. All jobs use the shared Python environment. The base interpreter and its system libraries must remain available on compute nodes.

Compute nodes need Bash, GNU time, a UTF-8 locale, pdfLaTeX, BibTeX, Ghostscript and kpsewhich. The required LaTeX packages are geometry, fontenc, inputenc, lmodern, amsmath, amssymb, booktabs, array, graphicx, longtable, natbib, xcolor, hyperref, microtype, float, placeins and caption. Install Latin Modern Type 1 fonts and the plainnat bibliography style. Set `FIN516_EXTRA_MODULES` for site modules that make these tools available through the inherited environment. The environment job checks these tools and records their versions, package versions and the BLAS configuration in `work/environment.json`.
