# Documentation index

Start with the [replication guide](../replication/README.md). It describes the project, requirements, data sources, stored-results build and the raw-data rerun.

| Topic | Read |
|---|---|
| Paper and findings | [Paper summary](PAPER.md), [claim-to-evidence map](../replication/CLAIMS.md) |
| Tables, figures and quoted numbers | [Object manifest](../replication/MANIFEST.csv) |
| Run everything | [Run everything](../replication/README.md#run-everything) |
| Raw-data stages and resources | [Pipeline guide](../replication/PIPELINE.md) |
| Held-out evaluation | [2026 protocol summary](OOS_PROTOCOL_2026.md) |
| Baseline analysis definitions | [Research protocol](PROTOCOL.md) |
| Scope and interpretation | [Scope and interpretation](SCOPE.md), [pipeline guide](../replication/PIPELINE.md) |
| Comparison tolerances | [Tolerance policy](../replication/code/06_paper_assets/TOLERANCE_POLICY.md) |
| Full raw-data run: measured results and differences | [Full run report](FULL_RUN_REPORT.md) |
| Checks | [Package checks](#package-checks) |

## Package checks

Use the environment described in the [replication guide](../replication/README.md).

- `python replication/check_package.py`: delivery scope (no non-English characters, personal paths or prohibited wording), paper label coverage, exact numeric strings and ledger values.
- `python replication/pipeline/static_gate.py`: validates the launcher contracts and Slurm templates (`--skip-sbatch` skips the Slurm `--test-only` calls).
- Inside a Slurm allocation, set `FIN516_WORK_DIR` to a writable directory and run `python replication/pipeline/validate.py`. To run the contract suite alone, use `python -m unittest discover -s replication/tests/pipeline_contract`.
- `python replication/rebuild.py --mode stored --output <new empty directory>` rebuilds the paper from the stored results.

PDF metadata differs between builds, so compare pages and text, not file bytes. The SHA256 of the delivered `paper/build/main.pdf` is `f686fe83e2743c59a5ae737dfb8f0f5479ccb30d6ae3e2a04bbf6776caf975ca`.

