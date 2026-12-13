# Replication checklist

Use the environment described in the [replication guide](../replication/README.md) and run these checks:

- `python replication/check_package.py`: complete object coverage, unchanged numeric strings and ledger cells, no personal paths.
- `python replication/pipeline/static_gate.py`: validates the launcher contracts and Slurm templates (`--skip-sbatch` skips the Slurm `--test-only` calls).
- `python replication/pipeline/validate.py` runs the unit-test suites; they can also be run directly with `python -m unittest discover -s replication/tests/<folder>`.
- For a full raw-data run, follow [Run the pipeline step by step](../replication/README.md#run-the-pipeline-step-by-step) or use `replication/run_all.sh`.

PDF metadata differs between builds, so compare pages and text, not file bytes. The SHA256 of the delivered `paper/build/main.pdf` is `f686fe83e2743c59a5ae737dfb8f0f5479ccb30d6ae3e2a04bbf6776caf975ca`.
