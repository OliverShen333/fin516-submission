# Replication checklist

Use the environment described in the [replication guide](../replication/README.md) and run these checks:

- `python replication/check_package.py`: complete object coverage, unchanged numeric strings and ledger cells, no personal paths.
- `python replication/pipeline/static_gate.py`: validates the launcher contracts and Slurm templates (`--skip-sbatch` skips the Slurm `--test-only` calls).
- `Inside a Slurm allocation, set `FIN516_WORK_DIR` to a writable directory and run `python replication/pipeline/validate.py`. To run the contract suite alone, use `python -m unittest discover -s replication/tests/pipeline_contract`.
- For a full raw-data run, follow [Run the pipeline step by step](../replication/README.md#run-the-pipeline-step-by-step) or use `replication/run_all.sh`.

PDF metadata differs between builds, so compare pages and text, not file bytes. The SHA256 of the delivered `paper/build/main.pdf` is `f686fe83e2743c59a5ae737dfb8f0f5479ccb30d6ae3e2a04bbf6776caf975ca`. `docs/replication_comparison.json` records the same value as `shipped_pdf_sha256`; its `reference_sha256` and `rebuilt_sha256` are the hashes of two fresh compilations in one stored-results rebuild (`python replication/rebuild.py --mode stored --output <new empty directory>`).
