# Replication checklist

Use the environment and commands in [Path A](../replication/README.md#path-a-rebuild-the-paper-from-stored-results) and run these checks:

- `python replication/check_package.py`: complete object coverage, unchanged numeric strings and ledger cells, no personal paths.
- `python replication/rebuild.py --mode stored --output NEW_BUILD_DIRECTORY`: expect 40 pages, main text and references ending on page 14, and zero text, pixel, table and ledger differences.
- `python replication/pipeline/static_gate.py`: validates the Path B launcher contracts and Slurm templates (`--skip-sbatch` skips the Slurm `--test-only` calls).
- `python replication/pipeline/validate.py` runs the unit-test suites; they can also be run directly with `python -m unittest discover -s replication/tests/<folder>`.
- For a full raw-data run, follow [Path B](../replication/README.md#path-b-run-the-full-pipeline-from-the-raw-archives).

PDF metadata differs between builds, so compare pages and text, not file bytes. The SHA256 of the delivered `paper/build/main.pdf` is `5caa5d32dd06994433f08cf9bbcb2b2031e91fb9f29d44f66a239fd1edffc988`.
