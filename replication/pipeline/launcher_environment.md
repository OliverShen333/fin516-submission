# launcher launcher and environment stage


**Owner:** launcher. The output directory contract and dependency graph are in
[CONTRACTS.md](CONTRACTS.md); executable stages are listed in [stages.json](stages.json).

## init

- Inputs: an empty run root; `FIN516_RAW_DIR`; repository source map.
- Outputs: run-root `data/`, `results/`, `work/`, and `paper/`; all output
  parents declared in `stages.json`; code-only compatibility links in
  `FIN516_WORK_DIR/research_layout`.
- Schema: directory tree and symlink targets are defined by stage `parents`
  and `source_map.json`. Existing mismatched links fail.
- Command: first stage submitted by `replication/run_reproduction.sh`.
- Resources: 1 CPU, 2 GiB, 10 minutes; no numerical work.

## environment

- Inputs: `anaconda3/2025.12` / Python 3.13.9; `requirements.lock`; externally downloaded and hash-verified
  `FIN516_WHEELHOUSE`; `wheelhouse.lock`; `torch.lock`.
- Outputs: `work/venv` and `work/environment.json`.
- Schema: package versions, OS/glibc, CPU, BLAS, TeX and Ghostscript are
  recorded by `environment_smoke.py`. Imports load pandas and pyarrow before
  torch; torch must be CPU-only, four intra-op threads, one inter-op thread,
  deterministic algorithms enabled.
- Command: make a `--system-site-packages` venv, verify all wheel hashes, install
  `torch.lock` with `pip --no-index --find-links EXTERNAL_WHEELHOUSE --require-hashes`,
  then run `environment_smoke.py`. Use Slurm only.
- Resources: 2 CPU, 8 GiB, 30 minutes. The calibration receipt records the
  torch import test; the final offline lock smoke ran as job 3524995 (36 seconds,
  MaxRSS 1,009,344 KiB, 825 MiB run root including the venv before cleanup).
- Known limit: the base packages are provided by the versioned site
  module and checked by exact version. The historical original environment is
  unavailable; this confirms the documented build, not its former binary hash.

The static gate runs `sbatch --test-only` and `bash -n` against every shipped
template, checks import closure, detects graph cycles and duplicate output
owners, and verifies the singleton catalogue edge. model stage supplied
`models_v13/selection.py` and trading stage supplied `oos_adapted/test_numeric.py`;
the complete static gate passes after integration.

Run `python -m unittest discover -s replication/tests/pipeline_contract -v` for deterministic
contract checks and `python replication/pipeline/static_gate.py` for the full
integration gate.
