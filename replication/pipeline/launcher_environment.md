# Initialization and environment

## Init

The first stage creates the run's data, results, work and paper directories and sets up the code-only compatibility links in `work/research_layout`. It requests one CPU, 2 GiB and ten minutes.

## Environment

On the login node, the one-command launcher creates a shared venv and installs [requirements.txt](../requirements.txt). The environment job verifies pins, imports and paper tools in the compute allocation. It records its checks in `work/environment.json` and requests two CPUs, 8 GiB and thirty minutes.

Submit just these stages from the repository root with:

```bash
bash replication/run_all.sh --workdir /path/to/work -- --through environment
```

This selection prepares Python and submits two jobs. It does not require raw archives. The [runtime requirements](../ENVIRONMENT.md) list Python and paper dependencies.
