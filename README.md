# Who Leads in Bitcoin Basis Deviations

This project studies one-second Binance BTCUSDT spot and perpetual prices. The paper asks which market opens large local basis gaps, how the two legs repair them, and whether prediction covers trading costs.

Deliver `replication/`, this `README.md`, the public `docs/` directory and `paper/build/main.pdf`. The [documentation index](docs/INDEX.md) lists the reader guides. Internal working files are not part of the delivery.

Start with the [replication package](replication/README.md). It contains the claim-to-evidence map, code, stored results, configuration, Slurm templates and two reproduction paths. Path A rebuilds the paper from stored results. Path B documents the raw-data computation stages and its remaining verification gaps.

The paper has 40 pages; the main text and references end on page 14. The [claim map](replication/CLAIMS.md) and [manifest](replication/MANIFEST.csv) identify supporting tables, figures, ledger entries and scripts.

Run `python replication/check_package.py` for package checks. Run `bash docs/verify_build.sh HEAD` to verify the original stored-results build at a committed revision. [Build instructions](replication/README.md#path-a-rebuild-the-paper-from-stored-results) explain the environment and expected output.

## Delivery hashes

The block records a source snapshot and delivery file bytes. PDF timestamps may differ between equivalent builds. `bash docs/sync_final_hash.sh` updates this block and the checklist after deliveries are frozen.

<!-- FINAL_HASHES_BEGIN -->
Snapshot git HEAD: `22eb594bd7d7730ece5895f567ab7eb8bfd68026`.

| Artifact | SHA256 |
|---|---|
| `paper/build/main.pdf` | `072c77fef83ba3a0fbe503d84b915bee29d97ac3ce8eefbfee9b8db2850179d2` |
| `results/2026-12-05_paper_draft_v4/main_v4_edit12.pdf` | `f729aed5b7777196f50af249f80a014845eb966086f54c806b4ee281b938a7ee` |
| `slides/build/slides.pdf` | `4af1a167b33a0d17c1755f4651b85cdf18443c9cf50d981ae7e4440aac29a782` |
| `results/2026-12-07_slides/slides.pdf` | `4af1a167b33a0d17c1755f4651b85cdf18443c9cf50d981ae7e4440aac29a782` |
<!-- FINAL_HASHES_END -->
