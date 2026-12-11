# Leadership and Predictable Repair in Bitcoin Spot-Perpetual Basis Deviations

This project studies one-second Binance BTCUSDT spot and perpetual prices. The paper asks which market opens large local basis gaps, how the two legs repair them, and whether prediction covers trading costs.

Deliver `replication/`, this `README.md`, the public `docs/` directory and `paper/build/main.pdf`. The [documentation index](docs/INDEX.md) lists the reader guides. Internal working files are not part of the delivery.

Start with the [replication package](replication/README.md). It contains the claim-to-evidence map, code, stored results, configuration, Slurm templates and two reproduction paths. Path A rebuilds the paper from stored results. Path B documents the raw-data computation stages and its remaining verification gaps.

The paper has 40 pages; the main text and references end on page 14. The [claim map](replication/CLAIMS.md) and [manifest](replication/MANIFEST.csv) identify supporting tables, figures, ledger entries and scripts.

Run `python replication/check_package.py` for package checks. Run `bash docs/verify_build.sh HEAD` to verify the original stored-results build at a committed revision. [Build instructions](replication/README.md#path-a-rebuild-the-paper-from-stored-results) explain the environment and expected output.

## Delivery hashes

The block records a source snapshot and delivery file bytes. PDF timestamps may differ between equivalent builds. `bash docs/sync_final_hash.sh` updates this block and the checklist after deliveries are frozen.

<!-- FINAL_HASHES_BEGIN -->
Snapshot git HEAD: `1b99582c483742c66a254c36d113133a2ef1a681`.

| Artifact | SHA256 |
|---|---|
| `paper/build/main.pdf` | `5caa5d32dd06994433f08cf9bbcb2b2031e91fb9f29d44f66a239fd1edffc988` |
<!-- FINAL_HASHES_END -->
