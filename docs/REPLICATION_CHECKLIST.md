# Replication checklist

For a release, use the environment and commands in [Path A](../replication/README.md#path-a-rebuild-the-paper-from-stored-results) and record these acceptance checks:

- Run `python replication/check_package.py`; require complete object coverage and unchanged numeric strings and ledger cells.
- Run `python replication/rebuild.py --output NEW_BUILD_DIRECTORY`; require 40 pages, main text and references ending on page 14, and zero text, pixel, table and ledger differences.
- In the source repository, run `bash docs/verify_build.sh HEAD` with tracked results matching the selected commit. Retain its comparison logs; this additional route requires the original `paper/` sources and `results/` inputs.
- Run `bash docs/sync_final_hash.sh` in the source repository after freezing deliveries. The block below records that source revision and its artifact bytes; it is not the commit id of a later standalone export.

The [raw-data pipeline](../replication/PIPELINE.md) has separate prerequisites and has not been rerun end to end. Passing the stored-results checks does not certify a full raw-data rerun.

<!-- FINAL_HASHES_BEGIN -->
Snapshot git HEAD: `22eb594bd7d7730ece5895f567ab7eb8bfd68026`.

| Artifact | SHA256 |
|---|---|
| `paper/build/main.pdf` | `072c77fef83ba3a0fbe503d84b915bee29d97ac3ce8eefbfee9b8db2850179d2` |
| `results/2026-12-05_paper_draft_v4/main_v4_edit12.pdf` | `f729aed5b7777196f50af249f80a014845eb966086f54c806b4ee281b938a7ee` |
| `slides/build/slides.pdf` | `4af1a167b33a0d17c1755f4651b85cdf18443c9cf50d981ae7e4440aac29a782` |
| `results/2026-12-07_slides/slides.pdf` | `4af1a167b33a0d17c1755f4651b85cdf18443c9cf50d981ae7e4440aac29a782` |
<!-- FINAL_HASHES_END -->
