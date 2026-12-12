# Replication checklist

For a release, use the environment and commands in [Path A](../replication/README.md#path-a-rebuild-the-paper-from-stored-results) and record these acceptance checks:

- Run `python replication/check_package.py`; require complete object coverage and unchanged numeric strings and ledger cells.
- Run `python replication/rebuild.py --output NEW_BUILD_DIRECTORY`; require 40 pages, main text and references ending on page 14, and zero text, pixel, table and ledger differences.
- In the source repository, run `bash docs/verify_build.sh HEAD` with tracked results matching the selected commit. Retain its comparison logs; this additional route requires the original `paper/` sources and `results/` inputs.
- Run `bash docs/sync_final_hash.sh` after freezing deliveries. The block records the checked-out base revision and delivered paper bytes; the subsequent sync commit contains these bytes.

The [raw-data pipeline](../replication/PIPELINE.md) has separate prerequisites and has not been rerun end to end. Passing the stored-results checks does not certify a full raw-data rerun.

<!-- FINAL_HASHES_BEGIN -->
Snapshot git HEAD: `7c4a5db065e7c1eef1f60775ecd7835f7f9fa2a9`.

| Artifact | SHA256 |
|---|---|
| `paper/build/main.pdf` | `51a69f68091bd16417c5529b404cf72375fc04d839b438f711106a5e73c4c7e0` |
<!-- FINAL_HASHES_END -->
