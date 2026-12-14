# Comparison tolerances

`compare_results.py` compares a rebuilt result tree with the stored results cell by cell. It applies one rule set, `comparison_tolerances.json`, in a single pass. A cell passes when its new value is within the tolerance of its class, `abs(new - reference) <= atol + rtol * abs(reference)`; a change of sign always fails; printed macros and display strings are compared exactly.

## Classes

| Class | Absolute | Relative | Applies to |
|---|---:|---:|---|
| `exact` | 0 | 0 | counts, identifiers, integers, strings, and counters named `*_calls` or `*_fits` |
| `analytic` | 1e-9 | 1e-8 | coefficients and float64 metrics |
| `float32_locked_fit_predictions_reference_ulp_or_analytic_floor` | 1 float32 ULP at the reference magnitude, or 1e-9 | | declared prediction columns and arrays (`--float32-predictions declarations.json`) |
| `neural` | 1e-3 | 5e-3 | neural-network result cells |
| `funding` | 1e-12 | 0 | funding rates |
| `ci_correlation` | 1e-3 | 0 | correlation intervals |
| `ci_returns_bp` | 1e-2 | 0 | return intervals in basis points |
| `ci_ratio` | 0 | 0 | ratio intervals |
| `ci_other` | 0 | 0 | all other interval endpoints |
| `ci_float64_bootstrap` | 1e-9 | 1e-8 | `ci_lo` and `ci_hi` of cells that would otherwise be `ci_other`, when the gate below holds |
| `informational_runtime` | | | wall-clock and memory columns; status INFO, never a failure |
| `provenance_counter` | | | `selection_fit_calls_including_pilot`; status INFO |
| `informational_draw_counter` | | | `valid_r2_draws` and `valid_ic_draws` in `funding_ols_h5.csv` and `tree_group_retrain.csv`, when the stored cell is blank and the rebuilt cell is exactly 9999 (any other change is judged by the normal rules); status INFO |
| `informational_provenance_text` | | | the `evidence` and `note` entries of `2026-12-04_binance_fees/evidence/source_registry.json` when the text differs (html or txt evidence name, note text); status INFO |
| `rounding_diagnostic` | 1e-9 | 1e-8 | the `max_m0_*` rounding maxima; one-sided: a new value smaller than the reference passes |

Informational cells are written to `cells.csv.gz` with status INFO, counted in `summary.informational` and on the line `Informational cells: N` of `report.txt`, and never enter `summary.failed`. A cell of an informational class whose two values are equal is PASS.

Run path normalization: identity columns that hold a data path carry the root of the run (the stored files keep `${FIN516_DATA_DIR}`). `run_path_normalization` in `comparison_tolerances.json` names the columns (`source` of `coverage_source_rows.csv`, `path` of `coverage_source_rows_2026.csv`); in both trees the text before `/derived/` is replaced by `${FIN516_DATA_DIR}` before the row key is built and the cells are compared. Every cell stays in the comparison, and the rest of the path must be identical.

`ci_float64_bootstrap` gate: seed, number of bootstrap repetitions, `block_days`, `n` and every identity column equal to the reference, and unchanged row order. A cell that fails the gate is compared as `exact`. `ci_ratio`, `ci_correlation`, `ci_returns_bp` and the float32 prediction rule are not affected by this class.

Classes that carry a `note` in `comparison_tolerances.json` state the reason for the class; the report prints the note next to the number of cells in that class.

## How a cell is classified

1. The base class comes from the file, the column and the row: identity columns, counts and strings are `exact`; coefficient columns are `analytic`; funding statistics are `funding`; interval endpoints are `ci_ratio`, `ci_returns_bp`, `ci_correlation` or `ci_other` by the metric; neural-network cells are `neural`; every other numeric cell is `analytic`; declared prediction columns are the float32 class. With `--repeat` every cell is `exact`.
2. An extension class replaces the base class when it claims the cell: `provenance_counter` and `rounding_diagnostic` by column name, `informational_draw_counter` and `informational_provenance_text` by file, column and (for the registry) key, `informational_runtime` by file or column name, counters named `*_calls` or `*_fits` as `exact`, and `ci_float64_bootstrap` for `ci_other` interval endpoints that pass the gate.
3. The cell is compared with the tolerance of the class that applies.

## Output

The tool writes three files to `--out`:

- `cells.csv.gz`: one row per cell with `status` (PASS, INFO or FAIL), source file, key, column, reference value, new value, difference, the class applied (`tolerance`), its `atol` and `rtol`, the reason for a failure and the gate result. `cells.jsonl.gz` has the same records with the provenance of each cell.
- `report.txt`: the number of cells compared, the number of cells that differ outside their class tolerance, the number of cells per class, the notes of the classes that carry one, and the first failing cells.
- `comparison.json`: the same counts in machine-readable form (`summary.failed`, `summary.class_counts`, `summary.informational`, `class_notes`, `first_failures`) and the SHA256 of the tolerance file.

The exit status is 0 when every compared cell is within its class tolerance (informational cells excluded) and 1 otherwise.

## Paper-precision layer

After the cell comparison, `paper_precision.py` checks the printed paper: every number macro of the rebuilt paper has identical text in the delivered macros, every table file the paper includes is byte-identical, every included figure PDF is identical after removing creation time, modification time and file ID, and the rebuilt PDF has the same page count, no text difference and 0 changed pixels. It writes `paper_precision.json` and `paper_precision.txt`, and it never changes the cell comparison verdict. It also lists, per documented non-numerical class in `comparison_known_classes.json`, the cells that are still outside tolerance and the informational cells (`informational cells: N`).

`run_all.sh` ends with status 0 when `summary.failed` is 0 and the paper-precision verdict is PASS, and with status 2 otherwise after the PDF is published (status 1 for an execution failure).
