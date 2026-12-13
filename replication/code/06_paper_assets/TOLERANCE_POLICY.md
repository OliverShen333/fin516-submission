# Comparison tolerance policy

`compare_results.py` compares a rebuilt result tree with the stored results cell by cell. Two policies are applied in one pass (`--policy both`, the default). The exit status follows policy v3.

## Policy v3 (`comparison_tolerances.json`)

| Class | Absolute | Relative | Applies to |
|---|---:|---:|---|
| exact | 0 | 0 | counts, identifiers, integers, strings |
| analytic | 1e-9 | 1e-8 | coefficients and float64 metrics |
| locked-fit float32 predictions | 1 float32 ULP at the reference magnitude, or 1e-9 | | declared prediction columns and arrays (`--float32-predictions declarations.json`) |
| neural | 1e-3 | 5e-3 | neural-network result cells |
| funding | 1e-12 | 0 | funding rates |
| ci_correlation | 1e-3 | 0 | correlation intervals |
| ci_returns_bp | 1e-2 | 0 | return intervals in basis points |
| ci_ratio | 0 | 0 | ratio intervals |
| ci_other | 0 | 0 | all other interval endpoints |

A sign change always fails. Printed macros and display strings are compared exactly.

## Policy v4 (`comparison_tolerances_v4.json`)

Policy v4 extends v3 (the file records the SHA256 of the v3 file it extends) and is reported next to it. It adds these classes, each with a recorded justification:

- `ci_float64_bootstrap`: `ci_lo` and `ci_hi` of cells that v3 puts in `ci_other`, tolerance 1e-9 absolute plus 1e-8 relative. Gate: seed, number of bootstrap repetitions, `block_days`, `n` and every identity column equal to the reference, and unchanged row order. A cell that fails the gate is compared exactly.
- `informational_runtime`: wall-clock and memory columns; status INFO, never FAIL.
- `provenance_counter`: `selection_fit_calls_including_pilot`; status INFO.
- Counters named `*_calls` or `*_fits`: exact.
- `rounding_diagnostic`: the `max_m0_*` rounding maxima; one-sided comparison with the analytic tolerance.

With `--accept-v4` the exit status follows only the v3 failures that v4 does not pass with a recorded justification. Those accepted failures are listed in `accepted_v3_failures.csv.gz` and by class in `comparison.json`.

## Informational paper-precision layer

After the cell comparison, `paper_precision.py` checks the printed paper: every number macro of the rebuilt paper has identical text in the delivered macros, every table file the paper includes is byte-identical, every included figure PDF is identical after removing creation time, modification time and file ID, and the rebuilt PDF has the same page count, no text difference and 0 changed pixels. It writes `paper_precision.json` and `paper_precision.txt`, and it never changes the v3 or v4 verdicts.
