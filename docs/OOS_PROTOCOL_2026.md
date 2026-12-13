# Held-out 2026 evaluation

The paper calls January to November 2026 the *held-out* months. It states: "The held-out test is January to November 2026" and "Each 2026 month is forecast in the same way, earlier 2026 months entering its training window" (`replication/paper/sections/03_methodology.tex`, Section 3). The abstract says that "January to November 2026 is held out". This page lists what the shipped code guarantees about that sample, what is evaluated, and how to check it. The paper also describes when the specification was written and the data first read. No file in this repository records that order, and this page does not restate it.

Every 2026 forecast is strictly out of sample: the model that produces the forecast of a month is fitted only on months before it (with a 3,600-second purge at the training boundary), and no forecast uses data from its own month or later. Protocol B uses no 2026 observation in fitting at all.

## What the code guarantees

**Months used for training, selection and thresholds.** In both protocols a model is fitted only on months that precede the months it forecasts.

- Protocol A fits one model per 2026 month. Its training window is the rolling window of the 12 calendar months before the forecast month, so the window of January 2026 is 2025 and the window of a later month ends with the month before it. Events within 3,600 seconds before the end of the training window (and of its inner part) are removed, and `fit.py` asserts that the last training event ends at least 3,600 seconds before the first forecast event.
- Protocol B fits one model on the 12 months of 2025 and forecasts all 11 months of 2026 with it. No 2026 observation enters its training.
- Hyperparameters and training epochs are chosen inside the training window only: the first 10 months fit the candidates and the last 2 months score them (`fit.py`, `train`). The forecast months are not used for any choice.
- Preprocessing is estimated on the training months. The thresholds, delays, horizons, fee levels and bootstrap draws are fixed values in `frozen_spec.json`, not estimated from 2026.

**Refusals.** `safety.py` checks before any data are read, and `fit.py` checks again before each read:

- The sample must be `pseudo2025` (months 2020-01 to 2025-12) or `oos2026` (months 2025-01 to 2026-11). A month outside the range of the sample, or an empty list, raises `DENIED: input month outside <sample> whitelist`. The forecast months must be unique and increasing, and their training months are checked too.
- A `pseudo2025` run also refuses any input path that belongs to 2026 (`audit`).
- In rerun mode, the one used here, `frozen_spec()` checks that the training window (12 months) and purge (3,600 seconds) of the shared protocol equal the specification, and that each of the 14 files pinned in `frozen_spec.json` has its recorded SHA256. A mismatch raises `DENIED: frozen specification hash mismatch: <file>`, and nothing is read or fitted. The historical mode additionally requires an unseal token and a protocol commit that are not part of this repository.
- Forecast files are written with `atomic_parquet`, which raises `FileExistsError` instead of replacing an existing file. Each read records its sample, months and paths in `inputs/*.json`, and `evaluation_provenance.json` records the mode, sample, months and the SHA256 of `frozen_spec.json`.
- Events whose five-second target ends after 2026-11-30 23:59:59 are dropped.

In the pipeline, stage `O` runs 14 tasks: `prepare`, `A-<month>` for each of the 11 months, `B` and `tables`. All of them go through `authorize()`.

## What is evaluated

- Horizons of 1 and 5 seconds, for the spot and the perpetual leg, in basis points and in normalized units.
- Linear (OLS), boosted-tree and neural-network models. The neural network is the mean of the seeds of the shared model kernel.
- Trading diagnostics with entry delays of 0, 1 and 2 seconds (entry at the exact second, exit at the last observed price at or before the endpoint), thresholds `all`, 0, 0.25, 0.5, 1, 2, 3 and 5, and round-trip fee levels of 28, 8, 11.4 and 3.4 bp. Intervals use 9,999 bootstrap draws. All thresholds are reported, and samples below 1,000 events are disclosed as small samples.

## Pinned files

`frozen_spec.json` pins the files below (the first two rows, the specification itself and the research protocol text, are not listed inside `frozen_spec.json`). The digests were recomputed with `sha256sum` and match.

| File | SHA256 |
|---|---|
| `replication/code/03_features_models/oos2026/frozen_spec.json` | `a99eb35b25bcf188d0c27f8a8a3ae7f95d32dec641db5504c7d2467d869b95be` |
| `docs/PROTOCOL.md` (research protocol text) | `a8c014ecf655c0d59ccdac6432b2a2c645747603978b91130d07664f6928210a` |
| `replication/code/03_features_models/oos2026/fit.py` | `15087f70c232cfb5864fb9b5b9ba1ec4c1aee54bd056591edec0c90c30372287` |
| `replication/code/03_features_models/oos2026/prepare.py` | `4178404d2f0139b2b65967a91b24c18d55741f445754f383321baf894a11b1e7` |
| `replication/code/03_features_models/oos2026/metrics.py` | `89cdab70f51b2a5bad4365aff1b0b1efac8f8ac1203d8afe9e3a276798b568bd` |
| `replication/code/03_features_models/oos2026/trading.py` | `f1229021797fd8b9ad375245f13f48f8467cb38935f51b40ec517d626c8295e8` |
| `replication/code/04_trading/delay23/build.py` | `7372a248fc9990bc830fee5605a332eb436c89e6b8c211b76ef1b55196cfc651` |
| `replication/code/04_trading/delay23/fit.py` | `02922249290813e5b092435f169cea87e6eb8c524a42597534fc2421efacdca2` |
| `replication/code/04_trading/delay23/common.py` | `782f987cf0f7f6fed4eeecce8085885e5bfdff3ab62cb6c182830dc0fac355aa` |
| `replication/code/05_sensitivity/oos_adapted/build_lags_2026.py` | `6c83f55497d808d72b7359b90f28e17e17cfe3f8d44b36dee29849f5a04e1f88` |
| `replication/code/03_features_models/oos2026/descriptive.py` | `37c137211a787cda357a8c208be6948515c312996bd3e6ace3f5c2bc7819e7ea` |
| `replication/pipeline/model_kernel.py` | `fe9edbb8adc749925cef8cd75a6dedbce598d2b7a83b23f811ba8e8c9416676d` |
| `replication/pipeline/protocol.py` | `ae885c87bb75e677000552b6515ea7927630183825d38230e63da701421e4150` |
| `replication/pipeline/protocol.json` | `ffe6b8f49849037dd507fdaa4f43dc33db1da47348f75245b2cc44e0bfc1e673` |
| `replication/code/03_features_models/oos2026/descriptive_ic.py` | `6461686bee1de9a272699e7d02e4de40e61d3ff3ad3aa0395da57ee48b9b3204` |
| `replication/code/03_features_models/oos2026/safety.py` | `5e4b39509ce188cfa8d29dc87cabbdf9eaa1f8c59b35bc0d2161a0f2b04f9d93` |

The frozen specification records one amendment, dated 2026-12-13, to `descriptive.py`: the within-run descriptive comparison uses a mixed absolute and relative tolerance instead of an absolute-only tolerance. The amendment states that no estimator, fit, split, selection rule, sample, seed or analytical output changed.

## How to verify

Run these in a Slurm allocation (the package check calls the first one):

```bash
python replication/tests/frozen_sources_and_resume/test_frozen_sources.py -v
python replication/tests/trading_stage_checks/test_contract.py -v
sha256sum replication/code/03_features_models/oos2026/safety.py replication/code/03_features_models/oos2026/fit.py
```

- `FrozenSources.test_rerun` copies the pinned files, accepts both samples, and then appends one byte to each of the 14 pinned files in turn and checks that validation refuses with a message naming that file.
- `Authorization.test_whitelist` checks that a 2026 month is refused for `pseudo2025`, and 2024-12, 2026-12 and the empty list for `oos2026`.
- `Authorization.test_rule_tampering_fails` checks the hash mismatch error.
- `Authorization.test_rerun_has_no_git_or_token_dependency` and `Authorization.test_historical_still_requires_token` check the two modes.
- `Numerics.test_prediction_output_is_not_overwritten` checks that `atomic_parquet` refuses to replace a file.
- `Numerics.test_fee_boundaries_and_identity` and `Numerics.test_metrics_and_weighted_medians` test arithmetic and do not exercise these guards.

The hash of this summary file is not listed, because a file cannot contain its own hash. The [pipeline guide](../replication/PIPELINE.md) documents the stage interfaces and prerequisites.
