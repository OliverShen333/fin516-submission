# Held-out 2026 evaluation

The paper evaluates January-November 2026 under the rules described below.

Protocol A retrains each month using the preceding 12 months, with a 3,600-second purge at the training boundary. Protocol B uses a model trained on the full 2025 year. The rules cover eligibility, within-training model selection, one- and five-second horizons, linear/tree/neural models and delayed trading diagnostics. All trading thresholds are reported; samples below 1,000 events are disclosed as small samples.

## What can be verified from this repository

The original research was done in a separate repository whose history is not part of this one. The protocol commit `dbb40b511d7b6e2f20d45a2e90a2fe0320791a4a` (supplement `502eed8`) and the code commit `32cad10128f8d965f6a4cd2ce4f81ddf2fe52e09` are identifiers from that original history; the protocol commit is also named in `frozen_spec.json` and `safety.py`, and the frozen code commit in `reconcile.py`. They do not exist in this repository, and this repository contains no record of the original access order or of when each rule was fixed.

What this repository does contain is the frozen specification and the files it pins. `replication/code/03_features_models/oos2026/frozen_spec.json` lists the evaluation rules (training window, inner split, purge, horizons, delays, thresholds, bootstrap draws, entry and exit rules, fee window and round-trip fee levels) and the SHA256 of each source file that implements them. The launcher refuses to run the 2026 stages if a pinned file does not match its recorded hash. Anyone can recompute the digests below with `sha256sum`.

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

The hash of this summary file is not listed, because a file cannot contain its own hash.

The [pipeline guide](../replication/PIPELINE.md) documents the stage interfaces, preserved authorization checks and prerequisites. This summary describes the completed evaluation and the files that fix its rules; it is not a new preregistration.
