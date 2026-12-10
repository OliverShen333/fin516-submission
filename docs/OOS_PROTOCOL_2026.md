# Held-out 2026 evaluation

The paper evaluates January-November 2026 after freezing the main specification. The recorded protocol commit is `dbb40b511d7b6e2f20d45a2e90a2fe0320791a4a` (supplement `502eed8`), and the frozen code commit is `32cad10128f8d965f6a4cd2ce4f81ddf2fe52e09`.

Protocol A retrains each month using the preceding 12 months, with a 3,600-second purge at the training boundary. Protocol B uses a model trained on the full 2025 year. The registered rules cover eligibility, within-training model selection, one- and five-second horizons, linear/tree/neural models and delayed trading diagnostics. All trading thresholds are reported; samples below 1,000 events are disclosed as small samples.

The descriptive follow-up was registered after the first signal/trading results were known. It should be described with that timing. A new rerun cannot recreate an untouched historical holdout or establish the original access order.

The [pipeline guide](../replication/PIPELINE.md) documents the stage interfaces, preserved authorization checks and unresolved prerequisites. [Path A](../replication/README.md#path-a-rebuild-the-paper-from-stored-results) uses stored results and requires no new holdout evaluation. This summary records the completed evaluation; it is not a new preregistration.
