# Research scope and interpretation

The paper studies short-horizon price leadership and repair using one-second Binance BTCUSDT spot and perpetual trade prices. Repair forecasts are evaluated separately from their economic value after modeled taker fees.

The main forecasting comparison uses the final 23-feature specification, with five-second repair measured in basis points and normalized by the initial deviation. The pipeline retains the original eligibility rules, training-only model selection and delayed-entry definitions; [the paper](PAPER.md) and [claim map](../replication/CLAIMS.md) provide the current evidence.

Trading results are event-level diagnostics. They do not simulate an overlapping-position portfolio or maker execution, and they omit measured bid-ask spreads, slippage and market impact because the data contain trades rather than order-book quotes. Fee-regime interpretations are observational.

The verified replication scope is the stored-results build and its numerical reconciliation. The full raw-data rerun and historical holdout access order have the limits described in the [pipeline guide](../replication/PIPELINE.md#known-unverified-dependencies). Historical working notes do not override these current scope statements.
