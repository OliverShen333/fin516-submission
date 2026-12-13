# Research scope and interpretation

The paper studies short-horizon price leadership and repair using one-second Binance BTCUSDT spot and perpetual trade prices. Repair forecasts are evaluated separately from their economic value after modeled taker fees.

The main forecasting comparison uses the final 23-feature specification, with five-second repair measured in basis points and normalized by the initial deviation. The pipeline retains the original eligibility rules, training-only model selection and delayed-entry definitions; [the paper](PAPER.md) and [claim map](../replication/CLAIMS.md) provide the current evidence.

Trading results are event-level diagnostics. They do not simulate an overlapping-position portfolio or maker execution, and they omit measured bid-ask spreads, slippage and market impact because the data contain trades rather than order-book quotes. Fee-regime interpretations are observational.

The replication scope is the stored-results build with its numerical reconciliation and the raw-data pipeline. A rerun cannot recreate the untouched historical holdout; see the [2026 protocol summary](OOS_PROTOCOL_2026.md).
