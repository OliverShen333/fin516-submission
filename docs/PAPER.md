# Paper summary

*Leadership and Predictable Repair in Bitcoin Spot-Perpetual Basis Deviations*, by Shiying (Catherine) Zhang and Xiaotian (Oliver) Shen, studies which Binance BTCUSDT market opens large spot-perpetual price gaps and whether their repair can be traded profitably.

The perpetual usually leads outside the zero spot-fee window. The follower supplies most repair, and recent returns and deviation size predict subsequent repair. The tested delayed two-leg taker trades with at least 1,000 events do not have a positive net mean in either sample. See the [claim-to-evidence map](../replication/CLAIMS.md) for exact numbers and qualifications.

The delivered source is [replication/paper/main.tex](../replication/paper/main.tex); the current compiled paper is [paper/build/main.pdf](../paper/build/main.pdf). The replication snapshot reproduces the delivered 40-page paper, with main text and references ending on page 14. Its [manifest](../replication/MANIFEST.csv) maps every current table, figure and quoted number family to its source. Object counts and locations should be regenerated after manuscript changes.

Use [Path A](../replication/README.md#path-a-rebuild-the-paper-from-stored-results) to rebuild the snapshot from stored results. The build regenerates presentation artifacts and numeric macros without retraining the models.
