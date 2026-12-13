# Previously evaluated 2026 holdout

The 2026 rule set was fixed under historical protocol commit
`dbb40b511d7b6e2f20d45a2e90a2fe0320791a4a`. Historical access used a private
unseal token and checked that commit in a local research checkout. Those facts
describe the original evaluation sequence; they are not requirements for an
independent rerun of an already evaluated sample.

Ordinary invocation defaults to `FIN516_MODE=rerun` (or `--mode rerun`). It
checks the input-month whitelist and versioned `frozen_spec.json` source hashes,
then records "third-party rerun of previously evaluated holdout" in
`tables/evaluation_provenance.json`. There is no token lookup, git subprocess,
network access, or requirement to possess the historical commit object. The
manifest contains rule definitions and source digests, not fitted estimates.
Final-model architecture metadata remains an input produced by the development
selection stage in this run.

For examination of the original access mechanism, `--mode historical` retains
the token and git-object checks. It is optional provenance replay. Both modes
use the same feature, target, training, delay, fee, and evaluation functions.
Changes to hashed numerical sources fail closed until the versioned manifest
is deliberately reviewed and updated; never refresh it merely to make a failed
comparison pass.

Rolling protocol A trains on the preceding 12 months; fixed protocol B trains
once on January through December 2025. Both keep the 10/2 inner split and
3,600-second purge. Entry requires exact-second prices in both markets; exit
uses the latest available price no later than the endpoint and no earlier than
entry. Gross returns are signed simple spot-minus-perpetual returns in basis
points. Funding is a predictive state feature, not an invented cash payment in
this gross-return identity. Fee scenarios remain the dated four-fill schedule.
