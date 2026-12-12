# Chimera 10 · Independent replay comparison

Follow [the locked comparison](../chimera09/protocol.md) at 8222e9d. No training or recalibration. The convenience sample in series.json covers eight distinct 2025–26 tournaments, one complete series apiece, 19 maps. We selected by availability, date, download size and team variety before scoring. This is a retrospective test, with repeated teams and a repeated pairing. It cannot estimate performance on entirely new teams or all matches at each event.

The selection script checks series membership, prior events, file ownership, map counts against the series score, byte totals and prior study hashes. A separate local check found zero matching sizes among raw demos under data and zero matching hashes in the parser metadata there. The two reserved historical partitions and the earlier replication stay untouched. The source is the public skkwowee/chimera-cs2 dataset at the revision recorded in series.json.

Verify all files against SHA-256 and CS2 header before use. Exclude and document whole series with missing or invalid maps, without substitution. Require sequential completed rounds and a matching freeze interval. Use the Chimera 09 grid and last living position convention. Reject incomplete histories, missing future observations and rosters with fewer than two active players. Report truncated round-end horizons separately. Early means 4–16 seconds and late means 18–30. Inspect sparse offsets, five active players, familiar versus shared map heads, and sensitivity to removing each repeated team. The decision rule remains unchanged. Tournament intervals are descriptive.

## Session log

- Locked eight series and both predictors before scoring. Acquisition and extraction use local outputs/chimera10 only.

