# Chimera 10 · Independent replay comparison

Follow [the locked comparison](../chimera09/protocol.md) at 8222e9d. No training or recalibration. The convenience sample in series.json covers eight distinct 2025–26 tournaments, one complete series apiece, 19 maps. We selected by availability, date, download size and team variety before scoring. This is a retrospective test, with repeated teams and a repeated pairing. It cannot estimate performance on entirely new teams or all matches at each event.

The selection script checks series membership, prior events, file ownership, map counts against the series score, byte totals and prior study hashes. A separate local check found zero matching sizes among raw demos under data and zero matching hashes in the parser metadata there. The two reserved historical partitions and the earlier replication stay untouched. The source is the public skkwowee/chimera-cs2 dataset at the revision recorded in series.json.

Verify all files against SHA-256 and CS2 header before use. Exclude and document whole series with missing or invalid maps, without substitution. Require sequential completed rounds and a matching freeze interval. Use the Chimera 09 grid and last living position convention. Reject incomplete histories, missing future observations and rosters with fewer than two active players. Report truncated round-end horizons separately. Early means 4–16 seconds and late means 18–30. Inspect sparse offsets, five active players, familiar versus shared map heads, and sensitivity to removing each repeated team. The decision rule remains unchanged. Tournament intervals are descriptive.

## Session log

- Locked eight series and both predictors before scoring. Acquisition and extraction use local outputs/chimera10 only.


## Replay

From the repository root with Python, demoparser2 0.41.4, NumPy 2.4.4 and pandas 3.0.1, run the following. The acquisition script retrieves approximately 11 GB. The checked-in series file is sufficient. Rebuilding the selection with select_series.py also requires the original local study manifests.

    mkdir -p outputs/chimera10
    python -m pytest -q studies/chimera10/test_protocol.py
    python studies/chimera10/acquire.py
    python studies/chimera10/extract.py
    python studies/chimera10/evaluate.py

For concurrent acquisition, session.py waits for each file to appear, checks timing and round scores, then runs extraction and scoring once all files are present. A failed map stops the full comparison for review. Local logs are run.log, err.log, session.log and session.err. Generated outputs include audit.json, windows.csv, history.npy, predictions.csv and metrics.json. The gain is neural Brier minus blend Brier.

Some replays index end events one higher than start events. Match using ordered time intervals and require sequential numbering with a constant offset. Check that the final round is the first round with a winning score, accounting for halftime and overtime.

### Round audit before scoring

The first pass stopped on two resets. On 2389279 Mirage the scoreboard showed zero completed rounds at freeze ticks 2007 and 19002. On 2378459 Ancient it showed 12 at 98692 and 104569. In each case the later freeze corresponds to the replayed round. The extractor now uses the last freeze at each consecutive completed-round count, verifies its matching start and single end, then checks the winning score. This supersedes the constant end-counter assumption. Both maps passed with 19 and 42 rounds respectively. All 19 files passed SHA-256 and timing checks. No series excluded or replaced.
