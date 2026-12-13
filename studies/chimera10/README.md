# Chimera 10 · Independent replay comparison

**The equal blend is the leading candidate for offline replay research.** It improved Brier by 0.001127 (0.71%) and beat the neural model in seven of eight series. Both prespecified checks passed. The gain depends heavily on forecast timing, and each tournament contributed just one series. Keep the blend fixed for a broader replication with more distinct teams.

| Frozen predictor | Mean Brier ↓ |
| --- | ---: |
| Neural ensemble | 0.159807 |
| Linear model | 0.159388 |
| Equal probability blend | **0.158680** |

The [primary results](metrics.json) and [sensitivity checks](sensitivity.json) use equal tournament weights. The linear model alone is a follow-up diagnostic. No historical validation data entered this comparison.

## Design

Follow [the locked comparison](../chimera09/protocol.md) at 8222e9d. No training or recalibration. The convenience sample in series.json covers eight distinct 2025–26 tournaments, one complete series apiece, 19 maps. We selected by availability, date, download size and team variety before scoring. This is a retrospective test, with repeated teams and a repeated pairing. It cannot estimate performance on entirely new teams or all matches at each event.

The selection script checks series membership, prior events, file ownership, map counts against the series score, byte totals and prior study hashes. A separate local check found zero matching sizes among raw demos under data and zero matching hashes in the parser metadata there. The two reserved historical partitions and the earlier replication stay untouched. The source is the public skkwowee/chimera-cs2 dataset at the revision recorded in series.json.

Verify all files against SHA-256 and CS2 header before use. Exclude and document whole series with missing or invalid maps, without substitution. Require sequential completed rounds and a matching freeze interval. Use the Chimera 09 grid and last living position convention. Reject incomplete histories, missing future observations and rosters with fewer than two active players. Report truncated round-end horizons separately. Early means 4–16 seconds and late means 18–30. Inspect sparse offsets, five active players, familiar versus shared map heads, and sensitivity to removing each repeated team. The decision rule remains unchanged. Tournament intervals are descriptive.

## Session log

- Locked eight series and both predictors before scoring. Acquisition and extraction use local outputs/chimera10 only.

## Replay

From the repository root with Python 3.12.3, demoparser2 0.41.4, NumPy 2.4.4 and pandas 3.0.1, run the following. The acquisition script retrieves approximately 11 GB. The checked-in series file is sufficient. Rebuilding the selection with select_series.py also requires the original local study manifests.

    mkdir -p outputs/chimera10
    python -m pytest -q studies/chimera10/test_protocol.py
    python studies/chimera10/acquire.py
    python studies/chimera10/extract.py
    python studies/chimera10/evaluate.py

For a complete offline check after acquisition, run the following in Ubuntu. It rebuilds all outputs in a temporary directory, verifies probabilities and compares six aggregate files against the repository. It uses a symbolic link to the cached demos.

    python studies/chimera10/reproduce.py

For concurrent acquisition, session.py waits for each file to appear, checks timing and round scores, then runs extraction and scoring once all files are present. A failed map stops the full comparison for review. Local logs are run.log, err.log, session.log and session.err. Generated outputs include audit.json, windows.csv, history.npy, predictions.csv and metrics.json. The gain is neural Brier minus blend Brier.

Some replays index end events one higher than start events. Match using ordered time intervals and require sequential numbering with a constant offset. Check that the final round is the first round with a winning score, accounting for halftime and overtime.

### Round audit before scoring

The first pass stopped on two resets. On 2389279 Mirage the scoreboard showed zero completed rounds at freeze ticks 2007 and 19002. On 2378459 Ancient it showed 12 at 98692 and 104569. In each case the later freeze corresponds to the replayed round. The extractor now uses the last freeze at each consecutive completed-round count, verifies its matching start and single end, then checks the winning score. This supersedes the constant end-counter assumption. Both maps passed with 19 and 42 rounds respectively. All 19 files passed SHA-256 and timing checks. No series excluded or replaced.

### First locked comparison · 15:04 Pacific

The blend improved Brier from 0.159807 to 0.158680 across eight equally weighted tournaments, winning seven. The mean gain was 0.001127 with a descriptive paired tournament bootstrap interval of [0.000443, 0.001914]. Sparse offsets improved by just 0.000136. Both numerical criteria passed. Evidence is preliminary because the sample has one series per event and repeated teams. Removing all Vitality series reduced the gain to 0.000380.

The benefit was concentrated at 4–16 seconds (+0.002323). At 18–30 seconds the average was slightly worse (−0.000089). No time-dependent adjustment was fitted. See [all effects and diagnostics](metrics.json) and [map-level counts](audit.json). Across 454 rounds, 12,599 forecasts included 34 truncated horizons. The extractor excluded 44 slots after round end, 45 with too few active teammates, 14 with incomplete histories and 10 with missing future data.

Run python studies/chimera10/verify.py after evaluation. Reversing roster order and changing batch size moved probabilities by at most 1.20e-7. A second calculation reproduced the event effects and bootstrap bounds to 1e-12 after saving probabilities with 17 significant digits. Default CSV rounding initially failed that precision check. The aggregate scores were unchanged.

### Raw replay and sensitivity audit · 15:24 Pacific

Run replay.py and sensitivity.py from the same directory as the earlier commands, using their studies/chimera10/ paths. The [raw replay audit](replay.json) used the same decoder and accepted window IDs, with a separate full-tick extraction and double-precision distance calculation. It confirmed all 12,599 labels and living histories. Using the last available living tick at 64 Hz changed five labels and retained a +0.001101 gain. Restricting to 11,391 windows with uninterrupted live tracks through five seconds gave +0.001100, positive in all eight events. This subset depends on future information and is diagnostic only.

The [sensitivity checks](sensitivity.json) show why the improvement remains preliminary. The full result stayed positive after dropping any single event. At most three events had mutually distinct teams. The two possible three-event groups yielded gains of +0.000374 and +0.000576. They overlap and do not constitute two independent replications.

The planned 4/14/24-second schedule won five of eight events, with a descriptive interval of [−0.000338, +0.000614]. Dropping one event could turn its gain negative. In an exploratory check, shifting that schedule two seconds later produced −0.000521. Four of the five possible schedules favored the blend. Offsets have different base rates and overlapping windows are dependent. Keep the full schedule for interpretation and avoid picking offsets from this comparison.

### Where the gain occurs · 15:44 Pacific

The exploratory [clock and side breakdown](timing.csv) helps explain why sparse schedules differed. The two largest gains occurred at seconds 10 and 12. Neither is in the planned sparse schedule. Together they gave +0.007216 across 1,812 windows, positive in seven events. The other 10,787 windows gave just +0.000101, positive in four events. We identified these seconds after seeing the results. Do not select a new schedule on that basis.

At second 10 the CT gain was +0.01493 and T gain was +0.00426. The average predicted probability exceeded observed expansion by 3.87 percentage points for the incumbent and 2.89 for the blend. Of the +0.009592 combined gain, +0.002111 came from reducing squared tournament mean errors and +0.007481 from reducing variance of the errors within tournaments. Mean error summarizes calibration in the aggregate only.

As a composition check, 254 rounds had both sides with five active players at every forecast and all horizons available. Across those same rounds the 10/12-second gain remained positive (+0.005715), while the other offsets averaged −0.000258. Selection uses future information. These results describe timing within this sample and do not establish a deployable rule.

Run python studies/chimera10/clock_effects.py to regenerate timing.csv. Each row weights tournaments equally. Error is probability minus outcome. The two gain components sum to the Brier gain within each row. The balanced rows use the 254 common rounds.

### How averaging helps · 16:04 Pacific

The [component audit](components.csv) recovered the frozen linear probability as twice the blend minus the neural probability. Average Brier was 0.159388 for the linear predictor, 0.159807 for the neural predictor and 0.158680 for the blend. The blend beat both individual predictors in five of eight tournaments. At seconds 10 and 12, the linear predictor alone was strongest. At all other offsets combined the blend narrowly beat the neural predictor and beat the linear predictor in every event.

For equal weights, the blend's Brier equals the average of the individual Brier scores minus one quarter of the squared probability gap. The +0.001127 gain over the neural predictor therefore splits into +0.000209 from half the linear predictor's advantage and +0.000918 from averaging. This arithmetic identity does not guarantee a gain over the better predictor.

Only 451 windows had both a gap of at least 10 percentage points and an offset of 10 or 12 seconds. Those windows contributed +0.000811, about 72% of the total gain. This concentration is exploratory. The windows overlap, and the thresholds and offsets were examined after scoring. No gating or weight changes were made.

Run python studies/chimera10/components.py to regenerate the table. The contribution column retains each window's original tournament weight. Other means weight each tournament equally within a subset. The four cross rows partition the sample by the two offsets (peak) versus all others and a gap of at least 10 points (large) versus smaller gaps.

### Final reproduction · 16:24 Pacific

The isolated rerun from all 19 cached demos reproduced audit.json, metrics.json, replay.json, sensitivity.json, timing.csv and components.csv byte for byte. All five protocol tests and lint passed. Both models and the protocol are unchanged from 8222e9d. The selected series and hashes are unchanged from 65468c8. The original preflight error was resolved before scoring, and no series were dropped.
