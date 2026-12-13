# Chimera 11 · Does the timing effect repeat?

## Protocol locked before scoring

Use the 2024 matches in [series.json](series.json), drawn from the eligible pool produced by [the previous selector](../chimera10/select_series.py). One two-map series each from eight other tournaments, selected for date, modest transfer size and availability. The 16 distinct replay sizes and hashes were screened against local raw files and parser metadata. Verify source hashes, scoreboard and round timing with the existing code. If any map cannot pass, exclude the whole series without replacement and report the reason. Preserve the original validation sets. This is a retrospective convenience sample of sweeps with repeated teams, including two MOUZ vs FaZe series. Keep it separate from Chimera 10.

Use the same forecast labels, history, equal event weights and Brier loss as [the original protocol](../chimera09/protocol.md). Lock all weights. The primary contrast is neural loss minus equal blend loss **excluding seconds 10 and 12**. A positive lower bound for the descriptive paired event bootstrap (20,000 draws, seed 913, percentile 95%) supports a broader advantage. Report all offsets, the two selected offsets, 4/14/24 seconds, and the paired difference in gains between the two selected offsets and the rest. Check leave-one-event-out ranges and a single series per team pairing.

One secondary candidate is fixed from Chimera 10 before seeing these scores. Use the linear model at seconds 10 and 12, the neural model elsewhere. Compare with both the incumbent and the equal blend on the full schedule. Require both lower bounds above zero before recommending a switch. Report the standalone linear comparison too. No calibration, training, selection of new offsets or pooling with the discovery sample. All intervals are descriptive because teams recur and windows overlap.

## Results · December 12, 2026

**The timing effect repeated.** At 10 and 12 seconds the blend improved Brier by 0.008669 across 1,276 forecasts. On the other 7,548 forecasts it averaged 0.000475 worse. The primary gain interval [−0.001249, +0.000347] includes zero. There is no clear broader advantage. The gain at the two selected offsets exceeded the gain elsewhere in all eight events, with a mean difference of +0.009144 [0.003788, 0.014948].

| Predictor | Full-schedule Brier ↓ | Gain over neural |
| --- | ---: | ---: |
| Neural | 0.158774 | — |
| Linear | 0.159212 | −0.000438 |
| Equal blend | 0.157925 | +0.000849 |
| Linear at 10 and 12 seconds, neural elsewhere | **0.156905** | **+0.001869** |

The fixed timing rule beat each comparator in seven of eight events. Its gain over neural was 1.18% relative, with an absolute interval of [0.000540, 0.003274]. Over the blend the gain was +0.001019 [0.000023, 0.002108]. Both lower bounds passed the planned criterion, narrowly against the blend. Dropping either MOUZ–FaZe series retained both positive point estimates. At 4/14/24 seconds the timing rule equals the neural model by construction. The blend gained 0.000475 there, with an interval spanning zero.

Use [the timing rule](clock_rule.py) as the next offline research candidate. It was specified in commit e774c9a before scoring. This historical comparison spans six team names, four also present in Chimera 10. All series were sweeps. A separate test on newer, longer series with more distinct teams would show whether the narrow advantage persists. Avoid treating overlapping forecasts as independent experiments.

[Paired estimates](contrasts.json) · [Per-event losses](events.csv) · [Original blend diagnostics](metrics.json) · [Map audit](audit.json) · [Dense replay check](replay.json)

## Verification and reproduction

All 16 files passed SHA-256 and scoreboard checks after retrying interrupted downloads. A same-named older verification module initially interrupted the pipeline after scoring. The corrected run invokes the verifier by file path and reproduced the original metrics byte for byte. No series were excluded. Across 320 rounds, 52 forecasts had truncated horizons. We skipped 52 slots after round end, 56 with too few active players, and 28 with missing history or future observations on Vertigo. A separate full-tick reconstruction confirmed all 8,824 sampled labels. Using the last living native tick instead of the 2 Hz grid changed eight labels.

From the repository root in the [Chimera 10 environment](../chimera10/README.md), run the following. The first command downloads 5.05 GB of public demos. The second rebuilds all results locally.

    python studies/chimera11/study.py fetch
    OPENBLAS_NUM_THREADS=1 python studies/chimera11/study.py
    python -m pytest -q studies/chimera10 studies/chimera11

For offline inference import predict from clock_rule.py and pass history, side, seconds and map_name using the [Chimera 09 input format](../chimera09/portable_readme.md). The standalone function reproduced the timing rule score on all 8,824 windows.
