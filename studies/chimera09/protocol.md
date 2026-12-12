# Chimera 09 · Candidate for the next tournament

The incumbent is the average of 15 motion networks. The challenger averages the incumbent's probability with the map-interaction ridge logistic estimate at penalty .01. The functions and coefficients are fixed before acquisition of new data. No fresh performance claim is attached to the challenger.

Use the standalone predictor input format with the NumPy code in this directory.

```python
from challenger import compare
incumbent, candidate = compare(history, side, seconds, map_name)
```

Evaluate on complete series from additional tournaments that have no overlap with the training or development events or with the 23-series replication. Record tournament names, series IDs, demo hashes, eligibility and exclusions before scoring. Maintain the preserved historical validation partitions. Use spectator data through the forecast tick only, the 2 Hz sampling convention and identical forecast-time rosters. Record missing or truncated horizons separately. No model updates or calibration on the evaluation data.

The primary metric is incumbent minus candidate Brier, averaged over windows within each series, then series within each tournament and finally tournaments equally. Compare the exact frozen probabilities without tuning the mixing weight. Report all tournament effects. For several independent tournaments, obtain a descriptive 95% interval by paired tournament resampling (20,000 draws, seed 913). A single tournament cannot establish tournament-level transfer. Require a positive lower bound and a positive point estimate under sparse sampling before promotion. Keep results preliminary with too few events to interpret between-event variation.

Report diagnostic results on familiar and unfamiliar maps, early and late windows, complete living rosters, and the sparse offsets 4/14/24 seconds. Account for repeated teams and state that serially overlapping windows are dependent. Do not pool the previous 23-series replication with new test results.
