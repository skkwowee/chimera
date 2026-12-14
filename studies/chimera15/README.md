# Chimera 15 · Forecasting changes in advantage

## Overnight development protocol

The first target is a change in the difference between surviving player counts over five seconds, conditional on the round continuing. Equal losses on both sides count as stable. Compare against the frozen Chimera 14 pool18 endpoint model after normalizing its three continuing outcomes. This is distinct from predicting which side benefits given a change. Retain the five-outcome, direction and win comparisons when testing joint models. Use spectator observations through the forecast tick only. Association does not establish causality.

Reuse the eight Chimera 14 development folds and exclude training series involving either evaluated team via unseen14.partition. Preserve the earlier validation partitions and leave the completed confirmation cohort closed. All overnight results are exploratory. Average observations within rounds and rounds within series, then weight the 16 series equally. Rank by Brier loss and track weighted average precision, precision and recall above 0.5. Compare recall at comparable precision before claiming a better detector. Report paired series sensitivity and distinguish probability calibration from discrimination.

## First comparisons

Run from the repository root with the existing Python environment and Chimera 14 development feature caches and unseen18 predictions. Create outputs/chimera15 first. Run studies/chimera15/check15.py for ordering, masking and history checks. Run swing15.py and sequence15.py from the same study directory using repository-root working directory. Outputs are local prediction arrays and aggregate swing.csv and sequence.csv under outputs/chimera15.

* swing15.py fits direct binary trees on seven feature sets with three leaf limits and four checkpoints. It evaluates each alone and averaged with pool18.
* sequence15.py uses a shared GRU per player with optional cross-player attention, then pools by team. Compare one, five and seventeen input frames, three seeds, six checkpoints and different round weights. Even one frame includes trailing summaries. Removing attention preserves interaction features from preprocessing.
* The team-excluded pool18 reference has Brier 0.134775, average precision 0.602538, precision 66.65% and recall 39.95%. Its mean forecast is 22.01% against 24.58% observed. Check whether improving calibration alone explains apparent gains.
