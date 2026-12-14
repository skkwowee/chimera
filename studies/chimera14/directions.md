# Twenty research proposals for Chimera 14

These are development experiments. Only the first two have results here. The remaining proposals are hypotheses. Compare on identical folds and seeds, average by round and then series, and report eligible coverage. Keep future outcomes out of inputs.

## First checks

1. **Action onset.** Run onset14.py after behavior14.py and audit_actions14.py. Exclude players already walking or crouching at the observation tick for the corresponding action. Among eligible teammates with different future labels, the pass-six endpoint network picked the one who would start walking 68.55% of the time versus 59.61% for the snapshot probe. For crouching the rates were 61.47% and 51.50%. The network lowered Brier in all 16 series for both actions. The [results](development/onset.csv) cover 57,983 walking and 80,087 crouching observations. Only observable five-second survivors qualify. This comparison changes both the model and its inputs.
2. **Consistent forecasts.** Run reconcile_pool14.py on pass 12. Two estimates of conditional direction disagree on the favored side for 9.27% of 2,450 eligible windows. Reallocating the endpoint model's predicted swing mass using the dedicated direction model on every window [lowered endpoint Brier](development/reconcile.csv) from 0.338803 to 0.338370, improving 12 of 16 series. This leaves the other three probabilities and the dedicated direction forecast unchanged. The earlier [pass-six test](development/reconcile6.csv) found that full reallocation hurt on team-excluded folds. Check team generalization before adopting this change.

## Priority experiments

3. Predict change in team health advantage over five seconds, using only verified successors as auxiliary labels. Check unchanged-roster windows and missing successors.
4. Model availability separately from action conditional on availability. Distinguish terminal rounds from missing observations where possible.
5. Predict how many of two teammates move, then compare against the distribution implied by independent forecasts.
6. Encode short histories for persistent player pairs. Shuffle earlier partner assignments as a control.
7. Compare team connectivity over time using minimum spanning tree length and largest gap. Reset changes at roster transitions.
8. Measure overlap in teammates' relative distances to opposing players. Shuffle opponent assignments to break shared geometry while retaining individual distance distributions.

## Additional model variants

9. Mask absolute positions throughout some training windows to test dependence on map location.
10. Mirror player-relative lateral motion and turn signs together. Check sensitivity to asymmetric maps.
11. Compare causal dilated convolutions with the recurrent model at similar parameter counts.
12. Predict changes in spread from damped velocity projections. Compare with stationary projections.
13. Penalize reversed rankings among similar training states with opposite observed swings. Check probability calibration.
14. Learn soft movement roles inside each training fold, inspired by [Le et al.](https://proceedings.mlr.press/v70/le17a.html). Compare with shuffled role assignments.
15. Use changes in cross-fitted state win probability as auxiliary labels, inspired by [Xenopoulos et al.](https://arxiv.org/abs/2011.01324). Keep the entire teacher fit inside training folds.
16. Contrast changes in favorable minus unfavorable outcome probabilities over matched active and quiet intervals, adapting [Decroos et al.](https://arxiv.org/abs/1802.07127). Shifting horizons complicate interpretation.

## Robustness

17. Replay candidate ranking and calibration with each development fold omitted. Shared training data limit independence.
18. Exchange aligned histories across similar states from different rounds. Check transition discontinuities.
19. Match different rounds within a map and half to hold teams and sides fixed. Report coverage and ranking accuracy.
20. Compare forecast residuals when the highest-ranked versus another teammate starts an action. Match starting risk and actor counts. Neither matching nor model predictions establish causation.

Run player_pool14.py after behavior14.py and all pass-12 component fits to compare all nine neural heads and three task averages to the logistic probes. It checks their team predictions against cached development forecasts first. The tree components do not forecast player actions.
