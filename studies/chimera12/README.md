# Chimera 12 · Reading a round from ten player histories

**The ten-player model forecasts near-term changes in team advantage better than the game-state control.** Across all 12,396 held-out forecasts, including round endings, its five-second loss fell 13.0%. Most of that improvement came from the current spatial layout. There is still no reliable improvement in eventual round-win prediction.

| Question | Evidence | Offline output |
| --- | --- | --- |
| Which side wins the round? | Game state remains the strongest reference | win |
| What will individual players do? | Relational histories beat logistic controls for five behaviors among continuing players | behavior |
| How does team-size balance change in five seconds? | 16 of 16 series improved over game state with round endings included | endpoint |
| What if the interval continues? | Conditional three-way model, with a separate eligibility rule | balance |

Read the [five-outcome results](endpoint/results.json), [behavior comparison](expanded/behavior.json), [win analysis](expanded/metrics.json) or [offline replay guide](#offline-replay-interface). The outcome studies are exploratory follow-ups to the frozen round-win experiment.

## Locked first experiment

Predict the probability of a T-side round win from recorded spectator state. A change in that probability describes how the forecast evolved. It does not identify the causal effect of the last action. Only one outcome is observed per round. These inputs include both teams' private state and are for retrospective analysis.

Reuse the 35 maps from Chimera 10 and 11. This is a new task on known replays, without a fresh external test. No earlier reserved validation matches. Use the eight folds in build.py, each holding two entire tournament series. Keep repeated unordered team pairings together. No player IDs or team names in model inputs. Teams and maps can recur across folds.

Start ten seconds after freeze end, repeat every five seconds through second 120 while both teams have a living player. Require complete eight-second histories at 2 Hz. Exclude no windows based on future actions or remaining duration for win prediction. Evaluate mean Brier within round, then within series, then equally over series. Compare paired effects by resampling the eight held-out folds (20,000 draws, seed 1212). These intervals are descriptive.

Compare a game-state network using time, map, score, economy, objective status, player counts, health and armor with a current ten-player snapshot, an eight-second recurrent history model and a multitask history model. Primary comparison is multitask history against game state. Compare against snapshot to isolate the incremental value of history. Three fixed seeds (12, 42, 112), eight epochs, no checkpoint selection. Report negative results. The multitask model has separate per-player targets for net displacement over 200 units, a heading change over 45 degrees, area change, crouching and walking in the next five seconds. Score those only where the player lives through a complete horizon and observations are available. Those targets and availability masks never enter the forecast inputs.

## Session log

Started December 13 at 07:54 Pacific. Local WSL and RTX 4090. The two source manifests are studies/chimera10/series.json and studies/chimera11/series.json. Run .venv/bin/python studies/chimera12/build.py from the repository root with the cached demos. Logs and derived data stay under outputs/chimera12. No raw replay or individual tracks in Git.

### Primary results

All 96 fits completed across 774 rounds and 12,396 windows. The state control achieved 0.156300 Brier. Snapshot scored 0.157510, history 0.156627 and multitask history 0.157448. Lower is better. The primary model lost to state by 0.001148, with a paired gain interval of [−0.004673, +0.001528]. These are round-win losses. Chimera 11 measured a different outcome.

All five auxiliary heads improved over a training-only constant rate on each of 16 series. For example, five-second displacement Brier fell from 0.24357 to 0.19441. These scores are conditional on a complete live horizon. They do not establish how well a model predicts outcomes for all players, nor whether behavior beats a stronger persistence baseline.

[Scores and intervals](metrics.json) · [Per-series results](series.csv) · [Coverage](audit.json)

Run train.py then score.py with the same Python interpreter as build.py. Local predictions are under outputs/chimera12. Each fit trains only on other folds, then computes predictions on that fold. Feature inputs include absolute XYZ, orientation, walking, crouch fraction, airborne status, health, armor, economy, time, side, score and objective status. Height on Vertigo is recentered by a fixed 11,700 units. Cross-player attention operates on recurrent player embeddings. This is spectator analysis without explicit map geometry or observed intent.

### Follow-up plan

Add the 50 locally cached training replays in extra.json, previously used for development in Chimera 07. Each is present in both historical training partitions. Two other training files were unavailable locally. Extra maps supply training rows only. Exclude any matching unordered team pairing from training within each fold. Keep the original test windows. Compare expanded state, history, and explicit 3D player relationships. Follow-up comparisons on these folds are exploratory.

### Expanded experiment

Run extra.py (requires the matching public dataset blobs in the local Hugging Face cache), then expand.py. The expansion uses 120 fits. Each training fold filters every map with the held-out unordered team pairing, including reversed names. The relational variant provides each player with counts, closest and average 3D distances, and relative centroid coordinates for teammates and the opposing team separately. All distances are straight-line and ignore occlusion. The static relational control receives the same behavior supervision and only the current frame. Use CHIMERA_DEADLINE as a Unix timestamp to bound training. For changed specifications use a separate output folder because existing fit files are reused.


The [training audit](extra_audit.json) accepted 48 extra maps with 1,037 rounds. Two Spirit–G2 Ancient segments lacked a complete scoreboard and were excluded. This gives 1,811 rounds in 61 series before per-fold filtering. The first expansion run logged a PyTorch warning about read-only indices. Those tensors are used only for indexing. The script now copies indices explicitly.

### Expanded comparison and behavior audit · 08:14 Pacific

All 120 additional fits completed. The expanded state control reached 0.153349 Brier on the same 16 held-out series. The relational history model scored 0.154280, worse by 0.000931. Its gain over the static relational model was +0.000929 with a descriptive interval spanning zero. Keep the state control as the reference for predicting who wins. [Expanded results](expanded/metrics.json) and [series scores](expanded/series.csv).

The recurrent relational model predicted all five individual behaviors better than a stronger logistic baseline that knows map, elapsed time, side, living counts, posture and recent motion over 0.5, 2 and 5 seconds. Each forecast uses the current and previous observations only. As before, eligibility for these labels depends on future observation and survival. The two approaches use the same training and evaluation partitions.

| Five-second outcome | Logistic Brier | Relational Brier | Series improved |
| --- | ---: | ---: | ---: |
| Move over 200 units | 0.19351 | 0.19056 | 14/16 |
| Turn over 45 degrees | 0.22275 | 0.21985 | 14/16 |
| Change area | 0.20109 | 0.19609 | 16/16 |
| Crouch | 0.20611 | 0.20230 | 15/16 |
| Walk | 0.16809 | 0.16083 | 16/16 |

All five paired descriptive intervals favored the recurrent model over logistic regression. [Behavior scores and intervals](expanded/behavior.json). Run behavior_audit.py with SciPy and OPENBLAS_NUM_THREADS=2 after expand.py. The logistic model uses a fixed squared coefficient penalty and no tuning. It lacks explicit spatial relationships, so this comparison captures several differences in the inputs and architecture.

Run verify_folds.py to check all 216 fits, including test row assignments, training label frequencies, disjoint pairs, score consistency and a second weighted Brier calculation. Expanded CSV probabilities now use 17 significant digits, resolving a 3.6e-11 rounding discrepancy without changing any aggregate scores.


### Five-second advantage updates · 08:32 Pacific

Run advantage.py after expand.py. It checks exact alignment of overlapping histories. Four gaps were skipped, leaving 11,618 adjacent forecast pairs. [Detailed results](expanded/advantage.json) use equal weighting over windows per round, rounds per series and series. An update gain compares the model at the beginning of the interval with the same model five seconds later, both scored against the final outcome. These paired windows must have observations at both times, which excludes rounds ending in that interval.

| Observed over five seconds | Pairs | Mean absolute relational shift | Relational update gain | State update gain |
| --- | ---: | ---: | ---: | ---: |
| All intervals | 11,618 | 6.68 pp | 0.014055 | 0.013533 |
| Same living rosters and objective status | 8,615 | 2.65 pp | 0.001234 | 0.000396 |
| Also unchanged health | 7,389 | 2.51 pp | 0.000850 | −0.000037 |
| Living roster changed | 2,749 | 17.12 pp | 0.052568 | 0.052949 |

With stable rosters and objective, the relational update improved on its own earlier forecast in 13 of 16 series, with a descriptive gain interval of [0.000577, 0.002067]. Comparing the two models at the same endpoint gave −0.000129 [−0.001726, 0.001463] for state loss minus relational loss. With unchanged health as well, the relational update interval crossed zero. Movement of the predicted probability is not itself evidence of better forecasts. The ten-bin weighted absolute calibration gaps were 2.62 percentage points for state and 2.35 for relational. These are retrospective summaries of overlapping intervals.

### Next observable advantage test

The separate next_balance.py experiment predicts whether T minus CT living player count will decrease, stay equal or increase over the following five seconds. This narrower target may reveal short-term predictive information hidden by noisy eventual wins. Evaluate held-out three-class summed Brier, any net swing versus no net swing, and conditional direction when a swing was observed. No win labels or future player counts enter the features. Use the same filtered expanded folds and three seeds. Only consecutive observed forecasts qualify, so this analysis excludes terminal intervals. It is exploratory. Model names follow expand.py, but the multi architecture here is trained solely on the three-class objective.


### Short-term balance results · 08:50 Pacific

The biggest observed gain is predicting **whether the team-size balance will change** over the next five seconds. The relational model reduced three-class summed Brier from 0.39175 to 0.33893 versus game state (13.5% relative), improving all 16 held-out series. [Scores and intervals](balance/results.json) and [subgroup audit](balance/audit.json).

| Forecast | Game state | Current 3D relationships | Recurrent 3D relationships |
| --- | ---: | ---: | ---: |
| Decrease, unchanged or increase | 0.39175 | 0.34096 | 0.33893 |
| Any net change | 0.18300 | 0.15135 | 0.15007 |
| Direction given a change | 0.22171 | 0.21263 | 0.21307 |

The relational network improved over the equivalent recurrent network without explicit relationships by 0.02165 on three-class Brier. Its gain over a current-frame relational model was only 0.00203 [−0.00030, +0.00445]. Most of the improvement is already available in the snapshot. The history advantage remains uncertain. These losses measure a different target from eventual round victory.

Of 11,618 observable intervals, 1,265 moved against T, 9,259 had no net change, and 1,094 favored T. Unchanged includes equal losses on both sides. Intervals ending the round or losing an entire side are excluded. The forecasts therefore describe intervals that continue and can be observed. They cannot estimate the unconditional probability of an advantage. Run balance_audit.py after next_balance.py to verify all 96 test assignments and reconstruct the targets by round and time. Independently weighted scores agreed within 1e-12.

### Offline replay interface

The twelve [refitted models](weights) were trained after evaluation using the combined pool of 1,811 rounds. No reported held-out scores were computed from these final weights. Run refit.py and refit_endpoint.py to generate local weights and check_refit.py to compare the packaged CPU model against the corresponding original GPU reference. On 64 recorded histories the largest difference was 0.00000141. These are equivalence checks only.

With studies/chimera12 on the Python path, use the following on recorded spectator histories.

    from offline import predict
    result = predict(history, seconds, map_names)

Use finite arrays shaped [N, 17, 10, 14], sampled every half second oldest first. Keep a consistent player order with five T players followed by five CT players. Channels follow FIELDS in build.py. Use raw positions and angles, original game-state values and 0/1 flags. Pass elapsed seconds from freeze end on the 10 to 120 second grid in steps of five, and lowercase map names without the de_ prefix from model.MAPS. Each side must have a living player.

- win gives T round-win probability from the state model.
- behavior gives five conditional probabilities per living player in order of displacement, turn, area change, crouch and walk. Dead slots are NaN.
- endpoint gives five probabilities in order of ongoing with T balance down, unchanged or up, then round concluded with CT or T winning. Use this when round continuation is unknown.
- balance gives conditional probabilities in order of decrease, unchanged and increase in T minus CT living counts.


### Proximity control · 09:09 Pacific

A [multinomial logistic control](balance/proximity.json) added current 3D distances within each team and between sides to game state. It uses minimum and mean separation and smooth summaries of nearby pairs at three scales. It had no movement history. Three-class summed Brier improved from 0.39392 for state-only logistic regression to 0.36004 with proximity. The recurrent relational model scored 0.33893, a further 5.86% reduction, and improved on this control in all 16 series.

Most of the gain concerns **whether** the balance shifts. Given that a shift occurred, the simple proximity model scored 0.21226 versus 0.21307 for recurrent relationships, a difference with an interval spanning zero. The richer model has not established which side benefits more accurately than this control. Run proximity.py with OPENBLAS_NUM_THREADS=2 and OMP_NUM_THREADS=2 to reproduce the comparison.

### Round-end sensitivity design

Run endpoint.py to recover five-second outcomes from the raw files, including intervals ending a round or leaving a side with no living players. Then run terminal.py using the original expanded folds and three seeds. For rounds still ongoing at five seconds use decrease, unchanged or increase in T minus CT living counts. If the round has ended, assign one of two separate outcomes according to the recorded winning side. Compare state, static relational and recurrent relational models by five-class summed Brier. Audit round-end probability separately. This is a distinct exploratory target. Keep its scores separate from the three-class experiment. No future endpoint or winner is a feature.

The first endpoint consistency check stopped before fitting because two extra training replays had more than five tracked entries on a side. Filtering to the five living players at freeze end, as in build.py, recovered the same living counts as every input window. All 11,618 overlapping labels agreed with the original experiment. The new target covers all 12,396 evaluation windows, including 342 CT and 274 T round conclusions.

### Round-end results · 09:26 Pacific

A reparse of all 83 maps reproduced the 29,258 endpoint rows byte for byte. The 72 additional fits used the same eight folds, with no missing evaluation windows. All row assignments, labels, probability sums and weighted loss calculations passed verify_terminal.py. [Aggregate results](endpoint/results.json) and [phase checks](endpoint/checks.json).

| Five-second forecast | State | Spatial snapshot | Spatial history |
| --- | ---: | ---: | ---: |
| Five outcomes, summed Brier | 0.444024 | 0.389012 | 0.386176 |
| Round ends, binary Brier | 0.050610 | 0.042901 | 0.043021 |

The five-outcome gain over state was 0.057849 [0.054712, 0.060999], positive in all 16 series. History added 0.002836 [0.000085, 0.005748] over a spatial snapshot, positive in 12 series. This smaller gain varied by phase. The snapshot was slightly stronger in the middle phase and on the binary round-end task. Neither the five-class loss nor the earlier three-class loss measures the effect of choosing a different action.

The initial endpoint CPU check differed from GPU reference by up to 0.000050. A double-precision CPU check and a GPU run with cuDNN TF32 disabled isolated reduced precision as the source. Refitting the final endpoint ensemble with that mode disabled brought the maximum discrepancy below 0.00000042 on 128 example histories. Evaluation models and metrics were unchanged.

### Reproduction order

The study used Python 3.12, NumPy, pandas, PyTorch, SciPy, demoparser2 and pytest. Use the repository root as working directory. Inference requires NumPy, pandas and PyTorch. Run the tests with python -m pytest -q studies/chimera12. For full research reproduction, obtain the two prior replay caches and the 48 accepted training maps and two screened exclusions listed in extra.json. SHA-256 checks precede extraction. Use a fresh outputs/chimera12 directory because completed fit files are reused. Run the scripts under studies/chimera12 in the order below.

1. build.py, extra.py, train.py, score.py, expand.py and verify_folds.py
2. behavior_audit.py and advantage.py
3. next_balance.py, balance_audit.py and proximity.py
4. endpoint.py, endpoint.py --audit, terminal.py and verify_terminal.py
5. refit.py and refit_endpoint.py for optional full-data weights under outputs/chimera12/refit

The final weights are for offline analysis on new replays. Reusing them on training replays cannot reproduce held-out performance. All reported comparisons use out-of-fold predictions. The 384 evaluation fits share 16 series. Repeated experiments on these series are not independent confirmations.

### Stability and connection to eventual wins · 09:43 Pacific

Run stability.py and link.py after terminal.py. These checks reuse held-out forecasts without retraining or selecting new model weights.

[Removing one team, map, fold or series](endpoint/stability.csv) from scoring never reversed the five-outcome improvement over game state. Across team omissions the gain ranged from 0.05623 to 0.05984. The smaller gain over a static snapshot also stayed positive in these checks. There was [only one group of four series](endpoint/disjoint.json) with eight distinct teams. On that subset the gain over state was 0.05875, but history trailed the snapshot by 0.00051. This tests the evaluation mix only. It does not hold those teams out of training altogether.

**Keep near-term and round-win predictions separate.** An [exploratory check](endpoint/link.json) tested a simple way of using the short-term forecast to update the game-state win probability. For each held-out window we subtracted the chance of a T-side balance decrease from the chance of an increase. We took the difference between this signal from spatial history and from game state. We then added 0.15 times the difference to the original state-only win forecast, clipping to [0, 1]. The illustrative factor is close to the observed 17-point mean forecast shift on roster changes. It is not an estimated causal effect.

This adjustment worsened round-win Brier by 0.000309 and improved only five of 16 series. Including the respective probabilities of a round ending in a T or CT victory worsened Brier by 0.000368. No correction is applied in the packaged predictor. Forecasting a balance change more accurately does not establish which move caused a win.
