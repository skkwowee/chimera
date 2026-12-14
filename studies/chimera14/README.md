# Chimera 14 · Extended forecast search

## Confirmation results · December 13, 2026

**Adopt Chimera 14 for all three offline probability forecasts under the prespecified rule.** The largest improvement was predicting which side gained a player advantage when the difference in surviving players changed over five seconds and the round continued. Accuracy rose from 60.37% to 68.44% across 1,069 eligible observations in 350 rounds. Identifying when a change would happen remains difficult.

| Forecast | Control Brier | Chimera 14 Brier | Relative reduction | Absolute gain and descriptive 95% interval | Accuracy, control → Chimera 14 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round winner | 0.138299 | 0.133373 | 3.56% | 0.004926 [0.003193, 0.006706] | 79.06% → 79.00% |
| Five outcomes at five seconds | 0.356894 | 0.335460 | 6.01% | 0.021434 [0.017359, 0.026083] | 73.77% → 75.27% |
| Direction given a change | 0.224160 | 0.201814 | 9.97% | 0.022346 [0.016147, 0.027318] | 60.37% → 68.44% |

The [summary](confirmation/summary.csv) weights series equally and rounds equally within each series. Lower Brier and log loss are better. Both fell on every task, though round winner accuracy dipped 0.06 percentage points. The five outcomes are a continuing round with advantage moving either way or holding steady, or a round ending in a win for either side.

**What the direction result leaves out.** In 5,189 observations where play continued, the five-outcome model assigned a conditional probability above 50% to a change with 62.28% precision and 41.86% recall. The control achieved 61.59% and 42.69%. The candidate still missed most changes. On the separate direction task, its mean probability of a T-favorable change was 43.78% against 47.65% observed. See [threshold diagnostics](confirmation/reliability.csv) and [probability bins](confirmation/bins.csv).

**Robustness and limits.** Brier improved in [all six series](confirmation/series.csv) on every task. Removing any one series or [all series involving any one team](confirmation/omit_team.csv) left positive mean gains. The smallest gains after omitting a team were 0.004295 for win, 0.019493 for the five outcomes and 0.018712 for direction. Only six historical events contribute to the intervals. Teams recur, observations overlap and the three comparisons have no multiplicity adjustment. The forecasts use spectator information about all ten players. They cannot establish that a particular movement caused a change or what a player knew.

**Provenance.** The [model and control lock](final_lock.json) was pushed at commit fabf72e before the [single scoring run](confirmation/run.json). All 17 maps, 354 rounds and 5,465 observations were retained. Controls used Chimera 12 for round win and Chimera 13 for the five-second forecasts. Candidates and refitted controls trained on 24,466 observations across 70 maps after excluding confirmation pairings. No post-confirmation tuning took place. The development results below document selection and exploratory analyses. Only the tables above and linked confirmation files report the independent comparison.

## Confirmation protocol · December 13, 2026

Use Chimera 12–13 as development data. Tests during selection reuse the existing eight grouped folds. Rank candidates by equal-series Brier, with each round weighted equally within its series. Track separate winners for round win, the five-outcome five-second forecast, and T-favorable direction conditional on an ongoing round with a net change in team size. A direction probability conditions on the outcome being down or up. It does not estimate how likely a change is. Use only recorded spectator inputs available by the observation tick. No player identity, team identity, future observations or label availability as input.

The [locked confirmation cohort](confirmation.json) has 17 maps in six complete series, one per additional tournament. Drawn before model selection from the Chimera 10 eligible pool by availability and event coverage. No series, event or hash overlaps the development manifests. The sample is historical and teams recur. Exclude an entire series if a map fails provenance or completeness checks, record reasons, and do not substitute based on scores. Use no confirmation labels, predictions or performance summaries for model selection. Extraction integrity checks are allowed. Preserve earlier validation partitions.

Before scoring, commit the selected specifications and full scoring script. For final fitting drop all development series with any of the six confirmation team pairings, including reversed names. Refit controls identically on that reduced training pool. Compare against the Chimera 12 state network for round win and the Chimera 13 navigable-distance network for the five-outcome and conditional-direction tasks. Also report the unchanged published checkpoints separately if useful, since their training included some pairings. For the main comparison, require a positive lower bound for the paired series gain to recommend a replacement. Use 20,000 paired tournament bootstrap draws, seed 1414 and a descriptive 95% percentile interval. Disclose the small sample, repeated teams, multiple objectives and any failures. No post-test tuning. Scores from different targets are not directly comparable. Observational forecasts do not establish causal effects.

## Development search

Use the Chimera 12 and 13 derived caches with the repository Python environment. Install scikit-learn 1.8.0, threadpoolctl 3.6.0 and joblib 1.5.3 in outputs/chimera14/deps (isolated from the project environment). Run scripts from the repository root.

- features14.py builds development matrices from current state, time, economy, current route distances, posture and historical changes. The objective duration feature observes only the eight-second input history. The phase block uses round number modulo 12, which conflates overtime and regulation.
- search14.py compares 180 settings across boosted trees with 4, 7 or 15 leaves, five groups of features, three targets and four iteration counts. Direct directional classifiers train on eligible examples only and still score every row.
- joint14.py combines shared player recurrence, attention, mean and maximum team pooling, a residual game-state prediction, a five-class endpoint, individual behavior and optional directional supervision. Five variants, three seeds and eight folds give 120 fits evaluated at four epochs. The snapshot version drops player history and velocity but retains the common phase block, including recent objective duration. The weighted version emphasizes shorter rounds using training-only row weights.
- rank14.py aggregates fully predicted folds only. Reference uses the archived held-out Chimera 12 state probabilities and Chimera 13 route endpoint probabilities. These are development scores. Candidate selection is optimistic on this pool.
- acquire_holdout.py uses the frozen series manifest and resumed hash-verified downloads. All confirmation files remain separate under outputs/chimera14/confirmation.

Use a fresh results directory for changed specifications. The workers resume existing fit files. No raw replay or individual-level predictions are committed.

### First development pass

[All first-pass scores](development/round1.csv) cover 180 tree settings and 20 three-seed neural checkpoints on the same eight folds. Lower Brier is better.

| Forecast | Reference | Best development score | Candidate |
|---|---:|---:|---|
| Round win | 0.153349 | 0.150784 | Snapshot, epoch 3 |
| Five-second outcome | 0.364079 | 0.355753 | Round-weighted recurrent, epoch 16 |
| Direction given a swing | 0.213477 | 0.209697 | Direction-supervised recurrent, epoch 10 |

The best snapshot scored 0.365157 on the five-second outcome. Adding recurrence with the same unweighted objective reached 0.358109. For eventual wins, training the snapshot longer hurt performance at every later checkpoint. These comparisons motivate separate stopping times and do not isolate the causal value of movement.

Run tune14.py after the first pass to vary the influence of short rounds, round-win loss and direction supervision. The seven recipes include two snapshot variants and five recurrent variants. Run rank14.py again to include completed seeds. Compare full three-seed averages for selection.

### Combining forecasts

Run blend14.py --first after creating the first-pass prediction caches. For each task it keeps the best checkpoint of each complete three-seed recipe and the three highest-ranked tree configurations. It averages probabilities in pairs with weights 25%, 50% and 75%. Direction is conditioned within each model before averaging. Omit --first to use the current development.csv.

All three [first-pass mixture searches](development/blends1.csv) favored equal weights. The snapshot plus all-feature tree (7 leaves, 50 iterations) reached 0.149954 for wins. The round-weighted recurrent model plus all-feature tree (7 leaves, 180 iterations) reached 0.350713 for five-second outcomes. Direction supervision plus the motion tree (15 leaves, 100 iterations) reached 0.206757 for conditional direction. These are exploratory estimates selected from 84 mixtures per task on the development folds.

### Confirmation preparation

Run acquire_holdout.py then prepare14.py. Preparation rechecks replay digests and scoreboard continuity, requires coverage of every round, checks endpoint counts against observed histories and verifies navigation hashes against Chimera 13. Integrity checks passed for all 17 maps with 354 rounds and 5,465 windows. The six team-pair exclusions leave 70 development maps and 24,466 training windows for refitting. No confirmation scores were computed during preparation.

### Second development pass and group dynamics

All 168 tuning fits finished. The [second pass](development/round2.csv) improved individual round-win and conditional-direction forecasts. The best [two-model combinations](development/blends2.csv) reached 0.149631 for round win (75% snapFull epoch 2 and 25% space tree with 7 leaves at 100 iterations) and 0.206050 for conditional direction (equal parts snapHalf epoch 22 and motion tree with 15 leaves at 100 iterations). The leading five-second forecast stayed at 0.350713. The two new leading mixtures both used a snapshot network. This limits what these scores tell us about how much history matters.

To investigate group movement, run social14.py and group_trees14.py before rank14.py and blend14.py. For each player and each frame, social14.py summarizes nearby teammates and opponents separately using exponentially decreasing weights with 3D distance. It tracks speed, separation changes, movement and heading agreement, health changes and posture. These statistics omit occlusion. The recurrent tests include a single frame, five frames, all 17 frames, extra direction supervision and removal of the auxiliary behavior loss. Even a single frame contains velocity and health changes from the preceding sample. Run check_social14.py to test temporal ordering, inactive-player masking and within-team permutation symmetry.

The tree sweep pools the group features over active players using team means, differences and maxima. It tests the current summaries, trailing five-frame means and eight-second changes together. A W suffix means inverse round length weights computed from the number of sampled windows in each training round and normalized over eligible training rows. No round length enters prediction.

### Probability calibration and longer context

Run calibrate14.py --round 2 to reproduce the [pooling grid](development/calibration2.csv) and [selected recipes](development/pool2.json). Omit the argument for the latest development rankings. Keep one epoch per neural recipe and one tree per feature set. Average the leading 1, 3 or 5 neural recipes and the leading 1 or 3 trees separately. Combine with a neural share of 25%, 50% or 75%, raise probabilities to a common power from 0.8 to 1.3 in steps of 0.1 and renormalize.

| Forecast | Best grid Brier | Same mixture without scaling | Omit one fold from grid choice |
|---|---:|---:|---:|
| Round win | 0.149610 | 0.149610 | 0.150368 |
| Five-second outcome | 0.350300 | 0.350713 | 0.350487 |
| Conditional direction | 0.205260 | 0.206323 | 0.205975 |

The last column scores each omitted fold with grid settings chosen from the other seven. The component ranking still uses all development folds. This sensitivity check cannot independently validate the selected models. The win gain over the previous pair is small relative to this variation.

Run history14.py to add context from earlier observations of the same round to the group network. It tracks objective duration, the timing and magnitude of changes in team size and health, and cumulative 3D movement per side. It starts with the earliest observed history, skips overlapping intervals and resets at missing intervals or round boundaries. Event ages default to elapsed observation time when no event was seen. The duration estimate has half-second resolution. Run check_history14.py to verify that future rows cannot change earlier features in the synthetic test, including gaps and reordered rows.

### Third development pass

The [third ranking](development/round3.csv) adds all 120 group-network fits and 180 tree settings, before introducing longer context. Run calibrate14.py --round 3 to reproduce the [grid](development/calibration3.csv) and [recipes](development/pool3.json). The selected development scores reached 0.149585 for round win, 0.347107 for five-second outcome and 0.203801 for conditional direction. The improvement in round-win prediction over the second grid was just 0.000026.

Run ablate14.py to reproduce [paired comparisons](development/ablation3.csv). Adding group features to the round-weighted recurrent model at epoch 16 lowered direction Brier by 0.003400 on average and improved 11 of 16 series. Adding the same group information to round-weighted trees with 7 leaves and 180 iterations improved 11 of 16 series by 0.003311 on average across all 16. The neural round-win difference was negligible. Auxiliary behavior supervision slightly improved five-second outcomes but slightly worsened direction at this checkpoint. These comparisons use the development folds and cannot establish causation.

Run history_trees14.py to compare accumulated context with and without the group summaries. The prior and priorW trees use the full group features, briefW uses the compact group features and basicW uses the original all-feature set. Each adds the same 16 accumulated context features from history14.py.

### Refit check

Run check_refit14.py to replay development fold zero with only training labels provided to refit14.predict. It fits both historical controls and three example mixtures spanning the original, group and longer-context networks. Across 1,180 development windows all three candidate probability arrays matched the cached mixtures exactly. The maximum absolute difference for the controls was below 0.00000008. This checks the refitting procedure independently of final model selection.

### Player activity and scoring checks

The activity14.py sweep adds per-player summaries over the last two and eight seconds. These measure movement speed, change in horizontal orientation, walking, crouching, airborne and stationary time, net displacement, path efficiency, and changes in health and route distances. The short histories at the beginning of the input use only available intervals. Path efficiency is approximate because the speed input is clipped. Run check_activity14.py for synthetic prefix, masking and distance checks.

The scoring function in report14.py consumes fixed forecasts and returns aggregate tables. It measures Brier, accuracy and log loss with the same round and series weighting. Only Brier determines the replacement decision. A positive gain means the candidate lowered Brier. The paired bootstrap samples entire series, one per event, with replacement. Leave-one-series and leave-one-team summaries check sensitivity to individual participants. The latter omit every series featuring the named team. These checks do not make recurring teams independent.

Run check_report14.py on development data to compare the scorer with the archived third-pass results and verify that identical predictions yield zero gain and no recommendation. Against the development references, the third-pass pools improved round wins on 12 of 16 series, five-second outcomes on 16 and conditional direction on 15. Direction was evaluated on 2,450 of 12,396 windows. Selection used these folds, so these counts describe development performance only.

### Fourth development pass

The [fourth ranking](development/round4.csv) includes the accumulated-context networks and trees, excluding the newer activity sweep. Run calibrate14.py --round 4 for the [grid](development/calibration4.csv) and [recipes](development/pool4.json). The largest improvement was in five-second outcomes, from 0.347107 to 0.340941. Three history networks together contributed half the probability and the priorW tree contributed the rest. Round win (0.149542) and conditional direction (0.203579) changed little. The added features include objective duration, so this gain cannot be attributed solely to movement.

### Activity trees and confirmation procedure

Run activity_trees14.py for the activity summary tree sweep. The activeW model adds per-team means, maxima and differences of mean player activity to priorW. The active model adds these summaries to compact. To separate objective timing from other longer context, clockW adds just duration, its square and its interaction with team-size difference to groupW. The paceW variant instead adds the remaining 13 accumulated features. All four retain the original short-window phase features.

Run confirm14.py check --pool studies/chimera14/development/pool4.json from the repository root to check a proposed specification and the metadata partition. This example does not select the final model. After the selection window closes, use freeze with the selected pool, commit and push final_lock.json, then run confirm14.py run. The lock records recipes, controls, source hashes and bootstrap settings. The runner requires a committed lock and unchanged sources. It creates a new private results directory, excludes matching pairs from training, stores forecasts locally before loading confirmation outcomes and writes aggregate tables. Only publish the aggregate CSVs and run metadata. The extended session freezes models from 22:30 Pacific on December 13 and stops training by 23:55 Pacific. A later independent reproduction requires a fresh output directory and a new CHIMERA_DEADLINE Unix timestamp.

### Conditioning player interactions on round context

Run condition14.py after the activity sweep. The condition variants use the round state to adjust the scale and offset of each player's recurrent features before cross-player attention. The pool variants also learn a normalized weight for each active player within a side. The maximum summary stays unchanged. Compare condition against activity, then pool against condition, at matching epochs and loss weights. These weights describe a prediction model and cannot establish individual contributions to a round result. The roster symmetry checks in check_social14.py cover all three architectures.

### Where earlier context helps

Run phase14.py for the [matched development comparisons](development/phase5.csv). With 7 leaves and 180 iterations, adding the longer objective clock to groupW lowered five-second Brier by 0.006071 across 16 series. Adding only the remaining accumulated features lowered it by 0.000031. The clock gain reached 0.035285 in the 1,162 windows where the objective had already been active for over eight seconds. Each subgroup reweights its eligible rounds within series, so its mean need not combine linearly with the others.

Per-player activity summaries had a smaller, separate effect. At epoch 12, activity improved on past by 0.001386 for the five-second outcome (12 of 16 series) and by 0.002119 for conditional direction (11 of 16). Round-win Brier worsened by 0.000135. These exploratory comparisons support testing changes to the short-horizon model without assuming they will help eventual round wins.

### Separating round endings from changes in team size

Run factor14.py with the activity inputs. The network estimates the probability the round ends in five seconds, the winner given an ending, a swing given continuation and its direction given a swing. It combines these into the same five mutually exclusive outcomes for training and scoring. The coherent variants also combine the immediate winner with the eventual winner given continuation to obtain a round-win estimate. This identity holds inside each coherent model. Selecting different mixtures for each task can break it. Run check_factor14.py for probability identities and finite gradients at extreme logits.

### Fifth development pass

The [fifth ranking](development/round5.csv) adds the activity networks and activity trees, before conditioning and factorization. Use calibrate14.py --round 5 to reproduce the [grid](development/calibration5.csv) and [chosen combinations](development/pool5.json). Run check_report14.py --round 5 to verify the scoring.

| Task | Reference Brier | Fifth pass | Series improved out of 16 |
|---|---:|---:|---:|
| Round win | 0.153349 | 0.149109 | 12 |
| Five-second outcome | 0.364079 | 0.340182 | 16 |
| Direction given a swing | 0.213477 | 0.202263 | 14 |

These rankings reuse the same development matches. The direction score covers 2,450 eligible windows. The other scores cover 12,396. The activityNow network uses one recurrent step but receives summaries of earlier behavior, so its performance cannot demonstrate that a snapshot alone suffices.

### Direct player behavior checks

Run behavior14.py to test how well the development inputs forecast each player's next five seconds. The study compares the training prevalence with three standardized logistic regressions on current player and game state, then personal activity, then additional group and round context. Each uses the same eight development splits. A player must remain alive and observable through the horizon for a label. Area changes also require known locations. This selection limits the results to observable survivors. These diagnostic models do not feed the main forecasts.

The labels cover displacement over 200 game units, absolute net horizontal turn over 45 degrees, change of named area, any crouching above the 0.5 threshold and any walking. Score eligible players equally within a window, windows equally within a round and rounds equally within a series. Run check_behavior14.py to test input separation and weighting with missing labels.

### Sixth development pass and direct behavior results

The [sixth ranking](development/round6.csv) adds the context-conditioned, learned pooling and factorized heads. Run calibrate14.py --round 6 to reproduce the [grid](development/calibration6.csv) and [selected combinations](development/pool6.json). The five-second score improved from 0.340182 to 0.339382 with poolShort and three trees. Round win and direction retained the fifth-pass combinations. None of the factorized heads entered these selections. The three tasks can therefore give mutually inconsistent estimates.

The [behavior probes](development/behavior.csv) used 90,042 eligible player observations across 774 development rounds. These are repeated measurements of players, conditional on remaining observable and alive. Each column reports Brier, with lower values indicating better forecasts.

| Five-second behavior | Training rate | Snapshot | Personal activity | With group and round context |
|---|---:|---:|---:|---:|
| Displacement | 0.2435 | 0.2323 | 0.1920 | 0.1884 |
| Turn | 0.2426 | 0.2363 | 0.2240 | 0.2192 |
| Area change | 0.2264 | 0.2184 | 0.2007 | 0.1984 |
| Crouch | 0.2370 | 0.2111 | 0.2049 | 0.2037 |
| Walk | 0.2212 | 0.1768 | 0.1659 | 0.1625 |

Personal activity improved every behavior on all 16 series. Group and round features added smaller gains in 15 or 16 series per behavior. These logistic models test what the inputs can predict. To inspect what the selected neural components actually learned, run audit_actions14.py. It refits their three seeds across eight development folds, verifies the main predictions against their original cache, and scores the auxiliary player predictions separately.

Run intent14.py to feed each side's mean and variance of predicted behavior into the team forecast. Only current active players contribute. The control removes the auxiliary supervision while keeping identical architecture. Without this supervision the intermediate values have no fixed behavioral meaning. Even with supervision, they cannot establish the player's intention or the causal effect of an action.

### Distinguishing teammates in the same situation

All 72 development refits of the sixth-pass neural components reproduced their original team forecasts within the audit tolerance. The [auxiliary Brier scores](development/audit_actions6.csv) measure behavior among players who remain observable and alive for five seconds. A separate [within-team comparison](development/within_team6.csv) asks whether the model can identify which teammate performs an action when only one of the two does. Run within_team14.py after audit_actions14.py.

| Behavior | Five-second network Brier | Correctly ranked teammate pairs |
|---|---:|---:|
| Displacement | 0.1869 | 74.5% |
| Turn | 0.2208 | 64.5% |
| Area change | 0.1960 | 67.7% |
| Crouch | 0.2032 | 68.6% |
| Walk | 0.1602 | 79.0% |

The table uses poolShort at epoch 12. Each comparison holds the observation time and side fixed. Ties receive half credit. Eligible pairs are averaged within each window, then windows within rounds and rounds within series. A model giving all teammates identical predictions would score 50%. All three neural components exceeded 50% for each behavior in every development series. The observations overlap and depend on continued survival. The results show player-specific predictive information but do not establish that predicting an action explains its effect on winning.

Run unseen14.py to stress-test the fixed sixth-pass combinations and historical controls on the same development folds. It drops training series containing either team name from any held series in that fold, leaving 9,730 to 21,038 training windows. Team names are proxies for rosters. The smaller training sets and repeated use of these development folds limit interpretation.

### Team exclusions and seventh pass

With all held team names removed from training, the [sixth-pass stress test](development/unseen6.csv) improved Brier relative to the equally restricted historical controls. See [training support by fold](development/support6.csv).

| Task | Control | Sixth pass | Series improved out of 16 |
|---|---:|---:|---:|
| Round win | 0.156910 | 0.152862 | 13 |
| Five-second outcome | 0.372974 | 0.349107 | 16 |
| Conditional direction | 0.221212 | 0.211312 | 15 |

Scores worsened for both sides of the comparison relative to ordinary development folds. Team exclusions also reduced training volume, so the change does not isolate familiarity with teams. These are still development results.

The [seventh ranking](development/round7.csv) adds five models with pooled behavior predictions. Run calibrate14.py --round 7 and check_report14.py --round 7 to verify the [grid](development/calibration7.csv) and [combinations](development/pool7.json). Win and direction selections stayed unchanged. Five-second Brier improved by only 0.000026 to 0.339356. The expanded mixture added an unsupervised behavior head. At epoch 12 the supervised intentPool model scored 0.346358 versus 0.346119 without behavior supervision. This comparison provides no clear evidence that explicitly feeding behavior predictions to the team forecast helps.

### Teammate ranking and movement synchrony

Run teammate14.py to add a pairwise logistic loss comparing players on the same side at the same time. It compares known positives against known negatives separately for each behavior, averaging over pairs within each window and behavior. Run check_teammate14.py to check gradient direction and exclusion of unlabeled players, unmatched teams and empty batches.

Run sync_trees14.py after activity_trees14.py to measure whether teammates change speed, orientation or posture at the same times. For players active now, compute pairwise temporal covariance, within-side dispersion, variability of team means and net changes over two and eight seconds. A lone player has zero pair covariance by convention. These summaries describe shared timing and cannot identify deliberate coordination.

### Reconciling direction and five-second predictions

Run reconcile14.py after unseen14.py to reproduce the [sixth-pass sensitivity analysis](development/reconcile6.csv). Keep the predicted probability of any swing fixed and change only the split between its two directions. Moving halfway toward the specialist's direction estimate lowered five-second Brier by 0.000494 on ordinary development folds and 0.000162 on folds excluding held team names. Using the specialist alone lowered Brier by 0.000613 on ordinary folds but raised it by 0.000142 with team exclusions. This analysis does not change the prediction pipeline.

Run branch_trees14.py after sync_trees14.py to fit four binary models for ending, winner given ending, swing given continuation and direction given swing. The branchW, branchClockW, branchPriorW and branchSyncW models use the same inputs as activeW, clockW, priorW and syncW respectively. Each model conditions training on eligible rows but predicts every held row. The four probabilities combine into one five-outcome forecast. Run check_branch14.py to test label eligibility, outcome order, normalization and independence from held labels.

### Eighth development pass and sensitivity to selection

The [eighth ranking](development/round8.csv) includes teammate ranking, synchrony and conditional trees. Run calibrate14.py --round 8 and check_report14.py --round 8 to reproduce the [grid](development/calibration8.csv) and [recipes](development/pool8.json). Run stability14.py --round 8 to [rerank and select mixtures separately](development/stability8.csv) after removing each development fold from the selection scores.

| Task | All folds used for selection | Omit each fold from selection | Historical reference |
|---|---:|---:|---:|
| Win | 0.149104 | 0.150530 | 0.153349 |
| Five-second outcome | 0.339328 | 0.340190 | 0.364079 |
| Conditional direction | 0.202263 | 0.203774 | 0.213477 |

The second column of scores averages predictions evaluated on the fold omitted from both component ranking and grid selection. The underlying training folds overlap, and architecture choices used development results. This diagnostic does not provide independent validation. Its changes are much larger than the apparent gains since the seventh pass. Ranking teammates slightly improved the individual poolShort network's five-second Brier from 0.345550 to 0.345424 at epoch 12. The best conditional tree scored 0.346857, behind the best direct tree at 0.345739.

### Interactions before recurrence

Run early14.py to allow each player to attend to all active players at every recorded time step before recurrent processing. This adds a learned interaction to the existing geometric summaries and keeps the final cross-player attention. The historical mask follows the roster at each sample, allowing players who later leave play to influence earlier observations. The short models process the last five frames and the full ones process all 17. Both retain past activity summaries.

### Movement and roster diagnostics

Run slices14.py to reproduce the [eighth-pass development slices](development/slices8.csv). In the 1,955 eligible direction windows where a majority of currently active players had moved more than 200 game units in net 3D displacement over eight seconds, the mixture lowered Brier by 0.013802 versus the historical control. In the remaining 495 it lowered Brier by just 0.000430 and improved only eight of 16 series. Direction gains were also smaller with all ten players still active (0.003375) than after a roster change in the preceding eight seconds (0.016298). These groups overlap. Each slice independently weights rounds and series. They describe differences in predictive performance and do not establish whether movement caused a change in advantage.

### Player forecasts at multiple horizons

Run horizon14.py to add six auxiliary training labels per active player. At one, two and five seconds the model predicts whether health declined and whether net displacement exceeded 40 game units per elapsed second. Movement requires the player to remain active. The label builder matches the next sampled window exactly five seconds later in the same round, verifies the overlapping player states and masks missing successors. This excludes some early endings even for the shorter targets. Only training indices enter the auxiliary loss. Run check_horizon14.py to verify the masks and agreement with 212,869 overlapping development movement labels at five seconds.

### Ninth development pass

The [ninth ranking](development/round9.csv) adds early cross-player attention and auxiliary player forecasts at three horizons. Run calibrate14.py --round 9 and check_report14.py --round 9 to reproduce the [grid](development/calibration9.csv) and [selected combinations](development/pool9.json). The earlyFull network joined the round-win mixture. Mean win Brier improved from 0.149104 to 0.149055, but the number of series outperforming the reference fell from 12 to 11. The gain is small relative to selection sensitivity. Both five-second choices stayed unchanged, and none of the new auxiliary horizon models entered a selected combination.

### Activity transitions during quieter play

Run rhythm14.py for neural models and rhythm_trees14.py after sync_trees14.py for trees. Each player receives the duration and switching rate of movement, turning, walking, crouching and airborne states. Duration is positive while the state is active and negative otherwise. The first sample has no earlier movement interval. Orientation dispersion and speed variability summarize the observed prefix. Each feature also has a version centered on current active teammates including the player. The trees can separately summarize players whose net 3D displacement is at most 200 units over eight seconds. Low displacement can also mean a player returned to the starting position. Run check_rhythm14.py for time ordering, roster permutations, threshold behavior and empty subgroups.

### Activity transitions and training losses

Run quiet14.py to reproduce the [movement comparisons](development/quiet10.csv) after the three-seed neural predictions and seven-leaf trees are ready. None of the six matched changes improved overall mean Brier on either five-second task. In the 495 lower-movement direction windows, adding transition summaries to activeW worsened Brier by 0.006201. Summarizing the quieter players separately recovered 0.003928, leaving the model behind the original activeW. Adding transitions to activityStrong worsened direction Brier by 0.002384 in this subset. The available results give little reason to favor these features for quieter play.

Run proper14.py to compare the original cross-entropy objective with an even mixture of cross-entropy and twice the corresponding Brier loss. Two variants also give each eligible round equal total weight in the training direction loss. The per-window weight is the reciprocal of the number of eligible direction windows in its round, normalized within each minibatch. This count is used only for loss weighting and never enters model inputs. Run check_proper14.py to check eligibility, weights, scoring conventions and gradients.

### Tenth pass and complementary mixtures

The [tenth ranking](development/round10.csv) includes activity transition features. Run calibrate14.py, stability14.py and diverse14.py each with --round 10 to compare the [standard grid](development/calibration10.csv) with [greedy selection](development/diverse10.csv). The greedy method adds one component at a time to minimize the Brier score of the running average. It can select the same component more than once. After combining, it chooses the probability scaling power on the selection folds. Run check_diverse14.py to compare the residual calculation to exhaustive single-step scoring.

| Forecast | Standard mixture | Greedy eight | Standard with fold omitted | Greedy eight with fold omitted |
|---|---:|---:|---:|---:|
| Round win | 0.149058 | 0.148799 | 0.150655 | 0.150932 |
| Five-second outcome | 0.339295 | 0.338353 | 0.340295 | 0.340170 |
| Conditional direction | 0.202263 | 0.201790 | 0.203774 | 0.205409 |

The [standard](development/pool10.json), [four-component](development/diverse10_4.json) and [eight-component](development/diverse10_8.json) recipes all use development folds. Greedy selection improved all three apparent scores, but only the five-second outcome retained a small advantage when omitting a fold from selection. The [fold comparisons](development/stability10.csv) still share underlying training data. They favor caution about the extra complexity.

### Player-relative coordinates

Run relative14.py to test whether the neural model benefits from removing absolute coordinates and explicit map indicators. The model receives horizontal displacement and relative team offsets in each player's orientation frame, with changes in orientation replacing absolute yaw. Route distances can still encode map-specific patterns. Run check_relative14.py for rotation, translation and prefix tests on the transformed tensors.

### Eleventh development pass

The [eleventh ranking](development/round11.csv) adds alternative loss functions and player-relative movement. Reproduce the [grid](development/calibration11.csv) and [selected recipes](development/pool11.json) with calibrate14.py --round 11 and check_report14.py --round 11. Player-relative inputs improved five-second Brier for the leading mixture from 0.339295 to 0.338828. The win and direction recipes stayed unchanged. None of the alternative losses entered the selected mixtures.

### How much do individual trajectories matter?

Run identity14.py, check_identity14.py and then score_identity14.py. These development controls use fixed architectures, seeds and stopping epochs for the three tasks. They share the original round context, including summaries of earlier play.

- The static control repeats current player features, removing velocity, recent activity and change features. It retains current geometry and posture.
- The average control gives every active player their side's mean feature vector at each frame. The player supervision remains in place, so individual prediction is harder.
- The shuffle control independently permutes earlier observations among currently active teammates. It preserves every frame's set of observations, each absence mask and the final player assignments. Activity summaries still contain some individual history. This test is skipped for the single-frame model.

Run maps14.py to compare activityNow and relativeNow at epoch 12 on development windows after excluding the entire evaluated map from each training fold. The comparison keeps the usual pairing and event exclusions. It measures the combined effect of removing map indicators and absolute coordinates and transforming orientation and motion. An unseen map indicator in the original model has no positive training examples. Navigation features still use map geometry in both models.

### Generalization across maps

Across [174 excluded-map fits](development/excluded_map.csv), player-relative inputs lowered five-second Brier from 0.352299 to 0.351776. Only eight of 16 development series improved. The direction of the gain differed by map, with one to eight series per map. This small mean difference does not demonstrate a consistent advantage on unseen maps.

Run coordinate14.py to separate the role of explicit map indicators from that of global coordinates. Compare noMapNow, noMapPool and noMapStrong to activityNow, rankPool and activityStrong, respectively. Compare localMapNow, localMapPool and localMapStrong to relativeNow, relativePool and relativeStrong. Each comparison uses the same training settings and changes only the eight map indicator columns. The route features still encode geometry.

Run local_trees14.py after activity_trees14.py for the corresponding tree experiments. The neutralW tree removes the explicit map indicators and absolute positions from activeW. The localW tree adds pooled player-relative turn, posture, motion and centroid features. The local variant uses a smaller feature set. Run check_local14.py to verify that local inputs with fixed route distances are invariant to coordinate translation, horizontal rotation, map indicator and within-side roster order.

### What individual player histories contribute

In [192 matched development refits](development/identity.csv), the intact five-second model scored 0.345424 Brier. Repeating the current player state scored 0.351733 and replacing individuals with side averages scored 0.352756. Intact inputs won 14 and 15 of 16 series respectively. These controls change several features together, including how much information is available for player-level supervision.

Shuffling earlier teammate assignments had a smaller effect overall (0.000490 gain for intact inputs, 9 of 16 series). In the exploratory subset of 4,735 windows with all ten players active, keeping assignments consistent helped in 14 of 16 series (0.003528 gain). Each shuffled observation still carries its own trailing summaries. On the 2,450 windows scored for conditional direction, shuffling slightly improved Brier by 0.000141. The evidence for individual histories is strongest for predicting what happens next. It does not establish that any movement caused an advantage.

### Beyond two-dimensional movement

Run check_dimensions14.py, dimensions14.py and score_dimensions14.py. These 240 development fits keep the architecture, supervision, three seeds and eight folds fixed within each task. The five-second model uses five input frames and epoch 12. The direction model uses 17 frames and epoch 8. All variants retain side, availability and shared round context including team resources and prior damage. All remove four shared features derived from three-dimensional travel.

Start with horizontal tracks, add height, then add orientation and posture, then individual health, armor and resources. The full variant also includes velocities, geometry, routes, interactions and trailing activity. Scores compare each step to the preceding step and to horizontal tracks with context. The order matters because these inputs overlap. These diagnostics stay outside model selection.

### Map indicators and coordinate frames

Run score_coordinate14.py after coordinate14.py and local_trees14.py. The [matched development comparisons](development/coordinate.csv) separate changes to the neural network's map inputs from changes to its coordinate frame. Across three architectures and both frames, removing explicit map indicators reduced mean five-second Brier by 0.000574 to 0.001735. Changing to player-relative coordinates had mixed effects. For the direction-focused model without indicators, that change improved five-second Brier by 0.001608 but worsened conditional direction Brier by 0.001312. Both models retain map-dependent route information. The tree comparisons also change the available position summaries.

The [twelfth ranking](development/round12.csv) contains 2,424 task and model combinations. Run rank14.py, calibrate14.py --round 12 and check_report14.py --round 12 to reproduce the [grid](development/calibration12.csv) and [mixtures](development/pool12.json). Run check_refit14.py --round 12 to replay the selected mixtures on development fold zero using only training labels.

| Development forecast | Control Brier | Mixture Brier | Series improved |
| --- | ---: | ---: | ---: |
| Round win | 0.153349 | 0.148862 | 11/16 |
| Five-second outcome | 0.364079 | 0.338803 | 16/16 |
| Conditional direction | 0.213477 | 0.202249 | 14/16 |

All three scores improved slightly from the previous pass. For conditional direction the gain over pass 11 was just 0.000014. Omitting each development fold from the calibration search raised pass 12 direction Brier to 0.202768, with component rankings still fixed. The development rankings reuse the same series and cannot establish a reliable difference between these mixtures.

See [twenty proposed experiments](directions.md) for the action-onset and forecast consistency results and follow-up designs. Replaying pass 12 on development fold zero reproduced all three candidate forecasts exactly on 1,180 windows.

### Comparing similar rounds with opposite swings

Run matched14.py after identity14.py and the pass-12 component fits. The [matched development comparison](development/matched.csv) checks whether a model ranks a favorable five-second swing above an unfavorable one in a different round of the same demo and regulation half. The objective flag and live counts on each side must match. Broad matches allow differences of 20 seconds, 100 health and 10,000 in equipment value per side. Tight matches halve all three limits. Within each setting, take the lowest summed normalized differences first without reusing a window. Ties in predictions earn half credit. Average pairs within each series, then weight the 16 series equally.

Of 2,246 eligible regulation windows, 434 formed broad matches and only 132 formed tight matches. Pass 12 ranked the favorable window higher 60.7% and 60.6% of the time respectively. Its architecture differs from the static control. The matched activityStrong model with intact histories scored 58.7% versus 59.5% with static player inputs on broad matches and 57.2% versus 55.5% on tight matches. This reversal and the sparse coverage give little evidence that individual trajectories consistently improve direction ranking under these controls. Outcomes determine pair eligibility, so this measures discrimination within a selected subset, not calibration or causal effects.

### Position in context

Run detour14.py after identity14.py. For each development window, compare the minimum opposing route distance with the minimum opposing straight-line distance. The two minima can involve different pairs. Use the Chimera 13 threshold of 500 game units of extra distance. Route estimates are approximate, capped at 4,500 units, and do not measure visibility.

[Matched comparisons](development/detour_matched.csv) use windows from the same demo, live counts on both sides, objective status, 20-second clock bin and straight-line distance bin. Keep groups with both detour categories, weight each group by its smaller category count and average series equally. With 50-unit bins, 3,076 windows qualify. A change in player-count balance with the round still underway five seconds later occurred in 25.0% of small-gap observations versus 8.5% of large-gap observations under this weighting. All 16 series showed this ordering at each of three bin widths. Other differences such as health, resources and map region remain uncontrolled.

[History versus static player inputs](development/detour.csv) uses all eligible windows, separately by gap. History lowered five-second outcome Brier by 0.011162 for small gaps and 0.004813 for large gaps. Direction gains were smaller and ordered differently. These absolute changes depend on baseline difficulty and do not identify causal effects.

Across the [240 nested input fits](development/dimensions.csv), the largest five-second gain came from adding velocities, route and spatial relations, social features and trailing summaries to the individual observations. Brier fell from 0.399416 to 0.345361, improving in 16 of 16 development series. Conditional direction went from 0.210082 to 0.205116, improving in 12 of 16 series. These features were added together. Their combined gain cannot be assigned to any single input.

Run check_binding14.py and binding14.py after local_trees14.py to compare how movement relates to starting geometry. The logistic models share round context, activity, social and route features, plus side means of the new features. For each player still active, measure displacement and walking and crouching fractions over two seconds. Relate them to route distances, proximity and bearings at the start of that interval. The aligned model averages the individual products, including displacement projected onto group bearings. The averaged control uses the expected products under all permutations of current teammates' movements. Only these added products change. Existing features still contain individual history. The tests verify slot symmetry, sensitivity to exchanging movements, equality for lone players and exclusion of inactive slots.

The [movement assignment comparison](development/binding.csv) showed little incremental gain. Matching movements to their starting geometry lowered five-second Brier by 0.000114 versus averaging assignments and improved 10 of 16 series. Direction improved by 0.000046 in 8 series. Round win worsened by 0.000145. These simple interaction summaries did not beat the selected mixtures.

### Where the remaining loss comes from

Run loss_parts14.py for the [pass-12 breakdown](development/loss_parts.csv). Across 12,396 development windows, summed five-class Brier was 0.471375 for training-fold class frequencies, 0.364079 for the route network and 0.338803 for the mixture. Project the five probability errors onto four orthogonal unit vectors. The squared components sum to the original score on every window. The contrasts compare continuing against terminal outcomes (0.027797), the two terminal winners (0.017267), a swing against unchanged balance among ongoing outcomes (0.189605), and the two swing directions (0.104134). This decomposition uses all windows. The components measure probability error along each contrast and do not estimate how much loss can be removed.

Separate binary diagnostics condition on the relevant outcomes. For the 11,780 windows that continue, call a swing when its probability conditional on continuing exceeds 0.5. Weighted swing recall rises from 33.9% for the route network to 43.4% for pass 12, with precision of 68.0% and 68.2%. Compute ratios from equal-series, equal-round weighted counts. Accuracy is 81.1% versus 75.4% for always predicting no swing. On the 2,450 actual swings, the separate direction model achieves 67.8% accuracy. These numbers are development estimates and the 0.5 cutoff is a diagnostic only.

### Relationships over time

Run edges14.py to reconstruct the 25 opposing player distances across the last five frames of each development window. The builder verifies the navigation file digests and reproduces the nearest opponent route feature for every active player in those frames. Keep the pair arrays local. Run check_edges14.py to verify that permuting teammate slots or changing inactive positions leaves the summaries intact, while exchanging earlier partner assignments changes the temporal features.

Run edge_trees14.py after local_trees14.py. Hold the seven-leaf neutralW tree, 180 iterations, round weights and folds fixed. Compare the original tree with three additions, using current survivors throughout the two seconds. The first measures overlap of teammates' distance profiles to opposing players and concentration of proximity on each side. The second adds changes and variation over time, including changes between persistent player pairs. The third computes the same temporal summaries with direct distances. The shared tree inputs already contain route summaries. Score both five-second Brier and binary swing Brier conditional on continuing. These experiments use development data only.

The [24 tree fits](development/edge_trials.csv) lowered conditional swing Brier from 0.135227 to 0.134433 with route histories, improving 12 of 16 development series. Current route geometry alone reached 0.134520. Direct-distance histories gave 0.135706. Most of the observed improvement was already present with current route geometry.

Run check_pairnet14.py, pairnet14.py and score_pairnet14.py after edges14.py. The new network applies a shared two-layer encoder to each ordered pair of active opponents. It sees five frames of route and direct distances, vertical offsets, motion relative to the pair, heading agreement and player attributes. Mean and maximum partner summaries enter each player's final recurrent step before team attention. The current-only control repeats the last pair observations while preserving the ordinary five-frame player inputs in both arms. Compare both with noMapPool, using three seeds across eight development folds. Epoch 12 is the primary comparison, with earlier checkpoints for sensitivity. This is a development diagnostic and does not enter the confirmation runner automatically.

### Player forecasts in pass 12

All 216 component refits in player_pool14.py finished and the three-seed team probabilities matched their development caches within tolerance. The [individual results](development/player_pool12.csv) compare the nine neural components and their three task averages to four logistic probes. Among pairs of observable teammates with different labels, the five-second network average ranked the positive player higher 74.9% of the time for movement, 68.0% for turning, 68.3% for changing area, 69.1% for crouching and 79.6% for walking. Its player Brier improved on the full logistic probe in 15 or 16 series per action. The direction networks performed worse than that probe on average for every player action. Forecasting individual actions and predicting the direction of a balance change reward different models.

### Pair encoders and swing supervision

The [48 pair-network refits](development/pairnet.csv) gave a five-second Brier of 0.343523 for current pair geometry versus 0.344850 for noMapPool at epoch 12, improving 11 of 16 series. Retaining persistent pair histories scored 0.344055 and beat the current-pair version on only five series. Both variants still use the same five frames for individual players. The current-pair network gained only 0.000114 on conditional swing Brier and lost 0.000553 on direction. Pair networks now participate in development ranking. The refit procedure reconstructs distances from the supplied rows, independently of the development cache.

Run check_occurrence14.py, occurrence14.py and score_occurrence14.py. Add a conditional cross-entropy term for swings in ongoing rounds with weight 0.5 to both pair variants. Compute log odds from the sum of the two swing probabilities relative to unchanged balance, excluding terminal and missing labels. A third trial adds direction supervision with weight 0.35 to the current-pair model. Compare all three against their original models at epoch 12. Use conditional swing Brier as the main diagnostic and report precision and recall at 0.5 alongside direction and five-second scores.

### Thirteenth development pass

The [72 additional fits](development/occurrence.csv) gave mixed results. Adding swing supervision to the sequence encoder lowered conditional swing Brier from 0.131687 to 0.131429 but lowered recall from 45.7% to 45.0% at the fixed cutoff. Adding both losses to the current-pair model lowered direction Brier from 0.208264 to 0.205275 while worsening swing Brier slightly. No new model beat the leading direction specialist.

Run rank14.py after the pair and occurrence sweeps to reproduce the [2,484 scores](development/round13.csv). Run calibrate14.py --round 13 for the [grid](development/calibration13.csv) and [selected mixtures](development/pool13.json), then check_report14.py --round 13 and loss_parts14.py --round 13 for the [breakdown](development/loss_parts13.csv). The five-second mixture now uses pairCurrent with three trees. Its Brier improved from 0.338803 to 0.338125, with a smaller gain when choosing calibration parameters without the evaluated fold (0.338768). Conditional swing recall reached 43.8% at 69.0% precision. Direction stayed at 0.202249. Round-win Brier worsened from 0.148862 to 0.148917, leaving the earlier win mixture competitive.

Run check_refit14.py --round 13 to verify development fold zero. Run unseen14.py --round 13 to exclude every training series involving either evaluated team, then reconcile14.py --round 13 to check the split of swing probability on both sets of forecasts. The unqualified commands still reproduce pass six.

### How well pass 13 transfers

The pass-13 refit reproduced all three candidate forecasts exactly on 1,180 windows from fold zero. The [team-excluded development test](development/unseen13.csv) retained [9,730 to 21,038 training windows per fold](development/support13.csv). Five-second Brier improved over the refitted control from 0.372974 to 0.347515 in aggregate, with gains in all 16 series. The specialist's conditional direction Brier improved from 0.221212 to 0.211354. Its accuracy was 65.6%. These forecasts still use development series that informed recipe selection.

The [reallocation check](development/reconcile13.csv) showed a reversal. Using the specialist for the entire split of swing probability lowered five-second Brier by 0.000458 on ordinary folds but raised it by 0.000323 when teams were excluded. Keep the original five-second probabilities intact for this comparison.

Run stability14.py --round 13 to omit each fold in turn from both model ranking and calibration. The [omitted-fold scores](development/stability13.csv) were 0.151004 for wins, 0.339495 for five-second outcomes and 0.204358 for direction. These estimate sensitivity to model selection. The training data used to create the cached forecasts overlap across folds.

### Relating teammates through a shared opponent

Run check_shared14.py and shared14.py after edges14.py. At each current opposing pair, the shared model combines its embedding with the other active teammates' average embedding for that same opponent. The unlinked control averages the other teammates' information over all active opponents. Both use learned pooling weights and the same number of parameters. A third variant adds the two conditional losses. Run score_occurrence14.py --shared to compare the models at epoch 12. The primary comparison is shared against unlinked on five-second Brier.

### Fourteenth development pass

The [72 shared-opponent fits](development/shared.csv) gave five-second Brier of 0.342855 for the aligned network and 0.342975 for the unlinked control. Only seven of 16 series improved. Both beat the earlier pairCurrent network on average, so the specific role of sharing information about the same opponent remains unclear.

Run rank14.py after shared14.py to reproduce the [2,520 scores](development/round14.csv). Run calibrate14.py --round 14 for the [grid](development/calibration14.csv) and [mixtures](development/pool14.json), then check_report14.py --round 14 and loss_parts14.py --round 14 for the [breakdown](development/loss_parts14.csv). The five-second mixture improved to 0.337824. Conditional swing Brier fell to 0.130653, with 44.1% recall and 68.9% precision at 0.5. The win mixture scored 0.148948 and the direction specialist remained unchanged.

### Local map shape

Run check_topology14.py and topology14.py after edges14.py. For each player's recent positions, describe nearby navigation-area centers within 250, 600 and 1,200 map units. The 24 features measure the number and fraction of nearby centers reachable within the same path budget, relative centroid offsets, vertical variation, horizontal spread along two principal axes and average excess route length. Mask inactive slots and positions at least 180 units from the nearest center. The features are invariant to horizontal rotation and translation. Center density depends on mesh resolution and does not directly measure available space or visibility.

Run score_occurrence14.py --topology. Compare shape against shapeZero at epoch 12 for the primary five-second test. Both share the expanded architecture and initialization, with the new features zeroed in the control. Also compare against the original shared networks with and without extra conditional losses.

### Fifteenth development pass

Across [72 local geometry fits](development/topology.csv), shape scored 0.343278 on five-second Brier against 0.343049 for shapeZero. Seven of 16 series improved. The three-scale summary provided no consistent gain. Run rank14.py after topology14.py for the [2,556 scores](development/round15.csv), then calibrate14.py --round 15 and check_report14.py --round 15 for the [grid](development/calibration15.csv) and [mixtures](development/pool15.json). The five-second mixture includes the zero control and reached 0.337722. Its small improvement over pass 14 reflects averaging additional models. None of the selected models uses the new map shape features.

### From individual player availability to team balance

Run check_roster14.py and roster14.py after edges14.py. For players currently active, use verified successor windows of the same round to label exits from play after 0.5, 1, 2, 3, 4 and 5 seconds. Missing successors have no auxiliary label. The regular win and endpoint losses still cover those windows. Successors are training targets only. During refitting the lookup includes only training rows. In a development check excluding fold zero, the 26,340 labeled windows all reproduced the observed direction of balance change, including unchanged rosters.

The auxiliary variant adds these six labels to the shared network at weight 0.5. The mixture variant also computes each side's distribution of lost players from the individual five-second predictions, assuming independent exits. It combines that distribution of balance changes with the direct conditional forecast at a 35% share. The predicted total probability of continuing is unchanged by this operation. The independence assumption may misrepresent correlated outcomes. The third variant adds swing and direction supervision. Run score_occurrence14.py --roster at epoch 12 to compare the mixture against auxiliary supervision alone, and both supervision settings against their shared-network controls.

### Sixteenth development pass

The [72 availability fits](development/roster.csv) show that linking predicted exits to team balance improved conditional direction Brier from 0.209234 to 0.206208 against auxiliary training alone at epoch 12, with gains in 13 of 16 series. The five-second score was worse than the original shared network. With both conditional losses, the strongest directional network reached 0.203729 at epoch 8.

Run rank14.py after roster14.py for the [2,592 scores](development/round16.csv), then calibrate14.py --round 16 and check_report14.py --round 16 to reproduce the [grid](development/calibration16.csv) and [mixtures](development/pool16.json). Run loss_parts14.py --round 16 for the [component scores](development/loss_parts16.csv). Direction Brier improved from 0.202249 to 0.201577, but direction accuracy stayed near 67.7%. Omitting each fold from mixture tuning with fixed rankings yielded 0.203113, so the apparent advantage over the previous recipe may be sensitive to selection.

### Timing and dependence on availability forecasts

Run check_hazard14.py, hazard14.py and score_occurrence14.py --hazard. Compare the new variants to rosterBoth at epoch 8 on conditional direction. All use the same six auxiliary labels and two conditional losses. The separate control omits the direct contribution of player exit probabilities to team predictions. The split variant uses them only to divide existing swing probability between directions. The hazard variant replaces six unconstrained probabilities with conditional interval hazards, accumulating them through time to make exit probabilities nondecreasing. It retains the original mixture of individual and team forecasts. The half-second intervals start with a logit offset of −5.0 and one-second intervals with −4.3, giving approximately proportional initial probabilities.

Run stability14.py --round 16 for the [complete reranking check](development/stability16.csv). With each fold omitted from both selection steps, direction Brier reached 0.204347, essentially tied with 0.204358 in pass 13. The five-second result improved from 0.339495 to 0.338357. Win Brier remained near 0.1510.

### Seventeenth pass and cross-pass selection

At epoch 8, [linking player exit predictions to balance](development/hazard.csv) lowered conditional direction Brier from 0.205622 to 0.203729 compared with the separate control, with gains in 13 of 16 series. It also raised five-second Brier by 0.000437. Restricting the link to direction alone scored 0.206106 for direction. Enforcing monotone cumulative probabilities scored 0.204125. Neither variant beat rosterBoth individually.

Run rank14.py after hazard14.py for the [2,628 scores](development/round17.csv), followed by calibrate14.py --round 17 and check_report14.py --round 17 for the [grid](development/calibration17.csv) and [mixtures](development/pool17.json). The direction mixture improved by 0.000048, too little to distinguish reliably on these reused series.

Run selection14.py to recompute [all 16 calibrated pass winners per task](development/round18.csv) from cached development forecasts. Copy round18.csv and pool18.json from outputs/chimera14 to studies/chimera14/development. Pass 18 compares existing combinations and keeps the lowest equal-series Brier for each task, using the earliest pass in a tie. The [combined candidate](development/pool18.json) uses pass 12 for wins, pass 15 for five-second outcomes and pass 17 for conditional direction. Check with check_report14.py --round 18 and loss_parts14.py --round 18. The [development breakdown](development/loss_parts18.csv) shows 43.9% swing recall at 68.7% precision and 67.9% direction accuracy on observed swings. Selection over many correlated candidates can exaggerate gains. These results do not replace independent confirmation.

### Sensitivity of the combined candidate

Replaying pass 18 on development fold zero reproduced all three candidate forecasts exactly across 1,180 windows. Run stability14.py --round 17 to repeat the [last complete reranking check](development/stability17.csv). With each fold omitted from ranking and mixture tuning, average direction Brier was 0.203861, compared with 0.201529 on the full selection data.

Run transfer14.py to compare passes 13 and 18 on the [same development subsets](development/transfer.csv). Five-second Brier fell by 0.000403 overall and by 0.001066 with all ten players active. Direction Brier fell by 0.000719, with a descriptive paired 95% series interval from −0.000360 to 0.001744. Omitting any one map from scoring preserved the sign of the gain on all three measures. These are evaluation subsets of existing forecasts. No training maps are removed in this check. Repeated selection on these series limits interpretation of the intervals.

### Reproduction archive

Run python studies/chimera14/bundle14.py from a Git checkout. It writes a local study ZIP under outputs/chimera14 named for the current commit. The archive includes Python sources, study guides, cohort and navigation manifests, development aggregates and any committed confirmation lock and aggregate tables. Its manifest lists the Git revision and SHA-256 digest of each payload file. The builder verifies each entry after compression and checks locked source digests when a lock exists. The source archive excludes replays, player histories, predicted probabilities per window, weights, dependency installations and Git history. Use a checkout of the recorded commit for commands that verify tracked files.

The local environment used Python 3.12.3, NumPy 2.4.4, pandas 3.0.1, PyTorch 2.11.0 with CUDA 13.0, SciPy 1.17.1, demoparser2 0.41.4, pytest 9.0.2 and the isolated dependencies listed under Development search. The [Chimera 12 reproduction order](../chimera12/README.md#reproduction-order) and [Chimera 13 navigation guide](../chimera13/README.md#reproduction) describe the separately required replay caches and map meshes. Use a fresh workspace to reproduce experiments. A bundle with locked set to false is a development snapshot only.

### Combined candidate on unfamiliar teams

Run unseen14.py --round 18, reconcile14.py --round 18 and transfer14.py --excluded. With all series involving the evaluated teams removed from training, [pass 18](development/unseen18.csv) improved on the refitted historical controls in 13 of 16 series for wins, all 16 for five-second outcomes and 15 for conditional direction. The corresponding mean Brier gains were 0.004270, 0.025815 and 0.011793. [Training coverage](development/support18.csv) matches pass 13.

The [direct comparison to pass 13](development/transfer_excluded.csv) showed a direction improvement of 0.001935 across 2,450 eligible windows, with a paired series interval of 0.000369 to 0.003613. In contrast, the five-second improvement of 0.000357 had an interval of −0.000231 to 0.001004. The full-roster subset showed almost no five-second difference. These intervals describe reused development series. The [probability reallocation check](development/reconcile18.csv) showed a gain of only 0.000013 under full reallocation with team exclusions. Retain separate task predictions in the combined candidate.

### Availability forecasts on unfamiliar maps

Run roster_maps14.py after edges14.py. Within each development fold, remove all training examples on the evaluated map, retaining the event and pairing exclusions. For each of 29 map and fold combinations and three seeds, compare rosterBoth to rosterSeparate and noMapStrong at epoch 8. Condition direction scoring on actual swings. The primary comparison is the effect of linking availability predictions to team balance, holding the other training losses fixed. Only training rows supply successor labels. Map navigation geometry remains available at evaluation.

### Calibration and swing detection

Before confirmation, fix two descriptive diagnostics. For ongoing rounds, evaluate the probability of a net balance change conditional on continuation. For ongoing rounds with an observed swing, evaluate the conditional probability of a T-favorable change. Use a strict threshold above 0.5 for a positive call. Weight observations equally within each eligible round, rounds equally within series and series equally. Compute precision and recall from these weighted counts. A missing denominator yields a blank. If the forecast assigns exactly zero probability to continuation, use 0.5 for conditional swing probability.

Report five equal-width probability bins, including the lower edge of each bin and placing 1 in the last bin. The calibration gap averages the absolute differences between predicted and observed rates, weighted by bin mass. The bins and threshold are fixed for both models. Neither diagnostic affects the replacement decision, which uses the three original Brier comparisons.

Run check_reliability14.py to reproduce the [pass-18 diagnostics](development/reliability18.csv). On team-excluded development folds, swing recall rose from 29.9% to 40.0% and precision from 64.5% to 66.6%. The swing calibration gap fell from 4.1 to 2.6 percentage points. Direction accuracy improved, but its calibration gap increased from 2.1 to 3.5 points. The candidate underpredicted T-favorable changes on average. Bin estimates are sensitive to sample size and the distribution of forecasts.

The [261 map-exclusion fits](development/roster_maps.csv) yielded direction Brier of 0.209830 for rosterBoth versus 0.210527 for rosterSeparate and 0.208996 for noMapStrong. Linking availability helped against the matched control in 11 of 16 series, but the linked model beat the previous specialist in only seven. The result does not support a general claim of better transfer to unfamiliar maps. Run roster_maps14.py --exclude-teams for the more restrictive comparison excluding both the map and all training series involving the evaluated teams.

### Six-series development sensitivity

Run six14.py after unseen14.py --round 18. For each task, calculate paired mean gains for [all 8,008 subsets of six series](development/six.csv) from the 16 team-excluded development series. The script also checks a six-series call to the reporting code against direct averaging. The smallest win gain was 0.000025. The smallest five-second and conditional direction gains were 0.014444 and 0.004460. These overlapping subsets reuse development outcomes and are not independent trials or estimates of success probability on new series. Positive subset means do not imply a positive lower confidence bound.

### Unfamiliar maps and teams

The [261 fits excluding both the map and teams](development/roster_maps_teams.csv) weaken the case for linking player availability. Direction Brier improved only 0.000203 against rosterSeparate and improved in seven of 16 series. It trailed noMapStrong by 0.000906. Five-second Brier worsened by 0.000306 against rosterSeparate. These are specialist ablations. The selected pool stays unchanged.

### When the forecasts improve

Run clock14.py after unseen14.py --round 18. The [team-excluded development breakdown](development/clock.csv) reproduces the overall scores and compares equal-series, equal-round and equal-window gains. All three measures favor the candidate across all four time ranges for each task. The largest five-second gain comes at 90 seconds and later (0.544107 to 0.457813, all 16 series). Before 30 seconds the gain is 0.013631 and the round winner improves in only nine series. Early direction remains difficult at 0.222572 across 505 eligible observations. Later windows contain a different mix of rounds because only longer rounds reach them. These descriptive comparisons cannot isolate the effect of accumulating context.

### What contributes to the five-second gain?

Run contrast14.py after clock14.py. In [team-excluded development](development/contrast.csv), the largest contribution came from distinguishing changes in team-size advantage from stability (53.3% of the Brier gain, improved in all 16 series). Distinguishing the two directions of change contributed 8.6% (11 series). Continuing versus ending contributed 23.6% and the side winning an ending contributed 14.4%. The last two together accounted for 64.0% after 90 seconds and 2.4% before 30 seconds. This helps explain why the overall gain is largest late in rounds.

The script projects the five probability errors onto four orthogonal unit vectors. Within the three continuing outcomes it contrasts the average of the two change errors with stability and contrasts up with down. It also compares the mean continuing error with the mean ending error and contrasts the two ending errors. Squared projections sum to the full Brier on each window, checked again against the published time breakdown. These shares depend on the chosen contrasts. They use unconditional probabilities across all observations, so the direction component differs from the separately trained conditional direction forecast. They do not establish which player actions caused an advantage.

### How often does a positive mean clear the lower bound?

Run bounds14.py after unseen14.py --round 18. For each of the 8,008 six-series development subsets, the script computes the exact 2.5th percentile of all 46,656 ordered paired bootstrap means by weighting 462 unique count patterns. Direct enumeration checks the first, lowest and closest-to-zero results per task. Despite every subset having a positive mean gain, [1,488 subsets had a nonpositive lower bound for round win](development/bounds.csv). All subsets cleared zero for both five-second outcomes and conditional direction. These overlapping subsets reuse the same 16 development series. Their frequencies cannot predict the chance of passing confirmation. The confirmation protocol retains its original 20,000 seeded draws.
