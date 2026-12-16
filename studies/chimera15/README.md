# Chimera 15 · Forecasting changes in advantage

## What the model learns before a roster change

The strongest result for understanding all ten players is the ability to tell **who is likely to be farthest from teammates and when the roster may change**. We have much weaker evidence for which side benefits. Keep the existing winner forecast at 0.152640 Brier on 12,396 development windows.

We studied 571 rounds at their first eligible quiet visit. All ten players were active, with no observed health or objective change and no sampled spotted flag over the previous five seconds. The visit was selected using only the past. The comparisons below exclude the evaluated teams and map from fitting. Each row compares like scores within one task. The scales differ across tasks.

| Question | Control | With additional context | Interpretation |
|---|---:|---:|---|
| [Will any player leave active play within 10 s?](development/pace.csv) | 0.16801 | 0.14244 | Routes improved on direct 3D proximity in 15 of 16 series. |
| [Which players will leave within 30 s?](development/exitcurve.csv) | 0.14806 | 0.14365 | Individual estimates beat assigning the same team mean to everyone. |
| [Who will be most separated at 10 s?](development/widest.csv) | 0.59982 | 0.59778 | Movement helped most when [a different teammate became most separated](development/wideswitch.csv). |
| [Which team will have more players at 30 s?](development/leadfactor.csv) | 0.11322 | 0.11253 | Spacing added little to clock and economy for predicting direction given unequal counts. |
| [Who will win the round?](development/gapvalue.csv) | 0.24609 | 0.24577 | Rotating the forecast weights among teammates gave nearly the same result. |

The main evaluation lesson is that [dividing each round's weight across all its quiet windows](development/landmark.csv) depends on future duration. A promising calibration change reversed at first visits and every fixed clock tested. Results below are exploratory. The same 16 series were reused across many comparisons, and intervals do not adjust for model selection. Validation and independent confirmation remain unopened.

A [matched assignment test](development/gapmatch.csv) found a small winner gain in the tree model when weighting all quiet observations equally. The gain was uncertain at first visits, and [the neural correction](development/poolaudit.csv) did worse than disabling it on quiet observations with maps excluded. Restricting the adjustment to one side also produced [no reliable improvement after checking all 72 comparisons](development/sideaudit.csv). These results do not justify individual credit for winning.

Run `python studies/chimera15/checkoverview15.py` to verify this table and the clock and switch comparisons from the published aggregates alone.

## What the ten-player experiments established

**The model improved its forecasts for individual players. The team forecast stays unchanged.** Across 11,618 linked development windows, [player log loss](development/subsettransfer.csv) fell from 1.187523 to 1.185880, an improvement of about 0.14% across all 16 series. The model estimates which combinations of players become inactive while preserving the existing probabilities of the teams' future counts. Those probabilities determine who gains an advantage.

The strongest [input test](development/subsetomit.csv) was map context. Replacing route distances with straight-line distances raised player log loss to 1.188183. Assigning speed histories to other active teammates raised it to 1.185988. A [separate experiment](development/contextshift.csv) allowed those individual estimates to change the team forecast, but the five-outcome score did not improve reliably. These are repeated comparisons on the same development series. They cannot establish causal credit for specific actions. Validation and independent confirmation remain closed.

## Leading development result

Distinguishing equal losses from no losses during training lowered [five-outcome Brier loss](development/equal_endpoint.csv) from 0.342659 to **0.342211**. The total reduction from Chimera 14's 0.347158 is 1.43%. Accuracy was 75.24%, essentially unchanged from the prior scene model. [Change Brier](development/equal_binary.csv) fell from 0.131858 to **0.131529**. At 0.5, recall reached 47.31% with 65.69% precision. This finer loss leaves the preceding Chimera 15 direction and winner forecasts unchanged. The scorecard below compares the full model with Chimera 14.

Use half weight on the finer conditional loss and average six runs. Blend that change forecast at 25% as before. Both seed blocks improved and the gain survived [each single omission](development/fine_omit.csv) of a map, team, series or fold. The result reuses the same development games. The finer forecast of equal losses specifically among stable windows remains uncertain. Run reproduce15.py then refitfine15.py with local development caches to check both scores.

### What changed across the 16 development series?

The [compact refit](development/scorecard.csv) reproduced all six sets of scene probabilities exactly. The following scores compare the leading forecast against Chimera 14 pool18. Lower Brier loss is better. The final column counts series with lower loss.

| Target | Windows | Chimera 14 | Chimera 15 | Improved |
| --- | ---: | ---: | ---: | ---: |
| Five outcomes | 12,396 | 0.347158 | 0.342211 | 14 |
| Count difference changes given continuation | 11,780 | 0.134775 | 0.131529 | 13 |
| Direction given change | 2,450 | 0.209419 | 0.206964 | 11 |
| Round winner | 12,396 | 0.152640 | 0.152640 | 0 |

At a threshold of 0.5, [recall rose from 39.95% to 47.31%](development/scorecard_change.csv) and precision fell from 66.65% to 65.69%. The model still misses more than half of changes. The intervals in the scorecard resample series 20,000 times. They describe these reused games and do not account for model selection. Previous validation and confirmation sets stayed closed.

The [separate player forecast](development/reconcile_roster.csv) predicts which of five states each active player will occupy after five seconds. In full-roster windows it got 5.20 of ten right on average, falling to 4.52 when advantage changed. The [shuffled-label comparison](development/fineplayer_players.csv) suggests the network learns player-specific behavior. The data do not establish which movements caused a team to gain an advantage.

Run scorecard15.py after the two compact refits above. It reads only the local development inputs and refit predictions, and checks the leading losses against committed aggregates. The additional player model requires the separate training runs described below.

### Follow-up on late changes

The most promising exploratory blend averaged two scene forecasts. One learned when players became inactive and how the count difference changed at two seconds. The other represented each player's trajectory relative to their latest position. Together they reached [change Brier 0.131427](development/relativeblend_paired.csv) versus 0.131529 for the selected model. The small gain involved twice as many scene fits, its paired interval included zero, and one team omission reversed it. Retain the original model for the main comparison. The development results do not establish a breakthrough in predicting late changes.

## Previous shared-scene result

Combining the earlier forecast with a model of all ten players' possible next states lowered [five-outcome Brier loss](development/sixscene_endpoint.csv) from 0.347158 in Chimera 14 to **0.342659**, a 1.30% reduction. Accuracy rose from 74.51% to 75.25%. The model assigns probabilities to four possible situations. In each situation it predicts a state for every active player and computes how likely the surviving player count difference is to change. Give this estimate 25% of the weight for change only. Keep the earlier direction and round-ending predictions.

[Change Brier](development/sixscene_change.csv) fell from 0.134775 to 0.131858. Recall rose from 39.95% to 46.23% at a threshold of 0.5, while precision fell from 66.65% to 65.56%. At a retrospective precision floor of two thirds, recall reached 44.00%. Direction Brier remains 0.206964 and round-winner Brier 0.152640. These exploratory estimates reuse 16 development series. A gain over shuffled teammate labels remains uncertain.

Run reproduce15.py and then refitscene15.py for the compact refit with local development caches. The second script checks both Brier scores against the committed tables. The earlier reference below appears as selected in the comparisons, and the updated model appears as six.

## Earlier selected development forecast

The selected model reads eight seconds of history for each of ten players, exchanges information across players through attention and combines those forecasts with Chimera 14. On 16 development series, [five-outcome Brier loss](development/candidate.csv) fell by 1.05% and accuracy rose from 74.51% to 75.11%. At a 0.5 threshold it detected 46.72% of changes versus 39.95%, with precision falling from 66.65% to 64.92%. Most changes still went undetected.

| Target | Windows | Chimera 14 Brier | Selected Brier |
| --- | ---: | ---: | ---: |
| Five outcomes after five seconds | 12,396 | 0.347158 | 0.343500 |
| Advantage changes given the round continues | 11,780 | 0.134775 | 0.132384 |
| Direction given a change | 2,450 | 0.209419 | 0.206964 |
| Round winner, unchanged | 12,396 | 0.152640 | 0.152640 |

Lower loss is better within each row. Calibration alone accounts for roughly half the five-outcome gain. Nuke contributed [most of the remainder](development/map_contribution.csv). The results reflect repeated selection on these games. Independent performance and causal explanations of player decisions remain open questions.

### Reproduce the selected forecast

From the repository root with the existing development features and team-excluded pool18 predictions, create outputs/chimera15 and run .venv/bin/python studies/chimera15/reproduce15.py on CUDA. This refits the two new components across eight folds without running the search grids. Compare outputs/chimera15/refit.csv with [selected.csv](development/selected.csv). The round-winner prediction remains unchanged. With the original grid predictions available, run checkrefit15.py to compare all individual probabilities. The local refit exactly reproduced all 148,752 change and direction probabilities. This verifies computation on the same games.

## Overnight development protocol

The first target is a change in the difference between surviving player counts over five seconds, conditional on the round continuing. Equal losses on both sides count as stable. Compare against the frozen Chimera 14 pool18 endpoint model after normalizing its three continuing outcomes. This is distinct from predicting which side benefits given a change. Retain the five-outcome, direction and win comparisons when testing joint models. Use spectator observations through the forecast tick only. Association does not establish causality.

Reuse the eight Chimera 14 development folds and exclude training series involving either evaluated team via unseen14.partition. Preserve the earlier validation partitions and leave the completed confirmation cohort closed. All overnight results are exploratory. Average observations within rounds and rounds within series, then weight the 16 series equally. Rank by Brier loss and track weighted average precision, precision and recall above 0.5. Compare recall at comparable precision before claiming a better detector. Report paired series sensitivity and distinguish probability calibration from discrimination.

## First comparisons

Run from the repository root with the existing Python environment and Chimera 14 development feature caches and unseen18 predictions. Create outputs/chimera15 first. Run studies/chimera15/check15.py for ordering, masking and history checks. Run swing15.py and sequence15.py from the same study directory using repository-root working directory. Outputs are local prediction arrays and aggregate swing.csv and sequence.csv under outputs/chimera15.

* swing15.py fits direct binary trees on seven feature sets with three leaf limits and four checkpoints. It evaluates each alone and averaged with pool18.
* sequence15.py uses a shared GRU per player with optional cross-player attention, then pools by team. Compare one, five and seventeen input frames, three seeds, six checkpoints and different round weights. Even one frame includes trailing summaries. Removing attention preserves interaction features from preprocessing.
* The team-excluded pool18 reference has Brier 0.134775, average precision 0.602538, precision 66.65% and recall 39.95%. Its mean forecast is 22.01% against 24.58% observed. Check whether improving calibration alone explains apparent gains.

## First development results

None of the [168 tree options](development/swing.csv) beat pool18 on Brier. The best of [72 sequence options](development/sequence.csv) averaged pool18 with the 17-frame attention GRU at epoch 12. Brier fell from 0.134775 to 0.132978 with improvements in 12 of 16 series. The paired series bootstrap interval for the gain was 0.00026 to 0.00348 (20,000 draws, seed 1515). Selection on these same folds makes the interval descriptive. The GRU alone scored 0.13584.

Run compare15.py after both searches. The [calibration comparison](development/compare.csv) adds fixed offsets to log odds. The blend improved average precision from 0.6025 to 0.6113. At the highest observed recall with at least two-thirds precision, recall rose from 39.95% to 42.03%. This is a retrospective precision-recall curve comparison. It does not provide a threshold for future data. A +0.1 offset on the blend lowered Brier to 0.13253 with unchanged rankings. At 0.5 it caught 47.17% of changes at 64.93% precision. A +0.2 offset on pool18 alone lowered Brier to 0.13370, so calibration accounts for part of the opportunity.

Run replicate15.py to repeat the comparison on the same development data with fresh seeds 315, 415 and 515. Cross 1, 5, 9 and 17 frames with attention enabled or disabled. Compare at epoch 12 before exploring other checkpoints.

## How much does attention help?

Run history15.py after replicate15.py. Across the [fresh-seed grid](development/replicate.csv), the 17-frame attention blend again ranked first on Brier. At [epoch 12](development/history.csv), Brier was 0.13323 versus 0.13673 without attention. The attention variant improved in 14 of 16 series with a [paired gain](development/paired.csv) of 0.00350 (descriptive interval 0.00195 to 0.00540). It also beat the one-frame attention model in 14 series, by 0.00107 on average. The attention layer adds parameters and the same development series were reused. This is evidence for the architecture on these folds, with no direct attribution to individual players.

With fresh seeds, the 17-frame blend caught 43.56% of changes at 66.47% precision above 0.5. At a minimum two-thirds precision on the observed curve, the five-frame blend reached 42.62% recall against 41.21% for 17 frames. The Brier ranking does not maximize recall at that precision.

Run ablate15.py to retrain the 17-frame model with the same three seeds. Compare shuffling the first 16 timestamps jointly across players while keeping the last fixed, switching to player-relative coordinates, and removing specific feature groups by zeroing channels. Keep the full input dimension. These tests retain context in other channels, including summaries that can encode past movement.

## Which inputs matter?

Run slices15.py after ablate15.py. In the [epoch 12 comparisons](development/removal.csv), positive gain favors the modified model over the original 17-frame attention blend. Removing absolute XYZ from the GRU changed Brier by only 0.000019. Removing relational channels increased Brier by 0.00254 and removing social summaries increased it by 0.00155. Removing all engineered player channels after the first 19 increased loss by 0.01189 across all 16 series. The unchanged pool18 component and other context still carry position information. Shuffling earlier timestamps increased loss by 0.00065, but the paired interval included zero. The [checkpoint grid](development/ablate.csv) includes the standalone versions.

The [subgroup report](development/slices.csv) recomputes round and series weights within each slice. Clock bins start at 0, 30, 60 and 90 seconds. Surviving player bins start at 0, 5, 8 and 10. Walking counts cap at three. With all ten players still active, the blend caught only 25.88% of changes at 73.66% precision, up from 21.74% recall for pool18. With three or more walking, recall was 23.93%. Gains were uneven, with slightly higher loss than pool18 at 90 seconds and later and with fewer than five players remaining. Map support ranges from one to eight series. These overlapping slices describe errors and do not identify causes.

## Auxiliary training

Run joint15.py for a matched comparison using the same 17-frame encoder, seeds and batches across six loss settings. Compare epoch 12 first. Every setting estimates conditional change. Additional losses predict direction given change, round winner and the five outcomes, separately or together. All training windows enter the batches. Mask change loss when the round ends and direction loss unless a change occurs. Only evaluate heads trained with positive loss weights.

### Joint losses and recombining forecasts

Run checkjoint15.py after joint15.py. The script checks loss masks and reproduces the epoch 12 scores from the [training grid](development/joint.csv). In the [matched conditional change comparison](development/auxiliary.csv), adding direction helped by only 0.000089 Brier in eight of 16 series. Adding all three targets together increased Brier by 0.001412. Averaging the [auxiliary predictions](development/heads.csv) with pool18 worsened each of the nine comparisons against the original pool18 forecast. These results favor keeping separate specialists for this architecture.

Run compose15.py after sequence15.py and replicate15.py. Preserve both ending probabilities and the ratio between the two directions of change in pool18. Reallocate continuing probability between stability and change using a weighted average of the pool18 conditional change probability and the direct GRU. This uses forecasts alone on every window, including those where the round subsequently ends. The script checks normalization, preserved probabilities and exact recovery of the input at zero weight.

In the [five-outcome development comparison](development/compose.csv), the fresh-seed 17-frame GRU at 25% weight lowered Brier by 0.001799 in aggregate and improved 15 of 16 series. At 50% it lowered Brier by 0.002010 and improved 12 series. Full replacement increased Brier by 0.002329. These weights were compared on reused development folds.

### Context weighting

Run focus15.py after replicate15.py. Increase the training weight twofold or fourfold when ten players are active, when at least three are walking, or for the intersection or union of those groups. Preserve total training weight within each fold. Compare epoch 12 against the unweighted-by-context 17-frame replicate using the same seeds.

Run context15.py after focus15.py. At epoch 12 all eight [weighting variants](development/focus_groups.csv) increased overall Brier against the matched 17-frame blend. For windows with ten active players and at least three walking, the reference caught only 16.07% of changes at 64.75% precision. No weighting variant lowered Brier in that subgroup. The [broader grid](development/focus.csv) contains promising later checkpoints but choosing them after inspecting this comparison introduces additional selection.

### Combining forecasts of change and direction

Run combine15.py after compose15.py. For each of three change weights, mix the conditional direction from the pool18 direction specialist into the two change classes while preserving the total change probability, stability and ending probabilities. In the [15 combinations](development/combine.csv), equal mixing for both specialists improved five-outcome Brier by 0.002170 against pool18 in aggregate, with 13 of 16 series improving. Using 25% change weight and 50% direction weight improved 15 series with a mean gain of 0.001976. Most of that came from the change estimate alone (0.001799).

### Changes in spacing

Run pairs15.py to add per-player summaries of spacing within and between teams over 0.5, 2 or 4 seconds. Use a 16-channel zero control to match parameter count and initialization. Compare both groups with separate team-only and opposing-team-only variants at two seconds. The static variant retains current proximity only. Historical comparisons require both players present at the earlier and current observation. Check epoch 12 against the zero control before exploring the other checkpoints.

Run checkpairs15.py after pairs15.py. It checks invariance to within-team ordering, exclusion of unavailable players, and that truncating future frames leaves previous features unchanged. At epoch 12, the four-second history had the largest [gain against the equal-width zero control](development/spacing.csv), 0.000182 across nine improved series, with a descriptive interval of −0.000207 to 0.000568. Against the [original 17-frame blend](development/pairs_groups.csv), the gain was just 0.000019 and seven series improved. None of the six contrasts with the zero control had an interval excluding zero. The [checkpoint grid](development/pairs.csv) gives little reason to add these features to a model that already uses relational information.

### Timing of player interactions

Run temporal15.py to change how player histories enter attention. Recent and mean average the last hidden state with the mean over five or all 17 states. Trend adds half the difference from four steps earlier. Early exchanges information among active players at each timestamp before recurrence. Shared applies the same attention weights again after recurrence. All five use the original parameter count and fresh-seed replicate settings. The script verifies that its late-only implementation reproduces the original model on synthetic inputs, including a timestamp with nobody present, and checks within-team permutation invariance. Compare epoch 12 to rep-17-1-1 first.

Run context15.compare("time", 5) after temporal15.py. In the [fixed comparison](development/time_groups.csv), attention before the recurrent encoder increased Brier by 0.002104 relative to late attention and lost in all 16 series. Sharing attention before and after increased loss by 0.001197. None of the [five variants](development/time.csv) beat the reference at epoch 12 or within the ten-active and walking subgroups at that checkpoint.

### Seed and checkpoint sensitivity

Run seeds15.py after sequence15.py and replicate15.py. All [63 nonempty subsets](development/seeds.csv) of the six 17-frame training runs at epoch 12 improved on pool18 when blended equally with it. The mean Brier across single-run blends was 0.134241, compared with 0.132858 using all six. The [six-run blend](development/seed_models.csv) improved in 13 series, with a paired gain of 0.001918 and a descriptive interval of 0.000671 to 0.003320. Averaging epochs 8, 12 and 16 increased loss slightly but reached 43.53% recall at two-thirds precision on the retrospective curve. The overlapping seed subsets quantify training variation on the same data. They are not independent validation.

### Loss functions

Run objective15.py to compare cross-entropy against scaled Brier, their equal mixture, spherical loss, exponential loss on half logits and two strengths of pairwise ranking added to cross-entropy. Ranking uses positive-negative pairs within the training batch, weighted by the product of observation weights. Compare the 17-frame epoch 12 blends with rep-17-1-1 before exploring checkpoints. Synthetic tests check gradients for constant logits and batches containing only one class.

Run context15.compare("loss", 6) after objective15.py. At epoch 12, [adding ranking with coefficient 0.25](development/loss_groups.csv) lowered conditional Brier by 0.000179 against cross-entropy in eight of 16 series. The descriptive interval spanned −0.000316 to 0.000701. Directly optimizing Brier increased the evaluation loss by 0.001696. Retain cross-entropy as the reference for the next comparisons. See the [checkpoint grid](development/loss.csv).

### Six-seed composition

Run sixblend15.py after seeds15.py. For each of four change weights and three log-odds shifts, score [conditional change](development/six_change.csv) and [five outcomes](development/six_endpoint.csv), with and without equal mixing of direction estimates. At 50% change weight, +0.1 shift and 50% direction weight, five-outcome Brier fell from 0.347158 to 0.343931, improving 12 series. Change Brier fell from 0.134775 to 0.132384. At the fixed 0.5 threshold, recall rose from 39.95% to 46.72% while precision fell from 66.65% to 64.92%. At a common precision floor of two thirds, the retrospective recall comparison was 39.95% versus 42.41%. Shifting odds alone cannot improve ranking. The best combination was selected on these development folds.

### Which histories should attention use?

Run exchange15.py to restrict the late attention layer to all other players, the same team including self, teammates excluding self, or opponents. Two additional variants average or subtract separately normalized same-team and opposing-team messages. All retain the original player state and precomputed context. An empty group contributes zero. Synthetic checks cover missing groups, finite gradients, within-team ordering and agreement with unrestricted attention. Compare at epoch 12 against rep-17-1-1.

Run context15.compare("exchange", 6) after exchange15.py. At epoch 12 the [balanced and opposing-only variants](development/exchange_groups.csv) changed overall Brier by about 0.000001 each. Subtracting opposing messages increased Brier by 0.002263. Restricting attention to the same team improved some subgroups but increased aggregate loss by 0.000220. The [grid](development/exchange.csv) does not establish that any player group is dispensable because the inputs already contain relational features.

### Calibration and subgroup weighting

Run calibration15.py after sixblend15.py. The [six-seed shifted blend](development/calibration.csv) lowered change log loss from 0.41227 to 0.40719 and the weighted absolute gap across [ten probability bins](development/calibration_bins.csv) from 2.57 to 0.98 percentage points. Shifting pool18 alone lowered log loss to 0.40971.

For ten active players, keeping the original evaluation weights and renormalizing within this subset gives an 18.55% mean blend forecast against 18.49% observed. Recomputing equal-round weights within the subset gives 20.90% against 31.03%. The latter gives more influence to windows from rounds that spend little time with all ten active. A change can itself end that period. The two summaries answer different questions. Use fixed weights to assess calibration under the original scoring distribution. The fixed_mean and fixed_actual columns preserve those relative weights. The remaining subgroup metrics use the earlier equal-round convention.

### Player action supervision

Run actions15.py to add five masked per-player training targets for movement, turning, area change, crouching and walking. Compare a zero auxiliary weight with 0.25, 1 and 3, plus separate movement and posture groups at weight 1. Normalize each observation by its number of known action labels. Only continuing training windows contribute. No future behavior or availability indicators enter model inputs. Compare epoch 12 to the matched zero-weight model before exploring checkpoints.

Run checkactions15.py after actions15.py. On 90,042 labeled player observations from 11,776 continuing windows, the [equal-weight action model](development/players.csv) improved on a constant training-fold frequency for all five behaviors in all 16 development series. Walking Brier fell from 0.22290 to 0.15806 and movement from 0.24277 to 0.18442. Each window averages known player labels before round and series weighting. Missing behavior labels are excluded. This comparison includes predictable persistence and does not isolate action starts.

Better behavior forecasts did not reliably improve the forecast of advantage. Against the [matched zero-weight model](development/actions_matched.csv), light supervision lowered change Brier by 0.000361 in aggregate, with eight improved series and an interval spanning zero. Strong supervision increased Brier by 0.001363. See [subgroups](development/actions_groups.csv) and [all checkpoints](development/actions.csv). Four standalone models made no positive calls at epoch three. Their undefined precision is blank, verified against local predictions.

### Generalization to unseen maps and teams

Run transfer15.py to exclude the evaluated map from the training observations in each team-excluded fold. Across 29 fold and map combinations, compare standalone 17-frame attention against one frame and against a 17-frame encoder without attention. Use three seeds and epoch 12, with no pool18 mixing because those earlier fits did not exclude maps. The map geometry is still available to the input feature pipeline.

Run diagnose15.py after transfer15.py and actions15.py. In [the map exclusion test](development/transfer.csv) the single-frame model scored 0.143156 versus 0.144878 for 17 frames. The shorter model improved 11 of 16 series but the paired gain interval of −0.000236 to 0.003738 included zero. The history advantage seen with team exclusions alone did not carry over. [Removing map examples](development/transfer_gap.csv) increased long-history loss by 0.008672, including a 0.013858 increase on Nuke. This test reduces training volume as well as map coverage. One frame still includes historical summaries.

Run mapcontext15.py after transfer15.py to check whether removing absolute positions or using player-relative coordinates improves transfer for the same fold and map combinations.

### Distinguishing action starts from persistence

The [within-team comparison](development/onset.csv) pairs teammates in the same observation who start in the same action state but have different outcomes over five seconds. For teammates initially not walking, the equal-weight model ranked the future walker higher 70.1% of the time. For initially non-crouching pairs the equivalent figure was 62.0%. Both rankings exceeded chance in all 16 series. A tied prediction earns half credit. Scores average eligible comparisons per observation, then by round and series. Only players alive and observable throughout the horizon have these labels. Walking and crouching count if seen at any of the next ten half-second samples.

### Coordinates and generalization

Run checkmap15.py after mapcontext15.py. Under map and team exclusions, [zeroing absolute XYZ](development/mapcontext.csv) lowered the standalone 17-frame Brier from 0.144878 to 0.142939. Thirteen of 16 series improved. With one frame, switching to player-relative features helped nine series and the paired interval included zero.

The [equal-weight mixture](development/matched_maps.csv) of a one-frame player-relative model and a 17-frame model without XYZ scored 0.141326. The corresponding mixture using ordinary coordinates scored 0.143017, a descriptive gain of 0.001691 [0.000378, 0.002941]. Eleven series and [seven of eight maps](development/map_detail.csv) improved, with a regression on Anubis. These combinations were explored after viewing single-model results. Relative inputs still encode geometry and prior context.

### Feeding action forecasts into the change model

Run binding15.py after actions15.py. Project each player's five centered predicted action probabilities into that player's representation before team pooling. Compare direct feedback, detached probabilities that block gradients from the change loss through the action head, and feedback averaged over active teammates. The off control trains the action head but omits feedback. The latent control uses the same projection without behavior labels. These controls share initialization and architecture. Compare epoch 12 first. Synthetic checks cover player order, masking and the gradient path. Only training windows supply action labels.

Run checkbinding15.py after binding15.py. At epoch 12, [direct feedback](development/feedback.csv) increased change Brier by 0.000449 against the matched off control and helped in five of 16 series. Team averaging increased loss by 0.000642. Blocking gradients through the probabilities did not rescue the result. [Player-level scores](development/feedback_players.csv) still improved for some action settings. See the [checkpoint grid](development/binding.csv) and [subgroups](development/binding_groups.csv).

### How forecast activity relates to changes

Run association15.py after actions15.py. Within each replay, group continuing observations by surviving counts on both sides, objective state and 20-second clock bin. Optionally include a 250-unit bin for the shortest opposing route. Require four observations per group. Split each group above versus at or below its median predicted action probability averaged over active players. Use the equal-weight auxiliary model's out-of-fold forecasts. Average differences equally across groups within each series, then across series.

Across [577 groups with route matching](development/association.csv), changes were 10.45 percentage points more frequent with higher predicted displacement and 9.37 points less frequent with higher predicted walking. Both patterns held in all 16 series. Walking is a distinct replay flag, whereas displacement measures a position change over 200 units. The differences in actual change minus pool18 probability were +3.84 and −4.26 points respectively. These residual differences shrank without route matching. The samples differ, the observations overlap and activity forecasts share a model with the change forecast. These associations cannot identify the effect of an action or prove an additional predictive gain.

### Local representations on team exclusions

Run local15.py to train six seeds with either absolute XYZ removed or player-relative features, using one or 17 frames. Compare the equal mixture of one-frame relative and 17-frame XYZ-removed forecasts with the corresponding ordinary mixture at epoch 12.

Run checklocal15.py after local15.py. The [standalone local mixture](development/local_matched.csv) improved Brier by 0.000682 versus the ordinary mixture on team exclusions, with 11 improved series and a descriptive interval spanning zero. At equal weight with pool18, that gap fell to 0.000115. The local mixture with pool18 scored 0.133143, slightly worse than the ordinary 17-frame blend at 0.132858. Keep the latter as the reference on these folds. The [local grid](development/local.csv) averages six seeds for each setting.

### Direction and round winner

Run sidebias15.py to inspect [fixed log-odds offsets](development/sidebias.csv) on the pool18 T-side probabilities. The baseline underestimated T-favorable direction by 3.53 percentage points on average. Adding 0.15 to the log odds lowered Brier by 0.001129, with 11 series improving and an interval spanning zero. For round winner, a 0.10 shift nearly eliminated mean bias but improved Brier in only six series. A fixed shift cannot improve ranking.

Run sides15.py to train independent models for both targets using identical team exclusions. Direction uses only training observations where the round continues and advantage changes. Weight eligible observations equally within each round and normalize weights on training data. Compare epoch 12 first, with 25% weight on the new forecast and 75% on pool18. Track mean bias, accuracy, log loss and Brier.

Run checksides15.py after sides15.py. At the [fixed 12-epoch comparison](development/sides_paired.csv), none of the ten blends improved Brier over pool18. In the [exploratory grid](development/sides.csv), the best direction result used a 17-frame relative model at epoch 22 (0.208729 versus 0.209419). The best round winner result used an ordinary 17-frame model at epoch five (0.152459 versus 0.152640). Both gains are small after searching 90 combinations per target. Retain pool18 as the reference. The two tasks see different numbers of training examples per epoch.

### Comparing team scores

Run difference15.py for three ways to compute a team score difference. All use a separate context term. The context variant also conditions the shared team scorer on round state. The teams variant supplies only paired team summaries to that scorer. The player variant sums a shared scalar function of each active player's representation within each team. These values are model components and cannot measure causal player impact. Swapping pooled team inputs reverses the difference with the context term held fixed. The synthetic test checks this property at the readout and invariance to ordering within teams. Compare epoch 12 with a 25% share via checksides15.compare("diff", 6), and separately check epoch 22 for direction and five for round winner.

Run teamcheck15.py after the fixed comparison. None of the shared scoring models improved over pool18 on either the [epoch 12 comparison](development/diffsides_paired.csv) or [task-specific checkpoints](development/diffsides_alternate.csv). In the [exploratory search](development/diffsides.csv) the 17-frame team scorer at epoch 22 lowered round winner Brier from 0.152640 to 0.151477 at 25% weight. Accuracy increased from 76.29% to 77.38%, but only seven series improved on Brier. The paired interval for the gain was −0.001354 to 0.004054. [Each seed individually](development/diffwin_seeds.csv) increased loss when blended at that weight. Averaging probabilities across seeds reduced this error. Keep the existing reference.

Run extend15.py for six fresh seeds (615 through 1115 in steps of 100) on the same team-excluded folds. At epoch 22, compare the 17-frame team scorer and ordinary readout at 25% weight against pool18. Use the longer run to check whether gains persist across neighboring checkpoints and how the less frequent direction labels affect learning.

### Stability of shared team scores

Run checksides15.compare("long", 2, {"direction": 22, "win": 22}, "paired", STEPS, 6) and teamcheck15.audit("long", STEPS, SEEDS) using the constants from extend15.py. The [fresh-seed comparison](development/longsides_paired.csv) failed to reproduce the earlier round winner gain. The shared scorer increased Brier by 0.000580 at epoch 22 and improved only six series. [Every individual run](development/longwin_seeds.csv) increased loss at that checkpoint. The [wider search](development/longsides.csv) showed a lower Brier at epoch 20, illustrating the sensitivity to checkpoint selection.

Run smooth15.py to [average nearby checkpoints](development/smooth.csv) before blending. Across eligible observations, the mean standard deviation of the shared scorer's predictions across six seeds was 0.294 for round winner and 0.430 for direction at epoch 22. Averaging epochs 20, 22 and 24 lowered these figures to 0.243 and 0.251. The resulting direction blend still increased Brier. None of the positive gains had a descriptive interval excluding zero. These checks reuse the same development folds.

### Scaling round context

Run normalize15.py to compare standardizing the final 16 accumulated round features, standardizing all 55 context features, and applying a signed log transform before standardizing the final 16. Statistics use only eligible training observations within each fold. Set constant columns to zero and clip standardized values at six standard deviations. Check epoch 12 first with a half share for change and a quarter share for the two side forecasts. The script tests that perturbing held rows leaves scaled training inputs unchanged.

Run context15.compare("norm", 3), checksides15.compare("norm", 3) and variance15.py. At epoch 12 every scaling variant worsened [change Brier](development/norm_groups.csv) versus the matched unscaled blend. Standardizing all features improved [direction Brier](development/normsides_paired.csv) against pool18 by 0.000625 in ten series with an interval spanning zero. All three round winner blends trailed pool18. See the [change grid](development/norm.csv) and [side grid](development/normsides.csv).

The [seed analysis](development/variance.csv) checks the exact identity between mean individual Brier and ensemble Brier plus the weighted variance of seed predictions. Scaling all features increased the mean standard deviation of direction probabilities across three seeds from 0.0514 to 0.0815. Individual models still improved on average from 0.237923 to 0.231361 Brier. The additional benefit from averaging increased from 0.004192 to 0.009996. This is a gain in the ensemble score despite greater variation across runs.

Run scaledteam15.py to apply the same three scaling variants to the shared team score model with identical seeds and folds. Compare at epoch 12 using checksides15.compare("scaled", 3) and variance15.audit(True).

For the shared team scorer, standardizing all context features reduced [mean variation across three seeds](development/shared_variance.csv) at epoch 12 from 0.315 to 0.126 for direction and 0.310 to 0.109 for round winner. At 25% weight the [direction blend](development/scaledsides_paired.csv) improved Brier by 0.001085 across 11 improved series, with a descriptive interval of −0.000734 to 0.003045. All three round winner blends increased Brier. See the [full checkpoint grid](development/scaledsides.csv).

Run direction15.py to compare the [two scaled direction models](development/direction.csv) with the same fixed shifts applied to pool18. The shared team blend raised weighted ROC AUC from 0.72174 to 0.72348 at epoch 12. With a +0.15 log-odds shift on both forecasts, the gain over pool18 shrank to 0.00063 and accuracy fell from 67.00% to 66.18%. There is little evidence of a reliable improvement beyond correcting average bias.

Run rate15.py for six new seeds (1215 through 1715 in steps of 100). Compare ordinary and shared team scoring after standardizing all context features. Use learning rates of 0.002 and 0.0005, and compare at epochs 8 and 12 with a 25% share for both side forecasts. Recheck variation between runs.

Run checksides15.compare("rate", 4, seeds=6) and repeat with epochs set to eight for both tasks and suffix "early". At [epoch eight](development/ratesides_early.csv), the 0.002 shared scorer lowered direction Brier from 0.209419 to 0.207716 with 12 improved series. Accuracy rose from 66.89% to 67.23%. At [epoch 12](development/ratesides_paired.csv), the slower shared scorer had the largest gain, 0.001361. Lowering the learning rate reduced variation but also changed when performance peaked. None of the [round winner variants](development/ratesides.csv) beat pool18 on Brier.

Run checkrate15.py for [comparisons with matching log-odds shifts](development/ratebias.csv). At epoch eight the faster shared scorer increased weighted direction AUC by 0.00332. Applying +0.15 to both forecasts left a Brier gain of 0.001326 with a descriptive interval of 0.000275 to 0.002496. Accuracy fell to 66.50% with this adjustment. These models reuse development observations across many comparisons.

### Five-outcome probability models

Run factor15.py to compare a direct five-class softmax with four conditional probabilities for ending, winning side given ending, change given continuation, and direction given change. The conditional model's masked binary losses sum to the five-class negative log likelihood. A third variant doubles the two change-related terms. Test both raw and standardized context. The script checks probability sums, likelihood equality and gradient masking. Compare epoch 12 at a quarter share against pool18 before inspecting other checkpoints.

Run integrate15.py after factor15.py, rate15.py and sixblend15.py. At the [fixed checkpoint](development/factor_paired.csv), the standardized softmax model gave the largest gain of 0.000608, with a descriptive interval spanning zero. Neither conditional formulation clearly improved the forecast. The [complete grid](development/factor.csv) includes all six checkpoints.

The [specialist comparison](development/integrated.csv) preserves the pool18 ending probabilities. The six-seed change blend uses a +0.10 log-odds shift. Combine the direction forecast from pool18 with 25% of the six-seed shared scorer at epoch eight, add +0.15 to the blended log odds, then average with the original five-class model's direction given change. Five-class Brier fell from 0.347158 to 0.343797. This improved only 0.000134 over the earlier six-seed composition, with an interval from −0.000130 to 0.000414. Using the new direction probability directly gave a slightly higher Brier of 0.344070 but improved 14 of 16 series against pool18. Only the full-share rows reproduce the separate direction probability exactly.

### Predicting round endings

Run ending15.py to estimate the probability of a round ending in the next five seconds from every observation. Compare one and 17 frames with raw, standardized and log-transformed context. At epoch 12, use a quarter share of each specialist and three quarters of the pool18 ending probability. Preserve the original ratio between the two ending classes and the relative probabilities among continuing outcomes. Check both termination and five-outcome Brier before considering other weights or checkpoints.

Run checkend15.py after ending15.py. All six [ending specialists](development/ending.csv) increased [termination loss](development/end_paired.csv) at the fixed comparison. Pool18 underestimated endings by 0.96 percentage points on average. Shifting the ending log odds by +0.2 lowered termination Brier from 0.034759 to 0.034397. The same shift lowered [five-outcome Brier](development/end_impact.csv) from 0.344070 to 0.343500 for the full-share integrated forecast. The +0.3 shift gave a slightly larger mean gain but improved only eight series versus 11 for +0.2.

### Separating calibration from new models

Run candidate15.py after checkend15.py. The [comparison](development/candidate.csv) uses the separate pool18 direction forecast throughout its adjusted variants. The offsets reference shifts ending and change log odds by +0.2 and direction by +0.15. The learned change variant averages the six-seed forecast with the original change probability and shifts by +0.1. The learned direction variant uses the 25% team blend at epoch eight and retains the direction shift.

Brier fell from 0.347158 for the original pool18 five-outcome forecast to 0.345261 using its existing forecasts and offsets. Adding both new models lowered it to 0.343500. Against the offsets reference, 12 series improved and the gain was 0.001761 [0.000344, 0.003186]. The new change model alone accounted for 0.001726 of that gain. All shifts and recipes were explored on development data. The small added value of the direction model for five-outcome Brier is distinct from its performance conditional on a change.

### Early round winner checkpoints

Run earlywin15.py with six fresh seeds. Cross one and 17 frames with full standardization or signed log scaling of accumulated history and learning rates 0.002 or 0.0005. Compare a quarter share at epoch five first, then check sensitivity across the first 12 epochs.

Run checksides15.compare("early", 8, {"win": 5}, stages=STEPS, seeds=6, tasks=("win",)) with STEPS from earlywin15.py. All eight [epoch five blends](development/earlysides_paired.csv) increased Brier. The [best exploratory result](development/earlysides.csv) at epoch four scored 0.152360 versus 0.152640 for pool18. Keep the pool18 round winner.

### Sensitivity of the combined forecast

Run robust15.py after candidate15.py. [Removing any one team, map, fold or series](development/robust.csv) from evaluation left positive mean gains against pool18 on change, conditional direction and the five outcomes. The endpoint gain fell from 0.003658 with equal series weighting to 0.000637 with equal observation weighting. Relative to the offsets reference, removing Nuke reversed the endpoint gain from +0.001761 to −0.000152. The estimates reuse the same forecasts, so these are evaluation sensitivity checks, distinct from retraining without a map.

### Earlier team context

Run memory15.py to extend the eight-second input with team summaries from the oldest available frame in preceding windows. The five and fifteen variants look back 13 and 23 seconds from the current observation. Average pools available snapshots 13 to 28 seconds back. Start uses the first observed window's oldest frame. Missing snapshots contribute zero when no requested history exists. Compare against equal-width zero features and a summary from the current window's oldest frame at epoch 12. The input test checks round boundaries and whether later observations affect earlier inputs.

Run checkmemory15.py after memory15.py. The [23-second summary](development/memory_paired.csv) improved change Brier by 0.000482 versus the equal-width zero control across nine improved series. Restricting evaluation to the 9,464 eligible observations where this history existed reduced the gain to 0.000185 with eight series improving. Both intervals spanned zero. See the [training grid](development/memory.csv) and [subgroup comparisons](development/memory_groups.csv). Evidence for the extra history remains weak.

The same script breaks down the [endpoint improvement over the offsets reference](development/map_contribution.csv) using the original evaluation weights. Nuke contributed 0.001513 of the 0.001761 net improvement, about 86%, on 21% of the weight. Mirage and Ancient regressed. The remaining maps contributed a small positive amount under these fixed weights. The earlier omission test recomputes round weights within each remaining series, explaining the different result when leaving Nuke out.

### Coordinate augmentation

Run augment15.py to change the horizontal coordinate system independently for each training observation, consistently across players and time. Rotate or reflect positions, view directions, velocity and team-relative vectors together. Translate active positions only. The rigid variant combines the three changes. The drop control masks absolute XYZ for half the training observations in expectation. All models use the original coordinates at evaluation. Compare against the identity training control at epoch 12. Synthetic tests check distances, vector norms and unchanged route features.

Run geometry15.py after augment15.py. At epoch 12, the identity control reproduced the ordinary model and all five [coordinate changes](development/aug_paired.csv) increased change loss. Combining translation, rotation and reflection increased Brier by 0.001137 with only two improved series. See [all checkpoints](development/aug.csv) and [subgroups](development/aug_groups.csv).

### Where the Nuke improvement occurs

The [fixed-weight breakdown](development/geometry.csv) compares the combined five-outcome model to the offsets reference. Of the 0.001513 net gain contributed by Nuke, 0.000944 came before 30 seconds, 0.001143 with all ten players active and 0.001210 where the shortest opposing route exceeded straight-line distance by less than 500 units. These are overlapping groups and cannot be added. Both height groups improved. Height uses the absolute vertical difference of the closest opposing pair in three dimensions, split at 100 units. Route and straight-line minima can come from different pairs. Clock groups start at 0, 30, 60 and 90 seconds. The breakdown cannot identify which feature caused the gain.

### Relative elevation

Run vertical15.py to compare proximity at two horizontal scales (250 and 1,000 units), separating teammates and opponents. Test decaying weights for similar elevation at a 100-unit scale, complementary weights for different elevations, and separate summaries for higher and lower players. Compare at epoch 12 against the equal-width zero control and horizontal-only proximity. Synthetic checks cover unavailable players, player ordering and invariance to a uniform vertical shift.

Run geometry15.paired("vertical", "zero", 6) and geometry15.paired("vertical", "planar", 6, "planar"). The [horizontal proximity control](development/vertical_paired.csv) improved Brier by 0.000297 versus zero padding, with an interval spanning zero. No elevation variant improved on [horizontal proximity](development/vertical_planar.csv) at epoch 12. The models already receive height, movement and route information. See the [full grid](development/vertical.csv) and [subgroups](development/vertical_groups.csv).

### Team activity and direction

Run sideactivity15.py after candidate15.py. Of 2,450 windows with changing advantage, 812 fell into 123 groups with at least four observations sharing a replay, surviving counts, objective state and 30-second time bin. Compare the T-minus-CT difference in mean forecast activity above versus at or below each group's median. Average groups within series and then across series. [Higher relative predicted displacement](development/sideactivity.csv) coincided with 7.67 percentage points fewer T-favorable changes on average, or 4.59 points fewer excluding Nuke. The association varied by series. The probabilities come from a model trained on observable survivors and the analysis conditions on future changes. These comparisons cannot identify which actions caused the outcome.

### All-ten-active specialists

Run opening15.py to train a separate change forecast only when all ten are active and the round continues. At inference switch on the current active count alone. Keep the earlier 17-frame forecast elsewhere. Compare uniform weights, original inverse round length and inverse eligible window count per round. Compare ordinary, relative and XYZ-removed features at epoch 12 with equal mixing against pool18. For the ten-active comparison retain original evaluation weights restricted to the subgroup.

Run checkopening15.py to reproduce [the fixed comparison](development/opening_paired.csv) and verify against [all six checkpoints](development/opening.csv). Across 4,734 eligible windows, the general model scored 0.107983 Brier. The nine specialists scored 0.109317 to 0.113592. All nine also lost ground outside Nuke. Keep the shared model. The paired gain and series counts use all continuing windows, with unchanged predictions elsewhere. Each ten-active column restricts and renormalizes the original weights.

### Coordinate augmentation on unseen maps

Run mapaug15.py after transfer15.py. Fit four 17-frame variants with the same team and map exclusions and seeds as the unaugmented model. Compare standalone forecasts at epoch 12 to avoid introducing map examples through the pool18 blend.

Run checkmapaug15.py to verify the [four training variants](development/mapaug.csv) and compute [paired comparisons](development/mapaug_paired.csv). None individually beat removing absolute XYZ (0.142939). Their equal average scored 0.142508, with the paired gain interval spanning zero. Averaging the ordinary one-frame and XYZ-removed 17-frame models scored 0.141996. That ordering reversed [outside Nuke](development/mapaug_detail.csv), where the augmentation average scored 0.139528 versus 0.139867. Subsets retain the original weights renormalized within each subset. Ensemble sizes differ, and these are exploratory comparisons on development games.

### Shared training with roster-specific adjustments

Run stage15.py. All windows from continuing rounds contribute to a shared history encoder and change forecast. Add a zero-initialized linear adjustment to the logit based on the current roster. Compare all ten active versus fewer, 1–4 versus 5–7 versus 8–10 active, equal versus unequal sides, and the latter two combined. Use the shared-only control at epoch 12 with a 50% pool18 blend.

Run geometry15.paired("stage", "shared", 5) to verify the [grid](development/stage.csv) and generate [paired results](development/stage_paired.csv) and [subgroups](development/stage_groups.csv). Shared-only forecasts exactly reproduced the previous three-seed control across all six checkpoints. All four adjustments raised Brier, by 0.000129 to 0.000469 overall. Joint adjustments by count and balance had the largest loss increase.

### Repeating map transfer

Run maprepeat15.py to compare short and long histories with and without XYZ at epoch 12 using fresh seeds 2215, 2315 and 2415. Recheck the equal mix of ordinary short history and long history without XYZ against each constituent, with the same map and team exclusions. Changing the seeds tests optimization stability on the same development games.

Run checkrepeat15.py after maprepeat15.py, transfer15.py and mapcontext15.py. With the [fresh seeds](development/maprepeat.csv), the mix scored 0.141143 versus 0.142711 for ordinary long history, improving [12 of 16 series](development/maprepeat_paired.csv). Each paired interval against an individual constituent still included zero. The [seed comparison](development/maprepeat_seeds.csv) averages two networks per mixed prediction and one per control.

To control ensemble size, assign three of the six seeds to ordinary short history and the remaining three to XYZ-removed long history. [All 20 allocations](development/maprepeat_equal.csv) scored better than either six-seed constituent, averaging 0.141061 versus 0.141720 and 0.141400. Excluding Nuke, only 7 of 20 beat long history without XYZ. These allocations reuse networks and games. They are a sensitivity check, with no independent replications. The short input still includes derived historical features.

Run mapshort15.py after transfer15.py to complete the missing short-history XYZ ablation with the original seeds. Compare both masked history lengths and their average at equal ensemble size.

### When does a longer history help?

Run masked15.py after the map transfer and local experiments. It verifies the [first short-history block](development/mapshort.csv) and compares [six-seed standalone models](development/masked_paired.csv). With both teams and maps excluded, one frame without absolute XYZ scored 0.140785 versus 0.142384 for ordinary 17-frame history. The series interval for the gain spans zero. With just teams excluded, the ordering reversed (0.136107 versus 0.135039). Training set sizes and three of six seeds also differ between protocols.

Across the [20 equal-size allocations](development/masked_equal.csv) that mix short and long histories with XYZ removed, 11 beat the short model under map and team exclusions. All 20 beat it outside Nuke, and none did on Nuke. With team exclusions alone, none of these mixes beat the selected ordinary long history when each was averaged with pool18 and shifted by +0.1 log odds. Keep the selected forecast. The map exclusion experiments never blend with pool18.

### What transfers in a single frame?

Run mapfeatures15.py after transfer15.py and mapshort15.py. Keep the first three map-transfer seeds and remove absolute XYZ throughout. Separately zero trailing summaries, social features, relational inputs, all derived player channels or the final 16 context channels. Use the one-frame XYZ-removed control for feature comparisons. The default full reference in the training log has 17 frames and includes XYZ.

Run checkfeatures15.py to verify the [training summary](development/mapfeatures.csv) and compare each removal to the [same one-frame model](development/mapfeatures_paired.csv) at 0.142254 Brier. Removing relative geometry and current route distances increased Brier by 0.009870 and hurt 15 of 16 series. Removing social summaries raised it by 0.002659 and hurt 13 series. Both increases persisted [across all three seeds and outside Nuke](development/mapfeatures_detail.csv). Removing trailing player summaries raised Brier by just 0.000150, with a paired gain interval spanning zero. Motion signals remain elsewhere in the input. Removing channels 19–75 together increased loss by 0.036763 across all 16 series. These changes measure what a model can recover after retraining with other features still present.

### Which interactions carry over?

Run maproles15.py with the same seeds and exclusions. Compare removing teammate versus opponent geometry and proximity-weighted activity, removing both groups' geometry, removing route distances and their trailing changes, removing velocity and derived movement summaries, and removing orientation and turning. Masks overlap. Other context, including earlier team travel and player availability, remains visible. Use checkfeatures15.compare("maproles") for the matched comparison.

The [matched comparison](development/maproles_paired.csv) isolates a strong route signal. Removing route distances and their changes increased Brier by 0.010431 across all 16 series. Removing geometry alone increased it by only 0.000230, with an interval spanning zero. Movement removal raised loss by 0.003958 and opponent feature removal by 0.001875, each hurting 14 series. The increase from removing teammate features was 0.000407, with an interval spanning zero. The masks leave redundant information elsewhere, so these results cannot rank the importance of individual players. See [map and seed sensitivity](development/maproles_detail.csv) and [training metrics](development/maproles.csv).

Run roles15.py and then context15.compare("roles", 6) to repeat these removals in the 17-frame model with absolute coordinates under team exclusions. Compare at epoch 12 with the same three seeds and half weight on pool18.

### Local source archive

Run .venv/bin/python studies/chimera15/bundle15.py from the repository root after committing. It writes a revision-specific ZIP in outputs/chimera15 containing the study sources, README, development tables, selected refit dependencies and a SHA-256 manifest. The script verifies the archive and imports the extracted refit in an isolated Python process with local development forecasts. Replays, feature caches, trained parameters and individual forecasts stay outside the archive. Reproduction requires those local development inputs and the existing environment.

Run roledirection15.py after rate15.py, then checkroles15.py. At [matched checkpoints](development/roles_paired.csv) removing route summaries raised long-history change Brier by 0.003093 and hurt 14 series. Removing movement features raised loss by 0.000671 and hurt 12. Both effects persisted outside Nuke. The direction task has only 2,450 eligible observations. All six direction intervals included zero, even though some features were clearly useful for change detection. The change comparison uses three seeds with a 50% blend before calibration. Direction uses the six-seed 25% blend with a +0.15 log-odds adjustment. See [change grid](development/roles.csv), [subgroups](development/roles_groups.csv) and [uncalibrated direction grid](development/rolesides.csv).

### Learned pair trajectories

Run trajectory15.py. The shared player encoder sees 17 timestamps. At five of these times each ordered pair contributes relative geometry, projected motion, orientation and velocity agreement to a small neural network that adjusts the four attention heads before team pooling. Compare zero input, current snapshot, motion and orientation history without distance or team features, and complete trajectory. The zero-initialized final layer starts from ordinary attention. Synthetic checks cover within-team permutation, baseline agreement, partial rosters and gradient flow. Compare epoch 12 against the matched zero control and the original replicate, with 50% pool18 weight.

### Player transitions and team advantage

See [research papers and experimental rationale](literature.md). Run transitions15.py on the existing caches to fit the 17-frame model at epoch 12 with three seeds. Compare no auxiliary supervision, teammate-shuffled labels, future active status, full player transitions and feedback of predicted transition probabilities. Match the 50% pool18 blend and examine performance outside Nuke. Retain the main change loss for every continuing window even if the next observation cannot be linked.

Run checktransitions15.py to compare team outcomes and test attribution of player states. Among active teammates with distinct observed future classes, compare the sum of the two correct log probabilities against the sum after exchanging their labels. Score ties as half. Average pairs per window, then weight eligible windows by round and series. Evaluate future activity status separately from movement among those still active. This comparison tests assignment accuracy conditional on the observed classes. It cannot establish an individual player's causal effect on team advantage.

### Can individual forecasts explain the team outcome?

Run counts15.py after the selected refit and transitions15.py. It assumes independent status predictions and computes a count distribution per side, then tests a fixed 25% probability mixture with the selected three-outcome distribution. The direction of the observed count difference agrees exactly with all 27,443 linked development and extra training labels. Report linked and unlinked results separately, since missing later observations can be informative.

Run scene15.py for a separate model trained through this count calculation. At epoch 12 compare the single-component control, four components with marginal player supervision, four with joint supervision and a joint active-status control. Each receives a three-outcome log loss and half weight on mean player log loss when labels are linked. All models use the same three seeds and team exclusions. The single-component version uses only the first branch and therefore has less effective capacity. The marginal and joint variants have identical capacity. The [research notes](literature.md) explain the alternatives.

Run checkscene15.py after scene15.py and reproduce15.py. Compare each probability vector alone and at 25% weight with the selected continuing outcome forecast. Derive the conditional direction probabilities after mixing. Use three-class Brier and log loss as well as separate change and direction comparisons.

### Pair trajectory results

Run checktrajectory15.py to verify the [checkpoint grid](development/trajectory.csv) and produce [subgroup](development/trajectory_groups.csv), [paired](development/trajectory_paired.csv) and [outside-Nuke comparisons](development/trajectory_detail.csv). At epoch 12 the motion-only adjustment reduced Brier by 0.000194 in the three-seed blend, improving eight series. The gain interval included zero and loss rose by 0.000110 outside Nuke. Full pair history raised overall loss by 0.000201. Keep ordinary attention. The zero adjustment and ordinary controls differ by less than one billionth in Brier, so the sign counts for that contrast have no practical meaning.

### Player-level results and a stronger change forecast

The [player assignment test](development/transitions_players.csv) distinguished which of two teammates made which movement at five seconds in 74.26% of weighted comparisons versus 61.78% after shuffling the training labels. This test uses surviving teammates with different movement labels. Predicting which one remained active when their status differed scored 81.11%. Yet full transition supervision raised change Brier by 0.000939 versus the matched no-auxiliary control. See [training results](development/transitions.csv) and [paired comparisons](development/transitions_paired.csv).

[Independent player probabilities](development/counts.csv) gave weak direction estimates. Missing follow-up was informative. In 162 unlinked continuing windows, the weighted change rate was 62.18% versus 24.12% in 11,618 linked windows. All continuing windows remain in team evaluation. Future linkage is unavailable at inference.

The [four-component model](development/scene.csv) with marginal supervision improved [three-class Brier](development/scene_three.csv) at 25% weight but [direction loss rose](development/scene_paired.csv). Run sceneblend15.py to keep direction and round ending unchanged and mix only the probability of change. This exploratory adjustment improved [change Brier](development/scene_change.csv) from 0.132384 to 0.131959 and [five-outcome Brier](development/scene_endpoint.csv) from 0.343500 to 0.342741. Thirteen of 16 series improved on the latter, with a gain of 0.000699 outside Nuke. Recall at a retrospective two-thirds precision floor rose from 42.41% to 44.38%. This comparison was selected on the development series.

Run repeatscene15.py then sceneblend15.main("repeatscene") to check fresh seeds 2515, 2615 and 2715. Hold the 25% change-only weight fixed. Compare marginal player supervision against shuffled teammate labels, status-only targets, no auxiliary loss, joint supervision and one component. The earlier selected forecast remains the reference during replication.

### Replicating the scene model

The [second seed block](development/repeatscene.csv) produced [change Brier](development/repeatscene_change.csv) of 0.131889 and [five-outcome Brier](development/repeatscene_endpoint.csv) of 0.342762 with the fixed update. The initial block scored 0.342741. Both improved 13 series. Run sixscene15.py for the pooled estimate and [all 63 seed subsets](development/sixscene_seeds.csv). Every subset improved on the earlier 0.343500 reference. These comparisons share training data and evaluation games.

The six-seed update improved five-outcome loss by 0.000841 versus the earlier forecast, including 0.000755 outside Nuke. With fresh seeds, marginal supervision beat no auxiliary loss by 0.000527. The advantage over shuffled labels was 0.000285, with a descriptive interval of −0.000173 to 0.000747. Stronger player assignment and better team loss do not establish that assigning labels to the right player explains the improvement.

### Predicting the masked end of a player history

Run prefix15.py followed by sceneblend15.main("prefix"). Predict the final five seconds from the first seven observations of each history using the same scene model. The second forward pass uses no shared context and derives player availability at the earlier cutoff. Compare a duplicated ordinary batch against reduced or equal weight on the earlier task and shuffled teammates. Use the original three seeds and 12 epochs. Keep inference unchanged.

Run checkextra15.py to compare the [prefix models](development/prefix.csv) to both matched controls. The duplicated ordinary batch scored 0.342535 [five-outcome Brier](development/prefix_endpoint.csv). Light prefix supervision scored 0.342562, while equal weight scored 0.343045. All [paired intervals](development/prefix_matched.csv) included zero. See also [change loss](development/prefix_change.csv) and [matched change comparisons](development/prefix_matched_change.csv). These results do not establish a benefit from masked history.

### Refit and sensitivity

Run auditscene15.py after refitscene15.py and both scene grids. The six refitted networks exactly reproduced all 223,128 development class probabilities. Both five-outcome and change Brier improved over pool18, calibration-only offsets and the earlier selected forecast under [every single series, team, map or fold omission](development/sixscene_omit.csv). These checks remove observations from scoring without retraining. They reuse the same folds.

The six-seed model [underpredicted change](development/sixscene_calibration.csv) by 1.00 percentage point on average. Its weighted absolute gap over [ten probability bins](development/sixscene_bins.csv) was 1.19 points, up from 0.98 for the earlier selected forecast. Subgroups retain the original weights renormalized within the subset.

### Agreement between dropout samples

Run consistency15.py and then sceneblend15.main("consistency") and checkextra15.main("consistency"). Use the second block of seeds and the same duplicated batch for every model. Compare no additional loss against unit-weight symmetric KL on three count outcomes, average player state distributions over active players, or both. Keep the fixed 25% change-only update.

The [consistency runs](development/consistency.csv) did not improve on a single ordinary pass with the same seeds. The player penalty lowered [five-outcome Brier](development/consistency_endpoint.csv) by only 0.000038 versus duplicate training. All [paired intervals](development/consistency_matched.csv) included zero. See [change results](development/consistency_change.csv) and [matched change comparisons](development/consistency_matched_change.csv). Retain the single-pass scene model.

### Can the model distinguish similarly positioned teammates?

Run matchedplayers15.py after transitions15.py. Restrict the five-second assignment test to teammates whose nearest opposing route lengths differ by at most 150 game units and whose displacement magnitudes over the previous second differ by at most 50 units. [Among 5,344 movement pairs](development/matchedplayers.csv) with different future classes, weighted correct assignment was 63.50% versus 56.34% for the shuffled-label control. The difference favored correct labels in 15 of 16 series. Among 694 pairs differing in future availability, accuracy was 59.56% versus 55.12%. The matching tolerances are exploratory. Different locations, orientations, previous actions and team situations can still distinguish the players. Pair counts include repeated observations.

Run rank15.py followed by checkrank15.py to retrain the 17-frame change model with the history of either the nearest or farthest player on each side masked. Rank active players by their current shortest opposing route. Skip a side if it has fewer than two active players or either extreme is tied. Compare removing all direct history except side and availability, activity features only, or route features only. Other players and shared context still include information about masked players. Use the three replicate seeds at epoch 12 and a 50% pool18 blend.

In the [matched rank comparison](development/rank_paired.csv), hiding the nearest player's direct history on each eligible side raised change Brier by 0.001686. Hiding the farthest raised it by 0.000475. Removing activity channels alone from the farthest players raised loss by 0.000818 and hurt 14 series. The corresponding near-player increase was 0.000198. All three direct near-versus-far intervals included zero. Those estimates cannot establish which role contributes more. See the [checkpoint grid](development/rank.csv) and [activity subsets](development/rank_groups.csv).

### Assignment supervision

Run assignment15.py then checkassignment15.py after scene15.py. At five seconds, apply an extra pairwise logistic loss with weight 0.25 to the scene model. Compare movement among players remaining active, active status only, all distinct states, and no extra loss. Average eligible teammate pairs within windows. Windows with no such pairs receive zero ranking loss. Keep the original three seeds and 25% change-only update. Compare the control to the earlier marginal scene model before analyzing correct assignments on all eligible pairs and the route and displacement subsets.

[Ranking movement assignments](development/assignment_players.csv) raised five-second movement assignment accuracy from 73.88% to 74.32%, with gains in 14 series. Ranking availability raised correct status assignment from 79.68% to 80.97%. None of the three variants beat the unmodified scene model on [five-outcome Brier](development/assignment_matched.csv). Keep the unmodified model. See [training results](development/assignment.csv), [change](development/assignment_change.csv), [endpoint](development/assignment_endpoint.csv) and [matched change comparisons](development/assignment_matched_change.csv).

### Missing follow-up and change direction

Run linkage15.py. Of 2,450 observed changes, 91 lacked a linked player observation five seconds later. The weighted T-favorable fraction was 14.47% in this subset versus 45.81% among linked changes. The [direction loss breakdown](development/linkage.csv) shows the standalone scene model trails the leading forecast by 0.01405 overall. Only about 0.00127 of that gap comes from the unlinked subset. Missing follow-up is informative, but most of the loss gap arises on linked examples. This is a retrospective analysis only.

Run conditional15.py and then checkconditional15.py. Starting from the first three-seed marginal scene model, add conditional direction log loss at unit or triple weight, binary log losses for both directional events, or the equal average of the two unit-weight objectives. Compare conditional direction alone and mixed at 25% with the leading direction forecast, holding change and ending probabilities fixed. The separate change-only comparison keeps the earlier 25% update protocol.

None of the [four extra losses](development/conditional.csv) beat the [ordinary scene model for direction](development/conditional_direction.csv). Mixing them into the leading direction forecast raised [five-outcome Brier](development/conditional_direction_endpoint.csv) by 0.000355 to 0.000574. The [change-only](development/conditional_change.csv) and [five-outcome](development/conditional_endpoint.csv) comparisons also favor the ordinary marginal model trained with the same seeds.

Run directiongap15.py to break down the [standalone scene direction loss gap](development/directiongap.csv). Equal rosters account for 0.00814 of the 0.01405 difference versus the leading direction model. With all ten active the scene prediction averaged 39.23% T-favorable versus 39.58% observed, yet that subgroup still accounts for 0.00618 of the loss gap. Matching the average probability alone cannot fix the errors within a subgroup. Each breakdown uses original weights, and rows from different breakdowns overlap.

### Shared player states on excluded maps

Run mapscene15.py then checkmapscene15.py to fit the four-component marginal model on the 29 map and team splits. Compare one versus 17 frames with and without XYZ. Use the same seeds and 12 epochs as transfer15.py, mapcontext15.py and mapshort15.py. Compare each scene estimate to a direct predictor with matched inputs, then mix at 25% with that direct predictor. Neither model sees any training observation from the evaluated map or teams. The approximate routes still use map geometry.

The [scene model](development/mapscene.csv) reduced standalone change Brier across all four input settings. For full histories the [25% mixture](development/mapscene_paired.csv) reduced loss from 0.144878 to 0.142535, improving all 16 development series. The one-frame scene model without XYZ scored 0.139730. Every [three-network allocation](development/mapscene_equal.csv) replacing one or two direct forecasts with corresponding scene forecasts improved on the matched direct ensemble. These comparisons share observations and model fits. See [map results](development/mapscene_detail.csv). Run mapsceneagain15.py followed by checkmapscene15.main(repeat=True) for the second block of matched seeds.

### Sharing movement history with a separate direction head

Run dual15.py to compare four ways of combining training gradients. A common player encoder supports the scene count forecast and a separate team score difference. Only changed windows contribute to the direction loss. Normalize its context and inverse round counts using changed training examples within each fold. Weight the loss to compensate for its smaller sample. The count component uses all continuing training windows. Compare the direction head alone and at 25% with the leading direction forecast. Also compare the 25% change-only update against the original scene model. All variants use 12 epochs and seeds 315, 415 and 515.

### Repeating transfer and checking disagreement

The [second training block](development/mapsceneagain.csv) reduced change Brier with the full 25% mixture from 0.142711 to 0.140469. The improvement held in [15 series](development/mapsceneagain_paired.csv). All [equal-size allocations](development/mapsceneagain_equal.csv) again beat their direct controls. See [map results](development/mapsceneagain_detail.csv).

Run shift15.py after both map transfer blocks. Across six seeds, full-history standalone scene Brier was [0.139576 on excluded maps](development/shift_metrics.csv), compared with 0.133865 on team exclusions alone. Mean standard deviation across seeds was slightly lower on excluded maps (0.0558 versus 0.0567). Three of six seed identities and the quantity of training data also changed. The [25% blend](development/shift_paired.csv) improved on direct forecasting in at least 15 of 16 series for each input setting. The [higher disagreement half](development/shift_spread.csv) within forecast bins scored 0.15593 on excluded maps versus 0.12266 for lower disagreement with the full scene model. This association cannot determine whether a new map is unfamiliar.

Run localscene15.py then checklocalscene15.py for the three alternatives to ordinary long histories in the team-excluded scene component. Compare all six seeds at 25% change-only weight, then hold ensemble size fixed by replacing three of the six full-history networks in every possible allocation.

### Results from the shared direction head

Run checkdual15.py to measure [gradient alignment](development/dual_angles.csv) and the separate effects of changing [direction](development/dual_direction.csv) or [change probability](development/dual_change.csv). In ordinary joint training, 22.61% of batches had opposing gradients on the shared parameters. Neither projection improved on ordinary joint training for five-outcome Brier. Every direction blend increased loss versus the leading direction forecast. Stopping the direction gradient reduced [five-outcome loss](development/dual_endpoint.csv) by 0.000319 versus the original three-seed scene update for change, with an interval spanning zero. The additional head also changes dropout draws and shared gradient clipping. Keep the six-seed forecast.

The [team-excluded scene grid](development/localscene.csv) favored long history for [change Brier](development/localscene_change.csv). Removing absolute XYZ from long histories reduced [five-outcome loss](development/localscene_endpoint.csv) by only 0.000020, improving seven series. No [equal-size allocation](development/localscene_equal.csv) replacing half of the ordinary long histories with ordinary short histories improved on all long histories. Keep the existing full inputs.

### Sensitivity to change calibration

Run scenetemp15.py for fixed shifts of ±0.05 and ±0.10 on the change log odds and temperatures 0.9 and 1.1. The +0.10 shift raised [recall](development/scenetemp_change.csv) from 46.23% to 49.68% at 0.5 and reduced precision from 65.56% to 64.64%. All transforms preserved average precision. The largest reduction in [five-outcome loss](development/scenetemp_endpoint.csv) was 0.000128 at +0.05 with eight improved series. Keep the current forecast. These are sensitivity checks on previously explored games.

### Direction transfer within training folds

Run adapt15.py and checkadapt15.py after the compact refits. Pretrain the scene encoder only on the corresponding training fold and transfer the embedding, recurrent layer and attention into the direction scorer. Each schedule uses eight epochs on changed windows and the same six head seeds. Compare scratch training, frozen features, immediate full fine-tuning, four frozen epochs followed by four trainable epochs, and a smaller encoder learning rate. Hold the direction blend weight at 25% with pool18 and the log-odds shift at +0.15.

The scratch model and pretrained scene outputs reproduced the earlier fits. Scratch [direction Brier](development/adapt_direction.csv) was 0.206964. Frozen, immediate, delayed and slow adaptation scored 0.208639, 0.211238, 0.209688 and 0.209294 respectively. Each increased [five-outcome loss](development/adapt_endpoint.csv).

### When a stable count masks a change in round value

Run valuepath15.py after the scene comparison. Across 11,618 [linked development windows](development/valuepath.csv), the mean absolute five-second movement of the pool18 T win estimate was 7.27 percentage points with equal nonzero losses (390 windows) and 1.64 with no losses (8,869). With a T or CT count gain, mean signed movement was +19.78 or −16.05 points respectively. These are model revisions conditional on a continuing round and a linked next state. The forecast groups use change probability cutoffs of 0.25, 0.50 and 0.75. No subsequent forecast enters the inputs.

Run value15.py and checkvalue15.py after earlywin15.py. Use the observed round winner in epoch one. From epoch two, mix the outcome with the previous epoch's win probability five seconds later at 50% or 80%, or ten seconds later at 50%. Use only linked rows within each training fold. Keep the observed target elsewhere. The self control uses the current prediction on the same eligible rows as the five-second treatment. Compare six seeds at epoch five with a 25% weight against pool18.

Run equal15.py to compare three matched seeds with zero, half or full weight on the conditional log loss of whether stable counts involve equal nonzero losses. Compute the probability of no losses from all active players within each shared situation before averaging. Apply the added objective only to stable training windows with a linked next state.

The [round-win experiment](development/value.csv) reproduced the observed control exactly. At epoch five the [paired comparison](development/value_paired.csv) gave 0.152568 for the five-second teacher, 0.152567 for the current-state teacher and 0.152640 for pool18. Both teachers improved only six series over pool18. Keep pool18.

Run repeatequal15.py and checkequal15.py to repeat the stable-label test and pool the seed blocks. For just the first block, call checkequal15.main(False). Full weight reduced first-block [four-outcome Brier](development/equal_fine.csv) from 0.341646 to 0.337040 on linked windows. [Standalone change Brier](development/equal_binary.csv) fell from 0.135341 to 0.133300 across continuing windows. With a fixed 25% change mixture, [five-outcome Brier](development/equal_endpoint.csv) fell from 0.342741 to 0.342241 in the first block, improving 13 series. The paired interval for this last gain includes zero. These comparisons use three matched seeds per model on reused development games.

Run jointcount15.py to additionally distinguish losses on both teams within each direction, or the exact pair of team losses at half or full conditional weight. The model derives all 36 count probabilities from the ten player forecasts in each situation. The script verifies that summing over count pairs recovers the three coarse outcomes.

### Testing dependence between players

Run checkfine15.py jointcount after both stable-label blocks and jointcount15.py. Across three matched seeds, marking reductions on both teams achieved [standalone change Brier](development/jointcount_change.csv) of 0.132865 compared with 0.133427 for the half-weight stable split. The [combined gain](development/jointcount_endpoint.csv) of 0.000153 had a series bootstrap interval spanning zero. Keep the six-seed stable split for now.

Run fineplayer15.py then checkfine15.py fineplayer to test the same half-weight count objective with movement, shuffled movement, status only and no auxiliary labels. Shuffling preserves team loss counts. Run coupled15.py then checkfine15.py coupled for a second test. The independent control adds the mean negative log probability of each player in a pair. The joint version computes the probability of both observed states in the same shared situation before averaging over situations. Divide by two to give comparable weight per player. No future player state is supplied at inference. For player comparisons, reference_wins counts series favoring the reference.

### How many of the ten states can the model forecast?

Run roster15.py partial shuffle after the corresponding fineplayer15.py runs. Across [4,732 linked windows with ten active players](development/roster.csv), the most probable five-second state per player was correct for 5.16 of ten on average, versus 4.68 with shuffled training labels. At least eight were correct in 11.96% versus 8.42%. All ten were correct in only 0.40% for either model. In the 658 windows with a count advantage change, the average fell to 4.48 versus 3.94. The five states are inactivity, near-stationary, closing, widening and other movement. These labels give limited information about intent.

A separate diagnostic provides each team's true unordered set of future states. Multiply the individual forecast probabilities for every assignment within each team, then score whether both best assignments are correct. Account for duplicate labels and distribute credit equally across ties. Exact assignment reached 11.67% versus 5.66% with shuffled training labels and 2.04% under uniform assignment. For changed windows the scores were 10.15%, 2.92% and 0.86%. The bits column reports the log base two ratio of normalized probability assigned to the correct assignment over uniform probability. These conditional results use outcome information unavailable for direct forecasting. Each subset is weighted independently by series and round.

### What player supervision contributes

Against shuffled labels, correct movement supervision improved [teammate assignment](development/fineplayer_players.csv) from 66.72% to 73.75% across 91,286 pairs with distinct movements. The improvement held in all 16 series. Among the 5,344 pairs matched on recent displacement and route distance, it rose from 58.32% to 62.43%. The [combined change forecast](development/fineplayer_change.csv) improved from 0.131783 to 0.131529. [Five-outcome Brier](development/fineplayer_endpoint.csv) fell from 0.342548 to 0.342211, with a paired series interval for the gain from 0.000001 to 0.000682. The advantage over no auxiliary labels remained uncertain. All intervals are descriptive given repeated comparisons on these series.

Run motiongain15.py after fineplayer15.py. On [11,618 linked windows](development/motiongain.csv), compare four-way movement Brier conditional on remaining active with the improvement in team change Brier, both relative to shuffled training labels. The windows with larger within-team variation in movement predictions saw greater movement gains (0.06188 versus 0.03334) and slightly smaller team gains (0.000231 versus 0.000329). Split at median variation within each earlier change probability decile and full versus reduced roster group. The retrospective split by whether movement loss improved also gave similar team gains in both groups. These results do not identify the effect of any individual movement on advantage.

The [paired objective](development/coupled_players.csv) changed teammate assignment from 74.07% to 74.14% against the independent control. Neither the [change mixture](development/coupled_change.csv) nor the [five-outcome forecast](development/coupled_endpoint.csv) improved consistently. Keep the earlier model.

Run mapfine15.py and checkmapfine15.py after both map transfer blocks for six matched seeds with the evaluation map and teams omitted. Run permutation15.py for exact assignment training with weights 0.1 and 0.4 on all known states, and 0.4 on movements among continuing players. The loss normalizes over all 120 assignments per team, accounting for duplicate labels and unavailable slots. The ordinary count and movement targets stay in place.

### Testing the finer forecast on unseen maps

With the map and both teams omitted from fitting, the [six-seed change mixture](development/mapfine_paired.csv) improved over a matched direct forecast in all 16 series and [all eight maps](development/mapfine_maps.csv), from 0.142384 to 0.140318. Against the preceding scene mixture, the additional gain was just 0.000145 and its interval includes zero. These are development comparisons.

Run mapmix15.py after both map scene blocks and mapfine15.py. On those same exclusions the [average of twelve fits](development/mapmix_paired.csv) across two models achieved 0.137987. One used only the last frame with absolute coordinates removed (0.138651), the other full histories and the finer count label (0.138892). Keeping the total at six fits, [all twenty equal splits](development/mapmix.csv) improved on the last-frame baseline. These splits share models. They are a sensitivity check, not independent trials. Input history, coordinate availability and the training loss all vary together.

### Whole-team assignment and intermediate states

Run repeatpermutation15.py after permutation15.py, then checkpermutation15.py. The latter verifies both the control predictions and mean player probabilities. The team comparisons show both seed blocks and their combination. Roster and teammate comparisons use the combined six seeds. Passing first to the checker limits it to the first three seeds.

Run midstate15.py then checkpermutation15.py midstate for a matched three-seed comparison adding a two-second state prediction for each active player with weight 0.25. Compare the control with shuffled labels, actual labels and a conditional likelihood sharing the same situation across both horizons. Five-second labels enter the conditional loss only during training. The checker verifies that the unused head reproduces the earlier five-second control.

The six-seed strong assignment loss improved [teammate movement assignment](development/permutation_pairs.csv) from 73.75% to 74.41% in all 16 series. The [direct player count](development/permutation_roster.csv) rose from 5.16 to 5.19 correct per ten. Its [five-outcome Brier](development/permutation_endpoint.csv) worsened from 0.342211 to 0.342359. See [change comparisons](development/permutation_change.csv). A separate two-second task also improved [player forecasts](development/midstate_roster.csv) and [matched movement assignment](development/midstate_pairs.csv) while increasing [five-outcome loss](development/midstate_endpoint.csv) and [change loss](development/midstate_change.csv) across three seeds. Keep the original team model.

### Combining player and team forecasts

Run reconcile15.py after the fine and assignment models. The team forecast supplies the probability of each change direction conditional on continuation. For each of 1,024 possible inactivity patterns, compute the product of individual probabilities. Exclude changes to players already inactive. Rescale each direction's mass to match the forecast, then recover individual probabilities from the adjusted joint distribution. The script checks that the distribution sums to the team forecast and that replacing the target by the original masses recovers the input probabilities. This replaces the original latent dependence structure with a new joint approximation. Only the joint distribution has the specified team probabilities.

Across 11,618 linked development windows, [five-state player Brier](development/reconcile_loss.csv) fell from 0.619704 to 0.616123 with the stronger assignment model and adjustment. This improved [all 16 series](development/reconcile_gain.csv). Adjustment alone on the stronger model improved 14 series. In 4,732 full-roster windows, [direct forecasts](development/reconcile_roster.csv) averaged 5.20 correct of ten, with all ten correct only 0.48% of the time. See [matched pairs](development/reconcile_pairs.csv). This uses a second six-seed model and leaves the leading team forecast unchanged. The team column in the loss table scores three conditional outcomes on linked windows only.

Run mapshortfine15.py after mapfine15.py and then checkmapshortfine15.py to separate history length and absolute position inputs under the same fine objective. Compare with earlier mapscene and mapsceneagain fits. The four settings share the same six seeds and map plus team exclusions.

### Player forecast calibration and failure cases

Run playercal15.py after reconcile15.py. Within each linked window, give each currently active player equal weight. Across windows use the usual series and round weights. On the stronger adjusted model, [mean top confidence](development/playercal_grid.csv) was 52.69% and accuracy 52.10%. The weighted absolute calibration gap in ten confidence bins was 0.59 points overall and 1.63 points when also grouped by predicted state. All four temperatures tested on the movement probabilities raised player Brier loss.

[State recall](development/playercal_states.csv) was 71.26% for closing, 62.86% for near-stationary and 35.19% for widening. The residual movement class accounted for 10.03% of observed states and received 9.90% mean probability. It ranked first on only 0.72% of forecasts. Recall for that class was 4.35% and [49.83% of its examples](development/playercal_confusion.csv) were classified as closing. This residual class covers players who moved at least 100 units while the route distance changed by at most 100 units. It combines potentially different behaviors. Counts in the state table refer to predictions, and top_two denotes how often the observed class ranked first or second.

Run localfine15.py and checklocalfine15.py to compare the same input ablations on ordinary team exclusions. Hold the change mixture fixed at 25%. Compare each six-seed input model with mixtures across inputs, and separately check all 20 ways to replace three of the six full histories with a different input at the same seeds.

### How much history transfers?

Under joint map and team exclusions, removing absolute XYZ channels from the full history lowered [change Brier](development/mapshortfine_paired.csv) from 0.138892 to 0.137579. Ten of 16 series improved. Keeping only the most recent frame without XYZ scored 0.138180. The average of both relative-input forecasts reached 0.137506, with an uncertain gain over the earlier mixture. [Full-roster scores](development/mapshortfine_roster.csv) varied little across inputs. Other features can still encode location.

Under team exclusions alone, omitting XYZ from full histories reduced [five-outcome Brier](development/localfine_endpoint.csv) by 0.000035 and [change Brier](development/localfine_change.csv) by 0.000038. Both intervals span zero. In [every equal-size mixture](development/localfine_equal.csv) replacing three full histories with the last frame while retaining XYZ increased five-outcome Brier. [Player forecasts](development/localfine_roster.csv) averaged between 5.15 and 5.17 correct of ten. Retain the full input for the main forecast.

Run distance15.py then checkdistance15.py after the assignment controls. Three matched seeds predict displacement below 300, from 300 to below 600, or at least 600 game units with loss weight 0.25. Score only players still active after five seconds with displacement at least 100. Compare supervision restricted to residual movements, supervision within each movement class, and one shared classifier. Future labels only enter the training loss.

### Final movement comparison

With three matched seeds, displacement supervision within each movement class lowered [five-state player Brier](development/distance_player.csv) from 0.622308 to 0.619721. Fifteen series improved. Residual movement recall rose from 3.28% to 3.98%. [Team loss](development/distance_endpoint.csv) rose slightly from 0.342359 to 0.342477. See the [full-roster diagnostic](development/distance_roster.csv).

Run verifyplayers15.py after the distance, assignment, reconciliation and compact refit runs. It checks the six refitted scene predictions against both original blocks and holds team probabilities fixed across the player forecasts. Replacing three of the six assignment models with distance models increased [adjusted player loss](development/verifyplayers_loss.csv) from 0.616123 to 0.616286, with five series improving. [Correct states per full roster](development/verifyplayers_roster.csv) fell from 5.20 to 5.19. Retain the six assignment models for player forecasts.

### Conditioning movement supervision on advantage changes

Run testevidence15.py, evidence15.py and then checkpermutation15.py evidence after the first assignment control. Retain the stable-label split and add an auxiliary loss with weight 0.25. The marginal control scores each continuing player's movement given survival. The two conditional variants additionally use the training window's count outcome to weight the four possible situations. Within each situation, force the player to survive and sum over the possible inactivity counts for the other players. The detached variant stops gradients through these weights. The joint variant lets the movement loss update both movement predictions and situation weights. The test enumerates all outcomes for three active players and checks agreement with the analytical loss, team symmetry, missing labels and finite gradients.

Compare each variant against the same three seeds without the extra loss and compare both conditional variants against the marginal control. Evaluate on the original eight team-excluded development folds. At inference, all models see only information available at the forecast tick.

The marginal movement loss increased [direct five-second player accuracy](development/evidence_roster.csv) from 5.138 to 5.184 correct states per full roster, and improved [movement assignment](development/evidence_pairs.csv) from 73.72% to 74.10%. [Combined change Brier](development/evidence_change.csv) fell from 0.131658 to 0.131589 for these three seeds. The [five-outcome gain](development/evidence_endpoint.csv) was only 0.000073, with eight improved series. Both [conditional versions](development/evidence_matched.csv) trailed the extra marginal movement loss on nine series. Keep the existing six-seed model.

### When a change appears

Run pathaudit15.py after the stable-label experiments. Compare the sign of the change in active player count difference from the forecast tick to two seconds and to five seconds. Among [11,618 linked windows](development/pathaudit.csv), 1,357 had unchanged net counts at two seconds and changed counts at five seconds. These windows represented 13.75% of weighted observations and 42.61% of weighted squared error. At a threshold of 0.5 the existing model flagged 36.42% of these changes, versus 61.03% for changes with the same sign at both horizons. These retrospective categories cannot be observed at prediction time. Events between snapshots can cancel.

Run timing15.py and checkpermutation15.py timing. Within a latent situation, predict which five-second inactivity transitions occurred by two seconds. Compare three seeds with true timing, a training batch control that rotates timing labels across eligible player slots, a two-second team count loss, and both true losses together. Use the same five-second forecast at inference. The auxiliary weights are 0.5 for individual timing divided by the number of known player states and 0.25 for the earlier team outcome. Unlinked rows contribute neither auxiliary loss.

Using both timing losses in the first three seeds reduced [combined change Brier](development/timing_change.csv) from 0.131658 to 0.131472, improving 11 series. The gain interval crosses zero. [Five-outcome loss](development/timing_endpoint.csv) fell from 0.342359 to 0.342176 and the [rotated-label comparison](development/timing_matched.csv) remained uncertain. The [full roster](development/timing_roster.csv) increased from 5.138 to 5.151 correct states on average, with slightly worse [teammate movement assignment](development/timing_pairs.csv). On [late changes](development/firsttiming_paths.csv), the combination reduced Brier by 0.001725. Either timing loss alone increased it. Use checktiming15.py firsttiming to reproduce this breakdown. Contribution is the weighted share of the absolute Brier reduction in linked windows, with negative values for deterioration.

Run repeattiming15.py and checktiming15.py to repeat the comparison with three more seeds. Run countpath15.py and checktiming15.py countpath for the joint distribution of the early and final signs. A player can stay active, become inactive early or become inactive late. Build an eleven-by-eleven probability grid by adding one player at a time, then sum into three signs per horizon. Compare conditional log loss weights 0.25 and 1, and 0.25 with individual timing supervision. The self-test checks both marginals, team symmetry, gradients and all 27 outcomes for a three-player example.

### Replication and timing sensitivity

The second block reversed the [overall change gain](development/repeattiming_change.csv) from +0.000185 to −0.000028. Across six seeds, the model with both timing losses reached 0.131444 versus 0.131529 with neither, improving eight series. [Five-outcome Brier](development/repeattiming_endpoint.csv) was 0.342141 versus 0.342211. The reduction on [late changes](development/repeattiming_paths.csv) persisted in both blocks, but the combined model gave back much of the gain on windows stable at both times. Keep the existing forecast. The additional joint count path losses did not consistently improve [change](development/countpath_change.csv), [five-outcome](development/countpath_endpoint.csv) or [late change](development/countpath_paths.csv) scores in the first block.

Run timingcal15.py after repeattiming15.py. The [weighted isotonic decomposition](development/timingcal_decomposition.csv) shows a small increase in discrimination from 0.055234 to 0.055336, alongside slightly greater miscalibration. Keeping the timing model's ranking and [matching the control's score distribution](development/timingcal_rank.csv) retained 0.000071 of the 0.000085 Brier improvement. Intervals include zero. These are retrospective diagnostics on the same development games.

Run splittime15.py then checktiming15.py splittime to move the intermediate observation from two seconds to one, three or four seconds. Run interval15.py then checktiming15.py interval to model the first inactive observation in one of five one-second intervals conditional on inactivity at five seconds. Compare timing likelihood, the mean team loss over the four intermediate horizons and their combination. The primary forecast always uses the original five-second probabilities.

### Testing late changes at a common false-positive rate

The first three seeds with a one-second split scored 0.131545 on [change Brier](development/splittime_change.csv) versus 0.131658 without timing. [Five-outcome Brier](development/splittime_endpoint.csv) improved on eight series. The one- and four-second splits improved [late change loss](development/splittime_paths.csv) while worsening loss on windows stable at both snapshots. All five-bin timing objectives increased [change loss](development/interval_change.csv), [five-outcome loss](development/interval_endpoint.csv) and [late change loss](development/interval_paths.csv) on average. Run repeatsplit15.py followed by checktiming15.py repeatsplit to extend the split comparison to six seeds.

Run latecurve15.py to compare the two-second objectives on the 11,618 linked windows. At the control's 8.07% false-positive rate, [interpolated late recall](development/latecurve.csv) was 36.56% for the control and 36.64% with both timing losses. The negative class is all 9,259 windows with unchanged count difference at five seconds. The late curve omits other positive windows. The interpolated operating point may differ slightly from the fixed threshold at a vertical step of the ROC curve. Mean recall integrates over false-positive rates from zero to 10% and divides by 0.10. These are retrospective comparisons. Run latecurve15.py repeat for all split times.

Run latepair15.py, checktiming15.py latepair and latecurve15.py pairs for matched three-seed ranking comparisons. The added loss has weight 0.1. Compare all linked changes, late changes only, and late changes paired with the highest-scoring tenth of stable training examples in each batch. Both members of each pair contribute to the loss. Evaluation always uses history alone.

### Timing replication and movement context

Across six seeds the one-second split reduced [late change Brier](development/repeatsplit_paths.csv) from 0.402737 to 0.398566, yet the [overall change gain](development/repeatsplit_change.csv) was only 0.000037 and the [five-outcome gain](development/repeatsplit_endpoint.csv) was 0.000003. The three- and four-second splits increased both overall losses. See the [matched ROC points](development/splitcurve.csv).

Run lateboot15.py and lateboot15.py split to compare recall at 5%, 8% and 10% false-positive rates. Recompute the interpolated ROC point in each of 5,000 paired series resamples. At 8%, [two-second timing](development/lateboot_timing.csv) raised late recall by 0.35 percentage points, with an interval from −0.79 to +0.98 points. At 10% the effect reversed. [Other split times](development/lateboot_split.csv) gave no convincing improvement at 8%. Use lateboot15.py pairs for ranking comparisons.

Run latecontext15.py for [historical activity groups](development/latecontext.csv). Roster groups encode ten active players as two points and at least half of active players moving 100 or more units over the previous second as one point. With all ten active, late recall was 21.37% below that movement threshold and 43.18% above it. False-positive rates also differed at 3.17% and 5.85%. The recent group indicates a player becoming inactive within the preceding two seconds. These group differences do not establish causation.

Run onset15.py then checktiming15.py onset to test movement prediction over five one-second intervals. For each player still active at the end of an interval predict whether displacement was at least 100 units. Compare against predicting changes in that movement indicator since the preceding second and against permuting whole motion sequences among teammates still active at five seconds. The additional loss averages known player intervals with weight 0.25. At inference the auxiliary head is unused.

### Results for late ranking and motion transitions

All three ranking losses worsened [change Brier](development/latepair_change.csv) and [five-outcome Brier](development/latepair_endpoint.csv). Restricting the ranking loss to late changes improved [late recall at the matched control rate](development/latepair_curve.csv) from 35.62% to 36.07%, but increased [late change loss](development/latepair_paths.csv). At 8% false positives the recall difference reversed to −0.11 percentage points, and all [paired intervals](development/lateboot_pairs.csv) at that rate included zero.

Run checkonset15.py for the motion diagnostics after onset15.py. Predicting switches raised [correct player states](development/onset_roster.csv) from 5.138 to 5.161 of ten and [movement assignment](development/onset_pairs.csv) from 73.72% to 73.77%. The three-seed switch model caught 18.86% of [late changes in full, low-motion rosters](development/onset_low.csv) at the fixed threshold, compared with 19.02% for the matched control. Mean recall over false-positive rates up to 10% also fell slightly. No onset variant improved overall [change](development/onset_change.csv) or [five-outcome loss](development/onset_endpoint.csv). Direct motion supervision alone slightly improved [late Brier](development/onset_paths.csv).

Run relativetime15.py then centeredtime15.py and checkrelative15.py to compare six matched seeds with original XYZ, zero XYZ and displacement from the current position, holding other inputs fixed. Compare each representation with and without individual and team timing losses. The control uses no extra timing task. All models see the same eight seconds of history. Use checkrelative15.py relative for only the zero and full variants.

### Displacement and timing results

Across six matched seeds, centering each player's history reduced [five-outcome loss](development/relative_endpoint.csv) from 0.342211 to 0.342130. Adding both timing losses to this centered model gave 0.342214. [Change Brier](development/relative_change.csv) showed a similar reversal. Centering without timing improved [late change Brier](development/relative_paths.csv) from 0.402737 to 0.400784, while the stable-window score worsened from 0.061595 to 0.062022. [Correct states per full roster](development/relative_roster.csv) remained between 5.13 and 5.17 across all eight settings.

Run relativeblend15.py after the relative and timing experiments. The average of the timing model with original coordinates and the centered model without extra timing losses achieved [five-outcome Brier 0.342108](development/relativeblend_endpoint.csv). [Disagreement](development/relativeblend_components.csv) accounted for a reduction of 0.000019 in change Brier relative to the mean of the two models' losses. In [all 20 equal-size allocations](development/relativeblend_equal.csv), retaining three seeds from each model beat the original six-seed change forecast. They share data and fitted models. For the twelve-fit average, the [omission analysis](development/relativeblend_omit.csv) retained positive gains for every single series, map and fold omission, and seven of eight team omissions. Weighting all windows equally reversed the five-outcome gain. These sensitivity checks leave the selected forecast unchanged.

### How sensitive are forecasts to the sampling clock?

Moving the start of a five-second forecast by just one second changes the binary target on [857 of 10,842 eligible development windows](development/phaseaudit.csv). Of 2,054 original changes, 424 leave the target and 433 new changes enter it. Moving by four seconds flips 2,441 labels. These are unweighted, overlapping observations in rounds with two further snapshots. This measures sensitivity to the forecast interval. It cannot establish how predictable the changes are.

Run phaseaudit15.py to reproduce the counts. Then dense15.py rebuilds eight seconds of ten-player history at +1 and +4 seconds from the actual half-second observations. It recomputes all player targets and team direction five seconds from each new origin. It checks overlap, fold membership and original labels. The training schedule assigns shifted views to half, two thirds or all of the 12 exposures of each eligible row. Other rows retain their original views. Training weights, update count, three seeds and evaluation times stay fixed. Run checkdense15.py --test to verify the schedule and model invariants, then checkdense15.py for player and team comparisons. Requiring a second linked snapshot favors earlier parts of rounds. The shifted histories also start accumulating round context a little later. These examples add no independent matches.

Across three seeds, shifting every eligible exposure gave [change Brier](development/dense_change.csv) 0.131623 against 0.131658. The series interval for improvement spans −0.000211 to +0.000275. [Five-outcome loss](development/dense_endpoint.csv) barely moved. Better scores on [late changes](development/dense_paths.csv) came with worse scores on the 9,103 windows stable at both checkpoints. Recall at a 5% false alarm rate [rose from 26.56% to 28.80%](development/dense_low.csv) on the low-motion subset while slipping slightly overall. The two-thirds schedule had the strongest [movement assignment](development/dense_pairs.csv) among teammates matched on distance and speed, 63.23% versus 62.57%. It lifted the [mean number of correct player states](development/dense_roster.csv) from 5.138 to 5.164 out of ten. Keep the existing model. The three schedules do not establish a consistent improvement.

### Can partial health changes help the model learn who is involved?

Run health15.py to add a training-only prediction for each player still active after five seconds. Compare a health decrease by two seconds, a decrease by five seconds and five-second labels shuffled within surviving teammates. The shuffle preserves team totals and eligibility. This isolates individual assignment from a shared team signal. These outcomes are conditional on remaining active and cannot describe everyone who entered a window. Run checkhealth15.py --test to verify the auxiliary head has no effect during evaluation, then checkhealth15.py for development scores.

All health variants worsened [change loss](development/health_change.csv) and [five-outcome loss](development/health_endpoint.csv). Five-second supervision reached 0.131842 against 0.131711 with shuffled assignments and 0.131658 without the added task. Two-second supervision reached 0.131905. Neither true label improved [late change loss](development/health_paths.csv), [direct player count](development/health_roster.csv) or [overall movement assignment](development/health_pairs.csv). Five-second labels modestly improved [low-motion recall at 5% false alarms](development/health_low.csv). Drop this auxiliary task.

### Do movement and team forecasts improve in the same series?

Run jointgain15.py with dense or health. Compare conditional four-way movement Brier among players still active after five seconds and binary change Brier on exactly the same linked windows. Positive gains mean lower loss against the three-seed control. The full-roster subset requires ten active players at forecast time. These are descriptive counts across development series.

[Shifting two thirds of eligible training views](development/dense_jointgain.csv) improved movement in 14 of 16 series, yet improved both scores in only seven. With all ten active, only two series improved on both. [Five-second health supervision](development/health_jointgain.csv) improved both scores in three series overall and two on full rosters. Better movement forecasts alone give weak evidence of better team forecasts.

Run curriculum15.py, checkcurriculum15.py and jointgain15.py curriculum to test whether the timing of assignment supervision matters. Apply weight 0.4 for the first six epochs, last six or every other epoch. Compare against 0.2 throughout. All four schedules sum to 2.4 over twelve epochs and retain the ordinary team and player losses. Equal weights summed over time do not imply equal gradients.

Only early assignment reduced both [change Brier](development/curriculum_change.csv) and [five-outcome Brier](development/curriculum_endpoint.csv) in the initial three seeds. Change loss moved from 0.131658 to 0.131611. The gain interval spans −0.000084 to +0.000165. [Late changes](development/curriculum_paths.csv) contributed little to that gain. Check [low-motion recall](development/curriculum_low.csv) separately. Early assignment improved [matched movement decisions](development/curriculum_pairs.csv) from 73.72% to 74.02% across all eligible pairs and [direct player predictions](development/curriculum_roster.csv) from 5.138 to 5.156 correct per ten.

The [same-series comparison](development/curriculum_jointgain.csv) shows a consistent split. Early assignment improved movement Brier in all 16 series on linked windows and 15 on full rosters. Both movement and team scores improved in nine and seven series respectively. Every schedule worsened aggregate change loss on the full-roster linked subset. Keep the current model.

Run stagedtime15.py to repeat the early schedule with three additional seeds and combine it with both transition timing losses over six seeds. Run checkstagedtime15.py --test to verify existing control and timing predictions. Run without that flag for the full comparison. Measure change Brier against each reference separately and check both movement and team improvements on the same series. Seeds reuse the same matches.

With three fresh seeds the [early assignment gain reversed](development/stagedtime_change.csv). Over six seeds, assignment plus timing reduced change Brier from 0.131529 to 0.131484, behind timing alone at 0.131444. The gain interval for the combination spans −0.000175 to +0.000279. [Five-outcome loss](development/stagedtime_endpoint.csv) moved from 0.342211 to 0.342191. The combined model improved movement relative to timing in all 16 linked series. Against the original six-seed control it improved [both movement and change](development/stagedtime_jointgain.csv) in only four. On full rosters, change loss increased from 0.178873 to 0.179351 when weights were recomputed on that subset. Keep the original forecast.

### Does predicting movement affect activity odds through the output layer?

Within each scene the original model scores inactivity and four movement categories with a single softmax. The log odds of inactivity equal the inactivity score minus the log of the sum of the four exponentiated movement scores. That sum depends on both the mean and spread of the movement scores. A change in their spread can therefore affect the team forecast even with unchanged mean movement score.

Run factorstate15.py then checkfactorstate15.py. Binary uses a constant log(4) for the active score. Mean adds the average movement score to that constant. Halfway averages the mean rule and the original active score. Stop keeps the original forward probabilities and blocks the gradient through the difference between the original and mean rules. All four variants retain the shared player encoder and conditional movement softmax. Run the checker with --test to verify normalization, gradients, shift properties and agreement between stop and the control with identical parameters.

Halfway gave the best [change Brier](development/factorstate_change.csv) at 0.131635 against 0.131658. The gain interval spans −0.000042 to +0.000087. [Five-outcome loss](development/factorstate_endpoint.csv) improved by 0.000029. Scores on [late changes](development/factorstate_paths.csv) barely moved and [low-motion recall at 5% false alarms](development/factorstate_low.csv) stayed at 26.56%. Halfway improved [movement assignment](development/factorstate_pairs.csv) from 73.72% to 73.85% and [correct states per ten](development/factorstate_roster.csv) from 5.138 to 5.141. All four variants improved [average movement Brier on full rosters](development/factorstate_jointgain.csv) while worsening team change loss there. Keep the current model.

### Can predicted movement combinations explain activity changes?

Run movecontext15.py and checkmovecontext15.py. For each of four possible scenes, multiply each player's predicted movement probabilities by a learned four-by-four table and average the resulting scores against the other active teammates' movement probabilities. A second table handles opponents. Add these two scores to the player's inactivity logit before calculating the team forecast. Tables start at zero and are shared across scenes. Only predictions from available history enter these interactions.

Compare both groups together, either group alone, and both groups with gradients through this added movement pathway blocked. An own-player control substitutes the same player's distribution for both groups. Its two tables are redundant, so interpret it as a check on using other players' forecasts. The original shared encoder still sees everyone. Run the checker with --test for direct pair enumeration, masking, gradient checks and invariance to roster ordering within teams.

All five movement interaction variants worsened [change Brier](development/movecontext_change.csv) and [five-outcome Brier](development/movecontext_endpoint.csv). Both groups together reached 0.131749 against 0.131658. The [movement assignment score](development/movecontext_pairs.csv) rose from 73.72% to 73.76%, but [correct states per ten](development/movecontext_roster.csv) slipped from 5.138 to 5.133. [Late changes](development/movecontext_paths.csv) and [low-motion recall at 5% false alarms](development/movecontext_low.csv) also worsened. Only four of 16 series [improved both forecasts](development/movecontext_jointgain.csv) on full rosters. These averages discard which teammate or opponent contributed each prediction, so this test leaves pair-specific context unresolved.

### What held up across five experiments?

Run checkphase15.py --first after the five screens. Across [19 variants with matched seeds](development/phase_screen.csv), five lowered change loss overall. Among 4,732 linked windows with all ten active, 11 improved movement loss and **none improved team change loss** with equal weight per series and round. The same zero held when retaining the original evaluation weights and rescaling within the subset. Seven improved when each window counted equally, which gives greater influence to longer rounds and series with more windows. These variants share one control and the same replays. They are correlated comparisons.

Run repeatphase15.py after stagedtime15.py and then checkphase15.py without flags. Repeat the fully shifted sampling schedule and the mean and halfway activity rules with three fresh seeds. Include the early assignment repeat from stagedtime15.py. Selection used observed development results. This checks sensitivity to training randomness on the same matches.

### Six-seed decision

**Keep the original six-seed model.** Of the four selected repeats, only the halfway activity rule lowered overall change Brier in [both seed blocks](development/phase_repeat.csv). With all six seeds it lowered loss from 0.131529 to 0.131500, improving seven of 16 series. Five-outcome Brier fell from 0.342211 to 0.342191. Run phaseinterval15.py after checkphase15.py to reproduce the [paired series intervals](development/phase_intervals.csv). All twelve intervals span zero. They describe variation across the same 16 development series and do not adjust for selecting variants.

| Six-seed recipe | Overall change loss | Full-roster change loss | Full-roster series improving both movement and change |
| --- | ---: | ---: | ---: |
| Control | 0.131529 | 0.178943 | — |
| Shifted sampling | 0.131674 | 0.179691 | 1 |
| Early assignment | 0.131563 | 0.178963 | 6 |
| Mean activity rule | 0.131544 | 0.178798 | 6 |
| Halfway activity rule | 0.131500 | 0.178808 | 4 |

Full-roster results here use the 4,732 linked windows with observable movement labels. The earlier timing comparison used 4,734 continuing full-roster windows for the change metric, including two without linked movement labels. Recomputing round weights on the linked subset favors both mean and halfway. Retaining the original evaluation weights or counting windows equally reverses both gains. The evidence supports a small movement improvement for these rules, with no reliable advantage improvement. The independent evaluations remain closed.

### Can the model recognize the next five seconds of team behavior?

Run persistence15.py, retrieval15.py and checkretrieval15.py. The training task pairs eight seconds of history with its actual continuation among other full-roster clips in the same training batch. Each half-second of a candidate future contains the team means and standard deviations of 3D movement, vertical displacement, turning and active status. The model sees the two teams separately. Absolute coordinates and identities are absent from the candidate. Features are pooled within teams, so the task cannot establish which player performed each action.

Compare a deliberately mismatched continuation, the true five-second continuation, candidates restricted to the same final advantage category, and the first two seconds only. The extra loss has weight 0.08 on linked examples starting with all ten active. These candidates train the encoder. The ordinary forecast at evaluation uses history alone. Run checkretrieval15.py --test for masking and inference checks.

The separate retrieval audit compares the actual continuation to alternatives in other rounds of the same demo, within ten seconds of the same clock time. The matched subset also requires the same final advantage category. Each eligible origin contributes its fraction of alternatives outranked, with half credit for ties. A [simple persistence rule](development/retrieval_persistence.csv) that matches the two teams' last second of mean movement speed to their next five seconds already wins 75.26% of comparisons, or 75.12% with matched outcomes. Over two seconds it wins 81.66% and 81.50%. A high retrieval score alone can reflect speed persistence. We also require better forecasts of movement and team advantage on the original windows.

The [five-second retrieval model](development/retrieval_audit.csv) ranked the actual future above an alternative 87.34% of the time against 75.26% for persistence. On matched outcomes it reached 86.44% against 75.12%. Training with mismatched continuations gave 49.11% on the clock comparison. These are pairwise rates. A query may have many plausible alternatives.

[Movement Brier improved in 14 of 16 series](development/retrieval_jointgain.csv) on full rosters, yet only four improved both movement and team forecasts. [Correct states per ten](development/retrieval_roster.csv) rose from 5.138 to 5.156 and [movement assignment](development/retrieval_pairs.csv) from 73.72% to 73.81%. Overall [change loss](development/retrieval_change.csv) moved from 0.131658 to 0.131651. [Five-outcome loss](development/retrieval_endpoint.csv) and [late-change Brier](development/retrieval_paths.csv) worsened despite slightly higher [recall at a 5% false alarm rate](development/retrieval_low.csv). The retrieval task teaches recognizable behavior, with no reliable advantage gain.

### Who performed each part of the continuation?

Run clipmatch15.py and checkclipmatch15.py. Each player's observed history has to match its own five-second motion, vertical displacement, turn and activity sequence against a teammate's sequence. Swapping two clips preserves the complete set of movements and the team outcome. Compare real pairings, randomized within-team assignment, pairs within 50 units of recent one-second displacement and clips covering only seconds two through five. Each linked full roster has twenty possible teammate pairs. Other windows keep the ordinary losses.

Run checkclipmatch15.py --test for the pairing and masking checks plus the [displacement baseline](development/clipmatch_persistence.csv). Assigning the faster future to the player with greater recent displacement gets 68.38% of all 94,640 pairs right and 60.36% on the 43,380 similar pairs, counting ties as half. Delaying the future lowers these rates to 62.63% and 57.73%.

The [individual model](development/clipmatch_audit.csv) assigned two future clips to their respective teammates correctly in 83.42% of comparisons, versus 68.38% for displacement alone. On similar pairs it reached 76.12% versus 60.36%. These tests provide both future clips to the scoring function. They measure recognition. The forecast must predict the future from history alone.

[Movement Brier improved](development/clipmatch_jointgain.csv) in 15 of 16 series across linked windows. With all ten active, only four series improved on both movement and team change. [Change Brier](development/clipmatch_change.csv) increased from 0.131658 to 0.131686 and [five-outcome loss](development/clipmatch_endpoint.csv) from 0.342359 to 0.342408. The [direct roster count](development/clipmatch_roster.csv) rose from 5.138 to 5.143 and [movement assignment](development/clipmatch_pairs.csv) from 73.72% to 73.82%. Neither [late-change Brier](development/clipmatch_paths.csv) nor [recall at the fixed false alarm rate](development/clipmatch_low.csv) showed a useful improvement.

### Does the link between a player's behavior and their context help predict which team gains?

Run actor15.py and checkactor15.py. The model takes each player's last two seconds of speed, vertical motion, turning and posture relative to teammates. Each player's history and the shared scene determine coefficients for three adjustments to predicted inactivity odds. A player's behavior can change their own forecast, their teammates' forecasts or the opposing team's forecasts. The adjustments start at zero and apply only when all ten are active. The base encoder sees the same histories throughout.

Compare all three adjustments, own only, shared only and a training control that rotates behavior sequences within teams. That control cycles through four nonidentity rotations during training and uses the first at evaluation. Separately, for each correctly paired model, compare its ordinary prediction with an average over all four rotations in the added pathway. The ordinary history encoder remains fixed during that comparison. The audit scores the standalone three outcomes, any change and which team gains given a change. The standard blended score continues to use only the change probability. Run checkactor15.py --test for the initial checks.

Swapping the added inputs tests whether the model uses the link between player and behavior. It can create combinations inconsistent with the original history. No alternate round was observed, so the comparison cannot establish that a particular action caused a team advantage.

### Change detection and direction disagree

The shared adjustment, which routes each player's behavior to other players, improved [blended change Brier](development/actor_change.csv) from 0.131658 to 0.131366 in the first three seeds. Twelve of 16 series improved. The descriptive series interval for the gain is 0.000057 to 0.000540. [Five-outcome loss](development/actor_endpoint.csv) went from 0.342359 to 0.342029 with an interval spanning zero. On the linked full-roster subset, [both movement and change](development/actor_jointgain.csv) improved in only five series. See [late events](development/actor_paths.csv), [low motion](development/actor_low.csv), [roster scores](development/actor_roster.csv) and [teammate assignments](development/actor_pairs.csv).

The blend keeps direction fixed. On the 658 full-roster windows with a change, [standalone direction loss](development/actor_attribution.csv) worsened from 0.231733 to 0.250982. The same model with behavior reassigned in its added pathway reached 0.235068. There is no evidence here that attaching the correct behavior to each player helps identify which team gains. Keep the selected forecast and repeat the change result with fresh seeds.

Run actorcal15.py after checkactor15.py. The [diagnostic decomposition](development/actor_calibration.csv) shows why swapping can help. For the model with all three adjustments, reassigning behavior increased mean predicted change from 20.23% to 29.11%, closer to the observed 31.05%, while AUC fell from 0.7815 to 0.7693. Swapping also averages four forecasts. This comparison does not isolate a single mechanism.

The original and rotated evaluations use GPU batches of 512 and 384. On windows where the added pathway is off, their three-seed means differed by at most 0.00000687. We check those means within 0.00001 and require exact agreement in the same-batch CPU masking test. The audit now copies the read-only evaluation indices before tensor conversion.

Run compactactor15.py and checkcompactactor15.py to test whether a smaller adjustment generalizes better. Share coefficients across scenes and time, using nearest and mean 3D distances to teammates and opponents, relative height and current health. This reduces the added pathway from 18,432 weights to 108 and bounds its coefficients. These changes are tested together.

### Does supervision on individual movement improve direction?

Run whogains15.py after fineplayer15.py and refitfine15.py. Across [658 linked full-roster windows with a change](development/whogains.csv), the six-seed scene model with true player labels gave direction Brier 0.230057. Shuffling labels among active teammates yielded 0.225197, learning activity alone 0.232136 and dropping the player loss 0.226500. Each gain interval spans zero. The existing direction forecast achieved 0.215606 and beat the scene model in 13 of 16 series. The latter comparison uses different models and measures the gap to the current forecast. The matched ablations give no reliable evidence that teaching movement improves the direction of a change.

Run repeatactor15.py after actor15.py and then checkrepeatactor15.py. The checker reproduces the first three change scores and compares fresh seeds and six-seed averages. It also measures direction against reassigned actions in the added pathway. The --test option only needs the first actor block and the existing control forecasts.

A compact-model rotation audit exceeded the GPU batch tolerance by 0.00000285 on two probabilities outside the full-roster subset. We rerun the affected audit with identical batch sizes for ordinary and rotated forecasts. The revised compactactor15.py uses batches of 512 for both. For local results from the original run, matchbatch15.py recomputes the three affected compact models and runs the fresh actor block.

### Replication and the smaller model

The compact rerun reproduced all three ordinary prediction arrays byte for byte. With the shared compact adjustment, [standalone direction Brier](development/compactactor_attribution.csv) fell from 0.231733 to 0.230617. The interval for the improvement includes zero. Reassigning the same model's actions gave 0.231019. [Change Brier](development/compactactor_change.csv) worsened to 0.131749, and [only two series](development/compactactor_jointgain.csv) improved on both movement and team change with all ten active. Diagnostics cover [calibration](development/compactactor_calibration.csv), [five outcomes](development/compactactor_endpoint.csv), [timing](development/compactactor_paths.csv), [low movement](development/compactactor_low.csv), [rosters](development/compactactor_roster.csv) and [teammate pairs](development/compactactor_pairs.csv).

The larger shared model's [change gain reversed on fresh seeds](development/repeatactor_change.csv). Across all six, loss was 0.131409 against 0.131529. The gain interval spans −0.000114 to 0.000375. [Five-outcome Brier](development/repeatactor_endpoint.csv) was 0.342105 against 0.342211. On linked full rosters, [only two series improved both scores](development/repeatactor_joint.csv). [Standalone direction loss](development/repeatactor_direct.csv) worsened from 0.230057 to 0.249240. Keep the existing model.

### Training directly on which team gains

Run actorside15.py and checkactorside15.py. Start from the existing direction specialist, reproduce its six predictions per window and add a signed difference between two team scores. Each player's adjustment combines six recent behavior measures relative to their team with bounded coefficients computed from their own context. Use 3D geometry and health, the learned history, or the same history with the gradient from this pathway blocked. The adjustment is active only with ten players present. Controls include training with a one-place rotation and testing the correctly trained model with the adjustment disabled or averaged over four rotations. The original history encoder remains intact. We assess both standalone predictions and the established 25% contribution to direction, holding the change forecast fixed.

The off control reproduced the current direction specialist. On the 658 full-roster changes, [the six-seed direction blend](development/actorside_direction.csv) scored 0.215606 without the added pathway, 0.215581 with geometry, 0.215591 with learned history and 0.215557 with deliberately reassigned training inputs. Each correctly paired model narrowly beat its own rotated evaluation. None beat the reassigned training control on that subset. All variants slightly worsened direction across all 2,450 changes. The largest reduction in [five-outcome loss](development/actorside_endpoint.csv) was less than 0.000009. These differences do not justify replacing the existing model.

Run activeactor15.py and checkactiveactor15.py to test transfer from observations with smaller rosters. Center each behavior on the active teammates and average contributions over active players. Compare training the adjustment on all examples, only full rosters, or only reduced rosters. The last variant applies the adjustment at evaluation on both groups. The reassignment control cycles active teammates by one slot, leaving a lone player unchanged. All models retain the original team scorer and its supervision across both groups.

The [active-roster direction comparison](development/activeactor_direction.csv) gave 0.215591 on 658 full-roster changes when the adjustment learned only from reduced rosters, against 0.215606 for the existing forecast. The reassigned training control reached 0.215575. The reduced-roster model worsened overall direction loss to 0.207055 from 0.206964. None lowered [five-outcome loss](development/activeactor_endpoint.csv) reliably. Keep the current model.

### Does assigning motion to a particular player matter at the input?

Run slotinput15.py then checkslotinput15.py. On full rosters, hold current location, player resources, roster indicators, distances and route summaries constant through the 17 observed frames. Keep the ordinary global context, including accumulated team history. Remove derived activity summaries so they cannot supply a second copy of the assigned behavior. Restore whole sequences of per-player velocity, posture indicators and orientation, separately or together. Compare the correct inputs with a one-place rotation of all three sequences among teammates, and with their per-frame team average copied to every teammate. Other roster sizes retain the ordinary inputs.

Each variant retrains the six direction models with matched seeds. The off control must reproduce the existing specialist. Additionally, the audit evaluates each trained model with the restored channels removed or averaged over four teammate rotations. The input manipulations can make an action inconsistent with a location. The comparison measures predictive value under these representations. It does not simulate what would happen if a player chose a different action.

On the 658 full-roster changes, [direction Brier](development/slotinput_direction.csv) was 0.215606 for the current forecast, 0.215102 for the current-state variant, 0.215274 after restoring all three groups and 0.215599 after rotating them. Posture alone reached 0.214934, orientation 0.214997 and motion 0.215180. Against current state, each interval for the improvement spans zero. Across all 2,450 changes, orientation had the lowest loss at 0.206797, while posture reached 0.207227 against the current 0.206964. See the [five-outcome scores](development/slotinput_endpoint.csv) with fixed change probabilities.

### How sensitive is the result to which teammate supplies the sequence?

Run rotations15.py and checkrotations15.py. Use six fresh seeds for the existing architecture, the current-state variant and four behavior sets. For each set fit the original pairing and each of four cyclic rotations from scratch. Compare the correctly paired six-seed forecast to the average loss of the four reassigned six-seed forecasts. Averaging losses keeps the ensemble sizes equal. Also compare with the fixed current forecast, the retrained ordinary model and the state variant. The combined set restores posture and orientation together. The motion set is a separate comparison. The checker verifies that every rotation preserves team channel totals and leaves reduced rosters alone. These are still the same development games.

### Final assessment of individual behavior and team advantage

**Keep the current forecast.** The strongest full-roster result in the [fresh six-seed comparison](development/rotation_comparison.csv) came from restoring posture and orientation together. The table covers 658 development windows where all ten were active, the next snapshot was available and the team count difference changed. Lower direction Brier means a better prediction of which team gained.

| Direction forecast | Brier |
| --- | ---: |
| Existing forecast | 0.215606 |
| Retrained ordinary model | 0.215326 |
| Current player state and global context | 0.215128 |
| Posture and orientation reassigned within teams, mean of four losses | 0.214944 |
| Posture and orientation assigned to their recorded players | 0.214675 |

Correct assignment beat the average reassigned loss in both three-seed blocks, but only seven of 16 series in the six-seed result. The paired 95% series interval for that improvement runs from −0.000390 to +0.000990. Motion alone scored 0.215345 and beat one of four rotations. Across all 2,450 changes the combined model scored 0.206777 against 0.206964 for the existing forecast. This comparison reversed between seed blocks. These are exploratory results on reused development matches.

Run rotationimpact15.py after checkrotations15.py to measure [five-outcome impact](development/rotation_impact.csv) across all 12,396 windows. Replacing direction only when all ten were active at forecast time affected 4,735 windows. This decision uses no future information. It preserved the probabilities of change, stability and round endings. Five-outcome Brier fell from 0.342211 to 0.342107, while accuracy fell from 75.24% to 75.16%. The interval for the Brier gain spans zero. This follow-up used the best full-roster combination observed in this screen.

Recognizing which teammate performed a recorded sequence is easier than forecasting which side gains from history alone. The comparisons provide a lead on posture and orientation, with insufficient evidence to credit a particular player or establish a causal effect. The independent evaluations remain closed.

### Can partial outcomes supply missing direction labels?

The direction specialist normally trains only when the team count difference changes. Across development and extra training data there are 3,952 linked five-second intervals where that difference stays constant while the teams lose unequal amounts of health. Of those, 1,909 start with ten active players. Equal player losses on both sides can leave the count difference unchanged. These are additional training examples of a different outcome. They carry no observed direction label for a change in player counts.

Run proxyaudit15.py for the [next-interval comparison](development/proxy_next.csv). Of 764 such windows beginning with full rosters in the development series, 683 still have ten players at the second snapshot. In 165 of those 683 the count difference changes during the following five seconds. The side losing less health in the first interval then gains on player count in 64.67% of those 165 windows, weighted equally across series and rounds. The descriptive series bootstrap interval is 58.19% to 70.71%. The independent-marginals comparison is 50.49%. This conditions on a later change and uses observed health loss. It does not measure the ability to forecast a change from the initial snapshot, and the model already sees health in its history.

Run proxy15.py and checkproxy15.py. Each [training fold](development/proxy_coverage.csv) excludes the evaluated teams, including from both ends of each auxiliary interval. The control must reproduce the current six direction predictions per window. Keep all original direction batches and add one auxiliary batch per update at quarter weight. Compare the side losing less health, a soft label scaled by the size of the health difference, full-roster examples only, and supervision restricted to the first four training epochs. Controls give neutral targets or shuffle labels within each training fold and roster group. Auxiliary targets never enter evaluation inputs. The primary updates use the same dropout and row ordering across runs.

The sign rule lowered [direction Brier](development/proxy_direction.csv) from 0.206964 to 0.206841 overall and from 0.215606 to 0.215196 on the 658 linked full-roster changes. Neutral and shuffled labels also lowered the latter loss to 0.215345 and 0.215369. The sign rule improved eight of 16 series in that subset. Its interval for improvement spans −0.000559 to +0.001354. [Five-outcome Brier](development/proxy_endpoint.csv) fell from 0.342211 to 0.342099, while accuracy fell from 75.24% to 75.13%. The endpoint interval nominally excludes zero before accounting for the number of experiments.

Run proxyseeds15.py for [matched subsets](development/proxy_subsets.csv). The sign rule beat the ordinary forecast on all 20 three-seed combinations for full-roster changes and 15 of 20 overall. These combinations overlap. Run repeatproxy15.py and checkrepeatproxy15.py for a fresh six-seed block on the same matches. The latter's --test option verifies the original block. Keep the selected forecast while testing repeatability.

The [second six seeds](development/repeatproxy_direction.csv) also favored the sign rule, by 0.000335 overall and 0.000597 on full-roster changes. Pooling twelve seeds lowered full-roster Brier from 0.215438 to 0.214957, improving nine of 16 series. The series interval for the gain runs from −0.000408 to +0.001367. Overall the gain was 0.000208 compared with ordinary training and 0.000645 compared with shuffled labels. Only the latter interval excludes zero. The [five-outcome comparison](development/repeatproxy_endpoint.csv) uses the fixed six-seed reference, so the twelve-seed score of 0.342090 versus 0.342211 includes a change in ensemble size. Accuracy declined slightly. Both seed blocks reuse the same matches.

### Does team health supervision improve the use of individual behavior?

Run proxyroles15.py after rotations15.py and score with checkproxyroles15.py. Cross the same six seeds and representations with and without the sign rule. Compare aligned posture and orientation with the mean loss across four within-team rotations. In the [interaction rows](development/proxyroles_comparison.csv), reference and estimate are aligned loss minus rotated loss before and after adding the auxiliary labels. A positive gain means the benefit of correct assignment increased.

Across the 658 linked full-roster changes the original history improved by 0.000491, but the aligned posture and orientation model slipped from 0.214675 to 0.214708. Its advantage over reassignment shrank from 0.000270 to 0.000168. The interaction interval runs from −0.000367 to +0.000189. The team label provides little evidence of better attribution to individual teammates. These controls measure prediction sensitivity and cannot identify causal contributions.

### Which teammates account for a team's health change?

Run shareloss15.py and checkshareloss15.py after proxyroles15.py. Keep team sign supervision and add a training-only head over the five teammate embeddings. In 1,909 full-roster auxiliary windows there are 2,354 teams with a positive loss. For each such team, supervise the share of total health lost by each teammate using cross entropy at weight 0.1. Other teams contribute zero to this head. Compare uniform shares and four within-team rotations of the training labels. The checker verifies zero-loss masking, permutation consistency and the matched six-seed baseline.

[Full-roster direction Brier](development/shareloss_direction.csv) barely moved from 0.214835 to 0.214831. The mean loss of the four reassigned controls was 0.214815. Across all changes the aligned model slipped from 0.207060 to 0.207149. [Five-outcome loss](development/shareloss_endpoint.csv) improved by 0.000013 with an interval spanning zero. These results give no reason to adopt the extra head.

### How long does individual health change persist?

Run carryover15.py for a [same-team comparison](development/carryover.csv). Of 3,974 development windows starting and ending with ten active, 3,972 have a linked snapshot another five seconds later. Within each team compare players with different amounts of health lost in the first interval. Average paired differences within the window, then weight equally across rounds and series. Among 1,322 pairs within ten health points at the midpoint, the teammate who had lost more was 14.56 percentage points more likely to lose further health and 4.42 points more likely to become inactive over the next five seconds. Only ten pairs had identical midpoint health. The signal also appears among 97 pairs where the teammate who lost more was still healthier, but only 19 of those pairs differed on subsequent health loss. Repeated player comparisons, selection on continued participation and unmeasured context limit interpretation. This motivates testing past changes directly as model inputs.

### Does the order of partial outcomes matter?

Run timingproxy15.py and checkshareloss15.py --timing. Hold the 3,952 eligible examples fixed. Compare [labels](development/timingproxy_labels.csv) derived from the first nonzero cumulative difference, the sum of cumulative differences over ten half-second observations, the last nonzero increment, the final three seconds, the first two seconds and the mean sign over time. Ties supply neutral supervision. On the 1,909 full-roster examples the first lead opposed the final one 157 times. The cumulative sum disagreed only 50 times and tied four times.

The cumulative sum improved [full-roster direction](development/timingproxy_direction.csv) from 0.214835 to 0.214683 in the aggregate and helped 11 of 16 series. Its interval includes zero and the overall direction score slipped by 0.000012. All six alternatives worsened [five-outcome loss](development/timingproxy_endpoint.csv) relative to the matched sign control. Keep the existing forecast.

### Can the model use recent health history at prediction time?

Run lagshare15.py and checkshareloss15.py --lag. On full rosters add four summaries from the previous five seconds to the posture and orientation model trained with team sign supervision. Use the presence, magnitude, latest time and frequency of health declines. Compare keeping each history with its player, broadcasting the team mean and retraining after each of four teammate rotations. The model without these summaries reproduces proxyroles-pair0. All other roster sizes retain their original inputs.

[Direction Brier](development/lagshare_direction.csv) on 658 full-roster changes moved from 0.214708 to 0.214688. The pooled and average rotated controls scored 0.214648 and 0.214658. Only 193 windows contained a recent decline. Within those windows the aligned history scored 0.198013 against 0.197908 without the summaries and 0.197793 after reassignment. On the 465 remaining windows the new channels are zero, so differences there reflect training. [Five-outcome loss](development/lagshare_endpoint.csv) worsened from 0.342102 to 0.342135. The individual persistence seen above has yet to improve team forecasting.

### Can comparisons across rounds teach which team gains?

Run roundrank15.py and checkroundrank15.py. Match opposite observed directions among full-roster changes in distinct rounds of the same series and demo, with the same objective flag and elapsed times within 15 seconds. Demo identifiers repeat across series, so the checker verifies the series for both members. The [eight held folds](development/roundrank_pairs.csv) supply 1,383 comparisons from 624 distinct windows. Pairs overlap and need not involve the same side assignments or player positions.

Keep the sign rule and train an extra pairwise logistic loss on score differences at weight 0.25 or 0.05. Compare using the same extra rows for ordinary classification, shifting the negative scores one place within each sampled batch, and giving the matched pairs a neutral target. Report [ordering accuracy](development/roundrank_order.csv) averaged across series with half credit for ties. At weight 0.25 the specialist fell from 64.83% to 61.98% and the blend fell from 65.11% to 64.17%. The latter improved in just three of 16 series. [Full-roster direction Brier](development/roundrank_direction.csv) worsened from 0.214835 to 0.216141 and [five-outcome Brier](development/roundrank_endpoint.csv) rose from 0.342134 to 0.342223. The weaker loss reduced the cost but failed to improve full-roster predictions. Keep the original training objective.

### How much does the earlier sequence add beyond the current pose?

Run historyorder15.py and checkhistoryorder15.py. Keep current posture and orientation fixed on full rosters. Compare freezing both throughout, reversing the earlier frames, keeping the last two seconds, shuffling earlier timestamps jointly across all players, and rotating past histories among teammates. The whole rotation also exchanges current pose. Both rotation controls average four separately trained losses. Reduced-roster inputs stay unchanged. In the [comparison](development/historyorder_comparison.csv), order means the fraction of matched round pairs ranked incorrectly, with half penalty for ties. Gated means five-outcome Brier when only full-roster forecasts are replaced.

On 658 linked full-roster changes, aligned history scored 0.214708, the frozen snapshot 0.214627 and the last two seconds 0.214704. Reversing history scored 0.215102 and shuffling it scored 0.215038. The aligned model beat shuffling on gated loss in 12 of 16 series, yet it beat freezing by just 0.000003 and rotating the earlier histories by 0.000001. The difference against whole rotations shrank from 0.000053 overall to 0.000017 when gated. Training changes can affect forecasts even where the input was untouched. The damage from scrambling alone does not establish that earlier history contributes beyond the current snapshot.

### Separating which team loses a player from which teammate it is

Run onechange15.py on development folds. Select linked windows with ten active players at the start and exactly one becoming inactive over five seconds. This uses a future condition, so the [449-window comparison](development/onechange.csv) is a diagnostic. It cannot be used to decide when to invoke the model at prediction time. Each fold trains on eligible windows excluding the held teams.

Fit a shared linear score over ten players with a softmax and training-only scaling. State includes current resources, posture indicators, side and route features. Speed adds the latest 3D step magnitude and averages over two and eight seconds, scaled and clipped. The hybrid predicts the side separately from team averages of state, then allocates its probability among the five teammates using the speed model. The within-team log loss plus side log loss equals player log loss. Correct speed assignment beat all four separately trained teammate rotations. Its log loss was 1.703338 against their mean of 1.718300, improving ten of 16 series. One rotation's interval spans zero. Side probabilities are identical across these assignments by construction.

For a stronger reference, normalize the existing strong player model's inactivity odds within each side and use the existing direction probabilities as team weights. Mix 25% of the speed model's within-team probabilities into this reference. Player log loss fell from 1.706561 to 1.688388 across 13 of 16 series, and top-choice accuracy rose from 40.06% to 41.48%. Replacing the extra model with a uniform distribution worsened loss to 1.782783. However, the state-only blend scored 1.691384 and the mean of the four reassigned blends scored 1.690843. Both intervals for the remaining advantage of correct speed assignment include zero. Much of the improvement comes from combining models. The blend preserves the original team forecast exactly. All comparisons are exploratory.

### Do simultaneous changes in movement improve direction?

Run synchrony15.py and checksynchrony15.py. Start from the frozen pose model. On full rosters add each player's speed and dot products between their normalized 3D step and the mean step of the other four teammates now and half a second earlier, plus the current opponent mean. Normalize each displacement by its length with a floor of 25 game units. Test a two-second extra delay, omitting either group, and four rotations of the relationship features within each team that keep individual speed intact.

On [full-roster direction](development/synchrony_comparison.csv) simultaneous alignment scored 0.214773, behind speed alone at 0.214564, delayed alignment at 0.214499 and the average rotated loss of 0.214702. When only full-roster predictions changed, five-outcome loss reached 0.342093 with teammate features alone versus 0.342100 for speed alone. These small exploratory differences do not establish that simultaneous coordination predicts the direction of advantage.

### Does the individual gain survive when the future count is unknown?

Run singlemass15.py. Fit the ten-player model on training examples with exactly one player becoming inactive. Predict on **every** full-roster development window before checking the future count. The existing reconciled forecast allocates probability to each possible future roster. Take the ten patterns with exactly one player becoming inactive. Within each side, redistribute 25% of that probability according to the new model. Leave every other pattern and each team's total probability unchanged. Adjust the remaining player states proportionally. The script verifies normalization and zero net probability change on both sides.

Of 4,735 forecasts, 4,732 have linked player labels. The predicted probability of exactly one loss averaged 16.26%. [Player log loss](development/singlemass.csv) fell from 1.198347 to 1.197773, improving 15 of 16 series. Five-state player Brier fell from 0.617970 to 0.617902. The state-only version reached 0.617909 and reassigned speeds averaged 0.617910. Neither difference against correctly assigned speeds clearly excludes zero.

A [separate test](development/singlemass_team.csv) lets the new model redistribute that same fraction between sides. Direction Brier on 658 changes moved from 0.215606 to 0.215322, but five-outcome Brier on all 4,735 full-roster windows worsened from 0.409846 to 0.410181. The latter is a subset score. Keep the existing team forecast. Player-level probability improvements remain exploratory on these development series.

### How much does learning all team subsets add?

Run subsetmass15.py. Enumerate all 32 possible subsets of each five-player team. Fit a shared player score by maximizing the conditional probability of each observed subset among all subsets of the same size in training. For prediction, average over all 36 count pairs using probabilities derived from the reconciled model. No observed future count selects the forecast. The script verifies that the original logits reproduce the reconciled probabilities and that every redistribution preserves expected counts. The distribution over count pairs stays fixed.

In the [full-roster comparison](development/subsetmass.csv), mixing 25% of this model into the original assignments reduced player log loss from 1.198347 to 1.196999, compared with 1.197773 for reallocating singleton outcomes alone. Of the tested mixtures, 50% gave the lowest player log loss at 1.196198 across 4,732 linked windows. Five-state player Brier fell from 0.617970 to 0.617489. Sharpening existing odds by raising them to the power 1.25 reached log loss 1.197705. The 50% state-only blend reached 1.196381, while four retrained speed rotations averaged 1.196359. The gain over rotations remains uncertain.

The subset log score evaluates the observed combination of players given the two observed counts. The 50% model lowered it from 0.447691 to 0.424379, improving 14 of 16 series. The two sides' conditional distributions are mixed separately. This score excludes the difficulty of forecasting counts themselves. The 50% share was explored on these same series. The team forecast is unchanged.

### Can the allocation model improve team advantage directly?

Run totalmass15.py. This time condition on the total number of players becoming inactive across all ten, allowing the model to predict how that total divides between teams. Fit on linked training windows. At prediction time integrate over the reconciled distribution of total counts. Mix in 25% of the resulting count-pair distribution. The script checks its calculation against direct enumeration of all 1,024 outcomes. The direction-only variant preserves the forecast probability of a change.

[Count-pair log loss](development/totalmass.csv) fell from 1.078572 to 1.075421 with speed and to 1.075226 with state only. Full-roster direction Brier changed from 0.215606 to 0.215296 with speed. Reassignment did slightly better at 0.215191. Five-outcome loss worsened from 0.409846 to 0.410522 or 0.410304 with the direction-only update. Both adjustments remain experimental.

Run subsethead15.py and checkshareloss15.py --subset to add the within-team likelihood directly to neural training. For linked full-roster examples in both the direction and partial-outcome batches, the extra head scores all subsets matching the observed count per team. Counts are used only in the training loss. Compare weight 0.1, a weaker 0.025, uniform assignment targets and four cyclic teammate rotations. The sign control reproduces the existing six seeds.

[Full-roster direction Brier](development/subsethead_direction.csv) worsened from 0.214835 to 0.214991, compared with 0.214771 for the average rotation. Across all changes the aligned head beat the average rotation in only two of 16 series. [Five-outcome loss](development/subsethead_endpoint.csv) rose from 0.342134 to 0.342176. Keep the subset model separate from the team encoder.

### Does individual history matter given current 3D context?

Run subsetcontext15.py after subsetmass15.py. Keep the 50% blend and add current 3D distance summaries for teammates and opponents separately. Include the nearest two distances and the sum of exponentially decaying proximity weights. Compare health declines, absolute orientation changes and displacement with route changes over one, two and five seconds. Each control reassigns the added history among teammates while retaining current state, geometry and individual speed. All variants retrain with the same excluded teams.

On [4,732 linked full-roster windows](development/subsetcontext.csv), player log loss fell from 1.196198 with speed to 1.196028 with geometry and 1.195896 with recent health declines. Reassigned declines averaged 1.196046. Correct assignment improved 13 of 16 series over reassignment, with a descriptive interval of +0.000049 to +0.000254. Five-state player Brier improved by 0.000067 against the same control. The orientation and displacement additions worsened log loss relative to geometry alone. Recent health change describes an observed consequence of play. It does not identify what action produced it.

### Transfer to smaller rosters

Run subsettransfer15.py. Fit only on full-roster training windows, then predict on all roster sizes. Exclude inactive players from geometry, use a distance of 5,000 for a missing neighbor and give inactive slots effectively zero probability of another transition. The script checks recovery of the reconciled baseline and agreement with the full-roster experiment. Rotate health histories only among active teammates. The four shifts repeat for teams with fewer than five players, and a lone player is unchanged. Average over active players per window and weight rounds and series equally.

| Evaluation group | Linked windows | Reference player log loss | With geometry and health history | Series improved |
| --- | ---: | ---: | ---: | ---: |
| All | 11,618 | 1.187523 | 1.185880 | 16 of 16 |
| Reduced rosters | 6,886 | 1.222729 | 1.220413 | 14 of 16 |

On [reduced rosters](development/subsettransfer.csv), correct health histories beat reassignment by 0.000298 in log loss, with a series interval of +0.000080 to +0.000529. Across all rosters the gain over reassignment was 0.000094. Most of the improvement over the reference remained with geometry and speed alone. Overall five-state player Brier fell from 0.616123 to 0.615666, improving 15 of 16 series. These groups overlap and share development series.

Run subsettransfer15.py --mixed to fit on [all training roster sizes](development/subsetmixed.csv). Mask subsets that include an already inactive player and scale features on active training slots only. Player log loss was 1.185901, very close to training on full rosters alone. Training only on reduced rosters scored 1.186083. The team count distribution is preserved throughout these tests.

### Does the same signal transfer to team outcomes?

Run contextshift15.py to compare a 25% mixture with an adjustment that multiplies existing count-pair probabilities by the ratio of two assignment models and renormalizes within each total count. This tests the incremental contribution of geometry over speed and of health history over geometry. The [health mixture](development/contextshift.csv) improved direction Brier from 0.215606 to 0.215263 on 658 changes, yet worsened full-roster five-outcome Brier from 0.409846 to 0.410304. The ratio adjustment scored 0.409840 against 0.409841 after reassignment. The development evidence supports better individual probabilities. Keep the current team forecast and leave confirmation closed.

### Which inputs explain the player result?

Run subsettransfer15.py --ablate after the transfer study. Retrain the assignment model after omitting each input group. The original player forecast in the blend stays fixed. The direct-distance control computes the same nearest and average distances as the four route features using straight-line 3D separation. The route features use the navigation graph with a straight-line fallback when map matching is unreliable. Separate controls rotate all four route summaries together or all three speed summaries together among active teammates. The comparison script checks the original transfer scores before writing the [omission results](development/subsetomit.csv).

| Assignment model input change | Player log loss | Series favoring the intact model |
| --- | ---: | ---: |
| All inputs retained | 1.185880 | — |
| Omit speed | 1.185979 | 12 of 16 |
| Reassign speed summaries | 1.185988 | 13 of 16 |
| Omit speed and health history | 1.186026 | 11 of 16 |
| Omit nearest opponent route distance | 1.187210 | 16 of 16 |
| Substitute direct distances | 1.188183 | 15 of 16 |
| Reassign route summaries | 1.188464 | 16 of 16 |
| Omit all four route summaries | 1.188538 | 16 of 16 |

Correct speed assignment improved log loss over the mean reassigned loss by 0.000108, with a descriptive series interval from 0.000042 to 0.000174. Route context had a larger effect. Inputs overlap, so the differences cannot be added together. The counts describe predictive performance, not independent replications.

### Where do gains disappear in the five-outcome forecast?

Run swarm15.py and checkswarm15.py with scikit-learn installed. Fit five boosted classifiers across the eight team-excluded development folds and mix each at 25% with the selected forecast. The static model uses state, phase, economy, route and pose summaries. Phase already includes objective duration. The clock model adds recent roster stability and objective duration in frames. The dynamic model adds team displacement variability, latest displacement, peak simultaneous posture changes and displacement during posture changes over four seconds. Only currently active players contribute to these summaries.

The shuffle control permutes each player's eight half-second intervals separately, keeping displacement and posture paired. The fixed control preserves the latest interval and shuffles the other seven. Both retain cumulative activity. The second also retains the most recent synchronization. A single shuffle seed limits inference.

[Five-outcome Brier](development/swarm.csv) rose from 0.342211 to 0.343809 for the dynamic blend across 12,396 windows. Projecting each probability residual onto four orthogonal contrasts reconstructs the loss exactly. The stability contrast accounts for 0.001199 of the 0.001598 increase. The remaining contrasts capture signed advantage, winner side and round ending versus continuation. These are additive error components, not causal effects.

The signed variants preserve the selected probability of a change and update only the difference between opposing change probabilities, clipped to the available mass. This follow-up was motivated by the decomposition. The dynamic variant scored 0.342185 overall and improved eight of 16 series. On 4,735 full-roster windows it worsened loss from 0.409846 to 0.410392. The control retaining only the latest interval in order scored 0.342112 overall. All signed variants have descriptive series intervals spanning zero. Keep the selected forecast. The next comparison should isolate recent synchronized activity from longer histories and score short-lived changes between snapshots.

### A 100-configuration search for team advantage

The [literature review](literature.md#research-leads-from-the-100-agent-review) groups 100 leads into ten themes. The [GPU screen](development/hundred.csv) tests a narrower set of hypotheses. Each of ten input sets feeds either a plain or a residual network for five tasks. Each task updates its own component of the selected forecast at 25% weight. The five tasks predict all outcomes directly, whether the round ends, which side wins given an ending, whether the advantage changes given continuation, and the direction given a change. The score in every row is five-outcome Brier, even for specialists.

The shared inputs describe state, phase, economy and routes. The additional sets describe clocks, movement bursts, motion over multiple lags, current pose, team spread, turning, responses to teammates' health declines, movement interactions with context and the combined features. Each model averages predictions at epochs 8, 10 and 12. Both seeds run on the same eight team-excluded development folds. The mean rows pool the 20 models per task. The vs_base column compares a model to its own architecture and target with shared inputs only. It is zero by convention for pooled rows.

Only 16 of 100 configurations improved the overall score, and none had a positive lower interval bound. The lowest overall loss was 0.342124 against 0.342211 for the selected model. That direction model included posture changes half a second, one second and two seconds after another teammate lost health. It improved eight of 16 series. Its descriptive interval for gain spans −0.000326 to +0.000517 before accounting for model selection. Full-roster loss worsened from 0.409846 to 0.410043.

### Which part of the response signal helped?

The [four-seed follow-up](development/follow.csv) repeated the direction experiment with new initializations on the same games. Shifting health events cyclically by three half-second steps tests the timing relationship. Zeroing the response features retains the individual health-decline counts and input width. Patches summarize one-second intervals of speed, turning, posture shifts and health losses. The phase variant adds interactions with a 60-second threshold. These are simple feature tests inspired by temporal modeling papers.

| Direction input | Overall five-outcome Brier | Seeds beating the selected model |
| --- | ---: | ---: |
| Shared inputs | 0.342248 | 0/4 |
| Teammate response | 0.342169 | 3/4 |
| Shifted event timing | 0.342205 | 1/4 |
| Health counts without response | 0.342144 | 4/4 |
| One-second patches | 0.342398 | 0/4 |
| Patches with round phase | 0.342429 | 0/4 |

The health-count model beat the response model in every follow-up seed but beat the selected forecast in only eight of 16 series. Its full-roster score was 0.409459, an improvement of 0.000387 with a series interval from −0.000463 to +0.001276. Keep the current team forecast. More initializations reduce uncertainty about training randomness but do not add new games. Validation and independent confirmation remain closed.

Run from the project root with the existing local development caches, CUDA and scikit-learn available.


    python studies/chimera15/hundred15.py 31015 41015
    python studies/chimera15/checkhundred15.py
    python studies/chimera15/hundred15.py --follow 51015 61015 71015 81015
    python studies/chimera15/checkfollow15.py

### Does the order of movement and health changes add information?

Run python studies/chimera15/signature15.py with the same development caches. In [signature.csv](development/signature.csv), four seconds of player speed, turn magnitude, health loss and route change are paired with teammate and opponent movement and health loss. The model pools signed areas across currently active players on each team. Reversing time flips their sign. Shuffling all channels together within a window preserves totals and simultaneous relationships.

In the direction blend the ordered model scored 0.342250 Brier against 0.342199 for totals and 0.342253 after shuffling. With all ten active it scored 0.410298 against 0.409840 for totals. The change blend also lost to totals. Keep the existing forecast. These results apply to this summary and linear model. They leave open whether a model can learn specific player interactions from longer sequences.

### What gets lost between five-second labels?

Across 11,618 [linked development windows](development/paths_audit.csv), 338 had a change in active-player count difference that disappeared by five seconds. In another 67 the first change and final change pointed in opposite directions. Changes are measured relative to the starting difference. These counts cover linked continuing play and do not measure round endings.

We trained a shared player encoder on 17 observations with teammate and opponent context. Seven recipes cover the endpoint alone, first-change hazards, three joint 3D futures, a single future, masked reconstruction, all three auxiliary methods together and a control that rotates future paths among active teammates. Hazards use two competing rates per half-second. Pretraining hides 30% of active histories in expectation and reconstructs eight motion steps from the remaining inputs. An initial pilot exposed the final motion step. The reported runs mask it and replace the pilot entirely.

Each forecast averages epochs eight and ten across three seeds in eight development folds. The blend replaces a quarter of the conditional three-way prediction, preserving the selected round-ending probabilities. Single-player substitutions repeat the current state throughout one history with zero movement and leave the other nine histories fixed. The [freeze results](development/paths_freeze.csv) measure sensitivity to this artificial input. They cannot identify how a different player decision would have changed the outcome.

The [trajectory diagnostic](development/paths_trajectory.csv) averages Euclidean error over active observations within each linked scene, then over scenes and equally over folds and seeds at epoch ten. Displacements are divided by 300 and clipped to ±4 per coordinate. The oracle picks a hypothesis after seeing the whole scene and is unavailable at prediction time. The [drift control](development/drift.csv) extrapolates the last half-second displacement with a fixed retention factor per step. Of six tested values, 0.75 gave the lowest error at 0.54238 compared with 0.61548 for staying still and 0.76396 for constant velocity.

| Forecast | Overall Brier | All ten active |
| --- | ---: | ---: |
| Selected | 0.342211 | 0.409846 |
| Endpoint alone | 0.345884 | 0.417147 |
| Combined | 0.345490 | 0.416930 |
| Endpoint with routes | 0.343482 | 0.414416 |
| Masked with routes | 0.343332 | 0.414134 |
| Combined with routes | 0.343736 | 0.414924 |

[Direct](development/paths_loss.csv) and [route](development/routepaths_loss.csv) forecasts both trail the selected model. Joint trajectory error reached 0.55128 without routes compared with 0.63481 for shuffled teammates. That difference translated to only 0.000061 team Brier gain over the shuffled control, with a descriptive series interval from −0.000173 to +0.000277. The route model with masked training improved the [direction-only blend](development/routepaths_components.csv) by 0.000035 overall and won seven of 16 series.

With all ten active, [freezing one player's history](development/routepaths_freeze.csv) in the route endpoint model increased Brier loss by 0.001258 on average across 47,350 substitutions, with an increase in every series. This test also freezes route features for that player. It shows that the model uses information in the histories, but cannot isolate movement from changing map context. The endpoint model itself still trails the selected forecast. Validation and independent confirmation remain closed.

    python studies/chimera15/checkpaths15.py --test
    python studies/chimera15/paths15.py --both
    python studies/chimera15/checkpaths15.py
    python studies/chimera15/checkpaths15.py --route
    python studies/chimera15/drift15.py

### Can the network improve a simple movement forecast?

We trained each trajectory head to predict corrections to the 0.75 retention forecast and restored that forecast before measuring position error. The shuffled control rotates corrections among active teammates. We reused the three non-trajectory controls with identical inputs and seeds. The [joint mean error](development/respaths_trajectory.csv) fell from 0.55128 to 0.54362, still above 0.54238 for uncorrected drift. The [route version](development/resroutepaths_trajectory.csv) reached 0.54580.

For the joint model, more accurate paths coincided with [worse team Brier](development/drift_team.csv) by 0.000313 without routes and 0.000124 with routes. The combined route model improved by 0.000356 over its direct equivalent, winning ten of 16 series. Its [overall Brier of 0.343380](development/resroutepaths_loss.csv) still trails 0.342211. Development data informed our choice of retention. These comparisons are exploratory.

    python studies/chimera15/paths15.py --both --residual
    python studies/chimera15/checkpaths15.py --residual
    python studies/chimera15/checkpaths15.py --route --residual
    python studies/chimera15/comparepaths15.py

### Does timing improve the selected team forecast?

We kept the selected six-seed scene model and added two training tasks on linked windows. A team head predicts the fraction of ten half-second observations where the count difference is above, equal to or below its starting value. A player head predicts the first inactive interval conditional on becoming inactive by five seconds. Training weights are 0.25 and 0.1 respectively. This conditional time distribution excludes censored examples. The original quarter-weight change update is unchanged.

[Development Brier](development/duration_team.csv) rose from 0.342211 to 0.342418 with duration, 0.342329 with individual timing and 0.342390 with both. Neither aligned target beat its control overall. We rotated durations within batch and final change class and rotated player times across newly inactive players in each batch.

With ten active, duration beat its rotated control in 14 of 16 series by 0.000844 on average. The two three-seed blocks disagreed on the sign. Its 0.409902 still trails the selected 0.409846. Keep the existing model.

    python studies/chimera15/checkduration15.py --test
    python studies/chimera15/duration15.py
    python studies/chimera15/checkduration15.py

### Which individual histories matter to the selected model?

We refit the six selected networks and replace the first 16 frames for one player at a time. The last observation stays intact, including its accumulated activity summaries. For each channel block we repeat its final value backward. Two additional tests reverse earlier frames or substitute those of the preceding teammate in cyclic roster order. We score the teammate test only with all ten active. The other nine players and shared context remain fixed, including any information they contain about the substituted player.

The [sensitivity table](development/substitute_sensitivity.csv) averages loss increases over active players within each window before weighting windows. Probability shifts refer to the conditional change model before blending. We separately test [adjustments](development/substitute_adjust.csv) that add or subtract half the sum of intact minus substituted change probabilities across active players per seed, clipped to the unit interval before the usual quarter-weight blend. These adjustments reuse overlapping information across channels and players. The tests measure model sensitivity and cannot establish what would have happened in a different replay.

**Route history is the strongest overall lead in this screen.** Increasing the change estimate in proportion to its sensitivity to earlier route distances lowered overall Brier from 0.342211 to 0.342005. Both three-seed blocks improved, by 0.000221 and 0.000181. The six-seed comparison improved 14 of 16 series. The [calibration diagnostic](development/substitute_calibration.csv) replaces each adjustment by its weighted mean within development series, active count and baseline probability bin of width 0.1. This uses other development forecasts without labels and is only a diagnostic. The individual correction beat this control by 0.000138 overall.

Reversing history gave a misleadingly strong lead when used to adjust full-roster predictions. Brier fell from 0.409846 to 0.406573 when every represented round receives equal weight within each series after restricting to full rosters. Under the original weighting, those same windows contributed just 0.000002 improvement to the overall score. A window's weight depends on how many other windows from its round remain in the evaluation. The global_gain column preserves original weights. Reversal alone worsened overall Brier to 0.342247.

The route adjustment is exploratory after testing multiple blocks and scales. The existing forecast remains selected pending replication. The intact refit matched the cached six-seed predictions within 0.000001.

    python studies/chimera15/substitute15.py
    python studies/chimera15/checksubstitute15.py
    python studies/chimera15/calibsub15.py

### Does varying the available history help training?

We shortened histories in 25% of training draws by repeating the earliest retained observation back to the start. We retained one, five or nine observations with equal probability and sampled this choice separately for each player, jointly for teammates or jointly for the whole scene. The snapshot control always retained one observation when shortened. All forecasts used intact histories at evaluation.

Across six seeds [individual shortening](development/shorten_team.csv) scored 0.342264, team shortening 0.342416, scene shortening 0.342397 and the snapshot control 0.342367. All trailed the original 0.342211 and both seed blocks agreed. Keep the full histories during training.

    python studies/chimera15/shorten15.py
    python studies/chimera15/checkshorten15.py

### Does the route correction repeat with fresh seeds?

**Yes, on the same development games.** We fixed the adjustment at half the sum of individual route effects before fitting six fresh seeds. The [paired result](development/routeconfirm_team.csv) was 0.342417 intact and 0.342192 adjusted. Every seed improved individually and the ensemble improved in all 16 series. The estimated gain was 0.000225 with a descriptive series bootstrap interval of 0.000143 to 0.000314. This comparison measures training variation. The games are shared with discovery and independent confirmation remains closed.

With all ten active, the separately weighted result improved by only 0.000189 and its interval crossed zero. Those windows contributed 0.000203 of the overall improvement under the original weights. Neither the 16-series win count nor the original weighting establishes a consistent benefit in every full-roster game.

| Input changed for each player | Overall Brier gain |
| --- | ---: |
| All four route distances | 0.000225 |
| Opponent distances | 0.000226 |
| Teammate distances | 0.000004 |
| Nearest distances for both sides | 0.000223 |
| Mean distances for both sides | 0.000055 |
| Final two seconds of earlier observations | 0.000170 |

Distances follow the navigation graph with a straight-line fallback. Each intervention preserves the complete current observation. Applying the route change to all players simultaneously recovered 0.000184. The separate changes gained another 0.000041 in 12 series. In [pooling controls](development/routecontrast.csv), retaining only the strongest absolute player effect gained 0.000105, removing that player gained 0.000140 and using log odds gained 0.000181. These are exploratory comparisons. Some histories encode overlapping relationships, so these effects cannot be interpreted as independent player contributions.

    python studies/chimera15/checkrouteconfirm15.py --test
    python studies/chimera15/routeconfirm15.py
    python studies/chimera15/checkrouteconfirm15.py
    python studies/chimera15/routecontrast15.py

### Does the route correction transfer to excluded maps?

We excluded both the evaluated teams and the evaluated map from training and reproduced the [map-excluded reference](development/routetransfer_team.csv) to 0.000001. This test scores the binary probability of a count change given continued play. Its scale and target differ from five-way Brier.

The six-seed route correction **failed this transfer test**. Brier rose from 0.138892 to 0.139235 alone and from 0.140318 to 0.140363 in a quarter-weight blend with the direct map-excluded model. Only five of 16 series improved in either comparison. Changing just the older observations improved the blend by 0.000033, an exploratory result among several [map comparisons](development/routetransfer_maps.csv). Keep the original forecast.

    python studies/chimera15/routetransfer15.py
    python studies/chimera15/checkroutetransfer15.py

### Can access to space predict round wins?

[Analyst commentary](literature.md) motivated a test of whether one player preserves access to regions the other four would lose. We chose 128 spread-out navigation nodes per map by repeatedly selecting the farthest node from the existing set in the largest connected component. A side has potential access when its closest active player is within 1,500 distance units and at least 100 units closer than the other side, excluding ties at the threshold. Removing each active player in turn verifies which nodes depend on that player. These equally weighted samples approximate reachability. They cannot establish visibility, communication or intent.

At five observations spaced two seconds apart we measured potential access, overlap, backup, gains, losses and dependence on individual players. A shared recurrent encoder with attention also saw the ordinary 17-frame history. We averaged epochs 5, 8 and 12 across three seeds on eight team-excluded development folds. We tested a 25% blend with the existing winner forecast. Controls included straight-line distances, current access only, reversed earlier samples, zero added features, removing the individual channel and moving individual values to the next teammate slot. The last control includes inactive slots and is easiest to interpret with all ten active.

The [winner forecast](development/territorywin.csv) scored 0.152987 Brier with route access, 0.152885 with zero added features and 0.152640 for the existing forecast alone. Across 8,725 windows with no roster change in the previous eight seconds the blend scored 0.171556 against 0.170982 for the existing forecast. Generic access did not improve winner prediction. We next test whether access to specific objectives is more informative than access to equally weighted locations.

    python studies/chimera15/territory15.py
    python studies/chimera15/territorywin15.py
    python studies/chimera15/checkterritory15.py

### Does access to likely objectives explain rotations?

We extracted objective events from the 83 development and extra replays. For each fold we estimated two frequent regions from the training replays on that map, also excluding the replay being encoded. We chose the most densely supported navigation node within 450 units of observed locations and a second supported node over 900 route units away. These are estimated regions, with no guarantee that both distinct objectives are represented. Each replay is keyed by series and filename because two series shared a filename. [Coverage](development/arrival_coverage.csv) reached 10,411 of 12,396 evaluation windows. Missing regions yield zero added features.

At each historical sample we measured the shortest and second-shortest distances by side, the second player's distance relative to the closest opponent and all ten individual distances. The two regions are ordered by current second-player distance on T. These comparisons describe potential arrival order, without estimating actual travel times or intent.

The [quarter-weight blend](development/arrivalwin.csv) worsened winner Brier from 0.152640 to 0.153669. Repeating the current region features scored 0.153012. Using just the first arrival in place of the second scored 0.153874. For windows without a recent roster change, route history scored 0.172039 versus 0.170982 for the original model. The zero-feature network reproduced the previous territory control. Retain the existing winner forecast.

    python studies/chimera15/objectives15.py
    python studies/chimera15/arrival15.py
    python studies/chimera15/arrivalwin15.py
    python studies/chimera15/checkarrival15.py

### What the eight-second history misses

**The objective clock carries information beyond the recent replay.** We aligned recorded objective events to the freeze-end clock for all 83 development and extra replays. All 4,290 event-active windows matched the recorded flag, with no disagreements across the 17 observations per window. Of those, 1,692 are development evaluation windows. Only elapsed time and the event actor's recorded position at or before the forecast are used. This is a spectator view. The actor position is a proxy for objective location.

On the [five-way endpoint with both teams and map excluded](development/phasemap.csv), a phase-specific boosted tree scored 0.500083 Brier without the extra clock. Capping elapsed time at eight seconds scored 0.500069, rounding down to five-second increments scored 0.474620 and exact elapsed time scored **0.463854**. Exact timing improved the ordinary tree on all eight maps and 15 of 16 series. These scores cover the active phase alone and are not comparable to full-game scores. Adding individual distance and movement summaries to the clock scored 0.462967 using direct distance and 0.468594 using navigation distance. Neither established an additional benefit over time.

In the [usual team-excluded evaluation](development/phaseend.csv) we kept the selected forecast outside the active phase. A 25% blend during that phase reduced overall five-way Brier from 0.342211 to 0.341782 with the clock alone. Direct distances with history reached 0.341716, improving 11 of 16 series with a descriptive gain interval from 0.000151 to 0.000857. The difference from current direct distances alone was 0.000100 with an interval spanning zero. Much of the gain comes from recovering elapsed time. This does not establish that individual contributions are understood.

### Round winner in the active phase

[Phase-specific logistic models](development/phasevalue.csv) used elapsed time, the closest two players per team, local counts and changes since the earliest eligible sample within eight seconds. The 25% blend with direct distances and history improved active-phase winner Brier from 0.081068 to 0.078907. Preserving original weights across all windows reduced overall Brier by 0.000244, with 12 series improving. Under [additional map exclusion](development/phasevalue_maps.csv), comparing standalone models only, the clock plus current route distances scored 0.079695 against 0.082622 for ordinary features. Adding history worsened this to 0.080548.

A [six-seed recurrent model](development/phasegru.csv) using each player's distance had a smaller overall gain of 0.000064 with direct distances. A separate [joint winner and activation model](development/winpath.csv) used subsequent observed activation only as training supervision before activation. Its winner blend scored 0.153022 against 0.152640 for the reference and 0.152771 after rotating auxiliary labels within winner class and training batch. Events outside sampled windows can be missed by that auxiliary task. Keep the selected forecast while checking the phase-specific gains on development data.

    python studies/chimera15/winpath15.py
    python studies/chimera15/checkwinpath15.py
    python studies/chimera15/eventclock15.py
    python studies/chimera15/phasevalue15.py
    python studies/chimera15/phaseend15.py
    python studies/chimera15/phasemap15.py
    python studies/chimera15/phasegru15.py
    python studies/chimera15/checkphasegru15.py

### Can we isolate the clock effect?

A [five-outcome recurrent model](development/phasejoint.csv) trained across all phases did little with the clock. The active-only 25% update scored 0.342914 overall versus 0.342919 with no added features. Both trailed the selected 0.342211. We therefore tested a narrower question. Can training replays reveal when continued play in the next observation becomes unlikely?

A depth-one decision tree learns one split from elapsed objective time and whether the round ended within five seconds. Each fold uses only eligible training rows. For the later branch we estimate the five outcome frequencies with half a count of smoothing per outcome. The primary update changes only the total probability assigned to round endings and preserves the existing conditional distributions. Earlier windows remain untouched. We tested this after inspecting the development time distribution, so the results are exploratory.

The [exact clock](development/clockgate.csv) flagged 75 of 12,396 development windows. All 75 ended within five seconds. Overall Brier fell from 0.342211 to **0.341822**, improving in all 16 series. Rounding elapsed time down to five seconds flagged 88 windows, including 13 that continued, and worsened Brier to 0.343285. Excluding the evaluated map when fitting the [threshold and frequencies](development/clockgate_folds.csv) still scored 0.341824. The underlying team forecast in this last test retained its original team-excluded training split. Only the clock adjustment was tested for map transfer.

### Combining the clock with individual route history

We paired the clock update with the earlier half-weight sum of individual route sensitivities. The route adjustment changes the probability of a count change conditional on continued play. The clock updates the probability of continued play itself.

| Six-seed block | Intact | Routes | Clock | Both |
| --- | ---: | ---: | ---: | ---: |
| Initial | 0.342211 | 0.342005 | 0.341822 | 0.341617 |
| Fresh | 0.342417 | 0.342192 | 0.342029 | 0.341804 |

The [combined update](development/joinclock.csv) improved 16 of 16 series in each block. The blocks share games and clock predictions. These results provide no new evidence that the route correction transfers to unfamiliar maps. The selected forecast remains unchanged and independent evaluation stays closed.

    python studies/chimera15/phasejoint15.py
    python studies/chimera15/checkphasejoint15.py
    python studies/chimera15/clockgate15.py
    python studies/chimera15/joinclock15.py

### Does the replay's current information state add anything to movement?

We aligned four additional spectator replay fields to all ten player slots at the same 17 observations across 83 replays. We verified every slot's coordinates and health against the cached histories, then cleared fields for inactive players. The [coverage audit](development/observer_audit.csv) counts overlapping windows, not independent events. The replay's spotted flag was present at forecast time in 504 of 12,396 development windows and somewhere in 3,426 histories across 35 evaluation demos. Among positive player observations with a subsequent sample, only 23.4% remained positive half a second later. This is a recorded game state. It does not tell us which person noticed something, their beliefs, or what teammates communicated.

In the [initial screen](development/observer.csv), adding current flagged-player counts by side to a logistic change model improved the quarter-weight blend by 0.000289 against the same model without those counts. That blend still trailed the clock-adjusted reference. We next kept the reference and applied only the fitted contribution of the new fields to its log odds. Each training fold controls for state, phase, routes, economy, motion and elapsed objective time. Separate classifiers estimate count change given continued play, direction given a change, and round winner. The combined update leaves round-ending probabilities fixed.

The [current counts](development/markshift.csv) lowered development five-way Brier from 0.341822 to 0.340929, improving 14 of 16 series. The estimated gain was 0.000893, with a descriptive series interval from 0.000547 to 0.001264. Windows with no roster change during the previous eight seconds contributed 0.000660 under the original weights. Change alone gained 0.000768. Direction alone gained 0.000121 with an interval spanning zero. For round winner, Brier fell from 0.152640 to 0.152362. Fitting just the correction with the evaluated map also excluded gave 0.340898 for the endpoint and 0.152381 for winner. The underlying forecasts retain their original team exclusions.

Using the same flag one second earlier gave only 0.000069 endpoint improvement. Pooling both sides into a single count gave 0.000780. Much of the predictive information therefore concerns whether the count is about to change. Better prediction here does not establish the value of a player's decision.

    python studies/chimera15/observed15.py
    python studies/chimera15/observer15.py
    python studies/chimera15/markshift15.py

[Timing and assignment controls](development/markaudit.csv) show the limits of this result. Using the flag half a second earlier gained only 0.000114. Shuffling predicted adjustments within each series and map worsened the endpoint by 0.000447. Swapping sides at evaluation preserved some endpoint gain but worsened winner Brier by 0.000402. Adding interactions with the flagged player's movement, route distance, health and flash duration gained 0.000744. Rotating the flag among active teammates gained 0.000878. This screen found no advantage from matching those interactions to the correct individual. The contemporaneous counts reduced log loss as well as Brier on both tasks. All tests reuse the development games.

    python studies/chimera15/markaudit15.py

### Can a shared player encoder learn the same information?

We added the four observed channels to each player's 17-step sequence. We compared the same 80-input network with zeros, current observations only, complete histories and each channel in isolation. The assignment control rotates complete traces among currently active teammates while preserving team totals. All recipes used six seeds and the original quarter-weight change update.

The [full-history network](development/observefit_team.csv) scored 0.342098 against 0.342264 with zeroed inputs, 0.342092 with only current observations and 0.342141 with rotated histories. Its improvement against the 76-input selected reference changed sign between the two three-seed blocks. We have little evidence that the recurrent model uses the correct player's prior observations better than the present snapshot.

    python studies/chimera15/observefit15.py
    python studies/chimera15/checkobservefit15.py

### Do the earlier adjustments duplicate each other?

We applied the existing route adjustment to conditional change, retained the learned clock update to round endings, then added the current per-side flag contribution to change and direction log odds. We did not tune the three weights together. In the [combined development comparison](development/stackmark.csv), initial Brier fell from 0.342211 to **0.340738** and fresh-seed Brier fell from 0.342417 to 0.340913. Each block improved in all 16 series and seven of eight maps. Both blocks share games, clock estimates and flag coefficients.

Under original weights, windows with no roster change in the preceding eight seconds contributed 0.001173 of the initial 0.001473 gain. Full rosters contributed 0.000539 and overlap that subset. Route history added 0.000191 beyond time and current flags, and the current flags added 0.000879 beyond time and route history. The combined model is exploratory. None of these comparisons establishes why a particular decision was valuable, and the route adjustment still lacks evidence of transfer to new maps.

    python studies/chimera15/stackmark15.py

### Does the last second contain more than the current observation?

We resampled the final second at 8 Hz in the 83 listed replays. Coordinates, health, yaw, pitch and four replay fields agree with the original three observations at shared timestamps. Missing intermediate player samples use the preceding observation only. Across all windows, 40 player samples in four windows needed this substitution. The [evaluation audit](development/densemarks_audit.csv) found 20 in two windows. Denser sampling detected a spotted flag in 1,094 development windows, only 24 more than three observations did.

In the [timing comparison](development/densemarks.csv), the best exploratory endpoint update kept the current count by side and the averages of the preceding four and earlier four samples. Relative to current counts alone it gained 0.000237, with essentially the same result excluding the two affected windows. The round-winner score worsened by 0.000037. Attaching movement to the flagged player failed to beat assigning it to another active teammate.

We then added the two half-second averages to the [clock, route and current-count model](development/recentmark.csv). Updating only direction reduced overall Brier from 0.340738 to **0.340481** in the initial block and from 0.340913 to 0.340656 in the fresh block. Both improved on 12 series and eight maps. Updating change alone slightly worsened both blocks. When only the flag coefficients excluded the evaluated map, the direction improvement was 0.000259 in the initial block. Neither the other forecast components nor the games were independent in that comparison.

The [roster audit](development/cuebreak.csv) holds the recent change update fixed and isolates the direction effect. Of a 0.000263 overall gain, 0.000147 came from just 796 windows with a roster reduction in the previous second. The other 11,600 contributed 0.000116. Over the longer eight-second history, the unchanged-roster group contributed slightly negatively in the earlier direction-only comparison. Recent interactions warrant more study. The result does not explain the value of positioning during long stretches without a roster change.

    python studies/chimera15/densecue15.py
    python studies/chimera15/densemarks15.py
    python studies/chimera15/recentmark15.py
    python studies/chimera15/cuebreak15.py

### Can the model anticipate which player receives the next flag?

An auxiliary head predicted whether each active player would receive a spotted flag during the next two or five seconds of a linked continuing window. It used the original histories without flag inputs. Against rotating training targets among active teammates, [individual Brier](development/nextmark_player.csv) fell from 0.028697 to 0.027346 over two seconds and from 0.060512 to 0.057203 over five seconds. Both improved in all 16 series. The [team forecast](development/nextmark_team.csv) still scored 0.342261 and 0.342367 respectively against 0.342211 for the original forecast. A better forecast of individual observations did not translate into a better team forecast here.

    python studies/chimera15/nextmark15.py
    python studies/chimera15/checknextmark15.py

### How does the group move after a player is spotted?

At each half-second sample we tracked each active player's last flagged position and measured how close teammates and opponents were to it and how their distances changed. Older observations received less weight. The teammate control rotates flags among active teammates before computing those summaries and restores the actual instantaneous flag channel. Tests cover future-frame edits, empty flags and player order for the unrotated features.

With all ten still active, the [six-seed response model](development/cuememory_team.csv) improved five-outcome Brier from 0.411269 for the teammate control to 0.409940, improving 14 of 16 series. It also beat the instantaneous flag channel alone by 0.001322. The selected forecast on those windows scored 0.409846. Across all windows the response model scored 0.342355 against 0.342211 selected, and its gain over rotated flags was just 0.000129 with a series bootstrap interval crossing zero. This is an exploratory subgroup result. The comparison changes only the change-probability component of the older forecast.

    python studies/chimera15/cuememory15.py
    python studies/chimera15/checkcuememory15.py

### Who was involved in recent replay events?

We aligned 40,776 recipient and half-second pairs with observed health decreases across 83 development and training replays, counting overlapping history windows separately. The [binary logistic probes](development/contactvalue.csv) controlled for health changes, aggregate event involvement, reciprocal links, recent flags and existing state, clock, economy and movement features. We added the source player's remaining health, movement and distance relative to the recipient's recorded location. The peer control substitutes the next active teammate's context while preserving the event graph. These probes score round wins and the direction conditional on a future imbalance separately. Their binary Brier scores are on a different scale from the five-outcome score.

Adding the linked context worsened round-win Brier by 0.000154 versus totals and by 0.000169 when the evaluation map was also excluded from training. In the 1,491 windows with past links and eight seconds of unchanged rosters it worsened by 0.000840 and 0.000512 respectively. The positive direction result in the 360 eligible windows there had wide intervals spanning zero. We found no convincing benefit from those summaries.

    python studies/chimera15/contact15.py
    python studies/chimera15/contactvalue15.py

### Where did the response model's gain come from?

The [localization audit](development/cuememory_local.csv) breaks down the weighted gain without changing the denominator. Only 215 of 4,735 ten-active windows had any nonzero delayed group response channel in the original model. **0.001313 of the 0.001329 gain over the teammate control came from the other 4,520 windows.** The gain therefore gives little evidence that the model used group movement after a cue at prediction time. Separate training runs can change predictions even when these channels are zero. This audit does not isolate all individual memory channels or differences in the rotated input.

In a separate [round-winner probe](development/cuevalue.csv), we included side counts at each historical observation and recent dense summaries, then added the latest and historical average group responses. The gain over counts alone was 0.000013 and became a loss of 0.000081 with map exclusion. Among unchanged rosters with any earlier flag (stable_link here, 511 windows), the response summaries performed worse than rotated locations in both splits. All four intervals crossed zero.

    python studies/chimera15/cuelocal15.py
    python studies/chimera15/cuevalue15.py

### Does another player take over a vacated position?

The [handoff probe](development/handoff.csv) compares a player's earlier location with the nearest surviving teammate and opponent now, weighted by how far the original player moved over two, four and eight seconds. We control for distances within each snapshot and individual displacement. The reverse control swaps the two snapshots for the added features while retaining the same survivors. These are straight-line distances. Permuting teammates preserves the summaries and stationary trajectories score zero.

On unchanged rosters the added features worsened winner Brier by 0.000102 against the control without handoffs. Excluding the evaluated map as well worsened it by 0.000169. Among all ten active on excluded maps the features beat reversed time by 0.000435 but lost to the simpler control by 0.000920. There is no consistent evidence here that the order of movement helps.

    python studies/chimera15/handoff15.py

### What changes during quiet play?

We [paired forecasts five seconds apart](development/quietvalue.csv) in the same round and compared each with the eventual winner. Each subset weights series and then rounds equally. In 7,332 pairs with unchanged health and no sampled spotted flag, the existing winner forecast improved by 0.000466. That includes 204 objective state transitions, where the gain was 0.025929. In the remaining **7,128 quiet pairs**, the forecast moved 1.29 percentage points on average in absolute terms but Brier worsened by 0.000086. On 3,207 quiet pairs with all ten active it barely changed. These are retrospective subsets. A quiet interval can still include unrecorded information or events between samples.

For the mixed movement subset, one side had at least two players displaced by 500 or more units and another displaced by at most 100. The updated forecast gained just 0.000015 across those 1,095 pairs. This comparison cannot credit any one player or separate clock effects from movement.

    python studies/chimera15/quietvalue15.py

### Is newer spatial information useful when we hold the clock fixed?

The [geometry comparison](development/quietspace.csv) holds phase, clock, roster and economy inputs at their latest values in a logistic winner model. Replacing five-second-old route and motion summaries together with current ones improves Brier by 0.001579 on quiet pairs and 0.001864 when also excluding the evaluation map. A model trained on current summaries may be sensitive to inconsistent inputs. We therefore also trained separate logistic models on identical linked rows with either current or lagged geometry. The gains fell to 0.000780 and 0.000623, with both intervals crossing zero.

One result changes the interpretation. On quiet ten-player pairs the current spatial model lost to a refitted phase, economy and clock model by 0.006876. With map exclusion it lost by 0.008392 across all 16 series. On reduced rosters with map exclusion it improved by 0.004989. The models shared coefficients across roster sizes. The opposing results warrant testing whether the same movement means different things at different stages of a round. These scores concern the logistic probes alone.

    python studies/chimera15/quietspace15.py

Fitting separate models for ten active players and for reduced rosters widened the difference. On excluded maps the spatial features worsened ten-player Brier by 0.012698 and improved reduced-roster Brier by 0.004744 against the respective state controls. On reduced rosters the fresh features improved by just 0.000013 over five-second-old features. Geometry may carry useful context even when the latest movement adds little. All models used linked training rows for these comparisons. Quiet play was a scoring subset only.

### Does the response model transfer to different maps?

Excluding the evaluation map from the [six-seed change model](development/cuetransfer_team.csv) reduced the ten-player gain over rotated teammate cues from 0.001329 to 0.000269. The latter interval spans zero and the two seed blocks disagree in sign. The [localization check](development/cuetransfer_local.csv) attributes only 0.000048 of this gain to windows with an active delayed response channel. Other forecast components retain their earlier training splits. This tests transfer of one component only.

    python studies/chimera15/cuememory15.py --maps
    python studies/chimera15/cuelocal15.py --maps
    PYTHONPATH=studies/chimera15 python -c 'from checkduration15 import main; main("cuetransfer", ("response","peer","current"), [("peer","response"),("current","response")])'

### Can we recognize quiet play as it unfolds?

The [rolling gate](development/quietgate.csv) checks the latest eleven half-second observations. It requires ten active players, no observed change in health or objective state and no sampled spotted flag. This selects 3,837 windows, including windows without a previous recorded five-second prediction. A logistic model trained on full rosters uses phase, economy and clock data. Adding route and movement at one tenth scale imposes stronger shrinkage on those features. Only eligible windows receive a new estimate.

A half blend with the context model moved overall winner Brier from 0.152640 to 0.152529. Excluding the evaluation map from the new component moved it to 0.152763. Full-strength spatial features worsened both comparisons. The original forecast remains preferable. The all-window and eligible-only results each recompute series and round weights, so their gains can have different signs.

    python studies/chimera15/quietgate15.py

### Can the model predict who takes over a position?

In [3,834 linked quiet windows](development/inherit.csv), we forecast separately for each player whether they will remain active and move at least 400 units in five seconds while a teammate ends within 400 units of their starting location. There were 3,174 positives across 38,340 player forecasts. The arrival variant also requires the teammate to start outside the radius, leaving 1,392 positives. Distances are straight-line 3D measurements. Three unlinked windows are excluded only from this future-label analysis.

For the teammate outcome, including other players' approach over one and four seconds lowered individual Brier from 0.078907 to 0.078013 against a control with spacing and own movement. With the map excluded it fell from 0.079153 to 0.078242. Both improved on seven of eight maps. On the stricter arrival task, gains were 0.000422 and 0.000452. Rotating only the group movement summaries among teammates narrowed those arrival gains to 0.000262 and 0.000294 with intervals spanning zero. The analogous opponent outcome occurred only 224 times and showed little improvement.

The [winner probe](development/inheritwin.csv) instead uses completed exchanges in the preceding five seconds. With controls for phase, economy, distance moved and spacing, adding exchange counts worsened Brier by 0.000519 or 0.000021 with map exclusion. Reversing the interval gave slightly worse scores than using the actual order, with wide intervals. Forecasting teammate movement remains easier than connecting it to the eventual winner.

    python studies/chimera15/checkinherit15.py
    python studies/chimera15/inherit15.py
    python studies/chimera15/inheritwin15.py

### Does the trained model actually use the group response?

We reproduced the six-seed response forecast and [changed the inputs at scoring time](development/fixedcue_team.csv) with weights fixed. The same inference batch boundaries are used for each comparison. Predictions must agree within 0.000001 on histories with no flags. Removing all flag channels worsened five-outcome Brier by 0.000553. Preserving just the instantaneous channel cost 0.000193, but retaining the player's own memory while removing both group channels cost only 0.000020. The separate teammate and opponent removals cost 0.000017 and 0.000004. The [window breakdown](development/fixedcue_local.csv) also shows that individual memory can affect windows with no delayed group features. These inputs can change model behavior without demonstrating communication or intentional cooperation.

    python studies/chimera15/cuefixed15.py
    PYTHONPATH=studies/chimera15 python -c 'from checkduration15 import main; from cuefixed15 import MODES; import cuelocal15; main("fixedcue", ("response",*MODES), [(k,"response") for k in MODES]); cuelocal15.main("fixedcue")'

### Do fixed-weight cue effects survive map exclusion?

The [map-excluded change component](development/fixedtransfer_team.csv) retained most of the useful information through each player's own history. Keeping only instantaneous flags cost 0.000226 five-outcome Brier. Keeping personal memory and removing the four group channels cost 0.000010. Rotating the historical cues among teammates cost 0.000249 on ten-player windows, but [only 0.000033](development/fixedtransfer_local.csv) came from windows with nonzero delayed group features. The remaining components retain the original folds.

    python studies/chimera15/cuefixed15.py --maps
    PYTHONPATH=studies/chimera15 python -c 'from checkduration15 import main; from cuefixed15 import MODES; import cuelocal15; main("fixedtransfer", ("response",*MODES), [(k,"response") for k in MODES]); cuelocal15.main("fixedtransfer")'

### Do team movement patterns carry extra information?

The [trajectory clusters](development/centroid.csv) summarize the players active at prediction time at five observations two seconds apart. Each observation includes team separation, mean and maximum distance from each team's center and displacement of each center from its current position. We standardized features and fitted twelve clusters within each training fold. Adding cluster membership to a phase, economy and clock model worsened winner Brier by 0.000385 across all windows and by 0.001244 with map exclusion. Permuting just the three intermediate observations yielded similar scores.

For the [trio comparison](development/pack.csv), we chose each side's three players with the shortest mean triangle perimeter over those five observations. We tracked separation between groups, their movement, the distances of the other two players and how much those players stayed in place as the group moved. The endpoint-only control retained the same trio selection. All logistic models included phase, economy, objective state and current route summaries. We restricted fitting and scoring to full rosters. Only the new components exclude the evaluation map in the transfer rows.

On 4,734 continuing windows the trio features reduced five-second change Brier from 0.191638 to 0.181360. Most of that gain also appeared with a random trio (0.181484). Minimum, average and maximum displacement for each side scored 0.179844 and the selected change forecast scored 0.178873. Travel distance also beat the trio on excluded maps. On eventual winner prediction, the trio worsened Brier by 0.000808 against the state control. This provides evidence for the importance of recent movement when anticipating a change, with little support for attributing the gain to specific group roles.

    python studies/chimera15/centroid15.py
    python studies/chimera15/pack15.py

### Can auxiliary supervision distinguish teammates who give up space?

We added a per-player head to the six-seed scene model. It predicts whether an active player will still be active five seconds later, move at least 400 units and have a teammate within 400 units of the original location. The stricter arrival task also requires the teammate to have started outside the radius. The control randomly assigns the two auxiliary labels together among active teammates in training. The original player state targets remain intact. Future positions supply training labels and scoring targets only.

In the [player comparison](development/succession_player.csv), takeover Brier fell from 0.064771 to 0.062494 across 93,610 forecasts. Among pairs with different outcomes, the model ranked the correct player higher 74.49% of the time against 67.36% for shuffled labels. Among 1,954 pairs matched to within 150 units of nearest opposing route length and 50 units of recent one-second displacement, accuracy was 63.25% against 59.54%. These scores weight pairs within each window and then balance rounds and series. They measure which player's position will be occupied, without identifying the arriving teammate.

The [team forecast](development/succession_team.csv) did not improve overall. The takeover model scored 0.342318 versus 0.342211 selected and 0.342310 with shuffled labels. With all ten active the gain over the selected forecast was 0.000026 and reversed sign between seed blocks. This is an auxiliary prediction result on development games.

    python studies/chimera15/checksuccession15.py --test
    python studies/chimera15/succession15.py
    python studies/chimera15/checksuccession15.py

### Do earlier rounds change the meaning of a formation?

Following [siuhy's discussion of changing pace](literature.md), we compared five samples of each team's path over eight seconds with earlier rounds in the same replay, regulation half and clock second. Both snapshots must have all ten active. Of 12,396 development windows, 3,417 had at least one such earlier round. Tests reverse the input row order and drop later rounds to verify that earlier summaries remain unchanged. No prior outcome labels enter these features.

The [first comparison](development/repetition.csv) measures 3D path distance using minimum-cost assignment within a team, matching sorted player slots or shifting the old slots by one. It summarizes the latest available comparison, the mean and the minimum. The logistic controls include the number of earlier matches, route, phase, economy and movement. In 2,743 quiet eligible windows, same-slot history reduced binary change Brier from 0.162877 to 0.162155, but shifted slots scored 0.162070. There was little evidence for predicting direction or the eventual winner.

We then [updated the five-outcome forecast](development/repeatimpact.csv) by the difference in change log odds between two fold-fitted models with and without earlier paths. This preserves the forecast of direction and round endings. Across all windows, minimum-cost matching improved Brier from 0.340481 to 0.340377. Comparing all 25 possible current and earlier player pairs per side scored 0.340395. With the evaluation map excluded from both correction fits, the all-pairs version scored 0.340228 and improved on 13 of 16 series and all eight maps. The fresh seed block moved from 0.340656 to 0.340399. Both use the same games. Only the correction fits exclude the evaluated map and earlier rounds from that replay remain available as inputs. These exploratory comparisons cannot establish that a team recognized its opponent's plan.

    python studies/chimera15/repetition15.py
    python studies/chimera15/repeatimpact15.py

The [timing controls](development/repeattime.csv) independently reproduce the all-pairs distances. In the map-excluded correction, reversing each earlier trajectory scored 0.340285 and holding its last position fixed scored 0.340265. Comparing with the earliest available eight-second history of those same earlier rounds scored 0.340225, essentially tying the clock-matched result. Across the replay pool three rounds lacked a window at second ten, so we used the earliest recorded window for each round. This control still uses the same qualifying earlier rounds. Using only the first positions in the current history scored 0.340509. The earlier paths may provide a useful map-relative reference for movement, even without matching the exact second. These results give little reason to credit individual player identity or a deliberate change of pace.

    python studies/chimera15/repeattime15.py

### Does the team need to have played the opening before?

The [opening comparison](development/openingref.csv) uses the first recorded eight-second window of each earlier round in the regulation half. Earlier rounds need no longer have ten players active at the current clock time. We summarize mean and maximum distance between active players on the same side across rounds at five corresponding samples, then retain the latest, mean and minimum summaries. Only the correction models exclude maps in transfer tests. All scores cover the full development set and leave forecasts outside the indicated group unchanged.

On 4,000 eligible ten-player windows, adjusting the probability of a count change lowered overall five-outcome Brier from 0.340481 to 0.340365 under team exclusions and to 0.340216 with map exclusion added. Using the current round's own opening instead scored 0.340478 and 0.340440. For second-half windows, the first-half occupants of the same side also provided a useful reference. The map-excluded gain was 0.000122 against 0.000139 for the same half. Team-specific tactical memory is only one possible explanation. Updating direction had little effect. The change adjustment worsened results on reduced rosters.

The [reference controls](development/openingaudit.csv) compare the same eligible windows. Reversing earlier paths cost 0.000086 in the map-excluded correction. Substituting the opposite side cost 0.000559. Averaging each side's mean and maximum across earlier openings scored 0.340151. This version repeats four inputs three times to match the original width, which also reduces their effective regularization.

    python studies/chimera15/openingref15.py
    python studies/chimera15/openingaudit15.py

### Do navigation paths improve the opening reference?

We compared directed graph distances from the earliest positions in the current round with reverse paths, undirected paths and 3D straight-line distances. We use straight-line distance when a navigation center is at least 180 units away or a route is unavailable. The [coverage audit](development/anchorpath_audit.csv) found 5,695,406 usable forward distances across 5,773,900 player pairs and samples. Navigation centers approximate movement and do not encode all replay-specific obstacles.

The [current-round test](development/anchorpath.csv) found a small winner gain for forward paths on full rosters, with a series interval spanning zero. For the [earlier-round comparison](development/openroute.csv), direct distances scored 0.340151 against 0.340276 for forward routes with map exclusion, and 0.340333 against 0.340386 under team exclusions. The direct version gave no clear gain in direction or winner prediction. This comparison measures changes in a development forecast, without establishing that a particular opening caused an advantage.

    python studies/chimera15/anchorpath15.py
    python studies/chimera15/openroute15.py

### Does the teammate assignment result transfer?

When the scene model also excluded the evaluation map, [takeover assignment](development/successionmaps_player.csv) improved from 68.09% with shuffled supervision to 73.69%. The gain fell to 2.81 percentage points on the 1,954 matched pairs and the interval included zero. Individual takeover Brier improved in all 16 series. The [team forecast](development/successionmaps_team.csv) scored 0.343905 against 0.343777 for shuffled takeover labels. The other forecast components retain their original folds.

    python studies/chimera15/succession15.py --maps
    python studies/chimera15/checksuccession15.py --maps

### How much weight should the opening distances receive?

The [regularization screen](development/openshrink.csv) uses four numbers. For each side we average the mean and the largest player-pair path distance across previous openings. Repeating these standardized columns changes the relative penalty in the logistic model without adding information. We tested one, three, six and twelve copies. At twelve, development Brier fell from 0.340481 to 0.340242 under team exclusions and to **0.339881** when the correction also excluded the evaluation map. The latter improved on all eight maps and 11 of 16 series. Quiet windows contributed 0.000347 of the 0.000600 overall gain. On the same games with the fresh seed block Brier fell from 0.340656 to 0.340051. The team-only interval included zero. This was an exploratory sweep on repeatedly used games and the best result was at the edge of the range.

    python studies/chimera15/openshrink15.py

The [player removal tests](development/openrank.csv) rank current players by their average maximum distance from earlier openings. Dropping the most distant player on each side raised the map-excluded score from 0.339881 to 0.340083. Dropping the least distant raised it to 0.339901. The T-side summaries alone scored 0.339855, while CT-side summaries alone scored 0.340482. This identifies where the adjustment gets its predictive information. It does not measure the causal impact of removing a player from the game. Scaling four columns by the square root of twelve instead of duplicating them reproduced the score within 0.000001.

    python studies/chimera15/openrank15.py

One random player omission scored 0.339759, better than retaining everyone. We therefore [repeated the control twelve times](development/openrandom.csv) with new random draws. In the map-excluded comparison the full model beat nine of twelve draws, whose mean Brier was 0.339978. Dropping the most distant player beat only two draws. The control changes which current paths enter the added features. It leaves all ten players in the underlying forecast.

    python studies/chimera15/openrandom15.py

### Does each player need a distinct opening reference?

The [six-seed opening model](development/openplayer_team.csv) measures each active player's distance to same-side opening paths from previous rounds in the regulation half. The eight channels include mean, nearest and farthest distances averaged across openings, variation in the means, the three distances for the last opening and an availability flag. Synthetic checks cover missing early frames, player order, the half boundary and changing later observations.

Aligned histories scored 0.342606 on the five-outcome forecast. Assigning them to another active teammate scored 0.342895, repeating the side average scored 0.342768 and reversing the earlier paths scored 0.342825. Yet the zero-channel model also scored 0.342768 and the older selected model scored 0.342211. On ten-player windows the aligned and zero-channel models were almost tied. The network distinguishes some incorrect assignments, but the explicit correction remains more useful.

    python studies/chimera15/checkopenplayer15.py
    python studies/chimera15/openplayer15.py --prepare
    python studies/chimera15/openplayer15.py
    PYTHONPATH=studies/chimera15 python -c 'from openplayer15 import MODES; from checkduration15 import main; main("openplayer", MODES, [(k,"aligned") for k in MODES[1:]])'

### Is the opening effect just a clock adjustment?

The [sensitivity analysis](development/openstress.csv) tested five scales for the four standardized opening distances. The lowest development Brier for a map-excluded correction was 0.339799 at scale 2.0 versus 0.339806 at 1.25. The latter improved all eight maps and had slightly better log loss. Larger scales worsened Brier. With team exclusions alone the best tested scale was 0.866 and its Brier gain was 0.000239. Sampling eight training subsets from the team folds with the same row counts as the map-excluded fits and averaging their log-odds adjustments gave a gain of 0.000245. Reducing sample size alone did not reproduce the 0.000600 map-excluded gain at that scale.

At 0.866, replacing the four distances with their training means at the same clock second gave only 0.000041 improvement under map exclusion. Subtracting that adjustment from the actual adjustment gained 0.000484. Under team exclusions the corresponding gains were −0.000510 and 0.000457. This decomposition acts on log odds, so the Brier gains need not add. It suggests comparing movement relative to what is typical for the time into the round.

The [within-replay check](development/openpairs.csv) pairs different rounds from the same half at exactly the same clock second and ranks pairs where only one has a change. Each series receives equal weight. The map-excluded correction improved accuracy from 82.68% to 82.74% across 2,302 pairs. Among 235 quiet pairs with baseline chances within five percentage points, accuracy fell from 54.62% to 53.66%. The fresh seed block gave a small gain on its own matched subset. Both intervals include zero. Overall Brier gains have not translated into reliable discrimination among closely matched rounds.

    python studies/chimera15/openstress15.py
    python studies/chimera15/openpairs15.py

### What happens after one player moves away from the usual opening?

Four seconds before prediction, we selected one player per side by the largest average distance to prior opening paths over the preceding four seconds. The [response probe](development/leadspace.csv) measured how far that player moved, the initial distances of both groups to that position and how much closer teammates and opponents came in the next four seconds. We controlled for individual displacement summaries over both intervals. Selecting the least distant player, substituting a teammate and omitting the subsequent response provided comparisons.

The farthest-player features worsened five-outcome Brier by 0.000041 for the change update and worsened winner Brier by 0.000091 under team exclusions. Both losses increased with map exclusion. The direction gain was less than 0.000006 in both settings. Distance from earlier openings alone appears insufficient to identify the player whose movement matters for a later team decision.

    python studies/chimera15/leadspace15.py

### How long does the opening signal last?

The [horizon study](development/opendelay.csv) followed each eligible ten-player window until the first five-second checkpoint with a count imbalance, the end of the round or the horizon. At round end the winning side supplies the direction. Equal losses leave the count balance unchanged. We trained a separate three-class logistic model per horizon on development folds. The three outcomes are T advantage, CT advantage and no resolution yet. We excluded unresolved histories with missing links, at most four of 4,000 windows. An independent traversal of every replay round reproduced the target at each horizon.

Under map exclusion the opening features improved three-class Brier by 0.002529 at five seconds and 0.001352 at ten. They worsened it by 0.001775 at twenty and 0.002815 at thirty. Under team exclusions the five-second gain was only 0.000039 and all longer comparisons worsened. The opening features mainly signal an imminent change. There is little evidence here for forecasting which side will gain over a longer interval. These scores belong to separate models and targets from the five-outcome forecast.

    python studies/chimera15/opendelay15.py

### Does the history of all ten players add more than their opening positions?

For each player we distributed one unit across the five opponents by softmax of negative 3D distance with a scale of 400 game units. We summarized the largest, smallest and standard deviation of the five totals and the average of the five individual peak weights, then swapped sides. These describe concentration in replay coordinates. They cannot establish visibility, intent or who was responding to whom.

The [history comparison](development/balancepath.csv) changes forecasts on 3,974 development windows with all ten active and at least one earlier five-second checkpoint. The correction controls for current concentration, history length and recent state. We verified invariance to within-side reordering, exact overlap between linked histories and independently recomputed prefix means. Scores include unchanged rows. Only the adjustment excludes the evaluated map in the map tests.

The [timing controls](development/balanceaudit.csv) give an important qualification. For T proximity to CT positions, change from the prior average beat change from five seconds back on 14 of 16 series with map exclusion, gaining 0.000083 in winner Brier. But the earliest available snapshot alone scored 0.152510 against the unadjusted 0.152640. Once the earliest snapshot and most recent change were included in the control, adding the prior mean gained only 0.000013 with map exclusion and lost 0.000001 under team exclusions. There was little evidence of learning the direction of the next count imbalance.

The [frozen movement controls](development/balancefreeze.csv) restricted the comparison to 3,311 eligible regulation windows with a complete previous round snapshot at the same time on the same side. Using the observed early snapshot gained 0.000072 under map exclusion. Holding either side at its position eight seconds earlier lost 0.000016 or 0.000065. The previous round lost 0.000085. All paired series intervals in this restricted test crossed zero. The early signal weakened on this subset and does not establish a benefit from coordinated movement. No model promotion.

    python studies/chimera15/balancepath15.py
    python studies/chimera15/balanceaudit15.py
    python studies/chimera15/balancefreeze15.py

### Can individual opening references transfer across maps?

In the [map exclusion study](development/openplayermaps_team.csv), all six seeds favored correctly assigned opening histories over a teammate's histories. Five-outcome Brier improved from 0.344098 to 0.343863. But zeroing the extra channels scored 0.343882, pooling scored 0.343833 and reversing the historical paths scored 0.343828. The aligned model beat zero on only six of sixteen series. On ten-player windows that comparison changed sign between seed groups. Assigning a misleading history hurts, while adding a correct history has little demonstrated value. Only the scene component excluded the evaluated map, so the older selected forecast is a reference under different training conditions.

    python studies/chimera15/openplayer15.py --maps
    PYTHONPATH=studies/chimera15 python -c 'from openplayer15 import MODES; from checkduration15 import main; main("openplayermaps", MODES, [(k,"aligned") for k in MODES[1:]])'

### Do movements toward a location matter more when the team retains it?

The [observed movement test](development/flowvalue.csv) considers the past five seconds with all ten active. For each player's earlier location, we record whether any opponent came at least 400 units closer and ended within 750 units, or started within 750 and moved at least 400 farther away. We distinguish the original player remaining within 400 units from a teammate occupying that radius after the original player leaves. All distances use 3D coordinates and ignore walls.

The winner correction controls for separate totals of those events on each side. Linking them at the same location worsened winner Brier by 0.000015 with team exclusions and 0.000011 when also excluding the evaluated map from the correction. Rotating the opposing movement flags among teammates did slightly better in both tests. The paired intervals span zero. These results give no support for using this definition of retained space as an advantage score.

    python studies/chimera15/flowvalue15.py

### Can the model tell whose location opponents will approach?

We froze each active player's location at the forecast time and tracked the other side for five seconds. An approach means an opponent moves at least 400 units closer and finishes within 750. A departure means an opponent starts within 750 and moves at least 400 farther away. The moving opponent must remain active. The focal player need not. The events can co-occur. These are relative movements, without evidence of line of sight or intent.

The [six-seed player experiment](development/rivalflow_player.csv) covers 93,610 active player observations in 11,618 linked development windows. A shared scene network predicts one event per player alongside the team task. For same-side pairs where exactly one location saw an approach, the model ranked the correct location higher 82.46% of the time versus 61.40% with shuffled player supervision. This is a conditional ranking, weighted by window, round and series. On pairs with similar recent displacement and route distance the scores fell to 71.31% and 63.09%.

[Stronger controls](development/rivalflow_control.csv) change the interpretation. We estimated event rates in successively finer groups using nearest range, number of nearby opponents and a five-second linear projection from one second of motion. We also trained boosted trees on distances and motion over one and four seconds. Each control trains within the same development split. The trees achieved 85.38% approach ranking and 92.77% departure ranking, beating the network on both. Even when teammates were within 100 units of the same nearest-opponent distance, the trees led on approach ranking, 74.30% to 70.30%.

An equal average of tree and network probabilities improved **approach Brier to 0.034411**, from 0.035271 for trees and 0.035248 for the network. It beat trees in all 16 series and the network in 14. In 3,834 quiet windows it scored 0.035733 versus 0.036096 for the network, with the paired interval crossing zero. The blend barely changed departure Brier relative to trees. For departures we also set the network probability to zero whenever no opponent started within 750. That simple constraint raised ranking from 83.42% to 89.47%.

The [team forecast](development/rivalflow_team.csv) still scored 0.342332 with approach supervision versus the selected 0.342211. The blend applies to the auxiliary movement predictions only. This is evidence of complementary information about movement, with no established improvement in predicting advantage or winning. These repeated comparisons use development data only.

    python studies/chimera15/rivalflow15.py --test
    python studies/chimera15/rivalflow15.py
    python studies/chimera15/rivalflow15.py --score
    python studies/chimera15/flowcontrol15.py

### Does predicted approach add value before the count changes?

We estimated approach probabilities with boosted trees within each outer training split. The training rows for the advantage model received forecasts from three inner folds grouped by series. The evaluation rows received forecasts trained on the full outer training partition. We checked series separation, linked future rows, map exclusions and test coverage. The map restriction applies to the new models only. All adjustments apply only with ten players active and scores include the unchanged rows.

The first adjustment uses the mean and maximum probability per side. The second adds the sum of probabilities on players who moved less than 50 units in the past second, divided by five. Its control rotates probabilities among teammates before combining them with the movement indicator.

The [nested comparison](development/flowimpact.csv) improved five-outcome Brier by 0.000198 under team exclusions and 0.000110 when also excluding the evaluation map, by adjusting the probability of an imbalance. Both series intervals span zero. Adjusting which side benefits gave essentially zero gain. The winner forecast worsened by 0.000019 and 0.000056 respectively. Linking the probabilities to nearly stationary players added little over the rotated control. Knowing where movement is likely still leaves the value of that movement unresolved.

    python studies/chimera15/flowimpact15.py

### Does an unexpected approach predict who benefits?

For 3,974 ten-player windows, we looked back exactly five seconds and retrieved the approach probabilities that the nested tree models would have assigned then. The current state and observed approach totals for each side enter the control. The first adjustment adds each side's earlier mean probability. The second also sums one minus the earlier probability over locations that actually saw an approach and divides by five. A placebo rotates those probabilities among teammates before matching them to observed approaches. This measures prediction error from replay geometry. It does not tell us what surprised the players.

In the [linked history test](development/flowsurprise.csv), adding location-specific surprise over the earlier mean improved winner Brier by 0.000004 under team exclusions and 0.000001 when the adjustment also excluded the map. Under map exclusions the whole adjustment improved five-outcome Brier by 0.000050 through the chance of imbalance, but just 0.000003 came from adding location-specific surprise. The whole adjustment worsened it by 0.000014 under team exclusions. Direction barely changed. The original predicted approach study reproduced byte for byte after sharing the training code.

    python studies/chimera15/flowsurprise15.py

### Does the approach forecast transfer?

Both movement models excluded the evaluated map in addition to the team split. The [neural forecast](development/rivalflowmaps_player.csv) ranked the approached location correctly in 81.32% of discordant teammate comparisons. The [equal blend](development/rivalflowmaps_control.csv) scored 0.034757 approach Brier versus 0.035447 for trees and 0.035852 for the network. It improved on the respective models in 14 and 15 of 16 series. In quiet windows it scored 0.036362 versus 0.036923 for the network. Trees alone were nearly as good for ranking, 85.20% versus 85.47% for the blend.

For the [five-outcome forecast](development/rivalflowmaps_team.csv), correct approach supervision beat shuffled labels by 0.000976 on ten-player windows. Across all windows the gain was 0.000106 and changed sign between seed groups. The overall score of 0.343564 trails the selected 0.342211 trained under different map restrictions. Only the scene component of that team forecast excluded the map.

    python studies/chimera15/rivalflow15.py --maps
    python studies/chimera15/rivalflow15.py --maps --score
    python studies/chimera15/flowcontrol15.py --maps

### Why comparing rounds from the same half can mislead

We trained a six-seed round winner network using the same clock, objective state and full rosters in different rounds from the same replay half. Each epoch rotates the training partner. A comparison loss on logit differences gives equal outcomes a target of one half. Controls remove that loss, scramble its targets or give the recurrent model only its last frame, which still includes trailing summaries. Each forecast uses one window at inference.

The [winner test](development/roundcontrast_winner.csv) scored 0.164970 Brier versus 0.152640 for the existing candidate. A quarter blend scored 0.153138. The paired model ranked the T win higher 66.93% of the time against 64.41% for the candidate on 3,673 windows with at least one opposite outcome among the six cyclic partners. Partners can repeat. **That ranking is confounded by the scoreboard.**

The [audit](development/roundcontrast_matched.csv) gives equal weight to each series and enumerates all unique qualifying window pairs with opposite outcomes. A rule that favors the round where T started with a worse score differential scored 74.70% over 6,124 pairs. It scored 100% on all 924 consecutive-round pairs. The later scoreboard already includes the earlier result. Given opposite outcomes, that change determines the ordering. The scoreboard is available at each forecast time, but the paired metric rewards exploiting the link between rounds. This diagnostic cannot establish that the network used that shortcut.

Requiring both sides to be within 2,500 equipment value and 50 health points across rounds left 410 pairs. The paired network scored 61.82%, the last-frame control 64.10% and the scoreboard rule 81.86%. The additional economy control uses boosted trees on health, armor, equipment, remaining money and clock. Matching on resources alone fails to remove this problem. We retain single-window Brier as the decision metric.

    python studies/chimera15/roundcontrast15.py --test
    python studies/chimera15/checkroundcontrast15.py --test
    python studies/chimera15/roundcontrast15.py
    python studies/chimera15/checkroundcontrast15.py
    python studies/chimera15/contrastmatch15.py

### What happens when training partners come from different matches?

With both team and map exclusions, [within-half comparison training](development/roundcontrastmaps_winner.csv) scored 0.176049 winner Brier. The [paired audit](development/roundcontrastmaps_matched.csv) still gave the scoreboard rule perfect ranking on adjacent opposite-result pairs. Map exclusion cannot fix a dependency in the evaluation itself.

We changed training to pair different series within each training fold. Among regulation windows with ten active players, greedy matching in random order uses the same map, clock and objective state and favors similar team totals for health, armor and equipment. It uses no winner labels to find partners. We removed both match scores and the round index from the network. We evaluate each window separately. The controls use the same matched examples.

The [cross-series study](development/crossround_winner.csv) scored 0.166840 for paired training and 0.167373 without the comparison loss. The last-frame version with trailing summaries scored 0.164849. A quarter blend of the paired model with the candidate scored 0.153798, worse than the candidate alone at 0.152640. We have no evidence that the recurrent history improved winner prediction here.

    python studies/chimera15/roundcontrast15.py --maps
    python studies/chimera15/checkroundcontrast15.py --maps
    python studies/chimera15/contrastmatch15.py --maps
    python studies/chimera15/crossround15.py
    python studies/chimera15/checkroundcontrast15.py --cross

### When does revising a winner forecast help?

We compared predictions of the same round result exactly five seconds apart. If the update is D, the old probability P and the outcome Y, the improvement in squared error is 2 D (Y − P) − D². The [revision study](development/revision.csv) checks this identity and reports the weighted mean of D (Y − P) as alignment and of D² as energy. We verified identical overlapping frames and outcomes. Each subgroup has its own round and series weights. The comparison conditions on reaching the later window.

| Observed interval | Windows | Earlier candidate Brier | Updated candidate Brier |
| --- | ---: | ---: | ---: |
| Roster changed | 2,749 | 0.165394 | 0.111101 |
| Roster unchanged | 8,869 | 0.160422 | 0.159645 |
| All ten active | 3,974 | 0.223657 | 0.223185 |
| Quiet with all ten active | 3,207 | 0.225230 | 0.225233 |

In quiet intervals the cross-series paired model moved its probability by about 0.090 root mean square, versus 0.020 for the candidate. Its Brier worsened by 0.004905 over those five seconds. The candidate was almost unchanged in accuracy. These comparisons do not isolate the causal value of a play.

We also [tested smaller revisions](development/revisiongate.csv). A full-roster logistic winner model receives the current phase, clock and resources. Holding these fixed, we substitute current route and movement summaries for those observed five seconds earlier. Adding a quarter of the resulting probability difference to the earlier candidate worsened quiet Brier by 0.001072 against holding the old probability. With the map excluded from the logistic fit, it worsened by 0.000473. Simply averaging the old and new candidate scored 0.225136 on quiet windows, an inconclusive gain of 0.000097 over the current estimate.

    python studies/chimera15/revision15.py
    python studies/chimera15/revisiongate15.py

### What makes a revision useful without a roster change?

In the [map transfer test](development/crossroundmaps_winner.csv), cross-series comparison training scored 0.171506 against 0.170571 for ordinary training with the same examples. On quiet windows the paired model [worsened by 0.003002](development/revisionmaps.csv) over the preceding five seconds. The existing candidate retained its original training folds throughout.

We partitioned the 8,869 linked intervals without a roster change into disjoint groups, giving priority to objective changes, then health changes, then a sampled spotted flag. [Each contribution](development/steady_events.csv) uses the weights of the entire unchanged-roster group. The contributions add to its 0.000776 improvement in winner Brier.

| First applicable condition | Windows | Contribution |
| --- | ---: | ---: |
| Objective changed | 254 | +0.000498 |
| Health changed | 1,226 | +0.000371 |
| Spotted flag present | 261 | −0.000010 |
| None of these | 7,128 | −0.000083 |

Objective and health changes account for the entire net gain in this sample. In the last group the series interval runs from −0.000507 to +0.000310. We cannot conclude that movement has no value there. This test measures how much the existing forecast extracts from the new observations.

A [recursive filter](development/steady_filter.csv) held the last estimate whenever roster, health and objective were unchanged. This improved overall candidate Brier from 0.152640 to 0.152301 but helped only eight of sixteen series. Holding it on roster stability alone worsened Brier to 0.154448. We verified the recursive result against a separate lookup of the last eligible update and checked that altering later forecasts left the earlier outputs unchanged.

### Can the network learn when to keep its forecast steady?

We trained the same six-seed winner network with an extra penalty of four times the squared difference between adjacent probabilities. Applying it only when the roster stayed unchanged [improved Brier](development/steady_winner.csv) from 0.163462 to 0.160081 in aggregate and improved 15 of 16 series. Comparing two dropout passes of the same input scored 0.162307. Penalizing every linked update scored 0.161513. The unchanged-roster version improved quiet Brier from 0.237243 to 0.232072. It still trails the existing candidate at 0.225233 on those windows. A quarter blend also fell short overall. No promotion.

    python studies/chimera15/crossround15.py --maps
    python studies/chimera15/checkroundcontrast15.py --cross --maps
    python studies/chimera15/revision15.py --maps
    python studies/chimera15/steady15.py --test
    python studies/chimera15/steady15.py
    python studies/chimera15/checksteady15.py
    python studies/chimera15/revisionevents15.py
    python studies/chimera15/revisionfilter15.py

### Does a penalty for large updates transfer?

With map and team exclusions, the [stable-roster penalty](development/steadymaps_winner.csv) improved overall winner Brier from 0.168503 to 0.163120 across all sixteen series. Penalizing every linked pair scored 0.164939. On quiet full-roster windows the stable penalty improved Brier from 0.248591 to 0.240641. These are comparisons within one network family. The existing candidate at 0.152640 overall used different training restrictions. For the regularized network, [updates without observed events](development/steadymaps_events.csv) contributed just 0.000003 of the unchanged-roster improvement. [Half smoothing](development/steadymaps_filter.csv) until health, roster or objective change gained another 0.000475 overall with an interval spanning zero.

### Can motion summaries help beyond current position?

We trained each [input comparison](development/steadyspace_winner.csv) for two epochs with six seeds. The resources model keeps health, economy, clock, phase and nonspatial history. Static adds current 3D position, orientation, posture, route and player spacing. Moving also adds velocity, social interactions, recent activity and cumulative movement using one recurrent step. Long uses all 17 steps. We perturbed prior positions to check static inputs and current positions and routes to check resource inputs.

| Inputs | Overall winner Brier | Quiet ten-player Brier |
| --- | ---: | ---: |
| Resources | 0.157088 | 0.225835 |
| Static | 0.155547 | 0.226838 |
| Moving | 0.154827 | 0.224992 |
| Long | 0.155212 | 0.225660 |
| Existing candidate | 0.152640 | 0.225233 |

Moving beat static by 0.001846 in quiet windows, with a descriptive series interval of 0.000073 to 0.003834. It also beat the same inputs without the penalty by 0.001615. Several channels changed together. The comparison does not establish whether associating particular histories with individual players matters. The overall candidate remains ahead.

### When is a quiet position worth updating?

The [motion audit](development/revisionmotion.csv) partitions intervals without roster, health or objective changes or a sampled spotted flag. It counts players displaced at least 400 units in 3D over five seconds. It marks a side as moving together when at least two qualify and their summed vector has at least 80% of the sum of their individual lengths. We checked invariance to reordering players within each side. Among ten active players the estimated contributions for all four combinations of team alignment have intervals spanning zero.

With reduced rosters and no qualifying movers, the candidate's update worsened Brier by 0.003798 within 528 windows using weights inherited from the reduced group. [Holding the prior forecast](development/holdmotion.csv) only there improved overall Brier from 0.152640 to 0.152569. Carrying it forward recursively scored 0.152538. The single-step gain fell to 0.000008 in the corresponding 377 ten-player windows. In [2,000 random controls](development/holdrandom.csv) matching counts by series, roster size, objective and 20-second clock bin, 7.4% of draws equaled or beat the candidate's single-step gain. We explored multiple cutoffs and groups on these rounds. This is exploratory evidence for selective smoothing, insufficient for a model change.

    python studies/chimera15/steady15.py --maps
    python studies/chimera15/checksteady15.py --maps
    python studies/chimera15/revisionevents15.py --maps
    python studies/chimera15/revisionfilter15.py --maps
    python studies/chimera15/steadyspace15.py --test
    python studies/chimera15/steadyspace15.py
    python studies/chimera15/checksteady15.py --space
    python studies/chimera15/revisionmotion15.py
    python studies/chimera15/holdmotion15.py

### Is a motion summary useful because of the player it belongs to?

The earlier quiet-window improvement did not transfer consistently. With the evaluation map excluded, the [first six seeds](development/steadyspacemaps_winner.csv) gave quiet winner Brier of 0.227850 for moving versus 0.227267 for static. The unchanged-roster penalty still helped against the same moving model without the penalty, by 0.001588 overall.

We retrained with six fresh seeds. The peer control rotates velocity, social interactions and trailing summaries together among active teammates. Pooled replaces these channels with their active side mean. Both preserve team totals. Current position, pose, resources and route remain in place. Separate controls zero one set of channels at a time.

| Quiet windows | [Team exclusions](development/steadyassign_winner.csv) | [Team and map exclusions](development/steadyassignmaps_winner.csv) |
| --- | ---: | ---: |
| Correct assignment | 0.226630 | 0.226609 |
| Static | 0.227895 | 0.226586 |
| Peer | 0.226647 | 0.226637 |
| Pooled | 0.226733 | 0.226338 |

Correct assignment beat peer by only 0.000018 and 0.000029 respectively, with both series intervals spanning zero. Removing social interactions improved overall Brier by 0.000446 under map exclusion. Several of these channels duplicate current state information. These tests give little evidence that this network needs to know which teammate supplied the movement history. They leave open the possibility that training on altered inputs taught the model to compensate.

    python studies/chimera15/steadyspace15.py --maps
    python studies/chimera15/checksteady15.py --space --maps
    python studies/chimera15/steadyassign15.py --test
    python studies/chimera15/steadyassign15.py
    python studies/chimera15/steadyassign15.py --score
    python studies/chimera15/steadyassign15.py --maps
    python studies/chimera15/steadyassign15.py --maps --score

### Does the fitted network rely on correct motion assignment?

We reproduced every original forecast exactly with the fresh seeds. With the weights fixed, we rotated active players' motion summaries by one through four slots within each side. With smaller rosters this can repeat a rotation or restore the original ordering. We also rotated one side or one channel group at a time. Checks cover inactive slots, team totals, inverse rotations and agreement with the retraining control.

In the [fixed-weight test](development/fixedmotion.csv) the mean absolute change in predicted winner probability was 0.36 percentage points across quiet ten-player windows. Averaging losses over the four rotations gave 0.226555 Brier versus 0.226630 with the correct assignment. Across all windows the corresponding scores were 0.155699 and 0.155775. These small reversals caution against interpreting the motion summaries as evidence of reliable player-specific valuation. Changes in the inputs can also produce implausible combinations of posture and movement.

    python studies/chimera15/fixedmotion15.py --test
    python studies/chimera15/fixedmotion15.py

### Are the swaps misleading because teammates occupy different positions?

The [map-excluded replication](development/fixedmotionmaps.csv) reproduced every original probability exactly before the swaps. In quiet full-roster windows, rotating the active motion summaries on both sides changed winner estimates by 0.35 percentage points on average. Correct assignment scored 0.226609 Brier against 0.226546 averaged over rotations.

We [ranked rotations](development/swapmatch.csv) using the current 3D location, nearest teammate distance and nearest opponent distance. Each window has two reciprocal pairs of rotations. We averaged losses within the lower and higher distance pairs separately. These are relative comparisons among available rotations. Even the closer option can move summaries between quite different positions. With map exclusions and ten players in quiet windows, the closer rotations scored 0.226509 and the farther ones 0.226583. Neither comparison gave reliable evidence that the model benefited from correct assignment.

### Can a player-specific interaction help the network?

For each active player, the network learns 32 geometry features and 32 motion features. We subtract the active side mean from each set, multiply corresponding entries, and add a learned projection of these products to that player's representation before attention. The underlying network still gets the original inputs. Controls rotate only the added motion representation, multiply the side means, omit centering or zero the new term. We checked player reordering, singleton teams, finite gradients and exact reproduction of the prior forecast with the zero term.

Under [team exclusions](development/rolegate_winner.csv) the interaction worsened overall Brier by 0.000105 against zero. Under [team and map exclusions](development/rolegatemaps_winner.csv) it worsened by 0.000115. In quiet ten-player windows on excluded maps it gained 0.000231 over the rotated control but lost 0.000008 against zero. Both intervals include zero. We found no consistent advantage to adding this product.

    python studies/chimera15/fixedmotion15.py --maps
    python studies/chimera15/swapmatch15.py
    python studies/chimera15/rolegate15.py --test
    python studies/chimera15/rolegate15.py
    python studies/chimera15/rolegate15.py --score
    python studies/chimera15/rolegate15.py --maps
    python studies/chimera15/rolegate15.py --maps --score

### Do explicit relationships among all ten players improve winner forecasts?

We added one directed connection per ordered pair of active players, up to 90 connections per window. It describes current 3D spacing and how the gap changed over one, four and eight seconds. To distinguish who moved, it also measures how the gap would have changed with either endpoint fixed at its earlier position. The network pools learned features separately for teammates and opponents, weighting closer players more heavily. The original player inputs stay available in all comparisons. Tests cover stationary histories, inactive players, within-side ordering and gradients. Disabling the new connections reproduced the earlier six-seed model exactly.

Under [team exclusions](development/pairflow_winner.csv), the new network scored 0.155758 winner Brier versus 0.155775 without connections and 0.155772 using only current distances on the connections. On quiet ten-player windows it scored 0.226592 versus 0.226630 without connections. Restricting connections to opponents scored 0.226473. Reassigning the pooled summaries to teammates scored 0.226604. The series intervals for these comparisons all span zero. Round winner labels alone provided little evidence of a gain from modeling these pair relationships.

    python studies/chimera15/pairflow15.py --test
    python studies/chimera15/pairflow15.py
    python studies/chimera15/pairflow15.py --score

### Can we predict who moves toward whose current position?

The [map exclusion repeat](development/pairflowmaps_winner.csv) of the preceding experiment scored 0.156087 against 0.155736 with connections removed. We therefore tried teaching the network to predict movement directly.

For each active player, freeze their current 3D position. Five seconds later, has each other active player moved at least 250 units closer, changed distance by less than 250, moved at least 250 farther, or become inactive? Inactivity takes priority. The focal player need not remain active. A full scene supplies 90 directed forecasts. Only linked windows have labels. Quiet pair scores need links in both directions, leaving 3,205 windows versus 3,207 for quiet winner scores.

Training adds half the mean pair cross entropy per window to the winner objective. Static connections omit movement history on the edges while retaining player motion. Scrambled training rotates labels among eligible players on the same side for each focal player. Pair Brier sums squared errors over four classes, averages eligible pairs per scene and applies the usual round and series weighting. Its scale differs from binary winner Brier.

| Development split and pair type | Static edges | Moving edges | Motion trees | Trees with context |
|---|---:|---:|---:|---:|
| Teams, teammates | 0.473495 | 0.467667 | 0.441608 | 0.416342 |
| Teams, opponents | 0.461407 | 0.456950 | 0.440908 | 0.413854 |
| Maps, teammates | 0.483210 | 0.479276 | 0.442936 | 0.418778 |
| Maps, opponents | 0.470161 | 0.467256 | 0.441965 | 0.415529 |

Moving edges beat static and scrambled controls in all 16 series under both [team](development/pairfuture_pairs.csv) and [map](development/pairfuturemaps_pairs.csv) exclusions. Yet a simple frequency table using side, gap and straight-line projections from one and four seconds of history already beats the moving network. The [team](development/pairfuture_prior.csv) and [map](development/pairfuturemaps_prior.csv) controls include an equal blend and a variant sharing each player's network inactivity probability across focal locations.

[Boosted trees](development/pairtrees.csv) use the same sample of up to 80,000 training pairs per fold for each comparison. Adding clock, health, objective state, active counts, facing relative to the focal location and route features improved on kinematics in all 16 series. Even among players still active five seconds later in quiet map-excluded windows, three-class Brier fell from 0.333344 to 0.319511 for teammates and 0.323422 to 0.310269 for opponents. That diagnostic conditions on a future outcome and renormalizes probabilities. The future mask is never an input.

**The winner result remains open.** Auxiliary supervision improved [team](development/pairfuture_winner.csv) winner Brier from 0.157180 to 0.156339 and [map](development/pairfuturemaps_winner.csv) from 0.157266 to 0.156978. Static edges scored 0.156314 and 0.156908 respectively. Neither moving model beat the existing 0.152640 development candidate. These forecasts measure predictability of movement relative to a point. They cannot establish intent, strategic value or causation.

Run each training and scoring command again with --maps before running the trees. The tree script reads both sets of local predictions.

    python studies/chimera15/pairflow15.py --maps
    python studies/chimera15/pairflow15.py --maps --score
    python studies/chimera15/pairfuture15.py --test
    python studies/chimera15/pairfuture15.py
    python studies/chimera15/pairfuture15.py --score
    python studies/chimera15/pairprior15.py
    python studies/chimera15/pairtrees15.py

### What explains the movement gain?

In the [feature ablations](development/pairablate.csv), each group was removed from the full tree model and also added alone to kinematics. Facing measures alignment between the moving player's horizontal view direction and the 3D vector toward the focal location. In quiet windows among players still active at the next observation, removing facing raised teammate and opponent Brier by 0.010008 and 0.009575 under team exclusions. Under map exclusions the costs were 0.009555 and 0.009840. All four comparisons held across all 16 series. Removing clock, health, objective and counts together cost 0.002287 and 0.002468 on the same map slices. A player looking along their own path could explain the facing signal even if they never saw the focal player.

We then replaced the historical distance channels of the network with projections. From one, two and four seconds of observed displacement, extrapolate the next five seconds at constant velocity. Encode projected gap change, crossings of each 250-unit boundary, speed and velocity toward the focal location. The [team](development/pairproject_pairs.csv) model reached 0.447998 for teammates and 0.442074 for opponents. [Map](development/pairprojectmaps_pairs.csv) scores reached 0.463334 and 0.455019. [Team](development/pairproject_winner.csv) and [map](development/pairprojectmaps_winner.csv) winner Brier remained at 0.156272 and 0.156827. The same conditional frequency controls and blends are in the [team](development/pairproject_prior.csv) and [map](development/pairprojectmaps_prior.csv) tables.

    python studies/chimera15/pairtrees15.py --ablate
    python studies/chimera15/pairproject15.py --test
    python studies/chimera15/pairproject15.py
    python studies/chimera15/pairproject15.py --score
    python studies/chimera15/pairproject15.py --maps
    python studies/chimera15/pairproject15.py --maps --score

### When does relative facing help?

We exchanged the two threshold flags for the two-second projection for relative facing now and one second ago. Both use the focal player's current location. This keeps network width fixed. Across all eligible pairs, [team](development/pairlook_pairs.csv) Brier reached 0.443394 for teammates and 0.438410 for opponents. [Map](development/pairlookmaps_pairs.csv) scores were 0.459866 and 0.452432.

The [paired comparison](development/pairturn.csv) divides each moving player's last second by net horizontal displacement. Below 40 units counts as slow. Otherwise aligned means a cosine of at least 0.7 between displacement and current view direction. Across includes all other directions, including backward motion. Each slice uses eligible scenes and its own weights.

| Quiet teammate movement, still active at five seconds | Team Brier reduction | Map Brier reduction |
|---|---:|---:|
| Slow | 0.001746 | 0.001178 |
| Aligned | 0.011690 | 0.008895 |
| Across | 0.003631 | 0.002741 |

The largest absolute gain came when players were looking along their recent movement. Slow players also showed a gain in all 16 series on both splits. These slices have different baseline difficulty. They do not isolate intent. The [team winner](development/pairlook_winner.csv) gain was only 0.000047 and the [map winner](development/pairlookmaps_winner.csv) gain was 0.000050. Both series intervals include zero. See also the [team](development/pairlook_prior.csv) and [map](development/pairlookmaps_prior.csv) frequency controls.

    python studies/chimera15/pairlook15.py --test
    python studies/chimera15/pairlook15.py
    python studies/chimera15/pairlook15.py --score
    python studies/chimera15/pairlook15.py --maps
    python studies/chimera15/pairlook15.py --maps --score
    python studies/chimera15/pairturn15.py

### Does forecast support improve round winner prediction?

For each active player's current location we summed teammate and opponent proximity separately, weighting distance d by exp(−d/650). We summarized both sides and their difference with means and extremes. The base winner model uses current proximity and the Chimera 14 feature blocks. The direct control adds relative facing and straight-line extrapolation.

Within each outer training fold we split series in half. Each half supplied up to 60,000 training pairs for a tree model forecasting the other half. Each outer test series was assigned to one of these models without using any test labels. Training labels require linked observations. Winner forecasts include all windows, even those without a subsequent observation. The motion features estimate how proximity changes conditional on remaining active, representing closer and farther by 500-unit steps. Status features weight current proximity by predicted inactivity.

[Winner Brier](development/pairsupport.csv) improved from 0.162587 to 0.161230 with both forecasts under team exclusions and from 0.164222 to 0.163351 under map exclusions. In quiet windows the gains were 0.002781 and 0.002480. Once inactivity was included, motion alone added 0.000313 and 0.001953 respectively on those windows. All these series intervals include zero. The team result still trails the existing 0.152640 winner candidate. Proximity at currently occupied points misses space left vacant earlier and does not measure the value of a rotation directly.

    python studies/chimera15/pairsupport15.py

### Can the winner model use its own forecasts of nearby support?

We factor each four-way forecast into one shared probability of inactivity for each moving player and three movement probabilities conditional on remaining active. For each focal player the network sums current proximity, predicted change in proximity and expected proximity discounted by inactivity separately for teammates and opponents. It adds those six values and the focal player's own inactivity probability through a learned layer before pooling the scene. Winner training can update the forecast heads. In the plain control the same heads receive only winner gradients.

[Team](development/pairmass_pairs.csv) movement Brier was 0.441205 for teammates and 0.436397 for opponents. [Map](development/pairmassmaps_pairs.csv) scores were 0.458663 and 0.450842. The previous relative facing model scored slightly worse on those four comparisons. Frequency and blend controls are available for [teams](development/pairmass_prior.csv) and [maps](development/pairmassmaps_prior.csv).

[Team winner](development/pairmass_winner.csv) Brier worsened from 0.156225 to 0.156961 versus that previous network, while [map winner](development/pairmassmaps_winner.csv) Brier improved from 0.156777 to 0.156560. Under map exclusion the new network beat its static version by 0.000197, but rotating the future labels among teammates yielded 0.156578, only 0.000017 worse. On quiet map windows the rotated labels did slightly better. We cannot attribute the small gain to learning the correct player's future movement.

    python studies/chimera15/pairmass15.py --test
    python studies/chimera15/pairmass15.py
    python studies/chimera15/pairmass15.py --score
    python studies/chimera15/pairmass15.py --maps
    python studies/chimera15/pairmass15.py --maps --score

### Who will be closest after both players move?

Earlier tests froze a player's position. Here we predict the identity of the nearest teammate and nearest opponent five seconds ahead using everyone's future positions as labels. Candidates must be active now. For each side we require two or more choices now, a focal player still active later and a unique nearest active candidate later. This is conditional movement evaluation. Future eligibility only selects labels and scoring rows. Candidate masks use the present roster. A scalar implementation independently checked sampled labels.

We fitted [binary trees](development/partnertrees.csv) to up to 110,000 candidate rows per training fold, then normalized predicted probabilities among each player's choices. The distance control uses sides, candidate count, 3D gap and margins to the closest alternatives. Motion adds individual speeds, relative speed and joint gap projections from one and four seconds of motion. Context adds facing, health, route information, clock and objective state. Stable here means the roster stays unchanged over the **following** five seconds. Quiet uses the usual preceding interval. Each score averages focal players within windows, then balances rounds and series.

| Stable roster, excluded maps | Keep current nearest, accuracy | Distance Brier | Motion Brier | Context Brier |
|---|---:|---:|---:|---:|
| Teammate | 75.96% | 0.345326 | 0.327856 | 0.327383 |
| Opponent | 72.67% | 0.395953 | 0.366963 | 0.366098 |

The [switch tests](development/partnerswitch.csv) separate whether the nearest player changes from who replaces them. The latter diagnostic assumes a change has occurred, removes the previous nearest player and renormalizes among at least two remaining choices. Under map exclusions, context versus distance reduced binary switch Brier from 0.157621 to 0.148855 for teammates and 0.177242 to 0.162701 for opponents. On 15,333 teammate replacements, conditional identity Brier fell from 0.354737 to 0.322438. On 17,357 opponent replacements it fell from 0.445954 to 0.401486. All four reductions held in 16 of 16 series under both exclusion schemes. Most of the improvement came from relative motion.

The [team winner experiment](development/partner_winner.csv) trains the scene network with a quarter-weighted nearest-player classification loss. Plain removes that loss. Current supervises the nearest player now on identical eligible rows. Static removes temporal edge inputs while retaining individual motion. Winner Brier was 0.155688 against 0.157077 plain, 0.155772 current and 0.155826 static. Quiet Brier improved by 0.003107 against plain but only 0.000528 against current, with the latter interval spanning zero. The existing 0.152640 overall candidate remains ahead.

    python studies/chimera15/partner15.py --test
    python studies/chimera15/partner15.py
    python studies/chimera15/partner15.py --score
    python studies/chimera15/partnertrees15.py
    python studies/chimera15/partnerswitch15.py

### Do the nearest-player results transfer?

On [held maps](development/partnermaps_winner.csv), winner Brier was 0.156041 versus 0.157141 plain, 0.156231 static and 0.156253 current. The difference versus current again has a series interval spanning zero. On [stable rosters](development/partner.csv), the network beat static edges for nearest teammate and opponent prediction but lost to the context trees in all 16 series on both splits. For example, on held maps the network scored 0.368840 versus 0.327383 for teammates and 0.421562 versus 0.366098 for opponents.

    python studies/chimera15/partner15.py --maps
    python studies/chimera15/partner15.py --maps --score
    python studies/chimera15/partnertrees15.py --score

### How long does movement remain informative?

We retrained the trees at ten and fifteen seconds, keeping input history fixed. The [matched comparison](development/partnerhorizon.csv) includes only focal players eligible at all three horizons in rounds where the active roster stayed unchanged throughout. These 43,196 teammate and 43,777 opponent forecasts per horizon deliberately exclude rounds ending or losing a player during that interval. The table shows map exclusions. Persistence means predicting that the same player remains closest.

| Seconds ahead | Teammate persistence | Teammate Brier gain over distance | Opponent persistence | Opponent Brier gain over distance |
|---|---:|---:|---:|---:|
| 5 | 75.21% | 0.020871 | 72.62% | 0.029159 |
| 10 | 65.50% | 0.012579 | 60.90% | 0.024258 |
| 15 | 59.47% | 0.006704 | 53.85% | 0.016991 |

At fifteen seconds, the context model improved Brier over distance in all 16 series on held maps. Its top choice was correct 59.63% of the time for teammates and 54.03% for opponents, barely ahead of persistence. The gains are clearer in the assigned probabilities than in the identity picked first. With team exclusions, the corresponding Brier gains were 0.006720 and 0.017477.

    python studies/chimera15/partnerhorizon15.py --fit

### Can a chain of teammates explain the value of regrouping?

For each pair of teammates we found the smallest distance threshold at which a chain of teammates connects them. We converted that distance to proximity with the same 650-unit exponential scale and compared it with direct proximity. Over the preceding five seconds we measured changes in connectivity and linked them to the nearest opponent's current distance. The peer control rotates those opponent distances among teammates.

The [winner test](development/regroup.csv) uses windows with all ten active and a prior observation. The direct logistic model includes game state, motion, direct teammate distances and opponent proximity summaries. We also applied the change in model log odds to the existing candidate. Only the adjustment excludes the held map in this second test. On quiet windows the full correction worsened Brier by 0.000326 for teams and 0.000332 for maps. Both raw models also worsened slightly. Reassigning opponent distances did about as well. These data give no evidence that geometric connectivity alone identifies valuable regrouping. The calculation ignores walls and available paths.

    python studies/chimera15/regroup15.py

### Does each velocity need to belong to the right player?

We forecast nearest players ten seconds ahead using two consecutive five-second links. The swapped control rotates displacement histories among active teammates before constructing pair features. It preserves the current positions, individual player channels and set of velocities on each side. Both training and evaluation use the same reassignment rule.

On the [matched scenes](development/partnerlong.csv), retaining the correct velocities improved nearest teammate and opponent Brier in all 16 series under both splits. The reductions were 0.004576 and 0.010034 on excluded teams and 0.003850 and 0.008721 on excluded maps. This indicates that some movement information is specific to a player's location.

[Team winner](development/partnerlong_winner.csv) Brier improved by just 0.000030 against the swap, with an interval spanning zero. [Map winner](development/partnerlongmaps_winner.csv) Brier improved by 0.000083 to 0.156033, with a series interval of 0.000028 to 0.000135. On quiet map windows the difference was 0.000063 and the interval crossed zero. These small exploratory effects need replication with new seeds.

    python studies/chimera15/partnerlong15.py --test --maps
    python studies/chimera15/partnerlong15.py
    python studies/chimera15/partnerlong15.py --score
    python studies/chimera15/partnerlong15.py --maps
    python studies/chimera15/partnerlong15.py --maps --score
    python studies/chimera15/partnerhorizon15.py --neural

### Replicating the velocity swap

Six additional seeds reproduced the [nearest-player result](development/partnerpool_moves.csv) on stable rosters. On excluded maps, correctly assigned velocities lowered teammate and opponent Brier by 0.004442 and 0.007195 respectively. Both improved in all 16 series. Here all means every eligible roster stable through ten seconds, a larger sample than the preceding matched comparison.

The [winner effect](development/partnerpool.csv) did **not replicate**. Against the swap, the new seeds worsened Brier by 0.000028 on [excluded teams](development/partnerrepeat_winner.csv) and 0.000063 on [excluded maps](development/partnerrepeatmaps_winner.csv). Only five of twelve individual seeds favored correct assignment on the map split. Averaging all twelve predictions before scoring yielded a gain of 0.000009 with a series interval from −0.000061 to 0.000079. This is a training randomness check on the same development folds.

    python studies/chimera15/partnerrepeat15.py --test --maps
    python studies/chimera15/partnerrepeat15.py
    python studies/chimera15/partnerrepeat15.py --score
    python studies/chimera15/partnerrepeat15.py --maps
    python studies/chimera15/partnerrepeat15.py --maps --score
    python studies/chimera15/partnerpool15.py

### Does the route between two players matter?

We reconstructed undirected navigation distances for each pair now and one and four seconds earlier. Navigation files must match the Chimera 13 hashes. We use the larger of the graph and 3D distances when both positions are within 180 units of their nearest node and connected, falling back to 3D distance otherwise. Reconstructed nearest teammate and opponent distances reproduce the earlier feature arrays.

The [nearest-player tree test](development/partnerpath.csv) still defines the future nearest player by 3D distance. The history control adds direct distance, margin from the closest choice and recent gap changes to the context model. The route model adds the same measurements using graph distances. This tests incremental pair information because both models already have each player's nearest opposing route distance.

| Held maps, unchanged roster | 5 s gain | 10 s gain | 15 s gain |
|---|---:|---:|---:|
| Nearest teammate | 0.001990 | 0.003535 | 0.004029 |
| Nearest opponent | 0.000752 | 0.001097 | −0.000358 |

Each horizon includes its own eligible windows. On the 23,014 five-second opponent forecasts where the two current rankings disagreed, the current 3D choice matched the future 3D choice 59.46% of the time versus 25.20% for the graph choice. The definition of the target favors 3D persistence. The result cannot establish which distance best captures access.

The [round winner check](development/pathvalue.csv) uses the same raw models and candidate corrections as the connectivity test above. We added route-based teammate proximity, closest opponent proximity, their five-second changes and their within-player interactions to direct proximity controls. Quiet winner corrections worsened Brier by 0.000048 for teams and 0.000064 for maps. Pairing those interactions with the correct player did no better than rotating opponent proximity among teammates.

    python studies/chimera15/partnerpath15.py --fit
    python studies/chimera15/pathvalue15.py

### What if closest means shortest navigable route?

We changed the future identity label to the closest player by approximate graph distance and excluded tied future minima. The same fallback to straight-line distance applies when the graph cannot be used. The [tree comparison](development/partnerwalk.csv) holds the outcome fixed within each experiment. Route features reduced ten-second Brier on stable held-map rosters by 0.040637 for teammates and 0.057276 for opponents against the direct history control. On 18,436 opponent forecasts where present rankings disagreed, the current graph choice matched the future graph choice 49.20% of the time versus 27.32% for the current 3D choice. That reverses the preference seen with a 3D target. The target definition matters.

The [network comparison](development/partnernav.csv) replaces current 3D gap and proximity and the one- and four-second gap changes with graph equivalents. Other joint movement features stay in place. On held maps, team and opponent identity Brier fell by 0.041572 and 0.060658 respectively. Zeroing the two new historical changes actually improved the teammate score by 0.000299 and barely affected the opponent score. The benefit appears to come mainly from measuring present distance in the same way as future distance.

The effect did not extend to winners. Versus direct inputs, [team winner](development/partnernav_winner.csv) Brier worsened by 0.000020 and [map winner](development/partnernavmaps_winner.csv) by 0.000122. Both intervals include zero. Predicting which players are connected by a shorter path is a distinct task from judging whether moving there helps the team.

    python studies/chimera15/partnerpath15.py --fit --route-target
    python studies/chimera15/partnernav15.py --test --maps
    python studies/chimera15/partnernav15.py
    python studies/chimera15/partnernav15.py --score
    python studies/chimera15/partnernav15.py --maps
    python studies/chimera15/partnernav15.py --maps --score
    python studies/chimera15/partnernavscore15.py

### Who leaves active play first?

This target avoids defining success by a distance measure. We followed each eligible replay window for twenty half-second observations. The eleven possible outcomes are one per player plus no roster change. We split target mass equally for simultaneous first changes. An independent scan verified all 10,842 eligible development labels. Of those windows 3,988 had a change and 175 had a tie. The task requires two consecutive five-second links, so early round endings are missing. Winner evaluation retains all 12,396 windows.

The [tree models](development/firsttrees.csv) predict a nonnegative mass for each active player with a shared Poisson regression. We assign leftover probability to no change and normalize if total player mass exceeds one. State includes individual motion, health and turn magnitude plus side, active counts, clock and objective state. Direct adds nearest teammate and opponent gaps, their one- and four-second changes and total proximity. Route adds the same measurements using navigation distances.

| Quiet windows on held maps | Direct Brier | Route Brier | Observations |
|---|---:|---:|---:|
| All eleven outcomes | 0.638695 | 0.594970 | 3,183 |
| Any roster change | 0.236109 | 0.207692 | 3,183 |
| Which side, given a change | 0.229550 | 0.228848 | 845 |
| Which player, given a change | 0.824122 | 0.788603 | 845 |
| Which player, given the side | 0.701557 | 0.627785 | 845 |

The conditional rows use future information only for diagnosis. Within-side scores normalize each side separately and weight by its share of the first change. Comparing models within each row shows the key limitation. Route information helps anticipate a change and identify the player within a team. It barely helps decide which team loses a player first. The series interval for that last side prediction gain spans −0.005844 to 0.006444.

The [feature controls](development/firstablate.csv) show that adding just the current minimum opposing route distance to direct inputs gets within-side Brier to 0.630444. Adding past route changes to both sides' current route features improved the any-change score from 0.212750 to 0.207692. The [training-fold frequency](development/firstbase.csv) scored 0.248439 on this slice. Despite improving that score, the full model underpredicted changes, averaging 34.67% against a 44.62% weighted event rate. Round and series balancing makes this rate different from the raw fraction of windows.

For the [winner check](development/firstvalue.csv), we subtracted predicted first-change mass for the first side from that of the second. We added half this difference to the candidate log odds, testing the level, the change over five seconds and the increment over direct inputs. Predictions covered every window regardless of future eligibility. Only the adjustment excludes the map on the map split. Applying the full level worsened quiet Brier by 0.000879 on held maps. Using the increment improved it by 0.000230 with an interval spanning zero. In the [initial joint neural run](development/firstout_winner.csv), team winner Brier was 0.156618 versus 0.157047 without the auxiliary loss. The 0.152640 candidate remains ahead.

    python studies/chimera15/firstout15.py --test --maps
    python studies/chimera15/firstout15.py
    python studies/chimera15/firstout15.py --score
    python studies/chimera15/firsttrees15.py --fit
    python studies/chimera15/firsttrees15.py --fit --ablate
    python studies/chimera15/firstbase15.py
    python studies/chimera15/firstvalue15.py

### Does player identity carry over to the side forecast?

The [joint neural model](development/firstout.csv) assigns one probability to each active player and another to no change. The side control preserves the correct side and timing labels while distributing the player target uniformly across active teammates. On quiet held-map windows, real identities reduced within-side Brier from 0.735148 to 0.641785. The side score worsened from 0.231113 to 0.232886. The [winner model](development/firstoutmaps_winner.csv) scored 0.156172 versus 0.156293 with side supervision and 0.156208 with 3D inputs. Neither difference reliably separates the models. The [neural adjustment](development/firstvaluenet.csv) using the change from direct to route forecasts worsened quiet candidate Brier by 0.000017 under map exclusion.

We then trained [separate trees](development/firstfactor.csv) to estimate whether a roster change occurs and which side it affects, using side summaries of player state, motion and distance. On held maps the quiet event score improved from 0.207692 to 0.204957 compared with adding the individual probabilities. The side score went from 0.228848 to 0.223572. Both intervals span zero. Linking each player's current opposing proximity with their own motion and teammate support scored 0.222406 for side, almost identical to 0.222355 when rotating the proximity values among teammates. The separate event model still averaged only 34.91% against a weighted event rate of 44.62%.

    python studies/chimera15/firstout15.py --maps
    python studies/chimera15/firstout15.py --maps --score
    python studies/chimera15/firsttrees15.py --neural
    python studies/chimera15/firstvalue15.py --neural
    python studies/chimera15/firstfactor15.py

### Why did quiet windows look underpredicted?

The same 3,183 quiet windows have two different event rates. A uniformly sampled window has a 26.55% chance of a roster change. Sampling a series, a represented round and then a quiet window uniformly gives 44.62%. A round with one quiet window contributes less than one with ten to the first statistic. Both rounds get equal weight within the series for the second.

We [retrained and rescored](development/firstweight.csv) with different training weights. The round control reproduced the earlier event and side predictions. Slice weights balance series and rounds separately inside and outside quiet play, keeping the total weight of each slice fixed. Only trains exclusively on quiet scenes. Window gives each training example equal weight. Prior adds the training-fold difference in quiet event log odds between the balanced evaluation weights and the original training weights. None uses the held series to estimate that difference. The series bootstrap renormalizes window weights in each resample.

| Quiet event Brier on held maps | Original | Prior adjustment |
|---|---:|---:|
| Balanced series and rounds | 0.204957 | 0.196597 |
| Equal windows | 0.150718 | 0.171130 |

On the balanced measure the prior adjustment improved event Brier by 0.008360, with a series interval from 0.002017 to 0.015553. On equal windows it worsened Brier by 0.020412. A large part of the calibration issue therefore comes from the sampling scheme. The side forecast did not improve under balanced weighting.

For [winner probabilities](development/firstweightwin.csv), the training-fold prior reduced quiet candidate Brier from 0.225233 to 0.222020 with team exclusion and 0.223266 with additional map exclusion for the adjustment. Both intervals span zero. Applying the correction only during quiet play and [scoring all windows](development/quietprior.csv) left overall team Brier essentially unchanged and worsened map Brier by 0.000196. Outside quiet play the probabilities were identical. Rebalancing rounds when selecting a subset explains why its apparent gain did not carry into the full score. The candidate stays unchanged.

    python studies/chimera15/firstweight15.py
    python studies/chimera15/firstweight15.py --winner
    python studies/chimera15/quietprior15.py

### What improves when the network predicts the side separately?

The [separated model](development/firstsplit.csv) first allocates probability to no change or one of the two sides. It then distributes each side's probability among its active players. The joint model instead normalizes all ten players and no change together. On linked held-map windows, eleven-outcome Brier fell from 0.544718 to 0.523812. Conditional on a change, side Brier fell from 0.232851 to 0.219393. On the 845 quiet windows with a change, side Brier fell from 0.232886 to 0.221630, a gain of 0.011256 with a series interval of 0.003979 to 0.018091.

[Team winner](development/firstsplit_winner.csv) Brier was 0.155424 and [map winner](development/firstsplitmaps_winner.csv) Brier was 0.156082. The control distributing label mass uniformly among active teammates scored slightly better at 0.155235 and 0.155943. The improved player forecasts still have no clear incremental winner benefit.

    python studies/chimera15/firstsplit15.py --test --maps
    python studies/chimera15/firstsplit15.py
    python studies/chimera15/firstsplit15.py --score
    python studies/chimera15/firstsplit15.py --maps
    python studies/chimera15/firstsplit15.py --maps --score
    python studies/chimera15/firstcompare15.py

### Which windows did the ten-second requirement exclude?

We extracted anonymous roster exit times from all 83 development and extra replays. Current activity matched the stored histories throughout. An independent scan checked the exact labels. The [development audit](development/firstcomplete_audit.csv) covers 12,396 windows. The previous requirement for two successive observations discarded 1,554 windows. Of those, 1,276 contained a roster change. Exactly 1,277 of the excluded windows ended within ten seconds. Missing links also occur near the observation cutoff.

The [complete evaluation](development/firstcomplete.csv) counts the first exit through ten seconds or round end, whichever comes first. There were 5,264 changes, including nine exact ties. In the 10,842 previously linked windows, resolving the order within each half second changed 169 labels without changing whether an event occurred.

We [refitted the event and side trees](development/firstrefit.csv) with either linked or complete training windows. Both columns below use exact event times and identical evaluation rows.

| Held-map task | Linked training | Complete training |
|---|---:|---:|
| Any change, all windows | 0.177668 | 0.165141 |
| Side given change, all events | 0.257966 | 0.226292 |
| Side given change, rounds ending within ten seconds | 0.346250 | 0.191014 |
| Side given change, linked windows | 0.227492 | 0.234203 |
| Side given change, quiet windows | 0.226220 | 0.229349 |

The overall side gain held in all 16 series on both splits. Its source matters. Complete training recovered accuracy in soon-ending rounds while losing ground on ongoing play. The ending group is a retrospective diagnostic. Time remaining and future eligibility never enter the predictor. The reported side scores condition on an observed change and are separate from winner Brier.

    python studies/chimera15/firsttick15.py
    python studies/chimera15/firstcomplete15.py
    python studies/chimera15/firstrefit15.py

### Where did complete training help?

We [partitioned the 5,264 first changes](development/firstselection.csv) by how many players were still active at forecast time. The contribution column keeps the full event set's weights, so its entries sum to the 0.031674 held-map side Brier improvement above. Each subgroup Brier instead balances the rounds and series represented within that group.

| Current roster | Changes | Linked training Brier | Complete training Brier | Contribution |
|---|---:|---:|---:|---:|
| At least one side down to one player | 836 | 0.423158 | 0.201485 | 0.029258 |
| At least two on both sides, fewer than ten total | 3,034 | 0.234844 | 0.228060 | 0.002306 |
| All ten active | 1,394 | 0.229599 | 0.229382 | 0.000110 |

The first group accounts for 92% of the improvement. Requiring ten more seconds of play removed 717 of its 836 changes, often precisely because losing the last player ends the round. The small five-versus-five difference had a series interval from −0.003845 to 0.004566. This fixes a major source of late-round selection bias, with little evidence of improved understanding of opening movement.

    python studies/chimera15/firstselection15.py

### Does learning the next event improve round forecasts?

Across 83 development and supplementary replays, exact ten-second targets retain the 1,554 windows without a later linked sample among 12,396 scored windows. The 5,264 first exits include nine same-tick ties with fractional targets. With maps excluded from fitting, complete supervision reduced 11-class Brier from 0.581138 to 0.549344 in the aggregate and improved every series. Conditional player identity improved from 0.750976 to 0.716790. This measures prediction of the next exit, including cases where the round ends soon.

The same network barely changed winner Brier. Complete versus linked training scored 0.155429 versus 0.155439 across team folds and 0.156054 versus 0.156108 across map exclusions. Spreading the target evenly across active teammates on the exiting side scored 0.155155 and 0.155913. These comparisons give no reason to prefer individual supervision for predicting wins.

A separate tree model averages conditional winner probabilities over six possible branches. Each combines the side of the first exit or no exit with whether the round ends in ten seconds. Only estimated branch probabilities are available at prediction time. On team folds it scored 0.159836 against 0.162840 for a direct tree, 0.159393 without the ending split and 0.160568 with shuffled branches. The incumbent scored 0.152640. On map exclusions the six branches scored 0.159812 against 0.162102 for the direct tree, with a gain interval spanning zero. The quiet five-versus-five gain of 0.006115 on teams disappeared on map exclusions (0.235581 versus 0.235565). All comparisons are exploratory.

    python studies/chimera15/firstexact15.py --test --maps
    python studies/chimera15/firstexact15.py
    python studies/chimera15/firstexact15.py --score
    python studies/chimera15/firstexact15.py --maps
    python studies/chimera15/firstexact15.py --maps --score
    python studies/chimera15/firstexact15.py --compare
    python studies/chimera15/firstbranch15.py

### When would we actually ask for a prediction?

A quiet five-versus-five window can recur. Dividing each round's weight among all its quiet windows depends on how long it stays quiet. A round that immediately changes can get a large weight at its first visit. To avoid using future duration to choose the forecasting instant, score once at the first eligible visit or at a fixed elapsed second. The ten clock samples overlap and are descriptive. Exact event labels include short rounds.

On map exclusions the quiet prior correction improved ten-second exit Brier from 0.204455 to 0.195207 across 3,207 retrospectively balanced windows. At the first eligible visit in the same 571 rounds, it **worsened** Brier from 0.141158 to 0.169159. The measured rate was 21.0%, the original estimate 27.9% and the adjusted estimate 38.2%. The correction lost at every five-second landmark from 15 to 60 seconds on both splits. Avoid this correction for live queries.

The complete tree comparison changes both event timing and coverage. Updating the complete neural winner estimate from five seconds earlier at the first quiet visit improved map Brier by 0.000674, with a paired series interval of −0.001529 to 0.003212. That comparison includes clock changes and cannot isolate player contribution.

    python studies/chimera15/landmark15.py

### Can ten-player spacing forecast an opening change before it happens?

Fit trees on quiet five-versus-five windows with equal weight per observation. The clock control includes economy and whether this is the first quiet visit. The stale control adds the scene from five seconds earlier. Direct adds current scene summaries and 3D proximity. Current adds navigable distances and their recent changes to direct. Change also supplies differences from the earlier scene. The targets are any roster exit within ten seconds and eventual round outcome.

| First quiet visit, 571 rounds | Clock | Stale | Direct | Current | Change |
|---|---:|---:|---:|---:|---:|
| Exit, team folds | 0.16753 | 0.16229 | 0.15919 | 0.14013 | 0.13664 |
| Exit, map exclusions | 0.16803 | 0.16804 | 0.16801 | 0.14244 | 0.14095 |
| Winner, team folds | 0.24347 | 0.24027 | 0.23945 | 0.24086 | 0.24050 |
| Winner, map exclusions | 0.25247 | 0.24300 | 0.24456 | 0.24713 | 0.24606 |

On map exclusions, routes improved first-visit exit Brier over direct proximity in 15 of 16 series (gain 0.02557, series interval 0.01804 to 0.03318). Across all 3,207 quiet observations they improved over stale scenes in every series. The winner comparison with direct proximity went the other way, with a first-visit gain interval of −0.00760 to 0.00249. Geometry helps forecast timing here. Evidence for an advantage to either side remains weak.

    python studies/chimera15/pace15.py

### Does a joint distribution of branches and winners help?

A neural network assigns probabilities to twelve outcomes, crossing the six ten-second branches with the two winners. The winner forecast sums over all branches. The auxiliary loss trains the branch conditional on the actual winner, which is used only during fitting. Each saved marginal was checked against the corresponding winner forecast. Three collapses the ending distinction. Shuffled rotates branch labels within training batches. Latent uses only the winner loss.

| Winner Brier across all 12,396 windows | Six | Three | Shuffled | Latent |
|---|---:|---:|---:|---:|
| Team folds | 0.155266 | 0.155400 | 0.155930 | 0.155978 |
| Map exclusions | 0.156274 | 0.156821 | 0.156035 | 0.155621 |

The small team-fold gain over latent reversed when excluding maps. Neither comparison excluded zero. Keep the existing candidate.

    python studies/chimera15/branchjoint15.py --test --maps
    python studies/chimera15/branchjoint15.py
    python studies/chimera15/branchjoint15.py --score
    python studies/chimera15/branchjoint15.py --maps
    python studies/chimera15/branchjoint15.py --maps --score

### Is one team likely to pull ahead, and which one?

Using the same quiet observations and trees, count all roster exits through the earlier of the horizon and round end. Unequal is a binary target. Lead is 1 for the first side ahead, 0.5 for level and 0 for behind. The CSV brier column for lead is mean squared error on this scale. The first quiet visit results below exclude the evaluated map from fitting.

| Horizon | Unequal direct | Unequal routes | Lead direct | Lead routes |
|---|---:|---:|---:|---:|
| 10 s | 0.153910 | 0.134194 | 0.046690 | 0.045958 |
| 20 s | 0.224749 | 0.206799 | 0.087837 | 0.087600 |
| 30 s | 0.235292 | 0.220975 | 0.113121 | 0.112631 |

Routes improved prediction of unequal counts in 16, 16 and 14 of 16 series respectively. Lead gains were small. At ten seconds the map gain was 0.000732 (interval 0.000059 to 0.001321), but the team split lost 0.000076. At thirty seconds the team split lost 0.001428. These overlapping exploratory comparisons provide little consistent evidence about which team benefits.

    python studies/chimera15/pacelead15.py

### Does retaining earlier positions change the winner forecast?

For each active player, use three historical locations as reference points. At each point measure every current player's 3D proximity with exponential decay and their share of team proximity, allowing for unoccupied space. These inputs are proxies for presence. They omit visibility and the strategic importance of the location. Compare against zeroed features in an otherwise identical network under uniform observation weights (moving vs base) and inverse round length weights (round vs weighted).

On first quiet visits, the map-excluded winner Brier went from 0.225942 to 0.225983 under uniform weights and from 0.225476 to 0.225506 under inverse length weights. The respective team-fold gains were −0.000022 and 0.000011. All four intervals included zero. Neither the extra inputs nor changing the weights provided a reliable improvement here.

    python studies/chimera15/footprint15.py --test --maps
    python studies/chimera15/footprint15.py
    python studies/chimera15/footprint15.py --score
    python studies/chimera15/footprint15.py --maps
    python studies/chimera15/footprint15.py --maps --score
    python studies/chimera15/checkfootprint15.py

### Where does the thirty-second improvement come from?

Split the loss difference by the actual time of first exit, retaining the original first-visit weights. The rows in leadtime.csv contribute to the full loss and sum back to each reported comparison. These future events are for diagnosis only. The forecasts have already been made.

| First exit | Rounds | Contribution to unequal-count gain, teams | Map exclusions |
|---|---:|---:|---:|
| Within 10 s | 113 | 0.005315 | 0.004438 |
| After 10 through 20 s | 131 | 0.001655 | 0.001099 |
| After 20 through 30 s | 84 | −0.000666 | −0.001453 |
| None through 30 s | 243 | 0.009468 | 0.010233 |

On map exclusions 71% of the net gain came from rounds with no exit by thirty seconds. Both middle groups had intervals spanning zero on both splits. The improved thirty-second forecast is mainly identifying scenes that stay level and scenes about to change. This limits what we can infer about anticipating an advantage that develops later.

    python studies/chimera15/leadtime15.py

### Does separating equality from direction help?

Fit one tree on all quiet training windows for the probability of unequal counts and another on unequal training outcomes for the conditional probability that the first side leads. At prediction time multiply the latter estimate minus 0.5 by the estimated chance of imbalance and add 0.5. This shrinks uncertain direction forecasts toward level. No test outcomes enter this calculation.

At first visits this improved on a single regression in all six split and horizon combinations, but only the ten-second team interval excluded zero. With maps excluded, thirty-second lead MSE was 0.112529 against 0.112631 for single regression and 0.124441 for always predicting level. Holding the imbalance model fixed, giving the direction model only clock, economy and first-visit status yielded 0.113218. The difference from full context ranged from −0.001990 to 0.003319 in the paired series interval. This simple control also beat full context at ten and twenty seconds on both splits. We still lack evidence that current player spacing reliably identifies who benefits beyond those controls.

    python studies/chimera15/leadfactor15.py

### Can the network distinguish the five teammates?

Add a shared four-category output for each active player, predicting an exit within ten seconds, in the next two ten-second intervals, or no exit by thirty seconds. Fit together with the winner loss using uniform window weights. Compare individual labels with team-average labels that preserve the exact team totals. At evaluation, pooling the fitted probabilities across each side also preserves the predicted team totals, so this comparison isolates assignment within each team.

| First quiet visit, map exclusions | Pooled | Team labels | Individual, direct 3D | Individual, routes |
|---|---:|---:|---:|---:|
| 10 s player Brier | 0.038713 | 0.038295 | 0.038297 | 0.037956 |
| 20 s player Brier | 0.103235 | 0.102220 | 0.101520 | 0.100828 |
| 30 s player Brier | 0.148059 | 0.145720 | 0.144749 | 0.143654 |

At thirty seconds, assigning probabilities to individuals beat pooling in 14 of 16 series with maps excluded (gain 0.004405, paired interval 0.002829 to 0.006137) and 15 of 16 on team folds. This shows the model distinguishes teammates. It does not establish that any individual move was beneficial.

Summing probabilities gives an expected number of exits without assuming independent events. The net and total rows report count MSE. For the thirty-second difference between teams, routes worsened map MSE from 2.578252 to 2.584864 relative to direct 3D. Across all windows, winner Brier with the extra loss versus without was 0.156156 versus 0.155805 on teams and 0.156784 versus 0.156767 on map exclusions.

    python studies/chimera15/exitcurve15.py --test --maps
    python studies/chimera15/exitcurve15.py
    python studies/chimera15/exitcurve15.py --score
    python studies/chimera15/exitcurve15.py --maps
    python studies/chimera15/exitcurve15.py --maps --score
    python studies/chimera15/checkexitcurve15.py

### What distinguishes teammates at thirty seconds?

Subtract each side's mean exit indicator from its five individual outcomes. Train trees on these deviations for quiet five-versus-five observations, then center the predictions in the same way. The score is within-team MSE. Its improvement over predicting zero for everyone equals the reduction in player Brier from assigning individual probabilities instead of pooling the same predictions. We verified this identity against the neural results on both samples and splits.

| First quiet visit | Team folds | Map exclusions |
|---|---:|---:|
| Zero deviation | 0.083433 | 0.083433 |
| Player resources, side and clock | 0.083426 | 0.083425 |
| Also earlier rounds in this half | 0.083332 | 0.083368 |
| Also current route distances | 0.078792 | 0.079155 |
| Also displacement and movement state | 0.078798 | 0.079102 |
| Also five-second distance changes | 0.078837 | 0.079061 |
| Neural exit curves | 0.078576 | 0.079028 |

Earlier-round features summarize availability, spacing and movement through second 30 for each sorted roster slot in previous rounds of the same regulation half. These are proxies for habitual behavior and default to zero when unavailable. Current nearest and mean distances to both teams improved map MSE over that history by 0.004213 (interval 0.002537 to 0.006221). Updating five-second-old spacing and movement improved it by 0.002693. Adding movement summaries to current spacing had an interval spanning zero. The model appears to distinguish teammates mainly by where they are relative to both teams. This is a limited test of how they got there.

    python studies/chimera15/withinteam15.py

### What does correctly assigned movement predict while all ten stay active?

For each player, take the shortest approximate route to a teammate, divide by 1,500, cap at three and subtract the current side average of that measure. Forecast this relative spacing five and ten seconds ahead from a quiet window. Both training and scoring require all ten players to remain active and the later sample to exist. That condition depends on future play. These are retrospective diagnostics of movement within intact teams and cannot be used as live eligibility rules.

| Map exclusions, uniform observation MSE | 5 s, 2,804 observations | 10 s, 2,338 observations |
|---|---:|---:|
| Keep relative spacing unchanged | 0.058714 | 0.117200 |
| Current spacing, resources and earlier rounds | 0.055141 | 0.101184 |
| Add movement from another teammate | 0.055156 | 0.101165 |
| Add the correct player's movement | 0.054299 | 0.100192 |
| Omit projections toward the two team centers | 0.054234 | 0.100082 |

At five seconds, the correct motion assignment improved over static features in all 16 series on both splits. It also improved over rotating motion among teammates in 15 of 16 series with maps excluded. At ten seconds the latter gain was 0.000973 (interval 0.000478 to 0.001450). The extra projections did not consistently help. Movement predicts a small part of how players regroup, even though we have yet to show that these changes improve a team's winning chances.

    python studies/chimera15/relativegap15.py

### Does explicitly scoring the count difference help?

Add 0.1 times the mean squared error of the expected difference in exits between teams at ten, twenty and thirty seconds. The expectation is computed from the ten individual forecasts. Controls score total exits, use direct 3D proximity, or retain the individual objective alone. Repeating the individual run reproduced its winner forecasts exactly.

At first quiet visits, thirty-second count difference MSE fell from 2.531298 to 2.435496 on team folds (gain interval 0.006342 to 0.188128). Excluding maps, it fell from 2.584864 to 2.532794, but only six series improved and the interval spanned zero. Direct 3D with the same loss scored 2.525956. Across all windows, adding the difference loss improved team-fold winner Brier by 0.000226 and worsened map-excluded Brier by 0.000112. Neither change was decisive.

    python studies/chimera15/netcurve15.py --test --maps
    python studies/chimera15/netcurve15.py
    python studies/chimera15/netcurve15.py --score
    python studies/chimera15/netcurve15.py --maps
    python studies/chimera15/netcurve15.py --maps --score
    python studies/chimera15/netcurve15.py --compare

### Who will be farthest from their nearest teammate?

At each horizon, each side has six possible outcomes. Five correspond to the teammate with the largest nearest-teammate route distance, sharing ties evenly. The sixth covers any missing future sample or fewer than ten players remaining. Every model uses the same predicted probability for that sixth outcome. This lets us score every quiet observation and isolate differences in predicted identity. Brier is the sum of squared errors across the six outcomes, averaged over both teams.

| First quiet visit | Static | Rotated teammate motion | Correct motion |
|---|---:|---:|---:|
| Team folds, 5 s | 0.433382 | 0.433003 | 0.433170 |
| Map exclusions, 5 s | 0.437375 | 0.437450 | 0.438246 |
| Team folds, 10 s | 0.592869 | 0.592992 | 0.590964 |
| Map exclusions, 10 s | 0.599817 | 0.599397 | 0.597778 |

At ten seconds, motion improved first-visit Brier over static on both splits. The map gain over rotated motion was 0.001619 with an interval from −0.000037 to 0.003270. Across all 3,207 quiet observations the map gain over rotated motion was 0.001140 (0.000524 to 0.001696). Five-second first visits showed no clear gain. Separation alone cannot identify a player's purpose.

    python studies/chimera15/widest15.py

### Does movement help when a different teammate becomes most separated?

Break down the six-outcome score by whether the current and future sets of most separated players overlap. Retain each observation's original weight and average over the two sides. Groups are defined after prediction and their loss contributions add back to the prospective score. A missing intact sample can still contribute because the remaining probability mass is distributed differently across players.

At the first quiet visit, 316 of 1,142 side observations had a different most separated player at ten seconds, 598 retained at least one current player and 228 lacked an intact sample. On map exclusions, switches contributed 0.001996 of the full 0.002039 Brier gain over static inputs. The contribution from switches improved in 14 of 16 series (interval 0.001095 to 0.002853). Against rotated movement it was 0.001536 (0.000530 to 0.002661). The model is picking up some changes in relative position. These comparisons cannot show whether a change was deliberate or favored either team.

    python studies/chimera15/wideswitch15.py

### Does predicting the most separated player help the winner model?

A network with a shared player representation forecasts the most separated teammate and the chance of an intact sample at five and ten seconds. This additional loss applies while all ten are active. One control trains on current identities with the same future intact labels. Another rotates future identities among teammates. The winner-only control uses no additional loss.

For the first quiet visit, ten-second separation Brier improved over training on current identities from 0.657736 to 0.600724 on team folds and from 0.649406 to 0.619346 on map exclusions. The earlier trees scored 0.590964 and 0.597778. Across all observations, winner Brier worsened from 0.155805 to 0.156498 on teams and from 0.156767 to 0.156993 on map exclusions. Both winner gain intervals included zero.

    python studies/chimera15/widejoint15.py --test --maps
    python studies/chimera15/widejoint15.py
    python studies/chimera15/widejoint15.py --score
    python studies/chimera15/widejoint15.py --maps
    python studies/chimera15/widejoint15.py --maps --score
    python studies/chimera15/checkwidejoint15.py

### Does the identity of the separated player explain the gain?

Estimate who will be most separated in ten seconds conditional on an intact sample. For each side, use those probabilities to weight player deviations from team averages in resources, displacement and route distances. Add these weighted deviations, the differences between sides and the highest probability per side to a tree predicting the winner or thirty-second count difference. Training predictions use three inner groups of series within each outer training set. At evaluation the separation estimator is fit on the outer training series alone. All quiet visits are scored.

| Winner Brier with maps excluded | 571 first visits | 3,207 visits equally weighted |
|---|---:|---:|
| Team summaries only | 0.248760 | 0.242566 |
| Add highest separation probability | 0.248708 | 0.242654 |
| Add sorted probabilities | 0.248532 | 0.242146 |
| Weight by current separation | 0.248701 | 0.240701 |
| Rotate forecast weights among teammates | 0.246088 | 0.239988 |
| Use forecast weights for the intended players | 0.245770 | 0.239378 |

Across all quiet visits, adding the full forecast improved Brier over team summaries by 0.003193 on team folds and 0.003188 on map exclusions. The improvement over rotated weights was −0.000735 and 0.000610 respectively, with both intervals spanning zero. On first visits, map-excluded count difference MSE worsened from 2.399201 to 2.411409 relative to the team summaries. The richer inputs help this particular winner tree, but we cannot attribute the improvement to identifying the right teammate. These trees also trail the neural winner estimates.

    python studies/chimera15/gapvalue15.py

### Is the winner forecast worth updating when a switch is expected?

Flag a quiet scene if either side's highest-probability player for largest nearest-teammate distance at ten seconds differs from all current leaders. This comparison ranks players within each side. It does not require the probability of a switch to exceed half. Score all 3,207 quiet windows with equal observation weight.

With maps excluded, 531 windows were flagged. An intact sample with a different leader on at least one side occurred in 51.8% of those windows versus 35.8% of the rest. Intact sample rates were 72.9% in both groups. A model using static inputs produced a similar split (52.4% versus 35.8%). Neither statistic requires identifying the correct side or player.

For the jointly trained network, updating the winner estimate from five seconds earlier on flagged windows improved map Brier by 0.000110 (interval −0.002202 to 0.002095). The corresponding team-fold update lost 0.000292. A predicted formation change by itself provides little evidence for changing the winner estimate.

    python studies/chimera15/switchvalue15.py

### What happens across all four cyclic teammate rotations?

Refit the same trees for each of the four ways to rotate separation weights among the five teammates. Each rotation keeps the complete set of forecast probabilities on each team. Compare the intended assignment with the average of the four losses. This avoids choosing a single favorable or unfavorable assignment.

| Winner Brier | Mean rotated loss | Correct assignment | Gain interval |
|---|---:|---:|---:|
| First visits, team folds | 0.239544 | 0.238115 | −0.002086 to 0.005227 |
| First visits, map exclusions | 0.247216 | 0.245770 | −0.001193 to 0.003967 |
| All quiet visits, team folds | 0.229017 | 0.227394 | −0.001213 to 0.004755 |
| All quiet visits, map exclusions | 0.242363 | 0.239378 | 0.000226 to 0.005809 |

The correct assignment had the lowest first-visit winner Brier on both splits. Only the equally weighted observations with maps excluded had a gain interval above zero. On those observations, count difference MSE at thirty seconds was 2.698293 against an average 2.690636 for the rotations. Weighting only position, resources or movement also failed to beat the full feature set for winner Brier on that sample. The [feature comparisons](development/gapcontrols.csv) and [rotation audit](development/gapshifts.csv) give partial evidence that the assignment matters in this tree model. They do not establish an improvement over the existing winner forecast.

    python studies/chimera15/gapcontrols15.py
    python studies/chimera15/checkgapcontrols15.py

### Can the winner network directly use the separation forecasts?

At five versus five, subtract each team's average player representation from each member's representation. Weight the deviations by predicted separation probabilities at five and ten seconds, including the probability that all players remain active. A small network uses those summaries to adjust winner log odds. The zero-adjustment control retains the same auxiliary targets. The other controls train on current identities or omit separation supervision.

Across 12,396 observations the adjustment changed winner Brier from 0.156498 to 0.156577 on team folds and from 0.156993 to 0.156736 with maps excluded. On first quiet visits with maps excluded it went from 0.226267 to 0.225611, a gain of 0.000656 with a series interval of −0.001281 to 0.002954. Training on current identities scored 0.224964. There is no clear advantage here for learning future separation.

    python studies/chimera15/widepool15.py --test --maps
    python studies/chimera15/widepool15.py
    python studies/chimera15/widepool15.py --score
    python studies/chimera15/widepool15.py --maps
    python studies/chimera15/widepool15.py --maps --score
    python studies/chimera15/checkwidejoint15.py --pool

### Does the assignment matter when the replacement is similar?

For each team and observation, search all 44 ways to reassign the five probabilities while moving every weight to a different player. Choose the assignment minimizing the summed distances between recipients and original players in resource and spacing features. Train the winner and count trees again with those features. The [other controls](development/gapmatch.csv) match each feature family separately or weight players using current spacing.

Across all quiet visits on excluded maps, assignment to the intended players scored 0.239378 winner Brier versus 0.242824 for the closest joint match. The gain was positive in 14 of 16 series and the paired interval was 0.000408 to 0.006934. At first quiet visits the corresponding gain was 0.002223 with an interval from −0.000537 to 0.004830. For thirty-second count difference across all quiet visits the intended assignment lost 0.001013 MSE.

The [timing check](development/gapsensitivity.csv) also takes the first eligible observation at or after 30, 45 and 60 seconds. The subsets overlap. In the 242 rounds eligible from 45 seconds, the map-excluded gain over matched assignments was 0.008806 and remained positive when omitting each series or map from scoring. Yet the resulting score of 0.249756 barely improved over always predicting 0.5, which scores 0.25. The neural model scored 0.228353 on those same observations. A model can beat its own controls while still trailing a stronger forecast.

    python studies/chimera15/gapmatch15.py
    python studies/chimera15/gapsensitivity15.py

### Does the fitted neural correction rely on the right players?

Reproduce the six-seed network and intervene only on its final separation calculation, with all model parameters fixed. Test removing the correction, exchanging the two time horizons and rotating probabilities separately within each side. For each family, average the losses of the assignments. The original predictions match the previous run within 0.00001. [The audit](development/poolaudit.csv) includes the mean absolute change in winner probability.

On all quiet observations with maps excluded, rotating both sides changed probabilities by 2.33 percentage points on average. The original assignment scored 0.224349 Brier, compared with 0.221794 averaged over the 16 two-sided rotations and 0.222088 with the correction disabled. The first-visit difference against the two-sided rotations was uncertain. These weights influence the prediction, but their influence did not reliably improve accuracy. These interventions change the fitted network's calculation and cannot reveal what would have happened if players had moved differently.

    python studies/chimera15/poolaudit15.py --test --maps
    python studies/chimera15/poolaudit15.py
    python studies/chimera15/poolaudit15.py --maps
    python studies/chimera15/poolaudit15.py --compare

### Is the winner adjustment more useful for one side?

Keep the same targets and train three variants of the final adjustment. The first uses only the T side's separation summary, the second uses only the CT side's, and the third uses both sides at ten seconds alone. Both teams remain in the underlying network. [All 72 comparisons](development/sidepool.csv) cover three controls, two splits and four overlapping samples.

| Map-excluded winner Brier | No adjustment | T only | CT only | Both at 10 s | Both at 5 and 10 s |
|---|---:|---:|---:|---:|---:|
| All 12,396 observations | 0.156993 | 0.156824 | 0.156923 | 0.156915 | 0.156736 |
| First quiet visit, 571 rounds | 0.226267 | 0.225765 | 0.226458 | 0.226270 | 0.225611 |
| First quiet visit from 45 s, 242 rounds | 0.230295 | 0.229691 | 0.229173 | 0.229442 | 0.228353 |

The CT-only adjustment improved over no adjustment in 13 of 16 series for the last row, yet the original two-sided adjustment scored better. To check how easy it is to find a favorable comparison, we recomputed all 72 paired loss differences by series. We enumerated all 65,536 sign assignments to the 16 series, using the same signs across comparisons. Each statistic is the absolute sum of signed contributions divided by their Euclidean norm. The [audit](development/sideaudit.csv) reports the fraction reaching the observed statistic for one comparison and for the maximum across all 72.

For that CT-only result the fraction rose from 0.0272 to 0.4767 after accounting for the search. The smallest maximum-based fraction in the experiment was 0.2657. This diagnostic assumes sign symmetry and independent series under the null. Repeated teams and overlapping training sets limit that assumption, and this check covers only the last experiment. We retain the existing winner forecast.

    python studies/chimera15/sidepool15.py --test --maps
    python studies/chimera15/sidepool15.py
    python studies/chimera15/sidepool15.py --maps
    python studies/chimera15/sidepool15.py --compare
    python studies/chimera15/sideaudit15.py
