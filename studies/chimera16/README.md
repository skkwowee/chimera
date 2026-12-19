# Chimera 16 · Connecting player actions to round wins

The primary outcome is the actual round winner. The [Chimera 15 winner benchmark](../chimera15/development/scorecard.csv) is 0.152640 Brier over 12,396 development observations from 16 series. Lower is better. The five-outcome score measures a different task. Validation and independent confirmation remain closed.

## What would count as evidence?

* Compare the same observations with teams excluded from fitting. Repeat after excluding the evaluated map as well. Compare like splits. The incumbent is only a team-fold reference.
* Check whether the model improves when the right history is paired with the right player. Preserve team evidence where possible. Refit the controls and test the sensitivity of a fixed model separately.
* Distinguish the first quiet visit in each of 571 rounds from the 3,207 quiet observations weighted equally. Quiet means all ten active with no sampled health or objective change or spotted flag over the last five seconds, and a linked earlier visit.
* Compare winner forecasts five seconds apart for the same round. The earlier score is a demanding control when the state has barely changed.
* Report paired intervals from resampling whole series. Repeated testing on these folds limits conclusions. Predictive information cannot identify the causal effect of choosing a different action.

## Persistent player history

[Research on hockey](https://www.ijcai.org/Proceedings/2018/478) uses recurrent game history to estimate action value. [HLTV analysis of CS2 player impact](https://www.hltv.org/news/42763/finding-the-most-impactful-cs2-players) emphasizes round context. Our first experiment tests whether persistent personal histories help forecast a win while the current state is observed.

Each available five-second interval provides 18 measurements for each of the ten anonymous player slots. These capture movement, turns, health changes, event links, observed flags, posture and changes in route distances. We follow consecutive samples within a round and retain histories of players who have already left active play. The recurrent encoder has shared parameters. Each player's history is combined with current resources, status and route distances, then pooled within teams. The model also sees current aggregate state, phase, economy and map context. Training uses three seeds and four epochs per fold.

Controls replace history with zeros, use the most recent block alone, share mean histories within the team, or rotate them among the five teammates. The rotation can cross active and inactive slots. Treat it as a broad disruption of alignment. We score all visits with equal weight per series and round. We use the same weighting for each subset except the uniform quiet sample.

Run from the repository root with the existing Chimera 12–15 development caches and a Python environment containing PyTorch, NumPy, pandas and scikit-learn. Local outputs stay under outputs/chimera16.

    python studies/chimera16/history16.py --test --maps
    python studies/chimera16/history16.py
    python studies/chimera16/history16.py --maps
    python studies/chimera16/checkhistory16.py

The [history comparison](development/history.csv) scored 0.171414 on held-out teams against 0.170315 with history removed and 0.152640 for the incumbent. With maps also excluded, keeping the correct histories beat rotating them by 0.001087 in aggregate (12 of 16 series), but removing history entirely scored 0.163637 versus 0.164750 with history. A model can react to mismatched inputs even when the inputs do not improve accuracy. Keep the incumbent.

## Unexpected behavior

For 8,869 observations without a roster change over five seconds, estimate each player's expected behavior from their earlier resources and spacing, side, clock and team state. Ridge models train on other series in three inner groups for training features. Evaluation uses only the relevant outer training set. Feed deviations, their spread within teams and their interactions with earlier health, equipment and route distances to a regularized logistic winner model. The control reassigns deviations among currently active teammates while keeping their team totals unchanged.

On team folds, [unexpected behavior](development/surprise.csv) scored 0.165118 versus 0.162681 with current state alone and 0.159645 for the incumbent. Excluding the evaluated map as well, the scores were 0.169087 versus 0.163757 for current state. On quiet windows the corresponding scores were 0.236124 and 0.225585. These additional variables hurt generalization in this specification. This does not establish that the actions lack value. Some consequences of an earlier action may already be reflected in current state.

    python studies/chimera16/surprise16.py
    python studies/chimera16/verify16.py

## Which context transfers?

Remove scoreboard, map identity and round number within the half together. Keep elapsed time and route geometry. Compare [four epochs](development/blind.csv) with [two epochs](development/short.csv) using the same seeds and folds.

| Round winner Brier | Teams | Maps also excluded |
|---|---:|---:|
| Full context, four epochs | 0.171414 | 0.164750 |
| Reduced context, four epochs | 0.161748 | 0.162303 |
| Reduced context, two epochs | 0.159552 | 0.159382 |
| Same two epochs, rotate histories | 0.159752 | 0.159458 |
| Same two epochs, remove histories | 0.160080 | 0.159564 |

Reducing context and shortening training recovered most of the deficit. History helped slightly on the team split, but the gain over rotating histories had a paired series interval from −0.000216 to 0.000585. The score still trails the incumbent. These simultaneous input removals cannot isolate the effect of the scoreboard alone.

Repeat the three history commands above with the same flag on each command, first --blind and then --short. Run verify16.py after all four studies exist locally.

## Learning from later state estimates

Inspired by [privileged foresight distillation](https://arxiv.org/abs/2604.25859), we trained a logistic win estimator on state, phase, economy and route features inside each training fold. Four inner splits by series supplied out-of-series estimates. The recurrent model learned a mixture of 30% actual winner and 70% estimated win probability ten seconds later. Where a later window was unavailable it learned the winner directly. Inference uses only observations through the prediction time. All scores evaluate actual winners.

| Training target or history control | Teams Brier | Teams plus map Brier |
| --- | ---: | ---: |
| Winner only | 0.159552 | 0.159382 |
| Estimate now | 0.157582 | 0.158999 |
| Estimate at +10 seconds | 0.156584 | 0.157573 |
| Same target, shared team history | 0.156574 | 0.157467 |
| Same target, rotated history | 0.156805 | 0.157581 |
| Same target, no history | 0.156792 | 0.157699 |

The paired improvement over winner-only training was 0.002968 on held-out teams (series interval 0.001087 to 0.004996). Fixed-width ten-bin calibration error fell from 0.0469 to 0.0273 and AUC rose from 0.8432 to 0.8476. The incumbent still wins at 0.152640 with calibration error 0.0174. Shared histories did just as well, so this does not establish that the model learned which player created an advantage. The current-time teacher also softens labels near the end of a round, confounding horizon with label availability.

A separate ridge model predicted the difference between the mixed target and current state estimate from player behavior. On the map split, assigning behaviors to the correct players scored 0.158587 versus 0.158577 after rotating among surviving teammates. Neither result supports individual credit attribution.

Run value16.py once per split (default and --maps), then checkvalue16.py, innovation16.py, verify16.py and reliability16.py. The latter reports a separate binned Brier score for the calibration decomposition. Raw Brier remains the comparison metric.

### Matching the availability of future labels

Use the winner alone whenever the ten-second link is missing for all three horizons. The [matched comparison](development/mask.csv) gives team Brier of 0.157426, 0.156943 and 0.156584 for zero, five and ten seconds. On the map split these are 0.158480, 0.158191 and 0.157573. Matching availability alone improves the current teacher by 0.000519 on maps. The remaining ten-second gain over matched current estimates has a series interval spanning zero on both splits. This evidence is suggestive and does not isolate calibration effects.

Repeat both value16.py runs and checkvalue16.py with --matched, then run verify16.py.

## Which player will do what?

Inspired by [multiagent football prediction](https://www.nature.com/articles/s41598-022-12547-0), each player's recurrent representation receives pooled summaries of both teams. Alongside the ten-second distilled win target, the network forecasts four binary outcomes per active player over the next five seconds. These are path length over 450 game units, cumulative absolute yaw change over 90 degrees, loss of health and becoming inactive. The auxiliary loss only applies when a later observation exists. Its availability is never an input.

[Player-level Brier](development/behavior.csv) compares correctly assigned histories with a refit that cycles histories among active teammates. Scores average eligible players within each window, then windows within round, rounds within series and series equally. There are 92,421 player observations across 11,567 windows with at least two active teammates on an eligible side, conditional on another observation. These are repeated measurements.

| Next five seconds | Teams | Reassigned | Maps also excluded | Reassigned |
|---|---:|---:|---:|---:|
| Movement | 0.229965 | 0.243137 | 0.236843 | 0.245157 |
| Turning | 0.237161 | 0.243298 | 0.240552 | 0.244633 |
| Health loss | 0.083092 | 0.084883 | 0.085849 | 0.087272 |
| Becoming inactive | 0.049254 | 0.049917 | 0.050345 | 0.050869 |

Movement and turning improved in all 16 series and the other two outcomes in 15 on each split. Both the refit and swapping predictions after training support individual predictability. [Round winner Brier](development/social.csv) was 0.156698 on teams and 0.157383 with maps also excluded. Removing history scored 0.156245 and 0.157227 respectively. Knowing which player will move helps forecast behavior, but this model has yet to turn that information into a better winner forecast.

Run social16.py with --test --maps, then without flags and with --maps. Run checksocial16.py and verify16.py to reproduce and independently rescore the tables.

## Forecast the next roster change and winner jointly

[HLTV's analysis of round swing](https://www.hltv.org/news/42485/introducing-rating-30) motivates separating one-sided losses from exchanges. We distinguish no losses, losses on either side alone, losses on both sides and no linked window five seconds later. Losses on both sides cannot establish a trade. The model summarizes distance, changes in distance and height differences across the 25 opposing pairs. It allocates probability to each roster class and winner combination. Training averages the joint and winner-only losses with the ten-second distilled target. At inference we sum over all five possibilities without observing the future.

[Five-class roster Brier](development/roster.csv) improved over removing history in 15 of 16 series on both splits, but cycling the histories among active teammates performed equally well. [Winner Brier](development/exchange.csv) improved on teams from 0.156957 with marginal loss alone to 0.155981 with joint training. The paired interval spans zero. With maps excluded it worsened from 0.157498 to 0.157681 and removing history reached 0.157369. Team calibration error was 0.027492. Keep the incumbent at 0.152640. The extra roster task helps predict the near future more convincingly than the ultimate winner.

Run exchange16.py with --test --maps, then without flags and with --maps. Run checkexchange16.py and verify16.py. The direct control receives no roster supervision so its roster metrics are omitted.

## Can player information improve the incumbent?

[Fixed corrections](development/bridge.csv) use the average of the social and exchange models. The base is the incumbent on team folds and the map-excluded widepool model on map folds. A 25% blend with the new models worsened the team score to 0.152743. Instead, add half the difference between the aligned and peer-reassigned refits to the base probability, clipped to the unit interval. No evaluated outcomes fit these adjustments.

| Sample | Team base | Adjusted | Map base | Adjusted |
|---|---:|---:|---:|---:|
| All | 0.152640 | 0.152598 | 0.156736 | 0.156726 |
| First quiet | 0.225521 | 0.225309 | 0.225611 | 0.225466 |
| Quiet | 0.218907 | 0.218782 | 0.224349 | 0.224272 |

Both overall gain intervals include zero. The quiet-window intervals exclude zero, but at first quiet visits the map interval includes zero. These are exploratory comparisons across many tests. Refitting with rotated histories can change other model parameters. A gain could reflect this training difference instead of player-specific evidence. Run bridge16.py followed by verify16.py.

## Does the assignment correction survive retraining?

The [assignment audit](development/audit.csv) isolates the social model's quarter-weight contribution and tests three original plus three new seeds. We cycle active histories in either direction and compare retraining against changing assignments only at inference. The [COMA paper](https://arxiv.org/abs/1705.08926) motivated checking an alternative baseline. These replay substitutions can be unrealistic and do not identify effects of hypothetical actions.

The original forecasts reproduced exactly. With the three new seeds alone, forward rotation in refits gave a **loss of 0.000025** overall on teams. Across all six seeds, the team gain was 0.000007 forward and −0.000010 backward. Quiet-window gains for refits were positive in both directions on both splits, but all four corresponding fixed-model intervals included zero. At first quiet visits the fixed-model contrast reversed sign with rotation direction on both splits. The small overall improvement is too sensitive to justify replacing the incumbent. Fresh seeds still reuse the same series.

Run social16.py --audit with and without --maps, then audit16.py and verify16.py.

## Timing at half-second resolution

[Football research on team coordination](https://pubmed.ncbi.nlm.nih.gov/26707679/) motivates testing alignment separately from recency. For ten half-second steps each player sees their own behavior, the other four teammates' average and the opponents' average. The model retains the social experiment's training targets. Shared circular shifts disrupt recency while preserving alignment. Independent shifts also disrupt alignment. Both introduce artificial wraparound boundaries.

[Movement Brier](development/timingevents.csv) improved from 0.229965 with five-second summaries to 0.204580 with half-second signals on team folds. On map folds it improved from 0.236843 to 0.218977. Correctly paired histories beat reassigning them for movement and turning in every series on both splits. The encoder and length of history changed together.

[Winner Brier](development/timing.csv) was 0.156443 on teams and 0.157784 with maps also excluded. Neither beat removing history. All 14 paired intervals for [shared versus independent shifts](development/alignment.csv) included zero. We found strong evidence for predicting individual movement but little support for cross-player synchronization in these forecasts.

Run timing16.py with --test --maps, then without flags and with --maps. Run checktiming16.py and verify16.py.

## Retrieve comparable rounds

Inspired by [role-based basketball play retrieval](https://www.iainm.com/assets/pdf/Lucey-2014.pdf), shortlist the nearest 128 distinct training rounds by current state, phase and geometry. Keep one observation per round. Reorder them by the additional cost of matching players within each side using all 120 possible assignments. Average outcomes with exponentially decreasing rank weights. Compare matching each player's current resources and spacing jointly with their behavior against matching the two sets separately or cycling histories among active teammates.

[Winner Brier](development/retrieve.csv) was 0.159400 for joint matching versus 0.158043 for the shortlist alone on teams, and 0.162143 versus 0.161252 on maps. Cycling histories barely changed the result. Adding one tenth of the difference between joint and cycled forecasts to the incumbent left team Brier unchanged at six decimals. The metric and shortlist may favor superficial similarities. These results concern prediction only.

Run retrieve16.py --test to compare exact assignments against SciPy, then retrieve16.py on the GPU and verify16.py.

## Center each player's behavior against active teammates

A shared recurrent model encodes the last five seconds for each player. Subtract the mean encoding of active teammates including the player. Take the dot product with a learned vector determined by that player's resources, spacing, side and scene, divide by the square root of the embedding dimension and sum over active players. Add this to the scene's winner logit. Averaged over random assignments of the same histories to active teammates, this term is zero. That property concerns the score, not the causal value of an action.

[Winner Brier](development/additive.csv) was 0.156975 on team folds. It beat cycling histories by 0.000176 in 12 of 16 series (interval 0.000045 to 0.000309). The gain over removing history was only 0.000035 (−0.000046 to 0.000117). With maps also excluded, both intervals included zero. Removing centering scored 0.155995 on teams and 0.158225 on maps. [Movement and turning](development/additiveevents.csv) improved over cycling histories in every series on both splits. This model still trails the incumbent for round winners.

Run additive16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py and verify16.py.

## Can equivalent scores identify different players?

[Research on explanation multiplicity](https://arxiv.org/abs/2601.12654) motivates checking whether different explanations agree on the highest-ranked player. Here the same model permits two exact allocations. In the first, subtract the active team mean from each behavior vector. In the second, also subtract the active team mean from each role vector. Summing contributions gives the same score because the behavior deviations already sum to zero. These are two conventions for allocating the same interaction.

We compare the player with the largest absolute contribution on sides with three or more active players. Ties split credit uniformly. Give each eligible side equal weight within a window. The chance benchmark chooses uniformly from that side. We compare two groups of three training seeds for each convention and compare conventions on the same six-seed ensemble. A separate test holds weights fixed while zeroing the behavioral correction or cycling histories in either direction. The adjusted forecast adds the difference between full and zeroed probabilities to the existing baseline with clipping.

Across 20,415 eligible side observations, [the two allocations](development/rank.csv) agreed on the highest absolute term only 52.9% of the time on teams and 53.8% on maps. Both reproduced each original probability to within 0.000001. Centering the roles improved agreement across seed groups from 36.2% to 51.1% on teams and from 36.5% to 50.3% on maps. Uniform chance was 23.9%. These rankings are sensitive to arbitrary choices even for identical forecasts.

[Removing player terms without refitting](development/terms.csv) raised six-seed Brier from 0.156682 to 0.156707 on team folds and from 0.157765 to 0.157796 on map folds. Both gain intervals include zero. Transferring the correction to the incumbent slightly worsened team Brier to 0.152652. Do not treat an individual term as evidence that a player caused the win.

Run additive16.py --audit with and without --maps, followed by terms16.py and verify16.py.

## Relative standing among active teammates

[HLTV's comparison of players by role](https://www.hltv.org/news/38785/target-rating-identifying-over-and-under-performers-on-ct-side) motivated describing resources and spacing relative to the team. For each of eight measures we average the sign of the difference against every active teammate including oneself. These relative features accompany raw values, with role and behavior vectors both centered before the winner calculation. The raw control zeros the ranks with the architecture unchanged.

[Health loss and becoming inactive](development/relativeevents.csv) improved over the raw control in every series on both splits. Health loss Brier fell from 0.084690 to 0.082545 on teams and from 0.086428 to 0.084792 with maps excluded. Inactivity Brier fell from 0.049800 to 0.048624 and from 0.050678 to 0.049767 respectively. These event scores are conditional on the next replay observation being available.

[Winner Brier](development/relative.csv) was 0.156828 versus 0.156834 for raw features on teams and 0.158025 versus 0.157948 on maps. The gain over cycling histories was 0.000338 on teams (interval 0.000084 to 0.000632), but the gain over removing them was uncertain. The ranks help anticipate individual outcomes more clearly than round winners.

Run relative16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --relative and verify16.py.

## Where the individual improvements disappear

For [11,618 linked observations](development/riskcounts.csv) include every active player, even the last on a side. Compare the relative model with its raw-feature control. Sum the predicted probabilities to get an expected count for each team, then subtract those counts to estimate the difference. The individual score averages active players within each window. Compare numbers within rows because counts and probabilities have different scales.

| Inactivity error, mean squared | Teams raw | Teams relative | Maps raw | Maps relative |
|---|---:|---:|---:|---:|
| Individual | 0.048630 | 0.047466 | 0.049499 | 0.048599 |
| Team count | 0.242163 | 0.241651 | 0.251431 | 0.251082 |
| Difference between teams | 0.446410 | 0.447827 | 0.448207 | 0.448828 |

Predicting each team's count more accurately did not improve the difference. The squared error of the difference includes the product of the two teams' errors, so how the errors move together matters. Health loss showed the same pattern, with wider uncertainty about the direction of change in the difference.

[Fixed winner corrections](development/risk.csv) subtract half the model change in predicted T minus CT adverse events from baseline T log odds. The coefficient is exploratory. Every overall gain interval includes zero. Event forecasts are conditional on the next observation existing, while winner scores include all visits. Run risk16.py and verify16.py.

## Pass explicit event forecasts into the winner model

Inspired by [concept bottleneck models](https://proceedings.mlr.press/v119/koh20a), the winner model receives the current scene, expected team totals for four events and how those forecasts vary with eight relative player attributes. Player history enters only through the event predictions. The main model blocks the winner gradient through the event branch. The event branch reads detached scene features. The peer control rotates predicted probabilities among active teammates before the winner calculation, preserving totals. Its [player forecasts](development/conceptevents.csv) are scored before this rotation.

[Winner Brier](development/concept.csv) was 0.156842 on teams and 0.157784 with maps excluded. Rotating predictions worsened those scores by 0.000049 and 0.000165, with both intervals spanning zero. Removing behavior scored 0.156661 and 0.157741. Allowing the winner gradient through the event branch made little difference. Keep the incumbent.

Run concept16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --concept and verify16.py.

## Which game states account for the error?

The [phase diagnostic](development/phase.csv) partitions observations by the current planted flag first. For remaining observations it distinguishes all ten active, equal reduced rosters, and a numerical lead for either side. The contribution column retains each sample's original weight so its sum reconstructs the overall Brier gap. Positive values indicate excess error. The table includes equal-visit weights as a sensitivity check because round weights depend on eventual duration.

Equal reduced rosters before a plant were particularly difficult. Across 1,037 observations the event model scored 0.25298 against 0.24259 for the incumbent on team folds, and 0.25195 against 0.24076 for the map comparator. This group accounts for only 7.9% of the round-weighted mass, yet contributes 0.00089 of the 0.00105 overall map deficit. These descriptive results motivate a separate test for how much evidence to retain after both teams lose players. Run phase16.py after scoring the concept, relative, exchange and timing models.

## Train directly on the difference between sides

Add 0.15 times the average squared error of the predicted T minus CT counts for health loss and inactivity to the individual event loss on linked windows. Compare with penalties on the sum or the side counts separately. The [individual event scores](development/differenceevents.csv) and [winner forecasts](development/difference.csv) use the same samples as the concept study.

On 11,618 linked observations, [health-loss difference error](development/contrastcounts.csv) fell from 0.595051 to 0.575461 on teams and from 0.596854 to 0.581406 on maps, improving in all 16 series on each split versus the original concept model. Inactivity difference error also fell, but individual inactivity predictions worsened in all 16 series. A model trained with the same difference penalty and no movement history performed even better on inactivity difference, 0.443751 versus 0.445590 on teams and 0.444661 versus 0.447376 on maps. The penalty improves the target without establishing that movement supplied the improvement.

Winner Brier was 0.156851 and 0.157820 respectively. None of the [fixed corrections](development/contrast.csv) reliably improved overall winner Brier. Run difference16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --difference, risk16.py --difference and verify16.py.

## How did the teams get to a tie?

[Leetify's explanation of rating](https://leetify.com/blog/leetify-rating-explained/) distinguishes a 4v4 by which side previously led. For preplant ties with fewer than ten active players, look back eight seconds for the last sampled numerical lead. Compare current state, recent lead history, team behavior and interactions of each player's behavior with their current health, equipment and spacing. A regularized classifier trained only on such ties predicts the joint outcome of the round winner and the numerical lead at five seconds, using the winner for rounds that end sooner. All forecasts sum over the unknown future.

At the first eligible observation in 316 rounds, [three-class lead Brier](development/tieevents.csv) on maps improved from 0.58160 with state to 0.56379 with player interactions. Rotating histories scored 0.57390. The advantage over state was less clear on teams. [Winner Brier](development/ties.csv) on teams worsened from 0.24850 for state to 0.25513 with player interactions.

Moving the existing forecast halfway toward 50% only during reduced preplant ties improved overall Brier from 0.152640 to 0.152424 on teams and from 0.156736 to 0.156416 on maps. Both paired intervals include zero. The team adjustment improved eight of 16 series. The phase was chosen after inspecting errors, so this is a calibration hypothesis. The tied-only rows renormalize weights within the subset, unlike the phase attribution table. Run ties16.py and verify16.py.

## Start with the numerical advantage

Give the relative model a fixed initial T logit equal to the active T count minus the active CT count plus the planted indicator. The unit coefficients are exploratory. Provide the same model with recent changes in the lead, elapsed samples since a different lead and both teams' loss counts over the last eight seconds. The plain control receives identical features without the fixed logit.

[Winner Brier](development/anchor.csv) was 0.156787 on teams and 0.158297 with maps also excluded, versus 0.156586 and 0.157981 for the plain control. Neither removing the lead history nor cycling [individual histories](development/anchorevents.csv) reliably changed winner accuracy. This prior did not help.

Run anchor16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --anchor and verify16.py.

## Is the calibration effect specific to reduced ties?

[Apply the same halfway adjustment](development/shrink.csv) to each phase separately. At the first reduced preplant tie in 316 rounds, team Brier improved by 0.00432 and map Brier by 0.00834. Mean gains remained positive when dropping any one series from evaluation. Both full paired intervals still include zero. At first visits to the other three phases the point estimates were worse on both splits. On the team split with all ten active, ten-bin calibration error fell from 0.04982 to 0.03446 even though Brier worsened from 0.22361 to 0.22726.

Early and late select the first qualifying visit through second 45 and after second 45 respectively. A round can contribute to both. Only selections covering all 16 series are shown. The late reduced-tie map result is one of many exploratory comparisons. Neither split provides new data. Run shrink16.py after ties16.py.

## What differs from this player's earlier rounds?

[HLTV's economy filters](https://www.hltv.org/news/45946/economy-filters-added-to-stats-pages) motivate comparing behavior in similar equipment conditions. Match each sorted roster slot to earlier rounds of this replay at the same clock and within the same regulation half. Use only prior observations where the slot was active. Weight earlier observations exponentially by the negative sum of absolute differences in active equipment values across the two teams, scaled by 10,000. Multiply deviations by total weight divided by one plus total weight. The model also sees current behavior. No earlier-round features are used in overtime. Sorted slots are proxies for players and can change with substitutions.

[Winner Brier](development/habit.csv) scored 0.156826 on teams and 0.157936 on maps. Cycling the earlier profiles among active teammates worsened these by 0.000169 and 0.000130 respectively. Both intervals exclude zero. But omitting earlier profiles entirely worsened them by just 0.000089 and 0.000070, with both intervals including zero. [Movement Brier](development/habitevents.csv) improved over omitting profiles from 0.199426 to 0.198885 on teams and from 0.211224 to 0.210327 on maps. The incumbent remains stronger on winner prediction.

Run habit16.py with --test --maps, then without flags and with --maps. The test changes later rounds and checks that earlier inputs stay fixed. Run checkadditive16.py --habit and verify16.py.

## Transfer a learned confidence adjustment

Inspired by [sample-dependent temperature scaling](https://arxiv.org/abs/2207.06211), fit a confidence multiplier to probability deviations from 50%. Within each outer training set, four disjoint series groups yield out-of-series forecasts from a logistic scene model. Fit ridge regression on those forecast errors, penalizing deviations from an unchanged forecast. Clip the multiplier to 0.25–1.25 and transfer it to the stronger outer baseline. No outer evaluation outcomes fit that multiplier. The models differ, so the calibration learned for one may not transfer.

[Phase-specific adjustment](development/scale.csv) improved the team baseline's ten-bin calibration error from 0.01744 to 0.01225 but worsened Brier to 0.152847. Adding resources, time and player behavior interactions scored 0.152857 on teams and 0.156808 on maps. Neither beat the baseline or the simpler fixed adjustment on reduced ties. Run scale16.py and verify16.py.

## Earlier profiles with weights held fixed

[Six-seed audit](development/habitcheck.csv) checks the three original seeds plus three new ones. Rotating only the earlier profiles forward or backward among active teammates worsened winner Brier on both splits. Removing the profiles had a smaller effect, with the map interval spanning zero. The original seeds reproduced the earlier aligned forecasts. All interventions leave forecasts unchanged for the opening rounds of each regulation half and overtime, when no profiles exist.

Add half the difference between aligned forecasts and the average of both rotations to the stronger baseline. Pooled team Brier improved from 0.152640 to 0.152586 and map Brier from 0.156736 to 0.156703. Both paired intervals excluded zero before adjustment for multiple tests. The fresh seeds alone improved by only 0.000030 and 0.000012 respectively, both uncertain. Quiet observations showed almost no improvement. The correction could exploit profile availability as well as behavior. Keep the incumbent pending stronger evidence.

Run habit16.py --audit with and without --maps, then habitcheck16.py and verify16.py.

## Profile content versus availability

Reassign the earlier mean behavior only among active teammates who each have prior observations, keeping each slot's original confidence. All 1,024 masks of eligible slots passed the rotation check. The aligned winner forecasts reproduced the earlier model byte for byte. [Winner Brier](development/support.csv) worsened with reassignment by 0.000164 on teams and 0.000129 on maps. Both paired intervals exclude zero. However, removing the earlier behavior and retaining confidence alone worsened Brier by 0.000095 and 0.000072 with both intervals spanning zero.

[Movement Brier](development/supportevents.csv) actually improved under reassignment on both splits, while inactivity Brier worsened by about 0.000011 on each. Avoid inferring that the winner gain reflects learning individual movement habits. Mismatched inputs can harm a forecast even if the original inputs add little.

Run support16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --support and verify16.py.

## Which parts of earlier profiles matter?

With the six fitted networks held fixed, rotate only profile content among active teammates with prior observations. Keep each player's support weight unchanged. Group the earlier measurements into motion and posture, turning, changes in route distance, and health changes plus observed flags. Evaluate all 16 subsets in both rotation directions, then average the two probabilities for each subset. The transferred forecast adds half the difference between the original and substituted probabilities to the baseline.

[Allocate the change in Brier](development/allocation.csv) by averaging marginal changes over all 24 orders of substitution. We independently check the subset formula and the sum of contributions. Positive values favor the original assignments for the model or the correction for transfer. The sign test flips whole series together across groups, enumerating all 65,536 sign patterns. The family column compares against the maximum absolute standardized statistic across four groups within one split, seed bank and metric. This assumes exchangeable series signs and does not correct for other experiments or overlapping training sets.

As discussed by [Janzing and colleagues](https://proceedings.mlr.press/v108/janzing20a.html), the reference distribution matters for interpreting feature relevance. These hybrid profiles may be unrealistic. The allocation describes forecast sensitivity to this specific substitution and cannot identify which actions caused a win.

[Transferring the full contrast](development/content.csv) improved pooled team Brier by 0.000054 to 0.152586 and map Brier by 0.000035 to 0.156701. With the three fresh seeds alone, both intervals span zero. Motion and posture accounted for 0.000031 and 0.000021 respectively. No individual feature group cleared the four-group 5% sign test in either pooled split.

[Visit sensitivity](development/landmarks.csv) shows small gains with uniform window weights as well. The map correction worsened Brier at second 10 and improved it at second 40. Most individual clock intervals span zero. The clock samples depend on a round still being observed at the stated time. These comparisons revisit the same development rounds.

Run support16.py --audit with and without --maps, then content16.py, landmarks16.py and verify16.py.

## Recall what happened next in earlier rounds

At a given round clock, look up the five seconds following that clock **only in strictly earlier rounds** from this replay and regulation half. The slot must have been active at the matched time, with another observation five seconds later. Earlier rounds that already ended cannot contribute to this profile. Compare with the preceding five seconds from those same earlier rounds, holding availability and economy weights fixed.

[Winner Brier](development/continuation.csv) was 0.156785 on teams and 0.157898 on maps. Correct assignment beat rotating the earlier continuations in 14 and 13 of 16 series respectively. Gains over the preceding interval were 0.000044 and 0.000041. Neither split clearly improved on removing the earlier profiles, and the [individual event scores](development/continuationevents.csv) showed no clear benefit over the preceding interval. A penalty for giving a player someone else's profile is insufficient evidence of a useful win forecast.

Run continuation16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --continuation and verify16.py.

## Combine the two small corrections

Apply the earlier-profile correction first, then move the resulting prediction halfway toward 50% only for reduced preplant ties. Both adjustments retain their existing coefficients. No additional parameters were fitted. Both ideas were selected on these same development series.

[Six-seed combination](development/combine.csv) reached 0.152379 Brier on teams versus 0.152640 for the incumbent, and 0.156388 versus 0.156736 on maps. The respective paired gain intervals were −0.000314 to 0.000858 and −0.000566 to 0.001429. Only seven of 16 series improved on each split. The incremental gain over tie adjustment alone weakened from 0.000066 to 0.000022 on teams and from 0.000046 to 0.000009 on maps when replacing the original seeds with the new ones. Keep the incumbent. Run combine16.py after ties16.py and content16.py, then verify16.py.

## Dynamic interaction graphs

Inspired by [spatiotemporal sports graphs](https://dtai.cs.kuleuven.be/events/MLSA25/pdf/MLSA25_paper_398.pdf), build a separate graph at each half-second step. Average the observed actions of active teammates and opponents separately, excluding self and weighting by the exponential of negative 3D distance divided by 600. The graph uses straight-line proximity, which does not account for map barriers. The recurrent encoder sees those two summaries and the player's own movement, posture and events.

[Winner Brier](development/neighbors.csv) was 0.156916 on teams and 0.157970 on maps. Removing the graph scored 0.156883 and 0.157985. Uniform weights and lagging the summaries by half a second gave similar scores. The graph worsened [movement prediction](development/neighborsevents.csv) on both splits. On teams, health-loss Brier improved from 0.082320 to 0.082140, with less clear evidence on maps.

Run neighbors16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --neighbors and verify16.py.

## Facing direction and momentum

Inspired by [Honda et al. on receiver prediction](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Honda_Pass_Receiver_Prediction_in_Soccer_Using_Video_and_Players_Trajectories_CVPRW_2022_paper.pdf), express displacements and deviations from constant velocity in each player's view frame. Each step uses one extra half-second of preceding history. The inertia control retains view-relative acceleration but excludes explicit facing and turning features.

[Movement Brier](development/kineticevents.csv) improved from 0.199426 to 0.196578 on teams and 0.211224 to 0.209270 on maps. Inertia alone did better still at 0.195643 and 0.208071. But [round-win Brier](development/kinetic.csv) worsened from 0.156915 to 0.157113 and from 0.158006 to 0.158150. Both paired intervals favor dropping the extra channels for round prediction.

Run kinetic16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --kinetic and verify16.py.

## How much should a prediction change without damage?

After five seconds without a health or plant-state change, average the current baseline forecast with the previous filtered estimate. Restart after any gap or state change. Controls exponentially discount the previous estimate using the largest active player's displacement divided by 500 or the sum divided by 2000, or restrict averaging to quiet ten-player windows.

[Recursive smoothing](development/smooth.csv) reached 0.152522 Brier on teams and 0.156584 on maps. The gains of 0.000119 and 0.000153 have intervals spanning zero. Trusting the current forecast more when players moved further weakened both gains. These are development comparisons only. Run smooth16.py after combine16.py and check with verify16.py.

## Reactions after another player takes damage

[HLTV's trading definitions](https://www.hltv.org/stats/players/16070/pts?csVersion=cs2) motivated a narrower observable question. After a teammate or opponent lost health, did this player move toward the earlier location or face it? Track the latest such event per side within the preceding three seconds, resolving simultaneous events by distance. Include severity, age and whether the affected player survived that step. Replay geometry cannot establish awareness, attacker identity or a trade.

[Turn and health-loss forecasts](development/responseevents.csv) improved on both splits against removing these features. [Win Brier](development/response.csv) improved from 0.157985 to 0.157878 on maps and beat teammate reassignment in 13 of 16 series. The team split improved from 0.156883 to 0.156842, with uncertainty spanning zero. Both trail the stronger references. Enemy-only features came close to the full score. This leaves open how much the model gains from the damage event itself versus the reaction.

Run response16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --response and verify16.py.

## Does the specific source of a reaction matter?

For each of 90 possible ordered pairs, multiply the first player's movement, turn or health loss by aspects of the second player's next half-second of movement and turning. Average seven products separately for teammates and opponents, weighting each by exponential distance decay. The exchange control replaces the source actions with the mean over eligible sources on that side excluding self. This gives the permutation average of the products before final clipping. Another control inserts a 1.5-second gap.

[Win Brier](development/relay.csv) was 0.156936 on teams and 0.158025 on maps. Dropping the products scored 0.156915 and 0.158006. Correct source assignments beat exchange in just three and five of 16 series respectively. [Turn Brier](development/relayevents.csv) improved by 0.000018 and 0.000014 against exchange. The model may lose information by averaging over many irrelevant pairs.

Run relay16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --relay and verify16.py.

## Separate the damage event from the response

Keep the selected event fixed at every half-second. Compare the player's approach, facing and distance at step end against static starting geometry, motion over the preceding step or event descriptors alone. The preceding step can itself follow the damage. This comparison tests response timing, without identifying the moment of awareness.

The original [win scores](development/onset.csv) reproduced byte-for-byte at the prediction level. Compared with static geometry, [movement Brier](development/onsetevents.csv) improved by 0.000481 on teams and 0.000360 on maps. Win Brier improved by 0.000014 and 0.000033, but using the preceding step came within 0.000002 on both splits. The timing evidence is too weak to conclude that immediate reactions explain the gain.

Run onset16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --onset and verify16.py.

## Learn whom to attend to

Inspired by [graph attention for sports trajectories](https://arxiv.org/pdf/2012.10531), compute separate attention over teammates and opponents active at the start of the previous half-second. Weights depend on the two action vectors and a learned distance penalty per side. Exclude self and return zero for empty groups. The recurrent encoder sees the resulting messages alongside current actions.

Against distance alone, learned attention improved [movement prediction](development/attendevents.csv) in 15 of 16 team series and 14 of 16 map series. The Brier gains were only 0.000054 and 0.000035. [Win Brier](development/attend.csv) was 0.156933 and 0.158004, within 0.000003 of distance alone and worse than dropping all messages on both splits. The attention scores do not establish awareness or causal influence.

Run attend16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --attend and verify16.py.

## Does the same pair respond consistently across rounds?

[HLTV's analysis of trade involvement](https://www.hltv.org/news/35389/how-trading-stats-can-show-a-teams-structure-and-why-heroic-stand-out) prompted a test of repeated relationships. For each damaged player and each other active player, recall earlier proximity, approach and facing in response to that player's health losses. Use strictly earlier regulation rounds in the same demo and half. Shrink the mean by n/(n+10), counting eligible half-second steps, which can repeat an event. Sorted slots can change with substitutions. The side control keeps the pair's support but substitutes the receiver's average response to anyone on that side.

[Win Brier](development/dyad.csv) improved by 0.000001 on teams and 0.000010 on maps compared with the side control. Both intervals include zero. The side control scored slightly better for all four [individual forecasts](development/dyadevents.csv) on both splits.

[Adding half the prediction difference](development/transfer.csv) to the strong baseline only where a matching history exists gained 0.000003 on each split against the side control. Calibration error increased slightly on both. The largest observed gains among six adjustments came from using current reactions against reassigned ones in windows with damage responses, at 0.000012 and 0.000017. Both intervals include zero. Keep the incumbent.

Run dyad16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --dyad, transfer16.py and verify16.py.

## Who changes pace or turns first?

[HLTV's discussion of flash statistics](https://www.hltv.org/news/34796/using-flashbang-statistics-effectively) motivated looking beyond credited assists. For each player, find the latest onset of a spotted or flash flag on another teammate or opponent in the preceding three seconds. Measure the first turn of at least 30 degrees or change of at least 50 units in half-second displacement, and the fraction of four teammates responding earlier to the same cue type, side and time. Multiple sources can coincide. The flags cannot establish awareness, communication or who threw utility.

Against the damage-response backbone with the new channels zeroed, [all four player forecasts](development/waveevents.csv) improved on both splits. Health-loss Brier improved in every series on both splits. [Round-win Brier](development/wave.csv) worsened from 0.157027 to 0.157104 on teams and from 0.158073 to 0.158130 on maps. The spotted-only model performed similarly to the backbone for winner prediction. The full comparison includes cue timing as well as response order.

Run wave16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --wave and verify16.py.

## Combine individual reactions into a team sequence

Following [Ibrahim et al. on group activity recognition](https://openaccess.thecvf.com/content_cvpr_2016/papers/Ibrahim_A_Hierarchical_Deep_CVPR_2016_paper.pdf), pool each team's five evolving player states at every step. A second recurrent network sees both teams together and adjusts the winner score. This retains shared movement that centering individual states can discard.

[Win Brier](development/collective.csv) improved from 0.157104 to 0.157001 on teams and from 0.158130 to 0.158057 on maps. Both intervals span zero. Rotating responses among active teammates scored better on both splits. Keeping response order instead of just cue timing improved [turn and health-loss forecasts](development/collectiveevents.csv) on both splits, with no convincing gain for the winner.

Run collective16.py with --test --maps, then without flags and with --maps. Run checkadditive16.py --collective and verify16.py.

## Rebuild the incumbent and test it on unseen maps

Reconstruct the [original pool](../chimera14/development/pool18.json) from three neural components and a synchrony tree, averaging equally before raising both class probabilities to power 0.9 and normalizing. Mask test labels for every fit. Maximum absolute error against archived team predictions was below 0.000000011.

[Reconstructed winner Brier](development/rebuild.csv) was 0.152640 on teams and 0.154289 on maps. On maps this improves on the previous widepool reference of 0.156737 in 10 of 16 series, with a paired gain interval of −0.000214 to 0.005405. Calibration error fell from 0.027143 to 0.023957. The individual noMapPool component scored 0.154030 on maps, with worse calibration. Use the reconstructed pool as a stronger development comparison.

Appending per-player five-second means of damage-response features to the snapshot component worsened pooled Brier to 0.152832 and 0.154493. The matched-width zero-input control was similar. The new inputs also change initialization, complicating comparison with the original model.

Run rebuild16.py with --test --maps, then without flags and with --maps. Run checkrebuild16.py and verify16.py.

## Can the model explain a player's contribution?

Freeze each fitted snapshot model with response features. Exchange only the two damage-response summaries for each possible pair of active teammates. Leave the rest of the replay unchanged. Recompute the calibrated ensemble with the other three components held fixed. Exclude identical inputs. For Brier, average the swapped losses within each window before applying the usual round and series weights. For sensitivity and agreement, count each eligible exchange equally.

Across 55,691 [eligible exchanges](development/interpret.csv) in 5,020 windows, the average absolute change in round-win probability was only 0.0070 percentage points on teams and 0.0074 on maps. The three training seeds agreed on the direction in 29.8% and 28.3% of exchanges. Correct assignment showed no overall Brier advantage. This branch does not support reliable player credit.

Run interpret16.py with --test --maps, then without flags and with --maps after rebuild16.py and checkrebuild16.py. Run checkinterpret16.py to verify the unchanged predictions and produce anonymous local tables for each split. For each eligible window and slot they show the largest observed exchange by absolute effect, its partner, both probabilities, sign agreement and average absolute effect across eligible partners. Selecting the largest effect exaggerates typical sensitivity. Swaps are artificial input tests, not simulated plays or additive contributions.

## Which parts of the incumbent transfer?

[Leave one component out](development/ablate.csv) while keeping the same 0.9 probability power. Removing noMapPool worsened Brier by 0.000669 on teams and 0.001141 on maps. Both paired intervals exclude zero. Removing earlyFull improved both point estimates, but neither interval excludes zero. Calibrated noMapPool alone reached 0.153403 on maps, with slightly higher calibration error than the four-component pool.

On the reconstructed pool, first shrink reduced preplant ties halfway to 50%, then smooth recursively when health and plant state stay unchanged. This scored 0.152340 on teams and 0.153987 on maps. Calibration error dropped from 0.017440 to 0.015077 and from 0.023957 to 0.018601. Only seven and eight series improved respectively. These development results support investigating the noMapPool branch further. They do not establish a new winner.

Run ablate16.py after checkrebuild16.py, then verify16.py.

## Is the exchange test comparing similar situations?

[Molnar et al.](https://arxiv.org/abs/2006.04628) describe how exchanging dependent inputs can produce implausible combinations. As a sensitivity check, require exactly the same damaged player selections, including missing events, at each of ten steps on both sides. Then restrict to teammates within 600 straight-line units at forecast time. This does not ensure equivalent visibility or tasks.

[Matched exchanges](development/matched.csv) retained 40,950 pairs, including 9,266 nearby pairs. For nearby pairs, three-seed agreement was 28.0% on teams and 27.9% on maps. Neither split showed a reliable assignment gain. Mean absolute sensitivity fell below 0.006 percentage points on both. Run matched16.py after checkinterpret16.py.

## Preserve initialization when adding response sequences

Add a zero-initialized projection of the 14 damage-response channels to the existing noMapPool embedding at each of its five input frames. Keep the original seeds, objectives and training duration. The zero-input control reproduced the short CPU baseline. Full GPU training was close but not identical, with maximum component probability deviations of 0.001862 on teams and 0.002305 on maps. Compare against both controls.

[Ensemble Brier](development/adapter.csv) was 0.152647 on teams and 0.154338 on maps. Correct player assignment narrowly beat rotating responses among active teammates in ten of 16 series on each split. Both intervals include zero. Neither split beat the original or zero-input ensemble. Retain the original model.

Run adapter16.py with --test --maps, then without flags and with --maps. Run checkadapter16.py and verify16.py after reconstructing the pool.

## Which histories matter inside the original model?

Freeze the original noMapPool model and exchange trailing features over all five input frames between active teammates. Compare motion and posture, health changes, route changes and all three together over both trailing timescales. Recompute the ensemble with the other members fixed. The original predictions match the reconstruction within 0.000001. These swaps can break the relationship between a summary and the player's underlying trajectory.

[Across eligible exchanges](development/trail.csv), health changes showed the most consistent direction across seeds, at 52.2% agreement on teams and 50.3% on maps. Correct health assignment beat exchanges in 12 and 13 series respectively, but both intervals span zero. Exchanging all trailing summaries changed forecasts by an average absolute 0.069 and 0.068 percentage points, without a reliable Brier advantage for correct assignment.

Run trail16.py with --test --maps, then without flags and with --maps. Run checktrail16.py after rebuilding the pool.

## Can separate exchange effects be added?

[Joint versus summed exchanges](development/interaction.csv) sometimes disagree about direction. Across 163,077 active teammate pairs, exchanging all three trailing blocks produced the opposite sign from adding their separate effects in 8.9% of cases on teams and 9.2% on maps. Mean absolute discrepancies were 0.0182 and 0.0186 percentage points. Small effects can change sign with numerical precision. This diagnostic includes nonlinear calibration and cannot isolate tactical interactions. Run interaction16.py after trail16.py.

## Does it matter who carries each set of resources?

Exchange five frames of individual health and health changes, or armor, equipment value and cash, between active teammates in noMapPool. Exchange both blocks together and verify that exchanging their complement gives equivalent scores. Swapping the entire player vector must leave the prediction unchanged. The original high-precision setting failed this control by up to 0.0000355 in the first batch of checks. Switching both sides of each frozen comparison to the highest matrix multiplication precision passed within 0.000002. This shifted original ensemble forecasts by at most 0.000070 on teams and 0.000090 on maps. Training was unchanged. Neighborhood summaries stay fixed, so exchanges can create inconsistent inputs.

[Correct economy assignment](development/bind.csv) improved Brier by about 0.000002 on both splits, with paired intervals above zero. The three seeds agreed on direction in only 33% of exchanges. Health alone and the combined block showed no clear improvement overall. The tiny economy result needs an independent seed check given the number of comparisons.

Run bind16.py with --test --maps, then without flags and with --maps. Run checkbind16.py after rebuilding the pool.

## Does the defender health signal survive retraining?

Refit noMapPool with three new seeds, retaining the other ensemble components. [Fresh exchanges](development/replica.csv) weaken the economy result to intervals spanning zero. For defenders, correct health assignment improved Brier over exchanges by 0.000051 on teams and 0.000042 on maps. [Before the plant](development/phasebind.csv) the contributions were 0.000056 and 0.000047, using the original eligible-window weights. After the plant both contributions were slightly negative.

[Direction agreement between the two three-seed averages](development/persistence.csv) reached 97.9% for 1,307 defender health exchanges on teams and 95.8% for 1,059 on maps when the original absolute shift was at least 0.1 percentage points. At a lower threshold of 0.01 percentage points, agreement fell to 77.0% and 72.6%. These are selected model sensitivities. The same development games were reused, the subgroup was identified after inspecting results, and the exchanges do not estimate causal player impact.

Run replica16.py with --test --maps, then without flags and with --maps. Run checkreplica16.py and phasebind16.py after the original resource audit.

## Is the defender signal carried by current health or health changes?

Recompute the distance-weighted health and health-change summaries of all ten players in noMapPool when exchanging two active teammates' health histories. Verify the update against full recomputation on synthetic inputs. The other three ensemble components stay fixed. Compare all interventions on the same eligible pairs, preserving the original phase weights.

[Before the plant](development/linkedhp.csv), matching defender health to its original player retained a Brier benefit of 0.000065 on teams and 0.000044 on maps after updating neighbors. The paired intervals exclude zero on both splits. Exchanging just health-change features reproduced nearly the entire original benefit. Exchanging only health levels or only neighbors' summaries showed little effect. These isolated feature exchanges can contradict other inputs. The result concerns prediction sensitivity in a selected subgroup.

Run linkedhp16.py with --test --maps, then without flags and with --maps. Run checklinkedhp16.py after phasebind16.py.

## Can the defender signal improve the incumbent?

For each preplant window with eligible defenders, add the original forecast minus the mean forecast after exchanging their health histories, clipping to the probability range. Other windows retain their baseline. This checks all 12,396 windows with their usual series and round weights. Unlike the exchange audit, it evaluates an adjusted probability against the incumbent and retains rounds with no exchange.

[Updating neighbors while computing this contrast](development/amplify.csv) gained only 0.000003 Brier on each split. Calibration error fell on teams and rose slightly on maps. All paired intervals include zero, including the fresh-seed contrast. A measurable assignment effect within a subgroup has not produced a convincing improvement in aggregate accuracy. Run amplify16.py after the resource, replica and linked health experiments, then verify16.py.

## How much health history matters?

Across the five frames processed by noMapPool, separately exchange the last half-second change, trailing two-second change and cumulative change from the start of the available history (six to eight seconds). Retain the same eligible pairs and weights even if a shorter channel is identical. The time ranges overlap.

[Before the plant on defense](development/hpclock.csv), combining half-second and two-second changes produced Brier contributions of 0.000042 on teams and 0.000024 on maps. Using all three reached 0.000066 and 0.000048. Individual channel intervals on maps all included zero. This comparison measures how the model uses damage history, not player reaction latency.

Run hpclock16.py with --test --maps, then without flags and with --maps. Run checklinkedhp16.py --clock after the linked health audit.

## Do other players close the distance after a hit?

[HLTV's discussion of support roles](https://www.hltv.org/news/45980/support-of-the-year-replaces-anchor-at-hltv-awards-2026) prompted a test from the injured player's perspective. For each active player with a subsequent half-second after their most recent health loss, record the initial spacing and how surviving teammates and opponents moved relative to that location. The measures describe movement and cannot establish intent or whether one side reacted to the other's movement.

[Ensemble Brier](development/relief.csv) reached 0.152647 on teams and 0.154269 on maps. Reassigning the movement summaries among active teammates scored slightly better on both splits. Reassignment can give a summary to an uninjured player. Removing those summaries while retaining initial spacing and damage details produced nearly identical results.

[Of 19,768 eligible preplant defender exchanges](development/reliefgroups.csv), 13,315 involved no observed health loss for either player in the eight seconds. These contributed only 0.000003 Brier on each split. Another 867 had damage in the final half-second and no subsequent interval for either player. They contributed 0.000026 and 0.000011. Where an interval existed, 1,263 pairs saw a surviving teammate's exponential proximity to the hit location rise by at least 0.1 with distance scale 600. Their contributions were small and uncertain. Contributions retain the original weights and sum to the linked health result.

Run relief16.py with --test --maps, then without flags and with --maps. Run checkadapter16.py --relief, reliefgroups16.py and verify16.py.

## Ordered damage exchanges

Use the [recorded cross-team damage links](../chimera15/contact15.py) in half-second bins. For each directed link check whether, in the preceding two seconds, the same pair exchanged damage in either direction, the recipient damaged a teammate of the source, or another teammate damaged this recipient. Track incoming and outgoing occurrences for all ten players. Multiple hits between the same pair in a bin count once. Events within one bin have no assigned order and can include utility damage.

[Ensemble Brier](development/chain.csv) was 0.152644 on teams and 0.154256 on maps. Correct ownership of the ordered features beat teammate rotation by 0.000019 on maps but was effectively tied on teams. Relative to keeping only basic counts and distinct partners, gains were 0.000005 and 0.000004 with both intervals spanning zero. No reliable improvement over the incumbent.

Run chain16.py with --test --maps, then without flags and with --maps. Run checkadapter16.py --chain and verify16.py.

## Forecast revisions around teammate follow-ups

Inspired by [Xenopoulos, Doraiswamy and Silva](https://doi.org/10.1109/BigData50022.2020.9378154), compare the reconstructed ensemble forecast with its prediction five seconds earlier. Flag a follow-up when a player damages an opponent who damaged a teammate within the preceding four half-second bins, both within the interval. Record local anonymous incoming, outgoing and follow-up counts for every slot alongside the shared forecast revision.

[Of 728 follow-up windows](development/revise.csv), 696 also had roster changes. In those 696, updating the forecast improved Brier by 0.0560 on teams and 0.0536 on maps. For 2,051 other damage windows with roster changes, the gains were 0.0528 and 0.0537. These groups have different initial uncertainty. The forecast responds to the entire state, so no individual receives credit for that revision. The 32 stable follow-up windows and two changed windows without recorded cross-team damage lacked coverage across all 16 series and are omitted from the interval table.

Run revise16.py after checkrebuild16.py to generate the aggregate report and local window summaries.

## Who remains active after an exchange?

For each player, count distinct opponents involved in incoming, outgoing and reciprocal damage over three seconds. Track follow-ups by teammates and by the player on behalf of teammates in strictly later bins. Split each count by whether that opponent remains active at the input frame.

[Ensemble Brier](development/resolve.csv) was 0.152650 on teams and 0.154284 on maps. Keeping incoming and outgoing activity counts without reciprocal and follow-up links scored 0.152642 and 0.154283. Reassigning the richer counts among teammates also scored slightly better on both splits. No clear gain from adding these features.

Run resolve16.py with --test --maps, then without flags and with --maps. Run checkadapter16.py --resolve and verify16.py.

## Anticipate the next five seconds of player interactions

Add six training targets to noMapPool while keeping its original inputs. For currently active players with a linked observation five seconds later, forecast outgoing damage, incoming damage, following up for a teammate, receiving such a follow-up, returning damage and sharing a target with a teammate. Require strictly later half-second bins within the interval, with a two-second limit for teammate follow-ups. Missing follow-up windows are masked. These forecasts are conditional on continued observation.

[Player forecasts](development/anticipateevents.csv) beat rotating the fitted probabilities for all six outcomes on both splits. Against retraining on rotated labels, outgoing and incoming damage improved in all 16 series on each split. The rarer follow-up and shared-target outcomes worsened. For example, on maps predicted follow-up frequency was 2.17% against 1.43% observed. [Winner Brier](development/anticipate.csv) reached 0.152681 on teams and 0.154230 on maps. Neither comparison with the incumbent was conclusive.

Run anticipate16.py with --test --maps, then without flags and with --maps. Run checkadapter16.py --anticipate, checkanticipate16.py and verify16.py. Anonymous per-slot forecasts remain local.

## Can the model distinguish two active teammates?

[Within-team comparisons](development/anticipateownership.csv) preserve each team's predicted total and compare individual forecasts with assigning the same mean probability to every active teammate. For pairs with one positive and one negative outcome, count how often the positive player ranks higher, awarding half credit for ties. Use the same window weights as the player-event study, counting each eligible pair within a window.

On teams and maps, the model ranked the teammate who would take damage higher 79.6% and 79.0% of the time. For dealing damage the rates were 74.7% and 74.0%. Both tasks beat the team mean on Brier in every series. For following up, rankings reached only 59.9% and 59.5%, and probability estimates were worse than the team mean in all 16 series on each split. These rates apply to linked five-second observations and do not measure round-win accuracy.

Run ownership16.py after anticipate16.py.

## Forecast interactions conditional on damage

Train each rarer outcome only on training examples with the corresponding damage event. At inference multiply the predicted conditional probability by the predicted chance of outgoing damage, or incoming damage for follow-up recipients. Only predicted probabilities enter this multiplication.

[All six player Brier scores](development/conditionalevents.csv) improved against direct training on both splits. Follow-up Brier improved in all 16 series on each split. On maps predicted frequency moved from 2.17% to 1.52% against 1.43% observed. [Within-team ranking](development/conditionalownership.csv) reached 80.0% on maps for incoming damage and 75.1% for outgoing damage. The same team mean still scored better than individual probabilities for follow-ups and shared targets. [Winner Brier](development/conditional.csv) was 0.152718 on teams and 0.154232 on maps, with no clear improvement over the incumbent.

After direct training, run anticipate16.py with --conditional on both splits. Run checkadapter16.py, checkanticipate16.py and ownership16.py each with --conditional, then verify16.py.

## Does the identity of the opponent matter?

For each active player, forecast damage to each live opponent over the next linked five seconds. Add a sender score, recipient score and learned dot product to an auxiliary head. Train controls with rotated targets, additive scores only and no extra loss. Future links supply training labels and restrict event scoring. Winner scoring still includes all windows.

[Directed damage](development/edgeevents.csv) covers 394,708 candidate pairs. In 3,827 eligible windows, compare a damaged opponent with an undamaged one for the same sender, averaging comparisons within each window. Ranking accuracy reached 77.6% on teams and 77.2% on maps. Redistributing forecasts independently while preserving both sender and recipient expected counts within each direction reached 77.4% and 77.3%. Brier gains over that control were just 0.000006 and 0.000002, with both intervals spanning zero. Most of the apparent discrimination survives removing specific pair preferences.

[Winner Brier](development/edge.csv) reached 0.152645 on teams and 0.154247 on maps. The small map gain did not repeat on teams. Intervals are exploratory after repeated development comparisons.

Run edge16.py with and without --maps, checkadapter16.py --edge, checkedge16.py and verify16.py.

## Pair geometry changes the damage forecast

Add 3D distance, absolute height difference and viewing alignment in both directions at the forecast time, 0.5 seconds earlier and 1.5 seconds earlier. Only the auxiliary head sees these pair features. The rotation control trains with the geometry of another live opponent while keeping damage labels fixed. Alignment does not establish visibility or awareness.

[Pairwise recipient ranking](development/spatialevents.csv) rose from 77.6% to 85.4% on teams and from 77.2% to 85.3% on maps. Keeping sender and recipient totals but removing their pairing reduced ranking to 79.9% and 79.5%. Pair Brier improved against this control in all 16 series on both splits, by 0.000587 and 0.000559. Ranking requires a sender with both a damaged and an undamaged opponent. Brier covers all live opposing pairs in linked windows.

[Round-win Brier](development/spatial.csv) was 0.152644 on teams and 0.154263 on maps. Neither interval excludes zero gain. These results support an opponent-specific prediction signal. They do not establish who reacted to whom or whether a play caused a win.

After the edge runs, run edge16.py --spatial with and without --maps. Pass --spatial to checkadapter16.py and checkedge16.py, then run verify16.py.

## Two senders and two recipients

In linked windows where two teammates each damaged exactly one distinct opponent, compare the product of forecast probabilities for the observed assignment with the product for the swapped assignment. The same four players appear on both sides of the comparison, so independent sender and recipient factors cancel. Average within window, then use the usual round and series weights.

[Across 925 comparisons in 636 windows](development/matching.csv), spatial forecasts chose the observed assignment 79.7% of the time on teams and 77.5% on maps, above chance in every series. Without explicit geometry this fell to 55.3% and 50.2%. This retrospective ranking diagnostic selects on observed damage and supplies the participating players. It measures pairing skill conditional on those participants. It cannot estimate the chance that either interaction occurs.

Run matching16.py after both edge and spatial studies. Gain and bootstrap limits are relative to 50%.

## Weight round forecasts by predicted interactions

Use the predicted damage probability for each active opponent pair to weight a learned value from the two player states. Sum these values with opposite signs by side and add the result to the round-win logit. Stop gradients through the probability weights. The control redistributes those weights independently while preserving expected outgoing and incoming counts. Both use the same spatial auxiliary task.

[Winner Brier](development/flow.csv) worsened from 0.154289 to 0.154496 on maps and from 0.152640 to 0.152675 on teams. The differences from the redistributed control were under 0.000003 on each split. This approach failed to convert the pairing signal into a better winner forecast. Keep the incumbent.

After the spatial study, run edge16.py --flow with and without --maps, checkadapter16.py --flow and verify16.py.

## Forecast damage after a recent hit

For each live opposing pair A and B, forecast whether A will damage B over the next linked five seconds. Group pairs by the previous two seconds. B damaged A, B damaged a teammate of A but spared A, or B damaged neither. The first group includes mixed cases. Each group gets its own window and round weights. The sequence alone cannot establish intent or causation.

[Map transfer](development/spatialreply.csv) showed the largest absolute geometry gain for damage returned to a recent attacker, reducing Brier from 0.150217 to 0.138015. After a teammate alone was hit, Brier fell from 0.076050 to 0.069267. The model still underpredicted this second outcome at 6.90% against 9.32% observed. Both gains repeated with teams excluded. These estimates condition on an available future visit.

Run retaliation16.py after the spatial study.

## Does recent pair geometry help beyond the current view?

Hold the individual movement histories fixed. In the auxiliary pair head, compare three ordered snapshots with replacing the two older views by their average or repeating the current view three times. Averaging removes both order and variation. Repetition changes how much input capacity represents the current view.

[Ordered geometry](development/chronologyevents.csv) beat averaging by 0.000016 Brier on each split, but using only the current view did better than either. On maps the current view reduced Brier from 0.027678 to 0.027553, despite a slight dip in recipient ranking from 85.3% to 85.1%. [After a recent hit](development/chronologyreply.csv) the current view also scored better on both splits, including a drop from 0.138015 to 0.134022 for returning damage on maps. [Winner scores](development/chronology.csv) were effectively unchanged. This test leaves the player history encoder intact.

After the spatial runs, run edge16.py --chronology with and without --maps. Use --chronology with checkadapter16.py, checkedge16.py and retaliation16.py, then run verify16.py.

## Do earlier hits identify the next opponent?

For each pair, encode damage in both directions and between that opponent and other teammates in three past intervals covering the latest half second, the preceding 1.5 seconds and the three seconds before that. Add these indicators to the current geometry model through a linear logit correction. Rotate only the opponent in the damage history for the assignment control. The [EdgeBank study](https://arxiv.org/abs/2207.10128) motivates checking whether remembered contacts account for predictions.

[Damage Brier](development/recentevents.csv) improved by 0.000062 on teams and 0.000057 on maps over current geometry. Correct assignments also beat rotated histories on both splits. [After a teammate alone was hit](development/recentreply.csv), map Brier improved from 0.068361 to 0.067727. The forecast still averaged 7.63% against 9.32% observed. Improvements after a direct hit were inconclusive. [Winner Brier](development/recent.csv) reached 0.152643 on teams and 0.154262 on maps. The small map gain over the incumbent did not transfer to teams.

Run checkhits16.py to reconstruct all twelve indicators for each opposing pair. After chronology, use --recent with edge16.py on both splits and with checkadapter16.py, checkedge16.py and retaliation16.py. Run verify16.py.

## Who delivers the first hit?

For each active recipient, split credit equally across opposing players who dealt damage in the earliest occupied half-second bin of the next linked five seconds. Train a separate binary loss for each possible sender. Normalize predictions across live opponents when evaluating the conditional question given that the recipient took damage. Require at least two potential senders. The assignment control rotates only the sender in prior hit features. The [baseline](development/recentchoice.csv) learns any damage during the interval.

[First-hit training](development/leaderchoice.csv) improved conditional multiclass Brier from 0.471606 to 0.469784 on maps and from 0.466292 to 0.464441 on teams. This score sums squared errors across candidates. On maps the most probable player was correct 64.1% of the time across 7,480 recipients, essentially unchanged. For the 747 recipients who dealt damage in the prior two seconds, accuracy was 68.7% against 29.8% for uniform choice. The death_bin subset requires that earlier damage coincide with a death of the damaged player in the same half-second bin. It cannot identify the killer reliably. [Round-win scores](development/leader.csv) showed no clear gain.

After the recent study, run edge16.py --leader on both splits, checkadapter16.py --leader, checkleader16.py with and without --baseline, and verify16.py.

## Allow no response

For each live recipient, normalize scores over the live opponents plus a no-damage option. Train binary losses on the resulting sender probabilities. To score the [independent baseline](development/leaderjoint.csv), assign any remaining probability to no damage or proportionally normalize if the sum exceeds one.

[Joint multiclass Brier](development/contestjoint.csv) improved in 15 of 16 series on each split over independent forecasts. On maps it fell from 0.155658 to 0.154587 across 93,610 linked active recipients. Among recent attackers, the predicted chance of receiving damage was 26.64% against 29.59% observed. The joint score did not clearly beat rotating prior sender histories. [Conditional sender Brier](development/contestchoice.csv) also improved overall on both splits, though the smaller recent-attacker subset was inconclusive. [Round-win Brier](development/contest.csv) was 0.152640 on teams and 0.154267 on maps, with both gain intervals spanning zero.

After leader, run edge16.py --contest with and without --maps. Pass --contest to checkadapter16.py and checkleader16.py. Run checkcontest16.py with and without --baseline and run verify16.py.

## Audit how hit history changes a first-response forecast

Retrain the competing model and remove all twelve explicit hit indicators together at inference, keeping individual hidden states and current geometry fixed. Reconstruct the original probabilities from the masked distribution and the learned logit terms, renormalizing across all possible senders and no damage. The audit checks the original event and winner forecasts against the earlier run to 0.00001 and reconstructs probabilities to 0.000002.

[Among 25,061 linked pairs with history](development/trace.csv), all three seeds agreed on the direction of the change for 98.3% of weighted pairs on teams and 98.7% on maps. On maps, for senders who recently damaged the same recipient, the estimated chance of being first rose from 19.15% to 21.81%, still below 31.18% observed. When the recipient had recently hit only a teammate of the sender, it rose from 5.81% to 6.46% against 8.00% observed. The groups overlap. These changes describe sensitivity to jointly removing recorded contacts. They neither identify causal effects nor change the winner forecast directly.

Run edge16.py --trace with and without --maps after contest, then checktrace16.py. Local tables retain anonymous window and player slots, probabilities, signed changes, seed agreement and the twelve mean logit terms. Individual terms are additive before normalization only.

## Can the response change explain the round forecast?

Learn a signed value per pair and weight it by the change in first-response probability when explicit hit history is included. The winner branch receives detached player states and detached probability changes. Its control rotates changes across live potential senders for each recipient.

[The winner ensemble](development/centered.csv) scored 0.152641 on teams and 0.154271 on maps. The tiny map gain over the incumbent did not repeat on teams. Correct assignments did not reliably beat rotation or the competing model without this branch.

[Removing the branch](development/centeredaudit.csv) changed win probability by an average absolute 0.088 percentage points on teams and 0.061 on maps across 2,293 windows with recent interactions. The three seeds agreed on direction in 70.1% and 65.9% of these weighted windows. The effect was too small and inconsistent to award player credit. Removing a term measures model sensitivity. Pair and sender changes are not additive after calibration.

Run edge16.py --centered on both splits after contest, checkadapter16.py --centered, checkcentered16.py and verify16.py. The audit reconstructs calibrated ensemble probabilities and saves anonymous local forecasts with each affected pair or sender term removed.

## Does the first opponent help forecast elimination?

Building on [player death prediction from telemetry](https://research.tilburguniversity.edu/en/publications/enabling-real-time-prediction-of-in-game-deaths-through-telemetry/), estimate elimination within five seconds by weighting each possible first damage sender by the predicted chance of elimination given that sender. Train the conditional part on observed first senders, including all ties. A first sender need not be the killer. Six of 4,103 eliminations lacked a matching damage event and remain in the risk evaluation. The controls rotate sender states and geometry among living teammates or use only the recipient state for the conditional estimate.

[Elimination Brier](development/severityrisk.csv) across 93,610 active player observations improved over both controls. On maps the full model scored 0.043590 versus 0.043668 for rotation and 0.043703 for recipient only. It underpredicted risk at 5.05% versus 5.62% observed. The improvement after a player recently dealt damage was inconclusive. When supplied the actual first sender for retrospective scoring, map Brier was 0.222118 versus 0.227828 for rotation. This larger difference requires knowing a future event.

[Winner Brier](development/severity.csv) was 0.152641 on teams and 0.154270 on maps. Neither gain was clear. Run severity16.py with and without --maps after contest. Run checkadapter16.py --severity, checkseverity16.py and verify16.py.

## Train on elimination risk across possible opponents

Add a loss on the combined elimination risk of every active player in linked windows. Allow gradients through the first sender and conditional elimination estimates. Compare against rotating the sender inputs to the conditional estimate, a separate risk prediction from the recipient state, and the previous model without this loss.

[Elimination Brier](development/marginalrisk.csv) improved over the previous model in 15 of 16 series on both splits. On maps, Brier fell to 0.043475 from 0.043590. The separate risk prediction scored 0.045648 and the rotation scored 0.043535. Risk remained underestimated at 5.06% against 5.62% observed.

In 10,816 same-team pairs with one elimination and one survivor, the [combined estimate](development/marginalrank.csv) ranked the eliminated player higher 83.6% of the time on maps, versus 80.5% for the separate estimate and 83.4% for rotation. The [previous model](development/severityrank.csv) also reached 83.6%. [Round-win Brier](development/marginal.csv) improved slightly on maps to 0.154256, but worsened slightly on teams to 0.152647.

After severity, run severity16.py --marginal on both splits. Pass --marginal to checkadapter16.py and checkseverity16.py. Run survival16.py with and without --marginal, then verify16.py.

## Adjust winner odds by the difference in expected losses

Compute the change in expected eliminations for each team from replacing the separate risk estimate with the combined estimate. Add the CT change minus the T change to the incumbent T win log odds at three fixed scales. Also test the rotated model and the difference between correctly assigned and rotated estimates. Use development forecasts only, including windows without a linked future.

[No scale reliably improved winner Brier](development/gap.csv). At scale 0.25, Brier moved to 0.152620 on teams and 0.154374 on maps. The rotated model produced a similar result. Run gap16.py after marginal.

## Average individual survival scenarios

For each active player, predict the T win probability conditional on surviving the next five seconds and on being eliminated. During training, score the conditional branch corresponding to the observed outcome in linked windows. At prediction time mix the two forecasts by the estimated elimination risk, then average across living players. Compare with rotating the risks within each side, assigning the side mean, and omitting this adjustment.

[Winner Brier](development/scenario.csv) reached 0.152588 on teams and 0.154239 on maps. Both improved by about 0.00005 over the incumbent, but only six of 16 series improved per split. The assignment controls came within 0.000003 of the same Brier. [The retrospective audit](development/scenarioaudit.csv) supplied actual survival status for scoring. On maps the model assigned survival a mean 3.6 percentage point advantage for the team of the player in question. All three seeds agreed that the gap was positive in only 61.5% of weighted observations. Conditional predictions cannot establish the effect of saving an individual player.

Run severity16.py --scenario on each split, checkadapter16.py --scenario, checkscenario16.py and verify16.py. Local tables include both conditional probabilities and the prospective mixture.

## Compete for the first elimination

Normalize probabilities across ten first-elimination candidates and no elimination over the next linked five seconds. Split ties within the earliest half-second bin. Train conditional win forecasts for the observed outcome, including each tied player. Constrain an elimination to lower that team's forecast relative to no elimination. The direction is imposed by design. At inference mix all alternatives by their predicted probabilities.

[First-elimination Brier](development/raceaudit.csv) beat both rotating risks and distributing each side's total equally in all 16 series on both splits. On maps it reached 0.355807 versus 0.376629 for equal assignment. The probability of any elimination averaged 25.04% versus 27.65% observed. [Round-win Brier](development/race.csv) reached 0.152523 on teams and 0.154166 on maps. The gain over the incumbent appeared in only six series per split. Equal assignment achieved almost identical winner scores.

Run severity16.py --race on each split, checkadapter16.py --race, checkrace16.py and verify16.py. The audit checks all mixture reconstructions and records local per-player shifts in this model before ensembling.

## Predict round endings alongside first elimination

Weight the first-elimination mixture by the predicted probability that play continues for five seconds, then add the predicted chance of a T win within those seconds. The weights come from the existing five-class endpoint model. Actual round endings only define evaluation groups and training labels.

[Against the first-elimination mixture](development/endingaudit.csv), average winner Brier improved by 0.000016 on teams and 0.000019 on maps. Gains were concentrated in 616 windows ending within five seconds. The other 162 unlinked windows worsened slightly. Group gains use the original window weights and sum to the overall gain. Group scores divide by the weight within the group.

[Against the incumbent](development/ending.csv), winner Brier reached 0.152507 on teams and 0.154147 on maps, with gains in six of 16 series on each split. The intervals still include zero. This correction assumes the linked-window forecasts apply to all continuing windows.

Run severity16.py --ending on each split after race, checkadapter16.py --ending, checkending16.py and verify16.py.

## Does elimination timing depend on the player?

Inspired by [DeepHit](https://cdn.aaai.org/ojs/11842/11842-13-15370-1-2-20201228.pdf), normalize player and half-second scores together with a no-elimination option. Sum over time before mixing the winner scenarios. Keep the round-ending adjustment.

[Joint timing Brier](development/timedaudit.csv) beat uniform timing in all 16 series on each split. On maps the score was 0.391290 versus 0.393202. Redistributing probabilities independently while preserving both player and time totals scored 0.391263. There is no clear evidence that the model learned distinct timing for specific players. [Winner Brier](development/timed.csv) was 0.152493 on teams and 0.154147 on maps, with gains over the incumbent in six series on each split.

After ending, run severity16.py --timed on both splits, checkadapter16.py --timed, checktimed16.py and verify16.py.

## Recover outcomes between replay visits

Run outcomes16.py to extract anonymous training and evaluation labels from the 83 development and extra replays. Record the tick of each player's elimination, the attacker slot when available, and first damage per ordered opposing pair, strictly after the forecast through the earlier of round end or five seconds. The local cache must stay out of model inputs. On linked rows the elimination flags matched all 9,612 eliminations reconstructed from health and the pair indicators matched all 20,420 recorded damage pairs, with zero disagreements. This checks event presence, not exact tick ordering or attacker identity.

## Separate event order from missing outcomes

Compare [exact replay ticks on the linked subset](development/exact.csv) with [exact ticks on all windows](development/full.csv). Both use the first-elimination mixture without the separate round-ending adjustment. During training, the second model includes the newly observed outcomes through round end or five seconds. Neither model sees a future observation at prediction time.

[Across the same 12,396 development forecasts](development/fullaudit.csv), exact ordering alone did little. Restoring missing training outcomes improved first-elimination and individual risk Brier in every series on each split. On maps the scores fell from 0.407604 to 0.391057 and from 0.054578 to 0.052565 respectively. The winner score changed from 0.154166 to 0.154192, with no clear gain on either split. Group gains are weighted contributions to the overall difference.

After outcomes16.py and race, run severity16.py with --exact and --full separately on both splits. Pass each flag separately to checkadapter16.py, then run checkfull16.py and verify16.py.

## Which teammate trades the first elimination?

[HLTV tracks trade opportunities](https://www.hltv.org/stats/players/16070/pts?csVersion=CS2) over five seconds following a teammate's death. Our diagnostic requires the first victim and the attacker to die inside the same forecast window, so the response has less time. Require a strictly later tick and a distinct teammate credited with eliminating the attacker. Of 470 such responses, 426 have at least two eligible teammates and all three participants active at forecast time.

For this retrospective test, supply the first victim and the fact that a response occurred. Estimate each possible attacker's weight from first damage probability times conditional elimination risk. Weight potential responders by their analogous scores against that attacker and sum over attackers. These scores approximate who might eliminate whom because the first damage sender need not deliver the final hit.

[On held-out maps](development/trades.csv), this method identified the responding teammate 61.4% of the time, versus 58.6% using only each teammate's overall outgoing score and 32.0% for uniform choice. Brier beat the outgoing control across all 16 series on both splits. Supplying the actual attacker raised map accuracy to 62.3%. This test cannot determine whether a trade will happen or whether it causes a win. Run trades16.py after full.

## Predict the trade before either elimination

Score all 12,396 windows without supplying the victim or the occurrence of a trade. Weight each possible first victim by their forecast probability, estimate their attacker distribution as above, and sum the estimated elimination mass against that attacker from teammates other than the victim. Compare with picking attackers uniformly or using their overall outgoing mass regardless of victim.

[Prospective trade risk](development/traderisk.csv) averaged 2.42% on maps against 4.52% observed with the usual weights. The model beat uniform attacker assignment in every series but lost to the outgoing-mass control on both splits. This approximation treats the second elimination as if the first had no influence on its probability. Run traderisk16.py after full.

## Learn the trade response directly

For each possible first victim, combine predicted attacker and teammate probabilities with a learned adjustment based on both teammates and their geometry. Normalize across potential responders and no response. Train separate winner forecasts for traded and unanswered eliminations. The model constrains the trade to benefit the victim's side. This is an assumption about the conditional forecasts, not a causal estimate.

[Across all development windows](development/tradeaudit.csv), the predicted trade rate on maps rose from 2.42% to 4.29% against 4.52% observed. Brier fell from 0.039421 to 0.038268. Using the victim-specific attacker distribution beat a separately trained model using only each attacker's overall outgoing score in 12 of 16 series on both splits. For the 426 conditional responder choices, map Brier improved over that control in every series. [Round-win Brier](development/trade.csv) was 0.152503 on teams and 0.154187 on maps. Neither interval rules out zero gain over the incumbent or the control.

After full, run severity16.py --trade on each split, checkadapter16.py --trade, checktrade16.py and verify16.py.

## Learn who receives elimination credit

Use recorded elimination credit to redistribute each victim's predicted risk among live opponents. Among 4,773 eligible eliminations with multiple candidate attackers, the credited player was among the first damage senders in 4,144 cases. The model learns a correction to the earlier first-damage approximation and uses those probabilities in the response forecast.

[Conditional on a known elimination](development/creditchoice.csv), attacker Brier improved from 0.472787 to 0.464342 on maps and from 0.468077 to 0.458993 on teams. Map accuracy was 64.3% versus 27.3% for uniform choice. [Prospective trade Brier](development/creditaudit.csv) was essentially unchanged from the previous model. [Round-win Brier](development/credit.csv) reached 0.152509 on teams and 0.154190 on maps. Neither gain over the incumbent was clear.

After trade, run severity16.py --credit with and without --maps, checkadapter16.py --credit, checktrade16.py --credit, checkcredit16.py and verify16.py.

## Which two players go out in sequence?

Given each possible first elimination, predict who goes out next in the same five-second window or whether nobody else does. Compare a model using pair geometry and mutual damage forecasts with a refit retaining both player states and side membership alone in this branch. Exclude six windows with simultaneous first losses from sequence scoring. Split credit among simultaneous second losses. The winner model constrains the second loss to hurt that player's side.

[Ordered pair Brier](development/secondaudit.csv) improved from 0.188140 to 0.187813 on maps and from 0.186813 to 0.186460 on teams. Two same-side losses remained underpredicted on maps at 4.38% against 6.19% observed. Opposite-side losses averaged 5.81% against 5.74%. [Winner Brier](development/second.csv) reached 0.152527 on teams and 0.154212 on maps, indistinguishable from the refit.

After full, run severity16.py --second on both splits, checkadapter16.py --second, checksecond16.py and verify16.py.

## Do two teammates face the same opponent?

Supply the identities of the first two eliminated players for a retrospective diagnostic. Require two distinct elimination times without ties, same-side victims and credited opponents active at the forecast. Estimate the chance of a common attacker by multiplying the two predicted attacker distributions elementwise and summing across opponents within each seed. Rotate the second distribution across live opponents or replace both with uniform probabilities.

[Across 536 eligible windows](development/common.csv), the weighted common-attacker rate was 45.75%. On maps the first-damage and severity model predicted 44.20% and scored 0.194618 Brier versus 0.274140 for uniform and 0.346432 for rotation. Both comparisons favored correct assignment in all 16 series on both splits. This shows predictive information about shared opponents when supplied both victims. It does not establish that a second loss will occur. Run common16.py after full and credit.

## Does shared exposure predict the next two losses?

Add three inputs for each candidate pair using the overlap of their estimated attacker distributions, cosine similarity, and overlap weighted by the second player's elimination risk. The control rotates the attacker distribution for the second player within the active opposing side. Both models retain geometry and mutual damage forecasts.

[On maps](development/sharedaudit.csv), the estimated probability of two losses on one side rose from 4.38% to 4.57% versus 6.19% observed, but ordered Brier worsened from 0.187813 to 0.187936. On teams it worsened from 0.186460 to 0.186753. Neither the assignment comparison nor [winner Brier](development/shared.csv) supports adopting this change.

After second, run severity16.py --shared with and without --maps, checkadapter16.py --shared, checksecond16.py --shared and verify16.py.

## Linking possession to objective progress

[HLTV's viewing guide](https://www.hltv.org/news/38480/how-to-watch-counter-strike) describes how teams leave the bomb behind and use grenades to draw rotations. A change in a player's inventory can also reflect a drop or pickup. Inventory alone cannot establish intent or where utility landed.

Run inventory16.py and checkinventory16.py on the development and extra replay lists. Each of 17 half-second snapshots uses the original round roster and checks all ten health values. Historical item counts and future objective labels are saved separately. Rebuild the local inventory_local cache if changing extraction fields or row order. The five-second targets include the endpoint and exclude the forecast tick.

Following [Fernández and colleagues' decomposition of possession value](https://pmc.ncbi.nlm.nih.gov/articles/PMC8570314/), separate the probability of a near-term event from the outcome associated with it. Restrict to preplant observations with a carrier and at least one live alternative. Using movement, relative distances, health, equipment and clock, predict a plant within five seconds. Compare a context refit with a carrier-aware model. Rescore the latter with each live attacker assigned possession in turn, holding the other inputs fixed. The rotation control chooses the next live attacker in roster order. The average control weights all live attackers equally.

A second model fits the winner from common context and plant outcome in training folds only. At evaluation, query it under both possible plant outcomes. Multiply the difference in predicted win probabilities by the real carrier's excess predicted plant probability over the average assignment. Add this adjustment to the incumbent and clip to the unit interval. Repeat using the rotated carrier as a placebo. This estimates a predictive association. A carrier can already be planting, and reassigned situations can be unrealistic.

The replay checks found a carrier in 8,507 of 10,704 preplant development observations and none after planting. Of 365 plants in the following five seconds, 360 were by the existing carrier. The item list never reported a defuse kit and only ten defuse targets occurred. We make no kit or defuse inference from this extraction.

Run plantvalue16.py, checkplantvalue16.py and carrieraudit16.py after inventory extraction. Among [8,224 eligible observations](development/plantvalue.csv), including 334 plants, carrier features reduced five-second plant Brier from 0.026015 to 0.019225 on team folds and from 0.026971 to 0.020063 on map and team folds. All 16 series improved on both splits. The plant score measures a rarer event than winning and has a different baseline.

[Across all 12,396 observations](development/carrieraudit.csv), retaining the incumbent elsewhere, winner Brier improved from 0.152640 to 0.152503 for teams and from 0.154289 to 0.154199 for maps and teams. Rotating possession worsened both. The paired series intervals for improvement were [0.000045, 0.000239] and [0.000002, 0.000183]. Calibration error fell on both splits. The gain concentrated in the 2,346 eligible observations where the carrier moved at most 20 game units in the final half second. Intervals crossed zero for faster carriers. Recognizing a plant already underway could explain the result. The map interval barely excludes zero and the search has tested many hypotheses. Keep the incumbent pending stronger evidence.

## Do defenders shift toward a teammate who loses utility?

Run distraction16.py. Find the latest single noncarrier inventory loss with the same carrier for one second on either side, at least three attackers and a defender still active at the end of that interval. Measure defender displacement toward the source relative to the carrier using their positions at the event. Compare a teammate matched on speed and distance to the source, a geometry model, and earlier movement. The earlier control uses two half-second intervals and differs in duration as well as timing.

[Of 3,269 development observations](development/distraction.csv), 103 preceded a plant within five seconds. Projected movement improved plant scores over the earlier control, but gains over geometry or a matched teammate were uncertain. Round-win Brier on unseen maps and teams was 0.205279 versus 0.199967 for the incumbent. The gain column subtracts the carrier model's Brier from each comparison score. There is no evidence here that defenders deliberately reacted to a decoy.

## Where did the carrier adjustment help?

Run planttiming16.py after plantvalue16.py. The [timing audit](development/planttiming.csv) partitions the fixed full-development winner score improvement by the subsequent plant time. Zero means no plant in five seconds. Contributions use the original full-sample weights. This is a retrospective breakdown only. Future timing never selects a forecast.

Just 71 forecasts within one second of a completed plant contributed 0.000068 of the 0.000090 map and team improvement. In these windows the weighted attacking win rate was 83.7%, compared with 69.6% forecast by the incumbent and 72.5% after adjustment. On 7,890 eligible windows without a plant in five seconds, the contribution was negative on maps and teams. The main gain looks like recognition of imminent objective progress. It provides little evidence of earlier tactical anticipation.

## Defuse kit coverage

Run kits16.py to recover the historical kit flag directly from player state. Across all 83 development and extra replays the extractor verifies frame health, overlapping windows, side and survival. In the 12,396 scored windows there were 19,411 active defender kit observations and 8,256 windows with a kit. This separate cache leaves earlier inventory experiments unchanged.

## Can the model anticipate a plant five to ten seconds ahead?

Use Chimera 15 eventclock15.py's per-demo clock tables for labels only. Check the first five seconds against every independently extracted inventory target. The new target is a plant strictly after five seconds and at or before ten seconds. Earlier plants and rounds ending without a plant count as negatives. No later snapshot is required. Of the same 8,224 eligible windows, 326 were positive.

[Correct assignment](development/laterplant.csv) beat rotating the carrier on both splits, but supplied little additional information over a context refit. With maps and teams excluded, five-to-ten-second plant Brier was 0.039060 with carrier identity, 0.038897 with context alone and 0.040262 with rotation. Winner Brier changed by only 0.000005 against the incumbent.

[The movement test](development/escort.csv) compares the carrier's displacement two to one seconds ago with each other active player's displacement in the final second. Weight alignment, motion toward the carrier and relative closing motion by distance at the shared boundary. Pool separately for each side. [Reverse the two intervals](development/reverseescort.csv) while preserving the boundary. Both models see the original features. [Paired scores](development/escortcheck.csv) show no reliable ordering advantage on held-out maps and teams. Across the 3,801 observations with all ten active, adding these features slightly worsened winner Brier on both splits. These results do not establish who responded to whom.

Run plantvalue16.py then checkplantvalue16.py with matching flags for each case. Use --later alone, --later --escort, and --later --escort --reverse. Finish with checkescort16.py.

## Can the winner network use inventory directly?

Run equipment16.py with and without --maps, checkadapter16.py --equipment and verify16.py. Append item counts and changes for the latest five frames. Compare refits with inventory rotated among active teammates, C4 alone rotated, C4 removed and all additions zeroed. The original inventory kit channel is always zero in this test.

[Winner Brier](development/equipment.csv) was 0.152648 on teams and 0.154367 on maps and teams. Both trailed the incumbent. On the 8,224 eligible carrier windows, correctly assigning C4 improved Brier by approximately 0.000016 versus rotating C4 on each split. Both paired intervals included zero. Feeding item histories directly did not recover the gain from explicitly forecasting imminent plants.

## What does the bomb zone field capture?

Run zones16.py for the aligned player flag. All 391 positive player flags at the scored forecast ticks belonged to the bomb carrier. Of 365 observations before a plant in five seconds, 297 had a flagged carrier. Treat this field as a carrier signal. It cannot locate all ten players relative to a site.

## Does the winner improvement survive outside the objective zone?

Run zoneaudit16.py after plantvalue16.py and zones16.py. The original carrier adjustment never saw the zone flag. [Rescoring the frozen forecasts](development/zoneaudit.csv) on maps and teams shows a 0.004689 winner Brier improvement among the 350 eligible flagged windows, with a paired series interval of [0.001964, 0.007469]. In the other 7,874, the change was −0.000016 with an interval spanning zero. Five-second plant forecasts improved there by 0.003357 against context alone, despite only 58 positives. Team folds show the same pattern. The distinction between recognizing objective progress and anticipating a winning play matters here. These are exploratory subsets.

## Who follows a flash?

Run flashlinks16.py then followflash16.py. Infer a directed link when a unique flash detonation coincides with a change from zero to positive flash duration. Apply the same rule to all replays. This can miss overlapping effects. Use the last two seconds of links. Require one opposing source for a recipient, both still active, and another active teammate of the source. Score the first opposing player active at forecast time to damage that recipient within the next two seconds. Split ties and include no qualifying hit as a separate outcome. All models see candidate geometry, prior damage, flash status and age. The assignment model adds thrower identity within the roster, spacing and movement alignment. The control substitutes another teammate matched on distance and facing toward the recipient.

[Among 1,276 exposures across 799 windows](development/followflash.csv), 179 had qualifying damage. On maps and teams the 11-outcome Brier was 0.246932 with thrower assignment, 0.246618 with context and 0.247043 with substitution. The gain column compares each row against actual assignment. Both intervals include zero. The model predicted 14.47% follow-up versus 16.46% weighted observed. We cannot infer deliberate coordination from these proxies.

## Does the specific kit holder matter?

Run kitvalue16.py with and without --maps, checkadapter16.py --kitvalue and verify16.py. Holding all other equipment aligned, rotate only kit histories among active teammates or remove them. Removing kits reproduced the earlier equipment predictions exactly for every seed on both splits. [Correct kit assignment](development/kitvalue.csv) scored 0.152642 for teams and 0.154383 for maps and teams. Neither beat the incumbent or the rotation control. This broad sample may dilute effects in late rounds.

## Does motion around the carrier add to objective progress?

Run ring16.py with and without --maps, checkadapter16.py --ring and verify16.py. Keep carrier identity and zone status fixed. Add each other active player's proximity, facing, motion toward the carrier and alignment with the carrier's previous half-second movement. Rotate those added channels among active noncarriers within each side and frame, or remove them entirely.

[On held-out maps and teams](development/ring.csv), the four carrier and zone channels alone scored 0.154190. Adding relative motion worsened this to 0.154268 and rotating it scored 0.154213. The comparison to removing relative motion favored removal in 13 of 16 series. Team folds also favored removal in aggregate, with an interval crossing zero. Neither split established an improvement of the simpler model over the incumbent.

## Is a zone correction alone sufficient?

Run zoneodds16.py. Fit a logistic regression within each training fold on eligible preplant windows. Include clock, team resources, movement and spacing summaries, with or without the carrier's personal features. Standardize that context but keep the binary zone flag unscaled. Transfer just its coefficient as a log odds increment to the incumbent when a carrier is flagged with a live alternative. This assumes the incumbent has not already priced in the zone association.

[Using team context](development/zoneodds.csv) reduced winner Brier from 0.135736 to 0.123548 on the 350 flagged windows with maps and teams excluded. The full-development score moved from 0.154289 to 0.154053, with a paired gain interval of [−0.000118, 0.000578]. The flagged subset reweights rounds and series, so its interval need not agree with the full sample. Including personal carrier features yielded a similar 0.154074. Keep the incumbent. A zone flag explains much of the apparent improvement without requiring a model of reactions.

## After a plant, does it matter who responds to a moving defender?

Run converge16.py with and without --maps, checkadapter16.py --converge and verify16.py. Include elapsed time, proximity to the recorded plant position, approach speed and kit status. After one second, identify the active defender with the largest proximity-weighted approach in the preceding half second. Use this as a reference even if all defenders are moving away. The event model includes the reference indicator and previous approach speed. Add the other players' movement and facing toward that defender's previous location, plus their changes in approach. Rotate these additions among other active players on each side within each frame.

[Across 1,692 postplant observations](development/converge.csv), event features lowered winner Brier from 0.081068 to 0.080853 for teams and from 0.082468 to 0.082197 for maps and teams. The paired gain intervals excluded zero on both splits. Adding the response terms scored 0.080935 and 0.082264. Neither the comparison with rotation nor removing the response terms supports a specific interaction effect. The earlier Chimera 15 clock gate scores five future outcomes, a different target.

## Combining preplant and postplant forecasts

Run phaseblend16.py after zoneodds16.py and checkadapter16.py --converge. Switch to the postplant model only once the replay reports a plant. Keep the original full-development weights and check that the two phase contributions add to the overall gain. Leave-one-series summaries remove a series from the evaluation without refitting.

[Combining the carrier-based plant adjustment and postplant event model](development/phaseblend.csv) scored 0.152481 versus 0.152640 on teams and 0.154172 versus 0.154289 on maps and teams. The latter improved in 12 of 16 series with a paired gain interval of [0.000028, 0.000208]. The zone coefficient plus postplant event model scored a lower 0.154026 but its interval included zero. The postplant contribution alone was only 0.000027. Both combinations reuse development results to choose components. Treat these as candidates for further work, with confirmation still closed.

## Does moving away mean something different for the player carrying expensive equipment?

[HLTV's analysis of saving](https://www.hltv.org/news/35622/saving-how-bad-is-it) describes differences across roles. [Research on team economic decisions](https://arxiv.org/abs/2109.12990) considers the longer match horizon. Here we score the current round only. A player moving away may be repositioning, and the replay does not establish intent.

Run withdraw16.py with and without --maps, checkadapter16.py --withdraw, verify16.py and retreatcheck16.py. Retain the convergence event inputs. Two seconds after planting, include each active defender's radial movement, number of outward steps as a fraction of four, recent movement relative to teammates in the preceding second, and interactions of net retreat with equipment value and AWP possession. Compare removing those equipment interactions and rotating their equipment inputs among active defenders.

[Postplant winner Brier](development/withdraw.csv) on unseen maps and teams was 0.082159 versus 0.082169 with reassignment. This small difference did not transfer to the team split. [Compared with the earlier event model](development/retreatcheck.csv), the gain was 0.000038 on maps and teams and 0.000003 on teams. Both intervals crossed zero. Restricting to the 1,147 observations with multiple active defenders gave a similar result. The aggregate improvement over the incumbent provides little evidence for interpreting the equipment interaction.

## Can the interpreter consistently identify an influential defender?

Run withdrawshap16.py with and without --maps, then checkwithdrawshap16.py and slottrust16.py. For an individual replay view, pass --row with a zero-based postplant development row to slottrust16.py. Only aggregates are published.

Train the pooling network with three new seeds and evaluate every subset of five defenders' withdrawal features at fixed weights. Each masked group sets the seven added channels for that slot to zero across five frames. Its original history, objective context and references to it in other players' features remain visible. Exact Shapley contributions sum to the change in predicted T win probability between all groups masked and all restored. The interpreter checks this for every row and seed, and verifies that absent groups receive zero. As discussed by [Janzing and colleagues](https://proceedings.mlr.press/v108/janzing20a), the choice of what to remove matters for interpretation. These measurements describe sensitivity to features, without identifying a causal action effect.

[Across all postplant windows](development/withdrawshap.csv), the mean sum of absolute contributions on maps and teams was 0.291 percentage points. All seeds agreed on the sign for 92.5% of that magnitude. The most influential slot matched across seeds and the ensemble in 68.3% of weighted windows with a nonnegligible attribution. The change in pool Brier from restoring all withdrawal features was 0.000233 with an interval spanning zero. These scores apply to the pooling network alone.

[Restrict to multiple eligible defenders](development/slottrust.csv) with nonzero input groups and no ties for the largest absolute contribution in any seed. The three seeds selected the same top defender in 54.9% of weighted windows on maps and teams, versus 18.0% if each selected uniformly and independently among eligible slots. On teams the figures were 54.7% and 18.0%. The uniform comparison does not account for differences in movement magnitude. Even when the first seed gave its top defender at least 0.1 percentage points of absolute contribution, agreement reached only 56.2% on maps and teams. Show uncertainty when naming a player.

## Do the withdrawal gains survive new seeds?

Run repeatpost16.py with and without --maps and then checkrepeatpost16.py. Compare the pooling network alone across seeds 14, 114 and 214, a new set of 314, 414 and 514, and all six together. The first three controls come from withdraw16.py and converge16.py. The new full predictions differed from the independent fixed-weight evaluation by up to 0.000157 on teams and 0.000141 on maps and teams across different inference batches. Interpret small forecast changes cautiously.

[On maps and teams](development/repeatpost.csv), the new full model scored 0.079468 versus 0.080374 without the postplant features. Correct equipment assignment gained 0.000031 over reassignment, with a series interval of [0.000011, 0.000052]. On team folds the corresponding gain was 0.000006 with an interval crossing zero. Neither split showed a clear improvement over the simpler objective model or the incumbent ensemble. The extra seeds test training stability on the same development series. They add no independent matches.

## Which of ten sequences does the model use in a quiet round?

Run tenmask16.py with and without --maps, checktenmask16.py and tenrank16.py. Pass --row to checktenmask16.py for a local explanation of an eligible development row. Evaluate the first quiet observation in each of 571 rounds. Repeat each hidden slot's last feature vector over all five frames, retaining its current state and trailing summaries. Other slots still contain relational information. This tests dependence on explicit sequence inputs. It does not simulate how the game would change if a player stood still.

Evaluate all 1,024 subsets for each seed. Use fixed batches of 512 and the highest matrix precision at evaluation because varying batch sizes moved some predictions by more than 0.00002. Independently check the empty, alternating and full subsets within 0.000003. Full predictions differed from the original pool averages by at most 0.000160. Compute exact Shapley contributions and the weighted second difference for every pair, averaging uniformly across sizes of the remaining subset. Pair interactions are unsigned when ranking and have no temporal direction.

[With maps and teams excluded](development/tenmask.csv), all three seeds agreed on the largest absolute contribution for 12.2% of observations and the strongest pair for 4.0%, weighted by series. Restoring all histories changed Brier from 0.223336 to 0.223621. Team folds went from 0.226940 to 0.226766. Both intervals include zero.

[Select with one seed, score with the other two](development/tenrank.csv). Match a different player or pair on side composition and closest total travel over two seconds. Pairs may share a member. On maps and teams, masking the selected player shifted the other models' average forecast by 0.251 percentage points in absolute value versus 0.115 for the match. Absolute pair interactions with all other histories present were 0.0204 versus 0.0096 percentage points. Both differences favored the selected histories in all 16 series. However, removing selected histories did not reliably increase Brier more than removing matched ones. This supports reproducible forecast sensitivity, with no evidence that the most influential player made a better or worse play.

## Training on partial histories

Run tenmask16.py with --drop on both splits, checktenmask16.py --drop, tenrank16.py --drop and dropcompare16.py. During training independently replace each slot's sequence with its final snapshot repeated with probability 0.25. Use a separate random stream to preserve minibatch order and network dropout. At scoring, compare ordinary and augmented fits with all histories intact.

[Winner Brier](development/dropcompare.csv) improved by 0.000044 on teams and worsened by 0.000064 on maps and teams versus standard training. Both intervals include zero. [Top player agreement](development/tendrop.csv) on maps and teams reached 12.6% versus 12.2% before. [The travel-matched audit](development/droprank.csv) again found larger forecast shifts when removing the selected player, without a reliable increase in prediction error. This intervention did little to improve consistency.

## Can one player's prior motion predict another's next displacement?

[Conditional trajectory modeling in sports](https://openaccess.thecvf.com/content_CVPR_2019/papers/Yeh_Diverse_Generation_for_Multi-Agent_Sports_Games_CVPR_2019_paper.pdf) motivates testing whether a particular source improves a player's motion forecast. Run checkdraft16.py. Fit shared ridge regressions on development training windows with all ten active through the response interval. Predict each player's final half-second displacement in local coordinates from the preceding two displacements, posture and geometry to the nearest teammate and opponent. Add proximity-weighted prior velocity from these sources, or use the second-nearest players' velocity with the original geometry fixed. A perturbation test verifies that changing the final frame cannot change predictors. Eligibility conditions on survival, so this is a retrospective test.

[On 571 first quiet visits](development/draftmotion.csv), average 3D error on maps and teams was 29.750 game units with context, 29.763 with nearest velocities and 29.761 with substituted velocities. Neither split supported the nearest-source hypothesis in this linear model.

## Does motion toward a specific neighbor transfer to round forecasts?

Run draft16.py with and without --maps, checkadapter16.py --draft and verify16.py. Over five half-second steps compare alignment with the nearest teammate's and opponent's prior motion against substituting the second nearest's velocity with geometry fixed, or removing the velocity products. [Map and team winner Brier](development/draft.csv) was 0.154294 versus 0.154289 for the incumbent. Neither split supported an advantage for nearest assignment over the context refit.

## Do players turn toward the opponent who damaged a teammate?

Run cuecheck16.py and cuestrict16.py. For a new damage link between two active players, select the other live teammates of each endpoint who survive the next half second and have no direct damage link with the focal opponent during the cue interval. Compare the change in facing cosine toward that opponent versus a live alternative frozen at the cue. Minimize the sum of the absolute initial cosine gap and 0.4 times the absolute log distance ratio after adding 100 units to distances. Require gaps at most 0.2 and 0.5 respectively. Average within each replay window, then balance rounds and series. A new link means the preceding half-second bin had no damage in that direction. The pre interval ends at the cue sample and may include the hit.

[After a teammate took damage](development/cuecheck.csv), the mean contrast rose from −0.00296 in the preceding half second to 0.00886 in the following half second. The change was 0.01182 with a series interval of [0.00410, 0.01970]. When a teammate dealt damage instead, the interval crossed zero.

[The stricter audit](development/cuestrict.csv) labels a teammate dealing damage as role 0 and receiving damage as role 1. Requiring gaps at most 0.1 and 0.25 and an absolute prior turn contrast below 0.03 reduced the latter effect to 0.00064 [−0.00266, 0.00420]. Excluding direct damage with either comparison opponent in the response interval alone retained the association. This secondary exclusion uses subsequent information and serves only as a diagnostic. The initial estimate is sensitive to matching. These measurements cannot establish a response to a teammate's communication.

## What follows the measured turn?

Run cuefuture16.py with no arguments, with --cut and with --cut --sender. Regularized logistic regressions forecast whether a responder damages the focal opponent during the next second and whether the responder's team wins. The context includes both candidates' initial geometry and health at the end of the response, current resources, health totals, timing, direct exchanges, total movement and turn size. Add the responder's new alignment and movement toward the opponent's original position, or toward the matched alternative. Score equally within each eligible window, then balance rounds and series.

[Among 6,229 measured responses](development/cuefuture.csv) to teammate damage, 114 preceded a hit by that responder. On maps and teams the hit Brier fell from 0.015608 to 0.014826, but the gain over matching was uncertain. Winner Brier worsened from 0.216130 to 0.217240. This retrospective sample requires a later replay observation. [At actual forecast cuts](development/cuecut.csv), event labels cover even rounds ending before another observation. Only 16 of 870 responses preceded a hit. The apparent hit improvement no longer excluded zero, and winner forecasts worsened. [Following a teammate dealing damage](development/cuesendercut.csv) yielded just 15 hits in 819 responses. These samples cannot resolve small effects.

## Which opponent spotted the player?

Run spots16.py to recover the historical CCSPlayerPawn.m_bSpottedByMask lists, retaining only live opposing endpoints and checking health and overlap. Each record is a game flag. A missing flag does not imply lack of information and a positive flag cannot establish attention. Run cuecheck16.py and cuestrict16.py with --spot to repeat the facing audit on the 35 development replays. [After a teammate newly spotted an opponent](development/spotcheck.csv), the change in relative facing was 0.00855 with an interval crossing zero. [Tighter matches](development/spotstrict.csv) reduced this to 0.00208. Roles 0 and 1 now indicate the teammate spotting and being spotted respectively.

Run spotodds16.py after the full model. Evaluate its distribution of first damage source within five seconds for a target, including no damage. In 370 windows, 584 targets had a single spotter with at least one other possible attacker. [On maps and teams](development/spotodds.csv), doubling only the spotter's odds relative to no damage reduced multiclass Brier from 0.654592 to 0.589678. Rotating the spotter scored 0.656373. Doubling all potential attackers' odds for the same target scored 0.586082. Much of the signal concerns whether the target takes any damage.

## Does that information reach the round forecast?

Run spotpath16.py, spotblend16.py and checkspotblend16.py. For each seed, double the odds of damage for spotted players, double the relative weight of each spotter conditional on damage, or do both. Preserve total damage probability for the assignment-only test. Recompute elimination probabilities from the original conditional severity estimates. Adjust each player's first-elimination odds against no elimination by the change in their marginal elimination odds. Hold the winner predictions for the possible first eliminations fixed. Transfer the mean change in winner probability to the incumbent or phase combination and clip to the unit interval. The multiplier is an exploratory assumption. An independent implementation reconstructs the shifts in log odds and verifies all 12 aggregate scores.

[On the 393 affected windows](development/spotpath.csv), both changes together reduced map and team first-damage Brier from 0.648191 to 0.580881 and elimination Brier from 0.251374 to 0.228093. Adding spotter identity after exposure reduced elimination Brier by 0.000553 but added only 0.000002 in full-sample winner Brier, with an interval spanning zero for the winner.

[Combining both adjustments with the phase forecasts](development/spotblend.csv) scored 0.152408 on teams and 0.154088 on maps and teams, against 0.152640 and 0.154289. Respectively 13 and 15 of 16 series improved. The latter gain interval was [0.000089, 0.000316]. The exposure-only phase combination scored 0.154090. The development search reuses the same rounds, so these intervals do not correct for selection. This is a modest candidate gain with independent confirmation still closed.

## Direction and response checks for spotting

Run checkspots16.py. [All 83 replay extractions](development/spots.csv) matched the sampled health histories and overlapping frames. The combined array matched the development-only cache. All 8,011 development onsets coincided with a target-level spotted flag. These counts include overlapping histories. At 2,280 unilateral onsets, the average facing cosine of the listed source toward the target was 0.979 versus 0.556 in reverse. This supports the interpretation of link direction.

Run cuefuture16.py --spot --cut, then add --sender. [When an opponent newly spotted a teammate](development/spotcut.csv), adding the responder's orientation and movement lowered winner Brier from 0.199997 to 0.197248 on teams and 0.209745 to 0.207785 on maps and teams. These are small logistic models on 220 selected windows. Both intervals against a matched alternative included zero. [When the teammate spotted an opponent](development/spotsendercut.csv), the gain did not transfer to maps and teams. The two samples contain only 17 and 19 follow-up hits respectively.

## Learn the adjustment for exposure and reciprocal spotting

Run spotfit16.py and checkspotfit16.py after the phase and spotting comparisons. On each training fold, fit a logistic model for elimination within five seconds among currently active players. Standardize resources, clock, team counts, geometry, movement, recent damage and route context. Leave binary spotting indicators unscaled. Transfer only their fitted odds multipliers to the first-elimination distribution, renormalize including no elimination and add the change in expected T win probability to the existing phase forecast. This assumes the marginal elimination odds adjustment transfers to first elimination. The shared exposure signal acts directly on elimination odds here, unlike the earlier doubling of damage odds.

[Across map and team folds](development/spotcoeff.csv), the median odds multipliers were 2.38 for exposure without reciprocal spotting and 1.47 for exposure with at least one reciprocal link. These are conditional predictive associations. The direction model uses those two flags. The timing model uses exposure, reciprocity, exposure half a second earlier while still exposed, and multiple current spotters. The flag model uses the general spotted indicator, which covers more windows than live opposing links.

[The timing model](development/spotfit.csv) scored 0.152303 on teams and 0.153981 on maps and teams against 0.152640 and 0.154289. The paired gain intervals were [0.000179, 0.000506] and [0.000145, 0.000481], with 14 and 15 series improved respectively. Compared with the phase model the gains were 0.000177 and 0.000191. Relative to the simpler direction model, gains of 0.000006 and 0.000007 were uncertain.

Of 681 live exposed player observations, 506 spotted some opponent in return and 502 spotted at least one of their own spotters. The two definitions differ in just four evaluation windows. Refitting can nevertheless change predictions elsewhere. These data cannot reliably distinguish exact opponent reciprocity from the exposed player's general engagement. All comparisons remain exploratory.

## Do the measured turns help the winner network?

Run cueaim16.py with and without --maps, then repeat with --spot. Run checkadapter16.py --cueaim, checkadapter16.py --spotaim and verify16.py. At each of five frames select the nearest teammate who had a new directed link with a single opponent one half second earlier, separately for sending and receiving links. Keep cases with another active opponent. Compare the responder's movement and change in facing toward the linked opponent against rotating the opponent or removing the response measurements.

[Damage onsets](development/cueaim.csv) scored 0.152628 on teams and 0.154269 on maps and teams. [Spotting onsets](development/spotaim.csv) scored 0.152658 and 0.154261. Neither provided a reliable improvement over removing the response or rotating the opponent.

## How long does exposure remain informative?

Run spotfit16.py --history and checkspotfit16.py --history. Start with the timing model. Add a general spotted flag without a current live link, a live link lost since the preceding frame, or a link last present one to two seconds earlier. The latter two require no current link. The combined model adds all three channels in this order. The rotation refit moves only these additional channels among active teammates without current links.

[The fitted elimination odds](development/pastcoeff.csv) were higher after recent exposure. However, [transferring the combined adjustment](development/spotpast.csv) to the winner forecast changed map and team Brier from 0.153981 to 0.154012. Reassigning the extra history scored 0.153975. Neither comparison supported extending the active-link correction. The simpler timing model reproduced its earlier forecasts exactly in both refits.

## Which teammate will damage the spotter?

For each active spotting link A → B, consider live teammates of B other than B. Only 62 exposed player observations across 38 development windows have a teammate also spotting A. Facing A can be measured even when the replay lacks that shared flag. Facing uses 3D position and view angles, with no check for walls or smoke. A player may have been engaging A already.

Run helpforecast16.py for [response probabilities](development/helpforecast.csv). Require at least two possible helpers. Each link and eligible helper gets equal weight, including nonresponses. A helper may appear multiple times in the same frame when A spots several players. Fit logistic models separately on training folds for damage to A within one, two or five seconds. Context includes distance to A, spotting in each direction between A and the helper, helper health and equipment value, and candidate count. Add angular alignment exp(30 × (cosine − 1)) now or now and half a second earlier. Rotate both samples together among eligible helpers of the same exposed player while keeping context fixed.

Of 1,646 opportunities, 73 registered damage within one second. Current alignment reduced Brier from 0.035089 to 0.031315 excluding teams and from 0.035127 to 0.031372 excluding maps and teams. Both improved in 14 of 16 series. In the latter split rotated history scored 0.035200, actual history 0.031393. Current alignment increased AUC from 0.840 to 0.945 but decile ECE rose from 0.0087 to 0.0138. This is exploratory after testing both distance-weighted and pure angular alignment. Overlap limits effective sample size.

Run checkspothelp16.py for a separate [conditional ranking](development/helpchoice.csv). Require a different live opponent for rotation and a unique earliest teammate hit within the horizon. At one second, distance-weighted alignment ranked that teammate first for 42/54 links across 47 windows, versus 28 for nearest and 11 for alignment to the rotated opponent. Without shared spotting the counts were 28, 19 and 6 across 34 links. This ranking conditions on a future hit and cannot measure whether a response will occur.

Run spotfit16.py --spothelp and checkspotfit16.py --spothelp for [round forecasts](development/spothelp.csv) and [odds](development/helpcoeff.csv). Extend timing with any shared spotting, maximum alignment weighted by exp(−distance / 1800), and maximum positive change in that weighted alignment over half a second. Pool over teammates and current spotters. The control cycles spotters among live opponents, retaining a sole opponent. Combined map and team Brier was 0.153980 versus 0.153981 timing and 0.153980 rotated. The series interval against rotation includes zero on both splits. Predicting a teammate hit does not establish an intentional reaction, a causal advantage or a reliable winner gain.

## Does learning exposure inside the winner model help?

Run exposure16.py with and without --maps, checkadapter16.py --exposure and verify16.py. For each of five half-second frames, the model receives seven indicators for current spotting status and seven channels for persistence, onset and recent history. Controls rotate all channels among live teammates at each frame, retain only the seven current indicators at each frame, or remove all channels.

[Development Brier](development/exposure.csv) improved from 0.152640 to 0.152604 excluding teams and from 0.154289 to 0.154250 excluding maps and teams. Both series intervals include zero. On maps and teams the full version beat rotation in only eight of 16 series and keeping only current indicators scored 0.154258. The earlier timing adjustment to elimination odds remains stronger.

The next test, focus16.py, extends the alignment analysis to every live cross-team pair. It combines outgoing and incoming alignment with teammates facing the same opponent and opponents facing another teammate. The control cycles outgoing alignment and teammate coverage together across living opponents while keeping incoming alignment and six marginal summaries fixed. A second control retains only those summaries. These geometric scores do not measure visibility.

[Focus results](development/focus.csv) improved team Brier from 0.152640 to 0.152567 but worsened map and team Brier from 0.154289 to 0.154329. Neither comparison against rotated opponents was decisive. Run checkadapter16.py --focus and verify16.py after both training runs.

## Does the next damage event depend on the exact pair?

Run firstrike16.py then checkfirstrike16.py. A softmax competes over 50 directed opposing pairs plus no hit. Count only pairs alive at the forecast, excluding effects credited to already eliminated players. Use the first positive health damage within 64 ticks, splitting simultaneous first hits equally. Context includes distance, bilateral spotting, health, equipment and objective status. Direct adds both angular alignments now and half a second earlier, current reciprocity and distance-weighted alignment. Rotation reassigns both endpoints within live teams for angle features only. Social adds other players facing each endpoint. Each model is fitted on training folds. Pair Brier sums squared errors over 51 classes. Pair ECE and AUC assess whether any hit occurs.

[Development results](development/firstrike.csv) show map and team pair Brier falling from 0.241191 to 0.210674 with direct alignment, improving all 16 series. Rotation scored 0.240786. Social did not improve on direct. A stricter control replaces each side's joint prediction by the product of its attacker and victim marginals divided by that side's event mass. This preserves every player's predicted involvement and no-hit probability. Direct beat this control by 0.000627 in 14 of 16 series (series bootstrap interval 0.000345 to 0.000991). The exact pairing carries a small additional signal.

For an exploratory winner adjustment, multiply the direct-minus-context probability change for each pair by the training share of first-hit victims eliminated within five seconds and the existing conditional winner difference between that victim falling first and no elimination. Add the sum to the timing forecast. Map and team winner Brier went from 0.153981 to 0.153990. This heuristic ignores attacker identity once victim risk is known. The verifier checks that replacing joint predictions by the product control leaves winner estimates identical. Testing whether the particular pairing matters for winning requires an attacker-dependent outcome model. All results are predictive development estimates.

## From a predicted hit to the first elimination

Run convert16.py then checkconvert16.py after firstrike16.py. For each possible first hit within one second, estimate whether the victim or attacker is the unique first elimination at or after that hit within five seconds of the forecast. All remaining outcomes form a third category. A different player can cause the elimination. Training uses realized first hits, sharing weight across simultaneous hits. Evaluation of conditional conversion uses 1,561 hit windows. Winner predictions cover all 12,396 windows and integrate over forecast pairs without using realized hits.

[The conditional model](development/convert.csv) improved map and team three-class Brier from 0.491311 with context to 0.457976 with bilateral alignment and 0.454720 with added teammate coverage. Cycling coverage across live endpoints while retaining direct features scored 0.459090. The interval comparing correct and cycled coverage includes zero.

For each possible hit, weight the existing winner differences for each endpoint falling first versus no elimination by its conditional conversion probability. The joint adjustment sums these values against the change from context to direct hit probabilities. The product version replaces direct hit probabilities with independent pairings preserving both endpoint marginals. The narrower adjustment named social_only adds just the joint minus product contribution to the timing forecast, clipping final probabilities to the unit interval.

On teams this narrower adjustment reduced winner Brier from 0.152303 to 0.152274 and on maps and teams from 0.153981 to 0.153954. Both improved 12 of 16 series. The latter gain had a series bootstrap interval of 0.000005 to 0.000051. [Omitting each map or series from scoring](development/convertcheck.csv) retained a positive gain throughout. Mean absolute probability movement was only 0.028 percentage points on maps and teams, maximum 2.24 points. Direct alignment alone scored 0.153956. These results suggest a small pairing signal. They do not establish a separate benefit from teammate coverage or a causal effect. The larger social_joint adjustment scored 0.153947 but its interval against timing includes zero. All comparisons are exploratory after repeated development tests.

## Explaining the pairing adjustment

Rerun convert16.py to cache conditional forecasts locally. Run explainpair16.py with --window 42 or another zero-based development row. Slots 0–4 are T and 5–9 are CT. The interpreter lists the five largest absolute contributions, joint and independent first-hit probabilities, remaining contribution and clipping. It explains the pairing adjustment to T win probability. It does not explain the entire forecast or assign responsibility.

For each attacking side, subtract the attacker and victim averages from each pair value and add the overall average back, weighting by the independent marginals. Multiply this interaction by the difference between joint and independent pair probabilities. The sum is unchanged because the marginals match. Without centering, adding an attacker-only term can change the leading pair despite leaving the forecast unchanged. Checks cover arbitrary additive offsets, reversed slot ordering of both matrices, and reconstruction on both splits. Of 300 windows moving over 0.2 percentage points on both splits, 291 had the same largest absolute contribution. The splits share data.

[Concentration audit](development/explainpair.csv) shows 330 windows accounted for 97% of the map and team gain. Excluding the 16 windows moving more than one percentage point left a gain of 0.000014 with a series interval spanning zero. Thresholds were examined after seeing the results.

## Trade opportunities

Run tradeclock16.py for [descriptive counts](development/tradeclock.csv). Require a unique first death within three seconds, a live opposing killer and a remaining teammate. Count a trade if another teammate alive just before the trade tick eliminates that killer within two seconds. Round end closes the opportunity. Of 2,003 eligible windows, 161 had a trade within one second and 280 within two. At equal numbers alive at the forecast, the victim's side won 46 of 107 windows with a two-second trade versus 165 of 651 without one. These groups use future events and include repeated rounds. They cannot establish the effect of trading.

[HLTV analysis of trading](https://www.hltv.org/news/35389/how-trading-stats-can-show-a-teams-structure-and-why-heroic-stand-out) motivates distinguishing a teammate eliminating the opponent before the victim dies from retaliation afterward. Test both alongside nonresponses and direct recovery by the victim.

## Predicting how an encounter resolves

Run rescue16.py after firstrike16.py and convert16.py. For each candidate first hit A → B within one second, classify the unique first death at or after that hit through second three. Distinguish A killing B with or without a trade within two more seconds, B killing A, a live teammate of B killing A, and all remaining cases. Intervention describes a sequence and does not establish that B was saved. A separate count of 1,506 unique first hits found 704 untraded kills, 110 trades, 172 direct reversals, 23 interventions and 497 other outcomes. Simultaneous hits share weight for model fitting and scoring. For victims without a living teammate, trade and intervention probabilities are masked and the remaining classes renormalized.

[Five-class Brier](development/rescue.csv) conditional on the actual first pair over 1,561 hit windows improved from 0.571338 to 0.566380 on maps and teams with teammate alignment added to direct alignment and roster counts. Cycling teammate coverage across live endpoints scored 0.573669. The correct assignment beat cycling in 13 of 16 series on each split. Including live counts and a lone victim indicator reduced the estimated gain over direct features by nearly half. Evidence for the rare intervention category alone is weak.

For forecasts before contact, mix over predicted pairs and put no hit in the residual class. The map and team Brier difference across all windows shrank to 0.139237 versus 0.139207 with a series interval crossing zero. For winner transfer, use the joint minus independent pair correction. Approximate a trade by adding the conditional impact of losing the attacker to the impact of losing the victim. This ignores how the second elimination changes the state. Winner Brier was 0.153955 versus the previous 0.153954. Keep the previous pairing adjustment.

## Does the angle between two opponents matter?

Run turnrace16.py. When A spots B, predict whether another teammate C of B damages A before receiving damage from A within two seconds. Ties and no response count as negatives. Among 1,646 eligible helper observations with at least two candidates there were 101 positives. [Map and team Brier](development/turnrace.csv) improved from 0.051990 to 0.046782 with bilateral alignment and additional spotter context. Adding the 3D angle between B and C from A scored 0.046826 and cycling that angle among eligible helpers scored 0.046821. This test found no extra benefit from static angular separation.

## Testing attention diversion

[Fernández and Bornn](https://www.lukebornn.com/papers/fernandez_ssac_2018.pdf) distinguish occupying space from creating space for others in soccer. We tested an analogous sequence in CS2. During one half-second interval a teammate moves laterally, then an opponent turns toward that teammate and away from the candidate hitter. View angles alone cannot establish visibility or intent. Of 1,506 unique first hits, 1,251 lacked an active spotting link in either direction at the forecast. The eventual victim already spotted another opponent in just 34 cases.

Run draw16.py and drawparts16.py then checkdraw16.py after convert16.py. Use the midpoint geometry for both headings when measuring turns, and project each earlier displacement perpendicular to its bearing. Take the largest product of lateral motion and turn toward a live teammate. Interact it with the turn away from the candidate hitter and the current alignment of the hitter. Compare cycling displacement vectors among the other live teammates and swapping the order of turn and motion. Half-second sampling cannot resolve faster sequences. The unlinked score keeps all windows and pools linked outcomes and no damage into one residual class.

[First-hit Brier](development/draw.csv) improved from 0.210674 to 0.204855 on held-out maps and teams, but the richer state alone scored 0.204880. Cycling movement scored 0.204865. No reliable motion assignment gain emerged. The pairing adjustment to winner Brier scored 0.153957 versus 0.153954 using the earlier direct model.

Run divert16.py for the smaller [active spotting test](development/divert.csv). Of 1,646 helper opportunities, 73 resulted in damage to the spotter within one second. Holding current bearings fixed, adding turn and earlier movement worsened map and team Brier from 0.031613 to 0.032252. Reassigning prior movement scored 0.031769.

Removing recent directed damage from the state control worsened first-hit Brier to 0.207571 and removing player speeds worsened it to 0.206936. Removing the four teammate alignment channels actually improved it to 0.204665. These are separate refits and their changes need not add up.

## When does a player hit back?

Run replyclock16.py. Among windows with one unique directed damage pair in the latest occupied half-second bin, require both players alive and at least one alternative opponent. When the hit was in the final half-second, the recipient damaged the same opponent during the next second in [75 of 391 windows](development/replyclock.csv), versus 15 with damage to any other opponent. Two windows counted in both groups. For hits in the preceding half-second the counts were 10 and 10 out of 168. These observations include ongoing fights and cannot distinguish an intentional response from continued contact.

Run renew16.py and checkrenew16.py. The previous drawparts model without the four teammate alignment channels provides the baseline. The clock features encode the latest two half-second bins of directed contact, repeated bins within two seconds, and latest contact interacting with view alignment. The movement features include previous displacement magnitude, slowing, reversal, low displacement and interactions between slowing and view alignment. They cannot measure exact stopping time. Rotate only these additional motion channels among live teammates, or reverse the order of four contact bins before extracting the clock features.

Among 1,506 unique first hits within the following second, 1,148 involved pairs without damage in either direction in the preceding two seconds, 212 repeated the same direction, 79 reversed it and 67 followed damage in both directions. Scores for individual categories retain all windows and combine the remaining outcomes into one class. The category called new only rules out recent damage between those players. Pair ECE measures whether any hit occurs.

[Combined timing and motion](development/renew.csv) reduced first-hit Brier from 0.204544 to 0.202218 excluding teams and from 0.204665 to 0.202431 excluding teams and maps. On the latter split, the new category improved from 0.169344 to 0.168706. Reply Brier worsened slightly. Reversing the timing features scored 0.203893 overall, while rotating motion scored 0.202804 with an uncertain difference. The winner adjustment stayed at 0.153957.

[Refrag on movement and pre-aim](https://refrag.gg/blog/counter-strafing-the-key-to-precision-aim-in-counter-strike-2/) motivated a separate test of lateral backtracking. Run retrace16.py then checkrenew16.py --retrace. Project each of two half-second displacements perpendicular to the current horizontal bearing of the opponent. Control for both unsigned projections and minimum alignment across three frames. Add the distance retraced sideways, half the difference between the sum of absolute projections and the absolute net projection, and its interaction with sustained alignment. Rotate only the bearing for the added terms among live opponents. These coarse displacements cannot identify key presses.

[Adding unsigned lateral movement and sustained alignment](development/retrace.csv) further reduced map and team first-hit Brier to 0.201638, including 0.167837 on new pairs. Any-hit decile calibration error rose from 0.016115 to 0.018688. Backtracking itself scored 0.201616 versus 0.201564 with rotated bearings. Neither difference was reliable. Round-win Brier remained near 0.153958.

## Forecasting the first two losses together

Run order16.py and checkorder16.py after convert16.py. Classify five-second windows by no elimination, one T or CT loss, the four sequences of sides losing the first two players, or ambiguous timing. Independent counts gave 9,026 empty windows, 2,201 single losses, 1,162 ordered sequences and seven ties at first or second. Mask classes requiring more live players than available.

Fit multinomial regressions with roster, economy, clock and objective features, then add distance summaries, then add bilateral aim, spotting, speed and recent damage. The full model aggregates pair features by attacking side. Fit a logistic winner model with shared full-state slopes and a separate intercept for each observed sequence on training folds. At evaluation average all eight conditional forecasts using predicted sequence probabilities. No realized future sequence enters a winner prediction.

[Results](development/order.csv) show that excluding maps and teams, full sequence Brier improved from 0.468334 using distance and state to 0.412959, improving all 16 series. The integrated winner model alone scored 0.155863. Adding the full minus distance-based integrated forecast to the previous pairing model reduced winner Brier from 0.153954 to 0.153669. Team Brier fell from 0.152274 to 0.151970. Both gains survived [dropping any single series or map from scoring](development/ordercheck.csv), but both series bootstrap intervals include zero. Map and team gain was 0.000284 with interval −0.000086 to 0.000684. Treat this as a candidate for further testing.

Isolate order by keeping total probability of one loss per side fixed and dividing that mass equally, reversing it or using the roster and clock model's predicted ratio. Relative to that last control, adding the order difference to the pairing forecast improved winner Brier by 0.000021 on maps and teams in 13 of 16 series. Sequence Brier itself did not improve against this control. This is a small exploratory correction and does not demonstrate reliable identification of the order.

Run twoloss16.py for [equal-roster exchanges](development/twoloss.csv). Among 244 windows with two consecutive unique opposing losses credited to live enemies, the second player eliminated was the first killer 144 times. The side suffering the first loss won 64 of those 144 windows versus 53 of the other 100. Conditioning on future exchanges, repeated rounds and different circumstances preclude causal conclusions.

## Which observations transfer to winner estimates?

Run orderparts16.py and checkorderparts16.py after order16.py. Refit the sequence model without one feature family at a time, keeping the full model's conditional winner values fixed. Rotate each player's alignment across live opponents to preserve its distribution while changing its association with distance and reciprocal alignment. The winner rows compare full and reduced adjustments to the pairing model. Increment rows add only the full minus reduced contribution to that model. The geometry row uses the state and distance reference. These tests isolate the sequence pathway. They do not remove the features from the rest of the forecast.

[Excluding maps and teams](development/orderparts.csv), aim reduced sequence Brier by 0.030194 across all 16 series, but winner Brier by just 0.000010 with an interval spanning zero. Correctly assigned aim beat rotated aim by 0.011081 on sequences, also across all series. The winner comparison against rotation remained uncertain. Spotting reduced winner Brier by 0.000117 and movement speed by 0.000090. Both improvements had positive series bootstrap intervals on both splits. Speed here summarizes movement by side. This test cannot identify which player caused a change.

For a forecast change d from p, the Brier gain equals twice the weighted mean of d times the prior error y minus p, less the weighted mean of d squared. The checker verifies this identity for each winner comparison. For aim the two terms almost canceled. The full adjustment versus geometry gained 0.000284, but 199 of 12,396 windows moving over five percentage points accounted for 0.000282. Equal window weighting gave only 0.000074. The speed comparison had just two such large changes and retained a gain under equal weighting. These are exploratory comparisons after repeated development tests.

## Damage to multiple opponents

Run multihit16.py. Inspired by [VAEP](https://janvanhaaren.be/assets/papers/ijcai-2020-vaep.pdf), consider the chances of inflicting and receiving damage to multiple players over the next five seconds separately. Both sides can satisfy this condition. [Counts](development/multihit.csv) show 1,820 positive side observations out of 24,792. With at least two opponents and one player on the focal side alive, two damage links over the prior two seconds led to rates of 48/163 for one attacker hitting two opponents, 30/121 for two attackers hitting one opponent and 42/137 for disjoint pairs. The ordered subset requires disjoint half-second time ranges for the two targets. Historical links can involve players who subsequently died and future damage includes effects credited after death. These counts show no clear special advantage for switching targets.

## Does it matter who moves under pressure?

Run pace16.py, pacecount16.py and checkpace16.py after orderparts16.py. Keep conditional winner values fixed. Team summaries add mean and variance of horizontal movement, slowing, near-stationary fraction, mean incoming alignment weighted by distance and fraction spotted. The personal model adds within-team covariances of movement and slowing with exposure, incoming alignment, health and equipment. The control cycles the two movement measures together among live teammates while keeping team summaries fixed.

[Map and team results](development/pace.csv) show the personal model improving sequence Brier from 0.411804 to 0.411603 versus team summaries. Against reassignment at 0.411728 the interval included zero. Winner Brier was 0.153633 versus 0.153616 with reassignment. The correct assignment lost on average on both splits. There is no evidence here for assigning individual credit based on who slows down.

The original mean movement channel averages over 25 possible opposing pairs per side. It equals mean live displacement divided by 120 and multiplied by the fraction of live pairs. The checker in pacecount16.py verifies this equality. Giving the model that fraction explicitly and adding normalized live movement reduced sequence Brier from 0.418685 to 0.413077. Including the original weighted movement instead scored 0.410700. Both movement variants include maximum live displacement. The weighted version improved sequence forecasts in all 16 series versus the roster control, while winner Brier moved only from 0.153782 to 0.153706. Roster size explains part of the signal.

## Predicting damage to multiple opponents

Run multifit16.py for separate five-second T and CT models. Predict zero when fewer than two targets remain. Add two-second directed link counts and count indicators to the full state and behavior features, then add switching, convergence and ordered switching indicators. [Pooled Brier](development/multifit.csv) improved from 0.066956 to 0.066424 on maps and teams with counts, improving 11 of 16 series. Adding patterns scored 0.066462. This supports recent activity as a predictor, with no reliable further benefit from the tested patterns.

## Do coordinated approaches predict damage from two opponents?

Run sync16.py followed by checksync16.py. [Soccer movement analysis](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2018.02416/full) motivates comparing synchronized and opposed motion. At each development cut, include every live player with at least two live opponents. Of 92,050 target observations, 259 received damage from two or more distinct opponents within two seconds. Requiring each attacker to remain alive until its first hit reduced this to 257. The strict score uses the same predictions with this alternate label.

For every pair of opponents approaching a target, project each displacement onto the bearing to the target and its perpendicular at the end of each half-second. Take the smaller positive approach and interact it with same-sign and opposite-sign lateral motion. Summarize by maxima across four time steps and opposing pairs, with and without distance weighting. The base model includes health, armor, phase, movement, distance, angular spread, alignment, spotting and prior damage. Controls cycle lateral histories among live teammates or shift one member back half a second, averaging both shift directions.

[First-pass results](development/sync.csv) worsened map and team Brier from 0.003717 to 0.003725. Average precision fell from 0.0619 to 0.0613 despite AUC of 0.926. Correct lateral assignment beat rotation in only six series and the lagged control in five. The stricter label gave the same conclusion. Scores weight series equally, then rounds, then eligible target observations. This feature did not warrant winner transfer.

Run collapseclock16.py for the [descriptive breakdown](development/collapseclock.csv). Of 257 targets with at least two live hitters under the strict definition, 155 received the second hit within half a second of the first, including three same-tick ties. Within five seconds 82.5% of those 257 were eliminated, versus 61.8% of targets with one hitter. The groups depend on future exposure and survival. This difference cannot establish the effect of synchronized movement.

## Does a teammate take over a vacated opponent?

[Research on gaze coordination](https://pmc.ncbi.nlm.nih.gov/articles/PMC8009972/) motivates separating overlapping attention from coverage. Replay view direction provides only a geometric proxy. Track the highest 3D angular alignment above 0.1 among opponents alive at the forecast, now and half a second earlier. A switch occurs when player A moves from opponent D to E.

Run coverclock16.py for [one-second event counts](development/coverclock.csv). When A had a living teammate, there were 7,813 switches. D dealt damage before E took any in 227, E took damage first in 423, one tied and 7,162 had neither event. D dealt damage first more frequently when another teammate of A had alignment above 0.1 toward D (3.56% versus 1.81%). The players may already have been engaged.

Run handover16.py then checkhandover16.py. For every live D with at least two players on each side, forecast D damaging any live opponent within two seconds. The base includes roster, equipment, health, phase, speed, distance, spotting, recent damage and alignment summaries. Add departures, switches to already covered opponents, replacement by a teammate, and how D faces those players. The control rotates prior assignments among living teammates while preserving the number of players most closely aligned with each target at each frame. Multiple switches away from D in one window count as one prediction. Among 90,500 eligible player observations, 7,403 saw a switch away and 429 of these dealt damage.

[Damage Brier on maps and teams](development/handover.csv) improved from 0.038052 to 0.037935 overall. The correct history beat reassignment in 12 of 16 series under both split schemes. However, on the actual switch subset it scored 0.054576 versus 0.054539 for the base and 0.054707 for reassignment. Both intervals spanned zero. The more consistent gain was outside the switch subset, where the model can still detect new alignment or a rival dropping below threshold. This does not establish a handoff benefit.

## Losing a defender who connects two groups

[HLTV on map-specific CT assignments](https://www.hltv.org/news/38785/target-rating-identifying-over-and-under-performers-on-ct-side) motivated a structural role test. For each living CT before plant with at least three CTs alive, remove that player and recompute the smallest distance threshold connecting all remaining CTs. Measure the positive increase. This is a graph calculation, not a simulation of how the team would react.

Run ctpaths16.py then connector16.py. Compare 3D distance and the existing undirected navigation approximation, checking map hashes and both cached teammate summaries. [Xenopoulos et al.](https://arxiv.org/pdf/2011.01324) motivate accounting for route constraints. Our approximation ignores one-way traversal and falls back to straight-line distances for disconnected or poorly matched areas. Independent minimum spanning tree calculations reproduced the direct-distance counts. Of 9,715 eligible windows, 1,038 had a unique CT first loss within five seconds. Removing that player increased the threshold by over one unit in 377 cases using direct distance and 380 using routes.

Fit conditional winner regressions on training windows with a CT first loss. Control for team state, graph summaries, individual spacing, equipment, health, opponent proximity, exposure and recent damage. Add the individual threshold increase, its interaction with opponent proximity and an indicator for an increase over one unit. At evaluation sum conditional forecast differences weighted by each CT's predicted probability of falling first. Add this to the behavior forecast. Compare rotating increases among live CTs and distributing the same total CT loss probability uniformly. The conditional diagnostic alone uses the observed first casualty.

[Round-win Brier](development/connector.csv) on maps and teams went from 0.153669 to 0.153651 with direct distance and 0.153646 with routes. The route version beat rotated assignment in 13 of 16 series but its interval crossed zero. Neither version reliably beat a uniform distribution of first-loss risk. These small gains do not establish an extra cost for losing a connector.

Run isoloss16.py for [a separate descriptive comparison](development/isoloss.csv). Excluding tied isolation ranks, CT won 16 of 71 even-roster windows when the first casualty had the largest nearest-teammate distance versus 86 of 284 otherwise. Restricting to 5v5 gave 12 of 39 versus 61 of 202. Roster composition matters and the groups depend on future losses.

## Does route accessibility predict who joins a fight?

Run pairpaths16.py after ctpaths16.py. For both teams, compute directed and undirected shortest paths between nearest navigation area centers now and one second earlier. The eight locked map files contain 1,492 connections without a reverse edge. All descend in elevation. Separate ladder metadata is omitted. Use a minimum of straight-line distance. If either player is at least 180 units from the nearest center or a path is missing, fall back from directed to undirected to direct distance with validity flags. Check the current undirected CT submatrix against the earlier reconstruction. Routes provide geometry estimates and cannot establish line of sight.

Run joinclock16.py and joinfit16.py. Require a live attacker A who damaged a live opponent B in the previous half-second and at least two other live teammates. Among 537 such links, the [teammate closest to A](development/joinclock.csv) damaged B in the next two seconds 57 times. Other teammates did so on 22 of 1,236 opportunities. The same helper can appear under multiple links.

[Conditional forecasts](development/joinfit.csv) control for distances to A and B at both times, height differences, alignment, spotting, health, equipment, prior contact and candidate count. Add relative detours from the helper to A and B, their changes and path validity. Map and team Brier was 0.038851 without routes, 0.038855 with undirected routes and 0.038805 with directed routes. Cycling detours among eligible teammates scored 0.038900. All paired intervals included zero. Only 79 of 1,773 candidate observations were positive.

Run detour16.py then checkrenew16.py --detour to assess all first-hit pairs. Add previous direct distance, current height difference and undirected validity to the retrace base. Compare current relative detour, history and extra directed distance. Rotate the additional path features across living opponents while retaining the actual direct geometry.

[First-hit Brier](development/detour.csv) on maps and teams improved from 0.201966 with these direct controls to 0.200641 with current detours, improving 13 of 16 series. Compared with the earlier 0.201638 retrace base, the interval included zero. The directed model scored 0.200578 versus 0.201720 with rotated opponent paths. Its advantage over current undirected detours was uncertain. Any-hit decile calibration error improved from 0.018132 to 0.015752 versus the direct controls. Winner Brier barely moved from 0.153957 to 0.153956.

## What could each player see?

Use sight16.py with embreex 4.4.0.post1 and the local Awpy triangle files, then rayref16.py, smokerays16.py, flashstate16.py and viewcheck16.py. Run viewer16.py after both first-hit fits below to generate the local outputs/chimera16/visibility.html. Open the file in a browser. Each row is a viewer and each column a target. Compare the forecast frame with half a second earlier. Selecting an opposing player at the forecast shows the predicted probability that this ordered pair produces the first damage in the next second, under three separate models. The grid covers all 10 players, including teammates, and distinguishes unavailable slots. No raw traces or generated viewer data are published.

- At each of the last two historical frames, cast four finite rays per live ordered pair from the estimated eye to head, torso and two shoulder proxies. Adjust for duck amount. All 1,200 torso checks across Mirage, Nuke and Vertigo matched the independent Awpy implementation, including 32 clear rays. [Mesh fingerprints](development/sightmesh.csv) document the local geometry. Matching another implementation does not verify the exact map version, doors or dynamic objects. See [Awpy visibility limitations](https://awpy.readthedocs.io/en/latest/visibility.html).
- Project the torso into a nominal 16:9 viewport using replay yaw and pitch. Use a narrower approximation when scoped. The actual aspect ratio and zoom are unknown. Static availability requires a projected torso in frame and at least one open ray. The replay spotting mask is recorded separately.
- Use only smoke detonations and expiries already observed by each frame, with a 23-second stale cap. Approximate each volume with horizontal radius 144 and vertical radius 100 centered 60 units above detonation. Test the eye-to-torso segment. [Valve describes dynamic smoke behavior](https://www.counter-strike.net/cs2). This approximation misses expansion, fading, terrain clipping, explosions and bullet holes.
- Reported flash duration stayed constant in 7,448 of 7,844 consecutive positive frame pairs. Estimate onset midway through the first observed interval with a new positive value and subtract elapsed time. Repeated identical flashes, overlapping effects and sampling uncertainty can change the estimate. A positive estimate is a risk indicator, with no direct measurement of screen opacity, gaze or awareness.

[Development audit](development/viewcheck.csv) found 3,593 opposing pairs with static availability among 402,476 live pairs. Of those, 1,750 crossed modeled smoke. Of the remainder, 175 had estimated flash time and 1,668 had neither effect. Among those 1,668 pairs, 552 carried an active spotting link and 743 produced damage within one second. The target can move into view after the forecast. Damage includes effects other than direct fire.

### Visibility forecasts

Run perception16.py and checkrenew16.py --sight, followed by perception16.py --utility and checkrenew16.py --utility. Use the existing route model, then viewport, static rays and potential visibility transitions, then smoke and estimated flash information. Rotate extra geometry histories across live opposing targets for the wall control. For the utility control, rotate smoke flags across opposing targets and flash histories among living teammates. Keep the direct static model inputs unchanged.

On held-out maps and teams [static sightlines](development/sight.csv) reduced first-hit Brier from 0.200578 for routes to 0.193911. [Adding smoke](development/obscure.csv) scored 0.191138 and adding both effects scored 0.190546. Both effects together beat routes in 15 of 16 series, gain 0.010033 with series interval 0.007180 to 0.012867. They also beat reassignment in 15 series. The extra gain from flashes over smoke was uncertain. Any-hit decile calibration error was 0.015752 for routes, 0.012755 for static sight and 0.014585 with both effects. With only teams excluded, first-hit Brier fell from 0.200334 to 0.189860.

### Winner transfer

Run vieworder16.py, checkvieworder16.py and viewvalue16.py. [Ordered loss forecasts](development/vieworder.csv) added counts of viewers, targets, unilateral availability, newly open and lost sightlines and maximum alignment with available targets. Added utility features measure changes from smoke and flashes, flash summaries and exposure. The comparison rotates viewer histories for the utility changes. On maps and teams, the integrated winner model worsened from 0.153669 to 0.153875. The simpler [first-hit adjustment](development/viewvalue.csv) holds existing endpoint conversion and conditional winner values fixed, and adds the expected value change from the entire new first-hit distribution versus routes. It scored 0.153710. The pairing-only adjustment also failed to improve reliably. Retain the previous winner candidate. These are development tests with both confirmation sets closed.

### Who falls first when visibility changes?

Run visionfate16.py and visionconvert16.py after the above experiments. [Descriptive counts](development/visionfate.csv) split simultaneous hits equally within each of 1,561 development windows with opposing damage in the next second. With estimated unimpaired sight only for the attacker, the victim was the first death within five seconds 78.2% of the time, versus 71.7% with mutual sight. These groups differ in circumstances. The first death can occur on the hit tick or involve a different killer. Neither perception nor a deliberate reaction can be established.

[Conversion tests](development/visionconvert.csv) condition on the opening pair for training and conditional scoring. The winner forecast integrates all 50 possible pairs using held-out first-hit predictions. Only the predicted change in endpoint probabilities modifies the prior behavior forecast. Sight alone improved conditional map-and-team Brier from 0.454721 to 0.451180, with an interval spanning zero. Adding teammate coverage and other visible opponents weakened that result. Rotating those counts across live teammates did better on conversion. Winner Brier with support moved from 0.153669 to 0.153651, a small uncertain change. Keep the prior winner model.

### Longer opening damage horizon

Run longhit16.py --utility followed by checklonghit16.py. In 3,370 development windows with a death within five seconds, an eligible hit occurred in 1,310 within one second and 3,362 within five. This measures label coverage only. [Five-second first-hit Brier](development/longhit.csv) on all windows with teams and maps excluded improved from 0.506292 with reassigned utility to 0.502744 with matched smoke and flash estimates, improving 15 of 16 series. Adding flash estimates to smoke alone gained 0.000224 with a series bootstrap interval spanning zero. This 51-class score includes no hit and measures a different outcome from binary round wins. Next separate immediate kills from later responses.

### From turning toward a player to a round forecast

Run competition16.py, turnreply16.py and replyaudit16.py for three descriptive development checks.

* [Competing opponents](development/competition.csv). At a 15 degree cutoff, a player hit the newly visible peripheral opponent within a second in 3 of 32 observer snapshots with a visible central opponent and 10 of 51 with an aligned but hidden one. These are small, unmatched groups. Potential visibility is estimated from field of view, static geometry, smoke and flash proxies.
* [Turns](development/turnreply.csv). After a new spotting flag and estimated prior sight, 38.9% of 193 turns reduced angular error to the previous opponent bearing versus 9.3% of mirrored turns. Only 31 had a similarly aligned unseen alternative. In that subset the original opponent lost 29.0% to 38.7%. The comparison cannot establish gaze or intent.
* [Timing](development/replyaudit.csv). Among 4,511 windows with eligible damage, 1,042 had a death on the opening tick and 2,320 later. Among 3,909 unique openings with a live ally, 683 had later teammate damage to the hitter, including 321 within a second. Utility can produce damage without an intentional response. Late hits leave less follow-up time.

Run responder16.py for the [conditional teammate test](development/responder.csv). Given the actual unique opening pair, predict each of at least two eligible teammates damaging the hitter later by forecast time plus five seconds. Exclude damage credited after the responder died. Multiple teammates can respond. Average candidate losses within each window. Across 3,377 windows and 11,222 candidates, individual predictions beat distributing the same expected count evenly on 15 of 16 series with maps and teams excluded (0.059421 versus 0.063887). Geometry, aim, health and equipment already reached 0.059423. Additional visibility and its reassignment control are inconclusive. The actual opening pair is future information, so this diagnostic never enters the round predictor.

Run gazeedge16.py --utility then reaction16.py after longhit16.py. For all 50 opposing directions, measure turns at fixed prior positions, alignment to other visible opponents and teammate coverage. Rotate these additions across live teammates as a control. [Five-second damage forecasts](development/reaction.csv) improved on 13 of 16 series over sight alone and 14 over reassignment in both splits. With maps and teams excluded the score went from 0.502744 to 0.501940. Conditional on a hit the four classes are unique victim death first on the hit tick, victim first later, hitter first, and everything else. Tied opening hits share weight. The round model marginalizes over predicted pairs and applies the change in expected endpoint value to the behavior forecast. Both victim timings share the same value. Conditional gains were uncertain and winner Brier worsened from 0.153669 to 0.153681. Retain the previous winner candidate. All tests use development data only.

### Predicting an entire reply sequence

Run triad16.py after gazeedge16.py --utility. For each predicted opening A hitting B, fit a competition between B's four possible teammates C and no reply. C must damage A later by the five-second cutoff and be alive up to that tick. The reply model trains on unique openings. Opening forecasts split ties, so the model can allocate probability to tied openings that the evaluation codes as no qualifying sequence. One of 683 development reply windows had tied first replies, which split credit. All 12,396 windows are scored without supplying any observed future event to the predictor.

[Sequence Brier](development/triad.csv) with maps and teams excluded improved from 0.119281 with equal reply shares to 0.118093, improving 14 of 16 series. A stronger comparison preserves both A and C probabilities for each B while removing their association. It scored 0.118096. Only six series favored the full model against this comparison. Most of the improvement can be recovered from who tends to reply given B.

For each possible sequence, a fold-trained logistic model estimates winner probability using the opening and responder geometry, equipment, health and potential sight at prediction time. The adjustment sums changes in sequence mass times those values. Local arrays store the contributions by sequence and by responder slot, centering values to remove terms that cancel under each control. The script verifies reconstruction with clipping and zero contribution for dead players. These are forecast differences, not causal credit. The pairing adjustment moved winner Brier from 0.153669 to 0.153667. Retain the existing model.

Run fourreply16.py for [four-player descriptions](development/fourreply.csv). Require an opening in one second, C answering within two more and a live teammate D of A available to hit C. With D hitting C within another two seconds, A's side won 30/46 windows versus 83/161 otherwise. Before the opening, the map-and-team excluded behavior forecast already averaged 62.8% versus 52.5%. That accounts for much of the raw 13.7 percentage point gap. Sparse, outcome-selected groups and unobserved repeat hits limit interpretation.

### Which teammate has a chance to respond?

Run helper16.py and bodyblock16.py after sight and utility extraction. Both condition on a unique opening A hitting B within three seconds so that two more seconds fit inside the label window. They compare replay estimates at the forecast cut, potentially several seconds before damage. They use future opening identity for description only.

[Within the same opening](development/helper.csv), select one pair of B's teammates with different estimated unimpaired sight of A. Minimize the absolute difference in angular offset in degrees plus 20 times the absolute log distance ratio. In 56 openings the teammate with potential sight alone responded within half a second 17 times and the other alone zero times. By two seconds the counts were 24 versus 3, with one joint response. Requiring angles within 10 degrees of one another and distances within a factor of 1.5 leaves just 14 openings across eight series. Six favored the teammate with potential sight and one favored the other at two seconds. Visibility, movement, attention and prior engagement can still differ.

[Teammate overlap](development/bodyblock.csv) tests whether any map-clear segment from C toward A intersects a vertical capsule around B. An extension beyond A checks reversed depth. Out of 71 potentially unimpaired C views, four overlapped at radius 12 and five at radius 16. Two of the five responded within half a second. There were no reversed-depth examples in that group. This is too sparse to estimate a delay or fit a controlled comparison. The proxy does not reproduce rendering.

Run triad16.py to save local joint predictions, then opentied16.py. [Opening tie sensitivity](development/opentied.csv) reproduced the aggregate scores and tested exclusion and fractional labels for 167 simultaneous openings. Either way, responder forecasts beat equal assignment in 14 of 16 map-and-team development series and beat the stronger pairing control in only six. The winner result remains inconclusive.

### Player readiness and forecast interpretation

Run readystate16.py, readyhit16.py --utility, checkreadyhit16.py and helperready16.py after reaction16.py. The extractor matches health at all five historical samples in 83 development replays. It records coarse active item category, reported ammunition and reload flag. At the development cutoff 19,784 zero counts came from knives, utility or the objective. The first-hit model receives item category alongside zero counts. Changes within the same category can reflect weapon switches, so a decrease does not establish firing.

[Five-second first damage](development/readyhit.csv) improved from 0.501940 to 0.500106 on maps and teams, with gains in 13 of 16 series. Current category and clip alone reached 0.500238. Extra history did not clearly beat rotating it within live same-category teammates. Applying changes in predicted pair mass with the earlier conditional endpoint values held fixed worsened round Brier from 0.153669 to 0.153737. Retain the earlier round model.

[Helpers](development/helperready.csv) with estimated unimpaired sight at forecast time damaged the opening attacker within two seconds of the opening in 34 of 71 opportunities, compared with 431 of 8,424 others. Only four with potential sight had a recent reload and none had a current reload. This sample cannot establish the interaction.

Run creditrevision16.py after rerunning triad16.py with joint output. Following the distinction between value shifts and context-relative contributions in [POINTWISE](https://www.lukebornn.com/papers/cervone_ssac_2014.pdf), compare the adjustment at a forecast cut with the behavior model's subsequent five-second revision. [Sign audit](development/creditrevision.csv) uses linked development windows only and does not feed future revisions into forecasts. In map-and-team folds, 649 of 1,301 readiness adjustments of at least half a percentage point had the opposite sign to the revision. The corresponding comparison for reply identity versus equal shares was 157 of 328. These are different model contrasts. Neither measures causal player credit.

### Readiness predicts the pace of losses better than the side

Run readywin16.py with --test --maps, then without flags and with --maps. Run checkadapter16.py --readywin and verify16.py. The [direct joint model](development/readywin.csv) adds held-item history at five frames and possible sight interactions at the last two. Its ensemble scored 0.154344 with teams and maps excluded, behind both the incumbent at 0.154289 and the prior ordered-loss candidate at 0.153669. Rotating readiness histories among live teammates scored 0.154297.

Run readyorder16.py, checkreadyorder16.py, readyparts16.py and utilityshift16.py. Count separately for each team how many players hold a loaded firearm without a reload flag, just entered that state during the last half second, are reloading, hold utility or hold a knife. This proxy does not measure the exact time until the next possible shot. Refit the distribution of the first two losses within five seconds while keeping conditional round values fixed.

* [Team counts](development/readyparts.csv) improved round Brier from 0.151970 to 0.151821 with teams excluded and from 0.153669 to 0.153548 with maps and teams excluded. Both improved in 13 of 16 series. The latter gain was 0.000122 with a series bootstrap interval of 0.000049 to 0.000198. Pooling counts across both sides scored 0.153643 with slightly better calibration. These are exploratory comparisons after repeated development tests.
* [Matching readiness to exposure](development/readyorder.csv) improved the map-and-team sequence score from 0.410154 with counts to 0.408228, but round Brier worsened to 0.153653. Transferring only the probabilities of zero, one, multiple or ambiguous losses to the prior sequence model scored 0.408163 on sequences. Transferring only the side distribution within those groups scored 0.412855. The extra predictive information appears primarily in how much happens.
* Removing held utility counts cost 0.000067 in map-and-team round Brier. [Group shifts](development/utilityshift.csv) compare two fitted forecasts. Where only T held utility, the full model lowered T chances by an average 0.187 percentage points. Where only CT held utility, it raised them by 0.075 points. Even windows without held utility changed after refitting. These are model differences, not the effects of switching items.

Use the team-count forecast as an additional development reference. Validation and confirmation remain closed.

### Recent shots and teammate context

Run fireclock16.py, fireorder16.py, firehit16.py --utility, firehit16.py --utility --pooled and checkfirehit16.py. We extracted 75,663 firearm events in four half-second bins ending on the cutoff tick across 83 development and extra demos. Among positive clip drops with stable broad gun class and no reload at either endpoint, 25,005 of 25,615 matched the count exactly.

[Team activity](development/fireorder.csv) improved map-and-team sequence Brier from 0.410154 to 0.408896. Round Brier worsened from 0.153548 to 0.153560. Matching activity to each player's exposure scored 0.153644 on rounds. [Opening damage](development/firehit.csv) changed little with the shooter's own recent history. Rotating histories to another live teammate actually did better, 0.499557 versus 0.500102. Summing over all other live teammates reached 0.499690. The winner adjustment using individual histories reached 0.153531, but its gain interval includes zero. Keep the team readiness reference. A cyclic rotation can transmit useful team context and does not represent a player acting differently.

### Which CT will start defusing?

Run defusestart16.py then allocate16.py. In 1,671 postplant development windows with a live CT and nobody currently defusing, 64 contain a sampled defuse flag in the next five seconds. A shared softmax predicts the first flagged CT or none. Eight-tick sampling can miss brief attempts, and a restart can qualify. These labels do not establish intention or completion. All future flags stay on the label side.

[Allocation results](development/allocate.csv) compare distance, equipment, time, health and roster context against added movement, facing, previous defusing and estimated sight. In map-and-team folds the six-class Brier improved from 0.072677 to 0.071267. A fold-trained winner model values attempts with and without a kit at the forecast cut. Integrating changes in predicted attempt probabilities moved round Brier on this subset from 0.083106 to 0.082938. Both gain intervals include zero. Keeping the new total attempt probability and restoring the earlier distribution over CTs scored 0.082937 on rounds. Which CT attempts added little under this valuation, which distinguishes players only through kit status.

### Defuse duration and sampling

Run defuseticks16.py after defusestart16.py. These future flags are labels only. Run defuseaudit16.py with the cached round boundaries from smokerays16.py. [All eight tick offsets](development/defuseaudit.csv) detected all 64 positive development windows. The original offset captured all 71 separate runs. Three offsets each missed one brief run, delaying detection when a player restarted. Of the 71 runs, 46 reached the five-second boundary, so the replay slice does not establish their final duration or whether short releases were intentional.

Run allocate16.py --sustained to require 65 consecutive flagged ticks spanning a full second inside the prediction horizon. Just 30 eligible development windows qualified. [Sustained attempts](development/sustained.csv) moved map-and-team round Brier from 0.083106 to 0.083022 on the same 1,671 windows. The improvement remains uncertain. Late starts have less time to qualify.

### Did a player turn toward a hidden opponent after a shot?

Run shotturn16.py and shottrend16.py. [Matched turn comparisons](development/shotturn.csv) use fixed observer and opponent positions half a second before the forecast. Compare two opponents within the same observer snapshot, one firing in the preceding half second. With map obstructions, no recent pair damage, angle difference within 15 degrees and range ratio at most 1.5, views turned 0.54 degrees more toward the shooter on average. The estimate shrank to 0.19 degrees with tighter matching, a two-second silent comparison and obstruction at both endpoints.

[Timing comparison](development/shottrend.csv) also requires a second of silence before the firing bin. With tight matching and 651 observer snapshots, the difference was 0.04 degrees before and 0.39 after. The median was zero and the before-to-after change was positive in 10 of 16 series. Matching uses angles measured at the end of the firing bin, which can already reflect reactions.

Run soundturn16.py --utility and checkfirehit16.py --turn. [Forecasts](development/soundturn.csv) test whether the opponent who fired is the one the observer turns toward, holding prior geometry fixed and including estimated sight and distance. The map-and-team first damage score worsened from 0.499729 to 0.499964 and round Brier from 0.153548 to 0.153561. Neither reassignment nor concurrent firing established a reliable advantage for the proposed timing. The replay does not record what was heard or communicated.

### Four seconds of potential sight

Run sightpast16.py with embreex and scikit-learn after the two-frame caches. This reconstructs nine historical half-second snapshots for every ordered player pair. The estimates incorporate static geometry, view direction, scope, active smoke and estimated flash time remaining. The last two snapshots exactly reproduce the earlier ray, viewport, smoke, flash and potential sight arrays. Objects can move or become visible between samples.

### Does earlier sight help identify the next opponent?

Run sightmemory16.py --utility and checkfirehit16.py --memory. The [memory model](development/sightmemory.csv) adds sight frequency, recent and older exposure, and interactions with the latest frames to the held-item and firing model. On map-and-team folds first-damage Brier worsened from 0.499729 to 0.499885 and winner Brier from 0.153548 to 0.153553. Reversing the seven older samples or rotating target identity did not establish a benefit.

Run hiddenlink16.py and hiddenmass16.py. The first rotation changes how often an earlier view coincides with two recent hidden frames. These checks restrict reassignment to live opponents hidden in both recent frames for the same viewer. [Earlier potential sight](development/hiddenlink.csv) identified 1,759 such directed links with 154.5 units of five-second first-hit credit, versus 67.3 after rotation, splitting ties. Existing forecasts already captured much of the weighted gap. The interval for the residual included zero. [Fixed sensitivity tests](development/hiddenmass.csv) multiply previously seen opponents' weights by 1.25 or 0.8 and redistribute only the same viewer's hidden-target mass. Neither improved round forecasts reliably.

Run viewrelay16.py. Among 1,178 new opponent sight links, only 23 followed a surviving teammate losing the same sightline in the preceding half-second without another retaining it. The [new observer](development/viewrelay.csv) damaged that opponent within one second in 10 of 23 cases. Under stable rosters, no recent pair damage, a live ally and no earlier sight in the four seconds, it was 6 of 15 versus 294 of 732 when no teammate had the preceding view. These small counts give little evidence of coordinated responses.

Run sightrelay16.py --utility and checkfirehit16.py --relay. [Teammate sight history](development/sightrelay.csv) includes teammates who remain alive and compares the previous half-second with a two-second lag. The rotation moves opponent histories within the same two-frame sight status for each viewer. Adding only the change from personal to shared sight predictions to the readiness forecast scored 0.153530 on maps and teams. Applying the entire change from the firing baseline scored 0.153536. Neither gain was clear on transfer, and damage Brier worsened.

### Order of proximity changes

Inspired by [SoccerCPD](https://arxiv.org/pdf/2206.10926), roleruns16.py tracks the nearest pair of opposing players over eight seconds when both teams have survivors and the roster stays unchanged. On each side, shuffle complete interior runs of the nearest player while preserving endpoints, individual time in that position and switch counts. This was possible in 958 development windows under the sampled permutations. The proximity measure does not account for traversable paths or prove tactical roles.

[Sequence results](development/roleruns.csv) show why the simpler control matters. Adding just the stable-roster indicator improved map-and-team loss sequence Brier from 0.410154 to 0.407223 across all 16 series. Adding proximity summaries and temporal changes scored 0.408228. Real and shuffled histories did not clearly separate. The stable-roster flag alone slightly worsened round Brier to 0.153564. Keep the prior team readiness reference.

### Separating loss risk from player identity

Run readybalance16.py and hazard16.py after readyorder16.py. With [equal live counts and team health within 25 HP](development/readybalance.csv), the side with more ready players avoided the first loss in 229 of 463 resolved cases. This varied with side. The [factorized model](development/hazard.csv) separates any loss, first side lost and which side loses next or neither. Ambiguous mass stays fixed. Replacing only the any-loss probability using recent deaths, damage and readiness changes improved map-and-team sequence Brier from 0.410154 to 0.407274 but slightly worsened round Brier. Replacing the side or subsequent loss distribution did not reliably improve round prediction.

Run fallpair16.py --utility on GPU and checkfallpair16.py. Given an unambiguous sequence with an opposing credited player alive at forecast time, a softmax over 50 directed pairs predicts the first elimination. Train only on qualifying training rows and forecast every held-out row without observing its future. [Pair Brier](development/fallpair.csv) improved from 0.789758 with basic geometry and alignment to 0.760095 with additional movement, contact, route, potential sight, readiness and firing features on 3,353 qualifying development windows with teams and maps excluded. The independent product preserving both player marginals within each direction scored 0.772351. The joint prediction beat it in all 16 series. On 3,363 resolved windows first-side Brier improved from 0.222836 to 0.216786 against readiness counts. Directly replacing the side distribution worsened round Brier to 0.153637.

### Using player identity while holding team risk fixed

Run fallvalue16.py and fallcheck16.py. Keep the team readiness forecast of first-loss mass on each side. A fold-trained logistic model estimates round outcomes conditional on each potential pair, using pre-cut team state, pair features and support geometry. Add the expected value difference between the predicted pair distribution and equal allocation among live opposing pairs within each direction. This is a forecast adjustment. It does not identify a causal effect of a play.

[Round Brier](development/fallcheck.csv) reached 0.151589 on teams and 0.153324 on teams plus maps. Both improved in 12 of 16 series over readiness counts, with gains of 0.000232 and 0.000223. In the latter split, 0.000207 came from 1,275 windows shifting by more than one percentage point. Calibration error rose from 0.022302 to 0.023232. [Simpler alternatives](development/fallvalue.csv) got close. Basic pair scores reached 0.153330 and independent player probabilities reached 0.153364. The strongest evidence for specific pairings concerns the next elimination. Their extra contribution to the round result remains uncertain.

The local interpreter centers the conditional values against uniform live pairs within each direction, separates the two player means and divides the remaining interaction equally for display. That split is a bookkeeping choice. The interaction term can change even with independent predictions if both player marginals shift. The audit reconstructs each forecast from ten player contributions and clipping, and checks that dead players receive zero. All comparisons use development folds after repeated exploration. Keep this as a new development reference with both confirmation sets closed.

### How stable are the ten player explanations?

After fallvalue16.py, run fallmatch16.py, fallparts16.py, fallrobust16.py and viewer16.py. Open the local visibility.html and move the interaction slider to see which player rankings depend on the allocation. The forecast stays fixed. In 5,364 map-transfer windows where the largest absolute contribution exceeded 0.1 percentage point, moving from equal shares to all victim or all attacker changed the leading player in 17.1% or 26.7% of windows respectively.

[Matching](development/fallmatch.csv) the basic distribution to the richer attacker and victim marginals by iterative proportional fitting left only 0.00000083 round Brier gain for richer pair odds on held-out teams and maps. The series interval spans zero. [Refitting](development/fallparts.csv) without explicit range, aim or latest support visibility gave 0.153446, 0.153416 or 0.153337 against 0.153324 full. Features overlap and no single removal clearly explains the gain. [Leaving out each series](development/fallrobust.csv) kept the overall gain over readiness positive on both splits. On map transfer the gain concentrated before planting. The separately weighted postplant estimate was a loss of 0.000147 with an interval spanning zero.

### Can a teammate respond immediately?

Run replybins16.py for [response timing](development/replybins.csv). Among 2,003 windows with a unique first opposing kill within three seconds and a surviving ally, the credited killer was next to die within half a second in 11 of 51 cases where an ally of the victim had potential sight of that killer at forecast time, versus 79 of 1,952 without. By two seconds the counts were 17 and 230. All 51 sight cases also had a ready ally. Replay geometry, smoke and flash estimates cannot establish awareness. This small descriptive slice uses future identities to define groups and cannot enter the forecast directly. Test response timing averaged over predicted first pairs.

### Predicting the second loss from teammate support

Run replyunique16.py and replyactor16.py. [First deaths](development/replyunique.csv) were distinct. Keeping the earliest qualifying window per round shrank the two-second difference to 5/21 versus 92/738. [Among actual responses](development/replyactor.csv), a teammate with potential sight secured 11 of 14 replies where both visible and hidden teammates were available. Across 214 replies with multiple choices, picking the closest teammate to the killer identified 139 responders.

Run replyrisk16.py after fallvalue16.py. [The model](development/replyrisk.csv) predicts no second death by the five-second cutoff or one of three identities (killer, another on that side, another on the victim side) crossed with two delays (within half a second or later). Later first deaths have less follow-up. The conditional scores use 3,353 resolved opposing first pairs. Round forecasts integrate over all candidate pairs, weighting by predicted mass minus uniform within side. They add the change from the direct model using fold-trained sequence values shared across delays.

On team and map transfer, helper proximity alone reduced conditional log loss from 1.1132 to 1.0857. Adding aim, aim change and readiness reached 1.0720. Adding recent estimated sight reached 1.0691 and beat direct in 15/16 series. Rotating support to another live attacker where possible reached 1.1029. Full support only shifted round Brier from 0.153324 to 0.153313, with the gain interval spanning zero and slightly worse calibration. Keep the incumbent. Inspired by [HLTV on trade denials](https://www.hltv.org/news/42485/introducing-rating-30), next separate repeat kills from kills by a different teammate. Neither a death sequence nor estimated sight establishes intent.

### Who gets the next kill when the same team loses two players?

Run followtime16.py and repeatbins16.py. [Follow-up](development/followtime.csv) is shorter than two seconds for 1,090 of 3,353 resolved first pairs. The visible support association persists with a fixed two-second horizon and concentrates in first losses within one second. [Among 309 credited doubles](development/repeatbins.csv) within two seconds of a first loss by three seconds, the attacking side won 112/135 repeats versus 157/174 with different killers. With equal numbers alive it won 50/55 versus 67/75. The raw difference is sensitive to roster balance.

Run repeatvalue16.py after fallvalue16.py. Inspired by [Inferno coaching on pressure from multiple directions](https://upforge.gg/blog/cs2-inferno-map-guide), test angular separation, nearby surviving targets and competing teammates with aim or estimated sight. [The conditional classifier](development/repeatvalue.csv) splits each same-side second loss probability into repeat killer versus all other outcomes, preserving delay and side. Over the full five-second horizon there were 235 repeats in 539 such cases. On held-out teams and maps, branch Brier fell from 0.24505 with victim support to 0.22294 with all additions, versus 0.23088 when rotating the new features across live attackers. Adding only nearest distances between the victims and between remaining opponents reached 0.22714. Much of the improvement comes from spacing.

The oracle column scores round values with actual future branches supplied for diagnosis only. The playable forecast integrates over both delays and all candidate first pairs, adding the change from pooled sequence valuation to the incumbent. Splitting by repeat identity worsened oracle Brier and gave round Brier 0.153332 with worse calibration versus 0.153324. No promotion. Repeated development exploration limits inference.

### Does pressure elsewhere predict which team loses next?

Run crossbins16.py and crossside16.py after fallvalue16.py. [Conditioning on the actual first pair](development/crossbins.csv), remove both players from the sight graph at forecast time. With mutual sight elsewhere, the same side suffered the next loss in 22/31 resolved second losses within two seconds, compared with 268/616 without sight. This small selected sample cannot show causality.

[The prediction test](development/crossside.csv) fits which side loses next on 1,160 development examples scored across folds, using the first pair as a condition. For each candidate pair, contrast the remaining players across opposing directions on aim, readiness, recent sight changes and target health. Round forecasts average changes from the support model over predicted first pairs within each direction, holding two-loss probability fixed. This assumes the same pair distribution for one and two losses.

On team and map transfer, adding pressure and multi-angle features improved conditional Brier from 0.235536 to 0.234760. Rotating each remaining observer's aim and sight among live opponents while fixing positions and both initial players did slightly better at 0.234170. Only the pressure features were rotated. The full round forecast reached 0.153311 versus 0.153324, with a gain interval spanning zero and slightly worse calibration. No evidence here that correct target assignment explains the conditional gain. Keep the incumbent.

### Does a teammate seeing an opponent predict a turn?

Run turnchainbins16.py, chainaux16.py on CUDA and chaincheck16.py. [Matched teammate comparisons](development/turnchainbins.csv) found a 2.1 degree larger turn among nearby teammates in 157 strictly matched examples, but the sign reversed with angle-only matching under the same obstruction and damage restrictions. [Research on team communication](https://pubmed.ncbi.nlm.nih.gov/40882969/) motivates the question. Replay visibility cannot establish a callout.

Inspired by [shared sports graph prediction](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2021.682986/full), a shared encoder scores first opposing elimination pairs and predicts a turn of over ten degrees toward an unseen opponent over a historical half second. Freeze the bearing at the start, require the observer to survive and allow the target to die. Each observer receives the strongest distance-weighted teammate cue per channel toward each target. Rotate the cues among live teammates while holding their distances and the direct pair fixed. Perturbing all later frames changed labels but left inputs unchanged.

[On team and map transfer](development/chainaux.csv), turn Brier was 0.121366 versus direct 0.121548 and rotated 0.121522. Pair log loss was better without auxiliary training (1.98472 versus 1.98821). Adding the difference from direct pair scores to the incumbent through fixed conditional values gave round Brier 0.153319 versus 0.153324. The gain interval spans zero. This single seed weights eligible pairs equally, so one turn can contribute multiple labels. Keep the incumbent.

### Does a second teammate seeing the same enemy matter?

Run switchaudit16.py, switchbins16.py and switchalt16.py. [Across eight adjacent frame pairs](development/switchaudit.csv), 124 of 273 changes in sole observer coincided with the first observer dying. These are potential sightlines. Restricting to a surviving first observer and a hidden teammate with under ten degrees of prior change toward a fixed bearing, [mean subsequent turn](development/switchbins.csv) was 4.74 degrees after a change versus 2.24 after repeated sight by one player.

[Alternative target check](development/switchalt.csv) uses the same turn, a surviving first observer and another opponent without team sight at either cue frame. Match within 20 degrees of angular error, 0.7 log distance and ten degrees of prior turn. Average over responders, events and then windows. After subtracting the earlier contrast the difference was 1.12 degrees for changed versus 0.75 for repeated sight. Only 6/16 series had positive contrasts for changes, with 58 qualifying windows. The observations overlap and do not establish communication.

Run switchpair16.py on CUDA after fallvalue16.py. Keep personal sight history and the frame-by-frame number of other observers split by whether they survived to the forecast. Add distinct surviving observer counts and changes in sole surviving observer over three and nine frames. Rotate surviving teammate histories every other frame to keep counts and timing fixed. [On held-out teams and maps](development/switchpair.csv), first-pair log loss worsened from 1.90282 to 1.91303 with counts and 1.91391 with identities. Round Brier was 0.153326 with identities versus 0.153324 for the incumbent. Retain the incumbent.

### When does the static smoke estimate miss danger?

Run smokeage16.py and smoketest16.py. Reconstruct smoke age using only events through the forecast tick and reproduce the original mask exactly. Restrict to opposing pairs with one smoke intersection, potential map visibility, in-view target and no estimated flash. [Damage within one second](development/smokeage.csv) occurred on 10/165 rays at ages 15–18 seconds and 41/144 at 18–23 seconds. The youngest bin has only 18 examples. [Adding age indicators](development/smoketest.csv) to geometry and replay spotting improved conditional Brier from 0.089555 to 0.088122 on held-out maps and teams, improving 11/16 series. Shuffling training ages scored 0.089945. These thresholds were explored on development data. This tests directed damage, not round winners.

Run blastcache16.py then blastray16.py. [Valve describes temporary smoke disruption](https://www.counter-strike.net/cs2). Select the closest HE detonation from the last four seconds at or after smoke activation and no later than the forecast. Require the blast within 300 units of the modeled smoke center. Measure distance to the finite portion of the current eye-to-torso segment inside the ellipsoid. The 100-unit and two-second cutoffs are exploratory. The [proximity groups](development/blastray.csv) overlap for the half-second subset and omit older off-ray blasts.

For otherwise available rays with a nearby blast within two seconds, 16/40 had subsequent damage, versus 6/23 farther from the segment and 118/1,185 without a qualifying blast. Those 40 rays came from only 17 windows. None had a directed spotting flag at forecast time. Damage includes utility, engagement intensity may confound this association, and the geometry cannot establish an opening or actual perception.

### Firearm hits without a replay spotting flag

Rerun blastray16.py, then blastprior16.py, gunlabels16.py, blastgun16.py, blastspot16.py, blastorder16.py and blastpair16.py (CUDA). The new comparison selects the nearest blast in the preceding two seconds within 244 units of the smoke center. This removes six off-ray controls beyond the largest possible radius for a 100-unit near classification. The prior audit retains the original definition. Gun labels reparse all 83 development and extra demos. The earlier of firearm and other damage exactly reproduces the pooled labels.

[All 16 near-ray hits](development/blastgun.csv) involved firearms. [Recent fighting](development/blastprior.csv) was more common near blasts. Among mid-age smokes with neither endpoint firing and no damage exchanged in two seconds, four of ten near opportunities had firearm damage, across only five windows. On 1,298 eligible rays with team and map separation, adding blast proximity to the smoke center improved one-second firearm Brier from 0.081119 to 0.080080 after controlling for recent combat, aim, spotting and smoke age. Adding ray distance gave 0.080336.

[Directed replay spotting](development/blastorder.csv) was absent for all 57 near and off-ray opportunities from the cutoff through the next second or round end, requiring both players alive at each measured tick. A positive control in the same demos found flags on 589/916 otherwise clear rays, excluding one incomplete sequence. A missing flag cannot distinguish shooting through smoke from seeing through an opening. Future ticks are diagnostic labels only.

[First-pair log loss](development/blastpair.csv) improved from 1.90282 to 1.89866 with smoke age, multiplicity and the near-ray feature. Round Brier moved from 0.153324 to 0.153320 on held-out teams and maps. The interval includes zero. Keep the incumbent.

### When aim and firing history matter despite estimated obstruction

Run hiddenfire16.py and gunties16.py after gunlabels16.py. With a target within five degrees and a smoke crossing on otherwise open rays, [firearm damage within half a second](development/hiddenfire.csv) occurred in 49/144 cases after recent shots versus 38/357 without. The line of sight can change before the hit. [Of unique first damage and first credited opposing elimination pairs](development/gunties.csv), the same ordered pair accounted for 2,167/3,004 firearm cases versus 71/270 other cases. This includes 1,004 same-tick firearm matches.

Run gunrace16.py --utility then gunpool16.py --utility on CUDA, followed by gunvalue16.py and gunparts16.py. Separate firearm from other damage, including unknown weapons, across all 50 directed pairs plus no event in five seconds. Split tied mass equally over pairs then within each pair. Compare with one pooled damage model. Add angular alignment interactions with recent shooting, damage and sight history when current potential sight and recorded spotting are absent. Rotate the additional history among live teammates on both sides while preserving current geometry. A fold-trained conditional round model values each potential hit type. The pooled adjustment holds type proportions fixed at the split model prediction, with the incumbent forecast as the no-hit reference.

[On held-out teams and maps](development/gunvalue.csv), pooled histories reached round Brier 0.153297 versus 0.153324 for the incumbent, improving 12/16 series. Calibration error worsened from 0.023232 to 0.023627 and damage Brier rose slightly. Separating hit types reached 0.153315. [Changing the predicted pair distribution](development/gunparts.csv) explained 0.000026 of the 0.000028 gain when changing total hit risk first. The full gain stayed positive leaving out any one series, but its series interval crossed zero, as did the comparison with rotated histories. Keep the incumbent. [Leetify's radar timing analysis](https://leetify.com/blog/enemy-actually-spotted/) motivates studying alignment immediately before estimated sight opens.

### Separating which side hits first from which players interact

Run gunaudit16.py, preaimbins16.py and lead16.py. Holding total damage probability fixed, the [hidden-history adjustment](development/gunaudit.csv) improved map-transfer Brier by 0.0000256. Dust2 accounted for 60% of the gain. [Newly visible pairs](development/preaimbins.csv) previously aligned within five degrees landed firearm damage before the opponent within half a second in 142/410 cases versus 217/768. Matching current angle, scope, firing, side and range reduced that comparison to 115/316 versus 116/316. Current alignment may itself reflect earlier preparation.

Inspired by [Dignitas on holding angles](https://dignitas.gg/articles/cs2-how-to-hold-angles-like-pros), project the opposing bearing a quarter second using the prior half-second of movement with the observer origin fixed. [Forward and mirrored projections](development/lead.csv) both scored 0.18312 versus 0.18269 static on held-out teams and maps. The stationary-holder and moving-target subset contains just 193 cases.

Run preaim16.py --utility on CUDA, checkpreaim16.py and aimparts16.py. [Adding prior aim](development/preaim.csv) did not beat current aim or the 1.5-second lag. The rotation keeps target opening status fixed and changes only 369 of 2,798 opening alignments across training and development. [Further decomposition](development/aimparts.csv) fixes total hit probability, changes attacking side first, matches both player marginals using iterative proportional fitting, then changes pair odds. Of the hidden-history gain on held-out teams and maps, 0.0000240 came from which side hit first, 0.0000020 from individual player probabilities and −0.0000004 from specific pair odds. The earlier pair adjustment included team direction. This ordering matters, and the result provides little evidence for extra winner information from exact matchups. Keep the incumbent.

### Survival after opening fire and the role of nearby engagements

Run escape16.py and escapeview16.py. [Return-fire timing](development/escape.csv) matters. In 128 of 213 teammate replies after nonfatal opening firearm damage, the original victim had already died. [Survival by estimated sight](development/escapeview.csv) uses only players alive at forecast time, excluding three openings from the unrestricted damage search. Victims of nonfatal hits survived two seconds or until round end in 28/103 attacker-only sight cases and 101/268 mutual sight cases. These realized groups are selected by future events.

Inspired by [Dignitas on retreat after contact](https://dignitas.gg/articles/strat-talk-throttling-down-de_train-ct-side-train-guide), run covermotion16.py with embreex. Cross each endpoint's current and previous positions to test which movement alone could interrupt a static torso ray. All same-frame tests reproduced the cached rays. [After recent damage](development/covermotion.csv), 26/48 targets survived five seconds when target motion alone interrupted the ray versus 22/33 when attacker motion alone did. These samples cannot establish the effect of retreat.

Run gunrace16.py --early --utility on CUDA, then covervalue16.py and covercheck16.py. Forecast the first firearm hit when it precedes other damage within three seconds, sharing ties. Conditional models estimate six outcomes crossing victim death timing (immediate, delayed or no death within two seconds) with attacker survival over the same period. Fold-trained round values integrate over predicted hits. Only the change from adding context to direct pair features adjusts the incumbent.

[Support features](development/covervalue.csv) count other opponents each endpoint could see and other opponents who could see each endpoint, now and half a second ago. They improved round Brier from 0.151589 to 0.151515 on team transfer and from 0.153324 to 0.153267 on team and map transfer. Crossing historical positions added little. Matching both player margins with simpler pair odds gave almost identical results. [The transfer gain](development/covercheck.csv) concentrated in 1,236 windows with nonzero contributions from pairs with additional sightlines. Correct assignment beat rotating support among teammates by 0.000070 on team and map transfer, but the comparison with pooled team support remains uncertain. Calibration error rose from 0.023232 to 0.023664. Keep this as a candidate after extensive development search.

### Which extra sightlines matter?

After covervalue16.py, run coveraudit16.py, coverroles16.py, rolecheck16.py and covertime16.py. [Removing one direction at a time](development/rolecheck.csv), the most consistent loss came from omitting whether another teammate of the predicted attacker could also see the victim. Keeping this feature improved round Brier by 0.0000175 on held-out teams and maps and helped in 13/16 series on both splits. The [full support model](development/coverroles.csv) scored 0.153267. Adding weapon readiness and alignment of the additional observers scored 0.153270. Rotating those attributes among live teammates while preserving sight counts scored 0.153269. No clear evidence yet for identifying the helper through readiness.

[Time controls](development/covertime.csv) duplicated the mean of both frames to preserve regularization or randomly reversed the order within windows. These scored 0.153289 and 0.153299–0.153308. [The ten largest changes](development/coveraudit.csv) accounted for 91% of the gain against pooled team support on map transfer. This concentration and repeated search limit generalization. A [divided attention check](development/divided.csv) inspired by [crossfire commentary](https://cs2lore.com/blog/game-mechanics/cs2-positioning-trading-guide) found just 13 similar-angle and similar-range cases where a player saw two opponents and a teammate covered only one. Run divided16.py. There is too little evidence to infer target prioritization.

Rebuild viewer16.py and open the local visibility.html. Select an opposing pair to see the predicted opening firearm hit, its contribution to the support adjustment, the remaining pairs and clipping. Arrows identify additional estimated sightlines at both frames. The fitted model uses counts. The arrows show which players contributed to those counts and do not identify individual causal effects. All 12,396 packed forecasts reconciled within 1e-8.

### Is the model detecting coordination or an engagement already underway?

Run coverfast16.py, sharedbins16.py and focuschoice16.py. [All ten largest changes](development/coverfast.csv) from pooled to assigned support on held-out teams and maps preceded firearm damage within 250 ms. Eight preceded a death within half a second. These future events define diagnostic groups only. [With exactly two observers seeing one opponent each](development/sharedbins.csv) and at least two live opponents, enemy-first deaths within one second occurred in 25/55 shared-target cases versus 12/25 distinct-target cases. Some windows contribute both teams.

Inspired by [research on focus fire in multi-agent games](https://www.mdpi.com/1424-8220/26/11/3413), compare [observed damage concentration](development/focuschoice.csv) against independent uniform choices from estimated visible opponents. In 405 historical team half-seconds with exactly two attackers damaging one opponent each, 126 had both damaged targets visible at interval start. The attackers hit the same opponent 74 times against 73.5 expected. Only six cases offered both attackers multiple visible choices. Damage includes utility and visibility can change within a bin. These counts cannot establish deliberate focus fire.

Run shared16.py and sharedcontrast16.py after covervalue16.py. [The additional observer feature](development/sharedcontrast.csv) gained 0.0000175 round Brier over removing it on team and map transfer. Just 108 windows with any shared target accounted for 0.0000143 of that gain. Rotating other observers' counts across live targets for each candidate attacker gave a similar contrast. Restricting rotations to targets with identical two-frame visibility to that attacker reduced the gain to 0.0000071 with an interval spanning zero. [Observer continuity](development/sharedsight.csv) reached 0.153264 but failed to beat shifting historical observer identities convincingly. Keep the incumbent. Most evidence concerns imminent danger, with limited support for learning specific coordination.

### Anticipating openings around cover

Run projectray16.py, projectionbins16.py and lateral16.py with embreex, then projectaudit16.py. Extend the last half-second of horizontal movement for 0.25 and 0.5 seconds, capping displacement at 125 units per half second. Freeze a player if the eye or torso path crosses the static mesh. The projection ignores floor changes, body clearance and future utility. [Historical checks](development/projectionbins.csv) found 639 of 1,618 actual torso openings with the half-second projection. Only 46% of predicted openings occurred. Use this as a feature.

[For currently blocked pairs](development/projectaudit.csv) with aim within 15 degrees and no recent pair damage, one-second firearm hit rates were 191/840 when only forward projection cleared versus 16/274 when only reversed motion cleared. Inspired by [Tokey et al. on corner geometry](https://doi.org/10.1145/3649921.3650002), a [lateral reflection control](development/lateral.csv) preserved radial motion and excluded obstructed movement paths. At half-second projection and within 15 degrees, including recent combat, rates were 136/594 versus 21/277. This comparison uses replay geometry and cannot measure client latency.

Run projecthit16.py --utility on CUDA, then projectscore16.py and projectmix16.py. Compare speed and approach controls with extrapolated and reversed rays, including current aim and smoke interactions. The late model trains on examples without eligible damage in the first second. Integrate its predictions with modeled early survival at inference. [One-second first damage Brier](development/projectscore.csv) improved from 0.190012 to 0.187445 on team and map transfer. Reversed motion scored 0.189912. Conditional damage Brier in seconds one to three worsened from 0.295985 to 0.296264. Later gains remain unproven.

[Adding only the early change to the support forecast](development/projectmix.csv) reached round Brier 0.151488 on teams and 0.153237 on teams plus maps. Fixing the first-hit probability of each side reduced the latter gain from 0.000030 to 0.000011. Both intervals include zero. Calibration error on map transfer rose to 0.023691. Treat the combination as exploratory.

### Which movement options open a sightline?

Run mixaudit16.py to [audit the previous early forecast](development/mixaudit.csv). On held-out teams and maps, 100 of 12,396 windows with the largest forecast changes accounted for 77% of its improvement over the incumbent. Incremental gains over support were concentrated on Mirage and Nuke.

Inspired by [CoverNet](https://openaccess.thecvf.com/content_CVPR_2020/papers/Phan-Minh_CoverNet_Multimodal_Behavior_Prediction_Using_Trajectory_Sets_CVPR_2020_paper.pdf), run pathbins16.py and pathweights16.py with embreex. For each player project stopping, continuing or turning 45 degrees either way. Check historical eye-to-torso rays one second later among pairs surviving to that point. [Any of 16 combinations](development/pathbins.csv) covered 53% of 2,223 openings versus 30% for straight movement. This measures static geometry only.

Fit nearest endpoint frequencies in 40 speed and movement-relative-to-yaw bins using training series only. [On held-out teams and maps](development/pathweights.csv), assigning both players their own motion probabilities scored 0.004839 Brier versus 0.004869 uniform, 0.004912 retaining only the viewer's assignment, 0.004892 retaining only the target's and 0.004964 rotating both within live teammates. The model underestimated openings at 0.327% versus 0.555% observed. Assignment helps estimate geometry. These tests cannot identify conscious reactions.

Run pathgrid16.py with embreex, pathhit16.py --utility on CUDA and pathscore16.py. Use uniform votes at 0.5, 1 and 1.5 seconds with current aim, obstruction and smoke interactions. [Three-second first damage Brier](development/pathscore.csv) fell from 0.381263 with speed features to 0.375949 on team and map transfer, improving 15 of 16 series. Straight extrapolation at matching horizons scored 0.377509. Applying the grid at both stages gave round Brier 0.153279 versus support at 0.153267. Keeping the prior early projection and using the grid only for seconds one to three scored 0.151475 on teams and 0.153222 on teams plus maps. The latter gain over the prior early forecast was 0.000015 with series bootstrap interval from -0.000036 to 0.000068. Straight extrapolation scored 0.153212 and grid calibration error rose to 0.023828 versus 0.023232 for the incumbent. Keep these development results exploratory.

### What happens after an opponent first appears?

Run turnonset16.py. Within each observer's sampled history, compare the first single visible opponent with a hidden one at the same time. Hold both bearings fixed and match initial angular error and preceding half-second turn within five degrees, distance within a factor of 1.5. [Across 415 matches](development/turnonset.csv) the median extra turn toward the visible opponent was 0.004 degrees. When both started at least ten degrees off-axis, 19 of 47 observers turned at least ten degrees toward the visible bearing versus 13 toward the hidden one. Only observers surviving that half-second qualify. The same turn can count toward both bearings.

Run firstturn16.py. After two samples without an estimated visible enemy, require exactly one at half a second before cutoff and both players alive at cutoff. [For opponents initially at least ten degrees off-axis](development/firstturn.csv), reducing the angle to the original bearing by at least ten degrees preceded firearm damage to that opponent within the next second in 28/63 observations versus 11/70 otherwise. The corresponding team won 34 versus 31.6 expected and 30 versus 30.0 expected under the incumbent. Many more large turns ended with the target still visible and within ten degrees of aim (39/63 versus 15/70). Within that subset the hit counts were 24/39 versus 7/15. Starting angles differ, windows can share rounds and exposure is a replay estimate using map geometry, field of view, smoke and flash masks. These associations cannot establish intent or a causal effect on wins.

[Hampshire and Tyndall's FPS eye-tracking pilot](https://eprints.chi.ac.uk/id/eprint/7732/) motivated checking whether players switch back to a previous aim target. Run switchcount16.py. [Only one observer](development/switchcount.csv) switched back across three half-second samples with two opponents visible at cutoff. No such cases had two continuously visible opponents. Aim direction cannot establish gaze and these data are too sparse for this comparison.

Run pathlearn16.py --utility on CUDA and pathscore16.py --learned. Estimate movement frequencies separately inside each training fold from one-second historical displacements. Use the current heading and speed to weight each player's four alternatives at all three horizons. Rotate weights among live teammates while retaining actual positions, candidate paths and current visibility. [Three-second first damage Brier](development/pathlearn.csv) on team and map transfer was 0.376488 versus 0.375949 uniform and 0.376668 rotating both endpoints. Applying learned weights only in the later stage with the old forward projection in the first second gave round Brier 0.151461 on teams and 0.153207 on teams plus maps. The latter improved on the incumbent by 0.000117 across 12/16 series but calibration error rose to 0.024106. Swapping both assignments yielded 0.151444 and 0.153185 respectively. Both paired intervals against swapping include zero. The combined gain cannot be attributed to individual movement weights.

### Turning, breaking sight and regrouping

Run breaksight16.py. Of 886 single-opponent onsets after two empty samples, only 535 retained both players at the cutoff. For 313 with the incoming torso ray initially clear, [freezing one endpoint at a time](development/breaksight.csv) helps distinguish whose movement could block it. Incoming firearm damage in the next second occurred in 72/164 cases clear at both samples, 8/48 when only observer movement sufficed to block it, and 10/68 when only opponent movement sufficed. This is static geometry among survivors. The data give little evidence for a distinct benefit from being the player who moved.

Inspired by [mid-round guidance on preserving a player advantage](https://boosteria.org/guides/play-mid-round-cs2-tactics-decision-making), run regroup16.py. Select actors who exchanged damage in either direction with exactly one currently living opponent 0.5 to 2 seconds before cutoff. Measure whether the actor closed at least 25 units toward the frozen position of their nearest surviving teammate in the final half second. [With a numerical advantage](development/regroup.csv) 11/78 closing actors died within two seconds versus 42/294 others. Only four closing actors still had estimated sight of that opponent at both samples. At parity the counts were 11/179 versus 71/627, but closing actors started the forecast healthier and won fewer rounds than predicted. Position, equipment and encounter selection limit interpretation.

Run lockhit16.py --utility on CUDA, then pathscore16.py --lock. The forward projection baseline already uses coarse turn history. Add precise current aim and recent visibility onset, then add the change in aim error to the opponent's previous torso position in both directions. Compare rotating these additional responses among each observer's live opponents, optionally preserving estimated current visibility. The latter reassigned 80 of 185 large acquisitions across the full development training and scoring pool.

[On held-out teams and maps](development/lockscore.csv), adding turns worsened one-second damage Brier from 0.186989 to 0.187522, improving just 4/16 series. Visibility-matched rotation scored 0.187384. With the later stage fixed at speed, round Brier worsened from 0.153260 to 0.153273 on map transfer and from 0.151490 to 0.151504 on teams. Map calibration error reached 0.024073. Keep this as a diagnostic.

Run viewer16.py --turns after scoring to inspect any live opposing pair in the local viewer. The new navigation button finds turns of at least ten degrees toward an initially visible opponent. It displays initial error, error after rotation with both positions frozen, and final error at actual positions. The comparison sums the 50 directed changes from the precise model to the turn model before clipping. It illustrates how a refit can move forecasts even when average performance deteriorates.

### Can a teammate reach the killer?

[Dignitas on repositioning](https://dignitas.gg/articles/cs2-how-to-hold-angles-like-pros) motivates looking at the future exposure of an attacker to a second opponent. Run traderank16.py. Among 645 unique first deaths within a second with at least two potential responders, 104 had a credited teammate trade within two more seconds. [Ranking by projected torso exposure](development/traderank.csv), breaking ties by distance to the killer, picked the actual responder in 82/104 versus 69/104 by distance alone. With all candidate torso rays currently blocked it picked 64/80. This diagnostic conditions on a known trade and first pair.

Run pathtrade16.py on CUDA after pathgrid16.py and fallvalue16.py. For each possible first killer and victim, predict four possible responding teammates or no trade. Condition training on the same resolved first-loss labels as fallpair16.py, excluding ambiguous order. Count a trade when a different teammate alive immediately before the trade tick kills the attacker within two seconds, allowing intervening deaths. Both deaths must fall within the five-second label window, so late first kills have less time. The forecast mixes over predicted first-pair probabilities, assigning remaining mass to no qualifying trade. Unresolved sequences count as negatives for this composite outcome.

[Across all 12,396 development windows](development/pathtrade.csv), forward exposure reduced trade Brier from 0.030410 to 0.030187 on held-out teams and maps and from 0.030389 to 0.030148 on held-out teams. The base includes speed, aim, current torso geometry, replay sight estimates and proximity. Moving only the attacker scored 0.030345 on map transfer, moving only the helper 0.030293 and pooling projections across eligible helpers 0.030237. Projections approximate static rays and cannot identify intended retreats or predict future smoke gaps.

Run tradeisolate16.py. [Holding trade probability fixed for each first pair](development/tradeisolate.csv), the gain in Brier for the exact triple versus rotating exposure among eligible helpers was 0.000061 with series interval −0.000031 to 0.000190 on map transfer. Predicted trade frequency was 3.16% versus 3.38% observed after weighting. Responder assignment remains uncertain.

Run tradeblend16.py. Fit the conditional round model with a signed trade indicator on training rows and integrate over predicted trade probabilities at inference. [Centering the change against uniform pairs](development/tradeblend.csv) reached 0.151575 on teams and 0.153301 on teams plus maps versus incumbent 0.151589 and 0.153324. The latter gain interval spans −0.000010 to 0.000057. Calibration error improved to 0.022800. Applying the full uncentered change worsened map Brier to 0.153352. Keep the incumbent.

### Which pair is about to fight?

Run tradelag16.py. [The recorded trade rate](development/tradelag.csv) drops from 122/875 for first eliminations within one second to 77/1,090 after three seconds. The five-second label cutoff shortens follow-up. Allowing half a second for every reply and excluding first losses beyond 4.5 seconds gives 40/875, 48/1,388 and 28/849 across the three bins. These groups include players with no surviving teammate. A trade need not be the very next kill.

Inspired by [Narayanan et al. on event timing and type](https://arxiv.org/pdf/2103.04647), run timedtrade16.py on CUDA, then timeassign16.py and timedscore16.py. Fit a three-class first-loss clock for each ordered pair using current health, equipment, recent fire, aim, past sight, distance, speed and projected exposure. Fit separate responder models for first losses in seconds 0–1, 1–3 and 3–5. Integrate over predicted times and first pairs at inference. Actual times and identities only select training labels and diagnostic groups.

[Across all windows on team and map transfer](development/timeassign.csv), timing Brier including no resolved first pair fell from 0.402675 with training frequencies to 0.375514, improving in all 16 series. The 151-class pair and time forecast scored 0.431950 versus 0.433083 after sharing timing within each attacking side. A stricter control uses iterative proportional fitting to preserve every killer–victim, killer–time and victim–time probability. That shrank the gain to 0.000045 [0.000026, 0.000064], positive in 14/16 series. The corresponding team-only gain was 0.000042. This is small evidence for specific matchup timing on development data.

[The extra timing model](development/timedscore.csv) worsened trade Brier from 0.030187 to 0.030251 on team and map transfer. Adding signed early and late indicators to the trade-conditioned winner model reached 0.153313 versus 0.153301 untimed and 0.153324 incumbent. Team-only Brier was 0.151582 versus 0.151575 untimed. No clear win gain. Splitting just 356 development trades limits precision.

Run viewer16.py --turns --timing to see the selected direction's first-pair probability and conditional timing and responder probabilities. The timing experiment is separate from the displayed round forecast.

### Joint forecasts of the first elimination and its timing

Following [Cervone et al. on competing actions in tracking data](https://arxiv.org/pdf/1408.0777), run jointclock16.py --utility on CUDA, then jointscore16.py and jointaudit16.py. Fit 50 directed pairs across three time bins plus one unresolved category. This includes windows without a death, ambiguous order and missing eligible credit. Compare against reverse and speed controls, plus a 51-class model (flat) with the same projected exposure features and timing fitted separately by timedtrade16.py. Score all development windows.

[On team and map transfer](development/jointscore.csv), joint pair and time Brier improved from 0.431950 to 0.416783, but fitting timing separately scored 0.415582. Ignoring timing in the score, flat improved first-pair Brier from 0.413535 to 0.394145. [Changing only the overall event probability](development/jointaudit.csv) accounted for 0.017854 of that 0.019390 gain. Changing only within-side pair assignments gained 0.001262, improving 14/16 series. Event calibration error rose from 0.028820 to 0.042108.

For the winner, sum timing bins, preserve the relative frequencies of follow-up sequences given the first victim side, and recenter the pair adjustment at the updated side probabilities. When changing the overall rate, reserve the existing ambiguous mass and cap the event rate at the remainder. This is approximate because the unresolved definition also includes missing credits. The joint model scored 0.153429 versus 0.153324 incumbent with all components replaced. Flat reached 0.153265 on map transfer and 0.151587 on teams versus 0.151589 incumbent. Timing does not directly enter these frozen round values. Keep the incumbent.

Run retaliate16.py and contacttime16.py. [After damage in the most recent half second](development/retaliate.csv), a return hit preceded a same-direction first kill within one second in 10/24 cases versus 18/100 for repeated hits. Health and visibility differ across groups. [Given the actual first pair](development/contacttime.csv), adding role-specific recent damage counts worsened timing Brier from 0.472205 to 0.473077. Redistributing damage over time while preserving role and time totals only changed features for 106 of 3,353 pairs.

### Who takes the next fight after a kill?

Run flataudit16.py. [The previous flat forecast](development/flataudit.csv) improved on four of eight maps. Its map-transfer gain of 0.000060 had a series interval of −0.000412 to 0.000519. Map calibration error fell from 0.023232 to 0.021247. Nuke and Dust2 made large opposing contributions.

Run secondroles16.py. [Among equal starting rosters](development/secondroles.csv) the opening killer's team won 87/95 times when that player killed again and 128/140 when a teammate followed up. The second event must occur by five seconds from forecast time. These groups depend on future outcomes and share rounds.

Run nextpair16.py on CUDA and nextvalue16.py. For each candidate first pair, exclude the victim and predict the next opposing pair or no eligible reply. Count a repeat kill, a teammate follow-up, a kill of the original attacker or a kill of another member of that side. The last two are opposing responses regardless of delay. Eight unresolved second credits join 2,193 cases without a second death. Later first kills have less follow-up. The model uses pre-cutoff proximity to both endpoints, current aim, replay sight, speed and projected torso rays. Controls reverse both movements or rotate projected rays across teammates alive at forecast time.

[On held-out teams and maps](development/nextvalue.csv), conditional second-pair Brier fell from 0.532394 to 0.527520 given the actual first pair. Across all windows, integrating over predicted first pairs reduced Brier for the first pair and second role from 0.187850 to 0.186985. Rotating projected rays scored 0.187658. These forecasts include the possibility of no eligible two-kill sequence.

Replacing conditional winner values outright scored 0.153349 versus incumbent 0.153324. Adding only the forecast change from including projected rays reached 0.153299 on map transfer and 0.151568 on teams. The exploratory gain on maps was 0.000025 with a series interval of 0.000004 to 0.000049. Keeping the new second-side probabilities but reverting to previous role shares within each side changed Brier by less than 0.000001. There is little evidence of extra win information from distinguishing repeat killers from teammates here. Adding the same adjustment to the support forecast reached 0.153242 but raised map calibration error to 0.024025. Repeated development comparisons limit confidence.

### Rotations and access to plant locations

Inspired by [f0rest on rotations in CS:GO](https://dignitas.gg/articles/news/CSGO/14633/improve-your-rotations-a-csgo-guide-with-f0rest), run rotatecue16.py after arrival15.py. Use site proxies learned from other training demos on the same map for this team-transfer diagnostic. When a teammate first has estimated sight of a T within 650 units of a site after four unseen samples, measure the next two seconds of movement by CTs at least 900 units away without their own sight of an enemy at onset. Match against no-onset windows by fold, map, site, time, prior movement and distances. [Across 53 matched onset windows](development/rotatecue.csv) their change in progress exceeded controls by 33.4 units, positive in 10/13 series. Earlier changes were similar in the two groups. Survival selection, other information and reused controls limit interpretation. Replay visibility cannot establish communication.

For map transfer, run priorzone16.py, zonepush16.py and zoneauditprior16.py. Only use plant locations from previously completed rounds of the same replay. While a single living T carries the bomb before planting, select the prior location closest to that carrier by directed navigation distance. Fall back to direct distance for unreliable navigation matches. This is an online estimate on an unseen map with prior round history. Early rounds without a known location keep the incumbent forecast.

[Among 7,793 eligible windows](development/zonepush.csv), adding the carrier's route distance and progress plus both teams' positions relative to that location improved ten-second plant Brier from 0.046777 to 0.035765 on team and map transfer, improving 15/16 series. The baseline already includes carrier state, recent plant-zone flags, visibility counts and team context. [Outside the zone over all five recent samples](development/zoneauditprior.csv) Brier fell from 0.044286 to 0.032141. Plants five to ten seconds away contributed 0.007409 of this gain. With all ten alive there were only 22 positives in 3,394 windows. Adding teammate progress and assigning recent CT observations did little. Weighting the plant probability change by the modeled win difference between future plant and no plant worsened overall map round Brier from 0.153324 to 0.153470.

Run zoneactor16.py --test for the CPU initialization check, then run without flags and with --maps on CUDA. Compare individual distances and progress with teammate reassignment, sight and inventory alone, and the unchanged model. The landmark is selected at cutoff and intermediate half-second distances are interpolated. These are inputs for a single forecast at cutoff.

### Checking the plant and rotation results

Run zonegap16.py. [The 351 observations with the carrier already inside a plant zone](development/zonegap.csv) contributed 80% of the round Brier loss on map transfer when applying the earlier plant correction. The 120 downward corrections in this group averaged −2.62 percentage points while the incumbent underestimated T wins by 8.59 points. Earlier plant locations can be poor proxies for current access.

Run checkadapter16.py --zoneactor and zonescore16.py after the initial GPU comparison. [The neural mixture](development/zoneactor.csv) worsened on both splits against the empty adapter. [Adding only the difference from teammate reassignment to the incumbent](development/zoneactorscore.csv) scored 0.153275 versus 0.153324 on map transfer, but 0.151593 versus 0.151589 on teams. Among 6,714 stable roster and carrier windows both intervals include zero. Interpolation could mix in historical dead positions, and cycling teammates frame by frame could break trajectories and sight interactions. All inputs were available at cutoff.

For a stricter comparison regenerate priorzone16.py, then run zoneactor16.py --exact with and without --maps and zonescore16.py --exact. This uses five measured frames and recomputes interactions after moving entire trajectories separately among surviving defenders or surviving attackers who never held the bomb in those frames. The landmark still uses the carrier at forecast time.

### Sight over the planted bomb

Inspired by [Dignitas on Mirage postplant positioning](https://dignitas.gg/articles/blogs/CSGO/12975/how-to-execute-on-a-on-mirage), run guardray16.py with embreex and guardscore16.py. Place a hypothetical crouched torso 31 units above the recorded planter position. Trace from each living attacker's estimated eye over three postplant samples, checking static geometry, viewport, smoke and flash. Compare four horizontal offsets of 200 units. These locations may be inaccessible and the planter position only approximates the bomb.

[Among 1,671 postplant windows with no active defuse](development/guardscore.csv), 64 had a sampled defuse start within five seconds. The Brier score for the first defender to attempt a defuse or none improved from 0.068559 to 0.065647 on team transfer and from 0.069935 to 0.067573 on team and map transfer. The latter interval includes zero. Gains against offset locations were uncertain on both splits. Adding the corresponding round-model difference to the incumbent worsened map Brier on these windows from 0.083230 to 0.085262. Keep this diagnostic separate from the deployed forecast.

### Measured trajectories and postplant approaches

[The five-frame reassignment test](development/zoneexactscore.csv) improved map-transfer round Brier from 0.153324 to 0.153286 when adding the difference between actual and swapped defender trajectories. Team transfer improved by 0.000010 with an interval spanning zero. The map gain was uncertain among stable carriers and rosters, and the full change against the empty adapter worsened Brier on both splits. [Restricting the plant correction](development/zonegate.csv) to the 7,442 windows outside the current plant zone still worsened map Brier by 0.000029. Run zonegate16.py for the sensitivity analysis.

Run guardcontact16.py after guardray16.py. Among 29 defenders who crossed inside 350 units of the bomb over a second, [attackers covering a hypothetical defuser](development/guardcontact.csv) damaged the approaching defender in 1/11 pairs within three seconds versus 6/59 other pairs. Only one of these 11 potential guards had estimated sight of the actual defender.

Following [Xenopoulos et al. on directed navigation distances](https://arxiv.org/pdf/2011.01324), run approachray16.py with embreex and approachbins16.py. At each postplant cutoff, follow a shortest directed path from each defender to the recorded planter position. Project standing torso positions 125, 250 and 500 units along the path, stopping at the destination. Check static geometry, current viewport, smoke and flash for every live attacker. Compare direct interpolation. Navigation centers approximate routes and may cut corners. These are hypothetical paths, with no evidence the defender intended to take them.

[Among currently hidden pairs](development/approachbins.csv), an attacker hit that defender within three seconds in 48/265 cases where only the route predicted exposure, versus 22/328 where only the straight line did. With the defender already closing by over 75 units in the preceding postplant second, counts were 10/40 and 1/42. The groups differ in distance and include multiple players per window.

Run approachhit16.py --utility on CUDA then approachscore16.py. [On team and map transfer](development/approachscore.csv), route exposure changed three-second first damage Brier from 0.472526 to 0.471916 and first defuse attempt Brier from 0.067073 to 0.066002. Intervals against straight paths and teammate reassignment included zero. Adding the damage forecast difference weighted by conditional hit values worsened overall round Brier from 0.153324 to 0.153379 on map transfer and from 0.151589 to 0.151642 on team transfer. Do not apply this change.

### Do defenders follow one another or move toward a common objective?

Run retakefollow16.py. Among [2,090 pairs across 938 postplant windows](development/retakefollow.csv), the nearer defender's direction in the first second aligned with the farther defender's direction in the second at 0.101 versus 0.104 in reverse. Both defenders survived those two seconds. Similar movement can reflect shared paths to the bomb.

[HLTV's analysis of saving](https://www.hltv.org/news/35622/saving-how-bad-is-it) motivated a test of equipment, cash and time remaining. After approachray16.py, run retakelabel16.py, retakepairs16.py and retakerisk16.py. The first script reads future replay positions solely for scoring and training labels, including windows without a subsequent snapshot. For each living defender at a cutoff without active defusing, classify the next five seconds as closing at least 250 units toward the planter's recorded position, moving at least 250 units away, smaller net change, elimination or unavailable endpoint including round end. Movement away may indicate repositioning or bomb avoidance. Intent to save is unknown.

The base includes distance, directed route length, equipment for defusing, health, surviving counts and a time margin assuming 230 units per second. Add cash and equipment value, then individual approach over up to two seconds, half-second speed and current facing. Compare with cycling the same measurements among surviving teammates. The last model adds two seconds of potential sight in both directions with map, viewport, smoke and flash estimates, plus projected exposure on the route. The opponent control cycles living attackers covering the projected path while keeping exposure counts unchanged. All views are replay estimates. Defenders may have no knowledge of who is watching them.

Average five-class squared errors across living defenders before weighting windows. For round forecasts, fit training-fold winner log odds on shared state and observed fractions advancing and withdrawing. Apply only the difference in predicted fractions between two models at evaluation, weighted by those coefficients, to the incumbent log odds. This exploratory adjustment can double count evidence and cannot measure causal effects.

[Across 1,671 development windows and 3,505 defender observations](development/retakerisk.csv), the full five-class score improved from 0.605397 to 0.550477 on team and map transfer, improving all 16 series. Own movement scored 0.567080 versus 0.590731 using teammates' movement. Adding sight accounted for another 0.016603, with 0.010939 coming from elimination alone. Assigning sight to other teammates scored 0.554531. Swapping the attacker covering the route scored 0.551942, an uncertain difference. The complete adjustment moved round Brier from 0.153324 to 0.153279 and team-only Brier from 0.151589 to 0.151561. Both intervals include zero. Retain the incumbent.

[Within the same window](development/retakepairs.csv), require two seconds since planting, start with pairs differing in projected route exposure, then progressively match current bomb distance within 300 units, kit possession and prior two-second progress within 100 units. Across the remaining 68 pairs in 53 windows, the exposed defender died 25 times versus 3 for the teammate. They withdrew 1 versus 5 times. This association may reflect current contact or different positions. Pairs reuse defenders. Among 200 pairs matched on distance and kit with prior progress differing by at least 150 units, the one closing faster advanced another 250 units in 53 cases versus 23 for the teammate.

### Is danger already visible, and who converts it?

Run routehidden16.py and rerun retakerisk16.py. After excluding both defenders if either had estimated sight in either direction with any attacker in the last two seconds, [45 matched comparisons in 36 windows](development/routehidden.csv) remain. The exposed defender died 13 times versus 3 for the teammate, with advances of 8 versus 9. Deduplicating exposed defenders leaves 12 deaths. In the 11 cases with alternative attackers available, a covering attacker earned 4 kills versus 4.62 expected under uniform selection. The broader hidden group yielded 51 of 81 versus 31.73 expected. These comparisons are descriptive and differ in position and team composition.

[Adding the number of attackers covering a projected route](development/retakerisk.csv) to current and recent sight, movement and state improved five-class Brier on held-out teams and maps from 0.557217 to 0.550079. Team transfer improved from 0.551052 to 0.544371. Both improved in 14 of 16 series. Adding overlap with recently visible enemies did not help. Regressing winner log odds on all predicted outcome fractions relative to smaller net movement (winner_all) worsened the incumbent on both splits for the coverage adjustment.

Run routefall16.py --utility on CUDA and routevalue16.py. Forecast the first unique elimination within five seconds by a currently living opponent, with an unresolved category including ties, absent events and other deaths. Include two seconds of estimated sight in both directions and compare projected exposure with straight paths, teammate rotations and a variant restricted to previously hidden pairs. Test independent killer and victim identities conditional on side. Estimate training-fold round values with shared state, killer side, kit involvement and loss of the last kit. Apply the expected value difference to the incumbent only after planting.

[Across 1,692 windows with 509 resolved events](development/routevalue.csv), map-transfer pair Brier changed from 0.525771 to 0.524197 against a model without projected route exposure. The incumbent joint forecast scored 0.508906, with slightly different training targets for ambiguous sequences. The independence control scored 0.524070. Adding the route versus base adjustment worsened map-transfer round Brier from 0.153324 to 0.153387. Keep the incumbent.

[Refrag's retake guide](https://refrag.gg/blog/reclaim-control-5-tips-to-improve-your-retakes-in-cs2/) suggests waiting for grouped teammates to make contact. Run groupfirst16.py. Two seconds before cutoff, require at least three players and one whose nearest teammate is at least 150 units farther away than anyone else's nearest teammate. Compare onsets of estimated visibility on successive half-second frames. [Only three postplant defender windows](development/groupfirst.csv) showed distinct contact times for both groups in either direction. Only 13 windows across both sides and all phases showed a distinct order without intervening deaths. This sample cannot distinguish which order works better.

### Which teammate do players move toward after contact?

Run contactgroup16.py. At the first sampled enemy sightline to a teammate within a four-second history, freeze the teammate's position and a second teammate's position. Require the responder and second teammate to have no estimated sight in either direction with an enemy through that point. Match the two distances from the responder within 300 units and the preceding second of progress within 50 units. Subtract the prior difference from the responder's subsequent difference in closing speed. Sightlines account for geometry, viewport, smoke and flash. No evidence establishes what the responder knew.

[Across 1,915 comparisons in 761 windows](development/contactgroup.csv), the responder closed 6.52 units per second faster toward the newly exposed position over the following two seconds after accounting for prior movement. The difference was positive in 15 of 16 series. Tightening the distance and progress limits to 150 and 20 gave 4.75 units per second. Requiring both comparison teammates to survive gave 3.30. The main comparison excludes 67 responder deaths. Shared routes, other cues and repeated responders could explain the association.

Run contactorder16.py. Aggregate the one-second comparisons by side, using only history through the forecast cutoff. The common model includes comparison count, timing, prior range and movement, and whether participants have died by cutoff. Add mean signed and positive changes in closing speed toward either frozen location. Refit the next five seconds of team loss order. Reuse conditional round values and scale each side's pair contributions by the new first-loss probability. Reconstructing the incumbent with unchanged probabilities agrees within 1e-10.

[On held-out teams and maps](development/contactorder.csv), common features improved sequence Brier from 0.410154 to 0.408119. Adding movement toward the exposed teammate scored 0.408364 versus 0.408539 toward the comparison teammate. The assignment difference was uncertain. Common features changed round Brier from 0.153324 to 0.153267 on maps and from 0.151589 to 0.151538 on teams. Both intervals include zero. Retain the incumbent.

### Simultaneous crossfire on a projected retake route

Inspired by [Refrag's crossfire guide](https://refrag.gg/blog/what-is-a-crossfire-cs2-teamplay-fundamentals/), rerun approachray16.py with embreex, then routeorder16.py and routescore16.py. Test coverage of the same projected defender location by two attackers and the horizontal angle between them. Independently shift each pair's exposure among distinct samples on the route to preserve its count. Separately rotate exposure among live defenders when combining coverage with movement, kit and proximity. Only postplant forecasts are replaced.

[Of 1,692 development windows](development/routescore.csv), 70 had overlapping coverage and 25 had separation of at least 60 degrees. Coverage counts worsened map-transfer sequence Brier from 0.508069 to 0.513353 including the new history controls. Simultaneous coverage scored 0.513654 versus 0.513946 after shifting. These projections assume the attackers hold their positions and do not establish coordinated crossfire.

### Does a responder turn toward the specific enemy?

Following [work on timing and turn rates in collective motion](https://pubs.aip.org/aip/cha/article/29/1/011102/341767/Detecting-switching-leadership-in-collective), run contactbearing16.py. Find the first sampled incoming enemy sightline to a teammate, with a single enemy who had no prior estimated contact during the sampled history. The responder and comparison enemy have no estimated sight in either direction through onset. Freeze bearings at onset. Match starting angular error within 15 degrees, prior one-second change within 10 degrees and distance within a factor of two.

[Over 3,397 one-second comparisons](development/contactbearing.csv), the responder turned an extra 0.37 degrees toward the exposing enemy. Requiring the two bearings to differ by at least 20 degrees gave 3.87 degrees over 395 comparisons in 300 windows, positive in 13 of 16 series. Among 216 with two prior seconds, the extra turn was 0.42 degrees from two seconds to one second before exposure versus 5.27 after onset. With no intervening deaths it was 4.50 degrees across 196 comparisons. The difference was also present when the exposed player had no estimated return sight. These are exploratory subsets with repeated participants. Shared geometry, shots, movement cues and anticipation remain plausible explanations. The replay cannot establish who communicated.

Run contactpast16.py. Add counts and exponentially discounted peaks of team deaths over four seconds, then counts and peaks of players with incoming and outgoing estimated sight. [On held-out teams and maps](development/contactpast.csv), five-second elimination sequence Brier improved from 0.410154 to 0.405675 with deaths and 0.404344 with sight. Adding matched contact context scored 0.404819 and movement response scored 0.405093. The simple history model improved sequence Brier in 15 of 16 series on both splits. Its round score of 0.153291 versus 0.153324 on map transfer was within uncertainty.

Run allybearing16.py --utility on CUDA then bearingscore16.py. This complementary test starts when a teammate could see an enemy after two samples without team sight, while the responder lacks that sightline. Compare the next half-second turn toward the fixed position bearing with an earlier turn and with responses cycled among live opponents. Hold initial aim and the responder's subsequent direct sight fixed. All inputs end by forecast time. [First damage Brier](development/bearingscore.csv) changed from 0.499696 to 0.499640 on map transfer and 0.497438 to 0.497446 on team transfer. Applying the change in predicted damage probabilities using frozen reaction values gave no clear round improvement. The two sight directions test distinct situations. Neither identifies actual perception.

### Gunfire, damage and turning toward a hidden opponent

Run shotbearing16.py after fireclock16.py. Restrict the contactbearing comparison to onsets 1–1.5 seconds before cutoff. Mark gunfire and damage in the half-second ending at onset and the next half-second. Compare the one-second turn after onset with the earlier turn from two seconds to one second before onset. This is a retrospective comparison. Shots may follow the start of the turn.

[Among 101 matched cases](development/shotbearing.csv) where bearings differed by at least 20 degrees and the exposing enemy fired, responders turned an extra 7.48 degrees toward that enemy after subtracting the earlier difference. Without firing, the difference was −0.19 degrees across 47 cases. The adjusted gap was 8.86 degrees with teammate damage and 5.63 without. The teammate also fired in 75 of 101 cases. Across all 939 matched firing comparisons without the separation requirement, the difference was only 0.31 degrees. This does not establish which sound was heard.

Run hurtaim16.py --utility on CUDA. For each opposing pair in both directions, identify the latest half-second gunfire bin with a subsequent observed turn, requiring the shooter to be outside estimated sight at both bin boundaries. Include who took damage, proximity and subsequent visibility. Compare the turn against earlier turns and reassigned enemies. All inputs end by cutoff. [Adding turns to this cue model](development/hurtaim.csv) changed first-damage Brier on team and map transfer from 0.499656 to 0.499627. Adding the conditional value difference to the incumbent moved round Brier from 0.153324 to 0.153320. Both gains were uncertain.

### Footsteps recorded in the demos

Run demosound16.py on the development demos. The [CS2 event schema](https://cs2.poggu.me/dumped-data/game-events/) lists a step flag, radius and duration under player_sound. [PureSkill's parser audit](https://docs.pureskill.gg/datascience/adx/cs2/csds/changelog/) describes inconsistent coverage across demo sources. Check these recordings individually. Store the last player_sound position, tick lag and radius separately for step and non-step events in each half-second bin, counting unique ticks per source and type. Match all ten players by round-start roster and verify health at forecast time. Keep the firearm and damage streams separate. Missing events cannot establish silence.

Run soundaudit16.py for [coverage and source position checks](development/soundaudit.csv). Across 12,396 scored development windows from 35 demos, 11,342 windows contained steps. All 204,708 populated step bins had a recorded radius of 1,100 units for the last event. For sources alive at both bin boundaries the median distance between the reported source and the position interpolated at that tick was 6.75 units. Interpolation smooths fast turns. These events are emissions. A nearby player may have missed a cue due to obstruction, masking, attention or client audio settings.

Use soundaudit16.py --window 0 to inspect the final two seconds of an anonymous development window. Slots 0–4 are attackers and 5–9 defenders. Each row joins one source with an opposing listener, including sampled sight at bin end, damage by the source during that bin and the listener's turn over the next observed half-second when available. Positive turns reduce angular error to the fixed bearing. Gunfire uses the end-of-bin source position with no recorded radius. Damage can have a different cause from a sound in the same bin. No replay audio is reconstructed.

Run stepresponse16.py. Require one second without a preceding step bin from this source and no estimated sight in either direction over three samples ending at the cue bin. Estimate listener distance at the last event by interpolation. Compare the turn from bin end to the next half-second with a half-second turn ending before the cue bin. Exclude listener deaths from measured turns. In the quiet_hidden subset neither player fired in the cue bin or the next bin, and they remained out of estimated sight at the next sample. Other players could still be audible.

[Within 250 units of the radius](development/stepresponse.csv), turns of at least ten degrees toward the source occurred in 18.0% of 3,376 quiet_hidden pairs just inside versus 14.2% of 4,365 just outside. [Local linear contrasts](development/stepthreshold.csv) use separate distance slopes on either side and adjust for starting angle. Within 150 units of the radius the estimated difference in the subsequent turn was only 0.71 degrees, with a −4.32 degree difference already present in the earlier turn. The adjusted interval crossed zero with a 300-unit bandwidth. These observations cannot establish a hearing threshold.

### Do sound opportunities improve the winner forecast?

Run noiseorder16.py --utility, then repeat with --steps. Begin with contactpast16.py history. Add [shots and damage](development/noiseorder.csv), weighting shot sources by exp(−distance/1200) as a proximity feature. Add [step and other event counts](development/steporder.csv), then pair each step source with living opponents inside its recorded radius. For both branches, measure whether each listener turned toward the frozen bearing over the next observed half-second while the source had been outside their estimated sight at the last two samples. Compare with an earlier turn and another living teammate's response to that source. Aggregate by side and refit elimination order with no events after cutoff. Running uses horizontal displacement of at least 140 units per second without the walking flag, with a 1,100-unit range. The running comparison keeps aggregate sound activity fixed.

Run soundparts16.py to [replace one probability at a time](development/soundparts.csv) for any elimination, first side losing a player, or second loss conditional on the first. Tied mass stays fixed. Run stealth16.py --utility for a [direct round forecast](development/stealth.csv). Hold sampled proximity, walking, speed and team step counts fixed for hidden pairs. Compare step placement with cycling flags among living teammates using bin-end coordinates. Separately compare event-time range using the interpolated listener location with an outer band of 550 units. The adjusted model adds the difference in fitted log odds to the incumbent. All comparisons use development folds.

Adding the two team sound activity summaries to the gunfire model improved five-second elimination sequence Brier from 0.404768 to 0.402654 on team and map transfer, and from 0.402863 to 0.400965 on team transfer. Both improved in 12 of 16 series. The summaries combine steps and other player sounds and may proxy movement. Adding individual step range and reaction features scored 0.403360 on team and map transfer. The running control scored 0.403277.

Substituting only the probability of any elimination improved map-transfer sequence Brier by 0.001446 with a series bootstrap interval of 0.000526 to 0.002432. Substituting only the side of the first loss worsened the score by 0.000149. The full reaction model gave round Brier of 0.153332 versus the incumbent's 0.153324 on team and map transfer and 0.151591 versus 0.151589 on team transfer. The event-time proximity adjustment to the direct round forecast also worsened map transfer. Keep the incumbent. Sound activity helps anticipate a fight more reliably than its outcome in these tests.

### Movement, sound and stopping

Run tempo16.py --utility after noiseorder16.py and its --steps pass. [Against the gunfire and history baseline](development/tempo.csv), step activity improved five-second sequence Brier on team and map transfer from 0.404768 to 0.402827, while other sound activity alone scored 0.404512. Team counts of running, walking, moving slowly, airborne players and landings scored 0.402562. Adding both sound counts to motion scored 0.402570. Matching step cessation to each player's slowing, walking and sight gave no clear advantage over cycling cessation among living teammates.

Against the original readiness model, the full history and motion model improved sequence Brier in all 16 development series on each split. Round Brier moved from 0.153324 to 0.153260 on team and map transfer and from 0.151589 to 0.151515 on teams. Both round comparisons improved only eight series, with intervals spanning zero. Retain the incumbent.

Run soundorigin16.py --utility. [All 3,798 nonstep bins with final radius 1,065 or 1,070](development/soundoriginbins.csv) coincided with health loss, including 3,393 deaths. These are historical events. The radius alone cannot identify what caused the sound. [Controlling for health loss, death and becoming airborne](development/soundorigin.csv), steps still improved sequence Brier from 0.404659 to 0.402833 on map transfer. No reliable round gain emerged.

The earlier noiseorder16.py response features could include the orientation of a listener who died in the response interval, including 878 of 45,332 in-range step pairs before sight filtering. Run liveturn16.py --utility for a stricter test. Require survival through the turn, cycle responses only among survivors and include survival counts. [Adding the observed turns](development/liveturn.csv) changed map-transfer round Brier from 0.153294 to 0.153332. The earlier timing and teammate controls remained inconclusive.

Run stepheight16.py. [When both players stayed hidden and neither fired](development/stepheight.csv), with all sampled static sight rays blocked and vertical separation of at least 64 units, the adjusted turn was 2.02 degrees toward the step at 800–1,100 units versus −0.64 at 1,100–1,400. At shorter ranges it was 0.64 degrees. Most of the difference was horizontal. The rays use the following frame and do not model acoustic paths.

Inspired by [Dignitas on peeking](https://dignitas.gg/articles/cs2-how-to-improve-your-peeks), run walkrelease16.py. After a player stopped walking and moved at least 70 units per second, match hidden opposing pairs with and without a step on side, range, speed, aim and earlier turn. [In 870 matched comparisons within 1,100 units](development/walkrelease.csv), listeners turned 0.92 degrees toward the source versus 0.53 without a step. Excluding sources who fired reversed the difference. Controls can repeat and half-second samples cannot identify precise key release or silent movement.

### Which part of the sequence improved?

Run soundparts16.py --tempo after tempo16.py. [Replacing only the next five seconds' probability of any elimination](development/tempoparts.csv) changed sequence Brier on held-out teams and maps from 0.410154 to 0.402577. All 16 series improved on both splits. Replacing only the first side to lose someone scored 0.410056. Replacing only the conditional second loss scored 0.410582. The apparent movement gain thus comes almost entirely from anticipating whether someone dies. Round Brier with only the first-side replacement was 0.153276 versus 0.153324, with a gain interval of −0.000114 to 0.000220.

### What happens as smoke or flash effects clear?

Run clearcause16.py. For each smoke crossing that disappears between consecutive half-second frames with clear static sight rays, favorable viewport and no estimated flash at both endpoints, recompute both smoke sets at both player poses. Require an observed expiry and intersections with the expired volume at both poses for an expiry-only opening. [Of 390 directed openings](development/clearcause.csv), 386 were consistent with changes in player positions or stance and four with expiration alone. No expiration-only openings occurred in the last half-second. These are changes in the geometric estimate. Actual fading, temporary holes and rendered opacity are unobserved.

Inspired by [Strikeistan's discussion of playing around fading smoke](https://strikeistan.com/blog/cs2-smoke-duration/), run faderace16.py. Require both directions to cross one smoke each of equal age, with the other visibility conditions satisfied. [For 55 pairs at ages 18–23 seconds](development/faderace.csv), the player aiming closer to the opponent dealt damage first within a second in 16 cases, the other player in nine, with one tie. At ages 15–18 seconds only six of 57 pairs exchanged damage. Among the nine late cases where the better-aligned player's ray passed at least 75% of the normalized radius from the center, eight had damage. These small groups cannot determine whether players saw through the smoke.

Run flashresume16.py. [Across 1,754 estimated flash recoveries](development/flashresume.csv), 182 players fired during the half-second ending at the crossing and 211 in the next half-second. The corresponding counts for nearby unaffected teammates were 67 and 81. The difference in changes was 0.86 percentage points, positive in eight of 16 series. Estimated recovery time depends on the replay sampling interval and the reported duration.

Run fadehit16.py --utility on CUDA after smoketest16.py. Add indicators for smoke age below one second and at least 18 seconds to the directed damage model with replay sight history, flash recovery and aim controls. [On map transfer](development/fadehit.csv), applying the difference in first damage probabilities with frozen conditional values changed round Brier from 0.153324 to 0.153315. Team transfer changed from 0.151589 to 0.151584. Comparing against a 13–17 second indicator while keeping the youngest bin fixed gave uncertain round gains on both splits. Treat the small gains as exploratory. Adding current and previous aim interactions for late smoke and previous aim for flash recovery gave worse first damage scores than cycling these aim measurements among living teammates in 13 of 16 series on both splits. The rotation can introduce teammate support information. Keep the incumbent.

### Does a teammate's aim explain the smoke result?

Run fadeslices16.py after fadehit16.py. [Only 133 of 12,396 windows](development/fadeslices.csv) contained an eligible late smoke or flash recovery link. Rotation was possible in 132. Windows with late smoke alone contributed 0.000241 of the 0.000325 map-transfer damage advantage for the cyclic teammate over the observer's own additional aim terms. The models are refit separately, so other windows can change too.

Run fadepool16.py --utility on CUDA. Keep the observer's ordinary aim controls. Compare extra aim terms from the next living teammate, previous living teammate, mean of all other living teammates and mean aimed at a reassigned enemy. [Map-transfer first damage Brier](development/fadepool.csv) was 0.499379 for the next teammate, 0.499725 for the previous one and 0.499493 for the mean, versus 0.499488 with no extra terms. Applying the mean adjustment to the incumbent worsened round Brier from 0.153324 to 0.153337. The earlier rotation result is sensitive to which teammate is selected.

Run faderandom16.py for a separate binary regression on the [234 eligible directed links](development/faderandom.csv). It predicts whether that link produces the first damage within five seconds, splitting ties. The shared controls already include current aim. Extra terms use previous aim and current aim on late smoke links. Across 32 random selections of a living teammate, map-transfer Brier ranged from 0.203486 to 0.206922. Mean teammate aim scored 0.205003 versus 0.205233 without the extra terms. These link scores have different targets and weights from the full competing-event forecast.

Inspired by [Usunier et al. on allocating attacks](https://arxiv.org/pdf/1609.02993), run focusoptions16.py. Require two ready teammates with a common opponent in estimated sight and at least one alternative. Assign each player the visible target closest to their aim. [In 73 pair observations](development/focusoptions.csv), 28 shared a target versus 34.7 expected under independent uniform choice. The opposing team lost someone over the following half-second in 15 of 28 shared cases and 26 of 45 split cases. Only 13 observations offered both players a choice. Pairs and time samples overlap. These data do not establish deliberate target selection.

### Which exposed player is injured?

Run threatbins16.py with the existing development caches. In [451 windows with one mutually visible pair](development/threatbins.csv), 386 had a unique first death within five seconds and 328 of those deaths involved the pair. With at least 20 HP separating opponents, the healthier player's side avoided the first loss in 140/199 resolved windows. With both weapons ready and aim errors within five degrees of each other, that figure was 94/127. These overlapping windows describe estimated sight through map geometry, field of view, smoke and flash constraints. They cannot establish awareness.

Run duelside16.py --utility on CUDA three times, first as shown, then adding --health and finally --audit. Run duelscore16.py, duelgap16.py and duelcheck16.py with --utility. For each of 25 cross-team pairs the network learns a shared encounter probability and opposing direction scores, with auxiliary supervision from identifiable first killers and victims. Inputs include health, aim history, estimated sight, gunfire, step events, movement, readiness and pressure. Step events indicate emission only. The model does not know what each listener heard.

On 3,363 resolved development windows, [map-transfer first-loss side Brier](development/duelscore.csv) improved from 0.222836 to 0.216041. Replacing that entire component worsened round Brier from 0.153324 to 0.153418 across 12,396 windows. The action bundle added little beyond geometry and player state. Instead, add only the difference between actual and team-mean HP models in log odds of CT losing someone first. Hold event probability and subsequent conditional outcomes fixed. [Initial gains](development/duelgap.csv) were 0.000182 on maps and 0.000193 on teams. [Error decomposition](development/duelgapbins.csv) separates alignment with the incumbent residual from squared prediction change.

[Four additional seeds](development/duelcheck.csv) gave gains of 0.000161 and 0.000174 with retraining. Replacing all living players' HP by their side's live mean at inference in the same network gave 0.000179 and 0.000175. Averaging two cyclic rotations of actual HP within each side preserves dispersion. Correct assignments beat this control on first-loss direction in 16/16 series on both splits, but the resulting round gains of 0.000181 and 0.000173 have intervals spanning zero. Repeated development comparisons are exploratory. Validation and independent confirmation remain closed.

[Single-player replacements](development/duelplayers.csv) change team totals. For players at least 20 HP below their live team mean, retaining actual HP lowered the map model's probability of their team avoiding the first loss by 9.34 percentage points on average in 226 mutually exposed player observations and 3.79 points in 6,951 other observations. These are conditional model sensitivities, not causal estimates of damage or round-win changes.

### Injury timing and response to gunfire

Run injurybins16.py on the development caches. [Matched player observations](development/injurybins.csv) compare living players whose most recent opposing damage was under one second ago with players last hit two to eight seconds ago. Match across series on side, plant status, remaining HP within five and estimated incoming and outgoing sight. The recently injured player died first within five seconds in 289/1,078 cases (26.8% versus 14.7% in averaged controls). With neither direction of sight, rates were 20.4% versus 7.8%. Also matching map and both live counts across all sight states leaves 491 observations at 18.3% versus 7.4%. Controls recur, the older group had to survive longer and engagement intensity can differ. These are descriptive rates.

Run duelside16.py --utility separately with --react and --injury on CUDA, then duelresponse16.py and duelvictim16.py with --utility. Inspired by the [Dignitas counter-strafing guide](https://dignitas.gg/articles/cs2-a-guide-to-counter-strafing), the reaction model measures lateral displacement relative to each opponent and change in aim in the final half second following a preceding half-second bin of fire or damage. Fire without recorded opposing damage in that bin does not prove a miss. Compare earlier motion, older cues, rotated opposing links and zero extra inputs. Injury models encode four half-second bins of incoming enemy damage by victim and opponent, with timing pooled or living players reassigned. Demo damage covers all weapons. Discharges cannot establish audibility or intent.

[Round forecasts](development/duelresponse.csv) add each actual-minus-control first-loss log odds difference to the prior HP correction. Against zero extra inputs, reactions moved map Brier from 0.153146 to 0.153123 but team Brier from 0.151414 to 0.151422. Injury timing gave gains of 0.000004 and 0.000023 respectively. All winner intervals include zero. [Victim identification](development/duelvictim.csv) conditions on the true first-loss side for diagnosis only. It includes 3,364 unique first deaths, one more than the sequence test because a later tie is allowed. Correct attacker assignment failed to beat rotated attackers on this metric across either split. Keep the previous HP model for comparison.

### When a fight pauses after damage

Run escapeevents16.py with the cached historical geometry. Among [live pairs with opposing damage](development/escapeevents.csv) in the past two seconds, restrict to a latest hit before the final half second and an open torso ray at that interval's start. When the ray closed, the same attacker dealt more damage within five seconds in 7/30 cases versus 26/58 when it stayed open. The victim retaliated in 4/30 versus 30/58 and won the round in 14/30 versus 27/58. Only eight closures could be isolated to victim movement alone by crossing endpoint positions. A static torso ray misses other body parts, smoke, flash and gaze. Survivorship, health differences and repeated pairs limit interpretation.

Run escapeorder16.py --utility and escapescore16.py --utility. Retain the HP-adjusted first-loss side, subsequent conditional events and ambiguous mass. Replace only the chance of a resolved loss within five seconds. [Across 12,396 development windows](development/escapescore.csv), the existing motion model including gunfire and sight history improved any-death Brier from 0.144246 to 0.138028 on maps and 0.143113 to 0.136921 on teams, improving all 16 series in each split. Round Brier barely moved, worsening by 0.000009 on maps and improving by 0.000009 on teams.

The refits add counts of surviving victims and HP drops in enemy damage bins, then static geometry, then counts of living pairs with previous hits. Pair interactions use damage 0.5 to 2 seconds ago, allowing more hits during motion, and combine it with torso ray changes and estimated current sight. Neither rotated attackers nor older cues were reliably worse. Full map any-death Brier was 0.138237 and round Brier 0.153167. HP drops can include concurrent damage from other sources.

Inspired by [Refrag's guidance on holding angles](https://refrag.gg/blog/cs2-awp-tips/), run anglehold16.py across weapons. With all sampled static rays blocked, [aim within ten degrees of the opponent's last estimated sighting](development/anglehold.csv) preceded damage in either direction in 369/1,037 pairs versus 252/1,039 otherwise. Excluding aim already near the opponent's current hidden position shrank that contrast to 56/225 versus 219/963. Current hidden position is an analyst control. The replay cannot establish what the player remembered.

### Why a better forecast of combat barely moves the winner

Run hazardslope16.py after escapescore16.py. [On map transfer](development/hazardslope.csv), motion changes the probability of any death by 4.88 percentage points on average in absolute terms. The absolute slope of predicted T win probability against that risk averages only 0.035. The resulting win forecast moves 0.172 percentage points on average. The small improvement in alignment with winner residuals (0.000006) is outweighed by the squared prediction change (0.000015). With even numbers after planting, 294 windows improve by 0.000509 Brier but contribute only 0.000011 overall. These slices are exploratory.

[HLTV's analysis of trade credit](https://www.hltv.org/news/42485/introducing-rating-30) motivates asking which player can answer a kill. Run reservehp16.py --utility. Fit a conditional winner model using first-kill features, a signed trade flag and the responding player's HP relative to the other available helpers as a group, including that responder in the mean. For each hypothetical first kill, freeze both endpoints, all joint pair weights and the projected probabilities of each teammate killing the killer within two seconds and within the five-second horizon. Compare actual helper health with both cyclic rotations and a common mean. Only the conditional winner term changes. [Across 356 credited trades](development/reservehp.csv) no comparison reliably improved on the controls. Integrating the health difference into 12,396 prospective forecasts moved map win probabilities by just 0.0013 percentage points on average against the mean. Keep the HP-adjusted incumbent.

Run defusedelay16.py --utility. For each live CT, approximate completion time by approachray16 path length divided by 250 plus five seconds with a kit or ten without. This assumes constant speed, static paths with straight-line fallback and no kit pickup. Measure how much the best time increases if that CT is the unique first death in five seconds. Use zero for other outcomes. [Among 1,131 postplant windows](development/defusedelay.csv) with multiple CTs and no sampled active defuse, the map forecast predicted 0.325 seconds of delay against 0.237 observed under this proxy. Uniform CT identity at the same first-loss probability beat the learned distribution on squared error, 1.710 versus 1.823. With a lead of at least two seconds, T won 34/38 when the fastest CT died first and 35/47 when another CT died first. These groups depend on realized outcomes, overlap within rounds and differ in pre-fight forecasts. They cannot establish a causal effect or a prospective gain.

### Distance to the planted objective and defender commitment

Run withdrawbins16.py. Among [1,131 postplant windows](development/withdrawbins.csv) with multiple live CTs and no sampled active defuse, T won 132/134 when median CT distance increased at least 100 units over two seconds and 117/178 when it fell by that much. At equal live counts the figures were 11/11 and 44/58. Withdrawing teams were farther away to begin with. Windows repeat within rounds and movement alone cannot label a save decision.

Run retakeprogress16.py --utility with embreex installed, then retakeintent16.py --utility with and without --broad. Recompute directed paths from historical positions to the recorded plant location using approachray16, checking current paths against the original cache. Untrusted routes fall back to straight distance. Progress requires two complete postplant seconds. Train logistic winner models within development folds from raw inputs only. Average their probabilities equally with the frozen HP forecast on eligible windows. Phase and sharp are separate fixed log odds adjustments of +0.25 and ×1.25.

[Multi-defender map Brier](development/retakeintent.csv) fell from 0.100242 to 0.093890 with route progress and estimated time remaining after travel and defuse. State with route distances alone reached 0.094149. Reassigning progress among living defenders scored 0.093839. Neither movement assignment nor kit assignment showed a reliable advantage.

[Broader fits](development/retakebroad.csv) cover 1,671 windows including 540 with one CT. The attacker proximity blend reached 0.152575 across all 12,396 map-transfer windows, but its interval against the incumbent spans zero and performance on lone defenders worsened. Adding simulated sight of a crouched defuser did not help.

For a narrower comparison, delta_state adds half the probability difference between two postplant models to the HP forecast, clipping to the unit interval. Both use team counts, clock, kit count, HP and equipment. Only one includes minimum and mean CT route lengths and mean exponential proximity. Overall Brier improved from 0.153146 to 0.152860 on maps (14/16 series) and 0.151414 to 0.151131 on teams (13/16). The gain intervals were 0.000016 to 0.000574 and 0.000036 to 0.000544. Calibration error rose slightly. Replacing route lengths with straight distances also improved point estimates, and intervals for the direct comparison include zero. This follow-up arose from development results and needs independent confirmation.

### Are there safer paths to the bomb?

Run routehold16.py --utility. The [first eligible snapshot per round](development/routehold.csv) removes repeated windows. Across 345 development rounds, the route correction lowered map-transfer Brier from 0.102753 to 0.097994. The gain interval barely crosses zero. Six maps improved, Ancient and Vertigo worsened. The 188 rounds with a live kit carrier improved by 0.008425 and the other 157 worsened by 0.002012. Kit possession correlates with team state and the groups were examined after seeing the overall result.

Following [Daniel Brewer's tactical pathfinding approach](https://www.gameaipro.com/GameAIPro/GameAIPro_Chapter27_Tactical_Pathfinding_on_a_NavMesh.pdf), run risknav16.py --utility with embreex. At the cutoff, trace living attackers' rays to hypothetical standing torso positions at navigation area centers. Freeze gaze, scope, smoke and flash state. Charge 50% extra edge length per exposed endpoint and rerun directed shortest paths to the plant. Add only the excess graph cost to the previous distance estimate. Controls include unchanged shortest paths, static geometry, 90-degree yaw rotation, cycling costs between living CTs and separating attackers potentially visible to a CT within the previous two seconds from the rest. These are analyst estimates of route exposure. The model cannot infer what defenders knew or whether they chose a particular path.

Run risknavscore16.py --utility. [Of 1,671 eligible windows](development/risknavscore.csv), 824 had at least one CT with a cheaper alternative under this penalty by over one unit. Charging for sight worsened overall map Brier from 0.152860 to 0.152915 and team Brier from 0.151131 to 0.151178. Rotating costs between CTs barely mattered. Keep the distance correction without the penalty.

Run risknavcheck16.py --utility. In [221 within-window CT pairs](development/risknavpairs.csv) with neither defender currently in estimated T sight, route lengths within 300 units and a cost difference of at least 125 units, the more exposed defender died within five seconds in 39 cases versus 16 for the other. The comparison also favored the lower-cost player with rotated gaze (16 versus 9 in 112 pairs). Pairs repeat players and windows. [In 245 of 3,395 one-second comparisons](development/risknavjump.csv), route length changed by over 100 units more than sampled travel. Turns between samples, directed drops and snapping to area centers can all contribute. Treat distance changes as estimates of access, not physical speed.

### Who is exposed on a retake?

Run navcredit16.py. [Among hidden CTs on similarly long routes](development/navcredit.csv), 33/190 in the higher exposure group died within five seconds versus 13/196 in the lower group. This counts a defender once per window per group. For higher exposure defenders with a unique first damaging opponent and both projected guards and other living attackers available, guards delivered 16/28 first hits versus 10.35 expected under uniform assignment. Guard visibility is projected at 125, 250 and 500 units along the ordinary approach. Attackers differ in proximity and readiness. The sample is selected on observing damage.

Run navvictim16.py --utility then navscore16.py --utility. A shared conditional logit predicts which CT is the first resolved loss in five seconds or no such event. It includes health, equipment, kits, recent movement, aim, proximity, sight history, damage links, discharge and step flags. These flags describe activity, not listener perception. The short model adds nearby projected sight. The full model also adds the cost of avoiding exposure across the route, including interactions with progress and current sight. Untrusted routes have a missingness flag and zero extra cost.

[Across 1,671 postplant windows](development/navscore.csv), correct assignment of the extra cost beat cycling it among defenders by 0.001722 Brier on maps and 0.001965 on teams. On maps it beat a 90-degree yaw rotation by 0.002823. The full model still trailed the incumbent 0.319013 versus 0.313602. With multiple defenders and a resolved CT-first loss, victim identity Brier worsened from 0.384230 to 0.420205 in 182 windows.

For winner scoring, fix CT-first probability and attacker shares conditional on each victim. Change only the victim distribution before applying the route correction. Map Brier moved from 0.081008 to 0.080914, nearly identical to averaging incumbent victim shares with uniform shares (0.080913). Multiplying incumbent shares by the full versus short probability ratio and renormalizing also failed to improve reliably. Retain the existing winner forecast.

### Can footsteps reveal an interrupted defuse?

[ProSettings' clutch guide](https://prosettings.net/blog/cs2-clutch-tips/) suggests an attacker might stay hidden if a defender makes noise after releasing a defuse. Run tapclock16.py, tapcoverage16.py and tapreply16.py with --utility and embreex available. The [stitched five-second label caches](development/tapcoverage.csv) captured 73 starts. Reparse all ticks from plant through round end for scored development rounds in 35 demos, adding round-relative plant offsets to the freeze-end tick. Check live HP and defusing flags against all 1,692 postplant cuts and flags through their available follow-up. These caches include outcomes and are for retrospective analysis only.

[Parser coverage](development/tapevents.csv) across whole demo files includes 675,145 player_sound records and 96 bomb_defused events. The parser returned no bomb_begindefuse, bomb_abortdefuse or weapon_reload records. Use rising edges of live is_defusing. Only one of 145 starts coincided with a nonstep player_sound from that defender. This cannot identify a played defuse sound or what anyone heard.

[Full-tick results](development/tapreply.csv) include 57 starts with an attacker alive. For 28 the defender released within 32 ticks while alive without completing. Require no restart for another 32 ticks, both sides still represented with the same defender alive and a full following second before round end. Only 2/25 eligible releases had a recorded step from that defender in the 32 ticks after release, versus 22/25 in the half second before starting. Attackers fired in 0/2 versus 4/23 following noisy versus quiet releases. A different defender stepped in 8/25 cases. Among 36 starts with a lone attacker and a blocked static torso ray at onset, the attacker fired in four preceding and four following one-second intervals. Static obstruction omits gaze, smoke and flash. Repeated attempts, limited follow-up and sparse steps preclude conclusions about hearing or deliberate fakes. No change to winner forecasts.

### Turning toward a hidden footstep

The tick audit identified 82 isolated all-zero records. Five interrupted a continuous defuse. Bridging flags only when both adjacent ticks agree on an active attempt reduces the full count from 150 to 145 and the stitched count from 74 to 73. The 57 starts with attackers alive and the 25 short-release comparisons are unchanged. Rerun tapcoverage16.py and tapreply16.py after tapclock16.py.

Run stepradius16.py, steporient16.py with embreex, stepmatch16.py and stepbrake16.py on the same development demos. [All 38,218 postplant step emitter-ticks](development/stepradius.csv) had radius 1,100. This records emission without listener receipts. Inspired by an [FPS auditory localization study](https://www.jask.or.kr/articles/xml/2k5B/), freeze the emitter's preceding-tick position and measure signed yaw toward its bearing for half a second. Include either team, a 15–150 degree starting error, at least 32 ticks without a step from that emitter and continuous paired survival and data availability from one second before to half a second after. [Static obstruction](development/steporient.csv) requires all four sampled rays blocked at the specified checks. Intervening visibility and communication remain unknown.

[Match across series](development/stepmatch.csv) within listener side and range band to a source without a step in the surrounding half second on either side. Use nearest neighbors with replacement on initial angle, range, height difference, both speeds and prior signed turn. With normalized distance at most one and obstruction through follow-up, 2,251 in-range links averaged 6.29 degrees toward the emitter versus 4.52 in controls. Outside radius up to 1,800 units, the figures were 4.82 and 4.97. With no gunfire in the interval, the in-range comparison was 6.37 versus 4.75. Only 10 of 16 series favored the in-range effect in the main comparison. Repeated links, imperfect speed balance and survival selection limit interpretation. [Same-event comparisons](development/stepbrake.csv) did not establish consistent slowing. These are retrospective tests, with no change to winner forecasts.

### Exact step timing in first-loss forecasts

Run stepband16.py on the prior retrospective study. [Same-map matches without replacement](development/stepband.csv) within 300 units of the recorded radius show an extra 6.20 degrees of turning toward an in-range step versus quiet movement after a full second of emitter silence (142 pairs, blocked sight and no gunfire). With half a second of silence the contrast falls to 1.56 degrees. The inside-versus-outside contrast changes sign, and the earlier-turn placebo is imbalanced. These results cannot establish a hearing threshold.

Run pulse16.py, pulsecheck16.py, pulsepair16.py --extract, pulsepair16.py on CUDA and pulsescore16.py, all with --utility and embreex available. Parse the demos afresh, retaining the latest onset per emitter 33–128 ticks before the forecast after at least 32 intervening ticks without a step. The response ends at least one tick before prediction. [Cross-checks](development/pulsecheck.csv) recover 23,265 scored onsets in historical event bins. Two training-only demos covering 540 rows lack usable sound records. They contribute zero extra cue features, with no claim of silence. [In 5,290 scored windows](development/pulsecoverage.csv) at least one live opponent was inside the step radius with four sampled static rays blocked at emission. Smoke, flash and field of view enter the existing sampled sight features separately. No demo event verifies listener perception.

Test change in absolute horizontal aim error toward the frozen emitter position over the next 32 ticks. Compare the preceding interval, cycling the response among live opponents, and using a different live opponent's bearing at that same instant when available. The bearing control was motivated by [research on separating overlapping sound sources](https://pmc.ncbi.nlm.nih.gov/articles/PMC7617251/). Alternative opponents need not have made a sound. Hold first-loss side probabilities and conditional winner values fixed when replacing pair shares.

[First-pair results](development/pulsescore.csv) cover 3,353 credited first opposing eliminations. Adding turns to the cue model worsened map-transfer pair Brier from 0.759964 to 0.760131 and team-transfer Brier from 0.756844 to 0.756942. Across 12,396 winner forecasts, the full model changed map Brier from 0.152860 to 0.152858 and team Brier from 0.151131 to 0.151132 relative to the HP and route incumbent. Neither difference was reliable. Keep the incumbent.

Run pulsedouble16.py for a [two-source timing check](development/pulsedouble.csv). Require two in-range enemy onsets within 16 ticks, separation of 30–150 degrees and starting aim errors within 20 degrees of each other. At 32 ticks after the earlier onset, aim was closer to that source in 17/40 observations with a 1–8 tick gap and 13/30 with a 9–16 tick gap. Pre-event motion was asymmetric and the sample is too small to infer a preference.

### Two possible plant areas before the bomb goes down

Run pulsegroup16.py. [In 6,921 ordered listener comparisons](development/pulsegroup.csv) with blocked sight, both teammates turned over 13.5 degrees toward the same opponent in 189 cases versus 177.75 expected after reassigning the second listener's response among eligible emitters. The preceding interval showed a larger excess (218 versus 201). There is no clear evidence of a coordinated response.

Motivated by [HLTV's guide to watching Counter-Strike](https://www.hltv.org/news/38480/how-to-watch-counter-strike), test how the two teams approach competing objectives. Run forkpath16.py, forkscore16.py and forkturn16.py with --utility. Build two anonymous regions using zone occupancy and plant positions only from completed rounds in the same demo. Separate the two most distant observed navigation nodes if over 900 units apart and assign the others to the closer of those two by undirected graph distance. Compute directed approach lengths with straight fallback, ordering regions by distance from the current carrier. This uses earlier map observations even on held-out maps. Regions approximate plant sites. [In 5,831 eligible development windows](development/forkpath.csv), all 258 carriers flagged inside a zone were within 900 units of an inferred region.

[Map-transfer Brier for a plant within ten seconds](development/forkscore.csv) improved from 0.053679 with team state and current zone flags to 0.040715 adding attacker and carrier access, then 0.034408 with defender access. That last improvement held in all 16 series. The full model scored 0.034276 versus 0.037693 with straight distances, 0.035318 exchanging the two defender regions and 0.040939 routing from a different living attacker. The earlier real-carrier HP and sight controls stay fixed. For round wins, add half the difference between full and base probabilities to the HP and postplant route forecast only in eligible windows. Overall map Brier moved from 0.152860 to 0.152490 and team Brier from 0.151131 to 0.150689. Both gain intervals include zero.

[Observer controls](development/forkturn.csv) isolate the movement of defenders with possible sight of a non-carrier one to two seconds before cutoff. Their two-second approach features beat forward and reverse reassignment and pooled movement on both splits. The interval overlaps the sighting. When splitting movement at the one-second sight sample, the preceding second gave a better map winner forecast than the following second (0.152787 versus 0.152844). Moving into contact may explain the association. These tests do not establish a reaction, deliberate fake or actual sight. Validation and confirmation remain closed.

### Can defenders contest either objective?

After forkscore16.py run forkhold16.py, forkmix16.py and forkreserve16.py in order with --utility. [Defender access](development/forkhold.csv) adds half the change in round probability from including defender routes alongside attacker routes to the HP and postplant route forecast. Overall Brier fell from 0.152860 to 0.152404 across maps and from 0.151131 to 0.150674 across teams. Both series intervals include zero. Across maps the gain was 0.001181 in the 5,831 eligible windows and 0.002266 between 60 and 90 seconds (1,609 windows, interval 0.000487 to 0.004136). This exploratory slice includes repeated observations. At the first eligible sample per round only 8 of 16 series improved. Ancient and Mirage regressed overall. The observed attacker zone count duplicates the carrier flag here and defender occupancy is zero. Earlier rounds must have exposed two separated regions, so early rounds have less coverage.

[Region and outcome controls](development/forkmix.csv) reorder equivalent columns, shifting map Brier by about 0.0000014. Farther-region defender access alone scored 0.152426 and nearer alone 0.152666. The differences from both remain uncertain. Fit two winner models within each training fold conditional on whether a plant occurs within ten seconds, then mix using predicted plant probability only. Updating the plant probability alone gained 0.000080 across maps. Updating conditional forecasts alone gained 0.000368, largely from the no-plant-within-ten-seconds component. Neither interval excludes zero. These are forecast comparisons and cannot establish intent or causation.

Inspired by [Spearman on arrival times](https://static.hudl.com/craft/downloads/SSAC2018_Beyond_Expected_Goals.pdf?mtime=20180327111214), [projected support](development/forkreserve.csv) counts living non-carriers by side using a sigmoid of the carrier route length plus 750 units minus each player route length, scaled by 250. These are hypothetical travel budgets. Adding this feature worsened map winner Brier from 0.152406 to 0.152816 and ten-second plant Brier from 0.034408 to 0.034846. Team results also worsened. Using another living teammate for the travel budget scored better numerically. Weighting by HP gave no reliable winner advantage over rotating HP within teams. Keep the simpler route model for further development. Validation and confirmation remain closed.

### Are defenders watching places where attackers might plant?

[Refrag discusses exposed plant positions](https://refrag.gg/blog/5-ways-to-improve-your-clutch-play-in-cs2/). After forkmix16.py run forkangle16.py and forkwatch16.py with embreex and --utility. Run forkhear16.py with --utility after pulsepair16.py. Winner tests add half the fitted probability difference to the two-region forecast in eligible windows. Plant tests compare direct ten-second probabilities.

[Static angle access](development/forkangle.csv) measures directed travel to a navigation center with a clear ray from standing eye height to a crouched torso at any earlier objective node within 1,500 units. An equal number of geographically closest centers controls for region size. [Of 11,505 zero-distance defender-region observations](development/forkangleaudit.csv), 10,871 also passed from the replay eye position within the range limit. Unreachable routes or snaps at least 180 units away fall back to site distance. Angle access worsened map winner Brier from 0.152406 to 0.152640.

[Current coverage](development/forkwatch.csv) instead casts from all living players to the same historical nodes without a range cap. Apply estimated viewport, scope, active smoke ellipsoids and flash duration. [Defenders covered 5,209 region observations](development/forkwatchaudit.csv), versus 3,192 with yaw and pitch reassigned cyclically among living teammates. Defender counts alone improved winner Brier to 0.152290 across maps and 0.150574 across teams. Both gain intervals against routes include zero. Against reassigned aim the map gain was 0.000183 (interval 0.000032 to 0.000346), with uncertain team transfer. A 90-degree yaw offset gave better plant forecasts than observed aim when using both teams. Coverage may reflect general positioning. It cannot establish attention, intent or perception.

[Footstep response](development/forkhear.csv) links 834 windows to a recorded enemy step 64–95 ticks before cutoff within the reported radius and behind static obstructions. The final second of defender approach toward the region nearest the emitter at minus one second worsened map Brier there from 0.180704 to 0.181608. Reassigned movement scored 0.180345. The preceding second straddles the cue, and nearby defenders may have less room to advance. Actual hearing is unknown. These exploratory tests use development folds only.

### Does the same defender need to keep watching?

[Refrag describes deliberate and spontaneous crossfires](https://refrag.gg/blog/what-is-a-crossfire-cs2-teamplay-fundamentals/). Run forkscan16.py with embreex, then forkshift16.py and forkduel16.py. Run forkcue16.py after pulsepair16.py. All use --utility and the earlier two-region caches. At two seconds, one second and zero seconds before forecast, reconstruct active smoke, scope and flash, retaining only defenders living at forecast. The player-pair smoke masks match the historical cache at all three samples. Region order follows the current carrier. A defender can cover different points within a region at each sample.

[Of 5,209 current defender-region observations](development/forkshiftaudit.csv), 3,194 had the same defender covering the region at all three samples. Two defenders could cover a common point in 648 windows, including 501 with at least 45 degrees of separation in plan view. [Adding shared coverage](development/forkshift.csv) moved map winner Brier from 0.152290 to 0.152272 and team Brier from 0.150574 to 0.150547. Neither gain excludes zero. Reusing one-second-old aim at current positions scored 0.152280 on maps. Keeping individual coverage histories lost to rotating earlier assignments among living teammates. This weakens the case for attributing the earlier gains to a specific turn or coordinated hold.

[Five-second damage forecasts](development/forkduel.csv) cover 24,813 defender-carrier pairs with 608 outgoing and 497 incoming positive labels from the defender perspective. Repeated forecasts can include the same hit. Given player distance, aim, potential mutual sight, team coverage, health and routes, identifying which defender covered the nearer region did not improve either direction on either split.

[Footstep turns](development/forkcue.csv) measure clipped yaw error reduction toward a recorded step inside its radius behind static cover. Across 3,265 links to attackers without the bomb at forecast, mean alignment improved 1.31 degrees after onset versus 0.23 beforehand. For 1,058 links to the current carrier the values were 0.53 and 0.80 degrees. Carrier status can change after onset. Adding these responses worsened map Brier from 0.152406 to 0.152422. The demo cannot establish hearing or intent. Development results only.

### Can defenders intercept an entry?

[HLTV distinguishes site entry from opening duels](https://www.hltv.org/news/35286/is-the-entry-fragging-role-dead). After forkpath16.py run forklane16.py with embreex, forkentry16.py and forkduel16.py --lane, all with --utility. Project every live attacker along directed shortest paths to each historical region at 125, 250, 375 and 500 units, stopping at the endpoint. Freeze defenders, viewport, smoke and flash at cutoff. Missing routes count as no exposure. The leading attacker has the least remaining route distance to that region and may approach from a different direction.

[Two-second endpoint checks](development/forkentryaudit.csv) use later frames only for evaluation. Of 5,831 windows, 5,671 linked to a later snapshot and 5,591 retained a living original carrier and both routes. Median error for the nearer route was 299 units versus 351 for the farther one, 156 for standing still and 133 extrapolating the previous second of movement. Fixed travel distance is a poor approximation. [Across all 24,813 living defender-carrier pairs](development/forkintercept.csv), nearer-route coverage improved map Brier for damaging the carrier within two seconds from 0.010528 to 0.010348. Static geometry alone reached 0.010369. Both differences from full coverage remain uncertain. [Round results](development/forkentry.csv) barely changed with carrier exposure, and using the leading attacker regressed on maps.

### Is the carrier ready to shoot or preparing to plant?

Run forkready16.py and forkequip16.py with --utility after readystate16.py and the movement grid. [Matching ready helpers to threatening defenders](development/forkready.csv) gave map winner Brier 0.152318 against 0.152406. Rotating helper readiness gave 0.152305. Only 18 windows had a defender with estimated sight of the carrier and another attacker with sight of that defender. Hypothetical movement alternatives cannot establish actual trades.

[The carrier actively held C4 in 312 windows](development/forkequipaudit.csv), including 208 inside a plant zone. [For a plant within ten seconds](development/forkequip.csv), adding the active C4 flag alone improved map Brier from 0.034407 to 0.032646. Adding team and carrier weapon readiness too reached 0.032621 on maps and 0.032143 on teams. Treating an equipped bomb as ready in the counts removed the map plant gain from readiness alone. This suggests much of the signal reflects plant preparation, potentially already underway. The combined winner gain of 0.000054 on maps remains uncertain. All tests used development folds only.

### Can movement reveal the next dangerous pairing?

After pathgrid16.py and forklane16.py run forkflow16.py with embreex, forkduel16.py --flow and forkflowwin16.py with --utility. Inspired by the motion and map constraints in [Trajectron++](https://arxiv.org/abs/2001.03093), compare stop, continue and two 45-degree turns per player. The model uses a uniform average over 16 path pairs. Each half-second step uses the last half-second of horizontal motion capped at 125 units. A wall across either movement ray stops the projection. The straight variant recomputes scope-dependent viewport and smoke intersection at projected positions, freezing current aim, smoke volumes and flash status. Every projected static ray matched the earlier movement grid.

[Among 24,726 defender-carrier pairs without estimated current sight](development/forkflowaudit.csv), straight projection brought 91 into possible view within one second. In 29 of those pairs the defender damaged the carrier within two seconds. The projection missed 170 of 199 such damage labels. Repeated windows can share a hit.

[Map-transfer Brier for defender damage to the carrier](development/forkflowhit.csv) fell from 0.010374 with prior lane exposure and speed to 0.010087 with the 16-path static average. Team Brier fell from 0.010360 to 0.010108. Both gains exclude zero in exploratory series intervals. Straight view estimates beat reassignment to a living teammate on both splits, but still trailed straight static geometry. The grid advantage over reversed movement remains uncertain. [Adding aggregate grid exposure to the round model](development/forkflowwin.csv) worsened map Brier from 0.152406 to 0.152443 and team Brier from 0.150678 to 0.150744. Keep the route benchmark.

### How early does the plant signal appear?

Run forkevents16.py and forkprep16.py with --utility. [Across 35 development demos](development/forkevents.csv), the parser returned 381 completed plant events, 365 in the filtered round clocks, and zero begin or abort events. [The ongoing-plant proxy](development/forkprep.csv) requires the carrier to hold C4 inside a zone at both cutoff and half a second earlier while moving at most five units. Of 145 matching windows, 136 had a completion within 3.5 seconds. This can detect an action underway. It cannot establish the start time or player intent. Map winner Brier changed from 0.152406 to 0.152388 with the proxy. This remains uncertain. Validation and independent confirmation stay closed.

### When does impending carrier damage affect win probability?

Following the separate scoring and conceding forecasts in [Decroos et al.](https://tomdecroos.github.io/reports/kdd19_tomd.pdf), run forkexchange16.py with --utility after pathgrid16.py and forkmix16.py. Predict [four damage states](development/forkvalues.csv) for the current carrier. Codes 0 through 3 mean neither direction, received only, dealt only and both. Exchanges can involve different opponents. Fit one conditional winner model with a shared route component and four state offsets inside each training fold. At forecast, average its four predictions using predicted probabilities. Add half the change from introducing movement alternatives to the route forecast. Future damage enters only as a label.

[Two-second four-class Brier](development/forkexchange.csv), summed over states, improved from 0.114115 to 0.111148 across maps and from 0.113420 to 0.111010 across teams. Substituting a living teammate's projected exposure gave 0.113424 across maps. The difference against reversed movement remains uncertain. In 154 windows the carrier received damage without dealing any within two seconds. The map model assigned that scenario an average 35.8% attacker win probability across all eligible contexts versus 44.7% under neither direction. This is a model contrast. Actual situations in each group differ. Overall map winner Brier moved only from 0.152406 to 0.152398, with an interval spanning zero. The five-second version regressed slightly.

### Can teammates recover the bomb?

Run forkrecover16.py with --utility after pairpaths16.py. [Among 324 windows with carrier death within five seconds](development/forkrecover.csv), adding approach routes to the current carrier location improved conditional map Brier from 0.125871 to 0.124473. The interval includes zero. Weighting the change by predicted death risk gave 0.152411 overall. A carrier can move, transfer the bomb or plant before death.

For a separate retrospective check run forkdrops16.py then forkpickup16.py. [Of 377 drops on the same tick as the dropping player's death](development/forkdrops.csv), 173 had a later pickup before the next drop, plant or round end. [The last forecast within five seconds before each drop](development/forkpickup.csv) yielded 361 cases with the same carrier and at least one living teammate. With a teammate within 500 route units, 37 of 225 drops were recovered within two seconds versus 4 of 136 farther away. With more than two seconds remaining those counts were 34 of 212 and 4 of 121. Among 154 eventual pickups with multiple candidates, the nearest teammate picked up 52.6%, versus 34.4% expected for uniform choice. Reversing routes achieved 53.9%. Proximity is informative, but direction and causal benefit remain unclear. No retrospective event or survival filter enters the live forecast calculation. Development folds only.

### Which opponents can teammates trade?

[HLTV examines how teammates move together to trade kills](https://www.hltv.org/news/35389/how-trading-stats-can-show-a-teams-structure-and-why-heroic-stand-out). After the movement grid, readiness, fire and visibility caches, run replyedge16.py on CUDA, then replychain16.py and replysound16.py on CPU with --utility. Predict a unique first elimination within three seconds among all live opposing pairs. Ties, uncredited deaths and ineligible killers join the no-qualifying-event class. Among 2,264 qualifying windows, a different teammate eliminated the killer within two more seconds in 280. Another death can intervene. A missing response does not guarantee survival.

[Conditional trade prediction](development/replychain.csv) uses pre-forecast features given the identity of that first pair and at least one living teammate. In 2,003 cases, linking possible responders to the actual killer scored 0.114830 map Brier against 0.121842 when linked to another living opponent selected by range, aim, sight and recent gunfire relative to the victim where possible. The initial engagement stays fixed. Team Brier was 0.114731 against 0.121631. The movement grid also beat static and reverse-motion controls on both splits. With alternative targets available and no estimated current responder sight, map Brier was 0.110135 against 0.116306 for reassignment. Keeping one eligible observation per round with alternatives yielded 0.116430 against 0.122004 in 758 rounds. This tests the specificity of the geometry given the pair. It cannot establish deliberate retaliation.

For prospective forecasts, integrate over all possible first pairs. The five classes are no qualifying event and each victim side with or without a response. Map Brier improved from 0.259106 with reassigned links to 0.258698. Adding projected movement to the first-pair model with the response model fixed improved unanswered-kill Brier from 0.103659 to 0.102000. Half the induced change in expected win probability using train-fold conditional values moved route winner Brier from 0.152406 to 0.152378. The winner interval includes zero.

[Sound diagnostic](development/replysound.csv) requires a response as the very next unique death, leaving 244 positives. Compare independent responder scores using recorded step radius and a distance-weighted gunfire proxy before cutoff. Their summed squared error improved from 0.103029 to 0.102661 across maps. The interval includes zero. These scores weight windows equally and do not measure actual hearing. All results use development folds.

### Who responds, and how quickly?

After replyedge16.py run replyrace16.py, replyracescore16.py, replytiming16.py and replyduel16.py with --utility. Following the [competing risks framework](https://pmc.ncbi.nlm.nih.gov/articles/PMC4512205/), allocate probability among eligible teammates responding within one second, in the next second, or no qualifying response. Condition on each possible first kill. Keep the total response probability in each time bin fixed when testing uniform assignment. Movement features use the mean clear-ray fraction over 16 possible path combinations. Aim, scope, smoke and flash enter through current geometry and potential sight.

[Responder prediction](development/replyrace.csv) across all 12,396 windows mixes over the predicted first kill. On maps, summed Brier for responder identity including no response improved from 0.051105 under uniform assignment to 0.050540, improving 15 of 16 series. The difference from static geometry remains uncertain. Given the actual pair and multiple possible responders, joint identity and time Brier fell from 0.280414 with static features to 0.275255 with projected movement. Restricting further to 249 windows with a known trade, weighted first-choice accuracy was 76.0% versus 71.3% static and 32.5% uniform. The CSV reports classification error for that last diagnostic. The identity and trade restrictions use future labels only for retrospective scoring.

[Timing diagnostics](development/replytiming.csv) show the responding side won 58.0% of trades within half a second against 49.0% for slower trades. At a one-second cutoff the corresponding rates were 50.9% and 52.9%. These are unweighted associations over 280 windows. Even revealing response time did not reliably improve round prediction after accounting for casualties, equipment and health.

### Separate the chance of contact from who wins it

[The duel model](development/replyduel.csv) holds each unordered pair's probability fixed and learns which direction the kill goes from differences in health, readiness, gunfire, aim, motion, sight and range interactions. Given the two players in the first elimination, map Brier fell from 0.210459 to 0.199238, accuracy rose from 66.3% to 69.1%, and decile calibration error fell from 0.0604 to 0.0108. Reassigning both players to living teammates scored 0.236739. Given only that a qualifying elimination occurred, map killer-side Brier improved from 0.217826 to 0.211077. The full 51-class improvement across all windows was uncertain. Adding half the implied change in expected round probability to the route benchmark worsened map Brier from 0.152406 to 0.152524. Keep that correction out of the winner model. All results use development folds.

### Why better duel predictions can fail to improve round forecasts

Rerun replyduel16.py to cache fold predictions locally, then run replybridge16.py and replymargin16.py with --utility. Inspired by [Donti et al. on task-based learning](https://arxiv.org/abs/1703.04529), hold the three conditional win estimates fixed and compare predicted expected value to the value assigned to the observed event. The events are no qualifying elimination, T kill and CT kill. This diagnostic uses realized events only for scoring.

[On map transfer](development/replybridge.csv), more accurate duel direction improved this projected squared error by 0.000080. [The discrepancy between the event value and the round result](development/replyoverlap.csv) canceled 0.000074, leaving only 0.000006 gain in standalone round Brier. The same probability change also aligned with the difference between the route benchmark and the standalone forecast. Adding it in full cost 0.000307 on the benchmark. The decomposition is an accounting identity before clipping. It suggests overlapping predictions and leaves the causal explanation open. Subgroup weights are recomputed within each slice.

[Preplant manpower and health interactions](development/replymargin.csv) gave inconsistent results. Testing whether the team with one extra player also leads on HP, and whether the count margin matches five seconds earlier, improved map Brier by 0.000047 but cost 0.000084 across teams. Adding injury and recent HP loss among survivors worsened both. These tests followed inspection of development residuals.

### Predict the victim from each possible shooter

Run replytarget16.py and replyassign16.py with --utility after replyedge16.py. [Given the first killer](development/replytarget.csv) in 2,003 windows with multiple live opponents, adding movement, projected sight lines, readiness, firing, utility and inventory to static features improved unweighted map victim Brier from 0.272845 to 0.254419. Rotating player actions scored 0.260479 and rotating movement scored 0.262437. Only 35 windows had multiple opponents in estimated current view including the actual victim.

[Without revealing the shooter](development/replyassign.csv), keep each player's forecast kill probability fixed and redistribute it across living opponents. Across all 12,396 windows including no qualifying kill, weighted map victim Brier improved from 0.263083 to 0.262362 and team Brier from 0.262050 to 0.261480. Both series intervals exclude zero. Winner estimates use half the change in expected value from the victim's team, HP, gear, bomb and kit status given the same team context. Map winner Brier moved from 0.152406 to 0.152407. Keep the existing winner forecast. All comparisons are exploratory development results.

### Does a loss leave a route open?

[Dignitas describes delaying an attack while teammates rotate](https://dignitas.gg/articles/how-to-be-more-effective-at-retaking-bombsites). Run replyanchor16.py and replyoverwatch16.py with --utility after the earlier route, lane, scan and first-pair caches. Evaluate each living defender as a possible first casualty. Measure how much the strongest remaining access to either site falls, whether any defender still covers the region, and how many samples along potential attacker routes lose coverage. The positions and utility stay fixed. This is a hypothetical removal, with no claim about actual rotations.

[Among 428 eligible first defender deaths](development/replyanchor.csv), the map winner score changed from 0.162473 to 0.162534 given the victim. Weighting each defender by forecast first-loss probability moved overall map Brier from 0.152406 to 0.152412. Reassigning risk to teammates was slightly worse, with uncertainty spanning zero.

[Among 408 cases with a potential responder](development/replyoverwatchaudit.csv), another defender traded the killer within two seconds in 15 of 35 cases with joint coverage of a point on that attacker's projected routes, versus 13 of 149 with victim coverage but no overlap. [Static map geometry already explained much of the difference](development/replyoverwatch.csv). Including estimated field of view, smoke and flash improved conditional map trade Brier from 0.088190 to 0.087416, with an interval spanning zero. Without revealing the first pair the same comparison regressed slightly. The 35 cases were selected using the eventual encounter. They cannot establish coordination or actual sight.

### Predicting a second casualty on the same team

Run replysupport16.py with --utility after replyduel16.py. A potential helper can threaten the opponent who threatens a teammate. Compare losing that support and navigation proximity against total coverage and another living teammate's role. Use the 16 movement alternatives with current smoke and flash masks, weapon readiness and aim. [Given 2,003 qualifying first casualties with a teammate alive](development/replysupport.csv), map Brier for another same-side death within two seconds fell from 0.170440 with health, economy and player counts to 0.161482. A trade can intervene.

Across all 12,396 development windows, weight each possible victim by the estimated first-kill distribution. Map Brier for this sequence fell from 0.034692 to 0.034001 and team Brier from 0.034676 to 0.033880. Gains over teammate reassignment also excluded zero on both splits. The additional gain over total proximity and coverage remained uncertain. Adding half the implied change in expected win probability worsened map winner Brier to 0.152428. Keep the route benchmark. Validation and confirmation remain closed.

### Can the same exchange produce a trade and a second loss?

Run replyjoint16.py and replysequence16.py with --utility after replyduel16.py, replychain16.py and replysupport16.py. For each possible first elimination in three seconds, classify the next two seconds into neither outcome, another victim-side death, a teammate eliminating the killer, or both. Retain early round endings. A lone victim cannot have either follow-up. In 2,003 eligible windows with another teammate, 56 had both outcomes.

[The joint model](development/replyjoint.csv) reduced map Brier given the first pair from 0.467916 to 0.447948, improving all 16 series over the simpler context model. Across all 12,396 windows, combine the four outcomes for each victim side with a ninth class for no qualifying kill. For a control, preserve each pair's predicted chance of a trade and another loss, multiply those probabilities assuming independence, then mix across possible pairs. The joint model improved on that control from 0.273061 to 0.272721 across maps and 0.272237 to 0.271906 across teams. Reassigning the killer in the support features scored slightly better on both splits. Overall map winner Brier moved from 0.152406 to 0.152408. There is little evidence here for revising the winner forecast.

[Order diagnostics](development/replysequence.csv) include 88 windows with subsequent deaths on both sides, including deaths of opponents other than the original killer. The victim side won 13 of 57 when the opposing death came first and 8 of 31 otherwise. Given the eventual survivor counts and their pre-forecast health and equipment, revealing the order worsened map Brier from 0.131512 to 0.139382. This small retrospective subset uses outcome information and cannot serve as a live forecast.

### Does unexpected movement carry information?

Inspired by [action valuation for in-game outcome prediction](https://link.springer.com/article/10.1007/s10994-024-06611-1), run replysurprise16.py with --utility. Train ridge regression within each training fold to estimate one second of displacement, approach toward the earlier nearest ally and enemy, and aim change toward the enemy's earlier position. Use position, prior movement, gunfire, damage and potential sight through the start of that second. Compare observed behavior, expected behavior and their difference for players alive at forecast. Pool per team with interactions for enemy proximity, sight, damage and firing.

[Map-transfer movement error](development/replysurprise.csv) fell from 0.11337 for zero movement to 0.04260 mean squared error across the four normalized measures. Adding half the implied winner change from movement residuals scored 0.152580 versus 0.153022 with raw behavior. Rotating deviations among live teammates scored 0.152529 and the unchanged route forecast scored 0.152406. All comparisons use development folds. Validation and confirmation remain closed.

### Who scores the follow-up?

Run replyconvert16.py. Of 2,003 qualifying first kills with a surviving teammate on the victim side, 368 had a further victim-side death within two seconds. The [first extra casualty](development/replyconvert.csv) was credited to the original killer in 147 cases, a teammate in 220 and neither in one. When the original killer was traded and a teammate scored the extra kill, the trade came first in 35 of 43 cases. The teammate may have been responding to the trade itself. With even starting numbers and no trade, the attacking side won 69/79 when a teammate followed up and 48/54 when the killer repeated. These are retrospective groups with different starting forecasts. They do not establish a benefit from assigning either player to follow up.

### Can learning the correct opponent improve a shared winner network?

Following the multitask idea in [Scalable Psychological Momentum Forecasting in Esports](https://www.researchgate.net/publication/339003417_Scalable_Psychological_Momentum_Forecasting_in_Esports), run replynet16.py with --utility and then replycontrast16.py. Share a nonlinear encoder across 50 directed opponent pairs. Mask inactive pairs and pool mean and maximum features separately by side alongside state, phase, economy and route. The joint loss includes the first damaging pair in one second and the first unique enemy kill in three seconds. Rotate only the auxiliary target among live opponents while retaining shooter and event timing, remove both auxiliary losses, or zero all pair messages. Average two matched seeds.

Inputs include movement, aim, obstruction and utility estimates, readiness, gunfire, recent HP loss and four half-second flags for potential enemy footsteps. Each flag compares the interpolated listener position to the latest recorded player_sound step source and radius in that bin. Every scored demo had player_sound records somewhere, with 98.15% window coverage by this demo-level criterion across the full development pool. Missing messages and out-of-range events both yield zero flags. Actual hearing and attention are unknown.

[Standalone Brier](development/replynet.csv) improved from 0.159931 to 0.158386 on teams and 0.161914 to 0.159983 on maps against winner-only training, improving 12/16 series on each split. The [paired comparison](development/replycontrast.csv) against opponent rotation improved 14/16 team series and 12/16 map series, with the map interval spanning zero. The incumbent still scored 0.150678 and 0.152406. A 20% blend worsened both scores. An exploratory quarter of the joint minus rotated probability added to the incumbent gave 0.150562 and 0.152363, both intervals including no improvement. Keep the incumbent. All results are development only, subject to repeated comparisons.

### Which resources are at risk in a duel?

Run replysalvage16.py with --utility after replyduel16.py. Predict each first victim's forecast-time equipment value minus the live team mean, divided by 5,000. Use zero in the absence of a qualifying unique enemy kill within three seconds. Also score possession of an AK, M4 or AWP, remaining grenades divided by four and kits from the separate kit cache, all centered within team. Sum over projected victim probabilities for each row. Preserve each side's total risk when comparing uniform assignment, cyclic reassignment and the earlier model without the movement grid or separate duel direction fit.

[Map-transfer equipment MSE](development/replysalvage.csv) fell from 0.003102 with uniform risk to 0.002659. The earlier model already achieved 0.002669 and did slightly better on gun and grenade exposure. Forecast-time equipment measures what is at risk. Items can be used or transferred before a kill.

Train a conditional winner model on first casualties with team totals, state, victim side, relative health and armor. Add relative equipment, cash, readiness and inventory, then proximity of living players on either side via directed paths to the victim's current position, including those lacking the tracked guns. Apply only the incremental conditional win estimate weighted by predicted risk minus uniform risk. Round Brier moved from 0.150678 to 0.150626 on teams and 0.152406 to 0.152354 on maps with proximity. Both series intervals span zero. Conditional map Brier given the victim worsened with proximity. Retain the incumbent.

Run replyequipment16.py for a [retrospective comparison](development/replyequipment.csv). In 193 matched pairs, losing someone at least 500 above the remaining teammates' average equipment value yielded a 31.6% win rate versus 32.6% after losing someone at least 500 below. The sign reversed with same-map matching.

Run replypickup16.py for [possible transfers](development/replypickup.csv). Deduplicate deaths with four half-second transitions on each side of the last live snapshot. Count a nearby player gaining the same gun type within 250 units of the last living position. Across 2,263 gun observations there were 21 teammate and 46 opponent matches after the snapshot and zero in the earlier transitions. Only one of 601 kit observations had a teammate match afterward. These selected histories require continued observation. Item identities, precise death locations and actual pickups remain unknown. All evaluations use development data.

### Does one well-equipped player change how a team fights?

[HLTV's viewing guide](https://www.hltv.org/news/38480/how-to-watch-counter-strike) describes the hero AK setup. Here a holder is the only living teammate carrying an AK, M4 or AWP, with at least one other player alive. This broader inventory proxy includes late-round situations and teammates with other primary weapons.

Run replyprotect16.py from the repository root. In [1,374 quiet preplant team windows](development/replyprotect.csv) across 198 rounds with stable live rosters and tracked team inventory over two seconds, holders and teammates traveled about 187 horizontal units each. Estimated exposure to enemy sight was similar. Holders took damage within three seconds in 6.04% of windows versus 4.69% averaged across their teammates. They also dealt the first damage more often, 3.20% versus 2.48%. This does not establish intentional protection or who should lead.

Run replyscarce16.py with --utility after replyduel16.py. Hold the probability of each side scoring the first qualifying kill within three seconds fixed. On [map transfer](development/replyscarce.csv), predicting whether the holder scores that kill improved Brier from 0.005225 with uniform assignment to 0.004284 across 12,396 windows. There were only 72 positives. For a player without a tracked gun killing one with a tracked gun, the joint forecast scored 0.018898, virtually tied with multiplying separate killer and victim shares within each direction.

Fit conditional winner models with team resources, player equipment and directed route distance. After identifying which teams have just one tracked gun and multiple survivors, adding whether the actual killer or victim holds that gun moved conditional map Brier from 0.124208 to 0.124151. The interval spans zero. Weight the incremental conditional prediction including matchup interactions by the difference between forecast and uniform pair probabilities. This moved prospective round Brier from 0.152406 to 0.152408 on maps and 0.150678 to 0.150682 on teams. Keep the incumbent.

### Do demos report actual pickups?

Run replyitems16.py after smokerays16.py. All [35 scored development demos](development/replyitems.csv) supplied item_pickup. The parser returned no item_remove, item_equip or weapon_drop events. More than ten seconds after freeze time and before round end, there were 895 primary weapon pickups in 428 rounds. The silent flag was set on 294. It cannot tell us which players heard anything.

Within 175 units and five seconds of another player's death, 280 primary pickups matched the inventory of at least one nearby casualty. Choosing the most recent matching casualty gave 194 opponents and 86 teammates. The event confirms a pickup. The source remains inferred because the records lack an item instance identifier. These counts use full rounds for a retrospective audit only.

### Is the pickup flag corroborated by a recorded sound?

The [CS2 event definitions](https://github.com/SteamTracking/GameTracking-CS2/blob/master/game/csgo/pak01_dir/resource/mod.gameevents#L290-L296) include a silent flag. Run replysilent16.py. For live primary pickups more than ten seconds after freeze time, [all 601 unflagged pickups and none of 294 silent pickups](development/replysilent.csv) coincided with a positive-radius nonstep player_sound for the same player on the same tick. Only one of 49 unflagged defuse-kit pickups did. Several simultaneous actions can share a tick, so this cannot identify the precise sound asset. Count coincident signals once.

Movement differed substantially. Mean horizontal speed was about 212 units per second for the unflagged primary pickups and 80 for the silent ones. Nearby steps also differed. Silent pickups are a comparison group with different circumstances. Neither the flag nor a recorded emission tells us what any opponent heard.

Run pickclock16.py to align primary pickups over the last four seconds with the development windows. Check slot order against health at cutoff. For single pickups per player per half-second bin, retain the exact poses from half a second before through half a second afterward only when the last pose strictly precedes the forecast. All pose caches stay local.

Run pickturn16.py with embreex. The source's event and same-tick sampled positions differed by a median of 2.84 units and at most 13.31. Use the event position. For each pickup, measure how the nearest continuously living opponent turns toward that fixed bearing in the preceding and following half-seconds. [Within 1,200 units with four static rays blocked](development/pickturn.csv), mean aim error increased after pickup by 1.61 degrees for 182 unflagged events and 1.89 degrees for 90 silent ones. There is no clear turn toward the source. The four rays test map obstruction only. The distance cut is exploratory.

Run replypickfire16.py from the repository root. Compare complete half-second bins on either side of the pickup bin. [Among opponents within 1,000 units](development/replypickfire.csv), firing rose from 3/74 to 10/74 around unflagged pickups and stayed at 2/38 around silent ones. At greater distances firing increased more around silent pickups. Events were sparse, shots may have targeted other players, and rounds must last long enough to reach the forecast. This comparison cannot isolate a sound effect.

Run pickvalue16.py after pickturn16.py. Aggregate living opponents' turns by side, recency, proximity, flag and static obstruction. For nominal range require an exact tick match to the latest nonstep player_sound from the source in that bin. A subsequent sound can hide a match. Among 442 scored windows allowing a teammate comparison, 134 pickup events had an opponent inside a matched radius. Compare prior turns, turns toward a different living teammate of the picker and no turns. [Adding half the winner probability difference against no turns](development/pickvalue.csv) left map Brier effectively unchanged at 0.152406 and moved team Brier from 0.150678 to 0.150683. Retain the incumbent. Development only.

### Can a pickup sound distinguish a C4 recovery from a grenade pickup?

Run pickbundle16.py and pickharm16.py. In the 35 scored development demos, [4,451 item records](development/pickbundle.csv) more than ten seconds after freeze time collapsed to 4,433 player-ticks. Among isolated pickups, all 442 non-silent C4, 1,240 grenade and 593 primary weapon pickups had a same-tick, same-player nonstep sound with radius 1,100. No silent pickups of those types did. All 60 isolated kit pickups lacked a corresponding sound. Radius alone cannot identify which of those three item types was picked up.

[Retrospective damage rates](development/pickharm.csv) differ after excluding deaths anywhere and damage involving the picker during the prior three seconds through the pickup tick. Enemy damage within three seconds followed 14/307 non-silent C4 pickups and 4/312 silent ones. The picker dealt enemy damage in 14/307 and 2/312 respectively. Grenade pickups show a similar increase in both directions. Mean C4 pickup speeds were 221 and 90 units per second. The players were entering different situations. No listener receipt or causal effect follows from this comparison.

Run pickcue16.py for local history, then picklink16.py with --utility on one GPU worker. Collapse simultaneous pickups for one player and prioritize C4. Use the latest qualifying pickup per living player, 33–256 ticks before the forecast. Keep C4 recovery after a death-linked drop separate from other pickups. The baseline includes speed, bundles, recent deaths, a recent kill by the picker, estimated visibility accounting for map geometry, smoke and flash, and distance. Estimate nominal range from the preceding half-second snapshot. Compare recorded nonstep emission and range to a speed threshold of 140 with a fixed 1,100 radius.

Measure each living opponent's turn and approach to the frozen location over the half-second interval after the pickup bin. Compare with the preceding half-second interval and reassign responses among living teammates. A response can involve other stimuli. Score the first directed damage event in three seconds including no damage, and the probability that the victim is a recent picker. For round wins pool the pickup features by side, also weighting by the responder's current health, equipment and proximity. Add half the difference between fitted probabilities to the incumbent only on eligible windows.

[Across 1,854 eligible scored windows](development/picklink.csv), map-transfer first-damage Brier was 0.333002 with context, 0.333170 with sound, 0.333107 with responses, and 0.334403 with reassigned responses. The interval for the reassignment contrast includes zero. Adding the response correction over sound moved overall map round Brier from 0.152406 to 0.152407 and team Brier from 0.150678 to 0.150679. Keep the incumbent. Two extra training pickup records lacked speed and were excluded. A missing same-tick sound was encoded as zero range, which may include missing event coverage in extra demos.

Run pickrange16.py separately to compare opponents just inside and outside the recorded 1,100 radius using linearly interpolated positions at the pickup tick. Among surviving opponents with no estimated sight at either bin boundary, [10.96% inside versus 10.66% outside](development/pickrange.csv) turned at least 15 degrees toward the pickup within the next complete half-second bin, restricting both groups to within 250 units of the boundary. The corresponding rates were 7.75% and 7.52% within 100 units. These samples offer little indication of a sharp behavioral change at the nominal radius. All comparisons are exploratory development results.

### Who watches the dropped bomb?

Run groundaudit16.py. [Awpy describes its event coordinates](https://awpy.readthedocs.io/en/latest/datasets.html#read-awpy-bomb-data) as player positions. Treat the dropper's position as an estimate of the recovery area. [All 943 recoveries](development/groundaudit.csv) had a matching item pickup by the same player on the same tick. Among 173 recoveries after a carrier death, the distance between dropper and collector had a median of 131 units and 83% were within 200. Among 770 other recoveries, 58% were within 200. The actual resting location remains unknown. The forecast never uses future collector coordinates.

Run groundturn16.py after forkdrops16.py. Compare surviving defenders' actions around carrier deaths with matched deaths of other attackers in different rounds of the same demo. Skip the death bin and compare one second before and after. In [177 strict killer comparisons](development/groundturn.csv), the defender tended to turn away less after killing a carrier. The equal-series difference in changes was 11.7 degrees with a 95% interval from −0.9 to 24.6. Other defenders showed no clear change. Follow-up requires survival and available frames.

Run groundclock16.py and groundguard16.py with embreex and --utility. Of 2,197 preplant windows with no living carrier in the inventory snapshots, 2,159 had an unresolved drop on record. Of these, 808 followed a carrier death. Use directed navigation paths with straight-line fallback, one second of approach, and possible sight of a player at the drop origin at cutoff and one second earlier. Account for static geometry, field of view, scope, smoke and flash. The estimate cannot establish awareness of C4. Controls rotate approach among living teammates, turn facing 90 degrees, or retain only static obstruction.

[Map-transfer Brier for recovery within five seconds](development/groundguard.csv) improved from 0.218383 with state and drop context to 0.179160 with route distance, 0.171535 with movement and 0.164031 with sight. There were 489 recoveries. Attacker sight alone added to movement scored 0.166578 and defender sight alone scored 0.169234. The extra gain from including defenders after attackers was uncertain. Only 30 windows had a plant within ten seconds.

On the full development set, adding half the difference in conditional winner forecasts between the full and state models moved team Brier from 0.150678 to 0.150583 and map Brier from 0.152406 to 0.152286. Both intervals span zero. Movement reassignment was competitive and adding sight to movement alone gave no consistent winner gain. Keep the incumbent.

### Which attacker collects C4, and which defender threatens them?

Run groundwho16.py after groundclock16.py and forkdrops16.py. Match the drop tick and subsequent recovery delay to the independent event extraction and check that each future collector was alive at forecast. Labels include 489 five-second recoveries in 2,159 scored windows. Run groundnear16.py and groundthreat16.py for retrospective diagnostics.

[Among 453 recoveries with multiple candidates](development/groundnear.csv), the shortest directed path identified the collector 76.0% of the time. Adding yaw alignment raised that to 78.1%, with fractional credit for ties. [Of 29 first damage links to a collector after recovery](development/groundthreat.csv), 17 came from the defender nearest the drop by route. Only 13 eligible defender links had estimated sight of the drop area at forecast. The cache records the first hit per pair and the time remaining after pickup varies.

Inspired by [Spearman et al. on competing arrival times](https://static.hudl.com/craft/downloads/SSAC17-Physics-Based-Modeling-of-Pass-Probabilities-in-Soccer.pdf), run groundrace16.py with embreex available. Fit a shared softmax across five attackers and no recovery in five seconds. Mask dead players. Compare route distance and team summaries with individual approach, possible sight, aim, speed, firing, health and equipment. Estimate pressure from each defender using projected arrival at 235 units per second with a movement adjustment, current coverage, navigation proximity, recent possible sight, aim and gunfire. Allow separate effects for drops on death. The dropper location remains a proxy.

[Map-transfer six-outcome Brier](development/groundrace.csv) improved from 0.416105 with route and team context to 0.390378 with individual features, versus 0.411978 when reassigned among surviving teammates. Defender pressure yielded 0.389825 and death interactions 0.387710. Given a recovery, the latter identified the player with 82.9% weighted accuracy, including single-candidate windows. This is a different task from predicting whether a pickup happens.

Run groundexplain16.py for the frozen model. Reassign four feature groups among surviving teammates, evaluate all 16 subsets and average each group's marginal changes over orders. Verify that six per-outcome changes sum to zero and that the groups reconstruct the full forecast difference. The [single-group reassignment tests](development/groundexplain.csv) worsened map Brier by 0.04218 for movement and 0.03816 for view and aim. Firing and resources showed no advantage. These are model sensitivities. Reassignment can produce implausible player states.

Fit conditional win values on training examples and sum over all six predicted outcomes. Adding half the difference from the individual versus route model worsened map round Brier from 0.152406 to 0.152434. Holding the overall pickup probability fixed also failed. The collector signal is useful for replay interpretation but does not justify changing the winner model. Development only.

### Who rotates after pressure on the other site?

[HLTV describes how utility can draw rotations](https://www.hltv.org/news/38480/how-to-watch-counter-strike). We tested whether defenders shift toward a noncarrier's contact on the opposite side of the map. Neither intent nor a fake is labeled. Run splitcontact16.py for a retrospective test. In [16 matched pairs](development/splitcontact.csv) the mean fraction of uninvolved CTs moving more than 50 route units away from the carrier region and more than 50 closer to the opposite region was 22.4% after opposite-side damage versus 4.7% after same-side damage. Mean change in distance to the carrier region was nearly identical. The sample is small and the result depends on the movement threshold.

Run splitfuture16.py after forkpath16.py. Freeze region order by current carrier route length and use landmarks only from completed rounds. Recompute future paths to those same regions even after a plant or a drop. Verify the overlapping history at the cutoff. In the next three seconds require at least 150 units of displacement and 150 of route progress toward one region. Select the surviving CT with the largest excess progress toward one region over the other, requiring at least 300 units. Ties count as no unique shift. [Of 5,831 scored windows](development/splitfuture.csv), 2,413 had the leading shift toward the closer region, 1,378 toward the farther region, 1,880 had no unique shift and 160 lacked a linked snapshot five seconds later. The latter have their own class. Multiple CTs qualified in 1,625 windows. Three-second positions are labels only.

Run splitrace16.py with --utility on one GPU worker. Fit a shared model for ten player and direction combinations plus no shift and unavailable follow-up. Compare the most recent second with the preceding second and reassign movement histories among living defenders. Link each defender to attackers by estimated sight, damage contacts and recorded footsteps within nominal radius using interpolated defender positions. Include attacker gunfire as shared activity. Weight each cue by the attacker's proximity to the region at the start of the interval. Compare cycling cue features among defenders or exchanging the two regions.

[Map-transfer joint Brier](development/splitrace.csv) moved from 0.826228 with state and routes to 0.728076 with individual motion. Cycling movement among live teammates scored 0.827356. Correct movement assignment won in all 16 series. Adding cues scored 0.726020 versus 0.726648 with reassignment, an uncertain difference. Specific sight and hearing responses remain unproven. Much of the movement gain could reflect continuing along an existing path.

Run splitvalue16.py with --utility. Fit round values given a shift direction and the potential responder's cutoff features. First test with observed future shifts as a retrospective diagnostic only. For forecasting, preserve the cue model's direction probabilities and replace only the conditional distribution of which CT moves. Add half the resulting expected value difference to the incumbent. [Against state-only assignments](development/splitvalue.csv), map winner Brier moved from 0.152406 to 0.152361 and team Brier from 0.150678 to 0.150643. Both intervals include zero. Against motion alone the map gain was under 0.000002. Keep the incumbent and leave validation closed.

### Do defenders shift together, and who fills the gap?

Run splitfuture16.py again to cache all shifts for linked windows. The earlier leading-shift aggregate is unchanged. Run splitcluster16.py. In [1,185 of 5,671 linked windows](development/splitcluster.csv) at least two defenders shifted toward the same region. Keep the shifting players fixed and permute directions within groups defined by map, distance to each region, speed, prior relative progress and clock. Across 499 permutations the mean was 1,134 with a central range of 1,115 to 1,154. Fifteen of 16 series exceeded the permutation expectation. Only 3,446 of 5,861 shifts had another candidate in their group. Shared circumstances can produce this pattern even without communication.

Run splitanchor16.py and splitvacancy16.py with --utility. Define a local defender by a route of at most 750 units to the region closest to the current carrier. In 2,291 linked windows exactly one CT was local at cutoff. Three seconds later [201 were alive outside the region without replacement and 75 had been killed without replacement](development/splitanchor.csv). Attackers won 18.5 percentage points more often than the team-transfer route forecast in the latter group and 1.6 points less often in the former. The carrier averaged 1,042 versus 2,566 route units away. These are retrospective groups with different starting risks.

[Forecasting withdrawal without replacement](development/splitvacancy.csv) on held-out maps scored 0.096627 Brier with the defender's own movement and cues, versus 0.103244 with a teammate's and 0.101870 with neither. The corresponding death forecast scored 0.039038 versus 0.040460 and 0.040003. The winner adjustment against the state model worsened map Brier to 0.152417.

Run splitjoint16.py with --utility on one GPU worker, then splitscore16.py with --utility. Sum over all 243 combinations of five defenders each shifting toward one of two regions or making no qualifying shift. A defender dead by the three-second endpoint cannot qualify. Use pair terms for two defenders shifting toward the same or opposite regions. Compare constant terms, terms conditioned on proximity, aligned movement and recent potential sight of a common attacker, and cyclic reassignment among living defenders. Also test the independent product preserving every defender's forecast probabilities. Train and score rotation labels only where the follow-up snapshot exists. Apply expected winner changes to all eligible windows without checking future availability.

[Map-transfer Brier for two or more defenders shifting toward the same region](development/splitscore.csv) improved from 0.144511 with the matched independent product to 0.143843 jointly. Constant pair terms scored 0.143743 and reassigned pair features scored 0.143697. This supports dependence among shifts but offers little evidence for identifying the particular pair from these features. Adding half the expected winner difference against the matched product gave 0.152409 on maps and 0.150682 on teams. Keep the incumbent. All comparisons use development folds.

### Can an isolated defender be caught before recent contact?

The [Esports.gg role guide](https://esports.gg/news/counter-strike-2/all-roles-in-cs2/) motivates testing how long an anchor can hold for backup. Use the same 750-unit definition as above. Run splitcensor16.py, splitcross16.py, splitdanger16.py, splitpaths16.py and splitmatch16.py with --utility in that order using the development caches. Include all eligible windows for three-second death forecasts. [Missing follow-up](development/splitcensor.csv) matters. In 59 windows lacking a later snapshot there were 11 deaths, compared with 88 deaths in 2,291 linked windows.

Exclude defenders with damage exchanged over two seconds or possible enemy sight in either direction at three samples spanning the last second. Project attacker and defender movement half a second and one second ahead from cutoff. Count attackers who could see the same projected defender position at the same horizon, using map geometry, facing and current smoke and flash estimates. The projections describe possible exposures. Demos do not tell us whether anyone noticed the threat.

In [2,166 qualifying windows](development/splitcross.csv), attackers killed the defender within three seconds in 15 of 74 projected exposures and 36 of 2,092 other windows. Projected attackers earned 12 of those 15 kills. Exposed defenders were typically much closer to attackers. [Matching without replacement](development/splitmatch.csv) on map, nearest attacker route, carrier route to region, health, gear, clock and alive counts across different rounds gave eight deaths versus two in 49 pairs. Tighter limits left only 15 pairs with zero deaths. These observational comparisons are sensitive to overlap and cannot establish causality.

[Forward movement](development/splitdanger.csv) improved map-transfer death Brier in this subset from 0.031874 to 0.031355. [Common paths](development/splitpaths.csv) scored 0.030315 versus 0.030594 for separate exposures and 0.029704 for the existing first-kill model. Series bootstrap intervals for these differences include zero. Applying half the forward model's risk change weighted by estimated winner differences worsened round Brier from 0.152406 to 0.152414 on maps and 0.150678 to 0.150687 on teams. Keep the incumbent.

### Steps before contact and the race for backup

Run splitear16.py with embreex and splitstep16.py, splitnade16.py and splithelp16.py with --utility. Use development folds only. In the same 2,166 windows without recent estimated sight or damage, interpolate the defender position at the latest recorded step per living attacker per half-second bin. Compare distance to the demo player_sound radius. A message in range cannot establish audibility through walls or a player's awareness.

[In the preceding second](development/splitear.csv), 381 windows had an enemy step in range of the isolated CT. The CT died within three seconds in 33 cases, including 22 where the killer had a step in range. Only three deaths occurred in 336 windows where steps reached teammates alone. Greedy matching without replacement on map, nearest enemy distance within 100 and that enemy's last second of displacement within 50 across different rounds left 17 deaths versus two in 255 pairs. Nearest enemy distance averaged 679 versus 684. For 46 linked deaths only, a separate retrospective check sampled potential sight every half second before death. Fifteen had no sample showing an attacker. Brief exposures can fall between samples.

[Adding footsteps to movement, approach speed and projected exposure](development/splitstep.csv) worsened death Brier from 0.029719 to 0.029862 across maps and from 0.029859 to 0.030015 across teams. Using the preceding second instead, or permuting living emitters or listeners within their teams, gave differences with series intervals spanning zero. The matched association leaves important differences in approach geometry uncontrolled.

[Xplay's anchor guide](https://xplay.gg/blog/cs2-ct-anchor-positions-practice/) suggests testing whether delaying a fight gives teammates time to arrive. [Recent grenade activity](development/splitnade.csv) uses grenade_thrown in the two seconds ending at cutoff with grenade weapon_fire as a fallback where the former is unavailable. At +3 seconds, another CT occupied the region in 18/192 windows with an anchor throw versus 256/2,099 without. Throws by other living CTs showed 69/377 versus 205/1,914, with closer backup at cutoff (median 1,205 versus 1,312 units). Inventory loss captured 184/192 anchor throw windows with 21 additional positives. These comparisons cannot identify a grenade's effect or where it landed.

[Predicting joint occupancy](development/splithelp.csv) requires the anchor and at least one teammate alive inside the region at +3 seconds. This happened in 234 of 2,291 linked windows. Rank the three nearest live CTs and project their remaining distance to the boundary using individual route progress over the last second. Map-transfer Brier improved from 0.096678 for state to 0.087999, versus 0.090493 reassigning progress among live teammates for the projection and 0.088735 using earlier progress. Team-transfer scores were 0.095584, 0.086469, 0.089043 and 0.086845 respectively. Identity mattered more consistently than timing. Adding cues and utility to the motion model failed to improve on motion alone. The winner adjustment applies half the projected versus state probability change times a fold-trained conditional win difference to all 2,350 windows, including those missing follow-up. Round Brier worsened from 0.152406 to 0.152411 across maps. Keep the incumbent.

### Do players react to a specific opponent's sound cue?

Run stepbrakeall16.py from the repository root using the pulse caches, then shotorient16.py and cuepairwin16.py with --utility. These tests cover all ten player slots in development.

[Footstep onsets](development/stepbrakeall.csv) allow a comparison between two opponents of the same emitter on opposite sides of the recorded radius. Match within 300 units of the boundary on earlier speed, pre-event speed and radial movement. In 903 pairs the inside player changed speed by 1.21 units/s more after accounting for the prior trend. Outward movement changed by 2.12 units/s less. This gives little support for extra braking or retreat at the nominal radius.

[Gunfire orientation](development/shotorient.csv) compares half-second turns before and after the first occupied firing bin following quiet bins. Hold the bearing fixed at the end of the firing bin. For nearby enemies with blocked rays throughout, exclude listeners with sampled enemy sight, damage dealt or taken, or shots of their own. Across 1,088 links in 760 windows, yaw error shrank by 5.44 degrees after versus 1.66 before. The series bootstrap interval for the difference was 1.46 to 6.75 degrees. Across all enemy links the difference was only 0.22 degrees with an interval spanning zero. These are selected surviving listeners. Gunfire is a proxy and callouts or shared movement may explain turns.

[Round forecasts](development/cuepairwin.csv) consider all 50 directed opposing pairs. Use cues 32–63 ticks before cutoff and measure turning, approach, low speed and firing over the last 32 ticks. Require a living source at reaction start, a surviving responder and no estimated responder sight of the source at either end of the cue bin. Use interpolated range for recorded steps and distance weighting for both cues. Compare against the same actions and signals aggregated separately. Reassign weighted source signals cyclically among living teammates or substitute actions from before the cue. Add half the fold-trained probability difference to the incumbent.

Gunfire pairing moved map Brier from 0.152406 to 0.152367 versus 0.152392 reassigned and 0.152471 with prior actions. Team Brier moved from 0.150678 to 0.150659. Both gain intervals include zero. Footstep pairing worsened map Brier to 0.152590 and team Brier to 0.150872. Keep the incumbent. These tests measure prediction and cannot identify the causal effect of hearing or reacting.

### Does a teammate cover a retreat after gunfire?

[Durst et al.](https://doi.org/10.1111/cgf.15173) study coordinated movement in CS:GO. Here we test whether pairing two opponents of a CS2 shooter helps predict who damages that shooter. Run shotcover16.py, stepcover16.py and cueassist16.py with --utility from the repository root.

[After gunfire](development/shotcover.csv), the nearest surviving opponent within 1,000 units moved away by over 30 horizontal units while a different ready opponent aimed within 20 degrees of the shooter in 95/1,330 cases, up from 61 before. In the following five seconds shooters died in 22/95 cases versus 10/87 retreats without supporting aim. Thirteen of the 22 were killed by an aligned helper. Requiring potential sight left only ten cases and two deaths. Broad aim can point through walls. Selection on survival, common threats and communication limit interpretation.

[At 5,053 step onsets](development/stepcover.csv), the event-weighted rate of two in-range opponents each reducing yaw error by at least ten degrees fell from 4.07% to 3.86%. Comparison with another enemy without a recorded step in the same bin gave little evidence of coordinated turning to the source.

[Two-second damage forecasts](development/cueassist.csv) use all shooters firing 32–63 ticks before cutoff with at least two opponents still alive alongside the shooter at cutoff. Rank those opponents by distance at the end of the firing bin. The second closest damaged the shooter in 179/2,495 cases. The strong model includes separate actions, readiness, aim, sight, damage and state. Add products of the nearest opponent's retreat, turning and firing with the second opponent's movement, turning and firing. The frozen variant measures actions in the half second preceding the firing bin with bearings fixed at its start. This bin can follow earlier shots. All predictions are made at cutoff.

Map-transfer damage Brier improved from 0.051149 to 0.050823 with those earlier interactions. Substituting the third opponent where available scored 0.051277. Post-shot interactions scored 0.051184. Corresponding team scores were 0.050272, 0.049933, 0.050422 and 0.050374. Earlier positioning and engagement deserve further tests. This does not establish a reaction to sound.

Apply half the damage probability change weighted by fold-trained differences in conditional win probabilities and sum over shooters at each cutoff. Frozen versus strong moved winner Brier from 0.152406 to 0.152403 on maps and 0.150678 to 0.150675 on teams. These exploratory changes are tiny after many development comparisons. Keep the incumbent.

### Separating the opening shot from ongoing fights

Run cueburst16.py, stepwarn16.py and syncpeek16.py with --utility. All results use development folds or descriptive development samples.

[Pre-shot pairing](development/cueburst.csv) survived adding absolute movement and turn magnitudes and products of each player's own actions to the individual baseline. Second-opponent damage Brier improved from 0.051125 to 0.050860 across maps and 0.050045 to 0.049739 across teams. The map gain was 0.000182 for 1,042 shooters without a shot in the preceding second and 0.000311 for 1,453 repeat shooters. Both subgroup intervals include zero. The combined map winner adjustment changed Brier from 0.152406 to 0.152404. These small exploratory gains do not justify replacing the incumbent.

Check whether ranking opponents after the shot selected the effect. In 1,378 cases the same three opponents ranked first through third using living players at the start of the firing bin and again using end-of-bin positions of cutoff survivors. Map damage Brier improved from 0.050233 to 0.049691. Restricting the second and third to within 400 units of each other in distance to the shooter left 945 cases and 52 positives. The real pair scored 0.044904 versus 0.045108 substituting the third, with an interval spanning zero. Specific partner identity remains uncertain. The [simultaneous firing coefficient](development/cuecoeff.csv) was negative in every map fold of the joint model. The term alone gave an uncertain 0.000083 gain. Coefficients are conditional associations.

[Footsteps before blocked gunfire](development/stepwarn.csv) provided no reliable evidence for a change in turning. Within 1,000 units, match 254 pairs by demo, side, range and initial yaw error across different rounds. The difference in post-shot versus prior turn toward the shooter was −1.06 degrees with a series interval of −5.87 to 5.45. Exclude steps in the firing bin to avoid ordering ambiguity. Potential range cannot confirm hearing.

[Shared sight of one enemy](development/syncpeek.csv) was synchronized when neither teammate had estimated sight half a second earlier and staggered when one did. Neither had sight one second earlier. In the subset with no recent damage between these players and usable tick timing, teammates dealt the first damage within a second in 100/185 decisive synchronized cases and 21/37 staggered cases. Both teammates damaged the target in 37/225 versus 4/41 total cases. Surviving until shared sight can select successful staggered entries. Simultaneous sight can result from enemy movement.

### Count lost duels before backup and test divided attention

Run firstpeek16.py, stepdivert16.py, shotdivert16.py and peekangle16.py with --utility. All comparisons use development demos.

[Starting at the first sampled solo exposure](development/firstpeek.csv) after a blank frame changes the earlier staggered comparison. Of 5,733 entries with a living teammate, 1,180 original observers were dead half a second later. In 295 entries a teammate then had potential sight of the target. In 63 of those the original observer was dead. Within-bin order is unknown. Restrict to decisive exchanges with usable tick order over the second following solo exposure. The observer's team hit first in 50/86 retained cases versus 34/97 excluded cases where a teammate had sight. Pooling gives 84/183 (45.9%). Requiring both players to remain visible to our sampling procedure selects a more successful subset.

[Turning toward a footstep and away from a rival](development/stepdivert.csv) by at least ten degrees each was associated with more incoming damage at two seconds, 155/835 versus 112/835 matched on series, side, angles and distances across different rounds. The rival dealt the first damage in 43/835 on both sides. The sample excludes deaths during the response.

[Gunfire](development/shotcost.csv) uses the nearest surviving enemy firing 32–63 ticks before cutoff. Select a different living enemy nearest the responder's initial 3D aim. Over the final half second, measure horizontal turning relative to both fixed bearings. In 8,576 player windows the rival dealt damage within two seconds in 343 cases. [Modeling the smaller of the two positive yaw changes](development/shotdivert.csv) together with rival aim and sight worsened map damage Brier from 0.037584 with separate movements to 0.037635. Earlier movement and alternate rival controls were similar. Half the predicted damage change weighted by fold-trained conditional win differences left map winner Brier at 0.152406 and team Brier at 0.150678. Keep the incumbent.

[Dignitas recommends isolating angles](https://dignitas.gg/articles/cs2-how-to-improve-your-peeks). At [new solo exposure](development/peekangle.csv), select the closest other enemy within 1,000 units. That rival dealt damage in the next half second in 109/218 cases with potential sight and aim within 20 degrees, versus 31/1,733 with blocked map rays. Only four open cases had the rival firing during the preceding bin and aligned with a different teammate at the sample without covering the observer. Those cases cannot establish whether distracting the rival offers protection. These are observational associations and replay estimates of opportunity.

### Can we forecast danger before the angle opens?

Run twinray16.py and steplane16.py (requires embreex), then angleloss16.py on one GPU followed by anglepart16.py. Use --utility and development caches.

[For players outside current estimated enemy sight](development/twinray.csv), project torso rays across four movement alternatives per player, freezing smoke, flash and current aim. At a common time and victim position within a second, one opponent initially aimed within 20 degrees corresponded to 347/1,740 first deaths within three seconds, two to 38/153. The difference interval includes zero. With blocked rays and no recent sight or damage the rates were 19.1% and 19.4%. Threats are possible paths, without evidence that players intended or noticed them.

[Footstep avoidance](development/steplane.csv) compares movers with both open and safe movement options, matched on map, side, speed, straight-path risk, current lanes and threat distance. Within one second 54/154 opened a new lane after steps from a potential threat versus 64/154 without. At half a second the comparison reversed to 40/93 versus 32/93. Only linked survivors qualify. These rays use fixed enemy eyes and observed future torso locations for evaluation, ignoring aim, smoke and penetration.

[First victim forecasts](development/angleloss.csv) compete over ten slots plus no unique credited enemy kill within three seconds. Pool each shooter's possible paths over three half-second horizons, weighting by readiness and current aim. Compare individual exposure summaries with simultaneous threats sharing one victim path and time. Controls rotate horizons independently by shooter slot or add reversed movement overlaps. The hidden outcome sums probabilities of victims outside all estimated enemy sight at cutoff.

Individual projections improved map victim Brier from 0.277943 to 0.266285 across all 16 series. Joint exposure scored 0.266291 and the existing duel model scored 0.261585. For the hidden outcome the scores were 0.102577, 0.095870, 0.095915 and 0.095337 respectively. The extra overlap features gave no reliable improvement.

[Winner decomposition](development/anglepart.csv) splits the change in predicted first-loss probabilities into event frequency and which side loses, averaging both orders of substitution. Weight by fold-trained outcomes and apply half the probability change. The individual projection correction relative to state moved map winner Brier from 0.152406 to 0.152329 and team Brier from 0.150678 to 0.150607. Both series intervals include zero. Relative to the stronger duel model the corrections worsened both scores, especially the event frequency component. Keep the incumbent.

### Does higher-frequency movement help?

Run finepose16.py with --utility to sample all 83 development demos every eight ticks for two seconds through each cutoff. Check health and living positions against the half-second archive. Fine movement features are zeroed for 67 of 230,956 living tracks with missing samples. Positions describe movement and do not identify pressed keys. Run finecheck16.py, fineray16.py with embreex, fineduel16.py, stepreverse16.py and reloadguard16.py with --utility.

[Half-second position forecasts](development/finecheck.csv) from the last 125 ms of displacement reduced mean horizontal error from 29.61 to 25.58 units versus a 500 ms estimate. All 16 series improved. For 919 observations where recent speed dropped below 40 units/s from a half-second average above 96, error fell from 76.55 to 37.23. Staying still scored 37.01. These diagnostics forecast the last half second of recorded history among complete living tracks.

[Static torso rays](development/fineray.csv) also improved over the last half second on surviving opposing pairs. Extrapolate both players horizontally and freeze movement that intersects map geometry. The faster estimate caught 751 of 1,618 newly open rays versus 639 and reduced false openings from 751 to 734. All ray errors fell from 2,364 to 2,164. These are geometry tests without smoke, flash or aim. The local projection cache for subsequent models starts at cutoff, separately from this diagnostic.

[Conditional duel direction](development/fineduel.csv) holds the existing encounter probabilities fixed. Add recent speeds, stops, reversals and extra path length, then interact them with enemy steps in estimated range and distance-weighted firearm events in the preceding bin. Compare earlier and reassigned movements. Map Brier given the first pair moved from 0.199238 to 0.199158 with movement and 0.199695 with cue interactions. Winner Brier moved from 0.152406 to 0.152409 and 0.152429. Keep the incumbent.

[Reversal after steps](development/stepreverse.csv) occurred 412 times versus 411 earlier in 7,144 moving listener observations. Subsequent two-second damage occurred in 62/409 reversal cases versus 51/409 matched controls. [At 833 sampled reload starts](development/reloadguard.csv), damage within two seconds occurred in 8/15 cases with a ready enemy having potential sight versus 13/818 without. Only three exposed reloaders had a nearby ready teammate with sight of the threat. Neither test identifies a protective effect.

### Higher-frequency encounters and movement around cues

Run fineedge16.py on one GPU, then finevalue16.py, finefire16.py, fineexit16.py and finestep16.py with --utility. All samples are development only.

[First encounters](development/finevalue.csv) add torso rays projected 250 and 500 ms ahead to the previous movement grid. Compare estimates from 125 ms displacement, 500 ms displacement, reversed short displacement and both forward estimates. Preserve the existing conditional killer probabilities for each unordered pair. Map-transfer directed pair Brier moved from 0.273406 to 0.273216 with short displacement. Its interval spans zero.

To isolate victim identity, preserve each side's total probability of losing a player first and the probability of no unique credited first kill. Redistribute only the victim shares within each side. Victim Brier moved from 0.261585 to 0.261380 across maps and 0.260662 to 0.260470 across teams. Both gains had positive series intervals against the original duel model. Comparisons with the longer and reversed displacement controls remained uncertain.

Estimate conditional winner values using state, casualty side and the victim's health, gear, kit, bomb, grenade count and AWP relative to living teammates. Marginalize over predicted victims. Applying half the full change to the incumbent gave map Brier 0.152404 versus 0.152406 and team Brier 0.150675 versus 0.150678. Neither gain is reliable.

[Shot timing](development/finefire.csv) reveals a reproducible movement pattern. In 626 living histories with exactly one firearm discharge during two seconds, mean horizontal speeds in the 125 ms intervals centered by index at −250 ms, the shot and +250 ms were 94, 52 and 125 units/s. The shot interval ends at or up to seven ticks after firing. The mean dip relative to both flanks was 58 units/s, positive in all 16 series. Nearest nonfiring teammates showed no comparable dip. This identifies movement timing without revealing inputs.

[Leaving exposure](development/fineexit.csv) uses shooters surviving through cutoff with a potential observer at the end of the firing bin. In the more recent bin 27/35 moving above 100 units/s two samples after the shot interval lost all original observers by the next half-second sample, versus 10/21 others. In the earlier bin rates were 11/14 versus 16/20. Sampling order and selection preclude a causal interpretation.

[Turning toward footsteps](development/finestep.csv) across 11,922 potentially in-range links blocked at onset showed an extra 0.50 degrees of yaw gain in the first 125 ms relative to the previous interval. The difference was −0.10 degrees by 250 ms. Interpolating the onset or comparing against a different opponent weakened the early contrast. Demos cannot confirm hearing.

### Forecasting who fires next

Run nextfire16.py, fireintent16.py on one GPU, intentscore16.py, stopshot16.py and finebrake16.py with --utility. Use [separate labels](development/nextfire.csv) for the first firearm discharge 1–192 ticks after cutoff within the round. Verify all 75,663 historical discharges, most recent ages and cutoff health against the old extraction across 83 development demos. Future events only supply targets.

[Player forecasts](development/intentscore.csv) cover 97,265 living player observations. Fit separate logistic models for shooting in 125 ms, shooting in 500 ms and dealing damage in 500 ms. The baseline includes past firing, readiness, coarse speed, enemy aim geometry, recent potential sight, steps in estimated range and projected torso rays. Add 8 Hz speed, slowing, stops and yaw stability. Interact these with current aim proximity, potential enemy sight and own recent shooting. Compare earlier movement and cyclic reassignment to another living teammate.

Map-transfer 125 ms shot Brier improved from 0.011077 to 0.010594, versus 0.010735 with reassigned interactions. Team-transfer Brier improved from 0.011069 to 0.010573. Much of the signal comes from ongoing firing. After 500 ms without firing, only 410 of 94,209 observations preceded a shot within 125 ms and both gain intervals include zero. Over 500 ms the quiet subset improved from 0.012744 to 0.012696 across maps and 0.012736 to 0.012682 across teams.

The winner adjustment uses half the expected change in shooter counts by team times the local probability slope from a fold-trained round model. Immediate-shot adjustments moved Brier from 0.152406 to 0.152398 across maps and 0.150678 to 0.150676 across teams. Both intervals include zero. Keep the incumbent.

[Dignitas's counter-strafing guide](https://dignitas.gg/articles/cs2-a-guide-to-counter-strafing) motivates comparing recent braking with already slow movement. [Match](development/stopshot.csv) ready players below 40 units/s with no recent own fire or incoming damage across different rounds by map, side, broad weapon class, duck amount, potential enemy sight, closest angular error, nearest range and current speed. Of 1,877 pairs, players above 110 units/s two samples earlier fired within half a second 49 times versus 19 for those previously below 40. Only 15 pairs had current potential enemy sight. This does not identify specific keypresses or intent.

[Footstep braking](development/finebrake.csv) at 8 Hz again showed little separation. In 310 matched pairs already moving, the inside-minus-outside change in speed at half a second was +0.54 units/s with a series interval from −6.31 to +7.71. The radius is an estimate of potential audibility.

### Separating the first shot from the first damage

Run fireaudit16.py and stepfirst16.py, then openrace16.py, openscore16.py and openquiet16.py with --utility. Run GPU scripts sequentially. Use development folds throughout.

[Checking the weapon behind each first damage link](development/fireaudit.csv) across all 83 demos explains a discrepancy. In 2,648 of 14,584 directed player pairs with damage in the next three seconds, the attacker had no recorded firearm discharge before or on the hit tick in that interval. All 2,648 involved other damage sources, including 1,683 HE and 787 inferno links. Of 11,765 firearm-only links, 11,761 had a same-tick shot. Posthumous damage also needs a separate model.

[Hidden step onsets](development/stepfirst.csv) show little first-shot advantage. Against the same listener and a matched nonstepping rival, the listener fired first within three seconds 280 times against the emitter versus 281 against the comparison enemy in 2,457 pairs. Firing first and dealing the first pair damage at or after that shot occurred 42 versus 19 times, narrowing to eight versus seven in 380 tighter matches. Targets and actual hearing are unknown.

Following the competing-event idea in [DeepHit](https://ojs.aaai.org/index.php/AAAI/article/download/11842/11701), use a fixed 500 ms window and compete over ten possible first shooters. Split each into whether that player also dealt the first damage on or after firing. Group tied first shooters with no unique shooter and count ties separately. [Of 2,150 unique first shooters](development/openlabels.csv), 516 also dealt the first damage under this rule. Damage includes utility. The timing does not establish that the first bullet caused the hit.

[Adding 8 Hz movement and interactions with aim, sight and previous fire](development/openscore.csv) reduced map first-shooter Brier from 0.204990 to 0.198608 and team Brier from 0.204817 to 0.198144. On maps, reassigning movement in the interactions scored 0.203740. With side and success probabilities fixed, redistributing probability among teammates improved joint Brier from 0.222495 to 0.221741. Most gains came from ongoing fights.

[Training separately after 500 ms without any gunfire](development/openquiet.csv) reduced first-shooter Brier on 10,200 quiet windows from 0.117944 to 0.114730 across maps and 0.117918 to 0.114722 across teams. Both improved in 14 of 16 series. Extra target tracking failed to improve on this. The change in who fired and dealt first damage was uncertain. Weight changes in side and success probabilities by fold-trained conditional round values and apply half the change in quiet windows. Overall winner Brier moved from 0.152406 to 0.152406 on maps and 0.150678 to 0.150675 on teams. Keep the incumbent.

### Separating explosive and incendiary damage

Run hurttype16.py, burnstate16.py and burnrange16.py with --utility, then burnrace16.py on one GPU and burnscore16.py. Run flightprobe16.py for the separate projectile audit. Only development demos are used.

[Type-specific damage labels](development/hurttype.csv) record the first opposing hit per attacker, victim and type within three seconds. The earliest across types matched the old pair labels in all 83 demos. Include attackers who died before cutoff. In scored windows there were 672 HE and 403 fire links, including 3 and 15 respectively from attackers already dead. Use these labels only as outcomes.

[At cutoff](development/burnstate.csv), retain each player's latest HE and incendiary weapon_fire event within three seconds and most recent active inferno_startburn origin within eight seconds. Drop expired or extinguished entities using events through cutoff. The origin approximates a fire's extent. [Within 175 units of an active enemy origin](development/burnrange.csv), 86/186 links involved damage from that player within half a second, versus 27/1,394 between 175 and 350 and 0/18,865 farther away. Some of this danger is continuing damage.

[Competing over 50 directed pairs](development/burnscore.csv), split simultaneous first hits equally and include a no-hit option over two seconds. The baseline uses inventory changes, range, aim, equipment and recent damage. Adding release timing and active fire status reduced HE pair Brier from 0.046184 to 0.044204 on held-out maps. For incendiary damage, timing and fire status reduced Brier from 0.049558 to 0.046392. Adding victim distance, projected distance and vertical separation from the fire origin reduced it to 0.041243. Victim Brier was 0.041012 versus 0.045897 when assigning another living teammate's position and movement. Team-transfer pair Brier improved from 0.049616 to 0.041221.

Apply half the expected winner change using fold-trained values for which side deals the first damage of a given type. Fire improved map winner Brier from 0.152406 to 0.152393 and team Brier from 0.150678 to 0.150671. Both intervals include zero. Keep the incumbent.

[HE projectile audit](development/flightprobe.csv) on five maps found a unique new entity for all 372 launches using owner, throw tick and the previous tick's entity set. All 366 unambiguously matched detonations occurred 104 ticks after launch. The projectile remained in the table eight ticks later in every case. Future positions and detonation ages are diagnostics only. Future models should exclude already detonated projectiles at each cutoff.

### Predicting HE blast locations from the demo prefix

Run flight16.py, flightpath16.py with embreex, flightrace16.py on one GPU and burnscore16.py --flight. Separately run flight16.py --truth then flightcheck16.py for landing diagnostics. Run burnescape16.py for movement near infernos. Use --utility for development loaders.

[Across 83 development demos](development/flight.csv), track consecutive HE projectile rows by entity and owner. Drop already detonated entities, tracks aged at least 104 ticks and stationary tracks without launch evidence. Eight stationary cases failed the last check. Keep the latest active grenade per player even after death. In 850 scored windows there were 967 active projectiles.

Estimate velocity by backward differences through cutoff. Project the remaining fuse with gravity of 320 units/s², static map intersections and point reflections retaining 45% of velocity. This approximates collisions and omits moving obstacles. [Independent future event lookup for diagnostics](development/flightcheck.csv) found the expected detonation tick and owner for 966/967 scored grenades. Median error was 311 units using current position, 155 with free flight, 25 retaining 25% of velocity and 5 retaining 45%. The last model's 90th percentile was 20 units. Misses can still be large. No observed detonation position enters the forecast.

[Within two seconds](development/flightlinks.csv), 376/465 HE damage links had an active grenade from the same owner at cutoff. A predicted explosion within 350 units of the current victim torso captured 332 of those 376, with 490 flagged pairs. [Map-transfer Brier for the first HE damage pair](development/flightscore.csv) improved from 0.044208 with release timing to 0.039225 with current location, 0.034805 with free flight and 0.029695 with bounces. Reassigning the victim to another living teammate scored 0.043718. Adding blast sightlines and short player extrapolation scored 0.026263. Team-transfer Brier improved from 0.043775 to 0.026119. All 16 series improved in each split.

The same half-strength winner adjustment based on which side deals the first HE damage worsened map Brier from 0.152406 to 0.152427 and team Brier from 0.150678 to 0.150712. Keep the incumbent. Predicting any damage ignores severity, victim health and how many teammates are caught.

[Movement around active fire](development/burnescape.csv) also mattered descriptively. Match within 350 units of a burn origin on distance, age, height, movement speed and prior HP loss. In the next two seconds 16/242 moving away over the preceding 250 ms took fire damage from the thrower versus 36/242 approaching. These overlapping samples and approximate origins cannot identify a causal effect.

### Can a victim's movement predict how much HE damage they take?

Run blastlabels16, blastavoid16, blastbody16 (Embree) and blastvalue16 after the flight study. [All 83 development demos](development/blastlabels.csv) agree with the earlier HE hit timing labels. Only the outcome extractor uses future hurt and death events. The scored subset contains 465 opposing damage links in two seconds, including 376 with an active projectile and a living target at cutoff. Only 13 of those 376 were lethal.

[Cross-series matching](development/blastavoid.csv) pairs players on current predicted blast distance, remaining fuse, cover, speed and prior radial trend. Across 220 pairs, 48.6% moving away took damage at predicted detonation versus 67.7% moving toward it. The scored-only comparison was 48.4% versus 62.5% over 64 pairs. Movement may reflect existing plans. These demos cannot establish awareness or deliberate evasion.

[Cross-fitted severity forecasts](development/blastvalue.csv) use 48 randomized trees to predict HP loss, death and any hit for each active owner and live enemy. The timing control includes health and armor. Add estimated distance, torso cover, then the clear fraction of five crouch-adjusted body rays. Extrapolate the last 125 ms of horizontal movement for at most half a second, stopping at the current position if the center path is blocked. Reverse the same motion as a directional control. Pair errors weight each of 4,343 opportunities equally.

Map-transfer HP RMSE fell from 7.63 with timing to 4.69 with stationary cover, 4.67 with reversed motion and 4.40 with continued movement. Team-transfer errors were 7.60, 4.68, 4.64 and 4.39. Including a second bounce estimate hurt both. The improvement was smaller for total damage per active window, from 10.97 to 10.77 HP on maps versus stationary cover.

Fit side-specific values of summed damage, deaths and hits on training outcomes conditional on state. Apply half the resulting local probability change using only predicted differences from the timing control at inference. Round Brier worsened from 0.152406 to 0.152422 on maps and 0.150678 to 0.150690 on teams. Retain the incumbent. Validation and independent confirmation remain closed.

### Does reacting to one opponent leave another an opening?

[Hidden steps](development/stepother.csv) showed little evidence of a general penalty. In 621 matched development pairs including extra demos, 7.6% moving away versus 7.9% approaching took damage from another enemy in two seconds. Damage from the emitter was 4.7% versus 7.9%. Both players had to survive to cutoff. [Turning toward hidden gunfire](development/shotother.csv) also gave 23/361 firearm hits by another enemy in three seconds in each tightly matched group. Hits by the source were more common after turns of at least 15 degrees (4.2% versus 0.8%). Engagement decisions may explain this.

Run cueshift16 with Embree and cueshiftscore16. For each live attacker and target, require a different enemy of the target to have stepped within the recorded radius or fired within an approximate 1,500 units 32–63 ticks before cutoff. Check that source was alive and outside estimated unimpaired view at the end of the bin. Sources can overlap and the attacker may also have made noise. These conditions establish neither hearing nor deliberate response.

[Forecast firearm damage within 32 ticks](development/cueshiftscore.csv) using speed, aim, shots, cover, viewport, smoke, flash and projected shooter position. Add the eye-to-torso ray with both players extrapolated 250 ms from their last 125 ms of motion, freezing blocked endpoints. Of 48,923 scored pairs, 384 had hits. Map-transfer pair Brier fell from 0.005133 to 0.005069. Substituting a living teammate's movement scored 0.005129, reversing the target scored 0.005109 and using their movement one second earlier scored 0.005076. The close prior control weakens the case for a specific response.

Value summed expected hits by side using training-fold state and hit counts. Apply half the implied local change versus shooter-only projections to the incumbent. Map round Brier went from 0.152406 to 0.152392 and team Brier from 0.150678 to 0.150667. Both series-bootstrap intervals include zero. The gunfire subset alone worsened slightly on both splits. Keep the incumbent and confirmation sets closed.

### Switching targets before return fire

[Refrag's spray-transfer drill](https://wiki.refrag.gg/en/spray-transfer) varies how opponents appear relative to each other. Run spraypast16 then sprayrace16 after cueshift16. [Across 83 development demos](development/spraypast.csv), 6,938 shooter snapshots had opposing firearm damage in the last 128 ticks including cutoff. All matched prior damage records. Two in extra demos lacked a matching or more recent discharge. Use the last recorded victim on 26 same-tick ties.

[Score each living shooter](development/sprayrace.csv) with at least one live enemy other than the last victim. Within one second 120/2,302 damaged a different opponent before receiving firearm damage, 366 took firearm damage first and the rest had neither decisive event, including one tie. Further hits to the original victim do not end the race. Among 433 rifle cases with three or more discharges in the last half second and one within eight ticks, 29 switched successfully and 108 took damage first. This proxy cannot establish uninterrupted firing or a consistent weapon.

Control for health, equipment, readiness, shot timing and the strongest aim, sight and projected exposure signals across all opponents. Separately pooling opponents other than the last victim lowered map-transfer Brier for successful switches from 0.045480 to 0.041420. Excluding another living rival with the same pool size scored 0.045292. Team scores were 0.044973, 0.040638 and 0.044801 respectively. This advantage partly follows from identifying eligible targets. Adding the previous victim's bearing or projecting the last 125 ms of yaw failed to improve switch Brier consistently over the distinct pool. Reversed and earlier yaw were competitive.

Apply half the local change from expected switch and reply counts by side, valued on training folds conditional on state. Round Brier worsened from 0.152406 to 0.152430 on maps and 0.150678 to 0.150698 on teams. Keep the incumbent.

[Independent step comparison](development/stepspray.csv) matched two opponents of the same recent shooter by range, aim and potential visibility. In 615 development pairs, the shooter damaged 8.9% with a preceding in-range step versus 8.3% without one within the next two seconds. Further matching movement speed reversed the difference in 208 pairs. No clear evidence of an audible cue effect emerged.

### Who covers a surviving killer?

Inspired by [Refrag's crossfire guide](https://refrag.gg/blog/what-is-a-crossfire-cs2-teamplay-fundamentals/), run coverrace16 after spraypast16 and cueshift16. Select the most recent living killer whose latest firearm hit within two seconds was fatal. Require a living teammate. For each surviving enemy, forecast the first firearm damage involving that enemy within two seconds. [Across 975 scored windows and 2,712 enemies](development/coverrace.csv), the enemy hit the killer first 152 times, the killer hit the enemy 71 times, another teammate hit the enemy 136 times and the enemy hit a teammate 129 times. The remaining cases had no decisive event, including three tied outcomes. Early trades before forecast are excluded.

The baseline uses both players' aim, equipment, gunfire and potential sight, survivor counts, time since kill and the killer's nearest teammate. Add all surviving teammates' angles, sight and readiness against that specific enemy, including the reverse direction. Map-transfer five-class Brier improved from 0.246432 to 0.233131. Using another living enemy cyclically scored 0.246316 and using geometry half a second earlier scored 0.241662. Adding projected sight from the last 125 ms of movement reached 0.230270 on maps and 0.228619 on teams versus 0.244726 for the team baseline. Most of the benefit came from forecasting teammates' involvement. The specific Brier for the enemy hitting the killer first moved only from 0.042933 to 0.042621 on maps. This does not demonstrate protection.

Adding the last half second of in-radius steps and gunfire events scored 0.230322 on maps and 0.229084 on teams. Neither improved the overall event forecast. The radius uses interpolated listener position and the last step in the bin. Firearm events identify discharges. Neither establishes hearing.

Fit the round value of side-specific event counts on training folds conditional on state. Apply half the local change from nearest-teammate forecasts to projected coverage. Round Brier moved from 0.152406 to 0.152386 on maps and 0.150678 to 0.150655 on teams. Only 8 and 10 of 16 series improved respectively. The team interval includes zero, and the map interval barely excludes it before accounting for repeated exploration. Keep the incumbent.

[Matched retreat](development/backoff.csv) after a fatal hit was associated with less subsequent gun damage within three seconds (13/91 versus 22/91). Stopping fire alone gave 34/118 versus 32/118. [Rushing toward the killer with footsteps](development/rushtrade.csv) produced five trades versus four in 83 matched pairs. These development comparisons condition on survival and the killer having no later opposing firearm hits through cutoff. They cannot establish causality.

### All ten players' next firearm interactions

[DyRep](https://openreview.net/pdf?id=HyePrhR5KX) motivates joint interaction forecasts. Run firstmutual16 and mutualstep16 for descriptive checks, then mutual16 on CUDA and mutualscore16. At each cutoff, score all 50 directed enemy links. For each living player normalize the ten incident scores together with a no-hit option. Predict their first firearm damage within two seconds, outgoing or incoming, splitting tied labels equally. This shares a score across both participants but allows their competing risks to differ.

[Of 97,265 scored live-player snapshots](development/firstmutual.csv), 5,185 involved firearm damage. Both endpoints shared a first directed hit in 90.5% of these, including ties. Recent shooters were far more likely to interact within two seconds (26.3% versus 3.9% for no discharge in the preceding two seconds). Forcing agreement by taking the smaller endpoint probability and returning the difference to no-hit worsened predictions.

[Development forecasts](development/mutualscore.csv) use equipment, health, speed, shots, aim, viewport, static cover, flash, smoke and short motion projections. Add teammates' current and projected aim against specific opponents. Then include each player's latest recorded step in the last half second within nominal radius of their opponent, interpolating listener position. Rotate step records among live teammates while keeping current pair geometry fixed as a control.

Per-player Brier on maps was 0.075488 for pair features, 0.075521 with teammate coverage, 0.075481 with reassigned steps and 0.075310 with actual steps. On teams it was 0.075223, 0.075271, 0.075190 and 0.075046 respectively. With equal weight within each window and the usual series weights, actual steps beat reassignment in 12/16 map and 13/16 team series. Among active cases, map forecasts identified the correct direction 65.8% of the time and both direction and opponent 54.8% of the time. These conditional accuracies exclude no-hit cases.

[Matched alternatives](development/mutualstep.csv) give a reason for caution. Among 674 development comparisons matched on movement speed through the step interval as well as prior movement, visibility, range and aim, the stepping opponent was involved first 17 times versus 19 for the quiet opponent. Movement may explain much of the small predictive gain. Replay messages cannot establish hearing.

Apply half the estimated local round probability change from side-specific counts of players dealing or receiving damage first, valued in training folds conditional on state. With steps, map round Brier changed from 0.152406 to 0.152392 and team Brier from 0.150678 to 0.150673. Both intervals include zero. Coverage without steps performed slightly better on round outcomes. Keep the incumbent and confirmation sets closed.

### Movement, footsteps and the nominal hearing radius

Run mutualmotion16 on CUDA then mutualmotionscore16. Add each player's 8 Hz peak, current and prior horizontal speed, slowing and radial motion toward the other player. Interpolate listener position at the most recent step in the past half second. Test the recorded radius, multipliers of 0.65 and 1.5, no radius filter and the preceding half second. These sensitivity tests follow the [negative control principle](https://pmc.ncbi.nlm.nih.gov/articles/PMC3053408/). None proves what anyone heard.

[Map-transfer player Brier](development/mutualmotionscore.csv) fell from 0.075532 with coverage to 0.075215 with movement. Adding in-range steps gave 0.075079, but widening the radius from 1,100 to 1,650 units gave 0.075072 and using older steps gave 0.075099. Team-transfer scores were 0.075277, 0.074928, 0.074768, 0.074751 and 0.074807 respectively. The weighted player improvement from movement held across both splits. Intervals for adding steps at the recorded radius included zero on both. Table Brier averages live players. Series intervals use the mean loss per window with the usual development weights.

Apply the previous half-strength round adjustment separately for each comparison. Movement versus coverage gave 0.152384 on maps and 0.150665 on teams. Both gains were uncertain. Adding nominal-radius steps versus movement alone worsened the incumbent from 0.152406 to 0.152421 and 0.150678 to 0.150693. Retain the incumbent.

[Matched firearm interactions](development/radiusmutual.csv) within 50 units of the nominal boundary occurred in 91/1,811 cases inside versus 89/1,811 outside over the next two seconds. A wider band also gave a gap at a placebo boundary of 900 units. [Fast movement behind cover](development/fastquiet.csv) gave a more specific lead. Across 612 closely speed-matched pairs with all four static rays blocked at the anchor, yaw error to the fixed source bearing fell by 0.23° over 500 ms after a recorded step and increased by 2.31° with silent movement. The difference after subtracting prior turning was 2.37°. There was no additional braking. The silent condition excludes steps through the response interval, and both players had to survive it. This descriptive association could reflect movement plans.

### Holding aim ahead of a possible peek

[Dignitas discusses adjusting aim for wide swings and short peeks](https://dignitas.gg/articles/cs2-how-to-hold-angles-like-pros). Run holdlead16 on CUDA after fineray16 and mutualmotion16, then holdleadscore16. Start with movement and in-range footsteps. Add current head alignment, static obstruction and projected torso rays. Freeze gaze and extrapolate both players horizontally for 125, 250 and 500 ms. Compare with reversing the opponent's velocity, using their velocity one second earlier or borrowing a teammate's. Keep the same projected opening rays across these controls. The 125 ms alignment uses the 250 ms ray as a proxy. Current flash and smoke gate the opening interaction. These are estimates of possible exposure.

[Across all living players](development/holdleadscore.csv), map-transfer next-interaction Brier fell from 0.075053 to 0.074413 with head alignment and rays, then 0.074079 with movement projections. Earlier velocity scored 0.074078. [Among 824 player snapshots](development/holdsubset.csv) aimed within 10° horizontally at a fully blocked opponent with a projected opening, forward projection scored 0.6156 versus 0.6228 reversed, 0.6211 earlier and 0.6247 reassigned. This subset had 483 active cases and scores each player's next interaction with any enemy.

Adding aim steadiness over the last half second and interactions with preceding steps and gunfire lowered overall map Brier to 0.073904. Earlier steadiness scored 0.073971 and edged out current steadiness in the aimed subset. No clear evidence isolates a deliberate sound response.

The half-strength winner adjustment from forward projections relative to the starting movement model improved round Brier from 0.152406 to 0.152371 on maps and 0.150678 to 0.150645 on teams. Both exploratory series intervals exclude zero before accounting for multiple comparisons. Map calibration error rose from 0.02256 to 0.02302. Earlier movement and reassigned controls were competitive, and the absolute gains are small. Keep the incumbent pending stronger evidence.

[Matched development comparisons](development/holdshot.csv) used a blocked torso and projected opening. Players who stayed within 10° of the current bearing for half a second took the first hit from that rival in 86/433 cases versus 118/433 for those turning onto the angle. First hits dealt were similar at 123 versus 124. Matching includes prior enemy fire, current angle, range, speed and opposing aim. These are associations.

[Rechecking hidden footsteps](development/quietopen.csv) with four static rays every 125 ms and interpolated crouch height, the difference in turning after subtracting prior trends persisted at 2.46° across 581 tightly matched pairs with rays blocked for the full half second. This analysis uses subsequent poses only to describe the response. It cannot establish hearing.

### Where did the projected-aim gain come from?

Rerun holdleadscore16 to cache window forecasts, then holdrobust16, holdcue16, intercept16 on CUDA and interceptscore16. [The fixed forward adjustment](development/holdsummary.csv) improved six of eight maps on both development splits. Dropping any one map or series still gave positive mean gains. Removing the 5% largest absolute forecast shifts reduced the Brier gain from 0.000035 to 0.000001 on maps and from 0.000033 to −0.000002 on teams. Replacing target velocity with a living teammate's improved all eight maps and slightly outscored the forward version on both splits. The results give little support for a unique target-motion advantage.

[The 771 windows with a predicted opening behind cover](development/holdgroups.csv) represented 7.4% of forecast weight and contributed 84% of the forward gain on maps and 60% on teams. Openings with and without in-range steps or recorded gunfire in the preceding 32–63 ticks both contributed. Any qualifying pair selects the window. Credit cannot be assigned to that pair from this breakdown. Use the geometry rows for mutually exclusive groups.

[Controlled FPS aiming experiments](https://research.nvidia.com/sites/default/files/pubs/2019-11_Latency-of-30/FPS_Tasks_sa2019_AuthorVersion.pdf) motivate separating target and observer motion. Freeze facing, project horizontal motion and solve for closest approach of the estimated head and chest to the aim line over half a second. Use time, miss distance and sight at the nearest sampled time. The two distance scales are model features, not measured hitboxes. Controls change only the added closest-approach calculation. The underlying forward model and projected rays remain fixed.

[Adding both players' relative motion](development/interceptscore.csv) worsened per-player Brier from 0.074094 to 0.074119 on maps and 0.073766 to 0.073784 on teams. The target-only calculation gave small round improvements of about 0.000012 on each split with intervals crossing zero. Keep the incumbent. Joint optimization across variants changes the fitted baseline slightly between runs, so compare models within each run.

### How much do movement probabilities help?

Run pathbelief16 on CUDA after pathgrid16 and holdlead16, followed by pathbeliefscore16 and jointpath16. Start with the projected aim model. Compare straight sightlines with all 16 combinations of stopping, continuing and turning 45° either way. Use mean torso exposure and its variance across paths at 0.5, 1 and 1.5 seconds. Estimate weights within training folds by mapping historical half-second movements to their closest endpoint. Condition on prior speed, braking and lateral movement, optionally adding own gunfire, potential enemy sight and in-range hidden enemy steps. Reuse the same weights at each horizon.

[Historical path choice](development/pathchoice.csv) improved slightly with context over motion alone on maps (Brier 0.55546 to 0.55377). [Next firearm interaction](development/pathbeliefscore.csv) improved more with uniform weights. Map-transfer Brier fell from 0.074061 to 0.073492 for straight paths and 0.072825 for uniform paths. Context weights scored 0.072958 and rotating those weights among live teammates scored 0.073219. Uniform paths improved on projected aim alone in 16/16 map and 15/16 team series. Round Brier with uniform paths moved from 0.152406 to 0.152392 on maps and 0.150678 to 0.150672 on teams. Straight paths scored 0.152370 and 0.150654. All four round gain intervals include zero. Keep the incumbent.

Inspired by [M2I](https://openaccess.thecvf.com/content/CVPR2022/papers/Sun_M2I_From_Factored_Marginal_Trajectory_Prediction_to_Interactive_Prediction_CVPR_2022_paper.pdf), test dependence between moving opponents within 1,500 units. [Across 45,595 historical pairs](development/jointpath.csv), the detailed joint table with 100 smoothing counts scored 2.2030 map log loss versus 2.1970 for the product of its own marginals. This sparse table did not establish a benefit from modeling dependence.

[Nearby enemy fire](development/shotpath.csv) showed a clearer association with heading changes. Among surviving movers who did not fire, 30.5% changed direction by at least 45° versus 23.7% in quiet periods weighted by map, side, starting speed and braking. Restricting to a nearby rival and no recent HP loss gave 30.4% versus 24.6%. [Hidden footsteps](development/steppath.csv) gave 28.2% versus 27.4% across 827 matched pairs with silent movement. These analyses use different heading windows. Neither can establish who heard a sound.

### Which way do players move after gunfire?

Run shotdodge16 and helpturn16 for development comparisons, then dodgerace16 on CUDA and dodgescore16. [Counter-strafing after firing](https://dignitas.gg/articles/cs2-a-guide-to-counter-strafing) and [slowing after damage](https://store.steampowered.com/news/posts/?appids=730&enddate=1725399688&feed=steam_community_announcements) can complicate movement interpretation. Compare moving players who did not fire during a half-second bin when their nearest living enemy within 1,000 units fired against players in quiet bins. Require survival through the following half second. Match on map, side, prior HP loss indicator, speed, braking, movement direction, range and both yaw errors.

[Across 2,218 matched pairs](development/shotdodge.csv), 49.2% moved sideways versus 48.7% in quiet periods. Approaching, retreating and stopping accounted for 25.0%, 11.3% and 14.6% after gunfire. These directions describe final velocity relative to the rival's earlier bearing. They cannot identify deliberate dodges.

[Another enemy dealt the first incoming firearm damage](development/dodgeother.csv) in the following two seconds in 132/1,751 cases after nearby fire versus 71/1,751 quiet cases after further matching on other enemies' numbers, proximity, aim and possible sight. When the nearest opponent was the only player firing, the comparison narrowed to 50/851 versus 33/851. These observations can reflect broader fights, common routes and the timing of engagement.

[Among 658 nearby teammate-hit observations](development/helpturn.csv), players turned 3.48° more toward the shooter than toward a similarly situated rival after subtracting prior turns. The gap was 0.73° in scored demos and 5.48° in extra demos. Movement toward the shooter barely differed.

[Next-interaction forecasts](development/dodgeracescore.csv) start with uniform movement paths. Compare motion relative to the shooter's fixed bearing before and after a firing bin ending half a second before forecast. Include movement speed, heading, lateral and radial changes, braking, return fire and yaw. Compare earlier motion and reassign the discharge flag to another living teammate. A separate variant uses the shooter's latest recorded firearm hit on the observer's teammate in the bin. None improved overall player Brier on both splits. Map Brier worsened from 0.072861 to 0.073036 with the response features. The teammate-hit variant gave round Brier 0.152393 on maps and 0.150654 on teams, with both gain intervals spanning zero. Retain the incumbent. Discharges and replay visibility cannot establish perception.

### Shared firing lanes and recorded shot direction

[Trade spacing](https://scope.gg/guides/cs2-trade-kills/) suggests testing two attackers' opportunities against one target. Run copeekmatch16, copeek16 on CUDA and copeekscore16. [Matching other opponents' firing lanes and recent cues](development/copeekmatch.csv) reduced the gap in first incoming damage from another opponent after nearby gunfire from 4.78 percentage points to 1.59 (4.05% versus 2.45% in 1,508 pairs). These controls include movement after the shot and exclude some clusters of gunfire. The comparison changes the sample and cannot identify causality.

For each attacker, sum other teammates' projected sightlines toward the same opponent, weighting by current aim and readiness. Average over attacker paths, then compare overlapping exposure along the same target path with independent path averages, shifted timing, earlier fire and reassigned players. [Map-transfer player Brier](development/copeekscore.csv) was 0.072808 with uniform path features alone and 0.072818 with shared exposure. Round Brier worsened from 0.152406 to 0.152429 on maps and 0.150678 to 0.150707 on teams. Keep the incumbent.

[In 1,936 scored snapshots](development/copeekother.csv) after the nearest enemy fired within 1,000 units, another opponent dealt damage as the player's next firearm interaction 6.46% of the time. Shared exposure raised the mean forecast from 4.32% to 5.02%, but reassigning the target performed similarly. This outcome counts outgoing hits as competing events.

Run impactprobe16, bulletpose16 and bulletcheck16. [No explicit bullet impacts](development/impactprobe.csv) appeared in 83 development demos, but [fire_bullets](development/bulletpose.csv) supplied shot origins, angles and accuracy fields in every demo. Of 16,796 shooter observations with a discharge in the past two seconds, 16,786 matched the latest shot tick and ten matched an earlier shot. Scoped and airborne fields were unavailable.

[Shot-angle audit](development/bulletcheck.csv) uses cases where the last matched shot coincided with the shooter's latest damaging hit and at least two enemies were alive at the preceding 8 Hz sample. Rank rivals by angular distance from the recorded firing direction to their estimated torso. Across 918 scored cases the victim ranked first 98.9% of the time, versus 96.3% with preceding aim and 35.4% with mirrored yaw. Median angular error fell from 1.42° to 0.83°. These are retrospective checks restricted to hits. They do not validate intended targets on misses, bullet trajectories or who heard the shot.

### Are players more likely to fire after a shot aimed toward them?

Run bulletfields16 and bulletdodge16 after bulletpose16, then bulletray16 with Embree, bulletrace16 on CUDA and bulletscore16. The [CS2 event schema](https://github.com/SteamTracking/GameTracking-CS2/blob/master/Protobufs/cs_gameevents.proto) separates angles, spread, recoil and inaccuracy. [Among recorded latest shots](development/bulletfields.csv), damage occurred on the same tick for 33.9% aligned within 2° of a rival torso versus 2.9% farther away. Even among aligned shots, damage rates ranged from 40.7% at low inaccuracy to 7.1% at high inaccuracy.

[Match undamaged opponents](development/bulletdodge.csv) on pre-shot aim, speed, sampled visibility, prior firing and damage back to the shooter. In 1,609 matched pairs, 18.2% in each group fired in the preceding half-second bin. In the bin following the shot bin, 27.2% fired after a shot within 5° of them versus 15.9% for shots over 10° and at most 90° away. This counts firing at any target. [Comparing two opponents of the same shooter at the same shot](development/bulletsame.csv) gave 19.8% versus 5.8% for 121 tightly matched cases. The latest-shot selection favors ended bursts, survival differs by shooter across shots, and intervening sight and shared engagements can explain responses. Neither hearing nor deliberate evasion is established.

For forecasting, use only the latest exact-tick shot within two seconds for live pairs. Project the recorded axis toward each rival's estimated pre-shot torso. Check static obstruction along that axis and toward the torso separately. No penetration, spread realization or impact point is observed. Compare prior 8 Hz aim, shot angles, reassigned targets and changes in motion before or after a shot.

[Across 2,785 aligned pairs without a recorded same-tick hit on that opponent](development/bulletpair.csv), predict whether the opponent's next interaction is dealing damage to the shooter, receiving it from that shooter or neither. Map Brier improved from 0.28584 with uniform path features to 0.27689 with shot fields, prior aim and firing direction. [Overall map player Brier](development/bulletracescore.csv) moved from 0.072837 to 0.072484. The post-shot movement features failed to beat pre-shot movement. The half-strength winner adjustment gave 0.152372 versus 0.152406 on maps and 0.150635 versus 0.150678 on teams. Both series intervals include zero. Keep the incumbent.

### Timing replies from the opening shot

[Park et al.](https://cookingfoil.github.io/paper/park2021secrets.pdf) studied first-shot latency after visual contact. To check anticipation and shared contact timing, separate same-tick and first-six-tick discharges from later responses. The first six ticks span about 94 ms. This is a diagnostic interval, not an auditory reaction threshold.

Run burstpose16, bursttime16, burstrace16 on CUDA and burstscore16. A burst starts after 32 ticks without a firearm discharge by that shooter. Select onsets 64–95 ticks before forecast, regardless of later shots. [All 3,772 onsets](development/burstpose.csv) matched a firing pose. The full second of subsequent responses ends at or before forecast. For descriptive comparisons require listeners alive immediately before the shot. The forecast only scores players still alive at cutoff.

[Match opponents facing the same shot](development/bursttime.csv) on preceding sampled visibility, blockage, prior firing, speed, range and aim. Arm a is within 5° of the axis and arm b is over 10° through 90°. Across 270 pairs the first discharge after onset occurred within six ticks for 11.9% versus 3.7%. That early gap suggests shared engagement or anticipation.

In 153 pairs neither opponent fired in the preceding half second, on the shot tick or within six ticks, and neither took firearm damage from that shooter through one second. During ticks 7–64, 26.8% versus 11.1% fired. Using the shooter's prior aim or reflecting the firing angle around it gave similarly large gaps in separately matched samples. Direction may identify a developing fight. These comparisons cannot isolate a response to sound.

[Rerunning the latest-shot comparison](development/bulletview.csv) with bulletview16 and Embree reduced the firing gap from 11.8 percentage points to 1.9 when matching on intervening sight, firing and survival. Conditioning on later events can also remove genuine responses and changes which cases qualify.

[Adding onset angle and reply timing](development/burstracescore.csv) to latest-shot features worsened next-interaction Brier from 0.072487 to 0.072639 on maps and 0.072160 to 0.072274 on teams. Half-strength round adjustments gave 0.152400 and 0.150661. Both intervals include zero and reassigned responses performed at least as well. Keep the incumbent.

### Weapon advantage and the defuse clock

Run econerror16 and saveerror16 for development residuals, duelmemory16 for earlier-round damage histories, then conversion16 and conversionaudit16. All corrections here were chosen after inspecting development errors. Keep validation and confirmation closed.

With equal numbers alive, [the side with more AWPs](development/econerror-summary.csv) won 50.54% by weight after any gunfire in the last two seconds, against forecasts of 59.54% on teams and 58.12% on maps (653 windows from 272 rounds). This includes shots by any player. It says little about which player heard a shot or responded. [Earlier duel records](development/duelmemory.csv) for the surviving players and specific opponent pairs worsened winner forecasts. Rotating histories within each side performed better than assigning them correctly.

[Defuse time](development/saveerror-summary.csv) also matters. Across 497 windows from 139 scored rounds with no active defuse, no CT won when even the fastest estimated arrival plus defuse used up the remaining clock. Another 707 windows from 204 extra development rounds had zero CT wins. Travel at 250 units/s along the estimated route, current kits and a 40-second clock are approximations. Kit pickups, defuse range and route errors could change the result.

[Reducing the AWP side's log odds by 0.15 at equal numbers and cutting CT probability by 75% in the time-limited cases](development/conversion.csv) lowered Brier from 0.150678 to 0.150134 on teams and 0.152406 to 0.152035 on maps. Both improved in 12 of 16 series. A premium weapon count placebo worsened Brier. [Gains stayed positive](development/conversionaudit.csv) after dropping any single series or map from scoring and at the first changed window per round. Both combined series bootstrap intervals include zero, even before accounting for selection. Keep the incumbent.

### Is the sniper under pressure?

Run awpclock16 before shotrole16. Run steprole16, closepressure16 and cueweapon16 with the existing development caches and conversion16 predictions. The reference for incremental gains is current_awp. All choices followed development error inspection.

[Opposing steps](development/steprole.csv) within the recorded radius of an AWP carrier on the side with more AWPs at equal numbers identified 246 scored windows across 140 rounds. That side won 40.65% of windows against mean forecasts of 55.55% on teams and 54.43% on maps. Weighting rounds equally reduced the gaps to 11.64 and 10.26 percentage points. Both inventory checks and the half-second response requirement select survivors. The outside and teammate controls overlap. The radius estimates possible exposure. Demos do not establish actual hearing.

In 819 matched comparisons across development, carriers and teammates turned similarly relative to pre-step trends. [Using half-second bins for all ten players](development/cueweapon.csv), adding post-cue retreat, turning and limited movement to cues, estimated sight, teammate sight and return fire failed to beat rotating the AWP role among live teammates. Each row uses half the difference between two fold-trained logistic predictions added to current_awp. Assignment and timing controls leave little support for attributing a winner gain to an individual's reaction.

[A further 0.15 log-odds discount](development/closepressure.csv) for either recent gunfire or a step in range of the same carrier at onset and cutoff gave Brier 0.149957 on teams and 0.151912 on maps. Substituting an enemy within 1,000 units for steps gave 0.149922 and 0.151915. The simple distance control suggests close pressure can explain much of the pattern. Every incremental series interval includes zero. Keep the incumbent.

[Exact weapon_fire events](development/awpclock.csv) identified 416 scored player-windows with an AWP discharge. The current-carrier firing proxy also picked 416 but only 388 overlapped. All 28 missed shooters died by cutoff. Among [653 parity windows with fire](development/shotrole.csv), only 73 had an actual AWP shot by the side with more AWPs. Most of the gain persisted without such a shot. Where only the opponent fired, that side with more AWPs won 46.74% by weight against 56.12% and 54.38% corrected forecasts.

### Who covers the opponent when a teammate switches?

[Matching the AWP step comparison](development/pressureaudit.csv) on range, sampled sight, side, gunfire, phase, time and player counts gave a further 8.1 and 9.3 percentage points of overprediction across 87 pairs. Requiring the same series left 66 pairs with only 0.5 and 0.2 points. Different rounds qualify and some controls follow the step. Treat this as sensitivity to match context.

[Sniper handoffs](development/sniperhandoff.csv) were rare. Among 598 eligible latest AWP discharges, including 45 shooters dead by cutoff, a rifle teammate newly gained estimated sight of the inferred target in three cases. Only two also had the shooter lose sight after seeing the target. There were 22 entries in the preceding interval and seven for alternate opponents. This uses pre-shot body direction within five degrees of the firing ray, half-second visibility samples and a selected latest shot. A kill can remove the opportunity to take over.

Inspired by [Franks et al. on defensive assignments](https://arxiv.org/pdf/1405.0231), uncovered16 uses a forward-only heuristic to distribute each player's attention among live opponents and an unassigned option. It combines aim, distance, estimated sight through geometry, smoke and flash constraints, recorded step radius and distance-weighted firearm events. A player can take over a teammate's target while leaving a different enemy uncovered. [Explicitly scoring that switch](development/uncovered.csv) failed to beat rotating earlier observers among live teammates for either damage or round wins. The weights estimate possible assignments. They cannot identify attention or hearing.

Run pressureaudit16 and sniperhandoff16 with the prior development caches, then uncovered16 and coveragecue16. The player score averages squared error across live players per window for dealing firearm HP damage in the next two seconds. All variants retain the player's own firing indicators. Silent removes source cues from the assignment calculation only. Wrong rotates cue sources among living teammates. Static removes persistence but still compares adjacent frames.

[Adding both source cues without persistence](development/coveragecue.csv) reduced player Brier from 0.036463 to 0.035996 on teams and 0.036502 to 0.036030 on maps. Both improved in all 16 series. Correct sources beat reassignment in 15 and 16 series respectively. Adding steps beyond gunfire improved both in 15 series. Persistence hurt in all 16. These are comparisons against a compact ridge model. Source identity can also identify the emitter's own activity.

[Translating that gain into a round prediction](development/coveragewin.csv) by adding a quarter of the change in expected T minus CT damage dealers to current_awp worsened Brier by 0.000025 on teams and 0.000016 on maps. Damage can be exchanged evenly, leave an opponent alive or arrive too late. Keep the incumbent.

### Receiver controls and unanswered damage

Run receiver16, unansweredaudit16, cleanimpact16 and bombsignal16 after the coverage study. [Rotating estimated exposure](development/receiver.csv) among live teammates while preserving source totals worsened two-second damage Brier in all 16 development series under both splits. Rotating just step exposure cost 0.000167 on teams and 0.000171 on maps, about four times the cost of rotating gunfire alone.

[Adding the player's own movement, firing, steps and weapon state](development/cleanimpact.csv) preserved the receiver advantage. However, replacing opposing steps with nearby movement over 70 units per half second within 1,000 units nearly tied the step model for damage. For predicting the shooter of an unanswered first hit, movement beat recorded step exposure by 0.000014 on both splits. Using a fixed 1,000-unit threshold for recorded steps also slightly beat the demo radius for damage. These controls retain gunfire. The lag control shifts source activity back one second with current distances and a fixed step threshold. Geometry and movement remain plausible explanations.

[Retrospectively](development/unansweredaudit.csv), the side dealing the unique first firearm hit within two seconds won 72.68% by weight against a 60.28% forecast when no opponent dealt firearm damage anywhere in the following second. This covered 1,306 windows from 655 rounds. Round end stops further replies. Those future events only supply labels. [Adding predicted changes](development/cleanwin.csv) to current_awp at one eighth of the net shooter minus recipient balance improved round Brier by less than 0.000004 on both splits relative to omitting source cues from coverage. Both intervals include zero. Keep the incumbent.

[HLTV's tactical guide](https://www.hltv.org/news/38480/how-to-watch-counter-strike) motivated a [rotation check](development/bombsignal.csv). In 75 development windows when a teammate newly had possible sight of the bomb carrier, remote defenders increased relative approach toward the carrier's nearer site by 10.7 units per second versus the preceding second. The change was 11.3 when another attacker came into view without a new carrier sighting. Only four carrier cases had opposite-site activity. Stable possession and defender survival select this sample. We cannot observe bomb recognition or communication.

### Route control and the value of a player's position

Run territory16, territoryscore16, territorycheck16 and territorymix16 in order. Sample [128 points per navigation mesh](development/territory.csv) by farthest-point sampling. Weight each region by how often shortest directed paths between sampled points pass through it. This approximates network centrality. Actual player traffic may differ. Fall back to straight-line distance for unreachable paths and poorly snapped positions.

Estimate each team's control from its shortest travel distance relative to the opponent's, using a sigmoid with scale 250 units. Removing the nearest player and substituting the next closest estimates how much control depends on that individual. The model also measures nearby contested space and backup. For changes over time use the same surviving roster throughout. [Centrality weighting](development/territoryscore.csv) improved round Brier more consistently than uniform weighting or shifting the weights to other locations. [Changing the starting point and doubling sample density](development/territorycheck.csv) retained positive gains, including when omitting any one map from scoring. The series intervals still include zero.

[Combining the 256-point model with the previous pressure and clock rules](development/territorymix.csv) and weighting each player's health, equipment, firing, steps, bomb and AWP possession by their individual control contribution gave Brier 0.149806 on teams and 0.151530 on maps. The incumbent scored 0.150678 and 0.152406. Log loss also improved. Rotating control contributions among live teammates scored 0.149847 and 0.151596, with slightly better calibration error than correct assignment. The combined gain spans zero under series resampling. This is exploratory development selection. Keep the incumbent.

Two independent diagnostics limit the tactical interpretation. In [179 windows selected for a teammate reply](development/reinforceaudit.csv), choosing the teammate nearest the victim by straight-line distance identified a responder 142 times versus 138 using routes. [Wide crossfire](development/angleaudit.csv) coincided with 14 deaths in 16 cases within two seconds versus 57 in 98 narrow cases. Only eight matched pairs remained after controls, with eight versus seven deaths. Neither supports causal attribution.

### Does activity draw an opponent away from a teammate?

Run routeaudit16 and territorytrait16 on the territorymix16 predictions, followed by createdspace16, createdscore16 and routeplacebo16. [Preplant route control](development/routeaudit.csv) gained 0.000226 on teams and 0.000429 on maps over the pressure adjustment. Every individual series omission kept the gains positive. After planting, it lost 0.000389 on teams and gained 0.000039 on maps. This motivated an exploratory preplant restriction.

[Weighting shots and steps](development/territorytrait.csv) by each player's own marginal control beat rotating only those weights among surviving teammates by 0.000061 and 0.000062. Both nominal series intervals excluded zero before accounting for the multiple comparisons. Steps alone provided more of the gain than gunfire. Replacing steps with movement or earlier steps gave similar scores. These are emitter features and can reflect movement.

Following [Fernández and Bornn's distinction between occupying and creating space](https://static.capabiliaserver.com/frontend/clients/barca/wp/wp-content/uploads/2018/05/Wide-Open-Spaces.pdf), consider three players. A emits a step within estimated radius or fires within 1,500 units. Opponent D approaches A's sampled position by over 50 units in the next second. We measure how much control a different teammate B gains at nearby navigation points when the opposing team's closest route grows longer. D must have been closest before the change. Freeze B at the end of that second and measure B's subsequent half-second route progress. Hold the roster fixed to cutoff survivors. [The aggregate movement comparison](development/createdspace.csv) weights by the gain in centrality-weighted control. The before column measures B's movement during the initial cue interval. Earlier opponent motion is a separate control.

[Adding space gained and teammate progress](development/createdscore.csv) improved Brier by about 0.000023 on both splits. Adding the specific cue and approach conditions then lost 0.000007 on teams and gained 0.000005 on maps. Rotated emitter assignments were close. Restricting this combined route adjustment to preplant gave 0.149739 and 0.151506 versus the incumbent's 0.150678 and 0.152406. Both overall intervals include zero. The data do not establish that a cue drew the opponent away.

In the separate [area-only test](development/routeplacebo.csv), correct traffic weights outscored all 31 random permutations under both splits. Each permutation redistributed the same weights over 256 points independently per map and refit the model. This checks spatial specificity within development. Keep confirmation closed.

### Control of the bomb carrier's route

Run sitecontrol16, sitecontrolscore16 and sitevalue16 after forkpath16 and territorymix16. The [route comparison](development/sitecontrol.csv) uses 256 navigation points per map. We give more weight to points that add little distance to a player's route to an objective. At each point we compare the earliest and second arrivals for each side. The two candidate regions use only earlier completed rounds in the same demo. Recomputing the routes reproduced all 14,245 eligible development windows. Only 5,831 of 8,507 scored preplant windows with a carrier qualify, including none from the first two rounds. A near site is a geometric estimate of destination.

[Ten-second plant Brier](development/sitecontrolscore.csv) improved from 0.033672 to 0.033173 on teams and 0.034210 to 0.033764 on maps with the carrier's nearer route. Both nominal series intervals for the gain exclude zero. Replacing the carrier with a live teammate or using the farther site alone gave much smaller gains. Including both routes yielded 0.033074 and 0.033687. The comparison already includes team movement, potential sight, generic control and differences between carrier and teammate approach. Subgroup gains for close or conflicting routes are unweighted.

The same two-route features worsened full round Brier by 0.000209 and 0.000344 against the preplant territory adjustment with pressure alone after planting. [Changing only predicted plant probability](development/sitevalue.csv) moved round Brier by less than 0.000004. Most of the degradation in the conditional model came from the branch without a plant in the next ten seconds. All branches use predictions at inference. Keep the prior round model.

In 1,671 [postplant windows](development/bombcontrol.csv) without an active defuse, weighting CT routes to the bomb trailed generic control and shifted weights on both splits. In [the motion audit](development/routebehavior.csv), correctly assigned step activity narrowly beat reassignment after adding eight samples per second of movement. Steps from two seconds earlier nearly tied current ones. The richer model worsened overall round forecasts. No clear evidence of a timing-specific hearing benefit emerged.

### Who shares route control, and when does it help?

Run controlcredit16, routeeconomy16 and creditscore16 after territorycheck16. At each point, hold all opponents fixed and score a coalition of teammates by its best arrival against those opponents. [Littlechild and Owen's maximum-game allocation](https://doi.org/10.1287/mnsc.20.3.370) divides the value of each improvement equally among players who can provide it. The implementation checks all 120 orders on tied synthetic examples. [Individual shares](development/controlcredit.csv) sum to team control across the 256 weighted points. Use cutoff survivors at all three historical samples. This explains estimated reach only. Changes also reflect opponent movement.

[Replacing the loss from removing each player with shared control](development/creditscore.csv) worsened round Brier by 0.000084 on teams and 0.000090 on maps. Rotating shares among surviving teammates performed better. [Letting control interact with elapsed time](development/routeeconomy.csv) improved Brier by 0.000100 and 0.000106. Some gain persisted after moving centrality weights to different locations.

### Equipment and preplant calibration

Run phaseaudit16, phasepatch16 and gearcheck16. At the [earliest scored forecast](development/phaseaudit.csv) in 370 rounds with equal survivors and at least 4,000 equipment value per live player on both teams, T won 47.79% by weight against 41.61% and 43.15% predicted. Across preplant windows with equal survivors and either side below 1,500 per living player, the forecast overestimated T by 4.62 and 4.89 percentage points.

After inspecting those errors, [add 0.1 to T log odds](development/phasepatch.csv) when both sides meet the high threshold at parity or T has more players alive. Subtract 0.1 in the low-equipment parity group. Apply only before planting, with the linear clock interaction and the prior pressure adjustment. Development Brier moved from 0.149759 to 0.149142 on teams and 0.151535 to 0.150951 on maps. Log loss improved on both. Team calibration error rose from 0.0157 to 0.0174. Both incremental series intervals include zero. Giving the numerical adjustment to CT-leading situations instead still retained much of the gain.

[The equipment adjustment alone](development/gearcheck.csv) beat 100 shuffles within demo, player count and 30-second time band. Earliest observed equipment performed at least as well as current equipment. These shuffles are diagnostic and do not account for rule selection or dependence among windows. Keep the incumbent until independent testing is authorized.

### Does opening equipment explain the calibration gain?

[The phase audit](development/buycheck.csv) found that regulation pistol rounds contributed almost all of the team-split gain from the low-equipment rule. That rule hurt when only CT was poorly equipped. The high-equipment adjustment helped in the first half and hurt in the second. [Counting each represented round once](development/freezeaudit.csv), T won 24 of 70 regulation pistols in scored development versus 51 of 96 in extra development. Extra demos already contribute to training. These differences make the fixed offset a poor candidate for generalization.

Run freezebuy16, freezescore16 and freezeaudit16 after phasepatch16. [Freeze-end snapshots](development/freezebuy.csv) record equipment, armor, helmets, kits, inventory and cash for all ten players. Within two seconds, equipment value changed for 454 of 7,710 player slots in the 771 scored rounds with a ten-second forecast. The two-second snapshots reproduce the cached opening frame for these rounds. Inventory indicates possession and cannot distinguish purchases from teammate drops or saved weapons.

[Training only on the development folds](development/freezescore.csv), the added pistol and phase indicators worsened preplant adjustments. Cash reserves and dispersion also hurt on both splits. In a separate [role test](development/rolebuy.csv), interacting early weapon ownership with recent shots, steps and individual route control failed to beat rotating roles among live teammates.

[Using the fold-trained difference](development/freezemix.csv) between opening loadouts and the same model with only phase and pistol indicators as additions to the clock model gave overall Brier 0.148909 on teams and 0.151250 on maps. Applying the same difference on top of the exploratory fixed offsets gave 0.148449 and 0.150816. Both incremental intervals include zero. Using the simpler control without phase or pistol indicators reversed the gain, so the apparent benefit depends on the comparison. Keep the incumbent.

### Sensitivity to the training sample

Run freezeshift16 and freezinfluence16 on the previous freeze forecasts. Keep the clock reference fixed and refit only the opening equipment adjustment. [Equal round weighting](development/freezeshift.csv) scored 0.148862 on teams and 0.151056 on maps versus 0.148909 and 0.151250 with equal window weighting. Excluding pistol rounds from fitting and leaving their forecasts unchanged yielded 0.148700 and 0.151040. Using only scored development matches for training left as few as 18 rounds in one map fold. Extra-only training contributed almost no map improvement. These comparisons retain the existing team and map exclusions.

[Removing the two series contributing most](development/freezinfluence.csv) to the original gain reversed it on both splits. This is an influence diagnostic selected after scoring. In [166 regulation pistol rounds](development/pistolaudit.csv) T dealt the first firearm damage in 27 of 70 scored rounds and 30 of 96 extra rounds. When CT hit first, T dealt damage somewhere within a second in 8 of 43 versus 25 of 66. The small groups differ materially in how fights unfolded. These outcomes are retrospective labels. Keep the opening equipment adjustment experimental.

### Responding under visual obstruction

Run flashresponse16 and blockedcue16. [Matched teammates](development/flashresponse.csv) in range of the same opposing discharge fired in the following half second at the same rate of 25.1% across 414 comparisons. Adjusting for firing before the cue yielded a difference of −3.6 percentage points for the player estimated to be flashed. Excluding possible sight for the control reduced the difference to +0.3 points. The corresponding step gaps were −2.4 and −0.7 points. Exposure estimates use a flash countdown reconstructed from repeated reports. These comparisons reuse players and events.

Across [240 scored windows](development/blockedcount.csv), at least one survivor fired or turned more than ten degrees toward a cue source after a nearby step or shot on an otherwise open ray with smoke or estimated flash impairment. Both players had to survive through cutoff. [Adding those responses](development/blockedcue.csv) to coverage and own activity reduced damage Brier by 0.000017 on teams and 0.000016 on maps. Using changes in expected damage dealers and recipients to adjust the clock forecast gained less than 0.000009 in round Brier. Similar responses without an identified cue performed comparably. Different opportunity counts and half-second sampling limit comparisons. No specific hearing effect is established.

### First-hit severity and return fire

Run hitdepth16, openingdepth16, returntiming16, depthscore16 and painresponse16. The first two use replay outcomes only as retrospective labels. Reconstruct pre-hit health from freeze end and every preceding positive HP damage report in stable tick order, including other damage sources. [First enemy firearm hits](development/hitdepth.csv) match the independent per-victim tick cache. Raw damage exceeded remaining health in 1,268 of 4,703 scored hits. Use the change in reported health and exclude ambiguous victim-tick collisions for the descriptive severity comparisons. [On scored pistol rounds](development/openingdepth.csv), the first CT hit was immediately lethal in 16 of 43 cases versus 20 of 66 extra cases. This difference alone cannot establish why replies differed.

[After surviving a hit costing at least 50 HP](development/depthreturn.csv), 14.4% in scored development and 12.3% in extra returned firearm damage to that attacker during ticks 7–64. With under 30 HP lost those rates were 23.8% and 22.6%. In [1,338 scored cases with a surviving victim and an available teammate](development/returntiming.csv), 464 victims and 147 sets of teammates returned damage to the shooter within one second, with 42 overlapping. Median delays among replies were 11 and 34 ticks. Earlier hits can reflect ongoing exchanges. All these groups depend on future events.

[Interacting current armor and early helmet status with player exposure](development/depthscore.csv) improved prediction of a lethal first hit in two seconds. Translating the difference in predicted victim risk to round probability at one eighth strength improved Brier by 0.000044 on teams and 0.000046 on maps versus the clock forecast. [Against rotated protection attributes](development/depthplacement.csv) the corresponding gains shrank to 0.000016 and 0.000021 with intervals spanning zero. Actual hearing remains unknown.

[Historical firing in the half second following HP loss](development/painresponse.csv) improved preplant adjustments by about 0.000030 overall on each split. Turning, speed, retreat and duck changes worsened forecasts. Only survivors qualify and HP loss can come from any source. A discharge need not target the attacker. Keep the incumbent.

### Who returned damage to the shooter?

[Exact replay events](development/hitreply.csv) show that victims returned damage to their attacker within 32 ticks after 34.7% of 1,183 qualifying nonlethal hits in scored development. Restricting to survivors at forecast time inflates that to 43.6%. Run hitreply16.py before retaliatescore16.py to build the local history cache.

[Round forecasts](development/retaliatescore.csv) changed only in 778 preplant windows. Adding half the fitted probability difference for a direct reply to the clock forecast improved overall Brier by 0.000030 on both team and map splits. Only 8 of 16 series improved and both intervals include zero. Requiring prior silence reduced gains to 0.000007 and 0.000009. A teammate hitting the shooter gave about 0.000009 on both. Ongoing fights can explain some replies. Keep the incumbent.

[Turning toward the shooter](development/painangle.csv) showed no general advantage over turning toward a similarly placed opponent. A 10 degree advantage in 63 off-axis pairs shrank to 4 degrees in 25 tighter matches. This selects surviving players with recorded poses. In [matched teammate opportunities](development/stepalert.csv), the nearest teammate hit the attacker within a second in 18 of 130 cases with a nearby enemy footstep and 19 of 130 without one. Extra development yielded 20 and 19 of 172. These conditional future outcomes cannot establish hearing or a causal effect on wins.

### Was the victim already shooting?

[Shot timing](development/burstpath.csv) predicted the next same-weapon discharge to within one tick in 256 of 286 scored cases where two prior shots 3–10 ticks apart implied another shot after impact. Requiring three shots with consistent spacing gave 183/202 and replicated at 256/280 in extra development. The impact tick counts as prior for this test. Of 555 scored victims firing in ticks 1–6, 237 followed an established cadence. This is a lower count of identifiable continuations under a specific rule. Timing alone cannot identify intent or perception.

[Prior exchanges](development/replypair.csv) also matter. Across development, among victims already firing without teammate damage to the shooter in the previous 32 ticks, 318/506 who had just hit the shooter hit them again versus 332/953 who had not. These are clustered observations.

[Round forecasts](development/burstscore.csv) control for prior cadence and teammate actions. Adding whether and when the victim damaged any enemy improved overall Brier by 0.000025 on teams and 0.000020 on maps. Once that information was included, identifying the original shooter as a target added only 0.000008 on each split. Cadence continuation alone slightly worsened both scores. All intervals include zero. Each row applies a separate half-strength probability difference to the clock forecast. Gains do not add. Damage amount and lethality remain uncontrolled. The new peer comparisons exclude self-assignment on solo survivors, which was possible in the original table. Keep the incumbent.

Run hitreply16.py, replypair16.py, burstpath16.py and then retaliatescore16.py --burst using development caches.

### Can a teammate help without becoming the second target?

[Helper assignment](development/helperonset.csv) across both development groups found 238 firearm impacts with at least two living teammates and just one teammate with estimated sight of the attacker. In 80 cases a teammate damaged the attacker within 32 ticks. The sighted teammate did so in 74, versus 27.75 expected under uniform assignment. Excluding prior teammate fire and hits gave 25 of 28 versus 9.67 expected. Visibility sampled 1–32 ticks before impact can reflect geometry and ongoing fights. This conditional result cannot establish what anyone perceived.

[The rifle exchange](development/switchrace.csv) compares who damaged whom first in the following half second. Choose the nearest teammate using positions 1–8 ticks before impact, excluding simultaneous exchanges with that helper. In scored development, the shooter hit the helper first in 28/248 cases with separation at most 10 degrees from the shooter's viewpoint and 0/763 wider cases. Nineteen of those 28 had same-weapon shots spaced at most eight ticks apart through the second hit. This is consistent with continued spraying. It does not prove intent or a kill.

Among nearby pairs matched across distinct rounds on ranges, spacing, aim, mutual visibility, prior helper fire and lethal status, shooter-first counts were 6/81 narrow versus 0/81 wide. Extra development gave 2/115 versus 2/115. The matched difference failed to replicate.

[Round forecasts](development/switchscore.csv) used 719 scored preplant windows. Explicit angle beyond all three distances improved Brier by 0.000013 on teams and 0.000009 on maps, while substituting the second-nearest teammate slightly hurt both. This tests encoding of the same geometry. Exchange order improved Brier by 0.000009 and 0.000006, barely more than recording hits in each direction. All intervals include zero. Keep the incumbent. Run hitreply16.py before helperonset16.py and switchrace16.py.

### Who can hit back for a teammate?

[Helper ranking](development/helprank.csv) conditions on a known hit and scores the following 32 ticks. The 1,328 scored development cases each had at least two live helpers in the final 1–8 ticks before impact. A helper hit the shooter in 96 cases. Prioritizing potential sight and breaking ties by aim selected a successful helper in 80, versus 76 by aim alone, 74 by most recent fire then aim, and 70 by proximity to the victim. When exactly one helper had a potential sightline sampled within eight ticks, that player hit back in all 12 scored and 18 extra cases with a reply. There were also 54 such cases without a reply.

[Changes in sight](development/helperchange.csv) use eligibility at the coarser pre-impact frame. Across development, 100 cases had no teammate fire or hits on the shooter through impact during the preceding half second, no potential sight at either earlier snapshot, and one possible observer at the last snapshot. That observer hit the shooter in 23 of 26 replies. An opening sightline can coincide with preplanned movement. Hearing and visual attention remain unknown.

[Candidate probability tests](development/helpcontrast.csv) include nonresponses. Across 4,216 helper opportunities, adding sight to a fitted model with aim, ranges, HP and prior engagement improved Brier by 0.000099 on teams and 0.000022 on maps. The model picked one fewer successful responder on each split. Adding sight after controlling for the reverse sightline slightly worsened both scores. Series bootstrap intervals span zero.

[Round forecasts](development/helpwins.csv) used the historical response before 891 preplant cutoffs. Given that the model already records whether any teammate hit back, specifying whether the sight-prioritized player did so slightly worsened Brier on both splits. The nearest teammate indicator improved it by 0.000010 and 0.000004 with intervals including zero. Keep the incumbent. Run helprank16.py and helperchange16.py after hitreply16.py with fine pose and past visibility caches.

[Decoy event coverage](development/decoycoverage.csv) across 83 development demos yielded 56 starts with coordinates and no parsed decoy_firing events. Just 17 of 29,258 forecast windows followed a start within two seconds. Starts alone cannot locate simulated shots in time. Missing messages do not establish silence.

### Footsteps during nearby gunfire

[Exact gunfire timing](development/friendlymask.csv) links opposing step onsets inside the recorded radius and behind map geometry to teammate shots within eight ticks either side. Nearby means within 800 units of the listener at onset. The listener and emitter survived to the forecast. We compare turns toward the frozen step bearing exceeding 13.5 degrees over half a second, weighting controls by initial yaw error, range, prior turn and number of nearby teammates.

With listener and emitter silent on firearms for the surrounding second, nearby teammate fire coincided with more turns toward the step in scored development (18.1% versus 15.4%) and extra development (17.7% versus 13.8%). When every nearby firing teammate faced over 30 degrees away from the source at onset, the difference changed sign across groups. Comparing shots 1–3 ticks before versus after gave only 45 and 51 matched exposed pairs. The threshold and mean turn changes disagree. Shared engagements, repeated observations and survival selection limit interpretation. The replay cannot establish whether the gunshot masked the step.

[Listener fire](development/selfmask.csv) in the same half-second bin initially coincided with fewer turns after a quiet prior bin. Matching for bearing, range and prior turning narrowed the gap to 10.2% versus 10.3%. The bin can include shots after the step.

[Round forecasts](development/friendlywins.csv) tested 4,703 development preplant windows. Adding the interaction of turning with nearby teammate fire improved Brier by less than 0.000004 on each split. The off-axis interaction gained about 0.000007 on each, with intervals spanning zero. Keep the incumbent. Run pulsefire16.py before friendlymask16.py using the existing pulse and fireclock caches. The script checks complete shot bins against the independent fireclock extraction.

### Which direction do players follow?

[Competing cues](development/cuechoice.csv) use a hidden enemy step and the nearest live teammate within 800 units firing within eight ticks either side. We freeze three directions at onset, the step, the teammate and the teammate's horizontal aim. The balanced subset requires two bearings at least 45 degrees apart on opposite sides of the listener's aim, with initial errors within 30 degrees of each other. The listener and step source survived until the forecast.

In 152 balanced scored pairs, 29% turned over 13.5 degrees toward the step in half a second and 8% toward the gunner. In 163 extra pairs the figures were 26% and 13%. Prior turns favored the gunner, so direction changes could reflect ongoing movement or a return toward center. Comparing the step with the gunner's facing direction gave 24% each in just 67 scored pairs. [Movement toward the gunner versus the step](development/cuemotion.csv) differed from matched controls by 0.32 units per second with a series interval from −4.62 to 5.15.

[Winner adjustments](development/cuechoicewins.csv) changed 470 preplant forecasts. Adding the listener's turn toward the gunner's facing direction beyond the turn toward the step improved Brier by 0.000015 on teams and 0.000016 on maps. Using the gunner's direction half a second earlier hurt both scores. The map interval includes zero, and on pairs with a nearby nonfiring teammate the gains shrank to 0.000005 and 0.000009. Many variants were tested. Estimated sight of a teammate 1–32 ticks before onset cannot tell us whether anyone saw their aim, heard a shot or shared information.

[Distributed scouting](development/scoutshare.csv) split credit among first potential observers of each enemy over four seconds. Reassigning each target independently among live observers preserves the number of observers at first contact. Actual concentration worsened Brier by 0.000011 on teams and 0.000016 on maps beyond controls including mean concentration across eight random assignments. Keep the incumbent. Run cuechoice16.py and cuemotion16.py after pulsefire16.py, and scoutshare16.py after sightpast16.py.

### Did the listener turn toward the gunner's target?

[Projected directions](development/lanecheck.csv) use a point 800 horizontal units ahead of the gunner at step onset. We do not know the intended target. Across the same 470 preplant windows, adding turn toward this point improved overall Brier by 0.000030 on teams and 0.000027 on maps. Rotating the gunner's yaw by −30 degrees gave a comparable gain, while +30 degrees hurt both. The unadjusted intervals omit the cost of selecting among many variants.

[Controlling for signed turn, turn magnitude, prior motion and repeated listeners](development/laneturn.csv) reduced the projected gain to 0.000019 and 0.000018. Omitting the two most favorable series without refitting left 0.000005 and 0.000007. Averaging multiple step links for each listener instead of summing gave 0.000006 and 0.000008 before removing series. Applying both checks left under 0.000001 in absolute value on each split. The comparison is sensitive to how often one listener appears.

[Matched nearby teammates](development/lanequiet.csv) show a 4.66 degree greater prior-adjusted turn toward the projected point when the nearest teammate fired versus no nearby fire, with no listener or emitter fire. The direct comparison against turning toward the step was just 1.41 degrees with an interval from −1.84 to 4.49. These survivor observations cannot identify a preference or establish perception. Keep the incumbent. Run cuechoice16.py --check and lanequiet16.py after pulsefire16.py.

### Can teammates cover a blind side?

[A one-way exposure](development/blindguard.csv) occurs when an enemy has a potential sightline to a player who lacks one back. We require a living teammate and sample five frames in the last two seconds. In 1,708 scored preplant exposures, a teammate could potentially see the same enemy 195 times. Only 22 had a teammate facing within 15 degrees who was also hidden from that enemy. Frames and players can share a forecast.

[Preplant forecasts](development/blindguard-pre.csv) gained 0.000008 Brier on teams and 0.000006 on maps from teammate sight of the same enemy after controlling for prior sight, aim, enemy exposure count and general teammate coverage. Cycling the threat among living enemies gave little gain. [Postplant results](development/blindguard-post.csv) across 141 windows showed no benefit from matching the threat.

[Separate feature tests](development/blindparts.csv) found a larger signal in the number of opponents visible to the enemy at each one-way exposure. Adding this count to the basic exposure model improved overall Brier by 0.000040 on teams and 0.000036 on maps across 13 and 12 of 16 series. The combined adjustment gained 0.000059 and 0.000048, falling to 0.000027 and 0.000016 after removing the two most favorable series without refitting. The same enemy can contribute more than once per frame. These exploratory intervals omit selection across many tests. Keep the incumbent.

[A separate future-label audit](development/blindrace.csv) found 110 covered exposures at cutoff across development. Within two seconds the enemy damaged the exposed player first in 38, the teammate damaged the enemy first in 33, one tied and neither happened in 38. With one helper whose horizontal aim was closer to target, helpers led 19 to 11. Otherwise enemies led 22 to 8 among single-helper cases. Geometry and prior engagements can explain the difference. Run blindguard16.py with and without --parts. The independent blindrace16.py audit never supplies forecast inputs.

### How much of the sightline gain comes from counting players twice?

[One-way exposures](development/focuscoverage.csv) involved 1,637 observer frames across 1,046 preplant forecasts in scored development. In 220 of those frames the observer could potentially see more than one opponent. Counting visible opponents once per one-way link gives extra weight to observers with multiple one-way targets.

[Removing the guaranteed first target](development/focuscount.csv) improved overall Brier by 0.000051 on teams and 0.000042 on maps against the basic exposure model. Duplicating the original exposure count alone gave no improvement. [After controlling for team sight totals, distinct targets, observers, prior discharges and held item](development/focusadjust.csv), counting additional targets just once per observer per frame gained 0.000018 and 0.000014. Removing each split's two strongest series without refitting left 0.000011 and 0.000008. This is a small exploratory result after many comparisons.

[Future firearm damage](development/multirace.csv) was evaluated separately in 139 cutoff cases with multiple potential targets including a one-way exposure. Observers with at least 11 rounds loaded damaged multiple visible opponents within two seconds in 19/95 cases versus 2/44 with 1–10 rounds. Weapon mix and prior engagement can explain the difference. [Assigning magazine status](development/focusclip.csv) to the actual observer versus a teammate of the same broad weapon class did not reliably improve winner forecasts. Only 57 scored multi-target links changed magazine group under this control. Keep the incumbent. Run blindguard16.py --focus for the winner tests and multirace16.py for the isolated future-label audit.

### Do historical sightlines just describe damage that already happened?

[Freezing potential targets](development/multifate.csv) at each observer's first sampled view of multiple opponents with at least one one-way exposure gave 416 development cases with follow-up before the forecast. The observer died in 156, at least one target died in 172, and neither side lost health in only 59. These changes include all causes.

[Controlling for HP changes and deaths](development/focushealth.csv) of the observer and one-way targets left overall Brier gains of 0.000015 on both splits for additional visible opponents counted once per observer per frame. [Including health outcomes for every visible opponent](development/focusfate.csv) left 0.000017 on teams and 0.000013 on maps, falling to 0.000009 and 0.000006 after omitting the two most favorable series. Using only the cutoff view or only earlier observations without damage did little. The history may describe the course of a fight. These results do not show that seeing more opponents caused an advantage. Run blindguard16.py --health and multifate16.py.

### Calibration across sightline controls

Run focuscal16.py on the archived development scores. [Compared with the clock forecast](development/focuscal.csv), counting extra targets once per observer and frame lowered Brier in all four control sets. Expected calibration error fell on maps in all four and on teams only in the two that included health changes. With full health controls, earlier frames alone reduced Brier by 0.000015 on teams and 0.000013 on maps. Cutoff sight alone slightly worsened both. These variants share the same 1,046 eligible preplant windows and do not constitute independent replications. See the [summary of replay findings](REPLAY_FINDINGS.md).

### Where does the multi-target gain occur?

[Round-level counts](development/multirepeat.csv) show an observer with multiple potential targets and at least one one-way sightline in 432 of 1,811 development rounds across both groups. Only 41 rounds repeated this across separate windows, six with the same observer. These whole-round summaries are descriptive only.

[The local audit](development/focuslocal.csv) reproduced the historical health-controlled adjustment to the clock forecast. Only 167 of 1,046 eligible preplant windows had a nonzero extra-target count difference. Holding coefficients fixed and zeroing that term gave estimated overall gains of 0.000013 on teams and 0.000008 on maps from restoring it. Both series intervals include zero. Taking only the first active forecast in each of 154 rounds gave positive gains in 10 of 16 series on teams and 7 on maps. Direct and refit-only probability adjustments are scored separately, so their Brier gains need not sum.

[The global audit](development/focusglobal.csv) instead compares paired logistic models on all 10,704 preplant forecasts. It uses raw probabilities without a clock adjustment. Giving equal training weight to series and then rounds within series produced Brier gains of 0.000079 on teams and 0.000036 on maps, with lower calibration error on both. The 167 active windows contributed 0.000031 and 0.000016 respectively. Most of the improvement came from changes in other coefficients outside those windows. With equal training weight per window, both overall gain intervals included zero. These are within-model comparisons on a different forecast population from the benchmark. Keep the incumbent.

Run multirepeat16.py, focuslocal16.py and focusglobal16.py using development caches. The global table reports overall preplant Brier and calibration across each fit, with contributions by subset in gain and within-subset averages in conditional.

### Does reweighting transfer to the stronger round forecast?

[Training weights](development/clockweights.csv) were recomputed after team, map and preplant exclusions in each fold and normalized to mean one. Replacing the clock correction with the paired difference between reweighted clock and base fits hurt both splits for every weighting rule. Applying half the change between weighted and unweighted clock predictions directly to the existing forecast gave different results.

Equal weight per series reduced Brier from 0.151429 to 0.150913 on maps and from 0.149659 to 0.149554 on teams. Dropping the two most favorable series without refitting left a 0.000332 map gain and a 0.000027 team loss. Balancing rounds within series too gave larger point estimates, but both gains reversed after dropping the two best series. Permuting those weights within each series retained much of the map gain. [Raw preplant models](development/clockraw.csv) also showed sensitivity to the training population. Each row compares against the same model under equal window weighting. Keep the incumbent.

### Does a teammate covering the source change the listener's response?

[Blocked enemy steps](development/steprelay.csv) were paired with the nearest teammate who had a potential sightline to the source at the last pre-step snapshot. With that teammate firing within eight ticks on either side, 13.6% of listeners turned over 13.5 degrees toward the step within half a second, versus 19.9% otherwise. Matching on initial aim, prior turn and distances gave 8.2% versus 14.8%. Step source and listener survived to the forecast. The sight snapshot can follow early shots. The data cannot establish hearing, communication or intended targets.

[Winner forecasts](development/steprelaywins.csv) gained 0.000007 on teams and 0.000003 on maps from interacting the turn with the sighted teammate firing. Restricting to cases with another eligible helper erased the gain. [Braking after gaining sight](development/stepreveal.csv) was more frequent in 21 scored cases than matched controls, 33% versus 12%. The difference narrowed to 16% versus 14% in 25 extra cases. Sidestepping reversed direction. Run clockweights16.py, steprelay16.py with and without --winner, and stepreveal16.py using development caches.

### Why did equal-series weighting help on maps?

[Reconstructing the shift](development/weightparts.csv) from fold-specific coefficients reproduced both sets of cached forecasts. Each feature group is centered at the training fold mean. [A Shapley decomposition](development/weightshares.csv) averages the change in Brier over every order of adding six groups, using all 64 subsets with the same clipping and half-strength adjustment. The contributions sum to the measured change and describe the fitted model only.

Of the 0.000516 map-transfer improvement, 0.000373 came from round state and 0.000143 from the change at average training conditions. Changing the coefficients for player territory contributions weighted by gunfire and steps slightly hurt both splits. This tests the effect of reweighting those coefficients, not the overall value of sound. [Mirage and Dust2](development/weightrange.csv) accounted for 77% of the map gain. Removing them left a gain of 0.000222 with original weights renormalized. The team gain reversed after excluding its two strongest maps. Keep the incumbent.

### Is attention shifting to another enemy?

[At 103 blocked step onsets](development/secondcue.csv) with a second enemy cue at least 45 degrees away, the listener turned at least 15 degrees toward the other cue and away from the step in 8 of 46 cases when a teammate with potential sight fired and 3 of 57 when silent. Matching initial angles and prior turns left only six firing cases in scored development, with no switches. The sample cannot establish intentional coordination or hearing. Run secondcue16.py, weightparts16.py and weightrange16.py after clockweights16.py with the development caches.

### Does equipment explain series weighting?

[Within each training fold](development/weightmix.csv), replace each window's weight by the mean equal-series weight in its equipment group, or divide by that mean to preserve the original mass of each group. The latter changes the realized series totals. Group both sides by average held equipment per living player using 1,500 and 4,000 as cutoffs. Changing the group mix alone lost 0.000022 Brier on map transfer. Preserving the original equipment mix retained a gain of 0.000521. Adding time, player-count balance and map to the grouping reduced that to 0.000381, with the interval including zero. One within-group weight shuffle gained 0.000245. These adjustments are separate refits and do not add.

[At forecast time](development/weightbuy.csv), a T equipment advantage of at least 1,000 per living player accounted for 17.3% of scoring weight and 63% of the equal-series map gain. [Applying the adjustment only when T started with that advantage](development/weightgate.csv) reduced overall Brier by 0.000214 on teams and 0.000312 on maps versus the clock forecast. Omitting each split's two most favorable series left 0.000078 and 0.000182. A simple 0.025 T log-odds increase in the same windows gained 0.000095 and 0.000104. The equipment rule was selected after inspection, both calibration errors worsened slightly and the intervals omit selection uncertainty. Keep the incumbent.

### A different enemy fired just before a hidden step

[In 1,847 cases with bearings at least 45 degrees apart](development/cuepriority.csv), 17.7% turned at least 15 degrees toward the step and 14.1% toward the earlier shooter. Balancing initial errors, prior turns and distance left 90 cases with eight turns toward the step and ten toward the shooter. The apparent priority did not survive the comparison. The shooter's position at step onset approximates the shot origin. Neither cue establishes hearing.

Run weightmix16.py, weightbuy16.py and weightgate16.py after clockweights16.py. Run cuepriority16.py after pulsefire16.py.

### How long does the opening equipment signal last?

[Across 147 rounds](development/gatetime.csv) where T held at least 1,000 more equipment value per player at freeze end, the equal-series adjustment improved development Brier in all four preplant time bands. It still underestimated T after 60 seconds. In 642 windows from 96 rounds, the weighted T win rate was 61.5%, compared with forecasts of 54.2% on teams and 52.9% on maps. Later windows select rounds still in progress and retain original scoring weights.

[Opening versus current equipment](development/gatecompare.csv) changed only 249 predictions across 67 rounds. The difference favored opening slightly on teams and current slightly on maps. Both intervals include zero. Sampling two seconds after freeze gave the same threshold decisions. Against a within-group weight shuffle, both gain intervals included zero. [Grouped contributions](development/gateshares.csv) assign most of the change to general round state. [Isolated coefficient tests](development/gateparts.csv) are separate adjustments and do not sum. This remains a post-hoc rule.

[Teammates facing the same hidden step](development/steprank.csv) turned toward it in 8.4% of cases for the better-equipped player versus 10.5% for the less-equipped player after matching initial direction, distance and prior turn across 1,858 steps. The interval includes zero. [Interacting turns with individual equipment above or below team average](development/rankwins.csv) worsened winner forecasts on both splits for listener and emitter. Keep the incumbent.

Run weightparts16.py --opening after weightgate16.py, then gatecompare16.py, gatetime16.py, steprank16.py and rankwins16.py.

### Equipment advantage as the clock runs down

[Fold-trained tests](development/buytempo.csv) added opening equipment advantage, elapsed time and surviving-player balance interactions above phase, pistol, loadout and corresponding pairwise controls. The opening threshold interaction lost 0.000019 Brier on teams and 0.000031 on maps with equal window training weights. Equal-series training gave a 0.000023 gain and a 0.000009 loss. Both intervals include zero. Keep the incumbent.

[At 60 seconds](development/latebuy.csv), CT started with at least 1,000 more equipment value per player and both sides still had equal numbers in 90 preplant rounds. T won 36 of those 90. Giving each series equal weight yields 45.3% versus clock forecasts of 29.8% on teams and 30.5% on maps. [Repeating at fixed times](development/lateparity.csv) shows the team gap was also about 15 points at 40 seconds. It fell to 3.5 points by 80 seconds and reversed at 90 seconds with only 16 rounds left. Each time selects a different population. This subgroup was discovered during development and needs a separate test.

[Matched listeners at the same hidden CT step](development/carrierstep.csv) showed no consistent difference between the bomb carrier and teammates in turning toward the source. Before 60 seconds carriers slowed progress toward the nearest estimated site more than peers, but started faster. The comparison cannot distinguish a step response from ordinary changes in pace. Run buytempo16.py before lateparity16.py, plus latebuy16.py and carrierstep16.py.

### How much does weighting change the apparent CT equipment gap?

[Five forecasts](development/parityrefs.csv) underpredict T wins at 40–79 seconds preplant with equal survivors and a freeze-end CT held equipment lead of at least 1,000 per player. Across 154 eligible rounds, giving each series equal weight and then each eligible round equal weight gives T 42.8% versus clock forecasts of 30.2% and 31.0% (teams and maps). The gap is already present at 40 seconds in the retrospective 81-round cohort eligible at both 40 and 60 seconds.

[Keeping the original evaluation weights](development/parityoffset.csv) and renormalizing within those same windows reduces the clock gaps to 3.29 and 0.97 percentage points. A fixed +0.1 T logit adjustment there changes full Brier by −0.000044 and +0.000024. Across all preplant times with the same equipment and survivor conditions, it worsens Brier by 0.000130 and 0.000291. Subset weighting changes how much each series and round counts. First eligible window and subset gains describe separate estimands. All cuts are exploratory and series intervals exclude selection uncertainty. Keep the current model.

[Carrier movement](development/carrierpace.csv) also depends on measurement. In 279 early pairs matched on prior progress, movement, site distance, clock and closest CT distance, estimated route progress changed by −26.25 units/s relative to controls after a blocked CT step. Matching map too leaves 201 pairs and −15.55 units/s, while straight-line progress gives +12.15 and movement changes almost equally. Controls can repeat, the prior second can include onset, and demo events establish neither hearing nor deliberate braking.

### Give earlier preplant snapshots more weight during training

[Prefix refits](development/prefixfit.csv) normalize each training series to equal mass and weight preplant snapshots by inverse rank within each round. The first snapshot gets twice the weight of the second, three times the third, and so on. Evaluation still includes all scored snapshots. Adding half the prediction difference versus uniform window training to the clock forecast improves Brier by 0.000202 on teams and 0.000797 on maps. Reverse rank hurts both. Against equal series training alone the corresponding adjustments gain just 0.000052 and 0.000238, with intervals crossing zero. These comparisons use separate adjustments to the same clock forecast.

[Adding the same inverse-rank adjustment](development/prefixmix.csv) to the exploratory combined forecast with opening weapons yields Brier 0.148225 and 0.149956. Relative gains of 0.000224 and 0.000860 become −0.000200 and +0.000379 after dropping each split's two most helpful series. The map estimate also stays positive after removing its two most helpful maps. Restricting training to the first eight windows gives a slightly better map score but a weaker team score. These searches reuse development data. There is no evidence yet that this weighting specifically improves learning from player reactions.

[Reweighting the earlier parity analysis](development/paritymass.csv) attributes 6.38 and 7.49 percentage points of the 40–79s gap change to equalizing series mass, averaged over all six orders of changing the three weight factors. [Teammate spacing](development/stepspace.csv) shows little difference near the estimated step radius. In 839 matched events, 22.3% inside versus 22.5% outside widened their distance from a shared teammate by at least 25 units over half a second. The outside player's exact sightline at onset is unknown. Only surviving triples enter this analysis.

### Does earlier weighting help through the event features?

[Refits](development/prefixdrop.csv) compare the full preplant model with reduced versions trained under uniform window, equal series and inverse-rank weights. In raw mode each prediction replaces the preplant forecast. In adjust mode half the difference from that variant's uniform-window refit is added to the combined opening-weapons forecast. Postplant predictions stay fixed. Positive gain favors the listed variant over full within that mode and weight rule.

Removing both territory-weighted shot and step indicators worsens raw inverse-rank Brier by 0.000069 on teams and 0.000057 on maps. Yet removing them from the adjustment improves Brier by 0.000042 and 0.000062. Removing only the step term gives adjusted scores 0.148163 and 0.149904. State alone retains 0.000270 and 0.000811 of improvement over the unadjusted forecast, compared with 0.000224 and 0.000860 for full. Removing spotting, aim and recent hit summaries weakens the adjustment by 0.000076 and 0.000060 with intervals crossing zero. Pair means include zero padding for dead players. The underlying forecast remains fixed and may already encode these signals. These tests cannot establish whether anyone heard a cue.

[Directly comparing inverse rank with equal series](development/prefixaudit.csv) gives 0.000117 and 0.000339 lower adjusted Brier. Omitting the two most favorable maps reverses both differences. These are exploratory development comparisons.

[Staggered gunfire](development/stepchain.csv) after a shared blocked step gives little evidence of one teammate following another. Across 188 listener pairs from 154 events, the second listener's gain in facing the step during ticks 16–32 minus ticks 0–16 was 2.36 degrees lower than matched silent controls when the nearest eligible teammate first fired in ticks 1–8. With firing delayed to ticks 26–32, the difference was nearly identical at 2.30 degrees lower. The late shot overlaps the final interval. Listeners can share an event, survival is required and shot targets are unknown.

### Which teammate made the sound?

[Ownership refits](development/eventowner.csv) start with two seconds of firearm and step flags for each live player. The shared model uses team differences in active player counts and the territory each team would attribute to active players if every survivor had the same share. The owner model adds the deviation from this allocation using each player's estimated contribution to map access. Two controls move both flags together to the next or previous living teammate. All variants refit on the same folds. Missing sound coverage in about 1.8% of preplant development windows is coded as no recorded steps.

Under uniform window training, shared features improve full Brier by 0.000183 on teams and 0.000148 on maps against removing the two event terms. Actual ownership adds just 0.000027 and 0.000026 beyond shared. The series intervals include zero for both ownership gains and for the differences from either rotation. Step ownership alone adds 0.000051 and 0.000040 while shot ownership alone costs 0.000025 and 0.000019. These small estimates vary with training weights.

[Adding half the original event refit difference](development/eventmix.csv) to the retained benchmark reduces Brier by 0.000068 and 0.000090, improving 12 and 14 of 16 series respectively. That comparison includes team activity. It cannot isolate who emitted a sound or establish who heard it.

[Next firearm damage](development/territoryactor.csv) is easier to distinguish. When comparing a recent shooter with a quiet teammate matched on estimated sight in both directions and nearest enemy distance, the shooter dealt damage first in 214 of 311 decisive comparisons within two seconds. The shooter won 102 of 145 with higher territory contribution and 112 of 166 with lower contribution. Most pairs dealt no damage. These are descriptive comparisons with repeated observations, and firing may simply continue an ongoing fight.

### Can movement explain who stepped?

[Ranking peak horizontal displacement](development/stepranking.csv) across four half-second intervals identifies the exact set of step emitters in 88.0% of 13,651 scored team snapshots with a mix of active and inactive survivors. Random selection gets 21.3%. Both use the actual number of living teammates with a recorded step. Extra development snapshots give 88.7%. This measures how well movement identifies emitters given their count. It says nothing about who heard them.

[Round-winner refits](development/stepmotionfit.csv) retain shared counts and average territory allocations. Replacing the horizontal ranking with actual step ownership lowers Brier by 0.000015 for teams and 0.000052 for maps. Adding observed assignment alongside horizontal ranking changes Brier by +0.000004 and −0.000035, with both series intervals crossing zero. With a broader 3D movement control the additions lower Brier by 0.000010 and 0.000068. Only the latter interval excludes zero. Older steps cover ticks 128–255 before cutoff. Gains use all scored weights with changes confined to preplant forecasts. The map result depends on the motion control and repeated development comparisons.

[Following shooters across targets](development/actorfollow.csv) limits both teammates to the same set of opponents for whom neither had sampled potential sight nor dealt damage over the prior four seconds. Recent shooters still dealt gun damage first in 145 of 225 decisive comparisons within the next two seconds, including 67 of 108 scored comparisons. Earlier hits on excluded opponents are allowed. Pairs can overlap, sampled sight can miss encounters and the comparison cannot establish why shooters were more active.

### Do recent shooters create a round advantage?

[Matching aim](development/actoraim.csv) within 15 degrees, enemy range within 200 units, health within 25 and gear within 1,500 leaves recent shooters ahead 54–16 against quiet teammates and 66–53 against teammates who stepped without shooting. Best aim and shortest range can refer to different opponents. Requiring comparable aim and range to the same opponent leaves 8–3 and 29–29. Only decisive comparisons count. The separate no_live_history diagnostic in actorfollow16 now correctly excludes friendly sightlines from the enemy history check. Other rows are unchanged.

[Preplant refits](development/shotaccess.csv) use four seconds of potential sight and outgoing damage to separate live enemies with and without recorded contact per observer. The context model includes team totals for proximity, aim and reverse aim, plus interactions with the fraction of survivors who fired in two seconds. Adding individual shooter deviations for opponents without prior contact costs 0.000035 and 0.000029 Brier on teams and maps. Proximity alone gains 0.000024 and 0.000052 with intervals spanning zero. No future target enters these predictors.

[Combined candidate audit](development/finalaudit.csv) compares the inverse-rank adjustment on the combined opening equipment forecast with the retained benchmark. See [replay findings](REPLAY_FINDINGS.md) for paired series uncertainty and map sensitivity.

### Mirage sensitivity

[Forecast stages](development/miragestage.csv) report both sequential Brier gains and the average contribution over orders of adding the realized probability changes. The latter is exact for squared loss with fixed changes. It does not refit models or recompute clipping in alternate orders. Phase entries retain weights within the map group, so they sum to the group result across the three preplant bands and postplant. AWP side rows overlap those bands. The fixed AWP correction hurts both sides on Mirage, with the largest contribution from CT holding more AWPs. [Round and series omissions](development/mirageleverage.csv) and [event refits by map](development/eventmaps.csv) are sensitivity checks. See [replay findings](REPLAY_FINDINGS.md) for interpretation.

### December 19 follow-up · Can teammates divide coverage after a cue?

[Delayed sight handoffs](development/viewhandoff.csv) compare a surviving observer losing sole potential sight of an opponent with matched cases where nobody had sight at either sample. The closest other teammate to that opponent acquired potential sight half a second later in 152 of 4,806 cases versus 96 controls. The yaw difference toward the last location was 5.26 degrees. With no recent shots and tighter movement controls it shrank to 1.27 degrees, while acquisitions were 10 versus 4 in only 360 pairs. These pooled development cases can repeat within rounds. A common fight or similar movement could drive both players.

[Turning toward a newly sighted enemy](development/relayturn.csv) was also ambiguous. In 321 scored comparisons with separated bearings, players turned away less from the enemy visible to a teammate than from a matched alternative. The prior-adjusted one-second difference of 2.02 degrees had a series interval from −0.63 to 4.65 degrees. Extra development gave 3.66 degrees. Reciprocal sight drove much of the difference, consistent with shared combat.

[Joint coverage](development/threatallocation.csv) uses the latest historical position from potential sight or a blocked in-radius step, assuming teammates could share it. For each side we maximize summed horizontal alignment across all 120 one-to-one assignments of players to opponents. Compare a half-second apart with locations and origins fixed. Controls include separate per-player and per-opponent maxima and a rotation among known opponents that preserves each player's alignment scores. Rotation changes the joint features in 1,350 scored preplant windows. Adding both joint scores to the marginal controls worsens full Brier by 0.000038 on teams and 0.000005 on maps. Neither split clearly favors the true assignment over rotation. This measures potential coverage by surviving players. Communication, attention and hearing remain unobserved.

### Does an ally's newer sightline change aim?

[Stricter handoff controls](development/handoffmatch.csv) weaken the earlier result. In the final three eligible frames, with observer proximity matched, the second teammate acquired the target in 18 of 800 cases versus 8 controls. After also matching fire, reverse sight and health loss, the counts were 5 versus 6 in 174 pairs. Without gunfire they were 2 versus 2 in 152 pairs. Common engagement could explain the original pattern. The tighter matches leave few events and change the sample.

[Comparing old and newer bearings](development/staleturn.csv) half a second before cutoff, only 11 of 273 pooled links with teammate sight separated those directions by at least 20 degrees. Players could follow almost the same angle under either assumption. The replay cannot tell us what position a player believed or whether a teammate passed it on.

[Preplant round refits](development/stalewin.csv) use the latest eligible observation per player and opponent within four seconds. Measure the next half-second change in yaw preference toward the teammate-visible location relative to the player's own last potential sight, holding both locations and origin fixed. A control reflects the new bearing across the old one. Only 252 scored windows contained an update, and only seven had a separation of at least 20 degrees. Adding the change to context improved full Brier by 0.000009 on teams and worsened it by 0.000009 on maps. Most of either difference came from refitting on windows without updates. Both intervals include zero.

### Can one player's action predict a teammate's next action?

[After a sole shooter fired](development/partnerfire.csv), the nearest teammate among players quiet for 1.5 seconds fired in the next half second in 76 of 1,883 scored opportunities. The second nearest fired in 36. Extra development gave 148 versus 67 in 2,488 opportunities. Shared exposure, roles and distance may explain this. When both players and the shooter lacked potential enemy sight and the shooter had been quiet the preceding second, the scored comparison shrank to 10 versus 6 in 584 opportunities.

[Matched movement](development/partnerbrake.csv) showed a speed reduction of at least 75 units/s in 166 of 689 cases after the closest teammate slowed compared with 132 controls after enemy fire. A similar pattern appeared without enemy fire. These comparisons use short-term speed and require survival.

[Fold-local ridge models](development/partnerpolicy.csv) instead predict half-second actions among players with at least two living teammates. Shooting requires silence during the previous half second. Braking means horizontal displacement falls from at least 60 to below 30 units across adjacent half seconds among survivors. Team summaries beyond own state, distances and opponent context improve braking Brier by 0.000097 on held teams and 0.000094 on held maps. Adding the nearest teammate's features provides no consistent further gain. After enemy fire, adding those features to predict a new shot gains 0.000064 and 0.000027 with both series intervals crossing zero. These are action scores, separate from round-win Brier. Repeated players and common fights limit interpretation.

### Replay commentary and advice pilot

See [Replay desk](REPLAY_COACH.md) for the separate spectator, player and review outputs, their evaluation, and the paired action experiments from the previous session. The round benchmark remains unchanged.
