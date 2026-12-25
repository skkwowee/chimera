# Ten-player postplant model

The first experiment asks whether the winner forecast benefits from explicit player forecasts. It uses 17,176 scheduled observations of 679 planted rounds in 61 development series before the first defuse, with both sides alive. The ten roster slots include dead players, whose tokens are masked. These scores are specific to this postplant sample.

## What the network sees

Each player has health, bomb-relative geometry, view, crouch and estimated flash, plus two quarter-second blocks of movement, view change, health loss, gunfire and step events. Two attention heads mix tokens over directed pairs using team relation, relative position, distance, reciprocal aim, static rays and smoke. The model also sees aggregate resources, clock, access, sight and cue counts. This is a spectator forecast. It cannot establish who noticed a cue or what would have happened after a different decision.

Two shared transition steps each take the previous latent state and predicted event probabilities. The second step receives the first predictions without teacher forcing. At each step the network predicts gunfire, footsteps and defuse onset in the next half-second bin, cumulative death and health loss since the initial read, and displacement from the original position divided by 240 and capped at one. Movement is scored only for observed survivors. Event windows stop at round end. Death labels come from recorded events. Defuse starts use rising edges of the live defusing flag because the cached begin-event channel had zero positives. This model keeps the observed geometry and live mask fixed during rollout. It does not simulate a new map state or choose actions.

## Comparisons

- Direct predicts wins from team sums of initial embeddings and global context.
- Aux also learns future targets through the shared encoder, with no transition outputs connected to win prediction.
- Latent has the same connected architecture as World and trains only on wins.
- World feeds team sums of predicted transitions to the winner head and trains both objectives.
- Swap rotates the movement, view-change, damage and cue histories within living teammates before refitting World. Current pose, pair features and global context stay fixed.
- Silent removes gunfire and step flags and aggregate cue counts while retaining motion and damage.

All models receive identical sampled training indices per fold and seed, balanced by round. Each fold has independent parameters and context scaling. The objective adds eight times mean squared transition error over valid entries to binary winner log loss where applicable. Scores average the two seeds before evaluation. The paired intervals use 2,500 series resamples of round means with fixed forecasts. They omit training and selection uncertainty. Displacement uses squared error and the binary outcomes use Brier. Scores average valid slots within each read.

## Reproduction

From the repository root with the existing development grid, roster, ray and full-tick caches and Chimera Python environment, run sequentially after checking GPU capacity.

```bash
timeout 45 .venv/bin/python -B studies/chimera16/worldcheck16.py
for split in maps strict teams
do
    timeout 490 nice -n 15 .venv/bin/python -B studies/chimera16/worldscore16.py --split "$split"
done
```

The synthetic checks exercise within-team permutation symmetry, inactive players, fold isolation and whether winner gradients reach the transition layer. The loader checks temporal alignment, source events, nonempty targets and disjoint folds. No validation or confirmation results were opened.

## Winner results

| Split | Direct | Aux | Latent | World | Swap | Silent |
|---|---:|---:|---:|---:|---:|---:|
| Strict | .081620 | .080472 | .081553 | .080460 | .080580 | .080640 |
| Teams | .086001 | .085551 | .085988 | .085028 | .084748 | .085316 |
| Maps | .083287 | .083176 | .083136 | .082719 | .082946 | .083289 |

World improved point estimates against Direct on all three splits, but each interval included zero. Strict World versus Direct was −.001160 [−.002395, +.000013]. World beat Aux on team and map refits, while strict was nearly tied. Swapping player histories actually lowered team-split winner loss. At 32 ticks on strict, true versus swapped histories improved gunfire Brier from .05756 to .05128 and footstep Brier from .14787 to .12163. Predicting personal behavior benefits from aligned histories. This experiment cannot establish that the win head uses those histories to value coordinated actions. Test explicit attacker-victim predictions and a stronger existing postplant reference next.

## First hit and teammate response

Run `worldeventcheck16.py` and then `worldrace16.py --split strict` under studies/chimera16 using the same environment and working directory as above. Repeat with teams and maps. Use a 460-second timeout per split. The model reuses the ten-player latent transitions. A shared scorer uses each directed pair's final hidden states and observed geometry to distribute probability over 50 possible attacker-victim pairs and no hit. Dead participants receive zero mass. The model predicts three subsequent outcomes for each candidate pair. Team sums of the predicted joint probabilities enter the winner head. The realized future never enters the win prediction.

- The first opposing firearm hit with positive damage in ticks 1–128 defines the pair. Duplicate packets collapse. The 42 tied snapshots split mass equally across distinct pairs. All 14,249 no-hit snapshots remain in overall scoring.
- Support means a different teammate of the victim damages the attacker with a gun strictly after the first hit and within 128 ticks of it.
- Kill means the shooter kills that victim with a firearm by the same deadline, including the first hit tick.
- Trade requires the kill and a subsequent firearm kill of that shooter by a different teammate of the victim by that same deadline. This leaves less time to trade after a late kill. It is a specific sequence definition, not a universal trade statistic.

There are 1,833 distinct first-hit tuples after deduplicating by round, tick and pair across overlapping snapshots. Of those, 237 had support, 1,237 had a kill and 106 had a trade. The forecasts model any qualifying teammate response and do not identify which teammate responds.

The wrong-identity control rotates training labels within live teammates on both sides, preserving event counts, timing and side. The disconnected control learns the pair task but omits its explicit win adjustment. A further baseline keeps each predicted hit probability and multiplies it by the training fold's round-weighted outcome rate given a hit. This separates anticipating contact from predicting how it develops. Scores use squared error on the seed-averaged pair probabilities and conditional heads. The joint event forecasts multiply those averages before summing over pairs.

### Pair choice and winner comparison

For 2,739 reads with one unambiguous next hit and multiple possible pairs, renormalize over hits and compare with a rule proportional to (0.01 + proximity) × (0.01 + aim focus) × (1 + 5 × clear ray). This is an outcome-selected diagnostic. It does not measure how often a live alert would be right. Strict multiclass Brier fell from 0.65829 to 0.64251, paired change −0.01578 [−0.02955, −0.00295]. Team and map changes were −0.02173 and −0.02157. Strict round-weighted top-choice accuracy was 48.52% versus 49.14% for the rule. Top-choice differences spanned zero on all splits.

| T win Brier | World | Directed | Warp | Equal Directed and Warp |
|---|---:|---:|---:|---:|
| Strict | .080460 | .081470 | .078101 | .076683 |
| Teams | .085028 | .084864 | .076334 | .077866 |
| Maps | .082719 | .082682 | .078081 | .077825 |

Warp uses the existing Poplin value cache with the same scheduled targets. The blend improves the strict point estimate but loses ground on held teams. Retain Warp. The comparison does not support causal player advice. The next test should represent individual potential responders and their access to each fight before reducing the forecast to team totals.

## From triples to unknown matchups

Run worldmix16.py with --split strict, teams and maps separately. The two-seed directed model supplies all 50 matchup probabilities plus no hit. Fit individual responder models only on unique first hits in training folds. Score all possible live attacker, victim and teammate triples at inference. Combine teammate predictions as one minus the product of their nonresponse probabilities, an independence approximation. The pair control knows how many helpers are available. Space adds individual location, health, flash, static and smoke-aware lines. Context adds reciprocal aim. The rate control multiplies predicted hit probability by training-fold outcome prevalence given a hit.

Fit winner log odds on global context plus observed signed hit, support and trade indicators in training folds. For scoring, average hypothetical wins over no hit and each side's hit with no support, support without a trade, or trade. Cap trade mass at support mass for this winner calculation. The Warp update adds half the predicted change from pair to context. No realized matchup or future response enters held-out scoring. Tied hits use fractional targets, including in the training winner regression.

Strict support Brier improved from .031444 for the neural response head to .030228 for Context. Trade improved from .016462 to .015819. Against Space, the aim increment was clearer for support than trades. The aggregate update to Warp was negligible across splits. Do not promote a winner-model change.

## Preplant with all ten alive

Run worldopen16.py separately with --split teams, maps and strict, then worldmarginal16.py. Requires the Oak and Isle development grids. Row, round, winner and fold alignment are checked. Strict excludes both teams, event and map from training. Teams and maps use the smaller core scoring cohort. These are overlapping development tests.

The two steps now predict player roles in first gun damage by 1.5 and 3 seconds and first and second gun kills by 2.5 and 5 seconds. The directed head predicts one of 50 opening gun kill pairs or no unique opening within five seconds. Same-side and counter outcomes refer to the next unique gun kill within that original window. A trade requires that counter to kill the opener within two seconds of the opening. Late openings have less reply time. Same-side includes repeat kills by the opener. None of these labels identifies an intentional reaction.

Wrong rotates the directed labels within sides but keeps role supervision intact. Swap rotates movement and action history within teammates while preserving edge and current features. Disconnected blocks only the directed probabilities from the winner head. Strict opening Brier was .414917 versus .455317 for Wrong and .415033 for Swap. Trade Brier was .028512 versus .028475 for Swap, with 174 trade observations. Win Brier was .232314 versus .231944 direct, paired difference +.000371 (95% series interval -.001540 to +.002188). No support for a winner upgrade or for a distinct effect of matching histories.

### Is the identity of the opponent informative?

Refit the directed model and verify its original score. Within each attacking side, replace the 5 by 5 joint distribution with the outer product of its shooter and victim marginals divided by side mass. This preserves both individual probabilities and the full event and side forecasts. Shooter and victim controls each spread the other role uniformly. Side spreads both uniformly. The unique diagnostic renormalizes over the 50 pairs and scores only windows with a unique opener. It is retrospective.

Strict Brier on 11,581 reads improved from .415983 for the product to .414917 joint. Among the 1,702 unique openings it improved from .835003 to .824018 (difference -.010984, 95% series interval -.013392 to -.008649). The direction held for teams and maps. Most of the gain over a uniform matchup comes from identifying the two players individually. This comparison isolates pairing in the output of one model, not the benefit over an independently trained architecture.

## Which player replies after an early opening?

Run worldreply16.py with the Oak and Isle caches. This spectator diagnostic conditions on the observed opening pair and its delay. All other features come from the scheduled preplant read up to three seconds earlier. Allow two seconds after the opener within the original five-second window. Among 1,043 strict development rounds with all ten alive at the read, the next unique opposing firearm kill within that interval was 81 repeats by the opener, 90 teammate follow-ups, 133 trades of the opener and 82 other counters. Tied replies count as no unique reply. Intervening non-firearm deaths are ignored. The window can cross plant and ends at round end.

The GPU conditional logit scores 40 opposing pairs remaining after removing the opening victim plus no unique reply. Role uses reply type and opener delay. Space adds proximity, static rays, smoke, readiness, health, gear, flash and side. Move adds speed and projected lines. Aim adds current, prior and fine reciprocal alignment and interactions. Swap rotates only these added columns across the four possible traders against the opener before refitting. View adds estimated visibility features. Cue adds demo sound, firing, damage and related features. Wrong substitutes teammate cue records. Race sums all 41 squared errors. Trader sums the four trade-edge errors. Top-one error conditions on actual trades and splits ties equally.

Strict race Brier improved from .555363 for Move to .536719 for Aim. Trade Brier fell from .109968 to .105107 (paired 95% series interval for change -.008722 to -.000785). Trader error fell from .120306 for Swap to .114176 for Aim. Adding View and then Cue worsened race Brier to .539377 and .546742. These tests do not establish who perceived a cue.

A separate logistic fit uses opening side and delay, team resource differences and signed opener and victim resources. Add signed observed response roles in training, then average hypothetical outcomes using forecast role probabilities at scoring. Strict winner Brier .197148 versus .197330 direct (difference interval -.001234 to +.000926). The evidence does not justify a winner change. All intervals use fixed forecasts and overlapping development cohorts.

In 133 trades across 54 strict series, Aim ranked the correct trader first 97 times versus 89 for nearest to the opener and 83 for Swap. The paired improvement over nearest includes zero. On all 1,043 reads the forecast summed to 132.7 trades but overestimated high probabilities. At the 30% threshold, 96 alerts predicted 44 trades and only 30 happened.

## Update the forecast at the opening kill

Run worldcontact16.py after building the Worldreply inputs, Deltarole poses and Fordrole rays. Check scheduled row, opening tick, shooter, victim and missing pose flags. Two of the 1,043 opening ticks had only eight survivors. Keep 1,041 with nine survivors, including 133 trades. No pose or emitted cue after the kill tick enters the forecast. The labels and series resampling follow Worldreply.

Prior refits the earlier Aim specification. Space refreshes proximity, rays, smoke, readiness, resources and estimated flash. Move adds quarter-second displacement and approach. Aim adds reciprocal alignment at two angular scales. Swap rotates these angles across the four potential trade pairs and Stale uses angles from 32 ticks earlier. History adds alignment 16 and 32 ticks ago. Cue adds counts of firearm emissions, steps, gun hits given and taken in the last 32 ticks including the opener. Oldcue uses the preceding 32 ticks. Shuffle preserves the opener and rotates records within each side's four other survivors. All variants refit separately.

Strict trade Brier fell from .105359 for Prior to .083940 for Aim (paired 95% series interval for change -.030855 to -.012438). That comparison changes both feature design and time. Holding current state fixed, Move scored .091653 and Swap .095334. Against Stale, the gain was clear for the full second-kill distribution but uncertain for trade alone. Aim identified 111 of 133 actual traders versus 96 nearest and 94 with swapped angles. Team and map trade estimates improved over Prior with wider intervals spanning zero.

Cue improved strict next-pair Brier from .456360 for Oldcue to .448699. Timing also helped on the smaller team and map splits. Neither the difference versus Shuffle nor removing individual cue types resolved their separate contributions. These features record actions through the kill and cannot establish reactions to it.

Winner context adds current team health difference and maximum proximity, reciprocal alignment and sight in the repeat and trade groups. Direct winner Brier was .198264 versus .197723 with Cue reply probabilities (difference interval -.001871 to +.000835). No winner upgrade. The direct model has pooled geometry and does not match every input of the reply model.

## Can we predict replies with time to spare?

Run worldtime16.py using the same opening information as Worldcontact. Predict the next unique opposing firearm kill in ticks 1 through 31, 32 through 63 and 64 through 128. The 1,041 openings included 114, 119 and 152 such replies respectively. The residual 656 include one tied reply. Earlier replies preempt later ones. Never filter test rows by observed future survival. Lead 32 scores any qualifying next kill from half a second through two seconds, lead 64 from one through two seconds. An earlier reply counts as a miss for a delayed call.

Cue fits separate conditional pair races to training rows still without a unique reply at each bin start. Multiply the predicted chances of reaching each bin by the conditional pair probabilities. Here survival means no qualifying reply yet. Round end and non-gun deaths are not modeled separately. Aim, Swap and Oldcue repeat this with the corresponding Worldcontact features. Direct fits each delayed target separately using all training rows and Cue inputs.

Flat preserves the single two-second Cue pair prediction and distributes it across bins according to training reply type frequencies with one pseudocount per bin. Allocate instead fits two successive logistic timing decisions on training events only and evaluates every hypothetical pair. Rescale uses the timing proportions of the three conditional races while restoring the single two-second pair mass. All three preserve the original probability of each pair. The timed winner regression uses signed role indicators by bin on training rows, then integrates over predictions. Untimed uses only role. Direct winner uses the opening context alone.

Strict lead 32 pair Brier was .402641 for Allocate versus .421471 direct (paired 95% series difference interval -.028115 to -.010268). The corresponding differences were -.017089 for teams and -.014660 for maps with both intervals below zero on overlapping cohorts. At lead 64 strict Brier was .259759 versus .269733. Trade Brier improved from .068812 to .065549 at lead 32, with uncertain improvement at lead 64. The raw three-bin Cue race lost to the single pair model when timing was ignored (.457026 versus .448699).

Strict timed Cue winner Brier was .197455 versus .198264 direct (difference interval -.002289 to +.000647). The sign reversed for teams and maps. No winner promotion. Top-k alerts are retrospective rankings at equal volume, without a deployable threshold. Calibration and coverage remain limiting.

## Which lines could open after a kill?

Run worldpath16.py on the Worldcontact cohort with Fordrole movement probes and Popfire events. For each directed pair, test lines with heading and smoke held fixed. Forward uses both players' clipped velocities, stopping movement at detected obstacles. It supplies clearance and alignment in both directions at 0.25, 0.75 and 1.5 seconds. Reverse negates both velocities. Short takes maxima over the first two times and considers moving the target alone as well. Swing adds hypothetical lateral target movement of 48 or 144 units in either direction to those maxima. Back keeps lateral probes and reverses velocity. These probes describe possible lines, not observed future movement or legal paths.

The early damage model predicts the first unique opposing firearm damage pair in ticks 1 through 31 strictly before the next opposing firearm kill tick. Collapse repeated packets on one pair. Multiple distinct first pairs share the residual label with no event. There were 162 positive openings. Fit the kill model with indicators for a matching or reversed early hit in training. For scoring, average conditional softmax predictions across all 40 possible early pairs and the residual using forecast probabilities. Delayed predictions use Worldtime's conditional timing fit without the hit indicators. Cue reproduces the Allocate lead 32 baseline. No future event enters held-out features.

Strict two-second next-pair Brier fell from .448699 for Cue to .432611 for Swing. At half-second minimum lead it fell from .402641 to .391382 (paired 95% series interval for change -.018082 to -.004371). Swing also beat Short and Back for delayed pairs. Team and map differences versus Cue were -.007806 and -.008843 on overlapping samples. These compact probes were tried after the larger Forward specification gave uncertain results. Deployment and causal conclusions remain premature.

The two-second probability of the opener's teammate getting the next kill improved from .067643 to .063831 Brier. Trade Brier did not improve. Integrating early damage gave .433212 for the full pair race versus .432611 without that stage. Swing winner Brier .198106 versus .197723 for Cue, with no clear gain. Keep the tactical result separate from winner selection.

## When two teammates can cover the same target

Run worldoverlap16.py after worldpath16.py and run worldfocus16.py on the same development caches. Pair matches Swing including its half-second delayed forecasts. Support adds the strongest other shooter on each target, Alternate each shooter's best other target. Cross requires the candidate and another shooter to share a line under the same hypothetical target movement and time. Multiply clarity indicators and separately multiply alignment scores, taking maxima across the eight short probes. Misalign exchanges early and late velocity probes and swaps left and right strafe probes for helpers. Reverse flips velocities for the added overlap features. Joint combines Support, Alternate and Cross.

Strict delayed next-pair Brier .391299 Cross versus .391382 Pair gave no clear improvement. Joint worsened two-second trade Brier from .084233 to .085854. No reliable round-winner benefit.

Worldfocus predicts every opposing firearm damage pair over two seconds, including lethal damage and events after intervening kills. Repeat hits on the same edge count once. A regularized binary model shares coefficients across all 40 edges. Approximate target probabilities from independent edge forecasts, using one minus the probability of zero or one distinct shooter for multiple attackers. Errors are summed across directed pairs or across targets before averaging rounds. These are different scales from next-kill Brier.

Across 1,041 strict openings there were 972 positive edges and 74 targets hit by multiple shooters in 70 rounds. Pair improved edge error from .704518 for Cue to .684779. Cross improved multiple-attacker error from .071778 for Pair to .070069 (paired 95% series interval for change -.002795 to -.000688). The direction held in team and map refits with intervals spanning zero. Cross beat Misalign on this endpoint in strict testing but severely overestimated high probabilities. The top 50 target forecasts predicted 24.25 successes and produced 11, equal in count to Pair. Selection is retrospective. Shared damage is not proof of coordination.

## Can a second shooter land damage?

Run worldsecond16.py with Worldfocus inputs. Among 892 damaged target instances, 193 died on the first damage tick with a unique attacker, three had tied first attackers including one immediate death, and 696 had a unique first attacker and survived that tick. Of those 696, 71 later took damage from another shooter inside the two-second window. The three ties are also positive for multiple attackers.

Cross fits a race among possible first attackers per target with a no-hit option. Split first-tick ties equally. Fit the probability of a unique lethal first hit and then multiple attackers conditional on avoiding that outcome. Integrate predictions across first attackers. Single skips the separate lethality stage. Pair and Misalign change only the follow-up model's overlap features. All include support. Rate multiplies forecast hit probability by training prevalence of multiple attackers among damaged targets.

Independent reproduces Worldfocus Cross. Calibrated uses that same model with a logistic recalibration of log odds trained on two inner series folds inside each outer training set. Strict summed multiple-target error fell from .070069 to .065587 (paired 95% series interval for change -.008735 to -.000505). Team and map estimates moved in the same direction with intervals spanning zero. Cross scored .066321 versus .066340 for Single. Separating lethal hits did not clearly help. The 50 highest predictions were closer in aggregate to observed counts after calibration, but the number of true positives did not increase.

Winner projections approximate target independence to get side probabilities for damage to either side alone, both or neither. Compare integration against the same winner regression with training frequencies substituted. First uses any damage. First_flip exchanges single-side probabilities. Strict Cross winner Brier .198016 versus .197979 with frequencies and .198264 direct. The apparent gain over direct did not require accurate multi-attacker forecasts. First failed to consistently beat its side reversal. No winner promotion.

## Separating fight intensity from team advantage

Run worldresource16.py on the Worldcontact cohort. For each of 9,369 survivors at the opening, predict death in ticks 1 through 128 from all causes and expected fraction of HP lost conditional on survival. Combine the two forecasts. Cap positive recorded damage at opening HP and assign full loss on death. There were 521 deaths and 565 additional damaged survivors. Equipment measures the opening value carried by players who die, in units of 4,500. It does not track recovery or purchases. HP units are 100 points.

Base uses side, health, armor, gear and opening roles. Pose adds opponent proximity, readiness, smoke, flash and rays. Move, Aim, Cue and Swing add motion, reciprocal alignment, history and events, then projected lines. Each target pools maxima across incoming edges. Duel computes opponent differences before pooling. Wrong rotates Swing predictions within each team, preserving expected death counts. For winner prediction enumerate all 512 death masks under independent risks. Fit a winner model on opening context plus signed differences in realized deaths, equipment carried by those deaths and their opening HP in training. Integrate over predicted masks at scoring. Survivor chip damage is scored separately.

Strict death Brier fell from .050137 Base to .040894 Swing. Individual HP loss MSE fell from .046168 to .036517. Total death count MSE fell from .518665 to .325572 and total HP loss MSE from .619398 to .377241. But signed team differences got slightly worse for both deaths (.449693 to .462046) and HP (.324099 to .346553), with both change intervals spanning zero. The same pattern held in the smaller team and map splits. Winner Brier .198719 versus .198264 direct. No upgrade.

In a follow-up, hold predicted Swing volume fixed. Regress the first side's share of losses on differences of team feature sums and maxima with training weights equal to observed volume. No true volume enters scoring. Swing_share net death MSE .447057 versus .462046 for pooled individual predictions, paired 95% series difference interval -.040311 to +.008295. The model forecasts intense encounters much more reliably than the side that benefits.

## Who comes out ahead in the next two seconds?

Run worldduel16.py after worldresource16.py. At each opening keep the Worldpath Swing probability of every unordered matchup and of no unique reply. Raw retains the original direction. Swing here fits a separate direction model using mirrored participant differences on training replies. Equal assigns half the matchup mass each way. Flip exchanges directions. The known-pair diagnostic alone scores the two actual participants retrospectively. All opening forecasts integrate over all pairs.

Of 385 unique next opposing firearm kills, the killer's side still led in additional firearm kills at two seconds in 327, tied in 52 and trailed in six. The reply killer was killed by opposing gunfire within the remaining window in 38 cases. The initial opening is excluded. One simultaneous reply tick is in the model's residual category but contributes its observed two kills to the net labels.

Retain estimates the probability of keeping the lead given each possible reply. Constant instead uses training prevalence. Trade predicts a return kill on that shooter and mixes the corresponding training retention rates. All three split remaining mass between a tie and reversal using training frequencies. On strict development, Retain improved three-class Brier from .394030 for Swing to .381842. Its advantage over Constant (.384271) was uncertain. Winner Brier .197731 versus .198264 direct, with the paired difference interval crossing zero.

For a separate check against Worldresource, use the predicted signed direction as a bounded estimate of the full all-cause death difference, including multiple deaths. Refit and verify the victim models on the identical 1,041 rounds. Raw reduced MSE from .462046 for pooled Swing victim risks to .424623 (95% series difference interval -.069704 to -.009870), also below the resource-only .449693. The smaller team and map tests agreed in direction with intervals crossing zero. Explicit retention scored .431009. The most useful change was forecasting the opposing pair together. Further cancellation modeling did not improve the raw estimate.

## How long does the next duel forecast help?

Run worldhorizon16.py after worldduel16.py. Score the T side's additional net advantage in all-cause deaths at 2, 5, 10 and 20 seconds, excluding the opening kill. Events stop at round end and short rounds stay in the sample. Check two-second raw error against Worldduel. The lag column records the fixed 128-tick duel window and endpoint specifies the outcome horizon.

Direct fits ridge regression for each horizon. Context uses opening state. Score adds the T minus CT scoreboard margin from the scheduled read, verified to sum across sides to rounds completed. This proxy is not an independent team rating. Rich adds side differences in maximum projected clearance, projected alignment, opening aim and recent events. Plus adds the signed two-second duel forecast less its context expectation estimated in training. Half scales the update by half and Flip reverses the duel direction. Conditional fits on the signed observed reply in training then substitutes its predicted expectation on held-out rounds. Winner regressions average estimated outcomes over the two predicted reply sides and no unique reply. Controls preserve event probability but reverse or equalize direction, or use training prevalence.

Against Score, strict conditional net-death MSE improved from .461253 to .423019 at two seconds, 1.044091 to 1.005674 at five and 1.746513 to 1.698814 at ten. The 20-second interval crossed zero. Adding the Rich controls reduced the evidence for persistence. The five-second difference remained clear (-.031863, paired 95% series interval -.055270 to -.007371), while the ten-second interval included zero (-.063425 to +.001285). These are overlapping development comparisons. Rich winner Brier moved from .199487 to .199098, an uncertain gain and worse than the simpler context-only direct model at .198264. No winner promotion.

## From the opening fight to a bomb plant

Run worldobjective16.py with the Worldcontact inputs and Breachgrid and Pressgrid development caches. All 1,041 openings were preplant. Of 518 eventual plants, two occurred within two seconds. Only replies strictly before a plant are eligible for the forecast of the next unique opposing gun kill in that two-second window.

The three site outcomes are no plant, plant at the focus site, or plant elsewhere. Focus uses the nearer site by current carrier route, falling back to attacker concentration when nobody carries. Site indices use the same map footprints for route and plant labels. They are not universal A and B labels. Clock uses opening context, time and carrier presence with symmetric site probabilities. Focus splits that plant mass using training-fold site frequencies. Route adds proximity of carrier, attackers and defenders at both sites. Motion measures changes from one second before the scheduled read to the opening, a variable interval of one to four seconds. Stale starts a second earlier. Wrong rotates changes among surviving teammates before refitting.

Duel integrates over two-second reply directions. Local adds the candidate players' proximity to each site and whether the candidate victim carried C4. Average 40 pair scenarios plus no reply at scoring. Swap reverses only the candidate site distances. Flip reverses predicted matchup directions and Even splits them equally. The joint winner model integrates all nine combinations of reply side and plant outcome. Independent breaks their association while preserving both marginals. The joint comparisons use the original opening context, while the plant-section winner comparisons also include route features.

Strict three-class Brier fell from .552303 for Focus to .516138 for Route (paired 95% series interval for change -.047733 to -.024848). Route ranked the actual site first for 418 of 518 plants versus 408 for Focus. Motion beat Wrong but barely changed Route. Local scored .515244, an uncertain gain. Joint winner Brier .198269 versus .198264 context and .198373 independent. No winner promotion. These predictions cannot establish that a kill caused a site choice.

## Plant or no-plant finish within a time limit

Run worldconvert16.py using Worldobjective caches. At 15, 30 and 45 seconds after the opening, score five mutually exclusive outcomes. A completed plant takes priority, split between focus and alternate site. Otherwise record a T or CT win by the horizon, or continuing preplant play. Of 1,041 openings at 15 seconds, 124 led to plants, 90 rounds ended without one and 827 continued. The 90 include two CT wins with attackers alive at timeout. Do not equate all no-plant finishes with eliminations.

Fit separate logistic regressions for resolution, plant given resolution, site given plant, and side given a no-plant finish. Use the actual two-second reply only in training. Average scenarios over 40 possible reply pairs plus no unique preplant reply at scoring. Clock uses opening context, time and carrier presence. Route adds site access. Duel adds reply occurrence and direction. Local adds both participants' proximity to the focus site and carrier victim status. Flip and Equal alter direction while keeping the matchup distribution fixed.

Use the predicted no-plant T win mass plus the forecast plant and continuing masses multiplied by their respective conditional T win probabilities. Use shared context-based conditional winner models across paths. A follow-up adjusts direct winner probability by Local minus Equal, with reversed adjustment and Local minus Route controls.

In strict development, Route improved 15-second plant Brier from .101004 to .082411 (paired 95% series interval for change -.025153 to -.012955). Both smaller refits improved. Local barely changed plant prediction. Local improved the 30-second five-class Brier from .513104 to .510001, with wider intervals including zero for teams and maps. Local winner Brier at 15 seconds was .199509 versus .198264 direct. The directional adjustment reached .197784 in strict testing, but worsened both smaller refits. These exploratory comparisons do not support a winner upgrade.

## Does the opening carrier survive?

Run worldguard16.py with Worldobjective and Worldresource inputs. Of 1,041 openings, 846 had a live C4 holder. Ten holders were in a bomb zone and 20 had C4 equipped. Neither flag measures planting progress. Predict death of that specific player strictly before a plant and inside each horizon, even if they later pass C4. The 195 openings with no holder are excluded from this endpoint. Plant and winner scores include every opening. Win is a round label recorded once in the 15-second block.

Route uses access and opening context. State adds carrier HP, gear, zone and equipment flags. Line considers defender rays and aim adjusted by readiness and estimated flash. Threat adds short movement probes. Cover combines threats with teammates' projected angles on those defenders. Maxima across probes may reflect different paths. Wrong rotates the focal player for these features, Peer rotates defender identity for teammate coverage and Reverse negates projected velocities while preserving lateral probes. At 15 seconds Cover worsened plant Brier from .082465 for State to .084714. Winner Brier also failed to improve.

A follow-up shared the Worldresource individual-risk model across live players, with a carrier indicator and clock. All_wrong rotates incoming features among living teammates, preserving base resources and roles. Carrier_only and Others_only restrict training to carriers or noncarriers and omit the indicator. All variants score on held-out carriers. Strict five-second Brier was .090075 for All_swing versus .096967 for Carrier_only (paired 95% series difference interval -.011372 to -.002881), .105879 for All_wrong and .087779 for Others_only. The smaller team split did not resolve an advantage for pooling. Others_only also had lower point estimates than All_swing on both smaller splits. The transfer result is exploratory. Role-specific sample size and inclusion of the carrier flag both change across these fits.

## Transferring risk across sides and checking possession

Run worldtransfer16.py with Worldguard inputs plus Commitgrid and Pressgrid snapshots. Refit player death risk with and without an explicit carrier flag, and separately on attackers without C4, defenders, all noncarriers and holders. Every model is scored on opening holders. Wrong rotates incoming player features within teams before refitting. The endpoint is the opening holder dying before a recorded plant, regardless of possession at death.

At five seconds, strict Brier was .096967 carrier-only, .090075 pooled with the indicator, .088626 pooled without it, .087779 all noncarriers, .089784 other attackers and .085531 defenders. The defender-only result improved on pooled by .003095 (paired 95% series interval .000668 to .005522). Both smaller splits agreed in direction with an inconclusive team interval. Training sample sizes and distributions vary. This is evidence of transfer in these demos, not proof of a universal role advantage.

Lag zero in the tables denotes the next scheduled inventory check, 128 to 319 ticks after the opening. Among 842 continuing preplant rounds with a known holder at opening, 744 retained the same observed holder, 25 had a different holder and 73 had no observed live holder. Nine of the 25 changes occurred in rounds where the first holder was dead at the check. Snapshots cannot identify the exact sequence of possession, intent or an unobserved drop.

Forecast the chance the original holder is no longer observed by combining predicted death with a conditional change model for survivors. The diagnostic conditions on reaching the check still preplant. Pooled Brier .085435 versus .097378 for direct state and .089483 for a direct fit with the same player features. The latter interval includes zero. On all 846 held openings, using five-second defender-trained mortality in a winner regression worsened strict winner Brier from .194640 to .196234. Do not promote.

## Who holds C4 at the next check?

Run worldrecipient16.py with the Worldguard, inventory, Commitgrid, Gapcarrier, Gapc4drop and Forkdrops development caches. Lag zero denotes the next scheduled check, 128 to 319 ticks after the opening. Restrict to 1,037 rounds still preplant at that check. A conditional logit assigns probabilities across all living attackers except the current holder, plus no new observed holder. This is a retrospective diagnostic conditional on continuing play.

Locate the most recent observed holder using opening and earlier inventory poses and the verified pre-drop position when newer. This is a proxy for C4 position. Base uses current possession, availability and age of the last point, horizon, sampled owner identity and proximity to the nearer site. Near adds distance to that point. Move adds approach in the last half second and horizontal facing. Wrong rotates those two features among candidates. Stale uses the preceding half-second change in clipped distances with current facing.

Of 842 held cases, 25 showed another holder. All 25 matched that player's recorded pickup during the interval. Of 195 unheld cases, 46 showed a holder. Among the 181 with a location proxy, all 44 new holders matched recorded pickups. Two further inventory changes had no matching event under the strict drop linkage. Event logs were used only for this audit. The later holder need not be the first person to pick up C4.

Strict unheld recipient Brier fell from .426994 to .375333 with distance. Team and map differences had the same sign and wider intervals spanning zero. Among the 44 pickups with a location proxy, Move ranked 34 recipients first versus 33 for nearest. It did not reliably beat distance alone. On 25 switches, nearest ranked 21 first versus 19 for Move.

A winner model integrates new holder probability, current possession and the recipient's site proximity over candidates. Strict winner Brier .200598 versus .200109 direct. Spreading the same change probability uniformly over eligible players was effectively identical. No winner upgrade.

## Directed replies across preplant fights

Run worldbroad16.py with --split teams, maps and strict separately, then worldrank16.py. Development only. The first opposing gun kill in a five-second observation window sets time zero. A teammate selected by earlier exposure must still be alive. Remove 104 clocks already planted, leaving 5,708 observations in 1,777 rounds across 61 series. Only 1,041 have nine alive and a kill within three seconds of the earlier read. The strict refits exclude both teams, event and map. Team and map refits each score the same smaller 764-round subset. Give rounds equal weight within each evaluation and resample series 2,500 times.

A competing probability model scores every surviving directed opponent pair plus no unique event. At 64 ticks the target is first gun damage strictly before the first opposing gun kill. At 128 and 320 ticks it is first opposing gun kill. Ties across pairs count as no unique event. There are 1,206, 2,003 and 3,275 positives respectively. Staged combines the two-second distribution with a late model trained on windows without an early kill. Early ties also release residual probability at inference. Net scores compare the signed first-event prediction with all deaths including non-gun deaths.

Static already includes current geometry, aim, motion, readiness, equipment and estimated cues. Swing adds short projected lines in both directions using current velocity and lateral probes through map geometry and smoke. Reverse negates velocity while retaining lateral probes. Equal preserves pair mass but splits direction evenly. Strict two-second pair Brier fell from .45732 static and .44935 reverse to .43920. The probability that the next kill targets the original killer improved from .08244 to .07975 Brier. Staging improved five-second signed direction MSE by .00224 but did not reliably improve pair identity or winner Brier.

The winner head integrates predicted side probabilities against a regression trained on realized event direction and round state. Strict two-second winner Brier .14228 versus .14350 direct (difference -.00122, series interval -.00203 to -.00038). Team and map differences were -.00106 and -.00092. Direct sees only side, clock, counts, health, armor, equipment and possession. The strict improvement over static interaction features was only .00010 with an interval spanning zero. Test a direct head with matched interaction inputs before attributing gains to the forecast architecture.

Worldrank asks a separate conditional question. Given a gun trade of the original killer within two seconds and multiple living candidates, rank the teammate using reciprocal projected sight weighted by aim plus a small proximity term. Include trades after intervening kills. Raw first-place counts were 580/758 projected, 548 current sight, 498 nearest, 573 reverse and 164 with projected scores rotated among live teammates. Round-weighted accuracy rose 10.55 percentage points over nearest (95% series interval 8.06 to 13.29) and 4.19 over current sight (1.42 to 7.15). Reverse was inconclusive. This descriptive test conditions on an observed trade and cannot estimate false alarms or identify a causal reaction.

## Matching the direct head's inputs

Run worldmatched16.py after worldbroad16.py on development. Give the winner model the side-specific mean and maximum of every live directed pair feature alongside round state. Compare this direct regression to the same regression fitted with realized two-second direction and evaluated by averaging over forecast directions. The equal control preserves forecast event mass and assigns either side half. The direct model sees pooled summaries and cannot access individual pair structure. The stronger penalty (200 versus 30) applies to the whole winner head, including the state features. The script checks that state-only baselines and forecast scores reproduce worldbroad16 on each split.

Strict winner Brier fell from .14459 to .14359 with forecast direction added to pooled inputs (paired series difference -.00100, 95% interval -.00177 to -.00022). Equal direction scored .14502. The team and map differences were -.00030 and -.00003 with both intervals spanning zero. Higher regularization worsened both pooled models. Simple state plus forecast still scored best at .14228 among these variants, but its comparison with pooled direct spans zero. This supports further testing of compact tactical forecasts. It does not establish a general winner improvement or the effect of a particular player's decision.

## Forecasting multiple gun deaths

Run worldmany16.py on development. Among the same 5,708 preplant observations, 432 have multiple opposing gun deaths in the next 128 ticks. There are 2,514 such deaths and no repeated gun victim within a window. Of 815 gun deaths of the original killer, only 718 were the unique first opposing gun death. The trade definition includes intervening kills and tied replies, excludes the original tick, and says nothing about intent.

For each live victim, fit a competing model over all live opponents and no gun death. Divide round-balanced window weight among victims. Compare with the first-only model on identical splits. Score summed per-player death Brier, trade Brier, trader plus no-trade Brier and all-cause net death squared error. Integrate signed gun death counts into the winner head by assuming independent victim outcomes. This permits implausible joint outcomes and does not model who dies first. Rotating attacker probabilities among living teammates holds victim totals fixed. Strict trader plus no-trade Brier rises from .19947 to .26553 under rotation.

Strict summed death Brier improved from .34698 to .34124 (series interval for difference -.01029 to -.00116). Projected movement improved trade Brier over the static per-victim model from .09601 to .09232. First-only scored .09076. Net error worsened in both smaller team and map tests. Winner Brier .14255 versus .14228 first-only, difference interval -.00016 to .00071. Keep first-only for the winner comparison.

After inspecting these results, a 50/50 average of the two models' probabilities reduced strict summed death Brier to .33855 (difference from first-only -.00843, series interval -.01113 to -.00572). Trade and net gains were inconclusive. The averaged winner scored .14236. All results are exploratory.

## Two consecutive gun kills

Run worldchain16.py on the same development windows as worldmany16. The original kill sets time zero. Among 432 windows with multiple opposing gun deaths in the next two seconds, 427 have a unique first and second kill. In 155 the second death is the shooter from the first. These replies differ from the trade endpoint, which tracks whether the original time-zero killer dies anywhere in the window.

Train a second competing model using observed first pairs in training only. At scoring, sum over every predicted first pair and remove its victim from both roles. A null outcome represents no unique next gun kill. Mask uses the remaining time-zero pair features. Chain adds flags for a repeat shooter, retaliation and same-side continuation. Both models assume the original features persist and integrate over the two-second window without an explicit first-kill time. Neither simulates intervening non-gun deaths. Tied steps terminate the sequence. Death and trade metrics still include unordered and later gun deaths. The winner regression averages over the predicted distribution of net gun kills from -2 through +2. Tests check total probability, per-victim bounds and expected net counts.

Across 61 strict development series the chain reduced summed death Brier from .34698 first-only to .33307 and net casualty MSE from .43273 to .42569. Both also improved over the prior blend, by .00548 and .00642 respectively. Both gains over first-only held in the smaller team and map tests. Trade Brier fell from .09076 to .08937 (paired series difference interval -.00247 to -.00023). Winner Brier moved from .142279 to .142150 with an interval spanning zero (-.000291 to +.000027 for the difference).

The simpler mask scored .33292 on deaths and .42544 on net. Explicit repeat and retaliation flags worsened second-pair Brier from .14861 to .14900. There is evidence for modeling a second event but no clear gain from these role flags. Next split the first event by time to estimate how much opportunity remains for another.

## Does predicted timing improve the second kill?

Run worldclockgate16.py on development. Of 2,003 unique first opposing gun kills following the reference kill, 1,120 arrived within one second and 883 in the next second. A second unique gun kill before the original two-second deadline followed 333 early cases (29.7%) and 94 late cases (10.6%). Earlier events leave more observation time, so these rates cannot establish a behavioral effect.

Fit a conditional early probability on observed first pairs in training. At test time assign that probability to every candidate first pair from time-zero inputs. Multiply each pair's two-second probability by its predicted early fraction. For the next kill, mask out the dead player and normalize early and late continuation distributions separately before mixing. The early indicator shifts the continuation intercept. Flat uses the training fold's weighted early fraction, reverse complements the predicted fraction and mask removes timing entirely. The conditional diagnostic selects the true first pair for evaluation only. All operational scores average over forecast pairs plus no event.

Strict conditional timing Brier improved from .24646 flat to .16125. Across all 5,708 windows the early event Brier improved from .11216 to .10052 against flat. A direct one-second competitor scored .09968. The difference of +.00084 had a paired series interval of -.00007 to +.00173. Direct also scored slightly better on team and map splits.

Against mask, strict second-pair Brier went from .14861 to .14850 and winner Brier from .142170 to .142172. Both intervals span zero. At the 50% trade threshold, timing caught 299 of 815 trades with 162 false alarms versus 302 with 162 for mask. Keep mask as the benchmark. Next test who changes aim after the reference kill with only the first quarter-second observed, then forecast the remaining window from the same updated clock for both models.

## Quarter-second updates for every player

Run worldticks16.py to build a temporary RAM cache from 83 development demos and worldturngate16.py for GPU refits. Roster order is fixed by side and Steam ID at round start. Time-zero positions, angles and health matched the original inputs. For all 5,812 windows an additional check matched +16 tick poses for the original killer and preselected teammate against the earlier independent extraction.

Start the forecast 16 ticks after the reference kill and stop at tick 128. Keep preplant windows with unchanged living roster through tick 16. This excludes fast deaths and incomplete frames. Of 5,440 remaining windows, 1,741 have a unique first opposing gun kill in the remaining 1.75 seconds and 695 have a gun trade of the reference killer. Trade scores use probability that the first kill is a trade as a proxy for any trade. Subsequent trades are positives too.

Every model uses the reference pair features plus updated health, armor, ammunition availability, reload, duck and flash fields. Move adds displacement and alignment with updated positions using frozen view angles. Turn adds current aim in both directions. Wrong rotates the angular changes among live teammates on each side before applying them to the original angles. Shooter and target each add only one direction. Aim here measures alignment to the torso in spectator coordinates. The test does not refresh visibility rays or prove perception or intent. Winner forecasts integrate predicted kill direction with updated team health and original round state.

Strict pair Brier .40928 versus .42101 for Move and .42116 for Wrong. Shooter alone scored .41028 and Target alone .42123. The potential attacker's view update carries most of the improvement. Trade Brier .08244 versus .08518 for Move. Strict winner Brier .141595 versus .141909 (paired series difference interval -.000632 to +.000008). Smaller team and map refits improved winner Brier by .000423 and .000367 with intervals below zero. They share observations. The changed clock and eligibility prevent comparison to full two-second scores.

## Aim beyond angular extrapolation

Run worldinertia16.py after worldticks16.py on development. Three additional windows lacked the required history, leaving 5,437 windows with the same surviving players through tick 16. Inertia adds candidate attacker alignment to the current torso using three estimates of view direction. These are the turn from -8 to 0 projected through tick 16, the actual view at tick 8 and the turn from 0 to 8 continued through tick 16. Update adds actual alignment at tick 16. Damage adds directed gun-hit indicators and summed damage for both directions from ticks 1 through 16 to Inertia. Full combines Update and Damage. Wrong replaces the final deviation from extrapolation with a live teammate's deviation. All models see updated health, movement and equipment status. Score events at ticks 17 through 128.

Strict next-pair Brier .40992 Full versus .41607 Damage (series interval for the difference -.00907 to -.00330) and .41591 Wrong. Team and map refits improved by .00609 and .00595 versus Damage. In 5,112 windows without a new opposing gun hit, strict pair Brier fell from .40676 to .40026. The 325 windows with damage were inconclusive. No reliable benefit from adding directed damage to Update. These tests identify information beyond constant angular velocity, without identifying intent or the stimulus for a turn.

Strict winner Brier .14144 Full versus .14171 Damage (difference interval -.00060 to +.00005). Update alone scored .14133 versus .14161 Inertia, also inconclusive. No winner upgrade. At 50% risk Full flagged 317 fights, with 218 trades expected and 209 observed out of 695 total. Median warning on true alerts was .39 seconds.

## Refreshed sightlines and quarter-second turns

Run worldrays16.py after worldticks16.py. Recompute static map rays at 0, 8 and 16 ticks for surviving opponents. A line can reach the head or torso. Smoke uses active centers and a fixed torso-ray ellipsoid test with no holes, expansion or fading. Zero-tick estimates matched the earlier cache. The dry model adds updated geometric lines and a flash readiness proxy to the previous full baseline. Screen replaces the new line features with smoke-filtered lines. Both keep time-zero smoke features. Frozen removes the latest attacker alignment from Screen but retains extrapolation and damage. These are demo estimates, without a player awareness label.

Across 5,437 development windows the strict next-pair Brier scores were .40992 baseline, .40215 dry and .40413 screen. Screen improved over baseline in team and map refits too. Filtering the updated geometry by estimated smoke worsened strict pair Brier by .00198 (paired series interval +.00052 to +.00349). Smaller team and map intervals spanned zero. Strict winner scores .14144 baseline, .14147 dry and .14149 screen show no improvement.

At tick 16, 976 directed pairs had a clear estimated line after starting blocked, 1,386 were clear at both endpoints and 133,610 were blocked. These groups accounted for 232, 372 and 1,137 subsequent first kills respectively. The last group includes 1,820 pairs with geometry open but smoke estimated, of which 161 got the first kill. The line can change again before a kill. The CSV reports summed edge error within each group per window, excluding the no-event term. Smoke overlaps blocked.

Compared with Frozen, actual alignment reduced strict edge error on lines clear at both endpoints (-.00181) and currently blocked (-.00253). Newly clear lines showed no reliable gain (+.00068, interval -.00015 to +.00159). This does not support interpreting the aggregate aim gain as a reaction to a newly visible enemy.

## Smoke depth and fresh emissions

Run worlddepth16.py on 5,437 development windows after worldticks16.py. Retain updated geometry and flash from Dry. Binary adds a torso smoke indicator plus its interaction with the current geometric line. Aim adds alignment by line interactions for both directions and reciprocal alignment. Soft adds continuous depth to Aim. Compute the longest segment inside any one fixed smoke ellipsoid in units of its diameter. Take the lower depth of the head and torso paths and interact it with geometry and alignment. This proxy ignores actual smoke motion, holes and overlapping volumes. The torso intersection test matched the original indicator.

Strict pair Brier .40215 Dry, .40257 Binary, .40183 Aim and .40217 Soft. Adding continuous smoke depth to Aim had a difference of +.00034 (series interval -.00003 to +.00076). Neither treatment improved the winner forecast. This is a test of incremental smoke proxies, since all models already include time-zero smoke. Keep Dry as the benchmark.

Run worldemission16.py separately on the 5,332 windows with demo-level sound availability. During ticks 1 through 16 there was at least one recorded gun discharge in 4,506 windows and a step in 3,774. Gun adds binary firing flags for the candidate shooter and victim. Both adds step flags. Wrong rotates both kinds of flags among living teammates. All variants see updated geometry, aim, movement, damage and health. Events are spectator observations and do not identify listeners. Score only ticks 17 through 128.

Across 59 strict development series pair Brier .40451 Both versus .40434 Dry, .40462 Gun and .40520 Wrong. None of those comparisons excluded zero. The smaller team refit favored Both over Dry by .00056 and the map comparison spanned zero. Trade Brier worsened by .00019 versus Dry, and winner Brier .14268 versus .14270 was inconclusive. No reason to add binary emissions to this model. Next test the time and bearing of a sound relative to the listener's prior view, especially before geometric contact.

## Predicting turns from demo sound sources

Run worldbearing16.py after worldticks16.py. At tick 8 after a reference kill, predict left, right or under 10 degrees of net yaw change through tick 32. Positive yaw is left. Among 37,832 player observations in 1,735 rounds and 59 development series, 11,806 turned at least 10 degrees. This conditions on the player surviving with a pose at tick 32. The living roster must be unchanged through tick 8. Only the first two ray snapshots are used. Opponent lines can open during the later interval. Each round contributes equal total weight.

Base uses player status and movement, current enemy geometry, earlier emissions at ticks -7 through 0 and own fresh emissions. Bearing is measured to each source's tick 8 position with exponential distance weighting, not an acoustic propagation estimate. Both adds opposing gun and step bearings from ticks 1–8. Wrong cycles these flags among living teammates of the emitter. Swap replaces the focal player's movement history with a live teammate's. Strict three-class Brier .42155 Both versus .42146 Base, .42108 Wrong and .45202 Swap. In 3,090 observations without a clear opposing line at either endpoint and a recorded opponent step within 1,200 units, Both scored .49108 versus .49030 Base. No reliable gain from enemy bearings.

Following the wrong-emitter result, test team activity separately. Count adds numbers of distinct live emitters on each side excluding self. Geo adds friendly positions and prior friendly emission bearings. Actual adds current friendly shot and step bearings. Placebo rotates flags among other live teammates, preserving counts. Strict Brier .41966 Actual versus .41987 Geo (series difference interval -.000390 to -.000028) and .41997 Placebo. The smaller map interval against Geo crossed zero. Neither channel proved independently necessary. Signed direction error was inconclusive. The weak incremental association may reflect shared tactics. It does not establish hearing, a turn toward a particular source or a winner gain.

## Shared targets and ordered replies with updated poses

Run worldsupportgate16.py and worldresponsegate16.py after worldticks16.py. Use the same 5,332 preplant development windows with sound coverage. Forecast at tick 16 through tick 128 after the reference kill. Context adds live ally counts, proximity to the target and counts of teammates firing or stepping to Dry on each side. Lines adds teammates with static geometry and low estimated flash plus their alignment. Cover adds their closing movement and shot-weighted alignment. Wrong cycles the opposing target for these added features while preserving the allies. Single remaining targets cannot be rotated. Victim error sums over attackers before scoring, separating target prediction from competition for the kill.

Strict first-pair Brier worsened from .40386 Context to .40497 Cover (paired series difference +.00110, interval +.00028 to +.00197). Both smaller refits worsened too. Context did not reliably beat Dry. Explicit coverage did not improve the winner or victim estimates. Avoid interpreting coverage as coordinated intent.

Keep Context fixed for the first pair. Mask integrates a second opposing gun kill over all possible first pairs, excluding the hypothetical dead player. Roles identifies repeat, retaliatory and same-side kills. Response additionally uses proximity to the first victim, current alignment and geometric access for repeat and retaliatory edges. Only training uses observed first pairs. Among 343 ordered second kills, 132 killed the shooter of the preceding kill. First assigns zero probability to second events by design. Score net and individual gun deaths using all opposing gun kills including later events. The winner regression integrates the predicted signed count of up to two ordered kills.

Across 59 strict series Mask reduced summed death Brier .31452 to .30198, net gun casualty MSE .38513 to .37735 and trade Brier .08152 to .07972. Winner Brier .142700 to .142457 (paired difference -.000243, interval -.000429 to -.000066). Smaller map and team differences were -.000229 and -.000193, with the team interval crossing zero. Net error improved across both smaller refits. Response did not reliably improve on Mask. The first-only trade and winner scores reproduced Context on all splits. Development comparisons are exploratory and share data.

## Which part of the second kill predicts the winner?

Run worldpricegate16.py on the 5,332 development windows from worldresponsegate16.py. First-only and Mask winner scores reproduced on all three splits. Hold the first-pair distribution and two-kill winner regression fixed. Stop ends every path after one kill. Flat preserves the probability of another kill for every first pair but divides it evenly between sides. Prior uses the training fold's round-weighted fraction of same-side second kills. These are probability controls, not simulated player actions.

Strict winner Brier .142457 Mask versus .142662 Stop, .142675 Flat and .142684 Prior. Mask minus Flat was -.000218 (95% paired series interval -.000395 to -.000040). Flat minus Stop spanned zero. Smaller team and map comparisons with Flat both favored Mask with intervals crossing zero. The predicted side of the next kill carries information beyond the chance of another kill.

Among 343 ordered sequences, 66 had a repeat shooter, 87 another same-side shooter, 132 a trade of the first shooter and 58 another opposing kill. For each named ablation, move that category's probability into stopping after one kill. Removing trades raised strict winner Brier to .142685. Removing repeats scored .142378 with the difference interval spanning zero. This sensitivity depends on category frequency and can only show how the prediction uses those paths.

A second winner regression permits separate signed offsets for these four categories. Role scored .142416. Keeping predicted side mass fixed and substituting training-fold proportions within each side scored .142418. The interval on the difference was -.000047 to +.000036. No reliable gain from knowing whether the reversal killed the original shooter once the two sides were known.

On the same sample, a direct round-state regression scored .143909. Adding means and maxima of live pair features by side scored .146340. Integrating the two-kill forecast with those pooled features reduced that to .144664. The direct head compresses individual relationships and does not rule out a stronger direct architecture. Development only.

## Resources of forecast victims

Run worldsurvivorgate16.py on the preceding 5,332 development windows. Sum ordered paths by victim identities and integrate the winner regression over zero, one or two casualties. The count-only head reproduced Mask on all splits. Each additional resource is measured relative to the living side average. Health, armor, equipment value and positive ammunition without reload come from tick 16. Active sniper and C4 inventory come from the reference tick, so these two flags can be stale. No subsequent inventory enters the model. Controls assign each victim the side mean or cycle resources among living teammates without changing casualty sides or counts.

Strict winner Brier .142457 for counts, .142365 with health and armor, .142596 with gear and weapon flags, .142506 with C4 and .142532 with all resources. The full difference interval was -.000150 to +.000301. Smaller team and map estimates favored the full variant with intervals spanning zero. The expanded team totals baseline also showed no reliable benefit from casualty identity. Keep counts for winner forecasts.

A separate endpoint asks whether the reference C4 holder is killed by an opposing gun during ticks 17–128, including deaths beyond the two modeled steps. Among 3,928 windows with a known holder, strict Brier was .05814 versus .07076 for distributing predicted T casualties uniformly over living T players (difference interval -.01642 to -.00916). Team and map refits agreed in direction. First-only scored .06079 and rotating the holder to another living teammate scored .09350. The actual holder at death and the location or recovery of a dropped bomb are separate questions.

## What happened after the reference carrier died?

Run worldpickupgate16.py with the development caches from forkdrops16 and crocoiteeuclasegaledrop16. The script reproduces the previous reference-holder death scores and joins item events by demo, round, player and exact tick. The raw tick-only cache includes the round-ending tick, which the player-linked cache excludes.

Of 273 reference holder deaths, 218 matched the same player's drop on the death tick before round end. Another 51 occurred at round end with a raw drop on that tick. Four had a plant by the death tick. No earlier linked drop by the reference player appeared between the reference and death. No linked death drop had a same-tick pickup. Among 218 matched drops, 25 had a pickup by a different player within two seconds (median 30 ticks) and 48 within five. Raw pickup timestamps agreed on the two-second endpoint. Of the 193 without a quick pickup, 13 had at most two seconds before round end. Treat these as no recorded quick recovery before round end, not evidence of a failed attempt.

Forecast from reference +16 using earlier poses only. Conditional on a matched drop, teammate proximity to the holder improved two-second pickup Brier from .11147 to .10588 relative to clock and player counts (95% paired series interval for the difference -.00943 to -.00190). Both smaller refits agreed. Reference distance to the nearest site did not reliably add information. Only 25 quick pickups support this analysis.

Across all 3,928 held windows, forecast a pre-end death drop with no quick pickup. Multiply forecast holder death risk by the conditional probability of a matched drop and the conditional probability of no recovery. Adding the middle stage after auditing terminal cases reduced Brier from .05146 to .04836 (interval for difference -.00420 to -.00200). With this stage in place, proximity did not reliably outperform counts on the full endpoint. The extra stage was exploratory. No winner claim.

## Relative team size and the last player

Run worldlastgate16.py on 5,332 development windows. Group predicted paths by T and CT casualties separately. Unlike signed net casualties alone, this distinguishes no event from a trade. Zero probability is required for infeasible casualties. Mask reproduced previous winner scores. State adds last-player indicators and the current T minus CT count divided by the square root of total players alive to the direct state regression. State_net adds forecast net casualties. Curve also uses the change in that scaled advantage and a learned last-player-loss term on every forecast path. The count of zero is a proxy based on up to two unique opposing gun kills. Non-gun deaths, later kills and ties limit coverage.

Among these paths, 128 observations exhausted the Ts and 29 the CTs. All 157 observed losers corresponded to the exhausted side, but three cases had a plant by the last modeled death and one death preceded round end. Never assume a T elimination guarantees defeat after a plant. Hard sets the exhausted side's path value to zero as a sensitivity test only.

At the prior penalty of 30, strict winner Brier was .141272 Curve, .142457 Mask and .142950 State. The paired series interval for Curve minus Mask was -.00170 to -.00066. Team and map improvements were .00133 and .00149 on their smaller shared subset. The largest gain came with at most two players remaining on either side (.07084 to .06774). With both sides above two, the difference interval crossed zero. Curve also improved on refitting to only the first event (.141539) and on truncating the same head after that event (.141502).

Most of the gain came from representing current player counts better. State_net scored .141412, statistically close to Curve. A duplicate linear count contrast alone improved Mask to .141856 by changing effective regularization. A log count ratio reached .141453. In an exploratory penalty sweep Curve beat Mask at matched penalties 5, 10 and 60. The lowest strict Curve score was .141010 at 10 versus .141819 Mask at 10. The interval versus Curve at 30 spanned zero. No independent confirmation or model selection on validation.

## Local numbers around players and bombsites

Run worldlocalgate16.py after worldticks16.py. Reproduce Curve at penalty 30 on 5,332 development observations. Collapse two-kill paths into 56 possible victim sets, including no death. For each set remove projected casualties and recompute spatial summaries, holding survivors at the tick 16 positions. Training uses realized ordered victims only to estimate the conditional winner head. At inference average over predicted sets. No future site or plant label enters the features.

Route measures isolation, nearby opponents and pressure relative to support using directed map navigation distances into each player's position, exponentially weighted at 550 units. Both endpoints must be within 180 units of a node and the route finite. Coverage was 98.64% of live ordered player pairs. The rest use straight-line distance. Wrong permutes living identities within teams so initial spatial summaries remain unchanged but the predicted casualties remove different positions. Route worsened strict Brier in 3v3 or larger windows from .17235 to .17312. Straight-line change alone showed a small improvement overall. These distances do not measure actual travel time.

After that result, Site instead measures both teams' access to each bombsite at an 850-unit distance scale. Include peak T presence, minimum CT presence, maximum proximity of the reference carrier, best local advantage and advantage weighted toward sites with T presence and the carrier. The carrier flag is from tick zero. A forecast death removes its contribution without simulating a pickup. Opposite swaps the CT site labels. Site_only retains current spatial features with the ordinary Curve casualty forecast. Direct_site uses current site and round features without a casualty forecast.

Strict Site winner Brier .13756 versus .14127 Curve (paired series difference -.00371, 95% interval -.00555 to -.00188). In 3,384 windows with both teams at three or more, .16828 versus .17235. Team and map refits improved overall by .00238 and .00243, with both smaller intervals spanning zero. Site beat Direct_site .13950 and Opposite .13828 on the strict comparison. Adding straight-line changes scored .13741, inconclusive versus Site. Site_only scored .13781 and first-event-only .13780. Most of the spatial improvement comes from current bombsite access. The incremental effect of updating access after predicted deaths is uncertain. These sequential development tests are exploratory.

## Forecasting a plant at either site or no plant

Run worldrotategate16.py after worldticks16.py. Keep all 5,332 development windows and the +16 clock. Of 2,360 eventual plants, 79 happened inside the modeled combat horizon. Use the map-specific navigation footprint ordering and mask nonplants before reading site labels. There is no assumption that every forecast casualty precedes the plant.

Static predicts a three-class distribution from present round state, both teams' access to each site and the reference C4 holder's current position. Move adds changes in navigation distance over the preceding .75 and 2.25 seconds, with wrong-teammate and opposite-site controls. Strict site Brier worsened from .40106 to .40279. These distance changes are imperfect proxies for rotations.

Counts models plant probabilities conditional on forecast casualties by side. Joint additionally removes the forecast victims from site access summaries. During training use the realized casualty set. At inference integrate all 56 possible sets from the two-kill model. Rotated keeps path probabilities and side counts fixed while replacing each projected victim with a live teammate for site calculations. No later player positions, inventory or plant labels enter predictors.

Strict three-class Brier .39213 Joint versus .40106 Static, .39838 Counts and .39690 Rotated. The 95% series interval for Joint minus Rotated was -.00682 to -.00267. Both smaller team and map comparisons also favored Joint over Static and Rotated with intervals below zero. Binary plant Brier fell from .18078 Static to .17705 Joint. This supports modeling which players may die when predicting the objective. It cannot establish that their deaths caused the choice of site.

For the winner, fit an additional planted indicator and integrate the modeled probability of any plant. Joint scored .13763 versus .13756 for the prior Site model. The winner head does not distinguish actual sites or postplant geometry. Keep Site for winner forecasts.

## One site call per round and branch-specific winner estimates

Run worldsitevalue16.py. It evaluates the same out-of-fold plant and casualty distributions via an optional callback in worldrotategate16.py. Both original CSV outputs reproduced byte for byte. Keep the earliest threshold crossing by tick and break ties by development row. Count each series/demo/round once per threshold. The denominator includes rounds with no call but excludes rounds without a qualifying preplant observation.

The winner head retains a no-plant branch. Local adds casualty-adjusted T and CT access, holder proximity and nearest-player advantage at each candidate site. Relative uses the local numerical advantage minus the opposite site's advantage. Pooled uses symmetric site summaries. At inference integrate over the forecast victim sets and the three plant outcomes. Swapped and uniform controls keep total plant probability fixed. Actual plant and casualty labels enter only training and scoring.

At the first eligible observation in 1,729 rounds, Relative reduced strict winner Brier from .18503 Site to .18307 (paired series difference interval -.00304 to -.00080). On the 3,603 later observations it scored .11448 versus .11393. The first observation is not necessarily the opening kill. Uniform site assignment gave .18311 for the first-observation Relative head. The precise site attribution did not reliably help. Across all observations Local scored .13775 and performed worse than its uniform-site control at .13699.

A follow-up rule uses Relative only on the first qualifying observation, then Site. Strict Brier .13711 versus .13756 Site (interval -.00093 to +.00003). Smaller team and map refits favored the rule, but the rule was chosen after seeing the split by observation order. Keep the existing winner benchmark. These comparisons do not isolate a causal effect of committing to one site.

## Competing no-plant endings

Run studies/chimera16/worldendgate16.py with the worldrotategate16 development inputs. At 250 ms after eligible preplant kills, score A, B and no plant. Split models no plant as T elimination, CT elimination or neither. The last group matched a 115-second clock proxy on all eligible examples. This is an inferred timeout, without engine reason codes. Final victims and clock are labels only. Training conditions on observed casualties and inference integrates over predicted casualty sets. A placebo randomly assigns the no-plant subgroups once per round with the same feature capacity.

On 5,332 observations from 1,729 rounds in 59 series with teams, event and map held out, three-class Brier fell from .39213 to .37968 (paired 95% series bootstrap difference -.01699 to -.00849). Placebo scored .39067 at the same penalty of 30 as Split, versus 32 for the original baseline. Binary plant Brier fell from .17705 to .17040. Smaller team and map refits improved by .01242 and .01184 respectively. These refits share data. Reducing the penalty to 10 gave .37482 but needs a matched baseline sweep. Intervals condition on fitted development predictions.

Recombining CT elimination probability and conditional T wins after plants worsened winner Brier to .13892 versus .13756 Site (difference interval +.00026 to +.00253). Substituting the new plant probability in the generic plant model gave .13768. Retain Site for winner comparisons. Validation and confirmation remain closed.

## Matching regularization and testing carrier exposure

The pooled model reproduced the original conditional site probabilities at penalty 32. With both fits at penalty 10, strict development site Brier was .38822 pooled, .38790 random subgroups and .37482 with real endings (paired series difference against pooled -.01340, 95% interval -.01854 to -.00884). The improvement persisted at 30 and 60, and at 10 on smaller team and map refits (-.01424 and -.01381). Penalty selection remains exploratory.

The carrier test adds earlier live C4 inventory availability and counts of estimated incoming lines, lines covered by another T against that same CT and lines without reciprocal access. Rays at +16 ticks account for geometry, estimated smoke and flash. They omit aim direction and do not establish perception or trade feasibility. The peer control rotates the carrier indicator among live Ts only for these added features. Solo carriers stay fixed.

Adding exposure to the penalty 10 site logits gave .37531 versus .37482 without and .37562 with peer assignment. Neither difference resolved. Adding the same features to Site winner regression gave .13782 versus .13756 (paired difference +.00026, interval +.00002 to +.00051) and .13784 for peer. Keep the existing winner benchmark. All previously recorded aggregate rows reproduced exactly.

## Projected sightlines and the next kill

In worldproject16.py, extrapolate each player's last 250 ms of displacement another 250 ms, capped at 70 units. Cast eye-to-eye and eye-to-body rays at those positions with current crouch. This ignores collision along the path, smoke in the projected ray, and future turns. Add both directions of projected access, newly opened access, and current aim alignment gated by projected access and estimated flash readiness to the existing Context race. Peer rotates displacement among live teammates. Future positions at tick 32 enter only the separate geometry diagnostic.

In 5,332 development windows from 1,729 rounds and 59 series, the strict directed next gun kill Brier fell from .403864 to .400694 (paired 95% series interval for change -.005298 to -.000777). Peer scored .404168. Smaller team and map refits favored Forward over Context but both intervals crossed zero. Adding the projected aim of allies against the same enemy gave .401089, without clear benefit.

To identify the source, factor each held-out prediction into probability of a unique first kill within the remaining 1.75 seconds, conditional unordered pair share, and conditional direction. Substitute one factor at a time from Forward into Context. Replacing event probability alone recovered .002513 of the .003169 improvement (interval for change -.003871 to -.001039), with improvements of .003534 and .003081 on smaller team and map refits. Pair share alone gained .000881 with uncertainty spanning zero. Direction alone gained .000256 (interval for change -.000492 to -.000030). These effects need not add. The largest reproducible gain is anticipating whether a kill occurs. The simple single-kill winner head stayed flat at .142705 versus .142700. No change to Site. Validation and confirmation remain closed.

## Projecting both kills

worldprojectchain16.py reuses the Site winner head and pooled plant model with their original casualty conditioning. Estimate the next unique directed gun kill and a second kill among surviving actors within the same 1.75 seconds. Both stages use information available at +16 ticks. Predictions integrate over possible first edges. One and One Forward force the second rate to zero at inference using the same fitted heads, so they measure truncation cost. Role adds indicators for the same shooter, killing the first shooter, and same-side kills.

Strict development results over 5,332 windows in 59 series and 1,729 rounds follow. Survival loss sums ten squared errors for victim membership among the first two kills. Forward reduced this from .294095 to .292231 (paired series 95% difference interval -.003305 to -.000330). Swapped movements scored .293745. Team and map refit differences versus baseline were -.003029 and -.002552. Using projections only on the first edge scored .292189. No resolved benefit from projecting the second edge too. Strict second directed kill Brier was .132919 versus .133030 baseline and .132626 swapped. Role did not improve this.

Allowing a second kill with Forward reduced winner Brier from .137875 to .137592 (difference interval -.000520 to -.000052). The existing two-kill Site benchmark remains .137560. Forward versus Site interval -.000126 to +.000191. Pooled plant site Brier .392113 versus .392133. Retain Site and the separate competing-endings plant model. Baseline probabilities and winner scores were checked against the parent fit. First-edge scores matched the prior study exactly. Validation and independent confirmation remain closed.

## First-kill timing and remaining trade opportunities

At tick 16, Clock predicts whether a candidate first directed gun kill by tick 128 would occur by tick 48. It trains on observed first edges. For inference, multiply each edge probability by its conditional early probability and sum. The second race has an early/late indicator during training. Integrate both possible continuations including their stop probabilities at inference. The indicator shifts the chance of continuation but cannot change relative odds among possible second kills within a given first edge.

On 1,713 strict development windows with an observed unique first kill, conditional timing Brier was .12097 versus .22310 for training-fold frequency. This diagnostic supplies the pair. Across all 5,332 windows with no supplied pair, early event Brier was .06044 versus .08007 using constant timing on the same long-horizon race. A direct half-second race trained on identical edge features scored .05948 (Clock minus direct paired series interval -.00035 to +.00218). Early directed pair Brier was .14723 versus .14525 direct. Neither comparison separated on smaller team or map refits.

Clock gave .07909 trade Brier versus .07908 Forward and .13758 winner Brier versus .13756 Site. A direct winner regression with current context and fixed site access scored .13950. It omits combat edge features and is a state-only reference. These separately fitted heads share no learned parameters, so detached auxiliary training cannot affect the direct regression. Keep Site. Previous aggregate rows reproduced exactly. Development only.

## Who answers the next kill?

Respond adds second-kill roles and, for each possible answer to the first shooter, distance to the first victim, aim toward the shooter, flash-adjusted current access and projected access weighted by aim. These use spectator geometry without smoke correction. The early/late indicator can change each candidate's odds. Swap rotates just the four extra features among surviving teammates eligible to answer that same hypothetical kill, then refits. The ordinary edge features remain assigned correctly.

Retrospective diagnostic only. Supply the observed first kill and condition on its shooter dying to the second unique opposing gun kill. Normalize the predicted joint probabilities across possible responders. Of 132 such replies in strict development, 128 had at least two candidates (125 rounds, 44 series). Respond ranked the correct teammate first 104 times versus 103 for Clock, 102 for Swap and 43.5 expected uniformly. Round-weighted identity Brier was .27747 versus .29397 Clock (paired series interval for difference -.03115 to -.00087) and .30347 Swap (-.04221 to -.00737). Both smaller refits favored Respond but intervals crossed zero. Reversing timing scored .27251 and constant timing .27772. The conditional result does not establish that timing helped.

Without supplying the first kill or the existence of a reply, responder-or-none Brier over 5,332 reads was .05338 versus .05305 Clock and .05336 Swap. Winner Brier was .137558 versus .137557 Swap. Keep the existing benchmark. The useful next comparison is a separate probability of a reply and a normalized distribution over eligible responders. All earlier aggregate rows reproduced exactly. Development only.

## Separating reply probability and shooter identity

Keep the Clock odds of a reply to each possible first kill and allocate them among eligible shooters in proportion to Respond odds. Strict responder-or-none Brier improved from .053054 to .053006 (paired 95% series difference interval -.000099 to -.000005). Uniform allocation scored .053893. Rotating only the extra responder features scored .053067, with the difference interval reaching +.000001. Smaller team and map refits favored the targeted allocation but could not distinguish it from Clock. A separate binary reply fit using candidate counts, proximity and access summaries plus first-edge features worsened reply Brier from .02557 to .02629.

There is a structural limit. Every possible answer to a fixed kill takes down the same shooter. Holding reply probability fixed and redistributing who answers leaves the victim set distribution unchanged. Tests verified identical survival, plant and winner losses to numerical tolerance for targeted, rotated and uniform assignments under the casualty-based head.

worldlastactor16.py tests an alternative head on the baseline Site race. For each possible sequence it includes the last shooter's side, current health, armor, earlier carrier marker, nearest-site access and flash readiness. Training uses observed paths and inference sums over predicted paths with up to two ordered gun kills. A control rotates the final shooter to a live teammate at inference excluding the first victim on two-kill paths. Strict winner Brier was .137684 versus .137560 Site, .137601 side alone and .137696 rotated. No clear gain on strict or smaller refits. These features describe the actor before the sequence and do not capture the resulting position or damage. Keep Site. Development only.

## Surviving damage and changing site access

worldsurvivor16.py scores every live player at tick 16. Positive labels require positive observed health at tick 32 and either health loss, a reduction of at least 20 units in estimated route distance to the nearest site, or an increase of at least 20 units. These are three separate outcomes. Dead and unavailable future slots are negative. No selection on future survival. Route changes can reflect navigation cell boundaries. The horizon is 250 ms.

Own includes projected movement, equipment, observed health change, own demo gunfire and footstep events. Full adds maxima over opponents for aim alignment, geometry, flash readiness, proximity and aim weighted by recent emissions. These are spectator features without smoke correction. Silent removes only the two opponent emission interactions. Shooter and Target refit with alignment reassigned to a live teammate of the shooter or target, preserving geometry and cues. Swap reassigns final probabilities within each live side. Average player Brier within reads before round weighting.

Across 5,332 strict development reads in 59 series, survivor damage Brier improved from .019204 Own to .016925 Full (paired series difference interval -.002794 to -.001739). Target scored .018111 and Shooter .017321. The advantage over Target and Own persisted on smaller team and map refits. Silent scored .017148 and the smaller refits did not resolve this difference. Approach improved from .083896 to .083293. Retreat was uncertain.

Feeding predicted team totals into winner logits trained with actual totals gave .137630 for damage, .137932 for movement and .137994 for both versus .137560 Site. This approximation ignores dependence with casualty paths and collapses actor identity. Keep Site. Validation and independent confirmation remain closed.

## Smoke and opponent emissions before damage

worldsurvivorcue16.py reuses the survivor panel. At tick 16, test damage over the next quarter second. The new impact label requires positive enemy gun damage in demo hurt events, including lethal hits. The earlier survivor label requires observed health loss with the player alive at tick 32, regardless of source. All models retain the player's own cues. Gun and Steps add opponent aim weighted by the corresponding emission in the preceding quarter second. Wrong rotates opponent emission slots among living teammates. Clear adds current and projected geometry interactions gated by flash readiness and current estimated smoke. It freezes the smoke mask for projected positions. Dry drops that mask. Peer rotates the projected movement.

In strict development, Clear reduced impact Brier from .015831 Dry to .015426 (paired 95% series difference interval -.000580 to -.000229). Smaller team and map refits improved by .000404 and .000424, both intervals excluding zero. Peer scored .015618. Gunfire and step interactions alone did not reliably improve this endpoint.

For survivor damage, Gun improved from .017148 Silent to .016895 (interval -.000393 to -.000111). Steps scored .017174. Adding steps to Gun gave .016925 and did not help. Clear scored .016835 versus .016917 Dry with uncertainty spanning zero. Adding expected carrier and recent killer damage to team totals with smoke and angle features gave winner Brier .137603 versus .137560 Site. Keep Site. Previous Full and Silent survivor scores and the original team-total comparison reproduced exactly. Validation and independent confirmation remain closed.

## Smoke and directed damage in the two-kill race

worldsmokechain16.py augments projected movement with flash-adjusted current and projected access, aim and recent gunfire for both sides of each duel. Clear screens the added terms with the current estimated smoke mask. Dry retains them without screening. Both retain the original geometry features. At tick 16, Impact estimates the chance that each candidate first killer damages that victim in ticks 17–32, conditional on that edge being the first unique enemy gun kill through tick 128. The second race allows that indicator to change the overall continuation rate, same-shooter follow-up and retaliation. At inference integrate the two normalized continuations over predicted damage and every candidate first kill. Actual future hits are labels only.

Across all 5,332 strict development reads, Brier for the joint event of a first kill with that early hit was .05016 versus .07062 using a constant training-fold hit fraction conditional on a kill. Scoring the directed pair gave .12000 versus .15334. This compares with a frequency control. A direct joint-event fit remains to be tested.

Strict winner Brier was .137435 Impact, .137455 Clear, .137515 Dry and .137560 Site. The paired series interval for Impact minus Site was -.000313 to +.000086. Smaller team and map refits favored Impact by .000159 and .000186 but neither interval excluded zero. Impact did not reliably improve second-kill identity or trade risk over Clear. Keep Site. All 27 earlier Forward versus Site comparisons reproduced exactly. Development only.

## Reversing the order of damage and kill prediction

Impact first predicts each unique first kill through tick 128, then estimates the chance the killer damages that same victim during ticks 17–32. Joint fits a directed race for both events together. On training windows without this combination, another race predicts the remaining kill possibilities including no unique first kill. Multiply that distribution by the forecast probability of the complement. Mix averages the two complete distributions before integrating the second kill. All approaches share the smoke-aware input features. Future damage and kill identities are labels only.

Strict development results across 5,332 observations in 59 series give early directed Brier .120524 Joint versus .119997 Impact and .118956 Mix. Smaller team and map refits favored Impact over both alternatives. The previous improvement over a constant timing fraction does not establish superiority over a direct fit.

Joint scored .137323 on winner Brier versus .137435 Impact and .137560 Site. The paired 95% series interval for Joint minus Site was -.000590 to +.000117. Mix scored .137350 (interval -.000450 to +.000053 against Site). Team and map differences against Site also included zero. Joint trade Brier was .080187 versus .079718 Impact. Keep Site. Previous rows reproduced exactly. Development only.

## Which part of the kill forecast changes winner loss?

Factor the transition into first-kill probability, unordered duel share, conditional shooter direction and the entire continuation distribution. For each held-out read, compute the winner loss of all 16 combinations of Joint and reference factors using the same Site regression. Average marginal changes over the 24 replacement orders (Shapley attribution). In the attribution rows the first column is a signed Brier contribution and the reference column is zero. Verify exact endpoints and that contributions sum to the full change for every read. This attributes model differences, without identifying effects of player decisions.

Against Site in 59 strict development series, Joint's winner Brier change of -.000237 decomposed into occurrence +.000084, duel -.000130, direction -.000154 and continuation -.000037. Only duel assignment excluded zero in this exploratory breakdown (paired series interval -.000258 to -.000010). Both smaller refits favored duel assignment with intervals spanning zero. Direction changed sign. The total advantage remains uncertain.

For a matched winner regression comparison, pool the smoke-aware directed edge inputs by shooter team and take differences in maxima and means. Direct uses those features plus current context and fixed site state. The transition regression adds conditional victim changes and integrates predicted paths. Both use the same penalty, 30 for suffix 1 and 90 for suffix 3. Detached auxiliary tasks cannot affect Direct because there are no shared trainable parameters.

Strict Brier at penalty 30 was .141881 Direct and .140038 Joint with the same pooled inputs (difference interval -.003211 to -.000590). At 90 the scores were .141164 and .139473. Both transition heads performed worse than Joint without the extra pooling (.137323). Do not promote the pooled variants. Previous results reproduced exactly. Validation and independent confirmation remain closed.

## Separating shooter selection and target choice

worldtargetchoice16.py fits conditional target distributions among live opponents using either the next unique gun kill or each shooter's next unique damaging hit by tick 128. Additional features summarize other available targets, threats to the shooter from the target's teammates and allied coverage of the target. They use spectator geometry, estimated smoke and flash, projected displacement, aim and demo emissions. Wrong rotates only the additional features among live targets. The forward comparison retains each shooter's probability of killing first. Duel variants instead preserve the event probability and original direction within each unordered pair. The second race is unchanged.

In strict development the baseline ranked the victim first in 1,380 of 1,583 eligible reads given the actual killer and multiple live opponents. Only 51 reads had more than one estimated open line from that shooter. Full target choice scored .186785 conditional victim Brier versus .180492 baseline. The damage-trained variant ranked 2,850 of 3,416 next damage targets correctly given the attacker, versus 2,809 baseline. Replacing only duel shares with this variant scored .137497 winner Brier versus .137560 (paired series interval for change -.000181 to +.000042).

Given only that a unique first kill occurred, the baseline ranked the killer first 950 times in 1,713 reads, with 1,022 expected. Ranking shooters from maxima across candidate targets reduced hits to 886. Raising shooter shares to power .9 and renormalizing brought the expected count to 972 while retaining 950 hits. Across all 5,332 reads this reduced directed pair Brier from .403864 to .403108 (paired series interval for change -.001315 to -.000213). Smaller refits were uncertain. This was an exploratory sweep after observing overconfidence. Winner Brier .137558 was effectively unchanged. Keep Site. Validation and independent confirmation remain closed.

## Firing history and weapon readiness

worldreadiness16.py forecasts a gun discharge by each live player over ticks 17–32. Context includes binary recent fire, movement, ammunition availability, reload, and estimates of current and projected enemy access from spectator geometry, flash and smoke. Both adds ammunition levels and changes, scope, reload changes, the earlier sniper flag, shot counts and time since the last shot. The sniper flag may be stale. Peer rotates the added features among living teammates. Solo omits opponent focus features. No label specifies intent or whether the gun was mechanically ready.

Strict mean player Brier within reads, weighted equally by round, fell from .051486 Context to .046362 Both (paired series interval for change -.005691 to -.004565). Peer scored .051383. Among players firing in the previous 16 ticks, Both scored .166767 versus .192474 Context. With no recorded shot in 64 ticks, it scored .018055 versus .018303 Context and .024757 Solo. The quiet-player gain over Solo implicates opponent context, while recent firing history mainly helps anticipate continued fire. The --fire-only rerun reproduced the threshold counts across all history groups.

Separately add the weapon and timing fields of the candidate shooter to the original first-kill race. Keep the second race fixed. Strict shooter-or-none Brier fell from .393507 to .390781, with improvements on smaller team and map refits. Peer scored .393822. Directed pair Brier fell from .403864 to .401465. Changing only the shooter distribution while retaining event and conditional target probabilities scored .402420. Winner Brier .137636 versus .137560 Site was unresolved. Keep Site. Validation and independent confirmation remain closed.

## Gunfire after one second of silence

worldquiet16.py scores live players with no recorded gun discharge in the preceding 64 ticks. Pooled reproduces the previous quarter-second scores. Quiet trains on just those players. Current adds aim thresholds, recent turns, motion and health loss. History tracks changing aim and geometry against each opponent over the last 250 ms with current smoke and flash estimates. Wrong rotates earlier aim alignment and earlier geometry among live opponents. Peer assigns the added history summaries to another living teammate where possible. These are spectator proxies. A shot need not indicate a fresh engagement.

Strict development quarter-second Brier fell from .018055 Pooled to .017360 Quiet and .016941 History across 5,320 eligible reads. History beat Current by .000449 (paired series difference interval -.000837 to -.000107), Wrong by .000480 and Peer by .000674. Both smaller refits favored History over Current with intervals excluding zero. At 750 ms, History scored .045238 versus .046377 Pooled. The advantage over Current at this horizon was uncertain.

For one ranked player per read, the 750 ms round-weighted hit rate rose from .20453 Pooled to .20908 History (difference interval +.00051 to +.00853). Ranking does not permit abstention. Feeding expected new shooter counts by side into the winner head gave .137637 at 250 ms and .137658 at 750 ms versus .137560 Site. Retain Site. Validation and independent confirmation remain closed.

## What happens when a quiet player fires?

worldquietvalue16.py follows players with no recorded gunfire over the prior second for 750 ms. Fit four mutually exclusive outcomes. A player fires and deals enemy gun damage at or after the first discharge, fires without that recorded damage, dies to enemy gunfire without firing, or does none of those. Death and firing in the same window count under firing. Model firing first, then damage conditional on firing or gun death conditional on silence. Direct uses the same History features to estimate damaging fire first and other firing conditional on no damaging fire. All forecasts integrate over unknown outcomes.

Across 29,338 strict development player observations, damage Brier was .024031 History versus .031086 Solo without opponent features (paired series difference interval -.008304 to -.005835). Even given future firing as a diagnostic, estimating whether the player deals damage improved from .252747 Solo to .231752 History. Both smaller refits favored History. Four-class Brier was .112094 versus .141657 Solo. Additional incoming threat interactions scored .112327. The narrower Quiet model scored .023926 for damage. These results support including opponent context but do not isolate a benefit from detailed aim history for damage.

Direct scored .024766 for damage, worse than the firing-first model by .000735 (interval +.000469 to +.000981). Expected side differences for damaging fire, other fire and silent gun deaths gave .137606 winner Brier with History versus .137560 Site. Keep Site. Prior fire Brier reproduced exactly. Validation and independent confirmation remain closed.

## Damage to the next killer from a victim's teammate

worldreturn16.py holds the baseline first-kill race fixed at tick 16. For every possible first kill through tick 128, estimate whether the victim's teammates damage the killer strictly before or strictly after the kill within that window. Damage can be lethal and the windows can overlap across reads. Same-tick hits are excluded. Integrate conditional probabilities over all first edges. Future events supply labels only. Actor summarizes the other opponents' proximity, health, aim, estimated current and projected access, gunfire and steps. Wrong evaluates support against another live teammate of the candidate killer where possible.

In strict development, 34 of 1,713 reads with a unique first kill had teammate damage before the kill and 253 had it afterward. Across all 5,332 reads, after-kill damage Brier was .047800 Actor versus .049919 Duel (paired series difference interval -.003783 to -.000591) and .049158 Wrong. Team and map refits improved over Duel by .003175 and .003357. Against a simpler proximity, health and emissions model at .048379 the difference was uncertain. Forecasting pre-kill support did not reliably improve.

The second-kill model integrates over predicted damage branches. Legal excludes a lethal answer when subsequent enemy gun damage is absent. All recorded direct replies had subsequent damage. Legal Actor scored .025573 for a direct reply versus .025614 baseline and .137541 for winner versus .137560 Site. Neither change resolved. Second directed kill prediction worsened on smaller refits. Keep Site. Development only.

## Who first damages the next killer?

worldanswer16.py uses the worldreturn16.py development folds and first-kill distribution. For each hypothetical kill it fits a competing choice among the victim's living teammates and no subsequent gun damage to the killer through tick 128. At tick 16 it sums over hypothetical kills to forecast ten identities plus no answer, with 1.75 seconds left. One simultaneous first-damage tie is excluded from identity scoring. Match includes duel and support context plus each candidate's own aim, estimated access, distances, emissions and state. Peer rotates the individual inputs among eligible teammates. Distance keeps shared context and distances to the two duelists. Alone keeps individual inputs. Fixed variants hold the parent Actor probability of any answer constant whenever eligible players exist.

On 5,331 strict development reads from 59 series, Match fixed achieved .101484 multiclass Brier versus Distance fixed .102079 (paired series difference interval -.001095 to -.000146). The smaller team and map refit intervals both reached zero. Without fixing answer probability, Match .100457 versus Distance .100983 was inconclusive. Alone scored .099913. No winner model change.

The given_answer diagnostic reveals the actual first kill and that someone answers, restricting evaluation to 237 reads with multiple candidates. Identity Brier fell from .411171 for Distance to .330415 for Match (difference interval -.106812 to -.056082), with gains of .065773 and .059764 on team and map refits. Alone did slightly better at .325567. This diagnostic cannot be used as advance commentary performance.

Quiet and active forecast scores partition players by gun discharge in the second ending at the read. In the calls table silent and quiet_hits instead use the second ending at the actual kill, for retrospective scoring only. Neither implies awareness or intent. Demo cues approximate possible perception.

## Does early damage convert to a lethal trade?

worldcash16.py uses the same development reads as worldanswer16. A direct trade requires the unique second opposing gun kill to eliminate the first killer through tick 128. In 123 of 132 strict trade reads the teammate who first damaged that killer after the kill also finished them, including lethal first hits. For damage arriving within half a second, 78 of 138 reads converted. For later damage, 54 of 114 converted. The fixed horizon leaves different time to finish each fight. These are retrospective counts on overlapping reads and cannot establish a benefit from reacting faster.

At tick 16, Timed predicts the first responder distribution and integrates over predicted early and late damage to estimate conversion by any teammate. Plain drops the timing branch. Direct fits lethal replies without damage labels. Each replaces the baseline conditional probability of a trade and preserves the relative probabilities of stopping or seeing another type of second kill. The same Site winner head consumes each predicted casualty distribution. One simultaneous damage tie is excluded.

Strict reply Brier was .025876 Timed, .025876 Plain, .025952 Direct and .025614 baseline. Winner Brier was .137665 Timed versus .137558 baseline (paired series difference interval -.000086 to .000299). Neither team nor map refits resolved a gain. Retain the baseline.

Fixed variants preserve the baseline trade probability and reassign shooter shares using damage, damage weighted by conversion, or direct lethal scores. All reproduce baseline winner probabilities by construction. Given the actual first kill and a trade with multiple candidates, the damage model scored .323758 shooter Brier on 128 reads versus .367066 for direct lethal training, .403425 for distance and .613294 for rotated teammate inputs. Both refits favored damage over direct. The existing second-kill model scored .303127 and the difference from damage was uncertain. Across all reads trade path Brier was .053303 for damage versus .053300 baseline.

## Gun damage to players who survive the forecast window

worldchip16.py checks the earlier trade observation using only damage strictly between the first and second kills. Of 132 direct trade reads, 69 had an earlier opposing gun hit on the killer. In 60 of those 69, the first damaging teammate also finished the trade. Same-tick hits are excluded from this diagnostic. Overlapping reads and the short horizon limit interpretation.

From tick 16, model each living player's chance of taking enemy firearm damage and surviving through tick 128. Zero out damage for deaths from any cause. Fit separate heads for incidence and fraction of current HP lost among players outside the observed first two gun casualties. Multiply by predicted probability of avoiding those casualties. Distance includes victim health, armor, emissions and nearest enemy proximity. Full adds aim, estimated access through smoke and geometry, readiness, attacker emissions and displacement. Peer rotates these added features among living teammates. Static drops displacement only. These demo proxies cannot establish perception.

Strict development summed player Brier fell from .302628 Distance to .285959 Full across 5,332 reads (paired series difference interval -.019890 to -.013617). Peer scored .302392. Both team and map refits improved over Distance by about .015. Summed error in damage amounts also fell, but net team damage error did not reliably improve. Dropping displacement barely changed performance.

Extend Site by fitting a winner coefficient on actual signed survivor damage in units of 100 HP during training. At inference substitute the estimated damage balance for each predicted casualty set and average win probabilities. This approximates the conditional mean using each player's own survival and ignores residual dependence between players. Zero uses the same fit with the new input suppressed. Direct fits the round outcome from current context, site and team differences in player features. Full scored .137442 versus Site .137560, Zero .137500 and Direct .138081. The strict series interval versus Site spans zero (-.000248 to .000012). Smaller refits favored Full against Site but share evaluation series. Full and Peer were indistinguishable for winner prediction. Keep Site.

Exploratory refits added interaction and crossfire features (Cross) or raised the damage heads' penalty from 32 to 256 (Regular) and 1024 (Strong). Cross increased team balance error. Regular reduced it from .062490 to .060832, with paired improvement interval .000561 to .003291 and consistent reductions on both refits. Strong reached .060496 but hurt player incidence prediction. Neither established a winner improvement over Full.

## Separating team damage from who takes it

worldbudget16.py forecasts enemy gun damage retained by survivors from tick 16 through 128. For every predicted casualty set, Fixed sums the more strongly regularized health loss predictions (penalty 256) by team. It then distributes that total among survivors according to available HP times the less regularized predicted loss fraction (penalty 32), capping each allocation at current HP. Raw and Regular use the two individual models directly. Pooled fits a separate team fraction from surviving players' features. Peer rotates loss fractions among surviving teammates within each hypothetical casualty set. Uniform allocates in proportion to HP. The script checks that Fixed, Peer, Regular and Uniform preserve team totals and yield identical winner predictions when only damage balance enters the head.

Across 5,332 strict development reads, summed individual squared error in 100 HP units was .066127 Fixed versus .066669 Raw (paired series difference interval -.001065 to -.000076), .066632 Regular, .066766 Pooled, .069182 Uniform and .073405 Peer. The advantage over Raw also appeared in the smaller team and map refits. Team balance error fell from .062490 Raw to .060832 Fixed. Correct assignment improved prediction of damage weighted by missing health versus Peer, but the corresponding gain for bombsite proximity was uncertain.

The extended Site head fits signed survivor damage, damage weighted by missing health and damage weighted by route proximity to likely sites. Site weights use current attacker positions and the earlier bomb carrier. Training uses observed damage and inference averages predictions over casualty sets. Zero suppresses all damage inputs at inference. Direct uses current team feature differences and their proximity-weighted equivalents. Strict winner Brier was .137484 Fixed versus .137483 with only damage balance, .137499 Zero, .137557 Direct and .137560 Site. The paired interval against Site spans zero (-.000208 to .000057). Keep Site. Proximity alone cannot identify which player holds an indispensable angle.

## Losing the sole player aiming at an opponent

worldlane16.py uses the tick 16 pose. A player qualifies when the map ray is clear, estimated smoke and flash allow a view, and aim is within 15 degrees. Sole requires no other teammate to qualify against that opponent. The label freezes this relation at the read and asks whether that player is the next unique enemy gun victim by tick 128. It does not measure sustained coverage, awareness or whether a teammate can replace them.

Of 1,713 strict development reads with a unique first kill, 312 lost a sole observer. Only 54 involved coverage of anyone besides the killer. Most of the signal thus describes the duel itself. The advance forecast sums over hypothetical first kills. The second-kill model tests the first victim's coverage of the first killer, potential next shooter and next victim. Role only encodes repeat, reply and team relationships in addition to the baseline edge features. View adds coverage, Sole adds uniqueness, Peer substitutes a living teammate, Reverse swaps sight direction and Wide drops the aim constraint.

Across all 5,332 reads Sole scored .133284 second-kill Brier versus .133030 baseline and .133318 Role. Winner Brier was .137536 versus .137560 baseline (paired series difference interval -.000098 to .000045). Neither team nor map refits resolved an advantage over Role. Given the actual first kill, Sole beat Peer .312807 to .315386 but did not reliably improve on View or Role. Even within the 312 loss reads the difference versus Role remained uncertain. Retain Site. No causal conclusion.

## Forecasting a teammate entering an existing fight

worldfill16.py examines a player and an opponent at tick 16. The opponent is aiming within 15 degrees through estimated clear sight at another teammate or has damaged that teammate during ticks 1–16. Exclude pairs already meeting either criterion in either direction. The player may be fighting somebody else. Predict whether both are alive and the player has an estimated clear aim on this opponent at tick 32. This requires a map ray, smoke and flash estimates, and aim within 15 degrees. It measures a snapshot, not deliberate assistance. Future poses and events supply labels only. A round ending before tick 32 cannot satisfy this target.

Of 5,332 strict development reads, 802 had eligible pairs. Of 3,551 pairs, 52 met the target and 23 of those subsequently dealt gun damage to the opponent through tick 128. Another 153 pairs dealt later damage without meeting the tick 32 criterion. Marginalizing over forecast coverage yielded .189338 summed damage Brier versus .189880 for direct prediction (paired series difference interval -.002257 to .001165). No winner model change.

Full extrapolates displacement through the map for another quarter second and includes angular inertia and demo emissions. The summed coverage Brier per eligible read fell to .056390 from .060203 for angular inertia without projected movement. Reverse movement scored .061201 and substituting teammate motion scored .060331. Both smaller refits favored actual motion over these controls. Removing gunfire and sound flags improved the score to .055383. The flags do not establish what players heard.

Separating the two trajectories in the model without emission flags yielded .053542 for projecting the potential helper alone, .059353 for the opponent alone and .059744 for neither. Adding the helper's displacement to opponent motion improved Brier by .003970 (paired interval .000630 to .007841). Projecting the helper alone scored best on both smaller refits. Its difference from projecting both was uncertain on the full strict panel. This tests predictability from motion already underway. Whether the threat triggered the movement remains unknown.

## Which movement window predicts a teammate joining a fight?

worldmoment16.py holds tick 16 position, angular inertia and the opponent fixed. It projects the potential helper another 16 ticks using displacement from ticks -8 to 0 (Prior), 0 to 8 (First), 8 to 16 (Last) or 0 to 16 (Current). Short-window steps are doubled, with a 70-unit cap. Peer adds a living teammate's change in velocity to First. The target is the worldfill16 tick 32 snapshot or opposing gun damage from the helper to the threat in ticks 33 through 48, 80 or 128. Earlier hits are outside these damage labels.

On 802 eligible strict development reads Current and Prior achieved .053542 and .053300 summed coverage Brier. The paired difference interval spans -.004507 to .004590. Both smaller refits were inconclusive. For damage through tick 128 Current scored .187324 versus .189064 Prior, also unresolved. Changing the projection from First to Last flipped the geometry test on only 45 of 3,551 pairs. Of the 52 observed new lines of fire, six had projected geometry switch from blocked to clear.

In a narrower check the opponent first dealt enemy gun damage during ticks 1–8 after none in ticks -63 through 0. Only 280 candidate pairs qualified and only two changed projected geometry. Prior can still include responses to earlier cues. The data cannot isolate a deliberate change after damage.

A second test included continuous horizontal movement toward and across the opponent and overall speed. Change adds velocity changes between First and Last to a model containing Current geometry and continuous Prior and First velocities. Adding the player's own change did not reliably beat the momentum model or a teammate swap. Current with continuous displacement scored .186828 for damage through 128 versus .187324 without it (interval -.001260 to .000292). Keep these as diagnostics. No winner update.

## Does aim shift toward a cue source?

worldorient16.py expands beyond selected duels to 76,741 ordered opponent pairs on 5,291 strict development reads. At tick 16 freeze the direction from the observer's eye to the opponent's torso. For initial angular errors from 20 to 100 degrees, predict whether the observer is alive at tick 32 and closes at least 10 degrees to finish within 15 degrees of that fixed direction. The opponent can move or die. Several opponents can share a bearing. This measures an aim shift and cannot identify intended targets.

Still uses current geometry, visibility proxies, health, movement, outgoing damage and observer emissions. Base adds earlier aim and extrapolates the last eight ticks of turning. Full adds opponent gunfire and step flags in two eight-tick bins plus damage to the observer or teammates, with distance interactions. Peer substitutes another living opponent's cue history where possible. NoHit, NoSound and NoStep remove the respective source features. Outside excludes estimated clear sight, observer gunfire and damage exchanged by that pair in the read window. Sound flags are demo events and cannot establish audibility.

Summed turn Brier fell from .598951 Still to .594603 Base (paired series difference interval -.006871 to -.001912). Full scored .593981 versus .594586 Peer and .593988 NoStep. The difference from Base spanned -.001798 to .000570 and neither smaller refit resolved a gain. Outside showed a similar result (.438026 Full versus .438732 Base). Only 68 eligible pairs had just taken damage from the opponent and 22 turned. Across all pairs 334 of 3,176 turns preceded damage to that opponent during ticks 33–128. The remaining 560 later hits occurred without this turn criterion. No winner update.

## Competition between nearby directions

worldsector16.py groups the worldorient16 candidate bearings separately for each observer. Connect directions within 15 degrees and take connected components, so a chain can span more than 15 degrees. At tick 32 select the nearest qualifying bearing or no turn. The 3,176 qualifying pair labels collapse to 2,439 observer turns. Of those, 841 select a group with multiple candidates.

Independent fits each nearest-bearing label separately and scales probabilities down if their sum exceeds one. Race fits a joint choice among all eligible opponents and no turn. Full fits a joint choice among groups and no turn using maximum features and group size. For individual scoring it splits mass equally within a group. Sector and nearest scores sum multiclass Brier over observers per read. Overlap scores each original pair against its group probability as a diagnostic.

In 5,291 strict development reads the sector score improved from .860122 Independent to .856248 Race and .853549 Full. Full minus Race had paired series interval -.004497 to -.000544. Both smaller refits repeated the ordering. Grouping did not clearly improve nearest-opponent scoring over Race. Full was indistinguishable from omitting source cues or rotating them among opponents on strict development. Rotated cues even scored better in both smaller refits.

For subsequent named damage, train a logistic head with the observed group choice indicator, then integrate over its predicted probability. This scored .177804 versus .177317 for the same direct features without the indicator. The paired interval spans -.000020 to .001144. Retain direct damage prediction. No winner change.

## Which opponent takes the first hit from each shooter?

worldpriority16.py fits a choice among all live opponents and no hit for each living shooter. Labels use the first opposing gun damage in ticks 17–128. Tied first victims affect 20 strict reads. Exclude that shooter's tied outcome from fitting and damage losses. Alert selection uses predictions only, with ties scored as misses. Pair scores sum multiclass Brier over shooters per read. Given_hit sums target identity errors for shooters with a unique damaging hit, averaged across all reads.

Static uses pose, estimated access through smoke and flash, aim, health and emissions. Project adds quarter-second displacement projections through the map in both directions. Other includes the best aim at another accessible target. Rank adds best aim at strictly closer accessible targets and interactions, separately for current and projected access. Wrong rotates those competition features within a shooter's live opponents.

On 5,332 strict development reads, summed Brier was 1.091951 Static, 1.079621 Project and 1.077041 Rank. Both smaller refits repeated the projection improvement. Rank improved on Project (paired series difference interval -.004872 to -.000354) and Wrong (1.080062), but the comparison against Other (1.078261) spanned zero. Team and map intervals against Project also reached zero. Only 200 strict reads had a shooter with at least two opponents accessible now or by projection. The evidence for a distinct preference based on distance is limited.

Reallocate each predicted first killer's victim probabilities using the conditional damage shares. Holding first-killer probabilities and second-kill rates fixed gave .137544 winner Brier versus .137560 Site (paired interval -.000080 to .000050). Retain Site. A first damaging hit need not identify the intended target.

## Separate immediate hits from advance forecasts

worldhazard16.py predicts the first unique damaging gun hit per shooter. From tick 16, Early covers ticks 17–47 and Late covers ticks 48–128 (0.5 to 1.75 seconds ahead). Rank estimates early target probabilities, then late target probabilities conditional on no early hit. It multiplies the latter by the predicted chance of no early hit. All shooters remain eligible at inference, including those who will die. Reverse fits late outcomes directly and then early outcomes conditional on no late hit. Constant divides the original all-window forecast by training-fold timing frequencies. Static uses the forward order without movement projection or competing-target features. Ties follow worldpriority16.

On 5,332 strict development reads the late summed shooter Brier was .883554 Rank versus .903342 Reverse (paired series difference interval -.023900 to -.016031) and .963537 Constant. Team and map refits repeated the advantage over direct late prediction. Static scored .883997, so the main gain came from event ordering. The gain persisted against Reverse on initially unexposed pairs with no recent shooter discharge (.605034 versus .609851). Projected access and target competition helped most on immediate damage (.354602 Rank versus .363155 Static).

The all-window score worsened from 1.077041 Constant to 1.081290 Rank. Reassigning victim shares within each first killer using combined damage probabilities scored .137542 for round winner versus .137560 Site (interval -.000086 to .000052). Keep the original all-window forecast and Site. Use the ordered model only for further timing experiments.

## Learn when a predicted first hit arrives

worldsplit16.py keeps the worldpriority16 Rank probability of each shooter's first victim through tick 128. On unique first hits in each training fold, fit a logistic model for whether the hit arrives at least 32 ticks after the tick 16 read. Multiply the two probabilities for an advance forecast and assign the remainder to earlier hits. This uses no observed future event at inference. Ordered reproduces worldhazard16. Ratio rescales its early and late probabilities to the fixed total. Prior uses the training-fold late fraction. Static, Wrong and Simple change only timing features.

Strict development late summed shooter Brier improved to .875108 versus .883554 Ordered (paired series difference interval -.010379 to -.006547). The gain repeated on team (.918259 versus .924852) and map (.920167 versus .926160) refits. Ratio scored .883843. Reallocating probability alone did not explain the gain. Static scored .877910 but rotating competition features among live opponents scored .874962, so specific rival identity remains unproven. The all-window score stayed at 1.077041 by construction. Any winner head consuming only these totals is unchanged. Keep this timing split for development.

## From first damage timing to repeat kills and trades

worldlead16.py holds the first directed kill distribution through tick 128 fixed. Of 1,713 strict development reads with a unique first kill, 763 had enemy gun damage by that killer to that victim during ticks 17–47. All 559 first kills in this early interval had such damage, including lethal initial hits. Late starts at tick 48, half a second after the forecast.

For each hypothetical first kill, Gated predicts early damage to that victim and multiplies by the chance of early death given such damage. Direct estimates early death in one step. Transfer fits the damage timing component on shooters' first damaging hits, which may cover a different mix of engagements. The Edge variants repeat these fits with the existing richer combat features. The conditional column sums timing error for observed first kills with zero contribution on other reads. Early and late columns score joint pair and timing forecasts including absence.

The second-kill model fits different early and late effects for repeat kills, trades and which side fires next. It integrates the two paths with predicted timing and includes the probability of stopping. Shared uses a common timing shift. Site ignores timing. On 5,332 strict reads Gated scored .132868 versus .133030 Site for the second directed kill, .025594 versus .025614 for trades and .137556 versus .137560 for winner. All three paired series intervals included zero. Winner differences also remained unresolved on team and map refits.

For the late first kill, using richer combat features reduced direct Brier from .367590 to .362466. With these features held fixed, training the damage component on first damaging hits improved .362392 Edge Gate to .361408 Edge Transfer (paired improvement interval .000195 to .001727). Both smaller refits repeated this advantage. The winner difference between these two models remained unresolved. Retain Site.

## Time left for a trade and damage already taken

worldremain16.py forecasts the first kill in ticks 17–47, 48–79, 80–111 or 112–128, conditional on the candidate first pair. Use the earlier damage timing transfer for the first interval and fit subsequent probabilities on training cases still at risk. A log time term uses 96, 64, 32 or 8 ticks remaining as approximations. Average over intervals at inference, preserving all first-kill probabilities. This approximates the final bin, including kills at the exact deadline. Time allows separate shifts for repeats, replies and side. Single fits a shared shift. Flat substitutes training frequencies and Direct fits the first interval directly from kill labels.

Wound adds interactions for the first killer's missing HP and gun damage received from the first victim in ticks 1–16, before the read. Swap substitutes a living teammate's wound features. These are incremental interactions on top of a second-attack model that already sees pair health and recent damage. The test cannot establish whether injuries cause a trade.

On strict development Time scored .130025 versus .129957 Site for the second victim, .025594 versus .025614 for a trade, and .137554 versus .137560 for round winner. None resolved by series. Wound worsened trade Brier to .025845 (paired difference interval .000092 to .000429 versus Time) and second-victim Brier to .130342. Both regressions repeated on the smaller team and map refits. Retain Site.

Separate refits traced the weaker predictions to the extra recent-damage effects. Recent scored .025793 for trades and .130342 for second victims, worse than Time across all three development tests. Health alone scored .025637 and .130036 with both differences unresolved. Avoid adding these recent-damage interactions to the existing pair features.

## Can the reference killer break exposure?

worldbreak16.py starts at tick 16 after the reference gun kill. Restrict to reads with an estimated clear enemy ray to the killer through map geometry, smoke and flash. No aim or actual awareness is required. For the frozen-observer label, update only the killer's pose to tick 32. A surviving killer breaks exposure if every originally clear enemy line becomes geometrically blocked. The model separates death or missing future pose from the four combinations of exposure and discharge. No read is discarded based on future survival. Self adds the killer's projected displacement to the readiness and engagement features, Peer substitutes a live teammate's displacement, Enemy moves only observers, and Both projects both endpoints.

Of 457 exposed strict development reads, 95 lacked a living killer at tick 32. Of the other 362, 53 broke all original frozen lines. Subsequent enemy gun deaths by tick 128 occurred in 12 of 53 versus 122 of 309 who retained exposure. These are descriptive survivor counts. They do not show that moving caused a better outcome. Of 392 recent shooters, 55 survived without firing in ticks 17–32 and 12 of those also broke exposure.

Self reduced frozen exposure loss Brier from .098735 Base to .095951 (paired series difference interval -.004248 to -.001426). The reduction repeated on team and map refits. Peer scored .097054 with an inconclusive difference from Self. Predicting the five states and averaging over them gave .241154 trade Brier versus .240854 for a matched direct model. The existing first-kill probability of the reference killer dying scored .197065 on this same panel. Keep that forecast. The transition model uses a narrower training sample and features, so the benchmark comparison cannot isolate the effect of the state labels.

Dynamic updates both endpoints at tick 32, requires at least one original observer still alive and tests geometry against surviving original observers. It does not test new observers or refresh smoke and flash. There were 67 breaks under this definition, 42 shared with the frozen label. Self scored .122770 versus .124950 Base. Both scored .119893 but the advantage over Self and smaller refit comparisons were uncertain.

## Can another opponent take over after a sightline closes?

worldhandoff16.py starts with opponents lacking estimated access to the reference killer at tick 16. At tick 32 it requires both players alive, a clear map ray, estimated smoke clearance and low flash impairment for the observer. Aim and actual perception are unknown. Separately score which opponent first deals gun damage to the killer in ticks 33–128, including previously visible attackers in the race. Exclude one tied read from losses. Alert selection uses no future outcomes.

Only one of the 67 previously identified geometric breaks coincided with a new opponent gaining estimated access at tick 32. That opponent did not deal the first subsequent damage. This narrow snapshot cannot measure handoffs at other times. Across 15,520 initially blocked pairs, 225 gained access and 118 of those dealt the first subsequent damage. Another 584 did so without meeting the snapshot criterion.

Projecting both players' movement reduced summed access Brier from .043613 to .036204 on 5,286 eligible strict reads (paired series difference interval -.010542 to -.004382). Both smaller refits replicated the gain. Projecting just the observer scored .036816 and just the killer .042064. Motion also improved strict direct damage Brier from .119940 to .117845, but the smaller refits did not replicate this. Integrating over predicted survival and access scored .117780 versus .117845 direct, an unresolved difference. No winner update.

## Later openings for a designated helper

worldreopen16.py uses the existing Estuary samples for the reference killer and one previously selected teammate of the victim. It cannot track every possible replacement. Restrict to helper-to-killer rays blocked by geometry or smoke at tick 16. Sample estimated clear lines every eight ticks from 24 through 128. The line label does not require aim or flash readiness. Missing poses and deaths cannot supply a line. The stricter aim label adds a 25-degree cone and low estimated flash. Forecast inputs stop at tick 16.

Of 4,918 strict development reads, 157 had a clear line at tick 32, 823 had one somewhere in the longer window, 680 met the aim criterion and 81 showed a clear–blocked–clear sequence. Of 29 reads with this helper initially blocked and the original observers losing geometric access at tick 32, only one had the helper first gain access later. This subset cannot establish coordinated handoffs.

Predict the first sampled opening in ticks 24–32, 40–64, 72–128 or no opening. Projecting both players improved timing Brier to .279727 versus .290887 static and .288403 with teammate motion. Any-opening Brier fell from .127964 to .123707 (paired series difference interval -.006388 to -.002185), with consistent gains on team and map refits. Projecting the helper alone scored .124927.

The helper dealt gun damage in ticks 33–128 on 458 reads. A sampled line strictly before that hit was present on 371, versus just 93 at tick 32. This is retrospective. At inference, averaging over predicted opening times worsened damage Brier to .077277 versus .076899 direct (paired interval .000149 to .000604). The same regression appeared on both smaller refits. Retain direct prediction. No winner change.

## Does sustained aim improve damage forecasts?

worldduration16.py keeps the 4,918 initially blocked helper reads. At tick 16, predict sight and aim at eight-tick intervals through tick 32 or 48. Held means the designated teammate has an estimated clear line, low flash impairment and aim within 25 degrees at consecutive samples 125 ms apart. This does not establish uninterrupted aim. Only score damage strictly after the observation window through tick 128. Death or missing pose cannot generate a sightline. Earlier damage and deaths remain in the cohort.

Through tick 48, 341 reads had estimated access, 260 met the aim criterion and 157 had consecutive qualifying samples. Projecting both players reduced held-aim Brier from .032291 static to .028040 (paired series difference interval -.006293 to -.002461). Both smaller refits repeated the gain. Swapping teammate motion scored .031624.

At inference, integrate damage probabilities over predicted states. For damage after tick 48, using consecutive aim scored .070756 versus .071053 with first opening time. The advantage repeated on team and map refits. Single aim (.070755) and repeated clear lines (.070743) were indistinguishable from consecutive aim. Direct prediction with the same inputs scored .070549 and beat consecutive aim on strict development (paired difference .000101 to .000319). The shorter window also favored direct prediction. Retain the direct model. No winner update.

## Sharing supervision across player actions and round outcome

worldjoint16.py uses the blocked-helper development panel and a 16-unit tanh network. A shared representation feeds damage after tick 48 and the round outcome, with a separate linear round context and site term. Auxiliary labels cover line, aim and consecutive aim through tick 48, both players surviving to tick 32, each player's gunfire through tick 32 after the read, and the reference killer dying to an enemy gun by tick 128. Each auxiliary loss has weight .2. Use training-fold normalization and priors, 65 full-batch AdamW steps and three seeds. Forecasts never consume observed future states.

Direct trains the two main heads. Detach trains auxiliary heads without passing their gradients into the shared representation. Both give the same main predictions within numerical tolerance. Shared allows all gradients. On 4,918 strict development reads Shared improved winner Brier from .141768 Detach to .140324 (paired series difference interval -.002275 to -.000543). Both smaller refits favored Shared with intervals spanning zero. Damage was essentially unchanged (.071668 versus .071678). Firing predictions improved for both players. Swapping movement impaired line and aim forecasts but had no clear winner effect.

Site scored .135940 on these same reads and outperformed Shared across all three splits. The Site reference trains on the larger preplant cohort and uses the full casualty distribution. The matched comparison for supervision is Shared against Detach.

An exploratory refit with an explicit .015 squared-weight penalty reduced Shared winner Brier to .136998. The improvement from regularization repeated on team and map refits. With the same penalty, Detach scored .136901 and the difference from Shared no longer resolved. Auxiliary gradients may have helped regularize the initial model. There is no demonstrated winner advantage beyond that control. Retain Site.

## Do action forecasts correct the Site winner model?

worldresid16.py fits a regularized log-odds adjustment for initially blocked helper reads. Within each development training fold, partition series into three groups. Produce each training read's action predictions and conditional Site coefficients without the group containing that read. Fit the correction using Site logits conditional on the training casualty set. For held-out reads, refit both components on the full outer training fold, apply the correction to each hypothetical casualty set and average over Site's predicted probabilities. The unadjusted forecast reproduces the Site reference. No held-out outcomes or casualty labels enter the forecast.

Shared signs the eight predicted action probabilities by helper side. It excludes the neural winner output. Main uses only damage and trade, Unsigned drops the sign, Raw uses current inputs and Peer swaps projected teammate motion. Detach inhibits gradient flow from the seven auxiliary labels. Penalties of 100 and 1000 apply to standardized correction features.

Across 4,918 strict reads, Shared scored .136172 and .136047 respectively versus .135940 Site. The stronger penalty reduced the average absolute probability change to .0030. Shared beat Peer but did not separate from Detach. The two-feature Main correction scored .135965 at penalty 1000. Both smaller refits also failed to establish an improvement over Site.

Exploratory intercept checks compared Bias (constant log-odds shift per fold) with Adjust (intercept and action predictions). On strict development at penalty 1000, Bias scored .135953 and Adjust .136061. No improvement over Site. The changes table gives unweighted read averages. They differ from the round-weighted scoring population. Retain Site.

## Route margins and covering both bombsites

worldmargin16.py uses route distances from the tick 16 positions of all surviving players. For each possible casualty set, compare the first two defenders' route lengths to the bomb carrier's route and the first two attackers' routes at each site. If the earlier carrier is absent, use the nearest attacker as a proxy. Fixed freezes those margins before casualties. Site retains the existing exponential proximity features. These distances do not establish travel time or intent.

Assign adds two features. Gap measures how much combined coverage falls when each site requires a different defender. Anchor measures how well each site's best-positioned defender can cover the opposite site. Reach uses a smooth comparison with the carrier's distance. Swap permutes surviving defenders' reach at one site, preserving both sites' individual reach distributions. Casualty probabilities stay fixed across models.

On 5,332 strict development reads, multiclass Brier for A, B or no plant fell from .392133 Site to .384538 Margin and .381174 Assign (paired series difference versus Site -.015515 to -.006911). Freezing route margins scored .386476. Swap scored .383605. Both smaller refits favored Assign over Site, with intervals spanning zero. The additional assignment features worsened winner Brier versus Margin across all three splits. Keep Site for winner prediction.

In exploratory ablations Gap alone with Margin scored .382753 and Anchor alone with Margin .382483. The combined forecast improved on each in strict development. This measures the predictive value of route relationships. It cannot identify the defenses teams actually assigned.

## Separate plant occurrence and destination

Run worldplant16.py on development only. Reuse Assign's fold-specific casualty paths and site features. Chance replaces the probability of any plant with a binary logistic fit on symmetric site summaries. Choice replaces only the conditional A/B shares with a mirrored contrast trained on planted rounds. Split does both. Carrier adds health, casualty status and opponents' aim through estimated clear sight to Split. Peer rotates the carrier flag to a live teammate where available for these added features only. The flag is from the reference kill and can be stale a quarter second later. Smoke, flash readiness and aim are demo proxies. The common winner head learns from observed casualty sets and plant status in training and integrates over predicted alternatives at inference.

On 5,332 strict development reads, A/B/no-plant Brier was .381174 for Assign, .384079 for Choice, .386563 for Chance and .389424 for Split. Both replacements individually worsened the score. Binary plant Brier rose from .173089 to .176182 with Chance (paired series difference +.001560 to +.004584), also worse on team and map refits. Carrier scored .175771 versus Peer .175881 with series interval -.000916 to +.000677 for the difference. There is little evidence that identifying the carrier helped beyond the existing route features. Carrier winner Brier .137942 did not improve on Site .137560. Keep the joint plant model and Site winner forecast. These tests cannot establish what players perceived or how changing a decision would affect the round.

## Can teammates reach a potential bomb drop?

Run worldretrieve16.py on development only. Use the reference kill's live carrier tag and positions a quarter second later. Of 5,332 strict reads, 3,928 had one tagged live carrier and 3,687 could substitute a different live teammate. Other reads without a unique live carrier get zero added features. Estimate each side's closest route to the tagged player's position excluding that player, using directed nav distance with straight-line fallback. Encode reach as exp(-distance/650) and include its cross-team product. These are proximity estimates. Actual future drop locations, pickup times and intent are unknown.

Death adds a carrier casualty indicator on each predicted path. Static adds current reach to Death. Loss adds reach after casualties only on paths losing the carrier. Race includes both plus changes across all paths. Peer rotates the new features to another live teammate where possible. The reference column uses Assign for destination and plant, Site for winner. Fits use observed casualty sets in training and marginalize over forecasts at inference.

Strict destination Brier fell from .381174 to .380691 with Race, but Static reached .380438 and Loss only .381162. Race versus Peer difference had a paired series interval of -.002539 to +.000160. Race also edged the reference on both smaller refits with intervals spanning zero. Winner Brier moved from .137560 to .137541 (difference interval -.000445 to +.000397). No reliable evidence for the added recovery mechanism. Test observed changes in carrier status and movement before interpreting proximity as a recovery attempt.

## Forecast pickups from observed drop events

Run worldground16.py on development. Read the event cache from crocoiteeuclasegaledrop16 through the quarter-second cutoff. Require a unique latest same-round drop with no subsequent or simultaneous pickup and a valid player position at drop. This approximates the bomb's location because the bomb can travel. The label alone looks ahead for a pickup within five seconds before round end. Early round ends without pickup count as negatives.

Of 5,332 strict reads, 1,404 lacked a live carrier tag at the reference kill. In the following 16 ticks 31 reads saw pickups and three saw drops. At cutoff 1,347 reads in 775 rounds had unresolved drops, four with a live tag at the earlier kill. There were 341 positive read labels. These counts can repeat a drop across reads.

Clock uses context, drop state, age and recent transitions. Near adds each side's maximum and total proximity to the dropper's position. Move adds proximity-weighted approach and retreat over 16 ticks. Swap assigns each live player's displacement to another live teammate where possible. The strict round-weighted pickup Brier scores were .189569 Clock, .156913 Near, .151232 Move and .158159 Swap. Move versus Near had a paired series interval of -.009824 to -.001692 and Move versus Swap -.010485 to -.003242. Both smaller refits favored Move over Swap with intervals below zero. Their Move versus Near intervals crossed zero. This supports a relationship between player-specific movement and imminent pickup. Players may already have been moving in that direction.

The winner model integrates predicted casualty sets. Adding Move features gave .137858 versus .137560 Site. Training on pickup status and integrating its forecast independently of casualty paths gave .137899. The independence approximation ignores who survives to recover the bomb. Keep Site for winners. Validation and independent confirmation remain closed.

## Which attacker picks up the bomb?

Run worldpicker16.py on development. Join the next pickup to forkdrops_local by demo, round, drop tick and pickup delay. All 341 five-second pickups among 1,347 eligible strict reads matched a living attacker. Only scoring and training labels use later events. Each live attacker competes against other attackers and no pickup. Score all six categories including zero probability for dead attackers. A pickup before round end can precede the retriever's death.

Near uses health, context, drop age and proximity to the dropper's last event position. Prior adds each attacker's speed and direction in the 16 ticks before the reference kill. Move adds the next 16 ticks through the read. Both displacements are projected toward the drop point using the same read position. Swap rotates the later displacement among live teammates. Counts adds changes in team balance under the forecast casualty sets. Survival also identifies whether each candidate is among the casualties. Peer substitutes a different live teammate's casualty flag where possible. Fit with observed paths in training and integrate over predicted paths at inference.

Strict development retriever Brier fell from .377745 Near to .367988 Prior, .362715 Move and .359406 Survival. Move versus Prior had a paired series interval of -.010121 to -.000557. Move versus Swap crossed zero, as did Move versus Prior on both smaller refits. Post-kill displacement adds some predictive information but does not identify a deliberate reaction. Survival improved on Move across all three splits with series intervals below zero.

Survival also beat Counts (.361711) and Peer (.361624) on strict development with paired series intervals of -.003860 to -.000766 and -.003821 to -.000702 respectively. Both smaller overlapping refits favored Survival over each control with intervals below zero. Correctly linking predicted casualty risk to each candidate adds signal beyond aggregate losses.

Direct integrates casualty sets with observed drop context and aggregate movement. The two pickup winner models also learn pickup status, retriever health and proximity in training, then average over predicted retrievers with either independent or casualty-conditioned probabilities. Across strict rounds Survival scored .137756 versus .137755 independent, .137698 Direct and .137560 Site. Keep Site for winner prediction. Validation and independent confirmation remain closed.

## Contact cues and retriever timing

Run worldpickview16.py on development. Fit separate two- and five-second competing retriever models on the same unresolved drops. Survival retains the forecast casualty distribution, movement and distance features. Dry adds the strongest incoming and outgoing aim and static map sight lines per candidate. Sight also filters for approximate smoke and flash readiness and adds a flash indicator. Sound combines candidate emissions, distance-weighted opposing gunfire and step events, and damage exchanged since the kill. Contact combines Sight and Sound. View measures yaw alignment with the approximate drop point. Old uses reference-kill yaw from the same current position. Joint combines Contact and View. Peer rotates these extra features among live teammates. These cues can already influence casualty forecasts. This tests incremental value. Neither audibility nor attention is observed.

On 775 strict development rounds, two-second retriever Brier worsened from .202685 Survival to .204885 Joint (paired series difference +.000379 to +.004119). Both smaller refits also worsened. Five-second Brier was .359406 Survival, .358449 View and .358189 Old. View edged Survival across splits with intervals spanning zero. Sight scored .360075 versus .358260 Dry. Sound scored .361236. Joint scored .361108 and did not beat Peer. These tests provide no reliable improvement over Survival.

The matched direct winner model pools the same contact and view inputs weighted by proximity, with forecast casualties. Adding predicted pickup and retriever attributes yielded .138229 at two seconds and .138326 at five versus .138282 direct and .137560 Site. Keep Site. Validation and independent confirmation remain closed.

## Travel time and route alignment for bomb recovery

Run worldpickroute16.py on development. Use the shared two- and five-second retriever evaluation. Approximate time to the dropper's recorded location by distance divided by 230 units per second. Encode smooth two- and five-second thresholds, proximity and the time margin against the nearest defender. Line uses straight distance. Nav takes the larger of direct distance and shortest directed path length between nearby navigation cells. Of 8,519 live player observations in the strict drop sample, 8,476 had finite paths with both endpoints within 180 units of a cell center. Others fall back to direct distance.

Joint adds forward progress, lateral displacement and alignment along the route toward a waypoint roughly 220 units ahead, capped at 12 links. Prior projects pre-kill displacement instead. Swap uses another live teammate's displacement where possible. Peer rotates all added route features. Frozen keeps Nav times and projects motion toward the drop itself. Straight uses direct distance and direct motion. All retain Survival's existing pre- and post-kill movement features.

On 775 strict development rounds, five-second retriever Brier fell from .359406 Survival to .343623 Line, .340301 Nav and .337214 Joint (paired series difference versus Survival -.028949 to -.015476). Joint beat Survival on both smaller refits and also improved two-second Brier on all three splits. Much of the benefit already appears with straight-line time features. Nav versus Line spans zero. At five seconds Joint beat Swap and Frozen on strict development but could not separate from Prior (.336496). This supports player-specific route alignment and leaves a reaction to the kill unproven.

Strict winner Brier was .137738 for the direct route model, .137814 after integrating five-second pickups and .137560 for Site. Keep Site. All results exploratory. Validation and independent confirmation remain closed.

## Which arrival times matter for retrieval?

Run worldpicktime16.py on development. Threshold adds smooth two- and five-second travel indicators to Survival. Decay adds exponential route proximity instead. Time combines both. Defender adds only the nearest defender's arrival margin. Nav combines Time and Defender. Second substitutes the second defender. Approach adds current route motion to Time. Joint adds it to Nav. Both combines Joint with pre-kill motion. Team adds the time advantage against the closest other living attacker. Wrong rotates this last feature to a live teammate where possible. Missing competitors receive a 99-second sentinel before applying tanh.

On 775 strict development rounds, five-second retriever Brier fell from .359406 Survival to .342773 Threshold, .341752 Time and .340301 Nav. Time improved on Survival across all three splits. Adding the defender margin to Time helped slightly on strict development (paired series difference -.002648 to -.000210), with intervals spanning zero on the smaller refits. Both scored .335184 and Team .333397, but Wrong scored .333502. The five-second comparison does not establish whose teammate margin matters. At two seconds Team beat Wrong by .000992 with interval -.001623 to -.000351. These are exploratory comparisons across many designs.

Winner columns reproduce the Joint route model only. The new timing variants were tested for recovery, with no new winner claim. Validation and independent confirmation remain closed.

## Do short arrival windows transfer to contested sites?

Run worldsitetime16.py on development. Divide estimated routes to each bombsite by 230 units per second. Mark a read contested if both sides have at least one living player within five estimated seconds of the same site. This is a reachability proxy. It establishes neither a fight nor a plan to enter.

Time adds smooth two- and five-second arrival weights to Site. For each predicted casualty set, compute each side's weighted numbers, reference carrier access, overlap between the nearest opponents and carrier access times nearby teammate support. Static freezes the added features. Joint adds Time to Assign. Two and Five use one horizon each. Counts keeps only weighted numbers. Carrier adds carrier access to Counts. Frozen holds only the added timing features fixed across casualty sets. Peer rotates casualty flags among living teammates for those timing features. All models retain the original casualty forecasts.

On 2,526 contested strict development reads from 1,266 rounds, Time improved destination Brier from .386998 Site to .383929, with similar improvements on both smaller refits. Assign already scored .371303, and Joint scored .371626. Across all 5,332 reads Joint scored .380631 versus .381174 Assign (paired series interval -.001737 to +.000691). Neither the frozen nor the teammate control separated reliably from Joint. Winner Brier worsened from .137560 Site to .138225 Time and .138297 Joint. Keep Site for winners and Assign for destination. Validation and independent confirmation remain closed.

## Losing support between consecutive gun kills

Run worldcrossloss16.py on development. Hold the first future gun-kill forecast fixed at the quarter-second read. Refit the second directed kill through tick 128, excluding the first victim as shooter or target. Role flags repeat shooters, immediate trades and same-side follow-ups. Frozen adds both sides' supporting sight lines to the same target and angular separation weighted by aim. Lines identifies how many of those sight lines would disappear with the first victim. Cross also identifies their angular contribution. Peer substitutes the loss of a live teammate's support where possible. This substitution can pick an actor in the next duel, whose own line is excluded from support. Geometry, smoke and flash are fixed at the read. These proxies do not establish awareness.

Score no kill, a single directed kill and ordered pairs jointly. Also aggregate to victim sets and pass their probabilities into the unchanged Site winner model. On 5,332 strict reads, Cross beat Peer on path Brier (.434915 versus .435140, paired series difference -.000399 to -.000068). Both smaller refits favored Cross over Peer, with the team interval touching zero. Cross did not clearly beat Frozen (.434974) or Site (.434874). Strict winner Brier was .137537 versus .137560 Site with interval -.000097 to +.000045. Removing the wrong player's support can degrade the model. The results do not establish that modeling support loss improves the existing forecast. Keep Site. Validation and independent confirmation remain closed.

## Update survivor state at the next observed kill

Run worldrefresh16.py on development. Move the forecast clock to the first unique opposing gun kill after the quarter-second read. Require it at ticks 33 through 127 relative to the original reference kill, still preplant, with stable aligned rosters before and after the loss and an available opposing pair. Predict the next unique directed kill through tick 128 or no unique reply. All comparisons know the observed kill, roles and remaining time. They are conditional forecasts on a selected sample. They cannot be compared directly with earlier unconditional scores.

Fixed keeps the original player features. Prior and One append survivor poses and status from 16 ticks or one tick before the observed kill. Update appends kill-tick values. State holds viewing angles at the original read while updating positions and status. Peer rotates angular changes among live teammates. The Site winner model stays fixed and integrates the known victim plus the forecast reply distribution.

On 1,282 strict reads in 987 rounds with 100 trades and 43 repeats, directed reply Brier fell from .317119 Fixed to .292221 Update. Update beat State (.311410) and Peer (.312118), with paired series intervals below zero. Both smaller refits also favored Update over Fixed and Peer. One already scored .292972. Most of the signal was present before the kill, so this does not establish a reaction to it.

Strict winner Brier fell from .132655 Fixed to .131085 Update (paired series difference -.002987 to -.000223). The smaller team and map refits favored Update over Fixed with intervals crossing zero. Update did not reliably improve winner prediction over One, State or Peer. Test against a direct winner refit with equally fresh features. Validation and independent confirmation remain closed.

## Matched winner refits at the observed kill

Run worldreplydirect16.py on development. Reuse the worldrefresh16 clock and folds. Base learns from the known victim, time and context. Update Direct adds both teams' surviving health, the killer's health and pooled range and angle features by side and killer role. Update Path fits the same inputs plus changes under the observed reply casualty in training, integrating over predicted replies at inference. The reply forecast itself retains individual directed edges, whereas the direct winner model sees pooled summaries. Update without a suffix retains the earlier Site outcome fit.

Across 987 strict development rounds, winner Brier was .134149 Base, .132445 Update Direct, .130955 Update Path and .131085 Update. The paired series interval for Path minus Direct was -.003520 to +.000653. Path also scored lower than Direct on team and map refits, with both intervals spanning zero. Rotating aim changes among live teammates gave .130961 and holding viewing angles fixed gave .130963 for the path model. The evidence does not isolate a winner benefit from fresh aim. These scores apply only after observing the kill. Validation and independent confirmation remain closed.

## Competing early and delayed replies

Run worldreplytime16.py on development. Evaluate 968 reads from 808 rounds with at least 32 ticks left after the observed kill. Classify the next unique directed gun kill as early (under 32 ticks), delayed or absent by the original horizon. Separate fits delayed edges first and models immediate replies conditional on no delayed event. Ordered reverses the order. Joint shares a single denominator across both timing bins and no reply, with opposing adjustments to edge scores from time, role and survivor features. Shared restricts those adjustments to time and role. Update fits any reply on the broader original training clocks and estimates timing conditional on a reply using eligible training events only. Clock, Role and Shrink vary that conditional timing fit. Fixed uses earlier features and a role-based timing split. Peer rotates angular changes. All winner forecasts use the existing Site head with the reply probabilities summed across timing bins.

Strict delayed-trade Brier fell from .046935 Separate to .044904 Joint (paired series difference -.003625 to -.000624). Both smaller refits favored Joint with intervals spanning zero. Update scored .044519 and Peer .044484 on this endpoint. Individual aim mattered more for identifying the timed shooter and victim, where Update scored .361681 versus .382820 Peer (difference -.030692 to -.010794). Joint winner Brier was .133988 versus .134588 Separate and .133994 Update. The strict interval versus Separate crossed zero. These forecasts apply after a kill on a different sample from the full reply study. Validation and independent confirmation remain closed.

## What kill-tick contact predicts about the reply

Run worldreplysight16.py on development. Keep the Update reply and conditional timing fits. Dry adds head or torso sight lines through the static mesh and their interaction with aim in both directions. Sight excludes approximate smoke occlusion. Flash also screens out raw flash duration at least 0.1, which may overstate impairment. Hit adds directed gun damage in the last eight ticks including the kill tick and the preceding 24 ticks. Full combines Flash and Hit. Peer substitutes the same shooter's contact with another live opponent where available. Older and Recent retain one damage window apiece. These are spectator proxies for possible contact. They do not measure perception.

Of 968 eligible strict reads, timed reply Brier fell from .361681 Update to .351946 Full (paired series difference -.019492 to +.001403). Both smaller overlapping refits improved with intervals below zero. Strict early reply Brier fell from .176918 to .167080. Delayed reply Brier rose from .232612 to .234198. Flash alone scored .352368 on timed replies, leaving little clear improvement from damage. The strict comparison to Peer also spanned zero.

Strict winner Brier fell from .133994 to .133375 with interval -.001734 to +.000340. Both smaller refits worsened. Delayed trade Brier worsened across all three splits. Test using the added cues only for the immediate reply and retaining a separate delayed estimate. Keep validation and independent confirmation closed.

## Use kill-tick contact only for immediate replies

Run worldreplymix16.py on development. Keep Full preserves every delayed shooter-target probability from Update. It divides the remaining mass between immediate replies and no reply according to Full conditional on no delayed reply. First preserves Full's immediate probabilities instead. Reverse adds new evidence to the delayed channel only. Identity preserves both timing totals and redistributes only immediate shooter-target identities. Fit Full learns an early model on training reads without a delayed event. All forecasts normalize before computing winner probabilities.

On 968 strict development reads in 808 rounds, Keep Full reduced timed reply Brier from .361681 to .350456 (paired series difference -.019759 to -.001811). Both overlapping team and map refits favored Keep Full with intervals below zero. Early directed reply Brier fell from .176918 to .165869. Delayed predictions stayed identical by construction. Identity alone reached .358925 and substituting contact with another live opponent scored .360338. These controls support a contribution from the specific pair. Adding damage to the sight and flash version did not reliably help.

Winner Brier moved from .133994 to .133436, with an interval spanning zero and small regressions on both smaller refits. Treat the improvement as evidence for forecasting timed replies only. Validation and independent confirmation remain closed.

## Separating who replies from whether anyone replies

Run worldreplyname16.py on development. Full here denotes Keep Full from the immediate reply study. Identity uses its conditional shooter and target shares with Update's total immediate probability. Timing uses Full's immediate probability with Update's shares. Both preserve delayed predictions. The event is a unique next directed gun kill within 31 ticks. Score both occurrence and the full distribution including no immediate event. Conditional identity scores normalize across candidate edges and are evaluated only where an immediate event occurred.

On 968 strict development reads, occurrence Brier fell from .079366 to .073790. Directed Brier was .176918 Update, .174162 Identity, .167680 Timing and .165869 Full. Full versus Timing had a paired series interval from -.004024 to +.000584. Much of the gain is in event probability. On 108 actual immediate replies, conditional pair Brier fell from .455848 to .420031 (interval -.079664 to +.013983). Both smaller overlapping refits favored Full with intervals below zero. On 62 events without recent gun damage between any surviving opponents the conditional difference remained uncertain. No new winner fit or causal claim. Validation and independent confirmation remain closed.

## First firearm damage among recently quiet pairs

Run worldnewhit16.py on development. At 16 ticks after the reference kill, exclude pairs with gun damage in either direction in the preceding 32 ticks including the read. Forecast the first unique directed firearm hit among remaining opposing pairs over the next 112 ticks. Multiple directed pairs at the earliest qualifying tick count as no unique hit. Damage to already active pairs does not stop the clock. Quiet pairs may have fought earlier or already be aiming at one another.

Base uses current range, aim, health, readiness and role. View adds smoke-adjusted sight lines and their interaction with aim. Motion adds forward and lateral movement since the reference kill. Change adds earlier sight lines, new lines and estimated smoke blockage. Gun adds recorded shots. Full also adds step events. Other substitutes added features from a different live opponent where possible. These demo cues do not establish awareness.

On 5,331 strict development reads, 1,959 had a qualifying hit. Directed pair Brier fell from .505664 Base to .484275 View, .482793 Motion and .481352 Full. Full beat Base and Other across all three splits with paired series intervals below zero. Motion improved on View in strict development (difference -.002609 to -.000291). Additional gains from gunfire or steps individually remained uncertain. The winner model trained with the first damage side and victim set, integrating their forecasts independently at inference. Full scored .137605 versus .137556 Site on the same eligible reads. Keep Site. Validation and independent confirmation remain closed.

## Projecting sight lines between mutually blocked opponents

Run worldblocked16.py on development. Restrict the worldnewhit16 race to recently undamaged pairs with neither direction clear at the read under the mesh and smoke approximation. Predict the first unique firearm hit among these pairs over the next 112 ticks. A hit may penetrate cover, so this endpoint does not establish that sight opened.

Frozen retains current and past observations, including movement and sound emissions. Full projects both players horizontally using the last quarter second of displacement capped at 65 units, testing sight at 0.25, 0.5 and 1 second. If an eye path intersects the mesh, reuse the last accepted offset. Hold smoke, stance and aim weights fixed. Reverse negates displacement. Swap borrows a live teammate's displacement when possible. Short and Long use only the first and last projection respectively. Eye paths do not guarantee legal foot placement or future visibility.

Of 5,326 strict development reads, 1,646 had a qualifying hit. Directed pair Brier fell from .469544 Frozen to .447771 Full (paired series difference -.027189 to -.016291). Reverse scored .470260 and Swap .464415. Both smaller refits also favored Full over all three controls with intervals below zero. The one-second projection alone reached .450418 versus .460808 for a quarter second alone. Individual motion through the map adds predictive information even when the estimated sight lines start blocked.

Winner Brier was .137724 Full versus .137622 Site with uncertainty spanning zero. Keep Site. These tests do not establish that a player noticed an opponent or that moving caused a win. Validation and independent confirmation remain closed.

## Separating the two movers and projecting teammate coverage

Run worldblockcover16.py on development. Baseline projects both players' movement for quiet pairs with mutually blocked sight. Push adds sight checks with only the proposed shooter moving, in both ray directions. Expose moves only the proposed target. Both includes the two sets of features. These are geometric probes of current motion and cannot identify who chose to initiate.

Full adds each side's count and aim-weighted sum of other living teammates with a projected line to the same opponent. Average over three horizons and also take the maximum when the focal pair has a projected opening. Static keeps helpers and their targets at current positions. Wrong substitutes coverage summaries from a different live opponent where available. The conditional direction score uses only reads with a unique qualifying hit and normalizes the model probabilities for the two directions of the observed pair. It diagnoses shooter choice separately from finding the pair.

On 5,326 strict development reads, directed pair Brier was .447771 Baseline, .448458 Both and .449800 Full. Adding coverage to Both also worsened the score on the smaller team and map refits. On 1,646 strict reads with a qualifying hit, conditional direction Brier rose from .219841 Both to .221525 Full (paired series difference +.000205 to +.003112). Full also lost to Static on direction. Winner Brier was .137749 Full versus .137622 Site. Keep the simpler movement projection and existing Site winner model. The failure of these coverage summaries cannot tell us whether teammates actually supported the play. Validation and independent confirmation remain closed.

## Which blocked pair engages and who hits first?

Run worldblockfactor16.py on development. Full is the original directed model with projected sight openings. Direction preserves each pair's total probability and fits a separate logistic model on training hits to choose the shooter from differences between the two directions. Light reduces regularization. Oriented uses attacker-first features. Pair instead fits unordered pair probabilities with symmetric averages and absolute differences while retaining Full's conditional shooter shares. Split combines Pair and Direction. Canonical uses attacker-first pair features. Occurrence changes only the probability of any qualifying hit.

Among 1,646 strict development reads with a qualifying hit, conditional shooter Brier improved from .219430 to .217282 with Direction. The paired series interval was -.004451 to +.000212. Both smaller overlapping refits favored Direction with intervals below zero. With 5,326 reads including misses, directed pair Brier barely moved (.447771 to .447661), and Split scored .448046. Unordered pair Brier worsened from .408895 to .409714 with Pair. Winner Brier was .137714 Direction versus .137724 Full, with uncertainty spanning zero. Keep the original projection and Site winner model. Validation and independent confirmation remain closed.

## Nested calibration for replay calls

Run worldblockcal16.py on development. Within each outer training fold, split by alternating sorted series IDs into two disjoint groups. Fit the blocked-pair model on each group to generate predictions for the other. Refit on the full outer training fold for evaluation. Calibrate the probability that the highest-scoring shooter and target are both correct. Read fits a regularized logistic intercept and slope on all eligible inner reads. Tail uses only reads above the raw threshold. First uses only the first crossing per round. Offset changes only the intercept on those same crossings. All models report confidence for identical calls selected by raw scores.

At the first 40% crossing, strict development call Brier fell from .252892 to .242649 with Read (paired series difference -.018750 to -.002281). Read also improved at 30% and 50%, with strict intervals below zero. The smaller team and map refits favored Read at all three thresholds, with the map interval spanning zero at 50%. First gave .244285 at 40% and did not clearly separate from Read. The inner models have less training data than the evaluated models. This is a calibration diagnostic for selected calls only. No change to winner prediction. Validation and independent confirmation remain closed.

## Selecting calls with at least half a second of lead

Run worldblocklead16.py on development. Keep the blocked-pair model's highest-scoring directed pair per read. Train call selectors on predictions from two inner series groups within each outer training fold. The target requires both players correct with first damage at least 32 ticks away. Raw uses unrestricted confidence as a ranking reference. Score fits a logistic model to that logit alone. Project adds projected visibility and aim interactions. Direct also includes current proximity and aim in both directions. Strong increases its penalty. Conditional multiplies score-based correctness by a timing probability learned on correct names. Joint uses the full Direct inputs for both factors.

Strict development read Brier fell from .076917 Score to .075341 Joint (paired series interval -.002467 to -.000679). Both smaller refits favored Joint with intervals spanning zero. Read Brier is round weighted. The replay comparison uses the first crossing of each retrospective peak cutoff and reports negative qualifying hits per eligible round with selections fixed during series resampling. Lower is better. No winner refit or change to the player advice policy. Validation and independent confirmation remain closed.

## Ranking every eligible pair for advance warning

worldblockrank16.py uses the same blocked-pair first damage task at +16 ticks. A hit requires the correct ordered pair and 32 to 112 ticks of warning. The direct model treats faster damage as no qualifying event. The two-stage model (all) multiplies each pair's unrestricted probability by a delay probability fitted on training events. Short restricts timing features to projection, distance and aim with intercept. Fixed removes projection from timing alone. Blend averages direct and all. Locked keeps the unrestricted top pair. Joint repeats the prior nested top-pair calibrator.

Across strict development reads the two-stage model improved multiclass Brier over direct from 0.41882 to 0.40782 (paired series interval for difference -0.01377 to -0.00824). Removing projection from timing cost 0.00459. The advantage over direct also held on overlapping team and map refits.

For replay selection keep joint. At 10% coverage of 1,729 rounds it scored 48 hits in 173 calls against 40 locked, 36 all and 32 direct. All expected 63.7 hits and delivered 36 with median 0.77 s lead. Another 27 were correct but late warnings. Among nine changed picks on selected reads only one rescued a hit and three lost one. This comparison holds reads fixed while locked can also change which reads cross threshold. Team and map refits gave all 17 and 16 hits against 15 each for joint in 76 calls, with intervals spanning zero. Series intervals for negative hits per round condition on fixed selections. Coverage thresholds use offline round maxima. No validation, independent confirmation, causal interpretation or winner improvement claimed.

## Linking first damage to both players' survival

worldhitfate16.py reuses the full new damage race at +16 ticks through +128. Fit the damage model conditional on observed casualty sets in training. At prediction integrate over all 56 possible sets of zero, one or two victims using the existing two-kill forecast. No observed future enters held-out features. Counts uses casualty totals per side. Victim adds membership of the target. Both also includes the shooter and joint membership. Swap refits using the next living teammate on each side, retaining lone survivors. Independent uses the old damage forecast for every set.

The nine outcomes are no qualifying first damage or damage by either side crossed with neither, target only, shooter only or both among the first two gun casualties. Strict development Brier across 5,331 reads fell from 0.525999 independent to 0.509466 counts, 0.499576 victim and 0.496514 both. Swapping live teammates scored 0.508131 (both minus swap paired series interval -0.015124 to -0.008185). The advantage over swap persisted in overlapping team and map refits. For the exact ordered damage pair alone, 0.477874 versus 0.481352 independent remains uncertain (difference -0.007104 to +0.000219).

Only 88 reads had both players in the casualty set. That event can involve unrelated kills in either order. Its binary Brier slightly favored victim alone. The richer winner head integrates a separate shift for each damage outcome, scoring 0.137692 against 0.137564 with just damage side and 0.137556 for Site. Keep Site. Next separate an actual teammate killing the shooter after a kill from coincident deaths. Development only, with validation and independent confirmation closed.

## Ordered trades before either kill

worldordertrade16.py forecasts at +16 ticks through +128. A trade requires a unique enemy gun kill followed by a second unique enemy gun kill of the first shooter by the victim's teammate. Another opposing kill elsewhere counts separately. The label describes order and identity only. In 5,332 strict development reads, 132 trades and 58 other opposing replies occurred.

Keep the first race fixed. Base uses the original second race over surviving actors. Role adds indicators for opposing side, same shooter and trade. Contact adds trade interactions with distance, responder health, aim and flash-screened smoke-aware lines. Swap substitutes the responder's contact features against the next live opponent if available. Integrate over no kill, each single kill and all valid ordered pairs. Sequence Brier scores this entire distribution. The auxiliary comparison uses the same predicted casualties without a trade term in the winner regression. The ordered head adds a signed trade term, integrating its effect over predicted trade paths. Direct uses current context and site features with no casualty changes, so it lacks the individual edge detail available to the races.

Contact trade Brier was .025503 versus .025614 Base (paired series interval for difference -.000652 to +.000415). Team and map refits favored Contact with intervals spanning zero. Sequence Brier worsened from .434874 to .435298. Winner Brier was .137565 versus .139497 Direct, .137574 auxiliary and .137560 Site. There is no clear gain over Site. All work remains exploratory on development.

## Was a teammate already damaging the killer?

worldpretrade16.py evaluates the next unique gun kill after an observed kill with at least 32 ticks remaining. At the earliest eligible observation per strict development round, a surviving teammate had damaged the killer in the preceding 1–32 ticks in 19 of 808 rounds. Six of those 19 had a return kill within 31 ticks and five of the six finishers had already damaged the killer. Four more rounds had only same-tick damage, with three immediate trades. Among the other 785 rounds, 30 had an immediate trade. The sample is small and visibility, proximity and remaining health can all affect these rates. Absence of damage does not imply absence of engagement.

Across 968 reads the prior model adds directed damage flags for 1–8 and 9–32 ticks and interactions with targeting the killer to the flash-screened sight model. Hold delayed probabilities fixed as in worldreplymix16. Swap uses a live teammate's damage where possible. Incoming reverses direction. Same uses only the kill tick. All adds that tick to prior. Full retains the older bidirectional damage amount model. The early trader score distinguishes the responding player and includes no immediate trade.

Strict timed edge Brier improved to .349103 versus .351530 Flash (paired series difference -.005118 to -.000080) and .350456 Full (interval crosses zero). Early trade Brier .034535 beat Swap .035353 on strict but worsened against Swap and Flash on both overlapping refits. Those refits had only four prior cases on earliest observations. Winner .133331 versus .133436 Full remains uncertain. Keep the existing model. Validation and independent confirmation remain closed.

Calls take the first crossing of an offline threshold over all eligible reads, which can select a later kill than the descriptive table. At 10% coverage Prior had 32 hits and 49 false alarms against 28.8 expected hits. Median lead .195 s, with 11 hits at least .25 s early. Flash had 33 hits.

## Gunfire before the observed kill

worldfiretrade16.py adds shooter aim at -16 and -1 ticks to Prior from worldpretrade16. Fire adds a gunfire flag in ticks -16 to -1 and its interactions with both aim scores. Older shifts the flag to -32 through -17. Peer substitutes a live teammate's flag where possible. Steps adds the candidate responder's own footstep flag in the recent window and its interaction with aim at -1. The models retain the same delayed probabilities and Site winner head.

At the earliest eligible observation in 808 strict development rounds, 13 of 39 immediate trade finishers fired recently and aimed within five degrees of the killer at tick -1. Eight of those 13 had no recorded damage to that opponent in the preceding 32 ticks. The aligned count was 10 at three degrees and 14 at ten degrees. Shot direction at discharge is unknown. Activity groups prioritize any surviving teammate's prior damage, then aligned fire, other fire and quiet. Finisher counts describe the actual trader separately.

Across 968 reads, timed edge Brier was .349395 Fire versus .349103 Prior. Winner Brier .133388 versus .133331 Prior. Neither improved reliably. Adding steps lowered immediate trade Brier from .034739 to .034085 and both overlapping refits favored Steps, but all three paired series intervals crossed zero. At 10% offline coverage Steps caught 38 trades in 81 calls versus 33 Fire, with 43 false alarms and 29.2 expected hits. Median lead .234 s. Only 17 hits had a quarter second of warning. Team and map refits yielded just one and zero additional hits. Test movement and time-shift controls before attributing value to step events. Development only.

## Does the responder's movement explain the step signal?

worldsteptrade16.py uses horizontal displacement from 16 ticks to one tick before the observed kill. Move adds speed, approach toward the candidate target and unsigned lateral motion, each with an aim interaction, to Fire. Speed keeps just speed and its interaction. Both adds the responder's recent step event and its aim interaction to Move. Older shifts steps back 16 ticks. Peer substitutes another live teammate's flag where available. Target uses the opponent's flag. Wrongmove projects a live teammate's displacement onto the original pair's axes while retaining the responder's step flag.

The step flag tracked horizontal speed. At each round's earliest eligible observation, 14 of 746 potential responders below 80 units/s had steps versus 565 of 898 at or above 160. These counts are player opportunities clustered within rounds. Across 968 strict development reads immediate trade Brier was .034739 Fire, .034085 Steps, .033643 Move and .033650 Both. The paired series interval for Both minus Move was -.000800 to +.000825. Older, peer and target substitutions were also inconclusive. Steps added one hit over Move at 10% coverage, for 36 hits and 45 misses with 30.0 expected hits. Median warning was .234 s. Only 16 hits had at least .25 s lead. The team and map refits added zero and lost one respectively.

Move improved winner Brier from .133388 Fire to .132971 (difference -.000917 to -.000014). Both overlapping refits favored Move but intervals crossed zero. Adding steps yielded .132941 with no clear further gain. This is an exploratory comparison after many tests on observed kills. The model does not establish whether anyone heard a step. Keep validation and independent confirmation closed.

## Whose motion matters at a trade?

worldreltrade16.py compares horizontal displacement over ticks -16 to -1 before the observed kill. Move uses the potential responder. Target uses reversed opponent motion. Relative subtracts target displacement from responder displacement before computing speed, closing and lateral features. Separate gives each player their own terms. Swaps substitute a live teammate's motion on one side when possible while keeping the original pair axis and aim.

On 968 strict development reads, immediate trade Brier was .033643 Move, .035152 Target, .034046 Relative and .033866 Separate. Relative beat Target (paired series interval -.002243 to -.000066), but swapping target motion scored .033350. No robust evidence that the specific opponent's motion helps. Relative yielded 34 hits in 81 offline calls versus 35 Move. It expected 29.3 hits with 47 false alarms and .211 s median lead among hits. Only 13 hits had at least .25 s warning.

Matched winner regressions use the same context, post-kill site features, health, timing and best aligned pair features for each side, the killer and possible traders. Direct predicts the winner. Path adds training casualty changes and integrates predicted replies at inference. Fixed uses the same Path coefficients with Fire probabilities instead. Site is the earlier winner fit using predicted casualties without these new pooled inputs. The reply model still evaluates all directed edges.

Relative Path improved over Direct (.140845 versus .142882), with an interval crossing zero on strict and below zero on both overlapping refits. Fixed scored .140828. Site with Relative scored .133373 and Site with Move .132971. The extra pooled inputs hurt more than the modeled transition helped. Retain the simpler Site head for this sample. Validation and independent confirmation remain closed.

## Compact team differences at an observed kill

worldpooltrade16.py compares per-team summaries over directed survivor pairs. Contact weights combine a flash-screened line through smoke and geometry, aim alignment and proximity with positive floors. Take each side's weighted mean of that score, screened aim, prior damage flag, gunfire, speed, approach and lateral motion. Subtract the second side's mean from the first. Best uses each side's highest scoring pair and Uniform gives each pair equal weight. Health includes surviving HP difference, signed killer HP and signed kill time. Base retains context and the first casualty's site features. Added fields use variance-scaled penalties 30 (Weak), 120 (Contact, Health, Best, Uniform and Lean) or 480 (Strong). Lean retains only the first two contact fields plus Health.

Direct predicts the winner at the observed kill. Path adds changes from another casualty during fitting and averages over Move reply forecasts at inference. Fixed uses those same coefficients with Fire forecasts. Site uses the existing broader winner fit with Move probabilities. These comparisons reuse 968 development reads in 808 rounds with at least half a second remaining.

Weak Path scored .131770 versus .132598 Direct, .132172 Fixed and .132971 Site. Its paired series difference interval versus Site was -.004450 to +.002287. Team and map refits also favored Weak Path over Site by .002018 and .003962 with intervals crossing zero. At penalty 120, Contact Path beat Base Path by .001302 (interval -.002292 to -.000295) but scored .132600 versus .132418 Uniform and .132499 Best. Weighting alone has no established advantage. Next isolate feature groups at equal penalty 30 and test live swaps. No change to the underlying replay calls. Validation and independent confirmation remain closed.

## Equal penalties and live teammate reassignment

worldpoolablate16.py holds the variance-scaled penalty at 30 for every feature group. Contact reproduces Weak from worldpooltrade16. Refits omit feature groups from the winner regression only. NoAim still uses the original contact weights. NoHealth removes the HP difference, signed killer health and signed elapsed time. Shooter and Target rotate the corresponding endpoint to another live teammate where available, keeping weights and reply forecasts fixed. All reassigns all seven pair fields, Action reassigns damage, gunfire and motion, and Motion reassigns only displacement features. The permutations preserve each side's uniform averages by assertion.

Uniform Path scored .130958 on 968 strict development reads versus .131770 Contact, .132216 matched Direct and .132971 Site. Both smaller overlapping refits also favored Uniform over Contact and Site. All three paired series intervals versus Site crossed zero (strict -.005251 to +.001410). Holding Uniform coefficients fixed and using the Fire reply probabilities instead of Move cost .000427 on strict (paired interval .000013 to .000949), with uncertain differences on the smaller refits.

Removing the HP difference cost .000910 under Contact. Removing damage cost .000347. Both worsened in all three splits, though strict intervals included zero. Reassigning just motion to another shooter or target improved the point estimate in all three splits. These results support testing broader team summaries and give little evidence that the winner head uses the correct player's movement. The directed reply model still sees individual players. This test changes no commentary thresholds or calls. Validation and independent confirmation remain closed.

## Survivor health and patterns of recent damage

worldpoolhp16.py extends Uniform with live player count difference and the difference in lone survivor indicators after the observed kill. Controlled retains the share of directed survivor pairs with gun damage in the preceding 32 ticks, excluding the kill tick. Damage adds the difference in raw counts of those pairs, pairs of teammates damaging a common target, and pairs of opponents damaged by one shooter. These count distinct player connections, irrespective of shots or HP lost. The vulnerability test weights pressure and hits by how far below team mean HP the target is. Swapped uses a living teammate's HP where possible.

Across 968 strict development reads in 808 rounds, Controlled scored .130480 versus .130958 Uniform. Removing the damage share worsened Controlled to .131266 (paired series interval for Controlled minus removal -.001410 to -.000198). Both smaller overlapping refits favored keeping it with intervals crossing zero. Adding health variance, low HP counts and minimum HP together worsened the point estimate on every split.

Damage Path reached .129942 versus .131034 matched Direct, .130390 Fixed and .132971 Site. Both smaller refits favored Damage over Site, but all three intervals crossed zero (strict -.006251 to +.000493). Raw pair count alone reached .130071, while common-target focus alone scored .130438. These results leave the value of concentrated fire uncertain. Winner changes leave replay calls unchanged. No validation or independent confirmation was opened.

## When and how much damage survivors dealt

worldpoolclock16.py uses the observed kill as time zero. For each surviving enemy pair, count gun damage events and sum recorded HP damage in ticks 1–16, 17–32 and 33–64 before that kill. Exclude the kill tick. The primary summary is the difference between sides in damage dealt, both raw and divided by the number of surviving cross-team matchups. Verify that positive totals over ticks 1–32 reproduce the previous distinct pair flags. Keep Move reply probabilities and change only the winner inputs.

On 968 strict development reads, adding HP damage over ticks 1–32 to the Damage model gave winner Brier .129610 versus .129942 previously, .129864 adding event counts and .129932 adding separate quarter-second amounts. The paired series interval for the HP addition crossed zero. Adding only older HP damage to Damage worsened Brier to .130420. Matching HP damage to pair pressure and reciprocal hits scored .130089 versus .129611 after reassigning targets to live teammates while preserving outgoing totals. No clear evidence here that the precise pairing adds value.

The HP model scored .130635 with a matched direct head and .130066 with Fire reply probabilities. Its difference from Site (.132971) was -.003360 with paired series interval -.006386 to -.000022. Map and team refits favored the HP model with only the map interval below zero. This comparison follows extensive development selection and uses overlapping samples. It warrants a sensitivity check on series and time before drawing conclusions. No change to spectator calls. Validation and independent confirmation remain closed.

## Series sensitivity and calibration after kills

worldpoolstable16.py reuses held-out development predictions from the HP clock experiment. Give each round unit weight, divided across its eligible reads, then repeat at the earliest and latest eligible kill per round. Differences always subtract the named model from PlusHP Path. Series deletion and trimming remove evaluation contributions with predictions fixed. They do not retrain the models. Intervals resample whole series 20,000 times with no adjustment for model selection.

On strict development, PlusHP beat Site in 39 of 59 series. Its Brier advantage of .00336 ranged from .00272 to .00398 when dropping one series. Removing the three largest favorable contributions together left .00174. With one early read per round Brier was .13754 versus .14123 Site across 808 rounds. At the last read it was .12177 versus .12499. The gain over Damage alone shrank to .00003 after trimming its three largest favorable series. At the first read trimming reversed the smaller advantage over matched Direct.

Log loss improved from .41143 Site to .39983 PlusHP, and average probability bias fell from +.01708 to +.00905. Ten equal-width bins gave higher expected calibration error, .03671 versus .03115. The descriptive logistic calibration slope of 1.177 suggests predictions may be too close to even odds. No probabilities were adjusted here. Test calibration on training series only before changing the model. Validation and independent confirmation remain closed.

## Calibrating on inner training series

worldpoolcal16.py holds out 30% of available training series inside each outer fold, refits reply, delay and winner models without them, then estimates a logit multiplier on those series. The multiplier minimizes weighted log loss, bounded from .5 to 2. Shrink adds a quadratic penalty of 25 times squared distance from one. Scale has no penalty. Each multiplier applies to the corresponding full outer fit. Site and Direct receive the same procedure. A repeated outer fit in each split checks predictions against the parent pipeline. Raw Brier, log loss and ten-bin calibration error reproduce the stability audit.

On strict development the unpenalized multiplier varied from .848 to 2 and worsened Brier from .129610 to .130765 despite reducing ten-bin calibration error from .03671 to .03312. Shrink averaged 1.060 and scored .129441 with log loss .398454 versus .399831 raw. Its Brier difference interval was -.000850 to +.000553. Team refits were flat and maps improved slightly. Equally adjusted Site scored .132850 and Direct .130679. Neither comparison excluded zero on strict. Keep raw probabilities pending a check across multiple inner partitions. All results are exploratory on development. No independent confirmation, validation or changes to replay thresholds.

## Three-way inner calibration

Run worldpoolcal16.py --groups 3. Partition each outer training pool into three disjoint groups of series. Refit the reply timing, casualty and outcome models excluding one group at a time. Every eligible training read contributes one held-out probability to its outer fold's calibration fit. Assert these reads have zero training weight in both reply and Site fits. Apply each learned multiplier to its full outer fit. The original 30% holdout remains the default.

On 968 strict development reads, Scale multipliers ranged from 1.029 to 1.365 versus .848 to 2 previously. Ten-bin expected calibration error fell from .03671 raw to .01630 Scale and .02740 Shrink. Scale log loss fell from .39983 to .39654. Team refit calibration error rose from .04973 to .06238 with Scale. This bin-based result is sensitive to small samples and bin boundaries.

Shrink Brier was .129203 versus .129610 raw (paired series difference -.001331 to +.000506), .130398 equally calibrated Direct and .132636 equally calibrated Site. Both overlapping refits favored Shrink over raw with intervals crossing zero. The map refit favored Shrink over calibrated Site and Direct with intervals below zero. No selection on independent data. Keep these adjustments experimental and check the effect of calibration on high-confidence replay calls. Validation and independent confirmation remain closed.

## First high-confidence winner call after a kill

worldpoolcalls16.py uses three-way inner calibration and selects the first eligible kill per round whose predicted winner probability reaches a threshold. Remaining time to recorded round end is evaluation only. Budget thresholds derive from offline round maxima. Paired differences count events per eligible round for PlusHP Path Shrink minus each reference, resampling series 10,000 times with fixed selections.

At .90 on strict development, Shrink made 337 calls in 808 eligible rounds. It got 327 right versus 322.1 expected with 17.59 s median lead. Raw got 283 of 288 right with 15.18 s median lead. Shrink had 203 correct calls at least ten seconds early versus 167 raw, but also ten errors versus five. Both smaller overlapping refits showed more correct calls and more errors. Matched Direct got 326 of 337 right, with 201 correct at least ten seconds early. The paired difference in early successes per round against Direct spanned -.00798 to +.01281.

At matched offline budgets of 81, 202 and 404 calls, Raw and Shrink each scored 81, 200 and 383 hits respectively. The calibration changed coverage at a fixed threshold without improving hit counts at these fixed budgets. These are selected post-kill situations. Test whether survivor counts already make most calls obvious. No validation or independent confirmation.

## Close rounds and the limits of high-confidence calls

worldpoolmargin16.py trains count and health baselines on the same post-kill folds with three-way inner shrink calibration. Count sees both live counts, their difference scaled by the square root of total survivors and lone survivor indicators. Health adds side totals and mean survivor HP. Close means equal counts or a one-player margin at that read. Score each stratum with equal round weight. A round can have multiple margins. For alerts, classify the first crossing globally by the margin at that instant. Health and direct hit columns use the selected model's exact reads.

On strict development, 295 of 337 PlusHP Path calls at .90 came with a margin of at least two survivors. Only three had equal numbers and none favored the outnumbered side. Health and matched Direct each also got 327 correct when evaluated at those 337 moments. On wide margins Path Brier .06199 was nearly identical to Health .06196.

Over 548 close reads in 482 rounds, Path scored .18322 versus .20103 Count, .19360 Health (paired series difference -.01857 to -.00215), .19027 Site and .18550 Direct (difference -.00569 to +.00134). Both overlapping refits favored Path over Direct with intervals below zero. With equal numbers alone, Path scored .22687 versus .24165 Health. At .70, 58 calls came with equal numbers, 42 correct versus 37 from Health at the same reads. The model expected 45.4. Development only. The comparison against Direct leaves the additional contribution of predicted replies uncertain.

## When close-round predictions disagree

worldpoolflip16.py selects the first eligible observation per round within each margin, reference and rule. Flip requires opposite favorites. Flip60 additionally requires at least .60 confidence from Path. Shift thresholds are absolute probability differences between models at the same instant. Raised denotes the side assigned higher probability by Path than by the reference. Intervals resample series 10,000 times at fixed predictions and selections. Empty groups are omitted. Different rules can select different reads.

At the first close observation in each of 482 strict development rounds, Path got 340 right versus 325 Health, 338 Direct and 342 Site. On the first disagreement against Health in 95 rounds, Path won 58 to 37. At equal live counts it won 52 to 31. With a one-player margin it lost 6 to 7. These separate strata can include the same round. At Flip60 against Health, Path had 25 hits from 32 calls with 21.3 expected and 38.95 s median lead. Overlapping team and map refits returned 10/16 and 11/17.

Against matched Direct the first disagreement favored Path 13 to 9 (Brier difference interval -.0803 to +.0463). Against Site it lost 28 to 33 despite better Brier on the first close reads. For the 180 rounds where Path and Health differed by at least ten percentage points, the side Path raised won 63.9% versus mean estimates of 66.0% Path and 49.0% Health. Development selection limits generalization. No validation or independent confirmation.

## Which signals change the favorite at equal numbers?

worldpoolreason16.py scores raw probabilities. Positive calibration multipliers preserve favorites, so the first disagreements against Health exactly reproduce the prior selection. Use the same observations for every comparison. Cost is alternative minus full Brier with a paired series bootstrap. Winner refits omit specified pooled fields or explicit bombsite features. Omissions leave inputs to the reply race unchanged. NoEarly, NoLate, NoTrade and NoReply transfer the affected probability to no further casualty without retraining. Untimed uses the original Move reply distribution before delayed probabilities are replaced. These are model diagnostics, not interventions on players.

At the first equal-count observation in 263 strict development rounds, Path got 161 right. Removing immediate replies changed 12 picks. Including them corrected ten and spoiled two, lowering Brier by .00392 (interval .00020 to .00825). The smaller overlapping team and map refits gained three and zero correct picks respectively, with both Brier intervals spanning zero. Removing pooled damage increased strict Brier by .00438. Untimed changed only two favorites and had slightly lower Brier, so evidence for the explicit timing adjustment is weak.

On the 83 equal-count disagreements with Health, removing explicit site features changed 29 favorites, immediate replies 11 and pooled damage three. Full got 52 right versus 45 without immediate replies, 46 Direct and 56 with the older Site head. Selection depends on the full prediction. Check the first equal-count reads independently of disagreement before attributing gains. Validation and independent confirmation remain closed.

## Immediate reply roles and a missing shooter dependency

worldpoolroles16.py uses the first observation per round in each survivor margin. The four exclusive immediate reply roles are a trade on the observed killer, a repeat kill by that killer, a kill by their ally, or an opposing kill on someone else. Removing a role shifts its forecast mass to no further casualty. Cost is alternative minus full Brier. For an additive decomposition of the gain over no early replies, multiply each role's change in win probability by twice the label minus the full and no-early probabilities. This allocates cross terms equally. The sum is checked per observation. Blank columns denote inapplicable diagnostics.

Across 263 equal-count development rounds, trade forecasts contributed .002342 of .003919 Brier improvement, allies .001304, other opposing kills .000682 and repeats -.000409. Only 17 immediate trades and zero immediate repeats occurred. Trade and repeat estimates reversed direction on both smaller overlapping refits. Avoid ranking roles from this sample.

Rotating immediate victim probabilities among living teammates without changing the casualty side worsened winner Brier by .002023 (paired series interval .000783 to .003309). Team and map refits worsened by .002691 and .002811 with intervals above zero. Rotating the shooter worsened immediate pair Brier by .05740 but left winner probabilities identical by construction. The winner head integrates over casualties and loses the identity of the shooter at this stage. Using delayed pair shares at fixed immediate mass cost .00235 winner Brier, falling to .00009 when also preserving casualty side. These tests change predictions after fitting. They do not estimate the causal impact of a player. Development only.

## Keeping the reply shooter in the winner fit

worldpoolshooter16.py refits PlusHP Path with an additional term for the predicted reply shooter. Center each candidate's features against the live teammates who could shoot the same target and orient by side. State includes HP, repeat killer role, flash proxy, gunfire and speed. Duel uses screened aim in both directions, recent damage and proximity. Danger aggregates estimated access and aim involving other surviving opponents. Full combines them. Timed fits separate coefficients before and after half a second. During training only, select the actual reply edge if one exists. At prediction integrate all directed edges and no reply. Swaps rotate the predicted shooter within side for each target and time bin, keeping casualty probabilities fixed. Wrong refits on rotated shooter features. The empty feature model reproduces the original winner probabilities even after a swap.

At the first equal-count observation in 263 strict development rounds, Full shifted win probability by 1.81 percentage points on average under shooter swaps. Full scored .226496 versus .228387 swapped, .227083 original and .229217 Direct. The interval versus the original was -.003632 to +.002499. Full corrected four original favorites and spoiled six. Timed scored .228048. Across first eligible reads in all 808 rounds, Full worsened Brier to .137769 from .137539. Both smaller overlapping refits also worsened on that scope. Keep the original winner head. The new fit responds to who shoots, but there is no reliable accuracy gain. Validation and independent confirmation remain closed.

## Will the reply shooter die next?

worldpoolthird16.py forecasts from an observed kill. For each candidate reply in the existing horizon, the new event requires that reply's shooter to be the victim of the next unique opposing gun kill within two seconds after the reply. Ties count as absent. The event is impossible if no opponents remain. Verify actual reply identities against the absolute gun log. A conditional model learns on observed feasible replies. Integrate the predicted early and late reply probabilities over all pairs at inference. The winner fit adds a signed term for the extra casualty. The observed diagnostic uses the true reply identity and timing bin only for conditional scoring.

Of 968 strict development reads, 234 had a reply, 218 left another opponent and 26 met the new endpoint. Shooter state, other opponents' proximity, screened aim, gunfire and damage gave conditional Brier .107202 versus .109004 with counts, role and timing alone. The two smaller overlapping refits disagreed on direction. Before seeing the reply, full event Brier was .027035 versus .027121 base and .027301 after rotating the shooter risk among teammates. Intervals spanned zero.

Round winner Brier .129564 versus .129610 PlusHP Path (difference interval -.000270 to +.000205) gives no clear reason to change the model. At 10% offline coverage the first threshold crossing yielded 5 hits in 81 calls with 8.1 expected. Only three successes had a second of lead. Development only. Validation and independent confirmation remain closed.

## Damage before a return kill

worldreturnhit16.py separates the probability of the reply shooter taking opposing gun damage in the next two seconds from the probability of becoming the next unique opposing gun casualty given that damage. Damage includes the lethal hit. For each predicted early and late reply, multiply these fitted probabilities before marginalizing over predicted pairs. Actual reply identity, timing and damage select training examples and conditional diagnostics only. The prior independent kill forecast reproduces the previous call counts.

Across 968 strict development reads, 218 replies left an opponent alive and 43 shooters took damage within two seconds. Of these, 26 were the next gun casualty. In 32 cases damage preceded the next opposing gun kill or there was no such kill in the window. Eighteen of those 32 converted. On all 43 damaged cases the detailed conversion model scored .265648 versus .301155 basic and .308163 after swapping shooter forecasts. Even the detailed score exceeds the .25 loss of a constant half probability. Conditioning on future hits cannot support a live call.

Before the reply, incoming damage calls hit 12 of 81 with 14.0 expected and 1.42 s median lead among hits. The lethal sequence hit 6 of 81 versus 5 previously. Joint lethal Brier .027032 versus .027035 was essentially unchanged and both smaller refits worsened. Winner Brier .129571 versus .129564. No promotion. Validation and independent confirmation remain closed.
