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

## Transfer from observed killers to anticipated reply shooters

worldreturntransfer16.py asks whether a shooter becomes the next unique enemy gun casualty within two seconds. For the source task use the observed killer with all surviving opponents. For the target task use each hypothetical reply shooter with the hypothetical victim removed. Share counts, shooter state and aggregate threats, omitting explicit role and delay in the matched local and transfer variants. Source and target can share training rounds and use the same fold weights. The source measures state at the first kill while the target freezes state before the reply. This tests transfer across different decision times. It does not establish what a player perceived or whether another decision would have saved them.

Strict development had 142 source events across 968 reads, versus 26 target events across 218 feasible observed replies. Conditional Brier fell from .107434 local to .098799 pooled and .098387 source only. Before observing the reply, event Brier fell from .027017 local to .026090 pooled and .026016 source only. Rotating pooled risk among live teammates gave .027375. The series interval for pooled minus local was [-.002429, +.000238]. The smaller team and map refits agreed on conditional improvement but disagreed before the reply.

Pooled winner Brier .129474 versus .129564 local remained uncertain (difference interval [-.000206, +.000022]). At 10% offline round coverage pooled hit 8 of 81 versus 5 local, with 9.55 expected, median successful lead 1.34 s and five hits at least a second early. The 73 false alarms rule out commentary deployment. All seven reference call tables reproduced. Next isolate incoming fire, proximity and shooter health in source-only transfer and test a counts-only control. Development only. Validation and independent confirmation remain closed.

## Which cues transfer across gun kills?

worldreturncue16.py holds the reply probabilities and winner head fixed. Train return risk on observed killers only. Add each feature group separately to survivor counts, omit it from the full model during fitting, or replace only that group at inference with a live teammate's values against the same proposed victim. The seven groups cover HP, flash duration, firing and speed (motion), proximity, screened sight and aim, remaining opponents firing, and recent damage from those opponents. The opponent firing count is invariant under this swap. It carries no information about whom they targeted.

Among single additions, sight and aim gave the largest strict reduction in advance return Brier, from .026699 to .025702 across 968 reads (series interval for change -.002367 to +.000051). Both smaller refits favored this addition. Giving the full model a teammate's sight and aim instead raised strict loss from .026016 to .027247. The interval for correct minus swapped was [-.002635, -.000076], exploratory across many comparisons. This swap effect was close to zero in both smaller refits and reversed sign on maps. Estimated sight uses geometry, smoke and flash proxies. It cannot establish awareness.

At 10% offline coverage counts plus sight hit 8 of 81 versus 6 for counts. Expected hits were 9.88 and six successes had at least a second of lead. With 73 false alarms, withhold the call. Full versus counts winner change was -.000089 with interval [-.000253, +.000059]. Next split opposing aim from the shooter's own aim and test whether exposure is new or sustained. Development only. Validation and independent confirmation remain closed.

## Who has the angle?

worldreturndirection16.py traces sight lines at the kill and 16 ticks earlier, with smoke and flash screening at each clock. For a candidate reply, remove its hypothetical victim and sum exposure to the remaining opponents. Compare incoming and outgoing aim while retaining the same incoming sight count. The two snapshots cannot establish continuous visibility or what players noticed.

Incoming aim scored .025608 versus .025895 outgoing on 968 strict development reads. Both smaller refits favored incoming aim, though the strict series interval for the difference was [-.000679, +.000074]. Swapping the incoming forecast among live teammates raised loss to .027297. Separating newly open and previously open lines gave .025705 versus .025702 for current bidirectional features alone. Winner Brier was .129485 incoming versus .129515 outgoing. The eight correct incoming calls out of 81 leave too many false alarms for commentary.

## Does another teammate cover the threat?

worldreturncover16.py computes how many other live teammates have a screened line to each threatening opponent and how closely they aim. For each proposed reply exclude the victim. Compare the sum of matched threat and support products with its expectation under uniform reassignment of support among remaining opponents. This preserves both totals. The difference vanishes when at most one opponent remains. All models use the same reply probabilities and winner head.

Adding support and alignment improved strict return Brier from .025608 to .025532 across 968 reads. The stronger comparison against expected overlap scored .025532 versus .025593 (series interval for the difference [-.000198, +.000044]). Both smaller refits favored alignment, but all three intervals included zero against expected overlap. Conditioning on the observed reply reversed the strict advantage by .000282. Winner loss increased by .000005 versus expected overlap. At 10% coverage aligned forecasts hit 8 of 81 with 10.2 expected and 1.34 seconds median lead on hits. No evidence yet that the teammate caused a save. Next test whether a teammate turns toward a newly exposed threat after the initial kill, with a control for preexisting aim. Development only. Validation and independent confirmation remain closed.

## Does a teammate turn toward the newly exposed opponent?

worldcoverturn16.py forecasts a surviving teammate's view change in the quarter second after a gun kill. Pair each teammate of the killer with each surviving opponent at least ten degrees off the teammate's aim. Freeze locations at the kill. Count success when the teammate is alive at +16 ticks and the angle to that frozen point has fallen by at least ten degrees. One turn can satisfy multiple pairs. Future state enters the label only. The wider sample includes late kills because the fixed follow-up comes from the kill cache. The 35 pairs without positive teammate HP at follow-up count as failures.

The baseline uses current aim, shooter state, distance and the previous quarter second of angular change. Add the teammate's own screened line, then the opponent's screened line and aim toward the killer, including whether access opened between snapshots. As a control rotate the opponent within its surviving team, retaining the same opponent if alone. The demo estimates access through geometry, smoke and flash information. It cannot establish perception or intent.

Across 1,219 strict development reads in 967 rounds, 897 of 8,465 pairs met the target. Of 168 pairs with newly open opponent access to the killer, 26 met it versus 18.1 expected from the baseline and 23.3 from the threat model. These descriptive subgroup counts weight pairs equally. The primary score averages pairs per read and reads per round. Threat Brier .093829 essentially tied baseline .093823 and rotated .093827. The threat minus rotated series interval was [-.000100, +.000111]. Neither smaller refit favored correct identity. No evidence of specific teammate protection or improved winning. Next isolate a single target per turn and control for shared enemy bearings. Development only. Validation and independent confirmation remain closed.

## One turn can point toward several opponents

worldcoverunique16.py groups the earlier pair labels by teammate and observation. The 897 strict development pair hits came from 437 of 3,338 teammate observations. Of those 437 turns, 278 (64%) satisfied the angle reduction for multiple opponents. Multiple reads may cover the same kill. Requiring the final view to be at least five degrees closer to one frozen enemy bearing than every alternative left 291 qualifying turns. A fifteen degree margin left 203. Already aligned enemies remain competitors when assigning the label. Neither margin requires the winner to be close to the crosshair in absolute terms.

Fit a conditional logit over eligible opponents and a no-qualifying-turn outcome, balancing teammates within reads. Include pre-turn angular separation and candidate count in the baseline. At five degrees the 26 earlier hits among 168 newly exposed pairs became 10. Threat features predicted 9.05 versus 6.25 from geometry and inertia. Across all reads, target Brier was .167309 with threat cues versus .166879 baseline and .166855 after rotating threat identities (correct minus rotated series interval -.000070 to +.001101). Both smaller refits and both margins favored the rotated control. Subgroup calibration cannot justify claims of deliberate protection. Next test whether turns end near an enemy bearing and whether those players actually deal damage to that opponent. Development only. Validation and independent confirmation remain closed.

## Does a teammate damage the opponent they turned toward?

worldcoverdamage16.py moves the forecast clock to 16 ticks after the initial kill. Both players must still be alive. Predict positive gun damage from that teammate to that opponent during ticks 17 through 80 after the kill. As before, candidate opponents started at least ten degrees off aim. All previous single-target results reproduced. Of 291 clear turns with a five degree margin, 288 pairs survived to the forecast. Six of 71 turns ending within ten degrees of the frozen bearing led to damage, versus three of 217 wider turns. None of nine surviving clear turns toward newly exposed threats led to damage. These small, overlapping counts cannot establish deliberate protection.

The baseline includes the initial view, sight estimates, recent damage in both directions, refreshed distance and the original aim projected onto updated positions. Adding actual aim at +16 ticks reduced strict development pair Brier from .007635 to .007441 (change interval -.000369 to -.000056 across series). Applying another live teammate's angular change to the original view gave .007609 (correct minus rotated interval -.000319 to -.000050). Both smaller overlapping refits favored actual aim. Adding binary turn flags to fresh aim did not improve the strict score. There were only 61 damage cases among 8,388 eligible pairs. This supports refreshing player-specific aim for damage forecasting, with no new evidence about winning or actual player perception. Next separate aim from updated sight through geometry, smoke and flashes and test whether hit forecasts improve survivor and winner estimates. Development only. Validation and independent confirmation remain closed.

## Updating visibility alongside aim

worldcoversight16.py recomputes eye and body rays at kill +16 ticks, then applies smoke and a flash duration screen. Keep the previous damage model's refreshed positions and aim fixed. Add the shooter's estimated access and its interaction with aim. Compare with a live teammate's angular change applied to the shooter's original view, retaining actual access. Reference damage counts and aim scores reproduced.

Of 8,388 strict development pairs, 150 had a clear geometry ray, 58 remained after smoke and 44 after flash. Those sets contained 21, 14 and 13 of the 61 subsequent damage events respectively. Access is measured once, so later movement can open a line. These proxies cannot establish perception. Pair Brier was .007441 with refreshed aim, .007357 adding geometry, .007376 screening smoke and .007391 also screening flashes. Full screening versus refreshed aim had a series interval of -.000310 to +.000234. Both smaller refits favored full screening over refreshed aim, with intervals crossing zero.

For an offline 10% budget among 965 rounds, take the highest-scored pair at the first qualifying clock. Smoke screening hit 24 of 96 versus 18 for refreshed aim. Sixteen of the 24 had at least a quarter second of lead, with a median of .406 seconds. Only 9.89 hits were expected by the model on these selected calls. The threshold uses development round peaks. With 72 false calls, short lead and poor calibration, withhold commentary. Next test whether these forecasts improve survival and round winner scores against matched direct models. Development only. Validation and independent confirmation remain closed.

## First damage across all surviving players and its value for winning

worlddamagepath16.py widens the +16 tick study to every surviving opposing pair. A conditional logit predicts the first directed gun damage pair in the next 64 ticks, with no event for absent or tied first pairs. A second fit predicts whether that victim dies to opposing gunfire by the same deadline, including the damage tick and allowing a different killer. The fatal pair label identifies the original damage pair. Both Brier scores include a no-event category. The prior restricted teammate scores are on a different scale.

Strict development had 456 first pairs and 256 fatal outcomes in 1,278 reads from 985 rounds and 59 series. Against refreshed aim, adding bidirectional geometry, smoke and flash screening reduced pair Brier from .418235 to .392475 (series interval for change -.036348 to -.015812) and fatal pair Brier from .295379 to .283380 (-.022177 to -.003197). Both smaller refits supported the pair gain but were uncertain for fatal pairs. Smoke without the flash cutoff scored .387727 and .280157. These demo proxies do not measure perception.

The winner fit uses common context, current team counts and resources, and pooled aim, access and damage. Fit additional signed first-hit and death terms on observed training outcomes and integrate over forecast scenarios. Strict winner Brier .131095 versus .130659 direct (difference interval -.000582 to +.001416) and .130940 with both terms zeroed. Rotating probabilities among live shooters on the same team worsened pair Brier to .568444 while leaving winner predictions invariant by construction. This exposes a limitation of valuing damage by side alone. Next condition the damage and death effects on victim HP, role and remaining support with victim swaps. Development only. Validation and independent confirmation remain closed.

## Does victim identity improve the value of predicted damage?

worlddamagevalue16.py holds the +16 tick damage and conversion models fixed. Each candidate victim has HP, an indicator for being the prior killer, and the summed screened sight and aim of other defenders toward the attacker. Fit separate signed interactions with first damage and subsequent death. Compare absolute features with deviations from the surviving victim team mean for that attacker. Centered support is algebraically the negative deviation of the victim's own access, since the team total is fixed. It cannot identify independent changes in team support.

Rotate predicted first-hit and fatal probabilities together among live victims, or redistribute both uniformly within each attacker. These controls preserve the attacker's event and death probabilities. Zero omits the event terms at inference. The direct model fits the same original state summaries without event terms. All previous path scores and counts reproduced.

Strict development winner Brier was .131495 for the combined relative features, .131095 for side alone and .130659 direct. Both smaller refits also favored side alone. Uniform assignment scored .131242 and rotation .131540. Relative HP alone reached .130980 but its difference interval versus direct was [-.000876, +.001596]. No tested variant beat direct on strict development. A single forecast of first damage leaves later exchanges unresolved. Next model competing follow-up damage on the first shooter versus continued pressure on the victim and test its incremental value. Validation and independent confirmation remain closed.

## Who deals the next damage?

worlddamageseq16.py keeps the +16 forecast clock and the same one-second horizon. For each first gun damage pair, classify the next strictly later gun damage tick as a repeat hit, another attacker hitting the victim, the victim returning damage, or a defender hitting the shooter. Other pairs, ambiguous ticks and no further damage share the residual class. Fit conditional on first victim death status in training and integrate both branches with predicted conversion probabilities at inference. This is a joint distribution, not a claim about temporal order of death and response. The given-pair diagnostic selects the actual first pair only for scoring. Original damage path metrics reproduced.

Among 456 strict development first hits, 158 repeated, 16 had another attacker follow up, 59 had a direct return and 19 had another defender hit the shooter. Before observing the first hit, adding other players' screened lines and aim to duel features lowered teammate intervention Brier from .026050 to .023470 across 1,278 reads (series difference interval -.004821 to -.000866). Both smaller refits favored the addition with intervals spanning zero. The team model still expected 54.5 interventions against 35 observed. Overall next-event Brier .285311 beat .287535 duel and .291586 rotating both players' response distributions.

The winner fit adds signed event terms for each follow-up class. Winner Brier worsened to .131442 versus .131095 for first damage and victim death alone and .130659 direct. Withhold winner and commentary changes. Next test pooled teammate calibration and separate continued shooting from intervention after a fatal opening hit. Development only. Validation and independent confirmation remain closed.

## Calibrating teammate intervention and separating immediate deaths

worlddamagetime16.py changes the response logit to share an unpenalized intercept across attacker and defender interventions, with a penalized contrast. Previously the first category (repeat hits) received the sole unpenalized intercept. A separate timing test splits predicted fatality into death on the first damage tick and later death, using a classifier trained on fatal examples. Both possible branches are averaged at inference. After immediate death only a defender hitting the shooter can qualify. An attempted feature fit for that rare response failed to converge on the map refit. Use the training fold's weighted response rate with half a count added to each outcome.

Of 456 strict first hits, 116 killed immediately and 140 led to later gun deaths by the deadline. Six immediate deaths were followed by a defender damaging the shooter. Pooling alone reduced predicted teammate interventions from 54.50 to 34.49 against 35 observed. Both smaller overlapping refits expected 16.26 against 12. Strict intervention Brier fell from .023470 to .022935 (series interval for change -.001236 to +.000125). Matching the aggregate count does not establish calibration across risk levels.

Combining timing and pooling scored .283770 for next-event Brier versus .285311 original, with an interval spanning zero. Winner Brier .131361 still trailed .130659 direct. Next evaluate risk bins and first-call precision with thresholds learned inside training folds. Development only. Validation and independent confirmation remain closed.

## Can the intervention model call a play early enough?

worlddamagecall16.py audits fixed probability cuts without tuning to round peaks. Bins count all eligible reads. Calls use only the first threshold crossing per round. Success requires another player dealing the next damage to one of the two duel participants. Role accuracy additionally requires distinguishing an attacking teammate from a responding defender. Lead is measured from the +16 forecast clock to the second damage event. Precision intervals resample series 2,000 times, excluding draws with no calls. Sparse thresholds can give degenerate intervals. All previous timing scores and aggregate role counts reproduced.

At the 10% threshold in 985 strict development rounds, pooling reduced false alarms from 78 to 30 while retaining 13 successes in aggregate. Pooled precision was 13/43 (30%, series interval 17–45%) at 4.4% coverage, with 8.25 expected successes. Only four successes identified the correct role and three gave half a second of lead. Each smaller refit had five successes and none with half a second of lead. Raising the pooled cutoff to 30% yielded three successes in six calls, all under a quarter second early. Aggregate calibration hides substantial variation. Withhold live commentary and player advice. Next target interventions at least half a second away directly and test whether a pre-kill clock adds usable lead. Development only. Validation and independent confirmation remain closed.

## Moving the commentary forecast to the kill tick

worlddamageearly16.py freezes the roster, rays, smoke, flash state, damage history and aim at the kill. The previous aim comes from 16 ticks earlier. The lag column marks the start of the damage window, which still covers ticks 17 through 80 after the kill. No +16 poses enter the forecast. Four additional strict reads qualify because both teams still have survivors at the earlier clock.

Compare pooled calls for the full window with calls targeting only second damage events at least half a second after the kill. Untimed uses the full probability unchanged against the narrower target. Both models still condition their learned responses on predicted first-hit and death scenarios at inference. Of 35 interventions across 1,282 reads, 26 met the lead requirement. Targeted Brier .018128 versus .018477 untimed had a series difference interval of -.000983 to +.000579.

At the 10% threshold across 987 rounds, the full model hit 9 of 32. Four were at least half a second early and three of those identified the role. The targeted model missed all four calls and hit just one of 52 at 5%. The earlier +16 forecast had three timely hits in 43 calls on a slightly different roster. No reliable commentary gain. Next test the broader event of a second shooter engaging the same opponent within a second, allowing intervening bullets from the first shooter. Development only. Validation and independent confirmation remain closed.

## Which additional shooter joins a duel?

worlddamagejoin16.py forecasts from kill +16. After the first unique opposing damage pair, find the earliest strictly later tick within the same one-second window where a third player deals gun damage to either participant. Allow intervening bullets and unrelated fights. Ties between helpers count as absent. A conditional logit competes all remaining players against no intervention. Average over forecast first pairs to predict the joining player. The given diagnostic conditions on the true first pair. Rotating predicted helper probabilities among teammates for each proposed duel preserves each side's intervention mass. It changes player scores while leaving event and winner predictions unchanged.

Strict development had 55 interventions across 1,278 reads, 24 against the victim and 31 against the shooter. The model expected 55.8 and 47 observed helpers had a live alternative. Player Brier including no intervention was .079376 versus .083699 rotated (series difference interval -.007579 to -.001894). Both smaller refits favored correct identity with intervals below zero. The comparison against duel-only inputs was less certain (.083740, difference interval -.010236 to +.000764). Helper state and aim without additional screened access scored .079255. This supports player-specific information without establishing coordination or intent.

At the fixed 10% cutoff the event forecast hit 24 of 124 first calls, including eight with half a second of lead. Only 13 called the correct side. Winner Brier .131059 versus .130659 direct remains uncertain. The winner mixture assumes conditional independence of intervention and victim death given the first pair and input state. Next test whether the model ranks the correct helper first among same-side alternatives, controlling for distance and existing aim. Development only. Validation and independent confirmation remain closed.

## Can proximity alone identify the joining player?

worlddamagerank16.py holds the forecast first pair and total probability per intervention side fixed. Reallocate that mass among eligible helpers using normalized proximity, aim alignment, a fitted combination, or the existing full model. Score the player components of Brier only. The no-intervention component is identical by construction. The archived score table retains only the rank rows. All original join scores reproduced.

Given the actual duel and intervening side, 47 strict development events had multiple possible helpers. The full model ranked the true helper first in 38, compared with 34 nearest to the target, 30 best aligned and 36 using fitted proximity and aim. Random choice expected 17.3. This diagnostic supplies future information. On the smaller overlapping team and map refits proximity led with 18/21 versus 17 and 16 for the model.

Before the duel, player Brier .041741 versus .042122 for fitted proximity and aim had a difference interval of -.001298 to +.000350. At the 10% intervention cutoff, only 24 of 124 calls contained an intervention. The full model named the correct player on 10 calls and fitted proximity plus aim on 13. Only three full-model calls named the correct player at least half a second ahead. Do not present the conditional ranking as live accuracy. Next isolate wrong duel, wrong side and wrong player errors, then test a forecast that scores the helper directly across possible duels. Development only. Validation and independent confirmation remain closed.

## Where exact intervention calls fail

worlddamagedirect16.py compares the first-duel path with a conditional logit over possible helpers plus no intervention. Pool proximity, aim, screened lines and HP across prospective duels for each helper. The shared variant also tests whether another player has access to the same opponent. Blend averages shared and path probabilities. All prior path scores reproduced. Archived scores retain only the new comparisons.

Of 124 strict development path calls at the first 10% threshold crossing, 100 had no qualifying intervention, four picked a player on the wrong team, ten picked the wrong teammate and ten were exact. Among the 24 calls with interventions, supplying the actual team raised correct picks to 11. Supplying the actual first damage pair to the path model raised them to 18. These are separate retrospective diagnostics. The given_pair column always uses the path model on the specified sample. The events rows condition on the outcome and cannot measure deployment precision.

Direct identity Brier .083554 and shared .080103 trailed path .079376. Blend scored .078915 (difference interval -.002096 to +.001134) with mixed smaller refits. At its own threshold blend made 96 calls with 12 exact, five at least half a second early. On the original 124 calls blend got 13 exact. The main obstacle is detecting whether anyone joins. Next break no-intervention calls down by no first damage, immediate death, and isolated exchanges. Development only. Validation and independent confirmation remain closed.

## What happened on the 100 false intervention calls?

worlddamagegate16.py partitions the previous 124 strict development calls at the 10% threshold. The model expected 26.24 interventions and observed 24. Of the remaining 100 calls, nine had no qualifying gun damage and four had ambiguous first pairs. In 27 the victim died on the first damage tick and in 27 the victim died later in the window. For surviving victims, 12 exchanges included a return hit, ten had repeat damage without a return, and eleven had neither. These are mutually exclusive descriptions. A death can still be followed by another defender hitting the shooter.

At forecast time integrate over predicted immediate death and optionally whether the first hit comes after half a second. Remove attacking helpers from the immediate death branch while retaining defending helpers. The two timing variables are modeled independently given pair features. The winner model retains the original marginal death approximation. Original join scores reproduced. Archived scores contain the new comparisons.

Strict intervention Brier improved from .037635 to .037262 with both variables, with series interval for the change -.000882 to +.000078. Immediate death alone scored .037267. Both smaller refits favored the combined model. At the same threshold the combined model produced 25 successes and 108 errors, versus 24 and 100. Round winner Brier .131062 versus .131059 remained flat. Next test a more useful commentary target covering a duel or an intervention, with separate forecasts for whether another player joins. Development only. Validation and independent confirmation remain closed.

## Identifying the next pair separately from who fires or joins

worlddamageonset16.py adds both directions of each candidate pair's predicted first damage probability. Score the next unique opposing gun damage pair within one second of kill +16, with no unique pair as an outcome. Redistribute the same overall event risk by proximity or uniformly for controls. Fresh pairs have no recorded gun damage between them in either direction during the latest 32 ticks. That label allows earlier visual contact. Original join scores reproduced.

Strict development unordered pair Brier .33136 versus .43443 proximity (series difference interval -.12029 to -.08563). At the fixed 70% threshold, first crossings called 145 of 985 rounds. The predicted pair was correct 123 times (84.8%, series interval 78.5–90.3%, 124.23 expected). Smaller overlapping team and map refits hit 59/67 and 57/65. Only nine strict successes had at least half a second of lead. Median successful lead was 125 ms. Excluding recent damage pairs hit 69/82 with 156 ms median lead. Requiring a specific damage direction at its own 70% cutoff yielded 35/47 with 94 ms median lead. The samples differ by cutoff crossing.

These are offline development results. No implication of first sight or intent. Next compare kill-tick and +16 pair forecasts on the same target window and measure whether earlier calls retain precision. Validation and independent confirmation remain closed.

## Can the pair be called a quarter second earlier?

worlddamageadvance16.py refits at the kill tick and at +16 using the same label, the first unique opposing gun damage pair in ticks 17 through 80. Early features use the kill-tick roster without consulting later survival. The matched diagnostic restricts scoring to reads available to both models. All +16 pair call totals reproduced. The clean column counts correct predictions without intervening opposing gun damage in ticks 1 through 16, a retrospective check only.

On the same 1,278 strict reads, early pair Brier .437515 trailed +16 at .331360 (series interval for early minus late +.085471 to +.126814). Both smaller refits agreed. At the 70% cutoff on matched rounds, early hit 19/36 versus 123/145 late, with median successful lead 359 versus 125 ms. The calls differ because each model crosses the threshold independently. On all 987 early rounds, 19/37 were correct against 29.48 expected. Of 37 calls, 23 had damage in the intervening quarter second. Only nine calls correctly predicted the pair with no intervening damage, five with half a second of lead.

The skipped quarter second means the early task can predict a later exchange while missing the very next damage. Next start the early target window immediately after the kill, separate continuation from fresh pair contact and audit lead before the first hit. Development only. Validation and independent confirmation remain closed.

## Next damage starting immediately after a kill

worlddamagenogap16.py freezes all inputs at the end of the kill tick and uses the next 64 ticks for damage, fatality and intervention. The shared scripts retain the earlier +16 window by default. Of 1,282 strict development reads, 451 had a unique first damage pair, including 384 with no damage between them during the previous 32 ticks. Fresh refers only to this recent damage history. The earlier skipped-window study used different labels.

At the 70% cutoff the first qualifying pair forecast per round hit 107 of 145 across 987 rounds (73.8%, series interval 65.9–80.1%, 122.1 expected). Team and map refits hit 53/66 and 53/65. Twelve strict successes had half a second of lead. Median successful lead was 156 ms. Independently thresholding pairs without recent damage yielded 65/91 with 203 ms median lead versus 43/55 and 94 ms for continuing exchanges. These separate calls can overlap by round. Requiring the correct damage direction gave 43/61.

Unordered pair Brier .342472 versus .440879 for proximity at fixed event mass. Screened access improved directed pair Brier from .419921 to .392559 over updated aim alone. The helper path gave winner Brier .130672 versus .130955 direct (difference interval -.001094 to +.000519). Winner improvement remains uncertain. Next separate ongoing bursts from upcoming fights using pre-kill gunfire timing and angular motion. Development only. Validation and independent confirmation remain closed.

## Prior firing, angular change and footstep emissions

worlddamageburst16.py refits the next-damage race at the kill tick. Count gunfire 1–4, 5–16 and 17–32 ticks earlier, interact recent counts with aim, and measure aim alignment changes at -16, -1 and 0 against current positions. Rotate shot histories among live teammates as a control. Hold the death conversion and winner fits fixed. Quiet pairs have no mutual damage in the latest 32 ticks and neither player fired in the 16 ticks before the kill. This excludes the kill tick from the shooting check. Baseline scores and calls reproduced.

All evaluated reads passed the demo-level sound availability flag. The wider candidate pool included missing coverage, so both footstep comparison arms include that flag. Adding a recorded step in the prior 32 ticks for each participant and its interaction with pair proximity improved unordered pair Brier from .343002 to .339752 (series difference interval -.007738 to +.001144). Both smaller overlapping refits favored steps. The joint fire and motion model alone trailed the original .342472 baseline. Footsteps can proxy movement. These features do not establish who could hear them.

At 70% the step model hit 116/153 versus 111/147 without steps. Each yielded 12 successes at least half a second early. For quiet pairs motion alone hit 29/34 with five timely successes. Winner Brier .130755 versus .130806 remained uncertain. Next compare steps with actual displacement, approach speed and teammate-swapped step histories. Development only. Validation and independent confirmation remain closed.

## Does the footstep flag add information beyond movement?

worlddamagestride16.py adds horizontal and vertical displacement over 16 ticks, last-tick horizontal movement, approach and lateral components relative to each opponent, and interactions with proximity and aim. Hold the earlier gunfire, aim history, sound coverage and visibility features fixed. Rotate step flags among surviving teammates either freely or within horizontal displacement bands split at 6, 30 and 48 units. Matched rotation changed 3,192 of 26,182 strict directed candidates versus 11,394 for free rotation. All baseline call tables reproduced.

Movement reduced strict next-pair Brier from .343002 to .334014 (series interval for change -.013823 to -.004370). Both smaller overlapping refits also had intervals below zero. Adding step flags after movement scored .334550 versus .334696 after matched rotation and .334327 after unrestricted rotation. This removes the earlier evidence of incremental predictive value for a binary step flag. It does not test whether a player heard a specific sound.

At 70% the movement model hit 118/152 with 15 successes at least half a second early versus 120/158 and 14 with steps. Winner Brier .130635 versus .130806 without translation had a difference interval of -.000342 to +.000001 and mixed smaller refits. Next isolate relative closing, lateral movement and height with player reassignment controls. Development only. Validation and independent confirmation remain closed.

## Movement direction at fixed speed

worlddamagekinetic16.py substitutes a live teammate's movement direction while retaining each participant's speed, position and opponent bearing. Keep the original direction when the substitute barely moved. Of 26,182 strict directed candidates, 21,528 had distinct moving alternatives with both players above the movement floor. The full swap also replaces speed and vertical displacement. All overlapping baseline call tables reproduced.

Strict unordered pair Brier was .334014 versus .338499 with direction reassigned (series difference interval -.006842 to -.002059), and .344664 with full movement reassigned. Both smaller refits supported the direction result. Removing lateral motion scored .335126 and removing approach terms .334455. Adding relative height and vertical change scored .332100 but the interval crossed zero. Height features gave 123/156 correct at 70% with 16 successes half a second early versus 118/152 and 15 for baseline.

Relative closing and lateral movement gave .333913 pair Brier and .130578 winner Brier versus .130635 baseline winner (change interval -.000116 to -.000003). The two smaller overlapping refits agreed in direction but each interval included zero. This tiny exploratory improvement across many comparisons needs a matched direct winner test. Next compare relative motion in direct and damage-mediated models using the same pooled features, with directional swaps. Development only. Validation and independent confirmation remain closed.

## Does predicting damage add value once both winner fits see movement?

The matched test found no reliable round-win advantage. On 1,282 development reads from 987 rounds in 59 series, the direct model scored .131027 Brier and the model averaging predicted damage outcomes scored .131147. The paired difference was +.000120 (series interval −.000548 to +.000795, lower is better). The team and map refits disagreed on the sign and used the same smaller set of 580 reads. Adding unsigned totals gave .131824 direct and .131847 through damage on the strict split.

Both winner regressions received team differences in motion summed over surviving opponent pairs, weighted by proximity and aim. Only the damage model also used a separate pair predictor, integrating over first damage and fatality at inference. Within that predictor, removing relative motion cost .000047 and rotating directions among moving teammates at fixed speed cost .000147 on the strict signed fit. Both intervals included zero. True pooled features stayed fixed during those controls. The earlier .130578 result reproduced across the original strict configuration. Adding pooled inputs increased its loss. Keep the simpler reference.

Run worlddamagematched16.py for the development comparisons. Next test whether teammate cover of the specific threatened victim predicts a return hit after first damage, against a same-team wrong-victim control. Demo geometry supports spectator analysis only. These forecasts cannot establish perceived cues or causal effects. Validation and independent confirmation remain closed.

## Who hits the attacker back?

At the kill clock, predict the next unique opposing gun damage pair and then the first distinct teammate of the victim to damage that attacker on a later tick by the original one-second deadline. The victim's own shots and intervening damage do not end the search. Ties count as no unique response. Only 24 of 1,282 strict development reads had this sequence. The forecast integrates over possible first pairs. The given-pair diagnostic uses the future first pair and is unsuitable for commentary.

Adding helper-to-attacker features to duel context lowered strict player Brier (ten players plus no response) from .038651 to .037066, paired series interval for change −.003358 to −.000341. Team and map refits on the same 580 reads had only 12 events and both intervals crossed zero. Adding helper proximity to the victim and angular separation at the attacker gave .037228. Rotating the victim only for these geometry terms gave .037169, indistinguishable with 22 swappable events. Rotating helper probabilities among eligible teammates instead worsened player scores in all three splits while preserving response mass. No evidence here that victim-specific spacing adds value.

The helper fit expected 23.7 responses in total. At a 10% top-player threshold only 2 of 10 calls were right, one at least half a second early. Suppress commentary and player advice. This offline spectator test in worlddamagerescue16.py does not identify actual perception, a deliberate reaction or a round-win effect. Next give each first hit a full second for return damage and measure how much the fixed deadline censored, guarding round boundaries. Validation and independent confirmation remain closed.

## A full second from the first hit

The original deadline missed 20 of 44 unique teammate responses. Keep the forecast at the observed kill and the first opposing gun hit within 64 ticks. Allow another 64 ticks from that hit for a different teammate of the victim to damage the attacker. Round end stops observation. All 24 original responses retained their identity and timing, and every new response passed a separate round-end check. The strict development set had 451 first hits in 1,282 reads. The overlapping team and map refits each had 22 responses, up from 12. This changes the target prevalence, so compare scores within each deadline.

Strict player Brier was .064771 with helper features versus .066733 for the duel alone (paired series interval for change −.004692 to +.000075). The geometry model scored .064989 and rotating its predictions among eligible teammates worsened it to .066925. This identity check held across all three splits. The helper model expected 42.5 events but at 10% confidence produced 14 false calls and two correct calls, only one at least half a second early. Keep these spectator forecasts out of advice and commentary.

The winner fit averages over predicted first-hit side and whether a teammate responds. It collapses teammate identity, so swapping helper probabilities leaves winner predictions unchanged by construction. Winner Brier .130705 versus .130670 for first hit alone and .130955 direct gave no reliable improvement. Next test whether the return kills the attacker and whether the initial victim survives, estimating joint outcomes before averaging round value. These observed sequences cannot establish actual perception or causation. Run worlddamageafter16.py on development only. Validation and independent confirmation remain closed.

## Lethal replies and ordered trades

Only four of 14 lethal replies fit the strict trade definition. In 451 strict development first-hit observations, 44 teammates returned damage and 14 of those first responders killed the attacker with a gun by 64 ticks after first damage. The original victim survived that window or reached round end alive in nine of those 14. Five observations had both deaths. In four, the attacker killed the victim strictly before the responding teammate killed the attacker. These are observations at replay clocks, potentially overlapping within rounds. They do not show that the response caused survival.

worlddamagejoint16.py forecasts six combinations of victim survival and teammate response (none, nonlethal, lethal) for each possible first pair. It integrates these over predicted first hits and the no-hit branch. Response identity is pooled before estimating lethality. The model expected 13.3 lethal replies and 8.2 cases with both deaths. Breaking dependence while keeping the same marginals scored .389292 versus .389416 joint on the seven-state forecast. Winner Brier was .130711 joint versus .130670 first hit alone and .130955 direct. The paired series interval versus first hit ran from −.000295 to +.000408. Team and map refits disagreed on the direction. No reliable gain.

Next use the much larger set of actual kill clocks to separate immediate danger to the attacker from teammate retaliation, testing whether the specific responder's aim and access predict a kill beyond pooled exposure. Keep these spectator diagnostics out of advice. Development only. Validation and independent confirmation remain closed.

## Who trades the observed killer?

At 1,282 strict development kill clocks, the next unique opposing gun kill within two seconds took down the original killer 181 times. A competing model ranked the actual responder first in 147 of those 181 cases. This conditional rank excludes the 1,101 other clocks and cannot be interpreted as call precision.

Individual aim and estimated optical access reduced player Brier from .221184 to .207349 (6.3%, series interval for the change −.020781 to −.006875). Both models had pooled aim and access plus individual health, distance and recent damage. Removing individual aim and its interactions cost .006913. Removing individual access terms cost .002332 with uncertainty spanning zero. Team and map refits on the same smaller set supported the aim result. Rotating probabilities among living responders preserved total risk but worsened player Brier to .253377. Assigning equal shares gave .223383.

At a 40% cutoff the model expected 38 correct names and got 37 in 67 calls. Only ten were correct half a second early, one a second early. This supports offline replay review. Do not give player advice based on these spectator features. Aim and estimated visibility do not establish awareness or intent.

The winner fit uses only total retaliation probability, losing responder identity. Its .130787 Brier did not reliably improve on .130955 direct or .130661 pooled. Next test whether modeling which responder stays alive after the trade adds value beyond total trade probability. Run worldavenge16.py on development only. Validation and independent confirmation remain closed.

## Does the player who trades survive?

Of 181 strict development trade observations, 30 responders died within two seconds of the trade. Count any recorded death from the trade tick through 128 ticks later or round end. The forecast starts at the original kill and integrates each candidate's trade probability with their estimated death risk from that earlier snapshot. The exposure features exclude the opponent who would die on that branch. Each scored round was excluded from its training fold.

Knowing who actually traded gave death Brier .132798 using individual exposure versus .133437 using shared exposure. The series interval for the difference spanned zero and both smaller refits reversed direction. From the initial kill, the full sequence scored .022123 for trade followed by death versus .021868 shared. Even rotating risks among teammates scored .021988. The model expected 28.5 sequences overall but only two of 33 calls above or equal to 10% were correct (5.2 expected). Avoid commentary and player advice.

Strict winner Brier .130800 versus .130787 trade only (paired change interval −.000104 to +.000144) gives no reliable reason to add this branch. The team and map refits favored it but share just 11 responder deaths. Next measure how much the exposure estimate changes by the trade tick using a separate updated forecast, keeping future frames out of the original prediction. Run worldavengesurvival16.py on development only. These are spectator estimates. Validation and independent confirmation remain closed.

## Update the forecast when the trade happens

All 181 strict development trades matched a second snapshot. At that point we know who traded, current health, the live roster and elapsed time. Holding those fixed, refreshing aim and positions from the initial kill to the trade lowered two-second responder death Brier from .128541 to .110681 (13.9%, paired series interval for the difference −.027503 to −.009142). Both smaller refits on the same 78 trades agreed. Using old aim with current positions scored .126362, old positions with current aim .120625, and rotating facing among living teammates .126907. One tick before the trade was comparable at .109937. None of these later observations enter the original kill forecast.

The updated model expected 26.1 deaths and observed 30. At 20% it flagged 28 trades, 14 correctly, with 12 correct at least half a second early. It expected only 8.6 correct in that group. At 40% four of five were correct, too few to recommend commentary. These are spectator estimates of geometry and facing, without evidence of actual perception. Keep them out of player advice.

Round winner Brier on those trades was .233272 versus .233421 direct, a difference compatible with zero. The subset and winner inputs differ from the 1,282 original kill clocks. Next estimate how early the signal appears with 8, 16 and 32 tick offsets, separating forecasts made after the trade from diagnostics that require knowing the future responder. Run worldavengerefresh16.py on development only. Validation and independent confirmation remain closed.

## How recent must the trade snapshot be?

Keep the forecast at the observed trade. Replace only geometry and facing with earlier frames. Across 181 strict development trades, two-second death Brier fell from .122738 at 32 ticks old to .116626 at 16, .112610 at eight and .110681 at the trade. Fresh versus eight ticks had a paired series interval of −.005545 to +.001753. Both overlapping 78-trade refits supported refreshing half-second-old inputs, with no clear gain over eight ticks.

On the 118 trades more than half a second after the original kill, all lagged frames follow that kill. Using the same fitted models on this subset gave .142271 at 32 ticks, .135278 at 16, .129354 at eight and .127259 fresh. At 32 ticks, holding only aim stale scored .141822 and holding only positions stale scored .133643. These mixed frames isolate sensitivity without representing actual gameplay.

The eight-tick model flagged 31 of 181 at 20%, with 17 correct against 9.1 expected and 15 correct at least half a second before death. It still uses trade-time identity, health, survivors and elapsed time. This cannot support advance calls or player advice. Next test a fixed forecast 16 ticks after the original kill with unknown responder, restricting to unresolved fights and comparing fresh versus initial features on identical clocks. Development only. Validation and confirmation remain closed.

## Predict an unresolved trade a quarter second after the kill

At tick +16, 1,217 of 1,282 strict development observations retained the same live roster and no plant flag. For each surviving candidate, predict whether they kill the original attacker on the next unique opposing gun kill by tick +128. The 151 responders were unknown at inference. Integrate each candidate's risk of dying within two seconds of that trade. Both initial and refreshed forecasts use the same eligible observations and deadline.

Updating features lowered player Brier from .200420 to .186905 (6.7%, paired series interval for change −.022600 to −.005291). The two refits on the same 545 observations agreed in direction with intervals spanning zero. Keeping aim stale scored .193666, and swapping probabilities among surviving teammates scored .221883 while preserving total trade risk. The model ranked the right player first on 121 of 151 trades. At 40% it made 53 calls with 26 correct versus 27.9 expected. Only seven were correct half a second ahead. These are spectator diagnostics, insufficient for live advice or claims about actual awareness.

There were 29 subsequent responder deaths versus 26.3 expected. Joint death Brier .021653 versus .021808 initial and winner Brier .133948 versus .134014 direct showed no clear gains. Keeping aim stale actually improved the winner score to .133634. The winner regression prices all trades with the same side-specific shift regardless of health or remaining opponents. Next test context-dependent trade value and matched direct controls with the same health and manpower interactions. Run worldavengeadvance16.py on development only. Validation and independent confirmation remain closed.

## Who benefits from the health and roster context?

On the same 1,217 unresolved development observations at +16 ticks, adding side-adjusted health and roster features to the direct winner regression lowered strict Brier from .134014 to .131906 (paired change −.002108, series interval −.003788 to −.000386). Both overlapping 545-observation refits improved in direction but their intervals crossed zero. Some added differences are linear combinations of existing columns and may change effective regularization. This result needs a control for duplicated information.

The matched forecast integrating predicted trades and subsequent deaths scored .132158 with context-dependent trade effects versus .132045 with fixed effects and .131906 direct. The difference from direct is uncertain. Rotating player probabilities within the surviving team gave .132171. Adding aim and estimated access interactions to both winner regressions gave .132525 through trades versus .132379 direct. The strongest gain came from what the winner regression knew about the current state. There is no clear evidence that assigning a different value to each possible responder helped.

worldavengeprice16.py reproduces the previous forecasts before testing the new branches. Next isolate signed killer health, last-player indicators, roster size and redundant contrasts under matched penalties. These are spectator associations, unsuitable for advice or causal claims. Development only. Validation and independent confirmation remain closed.

## How much of the winner gain came from regularization?

worldavengefactor16.py refits all 16 subsets of four feature groups at penalties 10, 30 and 90. It averages each group's change in paired Brier loss over all 24 orders of adding groups. The changes sum to the full improvement for every observation. The original 1,217-observation development result reproduced at penalty 30 (.134014 to .131906).

The two team differences are exact linear combinations of existing health and player counts. They explain .000871 of .002108 improvement, about 41% (paired series interval for change −.001451 to −.000295). Adding these columns changes how ridge penalizes the same information. Their contribution grew from .000325 at penalty 10 to .002329 at 90. Both smaller overlapping refits agreed in direction at 30 but their intervals included zero.

At 30, side-adjusted killer health contributed .000979 improvement, last-player indicators .000387 and side-adjusted roster size worsened Brier by .000129. Each individual interval included zero. Dropping size scored .131754, an exploratory comparison. The earlier gain cannot be attributed entirely to tactical understanding. Next fit explicit team differences and totals in place of redundant columns, with separate penalties for basic state and tactical features. Recheck whether predicted trades add value over that baseline. Development only. No advice or causal inference. Validation and independent confirmation remain closed.

## Team totals and differences as the winner baseline

Remove redundant roster counts and express current health and numbers as totals and differences. Initial counts follow from the current roster and the victim's side. Keep the other context penalties at 30. On 1,217 strict development observations at +16 ticks, the best of four state penalties was 10 with Brier .131678 versus .131906 for the previous redundant fit (paired change −.000228, series interval −.000588 to +.000137). Both smaller overlapping refits also ranked 10 first. This exploratory selection is not an independent improvement claim.

Across four state penalties and three tactical penalties, adding predicted trade and responder death to the state baseline raised Brier in all 12 combinations on each split. At 10 and 30 respectively the strict change was +.000130 (−.000633 to +.000940). Directly adding pooled distance, aim and estimated access also raised Brier throughout. Useful predictions of who trades have yet to improve the winner model consistently.

worldavengebasis16.py reproduces the previous direct and trade references. Next test a competing model for all next kills including the original killer securing a second kill and fights elsewhere, preserving the +16 observation set and comparing against the fixed penalty-10 state baseline. Spectator diagnostics only. Development only. Validation and independent confirmation remain closed.

## All surviving pairs compete for the next kill

On the same 1,217 strict development observations at +16 ticks, the next unique opposing gun kill by +128 ticks was a repeat by the original killer 101 times, a trade 151 times and a kill involving neither original killer nor original victim 207 times. The remaining 758 had no unique qualifying next kill. These roles describe participants, independent of map location.

Refreshing the pair inputs at +16 reduced directed pair Brier from .495935 to .449120 (9.4%, series interval for change −.059282 to −.034505). Both overlapping refits agreed. Rotating shooters among live teammates for each victim worsened it to .587773, preserving trade mass. The competing forecast had trade Brier .087249 versus .089429 for the specialized fit, with uncertainty spanning zero. At 60% confidence, 36 of 56 ordered pairs were correct versus 40.3 expected. Six were correct at least half a second early. Keep this for spectator replay review only.

Winner Brier using the predicted next scoring side was .131240 versus .131678 direct. Both smaller refits also favored the forecast but all three intervals crossed zero. Allowing separate effects by role gave .131232, almost unchanged under shooter rotation (.131234). The winner model still largely discards player identity. Next test whether the specific victim's health, equipment and remaining teammates change the value of that kill, including same-team victim swaps and matched direct features. Run worldavengerace16.py on development only. No claims of actual perception or causation. Validation and independent confirmation remain closed.

## Does the predicted victim matter for round value?

For each shooter at +16 ticks, keep their total kill probability fixed and redistribute it among living enemies. Of 459 next kills on 1,217 strict development observations, 429 had an alternative victim. Compare victim health, armor and equipment value relative to living teammates, with team averages and roster size held in the winner regression. Check that changing victim assignments leaves the team-only forecast unchanged.

With current team armor and equipment differences available to both winner fits, direct Brier was .131372 and integrating specific casualties gave .130806 (paired change interval −.002362 to +.001290). Using only team averages and size scored .130812. Rotating victims scored .130880 and uniform assignment .130633. The smaller overlapping team and map refits favored specific over uniform assignments, with all three intervals spanning zero. Individual casualty value remains unresolved.

Giving both fits aim and estimated access weighted by the exposed players' attributes reversed the comparison on all three splits. Strict direct scored .130690 versus .131070 through specific casualties. Next isolate which exposure terms help direct forecasts and rotate victim attributes while preserving each team's equipment and total threat. These are exploratory spectator estimates. No attribution of awareness or causation. Run worldavengevictim16.py on development only. Validation and independent confirmation remain closed.

## Is it the exposed player's health or equipment?

At +16 ticks, weight the opposing roster size, average health and individual health deviation by each shooter's aim and estimated optical access. Keep team inventory differences in the direct model. Across the three penalties and three development splits, adding this health-based exposure summary lowered Brier in all nine comparisons. The tests overlap and every paired series interval included zero. At penalty 10, strict Brier was .129649 versus .131372 for inventory alone (change interval −.003474 to +.000034, 1,217 observations from 935 rounds). This is exploratory after multiple comparisons.

At penalty 30 the strict health version scored .129893 versus .130690 with armor and gear interactions too. Rotating the complete inventory among live teammates at inference preserved team totals and threat but worsened that larger model to .132307. Refitting on rotated attributes scored .131678. Both intervals versus the larger model spanned zero. These controls do not isolate health by itself.

Next hold roster size and average health fixed while rotating only individual health deviations. Compare estimated access, aim, recent damage and their combinations in the compact model. Keep these spectator features out of advice. They do not establish actual perception or causation. Run worldavengeexposure16.py on development only. Validation and independent confirmation remain closed.

## Does the exposed player's own HP matter?

Keep sight estimates, aim, roster size, team HP and equipment fixed. Rotate only individual health deviations among surviving teammates in the exposure features. In the strict +16 development sample at penalty 10, the aligned model scored .129649 winner Brier versus .132007 after rotation (paired series interval for difference −.004843 to −.000064) and .131409 after training on the rotated features (−.003286 to −.000258). Both comparisons favored alignment across all three strict penalties. Both smaller overlapping refits agreed at 10 but their inference-swap intervals crossed zero. This tests the alignment of one feature, not a change in actual player health.

Removing individual health while retaining team averages gave .130734 at 10, with the paired interval spanning zero. The corresponding difference favored individual health more clearly at penalties 30 and 90. Estimated optical access without aim scored .129841, aim alone .131462 and recent damage alone .130464 at 10. Combining optical exposure with recent damage scored .129912. None of those differences from .129649 was conclusive. The broader inventory-only comparison still includes zero.

Next test whether the association persists without recent pair damage and under multiple alternative teammate assignments. Keep the existing penalties and use the full development cohort for fitting. These repeated comparisons are exploratory. Demo geometry cannot establish actual perception, reactions or causal effects. No player advice. Run worldavengehp16.py on development only. Validation and independent confirmation remain closed.

## Recent damage concentrates the exposed-health signal

At the +16 update, 127 of 1,217 strict observations had opposing gun damage between surviving players in the preceding 32 ticks including the update. The opening victim is excluded. The other 1,090 observations can still contain shots and damage involving dead players. Fit on the full development training folds and evaluate these groups separately. Average losses across 12 rotations that assign every other living teammate equally often while preserving team HP. Singleton teams stay unchanged.

At penalty 10, strict winner Brier in the recent-damage group was .113762 aligned versus .130936 rotated (paired series interval for change −.033037 to −.002574). The no-recent-damage comparison was .131424 versus .132400 (−.002196 to +.000235). All three penalties and both overlapping refits showed the same pattern against inference rotations. Refitting on rotated features narrowed the recent-damage difference to −.004658 with an interval crossing zero. The same applies to removing individual HP versus team averages. These subgroup comparisons do not establish a difference in causal effects.

Masking optical exposure only for pairs with recent damage and refitting raised overall Brier from .129649 to .131724. The masked individual-health version did not improve on its team-average control. Next distinguish outgoing from incoming hits and separate damage before the original kill from damage afterward. Test whether recent health loss alone explains alignment with current aim. Spectator diagnostics only. Run worldavengequiet16.py on development. Validation and independent confirmation remain closed.

## Damage direction and timing around the original kill

Among the 127 strict development observations with recent damage between survivors, 57 had hits in ticks −15 through 0, 99 in ticks +1 through +16, and 29 in both windows. All features end at +16. The two windows together reproduce the earlier 32-tick damage totals in both directions.

At penalty 10, removing exposure for directed pairs where the shooter recently damaged the target raised strict winner Brier from .129649 to .131441 (paired series interval for aligned minus masked −.003596 to −.000152). Masking pairs hit in the reverse direction gave .129475. Masking either direction after the original kill gave .131322 (interval −.003003 to −.000388), versus .129714 when masking through the kill tick. The overlapping smaller refits agreed on the post-kill direction but only the map interval excluded zero. Direction and timing were masked separately. Their intersection still needs testing.

Controlling for signed HP loss, number wounded since the kill and net damage in each window gave .131086 without optical features and .130513 with them. Individual HP versus team averages under these controls had a −.000279 change with an interval spanning zero. The evidence does not isolate a response to seeing an enemy from an ongoing exchange of damage. Next cross timing with direction, then test aim persistence and disengagement on the same damaged pair. Spectator diagnostics only. Run worldavengehittime16.py on development. Validation and independent confirmation remain closed.

## Exposure on newly damaged pairs

At +16 ticks, 99 strict development observations contained a surviving shooter damaging a surviving opponent after the original kill. In 86, at least one such direction had no recorded hit from that shooter to that opponent in ticks −15 through 0. Nineteen contained a direction with hits in both windows. These groups overlap when multiple pairs exchange damage.

Removing exposure only for post-kill shooter-to-target hits raised overall winner Brier from .129649 to .131532 (aligned minus masked series interval −.003625 to −.000359 at penalty 10). Masking only newly damaged directions scored .131436. Masking the reverse of post-kill hits scored .129548. In the 99 observations, aligned scored .116069 versus .133182 without post-hit directions. Both smaller refits agreed on the overall direction but the team interval included zero.

Keeping the initial facing angles for those pairs with current locations and optical access gave .129659 overall. Adding separate measures of maintained, increased and decreased aim alignment to damage controls and current exposure scored .130801 versus .130513 without them. A hit between snapshots can follow a turn. These comparisons cannot establish a reaction to the hit. Next anchor to damage by +8 ticks and measure subsequent aim and movement through +16 with the same at-risk pairs. Spectator diagnostics only. Run worldavengehold16.py on development. Validation and independent confirmation remain closed.

## Measuring movement after a known hit

Anchor surviving shooter–target pairs to positive gun damage in ticks +1 through +8. Measure each player's change in facing toward the other player's +8 position, forward displacement and absolute lateral displacement through +16. Of 1,217 strict development observations, 52 had an early hit, 72 had a later hit and 21 had the same directed pair hit in both windows. In 48 early observations a live teammate could substitute for a target. This 125 ms interval also captures ongoing movement and does not establish a deliberate response.

At penalty 10, masking exposure for pairs hitting in ticks +9 through +16 raised winner Brier from .129649 to .131663 (paired series interval for aligned minus masked −.003785 to −.000444). Masking early pairs gave .130275. Among the 52 early observations, removing exposure only for pairs hitting in both windows raised Brier from .142497 to .157487. This is a retrospective comparison at +16 and conditions on survival.

After accounting for current exposure, hit counts by directed pair and damage in each window, victim movement and facing gave .130818 versus .130954 without them. Substituting a teammate's movement and facing gave .130491. Neither comparison established individual response value. Next predict follow-up damage from the +8 snapshot, explicitly retaining fights ending in a kill before +16. Benchmark against damage and health alone. Spectator diagnostics only. Run worldavengereact16.py on development. Validation and confirmation remain closed.

## Forecast follow-up shots before the second window

At +8 ticks, include every directed surviving pair with gun damage in ticks +1 through +8 on eligible preplant clocks with unchanged rosters. Do not require survival through +16. In 64 strict development observations, 34 of 70 such pairs dealt further gun damage in ticks +9 through +16 and 11 killed the target. This differs from the earlier 52 observations selected for being unresolved at +16. Pair counts are raw. Losses average pairs per clock then weight by round.

Repeat damage Brier was .262169 with timing, aim and estimated optical access versus .267824 with health and damage alone (paired change interval −.015117 to +.003650). Both smaller overlapping refits reversed direction. Both strict fits lost to a constant 50% forecast, which scores exactly .25 for any binary outcome. Lethality Brier .148569 also failed to improve on .146415 for health and damage. The full fit expected 14.1 correct among 24 calls at 50% and got 11. Seven were at least four ticks early. The entire forecast horizon is only 125 ms. Do not use these calls for commentary.

Next pool training across additional development hit clocks, retaining the fixed +8 test and excluding every scored round from training. Compare with a fold-specific prevalence model and stronger shrinkage. These forecasts do not identify intentional responses. Run worldavengefollow16.py on development only. Validation and independent confirmation remain closed.

## Additional training windows at fixed +8 evaluation

Pool hits from eight-tick windows ending at +8, +16, +24 and +32 in training folds only. Each snapshot requires the original surviving roster and no plant flag at that time. Exclude all scored rounds from each respective training fold. Strict training grew from 20–55 to 99–232 pair observations per fold. Windows can share rounds and players. The original +8 result reproduced on 70 scored pairs across 64 observations.

Pooled fold prevalence improved strict repeat damage Brier from .269444 to .255402 (paired change interval −.026637 to −.000667). The richer pooled fit at penalty 120 scored .259251 versus .262169 previously. Rescaling pooled weights to the original total per fold at penalty 30 scored .258893. None beat constant .25. At a 50% threshold the penalty-120 model made 27 calls with 13 correct versus 14.9 expected. Only nine were correct at least four ticks early. Lethality Brier .138693 also trailed pooled prevalence .137674. Keep commentary off.

Next separate a shooter's next discharge from whether it damages the same target. Test pre-cutoff discharge spacing and ammo against pooled prevalence, retaining the +8 scoring folds. Demo events describe recorded actions and do not prove perception. Run worldavengetransfer16.py on development only. Validation and independent confirmation remain closed.

## Repeat damage and gunfire

Run worldavengefire16.py on development only. All previous transfer comparisons reproduced within 1e-7. At +8, 62 of 70 strict attacker–victim pairs had another recorded shooter discharge within eight ticks (125 ms). All 34 repeat damage events fell in windows with gunfire. This does not establish bullet identity, shot ordering within a tick or what a player perceived. Actual future discharge is a label and a conditional diagnostic only. Forecasts mix predicted fire and no-fire branches.

Ammo, reload and scope improved discharge Brier over base by .001851 on strict (series interval −.003888 to +.000067 for model minus base). Team and map refits also favored the addition. These are exploratory comparisons on overlapping data. Neither those features nor cadence improved strict repeat damage over base. Joint repeat Brier was .258708 versus .259739 for matched direct prediction, .255402 for pooled prevalence and .25 for constant 50%. The joint minus prevalence interval was −.008801 to +.015687. At 50% the joint model made 29 calls, 13 correct versus 15.9 expected. Ten were correct at least four ticks early. Its only 70% call was false. Keep commentary off and validation and independent confirmation closed.

Next test early (17–48) versus late (49–128) attacker–victim probabilities with frozen +16 inputs, conditional on no earlier event. Handle ties and round ends explicitly. Compare against the existing single window and an intercept-only time adjustment. The [possession value study](https://www.lukebornn.com/papers/cervone_ssac_2014.pdf#page=3) motivates competing transitions. [Crossfire](https://refrag.gg/blog/what-is-a-crossfire-cs2-teamplay-fundamentals/) and [trading](https://blog.scope.gg/trade-kills-en/) guides motivate comparing teammate aim and visibility weighted by angle at the shooter against pooled totals and shuffled angles. These are hypotheses for prediction, not causal claims.

## Early and delayed gun kills

Run worldavengeperiod16.py on development only. Freeze the surviving roster and features at +16. Forecast the first unique opposing gun kill at +17–48 and +49–128. Late training excludes early kills including ties. For prediction, multiply conditional late probabilities by predicted early null probability and the training fold fraction of early nulls without a tie. Ties are terminal nulls. A round ending without a qualifying kill counts as negative for the fixed horizon. This estimates recorded outcomes without a separate model for round ends. Clock changes the intercept only, role adds late interactions with repeat, trade and damage, and all allows every slope to change. Calibration thirds use eligible reads within each period, following the [discrete competing risks review](https://doi.org/10.1002/wics.1529).

The original scores reproduced. Strict development had 1,217 reads, 150 early and 309 late unique kills and one early tie. The full interaction model forecast 50.6 early trades against 58 observed and 90.1 conditional late trades against 93. Pair Brier edged from .449120 to .448680 (series difference interval −.004193 to +.003239). Team and map refits showed similarly small decreases. Trade Brier worsened from .087249 to .088333. Joint pair and period Brier was .484276 against .481610 with just a clock intercept. Winner Brier .131392 trailed the original role mixture .131232 and the difference against direct .131678 was uncertain. Retain the original.

At 60% the full model made 67 calls, 41 correct against 49 expected. Only six were correct half a second early, matching the original with six extra false alarms. No commentary or player advice. Validation and independent confirmation remain closed.

Next test whether angular spacing distinguishes shared spray lines from crossfires using living teammate aim and estimated optical access. Compare pooled and shuffled teammate geometry. The [spacing guide](https://flashback.gg/guides/cs2-trades-and-spacing) also motivates projecting time to clear sight from current movement. These are replay hypotheses, without evidence of perception or causal advantage.

## Simultaneous crossfire pressure

Run worldavengeangle16.py on development only. At +16, pool other living attackers with estimated wall, smoke and flash screened access to the candidate target. Include aim-weighted versions and products with the candidate shooter's access. Weight products by (1 − cosine of the separation angle at the target) / 2 and compute reverse pressure too. Compare with cyclic angle reassignment among other attackers and reassignment of the whole added block to another live target for the same shooter. The [sports tracking study](https://journals.sagepub.com/doi/10.1177/14738716231220539) motivated pooling pressure. Synthetic aligned, opposite, swapped and reverse cases passed and original race scores reproduced.

Only 28 of 1,217 strict reads had two screened lines to any one opponent. Angle rotation changed 108 of 24,700 directed rows. Target rotation reassigned 23,898 rows, including unchanged zeros. Full horizon victim Brier favored actual angles over shuffled (.429625 vs .431598, paired series difference interval −.004306 to −.000248), but the original scored .427959 and wrong-target .426201. Pair Brier worsened on all three splits against the original. Early pair Brier .172842 vs .170739 on strict, with 50.83 trades expected versus 58 observed. No robust evidence for adding these features.

Give the direct and conditional winner models identical signed pressure summaries. Mixing the angle forecast over role outcomes scored .131466 versus .131561 direct and .131244 setting the conditional role inputs to zero. All differences were uncertain. At 60% the angle model made 60 full-horizon calls, 36 correct vs 43.15 expected. Only six were correct half a second early, matching the baseline with four more false alarms. Keep commentary off. Sight is estimated, and this does not identify causal effects. Validation and independent confirmation remain closed.

Next test staggered engagement. Measure each prospective trader's closing movement in the 250 ms before the kill and separately through +16 against a frozen killer position. Control for current distance, aim and access and rotate velocities among live teammates. Distinguish attempts from successful trades. A [community review](https://www.reddit.com/r/GlobalOffensive/comments/1ib3as6) suggested this hypothesis. Individual plays remain unverified.

## Movement toward two reference points

Run worldavengeapproach16.py on development only. The [trajectory study by Honda et al.](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Honda_Pass_Receiver_Prediction_in_Soccer_Using_Video_and_Players_Trajectories_CVPRW_2022_paper.pdf) motivated testing movement before an event. Compare each surviving candidate's horizontal displacement over −16 to 0 and 0 to +16 ticks. Use the killer's position at 0 for closing and lateral movement. Add distance change to the victim's last living position at −1. Both versions already include initial distances to both points, refreshed aim, access, ammo availability, reload and damage. Rotate displacement vectors among living teammates and recompute projections at each recipient. The original trade scores reproduced.

Across 1,217 strict reads in 935 rounds, adding both victim-relative terms to killer-relative movement improved trader-or-none Brier from .184600 to .183191 (paired series interval for change −.002450 to −.000229). Team and map refits also favored the addition by .001391 and .001739, with intervals below zero on the same smaller sample. Trade occurrence improved from .088315 to .087627. The full versus rotated motion comparison remained uncertain. This exploratory result does not establish coordination or which movement direction is preferable.

Separately predict the first unique opponent to inflict gun damage on the killer in ticks +17–80, including lethal hits. The 204 cases measure successful contact, excluding misses and ambiguous first shooters. Adding post-kill movement to pre-kill motion improved strict player Brier from .189034 to .186451. Adding victim-relative terms gave .186539. At 40% the full model got 81/116 damage calls right and 33/58 trader calls right versus 80.03 and 31.29 expected. Only nine and eight were correct at least half a second early. Keep commentary off.

Winner Brier .132518 via predicted trades and subsequent deaths trailed state alone .131678. Direct with pooled signed movement scored .132779, and the conditional fit with both transition inputs zeroed scored .132002. No winner improvement. Next isolate pre versus post victim-relative terms, compare with a different teammate's frozen location and rotate only the victim-relative features. Separate trader assignment from any-trade probability. Validation and independent confirmation remain closed.

## Trade occurrence versus trader identity

Run worldavengeanchor16.py on development only. All prior scores reproduced. Following the distinction between event timing and marks in [Narayanan et al.](https://arxiv.org/abs/2103.04647), factor each fixed-horizon forecast into event probability and player probabilities conditional on the event. Verify their log losses sum to joint log loss per read. Evaluate identity separately only for observed events with multiple candidates. The mass hybrid replaces the baseline occurrence forecast alone, while identity replaces only the conditional probabilities. Neither hybrid consumes observed outcomes at inference.

Across 1,217 strict reads, trade occurrence Brier improved from .088315 to .087627 with movement relative to the victim. Adding only the pre-kill victim term reached .087711 and only the post-kill term .087881, both using the same +16 baseline. The mass hybrid recovered nearly all the player-or-none improvement (.183206 versus .184600 baseline and .183191 full). Identity alone scored .184531. On 141 observed trades with more than one candidate, conditional player Brier was .300371 versus .299292 baseline (change interval −.008103 to +.012445). The top candidate was correct 113 versus 112 times. This conditional count cannot be interpreted as live precision. At 40% the full forecast had 33 correct and 25 false calls, eight correct half a second early.

On 1,027 multi-candidate reads, control both distances and change the reference from the fallen teammate to another surviving teammate frozen at −1. Victim-relative player-or-none Brier .203330 beat peer .205040 in point estimate only (difference interval −.003524 to +.000247). Both smaller overlapping refits also favored victim with intervals crossing zero. Rotating only the two added features among candidates was inconclusive. No firm evidence of victim specificity. Winner Brier .132518 versus .132583 remained uncertain. Keep commentary off, validation and independent confirmation closed.

Next test whether team-level motion alone explains the occurrence gain. Hold player assignments fixed and compare average, strongest and nearest candidate movement with candidate-specific terms. The [trade guide](https://blog.scope.gg/trade-kills-en/) also motivates testing whether the entry player overlaps a teammate's sightline before dying, controlling for estimated optical access. These are replay hypotheses, without causal or perception claims.

## Average movement versus individual differences

Run worldavengeteam16.py on development only. Inspired by [collective movement research](https://pubmed.ncbi.nlm.nih.gov/24054894/), split each candidate's change in distance to the victim's last living position into the surviving team mean and the candidate's deviation from it. Compute separately over the 250 ms before and after the kill. Freeze conditional player probabilities at the baseline in every forecast. Refit only to obtain event probabilities, retaining candidate count and other approach controls. The previous approach scores and fixed-identity comparisons reproduced.

On 1,217 strict reads trade occurrence Brier was .088315 baseline, .088129 mean, .088057 nearest, .088462 maximum and .087095 deviation. Fitting mean and deviation together reached .086906 (change interval −.002379 to −.000420). Smaller overlapping team and map refits also favored the combined fit by .001047 and .001148. This exploratory improvement over baseline does not establish individual attribution. Rotating deviations among live teammates scored .087663 on strict, with an uncertain gap, and actually edged ahead on both smaller refits. With two candidates the rotation just negates the deviations. The combined model has extra flexibility and the tests are unadjusted for search.

Damage occurrence worsened from .088260 to .088946. Round winner Brier via the motion-aware trade and survival model moved from .132583 to .132493 (change interval −.000205 to +.000022), trailing state alone .131678. At 40% the combined model made 63 trader calls with 34 correct against 33.62 expected, 29 false and nine correct half a second early. Keep commentary off. No inference about intent, perception or causality.

Next hold the team mean fixed and test residual assignment with at least three candidates, using several within-team permutations versus an invariant spread term. Distinguish a changed distribution of movement from identification of the right player. Then test pre-kill sightline overlap. Validation and independent confirmation remain closed.

## Exact movement reassignment and roster calibration

Run worldavengeperm16.py on development only. All approach scores and the previous full-sample combined versus base comparisons reproduced. For reads with three or four potential responders, enumerate all 6 or 24 assignments of paired pre/post deviations while preserving the team mean. Average losses, including a separate comparison restricted to assignments with nobody in their original slot. Also average losses over six shuffled refits. Smaller rosters remain unchanged. Hold baseline responder probabilities fixed for downstream forecasts and calls. Score each fit's own conditional identity separately on observed events. The candidates column uses 0 for the combined three and four group.

On 778 strict reads trade occurrence Brier was .098089 with observed assignments versus .099912 across all assignments (series change interval −.003303 to −.000230) and .100756 across assignments with no correct slots. Both overlapping smaller refits favored observed over randomly assigned movement. This shows sensitivity to assignment. Gains over the baseline .099485, invariant mean and variance .099141 and shuffled refits .099508 were uncertain. Conditional player Brier on 110 trades was .351517 versus baseline .340453. Damage occurrence .101843 trailed .101438. Winner .163237 versus baseline path .163365 was inconclusive. Scores here apply to this roster subset only.

The model expected 110.17 trades overall but 63.81 versus 51 observed with three candidates and 46.36 versus 59 with four. Baseline exhibited similar opposite errors. At 40% there were 25 correct and 25 false trader calls, five correct half a second early. No commentary. Next compare a fold-trained nonlinear candidate-count effect with the existing linear term, controlling for opponent count and round stage. Check by roster, series and refit before interpreting the aggregate. Then investigate pre-kill sightline overlap and secondary threat coverage. Validation and independent confirmation remain closed.

## Nonlinear responder count and calibration

Run worldavengeroster16.py on development only. Prior motion comparisons reproduced. Add two count contrasts orthogonal to intercept and linear count over 1–4 responders. Context adds opposing survivors, side and elapsed round time at +16. Roster combines these. Preserve baseline conditional player probabilities. Following [subgroup calibration research](https://proceedings.mlr.press/v80/hebert-johnson18a.html), inspect raw read-level observed minus expected rates overall and in model-specific risk bands below 10%, 10–30% and at least 30%, resampling series. Score comparisons remain round weighted. This is an exploratory follow-up to errors on the same data.

Strict trade Brier improved from .086906 to .085414 with nonlinear count alone (paired change interval −.002670 to −.000379). Adding the contrasts to context improved .086714 to .085379 (−.002352 to −.000322). Both smaller refits agreed in direction with intervals across zero. For three responders the roster model expected 52.87 trades versus 51 observed, down from 63.81. For four it expected 51.63 versus 59, up from 46.36. Residual errors persist. At four responders in the middle band it expected 17.85 versus 26 observed. Interacting estimated access and aim with four responders worsened trade Brier across all splits. Do not extrapolate these numbers to opening kills.

Strict damage Brier worsened from .089169 to .089796 adding count contrasts to context. Winner Brier .132372 trailed state alone .131678. At 40% the roster model made 60 trader calls with 34 correct versus 32.66 expected. Only seven were correct at least half a second early. Keep commentary off. Validation and independent confirmation remain closed.

Next examine whether the prospective trader is exposed to a second opponent and whether allies cover that threat. Test trade survival separately from trade occurrence, with current optical access, wrong-player controls and matched winner inputs. Demo sightlines cannot establish perception.

## Secondary threats and survival after a trade

Run worldavengeguard16.py on development only. Keep roster trade probabilities, candidate allocation and winner coefficients fixed. Previous trade and winner scores reproduced. Fit death risk on training trades. Count any recorded trader death from the trade tick through 128 ticks later within the round. This includes same-tick deaths and does not guarantee two seconds of observation or an opponent gun kill. Among 151 strict trades, 29 traders died in that window.

Inspired by [defensive assignment research](https://arxiv.org/pdf/1405.0231#page=4), test whether another teammate has screened optical access to a secondary opponent threatening the trader at +16. Only six actual traders had any such incoming line and none had simultaneous coverage. This sample cannot resolve the effect of optical cover.

Exploratory second pass uses maximum and summed exp(−3D distance / 650) to other live opponents from the prospective trader and from the original killer. Discount each threat by one minus the closest supporting teammate's proximity to that opponent. Distances ignore walls and do not measure perception. Conditional death Brier improved from .150139 to .135226 (paired series interval for change −.024520 to −.004145). Both smaller overlapping refits favored the model. Trader proximity alone scored .142548 versus .152088 using another surviving teammate's distances. Original killer proximity alone reached .140105. Adding the backup discount to both distances changed .137089 to .135226 with an interval crossing zero. Do not attribute the whole gain to teammate support.

Across all 1,217 reads, joint trade and death Brier .021312 versus .021579 remained uncertain. Winner Brier stayed .132372. At 10% there were 49 calls with seven correct versus 7.65 expected, all seven at least a second before death. Keep commentary off. Next test positive-delay opposing gun deaths separately and distinguish round endings from survival. Compare proximity against navigation distance and prior motion before testing a matched direct winner model. Validation and independent confirmation remain closed.

## Trader death and round resolution

Run worldavengeterminal16.py on development only. All guard comparisons reproduced. Join each recorded death to its attacker and gun flag. Compute the round boundary from the cached replay tick plus remaining ticks. Use future ticks for outcomes and diagnostic subsets only. Following [competing risk guidance](https://www.ahajournals.org/doi/full/10.1161/CIRCULATIONAHA.115.017719), compare binary fixed-window incidence with a three-way fit for target death, competing termination and neither. The initial unregularized competing intercept failed convergence. The reported three-way fits use weak competing-intercept shrinkage and .001 smoothing per category.

Of 151 trades, 13 had a round boundary within 128 ticks, including nine on the trade tick. All 29 recorded deaths were opposing gun kills later than the trade and no later than the round boundary. Two shared the round-end tick. The cache does not establish ordering inside that tick. Excluding those deaths leaves 27 targets. Conditional death Brier improved from .144072 to .131638 with proximity (paired series change interval −.021994 to −.001647). Both smaller overlapping refits favored proximity but intervals crossed zero. On the 142 trades where play continued past the trade tick, the same comparison was .152329 versus .140072. This latter subset cannot be selected prospectively.

For the inclusive enemy gun target, competing versus binary conditional Brier .134808 versus .135226 was inconclusive. Across all 1,217 reads the competing fit scored .021360 versus .021312. At 10% it made 47 calls, seven correct, all at least one second before death. Keep commentary off. This tests survival only. Next compare navigation distance and approach movement with straight-line proximity, then test the resulting forecast against a direct winner fit sharing geometry. No causal or perception claims. Validation and independent confirmation remain closed.

## Directed routes to prospective traders

Run worldavengeroute16.py on development only. The [CS:GO spatial study](https://arxiv.org/pdf/2011.01324#page=4) motivates comparing route distance and straight-line proximity. Verify CS2 navigation files against the repository hashes. Recompute directed shortest paths on kill and +16 poses for secondary opponents toward the prospective trader and original killer, and supporting allies toward each secondary opponent. Fall back to straight-line distance for missing routes or endpoint errors of 180 units or more. Include the same validity flag for the comparison. Zero navigation change if a required route failed at either snapshot. All required routes were usable on 146 of 151 strict trades. Prior guard comparisons reproduced.

Conditional trader death Brier .135841 versus .134730 for straight-line proximity with the flag (series change interval −.007852 to +.010453). Both smaller overlapping refits favored routes with intervals crossing zero. Reversing direction scored .135797 on strict. Combining direct proximity and route differences gave .136879, adding navigation change .137360. The graph approximates paths between player positions. A shooter may only need to reach an angle with sight of the target. Changes in nearest map area can also mimic movement.

Give direct and transition winner fits the same state and signed means of proximity, route differences and invalidity. Strict winner Brier .133236 via predicted trade and death versus .133374 direct, .133203 with conditional inputs zeroed and .131678 state alone. No reliable winner gain. At 10% the route model called 47 trade-then-death events with eight correct versus 7.91 expected, all eight at least a second early. Keep commentary off.

Next test distance to the first available firing angle with frozen target and smoke instead of distance to the target itself. Compare against current optical access, straight distance and route distance, with wrong-target controls. Demo geometry cannot establish perception. Validation and independent confirmation remain closed.

## Distance to a potential firing angle

Run worldavengepeek16.py on development only. All prior route comparisons reproduced. At +16, freeze positions, active smoke and flash readiness. Give current screened access distance zero. Otherwise test standing eye rays from directed navigation centers within 460 units including the initial nearest-center offset (under 180). Test eye or torso against walls and torso against smoke, then decay the minimum distance exponentially at 230 units. Use zero weight when no tested point qualifies. The dry control ignores smoke at hypothetical centers only. A center does not guarantee standing clearance or arrival, and optical access does not establish perception.

Of 3,331 strict responder pairs, 126 had current screened access and 617 additional pairs had a possible angle. Smoke changed 191 values. Replacing the target with a live teammate of the target changed 826. Against a compact control with health, current access and aim-weighted access, damage history and both distance measures, trader-or-none Brier improved from .195715 to .189385 (paired series change interval −.010648 to −.001798). Dry scored .191884 and wrong target .196076. First damage player-or-none improved from .210104 to .199728. Both smaller refits favored these additions. The stronger existing roster and movement model still scores .179140 on trader-or-none. This is an incremental feature test on a weaker model.

For 151 actual trades, adding possible angles for secondary opponents to the previous distance model improved death Brier from .136879 to .129837 (change interval −.014492 to −.000394). Both smaller refits favored the addition with intervals crossing zero. Across all reads with previous trade forecasts fixed, winner .133223 versus .133236 remained inconclusive. At 40% the compact trader model made 50 calls with 21 correct versus 27.59 expected. Five were correct half a second early. No commentary.

Next add screened angles to the full movement and roster forecast, split event and identity effects, and jointly update trader death and winner estimates. Keep a matched direct winner control and compare smoke and wrong targets. Validation and independent confirmation remain closed.

## Firing angles in the full trade and survival forecast

Run worldavengefusion16.py on development only. All peek comparisons and prior roster event and player scores reproduced. Add potential access to the movement and roster occurrence fit and separately to the conditional responder distribution. Keep currently open lines in existing controls. Dry ignores smoke at hypothetical centers. NoSmoke also allows a zero-distance wall-clear line through smoke for the extra feature. Wrong changes the target and swap rotates the feature among surviving teammates.

Strict trader-or-none Brier improved from .179140 to .174721 (paired series difference interval −.008357 to −.000213). Both smaller overlapping refits also favored the addition with intervals below zero. Strict NoSmoke scored .178288, wrong .179307 and swap .179144. Updating occurrence alone gave .175260 and identity alone .178266. Conditional trader identity .276228 versus .299292 remained uncertain. Conditional first damage identity improved from .164725 to .146716 (−.032385 to −.004427) on observed hits with multiple candidates.

Combining the new trade distribution and secondary threat risk improved Brier for a trade without a recorded trader death in the next two seconds from .073942 to .071095 (−.004732 to −.001001). Both smaller refits agreed. Round endings can shorten observation. The trade-then-death difference was uncertain. At 40% the model called 69 traders with 38 correct versus 37.18 expected. Only seven were correct half a second early, unchanged from the previous model. No commentary.

Following the [expected possession value approach](https://www.barcainnovationhub.fcbarcelona.com/wp-content/uploads/2024/03/Decomposing-the-Immeasurable-Sport.pdf#page=3), weight the three conditional winner estimates by predicted outcomes. With the same signed mean angle inputs, winner Brier was .132323 via transitions, .132463 direct and .131912 with both conditional inputs zeroed. With state alone, .131686 via transitions versus .131678 direct. No clear winner gain. These are exploratory replay forecasts, without evidence of perception or causal credit.

Next test whether the value of a surviving trade varies with the resulting manpower balance and available time, with the same state interactions in the direct control. Keep forecasts fixed and rotate predicted responder assignments within each read. Validation and independent confirmation remain closed.

## When a trade could restore parity

Run worldavengeswing16.py on development only. Reproduced the prior firing-angle scores and the original direct and conditional winner fits. Following the contextual kill valuation example in [Xenopoulos et al.](https://arxiv.org/pdf/2011.01324#page=9), freeze the trade and trader-death forecasts. Update the preplant clock to +16 for direct and conditional fits. Both receive the same late-round and balance terms. Let the trade logit shift vary with the original killer's HP, last-player status, possible parity, time and side. Vary the subsequent death shift with responder last-player status, time and side. No future plant or round-end timing enters these features.

Across 1,217 strict reads, adaptive winner Brier .132241 trailed fixed .131835 and matched direct .131656 (adaptive minus direct series interval −.000416 to +.001659). Both smaller refits favored direct. Stronger shrinkage gave .131940. Rotating responder probabilities while preserving trade mass yielded .132258. Zeroing transition inputs in the conditional fit gave .131315, with no reliable advantage over the full forecast.

In 218 reads the killer's team led by one after the kill, so a surviving trade could have restored parity. Only 21 such trades occurred and six traders subsequently died. The adaptive model's average conditional win probability difference for a surviving trade versus no trade was 20.35 percentage points toward the responding side in these reads versus 11.24 elsewhere. The fixed logit model already implies 14.34 versus 10.40. These are fitted associations. The adaptive forecast worsened parity-subset Brier to .157942 versus .156948 direct. Avoid using these differences as causal commentary or player advice.

Next test whether the winner fit benefits from predicting alternative fights beyond trades. Compare the full directed next-kill distribution with a model restricted to trades, holding direct inputs fixed. Separate no event, repeat kills and kills elsewhere and test which victim's remaining HP is lost. Validation and independent confirmation remain closed.

## Alternative fights and victim resources

Run worldavengeallpair16.py on development only. The previous directed race scores reproduced. At +16 add potential smoke-screened angles in both directions for each opposing pair. Compete all pairs against a null including ties, then integrate conditional winner estimates. Compare a trade-only term with repeat kills by the original killer, trades against them and kills involving neither. Test individual HP and equipment deviations from living teammates' means. Rotate victims within shooter, or within shooter and trade status when testing role-specific effects. Verify shooter mass and side-only forecasts are preserved.

Strict pair Brier .442959 versus .449120 prior (paired series change interval −.013814 to +.002280). Both smaller overlapping refits favored angles. Gains concentrated in other fights (.093769 versus .097341), while repeats worsened (.067382 versus .066606). Distributing each shooter's probability uniformly across opponents worsened pair Brier to .487871. At 40%, 98 of 189 calls were correct versus 105.87 expected and 24 were correct half a second early. Previous counts were 88 of 169 and 21 early. At 60% correct calls fell from 36 to 32. Keep commentary off.

With inventory and current aim-weighted health exposure shared, role-based winner Brier .129645 versus .130833 for trades alone and .129649 direct. Neither paired interval excludes zero. Adding victim HP to role pricing gave .129722 versus .129924 after role-preserving rotation. HP without role scored .129823 versus .129855 uniform. No clear individual resource gain. Adding potential angles directly to the current exposure summaries worsened direct winner Brier to .131379. The geometry improves some immediate forecasts without demonstrating a round-win advantage.

Next examine repeat kills separately. Test shooter ammo, reload, recent cadence and redirecting aim to another enemy against the all-pair fit. Compare timing and live shooter swaps while preserving the current direct winner baseline. No causal or perception claims. Validation and independent confirmation remain closed.

## Aim redirection and gun history

worldavengeredirect16.py extends the all-pair fit at +16 ticks. Prior aggregate scores reproduced within 1e-7. Inspired by [FPS aiming research](https://www.csse.canterbury.ac.nz/andrew.cockburn/papers/fitts-game.pdf#page=3) and a [spray transfer guide](https://strikeistan.com/blog/spray-transfer-cs2/), test angular error scaled by apparent 32-unit target width, change with current geometry frozen, and recent discharge timing. Discharge counts proxy bursts. Exclude the future shot label. Rotate shooter features among living candidates for the same target as a control. Demo geometry cannot establish perception or intent.

On 1,217 strict development reads the joint model worsened repeat-kill Brier from .067382 to .069025 (paired series interval for change +.000488 to +.002911). It also lost to rotating shooter features (.067214). The first half-second after the read worsened from .018077 to .018942 with only 26 repeats. Team and map refits both worsened on repeats. Overall pair loss .442633 versus .442959 was inconclusive. At 20% the joint model called a specific repeat victim on 114 reads, with 30 correct versus 39.93 expected, 84 false alarms and only 13 correct at least half a second ahead. Avoid commentary triggers.

Winner Brier .129732 versus .129648 direct. Ammo, reload and scope alone gave .129525 versus .129645 with baseline transitions (difference interval −.000356 to +.000104). Small favorable signs on both team and map refits remain uncertain. Next isolate weapon readiness by shooter role, with matched direct weapon summaries and live swaps. Separate the probability of a repeat from target choice to test whether competing targets distort the former. Validation and independent confirmation remain closed.

## Shooter risk and conditional victim choice

worldavengenest16.py uses the +16 all-pair forecast as a reference. Factor each directed pair into shooter probability and conditional victim share. Refit shooter probability against no kill using candidate maxima, means and count. Fit target selection only within observed shooters on training folds and apply to all candidates. Changing only the conditional shares preserves shooter and repeat Brier as checked. Inspired by [nested choice theory](https://arxiv.org/abs/2112.07155), also try a fixed correction. Replace each shooter's summed pair probabilities with their Euclidean norm, then renormalize to preserve total kill probability and original within-shooter shares.

On 1,217 strict development reads, separate fits worsened pair Brier to .457324 from .442959 (series interval for change +.003963 to +.024913). Replacing shooter risk alone gave .455882. Replacing only victim shares gave .444185 and hurt in both team and map refits. Pooling each feature separately can combine different enemies' exposures. Retain pair-level context. The norm correction gave .442968 and its small winner change (.129586 versus .129645) reversed in both refits.

Within the weaker split model, using the shooter's own ammo, reload and scope beat rotating those fields among living teammates on pair Brier (.454776 versus .457284, interval −.004186 to −.000750). Team and map refits agreed in direction with uncertain intervals. Winner Brier .129670 versus .129849 swapped and .129648 direct showed no clear gain. At 20% the readiness model called 315 pairs, 127 correct versus 136 expected, 188 false and 48 correct at least half a second ahead. No advice or commentary trigger.

Next test own versus rotated readiness inside the stronger pair model with matched direct controls. Then test whether recent fire from an off-axis enemy predicts a target change, motivated by [BO3's spray transfer guide](https://bo3.gg/articles/cs2-spray-transfer-guide-how-to-hit-multiple-targets-without-resetting). Estimated threats and subsequent kills cannot establish perception or decisions. Validation and independent confirmation remain closed.

## Weapon state on both sides of the fight

worldavengeweapon16.py returns to competing pairs at +16. [Marshall et al.](https://research.tilburguniversity.edu/en/publications/enabling-real-time-prediction-of-in-game-deaths-through-telemetry/) considered weapon categories for both sides. Here the available signals are active ammo count clipped at 30, nonpositive count, reload and scope. Zero could mean missing data or a non-gun. Counts can proxy weapon type. The test cannot isolate magazine depletion. Rotate each player's block consistently across all opponents among living teammates, keeping lone survivors fixed.

On 1,217 strict development reads, directed kill-pair Brier fell from .442959 to .439103 (series interval for change −.006696 to −.001135). Rotated blocks scored .443373. Correct assignments also beat swaps in team (.421918 versus .427397) and map (.423749 versus .427586) refits with both intervals below zero. Shooter-only .440296 reproduced the prior study. The incremental gain from victim fields remains uncertain, as does the advantage over reading shooter state at the kill. Reload interacting with teammates' aim-weighted access to the same enemy gave .439106. This exploratory proxy cannot establish intentional cover.

At 20%, both models called 374 of 1,217 reads. Correct pairs rose from 147 to 155 versus 162 expected with weapon state, with 219 false alarms. Correct calls at least half a second early rose from 54 to 61, and one second early from 9 to 15. Keep this for offline analysis only.

Winner Brier .129523 versus direct .129649 remains uncertain. Adding the same signed team totals and exposure-weighted weapon features to both winner fits gave .129650 via predicted roles versus .129938 direct (interval −.001349 to +.000823). Team and map refits favored matched direct. No established winner gain. Next test incoming fire and target switches with both players' weapon fields held fixed. Validation and independent confirmation remain closed.

## Recent enemy fire and multiple possible targets

worldavengethreat16.py adds the prospective victim's last 16 ticks of gunfire, its interaction with reverse aim-weighted access, and whether they most recently hurt the shooter within 32 ticks (ties allowed). Keep both players' weapon state and existing damage history. Test older discharges and rotate cues among the same shooter's targets with the same screened access status. Gunfire has no recorded victim. Neither actual hearing nor intent follows from these features.

Inspired by [Refrag on crossfires](https://refrag.gg/blog/what-is-a-crossfire-cs2-teamplay-fundamentals/), check whether the next damage or kill involves an opponent farther from the crosshair than another with an estimated clear line after smoke and flash screening. This proxy cannot establish a switch. Among 1,217 strict development reads at +16 ticks, only 13 of 288 unique first opposing gun damage events over the next half second had multiple screened options including the actual victim. Only one hit the less aligned opponent. For kills through tick 128 the counts were 15 of 459 and three. Conditional victim negative log likelihood sums in the calls table use the observed shooter only for this diagnostic. Rotated cues beat real ones on both tiny subsets.

Combined cues gave damage-pair Brier .271512 versus .270226 and kill-pair .439817 versus .439103. At 20% the damage forecast made 279 calls, 128 correct versus 134 expected, 151 false and 36 correct at least a quarter second early. Keep offline. Discharge alone with reverse access gave winner .129341 versus .129523 (change interval −.000475 to +.000111). Team and map refits also moved favorably but intervals crossed zero. Kill-pair .439593 gives no support for improved kill prediction.

Next test whether recent discharge measures team pressure directly, comparing matched direct and role forecasts against stale and teammate-swapped cues. Expand target-choice sampling beyond the first post-kill fight before interpreting it. Validation and independent confirmation remain closed.

## Who fired versus how many fired

worldavengepressure16.py counts firing opponents per candidate shooter at +16, then weights by estimated firing access and aim. Team features include the shooter's own discharge. Individual features identify whether the potential victim fired and interact this with their reverse aim-weighted access. Recent shots cover ticks 1–16. The earlier control includes the initial kill tick. Weapon summaries and signed firing totals, screened lines and aim-weighted totals enter matched direct and role-based winner fits.

Rotate discharge among living teammates while keeping the initial killer fixed. This preserves team counts and changes assignments on 366 of 1,217 strict development reads. The direct model with real assignments beat rotation on winner Brier (.129621 versus .130250, series difference interval −.001224 to −.000126). Both team and map refits agreed with intervals below zero. However, earlier shots gave .129619, and the change from weapon summaries alone (.129938) remains uncertain. Breaking the association between who fires and who has a firing angle costs accuracy. We cannot attribute this to a response after the kill.

With identical direct inputs, using individual fire in the transition forecast scored .129300 versus .129621 direct (interval −.001392 to +.000834). Direct won both refits. Next-pair Brier .439593 versus .439103 without fire. Adding individual fire to team pressure scored .440619 versus .440275 rotating candidate discharge within killer status and bidirectional access strata for each shooter. This stricter pair-level control changed 364 reads. At 20% the individual model called 375 pairs, 151 correct versus 163 expected, 224 false and 60 correct at least half a second ahead. No commentary trigger or evidence of hearing.

Next isolate firing with versus without screened access and changed aim from the kill tick, conditioning on prior shots. Test support from a second teammate, motivated by the trade behavior discussed by [Durst et al.](https://d1qx31qr3h6wln.cloudfront.net/publications/v43i8_cgf15173.pdf#page=8). Validation and independent confirmation remain closed.

## Shared firing angles and new gunfire

worldavengesupportfire16.py sums other living teammates' screened lines and aim toward each opponent, excluding self in both directions. At +16 compare coverage, gains from the kill tick, previous discharge (−15 through 0), and new firing (1 through 16 after a silent previous window). Rotate new firing within live team, previous firing and original killer status. Current access does not identify who was aimed at when a shot was fired.

Among 1,217 strict development reads, 218 included new firing, 73 with a screened line to any opponent at +16. Only 20 had newly opened lines for such a player and 12 had simultaneous teammate coverage of the same enemy. Rotation changed screened assignment on 71 reads. Coverage with teammate count scored .436603 versus .439103 pair Brier (difference interval −.006208 to +.001274). Adding new firing to the prior-fire and coverage model scored .437561 versus .435798 rotated (difference interval +.000067 to +.003831). Trade Brier also favored rotation across refits. At 20% new firing produced 389 calls, 147 correct versus 168 expected, 242 false and 61 correct half a second ahead. No commentary trigger.

The combination of weapon summaries, earlier fire and overlapping angles gave .128865 direct round-win Brier and .128845 with predicted roles versus .129648 original direct (role difference interval −.003190 to +.001391). Both refits favored the combination over original direct but neither excluded zero. Matched role versus matched direct differed by only −.000020. Adding new firing worsened role Brier to .129510 and also hurt both refits. A second run reproduced the calls file byte for byte.

Next isolate overlap from weapon and prior fire summaries. Compare coverage concentrated on one enemy against the same number of lines dispersed across enemies, controlling team size and total aim. [Research on team convergence](https://doi.org/10.1108/TPM-10-2024-0124) motivates the question. This is a predictive test of demo geometry. Validation and independent confirmation remain closed.

## Does sharing the same target matter?

worldavengeconcentration16.py holds each live shooter's screened line count, aim-weighted total and previous firing flag fixed at the +16 read. Under independent uniform permutations of each shooter's opponents, expected overlap is the sum of products of row means for distinct teammates. A second control keeps line identities intact and divides each shooter's aim total evenly across accessible opponents. These are statistical controls, not physically realizable repositionings.

Among 1,217 strict development reads, only 28 had shared lines and 31 had a shooter with multiple lines. In just three reads did equalizing aim change any edge's product of own and allied aim by more than 1e-9. The original winner result reproduced at .128845 with predicted roles versus .128865 matched direct. Adding overlap to weapon and prior fire summaries gave .128865 versus .129619 (series interval for change −.002032 to +.000520). After including total screened line imbalance, observed overlap gave .128936 versus expected .128851 (−.000821 to +.001379). Team and map refits disagreed in direction. The result does not establish an advantage from concentrating coverage.

Next-kill pair Brier .437177 observed versus .437525 expected. Changing only victim shares with shooter probabilities fixed gave .437628. Equal aim scored .436894 and team size indicators alone .436504. A target HP interaction motivated by [BiCNet's focus-fire discussion](https://arxiv.org/pdf/1703.10069#page=7) gave .437113 with an inconclusive change. At 20% observed coverage gave 384 calls, 146 correct versus 167 expected, 238 false and 61 correct at least half a second early. No commentary trigger.

Next expand beyond +16 after kills. Audit development landmarks at the onset of gun damage for pre-existing teammate angles and multiple potential targets before fitting more interactions. Separate player information from spectator geometry. Validation and independent confirmation remain closed.

## Return damage at fresh injuries

worldinjuryangles16.py moves the read to the end of an opposing preplant gun hit after at least 64 ticks without such damage to that victim. Both participants were alive one tick before impact. Include lethal hits and short remaining rounds. Repeated episodes are allowed. This is a different sample from post-kill forecasts. The strict development set contains 14,942 reads in 1,798 rounds across 61 series. At −1 tick, 2,160 reads have at least one shared opposing line and 2,314 have multiple potential targets for a player. In 1,342 reads a teammate of the victim has an estimated line to the shooter.

Predict whether any other member of the victim's team deals gun damage to the original shooter in ticks 1–64. There were 1,605 replies. Baseline inputs include team resources, impact damage and health, range and the original pair's line and aim. Adding teammate coverage toward each participant one tick before impact reduced round-weighted reply Brier from .091306 to .076526. Distributing each player's line and aim totals uniformly among living enemies scored .082753 (current minus spread series interval −.007675 to −.004901). The team and map refits also favored actual coverage, by .007195 and .007000. Using coverage 16 ticks earlier scored .083721. This predictive signal could reflect ongoing fights or pre-aim. It does not establish a conscious reaction.

Direct winner Brier .154772 versus .154549 baseline shows no gain. At 40% the model made 811 reply calls, 490 correct versus 455 expected, 321 false and just 73 correct at least half a second early. These raw counts can include several calls in one fight. Keep offline and avoid revealing hidden enemies.

Next distinguish a teammate already firing from one who joins after damage. Predict the first responder among all living teammates and compare matched direct and transition-based winner forecasts. Later include no-hit opportunities, motivated by [Kavanagh et al.](https://rke.abertay.ac.uk/files/82316453/Kavanagh_AssessingPlayerPerformance_Accepted_2024.pdf#page=3). Validation and independent confirmation remain closed.

## Which teammate returns damage first?

worldinjuryresponder16.py forecasts a competing distribution over living teammates of the injured player and no reply within 64 ticks. At the end of impact, health updates and damage are known. Geometry and cue histories stop at −1. Two simultaneous first responders split label mass in each tied case. Exclude the two tied reads from identity counts. No survival requirement after impact. The shared panel refactor reproduced both earlier aggregates byte for byte.

Across 14,942 strict development injuries, 1,605 had replies. Conditional on a unique reply and at least two living candidates, the full model ranked the correct player first on 1,138 of 1,474 (77.2%) versus 930 (63.1%) with aggregate angles, individual range and equipment. Individual bidirectional angles alone got 1,126. Player Brier including no response improved from .161730 to .149951 with those angles versus .160496 rotating angles and .156637 with earlier angles. Recent discharge, prior damage to the attacker and step events gave .148749 and binary reply .070759. Steps alone added little over gun cues.

The strongest cue benefit predicted ongoing fire. Of 467 unique responders who fired in the prior 32 ticks, 180 hit within eight ticks versus 114 of 1,136 without prior fire. The active reply endpoint beat swapped histories in all three refits. Replies by previously quiet players did not. These bins are descriptive, informed by [FPS reaction research](https://web.cs.wpi.edu/~claypool/papers/csgo-lag-21/paper.pdf#page=6). Discharges do not identify a target and step events do not establish hearing.

At 40% the full model called a specific responder 766 times, 453 correct versus 478 expected and 313 false. Only 62 were correct at least half a second early. Mixing predicted active and quiet replies into the winner forecast gave .154415 versus .154449 direct with the same team summaries (series interval −.000094 to +.000030). No demonstrated winner gain or player advice. Next predict responses after 16 ticks by previously quiet players with pre-impact turn and movement controls. Validation and independent confirmation remain closed.

## Delayed first replies by previously quiet teammates

worldinjurydelayed16.py asks at impact whether the first return damage arrives at ticks 17–64 from a living teammate with no recorded discharge from −31 through 0. Earlier and active replies remain negatives. Ties retain fractional mass for training and Brier but are excluded from identity counts. The previous window ending at −1 gives 880 unique positives versus 876 now. In 677 of 876 cases the responder lacked a screened line to the attacker at −1.

Inspired by [Park et al.](https://doi.org/10.1145/3411764.3445217), separate view alignment, movement and change in tracking error. Add angular error to the attacker's torso even when the line is blocked. This uses spectator information. On 14,942 strict development reads the responder Brier including no qualifying reply improved from .101882 to .098926 (change interval −.003692 to −.002258), versus .101814 when rotating alignment among quiet teammates. Blocked reply Brier improved from .039825 to .038333. Both gains held in team and map refits. Motion from −8 to −1 gave .098670, an uncertain addition in strict. The earlier control spans −16 to −8, one tick longer.

When a unique qualifying reply occurred with multiple candidates, top choice rose from 565/795 to 637 with alignment and 642 with motion. At a 10% cutoff the full model called 1,290 times, 294 correct versus 254 expected and 996 false alarms. Only 160 were correct half a second early. Winner Brier .154644 versus .154667 direct, interval for change −.000049 to +.000002. No demonstrated round-win improvement. Alignment with a hidden opponent can reflect common lane geometry. It cannot establish awareness or support player advice.

Next replace hidden attacker coordinates with the injured teammate's location and prior observable cues. Compare against the spectator model and rotate cue sources. Validation and independent confirmation remain closed.

## Friendly geometry versus spectator knowledge

worldinjuryanchor16.py retains the delayed quiet first-reply target. The friendly inputs use the injured player, friendly health and roster, candidate equipment and step history, and relative friendly poses. Replacing enemy poses, enemy cues and all attacker-specific damage history with NaNs left every friendly design and direct winner summary unchanged. This is team telemetry at a known injury, not evidence that a player perceived these fields. [Partial observation research](https://arxiv.org/abs/1807.01281) motivates the comparison.

On 14,942 strict development reads, adding distance and height difference to the injured teammate improved player Brier from .107811 to .102749. Looking toward that teammate added little (.102715). Comparing headings and projecting 500 units along the injured player's view gave .102337. Adding changes since −16 gave .102300. The spectator control reproduced .098670. Combining spectator features with friendly geometry gave .097410 (change interval −.002153 to −.000435). For replies from players without screened access at −1, the combined model improved Brier from .038298 to .037447 and both map and team refits agreed with intervals below zero.

Among 795 unique qualifying replies with multiple candidates the friendly, spectator and combined models ranked 619, 642 and 669 first respectively. At 10% the combined model made 1,743 calls with 399 correct versus 342 expected, 1,344 false and 232 correct at least half a second early. No player advice. Winner pricing used only friendly summaries as its direct control. Predicted friendly replies worsened .218448 to .218484. This winner comparison lacks the usual spectator inputs and cannot establish a gain over the stronger direct model.

Next isolate spacing versus projected view in the combined model, test teammate swaps and restore a matched spectator winner control. Validation and independent confirmation remain closed.

## Spacing explains most of the improvement

worldinjuryspacing16.py retains the spectator model and adds only distance, its exponential decay and absolute height difference to the injured teammate at −1. Delayed responder Brier fell from .098670 to .097300 on 14,942 strict development reads (series interval for change −.002226 to −.000574). Rotating those features among live quiet candidates scored .098647. The improvement over the spectator model persisted in both team and map refits. The endpoint for replies without a screened line to the attacker improved from .038298 to .037410. These associations cannot establish whether closer positioning would have helped.

The full combination reproduced .097410. Projecting along the injured player's view or adding parallel heading did not beat the simpler spacing and ally-facing controls. Testing head or torso rays between teammates with wall and smoke flags gave .097240 with spacing versus .097300 without those rays, an uncertain difference. These checks were motivated by [orientation research](https://pubmed.ncbi.nlm.nih.gov/34355670/) and [trade spacing guidance](https://flashback.gg/guides/cs2-trades-and-spacing). Straight rays do not measure walkable distance.

Spacing ranked 667/795 first when multiple quiet candidates and a unique qualifying response existed. At 10% it called 1,746 specific responders, 407 correct versus 338 expected, 1,339 false and 237 correct half a second early. Keep offline. With common spectator and signed candidate summaries, full predicted replies gave winner .154008 versus direct .153994, no gain. Next test whether the response actually saves the injured player or removes the attacker, comparing ordered damage and death outcomes with identical direct controls. Validation and independent confirmation remain closed.

## Injury replies, survival and round value

worldinjuryorder16.py restricts to injuries with both participants and a teammate of the victim alive at impact. No later survival filter. Over 64 ticks or through round end, forecast three events jointly: teammate return damage to the attacker, victim death and attacker death by any cause. Fit conditional models on training outcomes and integrate all eight predicted combinations on held-out rounds. Factorization order does not imply temporal order. Inspired by [CS action valuation](https://arxiv.org/abs/2011.01324), compare winner forecasts using return damage alone, the two participants' net deaths, or the full joint outcome.

In 10,289 strict development injuries across 1,784 rounds, 1,205 drew a reply. The injured player died before it in 512, on the same tick in 14 and later in 129. Of 550 who remained alive, 330 had a teammate kill the attacker with a gun. Across all replies, 291 met the stricter trade definition requiring the attacker to kill the victim with a gun before a teammate killed the attacker with a gun. These counts describe sequences, without attributing survival to a teammate.

Including teammate count and spacing improved joint Brier from .629288 to .623293. Independent events with identical marginal probabilities scored .659352 (joint minus independent interval −.038404 to −.033629). Dependencies matter for forecasting what happens together. They gave no winner advantage over independent marginals.

Net deaths initially improved winner Brier from .164526 to .162077, while replies alone gave .164557. A stronger direct control interacting side with health, damage, timing, distance and geometry reached .161435. Integrating predicted net deaths with this same control reached .161290 (change interval −.000584 to +.000325). Team and map refits improved by .000866 and .000821 with intervals below zero. The strict incremental gain remains uncertain. This restricted population differs from the earlier injury sample.

Next compare matched nonlinear direct, auxiliary-only and integrated forecasts on these exact reads. Separate return kills from other causes and test how the casualty forecast changes with team size. Validation and independent confirmation remain closed.

## Does training on future casualties help the winner model?

worldinjuryheads16.py uses the same 10,289 nonlethal development reads. The extracted data loader reproduced both prior aggregates byte for byte. The side-aware linear reference reproduced across all splits. Three independently trained networks share initialization, signed inputs, train-fold standardization, round weights and a 32-unit SiLU layer. Average three seeds at 48 full-batch AdamW steps. Direct predicts the winner. Auxiliary adds half-weight cross entropy over the eight reply and death combinations during training. Integrated also learns one signed net-death coefficient in the conditional winner model. At inference it averages over predicted states only. [Self-predictive representations](https://arxiv.org/abs/2007.05929) motivate testing future supervision separately from inference.

Strict winner Brier improved from .163807 direct neural to .161464 auxiliary (series difference interval −.003160 to −.001524) and .161548 integrated (−.003250 to −.001288). Both beat direct neural in team and map refits. Preserving joint probabilities beat multiplying the same marginals (.161698) in all three splits. However, integration versus auxiliary alone was uncertain and neither surpassed the .161435 linear reference on strict reads. The direct neural model itself underperformed linear, so avoid claiming a new best. Raw five-bin calibration error was .0299 auxiliary versus .0383 direct neural, with repeated reads counted separately.

Next test training duration and a shuffled auxiliary task fitted only within training folds. Separate benefits of regularization from learning meaningful casualty structure. Then distinguish return kills and team-size effects. Validation and independent confirmation remain closed.

## What survives shuffling the casualty labels?

worldinjuryshuffle16.py permutes intact eight-way labels within training folds, separately by injured side and round weight. It verifies weighted class frequencies by side. The integrated control uses the same permutation for its realized death differential during training. Winner labels remain unchanged. Evaluate at 12, 24, 48 and 96 steps with three paired seeds and a fixed permutation per seed and fold. The 48-step real comparisons reproduced within 1e-8. The control follows the logic of [Lee et al.](https://openaccess.thecvf.com/content/WACV2023/papers/Lee_Inducing_Data_Amplification_Using_Auxiliary_Datasets_in_Adversarial_Training_WACV_2023_paper.pdf#page=4).

At 48 steps strict winner Brier was .163807 direct, .162114 shuffled auxiliary and .161464 true auxiliary. The true minus shuffled interval was −.001111 to −.000192. Integrated .161548 beat shuffled .162138 (−.001167 to −.000065). Both refits favored real targets at this duration but their intervals included zero. The shuffled task reproduced about 72% of the auxiliary improvement over direct, so a substantial part of the gain can occur without correct event labels.

At 24 steps shuffled auxiliary scored .162616 versus .163302 real. At 96 steps real auxiliary beat shuffled again but degraded to .165413. None of the strict neural checkpoints beat the .161435 side-aware linear reference. The difference depends on training duration, and the series intervals do not include seed or checkpoint selection uncertainty. No evidence yet for useful advice.

Next condition exchange value on manpower and side and distinguish teammate kills from other attacker deaths, motivated by [HLTV's discussion of trade value](https://www.hltv.org/news/42485/introducing-rating-30). Use matched direct interactions. Validation and independent confirmation remain closed.

## Manpower and who gets the return kill

worldinjuryexchange16.py recomputes live counts at impact. Interact total survivors with manpower difference, HP, armor and equipment, and distinguish the last opponent and last teammate. [Xenopoulos et al.](https://arxiv.org/pdf/2011.01324#page=7) motivate resource controls. Forecast six outcomes through tick +64 or round end. Distinguish neither death, victim alone, attacker alone by teammate gun kill or other cause, and both dead with or without an ordered trade. A trade requires the initial attacker to kill the victim by gun and a teammate of the victim to gun down the attacker on a later tick. Other casualties can intervene. Both deaths must fit the original injury horizon.

On the same 10,289 strict development reads, the stronger direct winner control improved from .161435 to .160926 (gain interval .000017 to .001032). Integrating predicted net deaths of the two participants gave .160643 (change from new direct −.000282, series interval −.000692 to +.000151). Pricing exchanges by manpower and return-kill identity gave .160686 versus .160667 without identity. This detailed forecast beat direct in team and map refits but the strict difference remains uncertain. No clear gain from identifying the return killer's role.

The model expected 389 ordered trades against 291 observed, including 105 versus 70 when the injured side was behind. At 10% only 70 of 563 calls were correct, 42 at least half a second before the return kill. For teammate gun kills with victim survival, 136 of 579 were correct and 26 half a second early. No commentary trigger. Next test separate clocks for the first kill and remaining response time against this overprediction, with a direct trade probability control. Validation and independent confirmation remain closed.

## Why the trade forecast ran high

worldinjuryclock16.py reproduced the previous strict trade Brier .026276 on 10,289 development injuries. Among 4,917 cases where the victim died, the conditional attacker-death model expected 695 deaths versus 506 observed. The final trade-given-both model expected 289 versus 291. Round weighting did not remove the issue (116.93 versus 86.76 weighted attacker deaths). Counts conditioned on actual branches are retrospective diagnostics.

Instead predict whether the original attacker kills the victim by gun before dying and before tick 64, then the chance of a teammate return kill given that opportunity. The timed version also integrates over four predicted first-kill bins ending at ticks 16, 32, 48 and 63. The return model uses log remaining time at bin midpoints. Only training uses realized timing, inspired by [multi-state clock models](https://est.ufmg.br/~enricoc/pdf/sobre/Putter2007.pdf#page=27).

Expected trades fell from 388.71 to 301.53 versus 291 observed. Strict timed Brier .025739 beat direct .026177 (series difference interval −.000668 to −.000251) and the earlier chain (−.000772 to −.000286). Team and map refits agreed. The simpler ordered model already scored .025739 and expected 301.89. Reversing timing bins hurt, but timing added no clear value over ordering alone. At 10% the timed model called 328 trades, 52 correct versus 49 expected, 276 false. Thirty correct calls preceded the return kill by half a second from injury, only 15 had that much time between kills. Keep offline.

Next repair the full death model with distinct competing first-death paths, then compare round value against side-aware direct and prior net-death controls. Validation and independent confirmation remain closed.

## Which participant dies first?

worldinjuryrace16.py forecasts whether either original participant dies within 64 ticks, which goes down first and whether the other follows. Four simultaneous deaths use a separate branch with training-fold prevalence. Other players can die between these events. The ordered variant explicitly splits off opportunities for the original attacker to be traded. The flip control first predicts attacker death regardless of order and fits separate victim models for each branch.

On 10,289 strict development injuries the ordered model expected 538 double deaths against 506 observed, down from 716. Joint Brier fell from .593386 to .587510 (series interval for change −.007712 to −.004017). Both refits improved. At 10% the ordered model made 318 trade calls with 49 correct versus 47 expected, 269 false and 29 correct at least half a second before the return kill. No live commentary trigger.

The flip control also corrected double deaths (534 expected) and scored .587150. This suggests fitting separate branches matters. Explicit timing alone cannot explain the improvement. Ordered trade Brier .025797 beat flip .026029, but net casualty squared error was worse (.544979 versus .543638). With the same net-death winner model, flip scored .160603 versus .160738 ordered and .160926 direct. The strict interval versus direct includes zero. Better sequence estimates have yet to translate into a reliable winner gain.

Next account for deaths elsewhere on the map, separating teammates who trade from parallel duels. Compare the full team's casualty balance with the two-player balance under shared direct controls. Validation and independent confirmation remain closed.

## Casualties beyond the original fight

worldinjuryparallel16.py forecasts each other live player's death within 64 ticks of a nonlethal injury. Use health at impact for eligibility and recorded death events as outcomes. The two original death times matched independently and no later death contradicted the live mask. Across 10,289 strict development reads, 878 contained a gun kill between two players outside the original pair. They may be fighting nearby. This does not identify a separate site.

Inspired by [Marshall et al.](https://research.tilburguniversity.edu/en/publications/enabling-real-time-prediction-of-in-game-deaths-through-telemetry/), control for nearby enemy count, resources and distance to both participants. Adding directed screened lines and aim improved player Brier from .020993 to .018753 (series interval for change −.002598 to −.001834). The gain held in team and map refits. Older angles scored .019606 and rotating the exposure block among other live teammates scored .020751. One-way sight indicators added little beyond incoming and outgoing lines and aim (.018784). Strict net casualty squared error fell from .127421 to .121840.

Across 61,054 candidate observations, 1,466 died. The full model expected 1,489. At 25% it made 1,007 calls, 402 correct versus 410 expected, 605 false and 121 correct half a second early. These are overlapping spectator observations. No player advice.

Integrating independent deaths outside the pair gave winner .160783 versus .160621 using only focal transitions with identical signed roster summaries, and .161067 direct. Neither strict difference excludes zero. Both refits favored focal transitions over adding independent deaths. Next test competing directed kills across the remaining roster to avoid predicting both sides of one duel independently. Validation and independent confirmation remain closed.

## Competing first kills outside the injured pair

worldinjuryoutside16.py forecasts one directed opposing gun kill within 64 ticks among live players excluding both original participants, or none. A separate duel can be nearby. Of 10,289 strict development reads, 9,884 offered candidates and 878 had an event. Split the single tied first tick across distinct pairs for Brier and omit it from alert counts. Keep no-candidate reads as deterministic null.

With current smoke and flash screened lines and aim, pair Brier .123334 beat resources and distance alone .148844, stale geometry .134711 and symmetric geometry .124910. Preserving every victim probability but distributing it uniformly among shooters gave .130846. Rotating shooters instead gave .145867. At 25% the full model made 459 calls with 216 correct versus 222 expected, 243 false and 54 correct half a second early. The rotation kept call volume and confidence but only 25 correct. Keep offline.

Combine the predicted side of that first kill with the original pair's predicted net deaths, assuming conditional independence. Winner Brier .160365 beat matched direct .161067 (series change interval −.001260 to −.000116). Team and map refits agreed with intervals below zero. Against the stronger focal-only .160621 the gain is uncertain (−.000507 to +.000011). Shooter rotation preserves the side of every possible kill and left winner probabilities identical by construction. The winner model cannot yet demonstrate value from specific shooter identity.

Next test whether resource and role of the surviving shooter add information beyond victim identity and side. Include matched direct summaries, fixed-victim rotations and the second kill. Validation and independent confirmation remain closed.

## Shooter resources and the next outside kill

Development only. Inspired by [multikill valuation](https://arxiv.org/pdf/2011.01324#page=9), worldinjurysecond16.py forecasts the next distinct gun kill outside the injured pair through impact +64 ticks. Fit the conditional race on unique first kills and remove the first victim in every hypothetical branch. Integrate over predicted first edges. Outcomes are repeat shooter, first shooter killed, another kill by either side, or none. Focal events may intervene. A shooter death need not be an intentional trade.

Strict joint Brier .009840 beat rotating first shooters at fixed victim .010024 (series difference interval −.000319 to −.000052). Occurrence alone was unchanged to six decimals. Just 61 second kills across 10,288 eligible reads included nine repeats and 20 first shooters killed. The model expected 60.15 overall but only 12.83 first shooters killed. At 5% the offline alert caught 30/61 with 150 false alarms and 19 hits at least 32 ticks after injury. No player advice.

Round winner Brier .160364 beat direct .161068 but essentially tied first side .160365 (difference interval −.000080 to +.000091). Team and map refits also overlapped zero against first side. Rotating shooters even scored .160343. No credible incremental winner gain from resources and roles.

Next test more frequent outside damage exchanges with matched first-side and victim controls. Validation and independent confirmation remain closed.

## Who hits first and who finishes

Development only. worldinjuryhit16.py uses the same competing edges and winner context as the outside kill study. Score the earliest positive gun HP damage between live opposing players outside the focal pair over ticks 1–64. Include lethal hits, split tied first ticks across distinct edges and omit ties from alerts. Estimate same-shooter same-target gun death by tick 64 conditional on that edge hitting first, including immediate kills. Integrate predictions over all edges and focal net deaths. Training uses observed transitions, held-out inference uses forecasts.

In 10,289 strict snapshots, 1,396 had outside damage (15 ties) against 1,295 expected. Directed pair Brier .182204 beat stale geometry .199158, symmetric .185020 and rotating live shooters while preserving victim mass .214788. At 50%, 191 of 297 spectator calls were right (190.92 expected), with 106 false alarms and just 22 correct at least half a second ahead. This is a replay locator. Estimated angles do not establish perception or intent.

First-hit side improved winner Brier over focal deaths alone (.160413 vs .160621, series difference interval −.000386 to −.000017). Adding conversion reached .160388 vs direct .161068, but failed to beat first kill .160365 (−.000047 to +.000089). Team and map refits also crossed zero against first kill. Rotating shooters scored .160395. No evidence that identifying the shooter improves round forecasts here.

Next isolate recent pressure at equal current HP using prior 32-tick damage to living players. Test whether a teammate turning toward the attacker by tick 16 predicts rescue among still unresolved fights, controlling for initial aim and exposure. Validation and independent confirmation remain closed.

## Which teammate responds after 250 ms?

worldinjuryturn16.py moves the forecast to tick +16. Both participants and at least one teammate are alive and no teammate has damaged the shooter since impact. Through +64 predict the first teammate to inflict gun damage on that shooter, or separately the teammate who kills the shooter with a gun while the injured player survives through +64. Either race can have no event. These 6,634 strict development reads are a different population from impact-time tests.

Control for initial aim and exposure, current estimated clear line, smoke, flash, movement, magnitude of rotation, recent gunfire, sound events and damage. Measure turn toward the attacker's impact bearing with that bearing held fixed. Rotate those features among live teammates within the same snapshot. First responder Brier improved from .124130 rotated to .120166 real (series difference interval −.005671 to −.002171). Team and map refits agreed. Rescue did not improve reliably (.042041 vs .042099). Current aim at the moving target helped rescue versus base (.041430 vs .042027, interval −.001095 to −.000152).

Adding the intermediate aim and change in angular speed to current aim gave no clear extra benefit on either task. Integrating predicted rescue gave winner Brier .162695 vs matched direct .162689. At 20% the path model identified 263 of 584 first responders with 339 false calls (264.52 expected hits), only 30 at least half a second ahead. Rescue identified 30 of 149 with 104 false calls (39.58 expected hits), seven that early. Demo motion cannot establish awareness, intent or causality. Keep these forecasts offline.

Next separate cover changes from rotation. Compare newly exposed and already exposed teammates while matching current aim, prior pressure and the attacker's return angle. Validation and independent confirmation remain closed.

## Who else will the attacker damage?

worldinjurycover16.py reuses the +16 landmark and adds the first teammate damaged by the original attacker with a gun through +64. Other hits may intervene. This measures damage, not deliberate target selection. Compare the previous current-aim model with attacker resources and aim at the injured player, then reverse sightlines and aim at each helper, visibility history at 0 and +8, then crossfire angles. [Controlled FPS experiments](https://research.nvidia.com/publication/2024-05_effects-network-latency-peeker-s-advantage-first-person-shooter-games) motivate the distinction between geometry and client visibility. We have demo proxies only.

Strict development Brier fell from .089787 to .083491 for which teammate takes damage or none (series difference interval −.009210 to −.003607). Team and map refits both improved by about .0056 with intervals below zero. Reverse threat alone contributed most (.089451 to .084064). Crossfire interactions added no clear gain. Of 398 events in 6,634 reads the full model expected 392.12. At 20% it correctly identified 171 players in 433 calls (180.40 expected), with 262 false calls and only 23 hits at least half a second early. Offline only.

First responder improved on strict (.119370 to .117266) but team and map intervals crossed zero. Rotating history within the same current sightline and flash eligibility class improved rescue Brier (.040278 to .039691). Only 28 of 256 newly clear geometric edges received a sustained edge in this rotation. No support for attributing gains to a specific player's change of cover. Winner Brier integrating predicted retargeting .162659 vs matched direct .162650.

Next model a single race between helper damage, attacker damage to a helper and continuation against the injured player, including same-tick ties. Test whether competing risks improve value beyond separate forecasts. Validation and independent confirmation remain closed.

## First gun damage involving the original shooter

worldinjurycontest16.py retains 6,634 unresolved development reads at +16. Forecast the first positive gun damage through +64 between the original shooter and any live opponent. Four causes are injured player replying, continued attack on that player, teammate hitting the attacker, and attacker damaging a teammate. Split the 93 tied reads over distinct directed pairs and exclude ties from alerts. Keep no event as a scored outcome.

Use the same features, shared coefficients within each model, cause indicators, aim interactions and first-event labels. Compare joint competition with separate normalization by cause. The separate model exceeded unit mass in 1,247 reads before scaling those rows to one. Joint directed-pair Brier .463433 beat separate .475729 (series difference interval −.016217 to −.008257). Team and map refits also improved. Rotating live helpers while preserving each cause probability worsened Brier to .481901. No-event Brier improved from .128674 to .122966. Expected event counts were 4,647 joint and 4,433 separate against 4,678 observed.

At 50% joint made 3,370 spectator calls, 2,286 correct against 2,299 forecast, 1,084 false and only 46 correct at least half a second early. Demo sight and sound proxies do not establish perception. No live advice.

Integrating predicted cause into round value scored .158289 against .158354 matched direct and .158272 separate. Both difference intervals include zero. Direct inputs changed from the prior study. Next distinguish rapid repeat hits from later exchanges using conditional time bins and test whether predicted timing adds winner value. Validation and independent confirmation remain closed.

## How soon will the first damage land?

worldinjurytiming16.py freezes the joint first-damage probabilities and partitions each edge over ticks 17–32, 33–48 and 49–64 after injury. Fit early and conditional middle probabilities on training event edges with fractional tie weights. Compare with training-fold timing frequencies per cause, a state model including recent fire flags, and timing rotated among live teammates within cause. Add shot recency, count and last intershot gap from the 32 ticks ending at +16 for both players. Demo shots cannot establish recoil recovery or intent.

Across 6,634 strict development reads, directed pair and time Brier .518890 beat fixed .523801, state .519460 and rotated .524911. The extra firing features improved the joint score in team and map refits too. Strict change vs state was −.000570 (series interval −.000794 to −.000347), concentrated in the early window. The three windows contained 3,990, 460 and 228 events against forecasts of 3,947, 456 and 244. Total event mass matched the previous study on every split.

At 20% the early window had 2,689 correct pair calls against 2,694 expected and 2,395 false alarms. Even at 5% the late window caught just 2 of 228 events with 124 false alarms. Keep this offline. Winner Brier .158363 vs .158337 for cause alone and .158379 direct gave no clear timing benefit.

Next test whether the damage removes a player or leaves them vulnerable to a follow-up. Compare conditional lethal and remaining HP forecasts against cause alone with matched direct features. Validation and independent confirmation remain closed.

## Target health after the next hit

worldinjuryseverity16.py holds the +16 directed race fixed. For each hypothetical hit predict target death that tick, survival with at most 30 HP, or survival above 30 HP. Death uses the death record. Estimate survivor HP by subtracting all recorded damage after +16 through the hit tick. The 30 HP split is exploratory. It does not represent a guaranteed weapon breakpoint.

Among 301 strict event edges aligned to exact pose snapshots, 64 reconstructed HP values disagreed, all on survivors and none across the 30 HP boundary. The discrepancy remains unexplained. Across all event edges 19 had competing same-tick damage, seven deaths lacked matching gun attribution and ten reconstructed zero indicators disagreed with death records. The sensitivity analysis excludes reads with any such flags, snapshot disagreements or tied edges from scoring only. Retain coarse categories and avoid precise HP claims.

Strict joint Brier .594275 beat training cause rates .699640. Target health and armor already reached .596705. Additional context improved by .002430 (series difference interval −.003589 to −.001190), also on team and map refits and 6,455 filtered reads (.596195 vs .598694). Death alone was inconclusive against health and armor. At 25% the filtered death calls had 968 hits vs 928 expected, 884 false alarms and only ten correct half a second early. Offline only.

Winner Brier .158592 vs cause .158480 and matched direct .158570 gave no gain. Next test whether the next exchange after a nonlethal hit concentrates on the weakened target or switches to a teammate, with fixed health and exposure controls. Development only. Validation and independent confirmation remain closed.

## Next target after a surviving injury

worldinjuryswitch16.py predicts the original attacker's first opposing gun damage over ticks 17–64, allowing incoming hits first. Following the separation of [damage output and target selection](https://ojs.aaai.org/index.php/AIIDE/article/download/12793/12641/16310#page=3), freeze the probability of any outgoing damage from the full model. Fit victim choice on training events, splitting ties. Compare state including health, angle, exposure and movement with indicators for the original victim or the most recent victim(s) from impact through +16. Full also adds counts, damage and a low-health interaction. Wrong rotates history among live opponents.

In 3,715 strict development reads with a subsequent hit, conditional target log loss fell from .140337 original to .136266 most recent (series difference interval −.007779 to −.000753). Team and map estimates agreed in direction but intervals included zero. In 235 of 6,634 reads the attacker had already hit someone else by +16. Excluding these erased the advantage (.123712 vs .123528). Across 287 subsequent hits with multiple estimated clear lines the difference remained uncertain. A different victim from the original does not establish a new intentional switch.

All-read target Brier .370126 most recent vs .370862 original was inconclusive. Full forecast 210.67 hits on other opponents vs 205.5 tie-weighted, compared with 310.43 from state. At 20% full gave 54 correct other-target calls against 41.38 forecast, 51 false and only two correct half a second early. Offline only. Winner Brier .159175 full vs .159163 any outgoing damage showed no additional value. The direct model includes new history summaries.

Next test a race between outgoing damage and the shooter's death, with competing teammate intervention and reciprocal threat. Development only. Validation and independent confirmation remain closed.

## Can the attacker hit again before dying?

worldinjurystopper16.py uses the +16 unresolved cohort and races the original attacker's first outgoing opposing gun damage against death from any cause through +64. Retain intervening incoming hits. Separate same-tick outcomes and neither. Subdivide death first by whether an injured player's teammate killed the attacker with a gun. Subdivide hit first by whether the attacker dies later through +64. These are observed sequences and do not establish rescue intent or causality.

In 6,634 strict development reads there were 733 deaths first, 11 ties, 2,186 neither and 558 deaths after another hit. Holding event and tie probabilities fixed, order Brier .427499 beat training-fold frequencies grouped by attacker HP and incoming clear lines .432449, and a smaller state model including aim .429962 (series change interval −.004198 to −.000504). Both gains held in team and map refits. The teammate subset showed no clear improvement. Predicted 109.7 teammate kills before another hit against 97 observed. At 10% only 8 of 73 calls were correct against 11.4 expected, three at least half a second early. Offline only.

Integrating the detailed sequence worsened winner Brier to .159222 vs .158662 matched direct (difference interval +.000111 to +.001007) and .158917 using one death forecast. Team and map estimates also favored direct with intervals crossing zero. Keep the direct winner baseline. Next test a shared auxiliary training objective predicting event order without feeding sequence probabilities into round value, with a matched shuffled-label control. Validation and independent confirmation remain closed.

## Does learning the sequence improve winner prediction?

worldinjuryauxorder16.py adds a shared 24-unit residual network to the previous fold-specific linear winner logit. Use the same +16 inputs, 24 updates and three initializations. The winner never consumes event labels or predictions. Direct blocks auxiliary updates to the shared layer. Compare six-state supervision at weight .25, a training-only shuffle within side and round weight, and coarse hit/death presence. A [gradient agreement](https://arxiv.org/abs/1812.02224) variant blocks opposing auxiliary updates to the shared layer while continuing to train the event head.

Strict development winner Brier improved from .161237 direct neural to .158422 with event supervision (series change interval −.004470 to −.001217). But shuffled labels scored .158387 and coarse labels .158319. Neither team nor map refits separated real from shuffled labels. The original linear .158662 remains competitive. The direct neural model degraded relative to linear, so the apparent gain is consistent with regularization. Among 1,266 reads in the 40–60% bucket, the auxiliary model forecast 629 wins against 574 observed.

The event task itself learned meaningful distinctions. Six-state Brier .507647 beat shuffled .650376 across 6,634 strict reads, with similar team and map results. Gating allowed roughly 28% of shared auxiliary updates and worsened sequence Brier to .541918 without a clear winner benefit (.158507). No player advice or causal claims.

Next shift to coordinated recovery after an opening kill. Test whether a retreating defender with a teammate moving closer faces fewer equalizers than one retreating alone, controlling for current geometry and team advantage. Validation and independent confirmation remain closed.

## Does moving toward the opening killer predict fewer equalizers?

worldregroup16.py uses exactfield's 1,373 intact 5v4s one second after an opening gun kill. Score the next death through opening +320 ticks. A unique opposing gun kill against the leading side equalizes, including trades on the opener. Ties, other causes and short rounds without a qualifying next death are negative. Separate binary heads forecast equalizer, trade, extension and the leading side winning. These winner scores are for a different cohort from injury studies.

Measure opener displacement away from the nearest surviving enemy's opening position, and teammate distance closed toward the opener's fixed initial position. Each descriptive cutoff is 45 game units. Of 250 retreats, 40/158 with an approaching teammate faced an equalizer vs 13/92 without. These are Euclidean movement proxies. Pressure may drive both approach and risk, so this association cannot support advice to stay away.

Adding approach to current geometry, cues, opening exposure and movement worsened strict equalizer Brier from .161238 to .162202 (series difference interval +.000234 to +.001716). No clear improvement vs rotating displacement among the four live teammates or vs current state in team or map refits. Winner Brier .198344 vs .196052 current state. At 40% the state baseline identified 105/336 equalizers, 80 false alarms, 100.81 hits forecast and 53 correct at least half a second early. Spectator evaluation only.

Next distinguish backup that covers the same opponent from movement toward a location. Test changes in shared threat sightlines and aim with a matched wrong-opponent control. Development only. Validation and independent confirmation remain closed.

## Shared threats and projected sightlines in the 5v4

worldshared16.py forecasts 16 combinations of the four opposing players and four roles (opener kills, opener traded, ally kills, ally dies), plus no qualifying next death. Score at +64 through +320 as in worldregroup16. Current coverage pairs an enemy sightline to the opener with an ally's line to that enemy. Only 11/1,373 reads meet this condition after estimated smoke and flash. Opening plus current opponent links beat rotating allied links on strict joint Brier (.623307 vs .631076) but tied averaging support over opponents (.623549). No reliable evidence for a specific backup tactic.

Follow-up using exactfield's cached projections from movement through +64. Move both endpoints horizontally with collision checks and test static lines at .25, .5 and 1 second. In 111 reads both links could open, possibly at different horizons. Projections omit future smoke and flash and do not establish perception or traversability. Inputs contain no observed future motion.

Strict joint Brier .585617 improved 6.0% over current .623067 (series difference interval −.046706 to −.028149), also beating teammate velocity substitution .604422 and reverse .617036. All three comparisons held on team and map refits. Named trader Brier .207542 vs .216746 current. At 25% the projection correctly named 61 of 187 traders with 79 false alarms, 58.11 hits expected and 25 correct at least half a second early. Offline only.

Integrated winner Brier .199590 vs .199747 current remained inconclusive. Next isolate opener, teammate and enemy displacement, and separate individual opening lines from simultaneous coverage. Development only. Validation and independent confirmation remain closed.

## Which projected movements carry information?

worldmover16.py refits all eight combinations of motion for the opener, four allies and four surviving opponents. Freeze each selected group's projected positions only. Keep current features fixed. For two stationary endpoints use static map rays, consistent with the projected rays ignoring smoke and flash. The CSV names opener, ally and enemy denote the frozen group. Following [trajectory attribution work](https://arxiv.org/abs/2110.05304), average each group's incremental Brier reduction over all six reveal orders. Verified the three contributions sum to the full gain per read. This attributes predictive information to groups, not causal effects or individual merit.

Across 1,373 strict development 5v4s, projection improved joint opponent and role Brier by .026836 over static rays (series interval .018655 to .035378). Opponent motion accounted for .016895, about 63%, vs .006780 opener and .003160 allies. The opponent contribution held in team (.015709) and map (.016100) refits. Ally intervals included zero. The endpoint explicitly identifies an opponent, so this does not establish which team played better.

102 reads had both projected lines to the same threat at the same sampled horizon. Matching times showed no clear advantage over cyclically shifting ally coverage (.000599 gain, interval −.000083 to .001242). The original pooled projection reproduced .585617 and 61 correct named traders in 140 calls at 25%, including 25 at least half a second early. Winner Brier remained inconclusive against direct with projected summaries (difference +.000076). Offline only.

Next distinguish predicting opponent identity from direction and role. Hold opponent probabilities fixed while testing whether return angles and support change who wins the exchange. Development only. Validation and independent confirmation remain closed.

## Locating the next fight versus predicting its winner

worlddirectionstage16.py decomposes next-event log loss into occurrence, opponent given event, opener versus ally involvement given opponent, and kill direction given those choices. Verified per-read additivity including no event, and reproduced the earlier projection baseline. On 1,373 strict development reads, movement projection reduced log loss by .157842. Occurrence contributed .043787, opponent identity .071725, opener involvement .037849 and direction only .004481 (direction interval crossed zero). The direction component is averaged over all reads, with zero contribution when there was no qualifying event.

Freeze the predicted mass for every opponent and opener/ally combination. Train a separate binary direction model on qualifying training events. Represent allies by the nearest live teammate to each opponent, selected at prediction time. Opposing health, armor, equipment, ammo, flash and range differences plus role nearly matched the model adding reciprocal aim and projected lines (.298865 vs .298850 direction contribution). Rotating angle and projection features across opponents did not reliably hurt.

The new direction model improved equalizer Brier from .161538 to .154904 and joint Brier from .585617 to .579766. Both gains held in team and map refits. At 25% it named 64 of 187 traders correctly with 74 false calls, 57.66 correct expected and 26 correct half a second early. Offline only. Winner Brier .197788 beat the previous integrated .199590 on strict but did not beat simple movement .197429. Team and map winner intervals crossed zero. No causal claims.

Next replace nearest teammate with a probability distribution over all four eligible teammates. Test actual pair resources and return angles against swapped assignments and a direct winner baseline using the same summaries. Validation and independent confirmation remain closed.

## Which teammate participates in the next kill?

worldallychoice16.py keeps opponent and opener involvement probabilities fixed. For the four teammates, fit conditional choice on training events using both directions. At inference score every pairing. Fixed retains the earlier direction forecast. Full estimates direction per pair and integrates over assignment. No future identities enter prediction.

In 350 strict events involving a teammate, given the opposing participant, the model ranked the right teammate first 251 times vs 230 for nearest distance. Assignment Brier .377719 beat probabilistic distance .465545 and current sight .416997, including team and map refits. Substituting peer velocities gave .382899 and 253 correct. The strict interval crossed zero, so the projection benefit cannot be attributed confidently to individual velocity. Across all 1,373 reads, allocating fixed role mass improved directed Brier from .600353 nearest to .586588. At 25%, full named both participants and direction correctly 31 times against 35.79 expected, with 65 false calls and 13 correct half a second early. Offline only.

A compact direct winner model with mean and maximum pair features scored .190447. Integrating roles reached .189091 (series change interval −.002516 to −.000306), but team and map intervals included zero. Retaining earlier direction with the same summaries scored .188906. The improved absolute level relative to the previous .197788 deserves a feature audit. The gain cannot be credited to assigning teammates.

Next isolate which pooled pair features improve round prediction, including a matched compact baseline with team economy, armor, alive HP, side and clock, and compare against permuted pairings. Development only. Validation and independent confirmation remain closed.

## Why did the compact winner model improve?

worldpoolaudit16.py reproduces .190447 direct and .188906 integrated Brier on 1,373 strict development 5v4s. Compare twelve feature sets using the same folds, penalty and optional predicted next roles. Core uses side, clock, opener HP and equipment. Adding means and maxima of teammate versus opponent HP, armor and equipment differences improved direct Brier from .203573 to .189546 (series change interval −.018708 to −.009848). The gain held in team and map refits. Adding geometry alone to core scored .204778. Team totals alone with core reached .190040. Pair-specific coordination is unnecessary to explain most of the gain.

Following the [set pooling](https://arxiv.org/abs/1703.06114) distinction, verified that compact means and maxima survive both joint teammate reordering and reassignment of resource channels alone. A separate exposure-weighted resource difference changed on 1,367 reads when reassigned. The true alignment did not beat the rotated control (.190742 vs .189877 direct). A permutation-invariant summary cannot diagnose which teammate carried the advantage.

Team resource differences plus core scored .189223 direct, .187841 integrated. Adding ammo and flash to the pooled resource features scored .188898 direct and .187837 integrated. Integrating roles improved strict scores but the corresponding team and map intervals crossed zero. Role predictions include additional geometry and event features, so this does not isolate architecture. In the compact integrated 80–100% bucket 270 of 320 leading sides won against 280.7 expected. No new live alerts.

Next compare the resource baseline against direct heads with matched projected threat and cue summaries, then integrate predicted roles with those same inputs. Separate improvement due to context from nonlinear role prediction. Validation and independent confirmation remain closed.

## Matched role supervision in 5v4s

worldmatchedrole16.py uses a five-component mixture with identical inputs, fold-specific linear offset, initialization, width and optimizer across arms. The five outcomes are opener kill, opener traded, ally kill, ally death and no qualifying event. Compare marginal win training alone, marginal plus role classification, conditional winner training plus role classification, and the latter shuffled within training side. Average three seeds. At inference all arms average win probabilities using their own predicted mixture weights. The earlier edge model has additional input detail and is a separate reference.

On 1,373 strict development reads, adding recent gunfire, sound and damage summaries worsened direct winner Brier from .189223 to .191574. Adding projected and current threats gave .191620. At 32 steps joint .192546 beat win-only .209351 but tied shuffled .192148. An exploratory eight-step check reduced win-only to .192188, erasing the apparent joint gain (.192100). Neither step count showed a reliable winner advantage for role supervision across team and map refits. Retain the resource baseline.

Role Brier at 32 steps .563279 beat shuffled .693125 across splits. At 25% the opener trade forecast caught 74 of 187 trades, with 116 false calls and 34 hits at least half a second early. It expected 83.91 correct calls. The eight-step model expected only 455 no-event outcomes against 715 actual. The unlabelled mixture components have no assigned tactical meaning. Offline only.

Next investigate whether role value varies by side, equipment disadvantage and time remaining. Test small interaction terms against matched resource-only models and prior edge forecasts. Validation and independent confirmation remain closed.

## Does trade value depend on the clock?

Motivated by [HLTV’s analysis of opening trades](https://www.hltv.org/news/42485/introducing-rating-30), worldrolecontext16.py keeps the predicted four roles fixed. Fit conditional winner logits using training outcomes and integrate forecast role probabilities at inference. Trade means that the next qualifying kill removes the opener within the four seconds after the +64 landmark. Elapsed time comes from freeze end through the landmark. Estimate time left as 115 seconds minus elapsed before plant, masking that feature after planting. Never use the realized round end.

Of 1,351 preplant 5v4s, T openers' teams won 38/72 after a trade and CT openers' teams 59/113. Just 11 reads had under 20 seconds remaining, including one trade. Only 22 were already planted. No late-clock or postplant conclusion is justified. At 25% the preplant alerts caught 87 of 185 trades with 88 false alarms, 74.27 correct expected and 40 hits at least half a second early. Offline only.

Adding side, time and gear interactions for trade value moved strict winner Brier from .188379 to .187927 but worsened team and map estimates. An exploratory follow-up without extra equipment interactions let the trade coefficient vary with clock and side times clock. Strict .187043 vs .187537 fixed (series difference interval −.001183 to +.000107). Team and map point estimates also improved vs phase alone, but intervals crossed zero and both remained worse than the simpler relative resource plus role model. Keep the prior baseline.

Next test objective progress using current bomb location or carrier distance to sites, distinguishing late rotations from time alone. Development only. Validation and independent confirmation remain closed.

## Site access and the bomb after an opening kill

worldopenerbomb16.py extends [nearest-player site distance](https://arxiv.org/pdf/2011.01324#page=3) to second arrivals and carrier location. Use directed navigation distance to two approximate radar footprints, falling back to straight-line distance when disconnected or far from the mesh. Compare the closest and second closest players on each team, possession status, and bomb proximity, defender margin and support at the nearer site. These are route estimates, not actual arrival times.

At opening +64 use the latest scheduled inventory observation at or before cutoff and no earlier than the latest recorded pickup. Require one living T carrier. For an unresolved drop, use the dropping player's position, which may differ from where C4 lands. No eventual plant coordinates or future pickup labels enter. Among 1,373 strict reads, 1,039 had estimated carriers, 232 drop proxies, 80 unknowns and 22 already planted. Keep unknowns and mask bomb location after planting.

Integrated winner Brier .185506 vs .187841 relative baseline was inconclusive (series difference interval −.005274 to +.000640). Team refits worsened to .198743 vs .194246 and map refits to .200519 vs .195233, both intervals above zero. On carrier reads .180445 vs .180581 substituting another live T was also inconclusive. Predicted 975.57 leading-side wins vs 980 observed overall. Retain the relative baseline. No player advice or alerts.

Next test whether fewer site features transfer better. Compare just the nearest and second-player route margins with a fixed distance scale and use eventual plant within 15 seconds as an auxiliary target only. Development only. Validation and independent confirmation remain closed.

## Will the bomb go down in the next 15 seconds?

worldplantwindow16.py scores 1,351 preplant 5v4s at opening +64. Verified clock offsets against plant flags across all 1,373 reads. Label a completed plant 1–960 ticks later, retaining short rounds without a plant as negatives. Plant times are targets only. Reuse the last known carrier and drop proxies and directed routes to approximate sites. Correction to c91db493. The original linear fits inherited the broader 5v4 training mask despite preplant scoring. Refit downstream heads on preplant rows only and replaced the aggregates below. Upstream edge forecasts still use both phases of training rounds.

Strict plant Brier fell from .102215 with resources, side and time to .070070 including routes and C4 (31.4% reduction, series change interval −.040796 to −.024351). Second-player access improved .078589 to .073759. Holding possession indicators fixed, adding bomb position improved .073076 to .070070. Substituting a live teammate for the carrier scored .073648, reversing defender site assignments .074132. All these contrasts held under team and map refits. They support predicting objective progress, not causal claims about rotations.

The model expected 175.88 plants against 173. At 50% it called 104, with 76 correct against 74.26 expected, 28 false alarms and 64 correct at least five seconds early. At 25% it found 112 with 93 false alarms. Spectator replay only.

Integrated winner Brier .186631 vs .187745 without site features was inconclusive. A three-seed neural winner head with auxiliary plant supervision scored .193880 vs .195131 direct and .196041 shuffled, still worse than linear resources .189274. Next test whether projected casualties change the first two arrivals and whether a competing plant versus equalizer model improves early commentary. Validation and independent confirmation remain closed.

## Plant or equalizer first?

worldplantparity16.py scores the first completed plant, first return to equal positive live counts, or neither within 15 seconds. Process deaths together by tick regardless of source. Split same-tick ties equally for scoring. Among 1,351 strict development reads there were 82 plants first, 533 equalizers first (47 after intervening death ticks), 736 neither and no ties.

Three-class Brier was .460543 versus .544430 for training-fold frequencies and .502497 for resources, time and side (series interval for change against the latter −.053742 to −.031602). This gain held on team and map refits. Site and bomb context alone reached .465994. The remaining advantage from aim and projected engagement paths was uncertain (−.010894 to +.000395), as was the difference against teammate movement substitution (.462688) and separate binary fits (.461523). Demo geometry estimates opportunities. It cannot establish what players perceived or why they moved.

At 50% the model called 20 plants first with 12 correct (12.92 expected), eight false and nine correct at least five seconds early. Equalizers had 212 correct in 360 calls (217.86 expected), 148 false and only 37 correct at least five seconds early. Across all reads it expected 81.45 plants first and 537.77 equalizers first. Spectator analysis only.

Integrating the race into winner predictions scored .188993 versus .188285 for matched direct features and .188465 with separate forecasts. No winner gain. Next split immediate trades from later equalizers and test whether predicted casualties alter second-player site access. Development only. Validation and independent confirmation remain closed.

## How early can we identify a trade on the opener?

worldtradetime16.py revisits the previous race. Its original implementation penalized the parity intercept only and smoothed only the separate event targets. With both intercepts free and no event smoothing, reversing the label order reproduced the probabilities within 1e-6. Use .460591 versus .502396 base and .461536 separate for the symmetric comparison.

At +1 second the 1,351 surviving preplant 5v4s exclude first-second trades by design. Among parity-first events, opponents killed the opener on the equalizing tick 86 times in (1,2] seconds after the opening kill and 108 times in (2,5]. The other 339 equalizers include later trades and deaths of other players. Same-tick events cannot resolve ordering. This is a restricted trade proxy.

For the earlier trades, adding bidirectional aim filtered by sight geometry, smoke and flash proxies to site and projected path features cut strict Brier from .053897 to .047712 (series change interval −.009319 to −.003129). The direction held with intervals below zero on both team and map refits. Adding paths over aim was uncertain (.048625 to .047712), as was substituting teammate motion (.047804). Later trades showed little signal (.073850 vs .074249 with site context alone).

At 50% the early model found 18 of 86 trades in 34 calls against 23.35 expected. Only five correct calls had half a second of lead. All seven later calls at 25% were false. Use for spectator replay searches only. These proxies cannot establish what players saw or what caused a kill.

Collapsing timing predictions back to the original race scored .465737 vs .460591 pooled. Winner Brier .189108 was worse than matched direct .188285 (difference interval +.000005 to +.001682). Keep direct for this comparison. Next test updated versus frozen aim on identical surviving fights with fixed future windows, including whether a different teammate takes over. Development only. Validation and independent confirmation remain closed.

## Who trades the opener?

worldturntrade16.py uses the same 1,351 preplant reads at +64 ticks. Predict which of four surviving opponents kills the opener on the equalizing tick before a plant by +128, or none. Of 86 early equalizers credited against the opener, one was a non-gun kill credited to the dead opening victim. Retain that read as none. Fit grouped probabilities over the other four candidates and a null outcome. Hold +64 geometry, flash and smoke gates, routes and projected paths fixed while replacing yaw and pitch. These are feature controls on surviving fights, not historical predictions.

Strict five-class Brier was .092732 with current aim, .096105 frozen at +32 (change interval −.006076 to −.000795) and .097705 frozen at opening. Freezing only potential traders gave .095020 and freezing only the opener .093885. The +32 result was uncertain in both team and map refits. Rotating current pair aim between live candidates scored .096890. Adding earlier aim and positive alignment changes scored .094625 vs .092796 with rotated histories. No clear incremental benefit from tracking changes.

Among the 85 actual trades, current aim ranked the trader first 64 times, versus 65 frozen at +32 and 61 frozen at opening. The conditional_mass column is four-class Brier weighted by trade occurrence over all reads. Multiply strict means by 1351/85 for event-only scores (about .372 current vs .382 at +32, uncertain). The joint improvement alone cannot establish better trader identification.

At 50% the model called 24 specific traders, 14 correct against 14.99 expected, ten false and just two correct at least half a second early. At 25% it found 31 in 69 calls with five wrong identities among 38 misses. Spectator replay only. Demo aim cannot establish perception or intent.

Winner integration used total trade probability and scored .188535 vs .188285 for direct summary features. Three-seed auxiliary trade supervision scored .195341 vs .197429 neural direct and .196030 shuffled, inconclusive against shuffled and worse than linear direct. Next test whether earlier damage or gunfire cues identify traders beyond range and geometry alone. Development only. Validation and independent confirmation remain closed.

## Which recent cues help identify a trader?

worldcuetrade16.py keeps the +64 prediction, candidate set and five outcomes from worldturntrade16. Reconstructed ticks +1 through +64 from the event log and verified both half-second counts against the cached discharge, step and opposing gun damage channels. Pair damage counts require a positive gun hit between the candidate and opener. Discharges have no target. Step coverage was missing for 32 of 1,373 reads before filtering. Include an availability flag in both step comparisons. These are recorded emissions, with no inference about who heard them.

Strict development scores on 1,351 preplant reads and 85 trades. The previous aim baseline reproduced .092732. Adding shots and pair hits for ticks +33 through +64 scored .090059 (series change interval −.007543 to +.002185). The corresponding team refit worsened to .104822 vs .102578 and map refit was nearly flat at .103166 vs .103298. Keeping both half-seconds in separate bins scored .091957, pooled .090086. Adding recorded steps to both bins scored .092118 vs .092060 with coverage alone. A 16-tick half-life scored .090593 vs .091141 with shots alone and .093031 rotating cue bundles between live candidates. None of those decay contrasts excluded zero.

Both recent-only and decayed models ranked 70 of 85 actual traders first vs 64 with aim alone. At 25% the decayed model named 35 correctly in 66 calls (35.05 expected), 31 false with four wrong identities and seven correct at least half a second early. At 50% only 18 of 35 were right against 24.07 expected. Keep these as exploratory spectator replay searches.

With per-channel maxima of both bins in the winner context, integrating trade probability worsened strict Brier to .188263 vs .187797 direct. Auxiliary supervision scored .198462 vs .199921 neural direct and .198187 shuffled. Retain direct. Next separate already-active duels from new responders and test the first shot after a teammate is hit against matched firing without recorded damage. Validation and independent confirmation remain closed.

## Can we anticipate which opponent hits the opener next?

worldreplystate16.py forecasts the first positive enemy gun damage on the opener in ticks +65 through +128 by one of the four opponents alive at +64, or none. Keep intervening kills, plants and early endings in the denominator. Split first-tick ties equally (none in strict development). Among 1,351 preplant reads, 155 had such a hit. Of 5,404 candidate opportunities, 84 of 4,974 with no recorded shots or hits on the opener during +1 to +64 were first, versus 37 of 341 firing without a hit on the opener and 34 of 89 already landing one. These are activity groups, not intent or evidence that someone heard a cue.

Adding prior fire and directed hit counts to sight, aim, distance, aggregate projected paths and round context improved binary hit Brier .071726 to .069811. Identity including none was uncertain (.155950 to .153730). Adding candidate aim even behind cover reached .144156. Project both players along their recent displacement with collision limits, then add the fraction of three projected positions with a clear static ray and its interaction with angular alignment. Strict five-class Brier fell to .136637 (change interval −.013399 to −.001245), also better than reverse .144209 or live teammate movement .146512. All three comparisons excluded zero on team and map refits. Geometry omits future smoke changes and player decisions.

Among hits, movement ranked 134 of 155 shooters first versus 131 with angular alignment alone. The conditional Brier improvement and the quiet group improvement individually remained uncertain. Conditional mass is scaled by hit prevalence. The 50% spectator threshold named 59 correctly in 89 calls (64.97 expected), 30 false and only four correct at least half a second early. Separate group calls need not be mutually exclusive.

Integrating predicted responder groups into a winner head scored .190507 vs .190542 with direct summaries including movement. Auxiliary hit supervision .202495 vs .204768 neural direct and .204156 shuffled. No clear winner improvement. Next separate shooter-only from opener-only movement and test earlier landmarks on common surviving fights. Development only. Validation and independent confirmation remain closed.

## Whose movement predicts the next hit?

worldreplymovers16.py removes the shared projected path summaries from the prior comparison. Fit the same first-hit target for +65 through +128, using current resources, angle, sight proxies, distance and one second of recorded cues. Compare static features to adding the fraction of clear projected rays at 16, 32 and 64 ticks ahead and its interaction with angular alignment. The shooter is each candidate in turn. Projection uses only preceding displacement. The quiet endpoint uses the +64 grouping from the prior study.

At +64, strict five-class Brier was .144280 static, .143383 moving only the opener, .134661 moving only the candidate and .133752 moving both. The joint projection improved over static by 7.3% (series change interval −.018672 to −.001952), also beating reversed .143813 and teammate .146782 motion. It beat opener-only across strict, team and map refits. The smaller difference against shooter-only was uncertain on strict (−.007956 to +.006403), clearer on both refits. Separate single-player projections together scored .137655. No clear evidence for an interaction beyond these two inputs on strict.

The joint forecast ranked 135 of 155 shooters first vs 130 static. Conditional identity loss alone remained uncertain. Binary hit Brier improved .067231 to .062298. At 50% the model named 61 correctly in 88 calls (64.36 expected), 27 false and four correct at least half a second early. Spectator replay only.

The +32 feature comparison conditions on the same 1,351 preplant +64 survivors, so it cannot measure deployable early accuracy. Earlier inputs scored .175991 vs .179004 static, uncertain. Holding the projected instant at absolute +96, updating all inputs from +32 to +64 improved .176893 to .136186. This includes updated resources and cues. At +32 the 50% cutoff gave 16 correct in 31 calls, four at least a second early.

Winner Brier .190553 integrating any-hit probability vs .190493 direct with matched maxima. Auxiliary .199551 vs .201962 neural and .201244 shuffled. No winner gain. Next start with everyone eligible at +32 and include intervening deaths and early hits as competing outcomes. Development only. Validation and independent confirmation remain closed.

## Can the model warn before the fight?

worldreplyrisk16.py selects all 1,549 development preplant 5v4s at +32, including 198 outside the previous +64 cohort. The shared design refactor reproduced the prior study. Inputs end at +32. The previous second of cues includes the opening kill. Forecast the first enemy gun hit on the opener through +128. Stop at the first death, completed plant or round end, counting a hit on that tick so lethal shots qualify. Split simultaneous shooters equally (none here). This stricter target differs from the previous study.

134 reads had hits by +64, 122 exited without one and 1,293 continued. Of the latter, 104 had a qualifying hit by +128. Fit early shooter probabilities, exit conditional on no early hit and later shooter conditional on continuation. Multiply by predicted continuation probability at scoring. All endpoints use all eligible reads. Never supply actual continuation to a forecast.

Strict early shooter-or-none Brier .104618 with both projections vs .113278 static (7.6% reduction, series change interval −.015695 to −.002311). Reversal .113536 and teammate .111873 were worse. Both single-mover comparisons were uncertain. Early improvement over static was uncertain on team and map refits. Late .125399 vs .125475 static offered no clear advantage. Across the entire window a direct fit beat the staged forecast .196142 vs .199520.

At 50% the early model named 52 of 134 correctly in 82 calls (57.93 expected), 30 false and none half a second early. At 25% the late model named two of 104 in 21 calls (6.49 expected), 19 false. Across both windows at 50%, 70 of 109 were correct but only three at least half a second early. Spectator replay only. Movement proxies do not establish perception or intent.

Winner integration .191647 vs direct .191510. Auxiliary supervision .196030 vs neural direct .196256 and shuffled .196396. Retain direct. Next test a direct forecast of sustained exposure or withdrawal after opening contact instead of issuing delayed shooter calls. Development only. Validation and independent confirmation remain closed.

## Is motion predicting sightlines or casualties?

worldopenerexposure16.py predicts the state at +64 from all 1,549 preplant +32 reads. All roster records were present at +64 and all rounds reached that tick. Any intervening death took precedence in 197 cases. For the other 1,352, an opponent had a clear eye-to-head or eye-to-torso ray to the opener after smoke and flash gates in 99 cases, leaving 1,253 blocked. Keep plants after the read. This is a snapshot. It cannot prove perception, uninterrupted exposure or an intentional retreat.

Strict three-class Brier .220828 vs .236988 static (−.023167 to −.009582), .278419 training-fold current-state rates and .280270 short-history rates. Motion helped across team and map refits. Isolating motion in the casualty head scored .223411 and retained the advantage across refits. Motion only in the conditional exposure head scored .231419 with uncertain refits. Projecting exactly to +64 scored .222920. Exposure alone remained uncertain (.054267 vs .054701). The combined score mainly reflects better casualty and blocked-state forecasts.

Of 141 initially exposed openers, 35 had no clear line at +64 with nine alive, 37 remained exposed at the second snapshot and 69 had a casualty somewhere in the round by then. At 50%, 11 of 20 loss calls were correct. For the 1,408 initially blocked, only two of 15 new-line calls at 25% were right (62 events). At 75% the casualty forecast got 34 of 41 calls right (35.39 expected), covering 34 of 197 deaths with at most half a second of warning. Use only for spectator replay selection.

Winner integration .192060 vs .192132 direct was uncertain. Auxiliary exposure supervision .198303 vs neural direct .200101 and shuffled .198432 did not beat linear direct. Next separate the opener dying, a teammate dying and an opponent dying, with controls for distant fights. Development only. Validation and independent confirmation remain closed.

## Does the next casualty involve the opener?

worldcasualtypair16.py scores the first death in +33 through +64 on 1,549 preplant +32 reads. Check each live victim against earliest valid death ticks. Among 197 casualty rounds, split the simultaneous first victims evenly for 60 opener, 36.5 ally and 100.5 opponent outcomes. A separate 40-edge forecast requires a unique first kill by a live opponent. Two posthumous kills and a simultaneous pair count as no qualifying edge. Of 194 qualifying kills, 113 involved the opener and 81 did not. The latter can include nearby teammates in the same fight.

Strict development victim-or-none Brier fell .172126 to .152441 with projected motion across all opposing matchups (series change interval −.026242 to −.012965). The victim head pools incoming features per live victim. Directed kill-or-none Brier fell .168975 to .151646, vs .163445 projecting only pairs involving the opener. Both gains over static and opener-only held on team and map refits. Reversing motion scored .167680 and borrowing live teammate velocities .167761 for directed pairs. Replacing the joint forecast with independent attacker and victim draws conditional on attacking side preserved both marginals and scored .152109 (change interval for joint −.001031 to +.000153). Specific pair dependence remains unproven.

At 50% the model named 33 correct pairs in 63 calls (41.98 expected), 30 false and 14 correct at least a quarter-second early. It ranked the pair first in 119 of 194 events, identical to the independence control. For victims alone 37 of 67 calls were correct with 11 at least a quarter-second early. Spectator replay only.

With team resource differences, opener equipment and pooled maxima in the direct winner context, integrating predicted victim roles improved strict Brier .191099 to .189825 (−.002124 to −.000489). Team .195169 vs .195712 and map .197356 vs .197414 remained uncertain. Static victim integration scored .189905, so the winner gain cannot be credited to movement. Auxiliary opener-death supervision .199251 vs neural .201080 and shuffled .198896 did not beat linear direct. Next strengthen direct with role-specific pooling and compare multiple casualties before attributing value to predicted roles. Validation and independent confirmation remain closed.

## Forecasting two or more casualties

worldcasualtycounts16.py starts at +32 on the same 1,549 intact preplant reads. Count all deaths in +33 through +160, including simultaneous deaths and short rounds. Reconstructed earliest valid deaths by slot agree with cached timestamps. There were 207 opener, 165 allied and 410 opposing deaths, with 180 rounds reaching two or more. This endpoint includes unrelated fights and does not require a single attacker.

Fit a shared binary survival-risk model across nine live players with incoming features from 40 directed pairs. Convolve the individual death probabilities assuming conditional independence into 50 possible role-count combinations. Check total mass and means against summed slot probabilities. Compare against direct logistic fits using global maxima, separate opener and team summaries, or differences between teams. Features include only data available at +32 and projected motion.

Strict multiple-casualty Brier .072114 vs .076089 for direct role summaries (5.2% reduction, series change interval −.007332 to −.000505), .077447 global direct and .077579 without projection. Gains over all three held across team and map refits. Per-player Brier fell .041324 to .039332 and net casualty count MSE .449936 to .437521 with projection. At 50% the model made 101 calls with 66 right vs 69.98 expected, 35 false, 52 at least half a second and 38 at least one second before the second death. Role direct got 64 of 104 right. Lead is to the second casualty only. Spectator replay only.

The previous first-victim winner comparison reproduced. Integrating two-second counts into global context scored .189585 vs .191099 direct, uncertain vs .189825 first victim or .189875 static counts. Against direct team differences .190620 the change interval spanned −.004051 to +.002210. Within the team difference context integration scored .190545, within separate roles .192792 vs .193196 direct. Auxiliary supervision .203496 vs neural direct .205581 and shuffled .205021. No robust winner gain beyond stronger controls. Next separate same-side chains, trades and simultaneous outcomes and test dependence against independent count forecasts. Development only. Validation and independent confirmation remain closed.

## What happens after the first predicted kill?

worldcasualtychain16.py fixes the two-second multiple-casualty probability from the prior study at +32. Of 180 sequences, 35 involved consecutive kills by the same player, 56 an immediate kill of the first killer, 49 another teammate killing an opponent and 30 the other side killing someone else. Three sequences tied at the first or second death and seven failed the live opposing gun criteria. Keep all ten unresolved using training-fold rates. Do not skip intervening deaths. These are the first two deaths after the read, excluding the original opener.

Fit directed pair choices on resolved training sequences. Enumerate the predicted first pair and remove the first victim from both roles before normalizing second-pair probabilities. No observed future identity enters inference. Conditional models redistribute the same probability of multiple casualties. Rotate the first shooter among live teammates while preserving the first victim and side.

Reusing first-kill scores for both choices reached strict six-class Brier .174220 vs .178376 for training-fold pattern rates (series change −.007251 to −.001058), .183594 for rotated shooters, .176302 fitting both positions jointly and .176827 fitting the second separately. All four comparisons held on team and map refits. This identifies useful structure in sequence forecasts without establishing causal reactions.

Trade-specific Brier .032364 vs .032427 for rates remained uncertain. Expected only 31.36 trades vs 56. At 25% three of 16 trade calls were right and none a second before the second death. Four of 13 repeat calls were right, two a second early. Keep for spectator analysis only. Winner integration .190821 vs .191099 direct was inconclusive. Trade auxiliary .198148 vs neural .201080 and shuffled .198522 remained worse than linear direct. Next fit a conditional reply model with explicit trade and repeat effects and test calibration using training-only folds. Development only. Validation and independent confirmation remain closed.

## Does explicit retaliation improve the two-kill forecast?

worldcasualtyreply16.py reproduces all previous call aggregates. With the same two-second multiple-casualty probability, train a legal second-pair choice on resolved training sequences conditional on the observed first kill. Score by summing over all predicted first kills, excluding the first victim from the response. Add repeat, retaliation and same-team indicators. A support variant interacts retaliation with responder proximity to the victim and projected ray alignment toward the killer at the +32 read. These are proxies for opportunity, not evidence of perception or intent.

Separately split each outer training set by series into two inner groups. Predict the resolved sequence mix out of fold with the reused first-kill model. Apply smoothed observed-to-predicted frequency ratios to the four resolved classes, renormalizing without changing unresolved or total multiple-death probability.

Strict trade totals improved from 31.36 expected to 46.92 with explicit replies and 55.35 with frequency correction vs 56 observed. Trade Brier .032421 and .032597 respectively did not beat reuse .032364. At 25% explicit replies identified 11 of 56 in 37 calls with two at least a second before the second death. Correction found 12 in 44 calls with three that early. At 50% all five explicit and all six corrected calls failed. Keep out of commentary.

Strict joint Brier .175299 explicit, .175396 support and .174626 corrected vs .174220 reuse. Team and map refits also favored reuse by point estimate. Explicit replies beat swapped first shooters (.183433) but added little over legality alone (.175357). Winner .190892 vs .191099 direct was uncertain. Retain reuse. Next compare predicted first-kill uncertainty with updated forecasts issued immediately after the first observed kill on the entire eligible risk set. Development only. Validation and independent confirmation remain closed.

## Refresh at the observed kill

worldkilltrigger16.py starts with 1,549 +32 reads. Trigger on the first subsequent death only if it is a unique opposing gun kill by a live shooter through +159. Forecast the next death through +160, counting ties, invalid edges, other causes and no subsequent death as no qualifying reply. Retain short rounds. This produces 549 reads including 35 repeats, 56 trades, 49 other same-side kills, 30 other opposite-side kills and 379 nulls. CSV lag 32 denotes the starting cohort. Lead time starts at the observed kill. Do not compare these scores directly with unconditional two-kill predictions.

All arms know time left, the observed kill roles and which players remain. With geometry frozen at +32 the strict pattern Brier was .405562. Adding recorded shots, steps and damage through the trigger gave .397581 (uncertain). Damage alone gave .398024. No claims about actual hearing. Refresh range, sight proxies, aim and projected movement to +64 only for triggers strictly after +64. Verify unchanged geometry for earlier triggers. With the same event records, refreshing improved pattern Brier to .382497 and exact directed pair including null from .419270 to .403686. Both differences held in team and map refits.

For the 360 later triggers, pattern Brier improved from .324215 to .302219 (series change interval −.039971 to −.004050), also holding on refits. Trade alone .056327 vs .060408 was uncertain. Reversing projected movement scored .309877 on patterns, also uncertain. The benefit cannot be assigned to motion alone.

At 50% refresh made 23 trade calls with 12 right vs 14.90 expected, 11 false, three right at least half a second early and two a second early. At 25% it found 26 of 56 with 29 false. Spectator replay only. Integrating refreshed replies scored .178231 vs .178130 direct with matched summaries. Auxiliary trade supervision .199565 vs neural .201784 and shuffled .199670. Next compare the last available pre-kill geometry with event-tick poses on the same eligible fights and isolate aim from distance updates. Development only. Validation and independent confirmation remain closed.

## Which pose update matters at a kill?

worldkillpose16.py matched 548 of 549 triggers on demo, round, tick, shooter and victim. Verified the live roster one tick before and on the kill. Retain the unmatched read with earlier poses. The three shared models reproduced prior call aggregates. Update position including crouch and orientation separately, recomputing angular error while keeping earlier wall, smoke, flash and projected ray estimates fixed. The prior control still receives the kill announcement and current event records. Only pose timing differs.

Strict next-pair-or-none Brier .391762 with kill-tick poses vs .403686 with earlier snapshots and .403858 updating positions alone (change against the latter −.020694 to −.003561). Both contrasts held on team and map refits. Strict response pattern Brier .370181 vs .382497 earlier, .382380 position alone, .375141 orientation alone and .370040 one tick before the kill. Updating only the killer’s orientation with current positions gave .380646, updating only opposing players .374300. Rotating angle changes among surviving teammates scored .381536 with uncertainty spanning zero. These features describe demo geometry and cannot establish which cue caused a reaction.

At 50% the model called 25 trades with 16 correct (16.57 expected), nine false and only four correct half a second early. Trade Brier .072428 vs .075193 earlier remained uncertain. Use for spectator replay only. Winner integration .179185 vs .178896 direct with pose summaries and .205347 with auxiliary supervision. Next isolate current clear rays and smoke from aim, including pre-kill and teammate controls. Development only. Validation and independent confirmation remain closed.

## Fresh sightlines versus fresh trajectories

worldkillrays16.py retains all 549 triggers, using earlier inputs for the one unmatched kill. Cast eye-to-head and eye-to-torso static rays separately at the kill and one tick earlier. Render active smoke ellipsoids on torso rays at each time and gate by the source flash proxy. Among matched surviving opposing pairs, 648 directed rays cleared static geometry, 271 of these intersected smoke and 95 more failed the flash gate. Only 18 directed flags changed in the last tick. The proxies omit transient holes, detailed cloud shape and actual perception.

Updating poses and sight together improved strict attacker–victim-or-none Brier .403686 to .379284 (6.0%, series interval −.039927 to −.010283), with gains across team and map refits. Holding pose updates fixed, refreshing sight alone improved binary event Brier .132280 to .123009 but pair improvement over .391762 remained uncertain. Pair scores were .384966 walls only, .380992 walls plus smoke, .384746 walls plus flash and .378463 with prior-tick pose and sight. No isolated smoke or flash gain established on strict.

Keeping earlier motion projections and updating sight gave .379284. Replacing the projection with collision-limited movement estimated from the final 16 ticks scored .382612 vs .397644 reversed and .391416 borrowing live teammate velocities. The new projection failed to improve over the earlier one in any split by point estimate. Next test preserving both histories and measuring movement slowdown and reversals at the kill.

With current sight and earlier motion, the 50% trade threshold found 17 of 56 in 29 calls (19.56 expected), 12 false and four correct at least half a second early. Spectator replay only. Winner Brier .180780 versus .180715 direct with matched summaries and .206480 auxiliary. Development only. Validation and independent confirmation remain closed.

## Do slowdowns and reversals forecast the next duel?

worldkillbrake16.py retains the 549 triggers and reproduces the five shared controls. Of 4,384 matched surviving player histories, 424 had horizontal displacement drop by at least 20 units between adjacent 16-tick windows ending at the kill. Another measure identified 166 reversals with both displacements at least 10 units and cosine at most −.5. Flags may overlap. The missing trigger has a missingness indicator. These are movement summaries and cannot establish individual keypresses.

Strict next-pair-or-none Brier .376854 with earlier and latest projected rays vs .379284 earlier alone and .382612 latest alone. Adding both displacement lengths scored .376828, positive slowdown .378306 and reversal .377250. Rotating earlier movement among living teammates while retaining the final displacement scored .381069. The series interval for actual minus rotated was −.008726 to +.000953. No reliable incremental gain.

Current ammo, positive clip, reload and scope flags scored .374684 vs .376854 without them (−.005129 to +.000647). Including health and armor scored .375172 vs .382657 substituting teammates’ equipment and health. That contrast held across refits, but improvement over omitting the fields was uncertain and using 16-tick-old values scored .374235. A positive clip does not establish firing readiness.

At 50% the weapon variant called 28 trades with 18 correct vs 19.09 expected, ten false and four correct at least half a second early. Keep for spectator replay only. Winner integration with turns .182091 or equipment .182104 vs .182068 direct with motion maxima and equipment differences by trigger side. Auxiliary .202229 vs neural .203988. Next test whether prior weapon class and recent firing intervals explain readiness beyond clip counts. Development only. Validation and independent confirmation remain closed.

## Does the last shot interval help?

worldkillrhythm16.py uses only same-round gun discharges within 128 ticks through each kill trigger. Join absolute tick to the demo’s unique gun name at that tick. Leave ambiguous names unknown. Of 4,392 survivor observations, 1,231 had fired recently, 1,108 had an identified latest gun and 816 had two consecutive distinct discharge ticks with the same identified name. The last fired gun can differ from the active weapon. No inference of actual cooldown or audibility.

Against the current ammo, reload and scope baseline, add discharge recency, known-name flags, weapon families and decaying AWP/SSG 08 recency. Strict next-pair-or-none Brier .370871 vs .374684 baseline and .373856 with recency and known-name flags alone (change vs recency −.008187 to +.001907). Team and map refits favored weapon family by point estimate with intervals spanning zero. Adding the measured intershot gap and remaining interval proxy worsened strict Brier to .373028 vs .370987 with just gap availability added to family (change +.000328 to +.003827). Do not adopt the gap features.

At 50% the family model made 28 trade calls with 17 correct vs 19.04 expected, 11 false and four correct at least half a second early. Only two were a second early. Spectator replay only. Winner Brier .186034 with spacing vs .185828 direct, auxiliary .215217 vs .217106 neural. Next test whether a teammate already covering the killer compensates for low ammo or a recent sniper shot, with matched teammate and sightline controls. Development only. Validation and independent confirmation remain closed.

## Can teammates protect a vulnerable killer?

worldkillcover16.py scores both directions of each live opposing pair at the observed kill. Exclude the focal player from their own support. Require positive clip, no reload and an estimated clear wall, smoke and flash check for a supporting teammate. Compare best angular alignment with a live alternative target while holding the original visibility mask fixed. These are spectator proxies for potential support. They cannot establish what someone saw or intended.

Of 548 exact snapshots, 27 had a teammate of the trigger killer covering any opponent within 5 degrees, 42 within 10. Requiring that opponent to have a clear line to the killer left four and five respectively. At 10 degrees only two of 58 killers with 1–5 rounds had any such support before the reciprocal line requirement and zero after. None of 36 with a recent AWP or SSG 08 discharge within 32 ticks had support at 10 degrees. No basis for a claim about compensation in these situations.

Strict next-pair-or-none Brier across 549 reads was .370871 for weapon family, .371085 adding support lanes, .371072 adding aim, .370910 with wrong aim target. Adding low clip and recent sniper flags plus interactions scored .372516, change vs family −.000817 to +.004155 by series. Worse on team and map refits by .006025 and .006847. Reject this feature set. At 50% it called 29 trades, 17 correct of 56 total trades vs 19.88 expected among calls, 12 false, four correct at least half a second early and two a second early.

With shared movement context (omitting the previous study's weapon summary), winner Brier .182057 vs direct .182068, difference interval −.001423 to +.001297. Auxiliary .202229 vs neural .203988. No reliable winner gain. Next test prospective trade access from the dead player's teammates using pre-kill movement toward a sightline, including those still behind cover. Development only. Validation and independent confirmation remain closed.

## Can a teammate strafe into a trade?

worldkillaccess16.py projects horizontal motion measured from −16 to −1 ticks starting at the kill snapshot. Hold the opponent still. Require a matched, wall-blocked pair without estimated smoke or shooter flash at the original angle. Stop at chest or eye obstructions. Probe head or chest rays after 16, 32 and 64 ticks, using only geometry for the projected rays. This approximates possible angles. It does not simulate legal routes, future utility, actual perception or intent.

Among 549 reads a projected trade angle opened for at least one teammate of the deceased on 22, 39 and 63 reads cumulatively. Reverse movement reached 33 by 64 ticks, live teammate velocity 59. A fixed 25-unit strafe every eight ticks to either side of view gives a separate measure of available space. Adding eligibility, lateral access and speed to weapon family improved strict next-pair-or-none Brier from .370871 to .363991 (series interval for change −.015282 to +.001472). Team .383478 to .373867 (−.018783 to −.000244), map .391057 to .378747 (−.021570 to −.002779). Adding actual direction and alignment scored .365648, reverse .366747, teammate velocity .365124. No evidence of a distinct benefit from observed heading.

worldkillcorner16.py isolates that signal. Eligibility alone .369532, plus speed .369491, plus lateral access instead .363889, lateral access alone .363896. Swapping only the lateral rays to another live opponent scored .369319 with eligibility and speed. The strict interval for correct minus swapped spans zero (−.012810 to +.001814). These are exploratory comparisons on overlapping development samples.

Strict trade Brier .068011 with eligibility, lateral access and speed vs .070928 for weapon family. At 25% the model flagged 66 reads with 32 of 56 trades found vs 33.47 expected, 34 false alarms, 14 correct at least half a second early and six a second early. At 50% only four of 17 correct had half a second of lead and 11 calls were false. Spectator replay only. Winner .182337 vs direct .182068, auxiliary .202229 vs neural .203988. No winner gain. Next isolate lateral access from general corner proximity with equal-length forward and backward probes and test whether the killer can see the trader first. Development only. Validation and independent confirmation remain closed.

## Does the axis of the peek matter?

worldkillfirst16.py moves only the candidate shooter, 25 units per eight ticks through one second, stopping at static chest or eye obstacles. Compare left/right and forward/back relative to current yaw with identical attempted distances. Fraction of eight samples with either direction open gives a measure of potential access. The previous three-sample lateral model reproduced its call aggregates.

Across 549 development reads from 61 series, strict next-pair-or-none Brier .364599 lateral vs .372545 forward/back (difference −.007947, series interval −.015108 to −.001059). Team refit −.008108 (−.017150 to +.001170), map −.010772 (−.021100 to −.000807). Combining axes worsened strict score to .366602. Lateral still uncertain against weapon family .370871 and wrong target .369414. Retain the simpler three-sample lane .363889 for further work. These exploratory comparisons reuse development data.

Lateral probes opened potential trade shots on 117 reads vs 81 forward/back. For initially blocked pairs eligible in both directions, trace the return ray with the same moving player at the same offset. Only two reads offered any earlier trader angle and three any earlier killer angle. There were 95 with tied first openings. Directions and traders can overlap. An absent opening sorts after the final sample. Only one read per direction retained a lead over one sample interval. Current utility gates do not simulate future smoke, player perception, body width or network delay.

Adding reciprocal access and order scored .364217, change vs lateral −.006905 to +.005004. Trade Brier .067645 vs .068008. At 25% the order model flagged 71 with 34 of 56 trades correct vs 34.69 expected, 37 false alarms, 14 correct half a second early and six a second early. Winner .182208 vs direct .182068, auxiliary .202229 vs neural .203988. No reliable order or winner gain. Spectator replay only. Next test the angular correction needed to fire from reachable lateral positions against wrong-target and frozen-angle controls. Development only. Validation and independent confirmation remain closed.

## Does pre-aim identify the next target?

worldkillpreaim16.py retains actual obstacle-stopped offsets in RAM. Take the earliest lateral opening at 16, 32 or 64 ticks, breaking simultaneous openings by fixed direction order. Measure angular error from the projected eye to the stationary torso using current yaw and pitch. Head-only openings still use torso direction as a proxy. Compare with the unshifted eye, mirrored offset, another live enemy at the true opening, and the same player's earlier orientation. Hold projected geometry fixed to measure the change in alignment from −16 to −1, controlling for total angular displacement.

Of 549 reads, 116 had at least one potential lateral trade opening. Within 10 degrees of the killer there were 50 reads before shifting, 36 after shifting and 21 with an alternative opponent. This is spectator geometry. No inference that anyone saw the target or chose the simulated strafe.

Strict pair Brier .364112 with projected aim vs .363889 lane only (series interval for change −.003015 to +.003828), .364209 with timing alone, .364814 unshifted and .362697 wrong target. Team and map refits favored projected aim over lane by .004677 and .004301 but both intervals crossed zero. Recent angular trend scored .364612 vs .364709 with total turn only. Retain lane. At 50% projected aim flagged 28 trades, 18 correct of 56 actual vs 19.25 expected among calls, 10 false, four correct half a second early and two a second early. Winner .182196 vs direct .182068, auxiliary .202229 vs neural .203988. No reliable gain.

Next issue a separate forecast 16 ticks after the kill on still-live fights with time remaining. Compare observed turns and movement against frozen poses at that same decision time, excluding intervening deaths and reporting lost coverage. Development only. Validation and independent confirmation remain closed.

## When do post-kill positions and turns become useful?

worldkillreact16.py outputs quick (+8 ticks) and react (+16). Both forecasts end at opener +160. Use the death log to drop every intervening death through the decision tick inclusive, including ties and unattributed deaths. Then require time remaining, a matched ongoing preplant round and the same eight live players. Refit all models on that decision's risk set with remaining clock and event lead measured from decision. The lag column retains the original +32 entry point. Gunfire, footsteps and damage features stop at the trigger. Update position, view and estimated wall/smoke/flash clearance separately. The shared winner context includes both snapshot summaries.

From 549 triggers and 56 trades, +8 dropped 16 intervening deaths (five trades), 24 expired horizons and one unmatched snapshot. Across 508 reads, strict next-pair-or-none Brier .373336 vs frozen .390315 (series difference −.031071 to −.003796). At +16 dropped 32 deaths (eight trades), 36 expired and one unmatched, leaving 480. Of the 32 deaths, 30 were eligible next pairs. No additional plant, end or survivor exclusions.

Compare snapshots at a common +16 decision on those 480 reads. Strict pair Brier .385987 frozen, .373106 with the +8 snapshot and .356990 with +16 (change vs +8 −.030726 to −.001787, vs frozen −.049843 to −.007848). Position and clearance alone .363196 vs .377087 updating only aim. Updating only the victim team's turns atop new positions .358332, killer alone .361504, killer's teammates .363242, rotating turn deltas among live teammates .361852. No clear incremental turn benefit. Team and map refits favored refreshed pair predictions but intervals spanned zero. Trade Brier .070106 vs .077092 frozen, with worse point estimates on team and map refits. These snapshots can include ongoing movement or fighting. They do not establish reactions caused by the kill.

At 25% on +16, updated geometry caught 27 of 48 remaining trades vs 28.49 expected with 31 false alarms, eight correct half a second early and three a second early. Frozen caught 19 with 31 false alarms. At 50% only one of 15 correct was half a second early. Spectator review only. Winner .191775 vs direct .191296, auxiliary .213209 vs neural .213418. No winner gain. Next separate observed gunfire, footsteps and damage between trigger and +16 from geometry updates, including timing and live teammate controls. Development only. Validation and independent confirmation remain closed.

## Who fires after a kill?

worldkillcue16.py retains 480 matched +16 decisions. Count unique gun and step ticks per live emitter in ticks 1–16 after the kill. Track positive opposing gun damage by directed pair and recipient. The demo-wide step availability flag is present in the shared design. Of 480 reads, 474 had that channel, 409 had recorded steps, 441 gunfire and 52 damage. These are spectator events. Neither silence nor a particular listener's awareness follows from the log.

Strict pair Brier with refreshed geometry .356990, adding current HP, clip and reload .355796. Beyond that baseline, fire alone .353208, steps .355932, damage .356050, all .354196 (change −.007594 to +.005163), rotating all new events among live teammates while fixing the killer .358953. Team and map refits disagreed on the gain over equipment. Trade Brier .068896 all vs .068712 equipment. No clear step benefit.

worldkillburst16.py found that all cues at ticks 9–16 scored .351166 vs .357751 at ticks 1–8 (change −.014046 to +.000128). Fire alone failed to explain that difference (.353663 late vs .353370 early). The killer fired in 397 late windows, other teammates in 115 and opponents in 92, with overlap. Late fire restricted to the killer .355640, supporting teammates .352791, opponents .355801. Intervals against all late fire span zero. No identified role advantage.

At 25% all late cues flagged 53 trades with 25 of 48 correct vs 27.74 expected, 28 false alarms, eight correct half a second early and three a second early. At 50% none of 14 correct had half a second of lead. With shared equipment and cue summaries, winner Brier .194628 late vs .194051 direct, auxiliary .226330 vs neural .224464. No winner gain. Next test whether hidden emissions in ticks 1–8 precede turns toward the emitter in ticks 9–16, controlling for earlier aim, distance, source identity and prior visibility. Development only. Validation and independent confirmation remain closed.

## Do turns track hidden emitters?

worldkillorient16.py conditions on the 480 decisions still eligible at +16. For emissions in ticks 1–8, require blocked wall or smoke rays and observer flash below .1 at both 0 and +8. Freeze the bearing at +8 and measure reduction in absolute yaw error through +16. Require distance under 1500, initial error between 5 and 150 degrees and no direct gun damage between the two players during ticks 1–8. This cannot exclude brief intervening sight or establish audibility.

Exclude the killer as a source for a descriptive comparison. For each emitter, find another hidden opponent without that cue for the same observer and instant, matching the other cue flag and allowing differences up to 500 distance units, 45 degrees of initial error, 16 units of source displacement and 10 degrees of prior alignment change. Require step channel availability for steps. Allow reuse and bootstrap 3000 times by series.

For steps, a turn reducing error by at least five degrees occurred in 11/167 emitter comparisons vs 12/167 controls across 99 reads (difference interval −3.61 to +1.89 percentage points). Gunfire 6/58 vs 5/58 across 36 reads (0 to +6.12 points). Only 20 step and six gun pairs had sources on opposite sides of the crosshair. This severely limits discrimination. The observation window may also be too short.

Separately, the +16 forecast includes the killer. Interacting turn with early emissions scored strict pair Brier .354766 vs .355977 controlling motion alone, .354758 shuffling other emitters while fixing the killer and .357396 rotating all live emitters within teams. Killer alone .354745, non-killers .355974. No reliable gain over the existing full cue baseline .354196 or in team and map refits. No evidence for a general ability to identify who heard what.

At 25% the interaction model called 52 trades, 26 of 48 correct vs 27.61 expected among calls, 26 false alarms, eight correct half a second early and three a second early. Winner .194469 vs direct .194051, auxiliary .226330 vs neural .224464. Spectator replay only. Next test a longer turn window through +32, separate sources on opposite bearings, and quantify lost coverage. Development only. Validation and independent confirmation remain closed.

## Does waiting longer reveal orientation toward hidden sources?

worldkilllongturn16.py holds early events at ticks 1–8 including damage and swapped sources. Freeze bearings at +8 and measure yaw correction to +16 and +32 on the same survivors. The +32 forecast can use all events through that decision. After 78 intervening deaths including 26 trades and 88 expired horizons, 383/549 decisions and 30/56 trades remained. Comparing raw scores across different decision cohorts would conflate elapsed time and case selection.

For hidden steps, 40/128 matched comparisons turned at least five degrees toward the emitter by +32 vs 41/128 toward the control (series interval for difference −5.66 to +3.57 percentage points). By +16 the same comparisons gave 6 vs 7. Gunfire gave 11 vs 10 of 42 by +32 and 5 vs 4 by +16. Rematching with opponents on opposite sides of the crosshair gave 3 vs 4 of 19 for steps and 1 vs 1 of seven for gunfire. Requiring both rays still blocked and observer unflashed at +16, +24 and +32 gave 39 vs 40 of 127 for steps and 10 vs 10 of 41 for gunfire. These sparse sampled comparisons cannot establish hearing or continuous occlusion.

Strict +32 next-pair-or-none Brier .325472 with cue and turn interactions vs .325517 controlling motion, .328135 full cues alone and .324277 using the shorter interaction. Killer-only .322783 vs role .325536 (change −.005685 to −.000612), but this reversed on both team and map refits. Wrong emitters with the killer fixed scored .321478. No reliable general benefit. At 25%, 16/30 remaining trades detected vs 15.97 expected, 14 false alarms, five correct half a second early and none a second early. Winner .197041 vs direct .196410, auxiliary .235115 vs neural .237758. Spectator replay only.

Next return to +16 and test whether the killer breaks contact by moving behind cover or stays exposed to multiple opponents. Separate the killer's own displacement from pursuit using frozen-position controls. Development only. Validation and independent confirmation remain closed.

## Who opened or closed the angle?

worldkillwithdraw16.py recomputes static eye-to-head or torso rays at kill, +8 and +16. At +16 also hold each side in turn at its kill-time pose, including crouch. Score a closing when a previously open ray disappears with only the target moved and with both moved, yet persists with just the potential shooter moved. Reverse those roles for a shooter opening a previously blocked ray. These are geometric comparisons. They cannot identify intent or the effect of a different decision. The shared baseline separately accounts for estimated smoke, flash, aim, equipment, gunfire, footsteps and damage.

Among 480 still-eligible decisions, 96 killers initially had an incoming wall ray and 25 of these had none after 250 ms. In 16 of those 25 the killer's movement alone removed all rays, and in 12 of the 16 at least one remained with only opponents moved. In 20 reads an opponent's movement opened a line to the killer under the rule above. Sixteen killers had multiple incoming wall rays at +16, just four after smoke and flash checks. Eight of 56 trades had already happened by this forecast.

Strict next-pair-or-none Brier .350376 using both change flags across all pairs vs .354196 full baseline (series interval for difference −.010725 to +.003089), .353341 for unassigned openings and closings, .353892 with changes reassigned among live teammates preserving the killer, .354589 counting incoming rays. Target closings alone .352276 and shooter openings alone .351017. Trade .067965 vs .068896 full. Map refit improved both endpoints, team point estimates improved with intervals crossing zero. Exploratory only.

At 25% the change model found 25 of 48 remaining trades on 55 calls vs 27.69 expected, 30 false alarms, eight correct half a second early and three a second early. Winner .194635 vs direct .194051, auxiliary .226330 vs neural .224464. No winner gain. Spectator replay only. Next distinguish changed movement from continuing the pre-kill trajectory with obstacle checks and equal-speed reverse controls. Development only. Validation and independent confirmation remain closed.

## How much of the peek was already underway?

worldkilldrift16.py uses the preceding 16 ticks through the trigger to project horizontal displacement for another 16. Two eight-tick steps capped at 31.25 units each stop at obstructions along eye and torso segments. Compare reversed velocity and another live teammate's velocity. Hold height and duck fixed both in projections and when measuring actual horizontal changes. These are geometry probes with simplified collisions, conditional on 480 surviving fights.

For 2,799 survivors moving at least 10 horizontal units before the trigger, mean endpoint error was 17.00 units continuing vs 35.00 stationary, 69.05 reversed and 41.92 teammate. For 1,041 slower observations it was 8.41 vs 8.49 stationary. Continuation caught 35 of 49 actual horizontal openings with 62 predicted, versus two caught reversing and 16 with teammate motion. It caught 14 of 34 closings with 27 predicted. Against the trigger killer, continuation accounted for 16 of 20 horizontal openings and two of eight horizontal closings. These are directed sightlines, not kills. Do not assume new information prompted a movement already in progress.

All next-kill models forecast at +16 using observed outcomes of motion through +16. Separating horizontal changes that agreed with continuation from the rest scored strict pair Brier .351361 vs .352410 pooling them (series change −.005869 to +.004718), .351332 splitting by reverse and .350376 with full 3D changes. Team and map intervals crossed zero. Trade Brier .069218 vs .067965 with 3D changes. At 25%, 27 of 48 trades found vs 29.48 expected among 57 calls, 30 false alarms, eight correct half a second early and three a second early. Winner .194827 vs direct .194051, auxiliary .226330 vs neural .224464. No reliable winner gain. Spectator review only.

Horizontal movement alone reproduced 33 of 43 full closings and 48 of 54 openings. Next separate crouch from elevation at these changed sightlines, checking whether posture conceals a player or opens a shot. Development only. Validation and independent confirmation remain closed.

## Which sightlines depend on crouching or elevation?

worldkillstance16.py recomputes 25 shooter and target pose combinations. Each endpoint can stay at its trigger pose or move horizontally with either, both or neither of elevation and duck amount updated. Full and frozen rays reproduced the earlier study exactly. These changes affect only the movement flags. The shared +16 baseline still uses observed geometry, utility and aim. Synthetic poses may be physically impossible.

Horizontal movement missed 10 of 43 target closings. Updating elevation alone recovered four, duck alone five, and one required both. For six of 54 shooter openings missed, two needed elevation alone, two duck alone, one could use either and one required both. Of 480 trigger killers, 121 increased duck amount by at least .25 and 82 decreased it by at least .25. Only ten changed elevation by at least eight units.

Strict next-pair-or-none Brier .350376 for full changes, .352410 horizontal, .351870 horizontal plus elevation and .350609 horizontal plus duck. Using updated target duck while holding shooter duck fixed in the movement flags gave .348135. This exploratory difference may reflect the simplified eye and torso model.

Adding both players' continuous duck amounts at the trigger and +16 to full changes gave .348062 (difference interval −.005831 to +.001231). Team .360094 vs .366387 and map .361105 vs .368598, both intervals below zero. However trigger posture alone gave .348580 strict and swapping the final posture with a live teammate gave .348985. Neither comparison established an incremental benefit from the actual change in posture. Trade .066285 vs .067965, repeat .051562 vs .051083. At 25% there were 51 trade calls, 24 of 48 trades detected vs 27.10 expected, 27 false alarms, eight correct half a second early and two a second early. Winner .194718 vs direct .194051, auxiliary .226330 vs neural .224464. Spectator review only.

Next test whether early crouch captures an ongoing firing sequence or reduced movement, controlling for discharge timing and speed before and after the kill. Development only. Validation and independent confirmation remain closed.

## Does posture still help after accounting for firing and movement?

worldkillbraced16.py counts unique discharge ticks in four eight-tick windows from −15 through +16 inclusive. The existing sightline-change baseline already includes total post-kill fire. Add counts in the first three windows and indicators of firing in both post-kill windows or neither. Measure horizontal displacement before the kill and in each subsequent window, plus slowing, reversal and vertical displacement. These are movement and firing proxies. They cannot identify keypresses, continuous fire at a specific target or intent.

Of 480 surviving killers, 258 were upright at the kill (duck below .1). By +16 duck reached at least .5 for 49/158 firing in both subsequent windows, 7/46 in one and 4/54 in neither. Final eight-tick displacement was under five units for 113/158, 16/46 and 10/54 respectively. The firing and crouching signals overlap.

Strict pair Brier .346000 combining firing timing and trigger/+16 posture vs .347583 timing alone and .348062 posture alone. Changes vs posture alone ranged from −.006480 to +.002570 by series. Adding pre-kill window counts alone to posture scored .347022, post-kill timing alone .346899. With timing, posture at trigger and +8 scored .344995. Using +16 instead did not establish improvement. Team and map refits favored timing plus posture over timing alone (.355605 vs .360506 and .354076 vs .359121). Adding the movement controls worsened strict Brier to .351438 (change +.002394 to +.008688). With those controls, omitting posture scored .352896 and interacting posture with sustained fire scored .353264. No reason to adopt those interactions.

Timing plus posture trade Brier .066232 vs posture .066285. Repeat .052192 vs .051562. At 25% the model caught 26/48 remaining trades with 31 false alarms vs 28.11 expected correct, nine correct at least half a second early and three a second early. Winner .194880 vs direct .194051, auxiliary .226330 vs neural .224464. Spectator replay only. Next test whether updated health and fire change round value differently for a likely lone survivor versus a player with teammate support. Development only. Validation and independent confirmation remain closed.

## Does the identity of the next casualty help predict the winner?

worldkillvalue16.py uses +16 survivors. Add team differences in total health, proximity of the nearest live teammate (exponential decay over 500 units), firing since trigger and health times proximity to the shared winner context. Of 3,840 player observations, 2,214 had no teammate within 500 units and 454 of these were injured. Distance is a proxy for support that ignores walls and travel time.

Fit conditional winner logits with training events, using four roles plus the potential casualty's traits signed by the attacking side relative to the opening killer. On held-out development series average the hypothetical win probabilities over every forecast attacker and victim pair plus remaining probability for no qualifying event. Each forecast supplies its own residual. With only role indicators this reproduced the earlier role integration exactly. All shared transition calls matched the prior run.

Strict winner Brier .191788 vs .192684 direct with team summaries (series change −.003937 to +.002170), .194051 direct without them and .193416 role mixture. Team .176214 vs .177859 direct and map .178337 vs .180706 direct, both intervals cross zero. Uniformly redistributing probability within roles scored .191610 and permuting victim traits within roles scored .192245 after correction. Trades fix the victim by definition. No evidence that casualty identity explains the small apparent gain. Firing alone as the added event trait scored .191502, proximity alone .192970 and auxiliary .228020 vs neural .227626. These estimates do not measure the causal value of saving a player.

Nearest teammate distance in the pair model scored .345010 vs .344995 without it. At 25% the original pair model called 56 trades with 26 of 48 detected vs 27.54 expected, 30 false alarms, eight correct half a second early and three a second early. Spectator review only. Next isolate team firing balance and signed kill direction with a matched pooled-role control, testing whether event probabilities add anything beyond current state. Development only. Validation and independent confirmation remain closed.

## Does the predicted side of the next kill help?

Correction to worldkillvalue16.py. The previous rotation duplicated the first victim in some groups. Rotate forward with wraparound, check the full multiset and forbid self-matches in groups larger than one. Rerunning changed only the three wrong-victim comparisons. Strict .192245 vs actual .191788, difference interval −.001876 to +.001001. The pooled comparison is unchanged.

worldkilldirection16.py fits conditional win logits with an event indicator and the next kill signed toward the opener's team. Preserve each read's probability of no qualifying kill when replacing the conditional side odds. Check that redistributing within sides reproduces the side model. Current team firing balance alone slightly worsened the direct point estimate (.192684 vs .192261 removing that balance). Strict side mixture .190910 vs .192684 direct (series change −.003913 to +.000200), .193416 four trigger roles, .191820 equal odds and .193600 reversed. Team and map refits favored side over direct, only map excluded zero. Earlier frozen side odds with the same event mass scored .190895. This limits claims that richer updates drove the gain.

Adding the prospective victim's recent firing to roles plus signed side scored .191101 vs .191982 without firing (change −.001543 to −.000222). Team and map changes also favored the addition. Pooling within roles scored .191452 and using the victim team's average .191604. This small exploratory effect did not beat the simpler side model. Auxiliary .228020 vs neural .227626. The unchanged pair model made 56 trade calls at 25%, 26 of 48 correct vs 27.54 expected, 30 false alarms and eight correct half a second early. Spectator only.

Next isolate event mass from conditional side odds using training-fold priors and current-state forecasts. Check whether a simpler signed model with victim firing retains the effect. Development only. Validation and independent confirmation remain closed.

## Separating event probability, side and victim activity

worldkillmass16.py uses the same +16 decision for 480 surviving fights. Estimate training-only rates for another qualifying kill and, conditional on one, the opening side securing it. Stratify by the trigger killer's side relative to the opener and remaining horizon in 32-tick bins, shrinking each rate toward its training-fold mean with ten pseudo-observations. Mix next-kill and no-event win probabilities using each variant's own event rate. The current, frozen-odds and equal-odds winner comparisons reproduced prior results.

The refreshed forecast expected 138.88 events vs 140 observed. Strict event Brier .11505 vs .19242 with stratified rates, conditional side Brier .20102 vs .25383 on events. Three-outcome log loss .53735 vs .77165, .57238 updating event probability alone and .73662 updating only conditional side. Better transition forecasts did not reliably translate into winner gains. Strict winner Brier .190910 vs .191935 stratified, .191631 updating event rate alone, .191234 updating side alone and .190494 using earlier state probabilities.

The strongest signal came from adding a signed indicator that the prospective victim fired since the trigger to the event and side model. Fit using training outcomes and average over predicted pairs at inference. Strict winner Brier .189990 vs .192684 direct (series difference −.005267 to −.000296), .190910 side only and .190578 spreading each side's probability uniformly among its legal pairs. The change vs uniform was −.000588 (−.001127 to −.000109), also favorable in team and map refits. Against direct the team interval crossed zero. Centering by team firing rate scored .189865, with no clear advantage over the indicator. Earlier victim fire scored .190315. Auxiliary .228020 vs neural .227626. Exploratory comparisons on repeatedly used development series. No causal interpretation or player-facing advice.

The underlying pair forecast still found 26/48 trades at 25%, 30 false alarms, 27.54 expected correct and eight correct half a second early. Next test whether expected victim activity adds information beyond direct team and individual firing summaries, with role-preserving swaps and series influence checks. Development only. Validation and independent confirmation remain closed.

## Does one series or one role explain the victim activity result?

worldkillinfluence16.py reproduces the +16 forecasts on 480 reads from 61 development series. The expanded direct and conditional winner models share team differences in recent shooter activity, shot count, prior firing, health of active players, low clips, crouch and reload among firing players. The conditional model integrates next-kill side and the possible victim's firing status over forecast pairs. The direct model uses current summaries alone.

Strict winner Brier .189544 conditional vs .192316 expanded direct (change −.002772, series interval −.005269 to −.000381). Improvement on 42 of 61 series. Omitting each held-out series from the score in turn yielded differences from −.003206 to −.002378 with fixed predictions. This checks score influence without retraining. Team refit interval crossed zero, map favored conditional. The added summaries themselves did not reliably improve the previous .189990 conditional model. The original auxiliary and neural comparison remained .228020 vs .227626.

Uniformly redistributing predicted pair probability within each of the four roles scored .189914, change for the actual model −.000370 (−.000722 to −.000026). Both team and map refits favored actual weights. Rotating victim weights with attacker and role fixed scored .189965, interval for change −.000926 to +.000108. The only legal victim on trades is the trigger killer. Both identity comparisons favored actual weights in 34 of 61 series. The small effect depends on control choice. No single omitted series reversed it.

Transition calls reproduced the prior study. At 25% the model detected 26/48 trades with 30 false alarms, 27.54 expected correct and eight correct at least half a second early. Spectator replay only. Next replace one circular rotation with a distribution of within-role permutations, and test whether the victim firing result holds on the earlier +8 decision with matched inputs. Development only. Validation and independent confirmation remain closed.

## Does the victim activity signal survive at 125 ms?

worldkillpermute16.py issues forecasts at +8 and +16 with separate eligibility and the same endpoint. +8 uses poses through +8, two four-tick post-kill firing bins and unchanged pre-kill bins. The posture sample at +8 is the final pose for the early forecast. No +16 survival filter enters the earlier forecast. +8 retained 508/549 reads and 51/56 trades. The +16 score and call files reproduced worldkillinfluence16 byte for byte.

At +8 the expanded victim model scored .182873 strict winner Brier vs .184937 expanded direct (difference −.004812 to +.000557 by series) and .183768 with side alone. Map refits favored the expanded victim model over direct, team intervals crossed zero. The simpler victim model scored .184775 vs .186860 direct. Auxiliary .211222 vs neural .206827. Different case mix prevents a direct comparison of +8 and +16 losses.

Shuffle forecast weights among legal victims for the same read, role and attacker 512 times with fixed models. The victim firing flag could change on 165/508 early and 189/480 later reads. The expanded model scored .182873 vs .183211 mean shuffled at +8, and .189544 vs .189923 at +16. Four and two shuffles respectively scored as well or better. This is a small sensitivity to identity with many fixed assignments. These draws are neither independent retraining trials nor a significance test. Within-role candidates may differ in visibility, health and other correlated factors.

At 25% the +8 model caught 23 of 51 remaining trades vs 30.36 expected, with 36 false alarms, eight correct half a second early and four a second early. Spectator replay only. Next test swaps restricted by visibility and current health and report how many assignments still vary. Development only. Validation and independent confirmation remain closed.

## How much victim activity survives matching on engagement geometry?

worldkillmatchswap16.py reproduces both previous score and call tables byte for byte and all unrestricted draw statistics. Keep each read, role and attacker fixed. Pool next-kill probabilities uniformly among candidate victims matching on the specified criteria. This gives the exact mean prediction over permutations. Delta is original minus pooled winner Brier, distinct from averaging the losses of 512 randomized predictions. Intervals resample 61 strict development series 3,000 times with predictions fixed. Singletons including the trade victim stay fixed.

| Expanded head, criteria | +8 movable / 508 | +8 delta | +16 movable / 480 | +16 delta |
|---|---:|---:|---:|---:|
| Unrestricted |165|−.000332|189|−.000370|
| Both sight directions |164|−.000043|189|−.000136|
| Sight and 25 HP bins |139|−.000024|158|−.000116|
| Sight and exact HP |106|−.000031|125|−.000088|
| Sight, 25 HP bins and attacker aim |132|−.000018|152|−.000030|

Sight uses wall, smoke and flash estimates. Aim bands split at 10 and 30 degrees. Movable counts reads with a legal swap across the victim firing flag. With aim matching, 126 and 142 forecasts moved by over .000001. Series intervals were [−.000040,+.000001] and [−.000053,−.000012]. Later team and map refit deltas were −.000023 and −.000022. The incremental effect is tiny. Matching can also remove high-weight alternatives even when movable counts stay similar. Different eligible cohorts prevent attributing differences to delay.

Development only, repeated comparisons. No evidence of actual perception or causal advantage. Spectator analysis only. Validation and independent confirmation remain closed. Next separate pre-aim behind cover from newly clear sightlines and test whether the exposed teammate returns fire sooner, using only prior geometry for prediction.

## Does a teammate already have the angle when cover clears?

worldpreaim16.py broadens the development sample to 8,517 preplant opposing gun kills with the killer alive, no other death through +8 and the round still preplant and live. Forecast at +8 across 24,499 surviving teammate observations. Keep later deaths and round endings in the denominator. Of 133 teammate observations with a blocked static ray at the kill and a clear ray 125 ms later, 115 across 48 series had no recorded gun discharge from −15 through +8 ticks. Exclude estimated smoke and flash at both endpoints for this subgroup. Exact exposure time, perception and intent are unknown.

| At-kill torso angle in quiet subgroup | Observations | Fired +9–16 | Fired +9–24 | Gun damage to killer +9–24 | Killed killer +9–24 |
|---|---:|---:|---:|---:|---:|
| ≤10° |82|18|50|25|13|
| >10° |33|5|10|2|0|

Gunfire can target anyone. Damage and kills identify the target. The final column allows any kill by that responder on the original killer within 250 ms of forecast. It does not require the very next kill. Early shots can be planned or part of a burst. Ten of 18 recently firing teammates discharged in the first 125 ms vs 23/115 quiet.

CUDA ridge logistic models train across all eligible observations. Five series folds and separate held-map refits exclude all test series from training. Controls include prior fire, sight transitions, alternative enemies in clear geometry, displacement, distance, health, ammo and weapon state. Adding at-kill aim to current aim reduced quiet-subgroup trade Brier from .091539 to .089684 vs .092809 substituting a live teammate's at-kill alignment (103/115 swappable). Map refits gave −.002039 vs current. Both 95% intervals from 3,000 series resamples of fixed predictions span zero. Over all observations the series change was only −.000018.

Series predictions with both angles expected 12.1 trades vs 13 observed in the quiet subgroup. At 50% they called zero trades, missed all three damage calls and correctly predicted 41/64 discharge calls covering 41/60 events. Maximum lead 250 ms. Spectator replay analysis only. The angle uses hidden opponent coordinates and must stay out of player advice. No round-win or causal claim. Next test whether timing of the first clear angle adds value over current aim in a wider set of windows, with overlapping windows grouped by round. Development only. Validation and independent confirmation remain closed.

## First sampled opening through half a second

Run worldpreaim16.py --extended. The +8 table reproduces all 280 previous rows exactly. Refit at each delay. Require the static ray blocked at the kill and each earlier 8-tick sample, then clear at forecast. Check smoke and flash at kill and forecast only. Quiet means no gun discharge in the last 24 ticks including forecast. Forecast the next 16 ticks. Each responder can qualify once per trigger. Splitting and resampling by series keeps repeated rounds together.

| Delay | Eligible kills | Quiet openings | Trades within 10° at kill | Trades outside 10° | Series Brier change adding prior aim |
|---|---:|---:|---:|---:|---:|
|125 ms|8517|115|13/82|0/33|−.001856|
|250 ms|8295|114|16/76|2/38|−.005575|
|375 ms|8049|123|11/62|5/61|+.001032|
|500 ms|7797|130|10/54|1/76|−.004447|

At 500 ms the series interval was [−.007578,−.001632], with a similar map refit change of −.004533. Substituting another live teammate's alignment gave +.001097 in series folds (122/130 swappable). Only 11 trades support this result. The other three series intervals cross zero. At 50% the combined series models made four trade calls across these groups, three correct out of 58 trades, one false alarm. No useful commentary coverage at this threshold.

Later cohorts exclude intervening deaths, plants and round endings. A sampled opening can miss brief exposures. Neither timing nor alignment establishes perception or causation. Spectator development only. Validation and independent confirmation remain closed. Next model the chance of first exposure from the kill frame with competing events, then test its incremental value for round wins.

## Forecast exposure from the kill frame

worldopenrisk16.py fits CUDA ridge logistic models at 125, 250 and 500 ms. For each living teammate initially blocked by static geometry, forecast the first sampled clear ray to the killer with smoke and flash filters. Another death, plant or round end at or before the sample takes priority. Keep those competing observations as negatives. One trigger with inconsistent live slots at +24 was excluded at every horizon. Across 8,526 triggers and 23,287 candidate teammates there were 137, 141, 156 and 163 first openings in consecutive 125 ms bins, with 1,994 competing negatives by 500 ms.

Only the kill frame and preceding quarter second enter the geometry model. Project capped horizontal velocity with obstacle checks at eye and chest. Use hypothetical left/right strafes to control for corner proximity. At 500 ms five series folds gave .020573 Brier for state, .018404 adding strafe probes and .017386 adding observed movement projections. Difference vs strafe probes −.001018 (95% interval −.001434 to −.000547 over 3,000 series resamples of fixed predictions). Map refits excluding shared series gave −.001093. Reversing motion gave −.000017 and rotating live teammate velocities gave −.000191 (singletons retain their own). Projecting the responder alone gave −.000930 vs +.000010 for killer alone. These are predictive contrasts.

At 50% the series model caught 194/597 openings on 313 calls with 119 false alarms and 225.4 expected successes. Of these, 107 correct calls preceded the sampled opening by at least 250 ms and 18 by 500 ms. Sample times can overstate actual lead and miss short exposures. Spectator analysis only. No evidence of actual perception or a round-win benefit yet. Next integrate predicted exposure into trade and winner heads against matched direct geometry controls. Development only. Validation and independent confirmation remain closed.

## Does the forecast opening add value beyond movement geometry?

worldopenvalue16.py uses 23,287 blocked teammate candidates across 8,526 kills. The positive trade label requires the candidate to kill the killer by firearm as the unique next death within one second before plant. Score responder-side round victory once per trigger. Multiple triggers in one round stay together by series. The direct models see both teams' resources, surviving counts, time, and motion geometry (candidate features for trade, column maxima for win). Add predicted 500 ms exposure per candidate for trade, or maximum and sum for win. Four inner series folds supply training predictions. Each outer series or map refit excludes all test series, also from inner training. The original exposure scores reproduced byte for byte.

| Development Brier | Direct | With exposure | Paired change, 95% series resampling |
|---|---:|---:|---:|
| Trade, series | .009074 | .009081 | −.000005 to +.000019 |
| Trade, maps | .009251 | .009240 | −.000027 to +.000004 |
| Win, series | .140096 | .140125 | −.000008 to +.000068 |
| Win, maps | .142651 | .142669 | −.000004 to +.000041 |

At 10% both series models caught 150/262 trades with 96 correct at least half a second early. Direct gave 415 false alarms vs 417 with exposure. At 25% exposure caught 84 with 145 false alarms and 97.1 expected successes. No convincing incremental benefit. Corner and teammate velocity controls also failed to improve winner forecasts. These comparisons test a scalar exposure summary. Next separate exposure followed by damage from exposure followed by responder death and test competing outcomes against direct heads. Development spectator analysis only. No causal or player-perception claim. Validation and independent confirmation remain closed.

## Can predicted damage and responder loss replace a single exposure forecast?

worldexchange16.py uses the nested splits and matched direct heads above. All direct scores reproduced exactly. Forecast positive firearm damage from responder to killer, responder death to anyone, and damage with responder still alive at the endpoint. Stop at the next death (inclusive), plant (exclusive), round end or one second. Compare unrestricted outcomes with outcomes strictly after a sampled opening by 500 ms. Train on every candidate, using future events only for labels. Pair combines separate damage and death probabilities. Survival substitutes damage while surviving for damage alone.

Of 597 openings, 294 responders dealt subsequent damage and 88 died, including 26 who also dealt damage (one same-tick overlap). The opening condition covered 159/262 immediate trades. Of 103 uncovered trades, two were through tick 8, 21 during ticks 9–32 and 80 during ticks 33–64. Timing alone cannot identify missed visual contact.

Unrestricted paired forecasts moved trade Brier from .009074 to .009054 (series interval for difference −.000040 to −.000001) and .009251 to .009232 on map refits (−.000041 to +.000006). Multiple comparisons and tiny differences warrant caution. At 10% they caught 151 vs 150 trades with 426 vs 415 false alarms. Winner Brier worsened from .140096 to .140114. Post-opening paired forecasts gave .140109, also inconclusive. Keep the direct baseline. Next test late opportunities using a fresh forecast at 500 ms for survivors with no observed opening, separating later trades from continued cover. Development spectator only. No inference about actual perception or causality. Validation and independent confirmation remain closed.

## Refresh after half a second with no sampled opening

worldlateopen16.py takes the same initially blocked candidates. Of 262 immediate trades, 74 occurred by +32, 108 later with an earlier sampled opening and 80 later without one. For the final question require no other death, plant or end through +32 and no ready sightline sampled at +8, +16, +24 or +32. Score ticks +33–64 on 20,696 candidate observations across 7,638 triggers. Refit every model on this same cohort. Frozen uses kill-time features but knows eligibility through selection, so it is a matched comparator only.

Series trade Brier fell from .003787 frozen to .003437 refreshed state and .003278 with projected movement (vs frozen −.000509, series interval −.000796 to −.000240). Map refits gave .003789 to .003363. Reversing motion scored .003476 and rotating live teammate velocities .003469. Responder alone reached .003295 vs killer alone .003475. At 10%, motion caught 43/80 trades on 168 calls (39.5 expected, 125 false alarms, 27 correct at least 250 ms early). Frozen caught 10 with 71 false alarms. At 25% motion caught 19 with 34 false alarms. Spectator replay only.

Winner forecasts favored simple updated state over full movement projections. Brier was .138761 frozen, .137860 updated state and .138241 projected in series folds. Map refits gave .141340, .139689 and .140164. Refresh includes health, equipment and geometry changes. These results do not isolate a causal movement effect.

At +32, geometry still blocked 20,472 candidates (58 trades). Of the remainder, 154 had estimated smoke including possible flash overlap (7 trades), and 70 had a clear static ray without smoke but a reported flash duration of at least .1 (15 trades). Check whether flash filtering hides viable engagements by comparing duration history, aim and discharge with the hard threshold. Demo flags cannot establish actual impairment. Development only. Validation and independent confirmation remain closed.

## Flash reports as a sightline filter at +32

worldflashready16.py restores candidates with earlier observed openings. Across 21,185 initially blocked teammate observations still eligible at +32, there were 188 immediate trades during +33–64. Of 486 with a clear static ray and no estimated smoke at +32, 70 carried a flash report ≥0.1. These 70 span 37 series. Fourteen of 48 aimed within 10° traded vs one of 22 wider. Eight of 29 with a recent gun discharge traded vs seven of 41 without. Trades can occur after recovery. Neither visibility nor the target of a shot is known from these flags.

The hard model gates clear-ray and ray-by-aim features using the flash threshold. Every model retains ungated aim and movement projections. Removing the flash gate moved overall trade Brier from .006517 to .006509 (paired series interval −.000066 to +.000049) and .006506 to .006501 in map refits. At 25% both series models caught 93/188, with 139 vs 136 false alarms. Among flagged candidates removing the gate caught 10 vs five but raised false alarms to 20 from 14. Avoid interpreting a filtered ray as an impossible trade.

Estimate onset at the midpoint of the last transition to a changed positive duration. For uninterrupted reports dating to the earliest sample at −16, use that sample as an onset bound and mark unknown. This affected 46/70 including 11 trades. Only five estimates fell below 0.1. Identical repeat flashes may be missed. Adding elapsed duration and unknown onset to raw duration worsened map Brier by .000039. With kill-frame aim and two discharge bins, the extended model also trailed the hard gate with the same cues. No clear reason to promote it.

Next test whether recent damage direction and burst continuity explain which aligned players follow through, with wrong-player controls. Development spectator analysis only. No player-perception or causal inference. Validation and independent confirmation remain closed.

## Damage direction and discharge timing at +32

worldburstpair16.py reproduces the hard flash baseline on 21,185 candidates with 188 trades. Use ticks +1–32 for directed positive gun damage and distinct discharge ticks. Count, last-shot recency, last intershot gap and their interaction summarize firing. A discharge alone has no identified target. Score +33–64 with the same series and held-map refits.

Among 166 candidates exchanging damage with the killer, 48 traded. Of 111 who dealt damage, 40 traded. Of 71 who took damage, nine traded. The groups overlap by 20 observations. Keeping both directions alongside discharge timing scored .006499 vs .006566 pooling damage (pooled minus directed interval +.000012 to +.000123). Map refits scored .006508 vs .006557. Directed damage alone scored .006484 vs .006517 baseline, interval −.000086 to +.000022. Reversing discharge time gave .006480. No reliable timing gain.

Rotate responder histories among living teammates holding the killer and current state fixed. All 1,024 live masks passed the rotation check with dead slots fixed. Of 20,162 swappable observations, only 2,426 changed features. Refitting swapped inputs scored .006448 overall vs .006499 full. On changed cases the swap cost .000120 (−.000690 to +.000911). Refits can change predictions even on unchanged inputs. A teammate's engagement may be informative in its own right.

At 25% the full model caught 90/188 with 135 false alarms and 35 correct a quarter second early. Baseline caught 93 with 139 false alarms. Keep baseline. Next separate the candidate's damage from other teammates engaging the killer and test whether simultaneous pressure improves trade forecasts. Development spectator only. No causal or perception inference. Validation and independent confirmation remain closed.

## Do other teammates threaten the same killer?

worldpressure16.py reproduced both the geometry and full discharge plus damage controls exactly. At +32, add directed damage between the killer and every other living teammate during ticks 1–32. Keep current HP, aim, movement and individual firing histories fixed. Separately add teammate count, nearest distance and number firing during ticks 17–32. Test coverage of the killer using estimated clear rays, crosshair alignment and angular separation from the killer's perspective. Rotate to another living opponent for comparison, keeping singletons fixed.

Among 21,185 candidate observations, 907 involved teammate damage dealt to or taken from the killer. Only five across three series involved both the candidate and another teammate exchanging damage with that killer. In 70 observations both had a ready ray and the candidate made ten trades. Swapping damage to a teammate changed 551 rows, changing the opponent changed 260, and redirecting teammate damage changed 1,077.

Series trade Brier was .006499 for the full control, .006487 adding teammate damage and .006446 adding count, proximity and recent firing instead. Adding crossfire geometry to the latter gave .006465 vs .006442 with the alternate opponent. Map refits similarly gave .006420 for general teammate context and .006438 adding crossfire. Paired intervals span zero. At 25% general context caught 90/188 trades with 123 false alarms and 37 correct at least 250 ms early. Full control caught 90 with 135 false alarms. General context is worth dissecting, with little support for a specific crossfire effect here.

The label credits only the named candidate, so support can succeed while the candidate scores a negative. Next score any living responder trading at the trigger level and separate who gets the kill from whether the team succeeds. Development spectator analysis only. No causal or perception inference. Validation and independent confirmation remain closed.

## Team trade occurrence versus responder identity

worldteamtrade16.py includes all living responders, including those already clear at the kill. At +32 require an active preplant round, unchanged live slots at +16 and +32 and no other death yet. Of 7,797 triggers, 302 ended with a responder killing the original killer as the unique next death by firearm during ticks +33–64 before plant. The expanded cohort differs from previous blocked-candidate scores.

A shared linear score per responder competes against a fixed no-trade logit. Sum player probabilities for team occurrence. Joint log loss equals binary occurrence loss plus the event fraction times conditional identity loss, checked for every model. Compare a direct team logistic head using column maxima of the support inputs and summed actor histories, retaining the same conditional identity distribution. All splits exclude test series from training.

Series team Brier was .025178 joint support vs .026121 direct (direct minus joint interval +.000371 to +.001494). Map refits gave .025355 vs .026258. Geometry alone reached .025378 on series. Own histories with team size and killer timing reached .025125, adding other player histories failed to improve that. Rotating live responder histories gave .025109 and no consistent gain across maps. The comparison against pooled inputs cannot isolate supervision from pooling.

Among 288 actual trades with multiple possible responders, geometry named 264 correctly and joint support named 261. This conditions on an event occurring. At a 25% team threshold, joint support called 383, expected 182.5 successes, caught 171/302 and raised 212 false alarms. Correct player on 153 calls, including 53 at least 250 ms early. Series joint loss .094208 comprised .087111 binary plus .007097 attributable to identity. Occurrence remains the main bottleneck.

Next retain the identical player logits and log-sum-exp pooling but train on team occurrence alone to isolate the contribution of identity supervision. Development spectator only. No inference of actual perception or causal effect. Validation and independent confirmation remain closed.

## Is naming the responder necessary to forecast team trades?

Run worldteamtrade16.py --weights. Keep support features, regularization, folds and player scoring identical. Team-only training applies binary cross entropy to the log-sum-exp of eligible responder logits against a zero no-trade logit. Add conditional identity loss on observed trades at weights .25, .5, 1 and 2. Weight 1 uses ordinary joint cross entropy. Check that the sigmoid team probability equals summed responder probability. Three team-only starts matched within .000000002 Brier. Original joint and pooled scores reproduced exactly.

| Development | Pooled direct | Team only | Joint | Wrong identity |
|---|---:|---:|---:|---:|
| Series Brier | .026121 | .025252 | .025178 | .030947 |
| Map Brier | .026258 | .025241 | .025355 | .031408 |
| Series correct actor given multi-responder trade / 288 | 261 | 264 | 261 | 88 |

Direct reuses joint conditional identity. Joint minus team-only Brier was −.000074 [−.000228,+.000081] by series and +.000115 [−.000055,+.000299] in map refits. Most of the previous series improvement survives without actor labels. Wrong labels rotate the training responder to a living teammate on all 288 multi-responder trades, preserving team outcomes. This hurts both tasks. It does not establish that true labels help over omitting identity loss.

At 25% team-only caught 171/302 with 216 false alarms, named 154 correctly and named 54 a quarter second early. Joint caught 171 with 212 false alarms. No consistent reason to increase identity weight. Next test whether an explicit competing outcome for a second kill by the original attacker improves trade occurrence and calibration. Development spectator analysis only. No inference about awareness or causal impact. Validation and independent confirmation remain closed.

## Competing trade and repeat-kill forecasts

worldrepeat16.py keeps the +32 survivors and +33–64 horizon. Of 7,797 triggers, the unique next preplant firearm death was the original killer traded in 302 or that killer eliminating another responder in 207. Other first deaths, ties, plants and uneventful windows share the residual outcome. Two directions per living responder compete against one residual logit. Separate fits use identical features and penalties for each direction, and the trade baseline reproduced exactly. Independent marginal probabilities summed above one on 43 series predictions and 42 map predictions.

| Development Brier | Separate | Competing | Paired change, 95% series resampling |
|---|---:|---:|---:|
| Trade, series | .025178 | .024901 | −.000525 to −.000006 |
| Trade, maps | .025355 | .025040 | −.000570 to −.000059 |
| Repeat, series | .019229 | .019014 | −.000501 to +.000060 |
| Repeat, maps | .019546 | .019300 | −.000523 to +.000022 |

At 25% in series folds, trade detections rose from 171 to 176 with 210 false alarms vs 212. Of 386 calls, 181.8 trades expected, 159 responders correctly named, 58 at least a quarter second early. Repeat detections rose from 98 to 102 with 130 false alarms vs 135. Of 232 calls, 101.4 repeats expected and 98 victims correctly named. Opposite outcomes accounted for 56 false trade and 43 false repeat calls. Thresholds are evaluated separately and can both fire. Rotating player histories moved trade Brier in opposite directions across refits. Identity effects remain uncertain.

Next test whether integrating both competing transitions improves round-win Brier against matched direct and trade-only heads. Repeated development comparisons only. No causal, perception or live commentary claim. Validation and independent confirmation remain closed.

## Do predicted trades and repeat kills help forecast round wins?

worldrepeatwin16.py scores the responder side once per +32 trigger (2,483 wins across 7,797 observations). Fit conditional win probabilities using actual transition labels only on training series. At inference evaluate each possible branch using current state and integrate with held-out transition probabilities including the residual. Trade alone uses the earlier single-direction head. Both uses the competing 21-slot head. Conditional win shifts are shared by direction unless adding side, numbers or responder HP. The simple state includes side, elapsed time, survivors, HP, armor, equipment and flash totals. The detailed version adds maxima of the responder features. Both transition models use the detailed player observations.

| Winner Brier | State | State + trade | State + both | Detailed | Detailed + trade | Detailed + both |
|---|---:|---:|---:|---:|---:|---:|
| Series | .136135 | .135968 | .135562 | .136928 | .136839 | .136507 |
| Maps | .138289 | .138248 | .137801 | .139353 | .139354 | .139033 |

Adding both to simple state gave −.000573 [−.000923,−.000235] in series and −.000488 [−.000827,−.000171] in map refits. Against trade alone the differences were −.000407 and −.000448. Both also beat the matched detailed direct model on both splits. Context interactions and responder HP failed to improve the detailed mixture. The simple mixture was added after seeing the detailed results. All original scores reproduced exactly. Intervals resample series conditional on the fits and do not adjust for repeated exploration.

This is a modest development signal on eligible preplant triggers. No causal or perception claim. Next separate repeat-only value from competition and test whether a matched auxiliary-only winner model learns the same gain. Validation and independent confirmation remain closed.

## Repeat-only and shared neural controls

worldrepeatwin16.py --controls reproduces all 28 earlier comparisons exactly. Fit a single-direction second-kill forecast and mix its two conditional winner branches. On the same 7,797 development observations, second kill alone scored .135915 series and .138011 maps. Joint trade and repeat scored .135562 and .137801. Repeat alone minus joint was +.000353 [+ .000060, +.000654] by series and +.000211 [−.000093, +.000515] by maps. Repeat alone and trade alone were too close to distinguish.

worldrepeataux16.py averages three seeds per fold with identical 16-unit player encoders, mean pooling, resource inputs and 120 full-batch AdamW updates. Direct optimizes winner loss. Auxiliary adds half-weight 21-way transition loss sharing the encoder with the winner. Mix retains that loss and weights three learned win probabilities by predicted trade, repeat and residual probabilities. Gradients through those weights are stopped. Only current features enter inference.

| Winner Brier | Neural direct | Auxiliary only | Explicit mixture |
|---|---:|---:|---:|
| Series | .137156 | .136669 | .136637 |
| Maps | .138894 | .138711 | .138693 |

Mix minus auxiliary was −.000033 [−.000063,−.000007] series and −.000018 [−.000045,+.000010] maps. The larger auxiliary vs direct point improvements had wide intervals spanning zero. Keep the simpler joint state mixture as the reference for this cohort. Next compare independent trade and repeat probabilities reconciled into one distribution against joint training, then inspect manpower and low-HP subgroups. Development spectator forecasts only. Validation and independent confirmation remain closed.

## Reconciling separate forecasts and testing last-player effects

worldreconcile16.py keeps the conditional winner fit fixed and substitutes separately trained trade and repeat probabilities. Scaled divides by the larger of one and their summed mass. Odds uses each player probability divided by its own head's residual, then normalizes both sets with a single unit residual. These are heuristics. Series round Brier was .135562 joint, .135609 scaled and .135594 odds. Map results were .137801, .137826 and .137833. Joint had the lowest three-category event Brier on both refits. Scaling assigned zero probability to seven realized residuals across 43 conflicts in series folds, yielding infinite event log loss. Round probabilities remained finite. Event columns apply only to the three transition comparisons.

The winner gain over simple state was larger when the killer had at most 25 HP (−.002612 on 811 observations vs −.000336 above 25 HP). Adding killer HP, a low-HP indicator, equal counts and separate indicators for each side having one player left gave .134639 series and .136769 maps with competing transitions. Against this expanded state alone, transitions still improved Brier by .000523 and .000396 respectively.

Follow-up ablation reproduced the first run exactly. Adding only the two last-player indicators to the previous joint model reached .134565 series (change −.000997, interval −.001597 to −.000387) and .136787 maps (−.001014, interval −.001612 to −.000420). Adding just killer health features gave .135590 and .137698. Equal counts alone gave .135422 and .137759. The original state already includes raw survivor counts. Explicit last-player indicators capture a nonlinear effect in the winner model.

Exploratory development only. These correlated refits reuse 7,797 triggers. No claim of causal effect or actual perception. Next test exact manpower configurations with shrinkage and distinguish lone responder from lone killer-side survivor. Validation and independent confirmation remain closed.

## Which last survivor matters?

worldmanpower16.py reproduces both previous last-player scores. Across 7,797 unique trigger ticks in 1,778 development rounds the larger effect came from identifying when the killer was alone. That flag alone gave .134796 series Brier vs .135640 for a lone responder and .134565 for both indicators. The responder side won 280/284 observations against a lone killer with multiple teammates alive (117/119 at 2v1, 104/105 at 3v1, 59/60 at 4v1). This extreme distribution needs a round-selection and label audit before generalizing. A lone responder against multiple opponents won 34/1,027. The 73 duels contributed 48 responder wins.

Retain raw counts throughout. Exact count-pair indicators plus last-player flags gave .134220 series and .136232 maps. Scaling the pair indicators by .25 to increase shrinkage gave .134183 and .136265. Adding log counts instead of flags gave .133966 and .136240, improving over flags by −.000599 [−.000986,−.000216] and −.000547 [−.000896,−.000178]. On the 6,413 observations with multiple survivors per team the corresponding gains persisted at −.000663 and −.000628. Average resources and side-specific clock interactions did not consistently improve the flag model.

The log-count model with predicted competing events also beat its matched direct fit (.134536 series, .136716 maps). Exploratory comparisons on repeated triggers. Next check selection against round clocks, side labels and endpoint inclusion, then refit with equal weight per round. Development only. No causal or player-perception inference. Validation and independent confirmation remain closed.

## Winner audit and equal round influence

worldroundaudit16.py found all 1,811 development rounds represented. The winner in each round agreed across its observation rows. Scoreboard increments in the following round verified 1,728 labels after side switches. The 83 demo finales lack a successor, including 15 of the 284 lone-killer observations. Independent reconstruction from the player death stream and plant clocks reproduced the exact 304 qualifying preplant lone-killer trigger keys before the +32 filter. No duplicated eligible trigger ticks.

When one killer remained against at least two opponents, the opponents won 299/304 preplant observations before filtering and 280/284 after. Postplant the corresponding unfiltered count was 137/146. The 284 represent 254 rounds. The killer won four observations across three rounds, all as T with a later plant. Future plant status is audit-only. Median trigger time was 76.5 seconds. The checks support label alignment and show the high rate predates the survival filter. They do not explain it fully or establish a general clutch rate.

worldroundweight16.py weights each eligible trigger by the reciprocal of the number in its round for both transition and winner training, normalizing to mean one in each training fold. This uses complete round counts for retrospective weighting only. Score with the same weights and resample series. The 7,797 observations cover 1,778 rounds.

| Round-average winner Brier | Last indicators | Log counts | Log counts direct |
|---|---:|---:|---:|
| Series | .127459 | .127005 | .127447 |
| Maps | .129911 | .129506 | .129851 |

Log counts plus competing transitions beat the matched direct fit by .000442 series and .000345 maps. Both paired intervals exclude zero. With equal weight per trigger at scoring, the same refitted model scored .134925 and .137571, worse than the earlier trigger-trained .133966 and .136240. The lower round-average scores reflect a different target population. Next compare training weights on both score definitions and a first-trigger-only sample to control future-dependent weighting. Development only. Validation and independent confirmation remain closed.

## First eligible trade forecast per round

worldfirstfit16.py picks the minimum qualifying kill tick within each series, demo and round. The first eligible +32 forecast followed the actual first recorded death from 5v5 in 1,549 rounds. In 229 rounds the first eligible forecast followed a later kill. Verify against all recorded deaths before firearm filtering. Refit transition and winner heads with uniform trigger weights, inverse eligible count per round, or zero weight after the first qualifying trigger. Training weights normalize to mean one over the original training rows. Prior trigger and round controls reproduced to nine decimals.

| Training | First eligible, series | First eligible, maps | True opener, series | Series mean responder forecast on first eligible |
|---|---:|---:|---:|---:|
| All triggers | .183446 | .186639 | .187817 | .284282 |
| Equal rounds | .185567 | .189276 | .189924 | .272997 |
| First only | .184347 | .186445 | .187888 | .291743 |

Observed responder win fraction was .293026 across 1,778 first forecasts. Equal-round training worsened first-forecast Brier vs uniform triggers by .002121 [.000427,.003776] on series and .002637 [.000527,.004698] on maps. Its retrospective weighting uses eventual fight counts. First-only training improved mean calibration but did not reliably beat all-trigger training. Under all-trigger training, adding competing forecasts to the matched direct head gave −.000560 [−.001339,+.000289] on first forecasts. No clear incremental gain in that subset. The lower round-average Brier from the preceding study includes easier later states.

Next test whether partial pooling of a first-forecast indicator and side-specific resource adjustments reduces the early calibration gap without relying on final trigger counts. Development spectator analysis only. Validation and independent confirmation remain closed.

## Calibration at the first eligible forecast

worldfirstcal16.py uses all-trigger training, raw and log counts, and the competing trade and repeat mixture. A first-eligible indicator depends on whether a prior qualifying trigger occurred in the round. No final trigger count enters the fit. The side model adds that flag and its signed interaction with the responding side. Calibration intercepts hold slope at one. Slopes fit a free intercept on held-out predictions for diagnosis only.

| Responders at first forecast | Observations | Win rate | Series baseline → side | Maps baseline → side |
|---|---:|---:|---:|---:|
| T | 1,072 | .2761 | .2773 → .2778 | .2831 → .2854 |
| CT | 706 | .3187 | .2949 → .3187 | .2885 → .3130 |

The adjustment reduced CT mean error on both splits while T mean error increased slightly. First-forecast Brier moved from .183446 to .183289 across series (change −.000157, interval −.000880 to +.000610) and .186639 to .186348 across maps (−.000291, interval −.001078 to +.000543). Map calibration slope stayed near .89, suggesting predictions remain too extreme. All-trigger changes were tiny.

Compare per-survivor HP, armor and equipment contrasts, side interactions and the fraction below 2,000 current equipment value. Scaling first-forecast resource interactions by .25 increases shrinkage. Unshrunk interactions lowered map first-forecast slope to .823. No reliable Brier gain across variants. Keep the baseline for predictive comparisons. Next test whether CT underprediction concentrates in specific sites or map areas using only current positions, time and bomb information available at the forecast. Development spectator only. Validation and independent confirmation remain closed.

## How many players can reach each site?

worldsiteaccess16.py reruns the development winner comparison at +32 ticks for 7,797 triggers. Base and side rows reproduced exactly. Measure each living player's directed nav distance to both fixed approximate site footprints, floored by straight-line distance. 104,726 of 104,840 player-site pairs routed with a snap under 180 units. Others use straight-line fallback. Use exp(-distance/900), zero for missing ranks, order sites by nearest T and sign features by responding side. No future plant location enters the model.

Adding second-nearest T and CT access to nearest-only reduced Brier by 0.001474 on held series and 0.001744 on held maps. Sorting each side and rank independently discarded cross-site alignment and cost 0.001098 [0.000093, 0.002146] and 0.001123 [0.000012, 0.002308] respectively. This also removes within-side rank alignment. A fixed CT site reversal merely permutes linear columns after refitting, so its small effect tests only the additional nonlinear pressure terms.

With pressure terms, Brier moved from base 0.133966 to 0.130884 and 0.136240 to 0.133703, including gains of 0.000529 and 0.000441 over matched direct heads. First eligible CT response Brier fell by 0.00750 and 0.00769 versus base. Pressure alone over second ranks remains uncertain. Intervals use paired series bootstrap on fixed predictions. Exploratory spectator forecasts only. Access cannot establish player awareness or the effect of rotating. Next isolate cross-team alignment by sorting each team's sites by its own nearest player while preserving the second rank at that site, then test recent route progress.

## Does the defense cover the site the attack can reach?

worldprogress16.py preserves each side's closest two players per site. Ordering sites independently by each side's closest player hides whether the teams favor the same site. Compared with aligned distances, this increased first-forecast Brier by 0.002506 [0.000431, 0.004675] on held series and 0.002146 [0.000110, 0.004265] on held maps. Across all triggers the costs were 0.001086 and 0.001032, with the map interval crossing zero. The base, second and pressure comparisons against base and direct replicated exactly across 60 rows.

For each current rank and fixed destination, measure change in exponential route access since the kill, with separate tests for the first and last 250 ms. Over all 7,797 triggers adding 500 ms progress to pressure changed Brier by −0.000053 [−0.000209, 0.000108] on series and −0.000151 [−0.000286, −0.000015] on maps. The recent window alone gained 0.000098 on maps. First eligible forecasts showed no clear movement benefit. Rotating progress among live teammates preserved team totals and cost only 0.000015 and 0.000086, both uncertain. Keep static pressure as reference. These exploratory paired series intervals condition on fitted predictions. Spectator positions cannot establish who perceived a threat or why they moved.

Next measure whether two attackers approach via distinct routes and whether the second defender can cover both entrances, controlling for site access.

## Can separate defenders reach both approaches?

worldgate16.py projects each site's two nearest Ts along directed shortest paths to the first node within 300 graph units of the radar footprint. Players already inside this band retain their current node. On the site closest to a T, 3,897 of 7,797 triggers had two valid attackers with spatially distinct projected points. These can be different points on one approach. Route ties, approximate footprints and snap errors limit interpretation.

Test separation weighted by second T access, best CT reach per point, best single CT's weaker reach, then the best weaker reach when assigning two distinct CTs and its interaction with separation. Reach decays exponentially with directed graph distance over 600 units. The local control uses current attacker nodes. Dead and poorly snapped players supply no reach. All 40 base and pressure rows against base and direct replicated exactly.

Adding distinct defender assignment to the simpler approach model changed first-forecast Brier by −0.000036 [−0.000089, 0.000018] on series and −0.000037 [−0.000098, 0.000025] on maps. Adding all approach features to local features changed all-trigger Brier by +0.000056 and +0.000032. Both paired series intervals include zero. Retain static pressure. Development spectator estimates cannot identify chosen paths or who actually watched an entrance.

Next test defender orientation and estimated sight to attackers at the forecast tick, accounting for flash and smoke where available. Compare with live teammate facing swaps at fixed positions.

## Facing and estimated exposure across all live opponents

worldwatch16.py uses +32 eye-to-head or torso geometry. Of 6,207 directed clear static rays, 3,572 survive the torso smoke proxy and 2,924 also have observer flash channel below 0.1. Of these, 2,293 are within 16 degrees of torso aim. These counts are ordered pairs across triggers. Smoke geometry and recorded flash can misclassify sight. The transition model stays fixed throughout. All 40 reference rows for base and pressure replicated exactly.

Pool differences between teams in strongest alignment, sums of best alignment by target and observer, and strongest second observer on one target. Weight aim by exp(−angle/16). Context includes weak return aim and target missing health. The blocked control uses spectator bearings to opponents behind static geometry. Rotate yaw and pitch together within each live team, leaving singleton orientations fixed. In combined_peer only blocked bearings use swapped facing.

Across 7,797 development forecasts, adding clear unflashed aim to pressure changed Brier by −0.000153 on held series and −0.000252 on held maps. Combining context with blocked alignment scored 0.130390 and 0.132895 versus pressure 0.130884 and 0.133703. Adding blocked alignment to context changed Brier by −0.000252 [−0.000753, 0.000198] and −0.000424 [−0.000975, 0.000069]. Swapping facing for that term cost 0.000132 and 0.000192 with paired series intervals spanning zero. This exploratory result could reflect map layout or common pre-aim angles. It cannot establish awareness of hidden opponents and is unsuitable for player advice.

Next replace hidden target bearings with visible approach points from static geometry and compare against site-facing controls.

## Pre-aim at map landmarks

worldlandmark16.py selects up to eight approach points per site from directed shortest paths starting over 600 units away. Rank the first nodes within 350 units by path count and require 160 units of separation. No player trajectories or enemy locations select landmarks. Cast from current eyes to 55 units above each node within 100–2,500 units. Of 52,420 live player observations, 27,059 had a clear static segment and 10,092 aimed within 16 degrees of one. Landmark visibility ignores smoke, flashes and dynamic obstacles. The surrounding model remains spectator-only.

Pool each player's best exponential alignment across both sites using team differences in total, strongest and second strongest scores. Compare against the existing sight context without the blocked enemy bearing term. On 1,778 first eligible forecasts, held-map Brier fell from 0.181619 to 0.180748, delta −0.000871 [−0.001577, −0.000178]. Rotating orientations among living teammates cost 0.000873 [0.000124, 0.001649]. Site-center alignment alone scored 0.181476. Held-series improvement was less certain at −0.000738 [−0.001579, 0.000092]. Across all 7,797 triggers the gains shrank to 0.000274 on maps and 0.000095 on series. Paired series intervals condition on fitted predictions. All 80 prior reference rows against base and direct replicated exactly.

This is exploratory evidence for a position-specific aim signal. It cannot establish intentional anticipation. Next test whether maintaining an angle or turning toward it after a kill predicts who deals damage next, with pre-event aim and teammate swaps as controls.

## Who deals the next gun damage?

worldhold16.py fits a CUDA softmax over live players plus a residual on 7,797 development triggers. Target the unique first opposing gun damage source during +33 through +64, including fatal damage through the next death and excluding plant tick onward. There were 1,565 unique-source events. The residual includes 15 earliest ticks with multiple sources. Current health, flash, role, recent discharge tempo, dealt and received damage, estimated wall/smoke/flash access and two-way aim form the baseline.

Current alignment to statically unobstructed approach landmarks reduced joint log loss by 0.001131 [0.000199, 0.002160] on held series and 0.001047 [−0.000106, 0.002243] on held maps. Hold current eye position and static rays fixed. For each landmark take minimum alignment across kill, +16 and +32, plus current alignment times misalignment at each earlier sample. Pool maxima separately. Adding these history features gained only 0.000076 and 0.000167, both uncertain. Rotating the history feature block among living teammates cost 0.001110 on maps but only 0.000276 on series, with the latter interval spanning zero. These differences cannot establish a reaction to the kill.

The history model was overconfident. At a 70% cutoff on series it called 268 of 7,797 triggers and expected 219 correct. Only 168 were correct and just 21 were correct at least a quarter second ahead. Maps had 158 correct in 246 calls with 19 early. Keep this exploratory spectator signal out of advice. Next calibrate event occurrence separately from actor identity with training-only inner series splits and remeasure early coverage.

## Separate damage likelihood from confidence in the named player

worldactorcal16.py repeats the history model on 7,797 development triggers. Purge all test series from each outer fit, including other maps of those series. Generate four inner series folds on the remainder. Fit logistic calibration of unique-source event probability and conditional identity temperature on inner predictions, the latter only where a unique actor exists. Recombine without changing the top player or assigning mass to dead slots. Separately calibrate the probability that the top name is right, counting residuals as misses. This last score only selects calls. Raw joint log loss, event Brier and all six call rows reproduced exactly.

Combined calibration reduced joint log loss from 0.560980 to 0.558207 across series and 0.561743 to 0.558868 across maps. Paired series bootstrap intervals for the changes were [−0.004659, −0.000873] and [−0.004649, −0.001052]. Event-only calibration improved event Brier while worsening top-name Brier on both splits. Direct name calibration gave the best name Brier here at 0.066950 vs 0.067931 on series and 0.065373 vs 0.066059 on maps.

At 70% the direct name score reduced series false calls from 100 to 53 by shrinking coverage from 268 to 161 calls. Only 108 were right against 128.5 expected and just 13 were correct at least 250 ms early, down from 21. Maps had 107 correct of 160 and 15 early. Ranking within a trigger is unchanged. Keep as offline replay research. Next test role and recent-fire conditioning against the direct calibration at matched coverage, including early precision.

## Which replay calls are worth making?

worldrolecal16.py freezes the predicted actor and uses four inner series folds for ridge logistic confidence fits within each outer training set. Test killer/responder role and side, recent discharge tempo and damage, then add estimated ready sight, outgoing and incoming alignment plus interactions with shot recency. The early variant instead targets a correct name at least 16 ticks before damage. Its expected count and Brier refer to this stricter event. Both prior direct name Briers reproduced exactly.

Rank within held folds at 2%, 5% and 10% coverage. At 5% on series, role and fire together reduced false calls from 161 to 156 of 391. Adding exposure cut them to 144 and increased correct calls at least 250 ms early from 26 to 42. On maps false calls fell from 169 to 148 of 390 and early hits rose from 26 to 43. At 10% exposure improved overall precision by 4.6 percentage points on series and 3.7 on maps. The paired series intervals excluded zero on both.

Optimizing for early hits raised the 5% counts to 63 and 56, at a cost of 171 and 177 false calls. Early precision gains over direct name calibration were 9.5 points [5.5, 13.7] and 7.7 [4.1, 11.7]. Intervals resample fixed per-trigger hit differences by series divided by original coverage, without reranking. This is retrospective spectator selection. A quarter second is short for spoken commentary and the held-fold ranking requires the whole batch.

Next test separate time windows for the next damage source and whether integrating exposure-conditioned actor probabilities improves the round winner head. Keep player advice separate.

## Does the timing of first damage change round forecasts?

worldhitwindow16.py predicts all living actors in two windows, 1–15 and 16–32 ticks after forecast, plus residual. Of 7,797 triggers, 962 had a unique first damage source in the first window and 603 in the second. Fit branch values using actual damage side and window on training series only. At inference integrate over predictions. The pooled control preserves actor probabilities exactly and shares side values across windows. Also fit a single-window actor model. The detailed direct head adds side maxima of actor features to site pressure. Raw actor loss and event Brier and the pressure trade/repeat comparison reproduced exactly.

Splitting the actor model worsened pooled actor log loss from 0.560980 to 0.566444 across series and 0.561743 to 0.567406 across maps. With detailed state, timing changed winner Brier versus pooled by +0.000023 [−0.000007, 0.000052] and −0.000027 [−0.000062, 0.000006]. Reversing window values even improved held-map Brier by 0.000172. The detailed trade/repeat model scored 0.130697 and 0.133706 versus timed damage 0.131028 and 0.133972. These paired series intervals condition on fitted predictions. No reliable timing gain here. Side alone discards victim identity and whether the hit was lethal.

Keep trade/repeat as the reference. Next separate nonlethal damage to the original killer from trades and repeat kills using mutually exclusive outcomes. Development spectator forecasts only.

## Nonlethal responses to the original killer

worldchipvalue16.py counts positive opposing gun damage to the killer during +33 through +64 strictly before the next death, plant or round end. Trade and repeat labels take priority over 173 overlapping triggers. Among the remaining triggers, 291 had qualifying damage with a unique first shooter and none tied. Fit a conditional actor softmax with zero training weight on trade/repeat triggers. At inference split the forecast residual probability only, retaining the previous trade and repeat probabilities. The four prior direct versus trade comparisons replicated exactly.

On held series the new branch forecast 286.1 events and ranked the right shooter first in 280 of the 291 actual events. This conditional ranking includes cases with just one living responder. At a 25% event cutoff only 90 of 278 calls were right and 38 were right at least 250 ms early. Maps had 86 of 258 right and 40 early. Actor ranking alone overstates usefulness.

With detailed current state the new branch changed round-win Brier by +0.000020 [−0.000027, 0.000067] on series and +0.000014 [−0.000026, 0.000058] on maps. Adding current killer HP and interacting it with the hit indicator gave no clear gain. These are exploratory paired series intervals. A binary hit flag ignores damage magnitude and the later fate of the shooter.

Next examine the 173 overlapping sequences. Test whether the player who first wounds the killer finishes the trade, enables a teammate to finish, or becomes the next victim. Check multiple-responder cases separately. Spectator prediction only.

## Who finishes after the first nonlethal hit?

worldchipchain16.py finds 118 trades preceded by nonlethal damage to the original killer in the forecast window. The first damage dealer finished 108, and a teammate finished 10. In 55 repeat kills after damage, the killer eliminated the first damage dealer 51 times and another responder four times. With multiple living responders the same-player counts were 103 of 113 trades and 44 of 48 repeats. These are conditional counts from a short window, and other teammates may have contributed. There were no tied first shooters in these sequences.

Keep all 20 trade/repeat slot probabilities fixed. Within each, fit a conditional logistic model on matching training events for whether the named player landed the first nonlethal hit. All other cases, including the 14 different-player sequences, stay in the unmarked branch. Score the full 41 outcomes across 7,797 development triggers. Against a direction-only rate, responder features lowered joint log loss from 0.197082 to 0.193331 across series and 0.200558 to 0.196276 across maps. At 10% probability for any same-player sequence, only 112 of 538 series calls were correct and 17 preceded the first hit by at least 250 ms.

All six earlier trade versus direct rows reproduced exactly. Adding the predicted sequence changed detailed winner Brier by +0.000004 on series and −0.000001 on maps, both uncertain. The short horizon mostly captures continuation of one duel. Next extend the observation horizon for teammate involvement and distinguish a second responder firing or dealing damage from a teammate landing the final blow. Retain the forecast cutoff and competing deaths. Spectator analysis only.

## How often does another responder get involved?

worldfollowspan16.py freezes features at +32 and refits next-death trade and repeat forecasts for 32, 64, 128 and 192 additional ticks. All 7,797 development triggers remain in scope. Stop at first death, plant or round end. Require a unique first damaging responder before that boundary and a strictly later tick for follow-up. The short labels and detailed winner comparisons reproduced exactly.

With multiple responders alive, extending from half a second to three seconds increased unique first nonlethal hits from 430 to 1,033. A different teammate fired before the boundary in 59 and 196 cases respectively. Gunfire alone has no assigned target. A second player damaged the killer in 12 and 53 cases strictly before the boundary, or 22 and 110 including the boundary tick before plant. A different player finished the trade in 10 and 69 cases. These counts overlap. The longer horizon also admits later initial hits, so this comparison cannot isolate a delay effect.

One second gave the lowest winner Brier among the four spans at 0.130649 across series and 0.133537 across maps. Versus half a second the paired series changes were −0.000048 [−0.000224, 0.000127] and −0.000169 [−0.000353, 0.000016]. No decisive gain. At a 25% cutoff the three-second trade forecast caught 579 of 1,052 on series, 443 at least 250 ms ahead, with 758 false calls. Offline spectator analysis only.

Next freeze the first-hit cohort, align to the hit tick and test whether a second responder's current sight and firing angle predict follow-up before a competing death.

## A second teammate hitting the same opponent

worldhitrelay16.py moves the forecast to the first unique nonlethal gun hit on the original killer during +33 through +224 before another death or plant. Of 1,116 hits, 1,033 had a living teammate available. Keep these same cases for every horizon. Predict the first distinct teammate to damage that opponent on a later tick through the next death and before plant. Other outcomes including ambiguous next sources use the residual. There were 76, 97 and 116 unique follow-ups within 0.5, 1 and 2 seconds.

Start with +32 poses. Update from the gunfire cache only when both the anchoring shot and snapshot precede or match the hit tick, using nonnegative offsets and matching live masks. 472 snapshots matched exactly. Median lag was one tick, 90th percentile six and maximum 38. Smoke and flash proxies use snapshot time. The base includes distances to killer and shooter, health and lag. Add static head/torso access filtered by estimated smoke and flash, then two-way aim. Swap only eligible teammates' orientations. The stale control keeps current base features and substitutes +32 sight and aim.

At one second, series joint log loss fell from 0.33070 to 0.27496 and maps from 0.33262 to 0.27782. Access alone reached 0.28108 and 0.28304. Stale sight cost 0.04583 and 0.04531. Swapping aim cost 0.00619 [0.00155, 0.01119] and 0.00493 [0.00036, 0.00972]. For 836 cases with multiple eligible teammates the map swap interval crossed zero. Among 97 observed follow-ups the top actor was right 83 times on series. At 25% event probability only 42 of 79 calls were correct and 11 preceded the hit by at least 250 ms. Paired series intervals condition on fitted predictions.

This is an offline forecast after damage, with no evidence that a player perceived the cue or that follow-up caused a win. Next compare the one-second transition against a matched direct winner model at this same hit tick and test competing shooter or teammate deaths.

## What does the follow-up forecast add to round value?

worldrelaywin16.py retains the same 1,033 first-hit forecasts. The four one-second actor baselines reproduced expected counts, log loss and Brier exactly. Of 97 follow-ups, 52 occurred strictly before the stop tick. In 54 of 97 the follow-up player ultimately killed the original killer at the next death inside one second. These sets can overlap. Under the strict rule the other outcomes were 490 original killer deaths, 243 first shooter deaths, 31 responding teammate deaths, 19 other deaths and 198 residuals. Sight and aim still lowered strict actor log loss from 0.22082 to 0.19615 across series and 0.22145 to 0.19772 across maps.

Fit one-second next-victim probabilities over living players plus residual. For competing branches, train the victim model on the subset without a qualifying follow-up and weight by forecast no-follow-up probability at inference. Integrate conditional winner estimates by victim role and follow-up branch. The direct control uses the same team resources, site access, timing, killer and shooter HP, and pooled actor and victim features. Labels enter fits on training series only.

With aim context the death-only transition reduced held-map winner Brier from 0.164082 to 0.162184, change −0.001898 [−0.003467, −0.000429]. Across series the change was −0.000292 [−0.001778, 0.001209]. Adding strict teammate hits to the death model changed Brier by +0.000057 on series and +0.000070 on maps, both uncertain. This is a selected first-hit population and scores are not comparable to all-trigger results. Development spectator analysis only.

Next add incoming and outgoing aim and recent fire to each potential victim, then swap those cues between live teammates to test whether identifying the exposed player matters.

## Does exposure belong to the right player?

worldvictimcue16.py keeps the 1,033 first-hit cases. Predict the next unique victim within one second or residual. Add snapshot lag, two-way smoke and flash filtered aim, incoming second angle and unreturned aim, then shot tempo and opposing gun damage given and received in the 32 ticks ending at the hit. Rotate the entire new sight/fire/damage block among living teammates while preserving roles, HP and positions. Both earlier death versus direct Briers and differences replicated exactly.

Series joint log loss fell from 1.19867 to 1.09261 and map loss from 1.19976 to 1.08984. Sight and damage supplied most of the gain. The incremental shot tempo intervals crossed zero. Swaps cost 0.10949 [0.07764, 0.13838] and 0.11302 [0.08178, 0.14265]. The penalty persisted in the 472 exact-pose cases. Top victim counts improved more modestly from 522 to 532 of 824 deaths across series. At 70% the model expected 153.5 correct in 196 calls but achieved 132, including 57 correct at least 250 ms early. This is overconfident for commentary.

With original winner inputs, integrating the full victim forecast reduced map Brier from 0.164082 to 0.161185, but the series interval crossed zero. Adding cue maxima for each of four roles worsened absolute winner scores. Against that detailed direct control the full transition changed Brier by −0.000137 on series and −0.001681 on maps, both uncertain. The original direct model lacks the additional cues. These results support player-specific victim prediction, with round-win value still unresolved. Spectator analysis only.

Next distinguish current damage from stale HP by updating only post-snapshot damage through the forecast tick. Test reduced role features and stronger shrinkage for the direct winner control.

## Does recent damage just repair stale HP?

worldfreshhp16.py subtracts all positive hurt amounts by valid victim strictly after the pose and through the hit tick. This updates 610 player observations across all 561 older snapshots. The 472 exact poses and every live mask stayed unchanged. Rebuild team totals, individual HP and candidate pools before fitting. Prior full victim rows and original winner comparisons replicated exactly.

Holding sight and firing history fixed, current HP reduced one-second next-victim log loss by 0.03236 across series and 0.03206 across maps. Recent opposing gun damage given and received still reduced it by 0.01477 [0.00683, 0.02265] and 0.01642 [0.00885, 0.02406] respectively. Combined log losses were 1.07604 and 1.07339. At 70% on series the model made 228 calls with 158 correct versus 178 expected, including 59 correct at least a quarter second early. Aim, armor and flash still use snapshot values.

For both winner heads scale the four roles' pooled cue features by 0.25 to strengthen ridge regularization. Integrating predicted victim roles improved map Brier from 0.163779 to 0.161686, change −0.002093 [−0.004121, −0.000271]. The series change was −0.000212 [−0.002106, 0.001514]. Full-scale pooled cues performed worse in absolute terms. These exploratory paired series intervals condition on fitted predictions in a selected 1,033-case population. No consistent winner advantage established across splits.

Next test whether distinct opponents damaging or covering each player explain the residual signal after controlling for current health and total damage. Use opponent identity swaps and compare exact snapshots separately. Spectator forecasts only.

## Does the player dealing damage still have an angle?

worldfocusfire16.py reconstructs directed gun damage over the 32 ticks through the first return hit. Both incoming and outgoing totals match the corrected HP baseline. Of 7,367 live player observations, 7,191 had multiple live opponents, 170 had multiple clear incoming lines after smoke and flash filtering, and only 10 took recent damage from multiple opponents. The first-hit selection limits evidence about coordinated fire.

Add counts of distinct recent attackers and targets and clear lines in both directions. Then separate strongest incoming aim from recent attackers versus remaining enemies, outgoing aim toward damaged opponents and return aim toward attackers. On 1,033 first-hit forecasts, adding these links to counts lowered next-victim log loss from 1.070682 to 1.049958 on series and 1.068127 to 1.046276 on maps. The gain persisted on 472 exact poses. Rotating only incoming damage identities among living opponents changed 869 player feature rows and cost 0.017215 [0.005491, 0.028363] and 0.019287 [0.007618, 0.030282]. Rotating incoming aim changed 866 rows with similar costs. Other features remained fixed.

Removing the entire triggering pair from the linkage features left changes of −0.001655 and +0.001262 versus counts, both uncertain. Most evidence concerns the current duel. At 70% on series, 142 of 207 named calls were right versus 163 expected and 52 were right at least 250 ms early. With matched role summaries the integrated winner Brier was 0.156090 on series and 0.161781 on maps. The change relative to the previous victim model under those same controls was uncertain on both splits. Earlier victim metrics and regularized winner baselines replicated exactly.

Next separate the current duel's outgoing versus return aim and test whether teammate coverage of the shooter explains survival beyond the duel. Keep forecast-time and older poses separate. Development spectator analysis only.

## Which direction of aim matters in the current duel?

worldduelcover16.py uses 1,033 first-hit forecasts. Add the first responder's filtered aim toward the original killer separately to each duelist's victim logit, then test the opposite direction. Starting from the corrected HP, exposure, damage and count model, shooter alignment reduced next-victim log loss by 0.02530 [0.01447, 0.03512] across series and 0.02405 [0.01359, 0.03358] across maps. Reverse alignment alone gained 0.00955 and 0.00918. Adding it after shooter alignment gave no clear additional gain. At 70% on series, shooter alignment yielded 145 correct of 209 calls with 49 correct at least 250 ms early. This estimates who dies next after a known hit. It does not demonstrate an intentional reaction.

In 972 cases both sides had another live player. Restrict cover features to these cases. A responding teammate had estimated access to the original killer in 93 cases and a killer-side teammate to the first shooter in 74. Measure nearest helper distance, then access and strongest helper aim. Reassigning each target to another living opponent changed 176 cases. Cover over proximity changed victim log loss by +0.00135 on series and +0.00129 on maps. Exact snapshots and wrong-target controls also gave no clear support. With both winner heads receiving the same expanded role summaries, cover over proximity changed Brier by −0.000037 and −0.000012 with paired series intervals spanning zero. Earlier paired victim and matched winner references replicated exactly.

Next test whether the first shooter's aim reflects sustained tracking or simply shot timing. Compare current alignment with the last pre-hit snapshot, holding delay and distance fixed. Keep the spectator interpretation and assess exact versus older poses.

## Does shot timing explain the shooter's alignment?

worlddueltrack16.py retrieves a strictly earlier pose using only shots and snapshots available by that earlier cutoff. For 61 cases with latest pose +32, use the +16 snapshot. The median inter-pose gap is five ticks, with range 1–189. Check unchanged live masks. Include shooter discharge on the hit tick, recent count and recency, snapshot lag, time between poses, elapsed time since the kill and duel distance. Both earlier count and shooter baselines replicated exactly.

Across 1,033 first-hit forecasts, adding current shooter alignment to timing reduced next-victim log loss from 1.05919 to 1.03617 across series and 1.06249 to 1.04017 across maps. The gain persisted in the 472 exact poses. Substituting previous alignment cost 0.01509 and 0.01556. Adding earlier alignment and its minimum with current alignment changed loss by +0.00176 and +0.00146, both uncertain. Freezing previous view angles at current positions or substituting a teammate's earlier angles gave no clear gain. Variable spacing limits inference about continuous tracking. Current alignment at 70% on series yielded 153 correct of 216 calls with 51 correct at least 250 ms early.

With matched expanded winner inputs, adding tracking over current alignment changed Brier by −0.000047 [−0.000232, 0.000138] and −0.000011 [−0.000202, 0.000168]. No material winner gain. Development spectator forecasts only. Next test short, bounded lookbacks with target lateral velocity and relative motion, including a reversed-motion control. Report actual pose coverage before interpreting.

## Bounded relative velocity in the return duel

worldduelmotion16.py estimates horizontal velocity only where both pose spacing and lag are at most eight ticks. This covers 721 of 1,033 forecasts, including 300 exact poses and 685 with live alternatives for both duelists. A modeling cap of 250 units per second affected 106 live player observations. Other cases retain zero motion and an availability indicator. Keep Z, facing and visibility fixed. Compute the change in two-way alignment from projected XY positions. Lag-only projection leaves all exact poses unchanged. All six current-aim reference rows replicated exactly.

Adding individual speeds and lateral target and relative speed changed next-victim log loss by −0.00318 on series and −0.00310 on maps versus the availability control, both uncertain. Rotating velocity vectors among live teammates preserved team totals and cost 0.00791 [0.00025, 0.01612] and 0.01159 [0.00430, 0.01927]. An eight-tick forward projection beat reversal by 0.00074 and 0.00099, but gains over speed alone were only 0.00047 and 0.00036 with intervals crossing zero. In the exact snapshot subgroup the gains were 0.00083 and 0.00086. Subgroup forecasts include cases without bounded velocity.

With matched motion summaries, forward projection over speed changed winner Brier by −0.000014 on series and −0.000008 on maps. No reliable round improvement. At 70% on series the forward model named 155 of 218 correctly and 51 at least 250 ms early. Development spectator predictions only.

Next shift from instantaneous alignment to how players break contact. Test whether estimated time to static cover along current motion predicts survival beyond speed and aim, with reversed movement and frozen geometry controls.

## Can the exposed player reach cover?

worldbreakcover16.py rescales bounded horizontal motion for gapcorner16.paths. Starting at the latest pose, project at most eight 125 ms steps and stop on blocked eye or chest movement. For each direction in the duel require initial static access after smoke and flash filtering. Score the earliest sampled loss of both head and torso sight at 250, 500 or 1,000 ms with weights 1, 0.5 or 0.25. Test target movement alone, reversed or rotated live teammate velocities, and both players moving. The proximity control allows either lateral strafe regardless of motion. These static probes omit player width, ground changes and future utility. They cannot establish actual escape.

Of 1,033 cases, 737 had at least one accessible direction and 690 had a lateral cover option. Target motion projected a break in 225 cases. Velocity was available for 721 cases and unavailable cases stayed stationary. All six speed reference rows replicated exactly. Adding target projection to lateral options changed next-victim log loss by −0.00159 [−0.00570, 0.00242] across series and −0.00296 [−0.00732, 0.00126] across maps. Reversal cost 0.00691 on maps, but the series comparison and exact-pose gains were inconclusive. At 70% on series 157 of 222 calls were correct, 52 at least 250 ms early.

With matched winner features, projection over lateral options changed Brier by −0.000176 on series and −0.000127 on maps. Both paired series intervals crossed zero. Keep the simpler reference. Next test actual disengagement from the first-hit pair using a later fixed forecast and prior-only snapshots. Audit pose coverage, survivor selection and stale observations before interpreting. Development spectator research only.

## Updating the forecast 250 ms after first damage

worldobservedbreak16.py holds the deadline at one second after the first return hit. At +250 ms, 422 of 1,033 cases had already reached the next death, plant or round end, including 420 unique deaths. Among the remaining 611 cases, 603 had a newer pose after the hit, 289 matched the checkpoint exactly and 436 had both snapshots within four ticks of their cutoffs. One or both static sight lines disappeared in 105 cases and opened in 33. These changes cannot establish actual perception or intentional disengagement.

For the remaining 750 ms, updating duel sight and aim reduced next-victim log loss from 1.09266 to 1.00859 on held series and 1.08962 to 1.00843 on held maps. Including all live players' exposure lowered loss further to 0.96038 and 0.96113. Adding explicit sight changes then worsened loss by 0.00706 [0.00330, 0.01145] and 0.00202 [−0.00058, 0.00491]. Current exposure is the stronger reference. At a 70% threshold on series it named 86 of 120 correctly, only 16 at least 250 ms early.

Using the exposure model's next-victim probabilities changed round-win Brier against the matched direct head by +0.00039 on series and −0.00064 on maps. Both paired series intervals crossed zero. This selected survivor cohort excludes most immediate deaths. Next compare 125 and 250 ms checkpoints on a common cohort with the same prediction deadline, reporting excluded early deaths separately. Development spectator research only.

## How long should a replay forecast wait?

worldcheckpoints16.py rebuilds pose, HP, damage, sight, team and route inputs separately at 125 and 250 ms after the first return hit. Both predict through the same one-second deadline. Train each on its own eligible cases. The first checkpoint loses 213 of 1,033 cases to unique deaths. The second loses 422 including 420 unique deaths. Verify identical folds, labels and deadlines for the 611 shared cases. The prior 250 ms exposure and integrated winner scores and alert counts reproduced exactly.

Waiting reduced next-victim log loss on common cases from 1.09557 to 0.96038 across series and 1.09932 to 0.96113 across maps. Paired series bootstrap changes were −0.13519 [−0.17461, −0.09230] and −0.13819 [−0.17796, −0.09660]. This comparison conditions retrospectively on survival to 250 ms. Some benefit comes from knowing the fight lasted that long. At a 70% victim cutoff, correct calls with at least 250 ms lead fell from 33 to 16 across series and 34 to 16 across maps. Among all 820 earlier opportunities there were 140 correct calls in 190 on series. Of these, 65 correct calls came from cases unavailable at the later checkpoint.

Integrated winner Brier changed by +0.00189 across series and −0.00296 across maps. Both intervals crossed zero. All call columns refer to the named victim and repeat across metric rows. Development spectator analysis only. Next test one alert per fight, accepting an early prediction when confident and otherwise updating at 250 ms. Compare early coverage at matched false-call budgets and account for fights ending between updates.

## One early or deferred victim alert per trigger

worldalertpolicy16.py uses all 820 triggers eligible 125 ms after first damage. The 209 that stop before or at 250 ms cannot receive a late call. Fit each checkpoint separately. Within each outer split remove all held series, generate three inner series folds and choose thresholds maximizing correct names at least 250 ms early under a shared training false-call budget. Break ties by total correct, fewer errors and higher thresholds. Freeze both thresholds before outer scoring. An early alert always precludes a late alert. Wrong names and alerts on nulls count as false. All four earlier 70% alert counts replicated.

At six false calls per 100 training opportunities, adaptive selection gave 37 timely hits versus 33 early-only on held series and 38 versus 34 on maps. Both paired series intervals for timely yield included zero. Realized false calls also rose from 50 to 56 and 50 to 62. Only nine adaptive calls on each split were correct at least 500 ms early. At the tighter three-per-100 budget, early-only beat late-only 22 to 12 and 24 to 8, with similar realized false counts. These exploratory results do not establish an adaptive advantage. Keep early-only as the reference for offline replay selection.

Next compare training-fold predictions of timely hits against raw victim confidence, with conservative threshold margins and one alert per round. Count unique rounds, lead time and missed opportunities. No player advice from spectator data.

## First qualifying alert per round

worldroundalert16.py uses 820 eligible forecasts at 125 ms across 672 rounds. Sort by absolute forecast tick and stop after the first threshold crossing per round. Only 237 rounds have a unique next victim at least 250 ms ahead within the deadline. Fit the regular victim head and a second head that maps shorter leads into the residual. Use the second score either for the regular head's pick or to choose the name as well. Tune on three inner series folds excluding outer test series. Reserve 20% of each nominal false-call budget during training. Actual test budgets can vary. Verify both prior 70% trigger counts before filtering.

At six nominal false calls per 100 eligible rounds, the lead-time head delivered 28 timely hits in 90 calls versus 27 in 146 on series. False calls fell from 39 to 32. Maps had 29 timely hits in 95 calls versus 29 in 153 and false calls fell from 40 to 35. Thus the lead-time head concentrated timely alerts but missed 209 and 208 of 237 possible rounds. Its expected counts refer to timely names while raw expectations refer to any correct name. Correct but late names are separate from false calls. Only nine and seven timely-model alerts were correct at least 500 ms ahead. No tested budget showed a clear timely yield improvement under paired series resampling.

These remain spectator replay cues. Next compare prioritizing the player most likely to participate on either side of the next kill against naming a victim, scoring equal alert coverage, ambiguity and lead time. Keep the chronological round cap.

## Replay viewpoint at the first alert

Development only. worldreplaypick16.py reproduces the raw victim policy's first crossings, correct counts and quarter-second hits at all three frozen budgets. Of 820 opportunities at +125 ms across 672 rounds, 611 have a unique next death with a live opposing killer within the existing pre-plant horizon, including non-firearm kills. Other outcomes count as misses for every camera. Score one player as correct if they are either participant. Sum separate killer and victim scores for ranking only. The timely variant trains both with events under 16 remaining ticks relabeled null. Intervals resample series 3,000 times on fixed forecasts for paired changes in timely hits per round.

At the nominal 6% budget the original victim pick covered 123 of 125 available pairs on 146 series calls and 129 of 131 on 153 map calls. Only 35 and 38 picks were correct at least 250 ms early, falling to 9 and 12 at 500 ms. Summing both roles changed 37 picks in each split and lost one correct pick in each. The timely ranker captured the killer more often (57 versus 16 series, 65 versus 16 maps), with 35 and 37 timely hits. No evidence of improved overall coverage. These victim-selected moments leave only two recoverable player errors per split. Participation alone does not establish what appeared on screen or what players perceived.

Next test choosing the moment itself from predicted timely involvement across all opportunities with a nested call budget and one cut per round. Measure time to first damage between the pair separately from time to death. Spectator review only.

## First pair damage is rarely still ahead at the return-hit checkpoint

worldpaironset16.py, development only. At 125 ms after the return hit, 611 of 820 forecasts had an eligible next kill. Only 57 had strictly future first recorded positive HP damage in either direction between those players that round, counting any weapon through the kill tick. Only 23 of 672 rounds offered even an oracle 250 ms of warning. Missing damage earns no credit. This strict definition includes earlier encounters between the same players and says nothing about first sight or hearing.

Fit raw victim, timely death involvement and timely first-damage involvement heads. Both involvement rankings sum killer and victim scores trained with a 16-tick minimum lead. Each outer fold uses inner series predictions on training series to set a round maximum quantile, then takes the first crossing on held-out rounds. Nominal volumes give different realized call counts. False counts wrong participants or missing pairs. A correct late cut still misses the anticipation target.

At 20% nominal volume, timely death training raised correct participant calls at least 250 ms before death from 35/151 to 50/137 on series and 38/154 to 44/129 on maps. Wrong calls rose from 23 to 38 and 25 to 35. Only 3 and 2 timely death picks preceded first damage by that margin, versus 2 and 1 raw. Paired series bootstrap intervals for this difference span zero. Direct onset training delivered just one timely onset pick on each split.

Next start at the opening death before waiting for any return hit. Include rounds without a response, rebuild features through that clock only and compare opportunity ceilings before training. Offline spectator use only.

## Who will trade the opening death before the pair has fought?

worldopentradeonset16.py uses 1,749 development rounds with a unique preplant firearm opener at least one second after freeze and nine survivors. No return hit required. At the death tick score four live teammates plus null. A positive names the teammate who next kills the opener by firearm before plant within the horizon, with first recorded positive damage between them in either direction at least 250 ms after the opening death. Competing deaths, ties, late or missing damage evidence and no response remain in the denominator. Of 134 one-second trades, 58 qualify. Of 319 within five seconds, 210 qualify. Different cohort and target from the prior return-hit test.

Distance, HP, side and time baseline one-second log loss fell from 0.1690 to 0.1468 on held series and 0.1708 to 0.1481 on held maps with both aim angles, estimated sightline, smoke, flash and recent displacement. Rotating the cue bundle among the four living teammates gave 0.1689 and 0.1703. Aim alone gained 0.0192 and 0.0173 over baseline, estimated sight and impairment alone gained 0.0131 and 0.0135, displacement alone showed no clear gain. Five-second joint gains were 0.0169 and 0.0148 with paired series bootstrap intervals excluding zero. These ablations overlap.

At a 10% top-slot cutoff, five-second series calls hit 59/307 against 51.4 expected, maps 54/269 against 45.7. Too many false alarms for confident commentary. This measures a spectator prediction, neither actual perception nor round value. Next separate responder aim from opener aim, test angles changing before the kill and compare nested trade probabilities against matched direct round forecasts.

## Directional aim and the value of forecasting trades

worlddirectionvalue16.py reproduces all four prior full-cue losses on 1,749 development openings. With the same non-aim features, dropping the surviving responder's aim toward the opening killer increased one-second onset log loss by 0.00695 on series and 0.00702 on maps. Dropping the killer's aim toward that responder cost 0.00097 and 0.00057, both intervals spanning zero. Both directions may help at five seconds. Adding angles from 250 ms earlier gave no consistent benefit over current angles or a live teammate history swap. This measures demo alignment at the opening death, without evidence of intent or actual perception.

For responder-side round wins the direct model uses live team totals and mean and maximum actor features including both angle snapshots. Predict all qualifying next-death trades regardless of damage lead. Stack predicted trade probability using inner series folds on outer training data, or average fitted trade and no-trade winner branches with held-out predicted probabilities. Both exclude held series from training even across maps. Realized trades only supervise training.

One-second integration moved Brier from 0.190991 to 0.190809 on series and 0.192735 to 0.192691 on maps. All winner differences at both horizons include zero in 3,000 paired series bootstrap draws on fixed predictions. No reliable winner gain. Next split the residual branch into a repeat kill by the opener, other next deaths and no death, then test whether preserving competing outcomes changes that conclusion.

## Competing next kills after the opener

worldopeningbranches16.py retains 1,749 development openings. At one second the first subsequent preplant death produced 134 firearm trades, 89 firearm repeats by the opener, 173 other outcomes including tied deaths, and 1,353 rounds without a qualifying death. At five seconds counts were 319, 208, 530 and 692. A joint head predicts responder identity in either direction plus a residual. A conditional model trained only on residual rows splits other deaths from no preplant death. Event log losses use training-fold frequencies as reference.

Refitting after rotating aim, visibility, smoke, flash and motion cues across the four surviving responders preserves distance and HP and leaves the residual model intact. Correct assignment lowered one-second four-way event log loss by 0.0865 on held series and 0.0841 on maps. Five-second reductions were 0.0504 and 0.0491. Paired 95% series bootstrap intervals exclude zero on all four comparisons. This control measures alignment of cues with candidate features. It does not establish perception or causal impact.

For winner inference, average branch win estimates using predicted probabilities. Two branches isolate trade, three also separate repeat, four also distinguish other deaths. All share the same event forecasts and direct state. Five-second four-way Brier improved over direct by 0.000351 on series and 0.000268 on maps, with intervals spanning zero against both direct and binary. No reliable winner gain. Next split the 530 other deaths by which team loses a player and test expected surviving health, since other deaths can favor opposite sides.

## Forecasting next casualties and remaining health by side

worldopeninghp16.py revisits 1,749 development openings. Among the 530 other deaths, 238 affected only the opener's side, 290 only the responding side and two both at the same tick. Predict each survivor's chance of dying on the next death tick and fractional HP loss through five seconds before plant, including subsequent deaths. Cap positive recorded damage at starting health and set losses to full starting HP on death. Aggregate by side. These are expected counts and HP losses in units of 100 HP. The casualty scores need not sum to one.

Fit on opening state with per-player movement, flash, proximity, estimated sight, smoke and aim over live opponents. Use inner series folds for winner training features and outer training refits for held predictions. HP loss MSE fell from 0.6483 to 0.5009 on held series and from 0.6490 to 0.5027 on maps against training means. Adding projected HP to predicted casualties gave no consistent winner benefit.

Adding projected casualties to a direct model with extra team cue totals reduced winner Brier by 0.000542 on series and 0.000476 on maps. Both paired series intervals exclude zero, but the expanded direct baseline itself performed worse. Against the previous compact baseline, adding just the casualty forecasts moved Brier from 0.190991 to 0.190734 on series and 0.192735 to 0.192716 on maps. Both intervals include zero. No reliable improvement over the compact baseline. Next test regularized pooling of joint enemy threats against the compact model and a live teammate permutation. Spectator forecasts only.

## Is a second opponent already covering the target?

worldopeningpressure16.py scores the next preplant casualty within five seconds across 1,749 development openings. Only 119 of 15,741 survivors had at least two opposing sightlines clear of estimated walls and smoke. Only 79 had second incoming alignment at least 0.1 (about 37 degrees or closer). Ignoring obstructions gave 9,053 such observations, including incidental alignment. Neither measure establishes perception or coordinated intent.

Control for the strongest alignment and count of clear opponents. Add the second strongest alignment, then weight it by the sine of half the horizontal angle separating the two attackers around their target. Rotate incoming aim among living teammates at fixed positions and masks for a control. The clear maximum changed by more than 1e-6 on 799 observations. Unrestricted swaps preserve both top alignment scores and change their geometric assignment.

Adding the clear second attacker reduced mean casualty Brier by 0.000010 on held series and 0.000016 on maps. Adding separation or dropping the visibility requirement produced no clear advantage. All paired series intervals include zero. Nested projected casualty totals also failed to improve reliably over the compact round model. Original winner predictions reproduced the previous aggregate losses. Next measure staggered support over time, including a second teammate gaining sight after the first loses it. Use future sight as a supervised target only.

## Staggered support at the opening death

worldopenhandoff16.py follows all opposing directions in 1,749 development openings. Among 68,981 initially blocked ordered pairs, 841 gained an estimated wall- and smoke-clear line at a 125 ms sample through 500 ms, strictly before next death, plant or round end. Earlier competing outcomes stay in the denominator. For 2,505 candidates in 339 rounds exactly one teammate already covered the target. Of 74 gains there, 12 followed an earlier sampled loss by the original teammate, four coincided with that first loss and 58 preceded any loss. These counts refer to first transitions, allowing reacquisition. They do not establish perception, intent or continuous coverage.

Predict at the opening tick using speed, aim, proximity, flash, geometry and static strafe probes. Add obstacle-limited horizontal projections at 250 and 500 ms using the preceding 250 ms of movement. Future poses only define labels. Overall pair Brier fell from 0.00953 to 0.00890 on held series and 0.00966 to 0.00894 on maps. In the support subset it fell from 0.02416 to 0.02189 and 0.02420 to 0.02217. Paired series intervals exclude zero. Reversing or reassigning velocities to live teammates did not reproduce these gains.

At a 30% cutoff the support model hit 29/58 series calls (30.6 expected) and 30/68 map calls (36.6 expected). Only 12 hits per split had at least 250 ms of sampled lead. Too few strict handoffs to claim reliable prediction of that subset. Next feed nested new-line predictions into casualty and winner models against direct projections and an auxiliary-only control. Spectator analysis only.

## Do predicted sightlines help downstream?

worldhandoffvalue16.py fits a shared 12-unit encoder over all 40 directed live opponent pairs per opening. The direct network predicts the next preplant death slots within five seconds and the responding side winning. Auxiliary training adds a loss for blocked pairs gaining a clear line within 500 ms. The explicit network also gives each player the sum of predicted incoming openings, with gradients stopped through this score. Team pooling preserves expected line counts but discards within-team assignment for the winner head. All models use identical initializations across three seeds, 60 full-batch updates and the same geometry and motion probes. Joint fitting replaces separate stacking here. Future sight enters solely through training loss. Held series never contribute to fitting, including map refits.

Across 1,749 development rounds the explicit model lowered winner Brier from 0.191105 to 0.189129 on maps (paired series 95% interval for change −0.00368 to −0.00037) and from 0.190757 to 0.189899 on series (−0.00268 to +0.00085). Against auxiliary alone, both intervals cross zero. Next casualty Brier worsened by 0.000575 on series and 0.000478 on maps, with both intervals above zero. Sightline Brier was about 0.0081. Bootstrap draws resample fixed forecasts by series, with line loss normalized by the original mean eligible pairs per round.

Promising map result with a casualty cost, insufficient for promotion. Next reduce sightline loss weight and separate casualty gradients. Test whether concentrating projected lines on low-health targets adds information beyond team totals with a live teammate swap. Offline spectator research only.

## How strongly should sightline training shape shared features?

worldhandoffvalue16.py --weights reproduces the direct and explicit baselines on 1,749 development rounds. Scale the sightline gradient entering the shared encoder to 20% or zero while training its own head normally. Keep the same three seeds, initializations and 60 updates. The lighter explicit model reduced the casualty penalty versus direct from 0.000575 to 0.000306 on held series and 0.000478 to 0.000279 on maps. Both changes from full strength have paired intervals spanning zero. Blocking the gradient entirely brought casualty scores close to direct but lost the winner gain.

At 20% strength, feeding predictions into the winner model improved Brier over auxiliary-only by 0.000991 on series and 0.000446 on maps. Only the series interval excluded zero. Add a learned coefficient per side for incoming predicted openings multiplied by missing HP fraction. Winner Brier reached 0.189751 on series and 0.189424 on maps against direct 0.190757 and 0.191105. Only the map interval excluded zero against direct.

Rotating predicted openings among living teammates within the HP interaction preserved team totals and changed the weighted input in about 77% of held round-seed cases. Correct assignment beat rotation by 0.000233 and 0.000330, both inconclusive. No reliable HP-specific gain. Next isolate casualty features in a private encoder while keeping full sightline supervision for round prediction. Development spectator forecasts only.

## Separate casualty learning from sightline training

worldhandoffvalue16.py --private reruns every comparator with invalid opponent slots excluded from maxima and dead rows cleared. Earlier default and --weights runs retain their historical zero padding for reproducibility. That padding could override negative features. Compare within this new suite only.

Clone the initialized interaction encoder for casualty prediction. Verify gradient isolation in both directions at the first update. The private head may still consume detached sight forecasts. A parameter-count control averages two separately initialized encoders shared by all tasks. Same 1,749 development openings, three seeds and 60 updates. Private direct and auxiliary casualty scores matched exactly.

With explicit forecasts, private versus shared casualty Brier fell from 0.053936 to 0.053379 on held series and 0.054120 to 0.053467 on maps. Both paired series intervals exclude zero. This restores casualty performance near the direct baseline. Winner Brier moved from shared direct 0.190540 to 0.189298 on series and 0.190697 to 0.188833 on maps. Only the map interval excludes zero. Against private auxiliary-only, winner gains were 0.000790 on series and 0.000552 on maps, with uncertainty spanning zero on maps. No consistent winner advantage over shared explicit across splits.

Next repeat with disjoint initialization seeds and compare the explicit sightline input with a matched current-geometry count. Keep validation and independent confirmation closed. Spectator prediction only.

## Fresh initializations and the current sightline control

worldhandoffvalue16.py --replicate retains the private casualty encoder and corrected masking. Seeds 19–24 replace 16–18. Compare the expected number of newly clear incoming lines in 500 ms with the current clear count at the opening tick. The latter already enters the encoder, so this control tests direct access through the same scalar channel with identical auxiliary supervision. All fits reuse the same 1,749 development rounds. Seed differences measure initialization sensitivity only.

Every fresh seed improved winner Brier with predicted openings versus both current counts and auxiliary-only on both splits. Ensemble Brier was 0.188957 on held series and 0.188334 on maps. Gains over current counts were 0.000739 and 0.000511. Both paired series bootstrap intervals include zero. Against auxiliary-only the series interval excludes zero but the map interval crosses it. Against direct, five of six seeds improved on series and six on maps. Neither ensemble difference from direct cleared uncertainty. Seed columns report single-model winner differences, distinct from the ensemble comparison.

Explicit forecasts increased casualty Brier over direct by 0.000065 on series and 0.000060 on maps. Both intervals exclude zero. The private direct and auxiliary-only casualty predictions matched exactly. Next route predicted openings only to the winner head while retaining the direct casualty path, then test future crosshair alignment using projected positions. Spectator research only.

## Winner-only routing and projected alignment

worldhandoffvalue16.py --project retains the private casualty encoder and six seeds 19–24. Give only the winner head the expected count of incoming lines opening in the next 500 ms. Across all 1,749 development openings the ensemble reproduced the direct model's casualty probabilities and the explicit model's winner probabilities exactly on both splits. This is an architectural check. Winner Brier remains 0.188957 on series and 0.188334 on maps with changes from direct still uncertain. Casualty Brier returns to 0.053414 and 0.053540.

Add one learned coefficient per side on forecast mass weighted by the attacker's crosshair alignment to the opponent. Hold angles fixed, moving both player positions 250 ms with obstacle-clipped horizontal displacements from the preceding 250 ms. Compare current positions, reversed motion and live teammate velocities. Forward projection changed winner Brier by +0.000026 on series and +0.000035 on maps against current alignment. Neither interval excludes zero and projected aim failed to separate from the velocity controls.

Keep winner-only routing as a development comparator. Next test whether a newly clear line converts into actual opposing gun damage before the next death, distinguishing passive exposure from shots landing. Restrict inputs to the opening clock. Spectator analysis only.

## From a sampled opening to a directed hit

worldlinehit16.py follows 68,981 initially blocked opposing directions over 1,749 development rounds. Count the first positive firearm damage from source to target within one second after the opening death, through the next death tick and strictly before plant. Of 841 directions gaining a sampled clear line by 500 ms, 246 then recorded a first hit, four hit at that sample and 16 earlier. Another 216 recorded damage without a sampled opening. The shorter visibility window and 125 ms sampling can miss contact. This does not establish perception or penetration.

Compare direct logistic prediction with a model that forecasts an opening and weights conditional hit rates from both opening and no-opening branches. The strict target requires a sampled opening before first damage and assigns zero probability to the no-opening branch. Only training rows are partitioned by realized opening. All forecasts use opening-tick inputs. History adds each player's latest gun discharge, step message and gun damage dealt from the preceding half-second through the opening tick. These events do not establish anyone heard them.

With history, Brier for any directed hit fell from 0.005934 to 0.005845 on held series and from 0.005971 to 0.005872 on maps. Paired series intervals exclude zero for both and for the motion-only comparison. At one highest-ranked pair per round above a 10% cutoff, staged history predictions hit 147/502 series calls (140 expected) and 140/518 maps (143 expected). Only 59 and 56 hits respectively had half a second of lead. False alarms remain frequent and map hits fell from 142 despite more calls. No winner claim. Next compare equal alert volumes and a branch control with shuffled labels inside training rounds before testing winner transfer.

## Does correct sightline assignment buy more replay hits?

worldlinebudget16.py reproduces the history models' directed damage Brier on all 68,981 blocked pairs. Rank one pair per round and take the top 10%, 20% or 30% of rounds within each held fold. These exact budgets require offline batch ranking. The interval columns compare staged minus each row, using paired series resampling of fixed predictions. Hit and half-second intervals measure changes per round.

Shuffle opening labels only within rounds, moving 764 of 841 positives. A narrower rotation preserves shooter and whether the target was the opener, moving 583 positives. Both refit the gate and conditional branches using training rows only. A third control rotates predicted opening probabilities within the same narrow groups at inference, holding conditional models fixed.

Real assignments beat the full shuffle in Brier by 0.000088 on both splits. Against the narrower refit, the 0.000046 series and 0.000060 map gains had intervals spanning zero. Rotating predicted scores cost 0.000360 and 0.000426. Sensitivity to an inference mismatch alone does not demonstrate learning the correct target.

At 349 alerts per split the staged model hit 114 versus 112 direct on held series and 102 versus 108 on maps. Half-second hits were 39 versus 40 and 37 versus 38. No consistent replay selection gain. Next separate predicting whether a shooter lands any hit from choosing the victim conditional on that shooter, with a no-hit outcome and identical budgets. Development spectator use only.

## Is the error in the shooter or the target?

worldshootertarget16.py includes all live opposing pairs, including lines already clear at the opening kill. This changes the population from the blocked-only test. For each of 15,741 survivor observations predict the first unique opposing gun damage target through one second, next death inclusive and strictly before plant. There were 789 unique first targets and six tied first ticks assigned null. Multiple shooters can land hits in a round. This is a per-player forecast, not a race to the first hit overall.

A joint softmax over eligible targets plus null gives both shooter probability and target probabilities conditional on landing a hit. Replace one or both pieces with a logistic shooter model over feature maxima and a separately fitted conditional softmax trained only on unique-hit shooters. Keep identical held series exclusions, map refits and offline alert volumes. Check joint log loss equals shooter loss plus the active fraction times conditional target loss.

At 349 alerts the joint model named the correct pair 218 times on held series (212 expected) and 206 on maps (208 expected). Of 131 and 143 errors, 124 and 138 selected shooters without a unique qualifying hit. Only 32 and 27 correct picks had 500 ms lead. Across all 789 active shooters, separate target fitting got 698 right on each split versus 685 and 691 joint. It did not consistently improve overall log loss or replay picks. Replacing the shooter component with feature maxima worsened log loss on both splits with paired series intervals excluding zero.

Next preserve pair structure and test shooter readiness via recent discharge timing, incoming damage and movement deceleration against shuffled teammate histories. Keep focus on early hits and no-hit calibration. Development spectator analysis only.

## Shooter readiness at the opening death

worldshooterready16.py retains 15,741 shooter observations and the joint target-plus-null model. Match earlier snapshots by round row, tick and killer, checking both players' opening HP. For nine survivors with incomplete history, zero the new motion block and flag missingness. Compare movement over consecutive 125 ms windows and crouch change, active ammo clipped at 30 with a nonpositive flag, reload and scope, plus discharge counts and incoming gun damage in lag bins 0–4, 5–12 and 13–31 ticks. Movement is a braking proxy. Ammo can reflect the weapon held.

Joint log loss fell from 0.13636 to 0.13243 on held series and 0.13747 to 0.13326 on maps. Equipment alone gained 0.00352 on each, and discharge timing alone gained 0.00097 and 0.00113. Paired series intervals exclude zero. Neither incoming damage nor motion alone improved loss. Rotating the complete added block to another living teammate erased the gains.

At 349 offline calls, full versus baseline hits were 212 versus 218 on series and 207 versus 206 on maps, including 30 versus 32 and 29 versus 27 half a second early. Better probability scores did not reliably improve selection. Next separate ammo from reload and scope, test active weapon proxies and measure whether shooter readiness adds winner value beyond team equipment. Development spectator forecasts only.

## Which active equipment cues matter?

worldshootergear16.py reproduces baseline and gear joint first-target log loss across 15,741 shooter observations in 1,749 development rounds. Ammo clipped at 30 plus a nonpositive flag recovered 96% of the full equipment gain on held series and 93% on maps. Ammo alone reduced loss by 0.00336 and 0.00328. Reload alone helped by only 0.000024 and 0.000019. Scope alone was inconclusive. Rotating the full block among living teammates eliminated the clear benefit. There were 3,243 nonpositive readings, 113 reloads and 652 scoped observations. The active ammo field can reflect the item held, missing values or the opening shot. It cannot establish that a firearm is empty.

The responding-side winner model controls for time, side and live team totals of HP, armor, equipment value, flash duration and per-player maximum proximity, aim, visibility and clear aim. Each survivor contributes once. Ammo totals moved Brier from 0.189823 to 0.188761 on series and 0.192972 to 0.192676 on maps. Both paired intervals include zero. Adding all equipment cues weighted by each shooter's best clear alignment worsened Brier against the same unweighted totals by 0.000412 and 0.000316. No reliable winner improvement.

Next compare earlier ammo readings with tick zero and isolate stable positive readings from changes in held item using available development weapon records. Keep opening inputs causal and avoid equating ammo with perception or intent.

## Is magazine count mostly identifying the held item?

worldammoidentity16.py aligns 1,749 unique opening kills to the four development camelliacue shards using round row, tick and killer. Exclude duplicate keys in the source and require every opener to match uniquely. Opening HP and ammo matched across all slots. Only 17 of 3,243 nonpositive readings had a recognized firearm. Blank weapon codes combine other items and missing or unrecognized names. They cannot identify an empty gun.

On 15,741 player observations the firearm identity, reload and scope model reduced first-target log loss by 0.00419 on series and 0.00414 on maps. Adding current ammo improved it by just 0.00009 and 0.00013, both intervals spanning zero. Among 12,087 players with matching recognized guns, positive ammo and no reload at both endpoints, no clear additional benefit appeared. Of these, 9,755 had unchanged ammo. These are evaluation subsets of full-cohort fits. Endpoint agreement cannot rule out a switch between samples.

With current weapon controls, ammo sampled 250 ms earlier outperformed current ammo by 0.00041 and 0.00042. Both paired series intervals exclude zero. This is a lagged feature at the same opening forecast, not an earlier forecast. The timing effect may capture readiness or a recent switch. Next separate prior weapon identity, observed switches and discharge history from lagged count, testing the gain against current weapon controls. Development spectator forecasts only.

## What explains the lagged ammo gain?

worldammotiming16.py keeps the opening clock fixed. Current and past use weapon code, reload, scope and ammo at the opening and 250 ms earlier respectively. Lag substitutes earlier ammo alone. Switch indicators distinguish recognized firearm changes from either direction of crossing the blank-code boundary. History also supplies earlier weapon and flags. Fire adds distinct discharge counts at tick zero, 1–15 and 16–31 ticks earlier to existing recency features. Target total is summed conditional target log loss across unique-hit shooters. Divide by active count only for nonempty cohorts.

Of 789 unique first hits, 787 came from the 12,087 survivor observations with matching recognized firearm codes, positive ammo and no reload at both endpoints. Among those, 2,329 of 2,332 decreases matched the distinct discharge ticks since the earlier sample. No qualifying unique hit occurred among 296 blank-to-gun or 220 gun-to-blank observations. Blank conflates unrecognized, missing and non-firearm items. Only 12 switched between recognized guns. Do not use this pattern as a hard exclusion.

The earlier-ammo advantage over current ammo largely disappears on the stable subset. With both weapon states, switch indicators and shot counts, substituting earlier for current ammo changed log loss by +0.000001 on held series and +0.000004 on maps. Including both readings still gained about 0.00004. The combined history and firing controls improved on current gear by 0.00079 and 0.00082, both paired intervals below zero. The incremental discharge count effect alone remains uncertain.

Next test a soft readiness gate using both endpoints and compare against an additive model at fixed alert counts, including missed hits outside the stable group. Development only. No inference about actual perception or causality.

## Should readiness scale predicted hit probabilities?

worldammogate16.py reproduces the full two-snapshot history baseline. Add one stable-weapon indicator to every target logit or jointly learn two sigmoid multipliers, one per readiness state, on total hit probability. The latter passes remaining mass to null. Conditional shares are preserved within a fit, but jointly refitting the edge coefficients can change them between models. All 15,741 shooter observations remain eligible. Gate logits have weak intercept regularization, whereas the additive coefficient has ordinary feature regularization.

Against the additive model the gate lowered joint log loss by 0.00179 on held series and 0.00148 on maps. Both paired series intervals exclude zero. Conditional target loss improved, while shooter activation Brier worsened slightly on both. Outside the stable group the gate expected 2.23 and 2.97 hits against two observed, versus 4.05 and 5.00 additive. No variant selected either exception correctly at any tested budget.

At 349 offline alerts the gate hit 214 versus 222 additive on series and 206 versus 216 on maps. It expected only about 195 correct calls in each split. Half-second hits were 34 versus 35 and 31 versus 31. Keep the additive ranking for comparison. Next test a single global multiplier and matched regularization to distinguish general probability scaling from player readiness, then isolate conditional target gains. Development spectator forecasts only.

## Does the gate need readiness information?

worldammoscale16.py compares two state logits with a common logit constrained to their mean. Both use the same history and retain the original penalty, equivalent to 0.01 times squared mean plus squared half-difference. A signed additive control scaled by ten matches this contrast penalty. A second gate initialization reproduced log loss within 0.000000003. These are joint refits, so a shared multiplier can change the learned edge scores.

Shared scaling improved log loss over ordinary additive readiness by 0.00188 on held series and 0.00151 on maps. State-specific scaling was slightly worse than shared by 0.000089 and 0.000035, with paired series intervals spanning zero. Weakening the additive penalty did not recover the gain. Evidence favors a general scaling effect over an additional readiness distinction in the gate.

At 349 offline calls the shared model hit 211 and 207 versus 222 and 216 additive. Combining additive hit probabilities with state-gated conditional targets improved joint log loss by 0.000708 and 0.000574 and hit 223 and 218. Holding the original shooter calls fixed changed zero target picks. The tiny hit gains came from reranking. Next evaluate shooter-level timing windows and no-hit calibration before choosing replay moments, with one call per round and series uncertainty. Development spectator analysis only.

## Does timing supervision improve warning?

worldammowindow16.py predicts first opposing gun damage per survivor before plant, through the next death or one second. Split the first target into 1–15 versus 16–64 ticks or 1–31 versus 32–64. Null includes absent and tied first targets. Compare the additive baseline, merged probabilities across both windows, a timely-only target and competing windows ranked on timely mass. Expected counts refer to any correct pair for base and merged, timely correct pairs otherwise. Calibration bin −1 covers all rows. Ascending cut points are .01, .05, .10, .25, .50, .75, .90, .95, .99.

The 500 ms competing model expected 344 and 360 timely shooters versus 341 observed across 15,741 development survivor observations. Null Brier improved slightly from 0.03320 to 0.03305 on held series and 0.03343 to 0.03336 on maps. Overall counts hid overconfidence after selection. At 349 offline calls it expected 70 and 73 timely pairs but got 35 and 39, against baseline 35 and 31. Both paired series intervals for changes in timely hits per round include zero. Wrong pairs rose from 127 to 236 and 133 to 234. At 250 ms the same policy lost four and eleven timely hits.

Keep baseline selection. Next test cross-fitted calibration at the selected pair level. Development spectator use only.

## Calibrating selected half-second replay alerts

worldpaircal16.py holds the competing model's top pair per round fixed. For every outer fold exclude all test series, then make inner three-fold series predictions and select the top pair on each training round. Fit an intercept shift, a ridge logistic recalibration of log odds and a constant rate on those inner picks. Apply each to the identical highest-ranked outer picks. No alert cutoff or recalibrator is fitted on held outcomes.

At 349 calls logistic recalibration reduced expected timely hits from 70.2 to 47.3 against 35 on series and from 73.4 to 47.9 against 39 on maps. Selected Brier fell from 0.1060 to 0.0924 and 0.1179 to 0.1020. Both paired series intervals exclude zero versus raw. The series confidence gap remains positive. A constant training rate scored slightly better at this volume (0.0920 and 0.1016), although it underpredicted both hit counts. Across all 1,749 top pairs the fitted curve beat the constant in point estimates on both splits.

Confidence correction leaves alert quality unchanged. Next test whether close runner-up scores and near-term competing hit probability explain selection errors beyond the top probability, comparing against the fitted curve and constant. Development spectator forecasts only.

## Competing forecasts and replay selection

worldpairrival16.py retains one predicted shooter and target per round. The nested calibration model adds two ratios to the top timely score, one for the same shooter's next-best target and one for the highest-scoring different shooter. Separately add the selected shooter's predicted early probability on the chosen victim and on other victims. Other shooters can also hit. Their scores are ranking alternatives, not mutually exclusive probabilities. Every training feature comes from inner series predictions excluding all outer held series.

On fixed 20% picks the combined model changed Brier by −0.000103 on series and +0.000112 on maps. Neither cleared uncertainty. Reranking the same 1,749 development rounds at 349 calls per split changed 48 series and 36 map selections. Correct half-second calls rose from 35 to 42 and 39 to 41. Only the series interval excluded zero. At 10% coverage the changes were zero and −1, at 30% just +2 and +1. This is weak evidence for changing the ranking, with 307 and 308 misses at 20%. No live commentary recommendation.

Next test a less restrictive spectator target at the same opening clock, forecasting a damaging encounter between two players regardless of direction. Score both policies against that common target and separate camera usefulness from naming the shooter. Development only.

## Choose the encounter before naming a shooter

worldencounter16.py collapses 40 opposing directions to 20 unordered live pairs per opening. Use the earlier post-opening firearm hit in either direction through one second or next death, strictly before plant. Three reciprocal same-tick hits count once. There were 702 pairs with damage, 568 uniquely first in their rounds. This clock need not mark a fresh fight. Pair selection does not establish visibility on camera.

Compare the maximum and sum of competing timely shooter scores against logistic models of pair damage using symmetric feature minima and maxima. Sums are ranking scores only. Every policy scores against the same pair outcome. The pair_expected column uses the timely pair model on each policy's chosen rounds and pairs.

At 349 offline alerts the half-second pair model improved timely hits from 44 to 56 on series and 45 to 58 on maps. Uniquely first timely pairs rose from 30 to 42 and 30 to 44. The paired series interval for overall timely gain touches zero on series and excludes zero on maps. At 10% coverage gains were zero and three. At 30% they were twelve and seven with both intervals spanning zero. The pair model expected 95 and 99 timely hits at 20%, well above observed. Selecting any-time encounters found 264 and 258 pairs but only 35 half a second early on each split.

Next distinguish a genuinely new encounter from a continuing exchange by filtering prior pair damage using only the opening clock, then retest equal coverage. Development spectator use only.

## First damage between surviving opponents

worldfreshduel16.py marks prior firearm damage in either direction during the round through the opening tick. Of 1,749 openings, 463 contained at least one such live pair. Of 702 subsequent pair hits, 139 repeated pair damage, including 118 with prior damage in the preceding second. First damage can follow missed shots or earlier sight. The next-event clock still includes all pairs.

At 349 offline alerts per split, excluding previously damaged pairs before ranking raised first-damage hits with at least half a second of warning from 51 to 59 on held series and 55 to 60 on maps. The original totals of 56 and 58 included five and three repeats. Both paired series bootstrap intervals for the first-damage gain exclude zero at this volume. Refitting only on fresh pairs scored 57 and 54. At a quarter second the filter raised 117 to 134 and 127 to 140. Filtering reallocates the alert budget to eligible pairs by construction. This measures selection for a narrower target.

The half-second filter predicted 90 and 95 hits, missed any pair damage on 179 and 186 calls and warned too late on another 111 and 103. Only 47 and 46 identified the uniquely next pair in time. Next separate continuous sight from reacquisition after a gap using pre-opening visibility estimates. Development spectator analysis only.

## Does the order of sight and aim help?

worldsightgap16.py samples directed geometry with estimated smoke and aim at −32, −16, −8, −1 and 0 ticks. Compare true order with one seeded within-round permutation of the four prior frames and a simpler time average. The current frame stays fixed. Twenty of 34,980 pair histories were incomplete. Their extra features were zeroed and they contribute to no sight state. All remain in scoring.

Among pairs without previous firearm damage, only nine had a sampled clear, blocked, then clear line in a single direction. Six had subsequent damage, all under half a second. Of 82 with at least one direction clear at all samples, 36 had damage and 12 had half a second of warning. States can overlap across directions. These samples cannot demonstrate actual perception, deliberate re-peeking or uninterrupted visibility.

At 349 alerts ordered history scored 56 and 57 half-second warnings against 59 and 60 for the prior filter on series and maps. Both paired series intervals include zero. Shuffling scored 53 and 57, averaging 57 and 57. Ordered history expected 91 and 96 successes. At a quarter second ordered history scored 134 and 142 versus 134 and 140. Retain the simpler filter. Next test how long a second live teammate has covered the same target against a proximity control. Development spectator analysis only.

## Does sustained teammate coverage predict the pair?

worldcoverage16.py measures a living teammate's clear geometric line through estimated smoke to the opposing member of a candidate pair. Track each helper separately across ticks −32, −16, −8, −1 and 0. Sum consecutive sampled intervals ending now before pooling across helpers and both teams. Incomplete histories receive zero duration and a missingness flag. The short group includes current coverage without confirmed duration. Geometry does not establish player awareness or ability to fire.

Among pairs without prior firearm damage, 72 of 1,747 with at least 16 ticks of sampled coverage took pair damage within the forecast window (4.1%), compared with 36 of 1,121 with shorter or unconfirmed coverage (3.2%) and 455 of 31,508 without current helper coverage (1.4%). These are unadjusted associations across overlapping pairs.

Control for helper count, proximity to both players and current coverage. At 349 half-second alerts, duration scored 55 versus 56 on series and 59 versus 58 on maps. Rotating the duration target to another living opponent scored 56 and 57. All 12 paired series intervals for duration versus current coverage included zero. Duration expected 91 and 95 successes. Keep the earlier filter (59 and 60), which already includes a count of clear lines. Next test whether support predicts a teammate's follow-up hit after initial damage rather than the first pair hit. Use the first damage tick as the new forecast clock. Development spectator use only.

## Which attacking teammate hits the injured player next?

worldassistclock16.py starts at a preplant firearm injury with no opposing firearm damage to this victim in the preceding second. Require a unique injury, both participants alive one tick earlier, victim alive at impact and another living attacker-side teammate. Repeated episodes are possible. Of 10,570 development cases, 984 had a unique first different teammate hit the same victim within one second, before plant and through round end at most. One tied first follow-up joins the residual. Intervening shots by the original attacker are allowed.

Predict the helper slot or residual from distances, health, candidate count and recent discharges through impact. Add the helper's estimated clear line one tick before impact, then two-way line and aim with smoke and flash controls. Rotate this geometry among eligible teammates for a control, retaining singleton assignments. No future survival filters.

Joint log loss fell from 0.3176 to 0.2727 on series and 0.3178 to 0.2724 on maps. Both paired series bootstrap intervals exclude zero. Swapped geometry scored 0.3172 and 0.3175. At 1,057 offline calls per split the baseline named 273 and 269 correctly, clear line 399 and 402, full geometry 427 and 436, swapped 267 and 267. Full expected 443 and 439. Wrong helper accounted for 44 and 40 calls and residual for 586 and 581. Only 74 and 78 correct calls led by half a second against 71 and 76 for baseline.

This supports identifying rapid follow-ups in spectator review. It cannot distinguish reacting to injury from already firing or establish a round advantage. Next separate helpers already firing from new discharges and target late follow-ups directly. Development only.

## Late helper damage versus late discharge

worldassistlate16.py retains all 10,570 injury forecasts. Of 984 unique follow-ups, 314 helpers fired during ticks −31 through impact. The remaining 670 had a recorded shot after impact by their hit tick. Of those, 298 hit at least 32 ticks later and 201 also waited at least 32 ticks before their first recorded discharge. Discharges can be directed elsewhere. Future firing times are used only for evaluation.

Compare the original ranking with a direct forecast of a late first helper hit, and a joint forecast with separate early and late slots per helper. An earlier helper hit precludes late success. Distance and rotated geometry controls use direct late labels. Rank expected counts refer to each training target, including all times for the original ranking. Direct expected counts predict late hits on each selection. Paired series intervals compare timely successes per injury with the original ranking.

At 1,057 calls, half-second successes rose from 74 to 81 on series and 78 to 79 on maps with joint timing. Both intervals include zero. Joint expected 88 and 87. Of its successes, 47 and 46 were previously quiet helpers whose first subsequent discharge was also at least half a second away, up from 26 and 29. Distance alone found 49 and 46, so this shift does not demonstrate learned reactions. At a quarter second the original ranking found 182 and 192 versus 147 and 144 for distance trained on late hits.

Next test whether pre-impact movement toward an angle predicts delayed firing beyond proximity, with reversed motion and live teammate controls. Development spectator use only.

## Projecting a helper's path at injury

worldassistmove16.py projects horizontal displacement from −16 through impact, capped at 250 units per second. A blocked eye or chest path stops the projection. Check static head or torso lines to the stationary injured opponent after 16, 32 and 64 ticks. Seven of 32,128 candidate histories lacked a live prior pose and received zero velocity. Probes ignore future smoke, moving obstacles and legal movement constraints. No future pose enters the forecast.

Speed adds impact geometry, smoke, history availability and scalar speed to the previous direct late-hit model. Corner adds left and right probes at 200 units per second. Motion, reverse and peer each add a path to corner, using actual, reversed or cyclically reassigned live helper velocity (singleton unchanged). An exploratory second run replaces sideways probes with mean access in eight fixed compass directions. Intervals compare each model to direct using paired series resampling.

At 1,057 calls the half-second direct baseline reproduced 78 successes on both series and maps. Speed scored 83 and 82, corner 109 and 105, motion 113 and 107. Both motion intervals exclude zero against direct. But reverse scored 118 and 111 and peer 119 and 111. Eight fixed directions alone on top of speed reached 109 and 103. Adding motion to those gave 104 and 99. Nearby access appears useful, with no convincing evidence for the specific movement direction.

Motion predicted 137 and 136 successes. It named the right helper too late 201 and 192 times, named another helper 72 and 66 times and had no unique follow-up 671 and 692 times. Only 63 and 61 successes also involved a previously quiet helper whose first recorded shot came at least half a second later. Next test helper versus target movement by probing both ends separately and jointly. Development spectator review only.

## Movement at both ends of a follow-up sightline

worldassistboth16.py independently stops each projected path at static obstacles. Direct here is the previous corner model plus target speed and history availability. Previous reproduces all twelve earlier motion ranking counts. Helper and target move one endpoint each. Both moves them simultaneously. Separate includes both single-end projections, combined adds the simultaneous projection. Peer replaces the helper stride with a living eligible teammate's stride when possible. Slow target halves the projected target stride as a sensitivity check.

At +32 ticks 969 blocked edges were geometrically open under both paths, versus 709 with only helper movement and 532 with only target movement. At 1,057 alerts simultaneous motion found 115 and 113 correct half-second warnings on series and maps versus 110 and 102 for direct. Both paired series intervals include zero. Peer reached 113 on each. Doubling alert volume gave 193 and 188 versus 196 and 191 for direct. Simultaneous motion expected 141 successes per split. It picked the correct helper too late 201 and 200 times, another helper 67 and 65 times and no unique follow-up occurred 674 and 679 times. These are spectator projections with no evidence of coordinated intent.

Next test whether a predicted helper hit adds round winner information beyond identical geometry and auxiliary-only training, using training-only predictions for stacking. Development only.

## Does forecasting the attacking helper improve the round forecast?

worldassistvalue16.py predicts the original shooter's side winning at each of 10,570 injuries. Pool maxima and means of the combined path features alongside side, time, living counts and live health, armor, equipment and flash totals. Fit per injury, average three matched seeds and weight each of 1,784 rounds equally for Brier scoring. The injury_delta column instead weights each injury equally. Bootstrap whole series.

The direct and auxiliary models receive no predicted transitions. Auxiliary training uses early, late or no unique helper as a second task with weight 0.25. Stack adds the frozen helper model's event probability, top player probability and probability-weighted helper health. Combined also uses the auxiliary loss. Each outer fold excludes entire test series. Three inner series folds supply predictions for winner training within the outer training partition. Winner model scaling uses training rows only. A held map may occur in inner predictions only if it is present in the outer training partition, which the map split excludes.

On held series, direct, auxiliary, stack and combined scored 0.157671, 0.157833, 0.157462 and 0.157687. On held maps they scored 0.160500, 0.160588, 0.160205 and 0.160220. Stack minus direct had paired 95% intervals of [−0.000450, +0.000035] and [−0.000570, −0.000004]. Stack versus auxiliary includes zero on both splits. The small improvement is exploratory and does not identify a causal effect. Next distinguish lethal follow-ups from nonlethal damage and test whether that separation adds value. Development spectator use only.

## Conditional lethality at the first follow-up

worldassistlethal16.py retains the 10,570 injuries. Of 984 unique helper follow-ups, 411 match a firearm death of that victim attributed to that helper on the hit tick. Three other same-tick deaths lack this match and count as hits without a credited kill. Later kills do not qualify. No future event enters the winner inputs.

Within each training partition fit conditional lethality only on the observed helper of successful follow-ups. Predict for every candidate, multiply by the frozen helper probability and sum. Compare using only the victim's impact HP for conditional lethality versus the full helper features. Both share the full helper predictor. All winner models reserve the same fourth forecast column, zeroed for the hit-only model. Direct and auxiliary retain zero forecast inputs. Auxiliary targets are no unique hit, hit without a credited kill and credited kill. Winner scores and rates weight rounds equally. Kill Brier weights injuries equally.

Full lethality gave winner Brier 0.157113 on series and 0.160182 on maps, versus 0.157193 and 0.160121 for hit alone. Both differences include zero in paired series intervals. HP alone gave 0.157114 and 0.160139. Full lethality predicted 412 and 401 kills and failed to improve kill Brier over the HP variant on either split. Direct scored 0.157155 and 0.160356. The extra input dimension changes initialization even when zeroed. The series baseline shifted more than the incremental effect, so compare within runs only.

Next fix the direct forecast and test predicted trade exposure after the helper hit as a residual correction across seeds. Development spectator analysis only.

## Return kills after a lethal follow-up

worldassistreturn16.py stays at the original injury clock. Of 411 credited helper kills, a different teammate of the victim killed the helper 82 times within five seconds and 22 within one second. No simultaneous return kills occurred. Allow intervening deaths, all kill methods and a subsequent plant through round end. Short rounds remain in the denominator. This sequence does not require the first shooter to die.

Estimate the first helper's identity, lethality conditional on the victim's HP and return risk conditional on the helper making the kill. Multiply per helper and sum. At injury, measure the helper's health and exposure to other living opponents through distance, estimated smoke and flash filtered sight and aim. The direct winner includes pooled threat features. Freeze its logit for each of three seeds. With three inner series folds, train ridge logistic corrections on held-out logits and predicted kill probability alone or alongside predicted return probability. Outer series and map refits exclude test series throughout. Score each round equally.

Across 10,570 injuries the model expected 90.6 return sequences on held series and 88.1 on maps. Direct winner Brier was 0.157441 and 0.160287. Adding return risk to the kill correction worsened Brier by 0.0000065 and 0.0000030. All six individual seed comparisons pointed the same way and every paired series interval included zero. Keep the frozen direct model. Next move the forecast to the kill itself and measure who can trade immediately across a broader sample. Development spectator analysis only.

## Name the live trade responder at the kill tick

worldreturnangle16.py starts with 9,524 development preplant firearm deaths. Keep 8,693 unique death ticks with the killer alive, victim dead and at least one living responder. No minimum remaining time. Count a living candidate killing the killer by any means within one or five seconds, allowing intervening deaths and plant through round end. One delayed kill credited to an already dead player remains a no-responder case. There were 703 and 2,157 qualifying returns respectively.

Compare distance, health, equipment, ammo, reload, discharge recency, speed and estimated two-way sight with smoke and flash controls against added clear-line aim, live teammate aim rotation, sideways corner probes and projections of responder, killer and both moving. Static projected lines omit future smoke. At one second, aim improved joint player-or-none log loss over base by 0.0050 on both splits. Rotating aim erased that improvement. Projected paths improved over corner by 0.0074 on held series and 0.0073 on maps. All four path versus corner paired series intervals across horizons exclude zero. Additional probes could capture geometry irrespective of direction.

At 870 offline calls per split, paths raised one-second correct identities from 317 to 342 and 318 to 337 versus corner. Only 113 and 115 were at least half a second early. At five seconds paths named 433 and 436 correctly, including 245 and 247 half a second early. They expected 532 and 529, picked another player 110 and 103 times and found no qualifying return on 327 and 331 calls. Next reverse and swap motion against equal probe counts and test calibration inside training series. Development spectator use only.

## Whose motion matters, and how confident should the replay call be?

worldreturncal16.py repeats all 12 original path selections by split, horizon and volume. Reverse responder or killer velocity separately, or substitute another living responder's stride when available. Retain original speed, aim, corner probes and the number of projections. At least one feature changed on 2,496, 1,721 and 2,042 of 8,693 kill clocks respectively. The peer control changes direction and magnitude. Relative to the original model it worsened joint identity-or-none log loss by 0.00669 and 0.00694 at one second and 0.00484 and 0.00494 at five seconds on held series and maps. All four paired series intervals exclude zero. Reversals were less conclusive. The data support keeping player-specific movement but give weaker evidence for direction alone.

Fit logistic calibration on log odds or on separate log probability and log complement (beta) using three inner series folds within each outer training set. Target whether the highest-scoring living responder is correct, including no trade as a miss. Keep original rankings and selections. Brier is for this binary outcome over all kill clocks. Joint log loss columns always describe the underlying uncalibrated distribution.

At five seconds beta calibration lowered Brier from 0.11929 to 0.11795 on series and 0.11992 to 0.11850 on maps. At 870 calls, expected successes fell from 532 to 466 and 529 to 460 versus 433 and 436 observed. At one second the same correction reduced 378 to 362 and 370 to 349 against 342 and 337 observed. Overconfidence remains. Next evaluate fixed probability thresholds with a minimum lead and track false calls per round. Development spectator review only.

## First trade alert per eligible round

worldreturnalert16.py sorts 8,693 kill clocks in 1,779 eligible rounds and accepts only the earliest crossing per round at each fixed cutoff from 20% to 70%. Fit the projected path model for a named five-second trade or for a named trade 32–320 ticks later. Use raw confidence or beta calibration from three inner series folds. The latter estimates correctness per kill clock. Recheck reliability after selecting the first alert. False calls mean a different player or no return. Correct calls under 32 ticks are late. Rates use all eligible rounds with series bootstrap intervals.

At 60% calibrated five-second confidence the model predicted 126 correct on series and 95 on maps, observing 132 of 195 and 94 of 147. Only 53 and 38 led by half a second. Per 100 eligible rounds that gives 2.98 and 2.14 timely calls, 3.54 and 2.98 false calls and 4.44 and 3.15 late calls. At 70% only 21 and 14 calls remained. Of those 20 and 13 were correct but only six and four were timely. These small overlapping samples cannot establish reliability.

Training directly on half-second lead produced no calibrated calls at 50% or above. At 30% it yielded 226 and 230 timely calls but 392 and 397 false calls. Next test replay retrieval by grouping consecutive trades and measuring how often a single clip captures the exchange. Development spectator use only.

## Group overlapping trade replay windows

worldreturnclip16.py evaluates offline timestamps only. There are 1,922 distinct return deaths for 2,157 positive triggers. A killer can kill several players before being traded. A chain requires a return that itself qualifies as a forecast trigger and is traded again. Match the middle death by round, tick, killer and victim. Count 475 unique linked pairs of return deaths. Intervening kills are allowed. Deduplicate each return by round, tick and dead player. Credit a chain only if one window includes all three deaths. Ground truth links enter scoring only.

At a 40% calibrated threshold take one second before each alert through five seconds after, clipped to round boundaries. Merging overlaps reduced 997 windows to 799 on held series and 1,006 to 813 on maps. Review time fell from 92.6 to 79.0 minutes and 93.2 to 79.9. All 769 and 767 distinct captured returns remained. Complete chains rose from 184 to 190 and 177 to 181. Of merged windows, 255 and 260 lacked a complete exchange. Taking only the first alert per round gave slightly more returns per minute but captured 102 and 101 fewer returns. Centering the six seconds on the trigger lost 14 and 11 returns versus merging forward windows.

This tests timing and duplication, not camera visibility or narration quality. For finished demos the event log can locate trades directly. Next compare event-based cuts at fixed review time and use predicted probabilities to rank unexpected outcomes for review. Development spectator use only.

## Trade replay retrieval with a fixed review budget

worldreturnbudget16.py pools one or two seconds per eligible round inside each held fold. Merge overlaps, charge incremental duration and skip candidates that exceed the remaining budget. Review time excludes transitions between clips. Forecast ranks all triggers by any-return probability. Random uses the same pool with one fixed seed. Both use one second before through five after the death. All other policies use logged outcomes and keep the last qualifying trigger per distinct return. Logged retains fixed windows, aligned ends one second after the return, both use random order. Surprise prioritizes lower held-out probabilities of the actual responder. Likely reverses that order. Short prioritizes fast trades. Chain first prioritizes linked exchanges by increasing window length and extends through one second after the second return, then fills with single trades. All windows respect round boundaries. Minus one for linked_selected denotes unrestricted trigger pools.

At 1,779 seconds, forecast found 342 and 344 returns in the series and map partitions versus 153 and 154 for random. Aligned logged trades found 590 and 588. Surprise yielded 485 and 482 with 102 and 94 complete chains versus 104 and 104 for aligned. Clip lengths differ, so this measures retrieval efficiency only. Short yielded the most returns (782 and 781) but just 85 and 87 chains. Chain first retained 745 and 742 returns and captured 408 and 403 of 475 chains. At 3,558 seconds it captured 475 and 473. These are retrospective timeline results using known deaths. No camera or human interest labels were evaluated.

Next test forecasting whether a trade will itself be traded, before either return is known, with matched direct and staged sequence probabilities. Development spectator review only.

## Name both trade responders before the first return

worldreturnchain16.py retains all 8,693 initial kill clocks. Use the event log for both returns, with at most five seconds per link. Each responder must be living at the initial clock. Allow intervening kills, nongun returns and plants. The second responder must be a teammate of the original killer and kill the first responder strictly later. Of 8,309 clocks with possible pairs, 551 had chains, representing 486 distinct first return deaths. Multiple initial kills can share a sequence. Score per trigger, bootstrap by series.

Direct scores up to 16 ordered pairs plus no chain. Staged multiplies the projected first responder distribution by a conditional second identity distribution trained on the observed first responder in training series only. At inference evaluate every candidate using only initial poses and cues. Swap rotates the second responder's distance, sight and aim among eligible teammates while retaining health and equipment.

Staging reduced joint log loss from 0.303753 to 0.300208 on series and 0.301992 to 0.299563 on maps. Paired 95% intervals for the change were [−0.005739, −0.001411] and [−0.004528, −0.000460]. Binary chain Brier moved from 0.055612 to 0.055472 and 0.055250 to 0.055541. The improvement concerns identity more than occurrence.

At 870 offline calls direct named both correctly 89 and 91 times. Staged scored 98 and 95, including 68 and 64 with half a second before the first return. Swap scored 26 and 33. Staged expected 144 and 146 successes and saw no chain on 691 and 688 calls. At 5% coverage staging lost two and tied. Next separate occurrence calibration from conditional pair selection, then test incremental round value. Development spectator analysis only.

## Separate chain occurrence from responder identity

worldchainparts16.py reproduces earlier direct, staged and swapped joint losses and top-decile counts. For each trigger, split joint log loss into binary occurrence loss plus, only on chains, conditional pair loss. Sum pair probabilities by first responder and factor the second identity conditional on the first for scoring. The true first responder never enters inference. All 8,693 triggers contribute to occurrence, including structurally impossible chains. Identity uses 551 positives (486 distinct first returns), of which 549 allowed multiple candidate pairs. Bootstrap by series.

Staged minus direct conditional pair loss was −0.02896 on series and −0.03414 on maps. Both intervals exclude zero even after excluding singleton choices. Staging ranked both identities first 262 versus 257 times on series and 260 versus 258 on maps. Swapping second-responder geometry dropped that to 107 and 111. Occurrence log loss changed by −0.00171 and −0.00026, with the map interval spanning zero. On maps, conditional identity contributes 0.00216 of the 0.00243 joint gain.

Combining direct occurrence with staged identities reduced expected correct pairs at 870 calls from 144 to 131 on series and 146 to 130 on maps, with 97 and 95 observed. Fixed temperature 1.25 on staged conditional identities preserved within-trigger rankings but worsened conditional loss versus unscaled staging. Keep staged probabilities for the next test. Check incremental round-winner value over the first return alone using held-series inner predictions. Development spectator analysis only.

## Does the second return forecast change round value?

worldchainwin16.py scores the victim side's chance to win at 8,693 initial death clocks. All winner heads share side, elapsed time, team totals and pooled candidate and pair features. Reserve the same two columns for predicted first return and predicted two-return probability. Fill unused columns with zeros. The auxiliary loss predicts no trade, one trade or a chain with weight 0.25. Use three matched initializations. Neither observed identity nor delay enters the winner. Refit both transition heads in three inner series folds for training each outer winner. Verify chain probability never exceeds first return probability and reproduces previous outer Brier. Weight each round equally for winner scoring and bootstrap series. Subgroups retain their original round weights.

Adding the second probability to the first moved Brier from 0.133234 to 0.133200 on series and 0.136867 to 0.136857 on maps. Both paired intervals cover zero. Even on the 3,158 triggers one player down the changes were only −0.000035 and −0.000050. With auxiliary training adding the second probability slightly worsened scores on both splits.

The more promising change was training the direct model to also predict trade count without feeding forecasts back in. Brier fell from 0.133283 to 0.132980 on series and from 0.136846 to 0.136335 on maps. Paired intervals for the change were [−0.000634,+0.000011] and [−0.000917,−0.000116]. Next compare real chain supervision with a first-return-only task and a training-only shuffle within manpower and side groups. Development spectator analysis only.

## Does the actual trade sequence matter for auxiliary training?

worldchainaux16.py reproduces the direct and three-class winner scores within 1e-7. Keep two unused forecast columns, identical initial weights, 32 updates, three seeds and auxiliary weight 0.25. First-only pools the one- and two-return logits before cross entropy. Shuffle permutes training labels within side and exact surviving counts on both teams. Second shuffle permutes only among cases with a first trade, preserving each first-trade label. Each seed uses its own permutation fixed across updates. About 38% and 8.4% of all training labels changed respectively. Test labels never enter a shuffle.

Three-class supervision improved round-weighted Brier over direct for every seed. Against first-only the ensemble improved by 0.000255 on held series and 0.000154 on maps, with only the series interval excluding zero. But the second shuffle scored 0.132966 versus 0.132980 for real chains on series and 0.136285 versus 0.136335 on maps. Full shuffle scored 0.132912 and 0.136471. All four real-versus-shuffled paired series intervals include zero.

The earlier gain over direct survives replication but cannot be attributed to learning the correct second response. The controls preserve manpower information and may regularize training. Next test competing bomb plant, elimination and unresolved states after the kill with the same controls. Development spectator analysis only.

## Plant versus elimination supervision

worldchainplant16.py uses the same 8,693 preplant kill clocks. Train a three-class auxiliary task to predict which comes first within 5, 10 or 20 seconds, a plant, an elimination or neither. Elimination requires recorded deaths by round end for every player alive on one team at the trigger. Other round endings stay in neither and are counted separately. No simultaneous plant and elimination occurred. Future timestamps only define labels. At ten seconds 1,027 triggers led to a plant first, 1,655 to elimination, 59 to another ending and 5,952 remained unresolved.

Reuse the previous matched heads and training-only shuffles within side and survivor counts. Either merges the two positive classes. Type shuffle preserves whether either event occurred. All 24 direct scores across seeds, ensembles, horizons and splits reproduced. At 5, 10 and 20 seconds objective minus direct round-weighted Brier was +0.000047, +0.000096 and +0.000084 on held series and +0.000004, +0.000005 and +0.000181 on held maps. All six paired series intervals include zero. No horizon reliably improved over full shuffle.

Keep the direct baseline. Next test actual bomb carrier location and team spacing relative to sites as current inputs with a live carrier reassignment control. Development spectator analysis only.

## Bomb carrier and team site access at preplant kills

worldchaincarrier16.py joins inventory on kill row, tick, shooter and victim, checking health for all ten slots. Of 8,693 eligible development kills, 6,097 have a living carrier and 5,687 also have a living T alternative. Missing C4 location stays unknown. Site features compare the two nearest players on each side at both approximate sites. Navigation succeeds for 117,094 of 117,232 live player-site pairs with direct distance fallback. A cyclic live teammate swap recomputes carrier access, defensive margin and nearby support. The wrong-site control reverses CT site assignments and retains both sites' information.

Use fixed-width refits, a logistic plant forecast (strictly after kill through 960 ticks or round end, whichever comes first) and the three-seed direct winner head. Report round-weighted Brier in series and map splits with paired series bootstrap intervals. See development/worldchaincarrier16_scores.csv.

- Plant Brier falls from .163242/.164848 to .107937/.108675 with site access and .103797/.104977 with possession and carrier context. Carrier beats the live swap by .002085/.001934 with both 95% intervals clear of zero. Route distance beats straight-line distance by .001783/.003339, with only the map interval clear of zero. Reversing CT assignments does about as well for planting.
- Winner Brier improves from .133123/.136783 to .131988/.135921 with routes. The map interval includes zero. Correct CT site pairing beats reversed by .000382/.000474 with intervals narrowly excluding zero, exploratory given multiple comparisons. Carrier context adds no reliable winner gain over a swap and hurts against possession alone on maps.

These are spectator forecasts. They establish neither player knowledge nor the effect of a decision. Next test whether carrier and supporting teammates converging before the kill predict a plant before the next death, controlling for current access and swapped movement. Validation and independent confirmation remain closed.

## Approaching the carrier's site before a kill

worldconverge16.py compares the carrier baseline with the last half second of straight-line progress toward the carrier's nearer site by route. Use living players at both ticks moving under 180 units. Mask motion when carrier history is unavailable. Compare carrier alone, both sides, progress toward the opposite site and within-side cyclic swaps preserving carrier and side totals. Of 8,693 development triggers, 4,747 have carrier motion and at least two eligible teammates. Of 1,773 plants within 15 seconds, 693 precede the next strictly later logged death or have none through round end. Two ties count as failures.

In development/worldconverge16_scores.csv all metrics weight rounds equally. Static means no additional approach features, retaining the prior projected paths. Match winner network widths within this test. Deltas and paired series intervals compare models within task.

- Team approach changes 15-second plant Brier by −.000792/−.000827 on series/map splits. Both intervals include zero, as do the comparisons against swaps. For plants before another death it changes Brier by +.000243/+.000090. Winner Brier worsens by .000799/.001597, with map interval [.000670,.002527]. No evidence to use this as a coordination score.
- Exploratory refits with inverse eligible trigger count per training round reduce team model Brier for plant before death from .057048/.058212 to .054674/.055562. Mean forecast moves from 9.05/9.02% to 11.15/11.16% against 11.23% observed. In the two-teammate subset, 14.62/14.52% against 14.79%. This is mean agreement only. Static weighted fits still score better at .054164/.055305.
- The weights depend on the completed training round, never a forecast input. Equal-round scoring differs from a stream of kill alerts. Weight comparisons are descriptive. Next use one first trigger per round and test a nested plant-before-death forecast against direct and auxiliary winner heads. Spectator only, no causal interpretation. Validation and independent confirmation closed.

## First qualifying kill and nested plant forecasts

worldfirstplantwin16.py selects the earliest eligible preplant gun kill per round before training and scoring. It need not be the opening death. Each of 1,779 development rounds contributes once. Predict the side that lost the player winning. Auxiliary labels split into no plant within 15 seconds (1,570), plant after another death (176) and plant before another death (33). No ties. Two ridge logistic forecasts predict plant and plant before death, averaging crossed probabilities to enforce ordering. Outer series/map tests exclude every test series from fitting. Training features use three inner series folds. Matched three-seed networks share width and initialization. See development/worldfirstplantwin16_scores.csv for 3,000 paired series bootstrap intervals.

- Direct network winner Brier .217803/.221483 falls to .211523/.212355 with plant supervision. One training-only shuffle per fold also reaches .212410/.214727. Both real-minus-shuffle intervals include zero. Stacking both probabilities on auxiliary training changes Brier by +.000449/−.000768 and neither interval excludes zero.
- Full ridge logistic scores .196157/.195908. Stacking adds little (−.000128/−.000089). The best tested model uses only side, elapsed time and each side's live count, health, armor, equipment and flash totals. It scores .187849/.189501, beating full ridge by .008308/.006407 and state plus site/carrier features by .001972/.002059. All four intervals exclude zero. Fixed penalties and small sample size limit interpretation. This does not establish that positions are unimportant.
- At 50% threshold the 15-second plant forecast catches 77/209 and 74/209 with 39 and 41 false alarms. Median true lead is 8.91/8.88 seconds. Mean predictions 11.78/12.23% versus 11.75% observed. Only 7/33 and 6/33 plants before another death are caught. Spectator diagnostics only.

Next keep the compact state baseline and test a separately regularized tactical correction with training-only penalty selection. Development only. Validation and independent confirmation closed.

## Separate tactical penalties at the first eligible kill

worldshrink16.py repeats the 1,779-round winner test with compact state held at the prior ridge penalty. Three inner series folds choose by mean Brier whether to omit each candidate block or apply 256×, 16× or 1× penalty by rescaling inputs. Each block is tested separately. The outer tests use five series folds, eight map folds excluding overlapping series, and 45 held matchups excluding both team names from training. Team identity comes from demo names and does not track roster transfers. Group-specific penalties draw on [van de Wiel et al.](https://doi.org/10.1002/sim.6732). See development/worldshrink16_scores.csv for fold counts and paired series bootstrap intervals.

- In series/map/team order, full tactics with shared penalty yield .196157/.195908/.195333. Tuning improves this to .187973/.189517/.187905. Compact state alone scores .187849/.189501/.187834. Training dropped full tactics in 4/5, 7/8 and 33/45 folds and used the strongest remaining penalty everywhere else. No incremental winner gain.
- Motivated by [post-shot exposure](https://refrag.gg/blog/cs2-awp-tips/), measure incoming and outgoing aim, aligned opponent count and unanswered aim at the shooter. Gate on estimated clear geometry, smoke, flash duration, ammo and reload. These proxies cannot measure weapon cooldown or actual perception. Replacing the shooter with a cyclic live ally where available changes the comparison. Real minus swap Brier is +.000202/−.000231/−.000248, all intervals span zero.

Next test whether exposure predicts a return death within one second versus five, including the live ally control and attacker cover. Keep the state model for winner comparisons. Spectator development only, no causal claims. Validation and independent confirmation remain closed.

## Shooter exposure predicts fast trades with little speaking time

worldreturnrisk16.py scores 8,693 eligible preplant gun kills in 1,779 development rounds. The trade label requires a teammate living at the trigger to kill the shooter by round end within the specified window. Intervening deaths, a plant and any return weapon are allowed. One posthumous return is excluded from positives. Fit CUDA ridge logistic models per trigger, with series, map and both-team-name exclusions as in worldshrink16. See development/worldreturnrisk16_scores.csv for paired series intervals.

- Base uses time, side, resources, manpower, proximity and recent gunfire. Sight adds the count of live opponents with estimated lines to the shooter after smoke and flash screening. Exposure adds incoming and outgoing alignment gated by ammo/reload, unanswered aim and alignment with recent firing. One-second Brier falls from .066765 to .058564 on series, .066892 to .058649 on maps and .066990 to .058433 on teams. Exposure improves over sight alone by .002152/.002249/.002401. On 7,191 triggers with alternatives on both sides it also beats measuring a live ally instead by .008365/.008362/.008691. All these intervals exclude zero.
- Inspired by [crossfire geometry](https://refrag.gg/blog/what-is-a-crossfire-cs2-teamplay-fundamentals/), add supporting aim toward each threat and horizontal angular separation from the threat's viewpoint. No clear additional gain over exposure or rotating support between live opponents at one or five seconds.
- Five-second exposure gains over base are .005913/.005433/.006193. Refitting for ticks 32–320 with earlier returns counted as negatives yields deltas −.000164/+.000184/−.000303, all intervals spanning zero. This is an unconditional forecast at the trigger.
- First series-split forecast ≥50% per round at one second gives 130 hits in 214 calls (143 expected), covering 130/572 positive rounds. Only 30 hits leave half a second. Five seconds gives 459 hits in 722 calls with 316 at least half a second early. The 32–320 model gets 174 hits in 355 calls, covering 174/1,017 positive rounds. Median correct lead rises to 1.625s at the cost of 181 false calls.

Use for offline replay analysis only. Alignment proxies do not establish awareness, intent or causation. Next forecast at a fixed post-kill landmark among surviving shooters, testing movement toward cover and teammate responses against the original exposure. Validation and independent confirmation remain closed.

## Trade risk half a second after a kill

Following [landmark prediction](https://doi.org/10.1111/j.1467-9469.2006.00529.x), worldfallback16.py retains 7,797 of 8,693 triggers with no subsequent death, plant or round end through tick +32. Check alive slots at 0, +16 and +32. Refit both original and refreshed snapshots on identical survivors. The clock restarts at +32. There are 624 returns during the next second and 1,743 during the next five seconds, allowing intervening deaths or plants but stopping at round end. Shared worldreturnrisk16 scoring reproduced its earlier CSV byte for byte.

- Series/map/team next-second Brier falls from .067437/.067621/.067075 at the original snapshot to .056015/.055829/.055577 using refreshed resources, proximity, fire and exposure. Even for trades 0.5–5 seconds after the new forecast, refresh improves Brier by .001716/.002034/.001860 with all paired series intervals excluding zero.
- Added counts of gained and lost geometric lines improve next-second Brier by .000714/.000581/.000635 over both snapshots together. But rotating earlier sight and aim across live opponents does at least as well, even better on maps and teams. Persistent aim adds little. This fails the identity test.
- Holding the shooter's position at the kill while retaining current opponent positions and current stances gives 330 cases of lost and 148 of gained lines relative to that geometric reference. Adding those features to history and displacement does not reliably help. The comparison cannot establish deliberate retreats or their effect.
- Series refreshed model at 50%, first call per round, gets 143/243 next-second calls right (158 expected). Only 38 hits leave half a second. The 0.5–5 second forecast gets 111/237 right (139 expected) at 1.66s median correct lead. Too many false calls for advice.

Development spectator diagnostics only. See development/worldfallback16_scores.csv. Next separate total geometric access and screened sight at each snapshot from identity continuity, with count-preserving controls. Validation and independent confirmation closed.

## Sightline counts, identity overlap and aim under utility

worldlineoverlap16.py uses the same 7,797 half-second survivor landmarks. The shared snapshot change reproduces worldfallback16 scores byte for byte. All development comparisons retain resources, recent shots and screened aim. The blind baseline omits explicit line counts only. Compare geometric lines, then lines remaining after estimated smoke and flash screening. Series/map/team order below, paired series intervals in development/worldlineoverlap16_scores.csv.

- Adding raw geometric counts to screened counts reduces next-second trade Brier by .001065/.000986/.001114. Adding separate smoke and flash counts on top shows no clear gain. At one or both snapshots 557 triggers have a geometric line flagged for smoke and 329 for flash, potentially overlapping.
- Following [constrained temporal randomization](https://arxiv.org/abs/1806.04032), control for the expected shared count under uniform reassignment (product of endpoint counts divided by living opponents). Only 618 triggers permit different overlaps given those counts. Rotating earlier lines across opponents changes 574. Real overlap fails to beat rotation reliably even on the 618. Only 36 triggers allow an initial aim swap among multiple ready screened-in opponents, changing the persistence feature on 24.
- Additional exploratory test uses strongest ammo-ready alignment toward the shooter on geometric lines excluded by smoke or flash at each snapshot. Against separate utility counts, next-second Brier changes by −.000787/−.000662/−.000753. Against rotating alignment across living opponents the changes are −.000819/−.000878/−.000746. All six intervals exclude zero. The latter control also moves aim between different visibility states. No reliable benefit for returns 0.5–5 seconds away.
- At 50% first call per round the series fit hits 162/261, with 99 false calls and only 42 correct calls at least half a second early. Replay use only. Estimated occlusion can be wrong. These associations establish neither awareness nor deliberate fire through smoke.

Next split smoke and flash alignment, control for recent firing and damage to the shooter, and test continuity from before the utility flag. Development only. Validation and independent confirmation closed.

## Utility alignment after accounting for shots and damage

worldutilitytrade16.py uses 7,797 development landmarks at kill +32 ticks. Add gunfire counts and directed gun damage between living opponents and the killer from ticks +1 through +32, including separate totals for opponents flagged at +32 by smoke only, flash only or both. All models retain screened aim and endpoint exposure counts. Forecast returns starting at +33. See development/worldutilitytrade16_scores.csv for paired series intervals.

- At least one endpoint has a flagged geometric line in 739 cases. The 449 smoke-only, 213 flash-only and 141 dual counts overlap across opponents and times. Of 571 currently flagged cases, only 18 had an affected opponent with a previously clear line. This gives little evidence about targeting from memory.
- Series/map/team next-second Brier changes by −.000728/−.000636/−.000710 adding peak flagged alignment after the contact controls. Smoke-only alignment improves all three splits. Flash-only gains are uncertain on maps. The gain over rotated aim remains, but on 332 cases with no intervening gunfire by currently flagged opponents or gun damage exchanged with the killer, all three intervals include zero.
- Adding flagged alignment after maximum alignment along all geometrically open lines changes Brier by only −.000052/−.000031/−.000058 with intervals spanning zero. Thus the result supports retaining geometric aim alongside screened aim. It does not identify a specific response to utility. [Valve describes changing smoke volumes](https://www.counter-strike.net/cs2), and gunfire counts do not establish smoke intersections or actual perception.
- Among flagged cases the first ≥50% series call per round hits 53 of 79 (56.2 expected), with only 13 hits at least half a second early. Offline spectator analysis only.

Next test whether a model using both aim channels identifies the actual returning opponent relative to current screened aim and a living teammate swap. Validation and independent confirmation closed.

## Who trades the kill half a second after the initial death?

worldutilityid16.py fits a joint conditional logit over eligible responders and no return on 7,797 development landmarks. Batched CUDA Newton fits match the existing joint solver within .0001 probability for the one-second series dual-aim fit. Following the distinction between [event timing and actor selection](https://doi.org/10.1007/s41237-023-00203-4), report joint and binary event log loss on all landmarks, conditional identity log loss only on actual returns with multiple eligible responders, and binary Brier. Returns may involve intervening deaths, a plant or non-gun kills. See development/worldutilityid16_scores.csv for paired series intervals.

- Of 624 next-second trades, 585 had multiple candidates. Series/map/team refits with screened and geometric aim rank the right responder first 474/476/472 times respectively, compared with 404 for the distance model. Distance to the killer is its only player-specific feature. Removing candidate firing and damage still gets 469/467/469. At five seconds the series fit gets 1,060/1,634 versus 992 for distance.
- Adding geometric aim to screened aim improves series joint log loss by .003449. Binary event loss accounts for .003141 of this. Conditional identity loss changes by −.004102 [−.013843,+.005612] and the accuracy count rises from 473 to 474. Identity intervals also include zero on maps and teams. Rotating candidate gun damage among live teammates hurts one-second identity on series and teams, inconclusive on maps. Rotating only firing features is inconclusive throughout.
- Conditional ranking is much easier than announcing a name in advance. First series call at ≥50% joint player probability per round yielded 110 hits of 203 calls (131.6 expected), only 20 with half a second of lead. Median correct lead was .234s. Use for spectator review only. No inferred player perception or causal advice.

Next target the overconfident player calls with separately calibrated event and identity probabilities using nested training-series folds. Validation and independent confirmation remain closed.

## Calibrating named trade calls and leaving time to speak

worldidcal16.py refits the dual-aim model within each development outer training set using three inner series folds. Fit ridge logistic calibration on log probability and negative log complement. Compare calibrating the trade and conditional top identity separately, their product, and calibrating the top joint probability directly. Identity calibration uses actual trades with multiple eligible responders, assigning probability one for a single candidate conditional on a trade. No calibrator changes the chosen player at a given landmark. The outer split excludes held series and, where applicable, held maps or both team names. All six original first-call counts and hit totals reproduced.

- Over all 7,797 reads, direct calibration changes five-second named Brier by −.000621/−.000662/−.000638 on series/maps/teams, with paired series intervals excluding zero. Separate calibration multiplied together has no clear gain. Neither method reliably improves the one-second score.
- On the same 324 series calls first reaching 50% raw probability per round, direct calibration moves expected hits from 212.3 to 182.4 against 174 observed. Applying 50% after calibration produces 154 hits and 119 false calls versus 174 and 150 before. Correct calls at least half a second early fall from 62 to 51.
- Refit for ticks 32–320 after the landmark, counting earlier trades as negatives. Retrospectively rank the top 150 distinct rounds by peak raw probability. Timely correct names rise from 25/25/27 to 51/48/47, but total hits fall from 91/92/95. The new target has median correct lead .95/.93/.94 seconds. Directly calibrated ranking gets 43/43/36 hits. This ranking uses the whole replay and is unsuitable for live alerts. Lead ends at death, not first contact.

In development/worldidcal16_scores.csv, all_delta and intervals always refer to the full eligible sample, not selected calls. Fixed uses the raw first crossing and first uses each model's own crossing. The timing-restricted target uses an exploratory 25% threshold. Spectator review only. Next compare timelines anchored to first damage versus death and test whether abstaining on exchanges already underway improves useful lead. Validation and independent confirmation closed.

## Lead to first pair damage versus death

worldpairlead16.py distinguishes [anticipating an action from recognizing it underway](https://pubmed.ncbi.nlm.nih.gov/32386143/). At +32 predict the named five-second trader. The damage target additionally requires no gun damage exchanged by that pair in the preceding second and at least 32 ticks until first subsequent gun damage in either direction through the return death. The quiet target also excludes responder firing in the previous quarter second and requires a recorded first subsequent discharge at least 32 ticks ahead through death. Shots need not target the killer. These operational definitions cannot establish first awareness.

Of 1,743 trades, 201 have recent pair damage and 19 lack subsequent pair gun damage. First damage coincides with the death tick in 667 cases. Thirteen have simultaneous first hits in both directions. Count tied ticks once without inferring order. Missing observations remain in the denominator. The damage target has 1,215 positives in 807 rounds.

- Retrospective 150 distinct replay rounds, series split. The original trade fit names 91 right but only 25 are half a second early by death and seven by fresh pair damage. Rejecting recent pair damage and responder firing lifts the latter to 21. Training on death lead gets 28. Training on pair damage lead gets 40, with 54 correct names overall.
- For prospective-style evaluation estimate the 90th percentile of round peak confidence using three inner training-series folds, then take the first crossing per held round. Series/map/team ungated trade fits yield 10/8/10 timely correct names in 190 calls each. Death lead fits yield 36/36/37. Damage lead fits yield 51/53/53 in 194/198/210 calls. Only 28/30/29 leave a full second. Series damage fit expects 74 timely successes, gets 51 and misses the name on 126 calls. Coverage is 51/807 positive rounds.
- In development/worldpairlead16_scores.csv, first uses a common 20% cutoff, nested uses training-derived thresholds and replay uses future rankings. Expected counts refer to each model's own target. Paired series bootstrap deltas compare timely hit counts against ungated trade within policy, holding selected calls fixed. Call volumes differ.

Next separate first pair damage from eventual conversion to a trade using a staged model and evaluate against direct prediction. Offline development only. No player advice. Validation and independent confirmation closed.

## First exchange and the eventual trade finisher

worldpairstage16.py adapts [opportunity and conversion modeling](https://arxiv.org/abs/2512.00203) to the same 7,797 landmarks and 1,215 timely named trades. First forecast which living opponent exchanges gun damage with the shooter in either direction before five seconds, round end or shooter death, including that tick. Then forecast the timely finisher or none given each possible first opponent. Train the second model on observed branches in training series only. At inference sum across predicted branches, assigning no exchange to no timely trade. The finisher may be another player. Use only forecast-time features. A fresh variant starts with the first pair eligible for the lead-time target.

Of 3,147 qualifying first exchanges, 12 tie across opponents. Use lowest slot for training ties but exclude them from descriptive identity counts. Of 1,215 timely trades, the first opponent finishes 915, another player finishes 295, and five tie at first exchange. Among all uniquely matched first opponents who eventually trade, 511 of 1,386 first exchanges occur on the lethal tick. A forecast of first exchange therefore need not provide a separate earlier observation.

- Direct series/map/team joint log loss .52272/.52222/.52389 falls to .51874/.51825/.51977 after excluding candidates who exchanged gun damage with the killer in the last second, as required for a timely label. The full staged model reaches .51444/.51420/.51679. Against that eligibility-matched baseline multiclass Brier improves by .001707/.001540/.001211. All three paired series intervals exclude zero.
- Removing first-player identity from conversion worsens joint log loss by .01332/.01393/.01248. Rotating predicted first-player probabilities among living teammates while retaining total exchange probability worsens it by .06290/.06388/.06238. The rotation is an inference perturbation, not a measure of causal influence.
- Series first-stage total 3,148 predicted vs 3,147 observed. Full model expects 1,219 timely trades vs 1,215. High-confidence calls remain optimistic. The top 150 retrospective rounds deliver 41/44/43 timely names vs 40/39/42 direct. At the first 20% series crossing the model expects 171 hits and delivers 144 with 474 misses.

See development/worldpairstage16_scores.csv. Next test if the predicted first-opponent and handoff probabilities improve round winner prediction over matched direct and auxiliary heads. Offline spectator development only. Validation and independent confirmation closed.

## Do first exchanges and trade handoffs improve winner forecasts?

worldhandoffwin16.py scores the fallen player's team winning at 7,797 preplant +32 landmarks across 1,778 rounds. Check team orientation against every eligible responder. For each outer split, refit both transition stages on three inner series folds for training inputs and the full outer training subset for held predictions. Marginalize over predicted first participants to get exchange, timely trade and different-finisher probabilities. No observed branch enters the winner features. Ties retain the prior lowest-slot rule.

- Adding these predictions to state plus pooled candidate features changes ridge winner Brier by −.000093/−.000086/−.000016 on series/maps/teams. Adding different-finisher probability last changes it by −.000004/−.000006/+.000006. Neither comparison reliably improves. Rotating the first participant probabilities also ties the real forecasts within uncertainty.
- Three-seed networks match dimensions and initialization. Training-only supervision distinguishes no timely trade, same finisher and different finisher. Feeding forecasts to this auxiliary model changes Brier by +.000095/+.000183/+.000201 with paired series intervals spanning zero.
- Exploratory training weights give each completed training round unit mass, matching evaluation. No trigger count is a prediction input. Compact state Brier moves from .129594/.131629/.130126 to .128778/.131148/.129354, with uncertain improvements. At even manpower the series mean falls from 55.23% to 53.92% versus 51.47% observed. Adding pooled features, forecasts, balance indicators and trade interactions reaches 51.46% in that subgroup but worsens overall map and team Brier relative to weighted state. Swapping first participants makes little difference.

See development/worldhandoffwin16_scores.csv. The earlier trade forecasting gain does not establish winner value. Next isolate balance indicators from tactical features, then test changes in projected resources after the next casualty rather than a single trade probability. Spectator development only. Validation and confirmation closed.

## Next casualty and player resources at risk

worldcasualtycost16.py estimates which live player dies next within five seconds of the +32 landmark, including no death by window or round end. All causes count, and a plant after the landmark is allowed. Six simultaneous first ticks use the lowest victim slot. Among 7,797 reads the series/map/team fits rank the victim first on 2,110/2,110/2,116 of 4,450 events. Use current health, armor and equipment value weighted by each player's forecast probability. Equipment at risk is not net loss since teammates or opponents may recover weapons. The approach draws on [expected possession value](https://arxiv.org/abs/1408.0777).

Three inner series folds produce training predictions within each outer fit. The winner target remains the fallen player's team. Weight logistic training and scoring equally per round. Compare compact state, balance indicators, and a richer baseline adding team maxima for recent activity, proximity and exposure. The earlier state scores reproduce. Even-manpower series mean prediction with balance indicators alone is 51.39% against 51.47% observed.

- Adding side risks and expected player resources to the richer baseline lowers winner Brier by .000661/.000641/.000690 to .127366/.129770/.128413. Relative to side risks alone the reductions are .000500/.000523/.000612. All paired series intervals exclude zero. Matched neural forecasts plus casualty-side auxiliary supervision only clearly beat auxiliary alone on the team split.
- Holding side risks fixed, player-specific values beat team averages by .000287/.000364/.000429. Against cyclic live teammate swaps the series interval includes zero. The strongest exploratory slice is even manpower (1,484 reads in 943 rounds). Brier improves by .002850/.002279/.002771 over the richer baseline and .001611/.001805/.001839 over swaps, with all six intervals below zero. These are overlapping development tests. Different resources may proxy for current danger rather than the effect of losing a player.

See development/worldcasualtycost16_scores.csv. Next isolate health, armor and equipment and compare with static within-team resource dispersion plus shuffled casualty risk. Offline spectator analysis only. Validation and independent confirmation closed.

## Is the gain just uneven resources?

worldresourcecue16.py repeats the nested +32 casualty test, keeping each side's total casualty probability fixed across player assignments. Add within-side standard deviations of current health, armor and equipment to the rich team baseline. Redistribute casualty probability using nested static fits (resources, recent killer identity, side, clock and counts), refits omitting resource inputs, uniform shares, one seeded within-team permutation, or a single cue plus .05. Single cues are recent damage received, proximity to the nearest opponent, maximum incoming geometric aim and its smoke/flash screened counterpart. The original specification reproduces prior winner Brier scores across all groups. See development/worldresourcecue16_scores.csv.

- Series/map/team Brier improves by .000553/.000541/.000657 over the baseline with dispersion and team risk. Relative to static allocation the gain is .000279/.000343/.000363. Compared with shuffled assignments it is .000513/.000602/.000626. All paired series intervals exclude zero. The single nearest-opponent rule comes close, with the series interval crossing zero.
- Removing expected health at risk worsens Brier by .000370/.000420/.000421. Removing expected armor at risk costs .000171/.000190/.000215, with the series interval including zero. Equipment value at risk adds no consistent benefit. These are ablations of winner inputs only. The casualty model still sees all resources.
- At equal manpower, health omission costs .001516/.001393/.001620 and armor omission .000725/.000639/.000711. The full model beats every single-cue control in this exploratory slice. Compared with the original rich casualty model, adding static spread alone to that specification gives no reliable improvement.

These development results do not establish which player should take first contact. [Magisk's account of a low-health player going first](https://www.hltv.org/news/30940/top-20-players-of-2020-magisk-11) motivates the next test. Model which teammate initiates or receives damage and whether another survives to trade, controlling for proximity and pre-contact health. Spectator only. Validation and independent confirmation closed.

## Directed first gun damage and resource risk

worldcontactcost16.py ranks opposing live pairs on 7,797 development landmarks. The target is the first unique directed gun damage within five seconds or round end, allowing intervening deaths and plants. Collapse duplicate packets. Pool 76 multi-edge ties with no unique event. Features use the +32 snapshot and earlier actions, including both aim directions, distance, health, armor, utility proxies and recent gunfire and damage. Inner series refits supply winner training predictions. The earlier casualty baseline reproduces across groups after extending the GPU solver to 100 pair slots.

- Of 4,788 unique events, series/map/team fits rank the correct attacker and victim first 1,888/1,879/1,876 times. These counts condition on an event occurring. They do not measure prospective commentary accuracy.
- Add the two sides' predicted first-damage probabilities and expected dealer and recipient health to the casualty baseline. Winner Brier falls by .000360/.000389/.000393 to .127006/.129381/.128020. Only map and team intervals exclude zero. The health additions do not reliably beat direction alone or a live teammate swap. See development/worldcontactcost16_scores.csv.
- In development/worldcontactcost16_sequences.csv low means the receiver had ≤25 HP and a live teammate ≥75 at forecast time. High reverses those conditions. In 278 low cases the dealer killed the receiver 265 times, 251 on the first damage tick. A teammate killed the dealer strictly later while alive in 56 cases and survived through the endpoint in 48. Among 284 high cases these counts were 155, 59, 21 and 19. The five-second follow-up is measured from forecast time, so late conversions leave less time to trade. Round end truncates 30 low and 27 high windows.

These are overlapping reads, not independent rounds. Conditioning on taking damage selects for vulnerability and cannot establish entry order or an optimal tactic. Next anchor on first estimated mutual exposure before damage to separate opportunity from being hit. Spectator analysis only. Validation and independent confirmation closed.

## Newly mutual sightlines before pair damage

worldmutualgate16.py samples at 8-tick intervals through +32 after each qualifying preplant kill, stopping before another death, plant or round end. Exclude pairs with mutually clear lines at the kill. A new opening requires geometry, smoke and flash checks in both directions, without requiring actual attention. Drop a sequence from its first roster mismatch onward (one at +24). Among 1,206 first sampled openings, exclude 109 with pair damage during the preceding second through the sample, including seven at the sample. Keep 1,097 openings in 688 rounds. Over the next second through round end, T lands the first pair gun damage 336 times and CT 399. The other 362 include three simultaneous ties.

- Three-class summed Brier scores weight each round equally. Against resources, readiness, recent fire, killer identity, distance and player counts, current aim reduces series/map/team Brier by .07821/.07850/.07936. Adding previous aim, movement and support reaches .53657/.54017/.53506. Swapping current alignment with a cyclic live teammate where available worsens Brier by .01017/.01282/.01179, with all three paired series intervals excluding zero. Support alone gives no clear incremental gain. This measures sampled geometry and alignment, not awareness or network advantage.
- First ≥60% directional forecast per round hits 176 of 264 on series, 180 expected, with 88 false calls. Just 19 correct calls leave at least half a second. Nested direction probabilities added to compact team state change T winner Brier by −.00057/−.00119/−.00040. Every interval includes zero. Binary winner and three-class damage Brier have different scales.
- See development/worldmutualgate16_scores.csv. The prior-time model still selects pairs using the observed opening, so its score cannot establish actionable early warning. Next forecast openings from the previous frame over all eligible pairs including those that never open, then test first-damage direction and lead jointly. Spectator development only. Validation and independent confirmation closed.

## Forecasting before a mutual angle opens

worldearlygate16.py enumerates all 98,317 live opposing pair observations without mutual clearance at the preplant kill in 1,779 development rounds. Keep nonopeners. Only 1,097 pairs reach the fresh sampled opening defined above, including 735 with unique first gun damage direction within one second after opening. Competing deaths, plants, early damage and unavailable samples count as no observed qualifying opening. Labels use later frames. Inputs stop at the kill, with horizontal velocity estimated from the previous quarter second.

Project eye and torso trajectories against map geometry at 250 and 500 ms. Compare with static left/right probes, reversed motion and velocities rotated among living teammates. Estimate opening probability, then multiply by conditional direction probabilities trained on openings in training series alone. Score binary openings and three-class joint outcomes (T first, CT first, neither) with equal round weight and paired series bootstrap.

- Series/map/team opening Brier .008327/.008411/.008358 improves over corner probes by .000427/.000426/.000419. Joint direction Brier improves by .000390/.000386/.000374. Actual motion beats reversed and teammate motion on both tasks across splits, with all paired intervals excluding zero.
- First crossing at 20% per round, taking the most confident pair at simultaneous crossings, correctly identifies 302 openings in 720 series calls (337 expected). Median correct lead is .25s. The named direction forecast gets 122 of 426 right (146 expected), covering 122/537 positive rounds. Only 51 correct calls leave half a second before damage. The retrospective top 150 rounds give 55 correct directions, 27 at least half a second early. See development/worldearlygate16_scores.csv.

The projected paths are geometric estimates and do not establish perception. Next test whether nested opening probabilities improve winner Brier over casualty risk, with reversed and teammate projections. Offline development only. Validation and independent confirmation closed.

## Do projected openings improve winner forecasts at the kill tick?

Across 8,693 preplant kills with surviving opponents in 1,779 development rounds, predict whether the team that lost the player wins. Weight each round equally. Nest three series folds inside each outer training set for next casualty within five seconds, fresh mutual ray within half a second, and first gun damage direction given that opening. Keep outer series disjoint, additionally excluding the held map or both teams for transfer tests. Earlier +32 casualty features are recomputed at tick zero. Seven next-death ties use the lowest victim slot.

Add expected incoming first hits by side, their target HP weights, and incoming mass beyond the strongest predicted shooter per target to the casualty and resource baseline. That last statistic estimates overlapping threats without requiring independent shots. It does not establish coordinated play.

- Series winner Brier moved from .130344 to .130270. The paired series bootstrap 95% interval for the change was [-.000158, +.000019]. Map and team changes were -.000049 and -.000009, also uncertain.
- Reversing motion, rotating teammate motion and using only static corner probes all scored slightly better than real motion on all three winner tests. Every comparison interval included zero. No evidence here that the opening prediction gain carries into winner prediction. See development/worldearlywin16_scores.csv.

Next retain player identity through the second event. Test whether the predicted first shooter gets traded by a different opponent versus an unopposed follow-up, with a matched direct winner model and a shuffled responder. Spectator development only. Validation and independent confirmation remain closed.

## Who gets the next kill within two seconds?

At 8,693 preplant kill ticks in 1,779 development rounds, forecast the first subsequent death. The killer was traded 1,106 times, killed another opponent 649 times, and 1,446 other outcomes included five tied ticks. There were 5,492 windows with no death. A repeat can still involve incoming damage. Predict the opposing player for both linked outcomes.

With current state, aim, smoke and flash estimates fixed, count each candidate's involvement in the latest three gun damage ticks strictly before the kill within two seconds. Compare pooled counts against adding newest minus third-newest involvement (missing ranks zero) or rotating that contrast among living teammates. This tests a simple recency contrast inspired by [Seq2Event](https://eprints.soton.ac.uk/458099/1/KDD22_paper_CReady_v20220606.pdf). It cannot identify deliberate reactions.

- Named outcome Brier improved versus rotation by .000372 on series and .000401 on maps, with paired series intervals excluding zero. On teams the change was +.000004. All intervals against pooled counts crossed zero.
- Adding nested trade, repeat and other death probabilities to a direct winner fit moved series Brier from .131300 to .131199 (change interval -.000363 to +.000185). Map and team changes also remain uncertain. Weighting player resources by identity did not beat aggregate probabilities on any split. Each round has equal total weight. See development/worldlinkorder16_scores.csv.
- On the first named forecast at 60% per round, 155 of 219 series calls were correct (160 expected), with 64 false alarms. Median correct lead was .297 seconds. Only 38 correct calls gave half a second of warning across 1,072 rounds containing a linked event. Held teams yielded 153 of 224 correct with 36 early. See development/worldlinkorder16_calls.csv.

Next separate ongoing exchanges from newly acquired targets and score correct calls with at least half a second of lead directly. Offline spectator research only. Validation and independent confirmation closed.

## Can we name an exchange with half a second to spare?

Keep all 8,693 kill ticks. Of 1,755 linked next deaths, 1,326 in 905 rounds have 32–128 ticks of lead. Earlier deaths consume the opportunity. Score 20 named outcomes plus a residual class with equal weight per round. Match outer series, map and team exclusions. Each first threshold crossing consumes the round's call even when the name is right but too late.

- The direct model groups too-early events with other deaths. The joint clock model gives each named outcome a separate fast alternative. The staged model predicts the name over the full window and multiplies by the probability of sufficient lead given that name, fitted on linked training events only. All three use the same input features. The scaled control uses the training fraction with sufficient lead.
- Series Brier fell from .234276 direct to .232144 joint clock to .230970 staged. Staging improved over the joint clock by .001174 (paired series bootstrap 95% interval .000425 to .001878), .000838 on maps and .001071 on teams. All three intervals exclude zero. Adding recent shots and engagement flags gave no clear gain. Adding movement and aim changes over the last quarter second worsened Brier on every split.
- At 30% the staged series model got 76 of 292 calls right (109 expected), covering 76/905 eligible rounds with .828 seconds median correct lead. Of 86 calls with recent pair damage or a clear aim estimate within about 11 degrees, 23 were correct. Of 206 without either cue, 53 were correct. This second group can include ongoing fights. Demo geometry cannot establish acquisition or awareness.
- For retrospective top 200 rounds the staged model got 56/61/57 right on series/maps/teams against 59/60/54 with joint clocks. The probability gain does not reliably improve replay selection. See development/worldlinklead16_{scores,calls}.csv.

Next calibrate first calls inside training folds and compare coverage at a fixed false alarm budget. This experiment measures spectator event anticipation only. No winner improvement claimed. Validation and independent confirmation closed.

## First-call calibration with a false alarm budget

For each outer development refit, predict inner training reads out of fold by series. Sweep every distinct confidence threshold, allowing earlier calls to replace later calls, and maximize correct named 32–128 tick forecasts under a training limit of 3.5, 5 or 10 misses per 100 eligible rounds. Break ties by fewer misses then higher threshold. Freeze the cutoff before scoring the outer test. Each model gets its own threshold. Training limits are targets without guarantees on new rounds.

At five misses per 100 rounds across 1,779 rounds, staged versus direct timely hits were 43 vs 33 for series, 42 vs 29 for maps and 38 vs 33 for teams. False calls were 86 vs 86, 73 vs 73 and 79 vs 82. Paired series bootstrap 95% intervals for extra hits per 100 rounds were [0, 1.21], [.20, 1.30] and [-.40, .98]. Only the map interval excludes zero. Series staged misses averaged 4.83 per 100 with an interval of 3.83–5.98. Only 43 of 905 positive rounds were covered and median correct lead was .72 seconds.

Following the selection question in [Calibrated Selective Classification](https://arxiv.org/abs/2208.12084), compare probabilities on identical frozen calls. Raw staged probabilities predicted 55.9 correct on series. Logistic calibration on all training reads predicted 51.0 and fitting only first crossings predicted 43.6. A smoothed constant based on selected training calls predicted 44.4 and scored slightly better on Brier than either logistic fit on all three splits at this budget. No evidence to rely on fine confidence distinctions among alerts. See development/worldlinkbudget16_{scores,paired}.csv.

Next split trade and repeat risk before selection and compare with a less specific call about the side of the next casualty. Keep commentary retrospective and avoid inferring player intent. No winner claim. Validation and independent confirmation remain closed.

## Separate trade and repeat thresholds shift which fights get called

Test three levels of detail at the kill tick, inspired by [Hierarchical Selective Classification](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c8b100b376a7b338c84801b699935098-Abstract-Conference.html). Require the first death to occur 32–128 ticks ahead. Predict the opposing player and direction, sum over players for trade versus repeat, or add the chance of a different death on that side. For the last task, fit a conditional side model on other deaths within training folds, counting tied or too-early events as misses. Direction 0 means the original killer's side loses a player, 1 means the other side does, and -1 combines directions.

Use the same 2 percentage point grid through 80% plus abstention for both policies. Sweep both directions jointly on inner series predictions, maximizing correct calls with a single cap of five false calls per 100 training rounds. First crossing wins, with higher probability breaking simultaneous crossings. The grid makes shared thresholds coarser than the earlier exhaustive search.

- On held series, separate thresholds increased correct named repeat calls from 14 to 26 while losing six correct trades (23 to 17). Total correct rose from 37 to 43 and false calls from 73 to 87. The paired series interval for additional hits per 100 rounds spans -.166 to +.777. The earlier exhaustive shared cutoff also found 43 with 86 misses.
- Separate thresholds moved calls toward repeat kills on every split. On held teams 49 named calls were right versus 38 shared, with 84 versus 68 misses. Increased volume makes this weak evidence of better discrimination.
- With shared thresholds, series trade-versus-repeat calls got 46/128 right and side-only calls got 53/119 right. The latter covers 53 of 1,272 positive rounds with .844 seconds median correct lead. Separate side thresholds exceeded the five-miss target on all splits. Even the broader predictions missed more often than they hit. See development/worldlinkpolicy16_scores.csv.

Next test whether the killer's remaining ammunition and aim recovery distinguish repeat kills from trades after matching recent gunfire and geometry. Offline spectator development only. No player intent or winner claim. Validation and independent confirmation closed.

## Weapon state and aim history at the kill tick

Across 8,693 development kills, verify health and ammo against a second cache from the same parser. For 8,689 killer observations with a recognized weapon matching the −16 tick snapshot, positive previous clip, no reload at −1 or zero and one gun discharge at zero, the clip fell by exactly one from −1 to zero in every case. This supports using the kill-tick count as a post-shot proxy. There were 1,474 observations with one to five rounds remaining.

Fit the competing two-second named event model with current aim, estimated smoke and flash screened geometry, damage history, weapon groups, scope, reload and gunfire counts at zero, 1–8 and 9–31 ticks back. Add killer clip, then candidate clip, then alignment of earlier views at −16, −8 and −1 to positions frozen at zero. Substitute current poses for 22 missing live player snapshots at −8. Rotate both directions of historical alignment to a living teammate of the candidate as a control. Earlier view angles measure neither recoil recovery nor actual sight.

- Killer clip reduced repeat-kill Brier from .058255 to .058087 on series and .058358 to .058186 on maps. Paired series bootstrap intervals for changes were [−.000315, −.000024] and [−.000331, −.000012]. On held teams the change was −.000113 [−.000253, +.000026]. Weapon groups leave possible firearm-specific confounding.
- Aim history had no clear incremental benefit over clip counts or teammate rotation on any split. Named event Brier including both clips and history was .443464 on series.
- Add nested predicted trade, repeat and other death probabilities to a direct winner head with identical max-pooled inputs. Series Brier moved from .132872 to .132800, with a change interval [−.000313, +.000187]. Map and team changes of −.000131 and −.000069 also remain uncertain. See development/worldlinkgear16_scores.csv.

Next compare clip within exact weapon and recent firing strata, separating rapid repeat kills from delayed contacts. Offline spectator development only. Validation and independent confirmation closed.

## Does clip count carry information within the same gun and firing pattern?

Fit separate round-weighted binary forecasts over 8,693 development kills using pooled pair features, exact recorded killer weapon, a stability flag and an empty-clip indicator. Compare adding positive clip amount capped at 30 and a one-to-five flag. The 49 empty observations stay fixed. Fire and opposing damage labels cover ticks 1–32. A repeat requires the killer to score the first subsequent death by tick 128, with 106 fast cases through tick 32 and 543 later cases.

Following [conditional permutation importance](https://pmc.ncbi.nlm.nih.gov/articles/PMC2491635/), perturb qualifying positive counts within demo and weapon, matching discharge counts at the kill tick, 1–8 and 9–31 ticks earlier. Average held-out losses over 64 shuffles of the fitted ammo model. Among 8,640 eligible observations, 6,817 changed at least once and 4,318 changed on average. Donors never cross split boundaries but may be from later rounds. This is a retrospective sensitivity check.

- Against shuffled clips, real clips reduced later repeat Brier by .000161/.000187/.000174 on series/maps/teams. All paired series bootstrap 95% intervals exclude zero. No clear fast-repeat benefit. The perturbation can break correlations with earlier fighting.
- Refit with earlier gunfire, opposing damage and prior kills. Adding ammo to this history model improved overall repeat Brier by .000106/.000103/.000087, with all intervals spanning zero. Trade Brier worsened on held maps and teams. Series winner change was −.000004 [−.000158, +.000140]. See development/worldlinkclip16_scores.csv.

Clip sensitivity does not establish incremental value for winning. Next test whether a reload or weapon switch precedes a teammate taking over the fight. Forecast from the kill tick and keep deaths before a switch as competing outcomes. Offline spectator development only. Validation and independent confirmation closed.

## Who takes the next fight after an item change?

Run worldlinkitems16 before worldlinkcover16. Parse the killer's active item and reload flag every eight ticks through one second in 83 development demos. Check the first five snapshots against cached health, clip and reload fields. Only the kill-tick item enters predictors. The small local outcome cache stays outside git.

Across 8,693 kills, the first observed event was a same-item reload onset 364 times, a different active item 1,805 times, an intervening death 1,641 times or a plant/end 55 times. Two observations had missing data and 4,826 had no event. A death on the sampling tick took priority in three observable ties. Short changes between samples can be missed. A switch includes knives, utility and other equipment.

After 40 reloads and 137 switches a teammate dealt the first subsequent gun damage by the killer's team to an opponent within one second of the sample, through the next death or round end and before plant. Ties with the killer do not qualify. This may happen elsewhere on the map. Retain all triggers in the forecast, including early deaths.

- Adding clip count and low/empty flags to current item, readiness, geometry and pair history reduced reload Brier by .007411/.007068/.007203 on series/maps/teams. The series score went from .037788 to .030377. Teammate follow-up Brier improved by .000204/.000146/.000178. All six paired series bootstrap intervals exclude zero.
- Teammate readiness and aim reduced Brier for any death preceding a transition by .007912/.007654/.007639. Matching teammate aim to the same threatening opponent instead of a rotated opponent gave little further gain. This death label includes both sides.
- Adding nested forecasts of reload, switch, death and teammate follow-up to the matched direct round-winner head changed Brier by +.000026/−.000006/+.000036. All intervals include zero. See development/worldlinkcover16_scores.csv.

Next separate local follow-up from unrelated fights by requiring damage to a player who threatened the original killer at the kill tick. Compare against a rotated live opponent and separate the side of the first death. Offline spectator development only. The sequence cannot establish intentional cover or player awareness. Validation and independent confirmation closed.

## Did a teammate engage the same threat?

Freeze the highest positive opponent alignment to the killer at the kill tick, requiring a unique maximum, estimated clear line through smoke, low flash duration and a positive clip outside reload. This geometric proxy can include wide angles. Keep only the first team gun damage after the sampled transition when identifying the target. Never search forward for a better match.

- Of 177 teammate follow-ups, 164 had no assigned threat, eight hit the selected opponent and five hit someone else. With multiple living opponents the overlap was six versus five after rotating the target. Requiring aim within 20 degrees left five versus four. These counts are too small to infer coordinated cover. See development/worldlinkthreat16_audit.csv.
- Across 7,495 triggers with multiple opponents in 1,779 development rounds, separately predict the first death before a sampled transition, plant, end or one second. There were 589 killer, 283 other friendly and 616 opposing deaths with unique victims. Keep other observations as negatives. Adding teammate readiness, reach, aim and angular separation reduced opposing death Brier by .003500/.003319/.003182 and friendly teammate death Brier by .001973/.002059/.001773 for series/maps/teams. All six paired series intervals exclude zero. No clear gain for the original killer's death.
- Focusing on the highest threat scored worse than rotating to another live opponent for opposing deaths on all splits. A follow-up pooling all alternative opponents failed to clearly beat general teammate features. The rotation result does not justify recommending a different target.
- Adding nested forecasts for the three death roles to the direct winner model changed Brier by −.000167/−.000185/−.000049. Only the map interval excluded zero. The additional teammate follow-up forecast gave no consistent benefit. See development/worldlinkthreat16_scores.csv.

Next test whether the teammate gains persist after controlling for all opponents' reciprocal aim, recent fire and proximity. Use a matched direct winner head. Offline spectator development only. Validation and independent confirmation closed.

## Do teammate features survive controls for the other side?

On the same 7,495 kills, add range, clear lines in each direction, recent gunfire and opponents' aim at the killer's teammates. Compare with and without teammate readiness, reach, aim and angular separation. Keep the earlier one-second competing death definition. A casualty must precede the first observed item change, reload, plant or round end, with death winning sample ties.

- The teammate block still reduces opposing casualty Brier by .001039/.000918/.001065 on series/maps/teams. Conversely, adding the range, sight, shot and opposing aim controls to the teammate model reduces other friendly casualty Brier by .002329/.002294/.002296. All six paired series intervals exclude zero. No comparable signal for the killer's own death.
- For pairs excluding the killer, compute smoke and flash screened alignment at −16, −8 and −1 ticks using each historical pose. There were 539 triggers with some bidirectionally clear and ready pair in these snapshots and 426 at zero. Missing poses contribute zero alignment. Conditional on the current duel and both directional means, simultaneous products failed to reliably beat circularly shifting the opponent's three samples. A clear ray does not establish perception.
- Adding three inner-series casualty forecasts to the simpler current-state winner fit reduced Brier by .000187/.000264/.000060. Only the map interval excludes zero. This gave .140389/.143727/.141695 versus .140426/.143735/.141724 with extra aim and timing features. All differences between stacked models remain uncertain. See development/worldlinksync16_scores.csv.

Next separate prediction of casualty identity from the reload and item-change stopping rule by testing a fixed one-second horizon. Retain the simpler current-state controls. Offline spectator development only. Validation and independent confirmation closed.

## Fixed casualty windows and pooling by side

On the same 7,495 preplant triggers in 1,779 development rounds, follow the event log to +64 or +128 ticks through round end regardless of subsequent reload, switch or plant. Count the first unique victim as killer, other ally or opponent. At two seconds, five first-tick ties have no role assigned and stop the chain. One further tie at the second death has no second role. Keep all observations, including rounds ending without another death.

- The original stopped forecasts reproduce the previous scores. At one second deaths increase from 589/283/616 to 621/316/663 by role. At two seconds 1,028/566/1,260 die first and 149/165/369 die second.
- Adding teammate readiness and alignment to range, gunfire and opposing aim improves one-second opposing casualty Brier by .001157/.001099/.001114 on series/maps/teams. Adding range, gunfire and opposing aim to teammate features improves other friendly casualty Brier by .002600/.002661/.002804. All paired series intervals exclude zero.
- Combine inner-fold killer and ally forecasts into one score and retain the opposing score separately. These sums of independent logistic forecasts are features, not calibrated competing probabilities. Versus the same direct inputs alone, winner Brier fell by .000217/.000279/.000137 to .140359/.143712/.141617. The team interval for the change [−.000295, +.000019] includes zero. Only the map split clearly beats using one combined score for all deaths. Extra second-victim forecasts did not improve reliably over both first-death horizons.
- These are exploratory comparisons without correction for model selection. See development/worldlinkfixed16_scores.csv. No inference about decision quality.

Next separate the order of opposing deaths from same-side cascades with a joint outcome head, checking whether role pooling gains survive a matched nonlinear direct control. Offline development only. Validation and independent confirmation closed.

## Does the two-second model learn exchange order?

Use the same 7,495 development triggers and current-state features. Label the first two deaths through +128 ticks or round end. Outcome codes 0–7 are none, friendly only, opposing only, FF, FO, OF, OO and tied victims. Friendly is relative to the trigger killer. Of 364 opposing-side sequences, 227 had the first attacker killed by someone on the first victim's side. The later responder audit below finds only 224 with a different living teammate. The counts file retains the broader side-based linkage. See development/worldlinksequence16_counts.csv.

- Nested eight-class softmax achieved series Brier .450806 versus .554249 for training frequencies. To isolate order, preserve total mixed-sequence probability and redistribute it according to the training split's weighted FO/OF proportions. This simpler control improved Brier by .000298/.000310/.000397 on series/maps/teams. All three paired series intervals exclude zero. The overall sequence score masks a failure to estimate order.
- Compare matched 32-unit nonlinear winner heads over three initializations with direct inputs alone, auxiliary sequence supervision, predicted probabilities, or both. Ordered probabilities failed to beat splitting FO/OF mass equally. Combining predictions with auxiliary supervision scored worse than auxiliary supervision alone on all three splits, clearly so on maps. The direct logistic model beat the joint neural head by .001951/.002934/.002457. Adding sequence forecasts to that logistic model also failed to improve it.
- Predictions entering winner training come from inner series folds. All heads use equal total weight per round. Sequence and winner Brier measure different outcomes. See development/worldlinksequence16_scores.csv.

Next factor the exchange into a first victim and a conditional response. Test whether the identity of the potential returning player adds information beyond training order frequencies while retaining no-event cases. Offline spectator development only. Validation and independent confirmation closed.

## Predict the responder before the next kill is known

At 7,495 development triggers, enumerate 191,178 live opposing ordered pairs A→B and 549,984 candidate replies C→A by another living teammate of B. Both events must be the next two distinct, untied deaths within two seconds of the trigger and through round end. The prior audit's 227 side-linked sequences included two replies attributed to B and one attributed to someone already dead at the trigger. That leaves 224 living teammate returns. Retain all rows. Ten first pairs outside the live candidate set contribute to the residual class.

Train the conditional response model on observed first pairs in training series only. At inference multiply each hypothetical first-pair probability by its conditional response probabilities and sum over pairs for the named responder forecast. Include residual probability for no eligible chain. Equal round weight for scoring, with 3,000 paired series bootstrap draws.

- Compared with a model using first-pair context and responder distances, adding responder identity relative to the trigger killer, health, equipment, recent fire, readiness and directional aim reduced named Brier by .000670/.000668/.000595 on series/maps/teams. Compared with allocating the same return probability uniformly among eligible teammates, reductions were .000400/.000402/.000375. Rotating allocations among live teammates also worsened every split. All nine intervals exclude zero.
- Exact three-player branch Brier also improved over all three controls on each split. Series named Brier was .048399 versus .051077 for always predicting no return. Order versus training frequencies remains uncertain on series and teams.
- As a conditional diagnostic only, given the actual A→B and a known return with multiple candidates, the right responder scored highest 161/208 times on series and 158/208 for the distance model. These counts cannot measure prospective call precision. See development/worldlinkreply16_scores.csv.

Next test first-call calibration and warning time across all rounds before using this for offline commentary. No round-winner or causal claim. Validation and independent confirmation closed.

## How early can a spectator call a linked exchange?

Apply fixed probability cutoffs from 2.5% through 20% to held-out development forecasts at 7,495 triggers in 1,779 rounds. Keep the earliest qualifying call per round, including misses. The 224 qualifying returns occupy 194 rounds. Test any linked return, the named responder and the exact attacker, victim and responder. See development/worldlinkpreview16_scores.csv.

- At 10% on held series, any return got 60/396 right, naming the responder got 16/106 and the exact sequence got 13/93. The latter had 80 false calls, 14.9 expected successes and 14.0% precision (series bootstrap interval 7.4–21.1%). Exact calls got 14/87 on maps and 14/94 on teams.
- Median correct series lead was 1.0 second to the return but only .188 seconds to the opening death. Twelve exact calls gave half a second before the return, two before the opening death. Seven had prior damage involving the attacker and either other participant in the preceding second.
- At that cutoff no correct exact call on any split preceded first recorded damage on either link by half a second with no such prior damage. The clean warning measure requires an observed damage event by the opening death. A demo damage clock cannot establish when players perceived one another.

Use for retrospective study only. Next distinguish anticipating a fight from predicting its resolution by scoring a new return forecast at the first observed damage tick. Include damage exchanges without a kill. No winner claim. Validation and independent confirmation closed.

## Start at fresh nonlethal damage

Use 10,981 preplant injury episodes in 1,784 development rounds with both participants alive at the damage tick. The victim has had no opposing firearm injury for 64 ticks. Multiple episodes can occur per round. Preserve 692 episodes with no live helper and 1,812 with no death through two seconds or round end.

Forecast which living teammate kills the attacker as the first subsequent death (439 cases), or as the second immediately after that attacker kills the injured player (595). All other paths, including ambiguous death ticks, are residual outcomes. Fit competing player and path probabilities from the reported hit, updated health and current demo state.

- Adding helper sight and aim in both directions to distance, readiness and fight context reduced joint Brier by .010126/.010420/.010179 on held series/maps/teams. All paired series intervals exclude zero. Recent helper fire, step emissions and damage added no clear gain. Emission does not establish audibility.
- At the first 20% crossing in each round per task, held series intervention calls scored 108/348 with .250s median lead. Trade calls scored 85/361 (104 expected), covering 85 of 510 positive rounds. Of those 85 correct calls, 59 were half a second ahead of the return but only six ahead of the first death by that margin. Simultaneous crossings use the highest confidence.
- Adding nested response probabilities to an injured-team winner model with pooled candidate features and team resources changed Brier by −.000010/+.000009/−.000008. All intervals include zero. See development/worldinjurylink16_{scores,calls}.csv.

Next test the injured player's own counterfire and disengagement as competing alternatives to teammate intervention. Offline spectator development only. Validation and independent confirmation closed.

## Does the injured player reach cover before firing?

Among 6,931 fresh nonlethal injuries across 1,692 rounds, require an initially clear shooter-to-victim ray after smoke and flash screening. At +8, +16, +24 and +32 ticks require both head and torso rays blocked by geometry from both the actual shooter position and the original one. Credit cover at the second consecutive blocked sample while both players are alive and before plant or round end.

- Cover came first 312 times, a victim gunshot 4,558 times, either participant's death 1,779 times, and a plant or round end six times. Another 276 resolved none of these by half a second. Fire takes precedence over cover on four tied clocks. Separately, 2,844 injured players and 340 teammates damaged the attacker with a gun within 32 ticks through either participant's death and strictly before plant or end. These outcomes can overlap. Both labels were independently checked against log entries after correcting a missing-event sentinel error.
- Project the victim's preceding eight ticks of planar movement, capped at 35 units per step, from the injury pose. Compared with perpendicular probes, adding forward probes reduced series cover Brier from .037537 to .032704 (12.9%). Map and team reductions were .005189 and .005120. Real motion also beat reversed motion and a live teammate's displacement across splits. All nine paired series intervals exclude zero. This tests short-term trajectory continuation and cannot establish a conscious decision to retreat.
- Nested forecasts for the five outcomes changed winner Brier by −.000188/−.000019/−.000201 versus matched direct inputs. Only the team interval excluded zero. See development/worldinjuryescape16_scores.csv.

Next distinguish sustained cover from a quick reappearance with the original shooter held fixed and measure advance warning from the injury tick. Offline spectator development only. Validation and independent confirmation closed.

## Does cover last through one second?

After the second blocked sample, check every eight ticks through injury +64. Stop at the first geometric opening from the original shooter position, the actual shooter position, or both. Death, plant, round end and missing poses have priority. Of 312 cover events, 227 remained blocked at every subsequent sample, 24 opened only from the original angle first, 16 only from the moving shooter first and 17 from both simultaneously. Another 27 ended with a death and one with plant or round end. These samples cannot establish continuous concealment or an intentional re-peek.

Keep all 6,931 injury observations for forecasting. Compare direct logistic estimates against predicted initial cover probability multiplied by either a training-fold rate or a conditional model trained only on training escapes. Neither learned approach reliably beat the rate control for either opening definition. On held teams, the rate control scored better for sustained cover than both learned variants. Forward motion improved sustained-cover Brier versus perpendicular probes by .002176/.002554/.002011 across series/maps/teams. This appears largely attributable to predicting initial cover.

For the first 40% motion forecast per round on held series, initial cover was correct 76/127 times (75 expected), with 26 correct calls at least .25 seconds before the first blocked sample. Sustained cover was correct 42/72 times. Median entry lead was .125 seconds for both. At 5% only 7/97 original-angle reopening calls were correct. See development/worldinjuryreopen16_{scores,calls}.csv.

Next update at confirmed cover and test whether braking and a turn back toward the exposed position help predict an opening, using only history through confirmation. Offline spectator development only. Validation and independent confirmation closed.

## Reopening from confirmed cover

worldinjurybrake16.py resets the forecast clock to the second blocked sample. Within the next 32 ticks across 312 cases in 269 rounds, 241 stayed blocked, 24 ended with a participant death, one with plant/end and 46 first opened (21 original shooter position only, nine moving shooter only, 16 both). These are sampled static-map rays. Smoke, attention and intervening changes between samples are unresolved. Deceleration may reflect damage.

Series-disjoint round-weighted Brier for either line opening fell from .11422 with speed, distance, shooter speed and state to .11305 with braking, .11120 with braking and direction, or .10601 projecting the injured player's last 125 ms displacement through four steps against both frozen viewpoints. The projection gain vs base was .00821 (paired series bootstrap 95% interval .00322 to .01422), .00769 on map refits and .00615 on team refits. It beat a live teammate substitution across all three. Reverse-motion differences were uncertain on map and team refits. For the moving shooter line alone at first opening, series Brier fell from .06816 to .06357.

At 20%, first projection alerts found 12 of 43 positive rounds with 13 false alarms and 7.14 expected hits. Eleven hits led by just .125 s. A follow-up refit targeting first openings 16–32 ticks ahead retained earlier events as competing negatives. Only 25 positives remained. Series Brier .06959 vs .06989 for training prevalence was inconclusive and 29 of 30 alerts at 10% were false. See development/worldinjurybrake16_{scores,calls}.csv.

Use for offline replay localization only. No inference of deliberate re-peeking, actual perception or round impact. Next test whether teammate pressure and shooter aim changes precede delayed openings in a broader cover cohort. Development only. Validation and independent confirmation closed.

## Shooter aim and pressure at confirmed cover

worldinjurypressure16.py includes the 297 additional cases where the injured player fired between injury (exclusive) and confirmed cover (inclusive). The event log independently reproduces the original 312 quiet cases. Of 609 cases across 476 rounds, first geometric opening of either line came 250–500 ms later in 57/297 firing cases and 25/312 quiet cases. Earlier openings remain competing negatives. Firing need not target the shooter.

Removing that firing indicator from the movement and state model worsened delayed Brier from .108924 to .110655 on held-out development series. The paired series bootstrap interval for the difference was −.000809 to .004201. Map and team refits also favored the indicator by .001666 and .001084 with intervals crossing zero. The raw association overstates the evidence for incremental prediction.

Only 47 cases gave the shooter an unobstructed static ray to a live teammate of the injured player after estimated smoke and flash filtering. In 21 a teammate on that line had fired during the window. Adding teammate pressure and shooter aim change gave .10886 against .10892 for base. Freezing aim 125 ms earlier at current positions gave .10865. A live teammate angle substitution was possible in 587 cases. No reliable aim advantage. At 20% base caught 20 of 79 positive rounds with 71 false alarms, 23.16 expected hits and median .375 s lead. Adding pressure and aim change caught 17 with 73 false alarms.

See development/worldinjurypressure16_{scores,calls}.csv. Offline spectator development only. No inference of attention, hearing, intent or causal round advantage. Next test whether recent firing predicts who deals subsequent damage or survives, including cases without a reopened ray. Validation and independent confirmation closed.

## Cover against one player leaves other angles open

worldinjuryrisk16.py follows all 609 confirmations for one second, strictly before plant/end. First opposing gun damage to either participant through the first participant death came from the original shooter (79), a different opponent hitting the injured player (34, CSV flank, regardless of direction), the injured player hitting back (45) or a teammate hitting the shooter (33). One tie across categories counts as a competing outcome, and 417 had no qualifying hit. Track each all-cause death separately even after the other dies. There were 77 injured player deaths and 47 shooter deaths. A phase stop within one second in 25 cases limits survival interpretation.

Adding other opponents' estimated lines, aim and recent firing to movement and player state improved series-disjoint Brier for a different opponent hitting first from .04975 to .04238 (14.8% relative, paired series bootstrap gain .00231 to .01225). Map and team refit gains were .00758 and .00801. Line and firing alone reached .04387. Aim's incremental advantage over line, live teammate angles or 125 ms older angles remained uncertain. The injured player's own firing indicator added little across all six tasks. Death Brier fell from .11516 to .10886 for the injured player but its series interval crossed zero.

At 20% the different-opponent model caught 9 of 33 positive rounds with 10 false alarms and 7.30 expected hits. Median lead was .109 s, with only three hits at least .25 s early. The injured death model caught 32 of 76 rounds with 64 false alarms and .203 s median lead. See development/worldinjuryrisk16_{scores,calls}.csv.

Offline spectator development only. Static lines with smoke and flash estimates cannot establish perception. No round winner or causal claim. Next test forecasting secondary attackers from the initial hit across all injuries without selecting on future cover, with later hits separated from immediate danger. Validation and independent confirmation closed.

## Secondary attackers at the injury tick

worldinjurycrossaim16.py starts at 10,981 fresh nonlethal preplant injuries across 1,784 development rounds, including blocked pairs and no helpers. No subsequent cover requirement. Apply the same one-second first damage and death rules as worldinjuryrisk16. There were 132 cross-category ties, 773 phase stops within horizon and 367 first hits by a different opponent on the injured player. The late target counts 116 such hits 16–64 ticks out and keeps earlier hits as competing negatives.

Against the direct injury model with additional opponent proximity and recent gunfire and footstep cues, estimated other enemy lines, aim, readiness and firing reduced round-weighted series Brier for secondary hits from .03099 to .02759 (paired series bootstrap gain .00203 to .00475). Map and team refits improved .00356 and .00342. Line features alone reached .02878 and swapping aim among other live attackers .02859. Freezing angles 125 ms earlier reached .02793, with uncertain difference. Alternative targets plus aim change added little. Injured death Brier improved .19952 to .19687.

At 20% the first alert caught 125 of 315 positive rounds with 248 false alarms, 143.6 expected hits and .094 s median lead. Only 18 correct alerts led by at least .25 s. A separate late model barely changed .00889 to .00887 and got 8/85 right at 10%.

Direct injured-team winner Brier worsened .151111 to .151366 (paired interval for increase .000054 to .000496), also worse on maps and teams. Keep these features out of that winner head. Next compare predicted transition bottlenecks against matched direct and auxiliary heads. Demo cues and estimated lines do not establish perception or causality. Offline spectator development only. Validation and independent confirmation closed. See development/worldinjurycrossaim16_{scores,calls}.csv.

## From secondary damage to round value

worldinjurycrossvalue16.py uses the same 10,981 injuries and choice features. Model eight joint states over the next second from secondary first damage, injured death and shooter death. Include no event. Train direct, auxiliary and integrated networks on identical round weights and folds, width 32, 48 steps and seeds 16–18. Auxiliary training predicts the states alongside the winner. The integrated head also conditions its winner logit on realized net casualties in training and averages conditional probabilities over predicted states at test. A common state path remains, so this tests integration with direct context. No realized future inputs enter held-out forecasts.

Series winner Brier was .154208 direct, .152557 auxiliary and .152370 integrated. The difference versus auxiliary was uncertain (paired series bootstrap −.000543 to +.000169). Hard selection of one state worsened Brier to .158230. Using mean casualties inside the sigmoid gave .152985. Breaking state dependence while preserving individual marginals gave .152519. The secondary damage bit affects training but only casualties change conditional value in this head.

A matched logistic winner reached .151296. Reusing the neural state probabilities with a logistic conditional winner reached .151015, a small gain with interval −.000224 to +.000793. Map and team refit gains were .000627 and .000509. Giving each state a separate conditional offset reached .151042 on series. No reliable evidence yet that secondary damage needs its own value beyond casualties. See development/worldinjurycrossvalue16_scores.csv. Secondary rows score damage and all other rows score wins.

Next isolate the secondary label by training casualty-only vs secondary-aware forecasts for the same conditional logistic head, then test ordered trades. Offline spectator development only. No causal interpretation. Validation and independent confirmation closed.

## Which combat labels help the winner forecast?

worldinjurycrosstrade16.py holds architecture, eight logits, seeds, inputs, folds and weights fixed. For casualty-only training sum the two probabilities per casualty outcome before scoring log loss. Compare full supervision using secondary first damage or an immediate trade. Of 491 injuries with both participants dying within one second before phase stop, 266 had the shooter kill the injured player followed immediately by a different teammate of the injured player killing the shooter. Require distinct timestamps and no tied or intervening deaths. This is a narrow trade definition.

Using identical logistic conditional values, series winner Brier was .151101 for casualty-only, .151015 with secondary damage and .151094 with trades. Both improvements were uncertain. Four-class casualty Brier actually worsened from .519602 to .522173 and .521624 respectively. Trade supervision did improve the neural auxiliary winner from .152932 to .152384 (paired series gain .000046 to .001058), still behind the simpler logistic baseline .151296. The integrated trade network reached .152237 vs direct neural .154208, with uncertain gain over auxiliary.

Score only the both-dead trade cell for alerts. Summing every trade cell includes impossible states. Restricting it reduced series trade Brier from .022219 to .022183 against .023600 for training prevalence. Gains against prevalence held across team and map refits. At 20%, first alerts found 25 of 254 positive rounds with 111 false alarms, 35.39 expected hits and median leads .141 s to first death and .500 s to trade completion. Only five correct calls led the first death by .25 s. No live advice.

See development/worldinjurycrosstrade16_{scores,calls}.csv. Next factor trade probability into the probability of both deaths and the conditional probability of an immediate return, with directed teammate readiness. Development spectator analysis only. No causal claims. Validation and independent confirmation closed.

## Which teammate returns the kill?

worldinjuryhelperfactor16.py fits a conditional logit over living helpers and no trade from the injury tick. The direct model trains on all 10,981 injuries. The factorized model trains helper selection on the 491 both-death cases within training folds, including nontrades. It multiplies conditional probabilities by forecast both-death risk for every held injury.

Among 247 observed immediate trades with multiple eligible helpers, the direct model ranked the actual responder first 217 times on series, 214 on maps and 217 on teams. Identity Brier on series fell from .35629 with spacing and health to .18306 with sight, aim, readiness, closing movement and recent cues. Swapping aim angles among living helpers worsened Brier to .29261 (paired series loss .07565 to .14349), with similar damage on map and team refits. Freezing angles 125 ms earlier gave .19499 but 220 correct rankings. Removing or reassigning gunfire, step and damage history showed no reliable loss. Identity scores condition on an actual trade and normalize over eligible helpers.

Trade occurrence remains hard. Series Brier was .02244 direct vs .02260 factorized, difference uncertain. At 20% the first direct alerts per round caught 23 of 254 positive rounds with 93 false alarms, 30.23 expected hits and 21 correct responders. Median lead to first death was .188 s and to trade .453 s. Factorization caught 27 in 119 calls with 22 correct responders. See development/worldinjuryhelperfactor16_{scores,calls}.csv.

Next predict the initial shooter kill and the conditional response separately, with competing deaths and time remaining. Offline spectator development only. Demo cues do not establish perception or causal effects. Validation and independent confirmation closed.

## Forecast the kill before the trade

worldinjurykillclock16.py forecasts the chance of the shooter killing the injured player on a unique death tick before the shooter dies, plant or round end. From 10,981 injuries, bins 1–15, 16–31 and 32–63 ticks contained 1,866, 1,602 and 796 finishes with 142, 96 and 28 immediate trades by tick 64. A finish on tick 64 leaves no time. Earlier unrelated deaths are allowed. Train helper and no-return probabilities within each bin, then average over predicted times and multiply by predicted finish probability. Every held injury uses injury-time inputs only.

Trade Brier fell to .02189 from .02232 for a direct helper model with the same input information (paired series bootstrap improvement .00006 to .00077). Map and team gains were .00041 and .00054. Using training time frequencies instead gave .02197 and fitting one helper model across all finishes gave .02198. The extra gain from timing was uncertain.

Separate helper fits ranked 220/247 actual multi-helper trades correctly. Sharing coefficients with time-specific intercepts ranked 219 correctly and improved identity Brier from .19840 to .18049. At 20% the shared model caught 35 of 254 positive rounds with 100 false alarms, 37.62 expected hits and 31 correct responders. Median lead to the first kill was .156 s with only seven calls at least .25 s early. Median delay between kills was .328 s. See development/worldinjurykillclock16_{scores,calls}.csv.

The previous helper study reproduced byte-for-byte. Next test an update at the observed first kill, accounting for changing helper sightlines and the remaining time against the original forecast. Offline spectator development only. No inference of actual perception or causal effect. Validation and independent confirmation closed.

## Update when the shooter finishes the injured player

worldinjurylandmark16.py conditions on 4,263 observed kills. One of 4,264 qualifying kills lacked a living shooter in the last available pose. Excluding it retained all 266 trades. All models use the same surviving helpers, elapsed time and sample age. Use the latest pose at or before the kill (median age four ticks), remove deaths through that tick and keep the original deadline of injury +64 (median 45 ticks remaining). Earlier unrelated deaths are allowed. The target remains an immediate teammate return before any intervening death or phase stop. These scores concern a different population from injury-time alerts.

Updating pose, readiness, health, estimated lines and recent events improved trade Brier from .04781 with injury features to .04412 (series bootstrap gain .00237 to .00499). Map and team refits gained .00386 and .00284. Swapping living helpers' view angles worsened series Brier to .04762. Updating geometry and player state while retaining injury-time event cues achieved .04422. Refreshing recent events hurt on team refits and worsened responder identity Brier on series from .17353 to .18130 across 245 trades with multiple helpers.

At 60% the full update caught 26 of 254 positive rounds with 11 false alarms and 25.85 expected hits. It identified 25 correct responders. Median lead was .195 s and only 11 correct calls led by at least .25 s. At 40% it caught 69 with 49 false alarms, median .266 s. See development/worldinjurylandmark16_{scores,calls}.csv.

Next test a second update 125 ms later among unresolved cases and count trades lost to waiting. Offline spectator development only. Estimated lines and demo events cannot establish perception or causal impact. Validation and independent confirmation closed.

## Should a replay alert wait 125 ms?

worldinjurywait16.py starts with the same 4,263 kills across 1,614 development rounds. At eight ticks remove any intervening death, plant, round end or exhausted injury +64 deadline. Waiting leaves 4,088 opportunities and misses 32 of 266 trades. Every later prediction uses the latest pose available by the alert tick. No time is added to the original deadline.

Among unresolved cases, refitting on refreshed inputs reduced series Brier from .04261 with kill-time inputs to .04044 (paired series bootstrap gain .00108 to .00324). Gains were .00205 on maps and .00231 on teams. Refreshed pose with older event cues reached .04065. Adding explicit line openings and closures reached .04059. Neither extra comparison resolved on series.

For the original cohort take only the earliest threshold crossing per round, counting lead from that call. The immediate policy reproduced earlier counts. At 60%, immediate caught 26 positive rounds with 11 false calls and waiting caught 21 with nine false calls. Checking both times caught 34 of 254 positive rounds, with 14 false calls and 33.23 expected hits. It identified 32 correct helpers, median lead .195 s. Only 14 hits led by a quarter second and two by half a second. Checking both also added correct and false calls on map and team refits. These are fixed thresholds with unequal alert budgets.

Keep the early opportunity for offline replay review. Next compare policies at training-selected false alert budgets and test predicting trades that still have at least .25 s of lead. Spectator development only. No perception or causal claims. Validation and independent confirmation closed. See development/worldinjurywait16_{scores,calls}.csv.

## Named alerts under a fixed training error budget

worldinjurybudget16.py uses three inner series folds inside each outer training set. Select the cutoff on highest individual helper probability that maximizes correct names at least 16 ticks before the trade under one, three or five unsuccessful calls per 100 original eligible rounds. No trade, wrong name and correct but late all consume the budget. Silence consumes none. Replay the earliest crossing per round, with one shared cutoff for the two-clock policy. Outer evaluation uses frozen cutoffs. A separate early target treats returns less than .25 s from each clock as negatives. The common denominator retains all 1,614 rounds including 179 with a trade far enough from the kill.

At three failures per 100 training rounds the immediate all-trade model delivered 24 timely names in 75 calls on held series. Six led by at least .5 s. Of the rest, 28 had no matching trade, one named the wrong helper and 22 arrived late. Actual failures were 3.16 per 100. Waiting 125 ms delivered eight timely names at 3.10 failures per 100. Checking twice gave 19 at 3.22, a difference vs immediate of −.31 timely calls per 100 (paired series bootstrap −.63 to 0). Map and team refits gave 21 timely immediate names each vs 18 and 16 checking twice. The early target gave 22 timely immediate calls on series at 3.53 failures per 100. Training budgets do not guarantee equal realized error rates.

See development/worldinjurybudget16_{scores,calls}.csv. Scores compare against immediate all-trade alerts at the same training budget. Expected counts use each training target. Next test a descriptive call about a teammate already covering the angle versus predicting a specific future kill, with lead measured to first damage. Spectator replay development only. No player advice or causal inference. Validation and independent confirmation closed.

## Other threats and first return damage

worldinjurycovercall16.py follows 4,263 shooter finishes. Count the first positive opposing firearm damage to the shooter strictly after the kill through the next death tick, bounded by injury +64 and strictly before plant/end. There were 523 unique first responders and one tied episode counted as no unique response. Of 266 immediate trades, 118 had earlier teammate gun damage, 146 first took it on the lethal tick and two had none in the window.

Series Brier for a unique first hit fell from .08874 with state, distance and readiness to .06513 with estimated lines, aim and recent events. Swapping helper view angles gave .07283. Adding each helper's strongest aim alignment to a different opponent on an estimated clear line gave .06445. That improvement held on map and team refits. It also beat a live teammate's alternate alignment and a binary alternate line across splits. Trade Brier barely changed (.04412 to .04411).

For a descriptive spectator cue, select the first ready helper within five degrees of the shooter on an estimated clear line per round. Of 211 selections, 149 preceded a unique first hit, 135 by that helper, and 81 preceded trades. The alternate-target damage model at 60% also made 211 calls, with 155 hits against 165.68 expected and 143 correct names. Median hit lead was .156 s and 42 names led by at least .25 s. Describe the sampled angle only. Neither sample proves attention, readiness to shoot immediately or a future trade.

See development/worldinjurycovercall16_{scores,calls}.csv. Angle cutoffs are degrees, other cutoffs probabilities. Next predict which of several enemies a helper attacks and test whether that movement of aim changes the forecast of survival. Offline spectator development only. Validation and independent confirmation closed.

## Each surviving teammate's first target

worldinjurytarget16.py scores 12,351 helper observations at the shooter finish. Weight helpers equally within each kill and eligible kills equally within rounds. Follow each helper independently through injury +64, strictly before plant/end and through their death tick. Of 815 unique first firearm hits, 568 targeted the original killer. Two tied cases join no unique hit. Other deaths do not stop this target.

Series multiclass Brier including no unique hit fell from .095643 with state, geometry and cues to .083559 with both aim directions (paired gain .008724 to .015829). Map and team gains were .011899 and .011970. Rotating helper angles among live teammates gave .092409 and freezing them 125 ms earlier gave .086867. Reciprocal aim added uncertain gain beyond helper aim alone. Conditional on hitting with multiple enemies alive, top choice matched 727/798 vs 634 with baseline. Only 42 had multiple estimated clear enemies, with 33 correct. At 60% the first named pair alert per round hit 178/247 against 189.12 expected, including 21 hits on another enemy. Median lead was .156 s and 55 led by .25 s.

**Terminal death audit.** The strict pre-end label had 249 helper deaths, zero in 557 last-player cases. Including the exact round-end tick while retaining the plant boundary raised this to 280 deaths, 29 among last players. The apparent advantage of swapped angles fell from .000452 to .000031 on series and became uncertain across all splits. Controlling for surviving teammate count and solo interactions also reduced the anomaly. No reliable survival benefit from adding helper aim. Treat pre-end labels as event-before-stop forecasts. Use the inclusive endpoint for elimination risk and recheck terminal damage next.

See development/worldinjurytarget16_{scores,calls}.csv. Spectator development only. Estimated lines and shot events do not establish perception, intent or causality. Validation and independent confirmation closed.

## Include terminal eliminations when scoring the teammate return

worldinjuryterminal16.py freezes the same 4,263 shooter finishes and living helpers. Include the exact round-end tick through injury +64, still strictly before plant. Require a unique next death for a trade and unique first opposing gun damage source through that death for damage. Three next kills credited to the already dead victim remain outside living teammate trades. The strict reproduction matched previous trade actors and first alert aggregates.

Unique return damage rose from 523 to 528 and immediate trades from 266 to 278. All additions occurred among 152 cases with the shooter alone on their side. Strict timing excluded all 12 trades in that subgroup. Earlier results retain their before-end meaning.

Score every model against inclusive labels. Refitting with the final tick lowered series trade Brier from .045302 to .044986 (paired series bootstrap gain .000050 to .000565). Map and team gains were .000261 and .000254. Expected trade counts moved from 260.8 to 272.5 against 278 observed. At 60% series alerts caught 33 of 266 positive rounds with 13 false calls and 32 correct names. Median lead .266 s. None of those 33 were terminal trades. Adding shooter-side survivor count and solo interactions caught two terminal trades but overall gains were uncertain. Accounting for alternate opponents' alignment improved first damage from .065144 to .064506 with little trade change.

See development/worldinjuryterminal16_{scores,calls}.csv. Next apply the inclusive endpoint to injury-time casualty forecasts and test winner integration, keeping phase stops explicit. Spectator development only. No inference of player perception or causal impact. Validation and independent confirmation closed.

## Terminal casualties and round value from the injury tick

worldinjuryendvalue16.py retains 10,981 preplant injuries with both participants alive. Include the exact end tick for the one-second casualty target, still strictly before plant. Every changed event timestamp equals the remaining round ticks. Injured deaths rose from 4,890 to 5,333, shooter deaths from 2,934 to 3,128 and linked trades from 266 to 278. No origin was at round end. Within 64 ticks 692 rounds ended before plant across injury observations, including 213 injured-side wins (repeated rounds allowed).

Evaluate both boundaries against inclusive casualties and trades. Series four-state casualty Brier improved from .580352 to .527632. Trade Brier gain .000095 remained uncertain. With predicted casualty probabilities and conditional logistic values, injured-side winner Brier improved from .151094 to .150876 (paired series bootstrap gain .000019 to .000415). Map and team gains were .000260 and .000281. The original strict hybrid reproduced on all splits. An explicit trade coefficient added little. Inclusive neural integration reached .152326 vs .152463 auxiliary and .154208 direct.

Replace trade supervision with whether the round ends before plant within one second. Give that branch its own intercept and net casualty effect in the conditional logistic fit. Only predicted branch probabilities enter held-out winner scores. Series Brier .150756 vs matched direct logistic .151296 (gain .000540, interval .000020 to .001073), maps .154343 vs .155205 and teams .152269 vs .153024. Versus the inclusive trade hybrid the extra .000120 on series was uncertain. Exploratory development comparisons share data and do not adjust for model selection.

See development/worldinjuryendvalue16_scores.csv. Next separate terminal wins and losses from continuing states and compare with a last-survivor-aware direct control. Offline spectator development only. No causal inference. Validation and independent confirmation closed.

## Imminent outcome versus continuing play

worldinjurybranch16.py separates terminal wins and losses from four continuing casualty states. An ending is round end within 64 ticks before plant. Earlier plants join continuation with participant deaths counted only before plant. Classify the injured side's result within endings and fit continuing value on training continuations only. At test sum predicted immediate win mass and four continuation probabilities times conditional values. The simple control pools continuation. The explicit control reproduces the previous learned terminal offsets. Solo adds last-survivor and duel flags plus HP interactions to both direct and transition models.

On development series, solo improved one-second ending Brier .025913 to .022712 with similar improvements on map and team refits. At 80% the first solo forecast of both the ending and winning side caught 132 of 520 positive rounds with 25 false calls and 134.97 expected successes. Plain caught 110 with 25 false calls. Median solo lead was .203 s and 60 correct calls led by .25 s or more.

Eventual winner improvements were smaller. Plain branch .150726 vs previous explicit .150756 was unresolved. Solo branch .150743 vs solo direct .151052 gave a paired series gain interval of −.000211 to .000837. Map and team gains were .000657 and .000594. Using solo only for terminal forecasts with plain continuation gave .150767. No clear evidence that better ending forecasts improve overall winner Brier over the earlier hybrid.

See development/worldinjurybranch16_{scores,calls}.csv. Next test longer lead by moving the forecast back before the first injury, with a trigger defined without future damage. Offline spectator development only. No causal interpretation. Validation and independent confirmation closed.

## Last survivor forecasts before new damage

worldsoloclock16.py takes 2,096 regular development pauses from 790 preplant rounds with one or both sides down to a single survivor and no opposing gun damage in the prior 32 ticks including the clock. Independently checked event logs. No future hit required. Score three outcomes at one and two seconds, T or CT victory before plant, or neither. This is a different task from binary eventual winner prediction.

Two-second series multiclass Brier fell from .27266 with team strength, time and proximity to .22742 with demo emissions, estimated sight, aim and projected lines (paired series gain .02504 to .06487). Map and team gains were .04643 and .04524. Current aim beat teammate angles by .00927. Motion vs reverse remained uncertain. One-second Brier fell from .14656 to .11959.

At 40% the first two-second call caught 90 of 227 end rounds with the correct side, 80 false calls and 104.28 expected successes. Median end lead was .781 s. All 90 had subsequent opposing gun damage and 40 gave at least .5 s before the first such damage. Fitting equal weight per clock instead of per round caught 71 with 50 false calls and 72.47 expected, with worse round-weighted Brier .23232. Threshold counts are exploratory and budgets differ.

See development/worldsoloclock16_{scores,calls}.csv. Next distinguish a dangerous engagement from a likely round-ending one by jointly forecasting first contact and survival. Offline spectator development only. Quiet damage history does not establish lack of awareness. Validation and independent confirmation closed.

## Who hits first and whether the last player survives

worldsolocontact16.py follows 2,233 last-player observations at 2,096 quiet preplant clocks. In 137 duels score each perspective with half weight. Equal weight per round. Within two seconds through round end but strictly before plant, 121 observations dealt the first opposing gun damage, 266 took it and 1,846 had no unique direction, including two ties. There were 227 last-player deaths, 241 ending observations and 103 plants within horizon. A plant stops the death forecast. Eventual winner remains a separate label.

Series three-class first damage Brier improved from .383341 with team state and proximity to .311989 with estimated sight, aim, emissions and motion. Death Brier improved from .133794 to .111875. Averaging conditional death probabilities over forecast first damage directions gave .110226 vs .111681 for the matched direct model including secondary angles. That incremental gain was uncertain across splits. Hard selection worsened it to .129907. At 40% integrated alerts caught 91 of 227 positive rounds with 78 false and 103 expected hits. Median warning .766 s with 40 correct calls at least .5 s before the next gun hit.

Eventual solo winner Brier barely changed with contact integration (.030606 vs .030596). The low absolute score reflects few solo wins against multiple opponents. Averaging both perspectives in 1v1 so probabilities sum to one improved .030606 to .030265 (paired series gain .000177 to .000532), with gains across map and team refits. This consistency correction mechanically removes disagreement. The comparison against side and player counts alone (.032062) remains uncertain on series. No claim of better clutch understanding from consistency alone.

See development/worldsolocontact16_{scores,calls}.csv. Next test paired side-consistent forecasts across broader team sizes, applying the same correction to direct and transition controls. Offline spectator development only. Demo evidence does not establish perception or causality. Validation and independent confirmation closed.

## Paired round forecasts across all team sizes

worldpaired16.py uses 23,509 preplant observations in 1,811 development rounds after half a second without opposing gun damage. Each round carries equal total weight. Both perspectives stay together in every split. Align and average their winner probabilities for every model. The resulting Brier reduction equals one quarter of squared deviation of their sum from one, verified per observation. Direct prediction improved mechanically from .173150 to .173104 on series.

Predict whether each side loses anyone and whether either loses multiple players over two seconds, stopping before plant and including round end. Only training uses realized events for conditional winner fitting. The integrated neural model scored .174146 against .173104 direct, worse by .001042 (95% series bootstrap interval .000501 to .001583, 3,000 draws). Map and team refits also favored direct by .001095 and .000840. Auxiliary training alone scored .174162 on series. Integrating predicted casualties did little to recover that deficit.

With the same aligned event forecasts, adding numerical advantage interactions for one-for-one and two-sided multiple losses plus a separate one-sided multiple loss effect to a logistic winner model moved series Brier by +.000001. Even at unequal strength with at least two alive each side (7,999 observations), delta was −.000009 (−.000104 to +.000079). Just 212 observations had exactly one death each. These need not be linked trades. The model pools player cues into side summaries and cannot establish individual reactions or causality.

See development/worldpaired16_scores.csv. Next condition on the first kill and distinguish a teammate killing the original killer from an unrelated reply, with a live teammate swap control. Offline spectator analysis only. Validation and independent confirmation closed.

## Who answers the first eligible gun death?

worldrevenge16.py selects the earliest eligible preplant gun death per development round then requires at least two survivors on each side. Over 1,779 rounds, predict the next death through two seconds or round end, allowing a subsequent plant. Living opposing pairs compete with no supported kill. There were 225 immediate kills of the original killer, 133 replies against a different target, 312 further kills by the original killer's side and 1,109 remaining cases including two tied next death ticks. This strict adjacency target omits delayed trades.

Series responder Brier including no trade fell from .218552 with proximity, side and trigger role to .186228 with HP, equipment, readiness, aim and estimated lines accounting for smoke and flash. Rotating attacker probabilities among living teammates while preserving each target's total worsened it to .243935. Similar differences held across map and team refits. At the 25% named-player cutoff, 90 of 225 trades were correctly called from 220 alerts (94 expected correct). Four named the wrong player and 126 had no qualifying trade. Median correct lead was .438 s, only 35 correct calls gave half a second. Most false alarms concern whether a trade happens.

Average conditional logistic winner probabilities over forecast branches. Compared with direct logistic prediction from pooled features, series Brier moved from .192054 to .191160 (paired series bootstrap delta −.000895, 95% interval −.001703 to −.000054). Map and team deltas were −.001294 and −.000958. Pooling both kinds of reply scored .191208 on series. Separating them had no clear additional benefit on any split. The pair model can access detail lost in pooling. Next compare against a direct winner model with the same pair encoder and auxiliary training, and forecast time bins for earlier alerts.

See development/worldrevenge16_{scores,calls}.csv. Offline spectator only. Demo cues cannot establish perceived information, intent or causation. Validation and independent confirmation closed.

## Forecasting a named trade with at least half a second of warning

worldrevstack16.py retains all 1,779 development triggers. Of 225 immediate trades, 148 happened 32–128 ticks later. Model each live attacker and target pair, giving returns against the original killer an extra logit for the later window. Earlier trades and competing kills remain negatives for the named late target. Compare with a direct late responder model using the same responder features and with overall trade forecasts scaled by the training share of late trades.

Series multiclass Brier including no late trade was .146636 versus .151308 direct (paired series bootstrap delta −.004672, 95% interval −.007746 to −.001674) and .156966 scaled. Map and team refits improved over direct by .005253 and .004855. Ranking all out-of-fold forecasts for 100 offline clips found 21 correct versus 16 direct and 11 scaled. Correct calls had median .813 s lead. The model expected 28.4 correct. Twenty trades came too early, three had the wrong player and 56 had no immediate trade. This misses 127 of 148 qualifying events and is unsuitable for confident commentary.

For winner prediction, give a logistic model the same three pair forecast probabilities used for integration. Generate its training features by three inner series folds entirely within each outer training set. Integrated Brier .191160 versus stacked .191751 gave an uncertain series difference (−.001290 to +.000103), though map and team intervals favored integration. Distinguishing revenge from other replies in the stack again gave no clear benefit.

See development/worldrevstack16_{scores,calls}.csv. Next test whether recent aim motion and simultaneous sight of the same opponent separate fast from delayed trades, with live teammate swaps and reversed motion. Offline spectator only. No claims about player knowledge or causation. Validation and independent confirmation closed.

## Motion helps distinguish immediate fights from pauses

worldrevmove16.py uses the same 1,779 triggers and two-second horizon. Estimate horizontal velocity and aim change over the preceding quarter second. Project aim one eighth second and use wall-constrained line tests at .25 and .5 seconds for either or both players moving. Static left and right strafes control for corner proximity. Reverse or rotate velocity and turn among living teammates in separate refits. These are geometrical probes. They do not reconstruct player awareness or feasible routes.

Five-way series Brier fell from .437138 to .427662 (paired series bootstrap delta −.009476, 95% interval −.016444 to −.002651). Map and team refits improved by .009179 and .011261. Motion beat both reversed and teammate-swapped controls across splits. The five series contributions to the reduction were .005012 for no supported next kill, .001627 for trades before .5 s, .000754 for other replies, .002582 for a follow-up by the killer's side and −.000498 for later trades. Only the first two had intervals excluding zero across all splits. Adding another surviving teammate's strongest estimated clear aim at the same target a quarter second before the kill gave no clear gain over individual history.

Named delayed trades remained hard. With 100 series alerts, 21 were correct against 31 expected, 16 too early, two wrong responders and 61 without a trade. Median correct lead .844 s. Conditional winner integration scored .191113 versus .190931 without motion. No clear improvement. See development/worldrevmove16_{scores,calls}.csv.

Next update at .25 s among surviving fights and compare observed aim changes with pre-kill extrapolation at a matched deadline. Offline spectator development only. Validation and independent confirmation closed.

## Updating aim a quarter second after the kill

worldrevupdate16.py retains 1,700 of 1,779 development triggers without death, plant or round end through tick +16. Live masks agree at +8 and +16. All forecasts are conditional on reaching +16. The next kill must occur at +17 through +128 inclusive, subject to round end. Trades from +48 onward leave at least half a second after the update. There were 115 such trades. This changes the population and the labels from the prior study.

Project horizontal position with wall checks and continue the prior quarter-second turn clipped to 35 degrees per axis. Use the +16 smoke estimate in all geometry updates. Series five-way event Brier went from .422644 projected to .416825 with observed position and .397187 with observed position and aim (total delta −.025457, paired 95% series interval −.032578 to −.018132). With observed positions, freezing aim scored .416157, rotating turns among living teammates .417037 and reversing turns .416329. Actual turns beat all three controls across series, map and team refits. Updating posture, flash, HP and weapon readiness together reached .387567. The turn comparison covers both sides. It cannot identify which role supplied the improvement or whether anyone reacted to a specific cue.

Series named delayed responder Brier improved from .121899 projected to .118166 with observed position and aim. The full update got 23 of 100 offline calls right versus 18 projected, with 28 expected, 19 early, four wrong players and 54 without a trade. Median correct lead .797 s. Winner Brier with observed position and aim was .190731 versus .191265 projected (delta interval −.001214 to +.000179). The conditional winner model keeps kill-time features fixed and only changes forecast event probabilities.

See development/worldrevupdate16_{scores,calls}.csv. Next isolate turns by the killer, the killer's teammates and potential traders while controlling for intervening shots and damage. Spectator evidence only. Validation and independent confirmation closed.

## Whose aim changes matter after the kill?

worldrevrole16.py refits all eight combinations of updated turns on 1,700 surviving development triggers. Mask bits 1, 2 and 4 update the killer, the killer's surviving teammates and the victim's surviving teammates respectively. Other angles stay at the kill tick. Hold updated positions, health, readiness, posture, flash and smoke estimates fixed. Control for shot recency on both ends of each pair and directed firearm damage during ticks +1 through +16. There were shots in 1,410 windows and opposing gun damage in 134. The state control omits these event features. Forecast the first subsequent death through trigger +128.

Series five-way event Brier improved from .400209 with frozen aim to .384549 with all turns, versus .401296 with live teammate turns swapped. Adding shots and damage to updated state alone reduced Brier by .003018 (paired series 95% bootstrap interval .000642 to .005280 improvement). Average each role's incremental loss reduction over all six possible role orders. The role_off rows report weighted averages of losses with and without that update. Their differences sum to the full gain per observation.

The victim's teammates accounted for .011723 of .015660 improvement (75%), the killer .002362 and the killer's teammates .001574. The last estimate remains uncertain. Map and team refits also put the victim's teammates first. Group sizes differ and the target distinguishes trades against the killer by timing. These are group contributions to prediction, without individual causal interpretation.

Named delayed responder Brier improved from .121581 to .117348, almost entirely from the victim's teammates. The top 100 series calls still found only 22 of 115 qualifying trades, with 28 expected, 18 too early, four wrong responders and 56 without a trade. Median correct lead .820 s. Winner Brier moved from .191626 to .190998 with a delta interval spanning zero. No reliable round-win gain.

See development/worldrevrole16_{scores,calls}.csv. Next compare updating a single potential trader chosen from pre-kill geometry against a random living teammate and the whole group. Separate shooters from those who have yet to fire. Offline spectator analysis only. Demo events do not establish perception. Validation and independent confirmation closed.

## Which teammate to watch after a kill

worldrevsingle16.py keeps both sides' state, shot and damage controls at +16 and always updates the killer's side. Vary only which victim-side survivors receive updated angles. Rank these survivors using poses 16 ticks before the kill, with the killer identified at the trigger. Of 1,700 development rounds, 1,681 had four candidates, 18 had three and one had two.

Among 199 qualifying trades, the teammate nearest the killer in 3D made 142, versus 105 for the best aim with priority for clear sight and 49.75 expected under uniform selection. For the 115 trades leaving half a second of warning the counts were 79, 53 and 28.75 expected. These are conditional identity counts. They do not predict whether a trade happens.

Updating the nearest player's aim recovered 84% of the series five-way event improvement (.397162 frozen, .386609 nearest, .384549 all). It beat the mean loss of four separately refitted random selections by .007279 (paired series 95% bootstrap interval .004009 to .010420), with similar map and team gains. The added benefit of all over nearest was uncertain on maps and teams. Named delayed responder Brier improved from .121619 to .118068 with nearest. Its top 100 series alerts got 23 right against 28 expected, with 18 early, three wrong players and 56 without a trade. Median correct lead .891 s. Winner gain .000203 remained uncertain.

Only 323 of 6,780 candidate observations had recorded firearm shots during +1 through +16. Updating everyone without those shots scored .386006 versus .396336 for shooters only. Group sizes differ substantially. Only 13 of 115 delayed responders had fired during that window. The silent label refers solely to this gunfire test.

See development/worldrevsingle16_{scores,calls}.csv. Next compare proximity to the victim versus killer and projected access to the firing lane, especially when selectors disagree. Offline spectator evidence only. No inference of actual perception or causality. Validation and independent confirmation closed.

## Firing lanes identify more actual traders

worldrevlane16.py uses the same 1,700 development updates. Match the victim and poses by demo, round row, kill tick and killer. All living players at −16 had a pose at −32. From −16, rank potential traders by clear sight of the killer with smoke and flash estimates, then by earliest projected wall opening at .25, .5 or 1 second, breaking ties by 3D distance to the killer. Move both players with obstacle checks using only −32 to −16 displacement. The projection tests static geometry and does not forecast future smoke. The trigger identifies the two endpoints.

Among 199 observed immediate trades, the firing lane rule picked 160 traders (80.4%), versus 142 nearest the killer, 154 nearest the victim, 155 by summed distance and 147 prioritizing clear sight then distance. Of 42 actual trades where lane and nearest killer differed, lane got 28 right versus 10 (paired series bootstrap accuracy gain 12.5 to 65.8 percentage points). Reversing motion got 145 overall. Reassigning motion among live teammates got 154 and the difference from lane was uncertain on 17 disagreements. These exploratory comparisons condition on a trade happening.

Updating only the lane pick's aim produced no clear improvement over nearest killer in event or winner Brier. For delayed trades it got 21 of 100 series calls right against 28 expected, 16 early, four wrong responders and 59 without a trade. Median correct lead .797 s. Updating both distance picks, who differed in 577 rounds, reduced series event Brier from .386609 for nearest killer alone to .384854, close to .384549 with all potential traders.

See development/worldrevlane16_{scores,calls,disagree}.csv. Disagreement losses are event Brier or conditional identity error, with intervals for model minus reference. Next keep all turns and feed candidate lane timing into the pair probabilities directly. Separate trade occurrence from conditional identity. Offline spectator only. No claims about awareness or causation. Validation and independent confirmation closed.

## Projecting every surviving pair after the turn update

worldrevaccess16.py projects movement from the first 16 ticks after the kill for every living opposing pair. The baseline uses all observed turns, state, shots and directed damage. Add static left and right strafe probes, then wall clearance at .25, .5 and 1 s after the update with both players moving. These are geometry estimates with no future smoke or pose inputs.

Across 1,700 development examples, series five-way event Brier fell from .384549 to .370204 (paired 95% bootstrap reduction .006641 to .022381). Map and team refits improved by .014491 and .015723. Moving both players beat moving only the shooter (.376955), only the target (.378531), reversing motion (.381257) and rotating velocities among teammates (.379699) on series. Predicting no supported next kill supplied .009409 of the .014344 gain.

Sum fast and delayed returns for each candidate and normalize by the total trade probability for conditional identity. Paired resampling divides by actual positive counts in each series draw. Trade occurrence Brier .074859 to .074462 and conditional identity Brier .262140 to .249456 over 199 actual trades both had intervals spanning zero. Named trade Brier including no return was almost unchanged (.157509 to .157553). Winner Brier .190998 to .190988 was also inconclusive.

The top 100 series delayed calls got 17 of 115 correct versus 22 baseline, with 30 expected, 18 early, six wrong responders and 59 without a trade. Median correct lead .766 s. Keep this feature experimental. Next separate whether a fight continues from which side wins it by factoring the next kill into occurrence and conditional pair identity. Compare against the same direct pair model. Offline spectator only. Validation and independent confirmation closed. See development/worldrevaccess16_{scores,calls}.csv.

## Should the model predict a kill separately from its participants?

worldrevgate16.py uses the same 1,700 quarter-second updates and projected pair features. Of these, 592 had a supported next kill. The direct model scores all candidate pairs and the no-kill alternative jointly. The gate replaces only kill probability with logistic regression on feature maxima and means. Choice replaces only conditional pair and trade timing probabilities with a refit on supported training kills, removing the no-event alternative. Both combines those changes. Every held example gets a forecast, including those without a kill. Collapse the two trade times before scoring exact attacker and victim.

The separate occurrence model hurt prediction. Series no-kill Brier rose from .132275 to .139683. With both replacements, five-way event Brier rose from .370204 to .379776 (paired 95% series bootstrap increase .001284 to .017599). Map and team refits worsened by .012232 and .013265. Exact pair Brier including no kill rose from .399322 to .408604. Among the 592 kills, conditional pair Brier barely moved (.654511 to .654751). Winner Brier was also inconclusive (.190988 to .190934). The fully separated model found 18 of 115 delayed returns in its top 100 series calls, against 26 expected, 15 early, five wrong players and 62 without a trade. Median correct lead .734 s.

Keep the joint model. The separate occurrence fit lost the association between features on the same pair during pooling. Next test a learned per-pair score pooled with log-sum-exp, trained on occurrence alone, to isolate that explanation. See development/worldrevgate16_{scores,calls}.csv. Offline spectator development only. No player awareness or causal claims. Validation and independent confirmation closed.

## Keeping matchup features together in kill forecasts

worldrevpool16.py learns a linear score for each directed living pair and pools scores into one kill logit using log-sum-exp. Train on supported next-kill occurrence only. Use a single row per pair, without duplicating delayed return slots. Keep the direct model's conditional attacker, victim and trade timing distribution fixed. Its conditional scores matched within numerical tolerance. Fit each outer fold separately with GPU L-BFGS. Maximum absolute gradient across the 58 fits was below .00003. The objective is nonconvex.

Series five-way event Brier reached .376445 versus .380382 with feature maxima and means. That gain was uncertain on series and map refits. Joint training still led at .370204 (paired series bootstrap advantage .002600 to .010025), with the same direction on map and team refits. Exact pair Brier including no kill was .404647 versus .399322 joint. Winner Brier .191067 versus .190988 remained inconclusive.

Subtracting log pair count scored .376782. Independently shuffling columns within each trigger while preserving their maxima and means worsened this to .396841. Map and team penalties were .018168 and .023684. This control breaks multiple associations including computed feature interactions. Sharpening the pooling temperature to .5 gave no clear gain. The unnormalized model found 19 of 115 delayed responses among its top 100 series alerts against 30 expected, with 18 early, five wrong responders and 58 without a trade. Median correct lead .766 s.

Keep joint training. Next vary supervision on exact pair identity while retaining the same candidate set and timing slots, to distinguish the value of identity labels from the extra return slot. See development/worldrevpool16_{scores,calls}.csv. Offline spectator development only. No causal or player-awareness claims. Validation and independent confirmation closed.

## What exact attacker and victim labels teach the pair model

worldrevlabel16.py retains the same candidates, fast and delayed trade slots, regularization and no-kill alternative in all five fits. The group objective scores total probability of the observed event type including trade timing. Attacker and victim objectives restrict that set to the corresponding player. For a trade the group already identifies the victim. Half averages group and exact negative log likelihood. Full trains on the observed slot. Each partial objective is potentially nonconvex. Fit separately by fold on CUDA with inverse BFGS and backtracking. Verify the full forecasts against the existing Newton solver within .00002.

On 1,700 development updates, series exact pair Brier including no supported kill improved from .403430 group to .399322 full (paired 95% bootstrap reduction .000342 to .008144). For 592 supported kills only, conditional pair Brier improved from .663648 to .654511. Map and team refits improved by .011272 and .011619 on that conditional task. Attacker-only scored .658070 and victim-only .657935 on series. Conditional trader identity improved on series and team refits with uncertain map transfer.

Series five-way event Brier changed from .372632 to .370204 with an interval spanning zero. Round winner changed from .190998 to .190988. The winner model collapses pair forecasts to five event probabilities, so this test discards identity at the value step. Both group and full got only 17 of 100 delayed calls right, against 30 expected for full with 18 early, six wrong players and 59 without a trade. Median correct lead .766 s.

Next preserve pair identity in the winner calculation by using predicted victim HP and equipment removed, with within-side victim swaps. See development/worldrevlabel16_{scores,calls}.csv. Offline spectator development only. Prediction does not establish awareness or causation. Validation and independent confirmation closed.

## Does the predicted victim's health or equipment improve winner forecasts?

worldrevresource16.py holds the joint pair forecasts fixed on 1,700 development updates. Use current HP and equipment totals for both teams at +16 in the shared winner design. For each possible next kill, attach the potential victim's +16 HP divided by 100 and current equipment value divided by 5,000, positive for opposing losses and negative for friendly losses. The no-supported-kill outcome has zero exposure. These are resources at risk. Later damage and weapon recovery can change the actual cost.

In the score table, actual means using each candidate's own resources, still averaged over forecast probabilities. Realized victim identity enters training and scoring only. For resource rows the brier column reports mean squared error on signed exposure. Series HP error improved from .234265 using team means to .225124 (paired bootstrap reduction .005379 to .013188) and beat rotated living teammate resources (.241696). Map and team results agree. Equipment error .208857 versus .211317 using team means remained uncertain.

Series round-win Brier was .192130 direct, .190889 integrating event types and .190902 with individual HP and equipment. The last difference from event types alone was +.000013 (95% interval −.000313 to +.000359). Map and team refits, retrained swaps and test-only swaps gave no convincing incremental winner gain. Among 708 forecasts at least 75% confident, 568 were correct against 591 expected. The direct model sees fewer updated pair cues than the transition model. Its gap cannot isolate the benefit of predicting events.

Next test direct winner prediction using the same updated pair features, with an auxiliary-only event objective and a matched integrated head. See development/worldrevresource16_{scores,calls}.csv. Offline spectator analysis only. No perception or causal claims. Validation and independent confirmation closed.

## Matched winner heads with the same pair encoder

worldrevmatched16.py gives three neural models the same kill-time summaries, updated team resources and +16 pair inputs including observed turns, firearm events, damage and projected wall clearance. Each learns a 12-unit SiLU encoder per directed pair and passes its mean and maximum over living pairs to the winner head. Use matched initialization for seeds 16–18 and 48 full-batch AdamW steps. Direct trains only on winning. Auxiliary adds half-weight cross-entropy for the exact pair and return timing or no supported kill. Integrated uses the same auxiliary objective and adds a learned winner logit offset for each observed event type during training. At inference average conditional win probabilities over forecast event probabilities. Verify the two models without offsets reproduce their direct sigmoid predictions. Ridge is a separate summary-only reference.

After correcting winner orientation, series Brier across 1,700 development updates was .191512 integrated, .192781 auxiliary and .192786 direct. Integration improved over auxiliary by .001268 (paired 95% series bootstrap .000278 to .002264), with map and team gains .001418 and .001163. Event Brier was .369045 integrated versus .368994 auxiliary. Compared with direct, integrated improved on series and map refits, with uncertainty on teams. The prior logistic event model still scored lower on series at .190889.

Integrated chose 1,235 correct winners versus 1,232 direct. Of 668 integrated forecasts at least 75% confident, 537 were correct against 553 expected. Next test the value of matching event probabilities to the current fight by replacing them with training frequencies and permuting them among comparable game states, keeping the fitted winner head fixed. See development/worldrevmatched16_{scores,calls}.csv. Offline spectator analysis only. No claims of causality or player awareness. Validation and independent confirmation closed.

## Does the winner head need the current fight's event forecast?

worldrevswap16.py holds each fitted integrated winner head fixed. Replace the five event probabilities before averaging seeds. Use either training-fold event frequencies or a different held fight in the same fold and series with the same killer side and both alive counts. Greedily pair by smallest standardized distance in time, HP and equipment using training scales. No outcome enters matching. Swaps cover 1,604 of 1,700 series and team examples and 1,580 map examples. The median series time gap was 9.5 seconds. These matches are approximate and only for retrospective evaluation.

After the trigger-side refit, series Brier was .192858 with training frequencies and .191512 with the fight forecast (paired difference interval −.002895 to +.000160). Restoring only the chance of a supported kill gave .192821. Restoring which side suffers it as well gave .191560. Restoring whether the original killer dies gave .191494. Returning the fast versus delayed split provided no clear further gain. The keep_mix control retains conditional event proportions and replaces overall kill probability.

On matched series examples current forecasts scored .192905 versus .194640 swapped. The interval included zero (−.003441 to +.000026), as did the map comparison. Team refits favored current forecasts. Among 630 matched series forecasts at least 75% confident, 504 were correct versus 521 expected. This measures model sensitivity, without establishing intent or causality.

Next test a simpler casualty-side objective with all three neural heads and compare its round-win calibration to exact pair supervision. See development/worldrevswap16_{scores,calls}.csv. Offline spectator development only. Validation and independent confirmation closed.

## Training on casualty side versus exact player pairs

Run worldrevmatched16.py --side-test. Keep all candidate logits, masks, initializations and training steps fixed. Side supervision sums probability over valid slots for no supported kill, a loss on the trigger killer's side, or an opposing loss. Tied winner heads use one logit offset per casualty side regardless of return timing or whether the original killer died. This separates how the event model learns from how the winner model uses it. After correction, the shared point scores reproduced within .00001 across GPU batch shapes.

Series winner Brier was .191512 with exact labels and five event values, .191513 retaining exact labels with tied values, .191470 with side labels and five values, and .191472 with both simplifications. The last change versus the original was −.000040 (paired 95% series bootstrap −.000666 to +.000542). For predicting casualty side the simplified model scored .350376 versus .344795 with exact labels.

With both simplifications, 563 of 698 series forecasts at least 75% confident were correct versus 578 expected. The original had 537 of 668 versus 553 expected. These thresholds select different examples. Keep exact supervision for player-level analysis. Next test whether predicted casualties change round value differently for T and CT as a function of equipment advantage and time remaining. See development/worldrevside16_{scores,calls}.csv. Spectator development only. Prediction does not establish player knowledge or causality. Validation and independent confirmation closed.

## Winner orientation correction and context-dependent casualty values

The worldrevenge16 family previously modeled the victim side's win probability. studies/chimera12/build.py records win=1 for T and crocoitefeedraw16.py orders T before CT. Comparing win to k>=5 therefore selects the opposing side. The shared entry point now explicitly models the trigger killer's team with k<5. In the 1,700 quarter-second updates this team won 1,210 rounds, including 759 of 1,048 CT triggers and 451 of 652 T triggers. Interpret older probabilities from this family accordingly. Event labels were unaffected. Complementing both predictions and outcomes preserves Brier. Rerunning all 51 logistic score comparisons here before and after the change reproduced scores and bootstrap bounds within 1e-10. Neural refits can differ under changed initialization relative to the target and need a separate check.

worldrevcontext16.py keeps forecast pair probabilities fixed. Use elapsed time from the demo round start through +16 ticks, never the actual time to round end. Equipment gap is the trigger team's current total minus the other team's, divided by 10,000. Add side, elapsed time and equipment interactions to the baseline, then let a signed casualty term interact with side, clock, equipment gap and side by clock. Only 26 of 1,700 triggers were outside a one-player lead, limiting manpower comparisons.

Series Brier was .191353 with varying casualty values versus .191317 constant with the same state features (paired 95% interval for difference −.000516 to +.000548). Neither early nor late rounds showed a clear gain. The original simpler model scored .190889. Map refits worsened from .193373 original to .196438 with context. Of 709 confident series calls, 570 were correct versus 592 expected. Keep the simpler model. See development/worldrevcontext16_{scores,calls}.csv.

Next check the neural winner orientation by paired refits and audit downstream directional interpretations. Offline spectator development only. No claims of perception or causation. Validation and independent confirmation closed.

## Trigger-side neural refit audit

Reran worldrevmatched16.py, its --side-test variant and worldrevswap16.py sequentially. The three sections above and six corresponding CSVs now use the trigger killer's side. Prior runs modeled the opposite probability. No directional claims from this family were found in either replay guide. The logistic resource and context comparisons retain their interpretation under complementation.

worldrevorientation16.py checks both outcomes for every slot, opposite-side complementarity, the development cohort's 1,210 killer-side wins, accounting and cross-run consistency. Neural retraining changed the series integrated score from .191639 to .191512. The direct comparison's interval excluded zero on teams before correction and on series and maps afterward. Avoid treating that change as a model improvement. The advantage over auxiliary alone persisted on all splits. Next test paired opposite initial winner weights to reduce sensitivity to the winner convention. Offline development only. Validation and confirmation closed.

## Winner label symmetry and opposite initial weights

worldrevsym16.py uses signed logistic loss for three matched heads on the 1,700 development updates. For each seed 16–18, train a mirrored model with complemented winner labels, negated initial winner weights and unchanged pair encoder. Branch effects start at zero. Across all held examples, seeds, modes and 58 folds, the largest error in complementary probabilities was 3.58e−7. Event masses agreed exactly and per-example Brier differences stayed below 5.5e−7. This numerical check complements the independent slot convention test. It cannot establish the correct side by itself.

For prediction keep the trigger team's label fixed. Average the three original initializations and three with opposite winner weights. Series Brier was .191521 integrated versus .192582 direct and .192736 auxiliary. Paired series bootstrap reductions were .000048 to .002128 against direct and .000284 to .002168 against auxiliary. Map and team refits also favored integration. Of 687 integrated forecasts at least 75% confident, 552 were correct against 568 expected.

Six independent seeds 16–21 scored .191381 integrated. The difference from opposite-weight pairing was uncertain on all splits. Zero initial winner weights scored .191949 using three seeds. The earlier logistic .190889 remains lower on series. These repeated development comparisons do not establish a new best model.

Next move earlier in the round and test whether defenders withdrawing into teammate coverage before damage forecasts the next casualty and winner beyond projected contact. See development/worldrevsym16_{scores,calls}.csv. Offline spectator evidence only. Validation and independent confirmation closed.

## Before first gun damage, who covers the withdrawing defender?

worldwithdraw16.py evaluates 9,758 preplant 5v5 observations across 1,704 development rounds before the first opposing firearm damage. Weight each round equally. Choose the closest CT and T in 3D half a second earlier. Measure the CT's movement away from the T's old position and toward teammates' old positions. Control for both players' speed, sight estimates, aim, team state, demo emissions and projected contact. Compare reversed motion, movement copied from another CT and coverage of another T. Score the first unique death within three seconds before plant and through round end. One tied tick counts as no unique death. CT victory is one minus the recorded T win.

In 1,413 observations the CT moved over 25 units farther from the T's old position. Only six also had teammate aim support above .1 on that T through a current or projected line. Testing whether a teammate covered the CT's former location instead yielded 251 such observations. This second probe uses a dummy target at the old position with current wall, smoke, flash and aim estimates. Neither threshold selects training rows.

The withdrawal interaction with coverage of the old position barely changed series Brier for the CT being first to die (.024006 to .024007) or CT victory (.223696 to .223736). Neither had a clear gain across refits. The low casualty score reflects only 154 positives. At the first 10% crossing per round the fallback model caught 43 of 154 with 167 false alerts, 45 expected hits and median correct lead .969 s. These proxies do not establish intentional retreat or perceived danger.

Next sample actual sightline breaks instead of fixed clocks to test support during observed contact. See development/worldwithdraw16_{scores,calls}.csv. Offline spectator development only. Validation and independent confirmation closed.

## Can a teammate hit the same attacker after contact breaks?

worldrelayhit16.py samples fresh preplant opposing gun injuries in either direction. Require clear estimated T to CT access at injury, unchanged living players half a second later, both duelists alive and at least three CTs and two Ts. Separate blocked static geometry at that point from continued clear access. Sight, smoke, flash and demo emissions are spectator estimates. Either player could have moved.

Predict another CT damaging the same T by firearm in the next second through the first death, before plant and through round end. Add current teammate lines, aim, gunfire alignment and changes in coverage to state, range, prior support and recent emission and damage controls. Weight rounds equally within each subset. Refit excluding series, maps or both teams and their test series. Intervals resample series 3,000 times.

Among 822 breaks in 556 rounds there were 43 interventions. Series Brier fell from .058792 to .053028 (difference −.005764, 95% interval −.011766 to −.000474). Map and team differences were −.008983 and −.005735. Using another live T scored .058858 on series. Rotating aim scores among live CT helpers scored .053949 with the difference spanning zero. Target identity looks useful. Individual helper alignment remains uncertain. The 700 continued clear cases also showed a possible gain (.046135 to .041741), so specificity to breaks is unresolved.

CT death and round win showed no clear improvement after breaks. Winner Brier rose from .165016 to .165909. First 20% alerts per round caught 9 of 40 positive rounds with 15 false alarms and 10.82 expected hits. Median correct lead was only 78 ms. Too late for commentary. Next test interventions at least 250 ms ahead and separate ongoing fire from newly arriving support. Development only. Validation and independent confirmation closed. See development/worldrelayhit16_{scores,calls}.csv.

## How much warning survives a 250 ms requirement?

worldrelayearly16.py reuses all worldrelayhit16 observations. The first helper hit must occur 16–64 ticks after the forecast. An earlier hit consumes the opportunity even if another follows. Keep competing stops as negatives. For the quiet target, all helpers tied on the first hit must have no logged firearm discharge during the preceding observation window (injury +1 through +32). This does not establish new arrival or awareness. Refit each model with the same round weights and exclusion rules. Compare an intercept-only fit and the original unrestricted forecast. The latter's expected counts refer to unrestricted hits.

Only 29 of 43 hits after 822 breaks met the lead requirement. Of those, 26 came from quiet helpers. On held series, coverage improved timely Brier from .039505 to .038811 (paired difference −.000694, 95% series interval −.001360 to −.000162). The intercept alone scored .038357. The improvement over state controls disappeared on held teams (+.000091). Quiet hits also failed to beat the intercept on series (.035056 vs .034984). Continued clear access gave 22 timely hits in 700 observations and no advantage over the intercept.

Verified the original 20% policy reproduced alert counts, expected hits and unrestricted successes on all splits. Only 3 of 24 series break alerts gave adequate warning, with six more arriving too late. Retraining at 20% caught one of 28 positive rounds with two false calls. At 10% it caught one with 30 false calls against 4.31 expected successes. Keep these forecasts out of commentary.

Next pool both sides and distinguish teammate-first damage from return fire and simultaneous exchanges in short intervals. Compare against a single-window fit and the training rate. Development only. Validation and independent confirmation closed. See development/worldrelayearly16_{scores,calls}.csv.

## Who hits first when teammates join an exchange?

worldrelayrace16.py mirrors the focal player and opponent roles across both sides of a surviving duel. Include sampled sight breaks and continued clear access. Keep at least two living helpers and an alternative live opponent. Score firearm damage between those helpers and the focal opponent over the next second through the first death and round end, strictly before plant. Damage involving only the focal player cannot win this race. Among 2,827 directed observations, helpers hit first 188 times, the opponent 94 times and one tick tied. Of the 188, 99 allowed at least 250 ms warning. Observations can share a duel. Give each round equal weight and a single first alert across both directions, choosing higher probability at tied times.

On held development series, target-specific coverage improved helper-first Brier from .055428 to .049915 (95% series bootstrap difference −.008453 to −.002755). Gains persisted on maps (.055828 to .049873) and teams (.054943 to .048970). Using a different living opponent lost the gain. Rotating aim among helpers scored .050709 on series with an inconclusive difference. At 20%, 64 of 162 alerts were correct against 70.3 expected, covering 64 of 148 positive rounds. Median lead was 109 ms and only 14 correct alerts gave at least 250 ms.

For 250–1,000 ms warning, estimate the chance of reaching tick 16 without a hit or exit, then multiply by conditional helper-first probability. Only training uses actual survival for the conditional fit. Series Brier was .031127 staged, .031436 direct and .031674 training rate. Staged versus direct intervals included zero across all refits. At 10%, staged caught 10 of 84 positive rounds with 90 false alarms and 16.3 expected successes. Swapping helper aim actually improved the direct timely score on held teams. No evidence yet for reliable individual attribution or actionable warning.

Next test whether projecting movement to a shared line adds information beyond current aim and sight, with reversed motion and teammate velocity swaps. Offline spectator development only. No inference about actual perception, round-win impact or causality. Validation and independent confirmation closed. See development/worldrelayrace16_{scores,calls}.csv.

## Does projecting both players give earlier warning?

worldrelaypath16.py uses the same 2,827 pooled observations and verifies the baseline scores and calls against worldrelayrace16. Estimate horizontal velocity over the last 16 ticks before forecast. Use gapcorner16.paths to stop motion at eye or chest obstructions. At 250 and 500 ms, hold orientation fixed and measure projected aim and static sight in both directions. Pool helper access by current exposure, opponent access and helper access discounted by opponent alignment. Refit reversed motion, velocities rotated among living same-side players and best of two lateral strafes. These projections omit future utility, elevation changes and turning.

First-hit series Brier rose from .049915 to .050410. Reversed motion scored .050631 and teammate velocities .048341. On held teams the projection hurt by .002311 (95% series interval .000563 to .004300). For 250 ms minimum warning, series Brier was .031667 against .031436 current coverage and .031674 training rate. The slight map improvement did not carry to teams.

At 10% the timely model caught 14 of 84 positive rounds with 105 false calls, 18.8 expected successes and median correct lead .469 s. Current coverage caught six with 86 false calls. Keep current coverage as baseline. Next measure whether projected access predicts observed future lines before asking it to predict damage. Separate helper movement from opponent movement and count deaths or round exits as competing outcomes. Offline spectator development only. Validation and independent confirmation closed. See development/worldrelaypath16_{scores,calls}.csv.

## Which teammate gains a clear line 250 ms later?

worldrelayline16.py expands the pooled first-hit study to individual living helpers without estimated access at the forecast. Blockage can come from walls, smoke or flash. Use injury +16 and +32 for movement and injury +48 for labels only. At that future sample require a clear head or torso ray, no estimated smoke, helper flash below .1 and unchanged live count. Keep plant, round exits, deaths and earlier or simultaneous damage between the opponent and any helper as negatives. This measures a sampled state. It cannot locate the exact opening tick or prove perception.

Among 8,910 helper observations, 6,363 passed the competing event and survival checks. Only 84 had access at the sample and 77 also aimed within 10 degrees of the torso. Each round has equal total weight. Add projected static clearance and its interaction with current aim to coverage, range, speeds, aim and flash controls. Project both players, either alone, reversed motion, rotated live teammate velocities or lateral strafes.

Series access Brier was .006984 projecting both versus .006971 baseline (paired 95% series interval for difference −.000300 to .000296). Neither map nor team refits resolved the difference. At the first 10% call per round, projecting both caught 24 of 66 positive rounds with 62 errors and 18.19 expected hits. Baseline caught seven with 51 errors. Map and team projection refits caught 24 and 20. The aligned target gave 22 correct and 64 errors on series. The sample is 250 ms ahead but actual access could start earlier.

For a matched offline budget, rank each completed round by its highest predicted helper probability and inspect the selected edge in the top 50 rounds. Projection found 18 clear lines versus five baseline on series, 14 versus nine on maps and 15 versus six on teams. Helper motion alone recovered 15, 13 and 15 respectively. Opponent motion alone recovered five, nine and seven. This suggests helper motion can prioritize replay review. The budget was added after inspecting threshold results. These counts are exploratory and use full-round ranking unavailable live.

Next test whether those same selected helpers subsequently damage the target before taking damage. Keep the ranking independent of future labels. Offline spectator development only. Validation and independent confirmation closed. See development/worldrelayline16_{scores,calls,replay}.csv.

## Does the selected helper land the first hit?

worldrelayfinish16.py reruns the original sightline rankings before scoring damage. All 42 combinations reproduce their saved top-50 budgets, opening counts and summed probabilities. No filtering on future access. The joint outcome requires observed clearance at tick 16 and the named helper winning the first helper versus target firearm exchange at ticks 17–64. Include the first death tick through round end and exclude plant. Require a unique opposing shooter damaging the target on the winning tick. Other helpers, simultaneous exchanges and earlier hits cannot count. Check separately whether the helper took opposing gun damage from anyone since forecast through that hit.

Of 8,910 candidates, 84 gained sampled access. Only 24 across 23 rounds also won the exchange, all without intervening opposing firearm damage to that helper. In 11 cases with access the target hit the named helper first. Another 49 named wins after tick 16 lacked the sampled opening. A single sample can miss later access.

On the 50 series replay picks ranked for clearance, projecting both players found 18 openings but only two joint successes, equal to baseline. Seven went the other way. Projecting the helper alone found 15 openings, six joint successes across six series and four reverse outcomes. Median forecast to successful hit was .422 s. The six fell to five on map refits and three on team refits, where lateral motion found four. These overlapping development splits and small counts do not establish a reliable advantage. Do not use these picks as advice or interpret a clear line as favorable.

Next examine repeated access samples and whether the opponent already aimed toward the helper before exposure. Keep early hits and competing outcomes in the denominator. Offline replay only. Validation and independent confirmation closed. See development/worldrelayfinish16_replay.csv.

## Was the opponent already facing the helper?

worldrelayheld16.py flags the opponent at forecast time when aim is within 10 degrees of the helper's current torso and flash is below .1. This is directional alignment through possible cover. It does not establish sight, awareness, intent or a held angle. Use the same 8,910 candidates and retain all early hits and stops as negatives. Count first firearm damage between helpers and the opponent on ticks 17–64. Require one opposing shooter damaging the target for helper credit and one opposing victim of the target for reverse credit. All original sightline replay counts and expected totals reproduced.

Of 84 clear lines at tick 16, 49 were flagged. The named helper hit first in nine of those and the opponent hit that helper first in 11. Among the other 35, helpers hit first in 15 and opponents in zero. Only 32 showed access at both ticks 8 and 16. The flagged subset then had five hits in each direction among 19 observations, versus seven helper hits and zero reverse among 13 unflagged. Across all candidates, including those without sampled access, opponents still landed six late first hits on unflagged helpers. The small conditional sample cannot establish safety or causation.

As an exploratory ranking rule halve the predicted opening score when flagged. Compare the same rule with a live teammate's orientation copied onto the opponent. For 50 offline picks projecting both players, series joint successes rose from two to four while reverse cases fell from seven to four. Clear openings fell from 18 to 13. Map successes rose from three to five and team successes from two to four. Swapped orientation gave two, two and one respectively. These ranks are uncalibrated and refits reuse the same outcomes.

Next separate target orientation from shared geometry by comparing the angle toward the original duelist with the angle toward the helper. Test whether separation predicts the direction of first damage after accounting for distance and projected access. Development spectator analysis only. Validation and independent confirmation closed. See development/worldrelayheld16_{groups,replay}.csv.

## Was the helper on the original duel angle?

worldrelayangle16.py measures 3D angular separation from the opponent's eye to the original duelist and helper torsos at forecast time. Among 1,051 screened helper observations with an unflashed opponent facing the helper within 10 degrees, 934 also had the original duelist within 10 degrees of aim. In 872 of those 934 the bearings were themselves within 10 degrees. This overlap makes it difficult to infer a deliberate switch. Only 13 of the 934 had estimated clear reverse access.

Across 8,910 candidates, score the first named exchange at ticks 17–64 without requiring future clearance. Earlier hits and competing exits remain negatives. Of 28 opponent-first outcomes, 15 came from the shared aim group and seven from the 117 helper-only observations. Two came from the 6,301 duelist-only observations and four from neither. Report flashed opponents separately. Counts are descriptive and include repeated observations.

Control for current duelist alignment, reverse clearance, flash, range, speed, projected access and the earlier coverage features. Add bearing separation, then actual opponent alignment toward the helper. Rotate the opponent aim vector 180 degrees about the duelist bearing for a control that preserves angular error to the duelist. Verified that invariant and agreement with the original aim calculation. Use equal round weights and 3,000 series bootstrap draws.

Actual aim improved series opponent-first Brier from .002773 to .002719 versus geometry alone, with a difference interval of −.000148 to +.000027. Map and team differences were −.000065 and −.000066. All intervals versus rotated aim also included zero. Separation alone hurt helper-first prediction on held teams (.007926 to .007981). No reliable gain for predicting the helper's success.

Next test sustained aim and a recent turn toward the helper across the preforecast poses, controlling for shared bearings and reverse access. Offline spectator development only. No claim about perception or causation. Validation and confirmation closed. See development/worldrelayangle16_{groups,scores}.csv.

## Sustained alignment or recent turn?

worldrelayturn16.py samples the opponent's orientation at injury +16, +24 and +32. The last sample is the forecast. Hold prior orientation fixed against current positions to split angular improvement into relative movement and rotation. Verify the components sum to total improvement. Control for earlier flash, directional clearance toward the helper, angular separation and alignment with the original duelist. Compare against rotating prior aim around the corresponding duelist bearing while retaining the same frozen-view movement controls.

Of 1,051 current unflashed alignments within 10 degrees, 848 met the threshold at all three samples. Of those, 786 had both players within 10 degrees of each other from the opponent's viewpoint at forecast. A recent turn requires moving from outside to inside the threshold in the final 125 ms, unflashed at both ends, with rotation contributing at least five degrees. Of 66 such turns, 39 changed which player was closer to the crosshair using fixed current positions. Only five of the 66 preceded an opponent-first hit at ticks 17–64 and none preceded a named helper-first hit. Other events and stops remain negatives. These are sampled orientations and cannot establish deliberate target selection.

All six current-state scores matched the preceding experiment within 1e-10. On held development series, full history worsened helper-first Brier from .007923 to .008017 (95% paired series interval for difference +.000031 to +.000160). Map and team refits also worsened. Opponent-first Brier barely changed (.002719 to .002714) and history failed to beat the reflected control on any split. Keep the current-state model.

Next broaden beyond screened helpers by scoring both teammates already covering the fight and potential arrivals. Test which teammate fires first and whether that forecast adds to a matched round-winner baseline. Offline spectator development only. Validation and confirmation closed. See development/worldrelayturn16_{groups,scores}.csv.

## Does knowing who will fire help predict the winner?

worldrelaygun16.py includes every live helper on the focal side of the 2,827 directed observations. From injury +32, score the first helper firearm discharge in the next second before plant and through the first death or round end. There were 746 unique shooters, seven tied first ticks and 2,074 observations without a shot in that window. Shots may continue existing bursts or target another player.

Fit shared player encoders on GPU over three seeds and 45 AdamW steps. Include helper speed, range, resources, flash, target alignment, estimated clearance and recent shot and step emissions alongside pooled duel controls. A masked softmax allocates mass to helpers, silence and ties. Check reversing slot order preserves winner probabilities and permutes actor probabilities within 2e-6. The focal side wins when the recorded T win matches focal T membership. Use equal total weight per round and exclude test series from each refit.

Direct and auxiliary winner heads receive state and two copies of mean helper features. Integrated replaces the second copy with a sum weighted by predicted shooter probabilities. This also changes feature scale. Auxiliary and integrated add .4 times shooter cross entropy. No realized future shot enters the winner head. Held series winner Brier was .166018 direct, .167456 auxiliary and .168361 integrated. Integrated lost to direct on maps by .004667 and teams by .002923, both with paired 95% series intervals above zero. Differences against auxiliary were uncertain.

At the first 30% call per round the integrated head identified 199 shooters in 337 calls against 199.6 expected, with 138 errors and 426 positive rounds. Rotating probabilities among living helpers preserved total mass and gave 17 correct. Only 30 correct calls had at least 250 ms warning. Median correct lead was 94 ms. Map and team refits yielded 200 and 201 hits. Actor Brier sums squared errors over player slots only.

Next separate ongoing bursts from newly firing teammates and compare against a last-shooter heuristic. Restrict target-specific claims to verified damage. Offline spectator development only. Validation and independent confirmation closed. See development/worldrelaygun16_{scores,calls}.csv.

## How much first-shooter accuracy is repeat fire?

worldrelayburst16.py replays all 2,827 directed observations, reproducing prior 30% alerts and winner scores. Of 337 first series calls, 258 had a unique most recent helper shooter during the preceding half second, 76 had no recent shooter and three had a tie. On exactly those 258 model-selected calls, repeating the last name got 157 right versus 166 for the model. The heuristic shares the model's timing and cannot initiate alerts on its own.

Of the 199 correct calls, 162 named someone who had just fired. The interval from that player's previous shot to the predicted shot was at most eight ticks for 77 and at most 16 for 132. These are recurrence measures. Weapon cadence, burst boundaries and intended target remain unknown. Only 37 correct names had no discharge during the previous half second, and only 12 of those had 250 ms warning.

Refit all heads for the first helper shooter being previously quiet. Keep ties separate, count a recent shooter firing first as a competing negative and never skip to a later quiet shooter. There were 405 unique quiet first shots across 280 rounds. At 30% the integrated series head got 33 of 61 calls right against 21.1 expected and two after rotating names. Only six correct calls had at least 250 ms warning. Median correct lead was 125 ms. Map and team refits caught 26 of 55 and 22 of 49. The last-name heuristic cannot succeed on this target by definition.

Series winner Brier was .166018 direct, .167827 auxiliary and .167958 integrated. The integrated penalty versus direct persisted on held maps (+.004716) and teams (+.002652). Next replace generic discharge with a target-specific exchange outcome and test whether predicted damage balance adds to the direct head. Offline spectator development only. Validation and independent confirmation closed. See development/worldrelayburst16_{calls,scores}.csv.

## Can the model price damage in both directions?

worldrelayhp16.py estimates firearm damage from each helper to the original opponent and back during the next second through the first death or round end and before plant. Keep zero windows. Debit all logged health damage against remaining forecast HP in tick order and allocate excess simultaneous damage proportionally. Fourteen multi-packet victim ticks exceeded remaining HP across the directed observations. Among 2,827 observations, helpers dealt damage in 207 and received damage in 112. These sets can overlap.

Use a shared helper encoder and a fractional loss weighted by victim HP for each direction. Bound total expected damage to the opponent by current HP. Compare matched direct and auxiliary heads with an integrated head adding a learned coefficient on predicted net loss in hundreds of HP. Stop winner gradients through this prediction. Use three seeds, equal round weights and 3,000 series bootstrap draws. Reversing helper slot order preserved the predictions after restoring indices.

Series mean squared error summed over helpers for outgoing damage fell from 188.16 to 161.46 HP² versus training-fold average loss fractions scaled by current HP (difference interval −42.71 to −13.03). Rotating estimates among live helpers raised error to 211.28. Incoming damage was less clear at 132.53 versus 136.20. Net damage error was 297.42 versus 294.50. A good estimate of one direction did not reliably predict the balance.

Series winner Brier was .166732 integrated, .166267 direct and .166749 auxiliary. Integrated minus direct was +.000268 on maps and −.000243 on teams. All winner intervals included zero. Next test a joint event model separating no exchange, unilateral damage and mutual damage before estimating conditional severity. Offline spectator development only. Validation and confirmation closed. See development/worldrelayhp16_scores.csv.

## Separate exchange probability and damage severity

Run worldrelayhp16.py --joint to fit a four-way distribution for each live helper and the original opponent. Across 9,217 pair observations there were 8,912 without firearm damage between the pair, 189 with helper damage only, 87 with opponent damage only and 29 with both. A mutual exchange requires the same two actors. Train severity only on positive directions. Multiply each marginal probability by expected conditional HP loss before applying the shared target cap. Use the original data, round weighting, slot reversal checks and matched winner readouts. Verified the direct baseline reproduced across all three refits.

On held development series, squared error for outgoing damage fell from 161.46 to 157.36 HP² compared with the previous fractional model. Incoming fell from 132.53 to 129.76. Those are point comparisons. Net error rose from 297.42 to 298.42, against 294.50 for the historical rate. Intervals versus that rate included zero for net damage in every split.

Winner Brier was .166804 integrated, .166757 auxiliary and .166267 direct on series. Integrated also trailed direct on maps and teams, with all difference intervals spanning zero. Retain direct. Next distinguish an untraded elimination from a death answered within three seconds. Use the wider encounter sample, verify trade eligibility and keep round endings as competing outcomes. Development only. Validation and independent confirmation closed. See development/worldrelayjoint16_scores.csv.

## Forecast elimination and a three-second trade from fresh injury

worldrelaytrade16.py broadens eligibility to 8,120 preplant observations 125 ms after fresh opposing firearm injury. Both players must still live with at least one living teammate each. Forecast a unique first death within one second by the original shooter killing the original victim with a gun. For 721 observations a teammate of the victim then shot the killer dead at an untied tick within three seconds. Intervening deaths are allowed. In 2,296 the killer survived the entire window. Group 141 other outcomes including early round endings without full follow-up separately. The remaining 4,962 lacked that first kill. Follow through plant to round end. Keep all observations in scoring and weight rounds equally.

Use resources, duelist health, aim and estimated access, recent gun and step emissions, and support from the victim's teammates. Compare the same 16-unit network across direct, auxiliary and integrated winner heads. Integrated adds detached event probabilities with learned coefficients. Use three matched seeds, exclude test series during refits and bootstrap 3,000 series samples. Scores do not compare directly to the narrower half-second study.

Series shooter-side winner Brier was .162071 integrated, .162152 direct and .162202 auxiliary. Integrated beat auxiliary on series, maps and teams with paired intervals excluding zero. Against direct only the held-map interval excluded zero (difference −.000446, interval −.000816 to −.000058). Gains are small and the design cannot yet distinguish prediction of the initial kill from its aftermath.

Series trade Brier improved from .081635 training rate to .074094. At the first 10% call per round, 285 of 1,306 predictions came true versus 233 expected across 586 positive rounds. Median correct warning before the first death was .172 s. Too many false alarms for commentary. Next isolate a kill-only head and a matched control pooling the two aftermath classes. Offline spectator development only. Validation and confirmation closed. See development/worldrelaytrade16_{scores,calls}.csv.

## Does separating retaliation from survival help?

worldrelayafter16.py refits seven matched heads with the same three seeds. Direct, auxiliary and original integrated winner scores reproduced within 1e-6 across series, map and team exclusions. Binary trains the four logits with a collapsed kill versus no-kill likelihood and supplies kill probability to the winner. Pooled learns all four labels but supplies only kill probability. Other adds the residual outcome probability including early round exits. Contrast also supplies predicted trade probability minus predicted three-second survival probability. Event inputs are detached. No filtering by realized kills. Equal round weights are retained when breaking out equal and unequal live counts.

Adding the contrast to other reduced winner Brier by .000239 on series (95% paired interval −.000404 to −.000089), .000247 on maps and .000230 on teams. Among the 3,388 even observations the series gain was .000366 versus .000146 in 4,732 uneven observations. No subgroup difference was established.

Series Brier was .161943 versus .162039 binary and .162152 direct. Both comparisons spanned zero. Against binary only the held-map difference excluded zero. Against direct the map and team intervals excluded zero. The contrast contains the same information as the original three separate probabilities, so its improvement over original can reflect optimization or regularization. These exploratory intervals resample series, with repeated development comparisons and overlapping splits.

Next freeze the forecast network and test whether the contrast still helps a separately fitted winner readout against within-risk shuffled values, with series-disjoint training predictions. Development spectator only. Validation and confirmation closed. See development/worldrelayafter16_scores.csv.

## Does the trade signal survive frozen predictions?

worldrelayfreeze16.py freezes the three-seed auxiliary model and fits separate ridge logistic winner readouts. Each outer fold excludes test series and applies the same map or team exclusions as before. Within eligible training data, generate predictions out of fold by series in three parts. Only the outer training fit supplies test predictions. State includes the original features and frozen auxiliary winner log odds. Pooled adds kill and other-outcome probabilities. The final readout adds predicted trade probability minus predicted survival probability.

For ten controls, randomly cycle the conditional trade versus survival contrast among observations in the same forecast fold, manpower advantage sign and tenth-wide predicted kill-risk bin. Preserve each recipient's combined trade and survival mass. Refit each time and average losses. Of 8,120 test observations, singleton strata left 1, 6 and 121 unchanged across series, maps and teams. The corresponding counts in strata smaller than five were 4, 121 and 1,096. This is a coarse diagnostic with limited movement in small team folds.

Series winner Brier was .161564 versus .161749 pooled, .161754 state and .161811 shuffled. Differences versus pooled were −.000185 on series, −.000311 on maps and −.000194 on teams. All nine paired 95% series bootstrap intervals excluded zero. These small gains are exploratory. Refits reuse observations and the intervals omit model selection and retraining uncertainty. Follow-up predictions may encode other state differences.

Next remove helper-specific access and aim or substitute a different living opponent in the forecast model while preserving the final readout's state features. This tests whether the gain depends on the actual matchup. Offline development only. Validation and confirmation closed. See development/worldrelayfreeze16_scores.csv.

## Does support have to cover the original shooter?

worldrelaymatch16.py retrains the nested auxiliary model three ways with matched seeds. Preserve the original duel, labels, team resources and helper gunfire and step summaries. Replace only six support features (range, access, aim, access with aim, recent fire with aligned access and reverse threat) with zeros or compute them for a different living opponent nearest in range to the victim compared with the shooter. No maximum distance mismatch is imposed.

Trade scores use each refit's own probabilities. For the separate winner fit preserve all actual state inputs, the actual auxiliary winner logit, kill probability and residual mass. Replace only the conditional trade versus survival contrast and scale by the original combined mass. Refit the ridge readout for each variant. Actual winner scores reproduced the frozen study within 1e-6 on all splits.

Series trade Brier was .074164 against .078215 wrong and .078472 omitted. Gains near .004 persisted across maps and teams. Series winner Brier was .161564 against .161730 wrong (paired difference interval −.000344 to −.000001) and .161716 omitted (−.000317 to +.000010). Winner differences against both controls excluded zero on maps and teams. The change is small and does not show that specific teammate decisions caused a win. This test changes proximity alongside orientation and access.

Next preserve true range and compare access alone with aim and fire assigned to the correct helper versus a rotated living teammate. Track when only one helper is eligible. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaymatch16_scores.csv.

## Does binding aim and fire to a living helper improve trade forecasts?

worldrelaybind16.py holds positions, ranges, sight estimates, reverse threat and marginal maxima fixed. Reassign the aim scores toward the shooter, recent firing activity or both together by cycling the living helpers in random order. Only maximum clear aim and maximum clear aim weighted by firing can change. Omission zeros both products. Each initialization uses one matched permutation seed. Average three sets of predicted probabilities before scoring. Repeat nested refits and keep the winner readout state fixed. Fixed trade scores also hold the total probability of trade plus survival constant.

Only 7,203 of 8,120 observations have multiple helpers. Single-helper swaps leave features unchanged. Aim swaps changed the products by over 1e-6 on 707–709 observations, fire on 345–349 and joint swaps on 690–693. Omitting both products affected 796. The actual model reproduced the earlier scores.

Series trade Brier was .074164 actual, .073942 joint swap and .073904 omitted. In the multiple-helper subset omission improved Brier on all three splits. Series winner Brier barely moved (.161564 actual, .161554 joint swap). The model uses maxima that often discard identity. This test cannot rule out a role for specific teammates. Next supervise the identity of the returning teammate directly with per-player geometry and readiness. Development spectator only. Validation and confirmation closed. See development/worldrelaybind16_scores.csv.

## Which teammate returns the kill?

worldrelaywho16.py uses the same 8,120 injury observations. Fit ridge logistic trade probability once per fold on the full state. Separately train shared conditional player scores using only training examples with an observed trade. Mask dead players, the victim and opposing players. Multiply each choice distribution by the common trade probability. Compare distance to both duelists, added bidirectional sight and aim, then helper emissions, health, equipment value, positive ammo, reload, scope and reported flash. These are demo proxies. They cannot establish weapon readiness or awareness.

Of 721 observed trades, 684 had multiple eligible helpers at forecast time. On held series, nearest to shooter named 445, both distances 472, angles 493 and full features 491. Full features named 494 on maps and 490 on teams. Conditional accuracy is descriptive and assumes a trade actually happens.

Score all observations including no trades by summing squared probability errors over player slots, then weighting rounds equally. This differs from binary event Brier. On series, full features scored .079182 versus .080041 for distances alone (paired difference interval −.001286 to −.000388) and .079303 for angles. The gain over angles alone was uncertain on all splits. Rotating full probabilities among living helpers preserved total trade risk and scored .093232.

At the first 10% named alert per round, the full model made 971 calls with 191 correct, 780 errors and 172.7 expected successes. There were 586 trade-positive rounds. Correct calls led the return by a median 1.016 s and the initial kill by .172 s. Only ten gave at least half a second before that kill. No live advice. Next compare forecasts at injury and immediately after the first death on matched episodes, scoring changes in coverage, false calls and remaining lead. Keep a common pre-death denominator for the policy comparison. Offline spectator development only. Validation and confirmation closed. See development/worldrelaywho16_{scores,calls}.csv.

## Wait for death confirmation before naming the responder?

worldrelaywait16.py compares one alert per round on the same 1,757 development rounds, including all 586 with a qualifying trade. Reproduce the injury policy at 125 ms after damage. For the death policy wait for the original shooter to kill the victim as the next unique death within one second. Refit incidence on those episodes using unchanged injury features. Update also includes elapsed ticks and new helper fire, steps and directional damage through the death tick, with revised responder scores. No updated poses. All 3,158 qualifying deaths were distinct by round, absolute tick, shooter and victim.

At 30% on held series the injury policy got 40 of 141 calls right, death 198 of 431 and update 204 of 433. The latter had 229 errors against 196.6 expected successes. Median correct warning before the return was .562 s and 112 correct calls had at least half a second. Map and team updates caught 197 and 195 respectively. At 50% death alone got 81 of 136 correct, only 35 with half a second remaining. Policies can select different incidents and waiting forfeits warnings before the original kill.

On the matched deaths only, series named Brier was .183237 injury, .164423 death and .163785 update. Conditioning on a realized death removes uncertainty from the earlier forecast. The incremental event update versus confirmation alone was inconclusive across all splits and reversed on teams. Next test refreshed geometry at the first available pose after death while retaining missed fast trades in policy scoring. Offline spectator development only. Validation and confirmation closed. See development/worldrelaywait16_{scores,calls}.csv.

## How much does refreshing positions at death help?

worldrelaypose16.py updates helper range, sight estimates and bidirectional aim at two decision times. At death use the latest pose at or before the kill (median age three ticks). Alternatively wait for the first strictly later pose (median five ticks, range one to sixteen). At each time refit paired models with the same active helper mask and event history through death. Both later models also receive wait duration. Keep the original three-second deadline. All baseline death call counts reproduced.

Across 3,158 kills, refreshed series named Brier at death fell from .163785 to .159728 (difference interval −.006056 to −.002134). Waiting missed 16 of 721 returns. Among 3,142 unresolved episodes, next-pose Brier was .156873 versus .163092 for the same wait with stale geometry. All six paired intervals across series, maps and teams excluded zero. Different eligible populations prevent a direct Brier comparison between clocks.

At 30% with one call per round across the original 586 positive rounds, current-at-death got 228 of 477 calls right against 225.8 expected, with 249 false calls. Median correct warning was .516 s and 120 gave at least half a second. Waiting got 217 of 472 right and only 106 with half a second. At 50% waiting found more returns (124 versus 113) but fewer with half a second (34 versus 44). Favor the immediate refresh for warning time.

Next separate updated position and visibility from turning, with frozen orientation at refreshed coordinates and live helper swaps. Offline spectator development only. Validation and confirmation closed. See development/worldrelaypose16_{scores,calls}.csv.

## Which player's orientation update matters at death?

worldrelayview16.py keeps the latest available coordinates, crouch, smoke and flash estimates fixed across all 3,158 deaths. Freeze helper or killer orientation or both at the injury +8 forecast. Alternatively apply a different living helper's wrapped yaw and pitch changes to each helper's own initial view, clipping pitch to ±89 degrees. Keep single-helper rows unchanged in the swap. There were 2,764 deaths with multiple helpers, 2,276 with a newer pose and 2,006 with both. Verify identical features when no newer pose exists and reproduce the preceding study's all-row scores.

Series named trade Brier was .159728 actual, .162383 with helpers frozen, .159744 with the killer frozen, .162437 freezing both and .162554 swapping helper turns. The actual versus helper-frozen interval was −.004380 to −.000857. The helper and swap gains persisted on maps and teams. The killer orientation change added little. With actual event risk held fixed, correct helper turns still beat swapped turns by .001249 (interval −.002145 to −.000448). This supports player-specific predictive information beyond current positions. It does not establish which cues prompted rotation.

At 30%, actual series alerts caught 228 of 586 positive rounds with 249 errors versus 208 with 248 errors freezing helper orientation. Of 228 correct calls, 120 gave half a second of warning. Next test whether these turns also improve round-winner forecasts beyond the confirmed kill, using matched nested trade forecasts. Offline development only. Validation and confirmation closed. See development/worldrelayview16_{scores,calls}.csv.

## Do helper turns add round-win information after death?

worldrelayvalue16.py evaluates killer-side round victory for the same 3,158 observed kills. Direct uses actual helper geometry, injury state, elapsed ticks, helper emissions and damage through death, post-kill player counts, team HP, equipment estimates and killer HP. Update HP from the latest pose through death using logged damage and exclude the victim. Equipment values come from the last pose. Preserve original injury round weights.

Cross-fit trade incidence and responder choice inside each outer training fold using three inner series groups. Test predictions use the outer fit. Compare adding trade probability from actual, frozen or swapped helper turns while retaining actual direct features. The actor version adds expected responder HP, equipment, proximity and reverse threat weighted by the probability of that player returning the kill. Rotate choice probabilities or distribute them uniformly over living helpers while preserving total risk.

On held series, winner Brier was .134291 direct, .134299 with trade probability and .134509 with responder features. All full-sample intervals spanned zero across series, maps and teams. Among 2,006 observations with refreshed poses and multiple helpers, responder features hurt on series (+.000407 versus direct, interval +.000071 to +.000778). No reliable transfer beyond the available state. These scores use a later clock and narrower population than the injury study.

Next test whether an opposing teammate covers the likely responder and whether the responder survives after the return. Include early round endings as competing outcomes. Offline development only. Validation and confirmation closed. See development/worldrelayvalue16_scores.csv.

## Opposing cover and the next death

Of 3,158 qualifying first deaths, 721 had a unique-tick firearm return on the killer within three seconds. Within one second of returning, 63 traders died, 648 survived the full second and 10 rounds ended early with no observed trader death. Each return counts once. Risk includes early endings in the denominator.

At the latest pose through the return, another living opponent had estimated clear access to the trader in 50 cases. We check head or torso geometry, smoke and observer flash. Of those 50 traders, 25 died within one second, including 24 killed by firearm by an opponent with that access. Elsewhere 38 of 671 died. The 95% series bootstrap interval for the risk difference was +31 to +56 percentage points across 3,000 draws. Coverage is limited to 25 of 63 deaths and half the flags would be false alarms.

At least half a second before the return the split was 13/31 versus 50/690. These snapshots use the eventual trader and return time and can precede the first death. At the first death alone the split was 5/26 versus 58/695 and the interval crossed zero. This is retrospective spectator evidence. It cannot establish perception, causation or live forecast performance.

Next sample fixed clocks after the first death for every still eligible helper, including failed returns. Test whether new access predicts a return followed by death against resource and distance controls and a live helper swap. Development only. Validation and confirmation closed. See development/worldrelaycross16_counts.csv.

## Who gets caught before trading?

At the first death, half a second later and one second later, keep active rounds with the killer and at least one helper alive. Respect deaths through each clock, use the latest available pose and retain the original three-second deadline. The eligible episodes fall from 3,158 to 2,971 to 2,773. Of 721 observed returns, 174 have happened by half a second and 342 by one second. Include all eligible helpers even when nobody returns the kill.

At one second, among episodes with multiple surviving helpers, 61 of 191 helpers exposed to another opponent died within the next second without returning the kill. Rotating exposure among live helpers in the same episodes flagged 10 of 191. The paired 95% series bootstrap interval for the extra deaths captured was 35 to 68 across 3,000 draws. Half a second after the first death the corresponding counts were 76 versus 9 of 203. Distance, HP and fighting other enemies could explain these associations.

For the rarer return followed by death within one second, the one-second multi-helper rule found 7 of 35 versus 1 after rotation. That leaves 184 false alarms in 191 flags and a median 12 ticks before the return on hits. At half a second the difference was inconclusive. Frozen exposure and near-aim subsets can change flag counts. Only current versus rotated exposure in all or multi-helper rows guarantees equal budgets. Bootstrap columns compare each row's hit count with the rotated rule in its subset.

Next model competing outcomes including who kills the exposed helper, controlling for HP, range, facing and recent damage. These are spectator diagnostics from estimated geometry. Actual perception and decision value remain unknown. Development only. Validation and confirmation closed. See development/worldrelayland16_counts.csv.

## Which opponent kills the exposed helper?

One second after the first kill, the previous multi-helper screen flagged 191 players. Of the 61 who died within a second without returning the kill, 45 died to firearm shots from an opponent with estimated access, 10 to the original killer and 5 to another opponent without estimated access. One death fell outside these firearm categories. The screen captured 45 of 163 eligible firearm deaths to the original killer's teammates. Only 24 of those 45 had more than 250 ms of warning. In the broader sample excluding helpers damaged by a player in the preceding half second, 30 of 152 flags identified a set containing the eventual shooter.

For each opponent with access, compare another living opponent without access to the same helper at the same clock, excluding the original killer. This fixes helper HP and orientation. Matched pairs agree on recent firing and damaging that helper in the last half second, with range within roughly a factor of two and aim error within 30 degrees. Minimize absolute log range difference plus aim error difference divided by 30. Opponents can be reused. At one second, the opponent with access scored 10 qualifying kills versus 2 for the alternative, with 36 ties. The 95% interval for extra hits across 3,000 series resamples was 2 to 15. At half a second the counts were 14 versus 2 with 43 ties. Clocks overlap.

Small matched samples, loose calipers and brief warning times limit interpretation. Access is a spectator estimate. Next test predicted first damage across all eligible pairs, including no damage, against separate attacker and victim scores. Evaluate whether gunfire or footstep timing helps before any damage. Development only. Validation and confirmation closed. See development/worldrelayedge16_counts.csv.

## Predicting the next damaging pair

Half a second after the first kill, freeze living helpers and the killer's other living teammates. Predict which of those opponents first inflicts positive firearm damage on which helper over the next second, stopping at round end. Among 2,964 eligible episodes there were 340 unique first pairs, 8 distinct-pair ties and 2,616 with no qualifying damage. Repeated pellets count once. A shared CUDA softmax scores eligible pairs plus tie and no-event outcomes using geometry, aim, estimated access, resources, recent damage and demo cues.

Destroying only the pairing while preserving each attacker's and victim's predicted mass, ties and no-event probability increased round-weighted multiclass Brier from 0.179825 to 0.180847 on held series. The paired 95% series bootstrap interval for the increase was 0.000653 to 0.001442 across 3,000 resamples. Map and team refits gave increases of 0.000990 and 0.000996. The effect persisted when no eligible pair exchanged firearm damage in the preceding half second. This comparison uses the product of the joint model's own conditional marginals.

The highest-ranked pair was correct in 254 of 340 unique events. At 30% probability, 144 calls yielded 77 hits against 80.2 expected, 67 false alarms and median warning of just 125 ms on hits. Adding recent gunfire and footsteps to the base improved series Brier by 0.000627 with uncertainty spanning zero and the sign reversed on maps. Cue timing remains inconclusive. These are spectator forecasts. Demo events cannot establish what a player heard.

Next test a minimum quarter-second lead with earlier hits retained as competing outcomes. Compare changes in aim and movement against shuffled live players before testing winner transfer. Development only. Validation and confirmation closed. See development/worldrelayduo16_scores.csv.

## A quarter second of warning

At the same half-second landmark, predict the first damaging pair in ticks 1–15 or 16–64. Keep all 2,964 opportunities. The GPU softmax resolves 89 early and 251 later unique events, 6 early and 2 later ties, 21 short round exits and 2,595 full quiet windows. Score only the 16 later pair probabilities, with zero targets for competing outcomes. This score has a different scale from the previous full multiclass score.

Use the last two available poses to estimate approach, speed and projected alignment after 125 ms of movement or turning. Rotations of these changes among live attackers or among live helpers preserve current poses and eligibility. Refit all variants with identical recent demo cues.

On held series the added motion and turn features reduced round-weighted later-pair Brier from 0.081686 to 0.081024. The paired 95% series bootstrap interval for improvement was 0.000163 to 0.001177. Map refits improved by 0.000626. The team refit improved by 0.000472 with an interval spanning zero. Giving every variant the same predicted total probability of a later unique event reduced the series gain to 0.000265 with uncertainty spanning zero. The static baseline ranked the correct pair first more often, 168 versus 163 of 251.

At a 15% threshold the motion model issued 175 calls with 29 hits versus 39.4 expected and median lead 375 ms on hits. The 146 false alarms make this unsuitable for commentary. Next separate event timing from conditional identity with nested calibration and a matched call budget. Development spectator forecasts only. Validation and confirmation closed. See development/worldrelaypace16_scores.csv.

## Can calibration rescue delayed calls?

Repeat the five held-series folds with four inner series folds for each training partition. Fit a regularized logistic recalibration of late unique-event probability using its log odds, conditional pair concentration and predicted early unique-event mass. Independently temperature-scale pair identity on inner unique late events. All 2,964 episodes remain in the timing task. The conditional identity score covers 251 unique late events.

Identity scaling lowered conditional log loss from 1.1695 to 1.1366. With original timing, pair Brier changed from 0.081024 to 0.080996. The paired 95% series bootstrap interval for the change was −0.000322 to +0.000274. Recalibrating timing as well gave 0.081337 and increased overconfidence at the larger call budget. Keep the original motion forecast as the reference.

For offline selection take the highest confidence opportunity per round, then 10 or 30 rounds per outer fold. With 50 exact-pair calls the original motion forecast got 15 right against 15.0 expected. Full recalibration got 17 against 19.6 expected. At 150 calls those results were 25 against 34.8 and 24 against 45.3. Even dropping both names and ranking by original late event mass gave only 43 hits in 150 calls with median lead 438 ms. The CSV repeats model-level scores alongside each budget and task. These rankings require the whole round and cannot drive live calls.

Next test whether directed damage forecasts improve round winner prediction against matched direct state and auxiliary-only heads. Keep commentary offline. Development only. Validation and confirmation closed. See development/worldrelaycal16_scores.csv.

## Does damage supervision improve round prediction?

At half a second after the original kill, forecast victory for the killer's side across 2,964 opportunities in 1,471 rounds. Use current manpower, HP updated through the landmark, sampled equipment, side, clock, plant status, killer HP and a shared 16-unit encoder for the eligible damage pairs. Keep all competing exits. Match initialization, 60 updates and winner loss across three seeds and five series-disjoint folds. Average seed probabilities before scoring with equal total weight per round.

Adding damage supervision at weight 0.25 lowered development winner Brier from 0.135522 to 0.134459. The paired 95% series bootstrap interval for the reduction barely cleared zero at 0.000016 to 0.002066. Feeding detached early and late pair probabilities into the winner head as weights on pair features gave 0.134513. Replacing each timing matrix by the product of its own marginals at equal mass gave 0.134488.

The decisive control rotated 337 of 340 unique damage labels to another eligible pair during auxiliary training while retaining timing, ties, short exits and silence. True damage Brier worsened from 0.201749 to 0.221972, yet winner Brier was 0.134443. The difference from correct supervision is within uncertainty. The gain over direct prediction could come from timing or regularization. There is no demonstrated winner benefit from learning the correct pair here.

Next separate timing-only supervision from unrelated labels shuffled within training folds and repeat across maps and teams. Development only. Validation and confirmation closed. See development/worldrelaygain16_scores.csv.

## Is timing supervision responsible for the winner gain?

Across 5 series folds, 8 maps and 45 team pairings, refit the same winner network with three seeds. Exclude all test series from training and both test teams in team refits. Collapse the damage loss over candidate pairs, retaining early and late unique hits, early and late ties, short exits and quiet windows. Compare with labels permuted only within each training fold by killer side and living roster counts. Each seed gets a fixed permutation. About 22.2% of labels changed because silence dominates. No stratum had a single row.

On held series, timing-only winner Brier was 0.134448 versus 0.135522 direct, 0.134459 with full pair supervision and 0.134403 shuffled. On maps timing scored 0.136390 versus 0.136810 shuffled. On teams timing scored 0.135798 versus 0.136140 shuffled. All three paired 95% series bootstrap intervals comparing timing and shuffled supervision included zero. Full pair supervision predicted event timing better than timing-only across all splits, yet yielded worse winner Brier on held teams by 0.000499 with interval 0.000141 to 0.000886.

The shuffled task retains roster priors. These results cannot isolate a winner benefit from correct timing labels. Next test whether early stopping the direct network reproduces the apparent benefit and compare against roster-conditioned class frequencies without event labels on individual rows. Development only. Validation and confirmation closed. See development/worldrelaytime16_scores.csv.

## Training duration and constant damage targets

In each of five outer development series folds, select among 10, 20, 30, 40, 50, 60, 75 and 90 updates by winner Brier on the four inner series folds. Average three seeds before selecting each model's checkpoint. Keep all other training settings fixed. Compare real damage timing against the same target distribution on every training row and against distributions grouped by killer side and surviving counts. Compute both distributions from round-weighted training rows alone. Smooth each group with ten rounds of global frequencies.

Direct winner training selected 40 or 60 steps and scored 0.135456. Real timing scored 0.134584. The 95% paired series bootstrap interval for the reduction barely cleared zero at 0.000012 to 0.001772. Full pair supervision scored 0.134765, the count prior 0.134671 and the global prior 0.134793. None separated clearly from timing. At 60 steps the constant target alone reached 0.134472 versus 0.134448 with real timing. Direct Brier deteriorated from 0.135172 at 40 steps to 0.138293 at 90 while the constant target kept it near 0.13445 at 90.

This supports a regularization explanation for much of the earlier gain. The constant target still acts through a varying live-pair mask. Checkpoint curves are descriptive and only nested scores use training-side selection. Next test a spatial target at first death. Measure whether the killer can move out of every helper's estimated firing line within half a second, controlling for present access and distance. Development only. Validation and confirmation closed. See development/worldrelaycurve16_scores.csv.

## Do nearby escape routes predict a trade?

At each of 3,158 first kills, sample eight horizontal endpoints 80 units from the killer's latest pose. Check clearance with six parallel rays and ground support midway and at the endpoint. Hold helpers, smoke and flash state at the sampled time. Count directions with estimated access for at least one living helper and measure alignment. Include the 155 cases with no passing direction as a separate indicator. These are geometric probes. They do not simulate player collision, acceleration or actual perception.

In 317 cases at least one helper had estimated access at the initial pose. Of these, 183 returned the kill within three seconds (57.7%). Without initial access there were 538 returns in 2,841 cases (18.9%). Consequently most returns began without a clear line from a helper.

Against current geometry, range, aim, manpower, killer speed, resources and feasible direction count, radial coverage changed held-series trade Brier from 0.134474 to 0.134733. Weighting directions toward recent movement scored 0.134722, reversing scored 0.134779 and rotating 90 degrees scored 0.134797. Map refits slightly favored forward coverage while team refits favored the baseline. All overall paired 95% series intervals versus baseline included zero.

Next isolate how a firing line opens. At a fixed later clock compare moving helpers alone, moving the killer alone and updating both from the initial pose. Keep earlier returns separate and use a common remaining deadline. Development only. Validation and confirmation closed. See development/worldrelayescape16_scores.csv.

## Whose movement opened the trade angle?

At half a second after the kill, 2,971 episodes remained eligible and 174 returns had already occurred. Among 8,567 living helper–killer pairs, 198 gained estimated access between sampled poses. With smoke and flash held at the later sample, updating only the helper's position and crouch opened 142 lines that updating only the killer could not. The reverse held for 17. Either update sufficed for 9, both were required for 23 and 7 were open even at the old positions with updated utility. Of 88 subsequent trades by helpers with newly open lines, 62 came from the helper-only group and 6 from the killer-only group. These counts partition observed geometry and cannot establish what players saw or intended.

At one second, 2,773 episodes and 379 potential future returns remained. Both updates were necessary for 52 newly open lines and those helpers made 27 returns. The clocks overlap. At each clock more than three quarters of future returns still came from helpers without estimated access.

The GPU choice model predicts the named responder or no return by the original three-second deadline. Compare summed helper Brier with current geometry, aim, initial access, movement distances, manpower and resources held in common. Adding reconstructed lines changed held-series Brier by −0.000018 at half a second and −0.000292 at one second. Both paired series intervals crossed zero. At one second team refits improved by 0.000493 but map uncertainty reached zero. At half a second a 30% history threshold yielded 128 hits in 298 episode calls with 344 ms median warning on hits.

Next forecast which initially blocked helper will open a line before a return. Include earlier deaths and returns as competing events. Test whether recent turns, motion and demo cues anticipate that transition. Development only. Validation and confirmation closed. See development/worldrelayopen16_counts.csv and development/worldrelayopen16_scores.csv.

## Can a blocked teammate step into the fight?

At death, freeze 8,897 blocked helper–killer pairs. At half a second, require a live helper, live killer, active round and clear estimated access at the latest sampled pose. Retain 549 competing exits as negatives. The 198 positive samples were observed 17 to 32 ticks after death, median 29 ticks. Of these, 88 helpers subsequently returned the kill by the original three-second deadline.

Probe lateral steps of 40 and 80 units in both directions from each helper's initial pose, keeping the killer fixed. Check path clearance at two heights, endpoint ground support, static sightlines, smoke and flash. These probes estimate opportunities and omit full player collision and movement physics.

On held series, adding route availability and movement toward an opening to geometry, motion and demo cues reduced round-weighted opening Brier from 0.020996 to 0.019400, a 7.6% relative reduction. The paired 95% series bootstrap interval for improvement was 0.000387 to 0.002897. Map and team refits also improved with intervals above zero. Route availability alone scored 0.019419. Reversing velocity or borrowing another blocked helper's velocity produced similar results. The evidence favors nearby openings over correctly identifying movement intent.

Offline, selecting the top 100 distinct rounds gave 33 correct opening calls against 50.3 expected, up from 19 correct with motion and cues. For the stricter opening followed by a named trade, 15 of 100 calls hit and the Brier difference remained uncertain. These are spectator estimates. Next test route features directly on all named trades, with matched killer-side probes and live helper swaps. Development only. Validation and confirmation closed. See development/worldrelaypeek16_scores.csv.

## Do lateral openings predict the named trade?

At each of 3,158 deaths, compare the same 40 and 80 unit lateral probes on both players in each live helper–killer pair. The baseline includes feasible movement in both directions for each player, current access, aim, range, speed, resources and recent demo shots and steps. Probe features mark whether a sampled endpoint permits helper access or breaks an existing line. Fit a single choice model over live helpers and no return within three seconds.

Held-series summed helper Brier fell from 0.170912 to 0.168053 using both sets of openings. The paired 95% series bootstrap interval for improvement was 0.000262 to 0.005621. Helper probes alone scored 0.168632 and killer probes alone 0.169668. Rotating the combined access features among living teammates gave 0.170969. Map refits improved by 0.002999. Team refits improved by 0.002127 with uncertainty spanning zero. Fixing total trade probability to the baseline left a smaller series improvement of 0.001283 with an interval narrowly spanning zero.

For the 2,841 episodes without initial helper access, the top 100 distinct rounds ranked offline yielded 61 correct calls against 51.9 expected with median lead 500 ms, versus 50 correct at baseline. Across all episodes the same budget yielded 66 correct versus 69 at baseline. The earlier two-stage model scored 0.159728 on the full cohort, so this single-head result provides no new overall best. Next add the probes to that stronger risk and responder model and separate gains in each stage. Development spectator estimates only. Validation and confirmation closed. See development/worldrelaylane16_scores.csv.

## Lateral openings help predict whether a trade happens

Reproduced the earlier two-stage named trade baseline on all 3,158 episodes in each development split. Use the same 40 and 80 unit lateral probes, pooling over live helpers for occurrence and keeping each helper separate for conditional identity. Freeze one forecast at its baseline while changing the other. The helper risk variant includes feasibility for both players and helper access probes only in the occurrence head.

Held-series occurrence log loss fell from 0.405010 to 0.397086. The paired 95% series bootstrap interval for the reduction was 0.002561 to 0.013474. Map and team refits also improved with intervals above zero. With responder forecasts unchanged, summed helper Brier fell from 0.159728 to 0.158063. The series interval barely excluded zero and the map interval included zero. The top 100 distinct rounds selected offline yielded 69 correct names against 74.8 expected with median lead 359 ms, compared with 65 correct at baseline.

Adding both sets of probes to both heads worsened conditional identity log loss from 0.617994 to 0.620874 and reduced correct first choices from 531 to 527 among 721 trades. Rotating probes among live helpers preserved pooled risk by construction. The occurrence result gives no evidence that the model can identify who will swing more accurately. The helper risk variant was explored after seeing the combined results. These are development estimates only.

Next test whether a second defender covers each helper's projected firing position. Compare safe versus unrestricted openings on named trade and subsequent survival. Keep advice separate from spectator information. Validation and confirmation closed. See development/worldrelaystage16_scores.csv.

## Does another opponent cover the projected peek?

Among 722 helper–killer pairs with a feasible sampled firing position, another living opponent had estimated access to every such position for 68 pairs. A further 35 had both covered and uncovered options. Freeze defenders at the initial sample and check access and aim to the shifted helper. The current-position control includes defender count, nearest distance, access and alignment. All models retain the previous lateral route features in the occurrence head.

In 3,158 episodes there were 721 returns. Within one second 63 traders died, including 62 killed by another opponent. Ten rounds ended before the full second and 648 traders survived the window. Fit separate forecasts for a named return and for a named return with full survival, counting short exits as negatives for the joint event.

Adding endpoint coverage to both heads lowered held-series trade Brier from 0.158100 to 0.157047. The paired 95% series interval for the change was −0.002356 to +0.000292. The joint survival score moved from 0.147849 to 0.147382. Both scores moved in the same direction on map and team refits, with all intervals crossing zero. Swapping endpoint features across live teammates while keeping pooled risk fixed scored 0.157262 for trades. Correct player assignment remains unresolved.

In the top 100 distinct rounds selected offline, the full model got 68 trades right against 77.1 expected and 65 surviving traders against 72.4 expected. Both had median lead 375 ms to the return. These probes describe possible positions from spectator data. Next compare with per-helper unrestricted openings in the choice head and a control that rotates defenders' aim while preserving access. Development only. Validation and confirmation closed. See development/worldrelaysafe16_scores.csv.

## Does defender aim add information beyond projected coverage?

Hold all probe endpoints, wall tests, smoke, flash and current defender features fixed. Include unrestricted opening availability for each helper in the responder head. Compare projected access alone with the maximum alignment of a covering opponent, reflected defender yaw around the current helper bearing, and yaw and pitch exchanged among other living defenders. Verify that reflection preserves current angular error within 0.05 degrees. Only 91 of 3,158 episodes had a covered firing endpoint. Reflection changed the projected alignment score by more than 0.0001 for 101 helper pairs and swaps changed it for 94.

For held series the named trade Brier was 0.156996 with coverage alone, 0.157037 with actual alignment, 0.157035 reflected and 0.156940 swapped. Actual alignment also trailed coverage alone by small amounts on map and team refits. For a named trade with one second of survival, actual alignment scored 0.147400 versus 0.147386 with coverage alone. All three paired series intervals for that survival comparison included zero. In the top 100 offline calls, both variants identified 69 traders and 63 surviving traders. The previous full model reproduced on all splits.

Keep coverage alone as the simpler reference. These sparse spectator estimates give little evidence for projected aim at the original death. Next test closer to contact, when a previously blocked helper first gains sampled access. Predict who deals damage first, separating the killer, helper and another defender with a common deadline. Development only. Validation and confirmation closed. See development/worldrelaymirror16_scores.csv.

## Aim at the first sampled opening

Of 8,897 initially blocked helper–killer pairs, 754 had a sampled opening within two seconds while both were alive. Exclude 92 where qualifying damage occurred from the original kill through the opening tick. Start each forecast at the opening sample. The remaining 662 opportunities span 486 rounds. Through three seconds after the original kill, helpers damaged the killer first 327 times, killers damaged the helper first 196 times and another opponent damaged the helper first 48 times. There was one tied category, 28 early stops and 62 quiet windows. Sampling can miss brief openings and fast fights.

For this six-outcome task, adding current alignment to geometry, speed, resources and recent shots and steps reduced held-series multiclass Brier from 0.645059 to 0.593534. Freezing angles at the previous pose while retaining current locations scored 0.619192. The paired 95% series interval for the improvement over frozen angles was 0.013063 to 0.039571. Current aim beat frozen aim on map and team refits as well. Using only the two duelists' angles scored 0.592517. Other defenders' alignment gave no clear additional benefit.

The top 100 distinct rounds ranked offline yielded 70 correct first-damage categories against 75.3 expected and 52 correct without aim. Median lead on hits was only 14 ticks (219 ms). These are conditional spectator forecasts, with no evidence of what players perceived. Next project movement 125 ms forward and backward to test crosshair lead beyond current aim. Retain earlier damage as a competing outcome for a longer warning target. Development only. Validation and confirmation closed. See development/worldrelaycontact16_scores.csv.

## Does projecting the target extend warning time?

At the same 662 sampled openings, extrapolate each duelist's target 125 ms from the two most recent poses and their exact tick spacing. Hold the observer still. Compare with reversed velocity, horizontal rotation by 90 degrees and reflected yaw preserving current angular error. All projections use straight lines without collision modeling. Include a tighter five-degree alignment feature at the current position to control for extra aim resolution.

Held-series six-outcome Brier was 0.593534 originally, 0.590546 with tighter current alignment and 0.591423 adding forward projection. Reflected aim scored 0.591429. Forward projection also trailed tighter current alignment on map and team refits. No reliable gain from extrapolation emerged.

For a quarter second of warning, retain 275 earlier first hits as separate competing categories alongside ties, exits and silence. Score only the three later hit probabilities on every row, including 296 later hits. This Brier has a different scale from the six-outcome score. Forward projection scored 0.355855 versus 0.355721 originally. In the top 100 distinct rounds ranked offline, it gave 34 correct calls against 42.6 expected with median lead 383 ms, compared with 36 correct at baseline.

Next test lateral braking before contact and whether it improves first-hit forecasts beyond current speed and aim. Demo motion alone cannot establish key inputs. Development spectator estimates only. Validation and confirmation closed. See development/worldrelayahead16_scores.csv.

## Slowing down before contact

At the 662 eligible openings, project the two preceding displacement intervals onto the same horizontal axis perpendicular to the duel. Use actual sample gaps of 8, 16 or 32 ticks. Compare lateral speed loss, reversal and a drop from above 100 to below 50 units per second against a control including latest lateral speed, direction, crouch, ammo availability, reload, scope, sampling gaps and aim. The threshold fired for 25 helpers and 18 killers. This is a coarse motion proxy. Demo positions cannot establish counter-strafe inputs.

Adding braking worsened first-damage Brier from 0.590334 to 0.593010 on held series. It also worsened map and team refits by 0.003510 and 0.006485, with both paired 95% series intervals excluding zero. Rotating braking features among live teammates scored 0.590669 on held series. The additional movement history gave no reliable improvement on hits at least 250 ms away. In the top 100 offline rounds, braking yielded 32 correct delayed calls against 47.1 expected, versus 36 correct with the original current-aim model.

Retain the simpler reference. Next test whether the first firearm discharge after opening separates first-shot opportunity from first-hit conversion, including misses and competing shots. Keep actual future shots out of opening-time predictors. Development only. Validation and confirmation closed. See development/worldrelaybrake16_scores.csv.

## Who shoots first and who lands damage?

Across 662 eligible openings, compare the first logged firearm discharge by either duelist strictly after the opening through the earlier of either death, round end or the original three-second deadline. Helpers fired first in 289, killers in 325, both in the same tick in 27, and neither in 21. For a unique first shooter, link positive firearm damage to the named opponent within zero to two ticks, before another discharge by that shooter and within the same deadline. Six first shooters damaged multiple targets in this window. A discharge without linked damage could have targeted someone else.

Helpers who fired first linked damage to the killer in 97 of 289 cases (33.6%). Killers who fired first linked damage to the helper in 51 of 325 (15.7%). Even when the killer fired first, the helper won the first-damage race 136 times versus 128 for the killer. The opening is defined from the helper's side, so these rates cannot establish an inherent advantage or advice to delay a shot.

Fit three branches for helper first, killer first and all remaining outcomes using only opening-time inputs. Weight branch-specific predictions by estimated branch probabilities on held data. First-damage Brier on held series was 0.598270 versus 0.593534 direct, with 69 versus 70 correct calls per top 100 distinct rounds. First-discharge conversion Brier was 0.380390 versus 0.381857 direct. Neither task improved reliably across series, maps and teams.

Next separate ongoing bursts from fresh shots using only pre-opening gunfire, and test whether the killer is still oriented toward the fallen player. Development spectator estimates only. Validation and confirmation closed. See development/worldrelaydischarge16_counts.csv and development/worldrelaydischarge16_scores.csv.

## Rapid follow-up shots and the previous target

Among 325 openings where the original killer fired first, 133 followed their preceding shot by at most eight ticks. Only 11 of those 133 discharges linked to damage on the helper within two ticks, versus 40 of 192 after longer gaps. With a 16-tick cutoff the corresponding counts were 14 of 158 and 37 of 167. Shots on the opening tick count as history. The gap to the next shot is retrospective and never enters the forecast.

For 102 of the 133 rapid follow-ups, the killer's aim at opening was closer to the fallen player's last sampled living torso position than to the helper. Five linked damage to the helper, compared with six of the remaining 31. These are small observational groups. A short gap does not establish continuous fire, intended target or recoil state.

On all 662 openings, adding angular separation, recent shot counts and alignment to the previous target scored 0.597448 held-series first-damage Brier versus 0.590545 for precise current aim. Reflecting aim about the helper bearing preserved current angular error and scored 0.597740. Neither map nor team refits showed a clear gain over the current-aim model. For hits at least 250 ms away, the expanded model got 35 of the top 100 calls right against 44 expected.

Next investigate competing targets before death. At the first injury, predict whether the shooter damages the same player again, switches opponents or stops. Retain competing deaths and simultaneous hits. Development spectator estimates only. Validation and confirmation closed. See development/worldrelayswitch16_counts.csv and development/worldrelayswitch16_scores.csv.

## Does the shooter switch targets?

Freeze living opponents eight ticks after a fresh injury. Look for the shooter's first subsequent positive firearm damage through the next second, stopping at round end or the first death tick inclusive. Among 8,120 opportunities there were 4,832 repeats, 208 unique switches, 74 multiple-recipient ties, 1,501 death exits, one short round exit and 1,504 quiet windows. Only 150 switches remained after excluding cases where the shooter already damaged another opponent from injury through forecast time.

In those 150 fresh switches, picking the best aligned alternative with estimated access identified 129 recipients. Fall back to closest angular alignment when none has access. Pure alignment identified 123 and nearest distance 99. The paired 95% series bootstrap interval for the accuracy difference against alignment was +1.3 to +7.5 percentage points. These identity counts condition on a switch actually occurring.

Across all 7,871 fresh opportunities rank the alternative's alignment and access score minus the original victim's score. Taking the top 100 distinct rounds offline yielded only 30 correct switches, with median lead 15 ticks (234 ms). The other 70 include 22 repeats. These fixed rules use spectator geometry and damage logs. A change in damage recipient cannot establish deliberate retargeting.

Next compare a joint next-target head against separate repeat, switch and exit probabilities followed by conditional target selection. Retain ties and score switch calls without advance knowledge of a switch. Development only. Validation and confirmation closed. See development/worldrelaytarget16_counts.csv and development/worldrelaytarget16_scores.csv.

## One switch call per round

Use 7,871 fresh opportunities across 1,757 rounds. Rank the best alternative by current alignment and estimated access, falling back to angular alignment. Compare its score with the original victim's. Also add the 125 ms change in alignment margin due to turning alone, its reverse, or the combined change including movement. For each development fold, lower a threshold on training rounds until the next step would exceed one false alarm per 20 rounds. Freeze the threshold and take only the first qualifying opportunity in each held round.

With current alignment and access, held series yielded 34 correct names in 115 calls. That covered 34 of 140 switch rounds at 0.92 false alarms per 20 rounds. Adding the turn term yielded 27 in 112. Current alignment also led on map and team splits for this immediate task.

Require at least 250 ms of warning and only 74 rounds contain a qualifying switch. With its own training threshold the current rule got 12 of 98 calls right, with 15 additional correct names too late and 0.98 false alarms per 20 rounds. Median lead on the 12 hits was 531 ms. Adding the turn term gave 12 of 99. The low alarm rate masks poor precision. These are offline spectator diagnostics only.

Next use the same sequential evaluation on learned joint and staged switch forecasts with thresholds chosen from inner predictions. Development only. Validation and confirmation closed. See development/worldrelaypolicy16_scores.csv.

## Can the shooter’s next target be called in advance?

At 125 ms after injury, exclude 249 opportunities where the shooter already damaged another opponent during that interval. In 7,871 remaining observations across 1,757 rounds, predict the shooter's next firearm damage within one second, through the first death or round end. A joint model scores each live alternative alongside repeat, quiet, tie, death and round end. A staged model first estimates those branches with all switches pooled, then learns recipient choice on switches. Both use alignment, estimated access, proximity, health and demo cues. Five outer series folds use four inner folds to choose first-call thresholds with a training budget of one false alarm per 20 rounds.

Joint round-weighted multiclass Brier was 0.471874. Staging cost 0.000460 (95% paired series bootstrap interval 0.000112 to 0.000852, 3,000 draws). Among 150 observed switches, staging ranked the recipient first 131 times. Rotating probabilities among live alternatives dropped that to 24 while preserving switch probability. This tests identity given a switch. It says little about anticipating one.

Without knowing a switch would occur, staging got 30 of 99 first calls right across 140 switch rounds. The model assigned only 13.1 expected hits to those calls. Joint got 29 of 100. Requiring 250 ms lead and retuning thresholds gave 11 of 88 for staged and 9 of 90 for joint across 74 eligible rounds. The earlier alignment and access rule got 12 of 98. Neither learned model demonstrated a useful warning gain. The CSV expected column always sums full-window probabilities, so compare it only with immediate hits. Lead is median ticks on hits.

Next train separate early and delayed switch outcomes and check calibration under team and map refits. These are offline spectator forecasts. Actual perception and the effect on winning remain untested here. Development only. Validation and confirmation closed. See development/worldrelaybranch16_scores.csv.

## Learning a warning window

Keep the forecast clock and all 7,871 observations fixed. Predict the named first switch at ticks 16–64 after the forecast. Earlier switches compete with delayed switches. A pooled model scales any switch probability by the training fold's round-weighted late fraction. A timed model adds an early switch class. Both share recipient choice trained on all switches. Score the named delayed outcomes plus a single residual class with round-weighted multiclass Brier. Refit by series, held map and held team pair, excluding overlapping series and either held team in the team test. The previous branch experiment reproduced byte for byte after extracting shared inputs.

Of 76 delayed switches across 74 rounds, recipient ranking identified 67 on held series and 66 in each transfer test. Rotating among live alternatives reduced each to 14. Timing remains difficult. Pooled Brier was 0.016164 on held series. The timed model added 0.000080 (paired series bootstrap 95% interval −0.000021 to +0.000197). Both transfer estimates also favored pooling slightly with intervals spanning zero.

At a fixed 5% named probability, take the first call per round. Pooling yielded 9 hits against 6.27 expected in 86 calls, median lead 35 ticks, plus 17 correct names too soon. Explicit timing yielded 3 against 1.25 expected in 21 calls. False alarms fell from 0.88 to 0.20 per 20 rounds as coverage fell from 12% to 4%. On held maps and teams the timed model caught 2 and 4 rounds respectively versus 12 and 10 pooled. These thresholds give unequal call volumes. The small number of hits limits calibration conclusions.

Next test whether another opponent gaining a firing line over the first 125 ms predicts a delayed switch beyond current alignment, with a frozen-position control and matched alarm budgets. Offline spectator analysis only. Estimated access does not establish perception or causal impact on winning. Development only. Validation and confirmation closed. See development/worldrelaylate16_scores.csv.

## Did a new firing line precede a target switch?

Fix the proposed alternative by the earlier alignment and access rule at injury +125 ms. Predict whether that specific opponent receives the shooter's next damage at least 250 ms later within the original one-second window. This binary outcome has 62 positives in 7,871 observations. Its Brier score cannot be compared directly with the earlier multiclass scores. Use five series folds with four inner folds to set first-call thresholds at one false alarm per 20 training rounds.

Add changes in estimated helper-to-shooter access since injury, accounting for map geometry, smoke and observer flash. Controls hold both endpoints at current positions and crouch for the earlier ray test, or rotate the earlier access flags among living helpers. Keep current aim, access and recent gunfire and footstep features fixed.

Current features caught 5 of 74 switch rounds with enough lead in 77 calls. History caught 6 in 76 with 0.80 false alarms per 20 rounds and 38.5 ticks median lead on hits. Its probabilities summed to only 1.97 expected hits. Round-weighted binary Brier increased by 0.00000065 (95% paired series bootstrap interval −0.00000061 to +0.00000184). Fixed positions and rotated history each caught 5. One extra correct warning gives little evidence for using this cue. No transfer claim or player-facing advice follows from these spectator estimates.

Next move to the first kill and test a race between follow-up damage and a teammate's return kill within 500 ms. Check firing cadence beyond aim and access and separate simultaneous events. Development only. Validation and confirmation closed. See development/worldrelayopening16_scores.csv.

## What happens in the half-second after the opening kill?

Start at the unique first death of the round in the development preplant gun-kill cache, at least one second after freeze. In ticks 1–32 compare the killer damaging another opponent by firearm with a surviving opponent killing the killer by firearm. Other fights do not stop the clock. Among 1,749 rounds, 107 had follow-up damage first and 70 had a return kill first. There was one tie, one other killer death, and 1,570 with neither. Of the 177 clear outcomes, 116 occurred at least 250 ms after the trigger.

Classify the last two distinct shooter discharge ticks in the 32 ticks through the kill as fast if separated by at most seven ticks. Compare with slower gaps or a single discharge, excluding one missing history. A clear outcome occurred in 141/1,051 fast cases (13.4%) versus 36/697 others (5.2%). The 95% series bootstrap interval for the difference was +6.1 to +10.3 percentage points. Among clear outcomes, the follow-up share was 87/141 versus 20/36 with an inconclusive difference (−11.4 to +24.9 points).

The opening killer's side won 85/107 rounds after follow-up damage first versus 38/70 after a return kill first (79.4% vs 54.3%, difference interval +11.0 to +39.2 points). These are descriptive associations from 3,000 series resamples. The two outcomes differ in lethality. Weapon, spacing and exposure may explain the cadence association. Future outcomes cannot enter a forecast at the kill.

Next compare cadence with reciprocal aim error and access at the kill, controlling for shot count and weapon where available. Test whether cadence helps predict any exchange or its direction on held series. Development only. Validation and confirmation closed. See development/worldrelaycadence16_counts.csv.

## Separating shot count from firing cadence

At the opening death tick, check all four surviving opponents of the killer. A direction qualifies if the observer aims within 15 degrees of the other player's torso and has estimated map access without a smoke or flash flag. Codes 0 through 3 denote neither direction, killer only, opponents only and both. Both can involve different opponents. The same_pair, no_access and multi rows are overlapping diagnostics. Exclude one round with no recorded shooter discharge.

With either direction qualifying, 82 of 176 rounds (46.6%) produced follow-up damage or a return kill within 500 ms, versus 95 of 1,572 (6.0%) otherwise. Combining that rule with rapid fire gave 63 hits in 106 calls, covering 63 of 177 exchanges with 0.49 false alarms per 20 rounds. Requiring 250 ms lead left 30 hits in 106 calls, covering 30 of 116 eligible exchanges with 0.87 false alarms per 20. These are exploratory spectator rules. They do not identify who acts next or what players perceived.

The earlier slow comparison included single shots. Restrict to at least two shots, then compare fast and slow gaps within equal shot counts. Weight each cell by the product of group counts divided by their sum. The gap fell to +4.15 percentage points (95% series bootstrap −1.04 to +9.42). Also matching directional code, access, scope and positive ammo left 815 fast and 158 slow cases in shared cells, with +3.74 points (−0.70 to +8.06). Recompute overlap in each of 3,000 resamples. Weapon identity is unavailable. Cadence has no clear independent advantage here.

Next test continuous aim and spacing versus added cadence on held series, including a wrong-player control and separate follow-up and return probabilities. Development only. Validation and confirmation closed. See development/worldrelaytempo16_counts.csv and development/worldrelaytempo16_effects.csv.

## Who lands the next hit after the opening kill?

Forecast at the death tick in 1,749 development rounds. Compare outgoing firearm damage by the killer against either a lethal return (trade task) or any opposing firearm damage to the killer (damage task) in ticks 1–32. Pool ties and unresolved cases into the third class. For damage, 86 rounds had outgoing damage first and 161 incoming first. Fit three-class linear models on GPU with five series folds, held maps and held team pairs. Remove overlapping series and both held teams where applicable. Intervals resample series 3,000 times.

On held series, adding reciprocal aim and estimated access to spacing, equipment, health, side and shot count reduced damage Brier from 0.22147 to 0.18381 (improvement 0.03766, 95% interval 0.02557 to 0.05103). Replacing only the killer's geometry block with the nearest living teammate's gave 0.22160. The spacing-to-aim improvement persisted on held maps (0.03904) and teams (0.03734). For trades, the corresponding series scores were 0.16621, 0.15055 and 0.16552.

Keep predicted exchange probability fixed and assign direction by the training share. Damage Brier worsened by 0.00353 (0.00087 to 0.00605). The team interval barely crossed zero. Most improvement comes from anticipating contact. Cadence added a small series gain of 0.00150 for damage, uncertain on maps and teams. Weapon identity remains unavailable.

Call the more probable direction if its unconditional probability reaches 25%. For damage the aim model got 88 of 178 right against 85.2 expected, 1.03 false alarms per 20 rounds. Only 33 correct calls gave at least 250 ms warning. For trades it got 28 of 109 against 37.8 expected. These are offline spectator estimates. They do not establish player perception, causal advantage or round-win gains.

Next preserve exchange and direction probabilities while comparing a learned participant distribution with uniform and rotated assignments among the four survivors. Development only. Validation and confirmation closed. See development/worldrelayduel16_scores.csv.

## Which of the four survivors participates?

Keep the previous aim model's probabilities for outgoing, incoming and unresolved outcomes fixed across all identity comparisons. Fit separate conditional choices for each direction using the four living opponents at the opening death. Score eight named possibilities and one residual outcome in all 1,749 rounds. One same-direction damage event involved multiple opponents on the first tick. Divide its target mass equally and exclude it from unique-name hits.

Given the observed damage direction, reciprocal aim and estimated access plus distances to the killer and victim ranked the correct survivor first in 224/246 unique events on held series. Distance features alone got 196 and nearest to the killer got 157. The full named damage Brier improved from 0.19581 with distances to 0.18726 with aim (paired 95% series bootstrap improvement 0.00444 to 0.01278). Rotating the four predicted shares gave 0.24930 and uniform allocation gave 0.21212. Held maps and teams each yielded 225/246 conditional hits and about 0.0085 Brier improvement over distances. Adding health, positive ammo, reload, scope and flash indicators gave a small series gain that remained uncertain on transfer.

Without knowing whether or how the exchange occurs, call the top direction and name at 25% joint probability. Damage yielded 81 correct in 159 calls against 73.4 expected, covering 81/246 unique events with 0.89 false alarms per 20 rounds. Median lead was 13 ticks and only 31 hits gave at least 250 ms. Requiring a lethal return on the incoming branch gave 159/177 conditional identifications but only 25/95 correct calls against 31.8 expected. These spectator forecasts establish neither actual perception nor round-win value.

Next compare recent aim, movement and discharge histories with histories swapped among live opponents, preserving current geometry. Test whether earlier warnings improve. Development only. Validation and confirmation closed. See development/worldrelayactor16_scores.csv.

## Do recent actions help identify the survivor?

Keep the opening-kill forecast clock, all 14 current player features and both direction probabilities fixed. Add speed, braking, movement toward the killer and turning from ticks −16, −8 and −1, plus recency of recorded gunfire and step emissions in ticks −32 through −1. Four incomplete pose histories receive zero motion and turn values. For the swap control, assign every survivor another living teammate's history by minimizing total squared differences in current proximity, alignment and access. Recompute approach along the recipient's current bearing. This changed 6,958 of 6,996 histories. All six current-state reference rows reproduced within numerical tolerance.

On held series, full history changed named damage Brier by −0.000082 from 0.186756 (paired 95% series bootstrap interval −0.000564 to +0.000412). Swapped history changed it by −0.000036. Full history gave 82 correct calls out of 159 versus 80 of 158 for current state, but both provided just 30 correct calls with at least 250 ms lead. Both gave 14 early enough hits on the trade task. Emissions alone slightly reduced damage Brier across all three splits, with every interval spanning zero. No reliable improvement in advance warning. Emissions cannot establish what a player heard.

Next put the history features into the prediction of whether an exchange occurs and in which direction. Compare with the fixed direction baseline and a matched swap, then assess whether predicted exchange probabilities add round-win information beyond direct features. Development only. Validation and confirmation closed. See development/worldrelaytrace16_scores.csv.

## Does anticipating the exchange improve round forecasts?

At 1,749 opening deaths select the survivor with the highest combined accessible aim in both directions plus proximity to killer and victim. Add that player's pre-kill movement, turns and recorded gunfire and steps to current geometry, killer cadence and state, team resources and time. A matched live teammate swap changed 1,740 histories. Refit five seeds per condition. Forecast four outcomes within 500 ms. There were 1,502 unresolved or tied rounds, 86 with outgoing damage first, 70 with incoming damage first and a firearm return kill before outgoing damage, and 91 other incoming-first cases.

On held series, adding history to the auxiliary model lowered race Brier from 0.20011 to 0.19688. Swapped history scored 0.20180. The actual-minus-current difference was −0.00323 (95% paired series bootstrap −0.00699 to +0.00052). Point estimates also favored actual history on maps and teams, with intervals crossing zero. At 25% predicted probability for the stronger direction, actual history got 105/214 right versus 92/200 current, with 43 versus 34 hits at least 250 ms ahead. False alarms per 20 rounds were 1.25 versus 1.23. These are spectator estimates and identify neither the exact responder nor actual perception.

The direct killer-side winner model using current features scored 0.19040 Brier. Adding auxiliary race supervision scored 0.19100 and feeding detached predicted race probabilities to the winner scored 0.19102. With actual histories the corresponding scores were 0.19145, 0.19235 and 0.19239. These are jointly trained heads with identical initializations and held-series evaluation. No realized race label enters the winner inputs. Retain the direct baseline. The short-horizon signal has yet to improve winner prediction.

Next separate movement, turns and emissions in the race model, with paired actual-versus-swapped intervals. Test whether spatial context such as an isolated defender changes the value of a predicted return. Development only. Validation and confirmation closed. See development/worldrelayimpact16_scores.csv.

## Which history cue helps anticipate the next exchange?

Refit the five-seed auxiliary model with each history block alone, retaining current inputs. Compare each with the same block taken from a geometry-matched living teammate. Current and full-history race scores reproduce the previous run within 0.00001. In 1,749 development rounds the clearest single cue was how recently the selected survivor fired during the half-second before the opening death.

Gunfire reduced four-class race Brier from 0.20011 to 0.19637 on held series, 0.20133 to 0.19653 on held maps and 0.20190 to 0.19758 on held teams. The paired series bootstrap interval for the series improvement was 0.00023 to 0.00746. Against swapped gunfire the improvement was 0.00270 with an interval spanning zero on series. Map and team refits favored the correct player with intervals excluding zero. These exploratory intervals share rounds and do not correct for multiple comparisons. Steps alone had little effect. Movement alone increased loss on all splits.

At the same 25% direction threshold, gunfire gave 102/217 correct calls with 41 at least 250 ms ahead versus 92/200 with 34 early enough. False alarms rose from 1.23 to 1.32 per 20 rounds. Winner Brier worsened slightly from 0.19100 to 0.19149. A logged shot may indicate an ongoing engagement. It does not establish that a player heard or reacted to it.

Next test the value of a predicted return against site isolation using worldsiteaccess16.distances on the opening poses. Compare the killer's route proximity and the nearest supporting CT at the site closest to an attacker, with opposite-site and no-interaction controls. Development only. Validation and confirmation closed. See development/worldrelaycue16_scores.csv.

## Does a lone defender change the value of a predicted trade?

At 1,749 opening deaths, fit GPU ridge logistic models for the killer's side winning. Include current state and selected survivor gunfire. Estimate the chance of incoming damage first followed by a return kill before outgoing damage within 500 ms. For each outer split, obtain training probabilities from inner held series and test probabilities from outer training only. Exclude overlapping series and both held teams on team refits. Use ten times the probability as a feature. Series forecasts summed to 69.5 returns against 70 observed.

Select the site closest by route to any live attacker. Use both leading attackers, the closest CT, nearest CT excluding the killer, and CT killer proximity. Weight CT killer proximity by attacker proximity and one minus supporting CT proximity for the isolation term. All proximity scores decay exponentially over 900 units. Approximate footprints and navigation paths gave 31,416 routed distances out of 31,482 live player-site pairs. Use direct distance on failures. No future plant enters.

Series winner Brier moved from 0.18960 to 0.18874 with return risk alone, a small uncertain gain. With site features and risk it was 0.18847. Adding isolation times return risk worsened it to 0.18854, with similar results on held maps and teams. This does not establish a different trade value for isolated defenders.

Unexpectedly, retaining attacker pressure and measuring CT proximity at the opposite site gave 0.18804 without risk and 0.18734 with it. The latter improved over risk alone by 0.00139 (paired series bootstrap 95% interval −0.00041 to +0.00311). Follow-up comparisons combining both CT sites or averaging them did not consistently improve this. The opposite site contains real rotation information and is an imperfect negative control. These exploratory results cannot establish why the association appears.

Next separate rotation distance from map and side effects by comparing actual distant defenders with matched within-map permutations and independent site rankings. Development only. Validation and confirmation closed. See development/worldrelayanchor16_scores.csv.

## Opposite-site coverage or rotation distance?

Keep cross-fitted return risk and the two nearest attackers' route proximity to the site closest to a live attacker. Add just the nearest surviving CT's proximity to the opposite site, excluding the killer. On held series, killer-side winner Brier fell from 0.18820 to 0.18707. The 95% paired series bootstrap interval for the improvement was −0.00008 to +0.00232. Small gains on held maps and teams also had intervals spanning zero.

Compare eight refits with support permuted within map, selected site, killer side and clock band (before or after 45 seconds), separately inside train and test. Average losses over permutations. Singleton test cells retained their original values in 25 series, 3 map and 128 team observations. Permutation increased loss by 0.00127 on series (0.00012 to 0.00240), 0.00122 on teams (0.00016 to 0.00222) and 0.00071 on maps (−0.00062 to 0.00191). Using support at the pressured site instead gave 0.18824 on series. These are exploratory controls sharing the same rounds.

The previous full opposite-site model reproduced on all three splits. Adding the opposite defender's route proximity to the pressured site changed series loss by −0.00007 with no clear benefit. Straight-line proximity and independently sorted site rankings also failed to isolate a rotation mechanism. These measurements describe positions at the opening death. They cannot establish intent or a causal advantage.

Next test whether opposite-site coverage predicts a subsequent plant there versus continued pressure at the nearer site or no plant. Retain early round endings and keep future labels out of inputs. Development only. Validation and confirmation closed. See development/worldrelayrotation16_scores.csv.

## Does opposite-site support predict where the bomb goes?

At the opening kill, define the nearer site by shortest live attacker route. Among 1,749 rounds, 650 plants were there, 203 were at the other site and 896 rounds had no plant. Assign eventual plants from planter coordinates using the closest 3D site footprint. All planted rounds had positive lead within round end. The largest observed distance to a footprint was 147 units. Plant time and position enter labels only. Inventory identified a live carrier in 1,418 rounds.

Adding the nearest supporting CT's route proximity at both sites to current state, attacker access and carrier routes lowered three-class Brier from 0.52115 to 0.51045 on held series (paired series bootstrap improvement 0.00557 to 0.01559). Improvements were 0.01333 on held maps and 0.01134 on held teams. Exclude the opening killer from CT support. Opposite-site support alone improved the series score by 0.00773. Most of that gain came from estimating nearer-site plants and no plant. Opposite-site binary Brier changed only from 0.09800 to 0.09773.

At 50% unconditional probability the two-site support model got 267 of 394 calls right against 255.6 expected, covering 267 of 853 plants with 1.45 false alarms per 20 rounds and 14.7 seconds median lead. All hits were nearer-site plants. At an exploratory 25% threshold for opposite-site plants, it got 34 of 118 on series and 20 of 99 on maps. This does not establish reliable detection of rotations or fakes, or better round-win prediction.

Next compare the carrier's recent route change with the rest of the attacking group and swapped carrier identity. Keep all no-plant outcomes. Offline spectator use only. Development only. Validation and confirmation closed. See development/worldrelayplant16_scores.csv.

## Is the carrier moving with the group?

Freeze both sites at the opening death and measure progress toward each over the preceding half-second. Compare the current carrier with the mean of the other living attackers, their agreement and a swap with the living teammate closest in current two-site proximity. Keep current features fixed and recompute the group after swapping histories. All 1,418 identified carriers had a valid match. Zero the added features in the remaining 331 rounds. We do not know whether the current carrier held C4 throughout the interval.

Map routing can jump between nodes. Clip changes to ±180 units (988 attacker-site changes exceeded this magnitude), and test straight-line group progress separately. Current-state Brier reproduced on all splits. Held-series loss was 0.51045 for current state, 0.51140 with carrier movement, 0.50963 with group movement and 0.50995 with straight-line group movement. The group difference interval was −0.00291 to +0.00120. Agreement scored 0.51031 and swapping scored 0.50954. No reliable gain transferred across series, maps and teams.

At the exploratory 25% opposite-site threshold the group model got 39 of 129 calls right against 39.9 expected, covering 39 of 203 such plants. Current features got 34 of 118. At 50% the group model caught only one opposite-site plant. Earlier reporting referred to 394 calls, of which 267 were correct, out of 853 actual plants.

Next test whether a longer observation window after the opening kill reveals commitment. Keep early plants and round exits explicit and account for lost lead time. Offline spectator analysis only. Development only. Validation and confirmation closed. See development/worldrelaydrift16_scores.csv.

## How quickly does post-kill movement reveal the destination?

At one, two and five seconds after the opening kill, refit on ongoing unplanted rounds. Keep the original site ordering and opening features. Compare updated health and live counts plus the two closest surviving players per team to each site, measured at opening positions or refreshed positions. Opening and +32 tick poses matched across caches for all 1,749 rounds. The frozen control uses the same survivors, health and forecast clock as the refreshed model. No later plant or exit enters its features.

Held-series three-class Brier improved over frozen positions by 0.00217 at one second, 0.00552 at two and 0.01768 at five. At five seconds 10 plants and 25 other round endings had passed. On the remaining 1,714 rounds the score fell from 0.46654 to 0.44886 (95% paired series bootstrap improvement 0.01223 to 0.02271). Updating only attackers gave 0.45291 and only defenders 0.46386. The combined gain was 0.01944 on held maps and 0.01695 on held teams.

At five seconds the 50% site rule got 366 of 500 calls right against 357.9 expected, covering 366 of the original 853 plants. Median remaining lead was 10.25 seconds, with 310 hits at least five seconds ahead and 1.53 false alarms per 20 original rounds. Frozen positions produced 345 hits in 488 calls and 290 with five seconds of warning. Only one refreshed hit was at the opposite site. The improvement measures observable progress toward the nearer site and leaves rotations poorly covered.

Next test whether the actual paths of the survivors add to current positions and whether a cross-fitted plant distribution improves winner prediction at the same clock. Offline spectator estimates only. Development only. Validation and confirmation closed. See development/worldrelaycommit16_scores.csv.

## Do individual paths improve the five-second winner forecast?

Keep the same 1,714 ongoing unplanted rounds. Verify opening poses against the original cache and every five-second live mask against recorded deaths. For each survivor, measure changes in route proximity to both sites since the opener and since second two. Weight changes by current proximity and pool by team. Rotate histories among surviving teammates for a control. The baseline includes opening context, current health, counts and the two nearest survivors per team and site.

On held series, direct killer-side winner Brier was 0.156775 with current features, 0.156548 with paths and 0.156846 with swapped histories. The path difference interval was −0.00149 to +0.00120 by paired series bootstrap. Paths increased loss by 0.00077 on held maps and 0.00029 on held teams. This clock has five extra seconds of observations and a different eligible population from opening forecasts.

Fit separate GPU logistic models for plant occurrence and conditional opposite-site destination. Generate winner-training features on inner held series, preserving outer exclusions. Use predicted probabilities signed by killer side. Adding occurrence and destination to the current winner model scored 0.157113 on series. The change remained uncertain across all three splits. The current plant model gave 363 correct site calls out of 496 at 50% with 10.25 seconds median lead. Only two hits were at the opposite site. No reliable winner gain from either paths or these predicted transitions.

Next test live crossfire coverage and synchronized support around the leading attacker at five seconds, controlling for the same survivor positions and routes. Offline spectator research only. Validation and confirmation closed. See development/worldrelayprogress16_scores.csv.

## Simultaneous coverage at five seconds

For 1,714 ongoing preplant rounds forecast which side deals the first opposing firearm damage in the next second. Keep no hit and same-tick opposing hits together. There were 378 decisive outcomes. Add current team equipment and nearest enemy distance to the route baseline, then estimated access and aim, then recent gunfire and alignment by players who fired. Estimate access using map geometry, smoke and observer flash flags. Also test two living teammates covering the same opponent, their angular separation at that opponent and both firing during the preceding half-second. Rotate live teammates' headings for the pair features alone.

Held-series multiclass Brier went from 0.34756 with opening context and current routes, HP and counts to 0.33868 with equipment and range, 0.29112 with sight and aim and 0.27890 with gunfire. The last two improvements were 0.04755 and 0.01222 with paired 95% series bootstrap intervals of 0.03775–0.05764 and 0.00564–0.01918. Both improvements transferred across held maps and teams. At 50% the gunfire model got 44 of 87 calls right against 52.1 expected. Only nine correct calls led by at least 250 ms. Median lead was seven ticks.

Shared targeting was sparse. Only 25 rounds had two teammates within 15 degrees of a common accessible opponent. Adding pair features gave 0.27921 damage Brier and changed winner Brier from 0.15635 to 0.15625, similar to rotated headings at 0.15627. The snapshot cannot establish coordination or actual perception. No reliable winner improvement.

Next use a clock triggered by first accessible contact to increase shared-target coverage. Compare immediate pairs with staggered support, matching individual aim and range. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayfocus16_scores.csv.

## Immediate and staggered support after a kill

At preplant firearm deaths, check the kill tick and the next two 125 ms samples for an opponent within 15 degrees of the killer with estimated access through walls, smoke and flash filters. Take the first qualifying sample per round. This is sampled alignment and may include an already active fight. Wait the same 250 ms for all groups before forecasting. Of 666 triggers, 12 reached a plant or round end and 112 others lost the killer before or at the forecast. The 542 retained rounds include mid-round fights. Their results exclude those rapid returns.

Among retained rounds 23 had multiple opponents aligned immediately and 27 gained a different aligned opponent during the wait. The latter can include handoffs. At forecast time 32 had simultaneous alignment. Estimate a firearm return kill within the following second and the opening participant's team outcome, oriented to the killer. Control for reciprocal aim, range, access, recent discharge, manpower, team HP and equipment.

On held series timing and persistence changed return Brier from 0.17123 to 0.17065 (paired series bootstrap difference −0.00402 to +0.00350). At 50% probability it gave 111/157 correct calls against 104.2 expected, covering 111 of 196 returns with median lead 15 ticks. The baseline gave 110/157. Winner Brier moved from 0.15731 to 0.15655 on series but worsened from 0.16507 to 0.16681 on maps. No reliable advantage from these timing features. An initial run without team HP and equipment overstated the series gain.

Next forecast directly at the trigger to retain rapid returns and compare continuous support readiness with the 15-degree rule. Offline spectator estimates only. Development only. Validation and confirmation closed. See development/worldrelaypair16_scores.csv.

## Immediate trade calls at first sampled alignment

Retain all 666 first qualifying contacts per round, including mid-round kills. The immediate model uses only the trigger snapshot and earlier events. Of 300 firearm returns in the following second, 117 occurred through tick 16. Waiting 250 ms left 542 ongoing preplant rounds with the killer alive and 182 returns before the original deadline. The earlier study used a full second after waiting. Its separate results reproduced byte for byte after sharing trigger selection.

Adding the second opponent's alignment as a binary or continuous measure barely changed immediate held-series return Brier from 0.20749. For the best aligned opponent, adding their specific range and the killer's reciprocal alignment scored 0.20359. Adding health, positive ammo, reload and recent discharge as well scored 0.20241 (paired series bootstrap improvement over baseline 0.00155 to 0.00850). Gains persisted on map and team refits. Substituting a living teammate where available scored 0.20901. Positive ammo alone cannot establish readiness to shoot.

At a 50% threshold, the full immediate model caught 175 of 300 returns in 259 calls against 169.4 expected. The baseline caught 164 in 248 calls with the same 84 false alarms. Correct calls with at least 250 ms lead increased from 94 to 102. Waiting yielded 94 hits in 140 calls, only 38 with that much warning. These populations and alarm counts differ. Immediate winner Brier worsened from 0.16708 to 0.16862. No claim of improved round value.

Next isolate range versus reciprocal aim and test whether the killer is occupied with a different opponent at the trigger. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayinstant16_scores.csv.

## Which part of the duel geometry transfers?

On the same 666 development rounds, start with pooled geometry and team state, second alignment and the best aligned opponent's health, ammo flag, reload and recent fire. Adding that opponent's distance to the killer improved one-second firearm return Brier from 0.20625 to 0.20312 on held series. Paired 95% series bootstrap improvement was 0.00074 to 0.00549. Map and team refits improved by 0.00358 and 0.00336. The additional gain from the killer's reciprocal alignment was uncertain on all three splits. Substituting the closest range match among other live rivals where possible (625 rounds) weakened both distance and reciprocal angle results in separate tests, with intervals spanning zero.

Only 36 triggers had another live opponent within 15 degrees of the killer's aim with estimated clear sight. Adding competing alignment scored 0.20121 versus 0.20241 on held series, an uncertain gain with two additional false alarms and one extra hit at 50%. The blocked control worsened Brier. Heading does not establish attention. Adding competing alignment also worsened round winner Brier on all splits, from 0.16862 to 0.16892 on held series. Keep this exploratory and spectator only.

Next compare nested out-of-fold one- and three-second return and teammate survival predictions with matched direct and auxiliary-only round winner heads. Validation and confirmation remain closed. See development/worldrelaydivert16_scores.csv.

## How expensive was the trade?

In 375 three-second firearm returns from first sampled alignment, the original killer's side won 32/38 rounds when that killer took another opponent down before dying and 148/337 otherwise. The observed 84% versus 44% gap includes initial manpower and equipment differences. Just six one-second returns included an extra kill. These sparse outcomes warrant separate commentary in retrospective spectator review. They cannot establish the effect of a player's choice.

On 666 development triggers, classify four futures by opposing firearm return and extra firearm kill by the original killer. Windows begin at contact. Absence means no logged event in that window within the demo round, including early endings. Full survival is unknown. The script verifies order and reproduces the earlier one-second labels. Eight matched initializations train direct and multitask networks with the same trigger features. Compare the direct winner head, the multitask winner head without transition inputs, and the latter network's conditional win probabilities weighted by predicted branch probabilities. Only training labels select branches during fitting. This uses joint training in each outer fold with no second-stage stack.

Held-series winner Brier was 0.16928 direct, 0.17015 auxiliary and 0.17045 weighted at three seconds. The weighted model improved by 0.00084 on team refits but all paired series bootstrap intervals against direct included zero at both horizons. Three-second return calls at 50% caught 287/375 with 119 false alarms across 666 triggers, 288.3 expected hits and median lead 26 ticks. No promotion.

Next test whether the extra kill can be anticipated using exposure of a second opponent and allied cover, controlling for manpower and equipment. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaycost16_scores.csv.

## Who actually dies to the follow-up shot?

Of 168 original killers who scored another firearm kill within three seconds of first sampled contact, 148 first killed the opponent already most closely aligned toward them. This includes 30 of the 38 who were themselves traded in that window. No first follow-up victims tied. Only eight of the other 20 victims had an estimated clear line from the killer at contact. These are retrospective identities conditional on a follow-up kill. The unconditional frequency of killing that aligned opponent first was 148/666.

Add exposure of other opponents to the immediate readiness baseline, then helper counts and ranges on both sides, then the strongest helper alignment overall and beyond 50 degrees from the target's heading. The angle is a geometry proxy. Actual attention is unknown. Only 110 contacts had estimated support lines on either side. Rotating aim errors among living helpers on the same team while retaining access and distance changed 88 inputs.

Held-series follow-up Brier worsened from 0.16748 to 0.16827. At 50%, hits rose from 23 to 25 of 168 but false calls increased from 14 to 18. The full model expected 24.8 hits with median correct lead 24 ticks. Three-second return and winner Brier also worsened slightly. Paired series bootstrap intervals for full versus baseline included zero on series, map and team refits. The rotated control even beat real alignment on map return Brier. Earlier immediate scores reproduced byte for byte.

Next model the competing outcomes of the aligned duel directly, separating third-party interruptions and unresolved fights. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaycover16_scores.csv.

## Predicting which duelist takes damage first

At first aligned contact, find the first positive damage event within one second and separately the first death within three seconds affecting either the killer or the best aligned responder. For each horizon classify a direct firearm event in either direction, another outcome (including outside intervention, non-gun events and multiple records at the first tick), or no recorded event. Six damage triggers had tied records and no deaths tied. Earlier round endings can shorten observation.

Across 666 development rounds, the original side won 134/151 when the killer directly eliminated the responder first and 133/302 in the reverse case. Another 94 first deaths fell outside the direct firearm branches and 119 windows had no death of either duelist. These are observed associations.

Use eight matched initializations for direct winner, auxiliary-only winner (shared representation with event prediction), joint winner (also trained on conditional outcomes), and probability-weighted conditional winner. First damage auxiliary training improved winner Brier by 0.000335 on held series, 0.000271 on maps and 0.000298 on teams. All paired 95% series bootstrap intervals included zero. First death auxiliary training worsened all three. Weighting by predicted death outcomes scored 0.17111 versus 0.16928 direct on held series. The preceding cost study reproduced byte for byte.

At 50%, 190/283 responder elimination calls were correct versus 192 expected, covering 190/302 events with 93 false alarms. Median correct lead was 23 ticks and 120 gave at least 250 ms warning. Damage calls gave just 11 ticks median lead. Next isolate damage timing and attacker identity using earlier shots and prior HP loss with shuffled auxiliary labels. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaycontest16_scores.csv.

## Does real damage supervision beat a matched shuffle?

Within each training fold permute first damage categories three times among triggers matched on killer side, both live counts and number of clear lines toward the killer. About 56% of labels changed. Keep winner labels, eight initializations and optimizer steps fixed. The previous direct and damage results reproduced within 0.000001.

On 666 development contacts, true first damage supervision scored 0.168943 held-series winner Brier versus 0.169319 mean shuffled loss and 0.169277 direct. Its difference from shuffled loss had a paired 95% series bootstrap interval of −0.000975 to +0.000313. Map and team refits favored real supervision on average but intervals again included zero. One map shuffle edged out real supervision. Three permutations are a diagnostic only.

Count discharges over the last 8 and 32 ticks through the trigger for both duelists. Add incoming firearm HP loss and recency, then split out damage from the paired opponent or from others. In 130 triggers the pair exchanged at least one damaging hit in the last 32 ticks and in 198 another opponent damaged a duelist. Adding shot counts worsened direct winner Brier on all splits, especially team refits (0.17404 versus 0.16965). Adding pair history and damage supervision still scored 0.17298 on teams. These demo events cannot establish player perception.

Next test whether the smaller auxiliary benefit comes from predicting damage incidence, direction or timing under the same inputs. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayprior16_scores.csv.

## Does the damage gain survive more initializations?

Use 32 matched starts on 666 development contacts. Partition the next second into ticks 1–8, 9–16, 17–32 and 33–64. Each bin has four first damage categories (responder hits killer, reverse, other, tied records). A seventeenth outcome covers no observed damage. Sum predicted probability over compatible outcomes to supervise incidence, timing or direction. Compare joint likelihood with equally weighted timing and direction marginal losses. A compact four-class control merges ties into other and omits timing. Each variant keeps the same winner inputs and initialization within each start. The seed bank differs from the earlier eight-start study.

Compact damage supervision scored 0.169080 versus direct 0.169213 on held series. Its small gain reversed on map refits (0.168662 versus 0.168091) in all four eight-start blocks. Every auxiliary variant lost to direct on maps. Joint likelihood beat dual marginal training in all four series blocks but trailed direct by 0.000071 overall on series. All paired 95% series bootstrap intervals against direct included zero. No stable winner gain.

At 50%, the joint model called 405 first responder hits on held series, with 246 correct of 361 possible and 252.6 expected. Only 80 correct calls gave at least 250 ms warning. Median lead was 11 ticks. Spectator analysis only. Next move the forecast before the triggering death to test for actionable lead, including contacts that never develop. Validation and confirmation closed. See development/worldrelayfactor16_scores.csv.

## Forecasting the opening damage pair before either player takes gun damage

Start with 1,704 development rounds with a sampled 5v5 preplant clock before first opposing firearm damage. In 420 rounds a player aligned within 15 degrees on a current or projected line. Take the first qualifying clock and lowest angular error. Projection extrapolates the latest eight ticks of motion forward or backward by 16 and 32 ticks with geometry, smoke and flash proxies. Both directions enter selection symmetrically. No later poses are used. Score the first unique opposing gun damage within a second. Of 420 triggers, 126 matched the selected pair in either direction and 252 had no such damage anywhere in the next second.

Adding forward sight projections to current pair geometry, clock, side and recent step and fire emissions improved held-series pair Brier from 0.17643 to 0.16546 (paired 95% series bootstrap improvement 0.00011 to 0.02106). Map and team refits improved by 0.01072 and 0.01292. The reversed projection scored 0.17474 on series. Forward versus reversed intervals excluded zero only on map and team refits. Requiring current clearance for selection left 136 rounds and uncertain gains on all splits.

At 50%, forward projection caught 45 of 126 in 70 calls against 46.1 expected, with 25 false alarms. Current geometry caught 35 in 56 calls with 21 false alarms. Correct calls with at least 250 ms warning rose from 17 to 26, only six gave 500 ms. Naming the attacker caught just 8 of 90 in 19 calls. This supports testing spectator camera cues. No inference about hearing, actual awareness or round value.

Next compare identical alarm budgets and select pairs independently of projection using range and aim. Development only. Validation and confirmation closed. See development/worldrelaywarning16_scores.csv.

## Equal clip budgets before opening damage

On the original 420 triggers, ranking by one-second pair probability at 70 held-series clips gave 46 correct with forward projection versus 40 current. Of those, 25 versus 19 gave at least 250 ms warning. The earlier threshold study reproduced byte for byte.

Remove projection from selection. At each eligible clock select the smallest angular error among opponents within 1,200 units and 15 degrees. This yields 5,197 observations in 1,492 rounds. Weight rounds equally for fitting and Brier. Rank each round's best clock within its held fold and take one sixth of rounds rounded per fold. The maximum uses the whole eligible timeline, so this measures offline replay selection. It cannot establish live warning performance.

Training explicitly for 16–64 ticks of lead yielded 73 timely pairs from 249 held-series clips with forward projection versus 60 current and 58 reversed. This captured 73/127 available timely pairs. Of 249 clips, 32 more caught the pair too late and 144 missed. The model expected 65.4 timely hits. At least half a second of lead rose from 32 to 41. Gains over current were 13, 8 and 9 timely hits on series, map and team refits. Paired series bootstrap intervals on fixed selections were about [5,23], [1,16] and [0,19]. Selection was not rerun within bootstrap draws.

A narrower one-in-21 budget gave 29 timely hits in 72 held-series clips versus 25 current. The model expected 40, indicating overconfidence at the top. Next test a chronological first crossing with thresholds set inside training folds and one alert per round. Development spectator research only. Validation and confirmation closed. See development/worldrelaybudget16_scores.csv.

## Chronological opening alerts

Freeze thresholds from four inner series folds within each outer training set. At each sampled clock before the first opposing gun damage, select by range and aim as in the preceding study. Accept only the first threshold crossing per round. No second chance or test budget adjustment. All clock Brier scores reproduced. Of 1,704 eligible rounds, 1,492 provided a candidate and only 127 had a selected pair with 16–64 ticks of warning. All rates below use candidate rounds.

Targeting one call per six rounds, forward projection caught 72/127 in 257 calls versus 58 in 263 for current geometry and 55 in 260 for reverse motion. The paired series bootstrap difference from current was +14 [4,24]. Map and team refits gained 9 [2,17] and 13 [1,25]. Intervals resample fixed predictions. Forward caught 41 with at least half a second of lead. Among 185 misses on called rounds, 131 had no opening damage within a second, 28 were late and 26 named the wrong pair.

For a lower burden, sweep inner scores downward until the first threshold exceeding five false calls per 100 rounds and exclude that score. Count late alerts as false. Held series yielded 49 timely hits in 123 calls (50.1 expected, 4.96 false per 100 rounds) versus 41 in 123 current. The gain interval included zero [−3,21]. Map and team refits reached 5.70 and 4.83 false per 100. Only 23 of the 49 hits gave half a second of warning. This remains an offline spectator simulation with modest precision.

Next investigate the dominant premature alerts by separating brief projected sight from sustained exposure and checking a reversed-motion control. Development only. Validation and confirmation closed. See development/worldrelaycrossing16_scores.csv.

## Can slowing distinguish a committed peek?

For each directed pair take the smaller projected sight fraction at 250 and 500 ms. Only 119 of 5,197 candidate clocks had a positive value in either direction. Two samples cannot establish uninterrupted exposure. Include overlap with current clearance. Compare against adding the equivalent terms from reversed displacement. Measure lateral displacement relative to the current duel axis over each of the previous two 125 ms intervals. Swap each player's motion for the next living teammate as a control. The earlier chronological alert table reproduced byte for byte.

With the one-in-six training target, adding persistence alone yielded 73 timely hits in 259 held-series calls versus 72 in 257. Reversed persistence gave 71 in 262. Adding lateral motion and its slowing interaction with persistence improved clock Brier from 0.030709 to 0.030141, with the same direction on map and team refits. All three paired series bootstrap intervals included zero. Substituting teammate motion in the motion-only addition scored 0.030839 versus 0.030283 with real motion.

The interaction yielded 68 timely hits against 66.7 expected in 263 alerts. Premature calls rose from 131 to 139. At the lower false alarm target it caught 48 in 123 versus 49 in 123. Keep the previous alert model. Next split premature calls by time to opening damage and whether the same pair eventually fights. Test a separate delayed-contact forecast. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaysustain16_scores.csv.

## How often do premature alerts name the right pair?

Reproduced all previous chronological opening scores. Among the 131 premature forward alerts on held series at the one-in-six training target, 20 named the opening pair at 65–192 ticks (11 in the second second and nine in the third). Ten shared one player, nine shared neither and one was ambiguous in that window. The remaining 91 had no opposing firearm damage until after three seconds. Of those, 25 eventually matched both players. These remain misses under the original clock. Location and direction are unscored.

Train separately for 65–192 ticks, retaining earlier events as negatives. Only 18/249 alerts hit against 38.2 expected, covering 18 of 158 available rounds. The current geometry model caught 17/254. No convincing delayed prediction gain.

A wider 16–192 tick target caught 92/258 with forward projection versus 82/272 current and 78/265 reversed. Only 22 of the 92 successes were beyond one second. Clock Brier improved from 0.07833 to 0.07590 on series and improved on map and team refits, with the paired team interval including zero. At the five-false-per-100 training target, forward projection yielded 63/131 against 68.4 expected, 41 with at least half a second of lead. The wider target changes the success criterion. Keep short and delayed results separate.

Next estimate competing chances of the selected pair, another pair or no opening damage over sequential time bins. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaydelayed16_scores.csv.

## Competing opening damage by time bin

Freeze the same forward features at each of 5,197 sampled clocks. For ticks 1–15, 16–64, 65–128 and 129–192, estimate the probability of opening firearm damage conditional on no earlier event. Among training events in each bin fit a second logistic model for the selected pair versus any other or ambiguous opening. Multiply by predicted survival through previous bins at inference. The probability mass across all branches including no recorded damage through three seconds sums to one. All earlier direct alert counts and Brier scores reproduced using the same inner series thresholds.

Delayed pair Brier improved from 0.053538 to 0.052825 on held series, with a paired series bootstrap difference of −0.001089 to −0.000395. Differences also favored the hazard model on map and team refits with intervals excluding zero. At the one-in-six training target it caught 23/158 possible delayed pairs in 258 alerts versus 18 in 249 direct. Median warning was 107 ticks. Expected hits still exceeded actual hits by 12.7. The tighter false alarm target produced 11 in 79 versus 8 in 73.

Short alerts fell from 72 to 68 correct and wide alerts from 92 to 91 on held series. No opening damage through three seconds was harder to predict (0.169797 versus 0.168023). Keep direct short alerts. Next test whether pressure from the other eight players improves the competing opening and no-event forecasts. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayhazard16_scores.csv.

## Opening pressure beyond the selected pair

At each of 5,197 pre-damage development clocks in 1,492 candidate rounds, keep the selected pair fixed. Of the other 24 opposing pairs, eight share a player with it and sixteen involve neither. Pool peak proximity, alignment, estimated current and projected sight and their alignment products within each group. Add separate fractions of the other eight players emitting gunfire and step cues in the preceding half second. These are spectator demo events. Actual hearing and awareness are unknown. All previous pair-only Brier scores reproduced.

The direct model for an opening by another pair or an ambiguous first tick within three seconds improved from 0.14022 to 0.12488 with geometry and to 0.12217 with emissions. The paired series bootstrap improvement over pair-only inputs was 0.01335 to 0.02283. Map and team refits with emissions scored 0.12254 and 0.12104. No recorded opening within three seconds improved from 0.16802 to 0.15463 on held series.

Pooling all competitors together was nearly as good as separating shared players (0.12490 versus 0.12488). Reversing other-pair motion worsened the geometry result to 0.12828. Rotating alignment scores among teammates had an uncertain effect. The selected pair's wide-window score barely moved (0.07590 to 0.07589). This predicts when the chosen pair may be wrong. It does not identify the alternative pair or demonstrate better winner predictions.

Next isolate gunfire versus step emissions and evaluate chronological camera abstention with a fixed false alert target. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayfield16_scores.csv.

## Which emissions help, and when should the camera wait?

Keep the chosen pair's own cues and full geometry fixed. Add the fraction of the other eight players with at least one recorded step or firearm discharge in the preceding 32 ticks. For a competing or ambiguous opening within three seconds, held-series Brier moved from 0.124881 to 0.122157 with steps and 0.124875 with gunfire. Step gains persisted on map and team refits with all paired series bootstrap intervals excluding zero. Gunfire added no clear gain over steps. Step counts may proxy movement or round phase. Demo emissions cannot establish hearing.

For 16–192 tick pair forecasts, freeze thresholds from inner series folds. At the one-in-six training target, vetoing clocks where competing risk exceeds pair probability reduced competing or ambiguous calls from 44 to 19 in 258 held-series alerts. Quiet calls rose from 100 to 130 and timely hits fell from 92 to 87. An exploratory ranking score multiplying pair probability by both predicted opening activity and one minus competing risk yielded 94 hits in 253 alerts with 67 at least half a second early. These products rank clocks only. Expected hits use original pair probabilities.

At the five-false-per-100 training target the combined score yielded 69/140 versus 63/131 on series, with 4.76 versus 4.56 false calls per 100 candidate rounds. It caught 69 of 285 available rounds. Map and team gains were three and six hits with varying call counts. The series difference interval included zero. Original pair alerts and geometry and combined cue scores reproduced.

Next distinguish general movement from player-specific steps by controlling speed and rotating emitter identity before weighting by competing sight. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayabstain16_scores.csv and development/worldrelayabstain16_alerts.csv.

## How much do recorded steps add beyond speed?

For the eight players outside the selected pair, summarize mean and maximum horizontal displacement speed and the fraction above 140 units/s over five windows ending at or before the clock. Include both preceding half seconds and three shorter segments of the recent half second. Keep all geometry and the chosen pair's cues fixed.

The earlier step-only result reproduced. Competing opening Brier on held series was 0.124881 with geometry, 0.122157 adding the step fraction alone and 0.122663 adding speed alone. Adding steps on top of speed scored 0.122636, a difference of −0.000027 with a paired series bootstrap interval of −0.000218 to +0.000194. Map and team differences were −0.000075 and +0.000018. The incremental signal is uncertain. Step emissions may summarize movement. No inference about hearing follows.

Weight each player's proximity, sight and alignment by their speed and then test adding the same features weighted by whether they emitted steps. Competing opening Brier worsened from 0.121978 to 0.122262. Minimum-cost same-team swaps preserved step totals but changed 8,424 slots with mean absolute speed differences of 94–101 units/s. Requiring every window to match within 40 units/s reduced mean differences to 11–17 but changed only 254 slots on 125 of 5,197 clocks. Neither control provided clear evidence for emitter identity.

Next test recent step onset against matched movement for predicting a particular opponent's subsequent turn, with range and occlusion controls. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaystride16_scores.csv.

## Do observers turn toward a blocked step emitter?

At 32 ticks before each archived grid clock, select the nearest opposing player at 50–1,200 units with blocked static rays and a horizontal bearing 30–150 degrees off the observer's aim. Both must survive through the grid clock because the historical rays use that roster. Exclude gunfire by either in the previous half second and step reports from the candidate 8–39 ticks earlier. Test whether a step report in the last eight ticks adds information about a reduction of at least 15 degrees in yaw error over the next 32 ticks, with bearing frozen at the forecast. The mirror target reflects that bearing across initial aim.

Of 63,513 observer-clock samples, 1,141 had a recent onset. The unweighted turn rate was 18.32% with an onset versus 12.52% without. On those onset samples the held-series model using movement, bearing, prior rotation, stance, observer flash proxy, side and distance already predicted 18.45%. Adding step onset and its interaction with range predicted 20.75%. The round-weighted Brier difference was +0.000009 with a paired series bootstrap interval spanning zero. Map and team refits disagreed in sign. Mirror turns occurred on 8.59% of onset samples.

Restricting retrospectively to an endpoint still blocked and no subsequent gunfire in the interval left 845 onsets. Observed turns were 15.86% versus 15.87% predicted without the step. Sight between endpoints, sound reception and calls are unknown. This survivor-conditioned development analysis cannot establish an auditory reaction.

Next use exact step timestamps and nominal radius to compare near-boundary turn changes against pre-onset rotation. Spectator analysis only. Validation and confirmation closed. See development/worldrelayonset16_scores.csv.

## Postplant turns near nominal footstep range

Switch to the exact-tick postplant development sample from steporient16. The archived links use emitter position one tick before the step, observer position at onset, fixed bearing and both players alive through 32 ticks afterward. Use blocked static rays at onset and two preceding samples. Estimate inside minus outside yaw discontinuities at 1,100 units with triangular weights, separate linear distance slopes, and optional adjustment for map, observer side, initial angle, height difference and both speeds. Compare signed rotation over the following 32 ticks with the preceding 32 and subtract the analogous jump at silent control clocks. GPU regressions matched CPU least squares on the original samples.

Within 150 units of the boundary, 2,148 step links and 33,300 silent links across 16 series gave an adjusted difference in rotation change of +1.98 degrees (95% paired series bootstrap −8.58 to +13.00). Widening to 300 units gave −1.15 degrees (−6.90 to +5.08). Restricting to continued sampled obstruction and no nearby-in-time gunfire also reversed sign across bandwidths. The estimates are too imprecise to establish a turn response. Nominal radius does not establish sound reception. Overlapping links and survival selection limit interpretation.

Next return to the opening model and rank all 25 pairs jointly with an explicit no-contact outcome, testing exact identity against the angle-selected baseline. Development spectator research only. Validation and confirmation closed. See development/worldrelayradius16_scores.csv.

## A joint forecast over all 25 opposing pairs

Fit a shared conditional logistic model on 5,197 clocks in 1,492 development rounds. Allocate probability across 25 unordered opposing pairs for the first firearm damage at ticks 16–192, one early or ambiguous category, and no opening by 192. Collapse repeated records for the same unordered pair at the first tick. This recovers two opportunities for the original angle-selected pair. There are 780 unique-pair clocks, 82 early or ambiguous and 4,335 quiet.

Forward projection improved the summed 27-class Brier from 0.41762 to 0.41103 on held series. The paired bootstrap interval for the difference was −0.01041 to −0.00287. Map and team refits improved by 0.00598 and 0.00522. Reversing motion erased the gain. Rotating recent gunfire and step indicators among teammates scored 0.41444. Multiclass scores use a different scale from earlier binary scores.

Freeze the previous range-and-angle policy's first alert per round at the one-in-six training target. Of 258 held-series alerts only 131 contained a qualifying pair. The joint model named 92 correctly versus 93 by original angle, with median lead 44 ticks and 65 at least half a second early. Its top two included 107. The model expected 111 correct first choices, so confidence was high on these selected clocks. No clear improvement over angle in exact first choice across refits.

Next allow the joint model to select its own alert clock using inner-fold thresholds and evaluate calibration and pair coverage. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaychoice16_scores.csv.

## Let the joint forecast choose the clock

Use the maximum pair probability or the sum of the top two to trigger the first alert in each candidate round. Both policies name the highest probability pair. Fit thresholds inside each training set using four series folds. Fit a separate logistic calibration of first-choice correctness against its log odds on the resulting inner calls. Calibration changes confidence only. The previous fixed-clock comparison reproduced.

At the one-in-six training target, held series gave 109 correct pairs in 258 calls for the joint policy versus 93 in 258 for angle. The paired series bootstrap difference was +16 [−2,33]. The joint policy had 76 correct with at least 500 ms lead versus 65. Median correct lead was 45 ticks. On those same joint clocks the angle rule got 82. Map and team refits gained 27 each with 12 and four extra calls respectively. Only 140 joint alerts contained a qualifying opening at 16–192 ticks. Two choices covered 122 of those. Raw confidence implied 139.5 correct first choices, calibrated confidence implied 112.3, and selected-call Brier improved from 0.24966 to 0.23362.

For the five-false-per-100 target, joint held-series alerts caught 77 in 151 with 4.96 false calls per 100 candidate rounds. The map and team rates overshot at 5.63 and 5.43. This is an offline spectator simulation. Neither actual camera visibility nor round-win impact was measured.

Next compare a single player selected by total involvement probability with following an endpoint of the most probable pair. Check whether the camera faces the opening and whether either player survives to trade. Development only. Validation and confirmation closed. See development/worldrelayselect16_scores.csv.

## Which player should a spectator follow?

Freeze the joint model's first calls and sum each player's five opposing pair probabilities, retaining quiet and ambiguous mass. Compare the highest involvement probability with the better aligned endpoint of the top pair, the opposite endpoint and alignment-weighted involvement with or without projected sight. Previous alert and exact pair counts reproduced.

Of 258 held-series alerts, 140 had a qualifying opening within 16–192 ticks. Highest involvement chose a participant 127 times versus 121 for the better aligned endpoint (paired series bootstrap difference 0 to 13). Ninety had at least half a second of lead. Raw confidence implied 160.8 correct, so treat this as a ranking. Participant counts improved by four on map and six on team refits. Only 14 of the 127 faced within 30 degrees of the actual opponent with estimated clear sight at alert time. Actual camera footage at impact remains unverified.

The objective matters. Highest involvement selected the unique opening damager 57 times. Alignment-weighted involvement selected that player 79 times in 122 participant hits. Among those 122, 50 selected players died within three seconds of first damage and seven had a teammate kill their killer by that deadline. Count only strictly later opposing firearm returns after firearm deaths. Such outcomes are retrospective and cannot imply the value of a decision.

Next explicitly model the direction of first damage and test shooter choice against alignment weighting. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypov16_scores.csv.

## Who lands the first hit?

Hold pair probability and alert clocks fixed. Learn the probability that the T player hits the CT first from side and differences in alignment, sight, projections and recorded gunfire and step indicators. Use 777 clocks with a unique first damager for direction training. Reserve the smoothed training frequency of reciprocal same-tick damage within each pair's mass (three tied clocks overall). Sum outgoing probabilities by player. Keep quiet and early or ambiguous mass unchanged.

Given the actual pair, held-series weighted direction log loss was 0.6530 for a fitted side prior, 0.6428 for learned alignment, 0.6383 with current geometry and emissions and 0.6390 with forward projections. The raw ratio of alignment scores was overconfident at 1.0071. Table loss intervals compare against that raw ratio. Reversed projection was competitive. Movement extrapolation has little support here beyond its earlier benefit for pair selection.

Across all 258 held-series calls the forward model identified 72 opening damagers against 101.5 expected, with 47 giving half a second of lead. The most probable ordered attack was right 62 times. The earlier alignment-weighted spectator rule picked 79 correct shooters. Its result reproduced. Direction training did not improve the camera selection across refits. These are offline development forecasts and do not establish what was visible.

Next test whether previous line access and angular closing speed distinguish established aim from a brief crossing. Validation and confirmation closed. See development/worldrelayarrow16_scores.csv.

## Did the crosshair move or did the opponent enter it?

Keep the opening probabilities and first alert clocks fixed. Evaluate earlier view angles on current positions to separate angular improvement by rotation from change under frozen orientation. Use 125 and 500 ms histories, clipping signed changes at 30 degrees. Flag an aim hold when both earlier and current angles point within five degrees of the current target. The prior sight feature uses wall and smoke estimates at −32 ticks. It cannot establish continuous visibility. The original direction table reproduced byte for byte.

On 777 unambiguous opening clocks, adding both short and long motion, rotation, hold and prior line features to the forward model worsened conditional direction log loss from 0.63900 to 0.64193 on held series. Loss also worsened by 0.00961 on map and 0.01052 on team refits, with paired series bootstrap intervals excluding zero for those two splits. The short rotation and movement model identified 74 first damagers in 258 series calls, versus 76 with substituted earlier teammate orientation and 79 for the existing alignment-weighted rule.

The full history model named 65 exact attacks versus 62 for forward alone on series. This small count gain does not justify replacing the model given poorer probability estimates. Next test whether an explicit timing split helps, since an aim advantage may expire before a delayed exchange. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaytrack16_scores.csv.

## Does a timing split help identify the opening attacker?

Among 777 clocks with an unambiguous damaging player, 263 opened at ticks 16–64 and 514 at ticks 65–192. Conditional on the actual opening pair, predicting the early window scored 0.16887 Brier on held series versus 0.21722 for the training rate. This diagnostic assumes an opening pair is given. At inference, estimate timing separately for every candidate using its current features, then mix early and late direction probabilities. Pair mass and alert clocks stay fixed. Observed delay is used in training and retrospective subgroup scoring only.

Separate direction fits improved delayed log loss from 0.65507 to 0.64806 but worsened immediate loss from 0.60442 to 0.62126. The overall score slipped from 0.63900 to 0.63956. A follow-up model sharing coefficients except for the immediate aim, line and line-weighted aim adjustment reached 0.63795. Gains of 0.00148 on map and 0.00124 on team refits also had paired series bootstrap intervals spanning zero.

The shared model identified 72 opening damagers and 64 exact attacks in 258 alerts versus 72 and 62 pooled. The prior direction report reproduced byte for byte. Next test how well the conditional timing estimates translate into unconditional early pair probabilities against direct short-window alerts. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaydecay16_scores.csv.

## Predicting the opening pair and timing without knowing either

For each of 25 possible pairs multiply its predicted 16–192 tick opening probability by the probability of 16–64 ticks conditional on that pair. Fit timing on all qualifying training pairs including reciprocal hits. Score all 5,197 clocks across 1,492 candidate rounds, assigning residual mass to no qualifying short pair. Compare a direct short model and a constant conditional rate. Only 264 rounds had a qualifying short opportunity.

Held-series joint log loss improved from 0.32427 direct to 0.31409 factored. The loss for whether a qualifying event occurs fell from 0.23248 to 0.22699. The contribution from pair identity fell from 0.09179 to 0.08710. Both components improved on map and team refits too. Paired series bootstrap intervals excluded zero for both components across all three splits. Summed 26-class Brier moved from 0.13891 to 0.13821 with uncertainty spanning zero.

At the one-in-six training target, 88/254 first calls were correct versus 83/242 direct. The model expected 97.7 and only 46 gave half a second of lead. At the lower burden target both got 52 right, with 131 versus 139 alerts. Map refits lost two hits at the larger budget. The probability gain has yet to produce a consistent camera improvement.

Next test whether pair-specific opening timing improves a matched round winner model using nested forecasts. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayshortpair16_scores.csv.

## Does predicting opening contact improve round value?

At 5,197 pre-damage clocks in 1,492 development rounds, fit a T winner model with clock, map, team resources and pooled pair differences in resources, aim, lines, emissions and teammate support. Weight rounds equally. For each outer split regenerate training forecasts with four inner series folds confined to the outer training population. Weight the 25 candidate differences by forecast probability of first damage at 16–192 ticks or 16–64 ticks. Include forecast opening mass and signed first-damager side expectation. The short pair Brier reproduced across all splits.

Held-series winner Brier was 0.221578 direct, 0.221571 adding opening mass and side, and 0.222942 adding both full sets of weighted differences. The paired series bootstrap interval for the latter change was +0.000037 to +0.002700. Both windows also hurt on maps and had an uncertain small gain on team refits. Rotating the two endpoints within their teams for weighted differences produced no clear separation. Adding only weighted teammate proximity and supporting aim to the side model worsened all three point estimates. Scaling both feature blocks by 0.25 before ridge fitting reduced the loss on series but still trailed direct.

Keep the direct winner baseline. The next test should distinguish damage that converts to a kill with a surviving attacker from damage immediately neutralized by a trade. Compare a compact predicted net manpower change with side-only first damage. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayworth16_scores.csv.

## Conversion, survival and net manpower

Among 777 pre-contact development clocks with a unique opposing firearm opening attacker 16–192 ticks ahead, 470 saw that attacker kill the same victim by firearm within three seconds of first damage. Include kills at the damage tick. In 383 the attacker survived to the deadline. In 84 an opponent killed the attacker by firearm strictly after conversion. Across all 777, 541 had a nonzero manpower difference at the deadline counting all deaths since the forecast. No deadline exceeded round end. These counts describe clock samples, which may repeat a round.

Fit separate T and CT indicators for conversion, conversion with survival, and the sign of net manpower among qualifying training clocks. Use the difference in fitted scores weighted over all 25 forecast pairs as compact winner features. Inner predictions are confined to each outer training group. The winner test retains all 5,197 clocks in 1,492 candidate rounds. Direct and first damage side scores reproduced.

Held-series winner Brier moved from 0.221571 with side to 0.221516 with surviving conversion and 0.221522 with net manpower. Both paired series bootstrap intervals included zero. Adding all three signals scored 0.221533 versus 0.221578 direct and worsened map refits. Rotating net scores among living teammates did not reliably separate the forecasts. No promotion.

Next measure whether forecasts discriminate conversions within the realized pair and whether the winner bottleneck comes from uncertainty about who engages or who survives. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaynet16_scores.csv.

## Where teammate support helps

The 777 qualifying clocks above actually represent 777 distinct rounds across 61 series. Use the closest eligible snapshot per round (median 1.5 seconds before damage). Supply the eventual pair and shooter direction retrospectively. Fit CUDA logistic models with side, distance, resource differences and two relative support measures from the earlier snapshot. Support compares closest teammate proximity and best estimated teammate access to the opponent using geometry and aim. Neither establishes what anyone perceived.

For the 470 conversions, 383 attackers survived until three seconds after first damage. Adding support reduced survival Brier from 0.146649 to 0.140055 on held series. The paired 95% series bootstrap interval for the difference was −0.01145 to −0.00125. Map and team refits improved by 0.00575 and 0.00654 with intervals below zero. Rotating both players within their teams scored 0.148984 on held series. Restricting to the 446 kills within one second of damage leaves at least two seconds of exposure and still improves by 0.00844 over omitting support.

Support gave no clear gain for conversion itself (+0.00030) or the combined conversion and survival event (−0.00277). These are exploratory conditional results with future selection. They cannot support live advice, causal claims or a winner upgrade. Next test support at observed kill time with a fixed post-kill horizon and separate killer deaths from unrelated equalizers. Development only, validation and confirmation closed. See development/worldrelayoraclelife16_scores.csv.

## Which player loses the 5v4 advantage?

At 1,749 observed opening gun kills with nine survivors, forecast the next death within one, three and five seconds. A surviving opponent must score a firearm kill on the opener (trade) or another teammate (other equalizer). Tied next deaths, different events and no qualifying death before the deadline or round end count as neither. Another equalizer can still happen in the same fight. No future damage or response timing enters the features.

Fit two CUDA logistic regressions for any qualifying equalizer and, conditional on one, the opener being killed. Multiply probabilities to get three mutually exclusive outcomes. Compare pooled geometry for the four opponents against all five survivors with extra features separating pressure on the opener from pressure on teammates. Use distance, aim and estimated lines of sight gated by smoke and flash. A matched control assigns that distinction to a different living teammate. Keep opener health and equipment fixed.

At three seconds 270 trades and 166 other equalizers occurred. Held-series three-class summed Brier was 0.363966 versus 0.379617 pooled and 0.378473 swapped. The paired series bootstrap interval for the change versus swapped was −0.01854 to −0.01003. Map and team refits also beat both controls. Held-series improvements versus pooled were 0.00734 at one second and 0.01817 at five seconds. These scores measure the next death, not round wins.

The three-second model expected 266.7 trades. At 50% it called 32, with 20 correct and 12 false. Only 12 correct calls had at least 250 ms of lead. Limited coverage rules out broad commentary. This is offline spectator development using estimated geometry. Validation and confirmation remain closed. Next test nested trade versus other-equalizer probabilities against a direct winner model using identical features. See development/worldrelayparity16_scores.csv.

## Does anticipating the equalizer improve winner prediction?

On the same 1,749 opening kills, predict victory for the opener's team. Refit both three-second transition models inside each training partition. Use four inner series groups for stacking. Also fit a conditional winner model with transition indicators on training rows only. At test time average its three possible win probabilities using predicted transition probabilities. The shared cohort refactor reproduced the previous transition CSV byte for byte.

Held-series Brier was 0.204039 with detailed geometry, 0.204085 stacking both forecasts, 0.206749 with forecasts alone and 0.203947 averaging conditional wins. The latter change versus detailed geometry had a paired 95% series bootstrap interval of −0.000313 to +0.000140. Pooled pressure alone scored 0.202690 and also led on map and team refits. In a follow-up, combining detailed transition forecasts with pooled winner features scored 0.203073. Allowing transition effects to vary by opener side worsened that to 0.203394.

Keep the detailed pressure model for studying immediate responses. No winner promotion. The residual transition class combines no death with further losses for the four survivors and other outcomes. Next distinguish a 5v3 from a stable 5v4 and test the resulting state forecasts against pooled pressure with team resources. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayparitywin16_scores.csv.

## Separating 5v3 from 4v4 at the opening kill

Across 1,749 opening kills, the next death within three seconds produced 393 clear 5v3s and 449 clear 4v4s regardless of weapon. The opener's team won 353 and 235 respectively. The remaining class includes 904 without a recorded death in that window and three ties. These are first transitions, not end-of-window states. Win frequencies describe associations.

At the kill tick, add total HP, armor and current equipment value separately for the five and four living players. Neither side had a zero equipment total. Against the previous pooled pressure baseline, held-series winner Brier improved from 0.202690 to 0.188634 (paired series bootstrap change −0.019250 to −0.009014). This gain comes from the resource controls. It does not establish a new best across studies.

Forecast a unique next death then its side conditional on occurring. Stacking the two state probabilities with four inner series folds scored 0.188607. Using them alone scored 0.196580. Averaging conditional winner probabilities over the three forecast states scored 0.188249. Only training rows supply observed state indicators. This small change versus the resource model had a 95% series interval of −0.000770 to +0.000028. Map and team refits improved by 0.000573 and 0.000449. These reuse the same rounds.

Separating pressure on the opener improved three-class next-state Brier from 0.515279 to 0.503792. Substituting those forecasts in the pooled conditional winner model scored 0.188534. No winner promotion. Next separate HP, armor and equipment effects and test transfer within comparable loadouts. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayfivefour16_scores.csv.

## Where resource gains come from

The prior pooled baseline included opener HP and equipment. Removing both leaves side, clock and pooled pressure. Held-series winner Brier was 0.207451 with these features, 0.202690 restoring opener resources, 0.188461 adding live-team totals alone to the stripped model and 0.188634 with both. The full and three-second mixture scores reproduced on every split.

Compare mean current equipment value per surviving player at the kill tick. Fit on all training rounds and slice only held predictions. When the difference exceeded $750 (1,151 rounds), adding team totals to the stripped model improved 0.202878 to 0.173214. The paired series bootstrap interval for the change was −0.03957 to −0.02059. Map and team refits each improved by about 0.029.

Within $750 and with both means at least $3,500 (444 rounds), totals scored 0.215454 versus 0.213299 stripped. The other 154 close rounds scored 0.224586 versus 0.224767. Neither change was clear. The 1,305 remaining rows in the aggregate combine the wide and lower close groups. These cutoffs describe equipment at death and cannot identify identical weapons or starting buys.

Across all rounds removing armor raised Brier by 0.003375, HP by 0.000348 and equipment by 0.001680. Only armor had a paired interval excluding zero across all splits. These correlated inputs cannot isolate causal effects. Adding a log equipment ratio and side by value gap gave no clear gain. On the 444 comparable higher-value rounds the three-second mixture scored 0.216225 versus 0.216249 direct. Next test whether crossfire coverage and isolation improve comparable rounds beyond side and clock. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayloadout16_scores.csv.

## Shared sightlines at the opening kill

At the kill tick two living teammates had estimated access to the same surviving enemy in 31 of 1,749 rounds for the opener's team and 34 for the other team. Requiring over 45 degrees of separation measured from that enemy left just two and three rounds respectively. These counts can overlap. A snapshot misses players holding a common approach before an enemy enters it. The visibility estimate uses geometry, smoke and flash filters and cannot establish perception.

For each side measure the mean and maximum isolation from the nearest live teammate using straight-line distance, shared sight, angular separation and alignment of the less accurately aimed teammate. Rotate yaw and pitch among live teammates for the added alignment control. Preserve original pooled pressure. Both direct winner and three-second manpower baselines reproduced across series, map and team splits.

On the 444 comparable higher-value rounds the new features moved held-series winner Brier from 0.213198 to 0.213917 over side and clock, and from 0.216249 to 0.217648 over the resource and pressure model. The latter deterioration also appeared on map and team refits. Across all rounds spacing alone moved next-state Brier from 0.515279 to 0.512901, with a paired series interval for the change of −0.00488 to +0.00010. On comparable rounds that score worsened by 0.00148. No promotion.

Next estimate how far a second player must move to cover an approach, using only positions available at the opening kill. Keep separate controls for distance and facing. Development spectator analysis only. Validation and confirmation closed. See development/worldrelayangles16_scores.csv.

## Lateral access predicts immediate manpower changes

At each opening kill hold each enemy still. Move each surviving observer perpendicular to that enemy by 40, 80 or 160 units either way. Test two heights for obstructions along the move and floor support at the endpoint. Recast eye to head and torso with current smoke and flash estimates. Zero displacement reproduced every current opposing sightline. These probes estimate geometric opportunities without full player collision, time to move, future smoke or actual perception.

For each side use the shortest tested displacement giving any observer access and separately the smallest distance budget allowing two distinct observers access to a common target. Transform cost with exp(−distance/100) and use zero for no access. At rest, shared sight occurred in 31 opener-side and 34 opponent-side rounds. Allowing up to 160 units raised those counts to 139 and 151. Both observers may need to move.

With resource, pooled pressure, range and current sight controls, adding first access reduced three-class Brier for the first manpower change within three seconds from 0.506042 to 0.491891. On 444 comparably equipped rounds it reduced 0.534530 to 0.519788 (paired series bootstrap change −0.02654 to −0.00408). Map and team refits on that subset improved by 0.01378 and 0.01240 with intervals below zero. These refits reuse the same development rounds.

Second access slightly worsened the overall transition score. Weighting access by current facing beat rotating live teammates' headings overall but did not clearly beat unweighted access. First access gave no clear round-win gain (0.189060 versus 0.188966). Next split engagement occurrence from which side loses a player and test whether actual pre-kill movement toward the opening adds value. Spectator development only. Validation and confirmation closed. See development/worldrelaypeekcost16_scores.csv.

## Lateral access mainly predicts when the next death happens

Separate the chance of a unique next death within three seconds from which team loses that player conditional on such a death. The access model reproduced previous joint and winner scores on all splits and both equipment groups. Across 1,749 opening kills, adding first lateral access reduced held-series event Brier from 0.189903 to 0.180234 (paired series bootstrap change −0.01309 to −0.00619). On the 444 similarly equipped rounds it improved 0.205692 to 0.195611. Both gains held across map and team refits.

Among 842 unique next deaths, conditional side Brier worsened from 0.220707 to 0.221335 and also worsened across map and team refits. The 205 similarly equipped examples had no clear side gain. Timing explains the useful signal in the earlier joint result.

For currently blocked pairs, project the observer's displacement over the 16 ticks ending at the opening kill onto each feasible lateral shift. Clip positive speed at 200 units per second and discount by shift distance. Take the maximum for each team. Positive values occurred for the opener's side in 258 rounds and opponents in 343. Compare with horizontal speed alone, reversed projection and a different living teammate's velocity. Heading toward a sightline did not reliably beat these controls for joint state or victory. Movement before the kill cannot measure a reaction to it.

Next forecast the losing side from the resources and aim of players facing each other across the shortest opening, with a live teammate substitution. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekdrift16_scores.csv.

## Identifying likely opponents from lateral access

Select the living opponents needing the least lateral displacement in either direction for one to gain a sightline. Of 1,749 opening kills, 791 had a qualifying pair within the probes, 291 already had sight and 182 had ties. Average all tied pairs. For the other 958 rounds use zero pair features and retain the same access indicator in the control. Compare against closest 3D opponents on the same eligible rounds.

In a retrospective check, 549 of the 791 rounds had a unique next death from opposing gunfire within three seconds. The selected set contained the actual opponents in 357 cases. With one unit of credit divided equally among tied pairs this gives 296.66/549 (54.0%) versus 190/549 (34.6%) by proximity. This ignores attack direction and conditions on a subsequent gun kill. It does not measure precision on all commentary opportunities.

Add opener-side minus opponent HP, armor, current gear and torso aim alignment for the selected pair. On 842 unique next deaths, conditional losing-side Brier improved from 0.221745 to 0.218677 (paired series bootstrap change −0.00758 to +0.00145). Map and team refits also improved with intervals spanning zero. Replacing resources and headings with live teammates' values scored 0.221543. Joint state Brier moved from 0.489242 to 0.488834 and winner Brier from 0.189382 to 0.189837. No promotion.

Next rank all directed opponents with a no-kill alternative, measuring false calls and lead time on the full cohort. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekduel16_scores.csv.

## Directed next kill with an explicit fallback

From each observed opening gun kill, score all 40 living attacker-to-opponent combinations in one CUDA softmax with a fallback. Require the first strictly later death within three seconds to be a unique opposing firearm kill by a living candidate. Across 1,749 rounds this gives 822 directed labels. The fallback contains 904 without a death by then, three simultaneous cases and 20 other exclusions. Never skip ahead. The generalized choice routine reproduced its original 27-class CSV byte for byte.

Include both players' aim, resources, distance, current estimated sight, opener identity, side and clock. Adding both lateral access scores and interactions with aim lowered held-series summed 41-class Brier from 0.573913 to 0.568150 (paired series change −0.00930 to −0.00222). Map and team refits improved by 0.00507 and 0.00497. Rotating live teammates' aim and resources scored 0.608098. Given a qualifying death, identity Brier moved from 0.760666 to 0.757472 with uncertainty spanning zero. Forced top directed picks found 321 of 822 versus 323 without lateral access.

At a 50% cutoff the access model called 133 times, with 72 correct versus 83.02 expected and 61 false. Among correct calls 55 had at least 250 ms lead and nine had at least a second. Too many misses for confident commentary. Next compare a spectator camera following the most probable attacker with one pooling involvement across all pairs at matched coverage. These events do not certify what a player saw. Development only. Validation and confirmation closed. See development/worldrelaypeekorder16_scores.csv and development/worldrelaypeekorder16_calls.csv.

## Spectator selection after the opening kill

Assume the camera starts on the opener. Sum predicted attacker and victim probabilities across all 40 directed pairs for each player. Rank cuts by the predicted increase in involvement relative to holding the opener. Compare with pooling attacker probabilities alone and following the attacker of the single likeliest pair ranked by pair probability. Allocate cuts separately within each held fold. This is retrospective replay selection. Unrestricted policies choose their top player without a budget. All 1,749 rounds are scored. Credit either participant in the next qualifying gun kill within three seconds, requiring at least 250 ms before that kill when changing cameras. Staying already has setup. Both previous 41-class scores reproduced.

With 437 cuts, involvement selected a participant in time for 559 of 822 qualifying kills versus 517 for attacker probability, 473 for the single pair and 448 always staying. The paired series bootstrap interval versus attacker probability was +1.30 to +3.60 percentage points across all rounds. Map and team refits gained 40 each at their respective equal budgets. Using current geometry without lateral probes scored 552 on held series, so the additional benefit from lateral access is uncertain.

Before setup penalties the model expected 584.54 selections involving a participant and got 592. Of the 437 cuts, 231 missed and 33 more were too late. The 559 total includes 386 from holding. Unrestricted involvement scored 590 but required 1,111 cuts. These are participant matches. They cannot certify on-screen action, camera quality or what players perceived. Next fit a setup-aware switch score that discounts events inside 250 ms and compare with holding. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekcamera16_scores.csv.

## Allowing time for a camera change

Hold the opener at full predicted involvement probability. Discount proposed cuts by the training frequency of enough lead time, a pair-specific logistic probability fitted on qualifying training deaths, or a separate softmax assigning early deaths to the fallback. Inputs stop at the opening kill. Never skip an early death. Of 822 qualifying events, 749 allow 250 ms and 636 allow 500 ms. Holding gets credit even for faster events. The raw 250 ms baseline reproduced for all three budgets and splits.

At 175 cuts and 250 ms, conditional timing reduced late cuts from 26 to 16 but increased misses from 73 to 77. Total timely participant matches including holds rose from 509 to 515. The paired series interval includes zero. At 437 cuts the same adjustment fell from 559 to 556. With no fixed quota, a constant discount scored 592 with 937 cuts versus 590 with 1,111 unadjusted.

At 175 cuts with 500 ms required, conditional timing improved 488 to 498. Late cuts fell from 47 to 21, misses rose from 73 to 88. Map and team refits gained 12 and seven at comparable budgets, with intervals touching or spanning zero. At 437 cuts coverage fell by two. These retrospective budgets rank within held folds. No general policy upgrade. A participant match does not establish on-screen visibility.

Next test fixed probability margins for switching without ranking future rounds and return to predicting the next casualty from recent damage and gunfire at the selected pair. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeeksetup16_scores.csv.

## Recent gunfire, damage and footstep emissions

For each directed candidate use the most recent firearm shot by each player, then damage between them in each direction, then their most recent footstep emissions. Use the 64 ticks through the opening kill with exponential decay over 24 ticks. At least one surviving player had a recorded step in 1,608 rounds. Surviving opponents had already exchanged or dealt gun damage in 180. This measures recorded activity. Missing reports can resemble silence and no listener is known to have heard a cue.

Held-series 41-class Brier moved from 0.568150 to 0.567224 with shots, 0.564989 adding damage and 0.560506 adding steps. Rotating these signals among live teammates scored 0.566413. The full model beat baseline and rotation on series, map and team refits with paired series bootstrap intervals below zero. Footsteps mainly predicted occurrence (0.174140 to 0.170277). Given one of 822 qualifying kills, the full model gave no clear directed identity gain over baseline. Pair damage improved conditional killer-side Brier over shots alone from 0.209443 to 0.207677, also on map and team refits.

For offline viewpoint selection require predicted involvement after 250 ms to exceed holding the opener by a fixed margin. No ranking across future rounds. At 0.20 the full model cut 245 times with 107 misses, 26 late and 112 timely including 50 with at least one second of lead. Counting holds, 534 timely matches versus 539.53 expected and 448 always staying. These are participant matches and margins imply different cut counts.

Next distinguish step emissions from speed and movement direction, and test whether nearby opponents' emissions add beyond the candidate players' own actions. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekcues16_scores.csv and development/worldrelaypeekcues16_calls.csv.

## Footsteps after accounting for movement

At the opening kill add each candidate's horizontal speed and velocity toward the other player over the preceding 250 and 500 ms to the gunfire and damage model. Adding their own recorded footsteps reduced held-series 41-class Brier from 0.562732 to 0.560700 (paired series bootstrap change −0.00363 to −0.00045). Two demos had no steps in any sampled window. Excluding both from training and scoring left 1,715 rounds and a gain of 0.00182. The one-second step history can encode older movement than the pose controls. This does not establish a hearing effect.

For each candidate consider all other live enemies except the paired opponent. Add nearest proximity and peak proximity-weighted speed with exponential decay over 800 units. Brier improved further to 0.556607. The gain held on map and team refits. Adding peak proximity-weighted gunfire and footstep emissions reached 0.555742, but did not clearly beat either proximity and speed alone or rotating emissions among those other enemies. Current positions approximate emission locations.

The combined model improved event Brier from 0.170277 to 0.166219 versus the prior cue model. Conditional directed identity changed only from 0.757053 to 0.756183. Next separate movement from proximity in the other-enemy features and test whether their predicted next casualties improve the resource-controlled winner model. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeeknoise16_scores.csv.

## Directed forecasts as inputs to round victory

Adding other enemies' proximity to candidate movement and emissions reduced held-series directed Brier from 0.560700 to 0.557767. Map and team refits also improved. Their proximity-weighted speed added a smaller uncertain gain to 0.556607. Restoring their emissions reproduced 0.555742.

For the same 1,749 opening kills, aggregate directed probabilities by which side gets the next qualifying gun kill within three seconds. Keep the fallback mass. A second version separates the opener scoring or dying from teammates scoring or dying. Fit opening-team victory with live resources, pooled geometry and training-only state indicators. For held rows average conditional win probabilities over all forecast states. Keep this head fixed across changes in transition features.

Candidate movement and emissions without the extra neighboring features scored 0.187751 versus 0.188634 direct. The paired series interval for the change was −0.001743 to −0.000003. Map and team refits improved by 0.001258 and 0.000856, with the team interval crossing zero. Predicting the same transitions from the pooled direct features scored 0.188226. The directed advantage over this stronger comparison was uncertain across all refits. Averaging logits instead of probabilities scored 0.188075.

Including nearby opponents' emissions, movement and proximity scored 0.187938. Splitting opener roles scored 0.188030. The best directed next-kill model did not give the lowest winner error. No promotion after these exploratory comparisons. Next test whether candidate movement and emissions help win predictions beyond geometry-only directed forecasts, including comparable loadouts. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekvalue16_scores.csv.

## Which part of the directed forecast affects winner estimates?

Keep the conditional victory model fixed across forecasts. The geometry comparison includes aim, resource, opener, clock and lateral access features. Add 250 and 500 ms motion, or one second of recorded shots, pair damage and footsteps, or both. For two further tests replace only the probability of a qualifying next death or only the conditional probability that the opener's side scores it. All replacements use predictions for held rows. The earlier pooled and combined scores reproduced across splits.

Held-series winner Brier was 0.187951 for directed geometry, 0.188019 with motion, 0.187726 with recorded events and 0.187751 with both. Substituting only the event probability scored 0.187971 and only the conditional side scored 0.187738. The small apparent gain is concentrated in predicting who benefits. Every interval for these comparisons against geometry includes zero.

On the 444 comparable higher-value rounds, combined inputs scored 0.215285 versus 0.215598 for geometry (paired series interval for change −0.001165 to +0.000511). Map and team differences were also uncertain. Removing footsteps scored 0.215175. There is no clear evidence that better forecasts of whether combat continues translate into better round predictions here.

Next test ammo, reload and scope state at the opening kill for each candidate against live teammate substitutions, focusing on conditional side and follow-up kills. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekparts16_scores.csv.

## Ammo and scope improve directed identity

At the opening kill, 3,243 of 15,741 live player snapshots had nonpositive active weapon ammo, 113 showed reload and 652 showed scope. Missing fields become zero. Nonpositive ammo can reflect equipment being held, so it cannot identify an empty magazine. Weapon class and firing cooldown are unresolved.

Add each candidate's positive ammo flag, ammo capped at 30, reload and scope to the movement and cue model. Held-series 41-class Brier fell from 0.560700 to 0.550810. Positive ammo alone reached 0.552811 and scope alone 0.560762. A one-tick earlier snapshot scored 0.551399. Rotating just these features among living teammates scored 0.561596.

Given 822 qualifying next kills, conditional ordered attacker and victim Brier improved from 0.757110 to 0.745998 (paired series bootstrap change −0.01549 to −0.00676). Map and team refits improved by 0.01228 and 0.01181. The gain extends beyond predicting that a kill occurs. Conditional killer-side error rose slightly from 0.207821 to 0.208501. Gains for the opener's 178 follow-up kills and 270 trades were uncertain against baseline. Round-win Brier moved from 0.187751 to 0.187860. No winner promotion.

Next separate the attacker and victim contributions and measure high-confidence false calls and camera coverage with these fields. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekclip16_scores.csv.

## Attacker and victim equipment play different predictive roles

For each of 40 possible directed pairs, add the four inventory fields only for the candidate attacker, only for the candidate victim, or for both. Both roles are hypotheses at prediction time. Conditional on 822 qualifying next gun kills, held-series pair Brier moved from 0.757110 to 0.746231 with attacker fields, 0.761025 with victim fields and 0.745998 with both. Attacker-only improved map and team refits by 0.01220 and 0.01170. Its attacker marginal improved from 0.672119 to 0.659700. The extra pair gain from victim fields was uncertain. Inventory can proxy weapon class.

Over all 1,749 rounds, at 50% predicted probability the full model named 149 pairs, 85 correct versus 95.11 expected. Only 60 correct calls allowed 250 ms of setup and nine allowed a second. Baseline had 85 correct in 148 calls. Improved probability scores did not increase correct calls at this threshold.

With 437 retrospective cuts ranked within held folds by expected involvement gain after 250 ms, the full model covered 572 qualifying kills including holds versus 561 baseline. Of those cuts, 184 were timely, 30 late and 223 missed. Map and team refits gained four and nine at their respective budgets, with intervals spanning zero. Camera miss loss counts all rounds without a timely participant match. Expected counts in the calls table refer to timely switches for camera rows and exact ordered matches at any lead for pair rows.

Next check if attacker inventory still helps within similar weapon groups and whether a training-only calibration step reduces high-confidence false calls. Development spectator analysis only. No claim of visible action. Validation and confirmation closed. See development/worldrelaypeekroles16_scores.csv and development/worldrelaypeekroles16_calls.csv.

## Active firearm controls and exact call confidence

Join the development Camellia snapshots by round key, death tick, killer and victim. Every matched kill-tick pose array agreed exactly with Crocoite Feed. There were 12,514 recognized guns among 15,741 living player snapshots. The remaining entries combine non-guns with unknowns. Use a recognized gun flag and indicators for 12 common guns on the candidate attacker. This controls active item groups without identifying all weapons or cooldowns.

Given 822 qualifying gun kills, adding gun indicators to the movement and cue baseline reduced held-series ordered pair Brier from 0.757110 to 0.748345. Including attacker ammo, reload and scope reached 0.745885 (change −0.00246, paired series interval −0.00530 to +0.00048). Map and team refits showed small gains but the series result remains uncertain. Attacker inventory without gun indicators already scored 0.746231. The prior model with inventory on both roles still had better joint Brier than attacker gun and inventory alone.

In each outer series split fit logistic calibration for correctness of the top directed pair on four inner series folds. Keep null outcomes as misses and preserve the proposed pair. With both roles' inventory at the 50% threshold, expectations moved from 95.11 versus 85 hits to 72.38 versus 70 hits. False calls fell from 64 to 49 while correct calls also fell by 15. Timely hits with 250 ms lead fell from 60 to 48. Binary confidence Brier moved from 0.125654 to 0.125079. No coverage gain established.

Next test active weapon by distance and the change from non-gun to gun in the preceding quarter second, controlling for both roles' current inventory. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekgun16_scores.csv and development/worldrelaypeekgun16_calls.csv.

## Active item changes and range

Verify all ten poses against the second cache at the opening kill and 16 ticks earlier. Among 15,741 surviving slots, 296 went from blank to recognized firearm, 220 from firearm to blank and 12 between distinct recognized guns. Blank includes missing and unrecognized items. These two snapshots cannot establish draw time or exclude changes between observations.

With both candidates' ammo, scope, reload, motion and cue fields fixed, add weapon groups, interactions with exponential range and item changes for both roles. Compare with moving just the change indicators to living teammates. Use the previous directed next-death task and separately the first positive enemy firearm damage within 32 ticks after the opener. The latter had 373 unique eligible pairs. All other rows, including ambiguous first ticks, use the fallback.

Held-series next-kill Brier moved from 0.550810 to 0.551277 with all additions. Immediate damage Brier moved from 0.241769 to 0.239825 with a paired series interval for change of −0.00418 to +0.00015. Given damage, adding item changes to weapon groups improved identity from 0.480941 to 0.479997. The map interval included zero and the complete model did not clearly beat swapped changes. No promotion.

Next test whether recent shots predict immediate damage by separating sustained fire from a new shooter entering the fight. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekrange16_scores.csv.

## Who fires into the next exchange?

Of 373 unique first firearm damage pairs within 500 ms after the opening kill, 76 hits came from the opener. Among the other shooters, 163 had no recorded firearm discharge from tick −16 through the kill tick, 58 had one firing tick and 76 had at least two. The first group may have fired earlier or already been engaged. These records cannot establish whether somebody reacted to the kill.

Add indicators for one or more and two or more distinct firing ticks, plus count capped at five, for both candidates. The baseline already contains last-shot recency, damage, steps, motion, geometry and inventory. On all 1,749 openings the 41-class Brier improved from 0.241769 to 0.237739 (paired series bootstrap change −0.00696 to −0.00094). Map and team refits improved by 0.00405 and 0.00350. Conditional pair identity given a hit moved from 0.478871 to 0.481013, with no clear gain.

The probability of a first hit by a non-opener without recent fire improved from 0.064291 to 0.062846 Brier. Its team interval crossed zero. Interacting recent fire with aim and sight did not beat counts alone. The interaction model beat rotating the added features among living teammates. Its advantage over excluding the kill tick was uncertain.

Next distinguish fresh access from persistent sight by comparing pre-kill and kill-tick estimates for both candidates. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekburst16_scores.csv.

## How often is the upcoming shooter already exposed to the target?

Recast estimated access in each direction at −32, −16, −8 and zero ticks relative to the opening kill. One entire −8 pose frame was missing. Carry forward the −16 poses for that round, keeping the −8 smoke clock. All current access and alignment features reproduced. Access uses static geometry, smoke and flash estimates. It does not establish that a player saw a target.

Of 373 unique first damage pairs in the following 500 ms, the shooter had estimated access to the target at all four samples in 46 cases, only at the last sample in 29 and at the last plus some earlier samples in 82. Fourteen had earlier access only. In 202 cases no sampled access was present. The last observation precedes the hit. This count cannot identify shots through walls or smoke.

Adding history of access and aim to recent firing counts worsened held-series 41-class Brier from 0.237739 to 0.239321. Conditional identity Brier worsened from 0.481013 to 0.490446 (paired series interval for change +0.00188 to +0.01766). Map and team refits also worsened. Reversing the three prior samples or rotating histories among living teammates gave no evidence for promoting the true history.

Next audit those 202 pairs at intermediate post-opening snapshots strictly before first damage. Use future poses only to score transitions, separate newly opened sightlines from unresolved cases and test pre-kill movement as a predictor. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekfresh16_scores.csv.

## Moving into sight after the opening kill

Of 202 first-hit pairs without estimated shooter access through the opening kill, 42 hit within eight ticks, too early for a strictly intermediate sample. For the other 160, check +8, +16 and +24 only when strictly before the hit, with both players alive and the round active. No eligible frames were missing. First sampled access appeared at those clocks in 25, 21 and five cases respectively. The other 109 remain unresolved. Brief exposures, approximation errors and hits without clear sight are possible. These later poses supply labels only.

At the opening kill project every survivor by their own previous 250 ms horizontal displacement capped at 65 units. Hold elevation, stance, flash and smoke fixed. Recast access both ways. Add newly projected sight and its interaction with current aim to the recent shot count model. This straight-line approximation has no movement collision check. Compare with reversing the displacements and assigning those of other living teammates.

Across 1,749 openings, the 41-class first-damage Brier within 500 ms fell from 0.237739 to 0.231746 (paired series change −0.00907 to −0.00289). Reversed scored 0.237247 and swapped 0.237934. Map and team refits beat both controls and baseline. The event-only score improved from 0.090936 to 0.086839. Forecasting specifically the 51 qualifying newly exposed damage pairs improved 0.054414 to 0.050444 but did not clearly beat reverse. These scores do not measure sight alone.

Next separate shooter and target displacement and check collision feasibility, directed identity and three-second winner transfer. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekreveal16_scores.csv.

## Moving shooter, moving target and clearance

Project 250 ms from the opening kill. For each moving survivor trace horizontal segments at 18 and 46 units above the start and require floor support at the endpoint. Freeze failed projections at origin. This stopped 1,306 of 15,741 live player snapshots. These checks approximate traversability and omit player width, stairs and sliding. For each directed candidate use shooter-only, target-only or joint motion, deriving both sight directions from the same scene. Hold smoke, flash and aim fixed. The unconstrained model reproduced prior immediate damage results.

Held-series 500 ms first-damage Brier was 0.237739 without projection, 0.235585 moving the shooter, 0.236797 moving the target and 0.232583 moving both with clearance checks. Both beat the baseline and reversed movement across all refits. The change versus unconstrained motion (0.231746) was uncertain. Given first damage, ordered identity scored 0.484958 versus 0.481013 baseline.

Three-second directed kill Brier moved from 0.546582 to 0.546354. Marginalizing predicted next-kill sides for opener-team victory moved 0.187917 to 0.187825, with a paired series interval for change of −0.000229 to +0.000026. No winner promotion. Next measure displacement errors on failed projections and test stopping partway instead of freezing. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekwall16_scores.csv.

## A missing floor ray often accompanies continued motion

For each rejected move try 75%, 50% and 25% of the original displacement and take the longest passing endpoint, otherwise stop. Compare with halving only rejected moves without clearance (half), halving every move (slow), and the previous controls. Use realized +16 tick poses only to score XY endpoint distance. Of 15,741 live slots, 76 lacked positive health at +16, including 10 of the 1,306 rejected. No round exits. Damage and kill models retain all 1,749 openings.

On the 1,296 scored rejections, mean error was 30.59 units stopped, 29.02 partial, 20.66 half and 18.09 raw. The rejection audit exactly reproduced the flags. On 1,096 floor-only failures raw beat stopped 14.85 to 31.76 with mean absolute height change 19.60. On 101 segment-only failures stopped beat raw 23.60 to 36.16. On 99 failing both stopped beat raw 24.82 to 35.51. A missed vertical ray alone is a poor reason to freeze. These are descriptive survivor results, with no inference about player intent.

Series 500 ms directed damage Brier was 0.232091 partial versus 0.237739 without projection, 0.232583 stopped and 0.231746 raw. Partial improved over no projection across series, map and team splits. Its interval against raw crossed zero. Conditional identity was 0.482383 versus 0.481013 without projection. Three-second kill Brier was 0.546301 versus 0.546582. Winner Brier was 0.187808 versus 0.187917 with series interval for change −0.000249 to +0.000012. Only the team refit excluded zero for winner change. No winner promotion.

Next test stopping only on horizontal obstruction against raw motion and recent braking inferred from two past 8-tick windows. Development spectator forecasts only. Validation and confirmation closed. See development/worldrelaypeekstop16_scores.csv, worldrelaypeekstop16_motion.csv and worldrelaypeekreject16_motion.csv.

## Better endpoints can cost damage accuracy

At opening death, extrapolate the last 8, 16 or 32 ticks to the same 250 ms horizon, capped at 65 horizontal units. Compare an 8-tick forecast that stops after a drop of more than half in displacement from at least eight units in the prior eight ticks. Also test freezing only when either horizontal ray hits geometry. Braking here describes displacement, with no evidence of a deliberate counter-strafe. The +16 snapshot only scores endpoint distance. Both original 16-tick damage controls reproduced across all splits.

Among 15,665 surviving slots, mean XY errors were 11.82, 13.71 and 16.11 units for 8, 16 and 32 ticks. Adding braking and horizontal obstruction to the short window reduced error to 11.58. Braking alone helped on 1,211 slowing slots (16.45 to 14.53) but hurt on 397 reversals (17.57 to 18.74). Reversals require at least four units in each window and a negative dot product. Groups can overlap.

Across 1,749 openings, recent motion scored 0.231457 for 500 ms directed damage versus 0.237739 without projection. Map and team refits also improved over no projection. Differences from the 16-tick forecast were uncertain across all three. Hard braking worsened series Brier by 0.000719 (paired series interval +0.000059 to +0.001474), with map and team intervals crossing zero. Given damage, identity was 0.479614 versus 0.481013 without projection. Three-second kill Brier was 0.546546 versus 0.546582 and opener winner Brier 0.187921 versus 0.187917. No clear identity, kill or winner gain.

Next test transient exposure along the movement path, including a brief peek followed by a reversal. Compare with endpoint-only forecasts and score false alarms before considering spectator commentary. Development only. Validation and confirmation closed. See development/worldrelaypeekbrake16_motion.csv and development/worldrelaypeekbrake16_scores.csv.

## Brief crossings and the time available for commentary

Extrapolate the prior eight ticks along straight paths. Sample projected sightlines at 4, 8, 12 and 16 ticks with current smoke, aim and flash held fixed. Any newly clear ray, fraction clear and earlier-weighted opening each replace the endpoint feature. Only 22 directed candidates projected an opening at an interior sample absent at the endpoint. These are estimates of geometry. The path assumes no future reversal and does not measure perception.

Across 1,749 openings, any crossing scored 0.230905 on 500 ms directed gun damage versus 0.237739 without motion, 0.237598 with live teammate velocity swaps and 0.237238 reversed. Paired series intervals favored motion over these controls in series, map and team refits. The difference from endpoint alone (0.231457) was uncertain in all three. No clear gain on identity given damage (0.481419 versus 0.481013 without motion), three-second kill (0.546585 versus 0.546582) or winner (0.187921 versus 0.187917).

Rank each opening's highest-probability ordered pair offline using out-of-fold predictions. Series top 50 calls were identical for path and endpoint. 43 were correct (86% versus 86.8% mean forecast), covering 11.5% of 373 unique first pairs. Four named a wrong pair, two had no qualifying damage and one tied. Median correct lead from opening to damage was 141 ms. Only 12 correct calls had at least 250 ms. At 175 calls path scored 110 correct versus 111 endpoint, with only two changed calls, one false. The -1 novelty sentinel denotes controls evaluated before endpoint. These retrospective budgets do not define a live threshold.

Next train specifically for first damage 250–500 ms out with earlier hits as competing outcomes, and compare timely recall at fixed call volume. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekpath16_scores.csv and development/worldrelaypeekpath16_calls.csv.

## Competing early damage improves forecasts with a quarter-second lead

At the opening death, forecast the first unique directed gun damage on ticks 16–32. Keep all 1,749 openings in the score. There were 200 unique earlier pairs, 173 in-window pairs, five simultaneous ties and 1,371 without qualifying damage. The 41st class absorbs all outcomes without a unique first pair in the window. This target differs from damage at any time through 500 ms.

Fit a first-stage model for ticks 1–15 including a separate tied or unmatched class. Train the second on rows with no earlier event. Multiply each conditional pair probability by predicted early survival at inference. Both stages use only opening-time features. Compare against a direct in-window fit with identical path features and an untimed probability scaled by the training fold's fraction of unique events falling in-window. The untimed model reproduced the previous damage score.

Held-series Brier fell from 0.171034 direct to 0.160006 staged (paired series change −0.01630 to −0.00546). Map and team refits improved from 0.171592 to 0.160378 and 0.171217 to 0.161028 respectively. The staged path model also beat staged models without projection, with reversed velocities or with live teammate velocities across all three splits. These are related development comparisons.

Among 50 offline calls ranked by top pair probability, the original untimed ranking got 12 timely pairs, direct 15 and staged 19. Staged precision was 38% against 41.3% mean probability, recall 11.0% and median successful lead 344 ms. Ten calls got the right pair too early in the demo, ten named a wrong pair and eleven saw no qualifying damage. Across 175 calls, staged got 46 timely versus 34 untimed. The timing gain costs overall pair accuracy. Only 29 of the top 50 staged calls named the correct pair within 500 ms versus 43 untimed. This is too little lead for most spoken commentary.

Next separate timing gains from identity gains with event-only and conditional scores, then test longer horizons and transfer to return kills and winning. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeeklate16_scores.csv and development/worldrelaypeeklate16_calls.csv.

## Separate event timing and pair identity through two seconds

Forecast the first unique enemy gun damage after the opening death in three disjoint windows. Ticks 16–32, 33–64 and 65–128 contained 173, 195 and 234 unique pairs respectively. All 1,749 openings count in each forecast, including two rounds ending before tick 128. First damage on a tied tick blocks a later unique result. The round-bounded event log supplied the labels. Inputs and 250 ms motion projections stayed fixed at opening. Each window has a separate fit and the probabilities need not sum coherently across windows.

Compare direct and staged predictions, then retain the staged event probability and replace conditional identity with the normalized pair forecast trained on all first hits through that window's end (pooled). Event Brier is binary. Pair Brier conditions on a unique hit in the window. Log loss splits exactly into event and pair components averaged across all openings, with zero pair contribution outside the window.

At 250–500 ms, staged series event Brier improved from 0.080215 to 0.072625 and conditional pair Brier from 0.583825 to 0.551778. Pooling identity improved pair Brier further to 0.531148 (paired series change −0.03983 to −0.00284). The pooled advantage also held in map and team refits. Pooled series top 50 yielded 21 timely correct pairs, 42% precision versus 43.9% mean probability, 12.1% recall and median successful lead 297 ms. Map and team refits yielded 16 and 18.

Beyond one second, staged joint Brier improved from 0.249260 to 0.240061. Event timing accounted for 0.030562 of 0.041217 log loss improvement. Conditional pair Brier changed by −0.005659 with interval −0.013281 to +0.002666. Pooling did not extend the short-window benefit. Only two of the 50 highest-ranked staged calls were timely and correct in each longer window. Neither is ready for named commentary.

Next test broader forecasts of which side responds and whether the opener comes under fire, using teammate access to the opener and trade timing. Measure calibration and transfer to round victory. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekwindow16_scores.csv and development/worldrelaypeekwindow16_calls.csv.

## Which side lands the next hit?

At the opening kill, forecast the first unique opposing gun damage anywhere within one or two seconds. Sum ordered probabilities for the victim's side responding, the opening killer receiving damage, or that killer dealing damage. Intervening hits by others preclude the latter two outcomes. Tied first pairs stay in the null class. Damage need not be lethal.

Of 175 highest-ranked one-second series reply calls, 125 were correct (71.4% versus 70.5% mean forecast, 37.8% recall). Only 11 correct calls had at least 500 ms lead. In the separate opener-as-target ranking 103 were correct, with nine at least 500 ms early. At two seconds 127 reply calls were correct, 15 with that lead. Motion did not clearly improve one-second reply Brier over no projection or swapped velocities.

Fit the opener team's winner model with the same opening inputs and a training-only outcome indicator. Average conditional probabilities over held-out predicted states. The one-second series winner Brier was 0.188634 direct, 0.188745 with occurrence alone and 0.188016 with side. The side change versus direct ranged from −0.001347 to +0.000121 in paired series resampling. Splitting out the opener as target or as both possible roles scored 0.188064 and 0.188145. Both horizons favored side over direct numerically in series, team and map refits, but all six intervals included zero. No winner promotion or causal inference.

Next test whether the opener escapes all current sightlines within 250 ms and whether predicting partial versus lethal hits helps distinguish damage from actual trades. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekrole16_scores.csv and development/worldrelaypeekrole16_calls.csv.

## Losing all estimated enemy sightlines

Recast the same head and torso geometry at opening and 250 ms later. Extrapolate the last eight ticks with smoke and flash held fixed. For scoring only, use recorded positions and updated smoke and flash at +16. An escape requires an initially exposed opening killer with no estimated enemy ray at that endpoint. This measures neither continuous cover nor actual perception or intent.

Of 169 exposed openers, 13 were dead at +16 and 11 others lost at least one initially exposed opponent to death. Among 145 remaining openings, 44 lost all estimated sightlines. Forward motion identified 20 of those in 24 predictions (83% precision, 45% recall). Reversed motion got 18 of 49 and live teammate velocity swaps 15 of 43. This small survivor diagnostic excludes early casualties and cannot estimate survival benefit.

All 1,749 openings enter the separate one-second first damage and first death fits. Add newly blocked rays, alignment interactions and loss of all lines to the opening killer alongside newly open rays. Series first-damage Brier was 0.357688 versus 0.361171 without projection. Directed kill Brier was 0.270935 versus 0.273569. Kill forecasts beat teammate swaps under series, map and team refits, but the team interval against no projection crossed zero. No clear gain over newly open rays alone. The 134 direct return kills scored 0.052310 versus 0.052217 without projection. Averaging the conditional winner over predicted kill states scored 0.187924 versus 0.187939. No winner promotion.

Next test partial versus immediately lethal first damage using same-tick event matching and subsequent trades, retaining intervening events. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekescape16_rays.csv and development/worldrelaypeekescape16_scores.csv.

## First hit to same-pair kill

Of 373 unique first enemy gun damage pairs within 500 ms of opening death, 97 matched a gun death on the same tick and 223 matched one by one second from opening, including the 97. Match round, attacker and victim. Five conversions followed an intervening death and none coincided with another death. Of 148 first hits against the opening killer, 40 were immediately lethal and 89 became same-pair trades by one second, all without intervening deaths. This trade subset misses returns after someone else lands the first damage.

Fit a conditional conversion model on training hits, then evaluate all 40 possible pairs from opening-time features. Multiply by the predicted pair probability and score all 1,749 openings. The series joint Brier for immediate lethality fell from 0.091804 direct to 0.086448 staged. Improvements held in map and team refits. One-second conversion moved from 0.174495 to 0.170954 but the team interval crossed zero. Trade-specific gains were uncertain. Swapping only the projected teammate velocities in the conversion stage did not clearly hurt.

Average opener-team win probabilities over first-hit side and predicted lethality. Series winner Brier was 0.188051 versus 0.188634 direct (paired series change −0.001048 to −0.000105). Map and team refits also beat direct. However first-hit side alone scored 0.188061 on series. The incremental change was −0.000010 with interval −0.000133 to +0.000109. One-second conversion scored 0.187930 with similarly uncertain advantage over side alone. The direct winner input is more compact than the pair model. No claim that lethality itself drives the improvement.

Next match the winner head to the rich pair inputs using pooled geometry, weapon and firing features and test auxiliary-only training against explicit transitions. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekconvert16_scores.csv.

## Matched direct and transition winner heads

Give each neural model 16 compact inputs plus 220 training-centered pair summaries. Pool mean and maximum over the 20 directed pairs per attacking side, relative to the opening killer's team. Match four initializations, 16 hidden units and 32 Adam steps. The compact control masks pooled columns. Use five states covering no unique first damage by 500 ms or either side dealing it with or without same-pair conversion by one second. State counts were 1,376, 61, 89, 87 and 136.

Auxiliary training predicts state alongside a direct winner head. The mixture also fits state-specific winner logit offsets and integrates predicted states at evaluation. Shuffles permute states only inside training folds. Neither model gets realized outcomes at inference. This pooled design discards pair identity and differs from the earlier factorized pair model.

Series winner Brier was 0.189240 direct, 0.190026 compact neural and 0.188634 compact ridge. At auxiliary weight 0.5, auxiliary alone scored 0.191704 and mixture 0.191726. The mixture worsened direct by 0.002486 (paired series interval +0.000129 to +0.005003). After seeing this result, reducing the weight to 0.05 gave 0.189501 and 0.189546 respectively. Neither established improvement. True state labels beat shuffled labels on map and team refits at 0.5, but this did not translate into a win over direct. No promotion.

Next preserve pair identity with a shared directed-pair encoder and compare a frozen transition branch against joint gradients. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekmatched16_scores.csv.

## Isolating winner gradients in the directed pair model

Encode each of 40 live enemy pairs and the null alternative with a shared eight-unit network. Score each pair before pooling. The direct winner head uses side-specific means and maxima of the pair embeddings plus the 16 compact features. Auxiliary training adds first-damage cross-entropy at weight 0.05. Joint training also averages side-specific winner probabilities using predicted first-damage mass. Fit this mixture on the marginal winner loss. The stop control blocks winner gradients through predicted probabilities. The isolated control additionally blocks them through pooled embeddings, leaving the pair network trained by damage alone. Match three initializations and 40 Adam steps.

Series winner Brier was 0.188253 direct, 0.188206 auxiliary, 0.188266 joint, 0.188276 stopped and 0.188367 isolated. No variant clearly beat direct across series, map or team refits. The joint versus stopped series difference was −0.000010 with paired interval −0.000036 to +0.000014.

The isolated model named the correct pair on 56.0% of 373 unique first hits versus 55.2% joint. Its series damage Brier of 0.263721 trails the earlier linear pair choice model's 0.230905. This limits conclusions about transferring high-quality transitions to winning. Next add a linear skip to the directed logits and compare a frozen, fold-fitted linear transition model against the neural branch. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekgradient16_scores.csv.

## Cross-fitted damage forecasts improve the matched winner model

Fit the linear first-damage model inside each outer training fold. Give training rows predictions from four inner series folds and outer test rows predictions from the full outer training set. Freeze those log probabilities or add a zero-initialized neural correction per pair. Keep the winner architecture, three initializations, 40 steps and side-specific averaging from the gradient study. The fixed arm trains the winner head with predicted side mass and no neural damage loss. Its test probabilities reproduced the earlier linear model across all splits.

On 1,749 openings, fixed versus matched direct winner Brier was 0.187699 versus 0.188253 by series, 0.190317 versus 0.190816 by map and 0.189170 versus 0.189644 by team. Paired series intervals for the change excluded zero in all three, with series change −0.000554 (−0.000922 to −0.000155). Conditional attacker–victim accuracy increased from 55.2% with the neural joint model to 64.3% with fixed linear predictions on 373 unique first hits.

The residual joint arm scored 0.187532 versus 0.188168 with residual auxiliary supervision alone. It beat auxiliary on winner Brier across all splits but worsened damage Brier on all three (series 0.230160 versus 0.228017). Its advantage over fixed was uncertain. These repeated development comparisons support keeping the frozen model as a control. They do not establish a causal effect or independent confirmation.

Next block winner gradients through residual pair probabilities and compare against frozen side mass with within-side wrong-player assignments. Test whether ordered identity adds value beyond side when scoring a second exchange. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekskip16_scores.csv.

## The next distinct attacker and victim

From opening death, forecast a unique first enemy gun damage pair within 500 ms followed by a different directed pair strictly later and by two seconds from opening. Ignore repeated hits by the original pair. Reversing the direction counts. Keep missing and ambiguous chains in the null outcome. Among 1,749 openings, 373 had a qualifying first pair, 242 a distinct second pair, including 78 exact reversals. Seven second ticks had multiple distinct new pairs.

Use nested first-hit probabilities as inputs alongside the opening geometry and player features. Compare attacking-side probability totals, individual outgoing and incoming totals, and both directions of the candidate pair. The swap control rotates player assignments among living teammates while preserving both side totals. Only held-out predictions enter evaluation.

Series joint Brier moved from 0.217430 direct to 0.211677 with side totals, 0.211090 with individual totals and 0.210679 with directed pairs. Improvements over direct held across all splits. The small advantage over side totals was uncertain on map and team refits. The swap comparison was inconclusive even on series. Conditional identity Brier moved from 0.904095 direct to 0.866386. Side-level winner transfer scored 0.188712 versus 0.188665 using the direct second-pair forecast.

Only 10 of 50 highest-ranked series calls named the second pair correctly against 37.5% mean probability. Median successful lead was 500 ms. This is too overconfident for named commentary. Next separate reverse fire from teammate intervention and unrelated contacts, then test detached residual probabilities. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeeksecond16_scores.csv and development/worldrelaypeeksecond16_calls.csv.

## Who hits back at the first damage clock?

Move the forecast to the end of the first unique gun damage tick within 500 ms of opening death. Use the 373 qualifying observations, including 97 lethal hits. All variants mask players already dead and the original ordered pair during fitting and scoring. Keep the earlier geometry, weapon and motion features anchored at opening, then add elapsed time, first-hit side and victim survival. Compare explicit attacker and victim roles with these controls and roles rotated to living teammates. The mask itself conveys some identity information to all models.

The next distinct pair by two seconds from opening reversed the original pair 78 times. A teammate hit the original shooter 48 times, including 16 after lethal first hits. There were 116 other unique pairs and 131 missing or ambiguous outcomes. This measures subsequent gun damage, without establishing why a player fired.

Held-series joint Brier moved from 0.712133 to 0.705018 with roles, but the paired change interval included zero (−0.018628 to +0.005058). Teammate response Brier worsened from 0.101930 to 0.104598. In separate offline top 50 rankings the role model got 24 reversals and 16 teammate responses correct against mean probabilities of 61.9% and 43.5%. Median successful lead from the first hit was 195 and 383 ms respectively. No reliable gain over role swaps.

Next measure whether updated firing cues and a clear angle past the original victim help identify a teammate response. Keep the delayed forecast separate from the opening-clock detached residual test. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekrespond16_scores.csv and development/worldrelaypeekrespond16_calls.csv.

## Refreshing aim and exposure at first damage

At the end of the first hit tick, refresh both directions of aim, wall rays, smoke and flash using the latest snapshot at or before damage. Pose age was zero to seven ticks (median three). Compare with shot recency over 16 ticks, including or excluding the hit tick. Estimate whether the eye-to-torso line of a possible helper passes within a 16-unit horizontal radius of the living victim at body height. Only four of 35 geometrically clear helper candidates met this screen, too few to evaluate body obstruction. Demo gunfire and estimated sight do not establish what players heard or saw.

Across 373 first-hit windows the full refresh reduced held-series next-pair Brier from 0.705018 to 0.673981 (paired series change −0.045738 to −0.016679). Reassigning refreshed cues to living teammates scored 0.702709. Improvements over both controls held on map and team refits. Updating geometry alone scored 0.672641 and firing alone 0.704414. No clear incremental gain from shots or obstruction.

Return-fire Brier fell from 0.137453 to 0.120101. Top 50 series calls caught 32 of 78 reversals with 18 false alarms and 164 ms median successful lead. For teammate hits, 17 of 50 calls were correct versus 44% mean forecast. Teammate Brier changed from 0.104598 to 0.102224 with uncertainty spanning zero. These delayed results do not imply better predictions at opening or improved round-win forecasts.

Next isolate refreshed aim versus sight and measure which players turn toward the attacker before intervening. Opening-clock detached residual comparison remains pending. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekrefresh16_scores.csv and development/worldrelaypeekrefresh16_calls.csv.

## Whose view rotation predicts the next hit?

At first damage, cross the latest available and opening poses with latest and opening view angles. Recompute torso alignment while preserving current estimated sightlines. For the wrong-player control add another live teammate's rotation since opening to each player's own starting view. These demo angles may reflect recoil, tracking or pre-aim. They do not measure attention, intent or a reaction to damage that has just occurred.

On the same 373 windows, held-series next-pair Brier was 0.697647 refreshing only sight, 0.680138 refreshing only aim and 0.672641 refreshing both. With current positions and sight, freezing view angles scored 0.698508 and swapping rotations scored 0.696233. Both controls lost on series, map and team refits. With both sight directions updated, adding only the candidate shooter's alignment scored 0.671563 versus 0.699513 for only the candidate target's alignment. The candidate shooter accounts for most of the improvement.

Adding changes in alignment due to turns, motion and their interaction scored 0.669264. The paired series interval against the simpler refresh crossed zero. The top 50 offline calls identified 34 reversals and, in a separate ranking, 18 teammate interventions. Teammate precision was 36% versus 44.9% mean forecast, with median successful lead 375 ms. Teammate Brier showed no reliable improvement over frozen view. No winner inference from this delayed forecast.

Next test detached residual first-damage probabilities at the opening clock and whether changes in aim after damage help predict unresolved teammate responses. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekturn16_scores.csv and development/worldrelaypeekturn16_calls.csv.

## Blocking winner gradients through damage probabilities

Keep the nested linear first-damage forecast and add the neural residual. Stop winner gradients through the resulting probabilities while retaining the winner gradient through pooled player interactions. A separate isolated arm also detaches the pooled context. Keep identical CUDA batch dimensions by replacing two neural-only controls. The direct and joint winner controls reproduced the previous study.

On 1,749 development openings, stopped series damage Brier was 0.227970 versus 0.230905 fixed and 0.230160 jointly trained. Paired series change against fixed was −0.002935 (−0.004660 to −0.001086). Map and team refits also beat fixed. The advantage over joint was uncertain in the team refit. Better aggregate scores did not yield better top 50 calls. Stopped named 42 correctly against 89.1% mean probability, fixed 43 and joint 44.

Series opener-team winner Brier was 0.187566 versus 0.188253 direct, 0.187699 fixed, 0.187532 joint and 0.187712 isolated. The stopped model beat direct across series, map and team refits but did not establish an advantage over fixed or joint. Keep the stopped model for further first-damage research. No independent confirmation or winner promotion.

Next use a later clock for unresolved exchanges to measure whether teammate turns after damage predict intervening gun hits. Compare against stale view and reassigned turns within the same surviving cohort. Development spectator analysis only. Validation and confirmation closed. See development/worldrelaypeekdetach16_scores.csv and development/worldrelaypeekdetach16_calls.csv.
