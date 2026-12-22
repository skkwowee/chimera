# Chimera 16 replay findings · December 20

**Keep the current round model.** The demos support useful predictions about who will act next. Many changes that improved those predictions barely moved the round forecast.

## What to use in replay review

Open the [replay guide](REPLAY_COACH.md) for reproduction instructions. The local deck covers 35 development demos. It separates spectator forecasts using hidden positions from a private question about the player's own crosshair and visible cover.

- **Choosing the spectator camera**, [projected routes](development/gaplanes.csv) improved forecasts of which two opponents would exchange gun damage in all 16 development series. The 50% rule gave 216 correct calls in 332 rounds. Only 97 gave at least one second of warning. See [Around the corner](REPLAY_COACH.md#around-the-corner) to review every call, including the 116 misses.
- **Before a fight**, [502 spectator forecasts](development/gapwarning.csv) gave 211 correct warnings with at least half a second before the next shot and damage within three seconds. Median lead to the shot was 1.17 seconds among successes. The other 291 calls missed at least one condition.
- **At impact**, [aim improved return-fire prediction](development/allcompete.csv) from 0.17095 to 0.15202 Brier on held maps among 3,211 surviving hits. Most of the gain concerned exchanges within six ticks. [Only 15 of 332 flags](development/alllead.csv) were right with 200 ms to spare. Use the pause and reveal exercise for these fast duels.
- **For the round winner**, [three forecasts about the next half second](development/allvalue.csv) added only 0.00014 Brier improvement over direct aim at impact, with uncertainty spanning zero. [Projecting movement before gunfire](development/gapadvantage.csv) gave a small, concentrated gain on the full benchmark. The evidence does not support attributing a win to a specific reaction.


## Round winner

Brier is the mean squared error of the predicted T win probability. Each series gets equal weight, divided equally among its rounds and then among the snapshots within each round. Lower is better. The 12,396 scored development windows come from 16 series. The team split excludes the evaluated teams from fitting. The map split also excludes the evaluated map. Validation and independent confirmation stayed closed.

| Development forecast | Teams | Maps |
| --- | ---: | ---: |
| [Retained benchmark](development/flightscore.csv) | 0.150678 | 0.152406 |
| [Exploratory territory and player features](development/territorymix.csv) | 0.149806 | 0.151530 |
| [Opening equipment with fixed offsets](development/freezemix.csv) | 0.148449 | 0.150816 |
| [Opening equipment and earlier training emphasis](development/finalaudit.csv) | 0.148225 | 0.149956 |

The combined candidate improved Brier on 11 of 16 series for teams and 13 of 16 for maps. Seven of eight maps improved on both splits. Mirage worsened by about 0.00284 on each. Removing the two most favorable series still left gains of 0.001047 and 0.001192. But the 95% paired series bootstrap intervals for the full gains run from −0.000466 to 0.005364 and −0.000736 to 0.005364. They omit the cost of choosing among many development experiments.

[Weighting earlier snapshots more heavily](development/prefixaudit.csv) accounts for only 0.000117 and 0.000339 relative to equal series weighting in the same combination. Removing the two most favorable maps reverses those differences. [State-only refits](development/prefixdrop.csv) retain most of the improvement from changing training weights. [Reassigning territory contributions](development/territorymix.csv) among teammates retained much of the apparent improvement. None of these comparisons establishes how much an individual player caused the outcome to change.

## Why Mirage lost ground

[Tracing each forecast change](development/miragestage.csv) points to the fixed adjustment that reduces the forecast for the side holding more AWPs when both sides have equal survivors. This first adjustment alone worsened Mirage Brier by 0.001984 on teams and 0.002494 on maps. It helped across the other seven maps pooled. The 499 Mirage snapshots where CT held more AWPs at equal survivors accounted for 16% of Mirage evaluation weight and most of the combined loss. Emphasizing earlier training examples recovered 0.002207 on the Mirage map split but cost 0.000072 on teams.

[Removing the five most damaging rounds](development/mirageleverage.csv) still left a loss on Mirage. Removing the two most damaging series reversed it. The [separate shot and footstep adjustment](development/eventmaps.csv) improved Mirage slightly, including in snapshots without recorded activity because refitting changes other coefficients too. These diagnostics use outcomes to locate errors. They do not justify a map-specific exception.

## What the replay can explain

- **Which teammate responds.** [When one teammate had a potential sightline sampled within eight ticks](development/helprank.csv), that player damaged the attacker in all 30 cases where a helper replied. In 54 other cases nobody replied. The 30 replies include 12 scored and 18 extra development cases. Both fitted models identified 11 of those 12 scored responders. Across all 96 scored replies, adding sight to geometry and prior engagement cost one correct pick on each split.
- **Which gunshots continue a burst.** [Three preceding shots](development/burstpath.csv) predicted the next discharge within one tick in 183 of 202 scored cases and 256 of 280 extra cases. Some apparent instant reactions are consistent with continuing fire.
- **Which way players turn.** [With competing directions on opposite sides](development/cuechoice.csv), 29% turned more than 13.5 degrees in half a second toward the hidden step and 8% toward the teammate firing. Extra development gave 26% and 13%. Prior turns favored the gunner. [Controlling for repeated listeners and influential series](development/laneturn.csv) erased most of the round prediction gain from turning toward a point projected ahead of the gunner.
- **Who is at risk from a grenade.** [Bounce, blast sightlines and short movement projections](development/flightscore.csv) reduced map-transfer Brier for the first HE damage pair from 0.044208 to 0.026263. Round Brier worsened slightly, from 0.152406 to 0.152427. The two scores measure different outcomes.
- **How many threats are visible.** [Counting additional opponents once per observer and frame](development/focusfate.csv) after controlling for historical damage improved overall Brier by 0.000017 on teams and 0.000013 on maps. These are small exploratory changes to the clock forecast. They cannot be added to the gains above.

## What sound adds

- [Team activity](development/eventowner.csv) accounts for most of the round prediction gain from recent shots and footsteps. With uniform window training, assigning events to the correct player's estimated territory contribution adds 0.000027 on teams and 0.000026 on maps, with both intervals crossing zero.
- [Peak movement](development/stepranking.csv) recovers all step emitters in 88% of mixed team snapshots given the true emitter count. [Adding actual step ownership alongside that estimate](development/stepmotionfit.csv) has inconsistent effects. [An early teammate shot after a blocked step](development/stepchain.csv) gives nearly the same turn pattern as a late one. Neither result establishes that players heard a step.
- [Recent shooters](development/actorfollow.csv) deal firearm damage first within two seconds in 145 of 225 decisive comparisons against quiet teammates when both are restricted to opponents neither had sampled sight of nor damaged in four seconds. This pools scored and extra development data and allows overlapping pairs. Scored data alone gave 67 of 108. [Matching aim and range toward the same opponent](development/actoraim.csv) leaves just 11 decisive comparisons against quiet teammates and a 29–29 tie against teammates who stepped. [Adding shooter distance and aim to the round model](development/shotaccess.csv) slightly worsens both splits.

## Calibration check

[The combined candidate](development/finalaudit.csv) reduced ten-bin expected calibration error from 0.017984 to 0.010871 on teams and from 0.022556 to 0.015282 on maps. Both paired intervals for the improvement include zero.

[Expected calibration error](development/focuscal.csv) fell from 0.016466 to 0.016265 on teams and from 0.017048 to 0.016985 on maps when the extra-target adjustment controlled for health changes across all visible opponents. These comparisons use the exploratory clock forecast. Historical sightlines alone retained most of the Brier gain. The cutoff snapshot alone slightly worsened Brier on both splits. Team calibration worsened under two simpler control sets. These changes are too small and inconsistent to justify replacing the benchmark.

## Limits of the evidence

The analysis follows all ten replay slots. A step-marked player_sound message supplies a source and radius. Weapon discharges indicate possible sound cues. Neither tells us who heard them. Potential sight uses map geometry, field of view, smoke and estimated flash effects at sampled times. Communication and attention remain unknown. Some analyses require survival through a response window. Several players and frames can describe the same fight. The [research log](README.md) records the individual controls, timing rules and negative results.

## Remembering the opening formation

[Opening concentration test](development/gapcarry.csv) uses the first eligible quiet snapshot. For each side, measure how much predicted fight risk falls on a few players, subtracting the minimum concentration implied by the number alive. Add 0.1 times the T minus CT difference to the benchmark T win probability, clipped to the unit interval. Keeping that adjustment for ten seconds changed 2,308 of 12,396 development windows. Full benchmark Brier fell from 0.150678 to 0.150426 on teams and from 0.152406 to 0.152108 on maps. Series bootstrap gain intervals were 0.000071–0.000468 and 0.000106–0.000516. Excluding the two best series left gains of 0.000115 and 0.000170.

A simpler calculation using distance and aim in both directions captured most of the improvement. Its gap to the learned model was uncertain. Shuffling scores among pairs within each snapshot removed the gain. Applying a fresh adjustment at every quiet snapshot slightly worsened both scores. Keeping the first adjustment to round end had a larger point estimate but both intervals crossed zero.

[Matched rounds](development/gappersist.csv) showed a declining association with the current concentration by the third quiet snapshot. [Removing influential groups](development/gapstrength.csv) weakened the opening association. These exploratory tests followed inspection of development residuals. Intervals do not account for selecting a feature or duration. Keep the retained model unchanged. Run gapcarry16.py, gappersist16.py and gapstrength16.py after gappool16.py and territorymix16.py.

### Does it matter who is aiming where?

[Orientation controls](development/gapyaw.csv) preserve the ten-second opening rule. Actual aim and distance improved map Brier by 0.000235. Giving each living player another teammate's horizontal view angle reduced the gain to 0.000124 for one cyclic shift and 0.000115 averaging four shifts. The paired interval against that average barely excluded zero, while the interval against one shift included zero. Vertical angle swaps left most of the gain intact.

Keeping current positions but using aim from half a second earlier gave gains of 0.000294 on teams and 0.000312 on maps. Taking both positions and aim from that earlier frame gave 0.000265 and 0.000282. Both tests keep the players alive at the current cutoff. Neither showed a clear advantage over current aim. These angles describe geometry and can point through walls.

[Formation and equipment controls](development/gapshape.csv) explained about 44% of learned concentration variance on maps. Adding explicit aim and distance concentration explained about 65% and left an uncertain association with win residuals. [Separating outgoing and incoming aim](development/gapaxis.csv) gave different conclusions depending on normalization. The results do not identify which side caused the advantage. Run gapyaw16.py, gapshape16.py and gapaxis16.py after gapcarry16.py.

### Refitting a round model from scratch

[Training-fold refits](development/gaprefit.csv) compare simple logistic round models with the same time, plant status, living counts, health, armor, equipment and map inputs. Each round gets equal weight. At the first quiet snapshot in 772 scored development rounds, adding opening concentration calculated from current positions and half-second-old aim reduced Brier from 0.222558 to 0.220522 on maps and 0.222628 to 0.220813 on teams. Keeping the feature for the ten-second evaluation window reduced map Brier from 0.217569 to 0.215932. These are early-round comparisons on a separate model. They do not measure improvement over the retained full-round benchmark.

[The two development pools](development/gapdomain.csv) have similar opening timing, but the extra 1,037 rounds cover just four maps. [After adjusting for state](development/gaplagdomain.csv), the association per standard deviation of lagged concentration was 4.34 percentage points in the scored pool and 0.04 in the extra pool. Training on the extra pool alone still improved first-window map Brier by 0.00180 when evaluated on the scored pool. All three training strategies reuse the same evaluation rounds. The discrepancy warrants checking how regularization and equipment affect the feature before using it elsewhere.

[Excluding likely pistol rounds](development/gapbuy.csv) left a positive contribution from the fixed lagged correction on both splits. That diagnostic is separate from the refits. Run gaprefit16.py, gapdomain16.py, gaplagdomain16.py and gapbuy16.py after gapyaw16.py.

### Why did the extra training pool help?

[Training exclusions change the sample](development/gapfilter.csv). The adjusted association with opening aim was 0.04 percentage points per standard deviation across all 1,037 extra rounds. After excluding evaluated teams and maps, a typical training fold had 483 extra rounds and the average association was 2.04 points, weighting folds by evaluation size. The standardized logistic coefficient ranged from −0.121 to +0.184. The pooled association therefore describes a different fit. [Transfer by map](development/gaptransfer.csv) also shows that the larger gain under map exclusion partly reflects a weaker baseline. Absolute Brier worsened from 0.22027 to 0.22183 with the feature.

[Removing the part of lagged aim predictable from state](development/gapshrink.csv) within training folds retained 0.00195 of the 0.00204 map Brier gain at the first quiet moment in the expanded model. The predictable part alone had no clear benefit. The sign of the full feature gain persisted across four regularization settings.

[Swapping only the defenders' horizontal view angles](development/gaplagswap.csv) from half a second earlier while preserving current positions and prior vertical angles worsened Brier by 0.00167 on maps and 0.00121 on teams when averaging four cyclic shifts before fitting. Swapping only attackers gave a small uncertain improvement. The result suggests testing what defenders cover. It cannot tell us what they perceived or intended.

Run gapfilter16.py, gaptransfer16.py, gapshrink16.py and gaplagswap16.py after gaprefit16.py. The comparisons reuse the same 772 scored openings.

### What does the opening aim feature measure?

[Visibility audit](development/gapwall.csv) found potential sight in only 12 of 19,027 living opposing pairs at either of the two opening samples. Restricting the feature to pairs with no clear static ray in either direction at either sample retained 0.00191 of the 0.00204 map Brier gain. This supports interpreting the feature as formation and facing geometry. It does not establish that players saw opponents, defended a specific angle or reacted to each other.

[Directional refits](development/gapdefend.csv) gained 0.00087 on maps using only CT orientation and 0.00010 using only T orientation. Combining both directions before normalization gave 0.00204. The defender-only interpretation from the earlier teammate swaps is too narrow.

[Location-matched controls](development/gaptypical.csv) replaced horizontal angles using nearby same-side players from other training series on the same map. Current positions and prior vertical angles remained fixed. The nearest donor was a median 19.6 game units away. On 718 supported openings across six maps, replacing both sides with the mean alignment from five donors worsened Brier by 0.00106. Replacing only T angles cost 0.00087 and only CT angles cost 0.00052, with the latter interval spanning zero. This test excludes held teams. Excluding the map as well would remove all donors. The two swap methods change different aspects of the formation.

Run gapwall16.py, gapdefend16.py and gaptypical16.py after gaprefit16.py.

## Can the opening forecast travel to other matches?

**Keep the existing model.** Combining both teams’ facing with the overlap on individual defenders improved full-replay forecasts on the usual 16 development series. [Testing the opening model in the opposite direction](development/gapreverse.csv) removed the apparent advantage on a further 45 development series. Both pools have contributed to research. Neither is an independent confirmation set.

[Full replay](development/gaplift.csv) compares two opening logistic regressions trained inside each team or map exclusion. The difference in their T-win log odds updates the earlier equipment and time-weighted candidate for ten seconds, starting at the first quiet sample. It changes 2,308 of 12,396 snapshots. All snapshots contribute under the original weighting.

| Development Brier | Teams excluded | Teams and map excluded |
| --- | ---: | ---: |
| Earlier candidate | 0.148225 | 0.149956 |
| Plus mixed facing | 0.147731 | 0.149400 |
| Plus mixed facing and CT overlap | 0.147663 | 0.149289 |

The joint update improved 11 of 16 series on teams and 13 on maps. Brier gains were 0.000562 and 0.000668. Its edge over mixed facing alone remained uncertain on both splits. Ten-bin calibration error worsened by 0.00208 on teams and improved by 0.00135 on maps.

To check transfer, we fit **only on the other pool**, excluding both teams of the test series and, separately, its map. This test scores just the first quiet moment against simple state. On maps, the joint feature gained 0.00168 when scoring the usual 772 openings and lost 0.00092 when scoring the other 1,037. In the latter direction the average alignment with forecast errors was positive but uncertain. The squared cost of the probability shifts exceeded it. Halving the shifts left an uncertain 0.00025 gain. Training on both pools with the same team and map exclusions across all 1,809 openings gave a gain of 0.00021 (95% series interval −0.00162 to +0.00191). Giving each series equal weight changed the estimate to −0.00042. These are exploratory fixed-prediction intervals after repeated comparisons.

### What the overlap measures

[The decomposition](development/gapcross.csv) separates concentration within each direction of aim from overlap on the same players. Each defender receives a share of T-facing weight and supplies a share of CT-facing weight. Subtract the uniform living-defender share from each and multiply the two deviations. A high total CT overlap associated with fewer T wins. Reassigning the reverse shares among living teammates reduced the mixed feature's map gain from 0.00204 to 0.00040. [Pair and three-player terms](development/gaptriad.csv) both contributed. The data do not clearly distinguish a reciprocal pair from two attackers linked to the same defender.

[Sign check](development/gapsign.csv) rules out narrating the largest positive term as the most contested defender. Both shares were **below** average for 365 of 758 positive maxima. [First shooter](development/gapdefender.csv) confirms the risk. Ranking by overlap picked 63 of 212 CTs who fired first within three seconds. Ranking by pooled aim weight picked 86. Neither test establishes what players perceived.

- [Same match and half](development/gapwithin.csv) controls for team, side, map, equipment and a linear round trend. Across 716 regulation openings a one-standard-deviation increase in CT overlap corresponded to T wins 4.11 percentage points below the held-map forecast. Removing pistol rounds weakened this to 2.57 points with an interval spanning zero.
- [First available snapshot](development/gapstart.csv) retained the mixed feature's gain without a quiet-window requirement. [Teammate packing and movement](development/gappack.csv) tested an idea from [Snappi’s description of group openings](https://www.hltv.org/news/36807/snappi-were-probably-in-a-mentally-stronger-place-than-we-were-one-year-ago). Adding mixed facing after these controls still gained 0.00239 on maps. Team shape alone left the mechanism unresolved.
- [Next damaging side](development/gapnextside.csv) worsened by 0.00128 in three-class Brier on maps. Only 87 of 772 openings had firearm damage within three seconds. [Plant forecasts](development/gapconvert.csv) showed no clear benefit. [Removing currently clear and projected opening lanes](development/gapapproach.csv) from the aim calculation preserved the round signal.

Run gapcross16.py, gaptriad16.py, gapsign16.py, gapstart16.py, gappack16.py, gapwithin16.py, gapdefender16.py, gapconvert16.py, gapnextside16.py, gapapproach16.py, gaplift16.py and gapreverse16.py with the development caches from gaprefit16.py, pathgrid16.py, gapyaw16.py and finalaudit16.py. Per-window data stay local.

## Does knowing who hits first help predict a round?

[The directional model](development/gappairside.csv) estimates which member of a pair will deal the first firearm damage, conditional on an untied hit in three seconds. The test excludes 17 simultaneous hits from conditional scoring. It splits their mass equally across the two sides when scoring three outcomes with the frozen probability of any damage. All 201,238 pair snapshots receive forecasts. Among 789 quiet projected encounters with an untied hit, adding in-radius footsteps gave almost exactly the same map Brier as assigning them to a different living teammate when available (0.23038 in both cases).

[Turning after a step](development/gapcueturn.csv) gave an apparent advantage of 7.43 percentage points in first hits for the potential listener across 538 one-way step cases. The excess over no-step controls was just 1.59 points after tighter motion and aim matching on 126 cases, with a series interval of −15.04 to +20.24. Turning toward the source increased by about 3° after the step relative to before, with uncertainty spanning zero. Selection required survival and quiet through the cutoff. This cannot establish hearing.

[Weapon state](development/gapreadyfirst.csv) proved more informative. Adding the held item, ammunition, reload flag and recent item history improved conditional map Brier from 0.22988 to 0.22233 on those 789 encounters. Current equipment accounted for most of the improvement. Swapping equipment histories to a living teammate erased most of it. On first alerts the model still picked only 122 of the 215 untied first hitters correctly. The [replay guide](REPLAY_COACH.md#compare-two-camera-choices) explains the two forecast options.

[Round test](development/gappairvalue.csv) sums the expected difference between T-first and CT-first damaging pairs at each snapshot. A fixed update of 0.1 times the change in that difference, including weapon history, improved the equipment and time-weighted candidate by 0.000006 on teams and 0.000024 on maps. The map interval ran from −0.000113 to +0.000143. We retain the current round model. A first hit can be minor, followed by a trade, or occur after another fight.

Run gappairside16.py, gapreadyfirst16.py, gappairvalue16.py and gapcueturn16.py after gaplanes16.py using the existing development caches.

## How much does teammate support change a fight?

[Forecasts before the fight](development/gapconsequence.csv) assigned probabilities to three outcomes in projected openings. Either the T or the CT kills the other in three seconds without a swift trade, or neither outcome occurs. A trade requires another living teammate of the victim to kill the killer in the next two seconds. Round end stops the clock. The scorer excludes posthumous kills and requires the killer and any responder to survive their own kill ticks.

On 2,534 quiet projected pair snapshots, adding teammates’ distances to player and weapon features reduced the three-class held-map Brier from 0.31127 to 0.30734. [Breaking down the gain](development/gapconaudi.csv) attributed about 91% to forecasting whether any kill would go untraded. The benefit survived restricting the retrospective analysis to at least two living players per side and five seconds remaining. Adding teammate facing and sight improved conditional side Brier by 0.00476 on held maps among the 523 untraded kills. The estimate was only 0.00102 on the extra development pool with an interval spanning zero.

[Given the actual killer and victim](development/gaplanetrade.csv), the ally coverage model improved trade Brier by 0.00311 over distance on held maps. Changing the opponent being covered hurt by 0.00503. Reversing projected motion barely changed the forecast. This is a conditional diagnostic. [What happened to each camera choice](REPLAY_COACH.md#which-teammate-should-the-spectator-watch) is available for replay review.

### Connecting a projected fight to the round winner

[Fixed adjustments](development/gapconvalue.csv) based on expected net kills gave no clear gain over the existing round candidate. A second test [fit round-win probabilities for each hypothetical outcome](development/gapconmix.csv) on the training folds, then averaged them using only held-out forecasts of those outcomes. Multiple projected pairs share one timestamp’s weight.

| Round forecast on projected timestamps | Teams excluded | Teams and map excluded | Extra development, teams excluded |
| --- | ---: | ---: | ---: |
| State | 0.17676 | 0.17484 | 0.16751 |
| State plus direct features | 0.18078 | 0.17849 | 0.16973 |
| State plus outcome probabilities using teammate angles | 0.17603 | 0.17400 | 0.16689 |

A 20% blend softened the direct model’s errors. The advantage of the outcome model over this blend was uncertain. Predicting which side benefits mattered more than the exact teammate features. Holding the event probability fixed and splitting its mass equally between the sides cost 0.00079 on maps and 0.00089 in the extra pool. Removing the teammate features alone cost only 0.00003 and 0.00006.

[Full-replay test](development/gapconlift.csv) transferred only that direction-dependent change in log odds to the earlier equipment and time-weighted candidate at 2,234 of 12,396 snapshots. Map Brier improved from 0.149956 to 0.149837, a gain of 0.000119 (95% series interval 0.000012 to 0.000234). The team gain was 0.000084 (−0.000008 to 0.000186). Both are exploratory after repeated development tests. Keep the existing round model.

Run gaplanefate16.py, gaplanetrade16.py, gaplaneally16.py, gapconsequence16.py, gapconaudi16.py, gapconalert16.py, gapconvalue16.py, gapconmix16.py and gapconlift16.py after the earlier lane and weapon studies. The three-way outcome scores cannot be compared directly to binary round Brier.

## Which players are likely to meet?

Score all 201,238 living opponent pairs across the 12,396 scored snapshots. Divide each forecast of firearm damage within three seconds by the sum at that clock. Each player gets a share of the resulting weight. An independence control multiplies the two teams’ player shares to rebuild the pair weights while keeping each of the ten players’ totals exactly fixed. A uniform control gives all live pairs equal weight. We also project motion backward and rotate weights among living teammates.

[First exchange](development/gapallocevent.csv) shows where exact opponents matter. In 1,720 snapshots with two or more alive per side, no sampled potential sight between opponents and subsequent firearm damage within three seconds, the three highest-ranked pairs included the first exchange 82.2% of the time on both team and map splits. Independent pairing reached 75.2% and 75.0%. All 16 series favored the actual matching. The map difference was 7.12 percentage points with a 95% series interval of 5.63 to 8.89. Even when the first exchange came at least one second later, map coverage was 76.4% against 68.0%. These scores condition on damage occurring. Simultaneous first pairs share credit.

[Who gained a player advantage?](development/gapallocside.csv) Weight the prediction of which side hits first using those same pair weights. Among 2,189 snapshots with a unique first untraded kill within three seconds, this named its side correctly 64.4% on teams and 64.5% on maps. Map Brier improved by 0.00910 over uniform weights and 0.00180 over backward motion. Against independent pairing the difference was only 0.00030 (−0.00030 to 0.00100). Earlier traded kills can precede the qualifying kill. A round ending quickly limits trade opportunities. The score predicts the side conditionally and cannot estimate how often a kill happens.

### From player involvement to round wins

[Using the average first-hit probability directly](development/gapallocation.csv) gave uncertain changes. Instead, [refit the first-hit model](development/gapallocparts.csv) on each training fold and split its log odds into contributions from position, recent cues and kit. Compare the movement, facing, paths and cue terms of likely opponents with the same terms averaged over all live pairs. Global phase and roster size cancel. Scale this difference by 0.08 and add it to the round log odds along with the previous projected untraded-kill correction. All predictions use current or historical inputs.

[Full replay comparison](development/gapallocmix.csv) uses the equipment and time-weighted development candidate. Lower Brier is better.

| Round forecast | Held teams | Held maps |
| --- | ---: | ---: |
| Candidate | 0.148225 | 0.149956 |
| Projected untraded-kill direction | 0.148142 | 0.149837 |
| Add relative movement, facing and paths | 0.148064 | 0.149785 |
| Also include sight, flash, smoke, shots, HP loss and step proxies | 0.148046 | 0.149760 |
| Same terms with both teams’ involvement weights rotated | 0.148191 | 0.149892 |
| Same terms with independent pairing | 0.148062 | 0.149766 |

The combined gain over the candidate was 0.000179 on teams (0.000043 to 0.000329) and 0.000196 on maps (0.000052 to 0.000355). Twelve of 16 series improved on each split. Ten-bin calibration error fell from 0.01087 to 0.00992 and 0.01528 to 0.01443. Against the previous opening correction alone the map gain was 0.000077 (−0.000003 to 0.000162). Rotating both teams’ weights cost 0.000145 on teams and 0.000132 on maps. Preserving player shares but changing the pairings cost only 0.000016 and 0.000006, both uncertain. The evidence for weighting the likely participants is stronger than the evidence for a round benefit from resolving exact opponents. Individual step terms alone had small negative point estimates. Repeated development screening and fixed-forecast series intervals warrant caution. No promotion.

### Checks on the projected opening correction

- [Holding event probability fixed](development/gapconsource.csv), a simpler geometry model predicted the beneficiary about as usefully as the full teammate-angle model. Reversing the sides hurt. Fixing the event rate at 20% also worked, with uncertain incremental gain.
- [Timing](development/gapconcarry.csv) covered 1,351 more snapshots by keeping the last correction five seconds longer. Additional gains of 0.000018 on teams and 0.000025 on maps had intervals spanning zero. Keep the instantaneous correction for comparison.
- [Influence](development/gapcondomain.csv) was concentrated before 40 seconds preplant. Removing the ten most favorable rounds retrospectively left −0.000016 on teams and 0.000016 on maps.
- [Cue audit](development/gapconcue.csv) attributed about 0.000060 of the map gain to 536 windows with an in-radius step and no sampled pair sight, recent gunfire or HP loss among projected participants. Substituting another living listener did not establish listener specificity. This partitions the earlier gain and cannot show players heard or reacted to footsteps.

Reproduce after the earlier lane studies with gapconmix16.py, gapconlift16.py, gapconsource16.py, gapconcarry16.py, gapcondomain16.py and gapconcue16.py. Then run gapallocation16.py, gapallocevent16.py, gapallocside16.py, gapallocparts16.py and gapallocmix16.py. Only summary tables are tracked.

## Who follows the first kill?

The strongest evidence here concerns the other players. On held maps a model of the remaining fights reduced five-way follow-up Brier by **0.01516** (95% series interval 0.00784 to 0.02222). It also improved unconditional sequence prediction. The extra information has yet to establish an advantage in predicting the round winner.

The experiment adapts the distinction between player movement and discrete event transitions in [Cervone and colleagues’ basketball possession model](https://arxiv.org/abs/1408.0777). Every living T–CT matchup can generate the first qualifying kill in either direction. The opening must be the unique first death within three seconds of the snapshot, by a living opponent. This can happen in the middle of a round. A valid follow-up must be the unique next death, within two seconds of that opening, by a surviving opponent. All causes count. A tied or invalid second kill or an earlier end with no further kill enters the no-follow-up class.

[Opening identity](development/gapopener.csv) uses a model of event occurrence, a distribution over pairs and a prediction of which player wins the exchange. On 16,862 extra development snapshots, the model predicted 18.14% openings and observed 18.11%. It selected the correct directed pairing for 43.8% of the 3,053 actual openers. Compared with normalizing the three-second damage forecasts, Brier for the exact opening identity improved 0.00158.

[Five possible replies](development/gapreplychain.csv) are scored for every hypothetical opener. Only training uses the realized opener to fit the conditional model. For this diagnostic, select the prediction corresponding to the actual opener at evaluation. The baseline already includes the opening players’ aim, gear, sight and spacing around the victim. Additional features describe the angular separation of potential targets and the other living players’ sight, readiness, distance and aim against one another.

| Next outcome | Core count | Extra count | Held-map Brier gain by outcome |
| --- | ---: | ---: | ---: |
| No strict follow-up | 1,566 | 2,122 | 0.00712 |
| Same killer again | 135 | 192 | −0.00015 |
| Killer’s teammate gets another kill | 174 | 212 | 0.00463 |
| Opponent trades the killer | 244 | 346 | 0.00153 |
| Opponent kills a different teammate | 145 | 181 | 0.00203 |

Conditional gains over the baseline were 0.01570 on held teams, 0.01516 on held maps and 0.01221 on the 45 extra development series. Reassigning the additional features to another living teammate while retaining the original target cost 0.00860, 0.00951 and 0.00759 respectively. All six paired intervals excluded zero. The [same-killer angle test](development/gapcascade.csv) and [unconditional double-kill test](development/gapdouble.csv) gave no reliable advantage to narrow angles or extrapolating motion.

### Forecasting before the first death

[Average over all possible opening pairs](development/gapreplymix.csv) and both directions to predict eleven outcomes, including no opening. This evaluation includes all snapshots. The [direct classifier](development/gapreplydirect.csv) sees pooled player and pair features. For the comparison below, remove cases impossible at the current roster sizes and renormalize its output. Brier sums squared errors across eleven classes. It has a different scale from round Brier.

| Development split | Direct classifier | Two stages | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Held teams | 0.246534 | 0.244701 | 0.001834 (0.000573 to 0.002841) |
| Held maps | 0.247478 | 0.245416 | 0.002062 (0.000859 to 0.003041) |
| Extra series | 0.242791 | 0.239867 | 0.002924 (0.001883 to 0.003989) |

The wrong-player control also lost on all three splits, with a smaller difference of 0.000259 on the extra series. Keeping each player’s opening share but breaking pair identity had an uncertain effect there. The direct opener model’s improved identity score did not consistently carry into the sequence score. On the two core splits, normalized damage forecasts gave slightly better sequence Brier.

[Round test](development/gapreplyvalue.csv) estimates T win probability for each hypothetical sequence using only training rounds, then averages with the held sequence probabilities. Relative to a simple state model, this gained about 0.0004 on each split. Compared with modeling the first side alone, gains were −0.000071, −0.000076 and 0.000019, all uncertain. Adding just the change arising from the other players’ engagements to the earlier involvement candidate gained 0.000016 on teams and 0.000013 on maps, with both intervals crossing zero. Keep the sequences for replay research. Leave the round model unchanged.

### Timing and ownership checks

- [Crossed five-second histories](development/gapalloctime.csv) kept the same living players in 8,869 paired windows. Substituting both previous weights and previous actions had almost no effect on round Brier. Giving the current CT weights to other living defenders instead cost 0.000108 on teams and 0.000088 on maps. This supports identifying who is exposed, with weak evidence about when a particular action mattered.
- [Robustness](development/gapallocaudit.csv) found no clear incremental gain in 7,801 windows with no recent combat or sampled sight. [Cue interactions](development/gapallocreact.csv) tested turning toward an opponent’s fixed bearing during the half second following a sampled cue. Conditional first-hit Brier worsened by 0.00050, 0.00046 and 0.00087 when these interactions were added. Approaching the opponent gave uncertain changes. These samples cannot identify individual hearing or intent.
- [Extra-series ranking](development/gapallocx.csv) included the first firearm exchange in the top three 77.5% of the time across 1,537 windows with two or more alive per side, no current potential sight and damage one to three seconds ahead. Preserving the player shares alone reached 70.6%. Backward projection reached 76.5%, within sampling uncertainty.

Run gapallocparts16.py, gapallocx16.py, gapallocplayer16.py, gapalloclead16.py, gapalloctime16.py, gapallocaudit16.py and gapallocreact16.py after the earlier studies. Then run gapcascade16.py, gapopener16.py, gapdouble16.py, gapreplychain16.py, gapreplydirect16.py, gapreplymix16.py, gapreplyvalue16.py and gapreplycal16.py. Development only. Intervals resample series and keep predictions fixed. They do not correct for repeated screening.

## Why did better follow-up predictions barely change round odds?

[Splitting the sequence errors](development/gapreplynet.csv) identifies the bottleneck. For each opening and reply type, average the T and CT errors. The remainder changes sign when the sides swap. The sums of squared errors in these two components add up exactly to the original Brier. The first component can improve even when the model learns nothing about which side will gain a player.

| Full model gain over the simpler reply model | Held teams | Held maps | Extra series |
| --- | ---: | ---: | ---: |
| All eleven outcomes | 0.000929 | 0.000867 | 0.000707 |
| Unchanged by swapping sides | 0.000714 | 0.000687 | 0.000578 |
| Sensitive to which side benefits | 0.000214 | 0.000180 | 0.000129 |
| Binary round forecast, same state and path values | −0.000001 | 0.000004 | 0.000010 |

About 77–82% of the sequence gain came from the component shared by both sides. On held maps, the full model also improved the five-class Brier for the net player change by 0.000725. The reduction in squared error for **expected signed change** was 0.000392, with a 95% series interval of −0.000124 to 0.000866. This counts only the first two qualifying kills. It does not count all deaths in the five seconds. Revealing the true sequence in hindsight lowered map round Brier by 0.00399 relative to the model’s distribution over sequences. That diagnostic uses future information.

### Evidence about the other eight players

[Feature tests](development/gapreplyparts.csv) held the opening model fixed. Once distance was accounted for, facing between players other than the two opening participants improved conditional follow-up Brier by 0.00936 on teams, 0.00963 on maps and 0.00696 on extra series. Before either kill was known, the corresponding eleven-class gains were 0.000399, 0.000359 and 0.000324. All six paired series intervals excluded zero. Weapon readiness and straight-line extrapolation were less consistent. Facing is a geometric estimate of where the crosshair points.

[Damage timing](development/gapreplytiming.csv) puts a limit on the word “response.” Among the 698 strict follow-ups, firearm damage between the second pair was first recorded after the forecast and before the opening death in 76 cases, on its tick in seven, later in 610, and absent in five. The later hits had a median delay of 47.5 ticks after the opening death, about 0.74 seconds. Of these, 27 pairs also had recent contact before the forecast. Missed shots, earlier engagements and voice communication are unresolved.

Four distinct players took part in 319 two-kill sequences. For 278 of those, the second pair’s first post-cutoff firearm hit was later than the first death. These 278 cases contributed 0.01620 to the conditional map gain, positive across all 16 series. The analogous 336 extra cases contributed 0.01232. Contributions divide by all qualifying openers and can exceed the total gain because some other outcomes worsened. This is a retrospective breakdown. Timing alone cannot establish coordination.

### Predicting the second matchup

[One model](development/gapreplyside.csv) predicted whether the opening side would score again given a follow-up. Improvements in conditional side prediction were uncertain. The first and second errors offset each other less, and net-count error increased on both core splits.

[A second model](development/gapreplyassign.csv) removed each possible first victim in turn and ranked all remaining directed matchups, using relative player features and the four possible roles of a second kill. It learned from training examples with two qualifying kills. At prediction time it summed over every possible opening identity while keeping opening and reply occurrence probabilities fixed. The implementation checks its fast calculation against explicit enumeration for all 25 roster sizes. In this table positive gains favor the learned assignment over the indicated row.

On extra series, exact second-pair Brier improved by 0.00148 over role weights alone and 0.00362 over rotating the shooter scores among teammates. But the eleven-class improvement over the existing model was only 0.000211 (−0.000134 to 0.000556). [Round and camera tests](development/gapreplypick.csv) found no consistent advantage over the previous forecasts. Exact pair identity matters for choosing a replay angle. This change has yet to improve round odds.

Run gapreplynet16.py, gapreplytiming16.py, gapreplyparts16.py, gapreplycam16.py, gapreplyside16.py, gapreplyassign16.py, gapreplypick16.py and followdesk16.py after the eleven-class studies. All comparisons reuse development outcomes, with no change to the retained model.

### Update the replay at the first death in a sampled window

Forecast at the **end of the kill tick**. A qualifying opposing kill in the first three seconds after a sampled snapshot can occur mid-round. The shooter, victim, elapsed time and first directed firearm hits through that tick are observed. Keep all 2,264 qualifying windows in 16 development series and 3,053 in 45 additional development series. In the next two seconds, 698 and 931 respectively have a qualifying second death. The five outcomes are no qualifying reply (including ambiguity or round end), another by the same killer, a teammate's kill, a trade of the killer, or an opposing kill elsewhere. This is a different clock and population from a forecast before either death.

[Earlier positions with observed hit history](development/gaplive.csv) provide the reference. [Refreshing all survivors](development/gapfresh.csv) gives the following five-way Brier scores, summed over classes. Lower is better.

| Development split | Earlier state | Current positions and aim | Add static sight lines | Rotate aim among teammates | Aim 0.5 s old |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held teams | .40585 | .37981 | .36336 | .40451 | .39582 |
| Held teams and map | .40840 | .38370 | .36714 | .40570 | .39809 |
| Additional series | .40475 | .37730 | .36447 | .40405 | .39599 |

All 16 core series improved on held maps. The gain of .04126 has a paired series bootstrap interval of .03223 to .05014. Restricting rays by field of view, smoke and flash gave .37252 on held maps and .36449 on additional series. Footsteps and gunfire offer no firm evidence here of what players heard. Static geometry is an approximation. All ten roster slots matched immediately before and after the kill across 83 demos.

[Where the gain comes from](development/gapfreshdelay.csv) matters for commentary. On held maps, 116 follow-ups in under half a second with no recent pair damage contributed .02176 of the overall gain. No qualifying reply contributed .01359. The 324 kills at least one second later contributed −.00186. Among 465 replies delayed at least half a second with no recent pair damage, the 326 with a blocked line at the opening tick contributed −.01040 (−.01398 to −.00670). These partitions use the eventual pair for diagnosis only. Test movement toward new sight lines next.

[Round probabilities](development/gapfreshvalue.csv) average training-fold estimates for each of the four reply roles on each side and no reply over predicted outcomes. Against [direct round estimates using updated status](development/gapfreshwin.csv), gains were .000425 on teams, .000427 on maps and .000280 on additional series. On held maps the resulting binary Brier was .131015. Keeping the scenario estimates fixed and changing only from earlier to refreshed forecasts gained .000178 (−.000053 to .000437). All three intervals for this last comparison include zero. The short-term improvement has yet to establish a round-win benefit from updated geometry. No promotion.

After the existing sequence studies run gaplive16.py, gaplivecam16.py, gaplivewin16.py, gaplivecache16.py, gapliveview16.py, gapfresh16.py, gapfreshdelay16.py, gapfreshcam16.py, gapfreshwin16.py and gapfreshvalue16.py. Demo traces and per-event predictions stay local. Development comparisons reuse outcomes and weight windows equally.

### Which team risks losing the next player?

At the same end-of-kill clock, give every surviving shooter–victim pair its own score. The model normalizes those scores together with one option for no qualifying reply. Sum probabilities by shooter for camera selection, by role for the five-way comparison, or by victim to estimate the roster after the next fight. All probabilities come from held development predictions.

[Projecting motion](development/gapcorner.csv) uses the preceding quarter-second of velocity. Stop when a chest or eye segment hits a static obstruction. Test a moving observer, moving target or both at 0.25, 0.5 and 1 second. Among blocked pairs with an opening only in the forward projection, 125 of 581 were the next pair to fight to a kill. Reversing that condition gives 17 of 280. In additional series the counts were 165/930 and 37/443. This comparison is descriptive. The simulation ignores legal foot placement, turns and future utility.

[Held-map five-way Brier](development/gapcornerfit.csv) fell from .36714 for the previous pooled model to .36486 for the pair model with current wall rays. Projecting movement reached .35483, reversed motion .36441 and assigning teammate velocities .36154. Adding lateral options, estimated sight, utility and sound cues reached **.34519**, a gain of .02195 over the pooled model (95% series interval .01133 to .03302). Additional series improved from .36447 to .33263. [Cue refits](development/gapcornercue.csv) attribute most of the gain beyond projections to visual and utility features. Removing step range cost .00115 on maps and .00083 on additional series, with the latter interval crossing zero. Rotating listeners cost .00101 and .00186 respectively. Gunfire counts added little. Proximity, motion and step range are correlated. Demo events cannot establish hearing.

For [round odds](development/gapcornerval.csv), fit the training outcome using the roster after removing the observed next casualty or leaving it unchanged. At prediction time, average over all hypothetical casualties and no reply. Keep everyone else's health, armor and equipment fixed. The [compact version](development/gapcornercheck.csv) uses this roster, phase, time and the opening side. The matched direct model uses the current roster. Each sampled opening gets one vote.

| Development split | Direct round Brier | Average over scenarios | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Teams | .129011 | .127478 | .001533 [.000544, .002518] |
| Teams and map | .130495 | .129067 | .001427 [.000485, .002443] |
| Additional series | .122717 | .121591 | .001127 [.000017, .002213] |

Giving both sides equal casualty probability while preserving the overall reply rate cost .00176 on held maps. The fuller model gained just .000089 over its current-wall counterpart, and distributing victim probability uniformly within side was competitive. The clearest evidence concerns which side may lose a player. Exact identity and the incremental effect of corner projection on round odds remain uncertain.

[Weighting matters](development/gapcorneraudit.csv). In the 375 held-map cases with equal surviving numbers the compact gain was .00893, falling to .00294 with an interval spanning zero in 516 additional cases. [Refitting with equal round weights](development/gapcornerweight.csv) gave .00087 on maps (−.00013 to .00180). Training and scoring only the first qualifying sampled kill per round gave −.00120. A general improvement at the first kill is unproven. These are exploratory comparisons on reused development series. Keep the existing model.

[Multiple firing lines](development/gapfreshcross.csv) often marked vulnerable players but worsened held-map role Brier by .00980 when adding the full crossfire features. [Three time bins](development/gapfreshhazard.csv) split each role's mass into 1–31, 32–63 and 64–128 ticks. Shared hazards with geometry interactions improved timed Brier by .00437 on maps versus a direct 13-class fit with matching role totals. The five-way score is unchanged by construction.

After the event-time studies run gapcorner16.py, gapcornerfit16.py, gapcornercue16.py, gapcornerval16.py, gapcornercheck16.py, gapcorneraudit16.py and gapcornerweight16.py. The separate studies are gapfreshcross16.py, gapfreshhazard16.py and gaplatecam16.py. All per-event files stay local.

### What is the next fight worth while the bomb is ticking?

[Hasegawa and Hirota](https://www.jstage.jst.go.jp/article/digrajprocsummer/2024/0/2024_47/_article/-char/en) identified player proximity to the bomb as one useful signal in CS:GO. [Refrag's afterplant guide](https://refrag.gg/blog/hold-the-line-5-tips-to-improve-your-afterplant-play-in-cs2/) suggests an important distinction for CS2. Once the bomb is planted, CTs have to recover access to it and Ts can win by delaying them. We tested whether the remaining time and ability to defuse help value the predicted fights.

At the sampled kill tick, [reconstruct time since plant](development/gapbombclock.csv), kit ownership and active defusing for all ten slots. All 975 plants agree with the demo phase flag. Of 25 active defusers, 16 held kits. A travel estimate uses the planter's recorded position and straight-line distance at 250 units per second. We used [nominal timings](https://www.thespike.gg/counter-strike-2/beginner-guides/how-to-defuse-bomb-cs2) of 40 seconds for the bomb and 5 or 10 seconds to defuse with or without a kit. Recorded ages reached 40.97 seconds. No deterministic cutoff decides a round.

[Keep the held next-fight probabilities fixed](development/gapobject.csv). For each possible next death, remove that player's contribution to the roster, kit ownership and active defuse. Also include no qualifying death. Train values on the observed training scenario only and average all candidate values at prediction time. Compare with the previous roster model and a direct model that gets the same objective information. Lower binary Brier is better. All numbers below concern sampled kills **after the plant**.

| Development split | Windows | Prior scenarios | Direct with objective | Scenarios with objective | Gain over prior and 95% series interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held teams | 386 | .08594 | .07623 | .07115 | .01479 [.00637, .02243] |
| Held teams and map | 386 | .08755 | .07893 | .07349 | .01406 [.00560, .02182] |
| Additional series | 589 | .09712 | .08515 | .08392 | .01320 [.00501, .02156] |

The [controlled comparisons](development/gapobjectaudit.csv) point to the actual plant clock. Estimating age from round time alone cost .01127 on maps and .01672 on additional series. Kit and active-defuse effects individually were uncertain on additional series. Distance, approach and facing did not consistently improve on time and equipment. Equal weighting across rounds retained gains of .01502 on maps and .00915 on additional series over the prior scenarios. Restricting to both sides alive retained gains of .01619 and .01146. The incremental improvement over the **direct** model was .00544 [.00187, .00961] on maps and .00123 [−.00161, .00411] on additional series. The objective information explains most of the progress. Held-map postplant calibration error in ten fixed bins was .053. Treat individual percentages as estimates.

[Early rounds remain difficult](development/gapopenrisk.csv). The earliest sampled kill in each round still gives useful forecasts of which side will lose the next player. Translating that into round outcomes is harder. Just 109 later 1v1 and 2v2 cases provided about 80% of the original net held-map round gain. An exploratory rule applies the full scenario model after planting and scales the preplant change from the direct model by two divided by the number of survivors, capped at one. Against the matching direct estimates, giving each round equal weight improved Brier by .00111 on maps and .00068 on additional series. Earliest sampled kills alone gained −.00021 and .00028, both uncertain. No promotion.

[Timing the two players in each possible fight](development/gapracetime.csv) improved 11-class Brier for naming a killer one to two seconds ahead from .24942 to .24638 on maps and .23073 to .22525 on additional series versus assigning timing by role. The conditional model trains on actual follow-ups and estimates timing for every possible pair at inference. [Advancing the clock](development/gaptimedvalue.csv) by each forecast interval's midpoint changed postplant round Brier by less than .0001. That test freezes movement and defuse status.

Run gapopenrisk16.py, gapbombclock16.py, gapobject16.py, gapobjectaudit16.py, gapracetime16.py, gapracecam16.py, gaptimedvalue16.py and cornerdesk16.py after the corner studies. Use gapbombclock16.py --refresh to rebuild kit records from the development demos. All results reuse development outcomes. The replay viewer contains hidden player state and stays local.

### Can the attackers get the bomb planted in 20 seconds?

Start at the end of a sampled opposing kill tick with the bomb unplanted and survivors on both teams. Keep cases with no visible inventory holder. Predict any recorded plant in the next 20 seconds. These 1,715 core and 2,243 additional development windows have 400 and 614 positives respectively. This is a new target at a specific clock.

[Map-only estimates](development/gapradar.csv) use the orange outlines on the local AWPy radar layers to define two approximate boxes. We use distinct floors on Nuke and filter out the Overpass underpass. Measure each survivor's path to each box using the directed navigation mesh, falling back to straight-line distance when needed. The boxes were defined before checking replay positions. All 242 in-zone readings at the corresponding earlier anchors and 975 sampled postplant planter locations were within 200 units of a box's navigation points. Some observations repeat the same plant. These are coarse regions, not the exact volume where planting is legal.

[Current inventory](development/gapcarrier.csv) identifies a live C4 carrier on 2,951 of 4,342 preplant kill ticks before the both-sides-alive restriction. Only carriers produced a positive zone flag. Equipping C4 in the zone does not establish an active plant attempt. [Carrier reconstruction](development/gapc4drop.csv) found 517 deaths on the current tick and 851 verified prior carrier positions before a recorded drop. Of the latter, 370 were over ten seconds old. Another 23 had no observation. [Comparing team access to the last carrier point](development/gaprecovery.csv) did not establish a gain in plant or win probabilities. The item can move after leaving a player's inventory.

[Direct plant model](development/gapmarch.csv) starts with time, side of the kill, survivors, health, armor and equipment. Add C4 status, all survivors' proximity to each objective and the carrier's support and opposition at the same site. [Casualty scenarios](development/gapmarchvalue.csv) recompute those features for each possible next death and no reply, then average over the held two-second fight probabilities. A plant can occur before the next death. The model estimates their joint distribution without asserting an order.

| Development split | Roster | Plus C4 state | Plus routes | Average over next casualty | Gain over roster and 95% series interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Teams | .15091 | .13919 | .10874 | .10657 | .04434 [.03512, .05484] |
| Teams and map | .15237 | .14126 | .11132 | .10910 | .04328 [.03427, .05370] |
| Additional series | .17002 | .16111 | .12884 | .12338 | .04665 [.03812, .05552] |

[Checks on timing and attribution](development/gapmarchcheck.csv) show a .02771 gain over roster in 447 held-map 5v4 cases and .03285 in 604 additional cases. The improvement remained when giving each round one vote. On held maps, current team locations with C4 status already reached .11391. Straight-line features reached .11120. Recent movements and assigning sensory cues to specific players did not show consistent gains beyond those positions. Averaging over a possible casualty improved over direct routes by .00222 [.00045, .00409] on maps and .00546 [.00366, .00731] in additional series. Replacing the exact victim by a uniform teammate had an uncertain cost on maps. More work is needed to show individual reactions are responsible.

**Round odds remain harder.** Averaging over both a possible casualty and a plant gave round Brier .14970 on maps versus .15058 for the previous phase-based estimate. The difference was .00089 [−.00101, .00262]. Additional series improved from .14041 to .13883 with an interval also spanning zero. Keep the prior model.

[A separate test](development/gapsitedirection.csv) used only [regions learned from previous rounds](development/gapsitegrid.csv) and an observed current carrier. Of the 241 held-map plants in this subset, 231 occurred at the nearer region by route. In additional series, 399 of 401 did. With so few switches it is easy to be accurate about the destination without learning a rotation.

Run gapcarrier16.py, gapc4drop16.py, gapsitegrid16.py, gapsitedirection16.py, gapradar16.py, gapmarch16.py, gapmarchvalue16.py, gapmarchcheck16.py and gaprecovery16.py after the previous kill-tick studies. Only aggregate comparisons and source code are versioned.

### Which players can change the forecast of a plant?

We can now issue a forecast **before anyone dies**. We tested all 24,968 sampled preplant snapshots, including 5,199 without a recorded C4 holder. The target is a plant anywhere within 20 seconds. The held maps and teams reuse the same 10,704 development snapshots under different training exclusions. Another 14,264 snapshots come from additional development series. All comparisons in the table use equal snapshot weights. Intervals resample series with predictions fixed and do not adjust for repeated exploration.

[Site geometry](development/radargrid.csv) covers every living player at five half-second poses. It matched 1,391 common poses in the kill study exactly. Straight-line fallback accounted for 4,454 of 2,309,560 distances, mostly on Nuke. [Route controls](development/radarpace.csv) show why floors matter. On held Nuke, the direct movement model using straight lines scored .22120 versus .06397 with routes. Excluding Nuke, the difference shrank to .06181 versus .05853. Recent movement and assigning prior cue estimates to particular players were much less consistent.

[Eleven scenarios](development/radarwin.csv) represent a unique first opposing kill in three seconds for each possible victim, plus a residual outcome. Each scenario recomputes the roster, carrier status and access to both sites while holding everyone else's paths fixed. Training uses the observed scenario. Prediction averages over the held fight model's probabilities. A plant can occur before the death. [The same experiment with boosted trees](development/radartree.csv) also improved on direct prediction. The table averages logistic and tree probabilities equally in both columns. Lower Brier is better.

| Development split | Direct | With casualty probabilities | Gain and 95% interval |
|---|---:|---:|---:|
| Held maps | .05748 | .05612 | .00136 [.00102, .00173] |
| Held teams | .05633 | .05517 | .00116 [.00086, .00149] |
| Additional series | .05933 | .05827 | .00106 [.00056, .00158] |

On the [5,831 held-map snapshots shared with the previous approach](development/radaralert.csv), Brier improved from .06720 for the competing-event model with cues to .06382, a gain of .00338 [.00106, .00556]. Training coverage and model inputs also changed. The direct comparison above better isolates the contribution of the fight forecast.

**Does the identity matter?** [Spreading victim probability equally among living teammates](development/radarrole.csv) kept each side's total risk fixed. Using individual risks in the logistic model gained .000323 [.000061, .000603] on maps and .000386 [.000182, .000606] on additional series. With all ten alive the gains were .000231 and .000150. The result survived equal weighting of rounds. Restoring only the carrier's individual risk gave uncertain gains. Attacker identity mattered more on held maps, defender identity in the additional series. Tree estimates were less conclusive on maps.

**Can we predict who rotates?** [The two-second movement study](development/rotatecall.csv) tracked 84,618 defender opportunities across 19,243 snapshots with a known carrier and at least two CTs. A positive requires 150 units of travel and progress toward the carrier's nearer site by straight line, with 175 units more progress toward it than toward the alternative. Deaths and early round endings count as failures. Adding individual sight, shot and step estimates to motion improved Brier by .000545 in additional series but lost .000106 on held maps. Among additional snapshots with a mover, the top pick moved in 75.98% versus 75.31% with motion. This test measures directional movement. Demo sounds cannot establish hearing or tactical intent.

**Round outcome.** On held maps the direct movement model improved from .17926 to .17810 with casualty probabilities. [Updating the stronger full replay forecast](development/radarlift.csv) by half the log-odds change from roster to the joint casualty and plant model moved .14996 to .14957 with gain .00039 [−.00029, .00105]. Team results were also uncertain. Keep the current model.

Run radargrid16.py, radarpace16.py, radarwin16.py, radarrole16.py, radartree16.py, radarlift16.py, radaralert16.py and rotatecall16.py after the prior development studies. Keep the derived player traces and per-snapshot predictions local.

### Does the defender move because of nearby contact or pressure elsewhere?

[Valuing Player Actions in CS:GO](https://arxiv.org/pdf/2011.01324) uses each team's minimum site distances and highlights the difficulty of assigning responsibility when a site falls. We tested which defenders begin moving and whether that forecast helps explain a win. All results below are exploratory development comparisons, with 95% intervals resampling series and fixing predictions.

**Direction matters.** Start with CTs who traveled less than 60 units over the last second. Define each CT's destination as their farther site by navigation distance. [The sample](development/rotatehelp.csv) still requires a known carrier and at least two CTs. The motion model uses only CT history. [Adding potential sight, gunfire proximity, step radius, smoke and flash estimates](development/rotatesense.csv) improved held-map Brier from .025643 with squad totals to .025403 with individual cues. The same model beat rotating cues among surviving CTs by .000291 [.000104, .000499] and one-second-older cues by .000170 [.000098, .000251]. Its gain over motion alone was uncertain. Removing just the personal step signal cost .000181 on maps but had an uncertain cost in additional series.

[Matching teammates at the same tick](development/rotatehear.csv) explains why this is easy to overinterpret. In 795 mixed snapshots, slow CTs inside an enemy step radius began approaching their farther site 3.31% of the time versus 5.60% for teammates outside. Requiring the same destination left 443 comparisons and a gap of just −0.66 percentage points [−2.43, 1.05]. The analogous gap in additional series shrank from −4.14 to −0.09 points. The data do not establish that hearing a step caused someone to stay.

**Spectator forecasts.** [Using the carrier's nearer site](development/rotateroute.csv), require at least 150 units of displacement and progress by two seconds, with 175 more progress toward that site than the other. Discard implausible distance jumps as negatives. Among slow CTs closer to the other site, player-specific cues beat squad totals by .000195 [.000053, .000346] on maps and .000271 [.000087, .000480] in additional series. [First calls at 10%](development/rotatealert.csv) correctly named a mover just 41 times in 198 calls on maps, and 37 in 145 additional calls. This is too noisy for confident commentary.

[Averaging all 32 combinations of defender movements](development/rotatevalue.csv) with independent probabilities improved forecasts of at least two movers versus motion alone on maps by .000653 but lost .000139 in additional series. Round gains over direct prediction were .000070 and −.000019 respectively, both uncertain. The movement outcome requires survival, so this experiment cannot isolate a benefit of rotating.

### Is the next fight useful beyond the information in the fight model?

[The stricter comparison](development/radarbridge.csv) supplies both plant models with the current state and expected changes in player counts, health, equipment and site access. Predicted casualties for training come from three inner groups of series. The direct model fits at the current roster. The alternative fits the observed training branch and averages all eleven outcomes at prediction time.

| Development split | Direct plant Brier | Averaged | Gain and 95% interval |
|---|---:|---:|---:|
| Held maps | .05649 | .05597 | .000529 [.000149, .000919] |
| Held teams | .05551 | .05507 | .000444 [.000084, .000804] |
| Additional series | .06002 | .05952 | .000500 [.000183, .000858] |

[Four paths over 20 seconds](development/radarend.csv) separate planting, continuing without a plant and an early win for either side without planting. Casualty averaging improved four-class Brier by .00694 on maps and .00628 in additional series. Translating those paths to round odds gained .00032 over the simpler casualty model on maps and lost .00033 in additional series. No model promotion.

Run radarbridge16.py, radarend16.py, radarmiss16.py, rotateroute16.py, rotatealert16.py, rotatevalue16.py, rotatehelp16.py, rotatesense16.py and rotatehear16.py after the regular preplant studies.

### Where does the next player recover the C4?

**The carrier's last facing direction is informative.** We matched [881 carrier deaths with a recorded bomb drop](development/recovergrid.csv) across 83 development demos. The prior tick showed that player holding C4, neither team was eliminated, and no player held C4 at the end of the death tick. All 429 later pickups agreed with the inventory change at that exact tick. We observe the **recovering player's position** there. The dropped object's exact trajectory remains unknown. Round-ending deaths without a recorded drop fall outside this study.

[Geometry at death](development/recoverfield.csv) starts with the carrier's last living position. [A projection model](development/recoveraim.csv) learns a horizontal offset toward the carrier's facing direction, averaging about 120 map units. A richer version adds movement, pitch, crouch and the distance to a static wall along that heading. We explored the direction after inspecting development pickup offsets. The fitted coefficients use training series only. The downstream models also use inner series splits for their training coordinates. Distances below are mean horizontal errors, conditional on pickup.

| Development split | Pickups | Last position | Teammate facing | Carrier facing one second earlier | Last facing | Richer model |
|---|---:|---:|---:|---:|---:|---:|
| Held maps | 173 | 135.27 | 112.89 | 100.36 | 73.92 | 66.59 |
| Additional series | 256 | 134.04 | 116.59 | 96.23 | 73.24 | 69.77 |

On held maps the richer estimate landed within 100 units of the recovering player 77% of the time, up from 29%. Its mean improvement was 68.68 units [60.47, 75.35]. Using only carrier movement gave 128.72 units of error. Series intervals keep predictions fixed and do not account for repeated development exploration.

**Does this change the forecast at the death tick?** Count every eligible drop, including failures. Refit the same proximity model with distances measured from the last position or the simple facing projection. For pickup within two seconds there were 42 positives in 377 core events and 68 in 504 additional events. Lower Brier is better.

| Development split | Last position | Facing projection | Gain and 95% interval |
|---|---:|---:|---:|
| Held maps | .08640 | .07757 | .00883 [.00444, .01363] |
| Held teams | .08661 | .07823 | .00838 [.00367, .01352] |
| Additional series | .09616 | .08756 | .00859 [.00087, .01700] |

[The improvement held](development/recovercheck.csv) on first drops per round, with multiple surviving teammates, and outside Nuke. The six-way forecast of no pickup or a particular teammate improved by .01542 on maps and .01532 in additional series. Five-second gains remained uncertain. So did the benefit when re-scoring the two-second forecast for pickups more than half a second away. Much of the observable signal arrives too late to call live.

**What does support add?** [Before the death](development/recoverrisk.csv), the chance of a death-linked drop within three seconds averaged just 2.54% on held maps. Integrating the first fight with other possible deaths improved Brier from .02167 to .01994 over direct classification. [At the drop](development/recoverrace.csv), adding site and player proximity to the roster reduced five-second pickup Brier from .16955 to .12931 on maps. In 76 actual fast pickups with multiple candidates, the straight-line model chose the recipient correctly 59 times. [One second later](development/recoverturn.csv), among 127 still-active core cases without a pickup, just 17 recovered by five seconds. Added motion, gunfire, damage and visibility estimates did not consistently beat the location baseline.

[Round value](development/recovervalue.csv) remains uncertain. Integrating a recovery within 20 seconds improved over direct route-based round forecasts by .00046 on maps and .00014 in additional series, with the latter interval spanning zero. These comparisons measure conditional predictions. They cannot tell us whether sending a particular player to recover C4 would win more rounds.

Run recovergrid16.py, recoverfield16.py, recoverrace16.py, recovervalue16.py, recoveraim16.py and recovercheck16.py. The earlier and later clocks use recoverrisk16.py and recoverturn16.py.

## Who takes the bomb when a living carrier releases it?

Across [83 development demos](development/tossgrid.csv), all 1,823 releases showed possession the previous tick and no carrier at release. A living player can drop C4 for several reasons. Intent is unknown. The first logged pickup went to a teammate 1,546 times and to the same holder 252 times. Of 25 releases without a logged pickup, [inventory](development/tossfuture.csv) shows one new holder by two seconds and another by five. We kept the logged definition throughout.

[At release](development/tosschoice.csv), forecast the first teammate to collect within two seconds, with a residual outcome for everything else. Sum squared errors over all six classes. On 787 held-map releases the distance model scored .36347, adding the carrier's facing direction scored .23393 and adding teammate motion and heading scored .21895. With all ten alive, the gain over distance was .15421 [.12363, .18578] on 606 releases. With multiple options and an actual fast transfer, the full model picked 314 of 341 receivers correctly. The gain over feeding another player's motion was .01697 [.00257, .02935] overall. Motion's gain over facing alone was uncertain here, clearer on held teams and additional series. Intervals resample series with predictions fixed.

[Before release](development/tossrisk.csv), holding event probability fixed and changing receiver assignment improved the joint score by just .000279 [.000144, .000438] on held maps. The receiver advantage was uncertain with a full second of warning. Estimated footstep exposure added little beyond movement and emitted steps. [Among logged pickups](development/tossaim.csv), aiming the estimate toward an aligned teammate put the future holder within 68.85 horizontal units on average versus 72.59 for the nearest teammate on held maps. This estimates player location at pickup. The demo does not give a continuous trajectory of the dropped item here.

[Does forecasting a transfer help predict wins?](development/tossvalue.csv) Averaging over possible recipients improved on a direct forecast of a different holder at five seconds by .00533 [.00237, .00833] on maps, .00609 on teams and .00773 in additional series. Equal weighting of eligible recipients at the same transfer probability performed similarly. Progress toward a site had mixed results. There was no reliable improvement in planting within 20 seconds. Round Brier worsened by .00093 [.00025, .00158] in additional series. Keep the direct round forecast.

Run tossgrid16.py, tossfuture16.py, tosschoice16.py, tossaudit16.py and tossvalue16.py in order. Run tossrisk16.py for earlier clocks and tossaim16.py after also preparing the death recovery data. Future snapshots supply evaluation labels only.

## Which defenders commit after the plant?

At [897 completed plants](development/fuseclock.csv) in 83 development demos, both sides had survivors. The two pools contain 365 and 532 plants. All ten player slots, health, kit and motion histories stop at plant. [Full-tick outcomes](development/fusefield.csv) include early round endings. Logged begin-defuse events are extremely sparse. The first live defusing flag identifies 283 attempts, including all 234 CT wins. A short flag does not prove a fake. [Kit assignment](development/fusekit.csv) helped name the first defuser in some cases but added no reliable gain over kit counts. Detailed kit geometry worsened CT win forecasts across splits.

**Defender movement survived the controls.** A [five-second approach](development/fusepush.csv) means getting at least 250 units closer to the planter's recorded location while alive. Using each CT's recent movement reduced individual Brier from .17439 to .15097 on held maps. The gain over substituting another living CT's movement was .01562 [.00914, .02274] on maps, .01430 [.00793, .02119] on held teams and .01392 [.00989, .01789] in additional series. Teamwide motion also fell short. An independence approximation combining player probabilities scored .09823 on maps for two CTs approaching simultaneously versus .10655 for a direct team model. The approximation ignores the exact overlap in time. These data show predictability of movement, without establishing coordination.

**Does this translate to winning?** Estimate each survivor's [five-second risk of death](development/fuserisk.csv), then [average the CT win forecast](development/fusevalue.csv) over the 36 possible pairs of casualty counts. The model learns from observed counts in training only. It assumes that individual deaths are conditionally independent. The comparison below uses the same aggregate roster, location, movement and exposure information for the direct outcome model. Positive gains favor averaging. Intervals resample series at fixed predictions.

| Development split | Direct Brier | Averaged Brier | Gain and 95% interval |
| --- | ---: | ---: | ---: |
| Held maps | .11076 | .10679 | .00397 [.00107, .00691] |
| Held teams | .10912 | .10596 | .00316 [−.00014, .00670] |
| Additional series | .11806 | .11480 | .00326 [.00113, .00567] |

[Stress tests](development/fusecheck.csv) narrow the claim. On additional series a compact resource model alone scored .11417. Averaging the compact and detailed forecasts with casualty counts scored .11096 there. On maps the detailed model's gain over a less regularized direct fit was uncertain. Even a casualty forecast using simple roster features captured much of the improvement. The incremental round benefit of assigning sight and activity to the correct player remains unclear.

[Gunfire, damage and footsteps](development/fusecue.csv) in the preceding half-second added no consistent casualty gain over poses, readiness, static sight lines, estimated smoke blockage and recorded flash state. Seventeen additional plants lacked a player sound stream. These are demo proxies. [At first defuse](development/fuseturn.csv), 103 rounds still had a T alive. In 96 matched pairs, the closest T fired within a second 24 times versus 27 at comparable non-defuse moments. From +0.25 to +1 second the extra turn toward the original C4 bearing was 0.66° [−5.43°, 6.06°]. The small positive result on core series reversed in additional series. Restricting controls to a CT within 63 units left just 22 pairs. Neither analysis establishes a reaction to sound.

Run fuseclock16.py, fusekit16.py, fusefield16.py, fuserisk16.py, fusevalue16.py and fusecheck16.py. Run fusepush16.py before fusecue16.py. The onset comparison uses fuseturn16.py. All results are exploratory.

## What changes the forecast after the plant?

**The most useful updates came after a casualty.** At [seven clocks](development/fuseupdate.csv) from three to thirty seconds after the plant, both teams remained alive at 1,812 core cuts and 2,774 additional cuts. All comparisons below use the same eligible cuts. Longer contested rounds contribute more samples. Series resampling keeps a round's repeated observations together. Development only.

At each clock we [predict the next three seconds](development/fusebehavior.csv) for each living player and [average CT win probabilities](development/fuseflow.csv) over 36 possible pairs of casualty counts. We average the results of two models, one using side strength and clock, the other also using movement, equipment readiness, sight estimates and recent activity. The direct comparison averages the same two outcome models without casualty counts. The frozen comparison carries the original plant forecast forward.

| Split | Frozen at plant | Updated direct | Updated with casualties | Gain over updated direct, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Held maps | .10384 | .08369 | .08058 | .00311 [.00122, .00536] |
| Held teams | .10279 | .08135 | .07862 | .00273 [.00084, .00482] |
| Additional series | .10718 | .08157 | .08111 | .00046 [−.00100, .00190] |

[Restrict to unchanged rosters](development/fusealarm.csv) and the gain over the frozen forecast falls to .00173 [−.00246, .00621] on maps and .00129 [−.00555, .00689] in additional series. With no HP change through five seconds, the frozen forecast even had a lower point estimate. The headline reduction over the frozen forecast cannot be credited to reading an impending rotation. Integrating counts of players firing, approaching or moving away separately yielded little improvement over the detailed direct model.

**Approach and cover.** [At plant](development/fusejoin.csv), assigning recent movement to the right defenders improved the distribution of approach counts versus a teammate swap by .02116 on maps and .01423 in additional series. Incorporating those forecasts scarcely changed round predictions. [At the first eligible CT death](development/fusecover.csv), modeling surviving defenders against the actual killer improved predictions of firearm damage to that killer within two seconds over distance by .02179 [.00161, .04243] on maps and .01214 [.00116, .02309] in additional series. Much of the gain was within half a second. The top-ranked helper was correct in 26 of 31 held-map replies with multiple candidates versus 21 for distance, but only 28 of 44 additional replies versus 31. Naming a specific helper remains unreliable.

**Ongoing fire versus new engagements.** [Logged actions](development/fusepulse.csv) helped predict another shot. On held maps, adding the latest half-second of fire, steps and damage to current sight and motion cut shooting Brier from .10139 to .09422 across 9,477 player observations. The gain was .00784 in 15,018 additional observations. [Refitting on players who had neither fired nor lost HP for two seconds](development/fusefresh.csv), the extra benefit of opponent events was .00039 [−.00051, .00114] on maps and .00110 [.00044, .00175] in additional series. Reassigning distance-weighted cues to a teammate performed similarly. A demo sound event cannot tell us who heard it.

After preparing the plant studies, run fuseupdate16.py, fusepulse16.py, fusebehavior16.py, fuseflow16.py, fusealarm16.py and fusefresh16.py. The plant and first-death tests use fusejoin16.py and fusecover16.py.

## Before anyone loses HP

Two movement signals survived checks across development series. One helps identify the next fight. The other identifies a likely exit from the site.

**Which player hits whom?** Start with unchanged HP since plant and no firearm discharge in the preceding second. [Predict the first damaging shot](development/fuseclash.csv) within three seconds, including the possibility of no hit. Keep the probability of any hit fixed and compare assigning each player's aim correctly with circulating aim among living teammates. Correct aim reduced the sum of squared probability errors over ordered attacker–victim pairs by .00588 [.00204, .01019] on held maps, .00567 [.00186, .00995] on held teams and .00766 [.00380, .01161] in additional series. This uses the spectator replay. A geometric sight line and a logged shot cannot establish what someone saw or heard.

On all contested cuts the first 25% pair call in a round correctly named both participants in 73 of 172 held-map calls and 99 of 246 additional calls. Only 27 and 39 respectively were correct at least half a second early. The position of the crosshair helps identify the engagement, often too late for a useful live warning.

**Did this improve win prediction?** We [rebuilt the opening forecast](development/fuseprior.csv) in three inner groups of training series before fitting any updates. Each outer test forecast exactly reproduced the earlier plant model. [Keeping the opening log odds and learning corrections](development/fuseoffset.csv) for time, HP, casualties and progress helped on core series with unchanged HP. The gain disappeared in additional series. [Averaging three branches](development/fuseimpact.csv) for T damage first, CT damage first or neither side uniquely first also failed to establish a reliable win gain. With short movement projections, the reduction versus the same direct update was .00087 on maps and .00014 in additional series, both intervals including zero.

**When every defender moves away.** At the first sampled clock with unchanged HP and every surviving CT more than 200 straight-line units farther from the bomb than at plant, [the rule flagged](development/fuseform.csv) 48 core and 69 additional rounds. No CT began defusing after these flags. T won all 117. The rule missed 375 of 492 T wins in eligible rounds. Checking every tick from three to thirty seconds identified another 13 rounds and still no CT wins. These thresholds are exploratory. Matched rounds already heavily favored T, and zero observed CT wins cannot establish zero risk.

[What happened after withdrawal?](development/fuseexit.csv) Of 211 defenders alive at the alert, 168 survived to round end. CTs still fired in 46 of the 117 rounds. Within the matches that had a [comparable next round](development/fusecarry.csv), we compared equipment recorded at the next round_start. Controls had unchanged HP, the same elapsed time and the same numbers alive, with preference for similar initial distance, equipment and odds. A control could meet the rule later.

| Series | CTs starting next round above 2,000 equipment value after withdrawal | Matched controls | Difference in percentage points |
| --- | ---: | ---: | ---: |
| Core | 66/85 | 48/85 | +21.2 [4.4, 41.5] |
| Additional | 75/109 | 60/109 | +13.8 [−1.1, 27.3] |

Intervals resample entire series with matches fixed. CTs in the withdrawal group already carried somewhat more equipment. The comparison cannot establish that leaving caused the equipment difference or that saving was the better decision. The equipment value is a snapshot, without tracking ownership of individual guns.

After the prior retake studies run fuseprior16.py, fuseoffset16.py, fuseclash16.py, fuseimpact16.py, fuseform16.py, fusecarry16.py and fuseexit16.py.

## Exit fights and the next buy

**Position helped predict whether a defender would start the next round with equipment worth over 2,000.** We tracked [current cash, equipment and four gun types](development/fuseload.csv) between three and thirty seconds after plant. To avoid selecting rounds because of who won, we used the scoreboard before the current round. We excluded overtime, side switches and any round where either team already had twelve wins. Of [702 eligible regulation rounds](development/fusebank.csv), two lacked a complete starting observation. The 700 remaining rounds supplied 3,869 contested snapshots. The outcome is equipment value at the next round start, before freeze ends. Matching gun types cannot identify the same physical weapon.

[Individual CT forecasts](development/fusegear.csv) use each living defender at each available clock. The baseline includes their cash, weapon, health, score, team resources and clock. Location adds distance and route to the plant, facing, teammate support and proximity to opponents. Lower Brier is better. Intervals resample series with predictions fixed.

| Split | CT observations | Baseline | With location | Gain and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Held maps | 3,219 | .21298 | .17958 | .03340 [.02111, .04707] |
| Held teams | 3,219 | .21231 | .17746 | .03485 [.02372, .04696] |
| Additional series | 5,601 | .20018 | .16566 | .03452 [.02657, .04290] |

Gains were already .02349 and .02743 at the three- and five-second cuts on maps and additional series. Recent movement, shots and steps added no stable gain beyond location. [Fixing the distribution of how many CTs carry gear](development/fusewho.csv), location did not consistently improve the exact subset versus the economic baseline. The strongest result concerns individual probabilities, with considerable shared information about the team.

[The first 80% forecast per CT per round](development/fusechance.csv) flagged 205 of 661 eligible defenders on held maps. Of those, 158 started the next round above 2,000 and 47 did not. The mean forecast was 86.2% versus 77.1% observed. In additional series it caught 214 of 488 positives with 38 false alarms and 84.3% predicted versus 84.9% observed. Median time before the next round began was 32.9 and 36.0 seconds. This warning includes time between rounds.

**Winning the next round remains difficult.** [Averaging over 36 possible equipment counts](development/fusefund.csv) assumes conditional independence between players. At the three-second cut it scored .25821 on held maps and .24293 in additional series for the next CT win. Neither beat the corresponding direct economic forecast reliably. Predicting the next buy also showed no consistent incremental improvement. These estimates cannot determine whether attempting a retake or preserving equipment was the better decision.

**Where did the danger come from?** [Among 615 defenders](development/fusehunt.csv) first observed over 200 units farther from the plant than they began, 117 took firearm damage and 97 died by gunfire before returning to their original radius. A T could already be near a likely exit without actively chasing a CT. Access to outward routes helped identify the attacker in some core comparisons. Gains were uncertain in additional series.

In the narrower 117 rounds where the whole CT team withdrew without any HP loss, [42 of 211 defenders died to gunfire](development/fuseblast.csv) and none to the blast. Separately, 318 verified explosions occurred 41 seconds after the recorded plant. With one second remaining, adding health and armor to distance cut blast-death Brier by .00736 on maps and .00671 in additional series. The incremental armor effect over HP alone was uncertain in the latter. These are replay estimates from unattributed damage at the explosion tick.

Run fuseload16.py, fusebank16.py, fusegear16.py, fusewho16.py, fusechance16.py and fusefund16.py after preparing the previous retake studies. The separate hazard studies are fusehunt16.py and fuseblast16.py.

## Who follows a flash before the round changes?

**A half-second update improved the forecast of who would hit a flashed opponent.** The strongest test uses windows with no firearm discharge from anyone in the first half-second after detonation, all ten HP values unchanged and no plant. At +0.5 seconds, predict the first throw-side player to deal firearm damage to any opponent with a new flash report by +2 seconds. A sixth outcome includes no hit and ambiguous first attackers or targets.

| Development refit | Quiet windows | Unique hits | Original poses | Updated poses | Gain over frozen aim only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held maps and teams | 906 | 65 | .10924 | .09611 | .00586 |
| Held teams | 906 | 65 | .10807 | .09437 | .00585 |
| Additional series | 1,246 | 102 | .13596 | .11260 | .00692 |

[These six-class Brier scores](development/popfollow.csv) sum squared errors over outcomes. Both models refit on the same eligible windows. The last column isolates substituting each candidate's detonation aim while preserving updated positions, incoming angles and the half-second motion. Paired 95% series bootstrap intervals were .00099–.01087, .00089–.01080 and .00186–.01228. Keeping windows with gunfire but unchanged HP, substituting another teammate's aim hurt on all splits. Swapping movement had little effect. Updated poses also include movement that was already in progress. The design cannot establish a conscious reaction.

[Across 83 development demos](development/popgrid.csv), 7,270 unique preplant flashes occurred with all ten alive. We tracked zero-to-positive demo flash reports at the exact tick. These miss some overlapping events. [Static eye rays](development/popfield.csv) and smoke estimates help locate possible lines. They cannot establish perception. The step channel was unavailable for 133 additional-series detonations. Missing counts enter as zero.

- [At detonation](development/popfire.csv), 3,039 events had a new enemy report. In 374 windows a single first edge followed, 321 by a teammate and 53 by the thrower. Overlap reduces these to 369 distinct hits. Aim, geometry, motion and cue counts together beat the distance and readiness baseline by .01707, .01855 and .01258. Gunfire, steps and damage history added little once aim and sight were available.
- [During the turn](development/popturn.csv), 34 players turning away by at least 35° before an enemy flash had shorter reported durations than all 34 matched quieter teammates. Seven comparison players took gun damage over two seconds versus zero turners. Speed, position and HP still differed. This small selected comparison cannot identify a protective effect.
- [During the peek](development/popguide.csv), at least one teammate moved from blocked to open toward the most affected enemy's fixed torso in 74 of 2,243 prior half-seconds and 191 subsequent half-seconds. Using moving targets, smoke, aim and observer flash filters left 23 versus 45. For nearby opponents both clear to the burst, timing differences between short and long reports were uncertain. We used [Leetify's duration convention](https://leetify.com/blog/leetify-stats-glossary/) as a selection rule above 1.1 seconds. [Refrag's discussion of entry spacing](https://refrag.gg/blog/4-of-the-worst-cs2-entry-fragging-mistakes-that-you-probably-make/) motivated separating initial contact from follow-up.

**Round value remains unresolved.** [At all live detonations](development/popwin.csv), adding current aim over motion, resources, position and cues improved three-way first-damage Brier by .01989, .01767 and .01410. Current aim beat one-second-old and teammate aim. Adding flash duration over aim was uncertain. Integrating the first-damage distribution into a compact resource-based T win model improved binary Brier by only .00009, .00017 and .00015 over resources alone. All three intervals crossed zero. With identical full inputs, integration versus direct win fitting gained .00015 or less. These early 5v5 cuts have a different mix from the full-round benchmark.

One observation per detonation, with first-per-round sensitivity checks. Series intervals use fixed predictions and omit model selection uncertainty. Validation and independent confirmation remain closed. Run popgrid16.py, popfield16.py and popfire16.py in order after preparing replay caches. Then run popturn16.py, popguide16.py, popwin16.py, popfollow16.py and popcall16.py. See [review examples](REPLAY_COACH.md#following-a-flash).

## Does the follow-up survive the trade?

[Across 844 rounds](development/poptrade.csv) with an opening firearm kill within three seconds after a qualifying flash, 150 saw another player shoot the killer dead within two seconds. The victim's side won 62/150 traded rounds (41.3%) and 193/694 others (27.8%). Support was often nearer in traded cases. Matching on earlier state left considerable uncertainty. These comparisons cannot establish how many rounds the trade caused the team to win. Fourteen of 45 traders with a fresh flash report killed the opener before its nominal duration ended.

[Forecasting each player's death](development/poprisk.csv) helped separate risks before the first loss of HP after a flash. We waited 32 ticks, excluding plants, firearm damage and changed HP. Of 6,481 eligible windows, the held-map refit covered 2,682 and the additional series covered 3,799. Each player's target was any death by five seconds after detonation or round end, whichever came first.

| Brier per player | Held maps | Held teams | Additional series |
| --- | ---: | ---: | ---: |
| Detonation poses | .03572 | .03530 | .03010 |
| Updated poses, frozen aim | .03455 | .03417 | .02882 |
| Updated poses, teammate movement | .03407 | .03371 | .02854 |
| Updated poses, own movement | .03371 | .03339 | .02814 |

Own movement and current aim both beat the respective controls on each split with 95% paired series intervals above zero. Net losses were harder to forecast. [Integrating all 36 possible casualty counts](development/popvalue.csv) under conditional independence worsened round Brier versus the direct opening equipment model by .00071, .00048 and .00002. [Predicting the leading side directly](development/popbalance.csv) helped in additional series by .00064 at five seconds but lost ground in the core team split. Keep the existing round model.

[Separating the contact and player forecasts](development/popsplit.csv) revealed how ranking can mislead. When one player's conditional share reached 80% on held maps, that player was correct on 27/30 unique contacts. Only 30 of 72 opportunities produced one. The separate models did not consistently improve over the joint forecast.

[Sound timing](development/popnoise.csv) also gave a misleading first impression. Flashed players often turned toward a nearby emitter in the second quarter-second. Matching another opponent with similar range, angle and cover left only 0.24° more correction toward the step source across the full half-second. An apparent change around a 1,100-unit sound radius weakened after balancing prior movement. A recorded sound cannot prove hearing. The geometric occlusion analysis in [IFOS 2026 abstract OP-086](https://ifosistanbul2026.org/en/IFOS_2026_Istanbul_Abstract_Book_second%20edition.pdf#page=179) motivated this comparison.

Run poprisk16.py, popvalue16.py and popbalance16.py in order after the previous flash studies and freezebuy16.py. The separate experiments are poptrade16.py, popsplit16.py and popnoise16.py. Scores use development series only. Windows can share events. Intervals resample series at fixed predictions.

## Will a 5v4 lead survive the next fight?

**The model can forecast a change in the player advantage more reliably when it first predicts who fights next.** We took the [first unique opposing firearm kill](development/exactgrid.csv) in 1,776 rounds. There were 657 core and 916 additional rounds [still at 5v4 half a second later](development/exactfield.csv). At that moment, predict whether the opening team's one-player lead will shrink, hold or grow by five seconds after the kill. An exchange that leaves the same margin counts as holding. The count stops at round end.

| Three-class Brier at +0.5 seconds | Held maps and teams | Held teams | Additional series |
| --- | ---: | ---: | ---: |
| Resources and clock | .58313 | .57939 | .56931 |
| Direct, all four role feature groups, C = .0003 | .51679 | .51403 | .51591 |
| Two stages, opening geometry and updated activity | .52206 | .52169 | .51349 |
| Two stages, updated geometry and activity | **.50762** | **.50613** | **.49267** |

The first stage groups 40 possible directed matchups among nine survivors into four outcomes. The opening killer scores again, another teammate scores, an opponent trades the killer, or an opponent equalizes elsewhere. A fifth outcome covers no qualifying second death, including ties and other causes. [Updating the geometry](development/exactrole.csv) while keeping the same activity, equipment and HP features reduced five-way Brier for the next kill through +2 seconds from .39087 to .33239 on held maps, .39360 to .33334 on held teams and .38098 to .32897 in additional series. The map gain appeared in all 16 series.

The [second stage](development/exactchain.csv) estimates the distribution of the net change given each outcome. Only training uses the observed outcome. Held forecasts average over all five branches. [Direct controls](development/exactflat.csv) used the same four role feature groups at three regularization strengths. Against C = .0003, gains were .00917 [.00142, .01769], .00790 [.00093, .01611] and .02325 [.01359, .03312]. These are paired series intervals for fixed development predictions. The model variants were explored on this pool.

**How much is directional?** The improvement over frozen geometry was .01444 on maps. Only .00214 came from distinguishing growth from loss, with an interval spanning zero. The rest helped distinguish a changed margin from the original margin. The directional component was stronger in additional series at .00856 [.00237, .01466].

**Does it help predict the winner?** Using the five-second margin forecast, opening-side win Brier improved from .18561 to .18237 in additional series, a gain of .00324 [.00115, .00529]. The same comparison gained only .00020 on maps and .00019 on teams, both uncertain. [Conditioning directly on the next kill](development/exactvalue.csv) gained .00269 in additional series. The extra step added .00055 in that pool and cost .00021 on maps. Keep the current round model. This comparison uses a local opening-state reference and a selected game phase.

### Whose reaction carries information?

- [Potential traders](development/exacttrade.csv) mattered more than the killer's own turn. At +32 ticks, keeping current geometry but rewinding helper orientation cost .01336 in five-way trade Brier on maps. Rewinding the killer's orientation cost .00192. This separate forecast requires the killer and at least one potential trader still alive. Other players may already be dead.
- [On intact teams with unchanged HP](development/exactescape.csv), updating both sides' geometry over activity alone improved binary trade Brier from .07584 to .06471 on maps and .06130 to .05351 in additional series. Rewinding just the four opponents' aim cost .00352 and .00283 respectively. A player turning toward a blocked line could already be anticipating a peek.
- [For a distant CT](development/exactshift.csv), we tested the rotation timing discussed in [f0rest's CS:GO guide](https://dignitas.gg/articles/news/CSGO/14633/improve-your-rotations-a-csgo-guide-with-f0rest). With the opening result and prior movement included, seeing T positions and motion reduced Brier from .14750 to .13023 on 630 additional cases for a 120-unit route shift toward the fight-side site within two seconds. The fit here transfers from the entire core pool. Most strong signals involved players already moving. Hidden attacker pressure is spectator information.

Run exactgrid16.py after popfire16.py and gaplivecache16.py. Then run exactfield16.py, exactrole16.py, exactvalue16.py, exactchain16.py and exactflat16.py in order. The separate analyses are exacttrade16.py, exactescape16.py and exactshift16.py. The role and value fits share training data across four observation times within training series. No validation or independent confirmation data entered these fits.

## Where are the other players when the opener falls?

**Check which site the attackers can reach in strength, then check defender coverage at that same site.** At half a second after the opener, the fight can draw attention away from a lightly covered route. [HLTV's discussion of anchors and rotations](https://www.hltv.org/news/38480/how-to-watch-counter-strike) motivated the test. All estimates below concern an intact 5v4 at that moment.

[The simplest useful estimate](development/exactspace.csv) weights each living player by exp(−route distance / 1,200) for each site, using straight distance when the route lookup fails. Pick the site with greater total T weight. Subtract CT weight there, orient the result toward the opener's side and weight it more when round time runs low. The preplant multiplier is exp(−estimated seconds left / 30). It switches off after plant. This uses no future plant information.

| Opening-side win Brier | Held maps and teams | Held teams | Additional series |
| --- | ---: | ---: | ---: |
| Five-second lead model | .19491 | .19440 | .18237 |
| Add the simple site estimate | .19263 | .19224 | .17945 |
| Gain | .00228 | .00217 | .00292 |
| Paired series 95% interval | .00008–.00465 | .00005–.00444 | .00117–.00484 |

Swapping the sites for CT coverage cost .00259, .00248 and .00250. Looking only at the site nearer the opening CT cost .00104, .00110 and .00173. The evidence favors matching attacker presence to defender coverage. Adding health, equipment and projected movement to each route weight gave no reliable improvement. The simple estimate was selected after trying several variants. The intervals omit that search.

### A common test across both development pools

Earlier results used different training pools. We [retrained for each series](development/exactbridge.csv) on other development games excluding both teams, the event and, in the strictest comparison, the evaluated map. Each eligible round contributed once to the score. In this comparison the opening-side model includes health, equipment, side, plant state and clock. The site variant projects one second of route progress and weights nearby players by HP and equipment. The sequence forecasts the next kill role, then the five-second change in margin.

| [Common map exclusion](development/exactmix.csv) | Core · 657 | Additional · 916 | All · 1,573 |
| --- | ---: | ---: | ---: |
| Opening state | .19370 | .18379 | .18793 |
| State and site pressure | .19125 | .17997 | .18468 |
| State and sequence | .19342 | .18041 | .18584 |
| State, sequence and site pressure | .19138 | .17712 | .18308 |

[The combined gain of .00485](development/exactdesk.csv) over opening state was positive on 50/61 series, 22/27 events and 7/8 maps. Resampling whole events gives a 95% interval of .00227 to .00709. Omitting any one event leaves at least .00400. Giving each event equal weight gives .00367. Against the stronger site-only comparison the incremental gain was .00161 with an event interval of −.00042 to .00336. The sequence contribution remains uncertain in core series. These numbers apply only to this early 5v4 comparison. Keep the existing full-round benchmark. Validation and independent confirmation remain closed.

### Why the win gain differed

[The original team split audit](development/exactgap.csv) found a concentration in 72 CT openers whose estimated win probability fell at least five points after adding the sequence. Their margin shrank in 15/28 core cases and 25/44 additional cases. CT nevertheless won 10 of the 15 versus 7 of the 25. These are retrospective subsets. The overall gap interval includes zero after accounting for the 18 audited contrasts. Changing the training pool alone did not erase the difference.

[Giving the possible next shooter credit for health and equipment](development/exactduel.csv) improved five-second margin Brier by .00099 on maps and .00035 in additional series. The core gain concentrated in windows with new damage. [Using a training-only state evaluator at five seconds](development/exactreturn.csv) as a softer target produced uncertain win gains. The direct site estimate remains the useful comparison for future sequence work.

Run exactchain16.py again to save the local win arrays, then exactgap16.py, exactduel16.py, exactspace16.py, exactbridge16.py, exactreturn16.py, exactmix16.py and exactdesk16.py. The [opening desk](REPLAY_COACH.md#opening-review-desk) uses the common event, team and map exclusion above.

## How far does the defense lean toward the attack?

The opening study suggested counting players near the site with the most T pressure. In the full replay test, pressure at the quieter site also predicted the outcome, with the opposite sign. This prompted a second comparison. **How much more heavily does each side favor one site over the other?**

At cutoff, [each surviving player](development/pressgrid.csv) contributes exp(−route distance / 1,200) to each site. Choose the site with more T weight as the focus. For each side take the difference between focus and other site. Subtract the CT difference from the T difference and multiply by exp(−seconds remaining / 30). A positive score can arise when CTs are still covering the other site. This is a spectator estimate. The calculation uses no future plant or inferred destination.

### Full development benchmark

[Matched logistic refits](development/presswin.csv) use economy, roster, geometry, activity, freeze purchases, route control and clock interactions. Apply half the held log-odds difference with and without the feature to the frozen candidate. Keep all 1,692 postplant probabilities and exact endpoints fixed. All 12,396 windows retain their original series, round and window weights.

| T win Brier, lower is better | Held teams | Held teams and map |
| --- | ---: | ---: |
| Retained | .150678 | .152406 |
| Previous development candidate | .148225 | .149956 |
| Add focus site only | .147753 | .149361 |
| Add difference between sites | .147362 | .149007 |
| Reverse the defensive assignment | .148198 | .149909 |
| Downweight ambiguous T focus | .147301 | .148946 |

The difference between sites improved 12/16 series and 6/8 maps in each split. The gain over the previous candidate was .000864 [.000306, .001464] and .000949 [.000396, .001545] in paired series resampling. Removing the two most favorable series still left .000564 and .000638. The extra benefit of softening ambiguous choices is small. Ten-bin calibration error worsened from .01087 to .01261 on teams and stayed near .01525 on maps. Keep the incumbent.

[The audit](development/pressaudit.csv) separates the 2,473 preplant windows at 70 seconds or later. They carried 16.2% of total benchmark weight but contributed over half the map gain. The map gain there was .00318, versus .00135 with all ten alive at any clock. When both sides had at most three survivors the estimate reversed to −.00058 with a wide interval. These slices overlap.

The two splits reuse rounds. An exhaustive series sign flip across 21 variants and both splits gave two-sided adjusted tail fractions .115 on teams and .067 on maps for the difference between sites. This assumes symmetric series effects and does not account for earlier searches or shared training. Treat the result as exploratory. Validation and independent confirmation remain closed.

### Common refit and tactical controls

[Holding out the event, both teams and the map together](development/pressmatch.csv), the direct model scored .17270 before adding pressure, .17086 with one site and .17060 with both across 24,968 preplant samples. Each series and each round within it had equal weight. The two-site gain over state was .00210 [.00113, .00317] by event, positive on 22/27 events and 8/8 maps. The gain over one site was uncertain at .00026 [−.00019, .00076]. Two seconds of movement and a lagged CT adjustment to T progress failed to improve the result. A static imbalance alone cannot identify a rotation or its cause.

- [Mover controls](development/pressmove.csv) supported matching CT coverage to attacker locations. Projecting individual progress and conditioning on recent cue estimates failed to transfer consistently.
- [Threats near the site](development/presscover.csv) improved a simpler direct forecast from .15490 to .14887 in 1,575 windows with potential opposing sight after smoke, flash and viewing checks. The separate contribution of allied cover was uncertain. Adding this update to the full candidate with focus pressure gained only .000023 on maps.
- [Forecasting site and plant timing](development/pressplant.csv) gave 20-second plant Brier .06828 with carrier features, .06083 with formation and .05886 with both on held maps. Integrating seven predicted branches into T win odds worsened .17931 to .18041 against a matching direct fit. Use the tactical forecast for review.

After radargrid16.py and the existing benchmark, run pressgrid16.py, presswin16.py, pressmatch16.py, pressmove16.py, presscover16.py, pressplant16.py, pressaudit16.py and pressdesk16.py. [Open the review guide](REPLAY_COACH.md#two-site-review).

## Can the C4 still reach a site?

[The travel estimate](development/leanclock.csv) uses the shorter of two directed routes from the carrier. For an unresolved drop, include the distance from the nearest living T to the release position, then travel from there. The release position can differ materially from where the bomb lands. Allow 3.2 seconds for planting and assume 220 units per second. The clock model abstains from estimating travel for 198 samples without a recorded post-freeze origin.

### Round forecasts

[The site choice model](development/leanforce.csv) softens the two-site pressure difference when T presence is similar and tilts the choice toward the shorter C4 route. It adds estimated time pressure, route length and the relative distances of both teams to a drop. One variant learns a separate pressure slope with at most three survivors per side. A second weights each player's contribution by health, equipment and readiness. Average the two held log-odds changes equally.

| [Full benchmark](development/leanscale.csv) · 12,396 windows | Teams | Teams and map |
| --- | ---: | ---: |
| Before site pressure | .148225 | .149956 |
| Smoothed site pressure | .147301 | .148946 |
| Travel and pressure, half update | .147041 | .148626 |
| Travel and pressure, three-quarter update | .146883 | .148446 |

The half update improved 13/16 series and all eight maps in each split against the pre-pressure candidate. Gain on maps was .00133 [.00071, .00200] and on teams .00118 [.00054, .00187]. The three-quarter update scored better on average but improved only 11 series in each split. It was selected after inspecting scales. Joint series sign flips over 84 comparisons gave adjusted tail fractions .030 maps and .063 teams for that setting. They omit prior searches, training dependence and event correlations. Keep the half step as a development comparison. Validation and independent confirmation remain closed.

[Direct event, team and map refits](development/leanfield.csv) provide a more cautious reading. Across 24,968 preplant samples, site choice scored .17031 versus .17270 before site pressure, a gain of .00239 [.00157, .00329] by event. The gain against smoothed pressure alone was .00010 [−.00015, .00040], only .000005 in the additional pool. Simulating defenders moving while C4 travels made performance worse. The incremental value of the C4 details remains uncertain.

### Which movements can we predict?

- [Recovery](development/leanbomb.csv) covers all 5,199 snapshots without a carrier, including 198 with drops before freeze end. Five-second pickup Brier improved from .16730 to .11769 on maps and .16019 to .11132 in additional series versus formation and recency. Predicting the future collector's location helped over using the release origin. Among actual pickups the model identified 419/504 and 552/671 collectors, compared with 395 and 506 by nearest teammate. Win scores worsened.
- [Defender movement](development/leanreply.csv) covers 106,677 CT forecasts. Assigning cue estimates to individual players helped over team totals. After accounting for nearby T movement, the held-map gain was only .000034 [−.000092, .000178]. Gunfire position was more consistent than estimated step range. Actual five-second responses added no reliable win signal over updated site pressure.
- [Blocked sightlines](development/leanexit.csv) gave 592 damaging contacts within three seconds across 14,769 living CT-to-T pairs in small preplant situations. Assigning activity to the correct teammates improved damage Brier by .000412 [.000165, .000721]. Sound cues alone beyond movement and readiness were uncertain. Projecting CT aim along possible routes hurt round forecasts.

Run leanclock16.py, leanforce16.py, leanfield16.py, leanscale16.py, leanbomb16.py, leanreply16.py, leanexit16.py, leanwarn16.py and leandesk16.py after the prior development caches. [Review the exceptions](REPLAY_COACH.md#c4-clock-warnings).

## Which side is moving toward the site?

Choose a site from current T presence and C4 travel. For each live player, find a [local waypoint](development/commitpath.csv) up to 550 units along a shortest route there and toward the other site. Compare movement and facing with those bearings. At five seconds, [score a surviving advance](development/commitgrid.csv) if the player traveled at least 300 units, gained 300 toward the target and gained 350 more there than toward the alternative. Exclude probable navigation jumps. Early round endings, deaths and missing endpoints count as no observed advance. There were 130 missing samples before recorded round end. Excluding those left the main result similar.

### Four possible group outcomes

A T group requires two advancing attackers. A CT approach requires one advancing defender. Forecast neither, T only, CT only or both. [All 24,968 preplant windows](development/commitstrict.csv) enter the main comparison. Training excludes the evaluated series' teams, tournament and map. Each series and each round within a series gets equal weight. These four-class Brier scores sum the squared errors across four probabilities. Round-win Brier uses a different scale.

| Inputs | Group Brier |
| --- | ---: |
| State and proximity | .57032 |
| Add recent route progress and movement speed | .50097 |
| Add velocity along the local route | .49007 |
| Add current facing along that route | .48255 |
| Add recent activity and cue estimates | .48099 |

**Facing added information beyond velocity.** The gain of .00751 had a 95% event interval of .00648 to .00856 and was positive on 27/27 events and 8/8 maps. Assigning another living teammate's facing cost .00458 [.00375, .00550]. One-second-old facing cost .00241 [.00174, .00300]. The additional cue gain of .00156 [−.00116, .00340] remained uncertain overall. Among slower teams averaging under 95 units per player over the preceding second, it was .00260 [.00114, .00386]. This subset is exploratory.

[Combining individual movement probabilities](development/commitwave.csv) under independence underestimated the T group rate and overestimated CT movement in core games. [Direct group forecasts](development/commitjoint.csv) improved joint Brier over that calculation by .00644 on held maps, but only .00205 with an interval crossing zero in additional series. Conditioning CT movement on the T group in training added little over two separate group forecasts. The labels describe the same five seconds, so they cannot establish which side reacted first.

### Translation to round wins

[Integrating all four movement outcomes and three manpower changes](development/commitvalue.csv) scored .17482 against .17469 for a direct model with the same inputs on preplant held maps. On additional series the difference went the other way by .00006. Applying half that change in log odds to the frozen full benchmark worsened .14863 to .14877 on maps and .14704 to .14714 on teams. Keep the prior half-step blend. Validation and independent confirmation remain closed.

- [Gunfire](development/commitfire.csv) often coincided with movement already underway. On held maps only 15 calls for a new approach after a slow start still had slow movement at cutoff. Seven qualified. Nearby defenders and distant teammates also had different initial positions. Avoid attributing a pause to hearing a shot.
- [Hidden opponent pairs](development/commitpair.csv) had 5,983 firearm injuries between paired opponents across 445,914 pair opportunities, counted once per positive window. Current proximity plus recent steps performed about as well as testing step radius at emission. There was no clear timing advantage.
- [Previously observed descents](development/commitclock.csv) shortened the Nuke round 6 exception from 2,172 to 1,031 route units. A defender traversed the missing downward connection in round 5. At an assumed pace of 250, the revised rule issued 124 warnings with no plants and one T win. It caught 75 clock-end proxies at least ten seconds early against 52 when ranking by CT odds with matched inventory status, pool, time and coverage. The correction was developed after seeing the exceptions and has limited evidence beyond them.

Run commitgrid16.py, commitpath16.py, commitwave16.py, commitjoint16.py, commitstrict16.py, commitvalue16.py and commitcall16.py after the earlier development studies. The companion scripts are commitfire16.py, commitpair16.py and commitclock16.py. [Review the group forecasts](REPLAY_COACH.md#five-second-approaches).

## Predicting a start from near rest

**The item change helps most with whether a player moves. Where they go remains much harder.** Score living players with at least 300 route units remaining to the cutoff site and under 60 units of travel over the last second. Require survival and at least 300 units of straight-line displacement at five seconds, counting absent endpoints as misses. The [two-stage model](development/stagelaunch.csv) multiplies that forecast by the probability of a qualifying site approach given movement. Both predictions use cutoff information only. Exclude the test event, teams and map on every refit. Score equal player observations over 61 development series. Intervals below resample whole events at fixed predictions.

| Sample | Observed displacement | Without equipment | With equipment | Brier gain and 95% interval |
|---|---:|---:|---:|---:|
| All eligible T | 7,941/33,451 | 24.0% | 23.9% | .00380 [.00329, .00453] |
| All eligible CT | 6,396/38,964 | 16.7% | 16.6% | .00134 [.00094, .00164] |
| CT newly holding knife | 241/437 | 23.0% | 47.4% | .10116 [.07672, .12416] |
| T utility count fell | 526/952 | 30.4% | 49.9% | .06175 [.05065, .07565] |

The last two rows are exploratory subsets. Inventory can fall after a drop. A knife switch compares two snapshots one second apart. Only 93 of the 241 moving defenders in the knife subset qualified for the selected site. Among all actual movers, the conditional destination gain was .00014 for T and .00009 for CT, both intervals spanning zero. Integrating movement barely changed site accuracy versus a direct fit with equipment.

- [Direct player approach](development/stagekit.csv) improved for CT when using their equipment instead of a living teammate's by .000229 [.000152, .000283] or their own one second earlier by .000204 [.000133, .000262]. T timing was inconclusive.
- [Joint approach](development/stagegroup.csv) improved from .480995 to .479325 on 24,968 preplants, gaining .00167 [.00044, .00266]. The CT component drove this. Neither assignment nor timing controls clearly separated on the joint score. On 2,201 clocks with nobody gaining over 62.5 units toward the site, the gain was −.00004.
- [Round wins](development/stagevalue.csv) worsened on the full half-step benchmark to .148837 on maps and .147095 on teams. Integrating the four movement possibilities gave .148858 and .147103. Retain the existing .148626 and .147041 blend. Validation and independent confirmation remain closed.

### Timing checks

[Flash inventory](development/stageflash.csv) gave a possible earlier cue. With another T losing a flash in the preceding second, 111/961 slow teammates approached within two seconds against 7.61% forecast on held teams. Additional series gave 164/1,690 against 7.41%. These are exploratory residuals. The overall predictive gain remained uncertain. Only 85 of 2,634 eligible five-on-five detonations preceded two qualifying slow teammates approaching. Naming the thrower did not reliably help.

[Linking smoke ownership to the pressured site](development/stagesmoke.csv) improved 20-second plant Brier from .063565 to .063251 [.000145, .000450 gain]. At a 60% threshold, first calls got 775/958 right against 778/953 without smoke. Round wins deteriorated. Smoke geometry cannot establish what anyone perceived.

[Prior-round traversals](development/stageroute.csv) cut implausibly long routes on 1,005 stable-carrier zone arrivals from 37 to 10, against 21 with reversed links. This diagnostic conditions on arrival. Reversed links scored better on the prospective all-player entry task. Keep the original graph for win forecasts.

After the commit studies and inventory caches, run stagekit16.py, stagelaunch16.py, stagecall16.py and stagemiss16.py in order. Run stagegroup16.py and stagevalue16.py for transfer. The companion scripts are stageflash16.py, stageroute16.py and stagesmoke16.py. Prime stagesmoke16.py with arguments 0 and 1 separately before scoring without arguments. [Review individual starts](REPLAY_COACH.md#first-steps).

## Which routes are available to each player?

**A map of plausible destinations improved the five-second forecast across both development pools.** At each cutoff we [enumerated directed routes](development/startatlas.csv) for all living players. For three distance bands we counted how many possible endpoints would qualify for an approach to the site under pressure. We then weighted the initial and final bearings by recent displacement and current yaw. The graph uses static map geometry. No future movement selects a route at prediction.

[Four-way Brier](development/startwave.csv) scores whether at least two Ts and at least one CT approach the same cutoff site, allowing either, both or neither. Each strict refit excludes the test tournament, both teams and map. Positive gain means lower loss. Intervals resample events with fitted predictions fixed.

| Inputs | Brier | Gain over preceding row |
|---|---:|---:|
| Prior movement and equipment model | .479325 | |
| Available endpoints | .473955 | .005370 |
| Also weight by velocity | .464618 | .009337 |
| Also weight by facing | .463671 | .000947 |

The total gain was .015653 [.010991, .019762] in 24,968 preplant snapshots, positive in 26/27 events and 7/8 maps. It was .007932 [.003901, .014588] in the 2,201 snapshots where nobody gained over 62.5 units toward that site in the prior second. The current player's heading beat a teammate's by .001350 and their own one second earlier by .001171.

### Does it generalize beyond the scoring rule?

The graph encodes much of the approach definition. [Among slow attackers who later moved 300 units](development/startlane.csv), conditional approach Brier improved from .169365 to .133175. Across every eligible slow attacker, multiplying by the separately forecast movement probability improved .055898 to .053007. Using nearby teammates' velocities improved this to .052710. One-second-old teammate velocities worked just as well. Formation appears informative, but reaction timing remains unclear.

The independent physical displacement check showed a much smaller difference. Among movers, mean horizontal endpoint error fell about 2.6 units for attackers and 6.3 for defenders. [Adding four seconds of movement history](development/startmove.csv) also helped. For T, integrating the probability of a two-second start into sustained movement improved .167835 to .167742 over a direct fit. There was no comparable CT gain.

### From starts to shared movement

- [Count a start](development/startgrid.csv) when a player who traveled under 60 units in the last second reaches 100 units from the current position within two seconds, sampled every half second while alive. Of 77,897 eligible player observations, 19,114 qualified. A missing successor counts as no observed start. The linked-only sensitivity gave similar results.
- [Camera changes](development/startfocus.csv) helped beyond equipment and recent movement. Among 1,945 CT observations with less than five degrees of yaw change followed by over 15 degrees in consecutive half seconds, 41.1% started. Estimates rose from 29.1% to 41.7%. Across all CT observations the gain over assigning a living teammate's turns was .000468 [.000267, .000705].
- [Named pairs](development/startpair.csv) within 700 units on T started together in 1,274 of 10,556 opportunities. Independent forecasts averaged 8.47% against 12.07% observed. Conditioning on each partner in training and integrating both orders gave 11.63% and gained .002963 [.001993, .004154]. It performed worse on distant T pairs. CT pairs did best with the simpler independent model among these comparisons.
- [Off-axis gunfire](development/startcue.csv) was associated with a one-second yaw change among slow Ts. In 183 matched comparisons with a newly firing versus a silent opponent, the difference in cosine alignment change was +.085 [series interval .004, .165]. The CT estimate was uncertain. The association weakened when restricting prior turns. Neither hearing nor intent is observed.
- [Testing lateral sightlines](development/startcover.csv) by moving the observer sideways against frozen opponents improved the new-sight forecast from .030298 to .029622 over 71,270 linked observations. First outgoing firearm damage improved .023979 to .023607 over all 72,415. Prior lateral motion explained part of the apparent choice of peek direction.

### Why the win benchmark stays fixed

[Integrating movement outcomes](development/startvalue.csv) gave full benchmark Brier .148546 on held maps and .146941 on held teams, gains of .000079 and .000100 whose series intervals both cross zero. Feeding raw route summaries directly into the win update hurt both. [The same-clock audit](development/startaudit.csv) isolates the transfer gap. Under identical strict exclusions the movement improvement was .01664 on core and .01530 on additional series. Win Brier improved by .000387 on core preplants and worsened by .000230 on additional preplants. Keep the earlier half-step blend. The next question is whether the movement opens a damaging angle or leaves someone exposed. Validation and independent confirmation remain closed.

After the stage studies run startgrid16.py, startfocus16.py, startpair16.py, startlane16.py, startatlas16.py, startmove16.py, startwave16.py, startvalue16.py, startaudit16.py and startcall16.py. The two companion scripts are startcue16.py and startcover16.py. [Review the pairs](REPLAY_COACH.md#paired-starts).

## Who will hit whom next?

**The first-hit model improved preplant round forecasts in both development pools.** The strongest tactical result was predicting whether a fight would happen at all. Correctly assigning the potential shooter and target helped as well. There is still limited evidence that the exact identities matter for round wins beyond the first damaging side.

### Forecasting all 50 directions

[Every preplant snapshot](development/edgeboard.csv) has up to 25 living opposing pairs, each with two possible first shooters. A separate outcome covers no opposing firearm damage in the next three seconds. There were 5,385 first hits among 24,968 snapshots, including 82 first ticks with multiple links. Split the unit score target across tied links. Each strict refit removes both test teams, the tournament and map. The comparisons below use equal snapshots and resample whole tournaments at fixed predictions.

1. [Will there be a hit?](development/edgehazard.csv) Starting with positions, aim, equipment and sampled visibility gave .10269 binary Brier. Projecting movement gave .09519. Recent activity and estimated cues brought it to .09454. Testing possible side steps of 64 and 144 units gave .09251. Splitting the hazard at one second hurt accuracy.
2. [Which pair?](development/edgepick.csv) Rank living pairs conditional on a hit. Projecting movement improved pair Brier from .53004 to .49948. Side steps improved it to .49260. On 3,160 damage clocks with no clear static line between any opponents, the extra gain was .00807 [.00576, .01040].
3. [Which direction?](development/edgeaim.csv) On the 5,303 untied first hits, given the correct pair, the model named the shooter 67.3% of the time. Correct equipment assignment beat using another living teammate's by .00674 Brier. Side-step information alone added little once the pair was specified.

[The full 51-outcome forecast](development/edgejoint.csv) improved from .26888 to .26548 with lateral tests. The gain was .00340 [.00270, .00417], positive on 54/61 series and 25/27 events. Holding pair ranking and direction at the motion baseline still captured most of the gain. Correct identities and direction contributed another .00062 [.00031, .00094]. The full model also beat longitudinal steps, a one-second-old lateral axis and permuting opportunity assignments among living opponents. When reduced to first side or no hit, it beat fitting direction from pooled team features by .00116 [.00050, .00172].

### The round forecast

[Average across all possible first hits](development/edgevalue.csv) using the shooter and recipient's cutoff HP, gear, C4 status and manpower. Only training sees which event occurred. Against the state and travel fit on strict preplants, win Brier fell from .169739 to .169314. The gain was .000414 on core series and .000429 on additional series. Compared with conditioning only on side using the same probabilities, the gain of .000139 had an event interval of −.000017 to .000279. Against a direct win fit with the pooled exposure features, the difference was also inconclusive.

[Full benchmark updates](development/edgeblend.csv) add half of each held log-odds change to the frozen benchmark, leaving terminal and postplant forecasts fixed. Movement refers to the five-second group approach model.

| Development comparison | Held maps | Held teams |
|---|---:|---:|
| Frozen benchmark | .148626 | .147041 |
| First damage | .148513 | .146974 |
| Movement | .148546 | .146941 |
| Both updates | .148432 | .146872 |

The combined gains were .000194 [.000024, .000377] on maps and .000168 [.000022, .000338] on teams under pointwise series resampling. A shared series sign check across the six benchmark comparisons gave adjusted probabilities .159 and .185. This check omits earlier searches. On strict additional preplants adding movement actually worsened the first-damage update by .000082. Keep the combined update as a research candidate. The frozen reference stays in place. Validation and independent confirmation remain closed.

### Limits and controls

- [Facing after an opponent fires](development/edgeturn.csv) improved five-outcome contact Brier by .00993 over earlier context on 13,601 listener observations. The measured half-second turn added only .00010 [−.00013, .00032] after accounting for both current headings. The demos establish a shot and body orientation. They cannot establish hearing.
- [Crossfire](development/edgecross.csv) was uncommon under a strict same-position, wide-angle definition. Single lateral exposure helped forecast incoming injury and first death. Requiring multiple angles added no reliable gain. A potential line can exist without a shot.
- [Projecting travel to a site](development/edgepath.csv) helped the preceding destination study but worsened incoming-damage forecasts over continued motion and short turns. Matching route agreement against a motion model trained for one-second lead produced 49 versus 40 early correct calls in 451 comparisons. Both event and series intervals included zero.

After the start studies run edgeboard16.py, edgepick16.py, edgehazard16.py, edgeaim16.py, edgejoint16.py, edgevalue16.py, edgeblend16.py and edgecall16.py. The companion scripts are edgeturn16.py, edgecross16.py and edgepath16.py. [Review a predicted fight](REPLAY_COACH.md#first-firearm-hit).

## Who survives the exchange?

**The model learns when a first hit leaves the shooter vulnerable.** For every preplant cutoff, model 50 possible directions of first firearm damage within three seconds. For each direction, predict the four possible survival outcomes two seconds after that hit. Average across these 200 possibilities and the no-hit outcome. The model sees only cutoff information at inference. Deaths can be from any cause. A round ending sooner stops observation. Every strict refit excludes both teams, the event and map. Intervals below resample whole events with fixed forecasts.

[The observed exchanges](development/costgrid.csv) cover 5,385 of 24,968 clocks with first firearm damage. Split ties across the first links. The shooter's team won 62.6% overall. These are descriptive rates conditioned on future events.

| Status two seconds after first damage | Share | Shooter's team won |
|---|---:|---:|
| Only the target died | 59.9% | 73.9% |
| Only the shooter died | 13.8% | 30.3% |
| Both survived | 16.7% | 56.8% |
| Both died | 9.6% | 48.5% |

### What teammates contribute

[Conditional survival Brier](development/costfate.csv) improved from .56518 with team state to .55071 with pair geometry and activity, .53254 with health and equipment, .52773 with nearby allies and .52427 with support against the specific opponent. [Support features](development/coststate.csv) describe potential lines, aim and readiness. Rotating which opponent each helper covered cost .00348 [.00175, .00530]. Most of this difference involved forecasting the shooter's death. The difference was uncertain on first hits more than a second away.

[Scoring before the first pair is known](development/costjoint.csv) reduced the effect. For predicting which team has the only survivor of that pair, or neither, the full model scored .20456 against .20488 with reassigned coverage. The improvement was .00031 [.00011, .00056]. This survives the uncertainty about who fights first, although the value is small.

[Picking a particular helper](development/costsupport.csv) remains harder. Given the actual first shooter and target, a helper's own aim improved the two-second return-damage forecast by .00124. In prospective first calls using a shared lateral opportunity, the model named 70 complete replies in 591 calls against 69 for the nearest ally. Just seven correct calls came at least one second before the injury. A possible line does not imply that the player saw a threat or intended to cover it.

### Severity and equipment

[Exact HP lost](development/costhurt.csv) averaged 41.9 against 52.7 reported raw damage. Overkill inflates the raw field. Among actual first hits, immediate lethal Brier fell from .17701 with target health and protection to .13533 with weapon details. Range, activity and current aim brought it to .13352. This is a conditional forecast. At a 50% threshold for a named lethal first hit, 53 of 94 first calls were right and only six were a second early.

[Separately modeling an instant kill](development/costweapon.csv) did little for the two-second survival forecast. Brier was .52435 against .52426 using the same detailed equipment directly. The longer horizon includes follow-up damage from other players.

### Round value

[Integrating both players' survival](development/costvalue.csv) gave .169077 strict preplant round-win Brier, improving on .169314 for the first hit alone by .000237 [.000053, .000429]. Most of the gain was in the additional series. Compared with the direct exposure fit at .169234, the interval on the gain ran from −.000399 to .000691. Accounting for whose HP, gear or C4 was lost moved .169077 to .169069, also uncertain.

On the complete benchmark, the survival update scored .148509 on held maps and .146988 on held teams, against .148513 and .146974 for first damage alone. Keep the earlier frozen reference. No validation or independent confirmation data entered these studies.

After the edge studies run costgrid16.py, coststate16.py, costfate16.py, costjoint16.py, costvalue16.py, costnamed16.py and costcall16.py. Run costhurt16.py before costweapon16.py. The companion studies are costsupport16.py and costlead16.py. [Review exchange outcomes](REPLAY_COACH.md#who-survives).

## When an exchange spreads beyond two players

### Looking forward after an opening kill

At half a second after a unique opening gun kill, [projecting movement](development/cascadesound.csv) helped identify which teammate would next deal or receive firearm damage against the killer by two seconds. The outcome set was four surviving teammates and no unique exchange. Across 1,573 eligible rounds, Brier fell from .23510 with current movement, two-way aim, wall and smoke indicators to .22760 with projected lines. The paired gain was .00750 [95% series interval .00111, .01395]. In the comparison without the extra wall and smoke controls, moving forward scored .22779, backward .23996 and borrowing a teammate's movement .23656. This measures the value of a possible future angle.

That test excludes rapid trades because all nine had to be alive at the forecast. Among 956 side-on observations matched to earlier intervals in other rounds, the estimated extra turn toward the killer was .038 in yaw cosine [−.001, .077]. An emitted shot or step need not have been heard. The data leave open the role of shared movement and communication.

Starting on the death tick instead, [a joint forecast](development/cascadehelp.csv) assigned probability to each of nine possible next casualties or none within three seconds. Brier fell from .54706 with normalized independent estimates to .53347 with joint training, gain .01359 [.00740, .01939] across 1,776 rounds. Transforming nine marginal death probabilities into competing constant rates scored .53612, close to the joint fit. Naming the top casualty barely changed. Lost sole cover added no reliable injury or next-death signal.

### Forecasting from the preplant clock

On 24,968 preplant clocks, start a two-second window at the first opposing firearm hit within three seconds. Clocks without such a hit score as no event. [Count a casualty outside the pair](development/cascadegrid.csv) from any cause including on that first tick. Split ties across first pairs. For each possible pair, distinguish a rival who can engage another player from a separate fight among the remaining players. A single fit estimates each side's chance of an additional casualty given the pair and both participants' survival. The two additional indicators are assumed conditionally independent when computing joint probabilities.

[Integrating over the first pair and its fate](development/cascadefit.csv) scored .03231 Brier for any outside casualty, against .03329 with pooled opportunities and .03323 after rotating the two duel identities within their living teams for the extra exposure features. The gain over rotation was .00092 [95% event interval .00065, .00124]. [Direct logistic and boosted tree fits](development/cascadedirect.csv) using overlapping fight geometry scored .03314 and .03321. These fits use different summaries, so the advantage cannot be assigned entirely to staging.

[Round-win transfer](development/cascadevalue.csv) was small and uncertain. Integrating 800 possible fight states plus no hit scored .169039 against .169077 for pair survival alone, gain .000038 [−.000032, .000109]. Against direct exposure the gain was .000195 [−.000366, .000723]. On the complete core benchmark the wider model slipped to .148535 on held maps and .146992 on held teams from .148509 and .146988. Keep the frozen model.

### Identifying two different fights

A distinct five-second test asks whether the first two opposing firearm kills involve four different players. [Joint exposure geometry](development/cascadepath.csv) reduced Brier from .03520 to .03386 across 1,083 positive clocks and 23,885 others. Requiring at least 650 units between the pair midpoints at cutoff gave .01907 to .01707, gain .00200 [.00151, .00236]. Separate binary fits can disagree about nested events. These numbers describe different endpoints and should not be combined as a probability tree.

When one side scored both kills it won 548/604 times with two shooters and 385/460 times with one. The gap after subtracting pre-fight win forecasts was 2.4 points [−0.8, 6.1]. Stronger starting positions may explain the observed difference.

[Ranking all 200 possible sets of two duels](development/cascadepick.csv) identified both pairs on 403/1,083 actual four-player events, versus 375 for projected geometry and 399 for the product of first-hit pair probabilities. The learned ranking lost to that last control on first alerts. See the [two-fight review](REPLAY_COACH.md#two-fights-in-five-seconds).

All tests used development data. Strict refits excluded both teams, tournament and map. Intervals hold fitted forecasts fixed and are exploratory after repeated testing. Run cascadegrid16.py, cascadefit16.py and cascadevalue16.py after the cost studies. Run cascadepath16.py before cascadedirect16.py, cascadepick16.py and cascadecall16.py. The opening-kill studies cascadehelp16.py and cascadesound16.py use the earlier exact-tick caches.

## Forecasting the first two gun kills

**The largest tactical gain came from predicting the side that gets a lone kill.** On 24,968 preplant clocks, the five-class T kill difference for the first two opposing firearm kills within five seconds scored .28827 versus .29380 with a [direct eleven-state softmax](development/volleydirect.csv). The gain was .00553 [95% event interval .00459, .00664]. It persisted on held teams, held maps and extra series. Both methods use cutoff geometry, with different representations. This outcome excludes later and non-firearm deaths.

[Averaging all six replacement orders](development/volleyshare.csv) attributed .00295 to who got the lone kill, .00140 to how two kills divided between sides and .00117 to the count. These are contributions to predictive accuracy. They do not measure causal effects.

The [labels](development/volleygrid.csv) include 18,582 clocks with no qualifying kill, 4,078 with one and 2,308 with at least two. Seven first ties share mass over possible orders. Three ties for the second spot use stable victim order with a separate sensitivity excluding ties.

- [First kill](development/volleyfirst.csv) forecasts combine occurrence, pair and direction. Given the pair, correctly assigned loadout and support scored .20274 against .20584 with reassignment.
- [Another kill](development/volleyfollow.csv) depends on which links remain after losing that player. Before the first kill is known, Brier fell from .05734 with pooled exposure to .05648.
- [Second shooter and target](development/volleyorder.csv) improved from .82693 reusing the first-kill ranking to .80589 with role and cross-pair geometry, given the first link and two kills. After [integrating all 2,051 possibilities](development/volleyjoint.csv), that advantage disappeared for kill difference. The reused ranking scored .28814 against .28827.
- [Round-win Brier](development/volleyvalue.csv) with named casualties was .169038 versus .169039 for the previous wider exchange model, gain interval [−.000242, .000218]. The complete benchmark scored .148525 on held maps and .146984 on held teams. Keep the frozen model.

[Modeling the time of the first death](development/volleypath.csv) also improved calibration. On the previous 895 calls above 50% for two kills, the mean estimate fell from 71.6% to 66.3% against 66.1% observed. Distant fights remain difficult to calibrate.

At the opening kill, [four possible movement directions](development/volleyrace.csv) reduced nine-player next-casualty Brier from .53265 to .52683. Only .00030 of that gain came from identifying the losing side, with uncertainty spanning zero. [Projecting current motion](development/volleyreact.csv) improved prediction of the first teammate exchanging damage with the killer from .31432 to .30325 across 1,776 openings. Demo cues cannot establish what a player heard.

Development only. Strict fits excluded both teams, event and map. Bootstrap intervals hold fitted predictions fixed. Run volleygrid16.py, volleyfirst16.py, volleyfollow16.py, volleyorder16.py, volleyjoint16.py, volleydirect16.py, volleyshare16.py and volleyvalue16.py after the cascade studies. Run volleypath16.py before volleycall16.py. The opening studies are volleyreact16.py and volleyrace16.py. [Review the alerts](REPLAY_COACH.md#two-kills-for-one-side).

## Who can fire, who connects and who survives?

**The strongest result is a better estimate of which side gets the first gun kill.** Keeping the probability of a kill and the ranking of all 25 pairs fixed, [changing only direction](development/reticledir.csv) reduced three-way Brier from .285257 to .284200 across all 24,968 development preplant clocks. The gain was .001057 [95% event interval .000618, .001399]. Held teams improved by .000771 and held maps by .000675, with the map interval crossing zero. The full shooter and victim distribution improved from .328373 to .327791. Given the actual pair, direction Brier fell from .20274 to .19964.

### Why the advantage changes

- [Third-party pressure](development/reticleteam.csv) helps even when the pair lacks estimated sight. Among 733 such pair observations with exactly one extra aligned, loaded threat on one player only, that player died 454 times. These observations condition on the eventual pair.
- [Projecting an opponent into a held angle](development/reticlepath.csv) improved direction over reversing the opponent's movement by .00054 [.00006, .00096]. Terrain, stance, smoke and aim are estimates from the cutoff.
- [Weapon timing](development/reticleraw.csv) distinguishes a loaded gun from one able to fire immediately. Across 157,370 loaded firearm observations, no recorded next discharge in three seconds preceded the estimated primary timer by more than one tick. A cleared timer alone says little about whether the player will fire.
- [Combining pressure and geometry](development/reticleboard.csv) scored .28468 for the side. Adding attack timers, recent shots, aim stability and recoil proxies brought it to .28420. The incremental gain was .00048 [.00007, .00080]. For kill direction given the actual pair, adding the mechanical features to the timing model gave no further gain.

[First damage within the pair](development/reticleevent.csv) agreed with the eventual killer 84.1% of the time on resolved hits. Firing first agreed only 67.7% of the time on resolved discharges. Two missing damage records used the gun death as the hit. A discharge can concern a different player. [Marginalizing both steps](development/reticlechain.csv) scored .19978 against .19964 predicting the killer directly.

[At half a second after an opening death](development/reticleturn.csv), projected movement improved helper exchange direction Brier by .00300 [.00069, .00553] across 274 exchanges. The improvement concentrated after earlier killer gunfire. The 65 step cases gave no clear gain. These exploratory subgroups cannot establish hearing or communication.

### Round forecast

[Reweighting all first-kill directions](development/reticlevalue.csv) moved strict win Brier from .169038 to .168977, gain .000062 [−.000088, .000231]. Pressure and geometry alone scored .168920. On the full core benchmark the new forecast scored .148506 on held maps and .146972 on held teams. Both gain intervals include zero. Keep the frozen model.

Run reticleraw16.py, reticleevent16.py, reticleteam16.py and reticlepath16.py after the volley studies. Then run reticleboard16.py, reticledir16.py, reticlechain16.py, reticlevalue16.py and reticlecall16.py. The separate opening analysis is reticleturn16.py. Strict fits held out both teams, event and map. Intervals condition on fitted forecasts and do not correct for repeated screening. Development only. [Review the calls](REPLAY_COACH.md#first-shot-or-first-kill).

## Who meets first, and how soon?

**Accounting for other opponents improved which fight the model expected, especially before anyone had a clear angle.** Across 24,968 development preplant pauses, [forecasting the first opposing gun kill within five seconds](development/triggerjoint.csv) improved shooter and victim Brier from .327791 to .322810. That score includes the possibility of no gun kill. Gain .004981 [95% event interval .004013, .005794], with similar gains on separate held map (.004800), team (.004923) and extra series (.005341) refits. The T, CT or no kill score fell from .284200 to .280092. Most of that change came from predicting whether a kill would occur.

### What changed the forecast

- [Competing fights](development/triggerteam.csv) measure which other opponents are close, aligned, ready or about to have an angle. The two sites serve as landmarks for route separation and progress. With status and route features, adding rival pressure improved conditional pair Brier by .004173 [series interval .002010, .006306]. The whole block took .588856 to .577488, versus .589181 with player assignments rotated. Among 5,056 eventual fights with no current estimated opponent sight, the gain was .014421. With estimated sight the gain was −.000235.
- [Motion through cover](development/triggerpath.csv) projects both players up to one second, holding weapon, smoke and aim fixed. With kill probability fixed, forward projection improved unconditional pair Brier by .000908 over reversed motion and .000988 over a simpler closing-distance model. Top pair accuracy on kill windows rose only from 54.71% to 54.99% over baseline.
- [Gunfire and footstep messages](development/triggercue.csv) gave stronger evidence about an existing fight than about how listeners reacted. Adding firing direction to cue flags gained .000137 [series interval .000005, .000274] on all clocks. Replacing it with a teammate's aim hurt. Using the shooter's orientation half a second earlier was inconclusive. Listener turns and movement after the cues added .000017 [−.000092, .000132] over cue flags. Demo messages cannot establish hearing, intent or communication.
- [The combined ranking](development/triggerrank.csv) scored .569492 against .588856 across 6,386 clocks with gun kills. Improvement held in 53 of 61 series and all eight maps. Over all pauses, including 18,582 without a kill, pair Brier fell from .302425 to .296216. Separate feature comparisons overlap and their gains cannot be added.

### When timing helps

[Four intervals](development/triggergrid.csv) cover ticks 1–31, 32–63, 64–159 and 160–320. All forecasts start from the same pause. [Predicting a kill within five seconds directly](development/triggertime.csv) scored .110040 against .110306 propagating survival through four windows. The [direction by delay](development/triggeraim.csv) diagnostic showed weaker performance at 2.5 to 5 seconds. Supplying the true window to the pair ranker would score .543677, but that information only exists after the play. With predicted time, conditional pair Brier was .569776.

Time still mattered for a narrower question. For a first kill **one to five seconds away**, keeping the same predicted probability of that window, changing the names and direction by delay improved full Brier by .000702 [.000443, .000881]. Combining all windows scored .323069 against .322810 for the pooled five-second forecast. [Review exact calls and misses](REPLAY_COACH.md#how-early-is-the-call).

### What failed to transfer

The prior model for the second kill and the value of casualties stayed fixed. Strict preplant round-win Brier moved from .168977 to .169052 with the pooled forecast, gain −.000076 [−.000144, .000009]. The timed forecast scored .169081. The direct round model scored .169234 and the earlier pressure and geometry variant .168920. Full core pooled scores were .148498 on held maps and .146967 on held teams. Keep the frozen round model. Next test whether time left to reply, site access and the survivor's ability to keep fighting alter the value of a first kill.

Development only. Strict fits excluded the event, map and both teams. Intervals resample events unless labeled by series, condition on fitted predictions and omit repeated selection uncertainty. These associations cannot establish what a different action would have caused. After the reticle studies run triggergrid16.py, triggerpath16.py, triggerteam16.py and triggercue16.py, then triggertime16.py, triggerrank16.py, triggeraim16.py, triggerjoint16.py and triggercall16.py.

## Who answers the first kill?

**The next two kills became easier to predict. Round odds improved slightly when we kept the earlier first-kill forecast.** The two tasks prefer different estimates of how soon a fight begins. On 24,968 development preplant pauses, [the round model](development/replyscale.csv) kept the earlier pressure and geometry forecast for the first kill, then used new estimates of follow-up fights and the impact of losses on small squads. Strict round-win Brier improved from .168920 to .168786. The gain was .000134 [95% event interval .000069, .000222], positive in 43 of 61 series, 23 of 27 events and seven of eight maps.

| Preplant refit | Earlier pressure model | Updated follow-up and payoff | Gain |
|---|---:|---:|---:|
| Strict | .168920 | .168786 | .000134 |
| Held maps | .171314 | .171141 | .000173 |
| Held teams | .169979 | .169797 | .000182 |
| Extra series | .166493 | .166347 | .000146 |

On the full core benchmark, the fixed half-logit update scored .148449 on held maps and .146910 on held teams. Both gain intervals against the earlier pressure model include zero. The gain over the direct preplant round forecast was also uncertain. Keep the frozen model.

### Mechanics and position

- [Who could answer?](development/replypath.csv) Remove the hypothetical first victim and check the remaining opponents' spacing and angles relative to the shooter and casualty. Given the first kill, trade, repeat or neither scored .279946 previously, .274300 with two distance measures and .272843 with projected paths. At all pauses, the extra benefit of projecting movement over distances and shared angle remained uncertain.
- [Will another kill fit in the window?](development/replyhazard.csv) Fit on the first kill's interval, predict all four intervals at the pause, then average with the forecast delay for each candidate. Given the first killer and victim, follow-up Brier improved from .170955 to .165348. Reversing motion scored .165976. Reassigning the shooter scored .165961 with an inconclusive gap. Giving the model the wrong order of interval weights scored .179873.
- [Who fights next?](development/replyorder.csv) Blend 40% of the log probability of a first kill, discounting immediate fights, into the second-kill ranking while retaining roles and crossfire features. Among 2,298 resolved double kills, Brier fell from .805890 to .796604 and exact second-kill picks rose from 746 to 761. Gains were clearest when the second fight involved two new players. Repeats remained difficult. Blend weights were explored on development.
- [Across all clocks](development/replymix.csv), the net kill difference through the first two gun kills scored .285157 against .294060 for a [direct eleven-way model](development/replydirect.csv) and .285997 for the same first forecast with the old follow-up. The latter gain was .000840 [.000492, .001206]. Held maps, teams and extra series gained .000813, .000756 and .001093 respectively.

### Why timing matters

[The observation window](development/replywindow.csv) explains much of the apparent urgency. If the first kill happened before half a second, another followed before the five-second deadline 53.0% of the time. For first kills at 2.5 to 5 seconds this fell to 20.8%. Give both groups one second after the first death, excluding late cases with less than a second left to observe, and the rates are 18.5% and 17.5%.

In [a separate two-second test](development/replyturn.csv) starting at 4,620 sampled firearm deaths with a surviving helper, we scored the first direct contest between killer and helper, allowing other fights in between. Naming the helper and direction or no contest improved from .274582 to .263409 [series gain .006199, .015701]. Most of the gain came from checking nearby firing lanes. Movement added .001745 [−.000693, .004052] over those checks. Changes in aim and movement aligned with gunfire, footsteps, possible sight or damage added no clear benefit. Restricting to one death per round also left the overall gain uncertain. Demo events and static geometry cannot establish hearing, sight or intent.

### From a fight to a round

At equal starting numbers the first killer's team won 75.2% of 1,571 single-kill windows, 90.0% of 200 repeats and 53.7% of 315 trades. The traded group's average pre-fight forecast was already 53.2%. These retrospective comparisons cannot measure what a different play would have caused.

[Allowing for squad size](development/replypayoff.csv) improved strict round Brier from .169027 to .168941 with the newer first forecast. Adding broader site and isolation features worsened it to .169311. Substituting the earlier pressure forecast yielded .168786. Feeding the realized first two kills to the value model would score .159250, a retrospective diagnostic only. Next test whether a site becomes uncontested, who retains a usable route to C4 and whether a surviving player can hold that space after the exchange.

Strict fits exclude the event, map and both teams. Intervals condition on fitted predictions and omit selection uncertainty. Development only. After the trigger studies run replywindow16.py, replydirect16.py, replypath16.py, replyturn16.py, replyorder16.py, replyhazard16.py, replymix16.py, replypayoff16.py, replyscale16.py and replycall16.py. [Review the calls](REPLAY_COACH.md#trade-or-repeat).

## Will the C4 get through?

**Forecasting which players might die improved the five-second C4 forecast across every refit.** On 24,968 development preplant pauses, [integrating 56 possible casualty sets](development/breachflow.csv) improved four-outcome Brier from .106539 to .101684. The gain was .004855 [95% event interval .004078, .005668], positive in 56 of 61 series and 26 of 27 events. There is less evidence that this helps predict the round.

[The four outcomes](development/breachgrid.csv) were a plant within five seconds (897), a live carrier near a site at five seconds with no nearby defender (1,219), a nearby carrier with at least one defender (1,024), or none of these (21,828). We used 600 route units for the carrier and 900 for defenders at that site. These bands describe position. A distant defender can still cover a crossing. The last class includes early endings without a plant and 108 missing endpoints. Excluding those missing samples gave a similar .004905 gain.

| C4 forecast | Strict Brier |
|---|---:|
| Clock, resources and C4 travel | .124055 |
| Add positions along both site routes | .110264 |
| Add movement | .107724 |
| Add direction of view | .107505 |
| Add coverage along possible routes | .106539 |
| Include team casualty counts, elimination and lost resources | .103131 |
| Include which players and positions are lost | .101684 |
| Rotate the lost positions among living teammates | .103006 |

[The route models](development/breachroute.csv) order the sites by current T presence and C4 travel. [The exchange model](development/breachfield.csv) compresses the first two opposing gun kills into no losses, ten single losses or 45 pairs of losses. At each pause, average over the probabilities of those sets. The gain over the direct route forecast was .004876 on held maps, .004827 on held teams and .005600 on extra series. It was largest with the carrier already near a site (.034914). With the carrier farther away or absent, the gain was .001888 and identifying the particular losses over counts alone was inconclusive. The C4 movement and deaths can happen in either order.

### What a defender can cover

- [Looking beyond the current corner](development/breachlane.csv) improved five-second attacker death Brier from .088031 to .086835 over current angles and collision-limited motion across 23,000 player and site observations. With no current sightline and an attacker moving toward the site, 74 of 231 died when a ready defender covered a projected waypoint, versus 296 of 2,235 without that coverage. The probes used up to 300 and 550 route units with smoke and flash estimates. A player can contribute to both routes. These selected cases cannot establish perception or the effect of taking a different path.
- [Changing which players are forecast to die](development/breachrisk.csv) while preserving the number of casualties on each side improved summed player Brier from .254204 to .253894. The extra C4 gain of .000043 had an event interval crossing zero.
- [After a CT fell near a site](development/breachturn.csv), remote defenders increased progress toward it by 20.6 units per second more than nearby teammates in 409 comparisons. Similar acceleration followed nonfatal hits. The movement does not isolate a response to the death.
- [After 881 carrier deaths](development/breachdrop.csv), a projected C4 pickup segment and defender sightlines improved five-second recovery Brier from .15031 to .13951 [series gain .00571, .01579]. Moving the teammates through the projection gave little advantage over holding them still. The win effect remained uncertain.

### Round odds

[The combined forecast](development/breachvalue.csv) scored .168443 against .168786 from the previous pressure model. Gain .000344 [series .000027, .000634] but [event −.000075, .000627]. Using independent casualty and C4 probabilities with the same marginals scored .168419. The win evidence does not require coupling those outcomes. On the full core benchmark, held maps moved from .148449 to .148435 and held teams from .146910 to .146912. Keep the frozen model.

Strict training excludes both teams, event and map. Resampling conditions on the exploratory fits and omits repeated selection uncertainty. Development only. After the reply studies run breachgrid16.py, breachlane16.py, breachturn16.py, breachdrop16.py, breachfield16.py, breachflow16.py, breachroute16.py, breachrisk16.py, breachvalue16.py and breachcall16.py. [Try the C4 review](REPLAY_COACH.md#will-the-carrier-get-through).

## Fifteen seconds to plant or finish

Across [24,968 preplant pauses](development/passagegrid.csv) in 1,811 development rounds, 2,691 led to a plant within 15 seconds. Of the remainder, 2,322 ended in CT wins, 416 in T wins and 19,539 continued. Plant takes precedence even if the round ends inside the window. In 974 of 1,219 cases with open access at five seconds, the C4 was planted by fifteen. With a nearby defender the count was 389 of 1,024. These are retrospective frequencies.

### What can we predict before the play?

[The staged forecast](development/passageflow.csv) enumerates 56 possible sets of up to two firearm casualties and four C4 states five seconds ahead. It then estimates the chance of a plant, a finish without a plant and the winner of that finish. Training uses observed intermediate states. At held pauses the forecast averages over all 224 possibilities, using the clock deadline and team elimination constraints. Rows marked diagnostic or known_labels reveal future states and are excluded from the comparisons.

| Four-outcome Brier, lower is better | Strict | Held maps | Held teams | Extra |
|---|---:|---:|---:|---:|
| Direct regression | .164331 | .171096 | .168126 | .161484 |
| Direct boosted trees | .164322 | .172545 | .166042 | .161703 |
| Staged | .159020 | .164558 | .162313 | .157183 |
| Equal mixture of trees and staged | .157548 | .164074 | .160254 | .154551 |

Strict refits exclude both teams, map and event. The staged gain over regression was positive in 53 of 61 series, 27 of 27 events and all eight maps. The 95% series interval was [.004350, .006267]. Plant Brier alone fell from .038212 to .036582. [The tree mixture](development/passagetree.csv) improved the tactical forecast again. Using the alternative attack distribution for the first death also helped (.158197). Breaking the dependence between casualty and C4 forecasts cost just .000055 with an event interval spanning zero.

### Does it help pick the winner?

[Round-win Brier](development/passagevalue.csv) improved from .168443 with the five-second model to .168000 with both horizons. Gain .000443 [series .000024, .000889] [event .000015, .000731]. Dropping the early state from the residual win model gave .168643. Using the tree mixture for that late-only variant scored .169000. The best tactical forecast does not automatically give the best round odds. Breaking the link between early and late branches while retaining their probabilities cost .000050 [series −.000103, .000203].

[Timing controls](development/passageaudit.csv) found a .000485 gain over five seconds alone with more than 15 seconds left. With unchanged survivors and carrier, adding the current adjustment beat reusing the previous adjustment by .000208 [series −.000036, .000448]. Evidence for precise reaction timing remains weak. The full core benchmark with a half log-odds update changed from .148435 to .148330 on held maps and .146912 to .146697 on held teams. The held-map interval includes zero. Resampling fixes exploratory predictions and excludes repeated model selection. Keep the frozen benchmark and both reserved sets closed.

### What the ten players add

- [Reinforcement race](development/passagerace.csv) improved 15-second plant Brier from .039465 to .038844 with static access. Adding movement and cue delays scored .038917. Cycling those inputs among teammates or removing cue delays had no clear cost. Using the race directly for wins made Brier worse.
- [Two defending angles](development/passagecross.csv) added only .000007 to plant prediction over existing route coverage. Among 1,716 hidden attacker opportunities with two defenders covering a common projected point, both damaged that attacker within five seconds just 39 times. The geometry estimates a possible crossfire.
- [Site changes](development/passageswitch.csv) were more useful over 30 seconds. Among live-carrier pauses with at least two CTs, dividing the same plant probability between sites using the new site model improved three-way Brier from .227604 to .225895 [series gain .001102, .002322] against the focus rule. Against a movement model the gain was .000174 [−.000142, .000481]. A separate 20% opposite-site alert caught 24 of 116 eligible positive rounds in 78 calls. Two planted at the original focus and 52 had no plant in time. Six correctly identified defender shifts on the hits were already underway. Intent and perception remain unknown.

After the breach studies run passagegrid16.py, passagerace16.py, passagecross16.py, passageswitch16.py, passageflow16.py, passagevalue16.py, passagetree16.py, passageaudit16.py and passagecall16.py. [Review the calls](REPLAY_COACH.md#plant-or-finish).

## Which players reach the plant?

[At the exact plant tick](development/anchorgrid.csv), the T side won 471 of 502 rounds with a numbers advantage, 156 of 228 at parity and 36 of 167 when outnumbered. Three earlier pauses per plant cover all 897 development plants. Of the 897 pauses 10–15 seconds before the plant, 648 had at least one death before or at planting. No held forecast sees the future plant time.

### Forecasting each player's survival

[Player-level models](development/anchorloss.csv) estimate losses for two possible futures. If the bomb is planted within 15 seconds, measure survival at the plant tick. If the round is still preplant at 15 seconds, measure it then. Score each conditional forecast on the matching cases. Five continuing pauses lacked a final sample. Keep all 24,968 pauses for round scoring, including rounds that end before a plant.

| Death Brier, strict refits | At plant | Still preplant |
|---|---:|---:|
| Roster and clock | .103925 | .095296 |
| Add location and motion | .081834 | .087625 |
| Add line of sight, aim and projected angles | .077371 | .083240 |
| Add recent step, shot, sight and damage signals | .077403 | .083112 |
| Reassign movement, angles and cues among live teammates | .080990 | .087192 |

Using the correct player improved the plant score by .003588 [95% series interval .002978, .004239] over reassignment. Held teams, held maps and extra series all improved. The separate cue gain was clear only for continuing preplant. There the gain over shifting just the cues among live teammates was .000087 [.000020, .000159]. Demo signals estimate opportunities to react. This does not identify what someone perceived.

[Retake and round odds](development/anchorvalue.csv) sum over predicted loss counts, assuming independent player deaths before requiring a survivor on either side. Conditional on a timely plant, CT-win Brier improved from .138018 to .135844 over direct regression [gain .000204, .004135]. Predicting both a timely plant and CT win across every pause gained only .000120 [−.000044, .000282]. Full preplant round Brier worsened from .168000 to .169115. Getting the individual risks right leaves open how often teammates die together.

### Using future states to teach the value model

[Within each training fold](development/anchorteach.csv), a second model estimates round odds from the future roster, health, equipment and objective position. It learns on two blocks of series and labels the third. Mixing those probabilities equally with the actual winner for unresolved cases scored .167232 against .168000 for the previous model [series gain −.000368, .001862]. A direct student with the same targets scored .168451.

[The gain reversed across pools](development/anchorshrink.csv). Strict preplant scores went from .167262 to .165900 on extra series and .170074 to .170977 on core. A smaller change gave .167368 overall, but still hurt core. Neither fourfold regularization nor reducing log odds by 10% replicated the overall improvement. Full core Brier worsened from .148330 to .149079 on held maps and .146697 to .147338 on held teams. Keep the previous model. Strict refits exclude both teams, event and map. Resampling treats fitted predictions as fixed and omits repeated selection uncertainty.

### Three tests after planting

- [Following a withdrawal](development/anchorpeel.csv) used an earlier shot or health loss, then an ally moving away while a defender stayed at roughly the same radius. Eight of 50 defenders followed within three seconds versus four of 150 matched controls with reuse. The behavior also appeared without recent combat. Nearest and farthest teammate controls gave similar scores.
- [A lateral peek](development/anchorangle.csv) improved five-second defuse-start Brier with attackers alive from .018238 to .017556 over range and clock controls. The series interval against static coverage crossed zero. In 100 actual starts without an initially clear attacker line, the defuser took firearm damage within two seconds in 6 of 20 with a projected lateral opening versus 8 of 80 without one. Damage can follow release.
- [First steps and shots](development/anchorcue.csv) yielded 138 correct pair warnings in 561 calls when targeting firearm damage 0.5–3 seconds later, versus 109 in 568 calls from the immediate model. The difference depended on the cutoffs. Of 423 false alarms, 75 named the right pair too late to give half a second of warning. Turning toward the emitter added no clear value after motion controls.

After the passage and fuse studies run anchorgrid16.py, anchorloss16.py, anchorvalue16.py, anchorteach16.py, anchorshrink16.py and anchorcall16.py. The three postplant checks are anchorpeel16.py, anchorangle16.py and anchorcue16.py. [Review the cases](REPLAY_COACH.md#will-anyone-try-to-defuse).

## Predicting which side will have the numbers

Across 24,963 scorable pauses the three-way Brier for a T lead, tie or CT lead improved from .343546 to .338505. The gain was positive in 55 of 61 series [95% series interval .003973, .006113]. Check survivors when the C4 is planted or at 15 seconds, whichever comes first. An earlier finish without a plant credits the winning side. Five missing rosters were excluded from this score. All 24,968 pauses count for round prediction.

### Why model the two teams together?

[After a quiet gun exchange](development/tandemgrid.csv) with no recorded opposing firearm deaths in five seconds, both teams went on to lose players in 11.34% of 15,965 continuing preplant cases. Multiplying the two observed loss rates gives just 4.64%. This gap includes variation in how dangerous the situation was. Among 897 plants within five seconds, 155 had more early firearm deaths on at least one side than deaths by plant time. The code allows those deaths to come after planting.

[The model](development/tandemflow.csv) first estimates five-second casualty sets and C4 access, then whether a plant or round end follows. For unresolved branches, estimate one side's additional losses and then the other's given the first count. Average the two orderings. This factorization does not assume which side fired first. [A direct fit](development/tandemdirect.csv) shares the endpoint probabilities and skips the early branches when estimating counts.

| Strict development model | Joint checkpoint Brier | Lead Brier |
|---|---:|---:|
| Independent player risks | .646695 | .365166 |
| Direct count fit | .617907 | .343546 |
| Separate sides with identical final marginals | .618308 | .348236 |
| Joint counts through the five-second branches | .610615 | .339581 |
| Joint counts with movement toward opponents | .609415 | .338505 |

[Joint scoring](development/tandemvalue.csv) distinguishes every feasible pair of casualty counts at plant or continued play and the two no-plant finishes. The joint model improved lead Brier over the direct fit by .00446 on held maps, .00432 on held teams and .00350 on extra series. [Closing speed](development/tandempace.csv) helped further under strict exclusions, though its incremental gain reversed on held maps. [Controls](development/tandemcontrol.csv) shifted velocities back one second or reassigned them among living teammates. Both lost ground to the current assignments. [The full improvement](development/tandemaudit.csv) over direct was .00813 after a recent shot or HP loss, .00365 without any of the six recent signals and .00522 at the first scorable round pauses.

### Limits for round prediction and player interpretation

- Strict winner Brier moved from .168000 to .167874 [series gain −.000347, .000601]. The full core benchmark worsened from .148330 to .148719 on held maps and .146697 to .146992 on held teams. Keep the previous model. [A separate audit](development/tandemshift.csv) traced most of the earlier teacher's core loss to four maps absent in the extra pool. Restricting teaching to plants or casualty transitions reduced the harm but still failed to improve the benchmark.
- [All-cause player death by 15 seconds](development/tandemcue.csv) improved from .097660 to .096861 when both players' movement toward each other was included. Once movement was modeled, adding in-radius step reports provided no reliable extra gain. The first pause alone showed no clear improvement.
- [Lateral movement at a defuse tap](development/tandempeek.csv) favored the open side in 10 of 21 hidden pairs with a single available direction. One moved the opposite way. **All six hits followed release of the defuse.** Timing does not support claiming those shots interrupted it. Twenty of 21 had a preceding CT step, leaving little leverage to isolate a hearing response.

Strict refits exclude both teams, map and event. Intervals resample series holding exploratory fits fixed. After the anchor studies run tandemgrid16.py, tandemflow16.py, tandemdirect16.py, tandemvalue16.py, tandempace16.py, tandemcontrol16.py and tandemaudit16.py. Separate checks are tandemcue16.py, tandempeek16.py and tandemshift16.py. Run tandemcall16.py for [the drill](REPLAY_COACH.md#breaking-a-tie-or-erasing-a-deficit).

## Which teammates are lost together?

### Separate the count from the names

[The roster alternatives](development/rostergrid.csv) enumerate the possible groups of teammates who could fall by the plant or the live 15-second checkpoint. Train a conditional model to choose among legal sets of the same size. [When given the number of casualties](development/rosterpick.csv) on 14,055 side observations with a loss, it picked the exact players 52.5% of the time versus 21.8% for a uniform draw. For two or more deaths it scored 49.3% versus 15.5%. This diagnostic supplies information unavailable during a real forecast.

[The prospective comparison](development/rosterjoint.csv) instead averages over every possible count and endpoint. Hold the count model fixed. For each team score the exact victim set at a plant or a continuing 15-second checkpoint, plus two no-plant round finishes. Average the two team Brier scores over 24,963 scorable pauses. Five missing rosters affect only tactical scoring.

| Allocation model | Endpoint and exact set | Individual loss at checkpoint |
|---|---:|---:|
| Uniform among live teammates | .511797 | .085578 |
| Earlier individual probabilities converted to subset odds | .503203 | .079767 |
| Location and resources | .505381 | .080783 |
| Add sight and aim | .502949 | .079532 |
| Add current movement and demo cues | .502669 | .079367 |
| Add interactions between possible victims | .502447 | .079371 |
| Also track early gun victims | .501995 | .079161 |

[Shared exposure and proximity](development/rostercheck.csv) improved the exact-set score by .000222 [95% series interval .000143, .000299] with essentially no change for individuals. [Tracking early victims](development/rosterpath.csv) further improved it by .000452 [.000319, .000587]. On paths where the C4 was already planted within five seconds a later gun death can occur after the checkpoint, so that death is never forced into the set. Holding count probabilities fixed, early victim tracking also helped on held maps, held teams and extra series. Shuffling early identities among living teammates worsened the strict exact-set score to .511633.

### Can better player forecasts improve round odds?

[The value model](development/rostervalue.csv) accounts for each potential victim's health, kit, weapon readiness, equipment, C4 and proximity relative to teammates. It keeps the joint team loss counts, then treats identities across sides as independent given those counts and endpoint. Strict preplant win Brier improved from .167874 with counts alone to .167809. The gain over the earlier .168000 model was .000191 [series −.000285, .000669]. Full core scores worsened from .148330 to .148719 on held maps and .146697 to .147003 on held teams. Keep the earlier model.

- [Nonfatal damage](development/rosterhurt.csv) was easier to predict by estimating survival and then injury among survivors. At plant the score moved from .075854 to .075240. [Applying those forecasts to the predicted roster](development/rosterhealth.csv) reduced individual remaining-HP mean squared error from 952.0 to 933.9 HP². Cycling wounds between teammates gave 944.5. Team totals barely distinguished correct from shuffled assignment. This score counts no remaining HP mass on a no-plant finish. Using mean wounds in the win calculation scored .167938, a small regression.
- [Gear recovery](development/rostergear.csv) tracked 5,500 preplant firearm deaths with survivors on both sides. A nearby opponent picked up the same gun family within three seconds in 210 cases. Accounting for the right players' inventories improved Brier from .038500 for distance to .037295. Rotating inventories gave .038593. Item identity remains unverified.
- [Teammate cover](development/rostercover.csv) after planting was hard to call early. Among 20,326 ordered opportunities only 160 featured firearm damage back to the same shooter. Current aim helped over movement alone, but the more detailed sight model added little to heading. Just four of the top 100 projected return-fire calls were correct a second or more before the injury.

Strict refits exclude both teams, map and event. Development intervals hold fitted predictions fixed and omit repeated model selection. After the tandem studies run rostergrid16.py, rosterpick16.py, rostercheck16.py, rosterpath16.py, rosterjoint16.py, rostervalue16.py, rosterhurt16.py and rosterhealth16.py. Separate checks are rostercover16.py and rostergear16.py. Run rostercall16.py for [the replay drill](REPLAY_COACH.md#which-teammates-are-at-risk).

## What happens after the first hit?

**The strongest signal was whether the same two players could still hit each other.** In [83 development demos](development/refugegrid.csv), we sampled all ten players around 14,942 preplant firearm injuries. Require at least a second after freeze, one shooter at that tick and a full second without opposing gun damage to that victim. Episodes can overlap. Both players were alive at the injury in 10,981 cases. Half a second later, 4,302 pairs remained alive in a live round and 3,754 also had a clear static ray immediately before impact.

### Who broke the line?

[Freeze one player at a time](development/refugeline.csv) at the last pre-hit pose. Cast rays from the shooter's eye to four victim points. By half a second 1,695 pairs had lost all four. Moving only the victim sufficed in 771 cases where moving only the shooter did not. The converse held in 577. Either movement sufficed in 280 and both were necessary in 67. Pose includes crouch. The test ignores facing direction, smokes and flashes. It establishes geometric sufficiency only.

- [Over the next two seconds](development/refugefight.csv) the shooter hit the victim again in 1,060/2,059 still-open cases (51.5%) versus 287/1,695 blocked (16.9%). Of those 287, 69 had a repeat hit before any sampled clear line, including 45 without a later sampled line at all. Sparse poses, penetration, death and imperfect map geometry limit this measure.
- [Refitting without the evaluated teams, event or map](development/refugemodel.csv), adding current ray counts and open flags to aim, movement, gear, health, clock and teammate context reduced repeat-hit Brier from .196716 to .182044. The improvement was .014672 [95% series interval .011792, .017765]. The gain held on core maps (.013260), core teams (.013017) and extra series (.017414). Return damage improved from .158833 to .148429. Adding the frozen poses, line history and straight-line projection gave no further reliable improvement.
- [Probing lateral steps](development/refugemargin.csv) from blocked poses, a 48-unit shift with an unobstructed waist path restored a ray for at least one player in 1,119 cases. Subsequent pair damage was more frequent there (27.8% vs 17.2%). Adding probes at 24, 48 and 96 units to the full model left damage Brier essentially unchanged (.152530 to .152632). This does not establish walkability.
- Victim-side round Brier worsened from .147885 to .148231 with current rays and .148820 with full geometry. Integrating four future damage combinations (neither, repeat, reply, both) reached .148715. These episode-weighted scores describe the surviving subset. Keep the existing round model.

### A teammate can be next without more total help

[The teammate study](development/refugeally.csv) requires a living teammate and a still-preplant round at the half-second pause. It uses an unsmoked ray in either direction at injury and compares loss of that line with keeping it. Over the next two seconds a teammate became the shooter's next opponent in 198/1,157 versus 105/1,146 cases (+7.95 percentage points [5.05, 10.82]). But counting **any** exchange with a teammate, including those following another hit between the original pair, reversed the difference to 21.6% versus 27.0% (−5.36 points [−8.58, −2.13]). Keeping the line meant the original pair much more often exchanged damage first.

On 3,531 candidate teammates after the line broke, adding sight, aim and recent exchanges improved Brier for naming the next opponent from .049201 to .040898. The wrong-shooter control scored .049746 and stale angles .042462. Of 45 calls at 50%, 32 named the next teammate and 26 also predicted which player would do damage. Just one got both right a second early. The injured side won 73/119 when the teammate hit first and 24/79 when the teammate took damage first. Those groups depend on what actually happened and already differed in predicted strength at the pause.

### Utility at injury and postplant gunfire

[Smoke age and changed flash reports](development/refugeflash.csv) improved half-second return-hit Brier at injury from .156295 to .154659 across 10,981 cases. This beat binary flags by .000929 [.000240, .001633]. The gain over 31-tick-old features was uncertain. In 790 matched settled-smoke cases victims returned damage less often (15.4% vs 33.2%) and more often survived through one second or round end (63.3% vs 51.5%). Round wins were similar (41.5% vs 42.5%). Across all cases the round score improved from .156475 to .155790 against a simple direct model. The core and extra intervals each included zero. Smoke holes and actual blinding remain unknown.

[Postplant gunfire and footstep reports](development/refugeaudio.csv) gave a separate timing check. Without bullet impacts, the near-miss proxy uses aim and no same-tick hit. Among 860 aligned candidates within 1,100 units, 87.7% already had a clear reverse line nine ticks earlier. For 239 comparable steps it was 36.0%. Eight ticks after a cue, updating the potential listener's aim and motion improved return-damage Brier from .160379 to .155265 on 2,303 eligible pairs through 1.5 seconds after the cue. Aim alone gave .155722. Reassigning listener features gave .160659. The improvement did not persist for replies at least half a second after the forecast. The demos cannot tell us whether sound triggered a reaction.

All intervals resample development series with predictions fixed. They omit model selection. Validation and independent confirmation stayed closed. With existing development caches, run refugegrid16.py, refugeline16.py, refugefight16.py, refugemodel16.py, refugemargin16.py and refugecall16.py in order. Run refugeally16.py and refugeflash16.py after the grid. The postplant check is refugeaudio16.py. See [the review exercise](REPLAY_COACH.md#the-second-hit).

## Two fights at once

**At the injury tick, forecasting losses in both fights improved round-win Brier from .149712 to .148218.** The [comparison](development/ripplejoint.csv) uses 10,981 fresh preplant injuries in 1,784 rounds from 83 development demos. Both participants were alive at the end of the injury tick. The gain was .001495 [95% series interval .000764, .002237], positive in 44 of 61 series, 22 of 27 events and seven of eight maps. These scores apply to this particular decision point. Keep the regular-clock round benchmark.

The direct model uses current [inventories and routes](development/ripplekit.csv), roster strength, current lines, aim, movement, utility and activity away from the injury. The new model forecasts [two sets of outcomes](development/ripplegrid.csv) from information available at that same pause.

1. Which members of the original pair will die within one second? Count all causes. The [four-outcome Brier](development/ripplepath.csv) was .504439, versus .547549 if the two deaths were treated as independent with the same marginal probabilities. This comparison uses the version before adding inventory to the casualty model.
2. Which team will suffer the first gun death within three seconds involving two players outside the original pair? Ties and no such death share a category. In a separate [binary casualty test](development/rippleaway.csv), adding aim, sight and utility to positions and recent activity reduced Brier from .149973 to .129020. Swapping headings among teammates yielded .140728. Where both other players had to be at least 700 units from both original participants, risk improved from .055596 with local inputs to .039518. The separate binary models can disagree about nested events. The round forecast uses normalized probabilities.

Learn how the 12 combinations relate to winning inside each training fold. At test time average the 12 win estimates using the product of the two predicted distributions. This assumes independence **between** fights given the measured state. The models allow dependence within the original pair. Using only the original pair yielded .149116, only the outside fight .148895. Reversing which side took the outside loss worsened the combination to .151369. Dropping extra inventory features from the pair forecast scored .148154, an uncertain difference.

| Refit or sensitivity | Direct | Both fights | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Core held maps | .153510 | .152366 | .001144 [.000128, .002179] |
| Core held teams | .152175 | .151206 | .000969 [−.000228, .002089] |
| Extra series | .145250 | .143334 | .001916 [.000799, .003105] |
| Strict, equal round weight | .150216 | .148907 | .001309 [.000494, .002104] |
| Strict, three-second windows without overlap | .153433 | .151975 | .001457 [.000569, .002319] |
| Strict, first qualifying injury only | .202620 | .201534 | .001086 [−.000250, .002372] |

[The audit](development/rippleaudit.csv) found the largest clear improvement in games within one living player at the pause, .002003 [.001018, .002992]. Early-round and first-only gains remain uncertain. Strict folds exclude both teams, tournament and map. Repeated incidents receive equal weight unless specified. Intervals resample series at fixed predictions and omit development selection. Death messages define the target. The roster check at one second disagreed with sampled health for seven player observations in ongoing rounds. Validation and independent confirmation remained closed.

### Which cues survived stronger controls?

- [Recent flash changes](development/rippleflash.csv) improved round Brier from .153649 to .153335 over the context and binary-flash control. The more detailed detonation model scored .154118. Event timing helps check which player had a fresh report. The demo cannot establish what appeared on the player's screen.
- [Personal activity](development/ripplesound.csv) helped identify the next shooter among 28,521 teammate opportunities with no gunfire in the prior half second through impact. With movement and lines to all opponents included, recent activity reduced next-second fire Brier from .063230 to .062876. Estimated sound exposure per listener brought only .000006 additional gain [−.000088, .000096]. The data do not support attributing teammate arrivals or wins to a heard footstep.

After the refuge studies run ripplegrid16.py, ripplekit16.py, ripplepath16.py, rippleaway16.py, ripplejoint16.py, rippleaudit16.py and ripplecall16.py. Separate cue tests are rippleflash16.py and ripplesound16.py. The [spectator exercise](REPLAY_COACH.md#two-fights-at-once) includes every qualifying call.

## Which of the ten players fall together?

**Learning which losses go together improved the forecast of the three-second change in team numbers in all 61 development series.** The model kept every player's individual risk fixed. Exact casualty lists improved in 60 series. Round-win forecasts still favored the earlier two-fight approach.

At the [10,981 injury pauses](development/weavegrid.csv) there were 84,665 living slots. In the next three seconds or through round end, 15,424 died, including 4,748 outside the initial pair. The model considers all 1,024 possible subsets of ten players, excluding slots already dead. Order and killer identity do not enter this target.

The [first version](development/weavefit.csv) fit each player's conditional odds of falling given the other losses in training. Symmetric terms include shared attackers, mutual aim, teammate spacing, exposure, and who took part in the original fight. At test time the model scores all possible lists from impact features alone. The exact-list Brier fell from .780654 to .759430 but individual Brier worsened from .094423 to .095351. Delaying headings by half a second or cycling them among teammates also hurt the independent forecast.

The [second version](development/weavebalance.csv) adjusted each player's intercept until the combined model reproduced the independent model's individual probabilities within 0.00000001. Below, Brier sums over mutually exclusive classes. The margin measures the difference between the teams' death counts.

| Development comparison | Independent | Linked with same risks | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Exact list, strict | .780654 | .761080 | .019574 [.017465, .021570] |
| Margin, strict | .704888 | .674502 | .030386 [.026815, .033844] |
| Margin, core held maps | .712581 | .677669 | .034912 [.030397, .039643] |
| Margin, core held teams | .711016 | .676460 | .034556 [.029818, .039614] |
| Margin, extra series | .699867 | .672840 | .027027 [.022266, .031895] |

The most likely list was exactly right 37.9% of the time versus 35.2% under independence. Cycling links among living teammates while again matching individual risks worsened exact-list Brier to .777383. This supports learning which players share a fight. It cannot tell us whether a teammate's decision caused another player to die.

### Where the improvement stops

- [Survivor health](development/weavehealth.csv) mattered for projecting HP. Estimating further damage lowered mean squared error from 621.0 to 586.5 HP² across all living slots, averaged within each pause. Subtracting damage messages disagreed with sampled HP in 3,295 cases. The study used exact health at three seconds or [the earlier round end](development/weaveend.csv). The alive indicators agreed with death events.
- [Integrating every possible roster](development/weavevalue.csv) scored .150413 on winning the round versus .150721 with independent deaths and .148218 with the two-fight forecast. Omitting projected wounds scored .150124. Keep the two-fight model at injury. The stronger [direct comparison](development/weavedirect.csv) with nonlinear interactions recovered 62% of its earlier advantage. The remaining gap of .000566 [−.000303, .001444] is uncertain. On first qualifying injuries alone the direct model was slightly ahead.
- [Linking both fights](development/weavelink.csv) at a common three-second horizon mainly helped predict whether another casualty occurred. With teammate coverage and fixed outcome probabilities for each fight, joint Brier improved from .686997 to .686491. Which side would suffer the outside loss remained difficult.
- [Teammate intervention](development/weavetrade.csv) was predictable from sight and aim. Brier for an ally killing the shooter within three seconds improved from .105499 to .099672. Of 1,554 such episodes the wounded player survived the window in only 484. An intervention can come after the original victim falls.

Strict folds exclude both teams, map and tournament. Repeated clocks may overlap. Series intervals condition on fitted predictions and omit model selection. Validation and independent confirmation remained closed. After the ripple studies run weavegrid16.py, weavefit16.py, weavebalance16.py, weaveend16.py, weavehealth16.py, weavedirect16.py, weavevalue16.py and weavecall16.py. Separate checks are weavelink16.py and weavetrade16.py. See [the three-second exercise](REPLAY_COACH.md#three-seconds-ten-players).

### What can the ten players tell us before the first injury?

At [29,258 regular pauses](development/strandgrid.csv) in 1,811 development rounds, 2,740 windows contain multiple deaths in the next five seconds. We enumerated all 1,024 possible sets of players lost, enforcing survival eligibility. [Pair interactions](development/strandfit.csv) include shared threats, projected movement, aim, smoke, flash and sound proxies. The strict refits exclude both teams, the event and map. Intervals below resample series with predictions fixed. All comparisons remain exploratory.

* With [each living player's probability fixed](development/strandbalance.csv), allowing losses to be dependent improves five-second net loss Brier from .324151 to .320175. The gain is .003976 [.003485, .004480], positive in 58 of 61 series. Gains persist under map and team refits (.004452 and .004431) and on the extra development series (.003539). Even at the 21,373 clocks without a sampled open static line, recent live-player shooting or tracked damage between living players, the score moves from .245743 to .243395. Rotating the pair endpoints gives .243985. These scores weight pauses equally.
* [Projecting up to two firearm deaths and modeling additional losses](development/strandcount.csv) before planting, with a continuation model after planting, improves the three-way direction score from .333841 to .319051. Direction merges the size of each advantage. These forecasts weight series equally, then rounds and pauses. [Round win Brier](development/strandvalue.csv) moves from .150919 for the direct model to .150230 for counts and .150170 when pricing which players fall. The latter gain over counts is only .000060 [−.000014, .000138]. Applying half the logit change to the existing candidate gives uncertain gains on both refits. Keep the existing benchmark.
* [Holding that count forecast fixed](development/strandmerge.csv) largely removes the advantage of adding pair links for the exact set of players lost (.351822 vs .351839). Rotating living teammate identities hurts (.378629). Knowing which player is vulnerable matters, but much of the benefit of the links comes from predicting how many will fall together.
* At 19,332 blocked preplant clocks, [step range and listener alignment](development/strandcue.csv) improve first firearm damage pair Brier at 1–3 seconds from .172542 to .172429 over relative motion. Older cues score .172561 and rotated listeners .172570. The gain in quiet conditions includes zero. [Matching cover to the specific rival](development/strandcover.csv) improves untraded loss Brier from .033214 to .033152. Of 1,488 trades, 295 occur beyond the five-second window, so follow the original killer for two seconds after death through round end. Neither association measures actual perception or the effect of changing a player's decision.

### When does a projected fight improve the round forecast?

The strongest lead is at pauses where a map ray connects two opponents. Using the same [expanded direct features](development/braidwin.csv), we integrated predicted losses over the next five seconds and priced each surviving roster. Across 29,258 development pauses the [round score](development/braidblend.csv) improved from .150623 to .149693, a gain of .000930 [95% series interval .000355, .001512]. At 3,795 pauses with an open static line the gain was .005363 [.003129, .007612]. In 21,373 quiet blocked cases it was .000103 [−.000439, .000643]. Weights are recomputed within each subset. A ray alone says nothing about where a player looked or what the smoke obscured.

We then [updated the frozen candidate](development/braidgate.csv) only at the 1,613 core pauses with an open ray. Add half the difference between the tactical and direct log odds, keeping all 12,396 pauses in the score and holding exact endpoints fixed.

| Development refit | Original Brier | Updated Brier | Gain and series interval | Series improved |
|---|---:|---:|---:|---:|
| Teams | .148225 | .148019 | .000207 [.000055, .000381] | 11/16 |
| Maps | .149956 | .149737 | .000219 [.000063, .000391] | 11/16 |

Updating every pause had a larger point gain on teams but wider intervals spanning zero on both splits. We selected the rule after inspecting development results. The two refits share rounds. These intervals resample fixed forecasts and omit search uncertainty. Keep the existing benchmark through further testing.

#### Where the information comes from

1. Start with the 2,051 ordered gun outcomes. Sum paths sharing a victim set. For each [additional loss count](development/braidtail.csv) restrict the linked model to final rosters containing those victims. With identical team counts, [assigning names this way](development/braidset.csv) improves exact loss set Brier from .343111 to .342324 across 24,968 preplant pauses. Cycling victims among living teammates scores .372295. Reusing first-shot ranks for the second scores .342379, a small uncertain difference.
2. [Changing the opening pair model](development/braidrate.csv) separates event accuracy from round value. The pooled opening forecast with timed follow-ups scores .338209 for exact losses versus .341682 with the pressure forecast. The latter wins on round prediction. Replacing only the chance of any gun death explains .002924 of the .003473 exact-set gap.
3. [Enumerating four C4 states for each roster](development/braidsite.csv) improves five-second objective Brier from .101684 with two gun victims to .101048 [.000287, .001007 gain] with all losses. This also changes the features and rules for a wipe. The round forecast failed to improve reliably over the previous C4 model.
4. [Projecting teammates' movement and sight](development/braidcover.csv) improved Brier for the opening shooter, victim and trade responder from .062142 to .061739, including no trade. Correct top choices on 831 trades moved from 292 to 297. [Early teammate movement](development/braidcue.csv) predicted a later approach even when nobody was inside the estimated step radius. This supports coordinated movement. Evidence of relayed sound remains weak.

After the strand and breach studies run braidtail16.py, braidset16.py, braidrate16.py, braidsite16.py, braidwin16.py, braidblend16.py, braidgate16.py and braidcall16.py. The cover and cue studies run separately. Strict folds exclude both teams, tournament and map. Validation and independent confirmation remain closed.

### Which duel changes the round forecast?

The model can assign a different round forecast to each of the 50 possible opening shooter and victim pairs and to no opposing gun kill within five seconds. For each case [average over the possible second kill and remaining ten-player rosters](development/focalprice.csv). Recombining those 51 estimates recovered the earlier tactical prediction to within .0000002. The conditional differences describe associations. They cannot establish what changing an action would have caused.

**The direction of the first fight matters.** In 3,239 preplant pauses with at least one static opposing line, round-win Brier was .166100 for the direct model, .163257 if either member of each projected duel was equally likely to win, and .160429 with the learned direction and follow-up. Reversing those chances scored .171089. Removing the second gun kill scored .162202. A [stronger direct comparison](development/focalwin.csv) with the same contact features on both sides still favored projecting rosters by .004971 [.003040, .006951] across 3,795 preplant and postplant pauses.

- Among the 2,263 preplant cases with an unambiguous first gun kill, [adding current facing angles](development/focalangle.csv) to equipment, motion and static geometry reduced direction Brier from .209851 to .189323. Using yaw and pitch from half a second earlier scored .201706 and using a teammate's angles .210317. This diagnostic supplies the pair being scored. The actual round forecast averages over all pairs. The smoke and flash comparison alone was inconclusive.
- [Swapping forecast components in every order](development/focalparts.csv) explains why the best first-kill predictor differs from the best round predictor. Across all 24,968 preplant clocks the pressure model lost .005212 on the opening shooter and victim, mostly from estimating whether anyone would fall. It gained .000184 on the round. Incidence accounted for .000089, pair selection .000028 and direction .000067. The decomposition shares the same held follow-up estimates.
- At a newly sampled opening, [other engagements](development/focalcue.csv) improved prediction of who would deal damage first from .18072 to .17897. When only one player had evidence of competing engagements, they dealt damage first in 444 of 1,142 decisive exchanges. The gain was uncertain using only the last sample. Earlier frames require the round to continue to a regular pause. Prior gunfire lost most of its value after accounting for other threats. Step evidence added little.

### Updating the full development candidate

[Apply half the change in log odds](development/focaltransfer.csv) between direct and tactical models at preplant pauses with an open static ray. Elsewhere before the plant, update only the estimated direction of the opening duel from the motion model to the richer support model. Keep the predicted pair, continuation and incidence fixed there. Preserve exact endpoints and all postplant odds.

| Refit | Prior | Combined | Brier gain and 95% series interval | Series improved | Ten-bin calibration error |
|---|---:|---:|---:|---:|---:|
| Teams | .148225 | .147979 | .000246 [.000115, .000383] | 11/16 | .010871 → .010856 |
| Maps | .149956 | .149666 | .000290 [.000141, .000446] | 13/16 | .015282 → .014737 |

[Seven of eight maps improved](development/focalaudit.csv) in each refit. Omitting the five most favorable rounds left gains of .000136 and .000176. The incremental gain over updating only open lines includes zero in both splits. The same 12,396 development pauses enter both refits with equal series, round and within-round weights. The intervals hold predictions fixed and omit the cost of choosing rules from prior results. Keep this as a research candidate. Both reserved sets remain closed.

After the braid studies run focalprice16.py, focalparts16.py, focalangle16.py, focaltransfer16.py and focalaudit16.py. Run focalcover16.py before focalcall16.py. Separate checks are focalcue16.py and focalwin16.py.

### Who fights whom when several engagements overlap?

[Each living player](development/prismboard.csv) gets a three-second forecast for their first opposing firearm damage exchange. Either player can deal the damage. At 24,968 preplant pauses there were 207,968 living slots and 14,390 personal exchanges counted by participant. In 13,631 of those cases at least two opponents were alive. The [opponent ranker](development/prismfit.csv) reduced conditional Brier from .393656 using geometry and motion to .327593 with current aim. It scored .346587 with half-second-old facing and .391724 with a teammate's facing. The 76.4% top-choice score with aim is conditional on a player having an exchange. On all player-pauses including no damage, the eleven-outcome Brier moved from .097310 to .096529. The activation and direction models already see aim in each comparison.

Two players form a pair when the same exchange is first for both. At each pause we [enumerated all 1,546 legal pairings](development/prismmatch.csv), including empty and partial assignments. In 851 cases two or more pairs formed. A player can occupy just one pair. Enforcing that restriction at inference improved exact pairing Brier from .281371 to .276722. Fitting with that restriction too reached **.269673**, a gain of .011699 [.009947, .013554] over independent predictions, positive in 59 of 61 series. Gains on map, team and extra refits were .011636, .011570 and .011781. Same-tick choices use stable pair order with a separate tie-free comparison.

- [Combining both players' forecasts](development/prismflow.csv) as rates of competing events helped individual prediction. The geometric mean gave .095449 and the arithmetic mean .095233 against .096521 separately. The geometric mean lost to the earlier direct model on the first exchange anywhere in the round (.268137 versus .265479).
- [Estimating which side hits first in each pair](development/prismbalance.csv) improved net first-hit Brier from .265985 with even chances to .260273. [Integrating those counts](development/prismpay.csv) improved preplant round-win Brier from .169739 to .169393 [.000164, .000526 gain]. The earlier opening kill model scored .168779. Blending the change into that model gained just .000032 [−.000055, .000120].
- [Gunfire and orientation](development/prismcue.csv) showed a specific association. Choose two off-axis opponents before only one fires. In 340 cases with both outside estimated team sight at four samples, no receiving player fire or damage in the two intervals and all four players surviving, the receiver turned toward the shooter 42 times versus 22 toward the silent opponent. The difference was 5.88 percentage points [0.97, 10.27]. In the corrected step comparison, turns favored the step source 260 to 187 across 5,273 opportunities, but just 42 to 40 among 716 with similar distance and angle. The replay cannot establish hearing.
- [Projecting crossfires one second ahead](development/prismcover.csv) produced many alerts where the target died before the forecast instant. Among 107 selected wide alerts, only three were wide exposures at one second and 31 had already died. Sampling requires a later regular pause. One repeated optimization emitted a line-search warning. Final gradients passed the numerical check and the aggregate reproduced exactly.
- [Overpass](development/prismwin.csv) accounted for the losing map in the prior combined update. Ten large changes on newly opened lines in nine rounds accounted for more than the net loss. Increasing the weight of persistent angles helped average scores but did not survive correction across 88 comparisons. Keep the frozen model.

Run prismboard16.py, prismfit16.py, prismmatch16.py, prismflow16.py, prismbalance16.py, prismpay16.py and prismcall16.py after the focal studies. Separate checks are prismwin16.py, prismcue16.py and prismcover16.py. All results are development only. Series intervals condition on fitted forecasts and repeated analysis.

### What do players face after a turn?

[Projecting forward motion and sideways sightlines](development/latticecue.csv) improved the two-second first-exchange forecast across 7,433 eligible actor samples. A previously off-axis opponent had fired. After half a second, the model predicted which of five opponents would deal or take the first damage, with a separate outcome for no unique exchange. Brier fell from .323123 with recent aim and sight to **.310069**, gain .013053 [.010423, .015646]. The gain held on first opportunities per round. The projections tested static rays at .25, .5 and 1s using past motion and hypothetical sideways moves. They cannot establish future visibility, hearing or intent.

In 618 turns toward a gunner still outside estimated mutual sight, 106 actors exchanged damage first with that gunner, 47 with the initially aligned opponent and 59 with another. The remaining 406 had no unique exchange. Joint Brier fell from .469601 to .437633. Among the 212 unique exchanges the identity gain was .068412 [.038410, .100910], while the direction gain was −.000176 [−.003777, .003261]. Movement helped identify the next threat. Knowing who would deal damage first remains difficult.

### Combining ten individual forecasts

Across 24,968 preplant pauses, [fitting the full likelihood](development/latticefit.csv) of the 1,546 possible mutual first-exchange assignments barely changed exact-set Brier (.269673 to .269644). Adding learned offsets for the number of concurrent pairs reached .268942. A 32-subset dynamic program computes the normalization and its derivatives, checked against enumeration.

[Maximum entropy matching](development/latticegate.csv) instead takes the two players’ competing damage rates for each pair and finds a distribution over legal assignments that preserves the pair probabilities. Largest absolute discrepancy across refits was below .000003. Exact-set Brier fell to **.258830**, gain .010112 [.008624, .011611] over the count model in 59 of 61 series. Gains were .009216 on maps, .009085 on teams and .010781 on extra. Replacing only the no-contact probability in the count model with the rate estimate already gained .007267. Using the direct activation forecast with entropy reached .257374 in a strict-only sensitivity check.

- [Net first hits](development/latticebalance.csv) improved from .260273 to .252529 [.006318, .009138 gain] at fixed conditional direction. [Round-win Brier](development/latticepay.csv) stayed close to the old assignment model (.169397 versus .169393). Blending into the opening-kill model gained .000037 [−.000038, .000114]. Keep the existing round benchmark.
- [Five-second deaths](development/latticekill.csv) showed the value of teammate coverage. Of 4,951 kills against the matched opponent, 865 killers also died to someone else within the window. Correct versus reassigned coverage improved the prospective 50-link score for that sequence by .000152 [.000036, .000264]. Ordering by first damage failed to beat a direct nine-state model for predicting the credited killer. These tests used the prior pairing model.
- [Third-party intervention](development/latticehelp.csv) followed 985 of 12,582 participant contacts within two seconds. In 550 cases the original counterpart had already died to that participant. Accounting for helpers engaged elsewhere improved probability estimates, but rescaling only the expected total interventions per pause did even better. Just 94 of 717 first named alerts at 10% identified all three people correctly, against 128 expected. Seven hits came at least one second before contact. Timing cannot establish intentional trades.

Run latticefit16.py (requires g++), latticegate16.py, latticebalance16.py, latticepay16.py, latticecall16.py and latticeaudit16.py after the prism series. Separate studies are latticecue16.py, latticekill16.py and latticehelp16.py. All comparisons are exploratory development results. Series intervals hold fits fixed and omit search uncertainty.

### Can we predict an exchange at least one second ahead?

The [timing model](development/apexclock.csv) separates imminent damage from first exchanges that leave one to three seconds of warning. Each of 207,968 living player observations has five possible opponents, two possible damage directions and two time intervals, plus no exchange. Both endpoints contribute rates. A pair has to beat every other exchange involving either participant to count as a mutual first. No future player or interval is chosen at prediction time.

Over 24,968 preplant pauses, summed Brier for the 25 pairs in two intervals fell from .204903 under constant rates to **.192012**, gain .012891 [.011603, .014190] in 60 of 61 series. Map, team and extra refits gained .012260, .012254 and .013172. Most improvement came from timing. Keeping the original pair probabilities and changing only the timing reduced Brier to .193457. A separate logistic timing fit scored .194018. For the one-to-three-second interval alone the full model went from .137021 to .131779. Ignoring time, the gain over prior rates was smaller at .002111 [.001468, .002731].

- [Projecting openings](development/apexray.csv) used 250 ms of previous motion and simulated stopping at static obstacles. In 4,279 blocked pair observations with a projected forward line, 722 had damage between the two players in under a second and 785 in one to three seconds. These counts include exchanges after other opponents got involved.
- [Individual forecasts](development/apexfit.csv) and the [competing rates](development/apexrace.csv) show why the comparison model matters. Forward and lateral projections together beat static, reversed and teammate motion. The timed pair score was .194479 versus .196486 reversed and .196839 reassigned. Removing the recent cue block cost .000714 [.000342, .001099]. Yet on untimed pairs the new projections alone lost to the prior model, .174056 versus .173164. Restoring its movement and aim interactions alongside the new rays yielded .171052. This combined fit followed inspection of the development results.
- [Footsteps](development/apexstep.csv) gave 19,171 eligible actor observations after the timestamp correction below. Among 1,090 turns toward a still-hidden step source, projecting lines lowered two-second first-exchange Brier from .375659 to .360609 [.005559, .024308 gain]. Reassigning velocity scored .364424, an uncertain difference. Explicit step and turn features scored .361058. In 193 cases with a projected line only to the stepper among the two candidates, that opponent was first 80 times and the previously aligned opponent twice. Historical sampling can favor longer rounds. A demo sound within reported radius and a turn cannot establish hearing.

### How much does a trade change round prediction?

[Tracking deaths among matched players](development/apexpay.csv) uses the prior entropy assignments and nine possible five-second states per pair. Average over assignments and outcomes, allowing both players to die. A continuation model handles the remaining players. The joint death count forecast improved on independent survival by .004541 [.003663, .005403]. Keeping dependence did not clearly help win prediction.

Round-win Brier reached .168924 versus .169739 direct and .169397 using first-hit counts. Refitting without follow-up deaths of killers scored .169061, giving a modest gain for including those deaths of .000137 [.000024, .000249]. The established opening-kill model still scored .168779. Adding half the change from direct to the terminal model reached .168655 with an uncertain gain of .000124 [−.000034, .000281]. Keep the benchmark. These associations cannot establish what an individual action caused.

Run apexray16.py, apexfit16.py, apexrace16.py, apexclock16.py and apexcall16.py after the lattice series. The independent studies are apexstep16.py, apexpay16.py and apexhelp16.py. All results use development data. Series intervals hold forecasts fixed and exclude uncertainty from repeated model searches.

### Combining contact timing, survival and trades for all ten players

[The joint forecast](development/pulseassign.csv) assigns opponents, first damage direction and an interval to every mutual first encounter at a preplant pause. Exact-outcome Brier improved from .292317 with constant rates to **.285390**, gain .006926 [.006096, .007734] in 60 of 61 series. The map, team and extra refits gained .006829, .006913 and .006979. Time and first damager are modeled jointly within each pair. The integration over legal matchings was cross-checked against enumeration.

[Who survives the engagement?](development/pulsekill.csv) For predicting the named killer as well as the engagement interval, summed Brier fell from .177101 to .170671. Giving earlier and later exchanges separate survival estimates added little over a common fit (.170710). The apparent difference in how often the killer also died was 5.94 percentage points when closing observation five seconds after the forecast. Giving both groups two seconds after contact reduced it to 1.07 points [−.94, 2.96]. Earlier starts had longer to accumulate deaths.

- [Unmatched players](development/pulserest.csv) accounted for 3,422 deaths in 195,386 observations. The [full survival model](development/pulsemask.csv) averages over possible assignments and accounts for these deaths too. It scores all 1,024 possible sets of deaths over five seconds. Brier improved from .358034 for individual direct fits to .347342, gain .010692 [.009468, .012075]. Breaking dependence while keeping each player's risk fixed scored .348869.
- [Round wins](development/pulsewin.csv) exposed the remaining bottleneck. Pricing matched casualties scored .168917 against .169739 direct, virtually level with the prior .168924. Pricing all ten through the existing continuation scored .169110 against .168681 for the established firearm and residual model. Substituting only the new casualty counts lost .000421 [.000156, .000683]. Replacing only identities lost .000006 with an interval spanning zero. Keep the benchmark and investigate loss counts.
- [Turning after lost or impaired sight](development/pulsecue.csv) favored the firing opponent 42 to 16 in 379 paired opportunities and the stepping opponent 47 to 33 in 837. After accounting for geometry and movement neither difference clearly exceeded the predicted margin. [Potential helpers](development/pulsehelp.csv) were assessed before the forecast, including turning, approach, speed and firing after a potential cue. Explicit reactions added no reliable trade prediction over general activity. Hearing and intent remain unknown.

Run pulseassign16.py, pulsekill16.py, pulserest16.py, pulsemask16.py, pulsewin16.py and pulsecall16.py after the apex series. Separate checks are pulsehelp16.py and pulsecue16.py. All results are exploratory development comparisons with fixed-forecast series intervals.

### Correction to historical footstep timing

Four historical analyses used a step interval ending 32 ticks too late. Nine position samples span eight half-second intervals. The bin ending at position sample k is k−1. The old indexing included steps during the turn under study or during the opening interval in the earlier angle comparison. This affected the step features in [opening angles](development/focalcue.csv), [paired turns](development/prismcue.csv), [stepper selection](development/apexstep.csv) and [impaired sight](development/pulsecue.csv). The tables and text above use the corrected reruns. Discard earlier step estimates for those four studies.

[Independent checks](development/crestclock.csv) matched raw step counts and latest recorded lags for 6,177 events across 2,652 historical endpoints on Nuke and Dust2. The shifted bin differed in count at 1,590 endpoints. The check covers all 256 integer lags algebraically. The main engagement forecasts use the pauses as cutoffs and do not read these four studies.

### Which team loses more players?

The five-second casualty forecast had a specific weakness. It often put too much probability on the wrong side losing more players. [Swapping five components in all 120 orders](development/crestcount.csv) attributed a .000522 round-win Brier loss [.000296, .000752] to direction at fixed unordered casualties. This exceeded the overall loss of .000421. On pauses with an open static line, the directional loss grew to .002225 [.001171, .003254]. The other four factors collectively helped. They predict whether anyone dies, whether several die, how many, and how uneven the casualties are. Identity values were held fixed throughout.

- [Refitting which side takes the larger loss](development/crestdir.csv) gave conditional Brier .212360 with material and position, .203523 with aim and projected paths, and .203935 with recent cues. The earlier firearm model scored .194557 among 5,524 unequal outcomes where the reverse assignment was possible. The prospective comparison across every pause retained the firearm model's unordered probabilities and integrated all directions. The new direct fit lost .000202 on round wins.
- [Taking total casualties from the engagement model](development/crestblend.csv) and keeping the firearm model's allocation across teams moved round-win Brier from .168681 to .168606. The .000075 gain [−.000040, .000186] remains uncertain. All three refit comparisons favored the same change, but the exact count score worsened from .369302 to .374034 under round and series weighting. Keep the existing round model.
- [Modeling the continuation after each possible gun kill](development/cresttail.csv) helped predict larger fights. An exploratory equal blend with the prior continuation improved Brier for three or more deaths from .022867 to .022621, gain .000246 [.000101, .000404]. This check gives every pause equal weight. The duration of the initial fight added little.
- [Supporting angles](development/cresthelp.csv) showed a measurable movement signal. Among 3,360 candidate links, projecting both players' last 125 ms of movement through map geometry improved the one-second clear-line Brier from .12609 to .12302 [.00161, .00458 gain] over entering the motion vectors alone. We found no reliable improvement in estimating round wins.

### What can the player's own replay tell us?

[Personal exposure forecasts](development/crestview.csv) use self state, map probes, sampled potential vision and an anonymous indicator of steps within the reported radius. The cue pools both teams. Opponent identity, coordinates, source direction and team assignment are excluded. Quiet pauses require no personal HP loss, firing or sampled enemy in view in the previous second. Across 196,265 such player observations, adding step exposure and its interaction with round time reduced two-second damage Brier from .018251 to .018172, gain .000079 [.000061, .000097]. Assigning another teammate's cue scored .018237. First quiet pauses still overpredicted.

In a separate retrospective comparison, restrict to teammates at the same pause with no friendly steps anywhere in the team. Across 2,540 team pauses with differing exposure, players inside a step radius took damage within two seconds 4.41% of the time against 1.37% for teammates outside. The gap was 3.04 percentage points [2.35, 3.77]. Position and role can explain this association. The friendly-step restriction is never passed to the player model.

Run crestcount16.py after pulsewin16.py, then crestdir16.py. Run cresttail16.py before crestblend16.py. Separate studies are cresthelp16.py and crestview16.py followed by crestcall16.py. All comparisons are exploratory development results. Series intervals condition on the fitted models and omit selection uncertainty.

### When teammate steps overlap

[Player-level forecasts](development/shoreview.csv) now compare anonymous step activity with local friendly step activity. For each of ten listeners, divide the preceding second into eight 125 ms intervals. Use the last recorded step from each source per half-second and collapse all nonself sources within their reported radius into binary indicators. An interval may contain several steps. The replay cannot recover overwritten sounds, masking, actual hearing or communication.

* In 821 matched groups, quiet teammates at the same pause had the same number of occupied intervals. Every active half-second contained friendly activity. Where some finer intervals lacked a friendly match, two-second firearm injury averaged **8.16% versus 3.25%**, a difference of 4.91 percentage points [2.83, 7.19]. Position and role can explain the association.
* Across 196,265 quiet player-pauses, adding team telemetry to the earlier personal model took Brier from .018172 to .017911. Adding finer matching reached **.017815**, gain .000096 [.000071, .000122]. [Map, team and additional refits](development/shorefold.csv) gained .000082, .000090 and .000094. Friendly intervals are a subset of all intervals. Separate counts already encode whether there is a mismatch. The strict gain against those counts was inconclusive. Explicit reactions did not help.
* [A quiet-only logistic fit](development/shorequiet.csv) brought the mean prediction closer to the observed 1.91% but scored .017888. Its fine matching gain reversed on map and team refits. Keep the linear model for offline review.

### Does naming the next responder help?

[Projecting each helper and shooter](development/shorehelp.csv) 375 ms after a fresh injury improved two-second first return damage Brier from .066938 to .064436 over 14,846 eligible pairs. The gain over current geometry, radial probes and observed reactions was .000630 [.000216, .001057]. Projected movement added no clear trade gain over that stronger control. In 1,296 isolated gunfire cases with sampled lines blocked, helpers turned toward the shooter relative to the wounded teammate by 3.72° [1.02°, 6.49°] beyond their prior trend. This is a spectator analysis.

[First damage across 13,200 pairs](development/shorerace.csv) supplied a training prior for the opening gun kill. With an open static line somewhere, shooter and victim Brier improved from .677713 to .675309 over the support model. The gain over a direct fit with the same mechanics was uncertain. [Propagating through trades and survival](development/shoreprice.csv) moved round-win Brier from .168681 to .168747. Keep the prior round forecast.

[Second kill roles](development/shoretail.csv) distinguish trades, repeat kills, disjoint kills by either team and no second gun kill in the modeled two-to-four casualty branches. Reusing the earlier ranking of individual follow-ups took all-pause role Brier from .082417 to .081752, gain .000666 [.000400, .000929]. The change helped on all three refits. It did not improve casualty direction over the earlier pooled continuation.

After the crest studies run shoreview16.py then shorefold16.py and shorecall16.py. Run shorerace16.py before shoreprice16.py and shorequiet16.py. Separate studies are shoretail16.py and shorehelp16.py. Development only. Series intervals hold forecasts fixed and omit model selection uncertainty.

### Which teammates will reach a site together?

**Allowing teammates to arrive or stay together helped forecast local numbers across all four refits.** Before each play, choose one site by current T proximity and C4 travel. Count each side's living players within 900 route units of that region five seconds later. Early endings and missing samples count as no recorded presence. The proximity rule cannot establish who controls a crossing.

* [Predicting each player](development/tidezone.csv) across 207,968 living slots improved Brier from .058733 for direct regression to .057552 using the earlier survival model, gain .001182 [.000996, .001363]. Holding survival fixed, replacing recent movement, heading and cues with earlier ones scored .059187. Reassigning cues alone among teammates actually scored slightly better. The evidence supports movement and shared activity more clearly than individual sound response.
* [Enumerating all 1,024 loss sets](development/tideroster.csv) and drawing each survivor's presence independently gave .554050 Brier for the exact pair of local counts versus .560476 using direct player probabilities. Rotating the local presence probabilities among live teammates while keeping casualty forecasts fixed scored .560554.
* [Sharing a random threshold within each team](development/tidepace.csv) on half the draws and keeping independent decisions on the other half scored **.546901**. Every player's probability stayed fixed. Gain .007148 [.005775, .008458], positive in 53 of 61 series. Map, team and extra refit gains were .009301, .009044 and .005287. Sharing on every draw hurt. Splitting teammates into two spatial groups beat shuffling their memberships by .001465, but using one group worked better. This dependence could reflect common game state or shared forecast errors.
* [Requiring a sampled endpoint for evaluation](development/tidecall.csv) retained a .005088 gain on 24,007 clocks. At the first eligible pause per round the gain reversed to −.002800 [−.008946, .003255]. The model needs a different early-round check.
* [Integrating 36 loss counts and 36 local counts](development/tidevalue.csv) with the 25% shared model improved round-win Brier from .169739 direct to .168698. The gain over casualty counts alone was uncertain at .000049 [−.000470, .000550]. The earlier C4 and 15-second forecast scored .168000. Keep that comparison in future tests.

### Trading near the objective

[Among 823 one-for-one windows](development/tidetail.csv), the opening killer's team won 5.97 percentage points less often when the opening killer fell next than when a different teammate fell. The existing player model expected a 9.18-point gap. Incorporating kill roles, site and carrier exposure prospectively gave just .000008 round Brier gain [−.000013, .000029]. Actual death coordinates were reserved for retrospective checks.

[Forecasting helper responses](development/tidehelp.csv) 375 ms after 8,463 injuries helped three-second casualty deficit Brier, .180203 to .179049. The added gain over forecasting casualty balance alone disappeared on first injuries per round. At a 25% trade threshold, 260 of 630 first calls succeeded against a mean forecast of 41.35%. We found no clear plant or round gain.

[Reparsing all 83 development demos](development/tideview.csv) restored 36,171 earlier step messages in the preceding second. Only 937 of 196,265 quiet observations changed their excess activity flag. Personal injury Brier was .017821 versus .017815 retaining the latest steps. Actual hearing remains unknown.

Run tidezone16.py, tideroster16.py, tidepace16.py, tidevalue16.py and tidecall16.py in order. Separate studies are tideview16.py, tidehelp16.py and tidetail16.py. All results are exploratory. Series intervals hold forecasts fixed and omit repeated model selection.

### Separate a missing replay sample from a tactical rotation

**The five-second forecast of both teams' local numbers improved in all 61 development series.** The 36-class Brier fell from .546901 to .520379 across 24,968 preplant pauses, gain .026523 [.024463, .028530]. Gains on map, team and extra refits were .025752, .027540 and .028279. Use this score for recorded numbers only. Both a genuinely empty region and an absent endpoint are coded zero on each side.

* [Player model](development/bayzone.csv) fits location given survival and a recorded endpoint. On 194,733 such player observations the old estimate scored .046900 and the new one .045444. Training the dependence between teammates gave average shared threshold weights of .579 on T and .197 on CT. These parameters can absorb common prediction errors.
* [Roster model](development/baymix.csv) allows no recorded presence on a projected wipe. At 110 seconds it also uses predicted planting to estimate the chance of another sample. These archive assumptions alone move .540831 to .520379. On the 24,007 pauses with known endpoints the earlier forecast scored .531682 and this model .523636, gain .008047 [.006664, .009372]. Removing the archive adjustment on that retrospective subset scored even better at .520163. A missing sample tells us little about a rotation.
* Keeping each player's chances fixed, independent arrivals scored .525849. Learning team dependence gained .005471 [.004525, .006374]. Swapping the sides' dependence parameters cost .007085. Adding tactical features to phase and formation gave only .000051 [−.000086, .000183]. Wrong-player and timing controls also tied for dependence. At the individual forecast stage, using other players' actions improved the eventual counts by .001654 and using fresh instead of stale context gained .000703.
* [Direct count regression](development/baydirect.csv) averaged two orderings of the teams, scoring .541679 overall. The [first eligible pause](development/baycall.csv) in 1,811 rounds favored the roster model .510682 to .526561, gain .015878 [.004853, .027000]. The narrower event of two or more Ts and no CT still favored direct regression through 50 seconds.

### Which risks travel together?

[Casualties](development/baytail.csv) clustered spatially. Given a death, a teammate within 500 units also died in the same five seconds 33.78% of the time, versus 9.98% farther away. The pressure model estimated 28.53% and 11.55%. Sharing risk across an entire team overpredicted joint deaths. A post-hoc blend sharing risk in nearby groups estimated 32.96% and 10.36% while preserving ten personal and 25 cross-team pair risks. Exact casualty count Brier gained .000943 [.000751, .001131]. Count, pair and roster log scores improved across refits. Top-pair alerts at 20% still hit only 359/973 versus 360/947 previously.

[Round and plant outcomes](development/bayflow.csv) average 36 loss counts, six local formations and four C4 states. The approximation treats C4 as independent given cutoff information and can place mass on inconsistent branches. Joint location and casualty forecasts gave round Brier .168492 versus .168499 multiplying their marginals, gain .000008 [−.000022, .000037]. The proximity blend improved this to .168475 and 15-second plant Brier to .036873. Both trailed the existing passage model at .168000 and .036582. Keep the previous win model.

[Footstep timing](development/bayview.csv) helped predict which quiet player would fire in the next second. On 196,265 observations, personal activity above friendly step counts in 125 ms bins improved Brier from .019500 with team totals to .019441, gain .000059 [.000037, .000081]. The improvement survived teammate substitution and a one-second shift. Two-second death Brier improved from .010403 to .010378. Joint firing with a teammate was inconclusive against lagged cues. We saw no reliable turn or braking gain after prior motion. A spectator check found an eight-point increase in net turning toward a step source across 125 matched pairs. Removing gunfire and teammate sight left 80 pairs and a 6.25-point gap [−2.44, 17.07]. Demo cues cannot establish what anyone heard or why they reacted.

After the tide studies run bayzone16.py, baymix16.py, baydirect16.py and baytail16.py before bayflow16.py and baycall16.py. Run bayview16.py separately. Development only. Series intervals hold forecasts fixed and omit selection uncertainty.

### When do local numbers and the C4 move together?

[Balancing the joint forecast](development/covejoint.csv) improved five-second Brier for four C4 states crossed with six nearby formations from .360564 to .356722. For each of 56 possible victim sets the two marginal forecasts stayed fixed. Training odds link C4 access at either site to the counts near the focus region. The gain was .003842 [.003489, .004213], positive in 60/61 series. It persisted on recorded endpoints (.004131), map (.003529), team (.003470) and extra (.004324) refits. Switching guarded and open associations cost .009817. Using only the player's own context for arrival cost .001539 and using stale context cost .000522. These branches approximate survival using the first two opposing firearm deaths.

[Extending the forecast to 15 seconds](development/coveflow.csv) improved four-way Brier from .164331 direct to .158770, close to .159020 previously. Breaking just the association cost .000024 [−.000034, .000083]. Switching the opening kill model gave .157995 versus .158197 with that switch alone. Round Brier .168197 trailed the earlier .168000 and worsened by about .001 on both map and team refits. Keep the earlier round model.

[Opening timing, follow-up and winner](development/covetime.csv) tracks 21 histories, including no gun kill, with the first kill before one second or later through five seconds. Pricing each victim set through C4 and 15-second outcomes improved the combined history and winner score from .579706 to .578658 against multiplying the two forecasts, gain .001047 [.000689, .001383]. All refits improved. The chance of two kills by one team and a round win improved by .000599 Brier. The equivalent gain for a trade and win by the replying team was .000001 [−.000025, .000027]. More detailed timing gave no clear gain. This decomposition keeps round odds fixed and cannot distinguish two sequences with the same victims in its valuation.

[Quiet teammates](development/coveview.csv) with estimated excess footsteps were easier to identify as participants in the next gunfight. Across 46,242 team pauses personal cues improved two-second first participant or none Brier from .167238 to .166456, beating wrong-listener and delayed controls. Among 4,351 qualifying contacts, ranking the players relative to their teammates picked 48.1% correctly versus 46.8%. Damage direction did not improve. On 2,613 matched team pauses a fresh cue coincided with more first shots (3.21% vs 1.55%) and more deaths (2.92% vs 0.78%). Hearing and causal effects remain unknown.

[Shared threats](development/covetail.csv) improved joint casualty scores over distance alone in some tests but opponent reassignment matched count Brier. Given the actual opening pair, the most threatened ally accounted for 484 of 700 later trades versus 447 for nearest ally. With at least one second until the opening these figures narrowed to 294 versus 292. This is retrospective.

After bay run covejoint16.py before coveflow16.py, covecall16.py before covedeck16.py and covetime16.py, covetail16.py and coveview16.py separately. Development only. Series intervals fix forecasts and omit model selection.

### Who covers the shooter?

[Across 9,675 injuries](development/reefhelp.csv), pause half a second later and select the victim's likely helper. Can another opponent hit the helper before the helper hits the shooter and before the shooter dies? This happened 925 times within two seconds. Brier progressed from .077700 direct to .072003 with pooled geometry, .068239 with correctly linked angles and .065302 projecting movement. Projection gained .002937 [.001805, .004091] over current links. Helper death improved from .052520 to .046117. The three-second casualty deficit score improved from .169279 to .165808. Trade gain was uncertain and round odds worsened. Smoke and flash adjustments alone remained uncertain.

[After an opening kill](development/reefrole.csv), tracking gunfire and damage through the next half second improved four-way trade, repeat, other loss or survival Brier from .279016 frozen to .261200 on 5,427 surviving pairs. The improvement persisted with no intervening damage between those two players. Rotating teammate fire while keeping health fixed cost .002730 [.000445, .004939]. Additional step reports gave no clear improvement.

[After an anonymous step cue](development/reefview.csv), updating movement and horizontal room ahead improved contact Brier .087258 to .086289 across 16,387 quiet players surviving to the half-second forecast. Among 672 still personally quiet with a wall ray going from under 150 units to at least 600, 79 dealt damage first and 43 received it first. Holding yaw fixed while moving was competitive. Rays ignore smoke and pitch. Neither perception nor a causal benefit follows.

[Pricing timed trades within identical victim sets](development/reefprice.csv) gave .168004 round Brier versus .168000 previously. Future training-state teachers also failed to help. [Checking slot continuity](development/reefgrid.csv) across 83 demos enabled an [earlier-round test](development/reefform.csv). Carrying raw frag balances forward worsened duel direction .199844 to .203995. Earlier wins above expectation improved round Brier to .167573 but the gain interval spanned zero and held maps reversed. Keep the prior forecast.

After cove run reefprice16.py and reefgrid16.py before reefform16.py. Run reefhelp16.py before reefdeck16.py. Separate studies are reefview16.py and reefrole16.py. Development only. Intervals resample series holding forecasts fixed.

### What changes in the first half second?

[After a firearm kill](development/inletrole.csv), updating both players' aim and estimated sightlines half a second later improved four-way Brier from .258847 to .219414 across 5,427 surviving pairs. Gain .039433 [.032153, .046805], positive in 55/61 series and on separate team, map and additional-demo refits. Through two seconds after the kill we distinguish a trade by the exposed teammate, a repeat kill by the shooter, another helper death or survival. Keeping proximity alone gave .258897, adding aim .233002 and adding lines alone .242573. Removing emitted events gave .218715. Of the top 100 directional calls, 71 hit but just one gave a second of warning.

The same clocks gave round Brier .137610 direct and .137330 integrating those branches. Gain .000280 [−.000066, .000635]. Reversing trade and repeat hurt, but rotating the players gave .137271. Retain the direct benchmark. These selected scenarios differ from all preplant pauses.

[At injury](development/inlethelp.csv), 929 of 11,872 cases led to another teammate hitting the helper before the helper hit the shooter and before the shooter died. Among 895 projected openings the score for a first covering hit 0.5–2s away improved .169568 to .156138 versus pooled geometry. [Ranking teammates](development/inletguard.csv) while fixing occurrence probabilities improved joint Brier over distance and resources from .120143 to .114346 across all injuries. Rotating assignments gave .143409. Among actual covering hits the model picked 83.5% correctly versus nearest at 64.8%. At half a second or more those rates were 77.4% and 63.9%. Motion added little over current aim and geometry.

[After possible footsteps](development/inletview.csv), static map points newly exposed in front improved gun contact Brier .081395 to .081059 over motion on 15,770 quiet player observations. Contact rates were 17.6% vs 7.5% in 199 closely matched pairs. Same-slot comparisons and who hits first remain uncertain. These estimates cannot establish hearing, visibility or causal advantage.

[Following players through side swaps](development/inletprior.csv), previous buy-adjusted damage worsened within-team prediction of next-round damage balance from .831050 to .835538 MSE. [Updating round forecasts](development/inletadapt.csv) with previous team damage improved .168000 to .167340 but only 28/61 series improved and both team and map refits reversed. The learned update yielded .167659 with uncertain gains.

After reef run inlethelp16.py before inletdeck16.py and inletguard16.py, and inletprior16.py before inletadapt16.py. Run inletrole16.py and inletview16.py separately. Development only. Series intervals condition on fitted predictions and omit model selection.

### Where does tracking all ten help round prediction?

[At 11,872 preplant injuries](development/deltagrid.csv) across 1,791 development rounds, [directly pooling both teams' aim, lines, projected movement, cue and support features](development/deltavalue.csv) improved T round Brier from .153968 to .151502 over roles, proximity, movement, site pressure and resources. Gain .002466 [.001677, .003217], positive in 50/61 series and on team, map and additional-demo refits. Equal weight per series, round and injury within round. [The gain](development/deltacheck.csv) reached .004637 [.003002, .006247] at equal manpower. First injuries alone showed weaker evidence. These clocks differ from regular preplant snapshots.

[Across 93,018 live player observations](development/deltarisk.csv), the full response model improved two-second death Brier .084109 to .071233 and gun kill .090568 to .076638. Even excluding the injured and shooter from scoring, gun kill improved .060814 to .051269. Projecting movement beat reverse velocity. Averaging win chances over 1,024 possible death sets scored .151704, close to direct. Reassigning predicted deaths within teams held up well. Independent deaths can misrepresent simultaneous losses.

[Trade timing](development/deltatrade.csv) exposed a confound. Aligning players with earlier cues improved trade Brier .026727 to .026383. Explicitly tracking which opponent killed a teammate in the previous two seconds and the remaining trade time improved it to .023744 across all 61 series. Adding those earlier cue interactions then hurt slightly. Evidence for recognizing a return opportunity is stronger than evidence for reacting to sound.

[The first supporting hit](development/deltahelp.csv) across all eligible players improved from .490657 to .482372 exact directed Brier with motion. [At 5,812 firearm kill ticks](development/deltarole.csv), joint survival and trade order improved four-way Brier .315444 to .273176. Of 721 blocked pairs with projected openings, 302 traded or repeated within two seconds versus 311 of 4,592 others. Round gain versus direct remained uncertain.

[After possible steps](development/deltaview.csv), updated flash reports and inventory for contact plus clip transitions for direction improved three-way Brier .168793 to .167702 on 15,770 quiet cases. These telemetry estimates cannot establish perception or causal benefit.

Run deltagrid16.py after inlet, then deltarisk16.py before deltavalue16.py and deltacheck16.py. Run deltatrade16.py and deltahelp16.py before deltadeck16.py. Separate studies are deltarole16.py and deltaview16.py with --pull for first extraction. Exploratory series intervals hold predictions fixed.

### Which player signals survive a round-win test?

A model using the two combatants' predicted survival and the first supporting hit reached **.150314 round Brier** on 11,872 injury moments. The older pooled forecast scored .151502. The difference was .001188 [.000381, .001970] at fixed predictions. This is an exploratory comparison across 61 development series, with both teams, tournament and map excluded together in each strict refit. Weights give each series equal influence, then each round and injury within it. Model selection is outside the intervals. No reserve was opened.

| Held forecast at impact | Round Brier |
| --- | ---: |
| Roster, resources, sites, roles and movement | .153968 |
| Pooled aim, interaction and cue features | .151502 |
| Separate the shooter and injured player from the other players | .151012 |
| Add estimated survival and supporting exchange with CPU models | .150533 |
| Use GPU survival estimates for the two combatants | .150314 |

The [GPU substitution](development/estuarylink.csv) gained .000219 [−.000397, .000841] over the strongest CPU row. Reassigning weapon dynamics to a living teammate gave .150289. The first injury in each round scored .203471 versus .202841 for the CPU row. Neither the incremental round gain from the GPU nor the specific value of weapon timers for predicting wins is established.

[Separate player groups](development/estuaryvalue.csv) improved over using only the two combatants' interaction features, .151903 to .151062 with one Newton update. Other players still interacted with the combatants in both designs. Across all 32 subsets the largest average contributions came from current aim and lines (.001145), projected lines with aim (.000796) and support (.000309). Reversing velocity gave similar round scores. These groups share information. [Modeling the two original players together](development/estuaryhelp.csv) corrected a separate error. The independent probabilities put both dead within two seconds about 13.7% of the time versus 8.9% observed. Coupling the outcomes helped predict the team's casualty deficit. For round wins, integrating separate survival probabilities worked at least as well.

#### What the network learned

The [fold-specific training bank](development/estuarybank.csv) checks the roster prediction on every held episode. The GPU trains independent models in parallel across folds with three seeds. One shared network scores each living player, exchanges information through team sums and learns a correction to the roster forecast. [Training on kills, trades and survival alongside wins](development/estuaryscore.csv) reduced the network's own round Brier at step 224 from .153724 to .151752. Its direct round prediction still trailed the separate-pool CPU model.

[Weapon and action telemetry](development/estuaryarm.csv) helped more with individual outcomes. At step 224, compared with the linear player forecasts at identical weights, two-second death Brier improved .066921 to .064839, firearm kill .072243 to .070227, trade .021875 to .021357 and kill while surviving .069789 to .067616. Death, kill and trade gains had the same sign across team, map and extra-demo refits. The strict kill gain over reassigning dynamics to a teammate was .000561 [.000414, .000706].

[Among living players outside the original duel](development/estuaryalert.csv), death Brier improved .038507 to .037146, kill .047551 to .046694. In the [weapon timer audit](development/estuarygun.csv), 11 loaded players fired earlier than the reported wait by over a tick. All 11 waits exceeded a second. Switching weapons is a possible explanation. Keep the timer probabilistic.

#### Earlier clocks

[Applying the same tactical inputs to 24,968 regular preplant pauses](development/estuaryclock.csv) improved direct Brier .169738 to .169293. Adding this correction to the existing two-horizon forecast moved .168000 to .167934 with uncertainty spanning zero. The [clock archive](development/estuarygrid.csv) verifies gunfire counts and reconciles duplicated step packets before pooling. These clocks answer a different question from the injury study.

[Forecasting a paired kill one to three seconds after an opening kill](development/estuaryrole.csv) improved .093463 static to .090302 with projected motion and .089911 with calibration on inner training folds. The highest 100 forecasts caught only 46 of 665 qualifying events. Of the missed events, 393 lacked both current and projected lines. The direction remains harder than the timing. [Personal review after a possible step](development/estuaryview.csv) found evidence for predicting immediate inability to fire and for teammate equipment as round context. Demo cues cannot establish what anyone perceived.

After delta, run estuaryvalue16.py before estuaryhelp16.py. Run estuarybank16.py and estuarygun16.py before estuarynet16.py, estuaryscore16.py and estuaryarm16.py. Then run estuarylink16.py and estuaryalert16.py. Use estuarygrid16.py before estuaryclock16.py, estuaryrole16.py before estuarydeck16.py and estuaryview16.py with --pull for the initial timer extract. Raw inputs, weights and replay pages stay local.

### Predict who survives the next fight before scoring the round

Development only. All 11,872 impacts from 1,791 rounds remain in their original folds. The strict fit excludes both teams, the event and the map. Equal series weight, then equal rounds and impacts. Intervals resample series holding fitted models fixed. These are exploratory comparisons across repeated, overlapping clocks. Both reserved sets remain closed.

#### Transfer from two seconds to the round

[Integrating the predicted number of deaths on each team](development/fordvalue.csv) improved over the direct model with separate features for the original duel and the surrounding players. The payoff model learns from actual deaths on training rounds. Held predictions average over possible casualty counts using the previous GPU weapon model’s individual death probabilities. It assumes independent deaths. Each row below refits all models.

| Development sample | Direct round Brier | With casualty counts | Gain and series interval |
| --- | ---: | ---: | ---: |
| Strict | .151012 | .149857 | .001155 [.000184, .002095] |
| Strict, first eligible injury only | .203103 | .203053 | .000049 [−.001899, .001947] |
| Strict, later injuries | .139529 | .138191 | .001338 [.000339, .002315] |
| Held teams | .156009 | .153493 | .002515 [.000961, .004212] |
| Held maps | .156319 | .154161 | .002159 [.000667, .003578] |
| Extra demos | .150290 | .147383 | .002907 [.001653, .004125] |

[Including the first supporting exchange](development/fordhelp.csv) gave .150314 with two survival forecasts and .149830 with all ten. The incremental gain of .000484 [−.000041, .001003] is uncertain. A hybrid using the earlier CPU probability for the injured player reached .149706. Pricing the losses of specific surrounding players by health, gear and coverage added little once we knew the count distribution. Rotating risks among those players on their own side changed round Brier by just .000006.

At the first injury, coupling the two combatants’ survival and support while retaining all ten death probabilities improved prediction of a two-second casualty deficit from .175326 to .172046. The gain was .003280 [.001385, .005232]. First-injury round scores were almost unchanged. The next question is whether the team converts those losses into control of a site or the bomb.

#### Predicting the right player at the right time

[Four directed channels](development/fordedge.csv) carry information from possible targets, threats, allies covering the same opponent and enemy cue emitters. Weights use estimated lines through terrain and smoke, flash state, aim, weapon readiness and recent damage, steps and shots. The model sees both sides. These links are hypotheses about interactions.

At step 224 the [GPU network](development/fordnet.csv) reduced individual death Brier from .064839 to .064546. Cycling the senders among living teammates scored .065012, distributing the same signal across their team .064883, reversing projected movement .064704 and removing the extra cue link .064731. The original actor inputs retained cue history throughout. The cue gain reversed on held maps. The new network’s direct round Brier was .152812. Using its casualty forecasts gave .150238, behind the earlier weapon model in the table.

[Conditional forecasts](development/fordpath.csv) resolve early death, death from tick 32 through 128 if still alive, a gun kill conditional on survival status and a trade conditional on that kill. They reduced delayed death Brier .052850 to .052084 and trade Brier .021265 to .021121. Delayed death improved across team, map and extra-demo refits. [Outside the original duel](development/fordtime.csv), the separate heads assigned higher probability to delayed death than any death in 22,012 of 72,237 slots at tolerance .000001. The conditional model eliminated these contradictions and improved three-state Brier from .080196 after clipping to .079014. Dropping the round loss improved it further to .078709. Tactical precision alone has yet to deliver a comparable gain on round wins.

#### Another opponent may get there first

[After an observed kill](development/fordrole.csv), 4,592 clocks had no current or projected line for the original pair. Of 1,111 unique next gun kills one to three seconds later, just 311 involved that pairing. Forecasting all pairs and separating earlier kills reduced 26-way Brier from .386707 with static features to .378891. The 100 highest forecasts landed 35 times against 46 expected. [Personal cues](development/fordview.csv) support a narrower application. For 4,273 running players after potential steps, projecting openings improved contact Brier .098919 to .098195. The evidence was strongest for predicting the player's own fire. Round scores did not improve.

After estuary, run fordedge16.py, fordnet16.py and fordnet16.py --paths. Run fordhelp16.py before fordvalue16.py. Then run fordtime16.py and forddeck16.py. The separate fordrole16.py and fordview16.py use the estuary caches. Each GPU model uses three seeds and reports all three checkpoints. Personal traces and replay pages stay local.

### Carrying the bomb changes which fight matters

[After an observed gun kill](development/grovespace.csv), forecasting which side gets the next gun kill and when improved T round Brier from .140828 to .140081 over 5,812 development clocks. Gain .000747 with a series interval of [.000154, .001310]. The baseline already uses the threats to individual players. The timing model distinguishes the first 63 ticks from ticks 64 through 192 and includes no unique next kill. Improvement over a version with static geometry was uncertain.

The strongest difference appeared when someone held C4 within 1,200 route units of a site. This threshold is exploratory. The refits share data and the intervals condition on fitted models.

| Carrier near a site | Clocks | Direct Brier | With next kill | Gain and series interval |
| --- | ---: | ---: | ---: | ---: |
| Strict | 1,859 | .142726 | .140937 | .001790 [.000425, .003120] |
| Held maps | 752 | .146061 | .144042 | .002019 [.000319, .003704] |
| Held teams | 752 | .141483 | .138986 | .002497 [.000422, .004615] |
| Extra demos | 1,107 | .138644 | .136685 | .001958 [.000173, .003631] |

For the more distant carriers the strict estimate was −.000521 with uncertainty spanning zero. Across 4,215 mobile carrier clocks, site-specific approach history improved five-second team movement Brier from .736160 to .719637. Adding the next kill gave .718742. Although CTs advanced on 83 of the 100 highest CT calls, only four had more defenders within 500 units by five seconds. The model can recognize a rotation from far away. Additional movement forecasts gave little round gain.

#### What ten players do during the next five seconds

The navigation features follow the graph distance idea in [Valuing Player Actions in Counter-Strike](https://arxiv.org/abs/2011.01324). [Learning to Move Like Professional Counter-Strike Players](https://arxiv.org/abs/2408.13934) studies team motion during retakes. Here the test uses preplant injury clocks, with the site fixed at impact. The two clocks in this section and the kill study answer different questions.

[The injury grid](development/grovegrid.csv) tracks 93,018 living actors over 11,872 injuries. The GPU fits separate first-event hazards for kills, trades, deaths, dealing and taking damage, firing and step messages at half a second, two seconds and five seconds. Movement outcomes require survival. We excluded 42 first step reports after a player was already dead. Short rounds retain the last sampled position and event-based survival status.

[At five seconds](development/grovescore.csv), correctly assigning site context improved individual Brier for surviving within 500 route units of the current T focus from .093640 with rotated teammate features to .073359. Including recent changes in route distance improved the chance of moving at least 150 units closer while surviving from .182332 to .175999. Removing only the extra cue channel raised strict death Brier .099702 to .099927 and trade Brier .032339 to .032466. The trade difference reversed in team and map refits. The channel mixes damage, gunfire and footstep proxies. These results cannot establish what anyone heard.

[Exact carrier telemetry](development/grovebomb.csv) was present in 9,496 injuries. Ground positions remain unknown when the inventory has no holder. For the three outcomes of a plant at either site or no plant by 20 seconds, adding C4 and geometry to team and casualty forecasts reduced Brier .281003 to .259174. At the first injury it moved .215041 to .205083, close to the rotated carrier’s .206071.

[The GPU model](development/grovecarry.csv) separately predicted a plant at either site within 15 seconds. At step 224 it scored .113312, versus .119507 before adding C4 and zone information and .116028 with a different living teammate assigned the C4. [Integrating projected positions and losses](development/grovevalue.csv) over every combination of team counts gave round Brier .149887 versus .149826 for casualty counts alone at two seconds. Five seconds was weaker. These data favor modeling the next contest near the carrier over treating proximity alone as site control.

After ford, run grovegrid16.py and grovebomb16.py, then grovenet16.py, grovescore16.py and grovecarry16.py before grovevalue16.py. Run grovespace16.py separately on fordrole clocks. Run groveview16.py and grovedeck16.py on regular pauses. All results use development only. Both reserved sets remain closed.

### Who can answer the next shot?

The [earlier preplant forecast](development/havenearly.csv) improved on 24,968 pauses across 1,811 rounds and 61 development series. Use the existing five-second forecast of first and follow-up casualties to adjust the longer-horizon model. Apply half the change in log odds from the direct state model, only when a live C4 carrier is within 1,200 route units of a site. All other probabilities stay fixed. Each series, each round within it and each eligible pause within that round share the weight equally.

| Development fit | Previous round Brier | Adjusted | Gain and series interval |
| --- | ---: | ---: | ---: |
| Strict | .168000 | .167775 | .000225 [.000037, .000413] |
| Held maps | .171003 | .170599 | .000404 [.000188, .000622] |
| Held teams | .169441 | .169154 | .000286 [.000067, .000510] |
| Extra demos | .165784 | .165484 | .000300 [.000071, .000530] |

With equal weight per pause, the 4,370 near-site cases improved .141146 to .139421. Only 81 predictions crossed 50%, with 43 correct afterward and 38 before. Choosing the same number of high combat probability pauses produced a similar gain. Location may be selecting fights about to start. The rule, comparison models and subgroup analyses have been explored on overlapping samples. Intervals resample series holding forecasts fixed. Validation and independent confirmation remain closed.

#### Modeling two consecutive kills

[At 5,812 observed gun kills](development/havengrid.csv), the model scores each living shooter and victim combination. It distinguishes ticks 1–63 from 64–192. For the next kill it predicts whether the same side continues, another player trades the killer within 128 ticks, the other side gets a different kill or neither side records a unique follow-up. All events must fit inside the three-second horizon. [Weapon timing](development/havengun.csv) comes from the current equipment, attack and deployment clocks at the observed kill.

[The GPU forecast](development/havenscore.csv) reduced Brier for the next killer, victim and time window from .536134 to .522405, a gain of .013730 [.010505, .016790]. Gains exceeded .012 on each alternative refit. Reversing movement gave .530407 and swapping weapon state with a living teammate gave .528005. Reassigning the extra damage and sound cues gave .523936. Removing the extra cue block gave .523334, with uncertainty spanning zero. The feature set retains baseline emissions. No result establishes what a player heard.

Modeling competing fights helped predict the two-kill sequence (.542143 to .536973). [For round wins near the carrier](development/havenvalue.csv), modeling the sequence scored .140554 against .142726 direct and .140937 with the earlier first-kill predictor. The gain over the earlier predictor was uncertain. Replacing the second-kill forecasts with training frequencies scored .140566. [Removing damage and reply training losses](development/havenaux.csv) improved the all-clock round forecast via first-kill probabilities from .140168 to .139869. These post-kill scores weight every eligible clock equally and use a different cohort from regular pauses.

#### Carrier exposure at the injury tick

[Across 3,065 injuries within 850 route units of a site](development/havenbomb.csv), adding escort geometry reduced Brier for a teammate landing the first hit against a selected defender from .12237 to .10982. Rotating escort headings gave .11342. Modeling five-second survival of the player holding the bomb improved the 15-second plant forecast .18547 to .18277. Detailed escort features gave .18494. Position explained who might hit first more clearly than whether the team would plant.

After grove, run havengun16.py, havengrid16.py and havennet16.py. Then run havenvalue16.py before havenscore16.py and havenaux16.py. Run havenearly16.py and havenbomb16.py separately. Run havenview16.py before havendeck16.py. Local caches and replay pages stay out of version control.

### Which fight matters before the first shot?

At [24,968 regular preplant pauses](development/islegrid.csv) the ten-player network scored 901,430 living shooter–target pairs. The next five seconds included 6,375 unique opening firearm kills, 619 immediate trades of the new killer within two seconds and 1,058 follow-ups by the same side. These are overlapping forecasts. The opening kill means the first after the pause. Eleven tied opening ticks count as no unique opener.

The [strongest exploratory round prediction](development/islemix.csv) kept the previous estimate of whether a fight would produce a kill. Conditional on a kill, it used the GPU network's distribution over shooter and victim at step 200 of the longer schedule. It retained the previous continuation values for the possible second victims and other deaths. Give that tactical forecast more weight as the bomb approaches a site or as a fight becomes probable. The model adds up to 75% of the log-odds difference between the tactical and direct estimates to the longer-horizon forecast.

| Development refit | Prior site rule | Combined forecast | Brier gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Strict | .167775 | .167583 | .000192 [−.000024, .000409] |
| Held maps | .170599 | .170348 | .000250 [−.000028, .000566] |
| Held teams | .169154 | .168959 | .000195 [−.000103, .000534] |
| Extra demos | .165484 | .165153 | .000330 [.000031, .000652] |

The [continuous weighting alone](development/isleearly.csv) scored .167665. Removing progress changed its score by only .000002. A coefficient fitted on smaller proxy models using three inner series splits scored .167689. Flexible calibration with several interacting weights scored .168439. Each series, round within series and pause within round has equal weight at its level. The splits overlap and the displayed combination was selected after multiple comparisons. Intervals resample series holding forecasts fixed. Validation and independent confirmation stayed closed.

#### Where the model struggles

[Predicting the next shooter, victim and time](development/islescore.csv) at regular pauses was harder for the transferred network than for the prior timing model. It scored .339907 versus .334398. Reversing movement increased the network's loss to .341991. Reassigning cues among living teammates gave .340585. Removing the cue block gave .340514. The original timing model remained competitive even after increasing training to 900 steps (.335934). Keeping the original event rates and direction in each time window and substituting only the new pair ranking gave .334236. These scores weight pauses equally.

Preventing a reply after elimination of the last opponent improved the seven-outcome sequence score from .334368 to .331975. The previous sequence model still scored .319743. [Round Brier](development/islevalue.csv) was .169738 for direct state, .169214 for the explicit sequence and .168960 using the new first kill with previous continuation values. Equalizing shooter odds worsened the latter to .169598. Reversing them gave .171108. The event forecasts are associations that cannot determine how a different action would change a round.

At [9,383 carrier-present injury pauses](development/islebomb.csv), the two-second model of individual deaths, escort fire and planting scored .156104 for the round versus .156089 for casualty counts and .155985 for the previous benchmark. Adding the plant branch hurt on 479 near-site carrier injuries. Keep these detailed forecasts for review.

After haven, run islegrid16.py, islenet16.py, islevalue16.py and islescore16.py. Run isleearly16.py and islestretch16.py before islemix16.py. Run islebomb16.py separately and isleview16.py before isledeck16.py. Keep local inputs, predictions and review pages private.

### Why shorter rounds changed the result

The [largest improvement in this cycle](development/jettyearly.csv) came from changing how the model learns from rounds of different lengths. A long preplant phase contributes more training pauses. Evaluation gives each round within a series equal weight. Fit the same direct state model twice within each training fold, first weighting every pause equally, then giving each pause the reciprocal of its round's preplant pause count, scaled to mean one. Transfer the resulting change in log odds to the previous tactical forecast. Held forecasts never use the actual length of their round.

| Development refit | Prior forecast | Training correction | Plus first-kill side adjustment | Total gain and 95% series interval |
| --- | ---: | ---: | ---: | ---: |
| Strict | .167583 | .166325 | .166200 | .001384 [.000156, .002647] |
| Held maps | .170348 | .169032 | .168925 | .001424 [−.001447, .004589] |
| Held teams | .168959 | .168277 | .168215 | .000744 [−.001838, .003509] |
| Extra demos | .165153 | .164412 | .164276 | .000878 [−.000312, .002014] |

In 24,968 pauses across 61 series, the training correction alone gained .001259. The new forecast then changed how much weight it gave the combat model. Add the predicted T share of the next gun kill conditional on one occurring within five seconds, subtract .45 and clip the resulting weight to zero through one. This exploratory adjustment gained another .000125 [.000015, .000232]. Preserving the predicted killing side and reverting the player identities to their previous distribution scored .166196. Most of this tactical signal concerns which side has the advantage. Identifying individuals more precisely has yet to show an additional round benefit.

The reweighted direct model scored .168401 and the reweighted longer-horizon model .166718. Under equal weight per pause, the combined forecast moved .175051 to .174641, with uncertainty spanning zero. A [GPU alternative](development/jettylength.csv) predicted the distribution of remaining pauses under each possible winner. Using the expected reciprocal lengths to adjust the odds scored .166917 from time and roster alone and .166989 with additional action features. The simpler training correction did better. Selection and refits use overlapping development samples. Series intervals hold predictions fixed. Both reserved pools remain closed.

#### Separating the next pair from the winner of their duel

The [new network](development/jettyscore.csv) predicts a pair ranking and a conditional winner in each of four windows. It also estimates who fires first, who hits first and who kills given either first hitter. Shots may concern other opponents. Separate specialist networks scored worse than joint training. Averaging the joint and previous predictions separately for pair and direction performed best among these comparisons.

* On 6,375 unique opening kills, given the time window, pair Brier improved from .543480 to .535352. The joint network alone scored .553516. Shuffling training times gave .579881, reversing movement .558143 and reassigning cues .557335.
* Given both pair and time, duel Brier improved from .199428 to .198462 with uncertainty spanning zero. Integrating the first hitter's predicted identity barely changed the joint network's .202797 to .202622.
* Forecasting the actual shooter and victim at every pause with the earlier timing model, including no unique kill, improved .322901 to .321944. The mean gain was .000957 [.000586, .001350]. It remained positive on all three alternative refits. The round score with this blend and the training correction was .166391.

#### When another attacker finishes the fight

[At 8,909 nonfatal gun injuries](development/jettycover.csv), the original attacker's teammate finished the injured player within two seconds on 822 occasions. Adding projected sight and readiness improved Brier from .074855 to .064981. In 315 cases the injured player killed the original attacker before a teammate killed them. Predicting the reversal and then the reply improved .029359 to .028812. Of 353 first warnings at 15%, only 85 were correct and five allowed at least half a second before the first kill. This supports retrospective commentary. The prior round model remained stronger.

After isle, run jettynet16.py followed by jettyscore16.py. Run jettyearly16.py, jettyclock16.py and then jettylength16.py. Run jettycover16.py separately and jettyview16.py before jettydeck16.py. Shared inputs, model archives and the interactive page remain local.

### Predicting which fights will end the round

On 24,968 development pauses across 61 series, [forecasting the next 15 seconds](development/keelearly.csv) improved when each round contributed equal total weight within a series. We kept Passage's plant probability and used a round-weighted model for the other outcomes, continued play before plant or an unplanted CT or T win. The model integrates over five-second casualty forecasts. Training weights can depend on the eventual number of pauses in a training round. Held predictions never receive that count.

* Four-way Brier fell from .198727 to .193614. The gain was .005113 (95% series interval .002860 to .007527), positive in 42 of 61 series. Map, team and extra refits gained .007512, .008289 and .003013. These checks overlap.
* Weighting every pause equally reversed the result, .159020 to .159792. At the first pause alone it went from .018864 to .019583. A short round gets more weight per pause under the first metric, so the gain depends on how we sample the replay.
* For the winner, we scaled Jetty's round-weight adjustment by 1.25 times the smaller of one and seconds left divided by 45. We added half the change in forecast log odds from the new 15-second outcomes, keeping the prior for plants and unresolved rounds. Brier moved from .166200 to .166003 (gain −.000041 to .000444). Log loss fell from .490313 to .489580. The first pause worsened from .219277 to .219713 and the first 30 seconds from .200811 to .200935. The schedule was explored on development data. Keep the prior for comparison.

#### Do trades and surviving the fight explain the gain?

[The GPU model](keelnet16.py) scores 50 directed player pairs, two timing windows and seven follow-ups. A trade kills the opener within 128 ticks. For no unique second kill, another kill by the opening side or a different reversal, we separately forecast whether the opener lives to tick 320. [The payoff fit](development/keelpay.csv) prices 28 combinations of side, time and follow-up plus no unique opener. The forecast averages across possible futures before anyone fires.

[Training both stages by round](development/keelvalue.csv) moved winner Brier from .169326 to .168028 (gain .000107 to .002506). First kill alone scored .167862 and adding replies without survival scored .168017. Personalized roles scored .168064 versus .167992 with players reassigned. Holding the payoff fit fixed, weighted GPU training improved same-side repeat kill Brier from .046492 to .046200, while direct trades went from .025262 to .025276. The best overall winner model still beat all of these. The full sequence score .383288 beat omitted cues .383673, reassigned cues .383683 and reversed motion .384281. That comparison concerns event prediction.

[Earlier completed rounds in the same demo](development/keelform.csv) provide a separate online test. Adding a team's unexpected results to the updated model yielded .165525 versus .166003 but helped only 24 series (gain −.000232 to .001271). Tracking individual opener survival against expectation worsened the earlier .166200 to .166714. The histories reset per demo and exclude the current round. Neither test establishes individual impact on wins.

#### A teammate turns after contact

[At 6,927 injuries](development/keelcover.csv), 19,799 quiet attacking teammates qualified a quarter second later. Updating their aim alongside position improved Brier for hitting the victim from .022745 to .021767 over holding aim fixed (gain .000546 to .001452). At a 30% kill threshold only 88 of 210 calls identified the finisher, 36 with at least half a second of lead.

**Spectator replay, MOUZ vs FaZe, Nuke round 5.** T5 wounded CT2 at tick 38869. By 38885 T2 had turned 118° and aim error to CT2 fell from 111° to 2°. The kill forecast rose from 5.9% with frozen heading to 46.1%. T2 killed CT2 at 38970, 1.33 seconds later. T2 had already aimed near CT2 half a second before the injury. The demo cannot tell us whether sound prompted the turn.

After Jetty run keelnet16.py, keelpay16.py and keelvalue16.py, then keelearly16.py and keelform16.py. Run keelcover16.py independently and keelview16.py before keeldeck16.py. Development only. Series intervals describe fixed predictions after exploration. Both reserves stay closed.

### Who can trade the next kill?

[The new GPU model](larchnet16.py) takes the same 24,968 preplant pauses and the same first-kill probabilities as Keel. For each of 50 possible shooter–victim pairs and two opening times, it removes the victim from play and scores every legal second pairing. A second kill within two seconds competes with a later kill and no unique second kill. A trade requires the second victim to be the opening shooter within two seconds of the first kill. All events stop at five seconds from the pause. When the opener is not the second victim, a separate head estimates their remaining risk of death.

[Scoring before either kill](development/larchscore.csv), Brier for the 29 timing, reply and survival outcomes fell from .383288 to .379274. The improvement was .004014 (95% series interval .003265 to .004792), positive in 54 of 61 series. Gains on map, team and extra refits were .003358, .003621 and .004216. Each series has equal weight, then each round, then each pause. The scoring pools overlap.

* **Which signals helped?** Direct trade Brier went from .025276 to .024779. Removing all links between the two pairs except timing and legality scored .024998. Reversing projected movement scored .024877. Reassigning the extra cue block across teammates gave .024729. Omitting that block gave .024767. The improvement does not establish that the network recognized a particular player's perception. Removing teammate interaction from the encoder hurt the 29-way score by .000431 (.000221 to .000641).
* **How much can we infer once we know the first pair and its time bin?** On 6,375 unique openings the seven follow-up outcomes improved from .548075 to .501094. Opener death Brier fell from .127810 to .112663. This diagnostic supplies the first pair and time bin to both methods. No future kill enters the prospective scores above.
* **Did the winner forecast improve?** Direct state scored .168401, opening kill alone .167862, Keel's sequence .168028 and the new sequence .167807. The gain over the opening kill alone was uncertain. Applying the log odds change to the stronger 15-second forecast moved .166003 to .165956 (gain −.000099 to .000194), improving 28 series. Map and team refits regressed slightly. [Changing only the mix of replies](development/larchstake.csv) gave .165959. Changing only survival within a reply type gave .166000. The additional round-win value remains unresolved.

#### A spectator call before either kill

At the first 5% crossing per round for a specific trade pair, the correct responder killed the predicted opener in 84 of 693 calls over 1,811 eligible rounds. Mean forecast was 9.90% and the observed rate was 12.12%. There were 609 misses. On successful calls the median first kill came 0.45 seconds later and the trade at 1.20 seconds. Only 16 preceded the opening kill by at least a second.

**Dust2, MOUZ vs Vitality, round 8, 35 seconds after freeze.** At tick 62445 the model gave T2 an 18.2% chance to trade CT2. CT2 killed T1 nine ticks later. T2 answered at +77 ticks. T won. The sequence model had given T a 39.3% chance. Reassigning all direct trade probability in that forecast to cases where the opener survives without a second kill lowered that estimate by 8.4 percentage points. This measures how the forecast prices all such opportunities. It cannot tell us what would have happened had T2 played differently.

#### Calibrating for when a replay pauses

[The separate clock and round forecasts](development/larchearly.csv) use only prior training rounds to estimate how likely each outcome is to be sampled. Neither sees the held round's eventual duration. Choose the sampling policy before scoring.

| Sampling | 15-second outcome Brier | Winner Brier |
| --- | --- | --- |
| Every sampled pause equally | .159792 → .158324 | .174568 → .174168 |
| Every round equally within series | .193614 → .191948 | .166003 → .166013 |

Both 15-second gains had positive series intervals (.000350 to .002536 and .000482 to .002893). The first-pause winner score moved from .219713 to .218143 with an interval crossing zero. Applying the clock forecast to the round-weighted target worsened 15-second Brier to .198220. Pooling schedules were explored on development. The round model uses a heuristic of one more pause on a resolution and eight on continuation. Adding the new sequence correction to the clock forecast gave .174179 for the winner.

#### Turning while the target is obscured

[In the injury study](development/larchcover.csv) an ally hit an opponent. The potential helper had no sampled clear ray to that target at −32, 0 or +16 ticks relative to impact. We exclude two demos missing step reports. For targets within 1,100 units who had fired, updating the helper's turn alongside movement improved next-hit Brier from .061225 to .057407 over 3,200 cases. For 1,426 cases with a target step and no target gunfire, .047671 to .045542 remained uncertain (gain −.000151 to .004694). A delayed-hit subgroup improved, but isolating cases without further enemy gunfire weakened the evidence.

**Ancient, MIBR vs B8, round 1.** T3 and T4 both stepped at tick 2400. CT4 wounded T3 at 2413. By 2429 CT2 had reduced aim error toward T3 from 18.4° to 6.4°. The forecast moved from 10.6% to 32.8%. CT2 hit T3 at 2466. Multiple players made noise and the geometry was sampled. Neither hearing nor the reason for the turn can be established.

After Keel run larchnet16.py, larchscore16.py, larchearly16.py and larchstake16.py. Run larchcover16.py separately and larchview16.py before larchdeck16.py. Three seeds per GPU refit. Intervals resample series with predictions fixed and omit search uncertainty. Both reserves remain closed.

### How much does the first fight tell us about the reply?

[The strongest five-second forecast](development/marshmix.csv) averaged two estimates of the next gun kill before scoring every legal reply. One came from Keel's round-weighted network. The other used Trigger's four time windows and a blend of Trigger and Jetty for the pair and the shooting side. We pooled these into Larch's two time windows and evaluated its seven follow-ups for each possible opener. The 29 outcomes include no unique opening, the opening side and timing, the reply and whether the opener survives.

| Development result | Larch | Equal blend | Series improved |
| --- | ---: | ---: | ---: |
| Full sequence, 24,968 pauses | .379274 | .372904 | 55/61 |
| First two gun losses by side | .356179 | .349301 | 58/61 |
| Full sequence, map refit | .401227 | .393235 | 15/16 |
| Full sequence, team refit | .399028 | .391604 | 16/16 |
| Full sequence, extra series | .371436 | .364753 | 42/45 |

These are Brier scores with equal weight per series, round within series and pause within round. The strict full sequence gain was .006370 (95% series interval .005130 to .007564). Giving every pause equal weight also helped, .341586 to .334933. The refits overlap. Series resampling holds fitted predictions fixed and omits selection uncertainty.

**Which player matters?** Replacing only opening incidence already reached .374820. Using the entire new first-kill distribution without averaging scored .374628. Rotating its probabilities among living teammates kept opening time and side fixed but worsened that score to .378977 in aggregate. Correct assignment won in 60 of 61 series. Keeping the earlier plausible identities with the new time and side gave .374667. So assigning a fight to the wrong person hurts the follow-up forecast. Distinguishing between two reasonable assignments is much harder.

**How far does timing carry?** [A separate GPU model](marshnet16.py) estimated the rate of each possible reply in the first half second, the next 1.5 seconds and the remaining time. It accounted for the time left after each hypothetical kill and whether a nearby helper could respond. [When supplied the actual first pair and timing](development/marshscore.csv), its seven-way reply Brier improved from .501094 to .492555, and next pair Brier from .536516 to .529634. Those diagnostic results benefit from knowing the first tick. Before either kill, keeping the original coarse first distribution, the sequence score worsened to .379915. Integrating two times per window gave .380011. Removing explicit spacing or reassigning cue features did not reliably hurt trade prediction. Keep the simpler reply model.

**Does that change who wins?** The blend moved the sequence-only winner score from .167807 to .167743 (gain −.000037 to .000165). Passing its predicted casualty mix through the 15-second outcome model worsened the stronger round forecast from .166013 to .166047. Keep the improved fight prediction separate from that forecast.

#### When a push speeds up

[Eight seconds of recent movement and contact](development/marshearly.csv) helped distinguish an unresolved preplant from a plant or a round ending without a plant within 15 seconds. We averaged adjustments from pace and cue history, keeping the earlier winner estimates within each outcome. Scored equally per pause, four-way Brier improved from .158324 to .157842 (gain .000159 to .000796). Pace alone reached .157992. The added cue effect was uncertain, and assigning reactions to individual players failed to beat teammate controls consistently. Several players moving fast at once need not be coordinating.

Round-balanced joint Brier for resolution and winner improved from .474872 to .474233. Winner Brier alone moved from .166013 to .165944 (gain .000006 to .000134). At the first pause that same review forecast worsened from .219713 to .219948. The separate equal-pause winner score went from .174168 to .174141. These estimates reflect development choices. Both reserves remain closed.

* **MOUZ vs FaZe, Nuke round 2 at 80 seconds.** In a 4v4 the movement and contact update increased the 15-second plant probability from 16.7% to 21.6%. The plant came 13.52 seconds later. T won.
* **Aurora vs The MongolZ, Mirage round 18 at 65 seconds.** In a 5v5 neither side had exceeded the sampled movement threshold of 145 units per second. The chance of continued preplant rose from 56.2% to 67.9%. CT won 5.16 seconds later.

#### A teammate can rescue either side of a duel

[At 8,909 nonlethal injuries](development/marshcover.csv) we forecast which participant would kill the other and whether a teammate would kill that winner, both within two seconds of impact. This improved trade Brier from .087925 for direct prediction to .087136 (gain .000088 to .001546). The first-injury-only interval included zero. Rotating teammate headings worsened the direct score to .089434. Of 420 first warnings at 30%, 144 were trades. In 102 the model also identified the helper. Only 72 of those gave half a second before the second kill.

In Spirit vs MOUZ on Nuke, round 11, T5 wounded CT4 at tick 100324. CT4 killed T5 twelve ticks later and T4 traded CT4 at +41. On first injuries the model pricing both directions improved winner Brier from .199048 to .198665 over a first-kill-only estimate. A broader casualty model scored .197216.

Run marshnet16.py, marshscore16.py and marshmix16.py after Larch. Run marshearly16.py and marshcover16.py separately. Run marshview16.py before marshdeck16.py. The GPU comparisons use three seeds each. Player-level and model archives stay local.

### North · When will the fight start, and who will move?

On 24,968 preplant development pauses the [GPU model](northnet16.py) considers 50 directed fights in four time intervals. Players share information across potential targets and threats. A separate head adjusts overall contact intensity from team readiness and the strongest and average fight signals. Damage, trade and survival labels provide extra training targets.

**Keep the timing update.** The [best exploratory combination](development/northscore.csv) averages the new and Marsh probabilities for a first opposing gun kill before one second or between one and five seconds. Within each window retain Marsh's participants and Larch's conditional reply and survival probabilities. Giving series equal weight, then rounds within series and pauses within rounds, 29-outcome Brier fell from .372904 to .372197. The gain was positive in 43/61 series with a series bootstrap interval of .000136 to .001262. Map, team and extra development refit gains were .001256, .000711 and .001330. Timed first-pair Brier improved from .372555 to .371790 and trade Brier from .024696 to .024665. Round winner Brier with fixed branch values went from .167743 to .167754 (gain −.000044 to +.000024). The standalone model scored .374274 on sequences. Removing the added cues and short histories together improved that to .373626. Intervals condition on fitted scores and omit model selection uncertainty.

[Assigning more late kill probability](development/northcue.csv) to pairs with higher personal activity risk from nearby step estimates hurt first-pair Brier by .000082. The sequence gain of .000007 included zero. Personal activity can include a missed shot. It is a weak reason to change the predicted killer.

[Predicting 15-second resolution](development/northearly.csv) through timed kills, replies and survival improved equal-pause Brier from .160809 for matched counts to .160702 (gain .000019 to .000198). Reversing timing cost .000315. Rotating participants hurt winner Brier by .000119. Against the stronger Marsh combination the gains were uncertain. An exploratory variant preserving the earlier assignment improved round-balanced resolution from .191370 to .191029, but worsened the first pause by .000082.

**Spectator review.** [One second after a gun injury](development/northcover.csv), forecast which distant CT will be alive within 650 route units of the site nearest the initial bomb carrier four seconds later. Of 17,187 candidates, 734 arrived. Recent motion improved Brier from .029064 to .028027. Using earlier movement scored .028941 and swapping teammates scored .029071. In 4,913 cases with obstructed opposing gunfire, recent motion beat swapped by .003494 (interval .001207 to .005838). Step-only, stationary and first-per-round tests were uncertain. Hearing and intent remain unknown. At 60%, 54 of 80 calls succeeded. Entry forecasts gave no clear gain on plant or winner over nearby motion.

After Marsh, run northprior16.py and northnet16.py. Run northscore16.py and northearly16.py with --split for strict, maps, teams and extra then --score each. Run northcover16.py separately and northview16.py before northcue16.py and northdeck16.py. Both reserves remain closed.

### Oak · Can the team reach a site before the fight is over?

**Fifteen-second forecast.** On 24,968 development pauses across 61 series, [combining site pressure with utility and engagement forecasts](development/oakmix.csv) improved four-way Brier from .191370 to .188114 under equal series, round then pause weights. The outcomes are continued preplant, a completed plant, or a no-plant end for either side. The gain was positive in 42 series (95% series interval .001563 to .004962). Map, team and extra refits gained .002754, .004288 and .003773. With equal pauses Brier went from .157842 to .155385. First-pause effects remained uncertain. Joint resolution and eventual winner improved from .474233 to .470527 under review weights. Winner alone went from .165944 to .165628 (gain −.000278 to +.000922). The winner result remains inconclusive.

**What helped?** The [ten-player network](oaknet16.py) pools both sides and the current carrier. At five seconds, it forecasts the opening gun kill side and shooter survival jointly with seven site states. Four continuing states distinguish no T nearby, attackers without a nearby carrier, and a nearby carrier with or without a local numbers advantage. A plant or a no-plant end for either team takes precedence. The site is fixed at pause by carrier route or attacker concentration. Four continuing clocks lacked an exact future snapshot. Sum the conditional 15-second forecasts over all 35 possibilities.

[Standalone resolution](development/oakscore.csv) improved from .197776 for pure direct training to .195398 on the multitask direct head and .194840 through the 35 states. Marsh still beat each alone. The exploratory pool averages the two networks trained with reciprocal and inverse square root round lengths. It gives them half the resolution weight and a quarter of the winner weight, with the remainder from [North timing plus utility](development/oakearly.csv). The utility block uses remaining supply, preparation and recent inventory decreases, which can include drops. Removing it cost .000707 on resolution. Using the same networks' direct heads cost .000267 (interval .000033 to .000498). These intervals hold scores fixed after development comparisons. The panels overlap and both reserves remain closed.

For individual death, Brier was .045324 versus .045522 omitting added cues, .045527 with teammates' cues and .045571 using earlier cues. For CTs outside the site radius, predicting presence inside at +5s improved from .034544 with reassigned motion to .033104. Extra cues slightly hurt T arrival prediction. Separately, omitting added histories and cues in North's timing network improved the 29-way sequence score from .372197 to .371876.

**Spectator examples.** [First 50% calls](development/oakcall.csv) predicted living preplant presence within 650 route units at +5s in 295/450 T and 221/417 CT cases. With a possible step and no sampled view in the last two bins, 64/100 T and 22/40 CT calls succeeded. In FaZe vs Natus Vincere, Mirage round 13 at 20s, T5 was 1,092 route units out. At 72%, T5 arrived with the attackers ahead locally. T won. In the same matchup on Nuke, round 5 at 25s, CT5 missed at 70%. Estimated route distance fell 1,689 units despite only 148 units of physical movement in half a second. Across 207,968 living slots, 696 such route changes exceeded 400 units. Treat these as possible graph discontinuities.

[After a gun injury](development/oakcover.csv), 64 of 94 first calls at 60% anticipated a sampled reinforcement before the front CT died. Only 22 saw the named pair within 500 units near the site and only five successful arrivals included gun damage involving a common opponent. In MOUZ vs Falcons on Dust2 round 1 at tick 3556, helper slot 8 entered at +192 ticks and left by +320. A snapshot at the end misses that support. The model cannot establish a rescue or what anyone heard.

After North, run northnet16.py --model quiet across the four splits. Run oakgrid16.py, oaknet16.py, oakscore16.py, oakearly16.py, oakmix16.py and oakcall16.py in order. Run oakcover16.py separately and oakview16.py before oakdeck16.py. Player-level outputs stay local.

### Pine · Is the carrier preparing to plant?

**Five seconds ahead.** [Adding equipment, utility and route history](development/pinescore.csv) improved seven-state site Brier from .208602 to .202242 across 24,964 preplant pauses with an observed endpoint. The gain was positive in 52/61 series (95% series interval .004682 to .008086). Map, team and extra development refits gained .005266, .004081 and .007896. Replacing each player's added equipment with the surviving team average cost .002390 and rotating the equipment block among living teammates cost .004786.

[Removing just two C4 signals](development/pinehand.csv) cost .004477 on this task and .002509 on the five-second plant component. The signals were whether the C4 was selected and whether the current carrier lacked it two seconds earlier. The site effect persisted at pauses with no living player in a bomb zone (.002455). Removing the added weapon and readiness channels alone cost essentially nothing. These refits preserve the existing context and other readiness proxies. The two C4 signals did little for predicting the round winner. They may capture an action already in progress.

**Winning the round.** Directly predicting the winner with the new network was weaker than the Oak network. Within Pine, using current cue histories and responses beat shifting them back a second by .000554 and rotating them by .000843. The [equipment update](development/pineearly.csv) applied to the stronger Oak ensemble improved equal-pause winner Brier from .173642 to .173311 (gain .000016 to .000634). Round-balanced winner Brier moved from .165628 to .165351 (gain −.000047 to +.000599). The first pause worsened. A post-hoc stronger update after ten seconds scored .173194 and .165244 respectively. The correct owner of utility had no clear advantage over rotating utility alone. Pooling Oak and Pine networks in the tactical ensemble improved 15-second resolution from .188114 to .187672 with equal series and round weighting.

[Pricing specific gunfight outcomes](development/pineprice.csv) helped a simpler model. Averaging over engagement timing, replies and opener survival improved winner Brier from .170025 to .169247. Adding role, scarcity and equipment by shooter and victim reached .169193. The additional gain was uncertain and transferring that correction to Oak hurt. Rows marked check use the actual outcome for retrospective diagnostics only.

**Navigation audit.** [Among 137,496 pairs of samples](development/pineroute.csv) from distant defenders after injuries, 272 route changes exceeded 300 units while the player moved under 50. Averaging nearby navigation nodes reduced these to 36. Adding physical progress, height and obstruction checks improved rotation Brier from .028157 to .027536. On Nuke, projected movement improved .031744 to .030083 across all eight series. In Spirit vs MOUZ, Nuke round 10 at injury tick 88356, slot 7 was 191 units away in a straight line but 1,402 by route a second later. He reached 418 route units by +5s. Geometry raised the estimate from 3.1% to 25.8%.

The simpler correction that switched implausible changes to straight-line motion made site prediction slightly worse (.202242 versus .201823 retaining the raw rates). Preserve the graph measurement alongside physical features. Route changes can reflect a one-way ledge. Neither timing nor the outcome establishes why anyone moved.

After Oak run pineearly16.py with --part 0 through 3 separately, then without arguments. Run pinegrid16.py, pinenet16.py, pinehand16.py, pineprice16.py and pinescore16.py. Run pineroute16.py separately and pineview16.py before pinedeck16.py. Three seeds per GPU refit. These overlapping development panels were used for exploration. Intervals hold forecasts fixed. Both reserves remain closed.

## Quay · What can we predict before the C4 comes out?

**Separate preparation from progress.** In [Pine refits](development/quayhand.csv), removing C4 selection cost .004446 in five-second site Brier. Removing recent pickup cost only .000016. At 8 Hz we checked HP, C4 selection and zone against the earlier samples and FIRE and USE against the button mask. A live player with C4 selected inside a zone holding either button counted as active. Of 897 five-second completions, [625 already had that signal](development/quaygrid.csv) at the pause. That is 69.7%. The remaining 24,304 pauses contained 272 completions.

Two consecutive future samples captured all 272 and flagged 1,033 inactive pauses in total. A gap requires two subsequent missing samples while alive and 32 ticks clear of a plant or round end after the last active sample. There were 116 such gaps in 106 rounds. A teammate or the same player planted within ten seconds of the pause in 33 cases. These are sampled inputs. We cannot verify an attempted plant, an abort or a deliberate fake.

**All ten players.** Keep Pine's raw navigation features. Add motion toward the site, height, obstacles and personal equipment, zone and input history. Train the five-second joint distribution of first kill side, shooter survival and site state with player targets for proximity, death, sustained input and a gap. [Review weights](development/quayscore.csv) equalize series, rounds and pauses. Lower Brier is better. Intervals are paired 95% series resamples of fixed forecasts.

| Five-second site state | Pauses | Pine | Quay | Gain interval |
|---|---:|---:|---:|---:|
| Strict | 24,964 | .202242 | .198694 | .002451 to .004744 |
| Strict, nobody holding FIRE or USE with C4 selected in zone | 24,300 | .206576 | .203153 | .002240 to .004705 |
| Strict, C4 unselected | 23,813 | .203398 | .200549 | .001727 to .004067 |
| Map refit | 10,700 | .210160 | .207034 | .000949 to .005082 |
| Team refit | 10,700 | .204875 | .200875 | .002520 to .005469 |
| Extra | 14,264 | .200902 | .198384 | .001000 to .003832 |

Quay improved 46 of 61 strict series. Giving geometry to a different teammate cost .001417, delaying it one second cost .000704 and removing it cost .001054. Swapping personal histories cost .001000. Removing button channels alone cost an uncertain .000343. Restoring opener and trade auxiliaries cost an uncertain .000271. Even the sustained input target scored better without the added input history. With C4 unselected, the gain for predicting a completed plant alone was uncertain (.000198, interval −.000009 to .000408). Most evidence concerns broader site pressure.

[Individual movement](development/quayroute.csv) confirms this pattern. Predict reaching 650 route units of the fixed site alive in continuing preplant play within the five-second forecast, scored at its endpoint. Among players starting farther away, physical geometry improved CT Brier from .034805 to .033677 over 86,443 examples and T from .035437 to .034902 over 93,766. Both beat displaced motion. The first CT score above the .60 threshold was overconfident, averaging .713 with 207 of 367 hits. Keep the target in spectator review.

**Round outcome.** On the same inputs the joint model beat direct-only training on 15-second resolution (.192637 vs .194839). Its advantage over its own direct head was uncertain (.000259). Its standalone round-winner Brier worsened against Pine (.174548 vs .173343). Keep the [phase correction](development/quayearly.csv) for winner odds. After 30 seconds it applies half the difference between late-only and all-pause estimates of support around both sites. Its review gain over Pine wait was .000148, with little gain in the extra panel. Older poses and reassigned support gave similar results.

Replacing Pine with Quay alongside Oak for resolution and keeping phase winner odds within feasible bounds improved 15-second resolution from .187672 to .187192 (44/61 series, gain .000245 to .000713). The combined winner change from .165287 to .165094 remains uncertain (−.000051 to .000445). No claim of a round-win breakthrough or causal effect.

After Pine run quayread16.py with --part 0 through 3 separately, quaygrid16.py, quayroute16.py, quayhand16.py, quaynet16.py, quayearly16.py and quayscore16.py. Run quayview16.py before quaydeck16.py. Three seeds per GPU refit. All panels are overlapping development data. Selection uncertainty is excluded. Both reserves stay closed.

## Reed · Who responds when the carrier is under pressure?

**What preceded a break in input?** [Following the first two sampled C4 inputs](development/reedgap.csv) beyond the original five-second cutoff resolved 1,033 runs that started after an inactive pause. There were 847 nearby personal completions, 41 deaths, 18 early round ends, seven single-sample breaks and 120 live gaps in 111 rounds. The gap definition requires two missing samples while alive, with no plant or end through half a second after the final active sample. The active-at-pause group overlaps these runs.

For each gap compare up to three other rounds in the series still holding input at the same elapsed duration. In the final half second through the last active sample, CTs fired in 28.3% versus 12.8% of cases (difference 8.0 to 22.7 percentage points). A teammate took opposing gun damage in 10% versus 2.5% and died in 7.5% versus 1.1%. Only one operator took gun damage. Much of the excess gunfire was already present half a second earlier. The change relative to that earlier window was uncertain. Operators also had about 15 less HP on average. Global step messages showed no clear excess. Matching leaves major differences in pressure.

Of those still in zone one sample later, 31/78 who deselected the C4 fired over the next two seconds compared with 2/38 who kept it selected. Three versus 22 resumed sustained input. Neither the gap nor the switch establishes intent or what the player perceived. The win difference was uncertain.

**Ten-player GPU test.** Combine the first kill's timing and side, the next kill and opener survival into 29 states. Cross them with seven concurrent site states, then marginalize the 203 paths to forecast resolution within 15 seconds and the winner. Eight player targets include giving and taking firearm damage within three seconds, proximity, death, C4 inputs, opening and being traded. A trade requires the next unique opposing gun kill on the opener within two seconds, all inside the five-second horizon.

[Guard](development/reedcover.csv) adds weapon availability, aim, possible sight through smoke and flash checks, extrapolated firing lines and whether a teammate can cover the same opponent. Turn measurements follow possible step, shot, sight and damage cues. Against a network with these channels zeroed, outgoing gun damage Brier improved from .042206 to .041778 across 51/61 series. Incoming improved from .039909 to .039583. Reversing projected motion cost .000234 on incoming. Removing ally support cost .000150, but assigning that support to the wrong opponent cost only .000007. Exact enemy matching remains unproven.

Removing earlier Oak and Pine cue blocks together cost .002575 on sequence Brier. Shifting those blocks one second cost .000765 and rotating them among teammates cost .001110. Muting the newer turn features had no clear cost. Guard alone scored .386672, behind Pine's directed forecast. [Mixing 10% Guard into Pine](development/reedscore.csv) improved all four refits.

| Development panel | Pine | Blend | Series improved | 95% gain interval |
|---|---:|---:|---:|---:|
| Strict | .371876 | .371286 | 47/61 | .000333 to .000834 |
| Maps | .391592 | .390878 | 15/16 | .000317 to .001042 |
| Teams | .390744 | .389957 | 14/16 | .000494 to .001074 |
| Extra | .363139 | .362308 | 35/45 | .000531 to .001132 |

**Does this predict the winner?** Guard and direct-only training were almost tied (.173950 and .173962). Giving Guard 25% improved the strict sequence score slightly further to .371264 but the interval for the gain over Pine included zero. Trade alone moved from .024658 to .024639. The 15-second blend barely moved from .187192 to .187174.

The clearest winner gain came from [short-handed calibration](development/reedearly.csv). With at most two survivors on either side multiply win log odds by 1.2. Holding Quay's resolution probabilities fixed within feasible bounds improved strict review winner Brier from .165094 to .164895 (gain .000016 to .000378). All three transfer estimates improved. Equal-pause change from .173030 to .172937 was uncertain. Also transferring the 25% blend's winner adjustment reached .164855 but that incremental gain was uncertain and reversed on extra. Use the simpler correction for the next comparison. The role-based correction gave similar results with teammates swapped or earlier poses.

After Quay run reedgap16.py and reedcover16.py. Run reednet16.py then reedguard16.py on GPU. Run reedearly16.py before reedscore16.py, and reedview16.py before reeddeck16.py. Three seeds per GPU refit. Review scores equalize series, rounds and pauses. Intervals resample series with forecasts fixed. Choices followed inspection of overlapping development panels. Both reserves remain closed.

## Shoal · Can team formation tell us when the next fight starts?

**Yes for timing. Keep the previous assignment of participants.** At a routine preplant pause, consider every ordered opposing pair. Estimate the probability of the first unique gun kill in four intervals ending at ticks 31, 63, 159 and 320. Each interval includes no event yet. Add travel distance around obstacles, progress along that route, movement relative to the headings and paths of surviving allies, and opportunities for an ally to shoot at the same opponent. Only poses and history through the pause enter these measurements. [The grid](development/shoalgrid.csv) covers 901,430 live pair observations.

In the earlier Reed blend, leave Guard at 10%. For the remaining 90%, substitute Shoal's first-kill probabilities before and after the one-second mark. Keep Pine's shooter and victim shares inside each window, then apply Larch's conditional replies, trades and survival. Score all 29 outcomes including no unique kill. [Reassigning participants alone](development/shoalscore.csv) worsened strict Brier from .371286 to .372115. Changing timing alone reached .367702. Lower is better.

| Development panel | Reed | Shoal timing | Series improved | 95% gain interval |
|---|---:|---:|---:|---:|
| Strict | .371286 | .367702 | 47/61 | .002272 to .004890 |
| Maps | .390878 | .386412 | 16/16 | .003204 to .005833 |
| Teams | .389957 | .385176 | 15/16 | .003160 to .006436 |
| Extra | .362308 | .358335 | 32/45 | .001853 to .006164 |

Trade Brier improved from .024637 to .024579 and improved on all three other panels. Transferring half the change in log probabilities from the 29-state continuation model improved 15-second resolution from .187192 to .186789 (43/61 series, gain .000220 to .000612). Winner Brier moved from .164895 to .164885 with interval −.000021 to .000043. The useful improvement is in anticipating what happens next.

**What helped?** Strict ordered-pair and time Brier went from .387178 with the new inputs zeroed to .383668 with travel costs and .382619 with formation. Explicit common-target support scored .382633. [With travel and support fixed](development/shoalpart.csv), allied position, heading and movement improved .383562 to .382646. The individual duel's relative motion alone scored .383270. Swapping formation among surviving teammates cost .001441. Training just on kills was competitive (.382310). Adding personal turns after potential steps, gunfire, HP exchange and estimated visibility scored .382900. Swapping or delaying these extra reactions gave similar results. Formation can reveal pressure even when a specific reaction to sound remains unproven.

**Before contact.** [On 18,103 quiet pauses](development/shoalwatch.csv) neither team had a recorded shot, HP decline or sampled possible opposing screen presence in the preceding second. Predicting the first gun kill between one and five seconds improved .119964 to .115301 in 52/61 series. Gains persisted with and without estimated steps. At 45% the first qualifying call per round matched 574/1,036 across 1,802 eligible rounds. Forecast mean was 58.2%, observed 55.4%, median lead to the kill 2.37s. Of 462 misses, 107 were too early. Lead to the first shot may be shorter.

**Can we anticipate a break in C4 inputs?** [Start at the second active sample](development/shoalgap.csv), 125ms after the first detected input following an inactive pause. Update every half second while still active. Predict a live gap or preplant death as in Reed, retaining all other outcomes. At the first run in 983 rounds, state Brier was .120538, estimated sight and geometry reached .113473 and the full fit .113331. Added gunfire, damage and step messages gave no clear further benefit. At 25%, the first alert per round caught 53 of 147 interruptions in 144 calls (34 gaps, 19 deaths). Only 37 hits gave half a second of lead and 17 gave one second. These are spectator diagnostics. The input sequence cannot identify a fake.

**Winner calibration.** Fit a surrogate state model in [three inner series folds](development/shoalearly.csv) for each outer training set. Transferring separate absolute slopes by minimum survivor count regressed from .165096 to .165952. Transferring only the relative difference between short-handed and fuller teams reached .164876. The earlier two-player cutoff was selected on development. A smooth inverse-count alternative reached .164920. With Shoal timing and the learned two-player adjustment, joint Brier improved .468832 to .468366 over Reed. Winner Brier .164876 remained statistically tied with Reed's fixed .164895.

After Reed run shoalgrid16.py, shoalnet16.py, shoalpart16.py and shoalscore16.py. Run shoalearly16.py with --split for strict, maps, teams and extra, then --score before shoalwatch16.py. Run shoalgap16.py separately and shoalview16.py before shoaldeck16.py. Three seeds per GPU refit. Review scores balance series, rounds and pauses. Intervals resample series with fixed forecasts. Comparisons follow development screening and the panels overlap. Both reserves remain closed.

## Tarn · Which fights can still lead to a plant?

The largest improvement came in the 5,173 pauses with at most two survivors on at least one side. Predicting the state at 15 seconds improved from .327656 to .308745 Brier, a gain of .018910 [.013549, .025189]. Across all 24,968 development pauses the gain was .002846 [.001638, .004114], from .186789 to .183944, with 47 of 61 series improving. Round-win Brier moved much less, .164876 to .164803, gain .000072 [.000012, .000132]. Both improved under review and clock weighting on all four panels. These paired series intervals hold fits fixed. Development choices and multiple searches add uncertainty. Both reserves remain closed.

[Early transitions](development/tarnearly.csv) use the existing Shoal forecast over 29 possible outcomes. For each, estimate a plant, an ending without a plant or continued play at five seconds and then fifteen. A projected wipe rules out continued preplant play. Count the opening shooter's death just once when it could also be the next kill. Average the possible outcomes from the pause. The safety adjustment applies half the log probability change from those constraints to Shoalwatch step2. Resolution reaches .184703. The exploratory curve adjustment also applies half the clipped change in plant log odds over North. Reversing coarse engagement time labels still worked about as well for safety. The data support accounting for possible wipes and plants more clearly than they support any particular timing explanation.

### Engagement, return fire and survival

- [Route probes](development/tarnroute.csv) hold a nominated opposing pair fixed using present sight, projected lines and aim. Predict damage within this pair in three time bins through three seconds or none. Straight-line features scored .180538, directed paths .179302, smoothed paths with motion .178658 and distance to a possible clear angle .176423. The last gain was .002234 [.001574, .002872]. Reversing approach speed still scored .176325. A possible ray to a stationary enemy is spectator geometry. A real peek, smoke state at arrival and awareness remain unknown. Of 935 first blocked-pair alerts at .35, 565 matched and 225 gave at least one second of lead.
- [Response model](development/tarnscore.csv) enumerates the opening kill, its time window, all possible next pairs and the opening shooter's survival through five seconds. A direct trade requires the next unique opposing gun kill to take out that shooter within 128 ticks. On 6,375 known openings, adding formation, movement and support improved next-pair timing from .550361 to .546128 against zeroed channels. Lagged and wrong-player controls were close. At the original pause the full replacement slightly worsened sequence Brier from .367702 to .367769. Knowing the opening is a retrospective diagnostic.
- [GPU combinations](development/tarnmass.csv) keep coarse paths and add route direction and recent progress for both players of each ordered pair. First-kill time and identity scored .382189 vs .382869 with straight-line additions, .383008 lagged, .382608 with another ally's motion and .382749 without motion. The cue interaction variant scored .382808. Removing auxiliary supervision scored .381937. Keep the direct comparator.
- Using navigation timing, Pine assignments and an equal average of Larch and Tarn responses with 10% Guard improved the 29-state score from .367702 to .366991 [.000140, .001293 gain]. Map, team and extra gains were .001006, .000698 and .000749. Strict trade .024579 to .024570 and shooter death .036254 to .036245 remain uncertain. Transferring this change through the old prices slightly worsened winner Brier to .164892. The winner improvement above uses the earlier Shoal law. Test the combined model separately.

On the existing development caches run tarnroute16, tarnnet16 then tarnscore16, tarnwave16 then tarnmass16. Run tarnearly16 separately with --split for each panel followed by --score. The two GPU sweeps each used three seeds per configuration. The angle probe was evaluated separately from the GPU route features. All tests are predictive. The demo cannot establish what a player heard or what a different move would have caused.

## Umber · Which firing lanes can open around smoke?

For each living player sample eight directions at 48, 112 and 224 units. Check the floor, approximate access and a ray from the displaced eye to the stationary opponent. Check each ray against the current smoke estimate. Measure aim from both ends, firearm readiness including estimated flash impairment and recent motion toward those endpoints. Repeat in the other direction. This is spectator geometry. It gives potential firing lanes, with no guarantee of a feasible peek, future smoke coverage or perception.

[Single-pair timing](development/umberline.csv) improved from .176423 to .173032 on the 24,968 fixed Tarn nominations, gain .003392 [.002476, .004277]. With matched feature counts, screening individual rays for smoke improved .174717 to .173335. Reversing approach still scored .173318. Geometry and smoke coverage explain more than the movement sign. Among 1,021 first blocked-pair calls above .35, 623 matched and 261 gave a second or more of warning.

### All ten players

The [route sweep](development/umberscore.csv) first added distance to openings along the longer navigation route. The three-model mean improved Brier for the first unique gun kill's ordered pair and time from .382189 to .381577. Cycling the focal player's probe among living allies cost .000462 against Assist. Assigning the helper measurements to another opponent cost .000347. A control without shared actor messages cost .001227. Replacing the latest approach speed with the preceding interval was competitive.

The [nearby openings sweep](development/umbereval.csv) improved this to .380538, gain over Tarn .001651 [.001185, .002117], better in 51/61 series. Smoke screening alone improved .381991 to .381517 with three fractions per direction. The Drive model scored .380820 versus .381779 with the displaced player's probe reassigned. Direct training on the kill target alone reached .380531. With auxiliary supervision Drive improved first gun damage timing and identity from .304046 to .302542. Adding movement conditioned on possible earlier sight, step, shot or damage cues failed to separate reliably from stale or reassigned cues.

For the 29 outcomes, average first-kill timing across Scan, Drive and Direct. Keep Pine's assignment of players inside one-second and later windows, the equal Tarn/Larch reply blend and 10% Guard. Compare with Tarn navigation timing. Each gain interval resamples whole series with forecasts fixed. All panels use development games, overlap and exclude selection uncertainty.

| Panel | Tarn | Umber | Series improved | 95% gain interval |
|---|---:|---:|---:|---:|
| Strict | .366991 | .365903 | 46/61 | .000644 to .001551 |
| Maps | .385406 | .384369 | 13/16 | .000414 to .001597 |
| Teams | .384478 | .382719 | 15/16 | .001200 to .002298 |
| Extra | .357586 | .356276 | 34/45 | .000706 to .001923 |

Strict trade improved .024570 to .024531, gain .000039 [.000023, .000055]. Opener death improved .036245 to .036169, gain .000076 [.000045, .000109]. Both gained on every refit. Moving the exact participants within each side gave .365848 on the sequence. Replacing side probabilities too gave .366388. The benefit depends on how timing and assignment are combined.

[Round transition controls](development/umberflow.csv) update the projected 15-second distribution and separately transfer a stronger plant adjustment into winner odds. Resolve the two estimates within feasible probabilities. With Tarn navigation this scored .183719 for resolution and .164773 for winner. With the nearby openings blend these became .183700 and .164769 against Tarn curve's .183944 and .164803. Both strict gain intervals against curve include zero. Most of the small winner change comes from plant odds. Wipe constraints helped resolution. Substituting training frequencies for predicted opener survival within engagement strata had little effect.

### Does forecasting joint involvement help the winner?

[Pair value check](development/umberpair.csv) selects one quiet nearest pair by step proxy counts then spacing at 24,363 pauses. Model early activity, neither, one, both or a shared opponent within two seconds. Cross with zero, one or two deaths in eight seconds. In hindsight, giving the winner model both outcomes improved .171383 to .165916, including .001079 over knowing losses alone. In advance, averaging over predicted branches scored .171373, gain .000010 [−.000234, .000270]. This failed to improve reliably on the matched direct model. Future branch information stays out of all prospective forecasts.

Run umberline16, umbernet16 and umberpeek16 on the Tarn caches. Run umberflow16 and umberpair16 with --split for each panel, then aggregate with --score for flow and no arguments for pair. Pair also needs umberview16. Run umberscore16, umbereval16 and umbercall16 in order. No external confirmation or validation games entered the experiments.

## Vale · Which player can answer, and what access would the team lose?

[Round value](development/valeflow.csv) improved slightly when we charged the projected casualties for the change in their access to a bombsite over the last second. Reconstruct Umber's distribution over opening pairs inside each of 29 branches. Allocate Guard proportionally, remove the projected victim and any lost opener, and compare the anticipated losses with a uniform allocation among living teammates. Keep the same site focus and roster for the preceding second. Give extra weight to access the team cannot replace from its next closest player. The exploratory pace_safe adjustment also includes 7.5% of the current site value when both sides have at least three alive.

Strict review winner Brier improved from .164769 to .164717, gain .000052 [.000013, .000093], 37/61 series improving. Clock gain .000031 narrowly includes zero. Map, team and extra review gains were .000014, .000020 and .000052. Under the same static adjustment, using a different living teammate cost .000111, using the preceding second cost .000058 and allocating by enemy range cost .000031. These development panels overlap. Series intervals hold fits and exploratory choices fixed. Neither reserve was opened.

[Route sensitivity](development/valecheck.csv) matters. Capping each correction at one percentage point retained .000038 gain [.000011, .000065]. Skipping pauses when any route changed by over 335 units retained .000028. Skipping changes exceeding displacement by over 100 units retained .000018. Both skip intervals include zero. Route access can jump as a player changes navigation nodes. The impact of an actual intervention remains unknown.

### Who can return fire?

- [Nearby openings](development/valescore.csv) used Umber first-kill timing and original actor shares throughout. Inserting smoke-filtered potential angles, movement, readiness and alignments into Tarn's second-kill model improved Brier for the ordered second pair from .167415 to .166877 across 24,968 pauses. The gain was .000538 [.000277, .000805]. Gains remained positive across the three refits. Removing first-event supervision cost .001431 and removing shared actor messages cost .000633. At 6,375 known openers, second-pair and timing improved .546128 to .543281. This last test reveals the opening pair and time window.
- [Crossfire geometry](development/valeline.csv) asks whether another opponent K could cover the spot from which I might shoot J. Among candidates that actually produced the opening kill, 45/101 were traded with a ready guard at least 60° away, versus 189/1,920 with no ready guard. This selection uses future labels. Before the opening, only 65 of 370 first alerts at .10 correctly called a trade and nine gave a full second of lead before the opening kill.
- [Specific guard links](development/valefit.csv) adjust the odds of K killing I and I killing K separately for both response times. Remove J from play. Compare these links with pooled coverage, wrong guards and earlier readiness. Exact links scored .050987 for the ordered trade against .050931 for Drive. Pooling scored .050976. Only substituting pooled assignments scored .050920, an uncertain improvement. Among 571 known trades with multiple possible respondents, pooled top-choice error was 22.15% against 23.92% with reassigned guard cues and 22.23% with the extra channels zeroed. Keep the simpler prospective model.

Run valeline16 on the existing development caches, then valenet16 and valerelay16, followed by valescore16 and valefit16. Run valeflow16 with --split for each panel then --score, followed by valecheck16.

## Wake · Who will survive near the objective in five seconds?

[Forecasting each living player](development/wakefit.csv) improved the team's five-second position forecast. At the pause we freeze the focus site. For each of the ten slots the model predicts five alternatives for a living player. They die, survive a plant or round end, stay alive away from both sites, survive within 650 route units of the focus, or survive near the other site. Death takes precedence. Feed the expected counts for both teams and the carrier's probabilities into the team model. Integrate over the opening kill, timing, follow-up and survival branches. Future positions supply training labels only.

| Review panel | Original joint model | With player forecasts | Series improved | 95% gain interval |
|---|---:|---:|---:|---:|
| Strict | .198476 | .195501 | 53/61 | .002276 to .003708 |
| Maps | .203863 | .201649 | 15/16 | .001349 to .003113 |
| Teams | .200431 | .198068 | 14/16 | .000838 to .003613 |
| Extra | .196996 | .194378 | 36/45 | .001598 to .003648 |

These are **seven-state site Brier scores**. Four continuing pauses had no usable future pose. On 24,964 strict pauses, route smoothing alone scored .198356. Training on the five player alternatives scored .197570. Feeding those estimates forward without allowing team errors to update the link scored .195713. Training the entire network together scored .195501, including a plant Brier improvement from .007818 to .007463 versus the original joint model. There was a cost to predicting individual trajectories. Their five-way score worsened from .257126 to .257685 when we fed the estimates forward. In the version with separate outputs, averaging the two estimates of focus proximity helped (.053104 to .052954), but averaging death estimates hurt (.044191 to .044292).

[Engagement sequence](development/wakescore.csv) improved when we replaced the Guard component of Umber with a model using potential openings, teammate counterfire and changes in access. This component carries 10% of the probability. The strict 29-state score improved from .365903 to .365698, gain .000204 [.000097, .000312]. Map, team and extra gains were .000430, .000271 and .000036. The last interval crosses zero. Giving each player another teammate's opening opportunities cost .000090 [.000036, .000146]. Shifting access back one second, removing historical cue blocks or changing training weights had little effect. Second-kill incidence improved .063139 to .063007. Trade and opener survival gains remain uncertain. Adding the five-second player forecasts changed the combined sequence score only slightly, to .365679.

### What carried through to winning?

The new network scored .173785 for the winner against .173931 for a matched model trained only on terminal outcomes. The gain interval spans −.001213 to .001579. Applying a quarter of the change in log probabilities for the six continuation outcomes to Vale worsened .164717 to .164803. A better intermediate forecast alone did not solve the round.

[Exposure and access](development/wakeflow.csv) gave a smaller but more consistent win improvement. Keep Vale's projected losses. Give extra weight to a player's recent change in access when a nearby move could enter a ready opponent's line of fire. Estimate exposure over 24 smoke-filtered offsets. Skip both adjustments when the carrier is in a plant zone without the current C4 input proxy. This exception was selected during exploration. The score uses spectator positions. It cannot tell a player where someone is waiting.

- Review win Brier improved from .164717 to .164623 across 24,968 strict pauses, gain .000094 [.000033, .000156]. Clock Brier improved from .172741 to .172661. Review gains across map, team and extra refits were .000134, .000132 and .000059. The extra interval includes zero.
- Removing the zone exception still gained .000071. Limiting the incremental change to one percentage point retained .000044. Rotating the entire access term across teammates cost .000090. Rotating only exposure or using older motion was inconclusive. Accounting for a further casualty in the branch on its own did little. Of 36 changes to the predicted winner at 50%, the new model got 16 right.
- In PARIVISION vs Vitality on Inferno, round 18 at 110 seconds, T went from 53.8% to 63.6%. T2 killed CT1 just under a second later and T won. In Falcons vs Spirit on Mirage, round 16 at 45 seconds, T fell from 94.2% to 85.2%. There was no unique opening gun kill in five seconds and T won. Both are retrospective examples.

[Route test](development/wakeroute.csv) used 18,846 preplant pauses with a carrier outside the zone. Forecast the first zone flag for that same carrier in three time windows through five seconds or no flag. Averaging nearby reachable navigation centers improved .060867 to .059859 [.000533, .001512 gain]. Filtering across time gave back .000642 of that gain. Combining raw, straight-line and filtered distances scored .059278 overall but regressed on Nuke from .058129 to .063418 in all eight series. Separate floors can be close in space.

Run wakeroute16 on the existing Vale caches. Run wakenet16 and wakesite16 in sequence on one GPU, then wakescore16 and wakefit16. Run wakeflow16 separately. These are overlapping development panels, with series resampling conditional on the chosen fits. Intervals omit model selection. Both reserved pools remained closed.

## Yarn · Who arrives together, and when does that matter?

[Round forecasts](development/yarnflow.csv) improved when we combined three spectator estimates. Check whether a teammate could challenge the opponent covering a nearby opening. Compare progress toward the site with pressure on each side. Give extra credit for progress when another living teammate generated a step within 1,100 units of a living opponent in the preceding second. Discount that credit if the moving player is exposed. Keep Wake's exception for a carrier in the zone without the current input proxy. These choices came from development experiments.

| Panel | Wake review | Yarn review | Series improved | 95% gain interval |
|---|---:|---:|---:|---:|
| Strict | .164623 | .164425 | 40/61 | .000054 to .000350 |
| Maps | .167251 | .167057 | 11/16 | .000020 to .000344 |
| Teams | .166720 | .166540 | 11/16 | .000019 to .000344 |
| Extra | .162760 | .162476 | 30/45 | .000093 to .000487 |

Strict clock Brier improved .172661 to .172535. All eight point estimates and their paired series intervals favored the one-second version. The two-second version was close at .164436 for strict review. Within that version, substituting emissions two to four seconds earlier cost .000095 and using the mover's own steps cost .000095. Using a fast teammate within range cost only .000033 [−.000029, .000106]. Movement explains much of the signal. The step proxy cannot establish audibility, deception or a deliberate response.

[Robustness checks](development/yarncheck.csv) found a larger gain at the first eligible clock of 1,811 rounds, .219191 to .218381 [.000352, .001292 gain]. Across all strict pauses log loss improved .485303 to .484759. Limiting each probability change to one point reduced the Brier gain to .000073 and its interval included zero. Classification error at 50% barely changed, 26.89% to 26.89%. The panels overlap. Intervals condition on fixed fits and omit model selection. Both reserved pools remained closed.

### Predicting player counts

[Five-second forecasts](development/yarnscore.csv) use the ten player probabilities to estimate the full distribution of nearby survivors on both sides. Remove the state for a survivor after plant or round end, then convolve the remaining presence probabilities within each team. This assumes independence and leaves some terminal deaths in the denominator. Estimate the carrier's arrival separately, allowing for reassignment. If the carrier arrives, the other Ts must at least match the CT count for a T majority. Use those probabilities to adjust the four continuing site outcomes inside every fight branch. Preserve the branch's total continuing probability.

- The full adjustment improved seven-state Brier from .195501 to .190490 on 24,964 strict pauses, gain .005010 [.003575, .006479], 50/61 series improving. Gains on maps, teams and extra were .005303, .004742 and .004394. Assigning the carrier role to another living T in this calculation scored .197922. Removing the majority calculation scored .191540. Rotating historical cues made little difference.
- Explicitly training the count distributions scored .190630 overall. It reduced CT count Brier on continuing plays from .378042 to .374129, while the full adjustment alone worsened it to .380530. T count Brier improved from .195621 to .191378. Keep count supervision for interpreting formations. No clear gain emerged for trade timing or the combined 29-state fight.
- [Round value](development/yarnvalue.csv) averaged win estimates over 203 combinations of site state and engagement timing, follow-up and opener survival. Strict Brier improved .171856 to .170994 against a matched direct model, but engagement alone reached .171057. The difference of .000063 spans −.000169 to .000300. Even with hindsight, supplying the actual site outcome on top of the actual fight gained just .000082 [−.000271, .000435]. The stronger spectator forecast remains preferable.

[Carrier recovery](development/yarncarry.csv) covered 19,028 pauses with another T alive. The five-way forecast of release or death followed by successful replacement or failure scored .149839 against .150244 with Wake risk alone. Among 548 known living releases with a surviving replacement, we identified 412 recipients versus 391 by nearest teammate. Before knowing any release happened, the first 20% calls identified 59/114 correctly, with 21 giving a second of lead before pickup. After a prospective carrier death, only 19/451 calls at 2.5% matched the specific replacement. Winner gains remained uncertain.

Run yarnnet16 on the Wake caches, then yarnscore16. Run yarnpay16 before yarnvalue16 and yarnflow16 before yarncheck16. Yarncarry16 uses the earlier held Wake predictions. All models and comparisons use development games.

## Zephyr · Can we predict the return shot and the trade?

[Specializing the forecast](development/zephyrfit.csv) helped most at a player's first possible screen contact after an ally was hit. Predict one of sixteen 125 ms windows or no qualifying shot, then a response including a possible trade, then survival and round winner. This gives 340 combinations. At each update, sum over future events and compare with direct estimates of the same outcomes. The broad model trains on eligible helpers including those with no apparent contact. The specialists train only where the screen estimate is positive. Average three specialists using current aim, shared observations and tracking.

| First eligible screen contact per round | Broad timing Brier | Specialists | 95% gain interval |
|---|---:|---:|---:|
| Strict · 1,131 rounds | .750589 | .727372 | .013697 to .032937 |
| Maps | .746190 | .722601 | .013059 to .034067 |
| Teams | .753304 | .717899 | .023484 to .049888 |
| Extra | .756454 | .730130 | .007631 to .044670 |

Against Yarn's strict .766121, the timing gain was .038749 [.028247, .049518]. At those same pauses the specialists improved trade Brier from .109937 to .102920 and damage to the original attacker from .202819 to .186326 against the broad network. Adding shared teammate sight and fire to individual aim alone improved return damage .189590 to .185248. The gain for trading from that addition alone was uncertain.

[The broader comparison](development/zephyrscore.csv) spans 238,905 updates, including 5,507 with estimated contact. Among those 5,507 the broad network's timing Brier went from .780675 with basic flags to .737069 with geometry. For the specialists, using another teammate's prior sight flag cost .021861 versus the observer's own flag. Doubling its age cost .020047. Immediate shot prediction was competitive with ridge regression. The specialist's win Brier of .182678 was worse than ridge at .166646. Averaging the predicted paths also failed to beat the direct trade estimate reliably. Keep the specialized models for replay timing and response.

### What predicts the round?

[Opening routes](development/zephyrstart.csv) offered a useful control for the apparent footstep signal. Exactly ten seconds after freeze end, measure a defender's two-second progress toward the current focus site if a different living defender was within 1,100 units of a living attacker at one of four recent samples. Discount exposure to a ready angle. This version uses proximity and movement without requiring a step. It improved on Yarn early but lost at 15 seconds. Against no step term, the remaining predictive value of Yarn's step term after projecting from equipment, map and spawn was .000501 [.000034, .001023]. Including formation and movement reduced the residual gain to .000282 [−.000140, .000762].

[At later clocks](development/zephyrflow.csv), the spectator model discounts access for players facing within 25° of a recent opposing step with at most 128 units of vertical separation. It credits a different teammate of the emitter outside the opponent's 45° arc, and gives extra weight to allied progress when the emitter made none. Requiring an actual change of aim weakened the result. Distributing the eligibility counts equally over the corresponding side retained much of the benefit. This leaves hearing and the role of a specific player unresolved.

[Combining the two rules](development/zephyrblend.csv) improved winner probabilities. At ten seconds replace Yarn's step term with the defender rule. Use the later-clock model elsewhere. We tried both .08 and .16 for the movement coefficient.

| Strict development | Review Brier | Equal-clock Brier |
|---|---:|---:|
| Yarn | .164425 | .172535 |
| Facing and teammate adjustment throughout | .164214 | .172421 |
| Opening rule at .08 | .164204 | .172413 |
| Opening rule at .16 | .164109 | .172369 |

The .16 version gained .000316 [.000128, .000521] for review and .000166 [.000042, .000294] per clock over Yarn. Review gains were .000200 on maps, .000166 on teams and .000409 on extra. The first two intervals include zero. The facing adjustment alone reduced review calibration error across ten bins but increased equal-clock error from .01459 to .01541. These are exploratory results after over 600 related variations. Series intervals condition on selected fits. Development panels overlap and neither reserved pool was opened.

Run zephyrgrid16 and zephyrview16 after Yarn, then zephyrnet16 and zephyrlens16 sequentially on the GPU. Run zephyrscore16 and zephyrfit16. Separately run zephyrstart16 and zephyrflow16 before zephyrblend16. All detailed replay records remain local.

## Arbor · Who follows up on a hit?

[At regular preplant pauses](development/arborflow.csv), start with a gun hit in the past second. The attacker is still alive and the victim has at least one living teammate. Forecast the first exchange of gun damage between that attacker and any of those teammates over three seconds. There are eight directed pair slots and a no-event outcome. Other fights may happen first. This is a spectator model.

On 2,295 strict development pauses the static model scored .363392 Brier. Projecting both players a quarter and half second forward with wall and smoke tests improved it to .356242, a gain of .007150 [.001677, .012646]. Reversing movement scored .362243 and moving the tactical features to a different helper scored .363236. Gains over static were .011519 on maps, .011851 on teams and .009783 on extra, with positive series intervals. Adding longer probes with either actor held still scored .354391 but those probes omit smoke and helped less on kills. The short projection's first gun kill gain was .003655 [−.000099, .007420]. Feeding the change in net predicted kills into Zephyr's winner model worsened review Brier from .164109 to .164134. Keep Zephyr for round wins.

For example, Aurora vs FURIA on Inferno, round 11 at 70 seconds. A CT killed a T 12 ticks earlier. A second T had no estimated view in either direction with that CT at the pause. Projected lines opened at 16 and 32 ticks. The predicted chance of that T hitting first rose from 32.9% to 57.3%. Damage arrived at tick 18 and the trade at tick 28. T won. Just 12 of 180 calls above the 40% threshold were correct with a full second of lead.

### Competition among eligible teammates

[The player forecasts](development/arborscore.csv) use 88,609 injury updates from impact through one second later. One to four eligible helpers had been quiet for half a second through impact and remained alive without shooting or taking opposing gun damage. Predict the next two seconds or through round end. The first qualifying shot can target anyone. It must precede personal gun damage and death. Identify a unique helper in ticks 1–8, 9–32, 33–64 or 65–128, with ties and absent shots in the outside class. Counterdamage to the attacker also requires a unique first qualifying helper. Trade requires killing the attacker after that attacker kills the ally and within two seconds of the loss.

The pool combines individual Zephyr clocks under independence, substituting specialists for helpers with possible sight. Joint trains a team model for the 17 shot states and nine responses, prioritizing trades over return hits, then any eligible helper death and round winner. It averages over all 153 paths. We score its direct forecasts separately. Mix gives equal weight to the pool and joint model. After inspecting contact results we also tried Switch. It keeps the pool when any helper has estimated sight and otherwise averages it with a direct model that averages helper representations and omits feedback from the group to individual scores.

| Strict development Brier | Pool | Joint direct forecasts | Mix | Switch |
|---|---:|---:|---:|---:|
| Shooter and time | .459327 | .459173 | .457526 | .456995 |
| Shooter | .398109 | .396150 | .395274 | .395004 |
| Counterdamage | .153166 | .153603 | .152718 | .152518 |
| Trade | .079006 | .078968 | .078470 | .078493 |
| Any helper death | .089699 | .091394 | .089879 | .089852 |
| Round winner | .161616 | .167690 | .162936 | .161775 |

Switch improved shooter and time by .002331 [.001741, .002899] over the pool. The refit gains were .002110 on maps, .002302 on teams and .002716 on extra. Trade gains were less certain on maps and teams. The replay uses the original Mix. Among 3,773 pauses with multiple helpers, possible contact and a subsequent unique shooter, Mix identified that shooter 85.8% of the time versus 62.2% for nearest to the ally at injury and 85.7% for the pool. This conditional accuracy excludes non-events.

On 5,202 possible-contact updates, reassigning the added sight geometry to another eligible player where possible worsened Joint's shot score by .013492 [.009594, .017526]. Across all updates, blocking team messages improved the shot score by .000552. Linking shooter and responder improved prediction of the same person doing both by .000822 over removing that link. Collapsing the four time windows in the link helped further. Integrating over the chain improved joint death and winner Brier from .455494 to .454306 versus direct multitask training, but the model trained only on the end state scored .453913. The pool still led on winner alone. Results here use different observations from the regular clock forecasts above.

[Cover and gunfire](development/arborview.csv) give a separate test of movement. With 3,971 unchanged rosters, obstruction from the injured player's current eye to a target's last observed pose improved two-second death prediction by .003532 [.001871, .005108] over mirroring that player's horizontal movement. After refreshing contact geometry, the extra gain was .000704 [−.000044, .001485]. In 608 matched pairs, quiet helpers returned damage 33 times each whether the injured player had just fired or stayed quiet. See the [replay notes](REPLAY_COACH.md) for missed calls and lead times.

[At ten seconds](development/arborstart.csv), the defender movement rule gained .000608 [.000017, .001184] over Relay on 1,808 rounds. Of this, .000561 came from 988 rounds with more defenders near the designated site at both 10 and 20 seconds. Rounds newly gaining that edge contributed about zero. These endpoints cannot establish continuous control. Future positions are used only to explain scores after prediction.

All intervals resample series with fitted predictions held fixed. Development panels overlap. Selection uncertainty, perception, intent and causal effects remain unresolved. Both reserved pools stayed closed. After Zephyr, run arborgrid16, arbornet16 on CUDA, arborpool16, arborscore16 and arbordeck16 in order. Run arborflow16, arborview16 and arborstart16 separately. Detailed predictions and replay cards stay local.

## Birch · How much help can the team still offer?

[Combined winner forecasts](development/birchblend.csv) improve strict development review Brier from .164109 to **.163941** on 24,968 preplant pauses. The paired gain is .000168 [.000065, .000274] over Zephyr. Equal-clock Brier improved from .172369 to .172255 [.000045, .000189 gain]. This is a small improvement in probability estimates. Review log loss fell from .484105 to .483681, but classification error rose from .266170 to .266486 and ten-bin calibration error rose from .01410 to .01450. Of 76 changed picks, 38 were correct.

| Development refit | Review gain | Equal-clock gain |
|---|---:|---:|
| Maps | .000202 | .000089 |
| Teams | .000201 | .000091 |
| Extra | .000119 | .000115 |

The extra review interval includes zero. The panels overlap, and the intervals resample series with all fits fixed. The two rules were selected after hundreds of exploratory tests. Both reserved sets stayed closed.

- [At ten seconds](development/birchstart.csv), credit a defender's access to the focus site when a different defender can still reach the other site. Compare this product with two seconds earlier, gated by danger and teammate proximity. The local winner gain of .000522 fell to .000044 without Mirage. Individual motion improved sustained site coverage prediction from .06921 to .06523. Only 46 of 117 calls at 80% matched. Evidence that step reports triggered a rotation was weak.
- [At later pauses](development/birchflow.csv), weight site access by each player's predicted first-death risk and the change in enemy readiness and alignment between forward and reversed motion. Also weight recent progress by exposure of the most threatened other teammate. The combined gain over Zephyr remains .000152 without Mirage. A static threat score was competitive. These are spectator estimates and the directional adjustment can be negative.

[After an injury](development/birchlife.csv), predict death in the first half second, then through two seconds if still alive. For each interval estimate the chance of a trade after death. Predict the winner within all five outcomes, including survival, then average. All 31,582 held updates use only estimated shared information. Trade Brier improved from .060495 with direct regression to .059695 [.000484, .001111 gain]. All four refits had positive intervals. Untraded loss improved from .178117 to .176929. Removing support geometry raised it to .178816 and dropping extra sound and fire counts raised it to .178902. Winner Brier was .159436 versus .159334 direct. This is a different sample from regular pauses.

Run birchstart16 and birchflow16 after Arbor, then birchblend16. Run birchview16, birchlife16 and birchdeck16 for player review. Keep all replay data local.

### Birch · Timing the next two fights across all ten players

[GPU comparisons](development/birchscore.csv) evaluate every legal opposing pair on each regular pause. Extrapolate horizontal movement over the last quarter second, stopping on a blocked eye or torso step. Test both moving, either player fixed and both reversed. At ticks 8, 16, 32 and 64 estimate how smoke, sight lines, flash duration and gun clocks affect each player's opportunity. Track the best aligned teammate against the same opponent and whether the two lines open together. These spectator features assume fixed smoke and orientation.

The strict damage score improved from .302831 with the added inputs zeroed to .302376 with the projected lines alone. Adding simultaneous teammate support weakened it to .302582. Permuting the moving player raised it to .303103. Removing messages between contests involving the same actors worsened first kill Brier by .001399 [.000686, .002160]. Adding step, fire, contact and injury responses showed no clear advantage over earlier or reassigned cues. The first-kill ensemble's .380447 was close to Umber's .380538.

The best strict sequence result combined equal parts of the previous and new timing forecasts and equal parts of the previous and new conditional replies. Keep previous player assignments within each window and Wake's 10% contribution. Average over all possible first kills before scoring. The 29-state score improved from .365698 to .365452 [.000032, .000453 gain]. Refit gains were .000270 on maps, .000156 on teams and .000337 on extra. The first two intervals include zero. The main gain came from forecasting whether a second kill happened. Direct trades and first killer survival had uncertain gains. Replacing both timing and assignments outright with the new model worsened the score to .366257. Applying a quarter of the implied change in win probability left Birch's review Brier effectively unchanged at .163941.

Run birchgrid16, then birchnet16 first without arguments and again with `--reply`. Run birchscore16 after birchblend16. All runs use development data only.

## Cedar · Which defender will be there in five seconds?

The strongest tactical gain came from connecting individual survival and access to the team forecast. Fix the site closest to the C4 carrier by route at the pause, using attacking concentration if the C4 is down. Track the nearest living CT even if far from the site. Five seconds later, record who is closest within 650 route units, whether the original defender is alive, or whether the bomb was planted or the round ended. Ties use slot order. A change of nearest player can happen without either crossing the boundary. It does not imply an organized handoff.

### Forecasting a replacement

[GPU comparisons](development/cedarscore.csv) use all ten players and average over 29 possible fight outcomes and eight coverage states. The fight includes engagement timing, a return kill or trade, and survival. The two outcomes share a five-second window, so their order in the calculation says nothing about which occurred first. The linked model uses the predicted chances of each CT dying or reaching the site to adjust the team distribution and probable replacement. None of those future events are given at inference.

On 24,964 known development pauses with equal weight, the direct model scored .393869 on the eight states. Learning the joint distribution alone worsened Brier to .397436. Adding the individual probabilities improved it to .379586, a gain over direct of .014283 [.012015, .016480], positive in 55 of 61 series. The gains in the map, team and extra refits were .014863, .014273 and .014383. Brier for the actual replacement including no change fell from .154605 to .147326. Only 313 observations had a different nearby defender and a dead original defender. The gain on that binary event alone was uncertain at .000118 [−.000004, .000236]. Lagged or reassigned cue histories were competitive with the unlinked joint model.

Birch still predicts the 29 fight outcomes better with equal clock weight, .328383 versus .343611. Using Birch probabilities in the new model improved its round-win estimate from .179964 for its direct head to .179538. Applying a quarter of this change from the chain to the stronger existing winner forecast yielded no gain. Keep the linked model for coverage analysis.

### Where momentum points

[Opening routes](development/cedarstart.csv) compare reachable destinations at four travel distances with motion and aim. At 10 seconds, sustained presence requires the CT to be near the chosen site in at least 16 of 20 subsequent half-second samples including the last sample. Strict Brier improved from .06523 to .05473. Of 318 top calls over 80%, 272 met the criterion. Ancient had only 8 of 14. When another defender had a recent possible sight, footstep or gunfire cue, the model improved two-second approach predictions from .16792 to .14718, with no clear gain for first damage.

[All ten players](development/cedarroute.csv) were evaluated across regular preplant pauses. Five-second presence Brier fell from .05939 to .05588 against a simpler route model, beating static destinations (.05752) and reassignment to a teammate (.05734). Wake alone was stronger at .05024. A half mixture helped CTs from .05624 to .05505 but yielded only .00005 improvement overall. [Defender entries](development/cedarflow.csv) isolate players starting outside 650 while another CT is already inside. Entry Brier improved from .090799 to .087440 across 25,690 opportunities. Estimating pressure on the current holder added little.

### What transferred to winning

[Winner results](development/cedarblend.csv) combine the opening adjustment for sustained coverage with later changes in predicted CT presence and a pressure correction. For the strict split, training excludes the event, both teams and map. With equal weight per series, round and then pause, Birch to Cedar both improved round-win Brier from .163941 to .163512, gain .000429 [.000184, .000679]. Log loss fell from .483681 to .482917, ten-bin calibration error from .01450 to .01407. Of 404 changed picks, 213 were correct. Equal-clock Brier improved from .172255 to .171875 on 24,968 pauses. At the opening alone calibration deteriorated from .01953 to .02610.

Review gains were .000399 on maps, .000186 on teams and .000088 on extra. The latter two intervals include zero, as does the gain without Mirage. Rotating entrants' motion in the pressure correction gave .163513. The simpler body control scored .163507. The model benefits from estimating coverage, but these tests cannot establish how responses to a cue change the winner. The overlapping development panels informed many choices. Paired 95% series intervals hold forecasts fixed and omit selection uncertainty. Validation and independent confirmation stayed closed.

After Birch, run cedargrid16, cedarnet16 and cedarscore16. Run cedarstart16 before cedarpaths16 and cedarroute16, then cedarflow16 and cedarblend16. Run cedarview16 before cedardeck16. All 25 three-seed GPU archives reproduced byte for byte.

## Aspen · Who reaches the bombsite and who survives the trade?

### What improved the winner forecast

Keep **Travel** from [attacker possession](development/aspenflow.csv) as the next development reference. Strict round-win Brier fell from .163512 to .163121 under review weights across 24,968 preplant pauses. The gain was .000391 [.000163, .000627], positive in 43 of 61 series. Equal-clock Brier fell from .171875 to .171522. With Mirage and Ancient both omitted the review gain remained .000431 [.000136, .000726]. Gains in the overlapping map, team and extra refits were .000381, .000342 and .000478 under review weights. Each of those three pointwise intervals excluded zero.

There is a cost. Ten-bin calibration error rose from .01407 to .01518. Only 155 of 309 changed picks were correct. The intervals for log loss and classification error include zero. Review weighting balances series, rounds and pauses. Strict training excludes tournament, both teams and map. These are development results after searching over 500 adjustments. Paired 95% series intervals condition on selected forecasts. Validation and independent confirmation remain closed.

Travel asks whether a player who can get the C4 to the focus site has support. While carried, compare predicted five-second possession there with the best other attacker's current access. When loose, estimate access to the last observed release point and compare the resulting possession forecast with Wake. This point can differ from where the C4 came to rest. Add a correction that dampens the change from static to movement-based win estimates. The negative coefficient is predictive. It gives no reason to tell players to stop moving. Using the opposite site for support hurt, but two-second-old escort positions nearly tied current ones.

In FaZe versus MOUZ on Nuke, round 2 at 85 seconds, T4 began 697 route units away. Five seconds later T1, T3 and T4 were inside 650 with no CT there. T won. The forecast rose from 67% to 79%, mostly from the static correction. In The MongolZ versus Vitality on Mirage, round 5 at 100 seconds, T4 was 120 units away in a 1v1. T retained possession nearby but lost. The missing escort accounted for most of the drop from 54% to 40%. Both examples use spectator information.

### Forecasting one defender among five

[GPU results](development/aspenscore.csv) combine reachable destinations for all ten players with per-defender distance distributions at five seconds. Given continued play before a plant, each CT can die, be outside or occupy one of four bands ending at 175, 325, 475 and 650 route units. Integrate the probability each is closest using independent positions and uniform ordering inside each band. The learned network can correct this prior. Three-point quadrature matched explicit enumeration of all 7,776 assignments for each of 15 roster and starting-defender combinations.

On 24,964 known clocks, direct supervision with the new distance prior reduced eight-state Brier from .379586 to .365498 [.011067, .017043 gain]. Gains in map, team and extra refits were .013929, .011887 and .011256. Joint fight training with identical inputs scored .366892. Its static destination, wrong teammate and reversed controls scored .371437, .372388 and .372717. Swapping, lagging or removing the selected cue histories had little effect. The nearest-player score fell from .325857 to .312955. Mixing individual probabilities half and half with Cedar's previous blend improved CT presence from .055052 to .053172 in 60 of 61 series.

[Opening histories](development/aspenstart.csv) give a separate online test. Remember the anonymous defender and physical site across earlier completed rounds of the same demo. This improved prediction of sustained CT presence by .003131 [.001645, .004764]. At the 80% threshold, 308 of 350 top calls were correct, versus 266 of 312 after reassigning the history. Team coverage across both sites and round outcomes showed no reliable benefit.

### What happens when the first gun kill removes the closest CT?

The [combined estimate](development/aspenjoin.csv) multiplies Birch's ordered first-kill, timing, response and survival law by the estimated probability of continued play and replacement given death. Treating those factors separately is an approximation. There were 192 pauses where that CT died first and another CT covered the focus at five seconds before a plant or round end. In 16 cases the next gun kill directly traded the opener within 128 ticks. In 160 cases the opener lived through five seconds. Replacement need not involve a trade or even new movement.

Above 5% risk, 89 of 800 pauses matched, near the predicted 11.1%. Swapping victims, shooters or the replacement candidate hurt their respective forecasts. Changing only the coverage model from Cedar produced an uncertain .000028 event gain. [Winner comparisons](development/aspenprice.csv) found no clear incremental value for a predicted handoff. Adding the change in the entire neural continuation estimate hurt Brier by .000345. An opening equipment correction reached .163009 but reversed direction without Mirage and Ancient.

With Cedar available run aspennet16, aspenscore16 and aspenjoin16. Run aspenstart16 and aspenflow16 before aspenprice16. The player review runs aspenview16 then aspendeck16.

## Rowan · What changes after seeing earlier rounds?

### A larger improvement in round prediction

Keep the [online estimate](development/rowanblend.csv) as the next development reference. Strict review Brier fell from **.163121 to .161618** over 24,968 pauses. Improvement was .001503 [.000817, .002242] across 61 series, with 45 improving. Log loss fell from .482442 to .478430, ten-bin calibration error from .01518 to .00996 and weighted accuracy rose from 73.48% to 73.93%. Of 633 changed picks, 375 were correct. When Aspen predicted 40–60%, Brier fell from .24672 to .24446.

| Development panel | Review gain | Equal-clock gain |
| --- | ---: | ---: |
| Strict | .001503 | .001588 |
| Maps | .001935 | .001689 |
| Teams | .001828 | .001532 |
| Extra | .001191 | .001355 |

Strict training excludes the event, both teams and map. The model can update its estimates using earlier completed rounds of the same demo. Review gives equal weight to series, then rounds, then pauses. Each of these eight pointwise paired 95% series intervals excluded zero, including the equal-clock change from .171522 to .169934. The refits overlap. The intervals condition on predictions and ignore extensive development searches. Neither reserved pool was opened.

Two changes contributed. [Current roster strength](development/rowanflow.csv) alone reached .162599. It adjusts Aspen Travel for numbers, equipment, the healthiest remaining player and available C4 backup. [Prior rounds](development/rowanstart.csv) alone reached .162174. For every living player with equipment below 3,000 at earlier preplant pauses, accumulate expected minus observed deaths over the next five seconds. Take the T total minus the CT total, retaining the sign of each side through halftime. Multiply by .1 and divide by 20 plus summed Bernoulli variance. Add that offset to the current roster estimate and clip to the existing resolution limits. The offset resets every demo, is zero in round one and is constant throughout each round. Sequential replay and perturbations of future labels verified update timing.

Team-average equipment worked about as well as individual equipment. Even reassigning risk within the team retained most of the gain. The evidence supports adjusting predictions to local conditions. It cannot establish individual skill or the causal value of a particular guard. The combined gain was .001773 without Mirage and Ancient, but the forecast worsened on Anubis and Overpass. Review calibration error rose from .02222 to .02437 on the map refit and .02056 to .02324 on the team refit. Increasing the earlier-round offset by half gave .161326 but its incremental interval included zero.

### Who collects the C4 and who arrives with it?

The [GPU and candidate comparisons](development/rowanscore.csv) distinguish the first pickup during five seconds from possession at the five-second checkpoint. Use the last unresolved release as a marker. It may be some distance from the item. On 5,199 loose clocks there were 1,175 pickups. The network combines all ten players' location and survival predictions with competition among the five attackers. It predicts possession outside the site, arrival alone, arrival with support, no holder, plant or round end. Support means another T within 650 route units of the focus site. When several qualify, name the nearest one to the focus.

- First collector Brier including no pickup was .27485 with the joint network, .29031 with fixed marker motion, .28661 with older motion and .28928 with a different player's motion. Removing the extra marker inputs and distance prior cost .07334. Selected cue-history controls were competitive.
- The candidate logistic model scored .26538. It uses heading, speed and closest approach under constant velocity. Combining it equally with the mean of direct and joint networks reached .26164, gain .00373 [.00086, .00666]. The gain on each refit exceeded .0044. At 70% or higher, 126 of 161 names were correct against 78.0% forecast. The logistic model alone was better for the later possession identity.
- On 24,964 known spatial outcomes, direct seven-state Brier was .22076 against .22296 with the fight and continuation losses. Including location and survival priors improved the joint carrier and support pair from .07876 to .07616. Combining the two networks and Wake equally by forecast family improved site possession from .04083 to .03968. This did not yield a clear additional round-win gain.

The separate current-carrier test asks if a specified teammate and the same carrier will both arrive. Among high calls with one or both outside at pause, 168 of 262 matched. In G2 versus Vitality, Anubis round 13 at 30 seconds, T3 went from 954 to 172 units, kept the C4 and reached T0 inside the radius. In Aurora versus MOUZ, Mirage round 2 at 55 seconds, T1 arrived but T2 moved from 11 to 694 units. T won both rounds. These estimates use spectator knowledge.

After Aspen run rowangrid16 before rowannet16 and rowanrace16. Then run rowanscore16. Run rowanflow16 and rowanstart16 before rowanblend16. Run rowanview16 before rowandeck16 for offline review.

## Linden · What survives the next round?

The most useful history in this pass was how often a side survived a weak buy. The more elaborate model of each player's habits helped predict some of the next three to five seconds. Its contribution to the winner forecast remained uncertain.

### Spectator forecast

Use [Lindenblend narrow](development/lindenblend.csv) as the next development reference for T win probability at regular preplant pauses. All comparisons use held predictions on the same clocks as Rowan Online. Review balances series, then rounds, then clocks. The strict fit excludes both teams, map and event. There are 24,968 clocks across 1,811 rounds in 83 demos and 61 series. The refit panels overlap.

| Panel | Rowan Online | Narrow | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Strict review | .161618 | .159856 | .001762 [.000800, .002770] |
| Strict equal clocks | .169934 | .167918 | .002016 [.000924, .003171] |
| Maps review | .163940 | .161793 | .002147 [.000612, .003901] |
| Teams review | .163817 | .161692 | .002125 [.000862, .003555] |
| Extra review | .160190 | .158855 | .001335 [.000294, .002413] |

Strict review log loss fell from .47843 to .47433, accuracy rose from 73.93% to 74.57% and ten-bin calibration error fell from .00996 to .00873. Narrow improved 42 of 61 series. It changed 811 clock picks, getting 493 right. Calibration error increased on all three other review panels, reaching .02812 on maps and .02759 on teams. The broader Full model reached .159801 on strict review but had .01364 calibration error and its Extra interval included zero. Individual map estimates need caution. Narrow lost .00090 on Nuke. Omitting each map in turn left positive pooled gains. Vertigo had only one series, so omit its separate interval.

- [Earlier rounds](development/lindenstart.csv) start from Rowan Credit. Sum expected minus observed deaths over five seconds, T minus CT, at earlier completed pauses where the side's mean live equipment was below 3,000. Normalize by 20 plus total Bernoulli variance and multiply by .15. Double this when the opening live gear totals differ by less than 5,000. At match point omit that correction. This measure follows the side across halftime. Player identities are a separate test. Only the first available pause of the current round defines the opening difference.
- [Current inventories](development/lindenflow.csv) supply the change from Rowan Online to Light. If either team's equipment fell below 10,000 at two seconds, count live primary weapons weighted by HP fraction. Use .025 times the positive part of the T advantage. When all ten are alive, add .035 times the T minus CT difference in each team's minimum HE inventory decline since two seconds. Scale by four times the incumbent win probability times its complement. Reapply the existing round resolution bounds after combining the two adjustments.
- Removing the earlier-round change costs .001089 [.000192, .002054] on strict review. Removing inventory costs .000665 [.000359, .000966]. Reassigning current HE counts to another teammate actually scores .159776 and older inventory scores .159889. Pickups can drive this signal. There is no convincing evidence of which player used a grenade or when.
- On close calls within ten points of even the gain was .003058. It was .002665 at the ten-second clock and .001766 through round 12. Rounds 13–24 gave .001211 [−.000354, .002797]. The separate earlier-round adjustment also weakened after standardizing the continuing matches by halftime lead. Keeping Online at match point was competitive. These specific cutoffs and interactions were selected after extensive search. Paired intervals use 10,000 whole-series draws with fixed predictions. They exclude selection and retraining. Both reserved pools remain closed.

### Which events carry the signal?

The [memory network](development/lindenscore.csv) retrieves earlier rounds for each of the ten anonymous slots before combining teammates. Match slots through side swaps. Compare the previous four rounds separately, then rounds five through eight back and everything earlier. Each window summarizes equipment, movement around cues, contact, damage, opening time, answer, trade, survival and outcome. The current player state weights the windows. Reversing the sign of all records from rounds 3, 9, 14 or 21 onward leaves the corresponding prefixes through that round unchanged.

Joint training predicts eight player outcomes, 29 opening and reply branches, seven site states and six resolution and winner outcomes. A trade requires the next unique gun kill on the opener within 128 ticks. On strict review, direct winner Brier was .176213 with only the resolution and winner loss and .173712 with joint training. Marginalizing the branches gave .173639. Substituting Birch's held fight probabilities reached .173264. The joint network with empty history already reached .173252 directly.

At equal clocks, memory improved player death from .039405 to .039353 and gun damage dealt from .036011 to .035949. Omitting the most recent round cost .000036 and .000034 respectively. Team averages and a teammate's record were competitive. The 29-state score moved from .342439 to .342586 and direct trade was effectively flat. Adding one quarter of the change from player memory to Narrow gave .159975, slightly worse. Keep the temporal control and look for evidence that assignments matter before interpreting player habits.

The weapon test gives a different result. Given the actual first opposing gun-kill pair within five seconds, held Brier for T firing the killing shot was .208092 with geometry and basic resources, .205558 with current weapons and armor, .205096 with range interactions and .204359 with potential support. Switching weapons between teammates scored .208947. North alone scored .202245. Mixing 75% North with 25% of the support model scored .200901. Integrating all 25 pairs with their forecast masses improved T first-kill incidence from .074783 to .074678 [.000021, .000185 gain]. The extra contribution of support over weapon and range alone was uncertain. Only integrated forecasts are eligible for winner tests.

After Rowan run lindengrid16 then lindennet16 and lindenscore16. Run lindenstart16 and lindenflow16 before lindenblend16. For the separate player review run lindenview16 then lindendeck16.

## Juniper · Early exchanges and later rounds

The strongest winner signal came from damage in completed rounds and changes to the current inventory. Use [Juniperblend soft_center](development/juniperblend.csv) as an exploratory spectator reference. The comparison covers 24,968 regular preplant pauses, 1,811 rounds and 61 series. Review balances series, rounds and clocks. Strict excludes the event, map and both teams.

| T win Brier | Linden Narrow | Both | Soft_center | Gain over Narrow and 95% interval for Soft_center |
| --- | ---: | ---: | ---: | ---: |
| Strict review | .159856 | .156937 | .156777 | .003078 [.001302, .004951] |
| Equal clocks | .167918 | .164421 | .164498 | .003420 [.001796, .005205] |
| Maps review | .161793 | .159911 | .159499 | .002294 [.000404, .004342] |
| Teams review | .161692 | .159840 | .159500 | .002192 [.000146, .004414] |
| Extra review | .158855 | .156222 | .155897 | .002958 [.000745, .005226] |

Both adds the two changes below and respects the existing resolution bounds. It improved 40 of 61 strict series, including a pooled gain of .003155 through round 12. Rounds 19–24 lost .000271 with a wide interval. Anubis lost .01649 across just two series. After observing that Both forecast 43.38% T wins against 44.57% observed, we damped the combined change by four times Narrow times its complement. Soft_center then adds up to one percentage point toward T, again scaled by four times the intermediate probability times its complement. This post-search adjustment reduced strict review calibration error from .01442 to .00882, close to Narrow's .00873. Compared with Narrow, log loss fell from .47433 to .46720 and accuracy rose from 74.57% to 75.35%. This is an estimate for repeated pauses, not a pre-round accuracy claim.

1. [Earlier damage](development/juniperstart.csv) measures the signed surprise in unique first gun damage over three seconds at 10, 15, 20 and 25 seconds. At least one endpoint must have a possible step cue at that pause. Subtract the held Shoal forecast from the outcome over all eligible pairs. Score T hits positive and CT hits negative. Accumulate earlier completed rounds of the same demo, multiply by .8 and divide by 20 plus the current round number. A streaming replay reproduced these updates. Removing this term from Both cost .001767 [.000264, .003321]. Older cues cost .001031 and following clubs through halftime cost .002032. Allowing a cue anywhere on either team was almost tied. Using this history to tilt the next first-hit direction actually worsened T-hit Brier from .062589 to .062830. This may reflect team pace and side bias. There is little evidence of individual hearing or adaptation.
2. [Current resources](development/juniperflow.csv) count live primary holders who added a tracked rifle or grenade since two seconds. Wide applies a negative coefficient to the T minus CT count when both sides started with at least 10,000 of equipment. It also uses the minimum initial grenade count among survivors when the cheaper side had 10,000 to under 15,000. Removing Wide cost .001019 [−.000222, .002323]. In a 22-demo audit, 13,315 of 13,356 player-clock grenade increases had a pickup event. Of 207 relevant HE gain clocks, 137 also had reported purchases. The 57 possible teammate handoffs did poorly. Inventory changes can reflect purchases, pickups and drops. They do not identify a particular donated item.

### From damage to opening kill and reply

The [GPU experiment](development/juniperscore.csv) separated the chance each of 25 opposing pairs fights from which player wins. Across two time windows, sum both directional rates and split the pair's mass with separate learned logits. Forecast the next gun kill from each possible first injury, including a teammate finishing the same target, the reverse exchange, unrelated kills and an outside state. Also predict the opening kill directly and seven reply and survival states. Direct trades require killing the opener within 128 ticks on the next unique opposing gun kill. No realized pair enters the winner prediction.

- Equal weighting of the direct and injury paths improved strict three-way opening side Brier from .286203 to .285745 [.000069, .000845 gain]. Birch remained stronger at .273547. Removing personal weapons in favor of a teammate's cost .00279 for first damage direction given the pair. Timing and actor controls for the extra cue features were competitive.
- Applying Linden weapon and support shifts within each Birch pair and timing bin improved first-kill direction given the pair from .202191 to .200856. The full 29-state score moved only from .328383 to .328347, direct trade from .022136 to .022134 and opener death from .031483 to .031474. All three intervals include zero. Passing those changes through Wake's continuation forecasts added negligible winner value.

All panels overlap. Pointwise intervals use 10,000 series draws with fixed predictions and omit retraining and selection across thousands of comparisons. Both reserved pools remain closed. After Linden run junipernet16 then juniperscore16. Run juniperstart16 and juniperflow16 before juniperblend16. Rebuild the event audit with juniperflow16 --extract 0 and --extract 1 first. Run juniperview16 before juniperdeck16.

## Maple · Who will exchange damage next?

### Predicting the round from earlier play

Use **mapleblend both** as the next development reference. The [combined forecasts](development/mapleblend.csv) lowered strict review T-win Brier from .156777 to .154492, a gain of .002286 [.000603, .004021] across 24,968 preplant pauses, 1,811 rounds, 83 demos and 61 series. Strict fits exclude both clubs, the map and event. Review gives equal weight to series, then rounds, then clocks. Accuracy rose from 75.35% to 76.08%, log loss fell from .46720 to .46190 and 42 series improved on Brier. Ten-bin calibration error worsened from .00882 to .01083. Equal-clock Brier fell from .164498 to .162670. Review gains in maps, teams and extra were .001802, .001898 and .002159.

Keep Juniper soft_center and add two changes, clipping to the existing bounds for resolved outcomes. Both changes read completed rounds of the current demo in chronological order.

- [Early damage](development/maplestart.csv) uses the signed difference between actual first unique opposing gun damage over three seconds and the Shoal forecast at 10, 15, 20 and 25 seconds. Positive means T exceeded expectations. Keep Juniper's step-based adjustment and add a term across all directed pairs. When the current T club leads or ties, use the preceding three rounds. When behind, use older rounds. The gain over route alone was .001583 [.000161, .002930]. Discounting similar starting positions or rotating the player slots used for that discount gave similar results. The independent learned correction was weak across refits. This does little to establish which player heard a step.
- [Routes](development/mapleflow.csv) compare rounds 13–16 to the first half on the same clock. For each survivor take the closest same-side match using positions now and two seconds earlier, double vertical distance and a 320-unit Gaussian width. Weight earlier wins minus .5 for the club now playing T by the lower of the two side means. Use one neutral pseudo-round, halve the result and scale by 4p(1−p). This added .000668 [−.000331, .001691] over early damage alone. Score alone, clock alone and shifted teammate matches were competitive. Discounting frequent routes made little difference to the next gun kill or injury.

Close forecasts gained .005074. Rounds 19–24 lost .003192 and Overpass and Inferno regressed. Reverting to Juniper from round 19 onward scored .154162 but the cutoff was chosen after inspecting the tail. Its gain over both crossed zero and calibration error rose to .01185. Keep it as a sensitivity check. In Aurora–FURIA Inferno round 15 at 10s the route adjustment alone moved T from .465 to .642 and CT won. In MOUZ–Magic Mirage round 13 it moved T from .475 to .651 and T won. These changes can reflect a club's earlier success even without repeated tactics.

### Ten individual forecasts in both directions

The [GPU study](development/maplelinks.csv) predicts each living player's next target and next attacker separately. Each distribution has five opponents in ticks 1–63 and 64–192 plus no unique event, including ties. The extra branch reads three half-second samples of crosshair alignment, distance, estimated sight and sounds, damage, smoke, flashes, movement following earlier cues and allied attention. Steps use emission distance and gunfire uses distance at the end of the bin. Neither models masking. This is spectator information. Predicted interactions are pooled into player, team and carrier representations before forecasting fight timing, replies, trades, survival, site and resolution. Reciprocal forecasts can differ because the other player may hit someone else first.

- Compared with keeping player embeddings alone, strict equal-clock Brier for target and timing improved from .077489 to .076823 [.000517, .000823 gain]. Incoming source and timing improved from .076246 to .075528 [.000562, .000866 gain]. Both results held in each refit. Rotating observers, using teammate averages or shifting the samples back half a second cost .000646, .000557 and .000466 on target. Removing explicit rival facing cost .000417 on source. Repeating the current pose scored .075366 on source. Current alignment explains a lot of the signal.
- Given a unique hit and multiple candidates, target accuracy rose from 72.92% to 77.76%, then 79.14% averaging with a conditional logit trained on observed training exchanges and Wake incidence. Forecasting the exchange in advance is harder. Taking the first pause per round at 50% or above, the network's strongest target call hit 699/1,027 times against 67.46% forecast. The source call hit 690/1,027 against 68.37%. Only 75 and 64 successes, respectively, were at least one second early.
- [Follow-through](development/maplescore.csv) was limited. The 29-state fight score moved from .342667 to .342303, opener death from .032569 to .032519 and trade from .022711 to .022690. Strict review winner Brier was .174524 training only on the end result, .172815 with joint training, .172854 through predicted states and .172846 without the extra pair grid. Adding a quarter of the difference between linked and unlinked forecasts to both scored .154505. Concentrating allied fire on a predicted target scored .154521. The individual forecasts have yet to demonstrate an incremental round win benefit.

Panels overlap. These are selected development results. Paired 95% intervals resample whole series 10,000 times with fixed forecasts and omit refitting and search uncertainty. Both reserves remain closed. After Juniper run maplegrid16, maplechoice16 and maplenet16 before maplelinks16 and maplescore16. Run maplestart16 and mapleflow16 before mapleblend16. Run mapleview16 before mapledeck16.

## Spruce · Who hits back and who survives?

### Following the second exchange

When A hurts B with a gun, look for the first **different** directed pair through three seconds from the pause. Repeated A→B hits do not change the pair. A tied first or next step terminates the sequence. Of 24,968 regular development pauses, 5,303 had a unique first pair and 2,618 also had a unique second pair. The [description of actual exchanges](development/spruceprice.csv) shows how often the team that dealt the first damage kept the advantage.

| Next exchange | Pauses | First side got next gun kill | First side got it and opener lived | First side won round |
| --- | ---: | ---: | ---: | ---: |
| B hit A back | 1,138 | 38.0% | 28.5% | 47.3% |
| B's teammate hit A | 419 | 76.1% | 21.2% | 49.2% |
| A's teammate hit B | 190 | 88.9% | 77.4% | 68.4% |
| A hit another player | 253 | 92.1% | 58.5% | 70.4% |
| No unique second pair | 2,685 | 77.9% | 72.7% | 69.1% |

Here a kill is the first unique opposing gun kill through five seconds from the pause. Survival runs to that horizon. On 44.9% of the 419 teammate replies, the side dealing first damage got the first kill and its opener was traded on the next unique gun kill within two seconds. These groups use realized events and include very different starting situations. A teammate responding after a lethal hit has a different opportunity from a victim still able to return fire. The figures cannot estimate what a different decision would have changed. [HLTV's analysis of trade opportunities](https://www.hltv.org/news/35389/how-trading-stats-can-show-a-teams-structure-and-why-heroic-stand-out) also discusses how a player's role shapes which trades are available.

The [GPU forecasts](development/sprucescore.csv) use only spectator observations through the pause. Keep Maple's personal outgoing and incoming laws and the 29 fight, seven site and six resolution outcomes. Add a timed first exchange and a conditional distribution over the next distinct pair. Different offsets apply to the four relationships above, the victim hitting another opponent, and unrelated exchanges on either side. A separate head on the same encoder predicts the second pair directly. During prediction sum over every possible first exchange and allow no event.

One feature correction matters here. The original Maple pair grid's alleged readiness flag used a cash balance channel from the regular history. Spruce recomputes those fields and teammate support from the equipped item, clip, reload and flash flags. It also adds projected wall and smoke clearance and changes of estimated sight and aim. The injury replay uses a separate schema with actual ammo. Historical Maple results remain as measured. The comparison between versions changes several features at once.

- Strict equal-clock Brier on the second directed pair including no event fell from .159832 direct to .157502 through the sequence. Gain .002330 [.001739, .002933], 50 of 61 series improved. The gains for maps, teams and extra were .002725, .002761 and .002429. Dropping the relationship offsets cost .000521 [.000125, .000873]. That comparison also favored the typed sequence in all three refits.
- Rotating the observer, averaging teammates or lagging the pair history cost .000463, .000343 and .000461. Repeating the current pose with the projections retained cost only .000029 [−.000174, .000230]. Removing extra reported cues cost .000126 [−.000039, .000286]. Timing and identity matter, but a detailed learned reaction to a cue remains unproven.
- For a living player's target and timing, Maple scored .076823 and Spruce .076384. Omitting the new equipment and readiness fields cost .000112 [.000048, .000178]. Predicting who would hurt that player was easier with repeated current pose (.075159) than full history (.075381).
- Calling any second exchange at 20% on the first qualifying pause per round gave 721/1,707 hits, 43.6% forecast, median lead 1.31 s on hits. Naming the exact pair at 20% produced 97/463 hits, 25.7% forecast, median lead .44 s. Only 17 named successes were more than one second early.

Fit a separate conditional outcome model inside each training fold, adjusting for live counts, HP, armor, equipment and time. Replacing predicted first side alone with the full exchange law improved trade Brier .022991 → .022749 and opener death .033611 → .033007. Both gains held across refits. The first-kill occurrence forecast got worse, .113282 → .116440. Birch remained stronger for trades (.022136) and opener death (.031483). The incremental round-win gain was .000028 [−.000046, .000103]. Direct network review Brier was .173089, through the fight and site branches .173015 and substituting Birch fight predictions .172697. The network without the two global damage tasks scored .172751 directly.

### Where the round prediction improved

Use [Spruceblend center](development/spruceblend.csv) as the next exploratory spectator reference. The winner gain comes from late equipment and defender spacing. Adding the change in win estimates from the second exchange over the first alone to Adjusted scored .152441 versus .152414.

1. [Late buys](development/sprucestart.csv) reduce the earlier damage correction when freeze-end equipment totals differ by more than 3,750 in regulation rounds 19–24. Move Maple Both toward Maplestart Without by (25 − round) / 6. This keeps inventory and low-gear survival adjustments. Strict review scored .153631 alone. Most of the gain came in rounds 19 and 20. Earlier gear worked worse. Using the current gear threshold added little over applying the rule in every late round. A fitted halftime score model for reaching the round was competitive with the simple taper. No demo length is needed at prediction time.
2. [Defender spacing](development/spruceflow.csv) measures the lowest mean squared distance from a living defender to all living CTs including self, in 1,200-unit lengths. Normalize by estimated site separation using paths via living players. Raise T's forecast by .05 per normalized unit above one, capped at .10 and scaled by 4p(1−p). This scored .153231 alone. Normalization followed map inspection. Excluding Dust2 erased the gain from spacing alone. At ten seconds in Dust2, NAVI–Vitality round 17 moved from 48.2% to 58.2% for T and CT won. The MongolZ–Aurora round 1 moved from 42.8% to 52.5% and T won.
3. Combine the two changes within the existing resolution bounds. Adjusted scored .152414, but forecast 45.31% T wins against 44.57% observed. After inspection Center subtracts .04p(1−p), at most one percentage point. The incremental gain over Adjusted is uncertain [.000075 estimate, −.000246 to .000399]. It improved strict calibration relative to Adjusted while worsening it in the map refit.

| T-win metric | Maple Both | Spruce Center | Brier gain with 95% interval |
| --- | ---: | ---: | ---: |
| Strict review | .154492 | .152339 | .002152 [.000853, .003547] |
| Strict equal clocks | .162670 | .160556 | .002114 [.000825, .003478] |
| Maps review | .157697 | .156121 | .001576 [.000276, .002807] |
| Teams review | .157603 | .156342 | .001261 [.000140, .002263] |
| Extra review | .153738 | .152227 | .001511 [−.000135, .003245] |

Strict review improved in 43/61 series. Accuracy rose from 76.08% to 76.64%, log loss fell from .46190 to .45683 and ten-bin calibration error rose from .01083 to .01217. The gain was .002439 at 10s and .001608 excluding Dust2. Overpass regressed .000722 across two series. Review weights series, then rounds, then pauses. These are repeated preplant predictions across 1,811 rounds in 83 demos. All development panels overlap. The 10,000 paired series draws hold forecasts fixed and omit refitting and extensive model selection. Both reserves remain closed.

After Maple run sprucegrid16, sprucenet16, sprucescore16 and spruceprice16. Run sprucestart16 and spruceflow16 before spruceblend16. Run spruceview16 before sprucedeck16.

## Beech · Does the opener get a second kill?

### Predicting the round

Use [Beechblend Simple](development/beechblend.csv) as the next exploratory spectator reference. Across 24,968 development preplant pauses in 1,811 rounds from 83 demos, it reduced strict review T-win Brier by .001460. Accuracy rose from 76.64% to 76.98% with an interval for the change that includes zero. Log loss fell from .45683 to .45330. Ten-bin calibration error worsened from .01217 to .01435. Of 708 unweighted changes to the favorite, 406 were correct.

| Brier | Spruce Center | Beech Simple | Gain with paired 95% interval |
| --- | ---: | ---: | ---: |
| Strict review | .152339 | .150879 | .001460 [.000632, .002305] |
| Strict equal clocks | .160556 | .158714 | .001843 [.000971, .002670] |
| Maps review | .156121 | .155451 | .000670 [−.000447, .001715] |
| Teams review | .156342 | .155686 | .000656 [−.000413, .001673] |
| Extra review | .152227 | .150999 | .001228 [.000380, .002140] |

Strict excludes the map, both clubs and event. Review balances series, rounds and then clocks. Gains appeared in 39 of 61 strict series, with .002798 on close forecasts, .001010 at 10s and .001144 excluding Dust2. Ancient lost .001472 with a wide interval. Simple combines two shifts within existing resolution bounds.

- [Earlier performance and equipment](development/beechstart.csv) alone reached .151248. In each outer training fold fit a ridge T-win model on the first available pause of each round with score, HP, numbers, equipment, cash and recent results. Fit again adding one variable measuring earlier deaths with an AK, M4 or AWP, low-gear survival and the overlap between recent low damage with those weapons and deaths last round. The last term compares a player's count with the team mean. Use up to four completed rounds, resetting each half and overtime block. Transfer the change in the two models' predictions as a round adjustment scaled by 4p(1−p). The isolated overlap term beat rotating the recipients by .000653 [.000016, .001261] at equal clocks. The review interval crosses zero. Adding repeated weapon types and restricting to newly armed players gave .150884 with routes, essentially tied. There is no evidence here that dying or deliberately saving a weapon helps.
- [Route detours](development/beechflow.csv) alone reached .151969. At 55s or later with at least two CTs and either side at three or fewer, compare each CT's nearest surviving ally and enemy. Use the difference of their distances divided by 1,200 and apply tanh. Subtract the result using directed travel toward that CT from the result using straight 3D distances. Average over CTs and add a quarter of that difference times 4p(1−p). This changed the favorite on 102 pauses, 66 correctly. The sign is surprising. A longer enemy detour can raise the T estimate. Timing and wrong-defender controls weakened the signal. Reassigning the next shot or kill to specific players did little. A graph error on stacked floors can also change the estimate. In G2–Spirit on Nuke, round 13 at 55s, two CTs were only 227 units apart but nearest ally routes exceeded 4,000. T fell from 67.4% to 46.4% and still won.

### Trading against a second kill

The [GPU experiment](development/beechscore.csv) fixes Birch's opening law, then evaluates each possible first shooter and victim in both time windows. For every surviving opponent estimate a contest between trading the opener and dying to the opener. Split the predicted contest mass by direction. An extra loss on fast contests and an estimate that the first unique gun damage also killed by tick 192 supplement Larch's reply and survival model. Keep unrelated kills and no reply as alternatives. Sum over openers at inference. Only the retrospective diagnostics reveal the actual opener or contest.

A fast contest requires the second unique opposing gun kill by five seconds from pause and within two seconds of the first. [HLTV's discussion of trade denials](https://www.hltv.org/news/42485/introducing-rating-30) motivates separating repeat kills from trades. Our narrower window and order rule are specific to this study.

- There were 976 such contests. The opener's team won 300/357 rounds with a repeat and 290/619 when traded. These are selected situations. The second victim may have had no chance to trade.
- Full scored .069865 for participant pair and direction including no contest, compared with .069932 for direct logits. Gain .000067 [−.000071, .000202]. Wrong observers cost .000193 [.000032, .000365], but repeated pose, muted cues and removing the direction loss were competitive. Maps and teams improved slightly, extra regressed.
- At the first 20% call per round, trades occurred on 86/341 alerts against 26.3% forecast, with 54 exact pairs. Median lead on hits was 1.35s. Repeats occurred on 28/75 against 29.5% forecast, with 18 exact pairs. The 29-state score with 10% Wake was .328440 versus Birch .328383. Trade Brier was .022162 versus .022136 and opener death .031562 versus .031483.
- In a separate [winner regression](development/beechpay.csv) fit within each outer fold, direct context scored .176515, integrating first side and time .176169, adding all replies and survival .176223, then fast repeats .176221 and immediate lethal damage .176227. Transferring the repeat increment to Simple improved only .000003 with an interval spanning zero. Keep the round reference independent of this experiment.

All panels overlap. Whole-series intervals hold predictions fixed. They exclude training variation and selection over thousands of candidate adjustments. Both reserves remain closed. After Spruce run beechnet16, beechscore16 and beechpay16. Run beechstart16 and beechflow16 before beechblend16. Run beechview16 before beechdeck16.

## Alder · Who gets the first shot after losing a teammate?

### Forecasting the round

Use [Alderblend Both](development/alderblend.csv) as the next exploratory spectator reference. History supplies most of the improvement. Adding routes to history contributes .000481 [.000111, .000859] in strict review. Use the same 24,968 development pauses in 1,811 rounds from 83 demos as Beech. Review balances series, rounds and clocks. Strict training excludes the event, both clubs and the map.

| T-win Brier | Beech Simple | Alder Both | Gain with 95% series interval |
| --- | ---: | ---: | ---: |
| Strict review | .150879 | .148462 | .002417 [.000947, .003920] |
| Strict equal clocks | .158713 | .156326 | .002387 [.000946, .003844] |
| Maps review | .155451 | .153592 | .001859 [.000315, .003416] |
| Teams review | .155686 | .154070 | .001616 [.000023, .003227] |
| Extra review | .150999 | .148744 | .002256 [.000547, .004136] |

Strict improved in 40 of 61 series. Log loss fell from .45330 to .44748. Accuracy rose from 76.98% to 77.46% with an interval spanning zero. Of 1,133 unweighted changes to the favorite, 610 were correct. Brier gains were .005054 within ten points of even, .003230 at 10s and .002231 excluding Dust2. Ancient lost .000759 with a wide interval.

- [Player history](development/alderbuy.csv) uses up to four earlier rounds within the same side block. Combine recent deaths with premium weapons, current premium holders’ earlier single-source firearm injuries and the number of different opponents hurt by last round’s casualties. The latter two compare a player with their teammates. Fit a slope on training rounds 1–12 controlling for score, resources, prior outcomes and Beech history. Center on training data and disable on match point. With routes fixed, rotating both player assignments cost .001924 [.000424, .003443]. Lagging the histories cost .001602 [.000326, .002927]. Excluding occasional zero-HP hurt events gave .148423. The association may reflect buying patterns, player roles or round outcomes.
- [Routes](development/alderway.csv) use 160 fixed nodes per map. Track the nearest T’s route to each node over one second, the gap between straight and navigable arrival advantages and how readily another CT could arrive compared with a T when one team has three or fewer survivors. Apply each study’s shift to Beech, sum changes and clip within the resolution bounds. Reversing T motion cost .000313 but swapping movers was uncertain. Using straight distances just for the T movement term tied at .148464. Transferring route adjustments to planting or upcoming damage and kill forecasts failed. The negative weight on T expansion cannot establish that taking space is harmful.
- Ten-bin calibration error rose from .01435 to .01827. The Sharp sensitivity moves p away from half by .12 × (p − .5) × 4p(1−p), then clips. It improved strict Brier to .148039 and calibration error to .01034. Applying the same correction to Beech still left a gain of .002579 [.000995, .004196]. Sharpening worsened both map and team review scores relative to Both. Keep it separate pending a training-only calibration study.

### Forecasting a helper’s exposure

The [GPU study](development/alderscore.csv) starts one to eight ticks after a teammate dies. Predict a shot first or incoming gun damage first, within 32 ticks or later, or neither. Ties count as firing first. Given each possible start, forecast six endings through two seconds from death or round end. These cover no gun damage, damage only with others, involvement of the killer without a trade split by survival and trades split by survival. Estimate the round given each ending and average over possibilities. Raw predicts all three targets in parallel. Context uses the conditional model with the same inputs, including extrapolated sightlines and public casualty timing.

- For 20,401 quiet helpers without recent estimated sight, six-way Brier improved from .221684 to .220893 [.000194, .001442 gain]. Team and event exclusion improved .000596 but map-only exclusion lost .000398. Taking one early helper per round gave no reliable strict gain. Omitting sound proxies cost .001714 and swapping listeners cost .000809. In the smaller model, replacing motion with a teammate’s cost .001917. Sharing the conditional branch across time bins was competitive.
- Context improved round Brier by only .000126 [−.000460, .000708] over Raw. The simpler kit control beat Context by .001321. Acoustic estimates helped forecast contact but hurt the round forecast. In the [linear study](development/cedarviewlink.csv), individual gun reports improved killer contact over team totals by .000736 while steps alone lost .000100. These are demo cues. Perception remains unknown.
- Among 1,642 actual damage exchanges involving the killer, the helper’s team won 103/395 after the helper took gun damage before shooting and 476/1,247 when firing first or tying. First damage can involve another opponent. Surviving trades coincided with 330/613 wins and linked deaths without trading with 78/497. These comparisons condition on later events. They cannot price a choice to swing.

From Beech run alderbuy16 and alderway16 before alderblend16. Run cedarviewlink16, aldernet16, alderscore16 and alderdeck16 in order. The GPU models use three seeds. Series intervals hold predictions fixed. Panels overlap. Thousands of development comparisons informed these choices. Neither reserve was opened.

## Sumac · How much does a second responder change?

### A spectator forecast that remembers earlier rounds and casualties

Use [Sumacblend Average](development/sumacblend.csv) as the next exploratory reference. Strict review T-win Brier fell from .148462 to .144903 and log loss from .44748 to .43901. Accuracy rose from 77.46% to 78.44%, a gain of .97 percentage points [.40, 1.56]. Ten-bin calibration error fell from .01827 to .01659. Brier improved in 45 of 61 series. Of 1,652 unweighted changes to the favorite, 954 were correct.

| T-win Brier | Alder Both | Sumac Average | Gain with paired series interval |
| --- | ---: | ---: | ---: |
| Strict review | .148462 | .144903 | .003558 [.001612, .005444] |
| Strict equal clocks | .156326 | .152308 | .004019 [.001904, .006150] |
| Maps review | .153592 | .149592 | .003999 [.000762, .007328] |
| Teams review | .154070 | .150423 | .003647 [.000400, .006893] |
| Extra review | .148744 | .145909 | .002835 [.000569, .005060] |

On 24,968 preplant pauses across 1,811 development rounds and 83 demos, strict training excludes both clubs, the tournament and map. Review balances series, rounds and clocks. The forecast combines two changes.

1. [Player histories](development/sumacbuy.csv) count team step messages between the first opposing gun injury and three seconds after the first death. Include personal steps before the first death, firearm damage within two seconds after an ally dies, early low-gear damage and damage after 60s. Compare current premium weapon holders with teammates on earlier steps and late damage. The main windows span two or four completed rounds in the same side block. Remove the linear component predictable from resources, recent results and earlier history measures using only training rounds. Double the residual, scale by 4p(1−p) and respect the existing resolution bounds. Average this forecast with the analogous forecast shifting history one round earlier. The histories overlap. Neither window reliably dominated. A step event records emission and cannot establish what was heard. The step channel was empty in 36 rounds.
2. [Roster updates](development/sumaccal.csv) use the round’s opening estimate and the first available forecast since the current survivors appeared. Increase the pull toward this second forecast just after a change and give the opening estimate more weight later. Rescue also uses a small T offset after a casualty, a quarter of the change since Beech Simple and a small sharpening adjustment. It drops Wide’s extra pull toward the previous clock on roster changes. Inputs are available at that pause. Probabilities remain within the resolution bounds.

The history change alone using only the most recent window scored .146720. Wide on Alder alone scored .147165 by reducing within-round variance while slightly worsening the error of the retrospective round means. With both windows and Wide, Lag_mean scored .144886 but raised strict ten-bin error to .01991 and reduced the average shift toward a team gaining one survivor from .15088 to .13930. Average preserved .14848. Its score improvement splits into .00251 less error in the retrospective round means and .00104 less within-round variation. Future averages are diagnostic only.

### One prediction per death

The [GPU study](development/sumacscore.csv) considers all surviving allies together after 7,896 deaths. Predict which helper first deals or receives gun damage involving the killer, in which direction and by tick 32 or later. Allow no contact. For each candidate forecast whether another helper also exchanges damage, which helper trades if any and whether the first lives through the window. Sum over these possibilities to predict the round. Six ties for first contact use the lower slot. Estimates use public rosters and assumed shared friendly information.

- In 2,257 deaths with contact, 289 involved multiple helpers. The victim’s side won 94/289 with multiple helpers and 748/1,968 with one. The first responder’s team won 514/886 when that responder traded and survived but only 79/580 when the responder died without a trade or any other helper making contact. These are selected outcomes in different situations.
- Pooling teammates’ features reduced multiple-contact Brier from .032111 to .030767 [.000862, .001837 gain]. Treating the linear helper estimates as independent did better at .029892. Omitting sound proxies cost .003052 on the eleven final states. Substituting another listener or just using team totals gave uncertain differences. Timing and direction conditioning did not consistently improve the final state.
- Direct roster win Brier was .143518. Averaging Solo and Flat win forecasts reached .143103 [.000067, .000761 gain]. The first eligible death per round showed .198463 versus .198330 with an interval spanning zero. Allowing direct learned player effects alongside conditional prices worsened strict performance to .144914. These helper-side forecasts cover different moments from the preplant spectator model.

All comparisons are exploratory. Series intervals hold predictions fixed, refits overlap and large development searches informed the choices. Validation and independent confirmation remain closed. After Alder run sumacbuy16 and sumaccal16 before sumacblend16, sumacnet16 before sumacscore16 and sumacview16 before sumacdeck16.

## Ebony · Which teammates reach the same fight?

### The next quarter second matters for contact

[Update each helper](development/ebonyview.csv) 16 ticks after the first pause. Keep ongoing rounds where the helper and the teammate’s killer are alive. Among 19,071 cases the helper has no shot in 40 ticks and no estimated sight at five samples eight ticks apart. Both fits predict the same remaining window ending two seconds after the death or at round end. Both first predict any gun damage dealt or taken and then whether it involves that killer.

- Updating the inputs cut strict contact Brier from .052457 to .049135, a gain of .003322 [.002715, .003937] across 54 of 61 series with improvement. The updated direct model scored .049766. Extrapolating movement toward possible lines of sight improved on static geometry by .000491. Reversing velocity cost .000410 and substituting a teammate’s path cost .000412.
- In the simpler movement model, adding possible gun reports gained .000980 [.000716, .001235]. Earlier gunfire and a different listener cost .000441 and .000582 respectively. Steps alone lost .000024 with an interval spanning zero. These are estimates from demo emissions and distances. They cannot establish what a player perceived.
- In 514 pairs matched on initial state, helpers fired after the update in 23.2% of cases where another helper fired between checks versus 16.7% otherwise. The initial filter allows new sight during the update. Trade rates were 4.1% and 3.9%. Neither turning nor winning showed a clear difference. On the quiet cohort, updating roster and resources improved round Brier from .166686 to .165833. Adding the individual updates worsened it to .166319.

### Predicting the entire group

The [GPU experiment](development/ebonyscore.csv) starts at the original pause after 7,896 deaths. Assign mass to all 16 possible subsets of four helpers including nobody. Across each possible set, integrate first responder, timing, damage direction, trade and first helper survival to forecast the round. Only 289 deaths had multiple responders. Pair adds interactions between helpers to independent logits. Pulse uses separate contact estimates for firing and staying silent in place of the pair interactions.

| Strict target | Baseline | Alternative | Brier gain with series interval |
| --- | ---: | ---: | ---: |
| Exact set, Product to Pair | .329774 | .327633 | .002142 [.001167, .003070] |
| Exact set, Direct to Pulse | .327222 | .326492 | .000730 [−.000330, .001741] |
| Exact set, independent to dependent at fixed individual rates | .326544 | .326057 | .000487 [.000044, .000883] |
| Multiple helpers at fixed rates | .029800 | .029662 | .000138 [.000023, .000241] |
| Round win at fixed rates | .143012 | .143006 | .000006 [−.000004, .000016] |

Use iterative proportional fitting to impose identical Pulse probabilities for each helper on both joint distributions. Rotating the dependencies among living players before restoring these probabilities cost .000533 on the exact set, .000595 on teams and .000438 on maps. All three intervals excluded zero. For predicting multiple helpers the rotation was competitive. So was initializing from subset size alone on exact-set Brier. The dependence gain over independence was uncertain on strict log loss. Removing sound from Pulse cost .002576 on exact sets and swapping listeners cost .000818.

Averaging individual probabilities with Cedar Fire and then restoring Pair dependence reached .323206 against .326959 for independent Fire. Averaging alone reached .323659. At the first call per round above or equal to 20% for multiple helpers, 110 of 329 involved multiple helpers. The most likely multiple-helper set matched exactly in 78 cases. Median time to the second contact on the 110 hits was .92 s. Only 27 exact calls preceded even the first contact by over half a second.

### How much apparent progress can a large search produce?

Keep Sumac Average as an exploratory reference. The [history audit](development/ebonybuy.csv) found an apparent .003802 improvement on strict equal-clock winner Brier after screening 3,564 histories on those outcomes. A separate rule selecting eight terms inside training folds worsened .152308 to .153600. Increasing to 32 or 128 terms also hurt. A fixed test using past damage between the nearest opponents lost .000192.

In a mechanical retrospective search, flip the sign of winner residuals together within each series and repeat selection. In 925 of 1,000 draws, the search matched or exceeded the observed .003264 gain. An approximation to the earlier Sumac search did so in 668 draws out of 1,000. Neither recreates the manual choices. These frequencies measure sensitivity to selection and have no calibrated significance interpretation. Treat earlier history gains as provisional even where ordinary intervals look strong.

[Turning toward an older friendly smoke](development/ebonycue.csv) gave a small adjustment from .144903 to .144773 on strict review. Ten-bin error fell from .01659 to .01613. The advantage over another player’s yaw or an earlier turn remained uncertain. Predicting the next kill or damage side showed no clear transfer. Multiple overlapping smokes can amplify a shift.

All results use development data. Paired series intervals hold fitted predictions and choices fixed. Panels overlap. Both reserves remain closed. After Sumac run ebonybuy16 and ebonycue16, ebonynet16 before ebonyscore16, and ebonyview16 before ebonydeck16. Each GPU configuration averages three seeds.

## Teak · Forecast the next loss and the recovery

### Winner prediction after a teammate dies

Use [Chain](development/teakscore.csv) as an exploratory **spectator** reference at Ebony’s second pause. The prespecified comparison improved round Brier by .001206 [.000634, .001779] over Roster. The model saw both sides across five frames, including geometry the players could not know. This is a different population and clock from Sumac’s preplant forecasts.

| Victim’s side winning | Deaths | Roster | Chain | Paired Brier gain |
| --- | ---: | ---: | ---: | ---: |
| Strict | 7,593 | .138442 | .137236 | .001206 [.000634, .001779] |
| Teams and tournament excluded | 7,593 | .136263 | .134905 | .001357 [.000804, .001924] |
| Map excluded | 7,593 | .137784 | .136541 | .001243 [.000663, .001809] |
| Strict, first eligible pause per round | 1,777 | .185737 | .185063 | .000675 [−.000945, .002285] |
| Strict, equal numbers alive | 1,434 | .245506 | .243246 | .002260 [.000334, .004038] |

Roster uses current resources, public deaths, plant and clock. Chain models all ten slots and predicts which living player dies next, within half a second or later, or nobody. For each possible next death it predicts which side loses more players through two seconds from the original death or round end. A shared roster network estimates round win with an offset for each ending. Average over every possibility at inference. Auxiliary predictions include shooting, gun damage, survival and trades. During training each held series and map has a separate strict model excluding those teams, tournament and map.

- Strict Brier was .140910 for a direct winner network with actor features, .139189 with parallel tactical predictions and .137236 with the sequence. The four-way ending score improved from .375618 to .364707 versus parallel prediction. Sharing recovery probabilities across early and late deaths was competitive. The comparisons also change how player features enter the win forecast.
- Chain improved log loss from .42228 to .41883 over Roster, with worse ten-bin error (.01347 to .01407) and almost unchanged accuracy (79.63% to 79.57%). Brier improved in 42 of 61 series.
- Actual victim-side win rates were 9.9% when that side lost more players, 27.5% when both lost equally with further deaths, 31.4% with no new deaths and 56.2% when the opponent lost more. These outcomes are retrospective. They cannot establish a benefit from taking a fight.
- Swapping movement with a teammate cost .001924 in predicting the next casualty and timing. Removing estimated visual contacts cost .012146 and shuffling the samples cost .016903. But repeating only the latest sample improved this score by .003109 and did about as well for winning. Full history helped predict firing. Removing sound alone showed no clear win penalty. Omitting the spectator geometry block cost .000402 on round Brier.

### What the friendly model could infer

Mask opponent kit, geometry and private activity. For 19,071 helpers without recent personal fire or estimated sight, removing all sound proxies cost .000411 on contact with the original killer. Steps added little over gun reports alone. Substituting another helper’s movement cost .001036 for contact and .000382 for trade. Ebony’s simpler contact estimate still won .049135 to .050559.

In [715 matched pairs](development/teakview.csv), possible gunfire preceded a .7 percentage point difference [−3.9, 5.2] in the change in advancing over 20 units toward the fallen ally’s last estimated contact or gaze. The groups still differed in distance, prior cues and predicted risk. Turning over 10° toward the marker increased 5.3 points, shrinking to an uncertain 2.3 points without earlier gun cues. The emitter and marker often aligned. Another quarter second of observed movement and access to the lane improved contact Brier from .041518 to .040694 among 17,406 still quiet helpers. The balance of surviving trades against linked deaths showed no clear gain.

### A better signal for an impending fight

In [1,785 preplant pair observations](development/teakcue.csv), exactly one active smoke crossed the pair and at least one nominal sightline passed the static wall, view and flash checks before accounting for smoke. Add a linear increase from smoke age 15 to 18 seconds to a model with geometry, movement, alignment, recent fire and a buildup indicator. The target is firearm damage between these players in either direction within three seconds.

- Strict Brier improved from .180543 to .175891 [.001473, .007717 gain]. Log loss fell from .54446 to .53518. Gains were .006775 on maps, .005425 on teams and .004135 [−.000133, .008293] on extra development. Starting five seconds earlier cost .003097. Substituting another smoke’s age when available cost .004999.
- At 18 seconds or older 98/153 pairs exchanged damage. At 15 to under 18 seconds the forecast overshot at 35.9% against 28.4%. Among 1,066 quiet pairs with both directions crossing and no recent estimated view, the exploratory gain was .008018. Smoke age cannot establish visibility or the exact clearing time.
- Requiring at least one second of lead reduced the gain to .000229 [−.000690, .001115]. A later exploratory split at 18 and 20 seconds improved this target by .002697. The [fixed win adjustment](development/teakvalue.csv) using the age-driven forecast change and relative aim worsened T-win Brier from .150781 to .150864 on 1,369 affected pauses.
- A separate [eight-term history](development/teakbuy.csv) using shots and support damage after an ally’s first injury in earlier rounds gave .152394 versus .152308 on strict equal clocks. Keep Sumac Average unchanged.

Run teakbank16 after Ebony, teaknet16 normally and with `--extra`, then teakscore16. Run teakview16 and teakbuy16 separately. Run teakcue16 before teakdeck16 and teakvalue16. GPU fits average three seeds. All studies use development data. Series intervals condition on fixed fits. Overlapping panels and past feature selection limit generalization. Validation and independent confirmation remain closed.

## Balsa · Eight ticks after a gun injury

### Predict the next casualty before either side loses a player

The [GPU study](development/balsascore.csv) moved the pause earlier. Start from a fresh preplant firearm injury and advance 125 ms. At the first eligible 5v5 pause per round, **identifying the likely killer improved the forecast of who dies next and when**. The primary round-win comparison remained uncertain.

| Strict development at 1,218 first 5v5 pauses | Reference | Edge | Brier gain with series interval |
| --- | ---: | ---: | ---: |
| Injured side wins, Roster | .213952 | .210801 | .003151 [−.000257, .006718] |
| Injured side wins, Actor | .210722 | .210801 | −.000078 [−.001160, .001020] |
| Next victim and timing, Actor | .558270 | .546202 | .012069 [.005463, .018743] |
| Casualty balance, Actor | .531122 | .521150 | .009972 [.003999, .016127] |
| Casualty balance, Parallel | .542475 | .521150 | .021325 [.012683, .030079] |

Roster uses the clock, casualty counts, injury, bomb and equipment state. Actor estimates risks for all ten players. Edge adds a score for each opposing pair and trains on the identity of the killer where known. The first death can occur within half a second, later within two seconds or never in the window. For each possible victim and time, predict which side loses more players or whether casualties balance. Average the round forecast across these possibilities. Parallel estimates the balance separately while retaining the conditional win model. All these are spectator forecasts. They include information hidden from individual players.

- Edge improved timing over Actor by .012614 under team and tournament exclusion and .012316 under map exclusion. Both intervals excluded zero. The strict comparison excludes teams, event and map together. On round win the respective gains over Roster were .002943 and .002896, both uncertain. Strict accuracy rose from 64.29% to 65.85% and ten-bin error fell from .0511 to .0263.
- On all 14,462 updates, including repeated injuries and lethal hits, round Brier fell from .149463 to .146857 [.001821, .003416 gain]. On the first eligible update regardless of roster it fell from .207822 to .205247. Actor was essentially tied on both. A [linear roster model](development/balsastock.csv) with count interactions scored .214728 on first 5v5, .003928 worse than Edge [.000136, .007839].
- Using the full five frames improved first 5v5 casualty balance from .521150 to .515203. Removing movement worsened individual firing Brier by .001180. Swapping movement with a teammate worsened trade Brier by .000060. Swapping gun and step estimates between listeners showed no clear win penalty. Rotating pair changes between potential attackers actually improved winner Brier by .000590. These controls give little reason to interpret the win change as learned individual reactions.
- When the injured side lost more players, it won 21.8% of 486 rounds. With equal nonzero losses it won 49.3% of 136. When the opponent lost more it won 72.4% of 181. With no further death it won 44.8% of 415. These are selected outcomes. They cannot measure the benefit of forcing a trade.

### Is it just the original duel?

[Keep every victim probability fixed](development/balsapair.csv) and only reassign the attacker. Giving the original opponent all the mass when possible, otherwise using uniform weights, scored .555379. Assigning by current 3D aim scored .572125. Edge reached .519208, improving on the duel rule by .036171 [.025314, .047125]. Almost half the improvement came from predictions outside the initial pairing.

When forced to name one kill in every round, Edge got both participants and direction right in 496/1,218 cases versus 467 for the duel rule. The 415 rounds without a death count as misses. Among 148 predictions involving a third player, 37 matched, against 23.9% forecast. Only four matches gave at least a second of warning. These are summed multiclass Briers over 50 links, no death and unknown killer. Their scale differs from binary round Brier.

### Two checks on earlier findings

At Teak’s later post-death pause, a [regularized logistic model](development/balsavalue.csv) predicted net losses and removed infeasible margins before averaging conditional round probabilities. It scored .139157 versus .139328 for the same direct features, with an uncertain difference. The simpler Stock model scored .137129, essentially tied with Teak Chain at .137236. Stock offers a strong baseline for this cohort.

In the [smoke audit](development/balsacue.csv), a tactical warning required the named pair to exchange firearm damage one to three seconds later before any other pairing. Only 143 of 1,785 observations qualified. Adding smoke age bands to the competition model gave .074458 versus .074810 [−.000554, .001257 gain]. The model issued 122 calls at 20%, of which 21 hit.

The recorded expiry and the game’s kill flag diverged. Where a shot line still crossed the original smoke ellipsoid before recorded expiry, the demo marked 155/174 kills through smoke below age 20 s, 7/16 at 20 to under 21 s and 2/41 at 21 to under 22 s. The difference between first and last was 84.2 points [74.2, 92.4]. This retrospective flag can refer to another smoke and is available only at death. Do not infer an exact clear tick or what someone saw.

Run balsabank16, balsanet16 and balsascore16 after Teak, followed by balsapair16 and balsadeck16. Run balsavalue16 before balsastock16. Run balsaview16 separately. For a fresh smoke audit run balsacue16 with 0 and 1 sequentially, then without arguments. GPU configurations average three seeds. All data are development only. Series intervals hold fitted predictions fixed. Refit panels overlap and multiple secondary contrasts were explored. Both reserves remain closed.

## Iroko · Who can trade the next casualty?

On 24,968 regular preplant pauses across 1,811 rounds in 61 development series, **modeling who can trade reduced trade Brier by 6.8%** against a parallel team forecast. Both models predict who dies first and when. Neither gets an injured player or an upcoming fight as a starting cue. There were 4,410 pauses with a death within three seconds and 449 with a trade. This is a spectator test.

[Sequence](irokonet16.py) scores all 50 directed opposing pairs for an opening death in the first second or the following two seconds. For each possible killer, predict which other teammate of the victim shoots that killer dead, if anyone, and whether the trader survives the window. Exclude the original victim and absent players. The trader must survive the return tick. Other deaths can intervene. The clock stops at three seconds from the pause or round end. An unknown killer can produce a death label but cannot earn a trade.

The round model averages seven conditional win chances across no death and the two victim sides with three outcomes each. These outcomes are no trade, a trade with the trader surviving, and a trade with the trader subsequently dying. At prediction time every weight comes from the pause. Parallel predicts these seven outcomes from the player network directly. Both use the same conditional win design. Only Sequence routes pair features directly into the ending forecast and receives conditional trader supervision. The contrast includes those differences.

| Strict development comparison | Reference Brier | Sequence | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Trade vs Parallel, primary | .016994 | .015842 | .001152 [.000798, .001482] |
| Trade vs Optical | .016683 | .015842 | .000841 [.000508, .001171] |
| Trade with survival vs Parallel | .015794 | .014996 | .000798 [.000491, .001108] |
| Death by 3 s vs Optical | .090791 | .086029 | .004762 [.003531, .006088] |
| T win vs Direct | .179990 | .179389 | .000601 [.000309, .000893] |
| T win vs Parallel | .179976 | .179389 | .000587 [.000339, .000840] |

[Trade results](development/irokoscore.csv) improved in 46/61 series. Strict training excludes both teams, tournament and map. Trade gains were .001257 excluding teams and tournament, .001241 excluding map alone, .000535 on strict 5v5 and .000340 on 18,669 strict quiet pauses. The first pause per round gave an uncertain .000473 [−.000148, .001402]. Across all strict pauses trade log loss fell from .07773 to .06324. Ten-bin calibration error rose slightly from .00103 to .00117. The top trader matched 220 of 449 actual trades when forced to name one every time. The replay lists also count every false alarm.

The strongest round forecaster remains the previously selected Sumac Average at .152308 on these same strict pauses. Direct uses only clock, roster and equipment. [Optical](development/irokostock.csv) adds geometry to a separate logistic baseline including death ages. Its round gain was uncertain. Sequence beat Direct in the team and map refits by .000403 and .000758. At the first pause per round the strict gain was uncertain at .000292 [−.000096, .000676].

When T lost the first player without a trade, T won 20.7% of 2,325 cases. After a trade with a surviving T it won 50.2% of 267. The corresponding CT rates were 36.8% of 1,636 and 63.5% of 148. Only 34 traders died later within the window. These comparisons select on outcomes, including the ability to respond. They cannot tell us the effect of choosing to trade.

### Which inputs mattered?

- Removing short movement and projected lines increased one-second death Brier from .033754 to .037259. Reversing projected motion scored .037090 and assigning a teammate’s motion scored .037081. Their effects on trade Brier were uncertain. Sharing the reply model across early and late deaths gave .015811 on trades, and removing team messages gave .015810. The experiment does not establish a benefit from either detail.
- Living players’ firing Brier was .078600 with both estimated sound streams, .078916 with steps alone, .080026 with gunfire alone and .080577 with neither. Moving cues to a teammate scored .079788, averaging teammates .079486 and repeating the older bins .079354. These controls retain demo emissions and prior damage. The extra listener cues gave no clear trade or win gain. Removing explicit sight flags retains aim, walls, smoke and flash.
- In the separate [friendly-information study](development/irokoview.csv), personal step bins improved one-to-five-second gun contact over shared counts from .036489 to .036268 across 83,410 eligible player pauses. The gain persisted with all five teammates quiet and against stale and wrong-person bins. Projecting movement toward a reporting teammate slightly worsened the primary score from .036295 to .036308. Apparent braking weakened after matching preceding speed. Demo sounds identify risk more convincingly than individual reactions.
- On [1,785 pairs behind smoke](development/irokocue.csv), letting the line open over seconds 20–21 improved one-second damage Brier from .106578 with a fixed 22.0625 s expiry to .101043 [.002643, .008405 gain]. An abrupt 20.5 s rule scored .100998. Calibration error rose from .0210 to .0286. Only eight of 122 calls at 50% preceded other pair damage and gave at least half a second of warning. The earlier clock is useful for estimating imminent fights. The shape of visibility and actual perception remain unresolved.

Run irokobank16 and irokostock16 with the existing Estuary, Isle, Sumac and Balsa archives, then irokonet16, irokoscore16 and irokodeck16. Run irokoview16 and irokocue16 separately after North and Teak. Each GPU configuration averages three seeds. Intervals resample whole series with forecasts held fixed. Refits overlap and map-only can share series. Secondary tests are exploratory. Both reserved panels remain closed.

## Jarrah · Can the killer get a second?

**The model needs the right teammate’s position. Explicitly teaching it the trader’s identity added little once both models had the same geometry.** We froze Iroko’s distribution over first casualties, killers and timing at 24,968 preplant pauses. Each proposed kill has up to four possible responders. Each gets its own estimate of sight, sound, aim, projected lines, spacing from the victim, angular separation at the killer and exposure to other opponents. Only the training losses and retrospective diagnostics use the actual first kill.

### Separating identification from geometry

The [primary test](development/jarrahscore.csv) gives Role and Pool the same architecture, legal players and supervision on firing, damage and death after the first kill. Role learns which teammate traded and whether that player survived. Pool trains on trade and survival after summing over possible traders. The deadline is three seconds from the pause.

| Strict development outcome | Reference | Role | Brier gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Trade vs Pool | .015718 | .015735 | −.000017 [−.000096, .000059] |
| Trade vs Iroko Sequence | .015842 | .015735 | .000107 [−.000054, .000268] |
| Trader identity vs Pool | .032795 | .032752 | .000042 [−.000082, .000168] |
| Trader identity vs rotated teammates | .033457 | .032752 | .000705 [.000400, .001025] |

The trade comparison with Pool remained uncertain with teams and event held out and with map held out. On the 449 realized trades, forced first choices matched 232 for Role, 231 for Pool, 220 for Iroko and 98 after rotating responder features among living teammates. The identity Brier includes no trade. Iroko’s previous comparison changed access to geometry along with supervision. It cannot isolate the value of naming the trader.

### Giving the second fight a full five seconds

[HLTV’s guide](https://www.hltv.org/news/38480/how-to-watch-counter-strike) describes a five-second trade window. We used that length to study a different question. If a death occurs by three seconds, follow the killer for five more seconds or to round end. Count only firearm kills between the killer and the remaining teammates of the first victim. Stop means a teammate kills the killer first. Repeat means the killer gets another kill first, even if traded later. Intervening fights can happen elsewhere.

| First victim’s side | Neither, cases and side win rate | Stop | Repeat |
| --- | ---: | ---: | ---: |
| T | 1,696 · 18.9% | 533 · 48.4% | 384 · 11.2% |
| CT | 1,303 · 34.5% | 326 · 64.4% | 168 · 25.0% |

The other 20,558 pauses had no death in three seconds. Five deaths without a known live opposing killer count under neither. These are observed associations. Position, numbers and equipment also influence the opportunity to answer.

Chain integrates over which teammate exchanges gun damage with the killer first and in which direction. Direct learns that same auxiliary task but predicts the continuation separately. Seven-way Brier was .231414 vs .231318 for Direct [−.000239, .000045 gain]. Team and map refits also favored Direct slightly. Removing responder features worsened Chain to .234307. Rotating them gave .233216, with 49/61 series worse. The first damage partner and direction matched 398 of 1,669 actual encounters versus 201 with rotated features. Removing estimated listener cues improved continuation Brier by .000089. Removing projected movement or reversing it gave uncertain changes. The rotation test changes multiple features together.

### How much carries through to the winner?

[Conditional round probabilities](development/jarrahvalue.csv) averaged over Iroko’s seven branches improved a matched logistic model using clock, resources, site and optical pressure from .181660 to .181144 [.000266, .000772 gain]. Just identifying the victim’s side captured .000438. Adding the remaining detail gained .000078 [−.000021, .000182]. Transferring the log-odds adjustment to the selected Sumac Average hurt by .000138, with uncertainty spanning zero.

For the longer follow-up, Chain improved a simpler roster model from .180025 to .179386. Gains were .000510 under team and event exclusion and .000575 under map exclusion. The earlier three-second forecast with the same roster design reached .179376. Sumac Average remains ahead at .152308. Most of the useful winner signal comes from anticipating the first loss.

### What did the player react to?

In the [smoke study](development/jarrahcue.csv), 120 of 432 silent players facing a smoke-screened opponent who had recently fired shot within a second. Of those, 95 aimed within ten degrees of the opponent’s pause position. Only 19 crossed into that range after the pause. Forty-two dealt damage to the named opponent within a second. Across 3,274 silent player observations, adding source gunfire and aim changed shot Brier from .116885 to .116432 [−.000332, .001287 gain]. Hearing, tracer visibility and intent are unknown.

[Exact footstep cadence](development/jarrahview.csv) scored .036294 against .036270 for counts on 83,410 quiet player observations. An exploratory shared-step gain for kills weakened when the choice of reporting teammate changed. Keep the counts baseline.

Run jarrahvalue16, jarrahnet16 and jarrahrace16 after Iroko, then jarrahscore16 and jarrahdeck16. Jarrahbank builds the common GPU features. Run jarrahview16 separately. For jarrahcue16 use arguments 0, 1, 2 and repair in separate sequential calls to prepare local event poses, then run without arguments. All comparisons use development data. Strict excludes both teams, event and map. Map-only may share series. Intervals resample series at fixed predictions. Secondary analyses overlap. Both reserves remain closed.

## Kauri · Can firing rhythm predict who hits back?

**In the 125 ms after a pause during a fight, two previous shot intervals helped predict who fires first.** Across 7,201 fresh injuries with both players still alive a quarter second later, four-outcome Brier dropped from .447923 to .387861. This is a 13.4% reduction against a clock using role and time since last shot. The [cadence study](development/kauricue.csv) is exploratory. The planned test of whether the latest turn added information gave a much smaller result.

- The four outcomes are victim first, attacker first, tied or neither by eight ticks after the pause. The training-only clock learns the distribution of each player’s next firing tick. One interval scored .395945. Adding the preceding interval gained .008083 [.006599, .009601]. When the last two gaps were six then seven ticks in the active sample, 1,596 of 1,816 next observed gaps were six. Only one was another seven. A weapon cycle can look like a fast reaction.
- Compared with elapsed time alone the two-interval clock improved ordering in 60/61 series. Accuracy rose from 69.5% to 73.8%. Victim-first calibration error rose from .0095 to .0153. For the downstream models the timing features for each training example exclude its own series.
- Did the victim deal the next gun damage involving them, against their attacker within one second? Adding the timing model to the firing and pose controls reached .123502 vs .124970 with elapsed time and .126423 for the base controls. Recent turning alone scored .126211, almost identical to .126186 substituting an older turn. Of 629 victims acquiring alignment within ten degrees, orientation alone sufficed for 507 who would have missed that threshold with translation alone. Neither attention nor deliberate reactions follow from these observations.
- The cadence model worsened victim-side round Brier from .154432 to .155561. Among 764 first calls at 40%, 407 correctly anticipated an answer. Only 16 correct calls provided half a second of lead. The median was three ticks, about 47 ms.

### Forecasting before the first loss

On 24,968 regular preplant pauses, [Link](kaurinet16.py) predicts an opening exchange by one second or later by three seconds. It scores 50 directed opposing pairs and no exchange. The opening event was firearm damage in 5,374 cases and an attributed casualty without earlier qualifying damage in 41. Ties at death allow damage. The model also forecasts first gunshot, individual actions, return kills and survival. All these are spectator estimates. No future event selects an input.

| What happened after the opening exchange | Cases | Opening side won | Trades by 3 s |
| --- | ---: | ---: | ---: |
| Opener kills that target first | 3,243 | 70.6% | 324 |
| Target kills the opener first | 630 | 34.1% | 69 |
| Another pairing gets the first kill | 532 | 55.3% | 56 |
| No attributed kill | 1,010 | 58.3% | 0 |

The table groups by realized outcomes and cannot measure the effect of initiating a duel. Link averages over the four possibilities for every potential opener. A different pairing receives the direct model’s probabilities renormalized outside the first duel. Direct learns the opening and kill tasks separately.

The [primary test](development/kauriscore.csv) favored Direct. Summed first-kill Brier including no death and unknown source was .231187 vs .232114 for Link, an excess of .000927 [.000274, .001548]. Direct also won with teams and event excluded by .001064 and map excluded by .001952. The direct output trained inside Link scored .231228. Use Direct for the next kill and retain Link’s breakdown for studying failure modes.

Short aim, motion and weapon history reduced first-shooter Brier from .519574 to .514845. Rotating these features among living teammates scored .519670. Removing estimated listener cues scored .523349, moving cues to the wrong teammate .516838, averaging by team .515615 and repeating the older half-second .517561. Removing movement and projected lines raised first-kill Brier to .236722. Trade Brier improved from Iroko’s .015842 to .015637 [.000036, .000378 gain]. With the same roster prices, Link’s winner Brier was .179402 vs .179349 for Direct.

### Two checks on the longer game

In [friendly information only](development/kauriview.csv), personal step estimates mainly identified who would enter a fight. In a three-stage decomposition, predicting involvement accounted for 94% of the gain over team step counts. The estimated contribution from converting an opening hit into a player-count lead at both five and seven seconds was slightly negative and uncertain. Adding estimated teammate aim coverage gave no reliable benefit either.

The [winner audit](development/kaurivalue.csv) reproduced Sumac Average .152308 vs .180025 for a direct roster model. Rebuilding the last adjustments and erasing later history found no timing leak in those channels. The post-Credit gain of .018763 is vulnerable to repeated selection. A deliberately intensive search over synthetic histories with randomized series residual signs produced a median apparent .018854 gain on reused data and failed on excluded signs. This is a stress test, with no estimate of the actual bias. Keep Sumac exploratory.

Run kauribank16 after Iroko and Reticleraw, kaurinet16 with three seeds, then kauriscore16 after Jarrah Value and kaurideck16. Run kauricue16, kauriview16 and kaurivalue16 independently. Strict excludes both teams, event and map. Map-only may share series. Intervals resample series at fixed predictions. Both reserves stayed closed.

## Laurel · Who fires next before the first hit?

**Modeling each of the ten players’ firing times helped forecast the next shooter. Most of the gain over elapsed time survived without the two previous shot intervals.** The difference matters for understanding Kauri’s result. Weapon family and readiness already tell us when another shot is likely. We still have little evidence that finer timing improves winner prediction.

### Ten clocks at one pause

Start from the same 24,968 regular preplant pauses. The [primary comparison](development/laurelscore.csv) covers 3,420 active pauses with gunfire from a living player but no opposing gun damage in the last second. Over the next eight ticks, or 125 ms, 1,187 had a unique first shooter, 36 a tie and 2,197 silence. Score the ten possible shooters, tie and silence together using summed Brier. Short rounds stay in the sample.

A [training-only table](laurelbank16.py) estimates a distribution over the next eight ticks and no shot for each player. At every level it removes the queried series, including from training features. Age groups by ticks since last shot. Family adds weapon group, Timer adds estimated cooldown, Period adds the latest firing interval and Sequence adds the preceding interval. The same neural design uses movement, aim, listener proxies, nearby threats and weapon state to update each actor’s chance of firing. The shorter clock variants retain continuous weapon-state controls. The clocks compete by multiplying the probability of firing at a tick by the probability that all other players fire later. This assumes independent firing times given context. Average the three seeds after this calculation.

| Strict active comparison | Order Brier | Gain for Sequence and 95% series interval |
| --- | ---: | ---: |
| Parallel 12-class head | .323248 | .034399 [.023744, .045009] |
| Sequence without neural updates | .312140 | .023290 [.016705, .029327] |
| Age | .300995 | .012145 [.007221, .016988] |
| Timer, primary | .290269 | .001420 [−.001544, .004248] |
| Period | .287365 | −.001485 [−.002719, −.000239] |
| Sequence | .288850 | — |

The planned gain over Timer remained uncertain excluding teams and event (.001488) and excluding map alone (.002006). The secondary subset of 1,280 active pauses with all ten alive and no opposing gun damage since freeze was more promising. Gains were .006228 [.000612, .012302] strict, .005428 excluding teams and event, and .006920 excluding map. These refits reuse the same development examples. The strict round-win gain there was only .000007 [−.000002, .000017].

- Including ties and silence, Sequence classified 80.8% of active pauses correctly versus 78.0% for the parallel output. When forced to nominate one player, it matched 1,001 of 1,187 unique firings. The parallel output matched 1,019. Prioritize the full forecast for estimating uncertainty, and keep the parallel ranking as a comparator.
- Rotating clocks to teammates hurt badly (.451693). Rotating just the estimated listener cues scored .288362 and removing those cues scored .289127. Dropping explicit potential sight markers scored .295195. The movement ablation scored .287376 and retains short weapon and aim history. The order head uses individual features and competition between all actors. The separate team-message ablation changes the tactical heads only.
- Weighting short damage by the chance of a discharge still leaves considerable uncertainty. On active pauses Sequence vs Timer gave .024341 vs .024304 for opening gun damage within eight ticks, .023456 vs .023459 for trades by three seconds and .179911 vs .179911 for T victory. On all pauses the established Kauri Direct model remained slightly better for first-kill pairs and victory. Round probabilities use the same Jarrah Simple prices for first casualty, trade and survival.

### Testing the timing signal elsewhere

In [1,847 exchanges before mutual damage](development/laurelcue.csv), both players had fired recently and both headings were within 20 degrees. First damage direction within half a second scored .451634 with both prior intervals versus .452700 with elapsed time, an uncertain gain of .001066 [−.000665, .002831]. For only the next eight ticks it improved from .371221 to .369175. Fitting the clock to all discharges in training demos improved eight-tick order from .501891 to .448426. Kill conversion and round prediction did not reliably improve. The winner score in this table sums both side errors.

In [friendly-only tests](development/laurelview.csv) at 1,554 active 5v5 side pauses, adding movement and firing dynamics changed Brier from .081969 to .081572 for having more players alive at both three and five seconds. An earlier window did slightly better. Updating half a second later, repeated injuries helped identify imminent losses. That advantage disappeared with a full second of required warning.

A [separate history test](development/laurelvalue.csv) learned previous-round first-hit and damage advantages after adjusting for equipment inside each training fold. T-win Brier was .182649 vs .182522 without those terms. Given the pair would fight, matching the correct players beat rotated histories by .000352 [.000112, .000606]. The gain over gear alone was uncertain. The larger development gains from extensively selected histories remain unconfirmed.

Run laurelbank16 after Iroko and Reticleraw, then laurelnet16, laurelscore16 after Jarrah Value, and laureldeck16. Run laurelview16 and laurelvalue16 separately. Prime laurelcue16 with arguments 0, 1, 2 and weapons in separate calls before the default run. Strict excludes both teams, event and map. Map-only can share series. Intervals hold predictions fixed. Neither reserve was opened.

## Meranti · Can a trade erase the first loss?

On 24,968 regular preplant pauses the [five-second model](development/merantiscore.csv) improved the forecast of which side would lose more players and when the first casualty would come. Round-win gains were small and depended on the baseline.

### Follow all ten players through the exchange

The primary outcome has seven classes. Nobody dies, or the first death comes by one second or later and the next five seconds cost T more players, both sides equally or CT more players. Use losses from the pause through five seconds, stopping at round end. Include all clocks, even when no contact follows.

[Tree](merantinet16.py) forecasts the first victim, timing, opposing killer, teammate response and survival through three seconds. It weights the five-second forecasts by 13 possible paths through that point. Training sees the observed path in the loss. Held forecasts integrate over every path. Parallel learns the same action targets with a direct five-second head. Cas keeps first casualty side and timing and pools the trade endings. Each uses training-fold class frequencies with half a count per allowed cell. Average three seeds. Lower summed Brier is better.

| Development split | Parallel | Cas | Tree | Tree gain over Parallel, 95% series interval |
| --- | ---: | ---: | ---: | ---: |
| Strict, primary | .340973 | .334325 | .333609 | .007364 [.006074, .008579] |
| Exclude both teams and event | .340454 | .333484 | .332649 | .007804 [.006635, .008990] |
| Exclude map | .338301 | .333208 | .332438 | .005863 [.004869, .006882] |

Strict also excludes the map. The three refits reuse development data and map-only can share series. Resample 61 series holding forecasts fixed. Tree beat Parallel in 57 strict series. The direct head initially pooled all players together, which can blur side differences. A subsequent strict test pooled players and maximum pair activations separately by victim side for both models. Tree still improved from .335783 to .332765, a smaller gain of .003018 [.001818, .004221]. This is the more demanding comparison.

- Trade and survival detail contributed .000716 [.000392, .001040] over Cas in strict. Among 3,420 pauses with recent living gunfire and no opposing gun HP the gain was .001753 [.000685, .002877]. On 18,669 quiet pauses it was uncertain. The late outcome, which scores any first death in the initial second as a miss for all three later directions, improved from .291504 to .287583 over Parallel.
- Reversing projected movement, switching motion to teammates or removing the main movement block cost .003444, .003441 and .003732. Short weapon and pose history remained. Rotating this short history separately cost .000574. Removing listener estimates or explicit sight flags changed little. Team-average listener inputs did slightly better. Smoke, flash, aim, gunfire, steps and geometry are demo proxies. These tests cannot identify what anyone perceived.
- Of 3,961 first losses without a qualifying trade, the victim side lost more players by five seconds in 3,411 and won 27.4% of rounds. When the trader survived through three seconds, 74 of 415 lost more and 54.9% won. When the trader died, 24 of 34 lost more and 29.4% won. These are descriptive outcomes with different starting conditions.

### Can the team turn pressure into a plant?

The [site model](development/merantivalue.csv) uses C4 travel, estimated recovery after a drop, the deadline and both teams' projected access. The primary T-win comparison was inconclusive at .179990 vs .180025 with roster and clock alone. For a plant within 15 seconds Brier improved from .070272 to .041878. C4 timing alone scored .049102, stationary positions .042334, earlier motion .042292, rotated movement .042304, the wrong carrier .045232 and swapping defender sites .045755. Each paired strict interval favored the full model.

[Exploratory win pricing](development/merantiprice.csv) fits the chance of a T win for all eight combinations of plant and five-second balance, using identical current features to the site model. It approximates the joint probabilities by multiplying held marginals. Strict Brier changed from .179990 to .179359, a .000631 gain [.000248, .000991]. The gain was .000426 excluding teams and event and .000560 excluding map. Balance alone scored .179344 strict. Adding a plant forecast brought no reliable advantage. The neural win estimate was .180317 vs .180876 with roster alone. Transferring the joint correction to the stronger Rowan Credit forecast moved .171071 to .171320. Keep the stronger baseline.

### What changed around the shooter?

In [1,847 exchanges](development/meranticue.csv) the primary test of lateral cover for three-second shooter death was inconclusive at .184031 vs .184168. Cover did help predict both players surviving with the sightline closed after half a second, .114382 vs .141201. Adding the other opponents' aim and sight to a duel baseline improved death prediction from .195047 to .184168, gain .010878 [.007117, .014681]. Matching each additional aim to the correct opponent was inconclusive.

In [6,104 friendly injury reviews](development/merantiview.csv) half a second after impact, teammate shot order offered little for victim death within two seconds. Estimated teammate step reports improved prediction of friendly damage to any opponent before the victim died from .135227 to .134065. The gain for hitting the original attacker was only .000038 [−.000073, .000147]. Only 31 of 416 alerts correctly anticipated friendly damage at least a second in advance.

Run merantibank16 after Iroko, merantinet16 after Kauri, then merantiscore16. Run merantivalue16 with Wakeroute, Leanclock, Passagegrid, Jarrah Value and Rowan Credit available, then merantiprice16 and merantideck16 with Kauri scores. Run meranticue16 with extract after Laurel and again without arguments. Run merantiview16 separately. Development only. Both reserves stayed closed.

## Nyssa · Who falls second?

The clearest gain was in individual survival. On 24,968 regular preplant pauses, forecasting the first two casualties and the remaining risk improved five-second death Brier from .043477 to .039987. A separate adjustment for the team's likely losses brought it to .039323. The stronger round-win baselines still held up.

### A second threat beyond the main duel

The [primary comparison](development/nyssascore.csv) adds the next strongest opponent, angular separation, supporting teammates and reciprocal pressure to a model with each player's strongest incoming and outgoing threat. Both use all 50 directed opposing pairs for the first casualty, trade and trader survival. Top limits the extra summaries given to each player. Full adds the other relationships. [Threat estimates](nyssabank16.py) use aim, readiness, estimated sight and short projections of movement, with smoke and flash checks. They have access to both sides.

[The model](nyssanet16.py) forecasts the first casualty by three seconds. For every possible first victim and time bin, it estimates which other player will die next by five seconds, or nobody. The second forecast depends on the first victim's side and timing, with the victim excluded from further deaths. Finally it scores each remaining player's risk conditional on occupying neither position. This includes deaths after three seconds when there was no qualifying first casualty. Only the training losses use realized sequence positions. Average three seeds after integrating possibilities. Six tied first and second deaths are ordered by slot.

| Development split | Direct death | Top | Full | Full gain over Top with 95% series interval |
| --- | ---: | ---: | ---: | ---: |
| Strict, primary | .043477 | .040210 | .039987 | .000223 [.000165, .000286] |
| Teams and event excluded | .043469 | .040097 | .039891 | .000206 [.000152, .000262] |
| Map excluded | .043441 | .040265 | .040075 | .000190 [.000138, .000241] |

Average binary Brier over living players, then equally over pauses. Strict excludes both teams, event and map. These are overlapping development refits. Map exclusion can retain series. Resample entire series with predictions fixed. Full beat Top in 52 of 61 strict series and the direct death head in all 61. Meranti's earlier split model scored .046954. The larger direct comparison includes the benefit of access to the pair-based first casualty forecast. The direct per-player head uses actor and team features without this probability.

- Among 206 pauses with at least one player in two opponents' potential sightlines, Full improved over Top by .007764 [.002541, .014077] across all players. Among just the 232 exposed players, 65.5% died. Top predicted 55.5% and Full 68.2%. In the 18,669 quiet pauses the primary gain was only .000020.
- Rotating threat summaries to a living teammate cost .000373, reversing movement .000434 and removing the main movement inputs .000479. Short aim and movement history remained. Follow-up controls removing explicit angle and support terms cost .000049 and .000044 respectively. These overlap.
- Estimated listener cues made a small difference. Removing steps while keeping guns cost .000114 [.000035, .000194]. Removing guns while keeping steps changed error by −.000008 [−.000041, .000027]. Removing both cost .000115, assigning another teammate's estimates .000097, averaging the team .000091 and repeating the older half-second .000052. Own actions and other players' recent firing and movement remain. The listener flags use distance and discard bins with nearby friendly sources. A demo cannot establish who heard an emission or why someone moved.

### What follows the opening death?

Of 4,410 pauses with a death by three seconds, 1,985 had another by five. Over all pauses the eleven-class summed Brier for the second victim or no qualifying second improved from .132512 direct to .125985. Tying the two timing bins scored .125955. The extra timing distinction had uncertain value. Full improved five-second timing and balance Brier to .331150 from Meranti's .332765 and Nyssa's parallel .335016.

| Observed second casualty | Pauses | First victim's side won |
| --- | ---: | ---: |
| None by five seconds | 2,425 | 26.2% |
| Another teammate | 914 | 13.0% |
| First killer | 651 | 53.0% |
| Other opponent or unknown first killer with opposing second casualty | 420 | 52.9% |

The killer going down next need not satisfy the stricter firearm trade definition. These observed groups differ in prior advantage, time and opportunities to act. They cannot establish the effect of forcing a trade.

### Match individual survival to the team forecast

The [follow-up](development/nyssaprice.csv) enumerates each side's 32 possible casualty sets. Start with the individual odds, then scale the mass within each of four outcomes to match the separate balance forecast. This preserves relative odds within each outcome and makes player risks sum to the team's expected loss count. It does not preserve the forecast order of deaths. The replay retains the original sequence estimates.

- Death Brier improved by .000664 [.000552, .000778] strict and reached .039232 and .039320 under team and map refits. Even with at least two alive on both sides the gain was .000409. Applying the same adjustment to the direct forecasts yielded .040260 strict, leaving .000938 [.000849, .001025] in favor of the adjusted sequence. Swapping risks across teammates kept team counts unchanged while worsening player Brier to .050470.
- T-win Brier was .179990 for Meranti Race and .179204 when integrating over the four balance outcomes. Adding the two exact casualty counts gave .179263 and adding estimated equipment loss .179243. Transfer of the balance adjustment to Rowan Credit scored .171267 vs .171071 and to Sumac Average .152488 vs .152308. These heavily explored references remain stronger.
- A [separate carrier study](development/nyssavalue.csv) linked Meranti survival and plant forecasts. Its primary transfer to Rowan Credit scored .171080, an uncertain change. Plant within fifteen seconds improved from .041878 to .041487. The gain over assigning a teammate's mortality was .000077 [.000019, .000142]. Most improvement in carrier mortality came when the holder was the only surviving attacker.

### Distinguish help from another fight

In [3,694 shooter observations](development/nyssacue.csv), projecting movement did little to identify which outside opponent would kill the shooter. Strict summed Brier was .189652 vs .189216 for current geometry. Teammate coverage helped identify the first outside opponent damaged by an ally before outside damage or death to the shooter, with the shooter surviving three seconds. This scored .190213 vs .198932 omitting coverage and .199535 reassigning it. Static coverage scored .190628. Another fight elsewhere can satisfy this outcome.

In [8,169 friendly injury reviews](development/nyssaview.csv), a quarter second after injury, the primary test of distinct shared contacts and spread gave an uncertain .000028 improvement for damage from a different rival. Matching individual contacts across three estimated views improved from .108067 to .106784. Using only changes in the position of a lone visible contact gave .107607. The latter beat lagged and teammate substitutions. The tracking signal did not reliably improve round wins.

Run nyssabank16 after Meranti and Kauri. Run nyssanet16, nyssascore16 and nyssaprice16. Run nyssavalue16 after Meranti Value, then nyssadeck16 with Kauri scores available. Run nyssacue16 with extract once after Meranti Cue and again without arguments. Run nyssaview16 separately. Both reserves remained closed.

## Osier · Can we predict danger a full second ahead?

The best evidence is for forecasting who dies later in an unfolding fight. Identifying a player before they even fire or exchange gun damage remains harder. The changes did not improve the strongest round-win forecast.

### A direct comparison with the same view of the fight

Use the same 24,968 regular preplant development pauses, averaging binary Brier over living players at each pause. The [primary target](development/osierscore.csv) is death after tick 64 through tick 320. Earlier deaths count as negatives, and the clock stays in the sample if the round ends early.

[Osier](osiernet16.py) gives both forecasts the same learned summary of the five opposing matchups for each player, plus team messages. The direct output scores early death, delayed death and survival. Sequence integrates the first two casualties as in Nyssa and estimates whether a second or residual death happens early. The direct output is trained inside the same network. The pair-level first casualty model supplies extra structure to Sequence. Held forecasts average three seeds and never see observed intermediate events.

| Development refit | Direct | Sequence | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Strict, primary | .036467 | .036086 | .000381 [.000295, .000463] |
| Teams and event excluded | .036448 | .036043 | .000406 [.000321, .000489] |
| Map excluded | .036482 | .036129 | .000353 [.000275, .000432] |

Strict additionally excludes the map. The gain was positive in 53 of 61 series. These refits reuse examples, and map-only can retain series. Intervals resample series at fixed forecasts. For any death by five seconds, strict Sequence scored .038968 vs .039690 direct and .039987 for Nyssa. Timing and balance improved to .329807 from .331150. The neural round score was .180250 vs Nyssa's .180195.

- The [pressure history](osierbank16.py) tracks aim, static rays, active smoke, coarse flash reports, distance and possible sight at −32, −16, −8 and zero ticks. Dropping the entire new matchup summary worsened delayed death to .037031. Repeating the current frame scored .036080 and reassigning earlier tracks among opponents scored .036043. The useful part appears to be direct access to current pair information. These tests give no reliable advantage to tracking the correct rival over that short history.
- First personal firearm damage has five classes, with incoming and outgoing split at one second through three, plus none. Simultaneous damage counts as outgoing. Summed Brier improved from .120404 to .113325 with the matchup summary. Predicting the delayed event alone improved from .042241 to .039816. Repeating the current frame scored .039787.
- Reversing movement projections cost .000069 on delayed death. Removing the main movement inputs cost .000097. Removing anonymous listener flags, giving them to a teammate or averaging across the team produced no reliable delayed-death gain for the original estimates. The models retain other movement, weapon and firing inputs. Neither sight nor a nearby sound establishes perception.

### When player forecasts disagree with team forecasts

[Probabilistic reconciliation research](https://proceedings.mlr.press/v244/zambon24a.html) considers how to make joint forecasts respect aggregate constraints. Here the [follow-up](development/osierprice.csv) gives each player three states and enumerates casualty sets on each team. It rescales their probabilities to match all seven team outcomes, including the timing of the first casualty. We checked the calculation against full three-state enumeration for five small lineups. It preserves relative probabilities within an outcome under an independence assumption.

Strict delayed Brier reached .035899 vs .035977 for the similarly adjusted direct forecast. Matching just four balance classes gave .035888. The extra timing constraint offered little. A strict-only 50/50 average of Wake and Osier five-second player risks, using Osier timing shares and the seven team probabilities, scored .035578. Wake alone with the same timing adjustment scored .035593. Their difference was uncertain. For death by five seconds the blend scored .038325 vs .038747 for adjusted Osier. Rotating Wake risks over teammates worsened the blend to .041605.

The [separate win experiment](development/osiervalue.csv) adjusted Sumac by the difference between pricing Nyssa and Wake casualties. Strict Brier worsened from .152308 to .152802. The deterioration was concentrated in within-round changes already reflected in the stronger baseline. Replacing one prior-round memory term also failed to establish an improvement. Wake's older map and team folds differ from the current folds, so blended tests use only matched strict forecasts.

### Visibility, response and attribution

The [Counter-Strike action valuation paper](https://arxiv.org/pdf/2011.01324) discusses how uncertain it is to assign credit for movement and utility. We separate finding a new target from surviving the exchange.

- Across [3,694 shooter observations](development/osiercue.csv), only 85 met the new-target criterion. The shooter had to rotate toward a different opponent and acquire an open angle at a sampled time. Extra emission and movement features scored .043081 vs .042604 on the static comparison. Of 2,990 shooters still observed and alive half a second later, updating all outside threats helped forecast subsequent death through the original three-second deadline. Brier was .137350 vs .153856 with the duel and roster, and .141209 with outside geometry a quarter second older. Shuffling current enemy aim scored .137221. Exact opponent attribution remains uncertain.
- The [friendly-only test](development/osierview.csv) covered 83,410 quiet full-health 5v5 player pauses. On 1,646 with a fresh estimated footstep, adding teammate angle coverage improved the chance-of-contact score by only .000060 [−.000008, .000128]. The outcome requires gun damage after a second without earlier personal firing, gun damage, killing or death. The test uses static map geometry and friendly state.

Run osierbank16 after Nyssa and Estuary, then osiernet16, osierscore16, osierprice16, osierpolicy16 and osierdeck16. The blend uses Wake Site Readout. The viewer uses Kauri exchange probabilities for the opposing ring. Run osiercue16 after Nyssa Cue, osierview16 and osiervalue16 separately. Both reserves remained closed.

## Pecan · Can we name the player before their first shot?

**Nearby firing angles changed which player the model picked.** At the first pause either forecast reached 25%, adding possible openings to the same player model found 340 qualifying deaths vs 316 in 1,057 rounds. On the 150 disagreements the score was 54 vs 30. [Matched calls](development/pecanpolicy.csv) improved by 2.27 percentage points overall [1.04, 3.52].

### A second without personal contact

The [GPU model](pecannet16.py) uses 50 directed opposing pairs. Each player pools the strongest opponent signal in each learned channel and shares a summary with teammates. The first second has four possible outcomes in priority order — death, opposing gun damage either way, a shot or none. The last means quiet for this target. A nearby grenade, another player shooting or footsteps can still occur. For each surviving branch, predict the first gun damage direction across ticks 65–320 and whether the player survives through five seconds. Ties count as dealing first. Training also covers kills, trades, deaths and round results. At the pause every branch is unknown.

The primary event is a quiet second followed by death by five seconds. It occurred 6,218 times. Score all 24,968 development clocks equally, averaging over living players within each. Earlier activity and early endings without the event count as negatives. Compare the joint forecast to a direct binary head in the same network. [Brier results](development/pecanscore.csv) use three seeds.

| Held out | Direct | Sequence | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Both teams, event and map | .029541 | .029414 | .000127 [.000091, .000164] |
| Both teams and event | .029430 | .029334 | .000096 [.000053, .000138] |
| Map | .029512 | .029345 | .000167 [.000124, .000213] |

The strict gain was positive in 49 of 61 series. Starting with delayed death and then estimating whether the first second was quiet scored .029463. However, at common first calls the direct head got 338 correct vs 335 for Sequence. The improvement in average probability error did not establish better player selection against that head. Map folds can share series. All intervals condition on fitted forecasts and exclude model search. Both reserves remain closed.

### What makes an angle dangerous?

- Removing the Umber and Vale openings raised strict Brier to .029853. Removing the extra site routes alone gave .029415. For gun damage in either direction after the quiet second, removing openings raised .061852 to .063599. Reassigning opponents within each opener's set of opportunities gave .062458. The identity of the opponent matters here.
- Follow-up refits with just the three opening fractions for the extra angle inputs scored .029613. Accounting for smoke gave .029519. Adding proximity and ready aim gave .029424. Replacing the helper's readiness and aim with another teammate's produced .029410 in the full model. This provides little evidence for precise helper attribution. Removing the tactical and round auxiliary losses gave .029482.
- Reversing the main motion projections gave .029463. Removing estimated listener cues gave .029402 and assigning them to teammates gave .029417. Other firing and movement inputs remain. These results do not establish a benefit from knowing who might have heard a sound.
- In a [separate test](development/pecancue.csv) 14,546 hidden recipients had at least two opponents within 800 units. Predict who deals the first incoming gun damage at 64–192 ticks, with early, tied, distant and absent hits in a sixth class. Probing both players' possible paths improved strict summed Brier from .137648 to .136761. Equal direction weights scored .136396. The evidence favors exploring possible openings, with little support for extrapolating the current heading. Only 76 of 334 first calls at 25% identified the right attacker in time.
- The [friendly information study](development/pecanview.csv) covered 83,410 quiet, full-health player observations in 5v5. Adding personal smoke estimates to teammate reports improved gun damage Brier from .036207 to .036149. Estimated immersion accounted for most of the signal. At the same pause, 28 of 190 immersed players and 27 matched teammates outside smoke had a qualifying exchange. Nearby players may share the danger. This test starts at tick 64 and excludes other early activity as detailed in [the protocol](pecanview16.py).

### What changes the winner forecast?

Delayed death regardless of activity reached .035396 vs .035578 for the prior Wake and Osier blend. Imposing Osier's seven team outcomes on Pecan worsened this to .035580. Overall five-second mortality still favored the earlier blend slightly, .038325 vs .038381.

The [win test](development/pecanprice.csv) estimates who will deal or take first damage after the quiet second and survive. Average over possible casualty counts, approximating contacts by their conditional means. Strict Brier edged from .179232 to .179181 [.000005, .000101 gain]. Rotating contact rates among teammates scored .179176. Team and map refit intervals included zero. Applying the change to Sumac yielded .152309 vs .152308. Keep Sumac unchanged.

[Early pair history](development/pecanvalue.csv) also failed to improve Sumac, scoring .152324. When both opponents returned close to their earlier ten-second positions, 43 of 473 pairs exchanged damage again. Matching on demo, lag and current and earlier geometry risk left 291 comparisons. Both the previously connected pairs and controls had 13 exchanges each.

Run pecanbank16 after Osier, Wake Route, Umber and Vale. Run pecannet16 normally then with `--detail`, then pecanscore16, pecanprice16, pecanpolicy16 and pecandeck16. The desk also uses Kauri. Run pecancue16, pecanview16 and pecanvalue16 separately. All estimates are exploratory.

## Quince · Who will trade damage with whom?

**Estimated footsteps helped identify the first defender to hit an opponent.** In a separate [friendly information test](development/quinceview.csv), 2,663 CT pauses had potential step reports and 336 had an eligible first exchange with a unique pair. Ranking one defender from personal step timing got 164 right vs 91 with team totals, movement, equipment and activity. That is a 2.74 percentage point gain [1.94, 3.57] over all eligible pauses. Older reports got 129, rotating listeners got 103 and simply picking the highest count got about 151 with fractional tie credit.

The result is exploratory. All ten had to be alive and the friendly side gun-silent in the preceding second. Score first opposing firearm HP in ticks 64–320 with no earlier damage exchange, friendly shot or death. No hidden opponent positions enter those player forecasts. The primary test of movement after possible gunfire was inconclusive. In 335 pairs matched on earlier movement and gear with stable pre-cue turns and no prior step reports, 57 possible listeners vs 38 teammates turned over 20 degrees in the last half-second. Proximity and role could drive both observations. The demo cannot establish who heard a sound or why someone turned.

### An exchange model for all ten players

The [spectator network](quincenet16.py) asks a more specific question at each of 24,968 development pauses. Can we name the opposing player and the direction of the first firearm damage for each living player? Require a quiet first second for the focal player as in Pecan. Then forecast the first exchange in ticks 65–160, followed by 161–320 if none yet. At prediction time sum over these possibilities. An earlier interruption or no qualifying exchange goes into the eleventh class. There were 15,082 qualifying exchanges among 207,968 living perspectives. Two perspectives can describe the same fight.

The network updates 50 directed pairs using each player's pooled threats and teammates. For each exchange predict a return hit within a second and the two players' survival, separating trades from other mutual deaths. All outcomes stop at five seconds. The [primary comparison](development/quincescore.csv) uses a direct 11-way head in the same network. Sum squared errors within player, average over living players within each clock, then over clocks.

| Held out | Direct | Sequence | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Both teams, event and map | .138100 | .137481 | .000619 [.000467, .000778] |
| Both teams and event | .137863 | .137196 | .000667 [.000509, .000835] |
| Map | .137610 | .137017 | .000593 [.000425, .000758] |

Strict improved in 50 of 61 series. Direct-only training scored .138139. Sequence improved paired trade Brier from .005019 to .005009. Return damage improved by .000030 [−.000003, .000063]. Removing nearby firing angles worsened the primary score to .139784. Reassigning the angles among opponents gave .138795. Reversing movement gave .137778. Withholding listener flags gave .137496, an uncertain change in this spectator setting.

### If both players move

[Joint paths](quincepath16.py) test 49 possible position pairs at one and two seconds for 104,776 opposing pairs within 1,200 units. Keep aim and height fixed and stop movements at approximate obstructions. Screen eye-to-eye rays with current smoke. These are possible lines. Future smokes, flashes, actual movement and perception are unknown.

In follow-up GPU refits, uniform direction weights gave .136283 vs .137476 with the same extra input columns zeroed. Gains were .001193 [.000942, .001449] strict, .001195 holding out teams and .001157 holding out maps. Only keeping single-mover mass gave .137406. Duplicating the one-second sample at two seconds gave .136899. Ignoring smoke on these new rays gave .136601. Recent heading weights scored .136111 and reversed weights .136249. Against Pecan, quiet-then-contact Brier improved from .061852 to .061059 and quiet-then-death from .029414 to .029197. The neural round score was .182336 vs .181903.

For [14,546 hidden recipients](development/quincecue.csv), modeling early and later incoming hits separately scored .134515 vs .135355 with direct occurrence and the same opponent probabilities. Calibrating high scores within training series reached .133966, with uncertain improvement over the timing model. At 20% it identified the correct attacker in 89 of 363 calls with 1.61 seconds median lead. Reassigned path controls remained competitive on common calls.

### Round and objective forecasts

[Matching incendiaries against missing opposing smokes](development/quincevalue.csv) moved strict Sumac Brier from .152308 to .152301, gain .000006 [−.000004, .000017]. Keep the incumbent. A secondary plant test combining approach, inventory, kits and active fires with Nyssa improved 15-second plant Brier from .041487 to .040359. At 50%, warnings with at least five seconds of lead increased from 546 to 575, with 26 more false alarms and 25 fewer total hits. Precise teammate assignment remains uncertain.

All intervals resample whole series at fixed forecasts. Development selection is extensive. Map-only folds may share series. Both reserves stayed closed. Run quincebank16 and quincepath16 after Pecan, then quincenet16 normally and with `--paths`, quincescore16, quincepolicy16 and quincedeck16. Run quincecue16 after Pecan Cue, and quinceview16 and quincevalue16 separately.

## Redbud · Is a teammate in position to trade?

**Distance explains much of the apparent footstep effect.** On 2,663 CT pauses with a possible step cue, the [new friendly baseline](development/redbudview.csv) identified 100 of 336 eligible first damage dealers. Adding personal reports found 159, but simply taking the defender closest to an opponent found 155. With spectator geometry, adding the reports changed 176 correct picks to 165. The difference across all clocks was −0.41 percentage points [−0.90, +0.04]. Among 454 pairs also matched on proximity and geometric risk, the possible listener dealt first damage eight times vs six for the teammate.

Across 4,130 defender and step events near the estimated 1,100-unit range boundary, modeled pulse frequency jumped 66.9 percentage points. Adjusted turning toward the emitter changed −0.93 degrees [−4.29, +2.44]. Proximity can help predict contact without evidence that a defender heard the step or changed behavior. Opponent distances and emitter positions belong in the spectator audit only.

### Cover along possible paths

The [GPU test](development/redbudscore.csv) follows each of Quince's 49 movement combinations at one and two seconds. For each open line, test which stationary teammates could cover the opponent at that position. Check smoke, current weapon, reload, estimated flash, aim and separation of firing angles. The model also sees anonymous step pulses in 125 ms bins, paired with movement. It integrates possible opponents and first damage directions after a quiet second, which duelist dies first and whether the other survives. A paired trade requires one to kill the other by gun, then die to a different teammate of the victim within two seconds. The trader must survive that tick. Everything stops at five seconds.

The fixed primary scores all living players equally within each of 24,968 development clocks. Adding helper coverage improved strict trade Brier by just .000000815 [.000000169, .000001506], from .004995 to .004994. Team transfer was uncertain. Substituting another helper's readiness and aim gave almost the same score. Modeling the death order beat a direct binary trade head by .0000112 but offered no reliable advantage over predicting the six endings in parallel. For the full 61-state outcome the parallel head did slightly better, .139353 vs .139367.

For predicting the opponent and direction of the first exchange, weighting the two movers' paths by recent heading helped consistently. These comparisons omit the new cover and pulse blocks.

| Held out | Uniform directions | Recent heading | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Both teams, event and map | .136239 | .136060 | .000179 [.000097, .000261] |
| Both teams and event | .135880 | .135695 | .000185 [.000095, .000276] |
| Map | .135865 | .135758 | .000106 [.000038, .000176] |

The full spectator model scored .136029. Omitting both sets of anonymous listener flags improved this to .135930. Visible actions, positions and weapon histories remain.

### Update when contact occurs

The [hidden threat test](development/redbudcue.csv) takes Quince's most likely attacker at 14,546 recipient clocks. Forecast who first damages that attacker after at least a second and by three seconds. Projected openings and competing opponents improved summed Brier from .172349 to .168970, gain .003379 [.001845, .005154]. Reassigning projected signals across teammates barely changed the result. The evidence for identifying a specific helper is weak.

A separate analysis asks whether the actual attacker dies to a recipient's teammate within two seconds of a qualifying first hit. Among recipients with allies, this happened 71/314 times when the nearest ally at the pause was within 250 units, vs 30/564 beyond 500. On observed hits, teammate spacing improved Brier from .098277 to .093228 and coverage to .092267. Before the hit, integrating all possible attackers improved .008841 to .008695 over the training prior. Adding coverage to spacing alone was inconclusive there. These are associations with different game situations.

### Round prediction

Keep Sumac Average at .152308 strict equal-clock win Brier. The [plant adjustment](development/redbudvalue.csv) using Quince inventory worsened it to .152372. A secondary team inventory correction improved Yarn 15-second plant Brier from .035304 to .035218, gain .000086 [.000006, .000168], without a round-win improvement.

[Threshold Martingales and the Evolution of Forecasts](https://arxiv.org/abs/2105.06834) motivated a separate [diagnostic of predictable forecast changes](development/redbudpolicy.csv). We estimated next-change slopes only from completed rounds of the same demo, splitting roster changes from stable lineups. Adjusting the current forecast scored .152357. Adding changes in estimated first damage and survival advantage scored .152361. Neither warrants adoption.

Run redbudpath16 after Quince, Tide View and Quince View, then redbudnet16, redbudscore16, redbudpolicy16 and redbuddeck16. Run redbudcue16, redbudview16 and redbudvalue16 separately. The folds overlap, map-only training can share series, and intervals condition on forecasts and omit the extensive selection process. Both reserves remained closed.

## Salal · Who responds after damage?

Across 13,875 fresh preplant gun injuries in 1,798 development rounds, 2,555 had a teammate damage the shooter by tick 128. For 1,636 the first such hit came in ticks 33 through 128. The [GPU study](development/salalscore.csv) predicts the teammate slot for these later hits. The sixth category includes no response and earlier hits. Sum all six squared errors per injury. Keep lethal hits, short rounds and already resolved episodes in the denominator.

At impact the shooter and at least one other teammate of the injured player must be alive. Forecast at impact, 125 ms and 250 ms using the same target. The model estimates first helper damage in two time windows, shooter fate given response timing and round winner given fate. It integrates over predicted outcomes. An ordered trade requires the shooter to kill the recipient by gun, then die by gun to a different teammate who survives that tick, all within two seconds of impact. There were 1,084 such trades.

### The first quarter second

Strict Brier fell from .197192 at impact to .191561 at 125 ms and .185188 at 250 ms. The fixed comparison keeps the last clock, HP, events and live roster identical. Updating geometry and movement from impact improved .188977 to .185188, gain .003789 [.002116, .005410]. This held on first injuries alone and on the 12,061 still open at the pause. Withholding all pair geometry and its changes cost .023789. Omitting step or gun signals individually gave no clear loss. Shifting the whole event history earlier cost .000986, including damage and emissions. The action logs and distance proxies cannot establish hearing.

### Project each player's angle

An independent [impact test](development/salalcue.csv) found that extending the helper's recent movement through static geometry reduced Brier for an ally killing the shooter by any means from .083198 to .082064. Ordered trades improved .063732 to .062856 under that study's broader definition. Taking the better of forward and reversed openings was competitive. Gains for kills at least a second away were uncertain.

We then added those probes to the GPU model at both clocks. Project each helper and the shooter forward by 16, 32 and 48 ticks using the last 16 ticks of horizontal movement. Stop at wall and missing floor probes. Test head and torso lines, smoke and current aim. The following comparisons predict the named later hit at 250 ms. Holding the helper in place keeps the shooter's movement and the same feature count.

| Held out | Current model | Helper fixed | Both moving | Gain over fixed helper and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Both teams, event and map | .185188 | .184100 | .179295 | .004805 [.003167, .006373] |
| Both teams and event | .184242 | .182571 | .177852 | .004719 [.003050, .006311] |
| Map | .185211 | .183587 | .178926 | .004661 [.003013, .006239] |

Strict gains over reversed, teammate-swapped and earlier motion were .005706, .002532 and .001824. Freezing just the shooter had an uncertain cost. At impact moving both beat holding the helper by .002065. At 250 ms, trade Brier improved from .056644 direct to .055120 with timing and .053574 with projections. Direct and timed models were close on the named hit. Removing pooled team messages from that head improved .185188 to .183833, worth testing with the projections.

### Surviving and winning

A [separate cover analysis](development/salalview.csv) uses the last possible sighting near the injured player's aim. Among 5,318 eligible survivors at 250 ms, probing nine body points instead of two center heights improved two-second mortality Brier from .176552 to .174999. In 146 matched pairs with both center rays blocked, death rates were 23.3% with an exposed edge and 13.0% with full cover. The gain weakened by the 500 ms update. The marker is an estimated past position.

In [42 matched pairs](development/salalmatch.csv) where the victim had already died to the shooter by the pause, the injured side won 16 rounds after a trade and eight after a missed trade. We matched series, map, side, counts alive and held win and trade predictions within ten points. Prior win chances averaged 24.7% and 25.3%, but estimated trade chances differed by 2.8 points. Only 42 of 189 trades in 1,717 eligible first episodes matched. This association cannot identify what would happen if a player chose to push.

**Round prediction remains the gap.** On injury clocks the projected model scored .158513 versus .156158 for training on wins alone. On the separate 24,968 standard clocks, keep Sumac Average at .152308. The [inventory tree](development/salalvalue.csv) scored .152315. Preserving Sumac's winner probabilities while adjusting resolution improved four-way 15-second Brier from .152157 to .151909, gain .000249 [.000074, .000422]. Team and map intervals included zero.

Run salalbank16, salalnet16, salalpath16, salalplus16, salalscore16, salalmatch16 and salaldeck16 after Refugegrid and Redbud. Run salalcue16, salalview16 and salalvalue16 independently. All intervals resample series with predictions fixed and omit search uncertainty. Overlapping panels include map-only fits that can share series. Both reserves stayed closed.

## Tupelo · What the fight adds to round odds

**At 250 ms after a fresh gun injury, use Context for the wounded side's round odds.** In the [win study](development/tupelovalue.csv), the fixed primary averaged Salal Winner with a forecast over 16 casualty scenarios. Strict Brier improved from .156158 to .148933, gain .007225 [.006086, .008317]. A simpler direct forecast scored .146860, improving on Winner in 50 of 61 series. Both use the same 13,875 Salal injuries, including 96 already settled at the pause where we left the benchmark unchanged. Sumac's .152308 is on different clocks and remains the reference there.

The direct model starts with a training-only estimate of team strength from living numbers, health, equipment, time and map. It updates the odds with pressure at both sites, the wounded player's and shooter's current exposure, possible counterfire, other players' threats and recent actions. Roster retains the team resources and clock terms. The held results below compare these two at the same instant.

| Held out | Roster | Context | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Both teams, event and map | .148772 | .146860 | .001912 [.000905, .002870] |
| Both teams and event | .146340 | .144535 | .001805 [.000791, .002783] |
| Map | .148248 | .146070 | .002178 [.001151, .003174] |

On the first injury per round, Winner scored .212946 and Context .202214. The smaller gain over Roster (.204876) was uncertain there. Across all injuries, binned calibration error worsened from .00615 for Winner to .01100 for Context. Fitting the prior on injury clocks alone was competitive. Removing recent action flags cost only .000054 with an interval crossing zero. These results support explicit team strength and fight context. They do not identify a particular player reaction as the cause of a win.

An [exploratory check](development/tupeloshift.csv) takes the first disagreement of at least ten percentage points per round. In 660 of 1,798 rounds, Brier improved from .248290 to .231815, gain .016475 [.005728, .026896]. When Context lowered the chance for the wounded side, that side won 130 of 361 rounds (36.0% versus 36.5% forecast and 50.4% from Roster). When it raised the chance, the side won 157 of 299 (52.5% versus 55.9% and 42.4%). These groups are selected by forecasts.

**Predicting trades remains a separate problem.** The 16 scenarios combine deaths of the shooter, victim and at least one bystander on either side. Their integrated win score of .146949 was indistinguishable from Context. A [second test](development/tupeloprice.csv) learned the value of unexpected casualty balance on training data. Summing the GPU death probabilities over individual players gave worse net casualty mean squared error than the training projection (.56816 versus .54673). Applying that difference to win odds hurt Brier (.148036). A trade-only adjustment scored .146862.

### Where the helper can aim

The [GPU experiment](development/tupeloscore.csv) takes nine points across head, torso and leg heights. Test both directions between the shooter and each living opponent at the pause and after 16, 32 and 48 ticks of projected movement. Stop at wall or floor checks. Keep aim, smoke and stance frozen. The reference uses the same heights with only the center column.

The network predicts first teammate gun damage on the shooter in three time bins through two seconds from impact. Integrate shooter fate across those bins. Each live player's auxiliary task predicts firing first, being damaged first or neither over the next half second, followed by six combinations of survival, gun kills and shooting by the deadline. A shot wins a simultaneous tie. All predictions use spectator data.

The primary scores the first teammate's identity if damage begins in ticks 33–128, otherwise none. Sum the six squared errors per injury. Strict Brier was .176415 with full width versus .177601 centered, gain .001186 [.000550, .001847]. Team and map gains were .001176 and .001784. Holding positions fixed scored .182751, exchanging projected lines among peers .183043, and using the projection from impact .181293. At impact itself width gained .000644. For first hits at least a second after the pause, width gained just .000081 with an interval spanning zero.

The sequence beat the parallel forecast narrowly on named help and by .001566 on trades. The parallel version did better on the individual opening and ending scores. Replacing all event bins with older ones cost .020125 on opening, including the effects of older personal shots and damage. Removing both listener proxies cost .000455 on the six endings and assigning them to another player cost .000251. The team summary matched individual cues within uncertainty. There was no clear advantage on named help from estimated hearing. The two-bin Salal trade forecast at .053574 still beat the three-bin .055242. A follow-up adding the body probes to Salal scored .053562.

### Earlier warning

[Possible firing positions](development/tupelocue.csv) improved Brier for another teammate killing the shooter one to two seconds after impact from .051370 to .050813. Modeling whether the shooter and round last to that window gave .050302. Straight-line shortcuts were competitive with directed navigation distances. First calls at 15% were overconfident at 21.8% forecast versus 146 of 800 observed, including 122 ordered trades. Median lead was 1.44 seconds.

In a [friendly information study](development/tupeloview.csv), turning toward a teammate's last possible contact added little. A projected opening from behind cover preceded potential sight of the reported rival in 140 of 375 rounds and gun damage either way in 158. Anonymous step recipients tended to be nearer the report. Tighter distance matching left only 54 pairs and an uncertain delayed response difference. Demos cannot establish perception.

Run tupelobank16 after Salal, then tupelonet16, tupeloscore16 and tupeloplus16. Run tupelovalue16 before tupeloprice16, tupeloshift16 and tupelodeck16. Run tupelocue16 and tupeloview16 independently. All results use development data. Strict exclusions cover clubs, series, event and map. Cross-team stand-ins remain unverified. Panels overlap, map-only training may share series, and intervals hold predictions fixed without accounting for model selection. Both reserves stayed closed.

## Ulmus · Which players could change the numbers?

**Predict each player's next casualty risk and add them up.** At 250 ms after a fresh gun injury we forecast the change in numbers alive through two seconds after impact. Count opposing deaths minus friendly deaths for the injured side. On the same 13,875 development injuries, strict mean squared error fell from .546726 for the linear projection to .515994 using individual risks. This improved 53 of 61 series. The gain persisted on first injuries alone, .489953 to .450158.

The [GPU study](development/ulmusscore.csv) tests all 50 directed opponent pairs. At four horizons through .75 seconds of projected movement, test lines to nine points on each body with static walls, frozen smoke and floor checks. Each player pools the strongest opposing threats. The network predicts the victim's killer among five opponents, other death or survival. It also estimates directed damage timing and whether the player fires first, takes gun damage first or does neither within half a second. Ties go to firing. One of 9,697 attributed gun deaths lacked a matching positive damage report. We kept the two records separate.

The fixed primary uses the expected balance from an eleven-state head. It scored .531101 versus .546726, gain .015625 [.008042, .023144]. Dropping the individual losses gave .519439. The stronger secondary method sums the original network's individual risks with opposing signs. This expectation does not require independent deaths.

| Held out | Linear projection | Eleven states | Individual risks | Gain over linear and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Both clubs, event and map | .546726 | .531101 | .515994 | .030732 [.021381, .039948] |
| Both clubs and event | .543770 | .527620 | .516353 | .027417 [.018577, .036101] |
| Map | .540892 | .532366 | .514819 | .026074 [.017063, .034650] |
| Strict plus all shared players, live rounds | .554384 | .532258 | .518747 | .035637 [.026531, .044842] |

On 13,779 unresolved clocks, the seven-way killer score improved from .121902 with stationary poses to .119630 with projections. Reassigning projected lines to another opponent scored .121847. The no-pair version scored .141799. The balance gain from motion alone was uncertain. Delaying player event bins cost .021377 on the three-way opening score. Removing listener flags left killer scores essentially unchanged and slightly improved opening scores. Emissions and aggregate fight information remain available. This cannot establish what anyone heard.

### Does the balance forecast improve round odds?

The [objective study](development/ulmusvalue.csv) adds exact carrier, drawn C4, plant zone and kit indicators, route estimates and deadline pressure to Tupelo Context. Its primary strict win result of .146141 versus .146860 was uncertain, gain .000719 [−.000302, .001731]. Rotating the carrier while retaining objective status gave .146270. There is little evidence for identifying the specific carrier as the reason for the gain.

The direct neural correction scored .147012. Integrating training-only win estimates over eleven balance states gave .146991. Combining individual risks under an independence approximation gave .146556. Each comparison with Context included zero. Independence is a simplifying assumption for this distribution, especially questionable when teammates trade.

In an [exploratory combination](development/ulmusblend.csv), add half the change from Context to the individual-risk estimate on top of Objective. The weight was chosen after seeing results from the component studies. Strict Brier improved from .146860 to **.145716**, gain .001144 [.000109, .002163]. Binned calibration error fell from .01100 to .00984. Against Objective alone the gain was .000425 [.000102, .000742]. The team and map refits also improved. On the first injury alone .202214 to .202055 was inconclusive. Keep this candidate for follow-up at injury clocks only. The regular Sumac benchmark remains unchanged.

**Roster audit.** In 62 of 83 strict folds, at least one held player appeared for another club somewhere in training. This affected 482 of 3,458 demo pairs. Identities never enter the forecasts. We removed every training demo with a shared player from both training stages and refit the prior, normalization and GPU models. On the 13,779 unresolved clocks the combination improved .148326 to .147064, gain .001261 [.000208, .002258]. The other 96 clocks use the inherited reference in the standard comparison and are excluded here.

### Earlier signals

At impact, the [navigation study](development/ulmuscue.csv) predicts the first opposing firearm casualty one to three seconds later. Earlier casualties count as misses. Incorporating reachable firing lines for every actor improved summed Brier from .252622 to .248310. At a matched retrospective budget of 500 rounds, 125 names were correct versus 97. At common threshold-selected clocks the advantage shrank to 101 versus 97 in 372. Evidence that reachability itself improves win forecasts was weak.

The [friendly study](development/ulmusview.csv) found that some remembered opponents had already died by the pause. Updating public casualty counts and friendly reports improved first-per-round exchange Brier from .102816 to .097923. Additional gun cues provided little clear gain after that update. Lateral probes alone failed to improve the delayed exchange target.

After Tupelo, run ulmusbank16, ulmusprior16, ulmusnet16 and ulmusvalue16. Run ulmusclean16 with --prepare then without it before ulmusscore16 and ulmusblend16. Run ulmusdeck16, ulmuscue16 and ulmusview16 independently after their inputs. All intervals resample series with fixed predictions and omit model search uncertainty. Panels overlap and map-only training can share series. Both reserves remain closed.

## Viburnum — which players fall together?

A duel affects both players' survival. Does it tell us who else will die? Forecast the exact casualty set over all ten players by two seconds after fresh gun damage. Score the sum of squared errors across 1,024 possibilities. The comparator keeps **every individual death probability identical** and assumes independence. In each model, dead players cannot die again. Lower is better. These scores have a different scale from binary round Brier.

| Strict development | Independent | Joint | Gain and paired series interval | Series improved |
| --- | ---: | ---: | ---: | ---: |
| [Quarter second after damage](development/viburnumscore.csv), primary | .519752 | .510774 | .008978 [.007979, .009964] | 59/61 |
| [At impact](development/viburnumimpact.csv) | .652215 | .636812 | .015403 [.014250, .016595] | 61/61 |
| At impact, first injury only | .587921 | .582794 | .005127 [.002520, .007592] | 41/61 |
| Quarter second, first injury only | .486988 | .485790 | .001198 [−.001632, .003710] | 36/61 |

All 13,875 injuries in 1,798 rounds. The clocks start different casualty windows. Only the delayed death target is directly comparable across clocks. It counts deaths 1.25–2 s after damage over players alive at impact, retaining intervening losses as negatives. Updating after .25 s improved individual Brier from .025140 to .024771. The first-only interval included zero. The two fits also use different round context.

**Where the gain comes from.** [Break dependence between the initial pair and the remaining eight](development/viburnumpartition.csv) while preserving each group's entire predicted distribution. At impact this costs .002101 [.001616, .002584]. Restoring dependence within the initial pair alone already takes .652215 to .639958, about 80% of the full improvement. The remaining gain is real on these development forecasts but does not prove coordination. At the later pause the between-group cost is .001946 [.001385, .002490].

Holding out teams and event, map alone, or additionally excluding every shared player from strict training gave quarter-second gains of .009744, .008157 and .009303. The last panel scores 13,779 open clocks. Separate unary fitting gave .525823. Omitting opposing interactions cost .014001 while dropping teammate terms alone slightly improved log loss. Fixed poses gave .523824 and another opponent's paths .521343. Removing nearby sound flags, shifting event bins, swapping listeners and pooling flags each gave uncertain set differences. Some cues remain in the match context.

**Trades and survival.** Predict a gun kill then a surviving ally shooting the killer dead within the window. Conditioning on both players falling improved pair Brier over a direct head from .002648 to .002605. Requiring a full second of lead for the return kill left little clear difference. [Which teammate responds](development/viburnumcue.csv) and whether they trade or fall again showed uncertain extra dependence across 1,066 delayed exchanges. For the separate risk of another opponent killing that teammate before a response, projected exposure improved .028467 to .027770 (gain interval .000271 to .001149). This includes some losses before the original shooter finished the victim.

**Round odds.** Average Objective with a training-only estimate of win chance integrated over the predicted losses. Strict .145489 versus Ulmus .145716, gain .000227 [.000017, .000408]. First-only .202010 versus .202055 is uncertain. Independent risks gave .145480. Better casualty dependence adds no clear win signal. The separate [pricing test](development/viburnumvalue.csv) using Ulmus risks reached .145629 with an interval crossing zero against Ulmus. Carrier mortality Brier improved from team mean .082519 to individual .062094, though forecasts averaged 9.49% versus 11.03% observed. This measures the current carrier dying regardless of subsequent possession.

After Ulmus run viburnumnet16, viburnumstart16 with --prepare then without, viburnumvalue16, viburnumscore16 with and without --impact, then viburnumpartition16 and viburnumdeck16. Run viburnumcue16 and viburnumview16 independently. Development only. Fixed-forecast series intervals omit search and refitting uncertainty. The refits overlap. Both reserves remain closed.

## Willowfin — does the rest of the server matter at impact?

Forecast at the original gun injury, including fatal hits. Across 13,875 preplant injuries there were 81,319 living player observations outside that initial pair. In 8,303 of those, the player's first subsequent opposing gun kill or death came one to three seconds later. Predict the opponent and direction, scoring earlier, tied or absent events as null. This gives ten directions plus null per player. Average the summed Brier across eligible players within each injury.

**[Primary test](development/willowfinscore.csv).** Predict early fights first, then late fights conditional on no earlier unique exchange. Strict score .176759 vs .177036 with a single distribution over the same 21 early, late and null outcomes. Gain .000277 [.000149, .000412], positive in 46 of 61 series. Team, map and player-disjoint refits also improved. On the first injury alone the interval includes zero. Conditioning the later fate on a kill improved the four-state survival and trade forecast .141476 to .139972 over its parallel head.

**[Navigation](development/willowfinnav.csv)** mattered more. Straight movement with body-width opening tests gave .180332. Adding current route geometry alone gave .180040. Adding weighted clearance at nearby reachable positions gave .177429, improving 59 series. Directional weights helped again. Swapping a player's route features with a teammate gave .179523. Keeping only their own routes scored .177555 and only their opponent's .178469. Each side's movement contributes information. The probes hold one player still, approximate smoke and ignore some physical constraints.

Reversing the toward and away columns during refitting allows the model to relearn the permutation. A [frozen test](development/willowfinturn.csv) reproduced the Heading predictions exactly, then reversed the columns at inference alone. This cost .000219 [.000162, .000282]. Averaging both directions cost .000106 and substituting a teammate's route features cost .009412. These perturbations can create unrealistic combinations.

Delayed event history cost .008542 on immediate firing versus injury even with pair damage retained. Listener swaps and team pooling showed little difference on the delayed lethal target. Dropping both sound flags slightly improved immediate prediction. Emissions, poses and other actors remain visible to this spectator model. Perception cannot be recovered from these comparisons.

### Round odds at impact

[Two-second model](development/willowfinvalue.csv). The strict roster model scored .155932, current context .153448 and Objective with C4 and kit information .152715. Average Objective and its estimate integrated over Viburnum's casualty distribution. The result was **.151816**, gain .000899 [.000538, .001245], with ten-bin calibration error .00804 to .00580. Holding individual risks fixed and assuming independence gave .151817. The player-disjoint gain was .000968. Map calibration worsened. At 90 seconds or later the strict gain was .002702 across 1,465 injuries. On 1,798 first injuries .204798 to .205290 was inconclusive.

[Three-second comparison](development/willowfinbridge.csv). Combine a player's chance of dying first with their chance of killing first and then dying. Learn the value of team losses only on the training fold. Average each resulting forecast with Objective. Compare against a separate model valuing just the two initially involved players' losses. Both still use the whole board to predict fights. The comparison tests whose predicted outcomes enter the win estimate.

| Held out | Initial pair | All players | Gain and series interval |
| --- | ---: | ---: | ---: |
| Both teams, event and map | .152261 | .151814 | .000447 [.000155, .000729] |
| Teams and event | .149567 | .149084 | .000483 [.000153, .000809] |
| Map | .151780 | .151287 | .000493 [.000210, .000774] |
| Strict plus every shared player | .153012 | .152592 | .000420 [.000140, .000701] |

Pricing only the remaining players gave .152242. Removing the second pass of opponent messages gave .151998. The three-second estimate essentially tied the strong two-second model. Explicitly including deaths after a kill had uncertain incremental value, as did navigation for the win target alone. The first-injury comparison was inconclusive. This exploratory analysis approximates losses as independent and omits tied first exchanges and non-gun deaths without an earlier gun kill. It measures prediction, with no causal credit assigned to a player.

After Viburnum run willowfinbank16, willowfinnet16, willowfinscore16, willowfinnav16 first normally then with --score, and willowfinturn16. Run willowfinvalue16 before willowfinbridge16 and willowfindeck16. Run willowfincue16 and willowfinview16 separately. Development only. Overlapping panels, repeated clocks and fixed-forecast series intervals omit search uncertainty. Both reserves remain closed.

## Xylia — when both players move

Forecast from the instant of the initial hit on the same 13,875 injuries as Willowfin. The first test asks who kills whom one to three seconds later. The second asks which player gains a new sight line, what they do next and whether they survive. All models use development data. Both reserves remain closed.

### Paired route probes

Keep Willowfin's movement and nearby route estimates. Sample up to twelve additional reachable positions per actor in six directions and two bands, up to 300 and 301–575 route units. Test fire lines from each eye to the other's head or chest, holding aim, stance and smoke fixed. Solo moves each actor separately. Both adds simultaneous combinations. Endpoints approximate opportunities. They do not imply both players can occupy them at the same time.

[Summed Brier](development/xyliascore.csv) names the opponent and direction for each living player outside the original duel, with null for an earlier, tied or missing first opposing firearm kill or death. Average across those players within each clock. The primary strict gain over Solo held in 51 of 61 series.

| Held out | Willowfin | Solo | Both | Gain over Solo and series interval |
| --- | ---: | ---: | ---: | ---: |
| Both teams, event and map | .176759 | .174784 | .173339 | .001445 [.001077, .001781] |
| Teams and event | .176409 | .174804 | .173457 | .001347 [.001020, .001667] |
| Map | .176681 | .174494 | .172683 | .001811 [.001505, .002111] |
| Strict plus all shared players | .176831 | .174920 | .173285 | .001635 [.001300, .001936] |

The longer route band carried much of the improvement. Near alone scored .174872 and distant alone .173455. Assigning joint openings to the wrong opponent cost .000695. Keeping only openings exclusive to joint movement alongside Solo scored .173272. The timing decomposition versus direct .173462 was inconclusive. On the first injury of each round, Both improved .122075 to .120304 over Willowfin, but its edge over Solo was uncertain.

### Forecast the response before the line opens

For each player, exclude opponents already in estimated sight in either direction. Sample every quarter second for two seconds. Choose the first new opponent on either screen, resolving ties by visible aim angle then slot. Estimate which side could see the other, whether contact starts before one second, and the opponent's slot. This gives 30 possibilities plus no contact. Only training labels and scoring use future positions.

The [response model](development/xyliaresponse.csv) averages over those possibilities at inference. Flat predicts the same sight states but learns reactions and outcomes in parallel. Both score no contact as a separate outcome. A response is firing before taking gun damage or tied, taking gun damage first, or neither within half a second of the sample. A shot may belong to another fight. Fate combines killing that opponent and surviving through three seconds.

| Outside players, strict | Flat | Conditional | Gain and series interval |
| --- | ---: | ---: | ---: |
| Response, all injuries | .196478 | .193768 | .002710 [.001956, .003400] |
| Response, first injury | .133627 | .132325 | .001303 [.000466, .002136] |
| Fate, all injuries | .205728 | .202527 | .003201 [.002529, .003835] |
| Fate, first injury | .138714 | .137043 | .001670 [.000941, .002414] |

Team, map and player-disjoint response gains were .002450, .002337 and .002511. Much of the gain came from separating no contact. Pool does that alone and scored .194072. Knowing the distribution over specific states added .000304 [.000136, .000471]. Flat slightly improved contact detection itself. Removing anonymous sound proxies improved response Brier to .193369. Spectator inputs still include emissions and player locations.

### Team consequences

[Pricing three-second losses](development/xyliabridge.csv) scored .151865 versus Objective .152715. This tied Willowfin .151814 within uncertainty. Retain the two-second Half benchmark .151816. A [persistent angle model](development/xyliavalue.csv) worsened first-injury Brier from .205290 to .206140. Shrinking toward pre-hit resources at full strength helped first-injury calibration error .02194 to .01467 but left Brier essentially unchanged.

The separate [race for support](development/xyliacue.csv) asks whether an ally kills the original shooter before any ally falls to opposing gunfire. Joint geometry improved three-state Brier from .384878 to .382903, gain .001974 [.001184, .002757]. Wrong teammate assignments cost .000795. The gains did not clearly extend to delayed warnings or win odds versus the marginal model.

After Willowfin run xyliabank16 and xylialabel16. Run xylianet16, xyliascore16 and xyliabridge16. Run xyliareact16, xyliaresponse16, xyliacall16 and xyliadeck16. Run xyliacue16, xyliavalue16 and xyliaview16 independently. Intervals resample series with fixed forecasts. They omit training and search uncertainty. Refits overlap. All effects are predictive associations.

## Yarrowbay · who lands the first hit and what happens to the round?

[Injured team win](development/yarrowbayvalue.csv) improved on 13,875 development impacts in 1,798 rounds. Strict Brier went from .151816 to .150847, gain .000969 [.000512, .001411], 43 of 61 series. First impact improved .205290 to .204366. At 90 seconds or later the change was .128761 to .126238. Overall calibration error fell .00580 to .00455, though first impact rose .02194 to .02387. Gains against Half were .001004 excluding shared players, .000900 across teams and .001022 across maps.

Branch prices overlapping access to both sites and integrates three possible states at 15 seconds over predicted two-second casualty counts. A plant, an end without a plant and continued preplant play each get a separate win estimate. Average equally with Objective. The horizons overlap. Matched site geometry and casualty counts alone scored .151227. The remaining gain .000380 [−.000079, .000816] is uncertain. [Exploratory substitutions](development/yarrowbaybridge.csv) found no improvement with three-second losses at .150944. Raising the two-second branch weight to 75% reached .150451 but raised calibration error to .00685. Keep the original blend on the deck.

[Contact study](development/yarrowbayscore.csv) sampled both directions every four ticks for two seconds after each hit, with wall, smoke, flash and scope checks. Every old sample reproduced. There were 17,733 new player contacts across repeated clocks versus 15,634 at quarter seconds. A pair already exchanged gun damage after impact but before the sample in 913 cases. The grid check flagged 102 unavailable player samples in potentially live slots. Missing poses give no sight. Simultaneous candidates favor closer aim. Simultaneous first hits count as outgoing in both directions.

Chain integrates 30 opponent, view and time combinations plus no contact. For each contact it predicts outgoing, incoming or no pair damage over 32 ticks and then six endings through three seconds. Separate survival with and without a kill, deaths to that opponent or elsewhere, and kills followed by a trade or other death. A trade requires a surviving opposing gun killer within two seconds of the kill and inside the horizon. Only training and scoring use realized paths.

Average live bystanders within each clock. The primary ending test failed against Parallel, which predicts damage and endings separately given contact. Chain scored .219464 versus .219402, gain −.000063 [−.000131, .000006]. Flat scored .222930 and freezing a mover scored .223833. Joint damage and ending Brier improved .233273 to .230291 [.002646, .003311] in 59 of 61 series. Gains persisted across teams .002992, maps .002924 and player exclusion .002902. This secondary result supports predicting coherent sequences. The win study uses separate casualty forecasts.

[Sampling and controls](development/yarrowbayaudit.csv) show 7,383 outside fire-first cases. Only 3,643 dealt the first hit to the sampled enemy, 1,004 took one first and 2,736 saw neither hit. Chain improved fire-order Brier over Xylia on both fine (.212431 to .208592) and original (.193768 to .192264) labels. Removing personal sound flags improved Chain ending Brier to .219062. Swapping listeners also helped the original spectator model. [Firing poses](development/yarrowbaycue.csv) suggest why a discharge alone can mislead. Of 439 successful Xylia Fire calls, 354 aligned with the sampled enemy, 297 with the predicted opponent and 133 damaged that predicted opponent on the shot tick. No bullet impacts were available. After a no-damage shot, adding its direction to previous pose improved next-half-second hit Brier .209164 to .206130. That forecast starts after firing.

After Xylia run yarrowbaygrid16, yarrowbaylabel16, yarrowbaycoarse16, yarrowbaynet16, yarrowbayscore16 and yarrowbayaudit16. Run yarrowbayvalue16 before yarrowbaybridge16 and yarrowbaydeck16. Run yarrowbayview16 separately. Build yarrowbaycue16 shards with arguments 0 2, 2 4 and 4 6 before running without arguments. Paired 95% intervals resample whole series with predictions fixed. Refits overlap, repeated searches add uncertainty and both reserves remain closed.

## Zinnia · who is still available to trade or recover the bomb?

The clearest objective gain came on the 3,026 [impacts with no C4 holder](development/zinniaground.csv) across 913 development rounds. Adding release history, each side's proximity and recent movement toward the release point improved strict Brier for planting within 15 seconds from .055968 to .048862, a 12.7% relative reduction. The paired series gain was .007107 [.004354, .010097]. Calibration error fell from .03837 to .02785. The first unheld impact per round improved .058495 to .052226, and gains persisted across teams, maps and player exclusion. Release age and circumstances alone scored .053605. Reversing team access at inference scored .065610.

The dropper's recorded position approximates where the bomb was released. The item may bounce or travel farther. A live holder overruled 297 apparent releases. Seven unheld clocks had no suitable record. Of 3,019 eligible releases at injury clocks, 762 had a pickup within five seconds. Predicting those pickups improved .171095 to .139033 against release history, though calibration error rose .02149 to .02535. Ending without a plant in 15 seconds improved .157119 to .151010 on unheld clocks. Round win remained uncertain at .120976 to .120754 [−.000711, .001094 gain].

[Named loss pricing](development/zinniavalue.csv) integrates all 1,024 two-second casualty sets. It estimates the value of each player's equipment, C4, kit, role and site access relative to living teammates. On 13,875 impacts, strict 15-second plant Brier improved .103388 to .101991. Rotating only access among teammates worsened it to .105354. Round win improved .150847 to .150782, gain .000066 [−.000001, .000131]. The exploratory variant using identities only in the transition heads scored .150739 [.000033, .000182 gain]. Higher branch weight hurt first-injury results despite overall gains. Retain equal blending.

[Two-kill sequences](development/zinniascore.csv) start with a living player outside the initial duel. Predict their firearm killer and death time, then which teammate trades that killer or dies to them first. Both kills must occur by three seconds, at most two seconds apart. A return requires surviving the trade tick. Earlier unrelated kills are allowed. Average live bystanders within each impact. Strict summed Brier for the full sequence including null fell from .025155 direct to .024816 timed, gain .000339 [.000218, .000465]. Gains persisted on team, map and player-excluded refits. First injury alone was uncertain. Only 1,150 of 81,319 bystander observations completed a sequence. Among clocks with sequences, conditional Brier fell .752870 to .734418. This conditional diagnostic uses outcomes to select observations.

Omitting time cost .000047. Reassigning predicted support among eligible teammates cost .000698 in aggregate and hurt every series. Changing or removing personal sound flags and keeping a mover stationary gave no clear penalty. A [survival adjustment](development/zinnialift.csv) discounted a helper's response odds by their predicted chance of remaining alive into the bin. Strict Brier fell to .024784, gain .000032 [.000004, .000061]. Using survival through the end of the bin reached .024745 in a strict-only exploratory test.

[Updating at the first shot](development/zinniacue.csv) gives a different decision. Among 4,839 distinct outside shots with both players still alive, 3,678 produced a first firearm death within two seconds and 697 involved a supporting killer. Adding teammate sightlines improved named killer Brier from .622451 to .609621 [.008431, .017163 gain]. The wrong teammate scored .612218. Replacing just the within-side killer distribution cost .011118. Correct top choices rose by only 18. Firing angles added little beyond updated camera poses. At 2,412 distinct ensuing kills, sightlines plus updated actions and roster improved next-killer Brier .232319 to .223024.

Run after Yarrowbay. Use zinnianet16 then zinniascore16, zinnialife16 then zinnialift16. Run zinniavalue16 and zinniadrop16 before zinniaground16, then zinniadeck16. Run zinniaview16 and zinniacue16 independently. Keep only development data. Paired 95% intervals resample series with forecasts fixed. Overlapping clocks, refits and exploratory searches limit inference. A better forecast does not establish a causal advantage.

## Aster · recoveries and second engagements

[Recovery forecasts](development/asterscore.csv) name the first T to collect C4 in five seconds, predict whether that takes at least one second and whether the collector survives two more seconds or through round end. A null outcome covers no qualifying recovery. On 3,019 unheld injury clocks, 762 recovered and 712 of those survived. The primary strict comparison of Chain with a direct forecast was inconclusive, .332319 versus .333393 summed Brier, gain .001074 [−.005164, .008128]. Removing movement and facing cost .009543 [.005732, .013590], including .008249 at first eligible injuries alone. Omitting CT actor features cost .004170. Rotating the predicted collector among eligible teammates while preserving aggregate probabilities cost .083656. Personal sound cues added no clear benefit.

On the same clocks, five-second pickup Brier improved from Zinnia .139033 to .131557, gain .007477 [.001503, .013368]. Calibration error fell from .02535 to .01629. Gains held on teams, maps and player exclusion. A [relative arrival model](development/asterrace.csv) improved joint Brier to .327540 but its additional velocity terms did not beat static comparisons at .327175. Release projection uses yaw and one short wall probe. The physical path of the bomb remains unknown.

For 10,849 clocks with a carrier, require that carrier to die and drop first within two seconds, then a teammate to pick up within five seconds of impact. There were 1,354 qualifying drops and 328 recoveries, 272 followed by survival. Integrating over predicted drops improved strict Brier from .055702 to .054541, gain .001161 [.000535, .001907]. Team and map intervals include zero. Only actions through impact enter the forecasts. Post-freeze release labels use Forkdrops. The Leanbomb supplement resolves all 55 subsequent pickups after pre-freeze releases. Seven unheld clocks lack usable origins and stay outside these panels.

[What follows a pickup](development/asterlink.csv) remains harder. Integrating predicted timing and survival improved strict 15-second unplanted end Brier .160907 to .159834 against a matched direct model. Zinnia Ground with casualty estimates was stronger at .150618. Adding half the forecast correction to Ground improved that to .150202. No clear gain for round win or planting.

[Quarter-second update](development/astercue.csv) on 2,150 eligible clocks after a kill. The killer and an opponent must remain alive without a subsequent opposing firearm death involving that killer. Predict who next kills them or dies to them through two seconds from the original kill. With the same updated roster and events, refreshing geometry reduced strict 21-state Brier from .322097 at retained shot poses and .310607 at kill poses to .287511. Gain over retained was .034585 [.026391, .042857]. Wrong helper .303879, fresh poses alone .289330. The strongest evidence concerns an imminent encounter. The update identified 277 of 493 observed exchanges by top choice versus 281 with kill poses.

[At the earlier injury clock](development/asterlift.csv), discounting helpers by predicted survival through the end of the victim death bin improved exact three-player Brier .024816 to .024745, with positive intervals across all refits. Exempting deaths to the same killer worsened this to .024786. [Round win](development/astervalue.csv) with 8 and 24 second paths trailed matched 15 second pricing .150318 versus .150158. Both retain a half blend with Objective at first injury and use full conditional pricing afterward. Enforcing team elimination on unplanted paths scored .150096. Additionally suppressing plants on these paths unless C4 was drawn reached .150083 [.000026, .000130 gain] in exploratory tests. First injury barely changed. These are modeling assumptions on forecast paths.

Run after Zinnia. Use asterbank16, asterpick16, asterscore16, asterpace16, asterrace16, asterlink16 and asterdeck16. Run asterlife16 before asterlift16. Run astervalue16 and asterview16 separately. Build astercue16 with argument pairs 0 1, 1 2, 2 3 and 3 4 before scoring without arguments. All studies use development only. Paired 95% intervals resample whole series with forecasts fixed. Repeated clocks, overlapping refits and model selection limit interpretation.

## Bayberry · Who fights while C4 is loose?

[Joint forecasts](development/bayberryscore.csv) score six possible collectors including none crossed with 50 directed T–CT hit pairs plus no unique hit. Take the first positive opposing firearm damage after the forecast or a qualifying fatal drop, through half a second after pickup, capped at five seconds from injury. Tied distinct first pairs count as null. On 3,019 ground clocks at injury, 534 had both events and 410 involved a different T from the collector. Integrating over collector and timing improved strict summed Brier over parallel heads from .715293 to .711485, gain .003808 [.001876, .005589]. Multiplying the same marginals scored .712979. The pickup itself changed little.

Reassess after one second when both sides still have players, the round continues and the drop remains unresolved, including new fatal drops. Keep the original deadline. On 3,606 such pauses, refreshing position, aim and geometry improved .745500 to .690976 with current health, roster, release history and action packets in both models. Gain .054524 [.045239, .063609], positive in 59 of 61 series. First eligible pause per round gave .772970 to .720497 across 968 rounds. At half a second the gain was .036357 on a different risk set.

- Freezing at current poses scored .697044. Additional movement history gained .006067 [.002379, .009898] and improved team, map and clean refits. Reassigning projected routes to another opponent worsened loss to .708629. Removing sound scored .689741, with no reliable difference. Demo pulses cannot establish perception.
- The largest improvement versus old geometry was on the next hit, .652557 to .591687. Requiring a pickup plus a different named T and directed pair improved .095416 to .092154. The smaller first-pause sample and the comparison with frozen current positions were inconclusive for that target. Timing overlap alone cannot identify protection.
- [After a kill](development/bayberrycue.csv) forecast that killer’s next opposing gun kill or death, naming both participant and direction, one to two seconds ahead. Earlier exchanges count as misses. Of 2,209 clocks, 264 qualified, including 149 trades. Modeling survival through the first second and possible routes improved .213011 to .205942 [.004160, .010017 gain]. Direct with routes scored .208347.
- [Round pricing](development/bayberryvalue.csv) at injury couples safe recovery with predicted two-second casualties. Across 13,875 pauses the change from Certain .150083 to .150033 was uncertain [−.000093, .000194 gain]. On 3,019 unheld clocks, 15 s plant improved .055976 to .049308 and end without planting .153440 to .146977. Release geometry alone scored .048851 for planting. No reliable incremental value from naming the collector.

Run after Aster. Use bayberrynet16, bayberrybank16, bayberryupdate16, bayberryscore16 and bayberrydeck16 in order. Run bayberrycue16, bayberryvalue16 and bayberryview16 separately. All comparisons use development data. Series bootstrap intervals hold forecasts fixed. Repeated clocks, many exploratory comparisons and overlapping refits limit generalization.

## Camellia · Forecast the next fight a second early

[First damage and outcome](development/camelliascore.csv) starts at injury. For each surviving player outside the first duel, predict the first opposing firearm hit given or taken at 1–3 s, naming the opponent, direction and outcome by three seconds. A gun kill in either direction may end with survival or a trade. Both surviving and other endings complete six outcomes. Earlier, tied or absent first hits go to null. The loss averages over players per pause. Of 81,319 player observations across 13,875 pauses, 9,314 qualified.

- Strict 61-state summed Brier .198682 Direct to .198652 Chain, gain .000030 [−.000132, .000195]. Chain integrates first contact across four time bins before predicting the ending. Flat keeps Chain's auxiliary clock and scores .198746. Neither gap is clear. Sharing opening rates between opponents scored .198590, also uncertain.
- Removing projected motion and route probes cost .008565 [.007623, .009501] across all 61 series. Holding the opponent stationary in joint route probes cost .002260. Reassigning those probes cost .000934. Removing the second exchange of information between players cost .000303. Omitting sound, pooling it, assigning it to another player or delaying packets gave no reliable change.
- A single ending model with no time adjustment scored .198784. Making the ending independent of the opponent and first-hit direction cost .000773. Redirect weights each opponent by predicted survival from other players before each late bin, preserving total delayed involvement. This improved .198652 to .198592 across strict, with gains also on teams, maps and clean refits. Reducing total involvement instead hurt. [First disagreements](development/camelliaswitch.csv) gave 54 correct opponent calls against 59 of 484 for unadjusted Chain. The probability gain has yet to produce a reliable gain in useful names.

[Round win at one second](development/camelliavalue.csv) on 13,569 still-open development pauses. Injury-time Brier .153115 fell to .141142 on the updated roster, equipment, clock and action information. Current geometry brought that to .139139, gaining .002003 [.000317, .003636] over the update without geometry. Against the update retaining injury geometry the gain was .000401 [−.000222, .001032]. Averaging prices over four possible two-second team casualty outcomes reached .138926, an uncertain .000213 improvement. The later forecast has another second of observations. C4 and kit status use impact proxies with death and plant corrections.

[After the kill](development/camelliacue.csv), expand training to eligible development gun deaths across the round. With timing and participant held fixed, combat readiness improved delayed role Brier .205942 to .205373, interval crossing zero. An exploratory blend also revising timing and participant scored .203485 [.000992, .003916 gain over Route]. Weapon swaps gave no clear evidence for a specific weapon effect.

Run after Bayberry. Use camellianet16, camelliapair16, camelliascore16 and camelliaswitch16. Run camelliavalue16 before camelliadeck16. Run camelliaview16 separately. Build camelliacue16 using 0 1, 1 2, 2 3 and 3 4 then score without arguments. Only development data. Series intervals hold forecasts fixed. Repeated injuries, model selection and overlapping refits limit interpretation.

## Dahlia · The next fight after a kill

[Development forecasts](development/dahliascore.csv) start at 10,255 opposing firearm kills with a living killer, a live opponent and an ongoing round, drawn from 11,630 kills. Forecast the next gun killer and victim anywhere in the round within two seconds. Each directed pair can occur before one second or at 1–2 seconds. No unique event counts as null. Chain integrates these 101 possibilities for the next damage event to predict the kill. Parallel fits both laws independently. The killer's own next exchange can follow another fight.

- Strict summed Brier .434434 Chain versus .434339 Parallel, inconclusive. Removing both route bands cost .019500 [.016235, .022476]. Swapping opposing route probes cost .003202. Removing active weapon and helmet indicators cost .001990. Sharing information across matchups helped .000918. On Aster's 2,209 clocks the original killer's delayed engagement scored .201738 against Camellia Half .203485 descriptively.
- Reassess 16 ticks later on 9,798 open clocks with no death and an unchanged roster. Keep the original two-second deadline. With current HP, equipment fields, action packets and plant status in both models, refreshing player positions and sight reduced loss from .417659 to .398790, gain .018869 [.015706, .022088]. First per round .436309 to .411003. Gains held on teams, maps and extra demos. Freezing movement at the latest positions scored .398369. Parallel scored .397799. Much of the signal is current geometry. The smaller gain on events at least one second away was .000861.
- [Teammate response](development/dahliacue.csv) names the first opponent hurting the killer and whether another ally hits that opponent in the next second. Adding projected lines improved .253633 to .252109. Of 242 responses, only 93 arrived before the killer died, three on the same tick and 146 after. At first damage, a calibrated forecast named the responding teammate in 80 of 292 first calls at 15%, median lead .34 s. Timing alone cannot identify protection.
- [T win probability](development/dahliavalue.csv) covers 10,487 ongoing kills, including postplant with no T left. Conditioning on trades, repeats and casualties was inconclusive against Direct, .129760 versus .129680. Exploratory Access adds objective geometry and defuse timing, scoring .129127 [.000247, .000858 gain]. On 1,765 postplant clocks, .098442 fell to .095631. Reassigning the C4 and kits within teams did not hurt overall. Do not attribute the improvement to exact carrier identity.

Run after Camellia. Build dahliabank16 and run dahliagrid16 with 0 1, 1 2, 2 3 and 3 4 before checking it without arguments. Run dahlianet16, dahliaupdate16 and dahliascore16. Run dahliaview16, dahliacue16 and dahliavalue16 before dahliadeck16. Paired intervals resample whole series with fixed forecasts. Repeated clocks, model selection and overlapping development refits limit interpretation.

## Elderberry · First half second after a gun kill

[Movement and outcome](development/elderberryscore.csv) covers 55,722 live players other than the killer across 10,255 development pauses. Forecast turn and movement at half a second, then any gun kill and all-cause death from tick 33 through 128. Missing live pose at +32 is a separate state. Average the 61-state summed Brier over players within each clock.

- Conditioning later fate on posture improved strict .694199 to .693036, gain .001163 [.000978, .001353] in 58 of 61 series. Direction held across teams, maps and extra demos. Using map axes and removing relative bearings raised loss to .753036. Translation alone improved .563869 to .443190 in the player frame. This comparison changes how easily the model can extrapolate motion.
- Removing relative bearings alone cost .008453 on turn Brier. Using sound sector counts cost .000837. Dropping these sound packets entirely tied on turning and improved full loss .000948. Delayed reports also improved full loss. Flipping sectors throughout training and evaluation lets the model relearn their meaning.
- [Forecast sight and subsequent hits](development/elderberrylift.csv) takes the most aligned visible opponent at +32, then the first opposing firearm damage over ticks 33–128. Integrating predicted sight improved .202624 to .202464 against parallel heads, uncertain [−.000060, .000378].
- [Half-second round update](development/elderberryupdate.csv) covers 10,162 continuing pauses. With resources refreshed, updating sight improved .132221 to .131704. Adding observed movement and turns reached .131576, uncertain versus sight alone. Reassigning those actions to living teammates scored .132018, worse by .000442 [.000078, .000773].
- [Postplant timing](development/elderberryvalue.csv) on 1,765 ongoing kills. Adding an estimated interrupt route gave .094382 versus Access .095631, inconclusive. The simpler CT finish clock reached .093806. Exploratory defuse timing with possible kit detours after T elimination reached .092063, gain .003568 [.001824, .005335] over Access. Calibration error rose from .0217 to .0269. Only 12 clocks changed materially with the detour adjustment alone. Precise route choice and smoke effects remain unconfirmed.

Run after Dahlia. Build elderberrybank16, elderberrynet16, elderberryscore16, elderberrylink16 and elderberrylift16. Run elderberryupdate16 before elderberrydeck16. Run elderberrycue16, elderberryview16 and elderberryvalue16 independently. Fixed-forecast intervals resample series. Development tests overlap and exploratory selection limits interpretation.

## Foxglove · Contact, initiative and survival

**Separating contact from advantage changed the interpretation of the sound results.** Among 17,504 [moving players outside the kill](development/foxgloveview.csv), 2,682 had an untied first firearm damage exchange within two seconds. Inputs use friendly telemetry, estimated screen contacts and possible step and gun reports. No claim of hearing.

- Adding reports to the friendly model improved strict contact Brier from .097078 to .095829, gain .001249 [.000849, .001640]. Gains were .001253 on team and .001210 on map refits. Substituting a teammate's reports cost .000991, using gun reports alone cost .001061 and steps alone cost .000170. More recent reports failed to beat older ones.
- Both taking and dealing damage first became easier to forecast. The signed difference barely changed, squared error gain .000003 [−.000279, .000281]. On the 2,682 exchanges the gain for who dealt first was .000212 [−.002022, .002424]. Round winner Brier changed from .155399 to .155483. The directional test on exchanges alone uses a retrospective subset.
- At tick +24, 16,370 were still live without firing or taking opposing gun damage. Adding recent speed changes to refreshed state gave .000014 [−.000109, .000136] on firing before injury over the next second. In 890 matched pairs, stops led fast holds by 0.56 percentage points [−2.04, 3.40]. Matching cannot isolate the effect of braking.

### Separating a change of pace from movement already in progress

[GPU forecasts](development/foxglovescore.csv) cover all live slots at 10,255 active kill clocks. Average over the 55,722 nonkiller observations within clocks, then over clocks. Predict the change between planar displacement rates over ticks −8 to 0 and +24 to +32. Below 70 units per second at the end counts as slow. Other outcomes distinguish redirected or sustained fast entries, lower initial speed, and unavailable pose. Then predict any opposing gun damage dealt, gun kill and all-cause death over ticks 33–128. Use summed multiclass Brier on 33 outcomes.

- Conditioning the later outcomes on movement improved .500226 to .498839 against independent heads, gain .001388 [.001156, .001615], positive in 58 of 61 series. Damage Brier improved .000632 and kill with survival .000077. The joint gain persisted on teams, maps and extra demos.
- Initial speed itself determines which labels are possible. Plain puts 9.29% on impossible moves, inflating the apparent benefit of speed features. Enforcing the same 120 units per second entry rule in both fits, recent speeds and direction changes improved .501938 to .495318, gain .006620 [.005726, .007519]. The gain was .006705 on teams, .007723 on maps and .005266 on extra demos. Removing 29 rows with incomplete pose history or missing +24 before a live +32 left .006566. These extra features helped predict movement. Their separate effect on dealing damage and securing a kill remained uncertain.
- With both teams visible to the model, suppressing estimated sound packets improved joint loss by .001042. Delaying them or assigning them to teammates also improved it. Removing route projections cost .004853. No evidence here of correctly timed individual listening driving movement.

### Does the updated danger change the price of the round?

At +32 on 10,162 continuing pauses, [personal mortality forecasts](development/foxgloveprice.csv) scored .044535 per live actor averaged within clocks. Dividing the same expected casualties equally among teammates scored .050107. Rotating risk among teammates scored .060873. Feeding those predictions into an updated T-win estimate gave .131615. Direct aggregation of the same extra inputs gave .131946. The simpler Elderberry update already scored .131576, difference in its favor .000040 [−.000115, .000189]. Identifying the exposed player has value for replay selection. The experiment found no clear additional round gain.

[Covering fire](development/foxglovecue.csv) tested 13,725 opportunities for a quiet teammate to fire in the next second. Adding the engaged player's braking, shots, steps and damage together gave .065081 versus .065176, inconclusive. The simpler event counts and HP model scored .064901, exploratory gain .000275 [.000049, .000511]. Only 384 cases included damage to the specific opponent within half a second of starting to shoot.

[Kit retrieval](development/foxglovevalue.csv) had 171 positive postplant clocks but only 64 distinct next pickups. Position, movement and kit opportunities improved pickup Brier from .077507 to .071965. First postplant calls alone were inconclusive. After the last T died, directed routing via a possible kit changed only 12 of 228 forecasts and scored .008549 versus .005594 with simple detours. Retain simple detours for further testing.

Run after Elderberry. Run foxglovenet16 and foxglovemask16 before foxglovescore16. Run foxgloveprice16 before foxglovealert16. Generate foxglovedeck16 after the net. The view, cue and value scripts run independently. Intervals resample whole series with predictions fixed. Overlapping development subsets and exploratory comparisons limit generalization.

Next test a separate contact clock and event outcome model, following [Narayanan, Kosmidis and Dellaportas on marked event sequences](https://academic.oup.com/jrsssc/article/72/5/1095/7253039). Fit time to first contact with anonymous reports. Estimate who wins the exchange from readiness and teammate sight, then integrate over timing and possible return fire. Compare against one joint predictor, scoring all pauses including silent windows.

## Gentian · When will contact happen and who benefits?

**Round win.** After 10,255 active firearm kills, [integrate predicted deaths](development/gentianprice.csv) through two seconds over all 1,024 possible casualty patterns. The training folds use actual outcomes to learn conditional win probabilities. At prediction time only the marginal risks are available. Multiplying them assumes independent deaths and allows implausible combinations. The baseline is Dahlia Access at the same tick.

- Strict Personal, using who dies, gave .130908 vs .131319, gain .000411 [−.000250, .001048]. Counts alone gave .130780. Reassigning mortality to teammates while preserving the count law improved Personal to .130689, a warning against attributing value to player identity. The Personal estimate from the direct contact network beat one from a separate clock by .000280 [.000107, .000458].
- The exploratory [equal average of Access and Counts](development/gentianmix.csv) reached .130801, gain .000518 [.000203, .000816] in 42 of 61 series. Calibration error fell from .0146 to .0125. Shrinking Access log odds by 5% scored .131317. Removing the three most favorable demos still left .000396 gain. Estimates on team, map and extra refits improved by .000385, .000505 and .000109. Only the map interval excluded zero. The first eligible pause per round gave .186550 to .186240, uncertain. The count average did not clearly outperform Counts alone.
- On the first change of at least five percentage points in 173 rounds, the mean result minus Access in the forecast direction was +7.41 percentage points [.69, 14.10]. The direction is chosen at each pause before the result. The threshold is exploratory.

### Timing and trades

[Per-player GPU forecasts](development/gentianscore.csv) cover 55,722 live nonkiller observations. Average within each active kill clock. Predict the first opposing gun damage exchange for each actor in four half-second intervals with ten opponent and direction choices. The null covers absence or a tied first exchange, including 72 ambiguous observations. Predict five outcomes through the same deadline, including a kill with survival or a kill followed by a trade. A trade needs an opposing gun kill of the actor strictly after their kill, with the responder alive through that tick.

- Separating time from the ten competing roles hurt primary 41-state Brier, .221266 Direct to .222301 Hazard. Learning one underlying directed hit score shared by both participants in a competing risk model gave .220848 against .221346 with separate scores, gain .000499 [.000281, .000737]. Ready added combat readiness and teammate coverage for .220564. Reassigning teammate action signals scored .220502. The latter comparison gives little support for a specific coordinated response.
- Within Hazard, conditioning fate on first contact timing and direction gave .234316 vs .248286 across 45 joint states, gain .013970 [.012710, .015221] in all 61 series. Marginal fate improved just .000410. Damage and lethal events can coincide. Predicting the joint state rewards learning that dependency. The standalone trade gain was inconclusive.
- Removing projected routes cost .008695 on the primary score. Assigning routes to the wrong opposing players cost .001293. Removing or rotating directional sound estimates had no clear cost for Hazard. In the shared model, adding them only at the clock or direction stage failed to beat silence.

### What the friendly view contributes

On 17,504 [fast quiet movers](development/gentianview.csv), the direct multinomial forecast of time and direction improved from .236004 to .235200 with possible acoustic reports. Replacing just the timing probabilities improved .000843 [.000223, .001459]. Updating direction afterward changed the score by −.000039 in gain [−.000195, .000111]. Direct outperformed the staged ridge model. Sound estimates are more useful for anticipating contact than for deciding who has the edge.

[Which teammate fires](development/gentiancue.csv) tested 13,725 pauses. Adding teammate sight around a shot or injury improved .064915 to .064860, inconclusive. In 481 paired cases where just one of two quiet teammates had a stable line to the shooter, that teammate fired 105 times versus 43 for the other. Adjusting for proximity rank and refitting on both roles reduced the residual to 2.77 points [−1.28, 6.89]. The stronger association when the observer was nearest deserves a separate test.

[Recovery of dropped C4](development/gentianvalue.csv) used 2,605 located release clocks. The five-second pickup Brier fell from .183003 with resources to .138886 with the recovery race, then .132634 with an exploratory reachability estimate. Calibration error rose from .0216 to .0375 for Reach. Several clocks can share a pickup. Across 8,722 preplant kills the Race win gain was .000106 [−.000378, .000561]. Blending with an eventual plant model gave .135500 against .135906, still uncertain.

Run after Foxglove. Run gentiannet16, gentianduel16 and gentianscore16, then gentianprice16 and gentianmix16. Run gentiandeck16 after the net. The view, cue and value scripts run separately. All results are development only with overlapping refits. Series intervals hold forecasts fixed and omit model selection. Test dependent team casualties, including trade order and last-player outcomes, against the equal Access and Counts blend next.

## Heather · Which players fall together?

**Joint casualty forecasting improved on all four development panels.** On 10,255 active kill clocks [Graph](development/heatherscore.csv) scored the exact set of players dying by two seconds or round end. Sum squared errors across 1,024 possible sets including no deaths. Slots already dead at the pause have zero probability of a new death. Compare with a retrained Independent network sharing the same auxiliary damage, gun kill and trade targets.

- Strict .432970 to .424830, gain .008140 [.006785, .009466], better in 55 of 61 series. Gains were .009921 on teams, .007668 on maps and .007105 on extra. Setting the joint distribution to the product of Graph's own marginal risks cost .006953. But average individual death Brier worsened .049440 to .049580. The gain comes from learning which outcomes go together.
- Learning only a table for counts alongside individual risk reached .427262. Adding opposing pair interactions alone reached .424806. The additional teammate overlap term had no clear benefit. Removing projected routes cost .020216. Assigning routes to the wrong opponents cost .004197. Suppressing or rotating estimated sound signals did not hurt.
- Sequence forecasts the first casualty, time bin and possible shooter. It gives the shooter a separate risk of falling afterward and integrates over all opening events. Exact set Brier was .425753 versus .425533 when the shooter had the same status as other opponents and .425561 with time removed from the response. Neither difference favored the extra complexity. [Exhaustive synthetic checks](heathercheck16.py) compare this calculation with enumerating every shooter and outcome.

[Round forecasts](development/heatherprice.csv) keep Gentian's conditional win prices for each of 36 casualty counts and average the result equally with Access. The primary Graph comparison gave .130801 to .130687, gain .000115 [−.000067, .000285]. First per round .186240 to .185922. Sequence reached .130672, exploratory gain .000129 [.000012, .000240]. The gain was .000250 for teams and .000182 for maps but just .000017 for extra demos. Its calibration error rose from .0125 to .0148. Breaking the dependence between deaths cost only .000023 [−.000021, .000065] on round win. There is little evidence that dependence itself explains an improvement in round odds.

### Teammates and the objective

- [Two teammates and an opponent](development/heathercue.csv) included 17,747 opportunities. Holding marginal risks fixed, the joint six-outcome score improved .162904 to .162803, uncertain. At a subsequent death of the first teammate, adding the second player's recent firing and damage improved the next-hit Brier .002107 on 1,021 distinct clocks. On the full 1,139 updates, just 25 already-damaging teammates accounted for 86% of that gain. This mainly recognizes continuing fights.
- [Friendly pair review](development/heatherview.csv) at +0.5 s included 7,809 pairs. For either a loss or a kill of the original killer, refreshing information improved .15563 to .13569. Adding possible sound reports beyond movement, status and estimated sight gained .001588 [.000841, .002385]. Gun reports explained most of this. There was little evidence of further benefit from steps, correct listener identity across maps or who would prevail given contact.
- [Five-second eliminations before plant](development/heathervalue.csv) improved T elimination .054842 to .053240 and CT elimination .013126 to .012286. At 2,605 located C4 drop clocks, routing the round price through survivor counts and recovery worsened .113480 to .115002 relative to Gentian Combined. Keep elimination as a replay marker.

After Gentian run heathernet16, heatherchain16, heatherscore16, heatherprice16 and heatherdeck16. Run heathercheck16 on CPU and run the cue, view and value scripts separately. All tests use development only. Series intervals hold predictions fixed. Selection and overlapping refits limit generalization. Next test whether a common firing lane makes opposing deaths mutually exclusive, and whether a second active shooter changes this relationship.

## Iris · Can a teammate cover the same opponent?

**Knowing which opponent a teammate can engage improved two-second casualty forecasts.** Start at 10,255 active gun kills in 1,809 rounds. On each of 50 directed matchups, Lane adds focal readiness, recent firing, movement and newly opened sight to the Heather model. Partner adds teammate sight, actions and potential movement routes to that same target. Cross also measures the 3D separation of bearings at the target. Each network learns all ten fates jointly with damage timing, shooter, survival, trade and win targets.

- [Exact casualty set](development/irisscore.csv) strict summed Brier fell from .425733 with Lane to .423554 with Cross, gain .002179 [.001417, .002921], better in 49 of 61 series. The gains were .001706 on teams, .000905 on maps and .001283 on extra. The map interval crosses zero. Individual death Brier improved .049738 to .049286. The trade target barely moved.
- Partner alone reached .423763. The extra angle gain was inconclusive. Reassigning support to another opponent cost .001809. Lagging support and removing its route and activity terms cost .002237. Rotating teammates' action flags had little cost. Removing routes cost .020859. Delaying estimated sound packets actually helped .000622 on strict. These results support target-specific opportunities more strongly than reactions to particular cues.
- [T win](development/irisprice.csv) with the equal Access and count-based blend improved .130784 to .130635 against Lane, gain .000149 [.000040, .000264]. This reversed slightly on team and map refits. Against Heather Graph .130687, the gain was .000052 [−.000070, .000182]. Calibration error rose from .0126 to .0138. First kill per round changed only .185922 to .185907.

### Where the joint model helps

[Select two opponents](development/irispair.csv) by the geometric mean of their held Gentian probabilities of first exchanging gun damage with one another. Predict which of the two die by two seconds, including all causes. Keeping both individual risks fixed, their joint distribution improved four-state Brier .363716 to .357232 over independence. Borrowing another pair's dependence strength scored .359301. Among 1,534 pauses with estimated sight either way, the model assigned 8.6% to both deaths against 13.0% under independence and 7.5% observed.

[Remove just that link](development/iriscut.csv) within each possible outcome for the other eight players. This preserves each team's entire loss distribution. Exact set Brier worsened .004548 [.003904, .005183] versus .000237 for rotating to another pair where possible. However, removing the link moved the win forecast only 0.055 percentage points on average and never a full point. Its win gain was .000015 [−.000009, .000038]. The count-based valuation absorbs very little of the extra information.

Both died in 40 of 238 visible cases with an extra potential shooter and 75 of 1,296 without one. Cross predicted 10.1% and 8.3% respectively. An [exploratory rule](development/iriscover.csv) used conditional independence with help, otherwise moving halfway toward the least possible overlap. Dual-death Brier improved .069806 to .067998. Exact set and win gains were uncertain. Applying the halfway rule everywhere gave a similar exact set score. The rule was chosen after seeing those same errors.

### What happens once two teammates have a line?

Across [8,454 distinct kills](development/iriscue.csv) with two possible responders, 177 killers took gun damage from two different helpers. Explicit crossfire features worsened the primary score .018946 to .019204. On 1,436 first incoming hit updates, refreshing poses at the same clock helped predict another source of damage .098775 to .082629. The gain for a different helper finishing the kill was .007110.

At first simultaneous estimated sight during the opening second, freeze the two best aligned teammates. Either teammate traded the killer before the original two-second deadline in 41 of 50 cases at least 30° apart versus 93 of 171 with tighter angles. Difference 27.6 percentage points [13.8, 40.9]. The killer killed one of the pair in 14% versus 28%. Both teammates damaging the killer was similarly common. Adding separation to current range, aim, HP and activity gave .238595 to .233767 for the trade. This small selected sample and the sensitivity to player ordering make this exploratory.

[Round outcome audit](development/irisangle.csv) on 221 activations in 189 rounds. The helpers' team won 67 of 105 when the pair traded and both lived through the deadline, versus 5 of 29 when one or both fell despite a trade. Earlier Access forecasts at the original kill already averaged 49.5% versus 33.3%. Wide and narrow groups also differed before activation, 53.8% versus 34.5% estimated win probability. Selection on a later outcome and differences in starting advantage prevent a causal reading.

- [Friendly view](development/irisview.csv) used 1,436 preplant 5v5 pauses with one recent friendly shooter. Adding anonymous gun reports to step estimates improved the individual join forecast .000149 [.000022, .000280]. The gain for joining, dealing damage and both surviving was uncertain.
- [C4 and defender](development/irisvalue.csv) on 6,112 preplant kill clocks with a carrier. Named pressure improved eight-second preplant death forecasts for the nearest defender of the nearer site .174761 to .157100. The footstep gain fell from .001429 to .000221 [−.000456, .000855] after accounting for nearby movement. Overall T win worsened .144947 to .145189. Adopting the change only from 90 seconds improved to .144805 but was selected after inspecting the data.

Run after Heather. Run irisnet16, irisscore16, irisprice16, irispair16, iriscut16, iriscover16 and irisdeck16. Run iriscue16 before irisangle16. Run irisview16 and irisvalue16 separately. Development only. Intervals resample series at fixed forecasts. Refits overlap. Next predict trade and both helpers' survival before simultaneous sight and compare win forecasts at matched times.

## Jasmine · Who trades and gets out?

**The clearest win improvement came from the time left to defuse.** The primary [valuation test](development/jasminevalue.csv) priced each of Iris's 1,024 possible two-second casualty sets using surviving players' roles, readiness and firing lines. Strict T-win Brier across 10,255 kills moved from .130635 to .130528, gain .000106 [−.000047, .000258]. Even with observed death sets the extra identities did little. A simpler roster adjustment scored .130485.

The exploratory Finish variant applies the roster adjustment before the plant. After the plant it estimates how soon remaining CTs could finish, including travel, kits and current defuse progress. It adjusts both halves of the Access and conditional price blend. If only Ts disappear, it also tests completion with possible kit recovery. Movement, interruptions and pickup decisions remain approximations.

- Strict .130635 to .130193, gain .000442 [.000141, .000732]. Gains were .000362 on teams, .000403 on maps and .000555 on extra. The team and map intervals straddle zero. Overall calibration error worsened .0138 to .0154. First active kill per round went from .185907 to .185988.
- At 1,537 postplant kills with both teams still alive, Brier fell .105214 to .102834 and calibration error .0311 to .0256. The [round weighting check](development/jasmineaudit.csv) gave .086380 to .083793 averaging losses within each of 619 rounds. First postplant kill per round improved .109955 to .107903. Replacing Access alone with Elderberry Clock in the old blend scored .104686.
- The additional physical completion rule gained .000355 [−.000143, .000825] after planting. Dependence of the casualty set versus independent deaths at the same individual risks gained .000131 [−.000019, .000294]. Neither isolates the source of the gain. Finish was developed after examining these scores.

### Death, timing and survival

[Credit](development/jasminescore.csv) assigns each live player a probability of surviving and a joint distribution over 32 opposing casualty sets and 11 possible sources of death. The latter include five shooters in each of two one-second bins and an unknown class. At prediction, sum over all opposing loss patterns. Parallel uses a common shooter distribution across the patterns. Both fit only the training games in each fold.

- For the player who just killed an opponent, primary 353-state Brier changed .210693 to .210565, gain .000128 [−.000164, .000400]. Naming the trader and time bin and requiring that trader to live improved .188577 to .188108, gain .000469 [.000118, .000807]. Transfer intervals include zero. Requiring a second nominated teammate to live gave little further evidence.
- Reassigning teammate support to a different opponent cost .001071 on the primary score. Suppressing anonymous sound packets had no clear cost. Removing route projections cost .006463. Breaking the conditional link between the trader and opposing losses while preserving both margins cost .000174 [.000039, .000307].
- [Route](development/jasminestage.csv) also modeled who first damaged the victim before estimating the lethal shot. Summing over that intermediate event gave .210862 versus .210613 with separate supervision. The extra panel favored Route, but strict and map refits did not. A [CPU check](jasminecheck16.py) enumerates 1,024 loss sets and compares both models' integration and every Brier class to explicit calculations.

### Can we warn before a second player gets a line?

At +0.25 seconds, keep 8,157 [still closed opportunities](development/jasminecue.csv) with two possible responders and no sampled double view yet. Predict who first shares sight by +1 second, with a later trade and both surviving through +2 seconds. Refreshing positions, motion and estimated sight lowered named Brier .014030 to .013821. Only 59 met the definition. Of 100 first alerts, 12 were right, 76 had no opening, three had a different pair, six had no qualifying trade and three lost a teammate. Projecting poses a quarter second forward identified the opening pair in 19 of 29 first calls but only seven ended with a successful trade and both survivors.

The [friendly study](development/jasmineview.csv) covered 5,000 possible responders half a second after a teammate fired alone. Adding motion relative to the teammate's estimated line worsened the primary damage and joint survival score .016353 to .016446. At the first alignment across two updates, 31 of 143 joined, only 11 qualified for success. A different teammate's pulse also marked elevated participation. Demo reports cannot identify an individual listener.

Run after Iris. Train jasminenet16 and jasminepath16 separately, then run jasminescore16, jasminestage16, jasminecheck16 and jasminedeck16. Run jasminevalue16 before jasmineaudit16. The cue and view studies run separately. All results are development only. Whole-series intervals condition on fixed forecasts and omit selection. Transfer panels overlap. Next separate progress toward the bomb from simple clock pressure and test whether a covering player delays the start or completion of a defuse.

## Kalmia · Who starts the defuse and who finishes it?

**Training on ordinary postplant moments helped predict what follows a kill.** Use 1,512 ongoing development gun kills with both teams alive and no CT already defusing. Among them, 592 precede a CT flagged as defusing. The first hold completes in 410. Several kills can precede the same hold. Name the CT, the delay through two seconds, through six or later, and one of three results. The first hold completes, another attempt wins, or T wins. No attempt gives the 46th class. Use full ticks for labels, allowing the completion event one tick after the final active sample.

- [Linked](development/kalmiascore.csv) learns the starter and time before the outcome. Primary strict summed Brier .483626 versus .482540 for a single softmax. With only kill examples in training Linked scored .514066. Adding 4,530 scheduled samples improved it by .030440 [.019079, .041897] with refits in the same direction on teams, maps and extra demos. This training mix worsened prediction of individual gunfire .142947 to .150658. Removing the bomb geometry and kit features cost .017265 on the full law. Removing sound proxies had no clear cost.
- [Winner](development/kalmiastage.csv) estimates round odds first and allocates probability among compatible defuse outcomes. Deadline adds soft costs for travel and time needed to complete. Primary .474957 to .474853, inconclusive. Deadline beat Direct by .007687 [.001791, .013412] on strict but scored worse on held teams and maps. T-win Brier .108510 trailed Jasmine Finish .101916. An equal blend reached .101766 with an interval spanning no gain.
- [Common round pricing](development/kalmiamix.csv) keeps each model's probabilities conditional on each winner and substitutes held Jasmine Finish odds. Deadline improved to .468332. Its advantage over similarly adjusted Direct shrank to .002915 [−.001776, .008214]. With common odds, adding scheduled training to Linked still gained .014659 [.009286, .020062]. Rotating the CT assignments cost .015405. For just the starter including no touch, specific roles improved .398957 to .390204 against dividing each path equally among living CTs.
- A separate [pressure forecast](development/kalmiavalue.csv) on all 1,537 postplant kill clocks worsened Finish .102834 to .103495. Applying its blend only at the first kill gave .101913, an exploratory result with uncertain gain. Keep Jasmine Finish as the win reference.

### When a player lets go

The [interruption study](development/kalmiacue.csv) starts at the first defusing flag in 103 rounds where Ts remained alive. Within two seconds, a T first damaged the defuser in 16, another CT in 12 and neither in 75. **Thirteen of the 16 hits came after the defuser let go.** The proximity and cue score of .40175 improved to .37336 with sight and movement probes, though the interval crossed zero. In 12 cases a hidden defuser had a potential opening under short projections. Six took the first hit from the nominated T. All six let go before the estimated line opened. Median time from opening to damage was 0.27 seconds.

The [friendly CT model](development/kalmiaview.csv) used site and teammate telemetry. Adding anonymous sound estimates to movement and route features did little for the starter on 8,644 CT observations. Teammate fire during a hold appeared strongly associated with winning. Longer holds offer more time to fire. Among contested attempts with a living teammate and at least one second held, CT won 13 of 17 with a teammate discharge in the first second versus 21 of 22 with no teammate shot. A discharge establishes neither its target nor its effect.

After Jasmine, run kalmiabank16 then kalmianet16 and kalmiapath16 in sequence. Run kalmiascore16, kalmiastage16, kalmiamix16 and kalmiadeck16. The view, value and cue studies run separately. All scores are development only. Series resampling keeps forecasts fixed and excludes model selection. Refits overlap. Next distinguish a short tap from a committed hold by modeling movement to the bomb and the threat of a new opening before release.

## Lavender · Who fights before the next defuse?

**The biggest improvement came from making player forecasts consistent with whether a defuse attempt happens at all.** At 1,512 postplant gun kills in 617 development rounds, predict the joint event that a CT starts and a specific player is still alive then. Score each live player equally within each pause. No start makes every target false, even if the player survives the round.

- [Race](development/lavenderactor.csv) adds five player forecasts to the two-second activity targets. The new targets cover survival to the first start, earlier shots and HP loss, then shots and deaths in the first second from that start. Learning them independently worsened the full sequence score from .489493 to .492492.
- The exploratory Bound model limits every action probability by the predicted chance of a start. A named starter must survive to start. Surviving Ts require a contested start. First-second events require survival to that tick. Joint survival Brier fell from .153004 to .122873, gain .030131 [.024030, .036632]. Gains on team, map and extra refits were .02250, .02609 and .02922. Blocking gradients through the estimated start probabilities yielded .122470.
- **How much depends on the player?** Divide each team's predicted totals equally among its living players. Survival worsened only .000570 and this small advantage disappeared on extra demos. Gunfire before a start worsened .148715 to .151041, gain for individual forecasts .002326 [.001452, .003227], positive intervals on all three refits. Earlier HP loss gained .002266 [.001239, .003273]. Equal shares did as well or better after the start. Correct assignments beat rotated training targets on several tasks, but removing nearby sound reports actually improved Race's survival score. This gives no evidence of a specific listener reacting to a cue.

### What changes the round forecast?

The [151 outcomes](development/lavenderscore.csv) expand Kalmia's CT and timing categories by whether any T lives at the first start and whether a failed hold lasts at most 64 ticks. Death can end a short hold. Condition integrates over the predicted presence of a T when estimating hold outcomes. Parallel omits this dependence. Strict summed Brier .490157 to .489493, gain .000664 [−.000193, .001573]. Breaking the dependence after fitting cost .000820. A joint model scored .488445. Training only on kills cost .020489. [At common Jasmine Finish odds](development/lavendermix.csv), collapsing Joint to the original 46 paths gave .468558 versus Deadline .468332. Keep Deadline for that task.

The [four-second checkpoint](development/lavendervalue.csv) covers 1,537 kills including active holds. Accounting for CTs with time to finish worsened Finish win Brier .102834 to .102982. A direct adjustment reached .101961, interval spanning no gain and worse calibration. Keep Finish. Engagement features improved the chance of any CT dying versus motion and bomb coverage alone, .209515 to .203717, gain .005798 [.001825, .009830]. All refits agreed. At 60%, 90 of 125 first alerts were correct, 76% expected. Only 36 correct calls gave a full second of warning.

### Did a tap trigger a peek?

[Sixteen directions of travel](development/lavendercue.csv) helped forecast a fresh estimated C4 sightline with evolving smoke on 1,504 regular clocks, .08843 to .07672. Only labels can use later smoke changes. Transferring those fits to 140 contested starts a quarter second before onset gave .08032 to .06524 on just 12 positives. This second set conditions on a future start. In 24 same-series matched pairs, the closest T already moved differently before the start. Eight fired in each group during ticks +16 through +64. A ray is a geometric opportunity. The probe lacks flash state and cannot establish a response to sound.

The [CT review](development/lavenderview.csv) found 72 releases alive within one second in 140 contested starts. Adding support and sound reports to the holder's own information gave .20116 to .19648, uncertain. Holder movement, posture and actions through onset beat features ending 16 ticks earlier by .01865 [.00965, .02758]. Ending one tick earlier worked similarly. The basic acoustic bins were identical under a nearest-teammate swap.

After Kalmia, run lavenderbank16, then lavendernet16, lavenderrace16 and lavenderbound16 sequentially. Run lavenderscore16, lavenderactor16, lavendermix16 and lavenderdeck16. Cue, view and value run independently. Series intervals hold forecasts fixed and omit model selection. Refits overlap. Both reserves remain closed. Next test whether constraints also help forecast the order of a trade and survival, with a one-second minimum lead.

## Magnolia · Who returns fire and who survives?

**Predicting who wins the next fight gave a small improvement in round odds.** The [round model](development/magnoliavalue.csv) predicts whether the original killer gets another kill or is traded first in ticks 1–63 or 64–128. Other fights may intervene. Apply half the difference between this conditional forecast and a direct model with matched information to Jasmine Finish. Across 10,255 active gun kills in 1,809 development rounds, strict T-win Brier improved from .130193 to .130090, gain .000103 [.000007, .000197]. Calibration error fell from .01537 to .01436. At the first kill per round the gain was .000284 [.000060, .000504]. Team, map and extra refits favored the adjustment but each interval crossed zero.

Replacing the early trade versus repeat estimate with the material model cost .000076 [.000006, .000141]. Replacing the later direction cost only .000001. Pooling the two windows for the final win estimate worked about as well. Adding projected routes improved delayed trade Brier .054303 to .053027 but gave no further win gain. At 15% the first route calls hit 127 of 772, 20.2% expected and 16.5% observed. Median lead was 1.34 seconds. Keep the small winner correction as a candidate.

### Distinguish the trader from other shooters

The [two-second GPU forecast](development/magnoliascore.csv) names each living player's opposing gun killer, the one-second window and whether that shooter survives to the common deadline. Here the first bin includes tick 64. A trade may follow another kill. The original killer was traded in 1,482 of the 10,255 pauses. In 1,361 the trader survived. A late trade may leave very little time to survive. An independent pass through the event log checked all 65,977 live player observations and 4,629 assigned gun deaths.

- Bound requires a credited kill for the named trader to survive on that path. Primary summed Brier across names, timing and null was .186820 versus .186810 with separate Direct predictions. Bound improved on Jasmine Credit .188108 by .001289 [.000139, .002419]. The [component audit](development/magnoliaparts.csv) swapped four probabilities in all 24 orders. The chance of any trade accounted for .001004 of the gain. Choosing a better name contributed −.000133. For trades after one second the main improvement came from timing.
- Equalizing names among live opponents cost .013512. Removing navigation opportunities cost .006368 and moving them to a different opponent cost .002279. Removing partner features cost .000954. Removing anonymous sound estimates had no clear cost. For the separate joint event that a trade happens and a given opponent survives, Bound beat Direct .083768 to .081376. Only .000039 separated Bound from equal teammate shares on this target.
- [Cover](development/magnoliasupport.csv) asks which other player fires by the tick a teammate trades. Include 8,460 pauses with two or more candidates. Predict the role conditional on another player getting credit, then integrate over their possible return times. This improved on subtracting the personal trade forecast from the broader firing forecast, .015298 to .014882, gain .000416 [.000276, .000568]. Equal conditional propensities scored .015635. All three refits favored Cover on both comparisons. At 30% Cover hit 28 of 91, 38.4% expected and 30.8% observed. Median warning to the shot was only .125 seconds. One correct call had a second of lead. A discharge can be aimed elsewhere.

### What could the player have known?

The [route study](development/magnoliacue.csv) collapses simultaneous kills by the same player, leaving 8,454 pauses. Among these, 572 have a named trader at ticks 64–128 surviving through the deadline. First estimating whether the round and killer last to the start of that window improved Route .123573 to .123073, gain .000500 [.000203, .000822], positive intervals on each refit. Adding 16 smoke and collision probes to Route alone gained .000308 [−.000069, .000682]. Late labels penalize the earliest trades. A slower route can look better under this definition.

The [friendly analysis](development/magnoliaview.csv) covers 22,663 potential helpers after a preplant teammate loss, with no opposing positions. The task requires a trade one to three seconds after the decision, then another two seconds alive or the round ending. Primary Brier .029509 versus .029435 for basic geometry and status. Assigning the actual player's anonymous pulse bins instead of a living teammate's improved immediate gun exchange forecasts by .000622 [.000417, .000829]. Adding steps to gun reports gained only .000031 [−.000035, .000099]. Demo proximity cannot establish what anyone heard.

Run magnolianet16 and magnoliacover16 sequentially after Jasmine, then magnoliascore16, magnoliaparts16, magnoliasupport16, magnoliacheck16 and magnoliadeck16. Cue, view and value run independently. All results are development only, with both reserves closed. Whole-series intervals keep predictions fixed, omit selection and overlap across refits. Next separate shots already in progress from fresh fire after a teammate dies and score lead to that player's first response.

## Nectar · Which quiet teammate fires first?

**The model can rank potential shooters better than proximity alone. The extra correct names did little for successful trades.** Among 7,934 development pauses with at least two quiet teammates of the victim, 4,281 had one of those players fire within three seconds. In 2,024 cases the first shot came at least one second after the pause. Quiet requires no firearm discharge or opposing firearm HP exchange during the previous 32 ticks through the kill.

The [ordering test](development/nectarrank.csv) combines individual shot clocks under an independence assumption. Split credit uniformly among players in the earliest populated window and score same-tick ties in expectation. Direct scored .372305 on the delayed name including no such event. Dividing each window's mass equally among eligible teammates scored .391664. The .019360 gain [.017298, .021529] held up on team, map and extra refits. Removing route opportunities from Chain cost .015876. Moving them to different opponents cost .002303. Removing nearby sound proxies improved Chain by .000651.

On the [same 1,191 first calls](development/nectarselect.csv) from Chain at 25%, 486 had an eligible unique late first shooter. Chain found 397, nearest to the killer found 331, closest aim found 230 and fastest closing distance found 188. Ranking by each player's chance of firing at any time also found 397. The late forecasts gave 1.66 seconds of median lead, 30.4% predicted and 33.3% observed. Of the 397 hits, 134 damaged the killer as their first target and only 75 killed that target and survived. Nearest had 78 such successes. A discharge does not imply a successful response.

### What the sequence teaches

At 10,255 gun kills forecast all living players' [first shots and outcomes](development/nectarscore.csv). Use five windows through three seconds plus no shot. Name the first uniquely damaged opponent, distinguish a personal finish from a teammate finish or neither, and include shooter survival through +192 ticks or round end. Damage ties share the no-unique-target category. All 65,977 live observations passed an independent event replay. One had recorded HP damage before the first recorded shot, outside the quiet group. Treat the timestamps as separate records.

- Primary strict evaluation averages over 25,903 quiet candidates inside 9,978 eligible clocks. Chain scored .399428 versus .399468 for Parallel without shot timing in the target and outcome models. Direct scored .398730, improving on Chain by .000698 [.000169, .001231]. Direct normalizes all 156 classes together.
- The [competing risks model](development/nectarstage.csv) allows firing, death, end of round or continued silence at each window. Explicit exits did little for a delayed first shot, .116321 versus .116211 with only firing and continued silence. Exit clocks enter training labels only.
- The [round forecast](development/nectarvalue.csv) models the first HP exchange involving the killer and whether the side doing damage finishes that opponent within two seconds. Strict win Brier .130101 versus .130090 for Magnolia Challenge. Keep Magnolia as the candidate. The named counterkill study requires no recent shots but allows previous damage. At 30%, 206 of 477 calls were correct, 42.5% predicted. Only 14 gave a full second before the damage.

### Reaction or continued gunfire?

The [turn study](development/nectarcue.csv) matched 3,231 fatal and nonfatal hits in different rounds. The nearest quiet teammate turned an additional .86 degrees toward the frozen shooter bearing after adjustment for prior turns [−.71, 2.43]. Many initially nonfatal cases ended in a death shortly afterward. At +32 ticks, 105 of 825 newly aligned teammates traded safely versus 155 of 1,935 already aligned. This comparison selects on observed movement. Explicit turn features added little to refreshed geometry overall.

The [friendly study](development/nectarview.csv) covers 20,488 potential helpers with a full prior second of personal gun silence. After removing the fatal eight-tick bin, all 3,602 remaining positive gunfire reports came at landmarks eight ticks after death. A binary signal for any teammate receiving a gun report explained most of the apparent personal advantage for immediate contact. Among 1,719 without unmatched reports in the preceding half second, 1,620 had further shots by the same killer. These are demo events. They cannot establish actual hearing or a reaction to the teammate's death.

Run nectarnet16 and nectarrisk16 sequentially after Magnolia. Run nectarscore16, nectarstage16, nectarrank16, nectarselect16, nectarcheck16 and nectardeck16. Cue, view and value run separately. All studies are development only. Whole-series intervals keep forecasts fixed and omit selection. Refit panels overlap. Next test whether predicting which opponent a quiet shooter damages first can improve the conversion from a correct name to a surviving trade.

## Orchid · Who takes damage first and how much does it matter?

**Forecasting conversions by both teams improved the round estimate.** At 10,255 development gun kills, the [round model](development/orchidvalue.csv) improved strict T-win Brier from .130090 for Magnolia Challenge to .129612 for Chain. The paired gain was .000477 [.000181, .000764] across 61 series, improving 42 of them. Calibration error moved from .01436 to .01404. Equal weight per round retained the gain. The first eligible kill showed no clear benefit. At the 8,446 later kills the gain was .000576 [.000265, .000879]. All three refits favored Chain, with only the map interval excluding zero.

Chain uses Nectar forecasts for every living player's first outgoing gun damage target, whether that player or a teammate finishes the target, and whether the shooter survives through three seconds or round end. Learn the residual value of these outcomes within each training fold after accounting for the direct round predictors. Integrate using held forecasts, shrink by half and add to Challenge. Keep this as the next development baseline.

- Allowing fights beyond the original killer and their potential traders improved .129911 to .129612. Just two team totals for personally finishing a first target scored .129627. Pooling survival or moving the focal role to another teammate had little cost. These forecasts capture team pressure. There is little evidence of an individual contribution to winning beyond the team totals.
- In 121 pauses the separate shooter forecasts together exceeded one expected kill against the same target. Capping that mass gave .129613. A [second test](development/orchidpressure.csv) used each player's first exchange in either direction. Expected deaths to those opponents scored .129955, personal finishes .129602 and the detailed timing-independent direction and fate counts .129750. The personal finish result was indistinguishable from Chain.

### Predicting individual exchanges

The [GPU model](development/orchidscore.csv) forecasts a player's first opposing firearm damage exchange in ticks 1–63 or 64–192. Predict the opponent, who hits first, whether incoming damage precedes the player's first shot and one of six outcomes through the common deadline. Include a class for no unique exchange. An independent event replay checked all 65,977 living player observations including 130 tied openings. Quiet requires no shot or opposing gun HP exchange over 32 ticks through the kill.

- Across 25,903 quiet victim teammates, averaged within 9,978 pauses, Flow scored .360013 summed Brier over 181 outcomes versus .360291 for Direct. The gain interval included zero. Breaking the link between opening direction and outcome at fixed opponent and time cost .001578 [.001271, .001886]. Direct scored better on the specific surviving trade, .041023 versus .041166.
- Removing route opportunities cost .016323. Moving them to another opponent cost .002402. Removing partner features cost .000726 and misassigning them cost .000865. Removing the directional sound estimates improved Flow by .000324. The [same test](development/orchidmute.csv) on the reciprocal model gave an uncertain .000141 improvement.
- [Reciprocal supervision](development/orchidstage.csv) tracks whether the same event is both players' first exchange. Coupled improved on Direct by .000477 [.000081, .000872]. Allowing reciprocal status to affect the ending gained only .000008 over Parallel [−.000015, .000031].
- [Choosing a player](development/orchidselect.csv) among two or more quiet teammates gave 876 correct names across 7,934 pauses. Only 1,131 had any eligible surviving trader whose first exchange involved the killer. Nearest found 727, firing propensity 807 and predicting first outgoing damage to the killer 874. The advantage over nearest and firing held in all refits. At the first 20% call per round, Flow found 339 of 421 possible names in 928 calls. Nearest found 280. Only 84 Flow hits gave a second before the first exchange versus 85 for nearest.

### After half a second, look for another angle

The [route study](development/orchidcue.csv) follows the nearest teammate who had not fired in the prior half second. Does a different enemy hit that player before a gun exchange with the killer? The original killer can already be dead by the time of the hit. The primary projection gain at the kill was uncertain, .000326 [−.000157, .000811]. On 7,163 still eligible reads half a second later, updating positions and projecting the helper's movement against frozen opponents gave .041691 versus .042688 with current geometry, .043007 with reversed motion and .047340 with stale inputs. The updated projection gain was .000997 [.000159, .001879]. Other refits had the same sign with intervals spanning zero. At 20%, 157 of 386 first alerts were correct, including 134 correct opponent names and 35 hits with over one second of warning.

The [friendly study](development/orchidview.csv) takes the next eight-tick sample after a death and requires a full second without personal firing. Across 20,488 helper observations the primary gain for taking damage before firing was uncertain. Anonymous simulated gunfire and step bearings did improve forecasting a shot before damage, .114739 to .113425 versus event counts. This advantage disappeared for shots at least one second later. Multiple sectors added little over bearings alone. Neither study measures perception or establishes why a player acted.

Run orchidnet16, orchidpair16 and orchidmute16 sequentially after Nectar. Then run orchidscore16, orchidstage16, orchidselect16, orchidcheck16 and orchiddeck16. Cue, view and value run separately. Pressure needs the Orchid forecasts and value code. Development only, both reserves closed. Whole-series intervals keep predictions fixed, omit selection and overlap across refits. Next test whether the second opponent's timing predicts survival for a fixed duration after a trade, with a separate outcome for the round ending first.

## Peony · When does the 5v4 lead disappear?

**The strongest new result concerns losing a lead during the next eight seconds.** In 1,776 development rounds opening 5v4, 676 leading teams fell to parity or worse. Of those, 210 regained a lead by the deadline. Measuring only the final roster misses those reversals. The original killer died on the first tick of lost superiority in 375 cases. In the other 301 a teammate fell. Simultaneous deaths count together. Short rounds keep their final roster.

The [continuous lead test](development/peonyhold.csv) predicts the first loss of numerical superiority, even if brief. Use direct state features plus forecasts of two-second losses and three-second gun exchanges. The latter summarize the killer, allies, opponents engaging the killer and opponents engaging others. Learn the adjustments from observed training outcomes and integrate held predictions. Fits include every active one-player lead. Score one opening per round.

- Strict Brier fell from .212618 to .201044, gain .011575 [.007539, .015374]. The direct model with two-second casualty predictions scored .204802. Adding the exchange summaries gained .003758 [.001471, .005966]. This gain was positive across all refits with the extra interval touching zero.
- In the [role test](development/peonyroles.csv), keep the forecasts and initial features fixed. Reassign the focal role in the correction to each of the other four teammates and average predictions. Correct roles gained .000698 [.000229, .001183]. The team refit supported this modest effect. Map and extra intervals included zero.
- There were 309 first losses after two seconds. Treating earlier losses as negatives, combined Brier fell from .143125 to .140572. At 25%, 65 of 237 delayed calls hit with 3.88 seconds of median lead. The observed rate was 27.4% versus 29.4% expected.
- For [lead at the endpoint](development/peonyvalue.csv), Brier improved from .185663 to .179792. **Round wins remain harder.** Adding an eight-second forecast of the change in roster margin to Magnolia Challenge gave first-kill T-win Brier .185826 versus .185687 for Orchid Chain in 1,809 rounds. Keep Chain for round wins.

### Restart the clock after the trade

The [GPU study](development/peonyscore.csv) predicts every living player's first opposing gun kill within three seconds. Forecast whom they kill, whether it takes at least one second, then the first other opponent to damage them by gun, how long that takes and whether they die. Start the two-second follow-up at the predicted kill. Same-tick deaths count. The responding hit must come later. With no counterfire, distinguish survival for the full window, survival until an early round end and death. Choose lower slots for simultaneous opponents. An independent event replay checked all 65,977 live observations, with three tied kills and one tied response.

- Primary strict summed Brier on 231 classes, including no kill, averaged across 25,903 quiet teammates of the victim within 9,978 pauses. Chase improved on Direct from .177956 to .177291 [.000333, .001005 gain]. This held across refits. Removing route opportunities cost .004906. Sharing cue estimates across teammates improved .000245. A [second network](development/peonystage.csv) also trains on immediate incoming damage. Sending its source scores to the matching future opponents beat misassigning them by .000244. It failed to improve the full score over keeping the tasks separate.
- The [conditional check](development/peonyafter.csv) selects the 1,489 quiet players who actually traded the original killer as their first gun kill. Keep the original forecasts and integrate both possible trade times. Against Flat, which omits individual counterfire source scores, Chase improved subsequent hit Brier from .149800 to .128221, gain .021578 [.018043, .025234]. Direct scored .131176. All refits favored Chase over Flat. Among 313 hits, Chase named 239 sources, nearest to the trader 200, nearest to the killer 227 and Direct 237. The last two differences were uncertain. This comparison assumes the trade happens. Prospective calls are much less reliable.
- In the separate [trade landmark study](development/peonycue.csv), use every qualifying gun trade within two seconds of the previous gun kill, including ongoing fights. The prior cutoff caught 118 of 205 subsequent gun deaths among 1,414 traders. Projecting all players' movement at the trade gained an uncertain .000781 over current geometry. At the half-second update on the same 1,201 remaining cases, fresh projections improved .085136 to .071744 versus stale inputs. At the original trade on 1,265 active cases, modeling incoming damage, death given damage and delay given death improved delayed death Brier from .061479 to .059020. Only 20 of 85 warnings at 20% were correct.
- The [friendly study](development/peonyview.csv) updates at +.25 seconds after a gun kill if the killer and opponents remain alive. Estimated new footsteps and gunfire improved Brier for dying by +2 seconds from .098072 to .096912 [.000481, .001783 gain] over updated friendly and screen data with prior audio. Adding steps to gunfire gained .000525. Adding gunfire to steps gained .000618. Swapping listeners cost .000913. The gain came at later kills with no clear advantage on the first eligible kill or warnings at least one second ahead. These are anonymous demo cues. They cannot establish perception or explain why a player reacted.

Run peonynet16 and peonybridge16 sequentially after Orchid, then peonyscore16, peonystage16, peonyafter16, peonycheck16 and peonydeck16. Cue, view, value, hold and roles run separately. All results are development only. Whole-series intervals keep predictions fixed, omit model selection and overlap across refits. Next distinguish immediate equalization, recovery and sustained advantage, then test whether that sequence improves round forecasts.

## Quartz · Who brings a round back to even?

**A large development gain for round winners has a serious selection caveat.** A separate, more interpretable improvement came from projecting the next engagement after an equalizer.

The [win experiment](development/quartzvalue.csv) transferred half the capped log-odds difference between Sumac Average and Rowan Credit from the last strictly earlier regular preplant pause to Orchid Chain. Without a prior pause keep Chain. Across 10,255 active gun kills in 1,809 rounds, strict T-win Brier improved from .129612 to .123002, paired gain .006610 [.004967, .008330], positive in 53 of 61 series. Calibration error fell from .01404 to .01003. At 1,776 opening 5v4s, .186702 fell to .177534. All refit intervals excluded zero. Using the entire shift scored .119458 across kills, an exploratory sensitivity.

- Outer split membership, team, event, map, round and clock alignment passed checks. **Sumac was selected over many studies on these same outcomes.** The [Kauri audit](development/kaurivalue.csv) showed how extensive search could produce gains this large on artificial residuals. Repeated refits here share that selection history. Neither the intervals nor those refits establish generalization. Keep Chain as a reference and track the correction separately.
- Taking the first instead of latest pause scored .123083. A simple completed-round score adjustment scored .129353 and a separately fitted teammate reaction adjustment .129563, both inconclusive. In the [timing control](development/quartzlag.csv) on 9,048 kills with consecutive same-side rounds and an earlier pause, the current round's first adjustment scored .120827, the previous round's .124205 and no adjustment .128088.
- In the [transfer test](development/quartztransport.csv), the same half shift improved Direct's opening winner forecast by .009682. Gains for losing the lead by eight seconds or ending level or behind were uncertain. Neither the opening killer nor another teammate falling on the equalizing tick improved clearly. This separates the winner result from evidence about specific player actions.

### Losing ground and recovering

The [GPU study](development/quartzscore.csv) follows each side's numerical margin for eight seconds or through round end. Predict the first drop below the starting margin, which player falls, their opposing gun killer or other cause, time through two seconds or later, and whether the margin recovers. Split lasting recoveries by whether the equalizing shooter dies on the first recovery tick. Treat simultaneous deaths together and take the lowest victim slot if tied. An independent replay verified all 20,510 side observations including 12 ties.

At 5v4 openings 676 sides lost the lead. Of those, 408 never recovered, 58 recovered but fell back to level or behind, and 210 finished ahead. In 121 of the last group the equalizing shooter fell at first recovery. Among all openings, Relay scored .557564 summed Brier over 241 classes versus .556762 for Direct, an inconclusive difference. Uniform victim probabilities at fixed remaining outcomes cost .016430 [.011372, .021857]. Removing route opportunities cost .008798. Removing partner terms or directional sound estimates had little effect.

- An [equal blend](development/quartzbench.csv) of Direct and Peony improved continuous lead-loss Brier from .201044 for Peony to .197275, gain .003769 [.001765, .005763]. All refits favored the blend, with the map interval just crossing zero. For a first loss after two seconds it improved .140572 to .137958. For no lead at the end .179792 fell to .176655.
- [Conditional win training](development/quartzstage.csv) integrated both teams' path estimates. All-clock win Brier .138404 versus .138880 without a path-specific value had an uncertain gain. [Translating the blend](development/quartzprice.csv) using training win rates for uninterrupted, restored and lost leads gave .186925 versus .186702 for Chain at 5v4. Two separate Peony probabilities contradicted one another in 23 openings, assigning more chance to ending without a lead than losing it at any point. A coherent joint model remains useful.

### The next two seconds after a tie

At 2,055 [equalizers](development/quartzcue.csv), 480 former leaders regained the lead first, 279 formerly trailing sides went ahead and 1,296 stayed tied through the window. The primary comparison of simultaneous movement projections versus motion-aware static estimates improved three-state Brier from .384064 to .378306. Averaging two forecasts that predict the next shooter and victim separately improved the matched static model from .381840 to .374306. At a fresh half-second read on 1,842 still tied, the corresponding gain was .019165 [.012127, .026034] from .333446 to .314281. Projected rays estimate opportunities. They do not establish perception or deliberate coordination.

The [friendly analysis](development/quartzview.csv) looked at 3,419 stable one-player leads a quarter second after a kill. Updating friendly actions and estimated screens helped identify who would fall on equalization within five seconds. Adding anonymous footsteps and gunfire scored .448379 versus .447082 without the fresh reports. In 448 paired rounds a quiet teammate with the only qualifying report fell on equalization 42 times versus 15 for a matched teammate without a report. The advantage for warnings at least one second early was inconclusive under tighter matching.

Run quartznet16 and quartzwin16 sequentially after Peony. Run quartzscore16, quartzstage16, quartzcheck16, quartzbench16, quartzprice16, quartztransport16 and quartzdeck16. Cue, view, value and lag run separately. Both reserves remain closed. All results are development only. Series intervals keep forecasts fixed and omit selection uncertainty. Next test a compact completed-round predictor with a fixed feature set, and separate when an equalizer happens from who can follow up.

## Ruby · Who breaks the tie and does the lead last?

The [three-way forecast](development/rubybench.csv) improved on the same 2,055 development equalizers used by Quartz. Within two seconds the previous leader regained the lead first 480 times, the equalizing side went ahead first 279 times and neither did so 1,296 times. The previous leader won 79.8%, 22.9% and 53.5% of those rounds respectively, weighting each pause equally. These are associations with future outcomes. They cannot tell us what a particular player should have done.

| Summed Brier ↓ | Strict | Teams | Maps | Extra |
| --- | --- | --- | --- | --- |
| Quartz Both_joint | .374306 | .381196 | .387190 | .370207 |
| Ruby Direct | .362384 | .367138 | .374584 | .352443 |
| Three Ruby models averaged | .362731 | .367611 | .375213 | .354314 |
| Half Quartz and half that average | .359977 | .365045 | .371249 | .351344 |

The exploratory blend gained .014329 [.009941, .018935] over Quartz and only .002754 [−.001841, .007038] over the neural average. Substituting only the neural probability of *any* lead gained .008425 over Quartz. Changing only direction gained .003371 with an interval spanning zero. Recognizing whether the next fight resolves fast appears easier than calling who gets ahead.

### Timing and which two players

[Race](development/rubyscore.csv) competes over live pairs in three successive windows through ticks 32, 64 and 128. For the first change in numerical margin, predict the casualty and the opposing gun shooter, plus whether the edge exists at two and eight seconds. A lead may come and go between measurements. Carry the final roster through both deadlines. Include an unnamed source and a single no-change class. Training includes all active gun kills. Independent roster accounting matched 10,255 labels, including five decisive ticks with multiple deaths resolved together. Only unique equalizing kills enter the main comparison.

- The primary comparison failed to favor Race over Direct, which scores all 721 paths together. Three-way Brier was .364232 against .362384, gain −.001848 [−.004199, .000566]. Removing navigation opportunities hurt Race by .013826. Dropping acoustic estimates improved it by .003188, and moving them to teammates also helped. Redistributing both identities uniformly within each living side at fixed timing and outcome probabilities worsened exact-pair Brier from .407619 to .475226.
- [Projecting both players](development/rubystage.csv) using the previous quarter second, four horizontal steps with wall checks, fixed readiness, aim and smoke reduced exact-pair Brier from .408076 for repeated current lines to .403727, gain .004350 [.000410, .007930]. Reversed motion scored .408234. Assigning projected lines to another live opponent gave .405358, too close to distinguish. Teams and maps favored motion with wide intervals.
- [Same-side ranking](development/rubyrank.csv) takes the side from the highest probability ordered pair and varies the names. Across all pauses Race got 394 exact pairs versus 228 for nearest, 312 for current visible aim and 325 for projected ready aim. Requiring a full second before the kill left 125 versus 102 for projected aim. Also requiring a full second before any new gunshot left just 12 for each. Separate marginal rankings got 390 overall. Strong results on imminent fights offer little evidence of early warning.

### What the players might know

The [friendly study](development/rubyview.csv) updates each side separately 16 ticks later on 1,961 stable ties. Forecast the friendly player dealing or receiving the next opposing gun damage in five seconds, including no unique contact. Personal sound estimates improved pooled team Brier from .715149 to .710386 [.002947, .006517 gain]. Team and map refits gained .004670 and .005198. Same-role reassignment scored .714748. Adding footsteps to gun reports gained .001231. The benefit largely concerned identity. Requiring a second before further shots erased it. The round-win head slightly worsened.

The anonymous reports approximate nearby demo emissions using facing, distance and friendly masking. They cannot establish hearing. Quiet teammates with fresh reports appeared in the next exchange 91 times versus 28 matched alternatives across 405 pairs. Requiring a second before gunfire left 10 versus 10. Matching on proximity also weakened the comparison. Of 1,248 first contacts, a teammate hit the attacker within two seconds 193 times. Only 51 of those replies started before the victim fell.

### Round value

[Applying the neural estimates](development/rubyprice.csv) to Orchid Chain with training-only residual prices moved strict equalizer win Brier from .217154 to .216832 for timing and both endpoints. The gain interval [−.000455, .001070] spans zero and the extra refit reversed. The [projection update](development/rubycue.csv) at the kill also fell flat. Half a second later among 1,842 still level, changing only projected target vulnerability improved .219442 to .219271 [.000082, .000263 gain] against the original Chain read. The mean absolute shift was just .095 percentage points. This exploratory gain beat reversed motion but could not isolate any benefit from overlapping lines.

An [independent prior](development/rubyvalue.csv) used earlier rounds' net gun damage adjusted for freeze resources. At all active gun kills strict win Brier improved from .129612 to .129275 [.000007, .000706 gain]. Resetting at side switches gave .129051. Controlling for side score and past buys retained a .000493 gain. Individual history added little over team form, and transfer across teams and maps remains uncertain. Keep Chain as the reference.

After Quartz run rubynet16, rubybank16 and rubymove16, then rubyscore16, rubystage16, rubycheck16, rubybench16, rubyrank16, rubyprice16 and rubydeck16. Ruby value, view and cue run independently. Development only. Refits overlap. Series bootstrap intervals condition on fitted models and omit selection. Both reserves stayed closed. Next start the forecast before the equalizing shot, then isolate how much changes when a teammate turns or fires.

## Sapphire · Before the equalizer, who is left to answer?

At 3,576 unique development gun kills putting the shooter's team one ahead, forecast the next change in the live player margin over five seconds. If that change erases the lead, follow the next two seconds from the loss. The four outcomes are no initial loss, a loss with no follow-up, recovery first, and the trailing side going ahead first. Score every clock even if the round ends early. Combine simultaneous deaths and count a jump straight through parity as a continuation. The independent roster replay checked all 10,255 training and scoring clocks, including nine multi-death first changes and eight jumps.

Among 1,111 losses, 676 had no further change, 266 recovered and 169 went behind. The original leaders won 50.7%, 79.3% and 20.7% respectively. In 178 recoveries the equalizing gun shooter fell on the recovery tick. These are observed branches. The model must assign probabilities before any of them happen.

### Remove a possible casualty before forecasting the reply

The [initial GPU comparison](development/sapphirescore.csv) was inconclusive. Relay separated subsecond changes from later changes with and without new gunfire. It scored .416355 on four-state summed Brier against .417090 for Direct over complete paths, gain .000735 [−.000837, .002373]. Removing navigation opportunities cost .013929. Moving partner evidence to a different opponent cost .003156. Removing sound estimates cost only .000720 with an interval crossing zero.

[Pressure](development/sapphirestage.csv) tries each possible first gun kill, removes the hypothetical casualty from the surviving matchups, and learns separate scores for replies against the shooter, replies elsewhere and further opposing pressure. It integrates all possible names and timings. Local uses the same inputs including Ruby's projected movement but disables the new response terms. Neither observes the actual casualty.

| Four outcomes, lower is better | Strict | Teams | Maps | Extra |
| --- | --- | --- | --- | --- |
| Direct | .417090 | .412138 | .411169 | .427767 |
| Local | .415432 | .409635 | .412707 | .425642 |
| Pressure | .411140 | .406972 | .407884 | .419673 |

The gain over Local was .004292 [.002930, .005724], positive in 49 of 61 series. The map and extra intervals excluded zero, the team interval crossed it. Leaving the potential victim available scored .414179. Using repeated present lines instead of the new moving projections scored .412571 with an uncertain difference. The gain on the first loss itself was only .000054. Predicting loss followed by no change contributed .002721 of the total improvement.

- [Separating the steps](development/sapphirebench.csv) shows a similar pattern for teammate features. At identical chances of losing the lead, adding partner terms gained .005178 [.003618, .006669] over focal lanes alone. On the 1,111 actual drops, follow-up Brier fell from .531850 to .496652. On the 435 that continued, picking which side led next was unresolved at .234704 versus .236449. These conditional checks use outcomes only for diagnostics.
- A [separate direction model](development/sapphireside.csv) fitted on named first pairs with decisive continuations worsened .236449 to .242085. Masking the victim and summing projected threats alone did little for direction. The [round forecast](development/sapphireprice.csv) integrates the same predicted paths with prices fitted on training events. Adding the Pressure correction to Orchid Chain moved Brier from .129612 to .129510 on all active gun kills, gain .000102 [−.000201, .000413]. At one-player leads it moved .173154 to .173218. Keep Chain as the reference.
- A [second study](development/sapphirecue.csv) started at 1,840 fresh nonlethal preplant gun hits against a team one ahead. The first death tick tied 947. Using a fixed three seconds from injury, wall-clipped movement reduced four-state Brier from .588716 to .582802 [.002103, .009962 gain]. The largest difference came after possible ties. Conditional Brier fell from .548087 to .521052 while initial tie Brier worsened slightly. At fixed regain mass, naming the shooter improved .001797 [.000791, .002846] and all three refits favored projected identities. A four-branch win estimate beat direct logistic .197334 to .196575, but movement versus static had an uncertain .000153 advantage with identical win prices.

### Earlier friendly forecasts

The [friendly test](development/sapphireview.csv) starts one second after a gun kill with a one-player difference and unchanged roster. Require a quiet preceding half second on friendly channels. Across 4,837 team perspectives personal steps helped identify first contact. The primary target also required a second before any further gunfire or gun damage. On that target the direct step comparison failed, .428818 against .428405 for pooled steps.

An exploratory model separately forecast a quiet second, contact by five seconds under that condition, then friendly identity. Its integrated .423047 beat direct .428818 [.002658, .009146 gain]. The team and map refits agreed. Personal step identity remains uncertain and there was no clear gain on clocks quiet everywhere since the kill. Proximity, shared cues and ongoing fire can explain apparently good reaction forecasts.

[Earlier damage form](development/sapphirevalue.csv) improved conversion Brier from .228487 to .228243 given 10,217 realized first-contact pairs. Immediate kills accounted for about 68% of the gain. At fresh nonlethal impacts .205536 became .205625. The benefit did not translate into a useful prospective win correction.

After Ruby run sapphirenet16 and sapphirespan16 sequentially. Run sapphirescore16, sapphirestage16, sapphirecheck16, sapphirebench16, sapphireside16, sapphirerank16, sapphireprice16 and sapphiredeck16. Cue, view and value are independent. All results are development only. Refit panels overlap and series intervals condition on fixed forecasts. Both reserves remain closed. Next predict the actual pair on the reply, allowing for traded shooters, crossfires and disengagement, and price the new information separately from whether a reply occurs.

## Topaz · Update when the first prediction becomes observable

### A second read matters more than the architecture

At the instant a gun kill ties the teams, we can look up the branch for that exact pair in the forecast from the previous one-player advantage. We can also [read the new positions and actions](development/topazrefresh.csv) and predict the next victim and shooter afresh. Compare these choices at the **same 1,085 ties**. Select the latest eligible predecessor per tie, allow two seconds from the equalizer for the next change and include a null for no named pair. There were 419 named replies. This question becomes available only once the equalizer is observed.

| Forecast for the next gun pair | Strict summed Brier ↓ | Correct top pairs |
| --- | --- | --- |
| Earlier Link branch given the observed pair | .527957 | 141 |
| Also condition on observed timing class | .530576 | 146 |
| Update chance of any named pair | .467137 | 146 |
| Also update which side loses a player | .456713 | 158 |
| Also update the victim | .445570 | 178 |
| Also update the shooter, completing Ruby Motion | .424355 | 220 |

Each step after timing replaces one more marginal with the fresh model's estimate. The last step alone gained .021216 [.014361, .028044]. The full update over timing gained .106221 [.086434, .126161], with positive intervals under team, map and extra refits. Against the original branch the gain was .058888 when the first event came within one second and .131516 for later events. A filter checking living player histories at both reads for missing HP or motion over 100 units per eighth second, scaled by sample interval, retained all 1,085 clocks.

This comparison changes both the read and the predictor. The gain cannot be attributed to observing a particular cue. Fresh Ruby Direct scored .422346 and fresh static lines scored .425869. Blending the old branch back into Motion equally hurt at .450421. Timing uses the average conditional allocation across the pooled model estimates and is approximate. The stepwise contributions depend on replacement order.

### Forecasting both pairs in advance

Before any equalizer, try each live opposing pair as the next kill. Drop the prospective casualty from every later matchup. Allow the same shooter to score again, get traded, or survive an exchange elsewhere. [Link](development/topazscore.csv) learns an interaction between the first and second matchup. Separate uses the same masks, pressure estimates and repeated-shooter term without that interaction. This tests a conditional factorization related to [Rudolph and Brefeld's multiagent trajectory research](https://proceedings.mlr.press/v151/rudolph22a.html). Death order is observed here and simultaneous deaths are handled together.

At 3,576 one-player leads, require a change within five seconds followed by a change within two more. Both must be single opposing gun deaths for the names to count. There were 255 named recoveries, 171 killing the equalizing shooter and 84 killing somebody else. The original leader won 77.8% and 85.7% respectively. Another 164 named sequences instead put the other side ahead, and original leaders won 20.7% of those. These descriptive rates condition on what actually happened. Independent replay checked all 10,255 active clocks and 2,030 named double events across all margins.

- Primary summed Brier on 625 ordered name combinations for recovery plus null was .130691 for Link and .130838 for Separate, gain .000147 [−.000120, .000440]. Matching the probability of any named recovery first left .000094 [.000018, .000179] in strict, with uncertain transfer. Removing navigation opportunities cost .001417. Changing, delaying or suppressing sound estimates had little effect.
- Spreading reply probabilities evenly among legal players at fixed first pair and response type scored .131964. All refits favored learned assignments. [Flat](development/topazstage.csv), one softmax over the full paths and null, was competitive at .130731. Branch, which first selects a pair likely to have a named follow-up, scored .132931. The separate path heads need not agree with their auxiliary outcome estimates.
- The [injury study](development/topazcue.csv) compared the same ordered recovery target at 1,840 fresh preplant impacts, using Sapphire's fixed three seconds from injury. With the same event probability, movement projections improved .255698 to .254192 [.000464, .002704 gain]. The benefit over independent assignment with the first victim removed was uncertain. A player can already be shooting when their teammate dies.

### Value, roles and what a teammate might know

The [round analysis](development/topazprice.csv) adds training-only residual prices for named sequences to timing and end states. On all active gun kills this moved Orchid Chain from .129612 to .129498, gain .000114 [−.000206, .000430]. The named types added just .000006 over timing and end states. Keep Chain for now. For context, [Counter-Strike player valuation research](https://arxiv.org/abs/2011.01324) uses changes in estimated win probability. Our comparisons measure prediction loss and cannot assign causal credit for a trade.

[Objective access](development/topazvalue.csv) tests whether deaths in two seconds leave a survivor but add at least a second to the best estimated objective time at fixed positions. On 18,029 team observations with two or more alive, Brier fell from .055221 with uniform casualty identities to .045489 with a fitted danger model and .044337 using the full loss forecast. The latter gain was .001152 [.000774, .001558], positive across refits. Of 522 first alerts at 40%, 305 hit and 84 gave a second of warning. This estimates the access gap at the current positions. Actual travel time remains unmeasured. The corresponding round-win gain of .000065 [−.000029, .000158] was uncertain.

[Quiet friendly views](development/topazview.csv) excluded three of 8,371 observations with discontinuous friendly tracks. Motion and shared lines improved next teammate discharge Brier by .000502 [.000097, .000901] over distance. For two teammates exchanging damage with the same opponent, the gain was unresolved. Anonymous steps offered no reliable improvement. Proximity, prior engagement and simulated sight cannot establish what a player noticed.

After Sapphire, run topaznet16 and topazfull16 sequentially, then topazcheck16, topazscore16, topazstage16, topazrefresh16, topazprice16 and topazdeck16. View, value and cue run independently. All results are development only. Refits overlap. Series bootstrap intervals hold predictions fixed and omit selection effects. Both reserves stayed closed. Next compare fresh and older observations within one model at fixed deadlines and isolate which teammates' updates change predictions before the first return shot.

## Unakite · What changed at the tie?

**Most of the update is about whether a fight will resolve soon.** There is a smaller, measurable improvement in predicting which way it goes. It is concentrated in fights that are already active. Keep the current round model.

At an observed equalizer within five seconds of a one-player lead, forecast the next change in numbers by two seconds. Name both players for a single opposing gun kill. The other class covers everything else. Both models know the current survivors, clock, plant and who equalized. Prior keeps earlier player measurements, median age 86 ticks. Fresh reproduces Ruby Motion exactly. Refit the same architecture from scratch per condition on all active development clocks. Inputs change only at the matched ties. The independent forward scan agreed on eligibility, pairs and folds.

### Who matters at this clock?

Across [1,085 matched equalizers](development/unakitescore.csv) in 745 rounds, strict summed Brier for the 51 classes improved from .548740 to .424355, gain .124385 [.100661, .148539], positive in 53 of 61 series. Gains were .129471, .121864 and .130843 in the team, map and extra refits. The benefit was much larger after a gap of at least a second (.170804) than on faster equalizers (.050026). Among the 419 named breaks, first choices improved from 157 to 220 correct.

| Measurements refreshed | Pair Brier |
|---|---:|
| Earlier measurements throughout | .548740 |
| Recorded actions, damage and anonymous sound estimates | .542139 |
| Pose history, health and gear | .523985 |
| Equalizer alone | .500035 |
| Equalizer’s teammates alone | .520133 |
| Former leaders alone | .451697 |
| Current and recent geometry, routes and projected lanes | .440926 |
| Full update | .424355 |

A role includes its outgoing directed measurements. Those contain information about other people too. Mixed snapshots isolate features and can be physically inconsistent. Replacing new directional sound reports with earlier ones (.423251) or another living teammate’s (.423343) made little difference. For the former leaders trading out the equalizer, binary Brier improved from .123244 to .093506. For retaking the lead first and being ahead at both two and eight seconds or round end it improved from .142443 to .118898.

The [geometry refits](development/unakitestage.csv) distinguish finding a fight from predicting the winner. Refreshing distance alone scored .544891. Adding walls, smoke and estimated visibility gave .511703. Updating just aim angles gave .515900. Current and recent geometry together scored .479992. Adding routes and projected motion then gained .039066 [.026601, .051995], positive across all refits. With Fresh probabilities for each unordered matchup held fixed, that last gain shrank to .000505 [−.001714, .002696]. At fixed matchup probabilities the aim update beat the visibility and distance update by .006819 [.003148, .010775]. Aim includes angles behind walls in this spectator analysis. Only the full geometry comparison had transfer refits.

### Picking a fight and calling its direction

[Swap one probability at a time](development/unakitefight.csv) while keeping all matches and the null. Starting from Prior, updating just the chance of a named break gained .081446. Updating only the matchup given a break gained .020251. Updating only the winner of each matchup gained .003933. These effects interact. Using Fresh for everything except direction, updating direction last gained .010074 [.003022, .017719]. The map interval crossed zero.

Among true named breaks, binary direction improved .210642 to .192464. The gain was .024684 for the 342 pairs with a recent discharge or opposing gun damage involving either player. It was −.010718 [−.040567, .016671] for the other 77. With estimated direct sight in at least one direction, the gain was .046968 across 132 fights. For 36 cases with at least one second before either player's next shot, damage involvement or the break, the gain was −.020463 [−.065936, .026282]. These are retrospective slices. Never use true future opponents to select a warning.

The [injury study](development/unakitecue.csv) kept the original three-second deadline from impact on 879 equalizers. With health, gear, recent actions and timing held fixed, refreshing both teams’ poses and projected lanes improved recovery pair Brier from .408880 to .387146, gain .021734 [.009325, .034195]. Updating movement and positions alone scored .391848, facing alone .408181. Updating just the former leaders scored .395981. Fresh geometry without projections scored .400420. Recorded shots cannot establish what a teammate heard.

### Round value and friendly review

- [Win probability](development/unakiteprice.csv) used the same training-only prices for when the lead changed and whether it survived. On matched ties Fresh improved .219883 to .218188 over Prior. Against Orchid Chain at .218591 the gain was only .000403 [−.000733, .001537]. The extra development sample favored Chain. Across all 10,255 active kills Chain scored .129612 versus .129485 with the fresh adjustment, gain .000127 [−.000115, .000354].
- [Movement toward the bomb](development/unakitevalue.csv) tests whether the nearest survivor is at least 225 units farther from the original C4 point two seconds later. Across 18,029 team observations, direct Brier was .123625. Integrating over possible survivors gave .114370, close to a trained individual danger control at .114448. Extrapolating each player's own 3D movement improved this to .112104, gain .002266 [.001587, .002929] over the radial model. Postplant improved .075987 to .073628. The original point stays fixed even when the carrier moves. Wipes, early endings and three missing poses count as negatives.
- [Friendly updates](development/unakiteview.csv) use 2,866 team perspectives one second after a tie that held. Forecast a whole second free of gunfire and opposing gun damage, then the first friendly participant in opposing gun damage by five seconds. New anonymous step and gun reports improved joint Brier by .003360 [.001508, .005361] over refreshed body and sight. At fixed team event probability the naming gain was .000416 [−.000266, .001131]. The strongest evidence concerns whether action is imminent. These reports are estimates from the demo.

After Ruby Motion, run unakitenet16 and unakitepart16 sequentially. Then run unakitecheck16, unakitescore16, unakitefight16, unakitestage16, unakiteprice16 and unakitedeck16. Cue, view and value run independently. All analyses are development only. The refits overlap and the 95% series intervals hold predictions fixed. They omit selection uncertainty. Both reserves stayed closed. Next move the decision earlier and score a clean lead directly, with a separate target for the fight and for its winner.

## Variscite · One second before the next fight

**Forecast each player's chance of staying quiet first.** That improved estimates of which two opponents would exchange damage with a full second to spare. The biggest gain concerned timing. The first attacker's identity and the round winner are still difficult to predict.

### Score every pause

After each of 10,255 active opposing gun kills, name the first opposing gun damage pair anywhere in the next five seconds. A successful early warning needs at least one second before either player discharges a gun or takes part in opposing gun damage. Shots elsewhere are allowed. The 51st class includes everything else. A second scan reconstructed every label and matched Dahlia on the first two seconds. There were 2,996 injuries before a second, 1,878 later with earlier firing by a participant, 1,686 with the required warning and 3,695 without unique first damage. The latter includes 95 ties.

| Strict development forecast | Summed Brier, lower is better |
|---|---:|
| Direct, one distribution over timing, pair and finish | .270817 |
| Race, predict attacker and victim together | .270742 |
| Meeting, select the fight then direction | .269985 |
| Split, predict warning time given a later fight | .269395 |
| Split with extra individual activity training | .268475 |
| Gate, feed each player's quiet probability into Split | .267652 |
| Gate with quiet estimates moved to other teammates | .271525 |

The [primary comparison](development/variscitescore.csv), Meeting versus Direct, gained .000832 [.000195, .001538]. Most disappeared at equal event probability. Removing the direct route probes cost .008652. At the same event probability they gained .001363, mostly in matching up the players. Holding both matchup probabilities and timing fixed, the direction gain was only .000006. Freezing projected sight at the current frame cost .001322. Removing anonymous sound reports, delaying them or rotating listeners failed to show a clear loss.

In the [follow-up](development/variscitestage.csv), Gate combines the two estimated probabilities of no firing or gun damage over ticks 1–63 with a learned adjustment for the matchup. It gained .001744 [.000993, .002569] over Split and .000823 [.000216, .001447] over extra supervision alone. The map interval against Split crossed zero. Against Direct the gain was .003165 [.001843, .004553] with positive intervals in all three transfer refits. At Meeting's event probability Gate still gained .000305 [.000124, .000483]. When only the damage direction changed, the interval spanned zero. In a retrospective diagnostic restricted to 3,564 realized late matchups, the quiet-second Brier improved .111334 to .093845 over Meeting.

[Early calls](development/variscitecalls.csv) covered more rounds with Gate. At 30% it named the right two opponents on 132 of 330 first calls in 1,809 rounds, averaging 37.5% predicted and 40.0% observed. Median warning on hits was 1.84 seconds. In 99 hits the attacker also finished the opponent within two seconds of damage. Only 25 gave a second of quiet across the whole server. Of the 198 misses, 29 were early, 68 had a different pair and 101 had no unique first damage. Gate got 107 right on the same 253 calls where Meeting got 108. At 20% for the directed pair, Gate hit 65 of 261 with 43 more reversing who hit first. Keep the [review deck](REPLAY_COACH.md#variscite--can-you-move-the-camera-before-the-first-shot) on Meeting for a consistent primary comparison.

### Is the opportunity worth acting on?

- [Round value](development/varisciteprice.csv) tracks personal versus allied conversion and the first attacker's survival by two seconds from damage or round end. A trade requires a later opposing gun death of the player who converted in this window. It can occur elsewhere. Adding Meeting's predicted timing and endings moved Orchid Chain from .129612 to .129535, gain .000077 [−.000137, .000273]. Pricing only outcomes with a second of warning gave .129516, but the gain reversed in the extra development sample. Gate with all endings scored .129540, gain .000072 [−.000136, .000262]. Keep Chain.
- [Before a hidden encounter](development/variscitecue.csv), 23,430 nearby opposing pairs were quiet over the previous second. At least one player lacked a static body ray to any opponent. Adding 49 projected path combinations alone gave .054962 against .054845. The exploratory Arrival model first estimated whether the pair would exchange the first damage involving either within three seconds, then whether the first second would stay quiet. With competing threats and movement features, it improved .054177 to .052928 against the same decomposition using base features, gain .001249 [.000798, .001725]. At 30% there were 52 correct pairs in 151 calls, only 32 with the right attacker. Of 99 misses, 50 were early, 15 involved someone else first and 34 had no qualifying damage. The estimate of an opening does not establish a player's intention.
- [Friendly view](development/varisciteview.csv) starts one second after a kill with rosters unchanged, using 14,189 team perspectives. It requires another second before anyone shoots or exchanges opposing gun damage. Approximate teammate cue zones gained .000084 [.000039, .000131] over recipient context at fixed team rate. Earlier zones performed similarly. Staged logistic probabilities and within-team shooter probabilities including zones improved six-class Brier from .389483 to .386778 over compact ridge, with gains across refits. Only .000224 of improvement over the staged logistic version came from adding the recipient and zone features. The sound estimates use nearby demo events. They cannot establish who heard them.
- [Loose C4](development/variscitevalue.csv) saw 688 pickups in five seconds across 2,561 eligible preplant observations. Integrating over which players might survive moved .309354 to .306928, with an interval spanning zero. Rotating the identities did just as well. With extended approach features, 113 of 181 first calls at 60% were right versus 112 for the nearest player at those pauses. Expected 72.9%, observed 62.4%, median lead 1.45 seconds. There were 19 wrong names and 49 cases without pickup.

Run variscitenet16 then variscitegate16 after Ruby. Run variscitecheck16, variscitescore16, variscitestage16, varisciteprice16, variscitecalls16 and variscitedeck16. Cue, value and view run independently. All results are development only. The 95% series bootstrap holds predictions fixed and omits model selection uncertainty. Refits overlap. Both reserves stayed closed. Next test how competing engagements interrupt a forecast and separate predicting the first damage from predicting the player who finishes.

## Wavellite · A fight can get interrupted

**Other opponents matter even when they never face the original killer.** Estimating which fight starts first improved the forecast for both players and kept their probabilities consistent. The biggest practical gain was recognizing when the camera might have to move. Picking the right attacker is harder.

### Which engagement starts first?

At 10,255 active opposing gun kills, evaluate all 108,538 living T–CT pairs. Over five seconds find the first opposing gun damage involving either player. Give priority to an outside opponent involved at that tick. Otherwise require a unique direction. A timely meeting needs a second before either player next fires or exchanges gun damage. This permits separate fights elsewhere. The independent event scan agreed on all pairs, including 43,530 interruptions, 37 two-way ties without a third player and all 6,560 unique first damage events from Variscite. There were 2,720 timely meetings at 2,487 pauses.

[Contest](development/wavellitescore.csv) shares the scores of each player's other possible fights across all matchups. At each of two steps it compares the pair's chance with the sum of alternatives involving either participant. Free learns a separate interruption score for each pair. Direct scores all 45 outcomes together. All three learn a quiet-second estimate for each player. The strict primary sums Brier over T first, CT first or no timely meeting, averaging within each pause before averaging over pauses.

| Model or change | Brier |
|---|---:|
| Direct | .056853 |
| Free | .056581 |
| Contest | .056129 |
| Contest without the individual quiet adjustment | .056817 |
| Contest without direct route probes | .057930 |
| Contest with projected visibility frozen | .056292 |
| Contest without estimated directional sound reports | .056031 |

- Contest gained .000452 [.000256, .000656] against Free across 61 series. Team and map estimates were positive with intervals crossing zero. The extra sample gained .000386 [.000113, .000668]. The summed probabilities of mutually exclusive meetings exceeded one for at least one player in 12.9% of Free pauses and none with Contest.
- For the interruption itself, early versus late versus neither, Brier improved from .374205 to .363778. For any allied conversion following first damage, it improved .117918 to .116833. For a personal kill followed by an opposing gun death before the same deadline, Contest was worse, .012202 versus .012106. The deadline is two seconds from injury, capped at round end.
- With the same damage direction probabilities, the improvement on timely meetings was .000423. With the same meeting probabilities, direction gained only .000025. Removing directional sound estimates helped by .000098 [.000035, .000160] in strict. Delayed and wrong-listener controls also slightly favored changing those features, with intervals spanning zero. Keep testing cue quality.

[First calls](development/wavellitecalls.csv) reveal how much the threshold matters. At 40%, Contest got 99 of 184 local fights and Free got 90 of 186. On the same Contest pauses, Free got 98 and Variscite Gate got 99. Only 73 of Contest's 99 hits were the first damage anywhere. Of the 85 misses, 17 started too early, 22 were interrupted and 46 had no decisive first contact. The alternative camera suggestion named 12 of those 22 interruptions. At 75% on the separate interruption rule, 127 of 162 were correct and the second pairing caught 86. This is an additional guess.

For a [full second before anyone fires or exchanges gun damage](development/wavellitestage.csv), return to the first damage anywhere. Only 447 of 10,255 pauses qualified. Predicting the quiet second before choosing a matchup scored .074432 versus .075009 for choosing the later matchup first, gain .000577 [.000261, .000901]. All three transfer intervals crossed zero. The direct model scored .082200. These losses reflect the smaller event rate. At 20%, 41 of 152 first calls identified both opponents with 1.72 seconds median lead and 111 misses. At 30%, 21 of 50 were right. These thresholds cover little of the 1,809 rounds.

### Who covers a teammate?

- In [9,578 opportunities](development/wavellitevalue.csv), pick the rival most threatening to the recent killer by angles, movement and distance. Forecast whether an ally damages that rival before any other gun damage involving the rival within two seconds. Adding ally cover to proximity reduced Brier from .065639 to .059727, gain .005912 [.003893, .008030], positive across refits. Current geometry alone scored .059765. Of 665 actual responses with several candidates, 533 responders were identified versus 417 nearest. At 20%, 180 of 517 first calls named the right ally. Only 58 correct calls gave half a second.
- On delayed responses, linking recent rival steps and gunfire to the later turn and movement of potential responders improved .097326 to .097274. The gain was .000051 [.000002, .000102]. Earlier and substitute sources scored .097310 and .097318. Across all response times a substitute rival was competitive. The estimates cannot establish hearing, intention or whether a death was prevented.
- At [23,430 quiet preplant pairs](development/wavellitecue.csv), projected movement improved identification of an incoming third player at fixed probability of an interruption. Brier fell from .072268 to .072137 [.000051, .000212 gain], positive across refits. On the 884 qualifying outside hits, top names went from 539 to 562. Only eight of the 100 highest ranked named calls were correct and 51 came too early.
- [Friendly-only forecasts](development/wavelliteview.csv) of one second free of new activity, the next friendly shooter, damage and survival improved six-way Brier over a direct fit by .000518 [.000198, .000831]. Open lanes helped forecast follow-up shots. Crosshair overlap added little over spacing. A second discharge does not establish shared targeting.
- For [round value](development/wavelliteprice.csv), apply training-only prices to projected counts of first encounters, conversion and survival. The primary adjustment moved Orchid Chain from .129612 to .129518, gain .000094 [−.000181, .000351]. Pricing only the timely meetings scored .129471, gain .000142 [.000030, .000248], positive on teams and maps but negative on the extra sample. Adding the ally intervention forecast alone gave .129614. Keep Chain.

Run wavellitenet16 then wavellitehush16 after Variscite. Next run wavellitecheck16, wavellitescore16, wavellitestage16, wavellitecalls16, wavelliteprice16 and wavellitedeck16. Cue, view and value run independently. All results are development only, with both reserves closed. The overlapping refits and fixed-prediction series intervals omit selection uncertainty. Next separate gunfire and step sources in delayed ally responses and test whether turns toward new openings add to current angles.

## Xenotime · Who reaches the rival first?

At 10,255 active gun kills, forecast each survivor’s first exchange of opposing firearm damage over the next two seconds. Estimate early or late contact, who hits whom, then seven outcomes covering a finish, a teammate’s finish, survival and a subsequent trade. Each of the ten slots competes against its own possible opponents. A hit may be one player’s first and another’s second. A separate chronological replay agreed on all 65,977 living slots, including 11,845 unique exchanges from individual perspectives and 98 ties counted as null.

### Predicting cover

On [9,578 Wavellite opportunities](development/xenotimescore.csv), name which teammate of the killer damages the highest pressure rival before that rival deals or takes other gun damage. Include no qualifying response. Only 731 qualified.

- React reduced summed Brier from Wavellite’s .122093 to .114121, gain .007973 [.005903, .010119]. Gains were .009648 on teams, .009667 on maps and .007732 on extra. The largest improvement came from predicting **whether** an ally responds. Holding React’s event probability fixed, the gain from names was .000884 [.000400, .001412]. Among 665 actual responses with multiple available allies, React named 570 correctly versus 533 with Wavellite and 417 by proximity. This conditional result overstates performance at a live pause.
- The primary comparison with Direct was inconclusive. Direct used one distribution over all 141 outcomes per player and scored .114416. React gained .000295 [−.000266, .000830] and lost on extra. Over all survivors the full sequence improved .249679 to .249281 and timing .192710 to .191938. Freezing the route projections raised the named score to .115203 and reducing movement information raised it to .115767. Assigning teammate coverage to another opponent scored .114702.
- Both models already have activity history. Adding earlier reports weighted by distance and alignment change improved .114139 to .114121. Earlier reports shifted another quarter second back scored .114104. A substitute source gave .114283. The evidence for specific reactions remains weak.
- [Sharing the damage score](development/xenotimecompare.csv) between both viewpoints improved the strict named score to .113542, but the advantage over React reversed on teams and maps. The quiet control scored .113190, the wrong teammate .113336 and the team summary .113565. These controls also remove the new reaction features.
- [Round forecasts](development/xenotimeprice.csv) add half a correction to Orchid Chain. Learn prices for contact counts by team, timing, direction and fate on training rounds only. Strict Brier moved .129612 to .129547, gain .000066 [−.000204, .000323]. The estimate worsened on teams and extra. Keep Chain.

### What changes after an estimated report?

[From the friendly side](development/xenotimeview.csv), freeze the estimated left or right sector at half a second after the kill. Predict left, right or neither over the next half second. Count 12–150 degree turns and retain missing later poses and deaths as neither. Among 3,358 lateral step reports, 969 turned toward that side and 437 away. For 5,277 gun reports the counts were 1,545 and 515. Adding the sign of the respective channel to pose, movement, estimated screens, activity and unsigned report history improved summed Brier by **.012119 [.009168, .015146] for steps and .017719 [.014149, .021134] for guns**. Both held up on team and map refits. Assigning both directions to the wrong teammate lost the gains. This is an exploratory result. Map geometry and earlier attention can also explain where players turn.

- At one second, updating with the turn helped little in naming the next shooter with a full second of warning. Gain .000013 [−.000039, .000066] in 14,189 views. Effective follow-up by a teammate remained difficult.
- For [delayed ally responses](development/xenotimevalue.csv), matching angles and movement reduced the apparent advantage of adding the rival’s reports to .000022 [−.000015, .000056]. Estimating delay after predicting contact, target and ally involvement improved .097291 to .096417, with names held fixed.
- In [23,430 quiet pairs](development/xenotimecue.csv), interacting turns with earlier reports failed to improve which outside player engaged and who hit first. Brier was .152426 versus .152422. Only 11 of 100 calls above the 20% threshold got the directed link right. Another nine reversed the shooter. For 433 matched step sources, the listener gained 3.43 degrees of alignment over another opponent. Tighter matching and prior turn adjustment weakened the evidence.

Run xenotimenet16 and xenotimeshare16 after Wavellite. Run xenotimecheck16, xenotimescore16, xenotimecompare16, xenotimeprice16, xenotimecalls16 and xenotimedeck16. View, value and cue run separately. Development only. Both reserves stayed closed. Intervals resample series with fixed predictions and omit research selection. Refits overlap. Next predict the turn before it happens and integrate that forecast into estimates of first contact and survival.

## Yarrow · What happens after the turn?

Half a second after a gun kill, update all ten slots if the roster is unchanged and the round continues. Keep the original route projections and equipment types. Update positions, poses, smoke, flash, lines of sight, activity and estimated report directions. A separate replay checked all 59,025 living players at 9,211 decisions. There were 10,406 unique first opposing firearm damage exchanges counted from individual perspectives and 95 ties scored as null.

### Forecasting a sequence

- [Pivot](development/yarrowscore.csv) first predicts whether damage occurs by the next half second. For later paths predict right, left or neither, then opponent, direction and outcome. Average over all possible turns. The primary late exchange Brier was .185031 versus .185073 for Parallel, gain .000041 [−.000153, .000238]. Direct without turn supervision scored .184753. Neither a subsequent trade nor a surviving finish improved reliably.
- For the specific sequence of turning toward an opponent’s side and then exchanging damage with them, Pivot improved .040251 to .039975, gain .000277 [.000177, .000384]. All three transfer intervals were positive. Silence scored .039920. Estimated reports cannot explain that gain. A turn can pass through an angle without the player ever acquiring the opponent.
- [Window](development/yarrowcompare.csv) predicts which opponent could be on screen half a second later, preferring the best aligned outgoing sightline then incoming sight alone. Link that estimate to which opponent exchanges damage next. For the joint screen and same-opponent contact, Brier improved .052285 to .050747, gain .001538 [.001200, .001870], positive across refits. For late contact alone the link hurt .184739 to .184894.
- [Round value](development/yarrowprice.csv) from projected timing, role and outcome counts changed the updated direct model from .131786 to .131630, gain .000155 [−.000022, .000333]. Applying the [same correction to Orchid Chain](development/yarrowchain.csv) worsened .128288 to .128556. Keep the original Chain.

### Evidence available at a new pause

- [Quarter-second update](development/yarrowvalue.csv). On 8,693 clocks before a rival’s next exchange, refreshing ally orientation while holding current positions and other state fixed improved ally intervention Brier from .054759 to .053782 [.000496, .001485 gain]. Swapping in another ally’s turn hurt. Requiring at least half a second of further lead removed the clear gain.
- [After a nonfatal injury](development/yarrowcue.csv), consider quiet teammates with two separated off-axis alternatives. On 4,682 still quiet after half a second, first opponent Brier fell from .199025 with stale inputs to .188148 with refreshed geometry and .182084 with observed turns. Gain for turns .006065 [.002332, .009681]. For a further second of warning, estimating contact then quiet time conditional on the opponent improved .112733 to .111451 [.000728, .001870 gain]. All refits favored this timing model. Only 17 of its 100 highest ranked calls were right.
- [Friendly view](development/yarrowview.csv). Predicting how many teammates turn together improved summed Brier by .003075 [.000759, .005477] over independent turns. Integrating all turn combinations to predict who fires first with a second of warning gained only .000009 [−.000021, .000040] at fixed event rate.

Run yarrowbank16 and yarroweye16 before yarrownet16 and yarrowwindow16. Then run yarrowcheck16, yarrowscore16, yarrowcompare16, yarrowcalls16, yarrowprice16, yarrowchain16 and yarrowdeck16. Cue, value and view are separate. Development only with both reserves closed. Series intervals hold predictions fixed. Refits overlap and exploratory comparisons omit selection uncertainty. Next test forecasting synchronized pauses before contact and whether they change the odds of a surviving conversion.

## Zeolite · Updating the round after half a second

A useful change to the [round forecast](development/zeolitevalue.csv) came from comparing two forecasts of the same kind. At a gun kill start with Orchid Chain. Half a second later, when the roster is unchanged, subtract the original Xenotime projections from the new Yarrow projections. Both estimate each player’s first exchange over a rolling two seconds, who dealt the damage and what happened through two more seconds. Price changes by team, direction and seven outcomes using training rounds only.

- On 9,211 strict development updates the preselected half adjustment improved Brier from .128288 to .127774, gain .000513 [.000307, .000716]. Team, map and extra refits all had positive intervals. Even with no intervening HP loss the gain was .000386 [.000202, .000561]. The first qualifying update per round was inconclusive.
- Add unexpected observed HP losses at half weight for .127480. An exploratory three-quarter weight on both changes scored .127355, gain .000933 [.000517, .001348]. Calibration error fell from .01465 to .01035. [Weighting which player changed](development/zeoliteprice.csv) by equipment, health and killer status brought no improvement. Simpler turn controls were competitive. The signal supports refreshing team prospects. Attribution to particular decisions remains uncertain.
- [All 10,255 active kills](development/zeoliteaudit.csv) scored .129612 at the kill. Holding the original estimate wherever no update was available, the three-quarter rule scored .128774, gain .000838 [.000467, .001225]. Using the most recent intervening active gun kill in another 901 cases reduced this further to .126178. Most of the latter gain comes from observing another kill. These are later forecasts. Never display them at the original kill.

### Who shoots before the next hit?

For each side forecast all 32 possible sets of gun users before a second, then the side’s first damage pair within five seconds. An independent replay checked 18,422 team decisions, 8,891 unique first pairs and 68 ties. Quiet requires no shot by that side before one second and a first hit at one second or later. Opponents can fire and deal damage earlier.

- On [3,603 quiet positives and all negatives](development/zeolitescore.csv), Squad beat Parallel .317928 versus .320702, gain .002775 [.001865, .003660] with positive intervals across refits. A count alone scored .317610. The full set helped rule out impossible early shooters. It did little for first pair identity overall.
- [Enforcing timing consistency](development/zeolitecompare.csv) on Parallel alone reached .318687. Conditioning shooting on the damage forecast scored .318635 and fitting both together .317801. The logical constraint explains much of the original improvement.
- [After a teammate’s injury](development/zeolitecue.csv), predicting the next opponent and then the chance of a quiet second improved .122088 to .119967 across 52,733 player decisions. Only 21 of the 100 strongest calls identified a delayed exchange. Thirty-one came too early. Ten of the correct calls led to the named player killing the opponent and surviving.
- [Friendly burst counts](development/zeoliteview.csv) improved .35868 to .35597 by predicting a quiet interval, the first discharge and additional shooters in stages. Multiple shots alone gave little evidence of round value.

Run zeolitenet16 and zeoliterace16 after Yarrow. Check with zeolitecheck16, zeolitescore16 and zeolitecompare16. Run zeolitevalue16 before zeoliteprice16, zeoliteaudit16 and zeolitedeck16. Cue and view run separately. Development only. Both reserves remain closed. Fixed forecast intervals resample series and omit selection uncertainty. Transfer panels overlap. Next check whether revisions persist at later pauses and against a fresh direct baseline at the same tick.

## Almandine · What changes in the second half-second?

One second after a gun kill, 8,142 development pauses still have the same survivors. Across 1,804 rounds these give 51,866 living player decisions, 8,394 unique first damage exchanges counted by player and 80 tied first ticks scored as null. Independent chronological replay checked timing, attacker, opponent, conversion, death and trade. Compare +32 and +64 observations with both models refitted for the identical +64 pause, roster and future horizon. The tactical score sums squared errors over categories including null, averages over survivors then pauses. Round Brier scores the T win probability once per pause.

- [Current aim matters](development/almandinecompare.csv). The next two seconds of first opposing gun damage, including direction, opponent and seven outcomes, scored .248652 with old observations and .226847 refreshed. Updating everything except view angles scored .234836. Substituting a teammate’s angle changes where possible scored .236039. Recompute estimated screens, aim and report bearings in both controls. On first exchanges delayed over half a second, refreshing angles improved .171775 to .169470, gain .002305 [.001787, .002803]. Gains were .002373, .002519 and .002582 on team, map and extra refits. Late conversion with survival improved .103949 to .102949. Trade improved only .012549 to .012525.
- [Predicting the next turn](development/almandinescore.csv) helped identify a turn toward the eventual opponent’s side followed by contact, .033257 to .032997 against Parallel. Direct actually beat Pivot on late damage, .169160 against .169470. Suppressing movement hurt Pivot. Removing sound proxies gave .169522 with no reliable loss. These contrasts cannot establish who heard what.
- [Winner revision](development/almandinevalue.csv) adds 75% of the estimated logit changes from unexpected damage and shifting encounter forecasts to Zeolite Moderate. Training folds price subsequent outcomes. Strict Brier improved .126753 to .125960, gain .000792 [.000304, .001293]. Damage alone scored .126481, gain beyond damage .000520 [.000185, .000865]. The direct logistic shift scored .126475 with an uncertain gap. Bypassing the intermediate estimate gave .125814. Calibration error rose from .01091 to .01297. Improvement concentrated in 1,040 pauses with new HP loss. Team and map intervals against the previous estimate included zero.
- [Holding actual damage and prices fixed](development/almandineprice.csv), using the old headings in the encounter model gave .126252, gain for fresh headings .000291 [.000084, .000487]. Substituted turns gave .126249. The three transfer gains against frozen headings were smaller and uncertain. The Direct encounter model gave .125987, essentially level.
- [All 10,255 clocks](development/almandineaudit.csv) scored .129612 at the original kill. By one second, refreshing 1,839 newer kills already reached .123986. Allowing available half-second updates reached .123799, then full updates .123169. Expired clocks retain their last estimate without revealing results. First kill per round gave .179378 to .178302 for the final change, interval crossing zero. Later information cannot be credited at the kill.
- [After nonlethal damage](development/almandinecue.csv), refreshing 49,498 quiet bystanders improved delayed opponent Brier .125434 to .117501. Among 3,544 eventual exchanges the correct opponent led 2,602 times versus 2,315 before. Requiring one second of warning still improved .077184 to .075678. New emission flags added little. The top 100 delayed calls hit only 37 against 57 expected.
- [Friendly handoffs](development/almandineview.csv) improved .38388 to .36356 across 5,876 pauses. Most of this came from predicting continued silence. With multiple replacements, correct names on actual handoffs fell from 335 to 333 of 748. Winner Brier worsened .15231 to .15355.

Run almandinebank16, hold, net and freeze after Yarrow and Zeolite, then check, score, compare and value before audit, price and deck. Cue and view run separately. Development only with both reserves closed. Series intervals hold predictions fixed. Multiple exploratory comparisons and overlapping refits leave selection uncertainty. A heading can proxy impending contact. Its predictive value cannot tell a player which turn would improve the result.

## Beryl · Who is about to cross a sightline?

**Estimated step and gun bearings helped name the teammate about to get a first possible view.** [Friendly model](development/berylview.csv) at half a second after a gun kill, across 13,905 team pauses with no opponent currently on an estimated screen. Forecast which friendly player first has a potential view in 1.5 seconds at eight samples per second. Simultaneous first observers and no observer share the null. Movement and geometry scored .451439. Adding anonymous local reports reached .440363, gain .011076 [.009224, .012950]. Team and map refits gained .01163 and .01117.

- Step alone gained .00762 and gun alone .00409. Retaining timing but removing bearings cost .00466. Rotating just step bearings by 90 degrees cost .00139 and rotating gun bearings cost .00147. Cycling listeners cost .00324 and using stale reports cost .00319. Inputs assume friendly sharing. Report geometry can encode proximity and routes. Neither audibility nor a mental reaction is observed.
- Projecting the friendly player's surroundings beyond current map probes helped .00102 over current probes with reports. The gap against reversed motion was uncertain. Predicting a first screen then damage to an opponent in it and survival improved .20863 to .20793 over direct prediction. The short lead limits coaching use.

**Spectator encounters.** On 8,142 unchanged pauses one second after a gun kill, project all surviving players simultaneously from the preceding quarter-second of movement. Stop at walls, freeze smoke, stance and aim and test rays at four quarter-second offsets. Equipment names and navigation remain at the original kill. These models can use both sides. No future pose is an input.

- [First opposing gun damage](development/berylscore.csv) over two seconds includes opponent, direction and seven conversion and survival outcomes plus null. Sum squared errors across classes, average over survivors then pauses. Pivot improved .226656 to .221940 over repeating the current ray, gain .004716 [.003880, .005558], positive in 56 of 61 series. Gains in team, map and extra refits were .004317, .004557 and .004659. Reversing motion alone scored .226715. Back also lags teammate context. Moving projected evidence to another living rival scored .223401. Reordering offsets consistently is learnable and had little effect. Removing sound proxies changed little here. Direct scored .221636.
- Delayed conversion with survival improved .102863 to .101684. The trade gap remained uncertain. [Repricing encounters](development/berylprice.csv) at fixed damage and prices barely changed round Brier, .125960 to .125955.
- [Quiet opening](development/berylcompare.csv) requires no estimated screen either way at pause, a first new one over the next four samples, no gunfire or opposing firearm damage by either participant for half a second and then a first exchange for the focal player against that opponent. Score observer direction too. Of 51,866 player decisions, 1,060 had the quiet opening and 643 completed the link. Conditioning the later hazard on the predicted opening improved .024789 to .024454 over separate supervision, gain .000334 [.000181, .000500]. Map and team intervals crossed zero. Overall encounter prediction remained level with Direct. The [10% first calls](development/berylcalls.csv) hit 50 of 389 with 339 misses and only two hits giving a second of warning.
- [Unanswered deaths](development/berylvalue.csv) count a gun death within two seconds without a qualifying teammate reply against the killer in the following second. Projected threats improved .047534 to .045471. Extra teammate coverage over the strongest projected threat was uncertain. Round Brier reached .125919, gain .000042 [−.000040, .000123]. Keep the existing round baseline.
- [After nonlethal injuries](development/berylcue.csv), on 49,498 quiet bystander decisions, simultaneous projection improved delayed opponent Brier from .121100 to .117501. Modeling opening timing and which endpoint needs to move reached .116227. Much of the gain concentrated in 2,686 currently blocked cases with a projected opening. With a full second of required lead the profile hit just 17 of the top 100.

Run berylbank16 and berylopen16 after Almandine, then berylnet16 and berylwindow16. Score with berylscore16, berylcompare16, berylcalls16 and berylprice16 before beryldeck16. Value uses the projected bank. Cue and view run independently. Development only, both reserves closed. Paired series intervals hold forecasts fixed, transfer panels overlap and exploratory comparisons omit search uncertainty.

## Citrine · Who makes contact from the friendly side?

On 13,905 Beryl development team pauses across 61 series, forecast the first unique observer, time, shot, damage to an opponent in that sample, survival and trade. No hidden enemy positions enter inputs. Chain models competing hazards over three time bins. Direct normalizes all paths together. Both use identical friendly inputs, three seeds and an auxiliary win loss. Ties share null. Paired intervals resample series with forecasts fixed.

- [First observer](development/citrinescore.csv) improved from Beryl ridge .440363 to .435526. Without anonymous reports Chain scored .448515. Moving them to another teammate gave .441896. Gains over ridge held by team and map. Matching shared sectors with hypothetical map points gave no clear improvement. For naming the observer who fires, damages a sampled opponent and survives, Chain scored .207144 against Direct .207255, inconclusive. Removing reports cost .002621 [.001892, .003330].
- [Clean first view](development/citrinewarning.csv) after a quiet second improved .115742 to .114948 by jointly predicting silence and the encounter instead of fitting clean outcomes alone. Only 104 of 2,023 first calls at 4% landed. Of those, 38 hit and survived.
- [Lateral reports](development/citrineview.csv) improved quarter-second turn Brier .39041 to .38330. Of 144 calls at 40%, 100 landed but 120 players were already turning that way. Hearing and intent are unknown.
- [Shared cover](development/citrinecue.csv) helped predict a response once the injured teammate was known, .30658 to .30482. Correct helper names fell from 418 to 414. [Friendly win](development/citrinevalue.csv) barely changed, .146201 to .146172. The stronger economy baseline reached .145194. No round breakthrough.

Run citrinebank16 before net, cone then pair, late, score, warning and deck. Cue, view and value are companion studies. Development only, reserves closed. Secondary tests exploratory and panels overlap.

## Dolomite · Cover after a kill

Development only. We pause 32 ticks after a gun kill when at least two teammates are alive and nobody on that side has an estimated opponent on screen. The friendly roster has stayed intact since the kill. We assume teammates share information. Smoke, flash, sight and anonymous sound estimates cannot establish perception or intent. Strict folds exclude teams, tournament and map. Intervals are paired 95% series bootstrap estimates across 61 series with predictions fixed. Comparisons beyond the specified primaries are exploratory. Both reserves remain closed.

**Round outcome.** Inferring three opponent buy levels from public weapon reveals, prior rounds and friendly information improved win Brier from .145194 to .144642 across 13,905 pauses in 1,801 rounds. Gain .000552 [.000093, .001030], teams .000712 and maps .000545. Opponent gear supplied training labels only. The first eligible pause per side improved .188681 to .187300 over 3,586 calls. Later gains were uncertain. Overall calibration error rose .01225 to .01365. Direct regression on the public extensions scored .145328. Adjusting ledger odds by the predicted mix of kill paths alone scored .145130, gain .000064 [−.000045, .000171]. Test against the stronger buy estimate next. These are predictions, with no evidence that choosing a different action would win.

**Next gun kill.** Predict the friendly participant, timing through 1, 2.5 and 5 seconds, kill direction and whether the killer survives, gets traded or dies another way within two seconds or to round end. Of 13,905 pauses, 7,263 had a unique event. Ties and absences share the null. Summed 91-state Brier fell from .718728 direct to .718066 conditional, gain .000663 [.000039, .001309]. Sharing direction and fate across times did better at .717612. Removing reports cost .011848, moving them to another listener .003689 and changing timing .003421. Removing reports cost .011337 and .011420 on team and map refits.

**Cover the teammate who fell.** On 6,487 pauses after a friendly death, follow the original killer's first subsequent gun kill or gun death through 3.5 seconds, ignoring intervening fights. There were 1,646 unique events. Project plausible lanes from the fallen teammate's heading eight ticks before death. Test sight lines against map geometry from each teammate now and after a quarter second of extrapolated motion. No actual enemy position enters. Joint Brier improved .420078 to .404119 over omitting the anchor, gain .015959 [.012359, .019461]. Relative position alone scored .407658. Added gain over position held on teams .002796 and maps .003386. Rotating probes cost .003817 and swapping teammates .006122. Added sound agreement over geometry remained uncertain.

**Refresh at injury.** On 2,882 first wounds, 213 teammates returned damage first, traded that shooter and survived. Updating friendly context at injury improved six-state Brier .136814 to .133566 [.001315, .005245 gain]. Models without reports improved .135794 to .132862. Wrong listeners and older sounds were competitive. Only two of the 100 top calls were correct with a second of warning.

Run dolomitebank16 and dolomiteanchor16 on the existing Citrine caches, dolomitenet16 and dolomitereply16 on CUDA, then dolomitescore16, dolomiteprice16, dolomitecalls16 and dolomitedeck16. For dolomitevalue16 first redirect its --feed output to /tmp/ch16-dolomite-feed.log. The cue and view studies run separately. Six aggregate tables are in development.

## Epidote · What survives the exchange?

Development only. Same 13,905 Dolomite pauses, overlapping clocks in 1,801 rounds across 61 series. Strict excludes teams, event and map. Paired 95% intervals resample series with forecasts fixed. Opposing equipment and health are training labels and evaluation targets only. Enumerate all three buy hypotheses at inference, weighted by public purchase estimates. No held buy label selects a path.

**Round prediction.** Starting with Inferred .144642, adjusting for the modeled next kill against the same network using the ledger improved Brier to .144524, gain .000118 [.000005, .000232]. Teams gained .000134, maps .000091 with the latter interval crossing zero. Direction alone gained .000089, fate .000030 and timing lost .000006. Winner-only reached .145441. Predicting cancellation or reversal by all deaths through two seconds after that kill improved joint Brier over direct .719913 to .718931 but gave uncertain win improvement.

**Exploratory combination.** Inferring wounded and well-equipped survivors gave .144415 with uncertainty crossing zero. The equipment counts carried most of this change. After inspecting pistol errors we kept the buy forecast on rounds 1 and 13, reaching .144239. Adding the tactical adjustment reached .144120, gain .000522 [.000155, .000885] versus Inferred. Teams gained .000508 and maps .000492. First pauses improved .187300 to .186606, later .129817 to .129356. Calibration error fell .01365 to .01178 but was lower still at .01047 before the tactical update. The intervals omit model selection. Both reserves stay closed.

**Which player?** Purchase conditioning barely moved next-kill joint Brier .718191 to .718096. Removing sound proxies cost .011393, swapping listeners .003373, pooling .002957 and older reports .003981. On 6,487 pauses after friendly losses, adding projected strafe and overlapping lanes to Fan gave .404826 versus .404337. Swapping the extra probes hardly mattered. On the separate 9,755 teammate death updates, changing sight lines improved first return damage .258582 to .256231, mostly from motion. Top names barely changed. At half a second minimum warning the nested participant forecast improved .462427 to .459764, largely by estimating occurrence. No perception or causal effect established.

Run epidotebank16 on Dolomite caches and its private feed, then reach, net, reply, margin, score, price, value, blend, gain, calls and deck with the epidote prefix. Cue and view are separate studies. See development tables for controls and uncertainty.

## Feldspar · Who takes the hit and who can answer?

On 13,905 development pauses, forecast first opposing gun damage within 2.5 seconds. Name the friendly participant, time bin, damage direction and two-second outcome including a personal finish, subsequent trade and survival. Keep no action, ties and early round ends. Of 5,756 unique pairs, 2,890 started with a friendly wound. In 532 cases a different teammate damaged the same shooter first in the response window. Of those helpers, 225 traded the shooter and 213 also lived. No held forecasts see actual wounds before they happen. The separate injury study updates after damage is observed.

Strict excludes teams, event and map. Intervals resample 61 series with predictions fixed. Related pauses overlap, alternative refits reuse data and exploratory comparisons have no selection correction. Both reserves remain closed.

- **First damage.** Conditional summed Brier .613063 versus direct .613278 was inconclusive. Four bins of friendly actions improved .613842 to .613063. Removing sound estimates cost .010057 and swapping listeners .003335. Among known exchanges the actor gain over no reports was .032771, with little gain for which side dealt the hit. Anonymous reports tell more about who is involved than who wins.
- **Early warning.** Predicting time to any gun activity before naming the participant improved half-second Brier .347289 to .344209, gain .003080 [.002019, .004113]. Team and map gains were .001507 and .001472. At one second the strict gain was .000894 but neither refit established a gain.
- **Support.** Modeling the wound before the response improved 151-state Brier .073826 to .073718. Substituting Chronology's wound probabilities while preserving the conditional response law reached .073345, gain .000481 [.000247, .000726] over direct. Teams gained .000522 and maps .000371. Trade-and-live helper Brier fell .030063 to .029888. Removing the additional lane probes or sound reports from the combined approach had uncertain effects. Predicting the name among known responses remains hard.
- **Updates after injury.** In a separate spectator analysis of 6,480 nonfatal injury clocks, a quarter second of friendly reactions sharpened estimates across 40 hypothetical bearing and distance cells. Integrating the distribution improved first-return Brier .277412 to .276081 [.000255, .002419 gain]. Correct names among 1,184 actual returns rose only 910 to 914. One-second warnings and round wins were uncertain.
- **Turns.** After a new lateral report and a stable prior heading, 107 of 1,052 turns or non-turns went toward the report and 34 away. Across 546 matched step comparisons the excess of toward over away increased by 4.40 percentage points [.37, 8.18]. Gun comparisons were flat. A stricter one-degree stability rule gave uncertain gains. Estimates cannot establish hearing, purpose or causal impact.
- **Round outcome.** Pricing damage .144187 or assistance .144184 failed to improve on Epidote Tactical .144120. Symmetric equipment pricing reached .143911. The exploratory Armored model reached .143764 without a pistol bypass, gain .000356 [−.000135, .000855]. Keep the previous reference for now.

Use Epidote caches, then feldsparbank16, pair, net, help, timer, score, warning, price, calls and deck under the same prefix. Cue, value and view are companion studies. The three CUDA scripts fit independent weights per fold. The seven development tables retain controls.

## Garnet · Responses to a wounded teammate

Fresh preplant firearm injury with the victim, attacker and a teammate alive. Predict at impact, then 16 and 32 ticks later while the round continues without a death. The three clocks have 10,230, 6,480 and 3,699 eligible episodes. Pool them for response training, evaluate separately. The main comparison is at +16, a quarter second after impact. These clocks differ from the earlier post-kill studies. Strict holds out both teams, event and map. Intervals resample 61 series with fixed forecasts. Repeated situations and alternate refits overlap. Both reserves stay closed.

**Who returns damage?** Name the first other teammate to damage the shooter in the next two seconds. Ties and absence share null. Marginalize over 40 hypothetical bearing and distance cells from the wounded teammate's pose. Train on location labels only on training wounds. Conditioning on cells alone gave .275991 against .276763 with auxiliary supervision alone, uncertain. Adding estimated screens and anonymous reports improved matched summed Brier .275681 to .265355, gain .010326 [.007855, .012748]. Team and map refits gained .009138 and .009650. Estimated visibility drove most of this. With screens alone Brier was .266773 and the incremental sound gain spanned zero. Swapping listeners cost .001803 [.000594, .002993]. Rotating sectors had little effect. Among 1,184 actual replies, sound improved conditional helper naming .308780 to .301961. Including survival, the combined model scored .232284 against .238796 without either cue.

**Winning the round.** For the same 6,480 clocks, integrate the two duelists' survival and a teammate finish over public buy estimates. Rescue improved binary Brier .166200 to .164909, gain .001292 [.000406, .002206]. Most gain came from survival. Extending the model to the net casualties of the other eight players reached .164635, better than Direct across refits but uncertain against Rescue. Calibration error rose from .01214 to .01651. The neural conditional tree reached .164880 and flat 18-state training .164521. Neural sensory inputs added no clear win improvement. These are predictive associations and do not price the effect of intervening.

**Mechanisms to check.** In 5,170 separate cue episodes, holding refreshed aim over subsequent replay paths aligned a possible report source within 20 degrees on a clear viewport 43 times, against 14 with frozen aim and 10 mirrored. None of 29 new alignments gave a clean second of warning. On injury episodes, hypothetical probes behind the victim improved escape Brier .103161 to .101349. Reversals were uncommon. Cover availability may explain the association. Demo estimates cannot establish intent or perception.

Reproduce on the local development archives and Dolomite's private feed. Run garnetbank16, sense, net, alert, score and calls. Run value, cost, fate and price before deck. All use the garnet prefix. Cue and view are independent studies. GPU fits use three seeds. Six aggregate tables are in development.

## Hematite · Who joins a fight after the first burst?

Use Garnet's 6,480 eligible preplant injuries at +16 ticks in 1,703 rounds from 61 development series. Assume teammates share friendly telemetry. Anonymous estimated gunfire and footsteps use recent event locations. Changes in possible views from impact through +8 and +16 use wall, smoke, scope and flash approximations. None establish perception. Strict folds exclude the event, both teams and map. Team and map refits overlap. Map alone can share series. Intervals resample series at fixed forecasts and omit search uncertainty. Both reserves stay closed.

**A different target changes which cues help.** For each living teammate predict first damage to the shooter, shot timing, finish, trade and survival through two seconds or earlier round end. Ties count as no unique reply. Of 1,184 replies, 536 came from helpers silent for the previous half second whose first subsequent discharge came at least half a second after pause and by their hit. All others are negatives for this fresh response. The model integrates hypothetical lanes. It learns from early replies too. Sum squared errors across names and the residual null class. Mask recently firing candidates for fresh calls.

- Training on all replies improved fresh Brier from .156359 to .151797 against training only for fresh replies, gain .004563 [.002697, .006493]. Gains persisted for teams (.002255) and maps (.002953).
- Adding sensory estimates helped any reply (.280006 to .272426) but hurt fresh replies (.150243 to .151797). For the 536 actual fresh responses, rotating personal sound and views across helpers hurt conditional name assignment by .017580 [.003537, .032386]. Selection on observed responses is diagnostic only.
- Exploratory recombination kept the no-sensory model's team probability and normalized the geometric mean of the two models' name probabilities. It reached .150144 versus .150243, a small gain .000099 [.000017, .000188]. Gains were .000099 and .000079 on team and map refits. Separate the chance someone joins from who joins.

**Deaths and round wins.** Incoming HP timing, changes in possible views and cover probes reduced two-second victim death Brier from .196583 to .192798 [.001901, .005710 gain] using the same padded architecture. Team and map gains were .002463 and .002923. The extra cover block alone added .001317 against timing and views. Probes use hypothetical lanes, body rays and projected motion with a waist clearance check. They cannot establish reachability. Win Brier moved only .164950 to .164708 with an interval spanning zero.

Teaching separate half-, one- and two-second clocks for both duelists expands 18 casualty states to 84. Integrating back over clocks and inferred opposing buys reached .164474 for wins versus .164582 collapsing all deaths to the first bin and .164681 assigning random death bins. Neither timing contrast was decisive. Victim death improved .191842 to .189720 against collapsed clocks. The comparison with random timing was uncertain.

**Conversion.** Nested training-only Trust reduced ten-bin calibration error .01651 to .01024 but worsened Beyond's win Brier .164635 to .164801. Exploratory Ratio corrects log odds using expected log survivor ratio over 18 scenarios. It reached .164111, gain .000524 [−.000141, .001216]. It beat a current-count correction by .000189 [.000049, .000331]. Rotating helper activity in the correction cost only .000019. Half the correction reached .164198, gain .000437 [.000093, .000794] and .000435 [.000122, .000771] excluding maps and their series together. The scenarios approximate deaths outside the duel by net sign. Balanced losses disappear. Test full survivor counts next. No result identifies the impact of a tactical intervention.

**Two independent questions.** Across 8,261 quiet opening pauses, estimated steps improved predicting contact with at least a second before gunfire, firearm damage or death by .000865 [.000382, .001385]. Gains for unsupported contact and winning were uncertain. In a separate spectator study using exact opposing poses, 419 of 4,681 exposed victims broke line before further damage. Nearby shelter improved .062504 to .060701. Direction added an uncertain .000225. Exploratory fine probes reached .059497. Teammate aim helped forecast a return before further injury (.044624 to .042580). Keep those opponent-dependent results out of advice.

Reproduce from local Garnet caches with hematitebank16, check, net, price, order, tempo, clock, score, separate, calls and deck in that order, all with the hematite prefix. Value, cue and view are separate. Three seeds per GPU configuration. Eight development tables accompany the scripts.

## Ilmenite · Does the likely helper need cover too?

Study a quarter second after a fresh gun injury, with no intervening deaths. All 6,480 pauses in 1,703 rounds and 61 development series remain in the main study. Outcomes stop after two seconds or earlier round end. Strict folds exclude both teams, event and map. Team and map refits overlap. Map alone can share series. Intervals resample series at fixed forecasts, excluding development search uncertainty. Neither reserve opened.

**Spectator model for ten players.** Use each live actor's movements, fire, damage, possible views through geometry, smoke and flash, estimated gun and step reports, and equipment. Each player receives separate summaries from nearby allies and from opponents weighted by mutual aim and possible sight. Predict fire, damage, survival and kills including retaliation against an enemy who killed a teammate earlier in the window. The observed shooter, enemy poses and health are privileged replay inputs. No measured perception or causal interpretation.

- Compared with equal weights within each group, strict mean live-player death Brier improved .073765 to .073314, gain .000451 [.000141, .000757]. Gains were .000578 for team and .000552 for map refits. Most evidence came from the original pair. On the other players the interval crossed zero. Trade Brier improved .015566 to .015231. Reassigning message sources within teams raised death Brier to .074767. Removing individual sound estimates had little effect.
- Integrating slot death probabilities under conditional independence gave a distribution over 36 possible surviving rosters by size. Joint count Brier fell .671067 to .666148. A training-only logistic price for each roster, using the same current material and ledger, yielded .158322 round-win Brier versus .161783 on material and ledger alone, gain .003461 [.001872, .005066]. The direct pooled logistic model scored .165322 and a neural win-only head without the full ledger .164476. Equal-weight messages reached .158499, an uncertain contrast. The strong result concerns predicting through casualties.
- A directed follow-up emphasized incoming aim and allies covering those threats. Count Brier improved further to .665275 [.000237, .001516 gain] but trade Brier worsened .000088 and win Brier .158203 was indistinguishable from mutual attention. Shared uncertainty between deaths remains unmodeled.

**Friendly evidence.** Assume teammates share their own telemetry. Allow anonymous estimates of possible views and sounds. Predict the first other teammate to damage the shooter. Pool impact, +16 and +32 for fitting, with separate risk sets. Fresh requires no discharge in the prior half second and the next recorded shot at least half a second away by the hit. Exclude already firing actors from fresh slots inside training. Sum squared errors over names and null.

The proposed clock-first model lost to naming the helper first and predicting the clock conditional on that name (.149720 versus .148295 fresh Brier). The latter beat Hematite Cover by .003501 [.001487, .005435] but had no clear edge over direct normalization of all paths. Rotating views and sound among helpers worsened ordinary reply Brier from .264868 to .271848. The fresh comparison was uncertain. Nested adjustment using three groups of training series reached .147884 fresh and .264100 ordinary, with only the ordinary gain clear against the unadjusted model.

Allowing multiple and balanced casualties improved friendly roster Brier .725362 to .723656, gain .001706 [.000851, .002659]. Round-win Brier barely changed from Ratio .164111 to .164093. Exploratory Conversion reached .163815 against Direct .166200, gain .002385 [.001455, .003362]. Its advantage over Ratio was uncertain, and ten-bin calibration error rose .0129 to .0157. Spectator results use richer observations and cannot be substituted here.

**Separate checks.** Across 5,749 injuries with at least two helpers, the fixed spectator crossfire comparison was inconclusive. In an exploratory subgroup with high alignment to the shooter, rescue or a surviving trade occurred in 3/42 when another opponent threatened the leading helper versus 169/367 otherwise. Removing recently injured helpers left 3/31 versus 146/312. Pressure on the assigned helper improved four-outcome Brier .283455 to .282366. Reassigning the threatening opponent while preserving the threatened helper mattered little. In 8,261 quiet opening pauses, estimated step bearings weighting plausible locations improved participant Brier by .000101 but gave no extra correct names on matched alerts.

Reproduce from Garnet and Hematite caches. Run ilmenitenet16, score, owner, rate, calls and deck. Separately run bank, ten, price, cross and test. Cue, view and value run independently. All have the ilmenite prefix. Three seeds per GPU configuration. Eight development aggregates accompany the scripts.

## Jasper · Who falls first changes the distribution of later losses

Study 6,480 pauses across 1,703 rounds from 61 development series at +16 ticks after a fresh gun wound. Require the round still active and no deaths through decision. Predict through two seconds or earlier round end. Strict excludes both teams, event and map. Team and map refits overlap, and map alone can share series. Intervals resample series at fixed forecasts and omit development search uncertainty. Validation and independent confirmation remain closed.

**Spectator sequence.** Predict the first casualty or none, then each other live player's risk conditional on that first slot. Integrate all branches within each seed. Ten ties break by slot. Follow-on deaths are conditionally independent within a branch. The graph uses the original shooter, both teams' equipment and movement, possible views, anonymous sound estimates and observed damage. Do not transfer privileged forecasts to players.

- Modeling linked deaths improved 36-state survivor count Brier from .662292 to .650196 against a product with exactly the same individual death probabilities. Gain .012095 [.009489, .014712], with .012622 on teams and .011943 on maps. Exact casualty-set log loss fell from 1.8429 to 1.7819 nats. Giving every first death the same follow-on risks scored .652954, and predicting the last loss first scored .656928. First-loss conditioning helped beyond just sharing the probability of no casualties.
- Rotating graph message sources worsened count Brier to .660086 and dropping history to .663176. Joint accounting improved equal positive losses and losses on both sides. Win Brier remained effectively unchanged at .158310 versus .158276 with the product. Replacing all risk estimates except the original pair with reduced-input estimates scored .158152. Doing the reverse scored .159810. Much of the win signal appears concentrated in the duel.
- A second model normalized over all 1,024 death subsets, masking impossible sets. Its pair interactions reached .650850 versus .650196 for Linked, with no clear difference. CPU enumeration checked probabilities and moments for 49 rows per fit.
- Providing physical lines and potential views separately improved first-death Brier to .498734 versus .508212 using the screen branch alone and .502589 using physical lines alone. Removing smoke and flash adjustments from the screen branch scored .503727. Count Brier reached .644202, an uncertain .001989 improvement over physical alone. Neither gain established a better round forecast. Rays, flash flags and sound ranges estimate opportunities, never actual perception.

**What remains after two seconds.** Learn remaining HP fractions and access to both sites among surviving players. Rank sites by T proximity at pause. Approximate routes use navigation distance with a geometric fallback and the last available sampled pose through the horizon, up to 16 ticks early. Fit logistic prices on actual training survivors. At inference average over all survivor sets using predicted conditional resources, holding current equipment attached to each survivor.

Strict win Brier reached .157800 versus .161414 for a direct neural correction over the same material ledger, gain .003614 [.001743, .005399]. The gain over the direct model remained positive on teams and uncertain on maps. A simpler model using counts and current site context scored .157839. Projecting resources has yet to show a reliable win gain over that control. Predicting survivor HP loss reduced squared error .026032 to .020049. Occupancy within 500 route units improved .045761 to .039094, but the continuous access estimate lost to persistence. These are associations, with no causal value assigned to actions.

**Friendly models.** With shared friendly telemetry and anonymous cues, the pressure study assessed 18,910 potential helpers on 5,749 injuries. The target was current spectator-estimated exposure to an opponent other than the initial shooter. Adding cues improved Brier from .017855 to .013897, gain .003958 [.003168, .004715]. Reassigning personal cues scored .017759. Coarse screen sectors reached .013070. Audio added little beyond sight. Rescue, trade, double loss or other improved .304663 to .297555, but transferring pressure labels added no clear gain. In a separate study, estimating survivor resources reached .163978 round-win Brier versus .163815 for Ilmenite Conversion. Individual helper death Brier improved .053859 to .050525 over uniform assignment.

Run jaspernet16 and price, pair and exact, bank and field and position, then gate and focus. Calls and deck use Linked and Space. All names have the jasper prefix. Cue, value and view are independent studies. Three seeds per GPU configuration. Eight development tables accompany the scripts.

## Kyanite · Who will still be close enough to contest the site?

At 6,480 pauses a quarter second after a gun wound, forecast each live player's survival and position two seconds later or at round end. These are repeated decisions in 1,703 rounds from 83 demos and 61 series. Strict development refits exclude both teams, event and map. Team and map checks reuse decisions. Intervals resample series with predictions fixed. Multiple exploratory comparisons, no validation or independent confirmation.

### Spectator route forecast

Rank sites by current T access. Predict changes from current route access and a smooth occupancy probability around 500 units. The last available pose can precede the deadline by up to 16 ticks. Coarse travel distances with straight-line fallback approximate access. Proximity alone cannot establish control. The model also learns contact, casualties, trades, survival and remaining HP. Average players within pauses first.

* Conditional on survival, favored-site access MSE fell from .005879 holding position to .005046, gain [.000722, .000948] across 45,003 survivor slots. This diagnostic conditions on a future event.
* Across all 52,094 live slots, survival **and** ending within 500 units scored .045607 Brier. Keeping position and using identical survival estimates scored .053592, gain [.006805, .009112]. Outside the injured player and shooter the comparison was .040787 vs .050881. Jasper scored .048003 overall and the matched absolute model .048603.
* Most of that gain comes from the distance baseline. Removing movement channels and closing speeds scored .045832, gain for motion .000225 [.000128, .000317]. Team and map gains were .000139 and .000248. Rotating speeds hurt .000086. A refit can undo a sign reversal. Removing sound or mismatching listeners barely changed this endpoint. The occupancy-only anchor reached .045195 but degraded continuous access to .013464. Try separate encoders before combining these forecasts.

### Plant, casualties and conversion

Inventory was available for 5,582 injuries. Preserve 898 missing cases explicitly. At test average four plant windows over the 36 two-second casualty outcomes from Jasper Both. Training uses realized counts for the conditional forecast. Among 6,464 pauses still preplant, eight-second plant Brier fell from .050912 without inventory to .047356, gain [.001886, .005306]. Rotated inventory scored .049391. Static inputs reached .046933. The result supports carrier context more strongly than motion.

Round Brier was .158162 vs .163140 for a direct neural estimate. Adding the plant clock to the same count pricing gained only .000058 [−.001129, .001203] and calibration error rose from .009115 to .014516. Jasper Space reached .157800. Refitting linked deaths with inventory scored .643887 vs .644202 summed count Brier, uncertain. The joint audit uses a common Jasper price table. Friendly urgency and site pressure scored .163730 vs .163815 for Conversion and .163729 for static. Keep the previous win benchmarks.

### Friendly response timing

At +16, anonymous screen sectors and movement scored .264435 summed Brier for naming the first helper to hit the shooter or none. The one-bit baseline reached .263760, mismatched teammates .268717 and muted audio .266428. At +32 on 3,699 still eligible pauses, sectors improved .243290 to .240519 [.000983, .004586] with smaller gains on team and map refits. The map interval crosses zero. Older views scored .245702. New, delayed shooters showed no gain (.129054 vs .128898). Different clocks have different risk sets. Test whether the benefit is concentrated in already active guns.

Repeat with the Jasper caches using kyanitebank, strip, score, calls and deck for friendly review. Use kyanitenet then route, bomb then plant and price, link then joint for spectator results. Cue, value and view are separate friendly probes. Each script ends in 16.py. GPU predictions matched twice across 107 configurations with three seeds each. All eight aggregate files matched on rerun.

## Labradorite · Half a second of new evidence

### Friendly updates on the same plays

Fix the 3,699 pauses still eligible 32 ticks after a wound. Refit on the same future targets using friendly information available at injury, at +16 or at +32. Keep the decision age and identical candidate roster. Disable later shot-history masks for all three fits. These results measure information value at +32. They cannot tell a player at impact which exchanges will remain eligible. Summed Brier includes the null for named replies. Strict development refits exclude teams, event and map. Intervals resample 61 series at fixed forecasts. Team and map checks reuse plays. No validation or independent confirmation.

| Two-second endpoint | Injury | +16 | +32 | Gain over injury and 95% interval |
|---|---:|---:|---:|---|
| Who returns damage first | .260430 | .248238 | .240384 | .020046 [.014936, .025630] |
| Named reply and survival | .223206 | .214286 | .209709 | .013498 [.009493, .017826] |
| Named trade and survival | .042331 | .040846 | .040681 | .001650 [.000753, .002551] |
| Side wins the round, auxiliary head | .185378 | .181881 | .181916 | .003462 [.000652, .006300] |

Freezing just the anonymous screen estimates at injury costs .009270 [.005156, .013515] on reply, compared with .006656 for friendly bodily state and history and .000363 [−.001836, .002662] for sound. The full reply gain remains .016757 on team and .014538 on map refits. The last quarter second still helps name the responder but adds no clear win or surviving-trade gain. The win head is a within-model check. The earlier +16 win benchmarks have a different risk set.

Kyanite's +32 sector gain occurs among helpers who already fired (.060407 to .058995) and quiet helpers (.188965 to .187616). It disappears for truly delayed shots. Explicit 8-tick personal shot, step and damage bins plus cue interactions reached .241700 against a padded .244968, but missed Kyanite's .240519. Avoid treating immediate forecasts as early warnings.

### A gun report predicts turn direction

Among 26,280 quiet helpers with no current estimated opponent screen, adding the side of a simulated gun sector improved three-way sharp-turn Brier from .298392 to .297811 [.000193, .000961 gain]. Test the first 25-degree excursion at +8, +16, +24 or +32. Across 3,382 apparent initial off-axis reports after silence and no sampled contact, 637 turned toward the reported side and 189 away. Of those turning toward it, 65 subsequently damaged the shooter and 29 made surviving trades. Across 1,256 wounds with helpers on opposing relative bearings, turn contrast MSE fell from .107399 to .103032. Wrong listeners and random reflections performed worse. Neither actual hearing nor an effect of turning on the round is identified.

### Spectator site and casualty forecasts

Use the previous 6,480 +16 decisions and 52,094 live player slots. Separating occupancy from continuous access reduced Brier for surviving near the favored site from .045607 to .044820, gain [.000319, .001251]. Outside the original duel .040787 became .039917. The separate tower did best without manually projecting half a second of closing speed (.044580). Movement still enters the learned features. Continuous survivor access MSE slipped from .005046 to .005090.

Condition site presence, live avengers and original carrier survival on two-second casualty counts. Average over all 36 Jasper Both count branches. The primary site uses four outcomes for T and CT presence within 500 route units. Integrate that distribution exactly and plug expected secondary log odds into the win calculation. Conditional site Brier .328351 beat a geometric prior .337876 and unconditioned .331962. The unconditioned model did better for the original carrier. Round Brier .158165 beat the neural direct head .163140 but barely changed identical count pricing .158221 [−.000301, .000381 gain]. Jasper Space remains .157800.

With Kyanite caches run labradoritenet then route, control then price, bank before burst and score, freeze and update, calls then deck. Cue, view and value are independent probes. All scripts use the labradorite prefix and 16.py ending. Two runs matched for 111 three-seed GPU configurations and eight aggregate tables.

## Malachite · What does a quiet helper do next?

### At impact

Forecast 26,280 helper opportunities with no recent shot, HP damage or current estimated enemy screen. Use friendly state, anonymous step and gun sectors and possible screens through the wound. Treat the original shooter's later position solely as part of the outcome. Fit 84 paths for the first sharp turn by +32, possible centered view at +40 to +64 and firing by +64, then first damage timing and surviving trade status. Firing and early hits can precede the turn. Only 69 cases had all three in strict order, a sharp turn, a later center sample, then first damage after one second. Round end and death remain in the sample.

Strict development excludes both teams, event and map. Report summed multiclass Brier or binary Brier, paired 95% intervals over 61 series with forecasts fixed. Team and map refits overlap. These comparisons are exploratory. Both reserves stayed closed.

* Reflecting relative yaw, lateral movement and estimated cue sides and sharing weights across left and right improved turn Brier from .291747 to .287188 [.003618, .005505 gain]. The 84-path score fell from .407141 to .402708. Independent stages with the same symmetry scored .404745. They predicted first damage slightly better (.037495 vs .037710). The chain failed to improve side win over the direct outcome model (.195279 vs .194400).
* At 3,382 apparent first contacts, direction improved sampled turn Brier from .317082 to .314743, uncertain [−.000308, .005106]. Wrong listeners scored .317684 and random reflection .318063. A separate 64 Hz turn test improved .333273 to .330582 [.000703, .004705] controlling the wounded teammate's angle. Among 606 opposing bearings, 126 turned toward the estimated gun side and 26 toward the teammate.
* The planned acceleration test at ticks 13–24 compared with 1–12 gained .025 degrees per tick [−.048, .099]. An unrestricted timing search picked tick one. Restricting it to later intervals picked tick 23. Estimated sound direction predicts some turning. These times cannot establish when a player heard or reacted to a sound.

### At half a second

Refit on the same 3,699 pauses that remain eligible after half a second. Score the following two seconds. Spectator inputs include both teams. Do not use these results for player prompts.

| Ten-player forecast | Impact state | Updated | Gain |
|---|---:|---:|---:|
| Remaining roster sizes | .678844 | .604467 | .074376 [.062806, .086120] |
| Death in original pair | .175789 | .145175 | .030614 [.025326, .035754] |
| Death outside the pair | .039831 | .037282 | .002549 [.001626, .003525] |
| Win including updated ledger | .162495 | .160769 | .001726 [−.000044, .003446] |

Updating only the pair's marginal risks gave .616871 roster Brier versus .610564 for all players under independence. Linking deaths improved another .006096. Freezing all enemy geometry cost .032033, but freezing estimated sight alone alongside current wall and aim features had no clear cost. With the same current ledger the win gain from updated counts was .000810 [−.000853, .002423]. The +16 benchmark covers different cases.

The friendly model reached .166031 win Brier vs .167134 frozen, uncertain. Updating only friendly health, armor and gear improved .000890 [.000346, .001460]. Adding simulated audio to sight improved friendly roster Brier .003792 [.001324, .006265]. Helper reassignment was inconclusive. Timing, smoke and flashes are estimates.

Run malachitebank then net and price for spectator results. Run react then chain and score, mirror and orient, calls and deck for friendly review. Cue, view and value are standalone. All names use the malachite prefix and 16.py suffix. Two runs matched across 70 three-seed GPU configurations and seven development tables.

## Nephrite · Which way will a helper turn?

### Separate starting a turn from choosing its direction

Use Malachite's 26,280 quiet helper opportunities at the wound. Train a symmetric model for sharp-turn incidence and conditional outcomes without the latest gun direction. Fit a separate directional model on turns only, then integrate both choices and no turn at inference. The primary comparison keeps incidence fixed. Strict development excludes both teams, event and map. Series bootstrap intervals hold forecasts fixed. Transfer checks reuse cases. Both reserves remain closed.

* On 3,382 apparent first off-axis reports after silence, turn Brier fell from .318509 to .315205, gain .003304 [.001711, .005070]. Wrong listener .318016, earlier .318412, random reflection .318678. Team and map gains over unsigned were .003607 and .002986. Over all helpers the gain was .000600. Malachite Mirror still led overall at .287188 vs .288561. The experiment isolates directional information without improving the best turn model.
* Using exact ticks, forecast signed change in yaw rate from ticks 1–16 to 17–38. Adding the gun sector to the momentum model reduced MSE from 2.73309 to 2.67208 [.03239, .09055 gain]. Sign differences improved in 525 matched wounds with opposite helper bearings. Absolute magnitude remained inconclusive. Immediate damage and trade Brier did not improve.
* At +38, consider 3,216 living helpers still silent with no estimated opponent screen through +32. Adding alignment with the earlier report to present turn history and wounded ally orientation reduced subsequent damage Brier .028464 to .027560 [.000257, .001622 gain]. Team and map refits agreed. This exploratory result uses a later risk set. It does not demonstrate actual hearing or establish that moving toward the cue wins rounds.

### How much is surviving equipment worth?

Use 3,699 +32 decisions from 1,436 rounds in 83 demos and 61 series. For the spectator model, parse exact personal inventories both at the wound and at +32 and verify HP against the existing ten-slot cache. Forecast first death, subsequent losses and HP attrition conditional on surviving. Integrate all 1,024 casualty subsets, checking their count and player marginals. Equipment is what each survivor held at the pause. Pickup and ammunition changes are outside the model.

Adding coordinated aim, reciprocal attention and spread to the graph scored .606206 roster Brier against .605018 with those inputs zeroed. Exact inventory scored .603811 against .604610 without inventory, uncertain. Reassigning loadouts scored .606209. Win Brier with the original count prices reached .160664 vs Malachite .160769. Pricing exact survivors reached .161335 vs .160815 with the same present assets and counts only. The direct neural estimate scored .174899. Retain the earlier count benchmark.

The friendly primary combining equipment, HP, trades and survival scored .165900 vs .166031, gain .000132 [−.000144, .000415]. An exploratory alternative scaled opposing purchase-class terms in conversion by half the square root of the smaller living count. Win Brier reached .165707, gain .000324 [.000133, .000522]. Gains survived centered purchase indicators and team and map refits. The largest changes involved sides down to two or fewer. Recheck the rule at different development clocks before promotion.

Run nephritenet then aim, kit then gear and price for spectator studies. Turn, score, calls and deck use the Malachite helper cache. Cue, value and view are separate probes. Scripts carry the nephrite prefix and 16.py suffix. Two runs matched across 75 GPU configurations with three seeds each and seven small aggregate tables.

## Onyx · When does the turn become useful?

### Check every tick before forecasting a reply

Reconstruct 1,676 development wounds with 3,382 quiet helpers and an apparent first off-axis gun report. Keep the 3,194 helpers still alive and silent at +38 ticks with no estimated opposing screen on any tick since the wound. This removes 22 cases and three hits from the eight-tick sampling scheme. All deadlines remain relative to the wound at 64 Hz. Strict refits exclude event, teams and map. Paired 95% intervals resample 61 series holding forecasts fixed. The team and map refits reuse cases. Both reserves remain closed.

* By +128, 99 helpers damaged the shooter and 43 traded and survived. Adding aim alignment to gun direction, relative movement, facing the wounded player and current posture reduced damage Brier from .027752 to .026922, gain .000829 [.000301, .001421]. Team and map gains were .000817 and .000919. Trade Brier moved from .012636 to .012526 [.000004, .000226 gain]. These outcomes are rare and the latter comparison is exploratory.
* Substituting a teammate's report scored .027870 and stopping aim alignment at +16 scored .027594. Random reflection on half the cases was inconclusive. Movement along the report contributed only .000003 beyond aim. Adding aim alignment to privileged shooter geometry yielded .000154 [−.000035, .000356]. The cue may locate imminent contact. Actual hearing and the effect of deliberately turning remain unknown.
* Among helpers within 5° of initial yaw through +16, 24/133 who subsequently closed the gap by at least 25° and ended within 25° hit the shooter. Only 4/146 who rotated at least 25° and finished farther away hit. Surviving trades numbered 14 and one. These are descriptive groups. They can differ in who has an opportunity to fight.

### Is it worth predicting an entire sequence?

Reuse the original 3,216 sampled opportunities for a separate comparison. Forecast possible view by +64, time of first fire and damage with survival and trades through +128. Integrate 84 outcomes. A screen can follow a shot. Only 31 cases had a screen followed by a first shot after +64 and just 15 also had a later hit.

Adding the gun alignment history to the network improved hit Brier from .033959 to .030733. The independent heads scored .030479 and direct damage training .031879. Neither comparison establishes a benefit from chaining. A regularized five-outcome model on identical features reached .028054 and improved firing Brier from .095576 to .082800. Integrating its response prices scored .210336 for winning vs direct .210274, gain −.000062 [−.000147, .000026]. Freezing the cue alignment at +16 actually scored better on wins at .209551. A better forecast of the next shot does not establish a better forecast of the round.

### All ten players and the economy

In 3,699 spectator decisions at +32, cross each possible shot with equipped gun readiness, target HP, reciprocal aim and supporting lines. Linked count Brier was .603768 vs .603457 with the new features zeroed. With common count prices, win Brier reached .160357 vs .160451 padded, gain .000094 [−.000345, .000511]. Pricing surviving assets scored .161019. The direct neural win head scored .174244. Retain the previous benchmark.

In the friendly model, the fixed Nephrite purchase scaling rule improved win Brier at injury from .165765 to .165588 across 10,230 clocks and at +16 from .163292 to .163130 across 6,480 clocks. Omitting every round represented in the +32 study left 347 and 267 rounds with gains of .000034 and −.000035. Both intervals span zero. Transfer across clocks is sensitive to repeated fights.

Run onyxbank then gear, score, aim, calls and deck from the Malachite caches. For spectator pricing run net then price with Nephrite inventory. Cue, value and view are separate studies. Names use the onyx prefix and 16.py suffix. Two runs matched across 54 three-seed GPU configurations and seven development tables.

## Peridot · Which teammate answers and how much is that worth?

### Forecasting later losses from a two-second position

Keep the strong friendly purchase and joint casualty forecasts. For each possible surviving roster size, estimate the chance of no further death, the win rate if play stops and which side loses the next player otherwise. Work backwards through possible roster counts. Use observed continuations only to train on the allowed folds. The approximation freezes other information as the fight progresses. Strict development excludes teams, event and map. Paired 95% intervals resample series with held estimates fixed. Neither reserve was opened.

* Across 10,230 injury clocks, the primary equal mix of the existing price and this recursive estimate moved win Brier from .165588 to .165336. The gain interval [−.000206, .000721] spans zero.
* An exploratory variant retained the full initial forecast but restricted the continuation context to side, clock, counts, mean HP and gear. Its equal mix with Class reached **.164756**, gain .000831 [.000187, .001473]. Equal numbers improved from .226073 to .224257, while a side down to two or fewer showed no improvement.
* The restricted mix improved numerically in all twelve overlapping clock and transfer checks. At +16 it scored .162614 vs .163130 and at +32 .164769 vs .165707. At injury, removing all rounds present at +32 left 347 rounds with gain .000390 [−.000973, .001742]. The simpler context alone reached .164895. Isolate the value of the recursion before adopting it.

### Five friendly slots at +38

Start from 1,676 Onyx wounds with an initial quiet helper and keep 1,660 with both teams still alive. Using only friendly histories, anonymous sound and screen estimates and public context, forecast 48 outcomes per live player through +128. These combine shot timing, damage including repeat hits, and survival or trade. A player can fire at someone else. Use all 6,465 live slots for training and evaluate the 3,194 quiet helpers separately. The wounded teammate contributes context and has their own forecast.

* The conditional network improved joint Brier from .293134 to .292500 vs a single softmax. Team and map refits agreed. Damage to the shooter was nearly unchanged. The team win head scored .179221 vs .179211 direct. Removing teammate messages worsened it to .182340. These clocks cannot be compared directly with the broader injury set.
* On 99 quiet hits, the network scored .026263 vs .027369 with another player's cues and .027253 with aim alignment stopped at +16. Onyx scored .026922 on the exact same records. Extending training from 84 to 128 steps reached .025784, gain over Onyx .001138 [.000290, .002037]. At 128 steps the strict wrong-player and gun removal contrasts were uncertain. Footsteps did not reliably help. This is a development follow-up.
* In 399 injuries with both aligned and unaligned quiet helpers, the respective hit rates averaged 9.65% and 1.04%. Only four of 997 multi-helper injuries had two responders who damaged the shooter. Forecasting a response and then assigning it to a helper reached .026069. Distance accounted for much of the assignment improvement. Neither perception nor deliberate cooperation is established.

### Ten-player spectator forecasts

On 3,699 +32 decisions, randomly masking normalized inputs during training reduced linked survivor count Brier from .603811 to .600787. Replacing eight-tick event bins with totals and retaining maxima for sight and wall features reached .598519. A further reduction of redundant history reached .595752, gain .008059 [.003646, .012988] over the dense unmasked model. The gain fell to .002135 on team refits and .000083 on maps. Win Brier was .159995 vs Onyx .160357, uncertain overall and worse on thin rosters. Keep these inputs out of player advice.

Run peridotnet then price, lean then grade for spectator studies. Run bank then gear, score, check, plus, split, calls and deck for the five-slot models. Cue, value and view are separate studies. All names use the peridot prefix and 16.py suffix. Two runs matched across 115 three-seed configurations and nine development tables.

## Rhenite · Can earlier fights teach the model to predict later replies?

### Learn from larger risk sets

Pool 10,230 injury decisions, 6,480 quarter-second decisions and 3,699 half-second decisions. Give each its own two-second outcome window. Test on the same 3,699 later decisions throughout. Strict development excludes teams, event and map across all clocks. Paired 95% intervals resample series with held fits fixed. Clocks and transfer refits overlap. Both reserves remain closed.

* In the ten-player spectator model, pooling reduced survivor count Brier from .599140 to .592114, gain .007026 [.002986, .010787]. The original pair's death Brier improved .002341, compared with .000223 for other live players. Team and map gains on counts were .002492 and .002332 with intervals crossing zero. Using common count prices, win Brier went from .160283 to .160393.
* Removing possible screens cost .005562 in strict count Brier, removing movement .001776 and removing sound .002014. Rotating sound among teammates cost just .000094, inconclusive. Anonymous activity may indicate that a fight is happening without locating the listener who reacts.

### Five-player forecasts at +38 ticks

Give each possible surviving trade a single teammate or no trade. Add separate heads for first quiet damage and for the finish. Extend training with 10,085 half-second pauses allowing earlier casualties, using eight-tick sampled sight and previous sampled positions for sound. Test on the original 1,660 exact windows. Only exact windows supervise first quiet damage.

* Training across both sets reduced the team win head from .178191 to .171779 [.002503, .010442 gain]. A material baseline trained across both reached .170505. An equal mix scored .169693 but the gain over material was uncertain and reversed on maps. Extra training data explain more than the choice of trade model.
* Across 6,465 live players, predicted surviving trades rose from 89 to 97 versus 101 observed. Brier moved from .013843 to .013775, uncertain. Among 3,194 quiet helpers, hit Brier was .025446 vs .026912 with the wrong listener, .026765 with stale alignment and .026702 without signed direction. The matched smaller fit scored .025200.

### Which continuation needs recursion?

Quartz Mix compares recursion against predicting the final result directly on the same training paths. The primary injury comparison favored recursion by .000751 [−.000185, .001718]. An exploratory blend uses recursion when both projected rosters retain at least three players and direct pricing otherwise. Average this with Class. Strict win Brier improved from .165588 to .164579 at injury, .163130 to .162341 at +16 and .165707 to .164345 at +32. The last gain was .001362 [.000464, .002256]. Completely disjoint round checks remain uncertain.

Run rhenitebank, net and price for spectators. Use gear and score with Peridot, then wide, plus, split, base, calls and deck. Scripts share the rhenite prefix and 16.py suffix. Quartz Mix, Cue and View are separate. Two runs matched across 90 three-seed GPU configurations and eight tables.

## Selenite · Which losses put the objective at risk?

### Site access transfers across two spectator tasks

On 3,419 one-player leads a quarter-second after a kill, predict whether the lead side wins. Control for roster, equipment, health, readiness, recent activity, round and plant time and defuse state. Sort the two bombsites by T pressure and measure how close both teams are along navigation routes. Adding this access lowered strict win Brier from .177781 to .175399. A further model weights projected unanswered losses by each player's access relative to teammates, using the planter position after plant. This scored .174662. Combined gain .003120 [.001100, .005140], or .002435 [.000510, .004426] with one vote per round. Gains over the clock baseline reached .003212 on teams and .003657 on maps.

Most evidence favors the site context. The extra gain over access alone was .000738 [−.000222, .001653]. Rotating the spatial weights within each side hurt by .000475 but the equal-round interval crossed zero. The primary attempt to predict an unanswered equalizer improved .001015 over pooled coverage but only .000196 [−.000683, .001062] over the wrong rival.

Transfer to the same 3,699 injury pauses as Rhenite. At +32 ticks, keep the predicted two-second count distribution fixed. Adding access to the conversion model cut strict win Brier from .160170 to .158837, gain .001333 [.000069, .002745]. Gains reached .001844 on teams, .001372 on maps and .001079 [−.000331, .002625] when also excluding series on the held map. Straight distance achieved .159129. Weighting each player's excess death risk by access to the T-heavy site worsened all four fits. Route superiority and the individual weights remain open.

### How much do the other eight contribute?

Train a linked ten-player model across three wound clocks with an extra loss on each player's marginal death probability. Strict count Brier moved from .592114 to .591737, uncertain. Win Brier using a common price moved from .160393 to .160170 [.000059, .000396 gain] against .166346 on a direct network and .164172 using only material and phase. The small change versus Rhenite was uncertain in transfer. Removing sound cost .002127 on counts, assigning another listener's sound cost .000081 and misassigning estimated views cost .002935. These controls did not establish a win benefit.

Replace material-only death estimates with the new forecasts for the wounded player, shooter, other allies and other opponents. Average the score change across all 24 orders. Under independent deaths the strict count gain was .115497. The original pair accounted for .081935, helpers .019225 and other opponents .014337. Restoring dependence added .010061. The other eight contributed .033562 [.029652, .037573] on counts but only .000573 [−.000613, .001820] on wins. This allocates differences between models with different training data and capacity. It cannot value a player's decision.

### Friendly forecasts and anonymous cues

* Price 15 training outcomes combining signed changes in player advantage with no helper hit, hit without surviving, surviving late or early hit, or surviving trade. Integrate forecast probabilities at test time. On 10,085 broad +32 windows, strict win Brier improved from .156385 material to .156016, while direct residual training reached .155723. On 1,660 exact +38 windows the three scores were .170505, .170011 and .169446. No reliable advantage over direct training. Retain the actor forecasts separately for review.
* Pooling friendly context reduced surviving trade Brier from .013910 to .013759 on 6,465 live slots. For 3,194 quiet helpers the damage score was .025289 vs .026774 with another listener, .026566 with stale alignment, .026691 without gunfire and .025232 without steps. The wrong-listener penalty persisted on team, map and map plus series refits.
* Separately read the silencer field from 83 development demos. Across 4,980 quiet opportunities a suppressor-specific response worsened strict turn Brier from .329178 to .329405. A distance-weighted signed bearing beat dropping direction by .001987 [.001020, .003008] but tied the existing 2,000-unit rule. These are spectator estimates of responses to emissions. Actual perception remains unknown.
* A forecast of both sides retaining at least three improved from .09637 to .08353 against training frequencies at injury. Yet using those simple frequencies to mix continuation prices achieved .164565 win Brier vs .164579 using the projected gate. At +32 the scores were .164303 vs .164345. Keep the frequency control.

All results are exploratory development comparisons. Strict excludes both teams, event and map. Overlapping refits and landmarks reuse data. Pointwise 95% intervals resample series with predictions fixed. Both reserves remain closed.

Reproduce using the selenite prefix and 16.py suffix. Run gear, score, calls and deck on Rhenite wide, path then convert for the fifteen states, net then price, roles and site for spectators. View and value are separate. For cue supply a fresh temporary directory and extract in serial ranges with --extract 0 28, 28 56 and 56 83 before running without the flag. Two runs matched for 96 three-seed GPU configurations and nine aggregate tables.

## Tourmalinite · Who can reinforce in time?

### Predict the move separately from the round

On 3,699 development injury windows, fix the site with greater current T access at the half-second pause. Forecast which living players outside the original duel and beyond 850 route units will be alive within range 1.5 seconds later. A round ending earlier counts as a miss. Among 17,213 candidates a dedicated logistic model reduced strict entry Brier from .041063 for the general network to .028795. Current distance, equipment, contact and phase alone gave .030861. Adding individual approach speed gained .002066 [.001512, .002591] and beat swapping speed among live teammates by .002009. The gain over static access remained .002224 excluding both held maps and their series. This specialist has a narrower training population and a different model.

The spectator network estimates individual access, action and casualty probabilities across three injury clocks. Using predicted team totals for approach, withdrawal and presence in the round conversion lowered win Brier from .158668 to .158460, gain .000208 [−.000077, .000488]. A direct residual model scored .159916. A separate differentiable conversion of signed actor forecasts scored .159128. No clear advantage from pricing movement.

### Which teammates and opponents matter?

Keep each player's features fixed. Removing messages between players worsened strict count Brier from .591920 to .610869. Uniform averaging recovered much of this at .597466. Weighting by ally distance and opposing threat gained .005546 [.003363, .007892] over uniform, and .002570 over freezing the graph a quarter-second earlier. Surviving trade Brier improved from .009235 to .009114 versus uniform. Round-win gain versus uniform was uncertain.

Across 26,280 quiet helpers, combining estimated anonymous gun bearings with those of teammates lowered two-second return damage Brier from .037609 to .037359 [.000140, .000363 gain]. On 8,364 multi-helper wounds, pooling identified 329 surviving traders vs 308. Of 653 changed choices, 23 became correct and two became wrong. Instant sharing is an optimistic assumption. Demos cannot establish what was heard or communicated.

Separately, using the CT routes to the nearer C4 site instead of the other site improved clean plant Brier by .00272 on 3,017 one-player leads. Projecting motion failed to improve that task. Friendly inventory and access added to casualty pricing reached .163947 at +32, with uncertain gains over the frequency control.

Exploratory development only, reserves closed. Strict excludes teams, event and map. Refits overlap. Pointwise 95% intervals resample series with fits fixed. Use the tourmalinite prefix and 16.py suffix. Run bank, net, price, bridge and score, edge and edgescore, then entry, calls and deck. Bridge and edge predictions use temporary shared memory on Linux. Cue, view and value run separately. Two runs matched for 98 three-seed configurations and eight tables.

## Zirconolite · Sharing a report and updating the response

### Does it improve round forecasts?

At 10,230 injuries, add anonymous firearm bearings and friendly aim to a model of the original pair's next two seconds. Integrate over possible purchases, deaths and continuations. Strict round-win Brier went from .164331 to .164098, gain .000234 [.000113, .000360]. The three transfer gains were .000221 on teams, .000220 on maps and .000228 excluding series from the held map as well. At +16 ticks the gain was .000192 and at +32 it was .000070 [−.000012, .000153]. The first injury per side and round was inconclusive.

Most improvement came before identifying which helper had the right bearing. The recipient's report alone reached .164167. Swapping the helper assignments gave .164125, only .000027 worse than shared [−.000007, .000064]. Direction helped predict whether the shooter would die. Actual listener attribution remains open.

A separate ten-player spectator graph already has both sides' positions and estimated views. Adding inferred bearings to both sides failed to improve the +32 win forecast with projected site pressure, .158682 vs .158460. Keep these scores separate from the friendly impact forecast. The populations, clocks and available information differ.

### Who can respond to the wound?

Use 160 possible locations on the wounded player's eye plane. Weight them by geometry and simulated reports from friendly listeners. Estimate each helper's alignment and wall access at the pause. For the 3,194 quiet helpers at +38 ticks, strict return damage Brier was .025305 using the personal report at injury and .024642 with shared reports, gain .000663 [.000270, .001044]. The gain remained positive under team, map and map plus series refits. A 90° rotation of other reports gave .025439.

* Updating every eight ticks reached .024362 vs .025224 when keeping only personal bearings in the location estimate. Both retain friendly activity and pose histories. Sharing just at injury and then using personal updates scored .024551. The extra benefit from sharing later reports was uncertain on maps.
* Using pooled updates in two longer bins scored .024432. For 8,840 broad +32 wounds with at least two live helpers, this model named 417 surviving traders vs 405 with personal evidence at injury. Of 609 changed calls, 18 improved and six worsened. On the first eligible wound per round the difference was 74 vs 69. The smaller exact sample gave 85 vs 82, inconclusive.
* Separating early and late first shots in a ridge model scored .024764 for quiet damage vs .024904 direct. A single conditional branch for any shot did slightly better at .024595. More timing detail did not consistently help conversion.

### Reports take time

A separate impact study delayed remote reports by 250 ms. The ranking advantage nearly disappeared, 310 surviving traders vs 309 from reporter counts across 8,364 choices. Keeping the latest nonempty report in a 375 ms buffer increased coverage from 4,389 to 6,522 of 26,280 helpers. Strict return damage Brier improved from .037520 to .037428. The model still assumes an instantaneous injury notification and friendly telemetry. Demo emissions cannot establish perception, communication or causal effects.

Exploratory development only. Strict excludes teams, event and map. Repeated windows and refits overlap. Pointwise 95% intervals resample series with fits fixed. Both reserves remain closed.

Use the zirconolite prefix and 16.py suffix. Run bank, gear and joint before score, rank, calls and deck. Run track, time and timing for individual bins, chain and fire for the conditional models, ten, net and price for spectators. Cue, value and view run separately. Large temporary caches use /dev/shm on Linux. Two runs matched for 96 three-seed GPU configurations and nine tables.

## Axinite · Who will damage whom?

At 3,699 preplant pauses half a second after a wound, predict each ordered pair of living opponents over the next two seconds or until round end. Train across three pause ages, with all ages of a game on the same side of each split. Preserve the ten-player graph, site forecasts and joint casualty model. Average squared errors over pairs within each pause before averaging pauses. The flat comparison learns sender and recipient tendencies separately. Both models have access to spectator information.

| Strict development outcome | Flat | Directed | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Gun damage | .038989 | .036322 | .002667 [.002251, .003086] |
| Gun kill with survival | .023425 | .022606 | .000818 [.000626, .001004] |
| Surviving trade | .002689 | .002685 | .000004 [−.000002, .000011] |
| Injured side wins via projected counts | .158871 | .158831 | .000040 [−.000045, .000127] |

A surviving trade in this table kills an opponent who already killed a teammate after the pause. Assignment improved most on damage. The model still improved from .020568 to .019530 after excluding the original two players and every pair that exchanged gun damage in the previous half second. Full damage gains held in the three transfer refits, including +.002684 when excluding entire series on the test map. The injured side's win estimate beat a direct material and site model at .162446 but disabling pair supervision scored .158761. No established benefit to round prediction from adding this task.

* Assigning the next live opponent's features scored .039219. Using a current snapshot beat using the same pair geometry 250 ms earlier, .036531 vs .037329. Combining times helped again. Replacing some history with reciprocal aim, sight and damage reached .036173, a strict-only lead worth retesting.
* Dropping pair features for prior damage or removing movement inputs hurt. Removing estimated sound from player inputs scored .036316. The gain from including smoke and flash adjustments in pair geometry was uncertain against wall and scope estimates.
* On 3,185 separate postplant pauses, projecting both teams' possible sight lines reduced summed six-class Brier for the first CT firearm casualty going untraded from .265874 to .253555. Gain .012319 [.007432, .017092]. Predict one of five CTs or none within five seconds, allowing two seconds to trade. Cycling rival assignments scored .253387. This supports projected exposure but leaves coordinated coverage of a particular opponent unresolved.

### What can a teammate infer?

At +38 ticks, keep personal reports current and delay remote gun bins 250 ms. Restrict shared player embeddings to the first 30 status, pose and wound features. Independent action heads avoid mixing private histories through the team summary. Immediate friendly telemetry remains optimistic. Among 3,194 quiet helpers, 99 hit the original shooter by +128. Strict Brier fell from .025355 with personal bearings to .024590 with sharing, gain .000765 [.000406, .001127]. Instant sharing scored .024519. In 8,840 broader +32 choices between helpers, delayed reports picked 419 surviving traders vs 410 personal. First opportunity per round gave 74 vs 72, inconclusive.

A separate win model using delayed bearings failed to clearly beat report counts at impact. At +16 ticks it improved shooter death Brier from .176889 to .176339 and win Brier from .161899 to .161837. Win gains were uncertain on first opportunities. A separate anonymous step model improved displacement estimates but failed the main return damage comparison. An exploratory 600-unit step radius gave .037288 vs .037428 for buffered guns while worsening incoming damage. Test range and masking independently.

These are simulated cues. Hearing, communication and causal impact remain unknown. Strict excludes teams, event and map. Intervals resample 61 development series with forecasts fixed. Searches and repeated windows overlap. Both reserves stayed closed.

Use the axinite prefix and 16.py suffix. Run bank and gear before score, rank, calls and deck. Use pair, net and time before price and timing. Value, view and cue run separately. Temporary predictions use /dev/shm. Repeats matched for 76 three-seed GPU configurations and eight aggregate tables.

## Anorthite · From the first gun kill to a reply

The largest individual gain came from projecting possible exposure. Across 24,495 live player decisions at 4,586 postplant pauses, five-second gun death Brier improved from .061364 with current geometry and movement to .057750. Gain .003613 [.002849, .004364]. Moving the projected features to a teammate scored .060882. The benefit transferred across teams and maps. The model projects movement to nearby positions while holding aim, smoke and flash fixed. These are spectator estimates. Integrating time, side and identity of the next casualty into the CT win model gave .082730 vs .082833 direct, inconclusive.

### Reading both sides of an engagement

On 3,699 preplant pauses at +32 ticks after injury, forecast all ordered opposing pairs for two seconds or to round end. Keep the same per-player and team graph. Supply the opponent's aim, estimated view and incoming damage for this particular pair. Damage Brier averaged over pairs within each pause improved from .036307 to .036173, gain .000134 [.000072, .000199]. The strict Axinite reciprocal and control predictions reproduced exactly. Reassigning the reciprocal features to another opponent gave .036324, switching friendly recipients .036302 and using older geometry .036230. Aim alone gave .036157. The gain over the matched control held on all transfer refits. The win gain of .000025 shrank to .000003 when excluding series on the held map.

* Training the first victim and killer assignment improved 61-outcome summed Brier from .579887 to .575075 [.002149, .007460 gain] over normalizing the mirror model's gun kill forecasts. This includes a fallback per victim for other deaths and one outcome for no casualty. A simpler assignment model scored .574742. Coupling first loss and follow-up risks did not improve the primary strict count comparison, .591330 vs .590863.
* Allocate projected first killer losses among potential responders. Of 247 realized gun trades, weighting by each teammate's kill chance identified 132 traders. Weighting by their rarer trade forecast identified 114. This accuracy comparison conditions on a trade occurring. The difference narrowed to zero on the map and series refit. On all pauses, trade weights beat uniform allocation at .121058 vs .122340 for ten traders or none.
* To forecast a first hit in ticks 33 through 128, multiply predicted early avoidance by conditional later risk. Strict Brier reached .023825 vs .023871 direct and .023994 by subtracting two horizon forecasts. Direct training was stronger for delayed kills with survival, .012733 vs .012801.
* Learning round prices on actual training exchanges and inserting predicted exchange totals alongside held count probabilities gave .158610 vs .158826 for counts alone. Gain .000216 [−.000093, .000518]. The same shift helped on the series-excluded map refit, .158177 vs .158512. Changing only the exchange totals to those of the model with no pair inputs gave .158613 strict. Totals assume identical mean effects in every count branch. Evidence for additional round value from naming the pair remains weak.

### Friendly reactions

Among 19,641 helper opportunities 250 ms after a wound, frozen alignment with a delayed gun report scored .032220 for killing the attacker and surviving. Including the actual turn reached .032133. Estimating damage, then kill, then survival reached .031969, gain .000251 [.000096, .000424] over frozen. All three transfer refits agreed. With a 20% threshold the sequence model made calls in 419 rounds, keeping the first per round. It recorded 128 hits and 291 misses.

In 26,280 quiet helper opportunities at impact, anonymous nearby step bearings improved two-second return damage Brier from .037378 to .037292 against activity and masking controls. The helper's own bearings carried most of the signal. Reversing timing tied the original. A 600-unit radius, simulated friendly masking and reported bearings do not measure hearing, communication or intent. These results cannot show that a turn or report caused a win.

Development only. Strict holds out teams, event and map. Repeated windows, search and overlapping refits limit inference. Pointwise 95% intervals resample series with predictions fixed. Neither reserve opened.

Use the anorthite prefix and 16.py suffix with the existing Axinite development caches. Run net, chain and lead, then price, convert, score, trade, timing, calls and deck. Cue, value and view run separately. All 70 GPU configurations with three seeds each and nine tables reproduced on repeat runs. Large caches live in /dev/shm.

## Scapolite · Who will be exposed when the next fight starts?

Half a second after an injury, each living player gets nine candidate positions. They can stay put or move toward eight nearby locations snapped to the navigation mesh. Favor the direction of recent movement. Keep aim, stance, smoke, scope and flash fixed and estimate lines from both sides at those positions. This is a spectator forecast.

### Ten players and two-second outcomes

The GPU comparison includes 3,699 development pauses, 13 with a plant by the decision. Both models retain the present lines and recent movement. The projection adds possible changes in sight, aim and support. The main pair test excludes the original two players and any remaining pair that exchanged gun damage over the prior half second. Average squared error over eligible pairs within each pause, then across 3,542 pauses.

| Strict outcome | Current lines | Projected | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Damage between other players | .019409 | .018733 | .000676 [.000454, .000898] |
| Kill and survive between other players | .010499 | .010345 | .000155 [.000060, .000251] |
| Remaining players on each side, 36 outcomes | .598543 | .582630 | .015912 [.011764, .020265] |
| Injured side wins via survivor counts | .158236 | .158092 | .000143 [−.000367, .000674] |

Damage and count gains held on team, map and series-excluded map refits. Cycling projected positions among living teammates scored .019407 on damage. Dropping directional bias gave .018945 and reversing it .019192. Using the previous movement segment scored .018768, close to the full model. Using just the latest quarter second reached .581791 on survivor counts in a strict-only search.

Training on all three injury ages, while supplying projections only at the last one, improved strict count Brier from .582630 to .577761. Quarter-second motion reached .577128 in the same setting. Round-win Brier moved from .158092 to .158836 and the interval on the difference crossed zero. More accurate counts alone did not guarantee better win forecasts.

For 22,510 observations of living players outside the duel before planting, a separate model predicted gun deaths at .035486 vs .036708 for present geometry. Assigning another teammate's projection scored .036705. Estimating involvement in a death or surviving kill before estimating its direction reached .034986. At 35%, 186 of 365 first quiet alerts correctly identified involvement, 121 also got the direction right and 26 gave a second before personal gun activity.

### What reaches the round?

With projected movement, adding predicted team exchange totals to the count model improved strict round-win Brier from .158092 to .157790, gain .000303 [.000041, .000568]. For one opportunity per round the gain was .000605 [.000103, .001082]. The all-pause gain remained positive on map refits and uncertain on team refits. A direct material and site model scored .162446. Against the earlier reciprocal model with exchange totals at .158610, the .000820 gain spanned zero [−.000224, .001925]. Swapping the new totals alone for ones without directional bias did almost nothing. The evidence supports a small benefit from modeling exchanges. It does not isolate a win gain from the direction of movement.

A separate count model tracked the first gun killer's survival within each possible count outcome. Preserving those dependencies improved 180-outcome summed Brier from .706321 to .603433 relative to independent margins. Many combinations are physically impossible. This gain did not carry to win probability. The linked estimate scored .158934 vs .158899 using independent margins.

### Naming the responder

* Among 19,641 friendly helper opportunities 250 ms after injury, conditioning on potential victim survival and competing teammates improved trade Brier from .018878 to .018570 [.000199, .000423 gain]. Transfer refits agreed. At the same 474 alert clocks it correctly named just one extra trader. Round results remained inconclusive.
* In the spectator study the full model predicted who trades the first gun killer by integrating all possible opening pairs. Brier for ten candidates or none was .119818 vs .120769 when allocating predicted losses by kill weights. The .000951 gain was uncertain [−.000416, .002321]. On 247 realized trades the top picks were correct 134 vs 132 times. The ranking test conditions on a trade and overstates performance on all pauses.
* At initial injury, masking steps with recent gunfire, self-steps and blocked lines left 654 eligible listeners. The main step direction comparison was inconclusive. Exploratory personal gun reports within 600 simulated units improved quiet return damage from .037428 to .036842 over 26,280 opportunities. Most of that gain came from detecting nearby activity. Estimated bearings added .000121 beyond matched timing and range. The round forecast worsened. Range uses replay geometry and cannot establish hearing, communication or intent.

Strict holds out teams, event and map. Searches and repeated clocks overlap. Pointwise intervals resample series with forecasts fixed. Development only. Neither reserve opened.

Use the scapolite prefix and 16.py suffix with previous Anorthite and Axinite caches. Run view to create the temporary exposure bank, then walk and mix before price, exchange and transfer. Run net before score, convert, calls and deck. Cue and value run separately. Runs matched for 62 GPU configurations with three seeds each and nine aggregate tables. Keep large files in /dev/shm.

## Vesuvianite projects all ten players at the instant of injury

Development only. The clearest improvement was identifying who returns a kill. Half a second after an injury we forecast the next two seconds. Across 3,699 pauses the summed Brier for the trader's identity or no trade fell from .120621 to .119032 (gain .001589, series interval .000568 to .002594). The reference retains history and current sight. In the 247 windows containing a trade, the first choice was right **149 times, up from 133**. That is 60.3% against 53.8%, a gain of 6.48 percentage points (95% interval 2.19 to 10.37). Reassigning projections to living teammates got 130 right. Half-second movement also got 149. The prior mixed model got 134. Its overall trader score of .119818 was close enough that the interval for the difference included zero. These overlapping windows measure ranking conditional on a trade. See the coaching notes for false alerts.

Each living slot gets its current location and eight navigation-adjusted offsets weighted by its last quarter second of movement. We hold aim, smoke and flash state fixed. The model integrates possible first victims, killers and returning teammates before scoring. It never receives the future opening pair. First-pair Brier fell from .581748 to .569238. Named trader Brier also improved on team (.120141 to .118375), map (.120620 to .118442) and joint map and series (.120600 to .118895) refits. Intervals resample series with predictions fixed. There are 61 strict development series and 59 with a trade.

Training across all 20,409 pauses improved two-second casualty counts for both sides. The 36-outcome summed Brier went from .685205 to .670081 at injury (10,230), .641562 to .624749 at 16 ticks (6,480) and .591288 to .574289 at 32 ticks (3,699). Different risk sets remain at each age. Four clocks lacked some historical poses. Those spans used zero movement. At 32 ticks the quarter-second weights beat half-second weights by .000825 (.000283 to .001355). Damage outside the initial fight and recent damage pairs improved from .019345 to .018619.

For 30,544 teammate decisions at injury, dealing gun damage before taking any improved from .07067 to .06827. At 16 ticks, forecasting survival of the selected carrier or defender improved from .070382 to .068183. The associated round gain was only .000008 (−.000035 to .000051). On 26,280 quiet helper decisions, assigning nearby gunfire its correct bearing improved return-hit Brier by .000025. Aligning the broad cue to the shot tick recovered 82% of this gain. The residual direction effect was uncertain under masking, omissions and noise.

Round-win Brier at 32 ticks was .158317 using predicted counts and exchange totals, .158564 with counts alone and .162446 with the direct model. The prior Scapolite estimate scored .157790. The difference against that estimate was uncertain (gain −.000527, interval −.001261 to .000191). Keep the existing round model. Better identification of the responder does not establish that returning the kill causes a win.

Adding anonymous nearby gun sectors and aim changes to the existing coarse audio and projected geometry did not improve personal damage forecasts (.090359 to .090387 across 29,963 live decisions). For the 1,214 with a near cue, no recent shot and no current estimated enemy view, shot prediction worsened from .096595 to .104853. These inputs are spectator estimates. Retest timing separately before adding direction.

Build vesuvianiteview16 and vesuvianitesound16 after Scapolite. Fit vesuvianitenet16 for the ordered events, vesuvianitewalk16 at all ages and vesuvianiteear16 for extra sound cues. All three ran twice on the local GPU with three seeds per fit. The 58 configuration outputs matched across runs. Nine development summaries reproduced byte for byte. Both reserves stayed closed.

## Andalusite moves the prediction to the injury tick

At 10,230 development injuries, the model projected the ten players' possible sight lines from their last quarter second of movement. It forecast the first death, killer and returning teammate during the next two seconds. All potential trios compete with no gun trade. Training now pools injury, +16 and +32 ticks across the same game folds. All probabilities are spectator estimates.

| Strict development score at injury | Current lines and history | Projected lines |
| --- | ---: | ---: |
| Named trader or none, summed Brier | .209213 | .204379 |
| Named trader who also survives or none | .197063 | .193227 |
| Wounded side's player differential improves, ties or worsens | .557785 | .550499 |
| Joint remaining counts | .685121 | .670060 |
| Correct teammate among 1,249 actual trades | 60.5% | 64.2% |

The named trader gain was .004834 (95% series interval .003708 to .005946). Reassigning projections among live teammates scored .209019, removing graph mixing scored .208475 and omitting coarse sound scored .204280. Gains over current sight were .005057 on team refits and .004606 on map refits. At +32 ticks pooling earlier training clocks beat the prior single-age trader score .119032 with .117576 (.000382 to .002532 improvement). Intervals resample series with fixed forecasts. The same rounds contribute overlapping decisions and repeated experiments. Ranking conditional on a trade cannot measure alert precision.

**Can a trade be more probable than the shooter's death?** The separate forecasts disagreed. Summing positive excess over possible first pairs gave .022587 per injury. A second GPU fit required the shooter to die before assigning probability to a return, with a separate outcome for other causes of death. It eliminated the excess and improved first gun killer death Brier from .099322 to .098860, but trader Brier was .205078. It assumes the identity of the shooter gives no extra information about subsequent casualties given the first victim. Test that assumption next.

At injury the direct material and site model scored .161423 for round wins. Integrating predicted counts yielded .157436. Accounting for which players retained current health, equipment and site access and estimating a surviving return yielded .157521. The latter uses expected contributions within each count state and holds gear fixed. The constrained model with counts alone scored .157385, a gain of .000051 (−.000017 to .000118). At +32 it scored .158738, still behind Scapolite's .157790. Keep the existing winner model.

### Gun timing and early support

Among 81,205 live player decisions, exact nearby gun timing against 125 ms bins gave .101033 versus .101029 for personal firearm damage. Extra anonymous timing actually worsened the shot forecast on 3,946 quiet near-cue cases (.125145 to .129908). In contrast, **personal firing history** improved next-shot Brier from .070407 to .066700 in all 61 series, with damage improving from .100849 to .100550. This exploratory arm adds both timing and burst features. Separate them before attributing this to precise timing.

An anonymous shot within 600 units on the injury tick helped predict a quiet helper hitting the attacker (.037428 to .036620). Attacker range alone gave .036628 and excluding that attacker's reports removed the gain. This looks like a proximity signal. For 30,544 eligible teammates, projected movement and contact timing improved delayed first gun damage with survival from .04210 to .04048. Early personal contact counted as a miss. Neither this nor forecasting recovery of dropped C4 produced a clear winner gain.

Run andalusitesound16, then andalusitenet16, andalusiteear16 and andalusitelink16 after Vesuvianite. All 42 GPU configurations repeated with three seeds and matching hashes. All eight summaries matched on repeat. Development only. Both reserves remain closed.

## Clinozoisite checks when each player can fire again

**Weapon family and ammunition account for most of the round improvement.** At the 10,230 injury pauses, projecting the next two seconds of casualties with personal firing histories scored .157497 for round-win Brier. Adding gun category and ammo scored .157006. Adding timers, burst and recoil proxies scored .157023. The full gain over personal history was .000473 (95% series interval .000113 to .000838). On one opportunity per round it was .000570 (.000091 to .001088). It transferred on maps excluding overlapping series (.000582), with uncertainty on held teams (.000302, −.000116 to .000680). The additional mechanics alone did not reliably help round forecasts.

| Injury forecast | Personal firing history | Add weapon and ammo | Add mechanics |
| --- | ---: | ---: | ---: |
| Fire in 0.5 seconds, 81,205 live decisions | .067359 | .067042 | .064280 |
| Deal damage in two seconds | .100489 | .099714 | .098862 |
| Wounded side's change in player advantage | .550456 | .547436 | .546146 |
| Both sides' remaining counts | .670455 | .667283 | .665435 |

All rows show Brier, summed across outcomes where applicable. The mechanics gain on dealing damage was .000852 (.000661 to .001053). Rotating mechanics to living teammates scored .099770. The gain over weapon and ammo on firing held in all 61 series. Among 30,544 teammates of the wounded player, firing improved from .046759 to .045208. The isolated hit gain for helpers was uncertain. Projecting movement and changing sight also improved one-second helper contact from .06214 to .06074. Freezing smoke cost .00009, while the separate flash effect remained uncertain.

The Estuary inventory and timer sample matched 8,866 injury ticks by round and time. Its coverage partly depends on the hidden attacker's proximity to helpers. All matched comparisons retain a coverage flag and include missing rows. These are spectator experiments. No shots occurred within half a second in 3,336 live cases with loaded weapons and estimated delays over 32 ticks. Seven fired sooner than the timer implied over the longer horizon. At later pauses we only age the original timer. By +32 ticks, count Brier was worse with those stale mechanics (.573655 versus .572670). Refresh before using that information later.

The separate firing-clock experiment found eight-tick timing better for next-shot prediction than exact timestamps (.066483 versus .066700). Repeating presence and count alone scored .068898 and reversing the clock scored .068036. The recent control also excluded injury-age training, so it cannot isolate recency. Anonymous bursts helped retrospectively assign an earlier shot to a sector (.150757 to .145046 on 12,144 observations). That advantage was uncertain with current bearings. Neither estimated sector nor gun timing establishes what a player heard.

A direct material and site model scored .161423. Adding inventory and activity to both price regressions yielded .162859 direct and .158543 via counts, behind the simpler conversion. Allowing later death risk to depend on which shooter got the first kill only slightly improved surviving trade Brier (.194274 to .194219). The shooter-death gain was uncertain (.000037, −.000007 to .000079). The conditional branch averages over possible shooters before approximating independent subsequent casualties. Round Brier barely moved.

Run clinozoisitearm16 with existing Estuary and Andalusite inputs, then fire, net and branch. All 42 local GPU configurations used three seeds and repeated with matching hashes. Nine summaries reproduced byte for byte. Development only. Series intervals condition on forecasts without adjusting for repeated experiments. Both reserves stayed closed.

## Zoisite | Who can shoot after the first injury?

Development only. The previous injury clock missed weapon changes during fights. Re-read all ten players from 83 demos at 10,230 injuries and 6,480 quarter-second and 3,699 half-second follow-ups. Keep current geometry and action histories in both fits. Compare aging the original gun state with reading the active item, ammo, recoil and attack timers again. No future survival requirement. The follow-ups are selected live fights and have their own denominators. All gains below use paired series resampling on development data. Intervals omit selection across experiments.

At half a second, 2,465 of 29,963 live player observations had a different active item. The refreshed delay exceeded 32 ticks on 1,449 loaded guns, including 1,129 missed by aging. Among the 2,905 observations in either group there was no recorded gunfire in the **next** half second. Two guns discharged earlier than estimated over the longer horizon. Treat these readings as forecasts of short interruptions.

| Strict development target | Aged | Refreshed | Brier gain and 95% interval |
|---|---:|---:|---|
| Player fires within 0.5 s | .074800 | .071883 | .002917 [.002572, .003280] |
| Player deals gun damage within 0.5 s | .048950 | .048170 | .000780 [.000580, .000985] |
| Wounded player's teammate deals damage within 0.5 s | .023162 | .022971 | .000191 [.000025, .000351] |
| Two-second casualty counts | .573559 | .571357 | .002202 [.000986, .003445] |
| Identity of trader | .117588 | .117625 | −.000037 [−.000384, .000313] |
| Round winner via casualty forecast | .158292 | .157946 | .000346 [.000099, .000598] |

Firing improved in all 61 series. Rotating weapon state among teammates scored .075509. The held-team, held-map and map-plus-series gains were .002847, .003026 and .003039. Round gains were .000233, .000200 and .000288, with the map interval crossing zero. Against current weapon family alone the strict winner interval also crossed zero. A projected cover interaction helped two-second player damage (.089674 to .089365), with an uncertain further round gain. On the earlier 30,544 helper observations adding cover helped two-second damage (.073692 to .073339) but worsened imminent firing.

An exploratory cap uses the matching training-fold rate with one pseudo-count per outcome for a long delay, then for a changed item outside that group. It reduced half-second firing Brier again to .070867 [.000868, .001169 gain]. At 30% it removed 100 false alerts and zero true ones. Mean forecast dropped to 18.76% against 19.85% observed. The cap was chosen after seeing these development patterns and only applied to short forecasts. It contributes nothing to the reported winner comparison.

### Separate tests of timing and assistance

* On 8,866 injury reads, a nearby ready ally coincided with 66/479 fast hits on the attacker before a delayed victim fired, against 13/430 without one. Of those 79, 42 helpers had already been shooting and 15 hits followed the victim's death. Forecasting intervention improved from .030046 to .029709 over geometry. Integrating the competing events barely moved winner Brier against the same direct inputs (.170884 to .170882).
* The named first helper hitting the attacker before taking gun damage and surviving improved from .19657 with static features to .19106. Gain over projected movement remained unclear. Across 10,230 injuries, predicting a living shooter who pauses for a quarter second improved from .07514 to .06513, much of it from ammo.
* On 32,427 preplant burst reads, one missed beat barely changed next-exchange Brier (.366736 to .366687). Only 132/5,567 pauses included a reload. Exact timing, expected cooldown and aim together reached .365840, beating count and stale controls. The advantage disappeared with half a second of lead and round Brier worsened (.150703 to .150854). Simulated directional sound, flash reports and line estimates cannot establish perception or motivation.

Rebuild with zoisitekit16.py and zoisitearm16.py, then zoisitecover16.py with zoisitesupport16.py and zoisitenet16.py with zoisitescore16.py, zoisitegate16.py, zoisitecalls16.py and zoisitedeck16.py. Separate analyses use zoisitevalue16.py, zoisiteview16.py and zoisitecue16.py. Each CSV and both three-seed GPU experiments reproduced byte for byte. Both reserves stayed closed.

## Piedmontite | Which two players survive an exposed fight?

The largest development error appeared in a separate model of 1,024 casualty sets. On 7,625 injury clocks in 1,712 rounds, take the highest current directed sightline score above .5 among living opposing players. The pair can differ from the attacker and victim. Either player can die to anyone within two seconds. The model expected both to survive 26.64% of the time against 13.97% observed. Overprediction appeared in all 61 series, with a pooled gap of 11.68–13.67 percentage points at 95%.

Refit no loss, then two deaths given a loss, on training-fold observations. Keep the old direction among single deaths. Expected joint survival fell to 13.93%. Four-outcome Brier fell from .594972 to .572891, paired gain .022081 [.015925, .028026]. Team, map and player-excluded refits also improved. The first eligible clock per round gave an uncertain .00637 gain. This is an exploratory fix discovered on repeated development observations.

Reweighting casualty sets within the four cases kept their relative probabilities and used unchanged count prices. Winner Brier on these clocks moved from .152177 to .151920, gain .000257 [−.000083, .000595]. Learning the single-death direction too gave .152003 overall. On first clocks alone that variant reached .185955 from .187842, gain .001887 [.000498, .003260]. The player-excluded result agreed, but map and team intervals crossed zero. The broader 13,875-clock study found no extra benefit to pricing individual equipment and support links over counts. Keep these cohorts separate.

### Ten-player tests

* Train with an offset to gunfire and short damage odds for the time available to fire. Carry a decaying opportunity weight into the first killer and victim distribution. Half a second after injury, first-casualty Brier fell from .501855 to .500579 on 3,699 pauses, gain .001276 [.000725, .001844]. Aged offsets scored .502050 and wrong teammates .508317. Short firing on 29,963 live slots improved from .071883 to .069531, but two-second damage worsened from .089674 to .089895. Winner Brier was effectively unchanged at .157946. Adding forecast side totals of shots, hits, surviving kills and trades reached .157978 against .162446 for direct resources and site access.
* Factor imminent damage into firing, hitting and selecting a rival. Against normalized independent forecasts the primary next-target score at +32 was .097196 versus .097467, gain .000271 [−.000136, .000660]. Reversing motion gave .097724 and rotating opponents .161891. At injury the gain was clearer on 81,205 live players (.131961 to .128436), but gunfire alone worsened and round gains remained unclear.
* On 12,299 burst reads, interruptions increased the matched frequency of a teammate hitting before the shooter resumed from 1.68% to 4.98%. Any teammate hit changed little (7.06% to 7.22%). A slower restart can explain the apparent handoff. Projected wall and smoke lines helped an exploratory two-stage forecast (.036061 to .035505). Estimated damage before weapon readiness improved from .00553 to .00511 on 14,263 opportunities. Sound features added no dependable gain to the long-warning test.

Development spectator telemetry only. Intervals resample series with fixed forecasts and omit experiment selection. Both reserves stayed closed. Reproduce with piedmontitenet, score, price, focus, aim, calls and deck in order, each using the piedmontite prefix and 16.py suffix. Separate studies use cue, view, value, pair and roll. The optional Andalusite training adjustment leaves the baseline unchanged, verified by strict refit.

## Allanite | Simultaneous fights

On the 13,875 development impacts the native-slot audit confirmed the strongest-line gap. The previous casualty law underestimated early deaths for both players. On 7,625 active clocks it put 26.64% on both living through two seconds against 13.97% observed. The independent product put 30.98% there. All loss labels matched the raw death table. The gap persisted among nonfatal and nonoverlapping observations. Perturbing future data left the tested input encoder unchanged.

An active line requires a live opponent, a gun with ammo outside reload and a score over .5 from estimated sight, aim and distance. Collapse mutual directions. The primary training change scored four outcomes for every active pair with equal weight per clock. Strongest-pair Brier fell from .594972 to .584334, paired 95% gain [.008307, .012786]. Applying a one-unit log penalty to casualty sets where both members survive during training and inference reached .573563. This last estimate still overpredicted joint survival at 19.45%. For the first active pause per round the gain over the original was .008645 [.000793, .016002].

| Active pairs at impact | Pauses | Original pair Brier | One-unit penalty |
|---|---:|---:|---:|
| All active clocks | 7,625 | .592159 | .569132 |
| Multiple pairs sharing a player | 1,196 | .570718 | .537734 |
| At least two disjoint pairs | 495 | .609458 | .559741 |

These scores average over pairs within each clock. The disjoint-pair gain was .049717 [.036174, .064164]. Multiple-line trade timing error fell from .282801 to .281148. Count forecasts worsened on 6,250 clocks without an active line (.499697 to .505909). Across all clocks the same count conversion moved winner Brier from .151927 to .151586 versus .152813 direct. The comparison to the preceding forecast remains uncertain.

In an exploratory follow-up, dividing exposure across simultaneous targets and raising the penalty to 1.5 gave .572194 on the strongest pair. Adding target danger gave .574929 and 13.83% mean joint survival. Moving that assignment to the wrong teammate gave .593764 and delaying it .592939. Doubling updates with the target term reached .569096 versus .588417 with doubled updates alone. Holding Willowfin prices fixed, the shared penalty without extra target danger improved win Brier from .151783 to .151412, gain [−.000164, .000906]. Team, map and player-disjoint comparisons all favored it but all three intervals crossed zero.

Across 39,306 teammate opportunities at 12,299 burst reads, projecting alternate wall and smoke lines improved five-way exchange Brier from .105345 to .101333. On 8,566 separate post-kill pauses, estimated sound direction improved directional Brier from .21097 to .21002. Neither study established a round-win gain.

Development only, both reserves closed. Series intervals hold predictions fixed and omit search uncertainty. Run allanitenet, allanitescore, allaniteledger, allaniteforce, allanitesweep, allanitewin, allanitecalls and allanitedeck with the 16.py suffix. Companion studies use audit, view and cue. The baseline matched the archived GPU predictions exactly. A redundant training run which used the original update count was excluded. The duration comparison uses the corrected training loop.

## Bastnasite | Who falls first and when a teammate can respond

At each injury, estimate gun deaths in the next 79 ticks from aim, ammunition, projected lines of fire, competing targets and support. Updates to individual death odds feed into all 1,024 possible casualty sets. Learn how likely both players are to survive a live line. Compare with Allanite's fixed shared penalty at equal training duration.

On 7,625 active reads the strongest pair's four-outcome Brier fell from .572194 to .570160, gain .002034 [.000416, .003616]. Holding out teams gave .001918 [.000255, .003551]. The map and player exclusion intervals crossed zero. Stale lines scored .585346 and assigning the wrong teammate .579783. Static positions scored .573093. Removing estimated anonymous sound improved the score to .568136 and doubling updates separately reached .563547. Across 13,875 reads, two-second count Brier fell from .611626 to .609681 and trade timing from .111320 to .111194.

Keep Bayberry's conditional identity distribution, bomb recovery estimates and first-read rule fixed. Substituting only the new joint loss counts gave round Brier .149572 versus .152715 for the direct objective model, gain [.001809, .004342]. The closer comparison to Bayberry at .150033 gave .000461 [−.000106, .001031]. All four splits favored substitution but each interval included zero. On 1,798 first reads the scores were .203993 and .204209. The round benefit over the previous system remains uncertain.

For each victim slot predict one of five opposing gun killers in ticks 1–8, 9–24, 25–48 or 49–79, or no such death. The joint timing model scored .147321 versus .149261 with fold frequencies, improving in 60 of 61 series. A separate timing head achieved .147296. Integrating timing moved round Brier from .149572 to .149515, gain [−.000009, .000132]. Doubling updates improved timing to .146233 but round Brier was .149667. At 11,400 separate burst reads, including competing threats improved seven-way Brier from .181021 to .174759. Further projection reached .174037 with uncertain incremental benefit.

Development only. Paired series intervals omit model search and refit uncertainty. Both reserves stayed closed. Run bastnasitenet, bastnasitescore, bastnasitebay, bastnasiteprice, bastnasiteclock, bastnasitetime, bastnasitecheck, bastnasitecalls and bastnasitedeck with the 16.py suffix. Companion analyses use bastnasitecue, bastnasiteview and bastnasitevalue. All 29 three-seed configurations and four pricing tables reproduced byte for byte.

## Monazite | Can the shooter fire again?

Read every active weapon at injury and 16 ticks earlier from 83 development demos. Verify living HP and ammo against the pose archive. Reduce early gun kill odds in proportion to the remaining feasible time in each interval, with a 5% floor. Learn a further adjustment from both players' weapons, burst, delay and accuracy estimates. This updates all ten players' joint casualty probabilities.

In 3,915 observations where a loaded gun had over 49 ticks of delay, we saw zero shots through tick 48. Bastnasite expected 157.6 kills across those observations. Monazite expected 7.4. By tick 79 the group with over 80 ticks of delay had seven shots and four kills, against 6.0 expected and 82.1 previously. The timer is useful but a hard cutoff would lose real events. Repeated observations can include the same fight.

| Strict development Brier | Bastnasite | Monazite | Paired gain with 95% series interval |
|---|---:|---:|---:|
| Opposing gun killer and interval | .147321 | .145118 | .002204 [.001975, .002435] |
| Both players' survival outcomes on the strongest active line | .569840 | .557672 | .012168 [.009553, .014404] |
| Two-second casualty counts | .609477 | .600943 | .008534 [.007296, .009720] |
| Trade timing | .111161 | .111037 | .000123 [.000042, .000202] |
| Round win using Bayberry count prices | .149515 | .149318 | .000197 [−.000049, .000458] |

All 61 series improved on killer and interval over 13,875 reads. Team, map and player exclusion refits gained .002122, .002224 and .002207. Stale guns scored .146361, teammate guns .148062 and fitting without the initial delay adjustment .145531. With twice the updates both models improved, from .146233 to .144097 in the matched comparison. The separate gun damage score regressed from 1.015068 to 1.017743. Predicting deaths in ticks 80–128 barely changed.

The win comparison with the preceding model remains uncertain, including on first reads (.204007 to .203864). Holding out teams or maps gave positive intervals, while excluding players gave an interval crossing zero. Against original Bayberry at .150033 the gain was .000715 [.000147, .001281]. The direct objective baseline scored .152715. In a separate test using Bastnasite's untimed exposure model, substituting the full distribution over 1,024 casualty sets scored .149576 versus .149572 for counts alone. Only 10 of 13,875 win forecasts moved by over a percentage point.

### When does sound help?

On 46,321 quiet player pauses after a kill, approximate sound bearings improved next exchange sector Brier from .140283 to .138585. Adding explicit agreement between turns and bearings to a model already given movement and bearings improved .138540 to .138079, gain .000461 [.000311, .000608]. Among initially steady players, 33 of 250 turning toward an early cue exchanged damage in that direction versus 34 of 1,501 holding steady. The original emitter participated in 29 of those 33 exchanges. No reliable win gain emerged. At injury, replacing anonymous sound flags with estimated bearings scored .146126 on killer and interval, versus .146073 without those flags and .146129 with another listener. The two tasks give different evidence about sound.

On 34,136 potential helper observations before fights, require one second before anyone fires or takes opposing damage. Earlier activity counts against the call. Projected movement improved five-way Brier from .037161 to .037030, gain .000131 [.000025, .000240]. Separating the probability of continued quiet from subsequent contact reached .036790 in exploratory tests.

Development only. Both reserves stayed closed. Series intervals condition on fitted predictions and omit model selection. Run monazitekit, monazitegun, monaziteear, monazitenet, monazitesound, monazitescore, monaziteaudit, monazitecalls and monazitedeck with suffix 16.py. Companion studies use monazitecue, monaziteview and monazitevalue. All 21 three-seed GPU outputs reproduced byte for byte, including four regenerations of Bastnasite's complete casualty law.

## Euclase | Who can respond to a shot?

Monazite used the active gun to time a kill. Euclase also uses it to predict a player's first action, first damage to each opponent and whether a teammate trades a death. For each possible victim we look for a different living teammate with a projected angle on the shooter, accounting for weapon delay, walls and smoke. All predictions stop at the injury.

| Strict development task | Monazite | Euclase Ready | Paired gain with 95% series interval |
|---|---:|---:|---:|
| Fires first, takes gun damage first or neither in 0.5 s | .154704 | .143892 | .010812 [.010152, .011512] |
| First hit by directed pair and interval | 1.017743 | .997331 | .020412 [.018772, .022099] |
| Trade timing | .111037 | .110342 | .000695 [.000506, .000883] |
| Gun killer and interval | .145118 | .145128 | −.000011 [−.000109, .000090] |
| Round winner | .149318 | .149267 | .000052 [−.000069, .000172] |

Across 13,875 reads all 61 series improved for first action. That Brier averages over living players per read. The primary hit score sums squared errors on 50 directed pairs for first hit in ticks 1–48 or 49–128. Several opponents can take damage. Its scale differs from binary round Brier. Team, map and player exclusion refits gained .020076, .019898 and .019794. Using another teammate's gun for the added predictions scored 1.026554. Using the gun state from 16 ticks ago scored 1.005125.

The trade forecast combines the probability both players die with the probability of a return given both deaths. Its gain over the same network's direct trade forecast was .001213 [.000773, .001653]. Freezing the supporting teammate's projected line raised trade error to .110501. At twice the updates trade error fell from .110715 to .109667. The win difference against Monazite remained uncertain across all four splits. A separate linear adjustment for predicted first actions, damage and returns scored .149423. Simply removing kills that appeared mechanically impossible from Bastnasite scored .149573 versus .149318 for the refitted Monazite.

### Damage must precede or coincide with a gun kill

Only one of 13,700 opposing gun kills lacked positive damage on the same edge by the death tick. In Ready, predicted kill probability by tick 48 sometimes exceeded predicted damage probability by then. The summed excess averaged .005460 per read. In a second fit, mix a free first-hit distribution for cases without that gun kill with distributions requiring a hit by the predicted kill. Allow an earlier hit before a later kill and keep the exceptional observation in scoring.

This removed the early contradiction and lowered hit error to .991185, gain .006146 [.003993, .008198] versus Ready. Blocking gradients from damage back through the kill forecast gave .993929. Team, map and player exclusion gains were .006382, .009560 and .007725. The win score rose to .149357. Keep this change for studying hits. It offers no established round advantage.

### Sound direction predicts contact more reliably than success

Across 46,321 quiet post-kill player pauses, matching a turn to estimated sound direction improved prediction of dealing damage first and surviving by .000081 [.000044, .000117]. Holding the chance of contact fixed reduced that to .000009 [−.000004, .000021]. Across 151,297 quiet preplant player observations, step bearings improved the forecast of contact sector with a second before any global action by .000074 [.000048, .000100]. A separate interaction with turning added no reliable gain there. At the same 1,305 alert clocks, bearings picked player and sector correctly 106 times versus 94 for counts. Holding player choice fixed left a difference of only two.

Development only. Both reserves remain closed. Intervals resample series at fixed predictions, excluding search and fitting uncertainty. Run euclasenet, euclasescore, euclasechain, euclasemix, euclaseprice, euclaselead, euclasecalls and euclasedeck with suffix 16.py. Companion studies use euclasecue, euclasevalue and euclaseview. The strict Timer reconstruction matched the previous archive exactly. All 19 three-seed GPU outputs reproduced byte for byte.

## Dioptase | How much health will each player bring to the site?

At 13,875 firearm impacts, score the living players across all ten slots, averaging within each clock. Of 105,483 living observations, 91,635 survived to two seconds or the earlier round end and 8,850 of those lost more health. Use the last available frame by that horizon. Five survivors required an earlier observation, with a maximum gap of 16 ticks.

Starting from Euclase Ready, estimate further injury given survival and the fraction of current HP lost given injury. Multiply by survival for the joint event. Against a direct joint forecast, Brier fell from .071263 to .069893, gain .001370 [.001190, .001542] across 57 of 61 series. Team, map and player exclusion gains were .001368, .001424 and .001407. Factoring prevents a joint probability larger than survival itself.

With deaths worth zero and HP divided by 100, individual squared error fell from .045115 holding survivor HP constant to .042411. Total HP error fell from .417358 to .341062. The difference between sides barely improved, .359395 to .359150, gain .000246 [−.001554, .002035]. The likely amount of damage is easier to learn than which team absorbs it.

### Who gets there?

In a separate test of occupancy within 650 route units of the selected site, movement lowered error from .313555 to .309186 [.002226, .006352 gain]. Swapping movement among teammates gave .318822. Round Brier changed from .149318 to .149292, inconclusive.

For each pair of survivor counts, combine exact conditional survival probabilities with projected health and site presence, assuming independence of those two quantities given survival. Local health error fell to .038608 versus .039612 with current HP, .039824 rotating injury among teammates, .040679 reversing motion and .039429 freezing motion. Applying half the fitted log odds adjustment to each count price worsened round Brier from .149212 to .149475, gain −.000264 [−.000633, .000107]. Keep the count forecast. The gain over Euclase's .149267 also spans zero.

### Do the cues predict a successful response?

At 21,765 pauses after an ally death, estimated sightlines around that ally improved Brier for trading and surviving by .000064 [.000025, .000103]. No clear gain in win conversion or one-second warning. At 17,068 quiet clocks with 59,326 opposing pairs, adding steps to geometry, motion and gun state changed early contact error from .021725 to .021720. Among 322 encounters with one-way step cues the estimated listener hit first before a reply more often than the emitter, 50.9% versus 18.3%. Only 40 remained matched on movement and running, with no clear advantage. Treat this as confounded.

Development only. Both reserves closed. Intervals resample series at fixed predictions and omit fitting and search uncertainty. Run dioptasenet, dioptasescore, dioptasemass, dioptasefit, dioptaseprice and dioptasecalls with suffix 16.py. All 18 three-seed GPU outputs reproduced byte for byte. Companion studies use dioptasevalue, dioptaseview and dioptasecue.

## Prehnite | Can the next burst settle a fight?

For each of 50 directed opposing pairs, estimate how many body hits the target might withstand using coarse weapon-family damage, armor and remaining HP. Combine that estimate with ammunition, estimated delay until the next shot, a rough firing interval, projected aim and the opposing gun. The constants are approximate feature scales. They impose no hard limit on kills. Adjust all four early gun-kill intervals and propagate the change through the 1,024 possible sets of deaths. Preserve Dioptase's conditional injury estimates with the updated survival weight.

On 13,875 development impacts the primary two-second health difference error fell from .359150 to .357630 in hundreds of HP squared. Its gain of .001520 [−.000017, .003274] is uncertain. Training Dioptase separately with 1.5 times the squared difference error added to its loss improved this target to .355448 [.001082, .006395 gain] but worsened total health error from .341062 to .349195 and death-count Brier from .601138 to .603331. That variant ran only on strict.

| Secondary target | Dioptase | Prehnite | Paired gain with series interval |
|---|---:|---:|---:|
| Gun death within 8 ticks | .016753 | .015737 | .001016 [.000850, .001181] |
| Gun death within 24 ticks | .034712 | .033185 | .001526 [.001245, .001785] |
| Any death within 128 ticks | .068010 | .067462 | .000549 [.000352, .000733] |
| Fewer, equal or more new deaths on the injured side | .500369 | .497405 | .002964 [.001903, .003940] |
| Round win | .149212 | .149292 | −.000080 [−.000290, .000126] |

The first three scores average over living players within a clock. The fourth sums three squared errors. At eight ticks, 55 of 61 series improved. Gains were .001006, .001018 and .000985 when excluding teams, maps and shared players respectively. In the new features only, giving everyone full health and armor scored .016710, using earlier gun and health data .016496 and rotating the gun among living teammates .016416. Freezing projected aim scored .015735 and omitting reciprocal terms .015746. The evidence points to immediate finishing potential. It gives little support to the added terms for the opponent's response.

The three-way exchange gain persisted on the other splits and at twice the updates (.494717 to .492701). At only the first injury per round its interval crossed zero. The count-based round forecast beat the direct objective model (.152715) but failed to improve on Dioptase. Keep the previous round model.

### What might still change the round estimate?

* Given the actual future survivor roster and movement, revealing survivors' additional two-second HP loss lowered round Brier from .131210 to .130564. Gain .000647 [.000112, .001147], positive on all four panels. Revealing movement alone on top of survivor value gained .000113 [−.000326, .000541]. These are retrospective diagnostics with future information. Forecasting both at impact scored .149184, an uncertain improvement.
* At 21,765 pauses a half second after a teammate died, assigning HP to the correct opposing killer helped once an exchange with that player occurred. In 1,157 such exchanges, 440 traded and survived. Brier fell from .216946 to .213449 [.001114, .005950 gain]. The benefit concentrated in players dealing damage first and did not reliably transfer to all pauses or wins.
* Across 69,345 players at 14,577 quiet preplant pauses, considering a second threat reduced Brier for a death by five seconds with a full second before gunfire or opposing damage from .031258 to .031209 [.000013, .000088 gain]. First damage remained uncertain. Shared estimated footstep reports added no clear gain over crossfire geometry. Round Brier worsened from .204807 to .205191.

Development only. Both reserves closed. Intervals resample fixed predictions by series and omit training and search uncertainty. Run prehnitenet and prehnitebase before prehnitescore, prehniteburst, prehnitecalls and prehnitedeck, using suffix 16.py. Companion studies use prehnitevalue, prehnitecue and prehniteview. The shared fold gather reduced peak allocated training memory from 18,631 MiB in the first two variants to 1,304 MiB across the full run. All four Dioptase reconstructions matched their archived arrays exactly. Both runs of all 16 three-seed outputs matched byte for byte.

## Hiddenite | Who gets hit and lives to take another fight?

After a firearm injury, weight each living opponent by estimated chance of dealing further gun damage. For each of the ten slots, estimate injury given survival and the fraction of remaining HP lost. Fit separate rates depending on whether the weighted opponent dies. Integrate over all 1,024 predicted casualty sets at inference. Compare to equal rates across opponent outcomes, retaining the same opponent features.

On 13,875 development impacts, summed Brier for further injury with survival split by fewer, equal or more losses on the injured side was .074899 for both methods. The primary contrast was inconclusive [−.000057, .000056]. The opponent features mattered more than conditioning on casualties. Brier for injury and survival regardless of team outcome fell from Prehnite's .069763 to .068316, gain .001446 [.001247, .001647] across 55 of 61 series. Team, map and player exclusion gains were .001387, .001479 and .001459. Rotating threat weights among living opponents gave .069055, lagging gun and health gave .068490, freezing added motion gave .068317 and dropping estimated sound gave .068276.

With actual later losses known retrospectively, adding survivors' actual HP loss improved round Brier by .000891 [.000266, .001487]. Using predicted loss by exchange with a half log odds adjustment moved .149261 to .149258, gain .000003 [−.000060, .000065]. Keep Dioptase for round forecasts.

### Which survivors are vulnerable?

A separate Prehnite extension predicted survival at 1–30 HP. Brier fell from .029749 holding HP fixed to .028404, improving 59 of 61 series. A pooled transition rate given injury scored .028595. Of 11,706 first opposing gun hits in ticks 129–320, 3,385 coincided with opposing gun deaths. Several bullets can share the tick. Scoring all living players at impact, modeling survival, low health, later hit and fatal conversion gave .031054 versus .031076 direct [−.000034, .000079 gain]. Swapping forecasts among teammates scored .031823.

Reassess at two seconds among 8,617 newly wounded survivors in continuing rounds. Observing remaining HP reduced later fatal-first-hit Brier from .104210 to .096540 and a 30 HP threshold model reached .093307. The round gain remained uncertain. This later assessment has access to information unavailable at impact.

Following an ally death, given the pair and first hit direction, fitting weapon damage distributions reduced immediate fatality Brier from .15152 to .13260 on 1,157 exchanges. The added feature alone had uncertain benefit over all 21,765 pauses. On 17,171 quiet preplant pairs, assigning readiness to the correct teammate helped identify who fired first when only one had a ready gun. First damaging contact remained unresolved.

Development only. Both reserves closed. Intervals resample fixed predictions by series. Run hiddenitenet, hiddenitescore, hiddeniteprice, hiddenitenext, hiddenitelate, hiddenitecalls and hiddenitedeck with suffix 16.py. Companion scripts use hiddenitevalue, hiddeniteview and hiddenitecue. Prehnite wound comparisons allow 2e−7 float differences. The low-health score uses normalized casualty mass for already low players to avoid TF32 rounding.

## Andradite | How much does the next bullet matter?

Across 13,875 development injuries the eight-tick firearm death Brier per living player fell from .015737 to .015603. Paired series gain .000134 [.000075, .000191], 38/61 series improved. The gains were .000137 on team refits, .000119 on maps and .000109 with shared players also removed. Intervals keep forecasts fixed. Selection across many experiments makes these exploratory.

Andraditenet estimates the chance that one or two independent draws of damage exceed current HP, using 10,060 first impacts across 83 demos, nine weapon families and armor. Fit each curve inside the training fold and remove the focal series. Pool over helmet status. Use the current gun, never the future weapon. Apply corrections to death timing and carry the ten players through the joint casualty model. The disabled correction reproduced Prehnite. Doubling updates retained the gain. Rotating guns gave .015677, old equipment and HP .015747, pooling weapons .015640 and a single draw .015593. Freezing motion or muting cues left similar scores. This looks like a health effect. The three-way exchange improved from .497405 to .496743 but health balance worsened from .357630 to .359641. Trade error went from .110207 to .110266 and win Brier from .149292 to .149366 with an inconclusive difference. Filtering the previous forecast through observed roster changes gave .149331 with mixed effects by roster continuity.

Andraditefirst asks if a specific shooter kills on the victim’s next opposing gun damage tick. Multiple hits can coincide. There were 5,731 positives across overlapping clocks. Conditioning on the kill beat conditioning on the hit for the two-second pair event, summed Brier .303005 to .299522, gain .003484 [.002166, .004844], positive on team, map and player exclusions. Direct scored .309283. Splitting by time weakened the result. Primary interval gain .001119 [−.000281, .002552]. The direct approach was better late. The first clock per round was inconclusive. Learning conversion specifically for trades failed to improve on the simple estimate.

Three parallel checks point to ways to buy time for commentary.

- View projected both players through map geometry half a second after a teammate died. Fatal hitter Brier fell from .02578 to .02514 over 21,765 quiet snapshots. Forward motion beat reversed, stale and substitute movement. Most benefit came from forecasting encounters. Who hit first given contact remained uncertain.
- Cue projected exposure on 1,117 quiet preplant HE throws. Exact victim set Brier fell from .23454 to .22432, gain .01022 [.00189, .01864]. At a second or more the exact set gain was unclear and reversed motion competed on multiple victims. Only 14/327 victims took follow-up teammate fire within three seconds.
- Value tracked 8,617 continuing situations with wounded survivors. Current cover beat reassigned cover for an ally killing the threat before further damage, .06423 versus .06775. Observing the future intervention helped explain wins retrospectively. Predicting it gave .147898 against .147888 direct in that sample. No evidence of a win gain or of causal player reactions.

Reproduce with andraditenet then andraditefirst, followed by score, filter, pair, calls and deck. Cue, view and value are separate studies. The two GPU stages repeated exactly across 18 archives with three seeds each. Both reserves stay closed.

## Spodumene | Can help arrive before another hit?

Across 10,289 live wound clocks an ally killed the shooter before the victim's next opposing gun damage or death 274 times. In 253 cases the victim survived the two-second horizon. Another 678 windows ended with a trade by a teammate who survived the return kill. Exclude ties and retain quiet negatives. These overlapping clocks can describe the same fight.

The GPU model branches on the joint death state of each supported opposing pair among the ten players. If only the attacker falls, estimate timely help. If both fall, estimate trade first and then timely help given no trade. The original wounded pair was harder than the model expected. The general model predicted 4.44% timely help against 2.66% observed and lost the primary comparison to its direct head, .023981 vs .023424 Brier. For trade the joint branch improved on the previous .058123 to .057507 but independent death marginals scored .056676.

A follow-up refit specialized the conditional probabilities on injured pairs inside each training fold. Help improved to .023076, gain .000905 [.000084, .001779] over the general model. Gains held on team, map and player exclusions. A simple direct role model scored .022942, an uncertain difference. Assigning cover to a different enemy hurt both help and trades. For trades, projected support beat frozen by .000139 [.000060, .000219]. Reversing the four feature columns in a refit just permutes coefficients. Treat that as an invariance check. There was no reliable help gain from extra sound and firing features.

At those same clocks, the linear win correction with projected counts, both players' fates and intervention order scored .158851 versus .161051 direct. The pair alone on top of counts gave .158853. The existing Bayberry count prices remained stronger at .154928. Separately, on 8,617 later reads two seconds after injury, team numbers, gear and angles improved direct win Brier from .147888 to .147065, gain .000823 [.000112, .001582]. The first read per round did not replicate it. Integrating intervention with the next three seconds of numerical advantage gave .146967, an uncertain increment.

The clearest improvement came after a flash. On 1,908 quiet preplant 5v5 flash episodes, predict the first receiving player to fire or none from half a second after detonation. Six-state Brier went from .34051 with frozen poses to .30395 with refreshed poses to .29509 with projected movement. Projection gain .00885 [.00377, .01400] replicated across teams and maps and beat reversed motion. Requiring that shooter to damage an opponent before enemy damage and survive also improved from .09060 to .08735. One-second warning gains were uncertain. In a separate 7,886 post-death reads, projecting the helper improved five-state fight entry from .27048 to .26811. Who dealt damage first remained difficult.

Development only. Intervals resample fixed predictions by series. Run spodumenenet then score, role, win, calls and deck with the same prefix. Cue, value and view are standalone. Thirteen three-seed GPU outputs reproduced byte for byte. The detached base matched Andradite. Score bounds rare TF32 wound mass overshoots below .0002 to survival support. Both reserves remain closed.

## Tanzanite | From the first shot to the first target

On 1,908 quiet five-on-five flashes from 1,109 rounds, pause half a second after detonation. Both teams have stayed silent for 1.5 seconds with no intervening HP change since the flash. Predict each side’s unique first shooter over 1.5 seconds, damage by that shooter, damage before the opposition, death or survival through 4.5 seconds and a possible trade. The shared encoder sees all ten players, flash reports, step reports, aim, movement and sightlines through approximate smoke. Hold angles fixed to project motion. All results use development data and fixed-forecast series intervals.

- Of 428 receiving-side openers, 178 dealt damage, 148 beat enemy damage and 94 both beat it and survived. The primary clean shooter Brier improved from .08560 direct to .08449 via the sequence, gain .00111 [−.00083, .00327]. Damage timing improved more clearly from .11558 to .11247. A second of lead improved from .10354 to .10215. Rotating footstep reports hurt clean forecasts but removing them was inconclusive.
- A second GPU model projected eight time points. For the opening shooter and their first victim, summed 26-state Brier fell from .13926 direct to .13484 via the sequence, gain .00441 [.00078, .00823]. Gains held on team, map and shared-player exclusion refits. Six multi-target cases across both sides split credit. Reversing movement scored .14769, stationary .14548, reassigning flash reports .13899. A single projection at half a second scored .13413, so extra snapshots offered no clear benefit for this pair task.
- Integrating predicted actions into a matched direct win model gave .23683 versus .23680 direct, no reliable improvement. Even observed actions gave an uncertain gain. This sample precedes most combat.
- Starting at detonation across 2,395 episodes, separating early shots improved one-to-two-second first-shooter Brier from .23582 to .23088. Most gain concerned whether the event happens. Only 20/107 calls above 20% named the right player in time.
- In a separate 14,865 quiet teammate pairs, adding estimated sound direction relative to gaze improved three-way first-fire Brier from .30597 to .29314, gain .01283 [.01080, .01501]. Adding hidden enemy geometry explained much of that signal. No independent turning benefit was clear.

Run tanzanitebank, net, score, rays, pair, edge, win, calls and deck with suffix 16.py. Cue and view are independent. Thirty three-seed GPU configurations reproduced byte for byte. Both reserves remain closed.

### Tanzanite follow-up | Inventory and objectives

On 1,623 first eligible wounded-player decisions per round, two seconds after the original injury, adding objective status, inventory and weapon readiness improved strict win Brier from .167626 to .166290. The paired series gain .001337 [−.000694, .003268] remains uncertain. Team, map and player exclusions had positive point estimates. Across 8,617 reads Brier went from .147065 to .145539. The first read scored .165850 with objective and inventory alone. Starting inventories for those same survivors scored .165686. No clear advantage from the live weapon terms. The training and scoring runs of tanzanitevalue16.py agreed byte for byte with the replay inventory cache retained locally.

## Anatase | Is the next fight predictable from a sound cue?

Pause 32 ticks after a gun death. On each side select the closest pair among quiet teammates other than the killer with no estimated enemy screen at either endpoint. Forecast for 96 more ticks. Keep the 14,865 eligible pairs even if nobody fires. Of 2,901 unique first shooters within the pair, 1,460 dealt damage, 1,201 did so before taking gun damage and 1,056 also survived. Only 25 were traded within the window. There can be several reads in one round. All intervals resample series with fixed development forecasts.

**Geometry carried the clearest signal.** On the strict eleven-state task naming the first shooter and first target or neither, the sequence scored .145359 against .146143 from simultaneous classification. Primary gain .000784 [−.000102, .001700] remains uncertain. Forward projections beat stationary .154031, reverse .154811 and swapping the teammates’ projected views .147671. Including smoke in the rays improved .148764 to .145359, gain .003404 [.002184, .004625]. Hold gaze and smoke fixed and advance at capped speed until the torso path is blocked. No future movement enters the forecast.

Without opposing geometry, adding estimated bearings to report counts improved first-shooter Brier .306159 to .293540 and clean shooter .130846 to .128611. This model still knows teammate context and which slots are alive. The full spectator model scored .234907 on first shooter versus .234981 without bearings. A separate signed comparison in anataseview found almost no residual gain from bearings once it tracked which enemies were active. Timing, range and friendly veto rules are approximate. The data cannot establish whether a player heard or reacted to a sound.

The initial direct hit and pair heads shared a logit, so the initial hit comparison exaggerated the sequence gain. Refitting independent logits in anataseactive reduced that advantage to .001286 [.000755, .001817]. Adding enemy-specific firing and step activity had no clear incremental benefit on pairs. The active model’s clean-shooter Brier was .117212 versus .118974 direct. Substituting these predicted events in a matched round model gave .147538 versus .147531 direct. Using actual events retrospectively scored .145979. This diagnostic measures information unavailable at forecast time.

**Two other tests.** On 669 first-shooter episodes after flashes, projected sightlines improved conditional damage Brier from .19909 frozen and .17928 refreshed to .16901. Across 6,338 prospective clocks, joint player and outcome Brier only moved from .16727 to .16517. Separately, transferring objective route estimates to the first post-injury decisions worsened win Brier .165850 to .167468. A smaller exploratory correction reached .165558 with an interval crossing zero. Stronger effects on repeated reads did not carry over to the first read.

Run anatasebank, rays, net, score, active, check, win, calls and deck with suffix 16.py. Cue, value and view are independent. Development only. Both reserves stayed closed. All 39 three-seed GPU archives reproduced byte for byte. Branch comparisons and subsets are exploratory.

## Brookite | Predicting who comes into view

The clearest improvement for round wins came from pricing the whole team once. On 1,623 first wounded-player decisions the planned Board comparison was uncertain, .163819 vs Tanzanite Field .165850, gain .002031 [−.000629, .004731]. An exploratory rule used live team angles on uneven starting buys (at least $5,000 apart), averaging that model with pooled same-tick wounded forecasts otherwise. Smooth scored **.162901**, gain .002949 [.000843, .005128]. Gains were .003141 on team, .002400 on map and .002532 on player-clean refits. Removing the top three contributing series retained .002063. Correct live angles beat teammate rotation by .001752. Conditioning retrospectively on no deaths over the next half second retained .001108, with longer leads uncertain. The rule was picked on development results. Test it unchanged on a different development decision clock.

### Which of two quiet teammates will see which rival?

At half a second after a gun death, neither candidate currently has an estimated enemy on screen. Forecast the first directed sightline at 8 Hz over 1.5 seconds. Account for alive state, camera and scope, geometry, smoke and flash reports. Of 14,865 decisions, 793 had a first sample by tick 24, 948 more by 56 and 889 more by 96. The remaining 12,235 form an explicit null. Ties share credit. Future geometry supervises the model and stays out of the inputs. Two candidates and five rivals give ten possible edges. Score by summed multiclass Brier including null. Smaller is better.

- For first view, forward motion scored .229851 against static .248689, reversed .249916, swapped .235859 and ignoring smoke .237084. For the pair's opening shooter and their first damaged rival the main test failed to show improvement. Averaging across 31 possible sightline states scored .145630 vs direct .145511. The win model integrating estimated actions and views scored .147568 vs direct .147531. Giving it the actual next actions and views yielded .145996 in hindsight.
- Modeling the first viewer also being the opening shooter and hitting that rival scored .106282 vs .112493 from multiplying separate probabilities. A stronger comparison with a dedicated direct head and identical movement probes reduced the gain to .000784 [.000121, .001440]. Requiring the sighting strictly before either candidate fired or took gun damage gave .000684 [.000124, .001232]. Both team intervals included zero.
- Probe possible strides, stops and momentum at 24, 56 and 96 ticks. The model checks obstruction while keeping current smoke and camera. Against zeroed probes, first view improved .229482 → .225245. The main delayed question counts only first appearances at 64–96 ticks. This improved .110227 → .109765, gain .000462 [.000156, .000769]. Team, map and player-clean gains were .000531, .000328 and .000495. Strict first read per round gained .001685. Swapping the two candidates' probes cost .000382 on the delayed task and shifting rival assignments cost .000267. Removing sound features cost .000199 here but produced no consistent benefit in the earlier model. Longer training improved overall view to .221459 with negligible change for delayed view.
- Without exact rival coordinates, 2,221 first damage exchanges had a full quiet second before contact within three seconds. Direct movement features worsened Brier from .25991 to .26035. Separating early silence, later exchange and participant identity reached .25874 with lightly weighted projected nav sightlines. The probes contributed only .00016. Reverse and swap comparisons were uncertain.
- Across 1,413 smoke pauses, 333 had first opposing damage in the delayed 1–5 second window. The main hazard comparison was uncertain. Smoke age helped a direct classifier, .169821 → .167747, with the largest exploratory gain on 294 shared screens, .215005 → .207311. Only seven of 324 verifiable delayed hits followed recorded expiry and 189 had left the initial smoke geometry. Movement is a likely confound.

These are overlapping development fits. Intervals resample series at fixed predictions and omit selection uncertainty. Tasks differ in timing, targets and prevalence. No causal or perception claim. Run brookitebank and brookiteprobe from the Anatase inputs, then brookitenet, brookitepaths, brookitescore, brookitecheck, brookitewin, brookitecalls and brookitedeck. The independent analyses are brookitevalue, brookiteview and brookitecue. Scripts use the 16.py suffix. Both reserves stay closed.

## Benitoite | Who can survive the next exchange?

At the same half-second pause after a gun death, give both teams complementary win probabilities. Represent advantages in live numbers, health, armor, gear, bomb and time context, then estimate pressure from all 25 opposing pairs. Use both current sightlines and projected movement. The new direct regression gave consistent odds when the same pause appeared from both sides.

| Development comparison | Previous Brookite direct | Benitoite direct | Brier gain and 95% interval |
| --- | ---: | ---: | ---: |
| All 14,865 pair decisions | .147531 | .143876 | .003655 [.002269, .005069] |
| 9,020 distinct clocks | .137564 | .133963 | .003602 [.002235, .005024] |
| First decision in 1,808 rounds | .190210 | .186116 | .004094 [.000549, .007640] |

This retrospective audit found gains of .004255 on team, .004193 on map and .004112 on player-clean first-decision refits. The comparison changes inputs, symmetry, scaling and regularization together. Simply averaging the previous predictions across same-clock sides reached .188863. The new team model without aim features scored .187204. The incremental gain from angles alone was uncertain. Excluding upcoming deaths for half a second retrospectively left a .003344 gain over Brookite in 1,579 rounds, with an interval crossing zero.

**Adding forecasts of the next kills and trades failed to improve win odds.** On all decisions it scored .144160 vs .143876 for the new direct model. Giving it actual outcomes yielded .129499 in hindsight. Both tests used differences in the expected counts of gun deaths, secure kills and trades over the next three seconds. The gap leaves room to improve how the model predicts future exchanges. It gives no evidence that any individual action causes a win.

### Two ways of modeling the fight

- Start with the two quiet teammates. Label the first opposing gun damage involving either player in 1.5 seconds, in either direction. Of 14,865 pauses, 2,225 had contact, including 30 tied across edges. Split ties equally. Require that same attacker to kill that victim and survive through three seconds or round end for a clean conversion. Summed 21-class Brier including null improved from .136823 with the direct head to .135264 via hit, kill and survival, gain .001559 [.000895, .002265]. Separate direct-only training scored .136819. Static .140286, reversed movement .140567, swapped candidate projections .137152 and ignoring smoke .137598 all lost ground. Extra teammate cover features on top of stride probes gave .134829 vs .134762 at matched width. Sound removal and wrong listener were inconclusive.
- Score all ten slots. Each victim has five potential opposing gun killers and a null. Predict whether each killer survives or gets traded. Require a different teammate of the victim to kill the attacker by gun within 96 ticks after the kill and within the three-second window, surviving the return tick. Across overlapping rows, 9,450 kills included 8,348 with the killer surviving and 901 trades. Sum Brier across the ten victims per decision. These totals have a different scale from win Brier.
- Including projected pressure from other opponents improved secure kill Brier from .877006 to .869023, gain .007983 [.006275, .009824]. Gains on team, map and player-clean refits were .007466, .009191 and .007986. First per round alone remained uncertain. The trade sequence scored .116632 vs .117138 for a direct trade head, gain .000507 [.000270, .000731]. The secure sequence comparison to its direct head was mixed. Longer training improved secure forecasts to .862749 in an exploratory strict run. Removing smoke, movement or readiness hurt gun death forecasts. Step and shot pulses alone remained inconclusive.

### Independent development probes

The earlier injury test applied Brookite Smooth unchanged at one second. Strict first-decision win Brier over 1,611 rounds went from .174703 to .173427, gain .001276 [−.001300, .003948]. Live aim helped most when a death followed within a quarter second. Against rotated teammate aim it lost .000489 on the 1,228 rounds with no death over the next half second.

Using friendly telemetry and estimated sound reports, explicit turns toward possible sounds worsened delayed safe-hit Brier from .17414 to .17428. Staging the forecast with personal health and equipment gave .17405 vs .17480 for direct. In a separate 3,182 smoke-screen player pauses, five-second untraded death Brier improved from .154723 to .152701 with outside angles and .151035 with motion. The full gain was .003688 [.001553, .005752]. Reversed motion scored .152890. Among deaths studied for shared smoke, 31/95 were traded with a teammate screened against the eventual killer vs 42/434 otherwise. Knowing the killer is retrospective. Forecasting trades directly from shared screens remained uncertain.

All intervals use series resampling with fixed forecasts. Panels overlap and selection uncertainty remains. Development only. Run benitoitebank and benitoiterays on the prior Anatase and Brookite inputs, then net, score, cross, check, all, win, audit, calls and deck with the same prefix and 16.py suffix. Value, view and cue run separately. Both reserves stayed closed.

## Iolite | Getting to the objective and surviving the next duel

On 1,808 first eligible decisions half a second after a gun death, T-win Brier fell from **.186116 to .182878**, gain .003238 [.001166, .005321]. Fit a regularized model on ordinary development clocks in training demos, then update at distinct post-kill clocks. Include live health, numbers, gear, time, site access, plant and defuse timing, present and projected angles. Kit and C4 inventory was sampled at the kill. The planter position approximates the planted bomb.

- Adding objective access to the material model improved .186842 → .183762. Adding current angles reached .182516. Projecting them further did not help. Reassigning carrier and kits among living teammates showed no clear cost. The evidence supports general access and time pressure more than precise assignment.
- The exploratory Pressure variant included first-read interactions with time, aim and team resources. It scored .181877, gain .004239 [.001902, .006615] over Benitoite. Gains were .004953, .005404 and .004230 across team, map and player-clean refits. It forecast 45.5% T wins vs 44.2% observed. At all 9,020 distinct clocks it scored .128448 vs .133963. Excluding imminent deaths within half a second retrospectively left .183695 vs .188162. The contribution of aim alone there was uncertain.

### A shooter has to live long enough to fire

Keep the original 14,865 oriented decisions. Predict each potential victim's five opposing gun killers plus no kill in successive windows ending at ticks 31, 63 and 192. For each kill allow 96 ticks for a different teammate to shoot the killer dead and survive the reply tick, including replies past tick 192. This counted 1,142 trades on 9,450 overlapping gun deaths. Of 6,121 losses at 1–3 seconds, 5,385 went untraded and 3,191 of those had no previous death at the table since the read. Summed Brier over ten slots differs in scale from win Brier.

- On exact 1–3 second untraded kills, integrating the timing and reply sequence beat a direct head .648029 vs .649957, gain .001928 [.001141, .002707]. Training only the sequence vs only direct gave .648163 vs .649936. Static projection cost .006007 and omitting pressure from other opponents cost .001307. Half-length training cost .002382.
- One second of seven movement and event intervals gave little extra. Attention scored .647881, mean pooling .647523. Shuffling timing, rotating histories among active teammates or dropping recent pulse channels gave inconclusive delayed gains. Removing history pulses worsened trade Brier by .000233 [.000067, .000395] in one exploratory comparison. The zero-history control used the same expanded input width. The original static forecast reproduced exactly at saved precision. The expanded zero model differed by up to .002902 in individual probability.
- The timing model worsened squared error in the **difference** in delayed untraded deaths between teams from .383783 to .386216. To address this, multiply a shooter's later kill odds by their predicted survival against enemy gunfire through preceding windows. This improved the imbalance score to .384659, gain .001557 [.000855, .002403]. Penalizing team imbalance as well reached .383851, essentially tied with direct. Survival weighting alone improved individual delayed Brier to .647210, beating rotated shooter survival by .000986 [.000602, .001362]. This approximates dependence between players.
- Putting expected kills, trades and later losses into the Benitoite win regression gave .185944 at first reads, or .185729 with shooter survival. Both comparisons to .186116 remained uncertain. Actual future events scored .167831 in hindsight. Test the new objective model as the next baseline.

### What can a teammate anticipate?

On 46,321 quiet player snapshots, adding estimated sound directions improved contact Brier from .06781 to .06631. The gain for taking damage before firing with under .25 s of prior estimated sight was only .000006 [−.000018, .000031]. When a gun cue aligned within 25°, contact occurred 20% of the time vs 7% with every cue over 60° away. This is an association with engagement. It cannot establish hearing.

A separate two-second return study found trades on 58/236 shared smoke cases vs 85/990 others. Prior membership worsened six-state Brier from .167471 to .169288 given current geometry. Updating movement and sight a quarter second later improved .157646 → .149565 over updated action records alone on 1,186 unchanged-roster clocks. The 31 correct named calls out of 70 had median lead .20 s.

Series intervals hold predictions fixed. Development panels overlap. Secondary choices incorporate exploratory comparisons. Both reserves remained closed. From Benitoite inputs run iolitebank, grid, net, att, life, score, check, audit, win, calls and deck with iolite prefix and 16.py suffix. Cue, view and value are independent analyses.

## Sugilite | Which teammates will move together?

Predict each living player's movement and survival, then combine those probabilities to forecast a group action. At 14,865 half-second decisions after a gun death, **coordinated advance Brier fell from .909914 to .871623**. The improvement was positive in all 61 series. At the first decision in each of 1,808 rounds, the gain was .025163 [.018249, .032148]. Scores sum ten individual squared errors and have a different scale from round-win Brier.

The preplant target is the site with greater combined T proximity at the pause. Use exponential weights on approximate route distance with scale 700. After a plant use straight-line distance to the bomb marker. Score movement at 1.5 seconds or the last available sample, including deaths through the horizon. Only 233 of 9,020 distinct decisions had shorter observations. Of 60,583 live player observations, 20,142 advanced, 13,882 advanced alongside another player and 1,096 joined an ally near the objective.

| Action for a named player | Direct head | Combined forecast | Strict gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Advance with an ally | .909914 | .871623 | .038291 [.034556, .042188] |
| Join within 600 units | .090153 | .085391 | .004762 [.002980, .006585] |
| Join with an opponent also present | .041178 | .035855 | .005323 [.003581, .007214] |

The primary Join gain was .005502, .005318 and .005459 across team, map and player-clean refits. Separate direct-only training also lost .004097. Taking away learned team summaries actually improved Join to .082268. The final probability still combines all individual forecasts. Assuming conditional independence, multiply the player's chance of entering the area by one minus the product of their teammates' chances of being absent. Apply the same idea to advancing together. The direct heads share the start-state eligibility masks.

Removing recent motion cost .135147 on paired advances and .005433 on Join. Giving players another living teammate's route and movement history cost .051988 and .020269. Reversing selected motion signs before refitting had mixed effects. A learner can invert a systematic sign change. Swapping the focused site for the other site cost .008579 on Join. Removing opposing edge inputs cost .002534. Sound ablations gave no stable improvement. Route change is an estimate and can jump at nav boundaries. Require actual displacement as well. These outcomes say nothing about shared intent.

### Does moving together improve predicted round odds?

Reproduce Iolite Pressure, fit a logistic update with observed events on training folds and substitute held expectations at scoring. On first decisions, Brier was .181877 for Pressure, .181803 adding losses and trades, .182444 adding movements alone and .182332 with both. The joint gain interval [−.002406, .001519] spans zero. Giving the model future outcomes in hindsight scored .162632. Counts substituted before the sigmoid can miss dependencies between players and sites.

- Adding objective and role features to the survival model improved the squared error in net untraded losses at 1–3 seconds from .384647 to .381077. The individual comparison at matched input width was .646533 → .645418, gain .001115 [−.000161, .002381]. Even basic distance and time were competitive. The pulse removal cost .000443 on this task.
- On 7,997 distinct preplant clocks, 2,984 led to a plant at the focus, 502 at the other site and 4,511 to no plant. The model shared a player encoder across the two sites and averaged win odds over the three possible outcomes. At 1,777 first preplant reads the full plant Brier was .479717 vs .477173 with route history changes disabled. T-win Brier was .198889 through plant outcomes vs .200240 for its direct head. Neither difference was reliable.
- A separate geometry study favored the site closer to the known carrier when available. Testing access and coverage there failed to improve first-read odds. Using the opposite site gave .180867 vs Pressure .181877 with an interval spanning zero. Combining both sites improved forecasting an alternative plant .098173 → .095176, gain .002997 [.000688, .005441]. The different focus rule changes the label.
- At 5,329 separate preplant pauses, team smoke counts and recent flash recipients improved the chance of supported C4 access in five seconds from .095835 to .095269. Earlier plants counted as successes. Detailed utility along routes gave little further evidence. In 4,469 postplant CT pairs, projecting movement helped forecast a 300-unit advance by a trailing CT with the front CT holding, .08435 → .07862. The primary paired occupancy test was uncertain.

All studies are development only. Intervals condition on fitted predictions and omit model selection. Run sugilitebank, net, move and plant, then score, check, plan, price, calls and deck, all with sugilite prefix and 16.py suffix. Cue, value and view run separately. Both reserves stayed closed.

## Kornerupine | Who gets to the bomb with help?

At 7,997 distinct preplant pauses, use Sugilite inputs through the half second after a gun death. At least one quiet pair qualifies. Score all ten slots including zeros for dead players. Sum squared errors per pause. On 1,777 first reads, estimating plant destination or absence, individual survival to plant, proximity and then support reduced support Brier from **.831447 to .818224** against an independent head on the same encoder. Series gain .013223 [.007944, .018491]. Gains on team, map and player-clean refits were .014826, .017284 and .015154. Separate direct role training scored .837069.

Support means that at completion both the named player and a teammate are alive within 750 straight-line units of the marker. A canceled approach scores zero. We use observed plant coordinates only in labels. A wall may separate nearby players. This measures occupancy, with no guarantee of a trade angle.

- All high-confidence support calls named a T. A subsequent audit attributed .009541 of the .013223 gain to Ts other than the trigger-time carrier. Rotating forecasts among those players alone cost .032293 [.025189, .039293] despite preserving team totals. The live carrier contributed .002673. CTs contributed .001009 [−.000153, .002452] with only 186 positives in 8,106 live slots.
- Cycling C4 and kit features before training cost .008317. Removing recent differences in route distances improved by .002023 with an interval spanning zero. Removing shot and step reports improved by .002687 [.000313, .004980]. No support here for a sound response mechanism.
- Survival to plant improved 1.600915 → 1.578556. Gun contact within five seconds after plant improved .461360 → .458123. Clean first damage with survival improved .202145 → .201488. Contest and traded deaths did not improve. The latter requires gun death in five seconds then a surviving ally killing that shooter within 96 ticks.
- A second model fit counts of survivors on both sides at each possible plant. Collapse to T ahead, level or behind on each site plus no plant. First seven-way Brier improved .595246 → .587685 vs the grouped head, gain .007560 [.003906, .011451]. Independent counts conditional on site worked as well at .585640. Integrated T-win Brier .194498 vs .195314 direct was uncertain.

### Can these probabilities improve the stronger win model?

Keep already planted reads unchanged for the 1,808 first-read comparison. Adding the seven observed states in training and averaging the resulting win probabilities over forecasts **hurt** Pressure, .181877 → .184958. Averaging before the sigmoid scored .185591. Plugging the expected differences in individual outcomes into the logit scored .188665. Actual future states scored .122111 in hindsight only. Better predictions of intermediate states need to beat what current strength already tells us.

The separate site mixture scored .181855. Exploratory Anchor, simplifying plant occurrence and no-plant pricing, scored .180948 with gain [−.000233, .002125]. Alternate-site geography is sensitive to landmark definitions. Next isolate plant denial and timing, including rounds won by elimination without a plant.

At 4,892 carrier approaches, post-smoke motion failed the primary ten-second control test. An exploratory two-stage forecast of supported access by +5 s and plant there by +20 s improved .071305 → .070453 [.000262, .001472 gain]. Early plants count. Carrier alone nearly matched the result. At 2,735 quiet postplant CT pauses, fresh movement vs older movement gave .12670 vs .12690 for a second CT acting after contact. This difference was uncertain.

Development only. Intervals resample series with fixed predictions and omit search. Run kornerupinebank, net and count then score, audit, check, price, calls and deck with kornerupine prefix and 16.py suffix. Cue, view and value are separate. Both reserves remained closed.

## Danburite | Can defenders get there in time?

The best win signal came from splitting a round into plant, T win without plant and CT win without plant. Model the value after planting separately. Adding nearest-opponent gaps to this approach yielded **.180128 first-read T-win Brier vs .181877 for Pressure** on 1,808 rounds. The exploratory Coarse gain was .001749 [.000345, .003277], positive in 38/61 series. Team, map and player-clean refit gains were .001479, .001769 and .001722. The improvement across all 9,020 pauses was inconclusive. The primary Resolve model scored .181064. These fixed-fit series intervals omit selection uncertainty. Keep the result provisional.

### Where does the timing model help?

At 7,997 distinct preplant pauses 32 ticks after a gun death, 3,486 led to plants, 702 to T wins without a plant and 3,809 to CT wins without a plant. Resolve at plant completion or round end. We cannot distinguish canceled plant attempts from rounds where nobody tried. One prior audit found no begin or abort events in 35 development demos.

- Five windows ending at 3, 8, 16, 32 seconds and round resolution gave .570862 four-way Brier on 1,777 first preplant pauses vs .573355 direct, inconclusive. The four classes split planted outcomes by winner too.
- Predict the first victim of opposing gunfire before plant within eight seconds, then a trade within 96 ticks. Trades require another teammate to kill the shooter by gun and survive that tick. Ties share credit. Ten named untraded risks plus none scored .654084 vs **.651067** for the shared direct head. Removing opposing pressure cost .047851. Repeating current rays in place of movement projections cost .010475 [.004934, .016204]. Cycling risks among living teammates cost .180602.
- Extending Pressure with observed paths in training and averaging over forecast victims, replies and no-loss outcomes scored .182137. Using hindsight scored .162581. Most of that retrospective advantage remained with victim identities randomized within side.
- On shorter fits, adding motion and turns relative to earlier shot and step emitters improved delayed untraded Brier .435631 → .434432 [.000250, .002158 gain]. The benefit failed to transfer reliably and earlier turns worked about as well. These features use spectator positions.
- Separately, assigning a potential step report to the defending teammate near the corresponding site improved CT rotation Brier .08543 → .08501 on 59,570 candidate pauses. With four seconds of movement history the gain was .00015 [.00004, .00027]. In 1,338 matched quiet situations with one potential listener, other CTs rotated toward that player's closer site 16.4% vs 7.9% in reverse. Shared tactical context could explain both events. No direct evidence of hearing or communication.
- On 1,576 supported carrier approaches, forecasting a CT gun hit on the group in five seconds and no same-site plant within 15 seconds improved .098220 → .096575 with CT arrival and plant timing. The primary named defender result was uncertain.

Development only. Run danburitebank, net, fight and sense before score, check, price, audit, calls and deck with danburite prefix and 16.py suffix. Value, view and cue run separately. Neither reserve was opened.

## Sinhalite | Who answers the kill and recovers the C4?

At the preplant pause half a second after a gun death, 723 verified carrier drops remained open. Another T collected within the following five seconds in 178 cases. Predict the five possible retrievers plus nobody within five seconds. Across 61 development series, training on movement, survival and gun responses on all 7,997 preplant clocks improved the neural model from .334989 to **.320934** summed Brier, gain .014054 [.005854, .022837]. Gains on held teams, maps and player-clean refits were .010872, .008286 and .011227.

- Removing approach velocity from the added relationships cost .009048. Repeating current sightlines instead of projecting player motion cost .010560. Reassigning the added features to a living teammate cost .045728. Shooter geometry alone scored .379686. Marker geometry alone scored .321657. Sound and smoke ablations were inconclusive.
- Distance alone scored .340272, adding movement and basic state .321179, and including nearest-enemy pressure .317249. The joint model did not reliably outperform this simpler baseline. Its direct pickup head also matched it. These are development comparisons with repeated rounds and fixed-fit series intervals.
- Across 1,777 first preplant reads, adding geometry to the shooter and casualty improved named clean return damage from .144000 to .141472. Just the shooter block achieved .141463. The direct head scored .141736. Clean means gun damage to the shooter before taking gun damage from that shooter and surviving three seconds or round end.
- On 1,697 first reads with a live shooter and surviving rivals, the ten-player forecast improved the probability of a return kill in 1.5 seconds from .087831 to .073087 against a logistic baseline using Coarse inputs. Translating the difference into round odds via fitted conditional prices scored .180317 vs Coarse .180128 on all 1,808 first decisions. For clean damage, approximating independence across helpers gave .180288. Hindsight alone reached .177652.
- The primary Pocket model with added isolation and helper coverage scored .180710. Exploratory Arrival used nearest-opponent distance only to estimate plant occurrence and scored .179950 vs Pressure .181877. Its gain over Coarse was only .000178 [−.000034, .000395]. The additional benefit over Anchor shrank sharply when excluding Dust2.
- In a separate 868-drop analysis from the death tick, 229 recovered within five seconds and 58 of those players planted within fifteen. On supported approaches the same player recovered and planted in 11/41 traded and 5/112 untraded cases. Opportunity and position differ across groups.
- In 762 quiet defender comparisons with one potential step listener, the listener took gun damage 1–10 seconds later 26.9% of the time vs 4.9% for their partner. The distant CT rotated in 234 cases. In 101 the listener was hit. Only two of those showed the specified mover reaching or answering the threat in time, with seven incomplete tracks. Demo estimates cannot prove hearing, communication or benefit from rotating.

Both reserves stayed closed. Run sinhalitebank, net and pick, then score, check, calls and deck using the sinhalite prefix and 16.py suffix. Value, cue and view are standalone. Price uses the value module and net forecasts.

## Petalite | Who can reach the same attacker in time?

At 7,997 preplant decisions, open a separate five-second clock for each living player. Track their first opposing gun hit and give a teammate 96 ticks to damage that specific shooter by gun. A reply can occur after the victim dies. Of 10,994 first hits with a unique shooter, 1,608 had a reply and 498 had a reply with the victim alive through the window or round end. Each clock counts separately. Eight ambiguous first shooters were scored as no unique hit.

On the 1,777 first preplant decisions, **predicting the shooter before assigning a responder** improved summed six-way Brier from .550965 to .544156, gain .006808 [.003822, .009742]. The six options are five roster slots and no reply, excluding self through masking. Sum over victims with teammates. Gains on team, map and player-clean refits were .006817, .007130 and .008197. The direct comparison uses shared inputs and pools across attackers.

- Giving the entire response probability to the nearest teammate cost .008772. Cycling it among available allies cost .019593. Removing the link between the helper and this specific shooter cost .002038. On the smaller subset with actual responses, the conditional naming gain over direct was uncertain. Forecasting whether the victim also survived showed little improvement.
- The timing model forecasts first hits in four windows and a reply given each possible shooter. For an unanswered first hit at 1–5 seconds, summed ten-player Brier was .759990 vs .762764 direct. Repeating current rays instead of projecting movement cost .006213. Removing other-player pressure hurt the broader unanswered-hit score by .009132.
- With only friendly telemetry and estimated anonymous cues, keeping step reports with the right listener improved delayed unanswered hits from .806506 to .803582. The gain interval was [.000016, .005728]. Team, map and player-clean refits agreed. Removing both anonymous sound channels cost .008879. Keeping counts without bearings was competitive. On the full spectator model, adding listener summaries gave no improvement. A demo event cannot establish hearing.
- On 2,524 quiet reciprocal CT pairs with one potential step listener, 10.0% of listeners took gun damage at 1–5 seconds vs 5.1% of partners. Of 589 distant pairs with pressure and complete tracking, 67 closed to 500 units at least half a second before the hit. Only ten helpers damaged the attacker and three listeners survived two seconds with such support.
- On 15,383 separate quiet preplant pauses, adding ally readiness and aim improved prompt discharge .031611 → .031155. The shared-lane model failed to improve exact victim and responder forecasts. Any gun discharge counts for the first task.

### Round price

Keep Arrival. Across 1,808 first decisions the projected exposure and reply adjustment scored .180715 vs .179950. Using future counts in hindsight yielded .160077. A separate time-to-cover model scored .180380. Movement projections did help rank the exact killer and victim with at least half a second of warning, 8.24% → 9.62%. Wrong-helper controls were similar.

All estimates are development only. Series intervals condition on fixed forecasts and omit search. Both reserves remained closed. Run petalitebank, net, triad, ear and plus before score, check, audit, compare, price, calls and deck, using the petalite prefix and 16.py suffix. View, cue and value are separate.

## Scheelite | Does an ally reach the nearest opponent first?

Across 7,997 preplant pauses, start one race per living player V against their closest living opponent A by 3-D distance. Whoever takes opposing gun damage first over five seconds loses that race. Predict the scorer among ten players plus neither. Count simultaneous or unresolved first events with neither. A teammate can hit A while V stays alive and free of opposing gun damage for another 96 ticks or through round end. Call this sequence safe. V and the teammate may have completely different opportunities.

**The closest enemy often made a poor proxy for danger.** Among 53,933 races with an ally, teammates hit A first 10,637 times. In 9,780 of those races A lacked a clear unsmoked ray to V at all six projected samples through 1.5 seconds. Those 9,780 observations included only 4,252 unique damage records. Restricting to a ready unflashed rival projected within 30 degrees of aim left 2,911 races. Teammates struck first 409 times and V stayed safe in 330. These observations cannot establish protection.

### Forecasts

Sum Brier over eligible players at 1,777 first decisions. Development series intervals hold fits fixed and omit model search.

- First scorer scored 3.816314 vs 3.826798 direct, gain .010484 [−.002622, .022777]. Projected motion helped against frozen rays by .077514 [.044903, .110222]. Team, map and player-clean gains were .066165, .072058 and .061662. Independently composing Petalite hit probabilities cost .034756. Removing readiness and flash cost .028180. Ignoring smoke cost .021244 with uncertainty crossing zero.
- In shorter matched fits, sharing V–A geometry across all candidates helped .005510 over blank and .009509 over the next ally’s geometry. Use these fits for direct safe comparisons since they enforce helper eligibility in both heads. Safe with first damage at 1–5 seconds improved .758354 → .745462 versus direct. All four refits agreed. Most successes involved no immediate projected threat.
- Under shared friendly telemetry, assigning estimated footsteps to the right listener improved helper identity Brier from 2.597709 to 2.579699, gain .018010 [.009556, .027095]. Removing both anonymous audio channels cost .032524 and removing the estimated sight flag cost .024237. Older cues and counts alone were competitive. Direct naming scored 2.576300. Hidden spectator inputs reached 2.079616.
- Of 575 quiet first decisions with one CT facing a possible step, that player fired first after a clean second in 100 cases vs 57 for the partner. Deaths after that lead within five seconds were 56 vs 21. The association concentrated among players already facing that way. Demos cannot show actual hearing.
- On 15,383 separate quiet pauses, estimating early silence and adding weapon family and recent shots helped identify the first shooter at 1–3 seconds, .217706 → .216237. Step and turn features failed. Only 21 of 63 correctly called shooters dealt first gun damage within two seconds.

### Win forecast

Keep Arrival for first decisions. Repricing the races scored .179813 vs .179950 and reversed on team and player-clean refits. The primary Screen test also failed. An exploratory adjustment isolating which team gets the next gun kill at fixed encounter probability scored .179803 with an uncertain first-read gain. Across 9,020 pauses weighting each round equally, Direction improved .120737 → .120577 [.000049, .000273 gain]. All transfer panels gained. Test the later decisions separately before adoption.

Both reserves closed. Run scheelitebank after Petalite, then net, ear and line before score, audit, compare, check, calls, deck and price with the scheelite prefix and 16.py suffix. Value, view and cue are independent.

## Apatite | Who gets the next gun kill, and does the lead last?

### Round winner

Reproduced Arrival and Scheelite Direction. Blend the projected killer-side odds from Direction and a network over all 50 ordered opponent pairs in equal parts. Keep encounter frequency and conditional survival fixed. Learn the win adjustment from training outcomes only. Already-planted predictions remain unchanged. Each round gets equal weight within the specified set of pauses.

| Strict development | Rounds | Arrival | Direction | Blend | Blend gain over Direction, paired series 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| First decision | 1,808 | .179950 | .179803 | .179802 | .000001 [−.000308, .000297] |
| Later decisions, primary | 1,797 | .105956 | .105793 | .105689 | .000104 [−.000042, .000249] |
| All decisions | 1,808 | .120737 | .120577 | .120493 | .000085 [−.000055, .000220] |

Against Arrival the exploratory all-decision gain was .000244 [.000090, .000393]. Team, map and player-clean gains were .000240, .000257 and .000256. The additional gain over Direction is uncertain. At later reads with no death in the next half second the blend beat frozen projections by .000067 [.000014, .000124]. This cut uses hindsight.

A separate approach predicted survival before killer side. It scored .105749 later and worsened on first reads. Among 2,431 later fights with a surviving killer, killer-side Brier improved .210932 → .207678. This retrospective finding motivates learning whether a lead persists.

### The next three seconds

At 7,997 preplant pauses, predict a single first opposing gun kill in three timing bins, who survives another 96 ticks or to round end, and a gun trade by a different teammate surviving the return tick. Four tied first events count with no unique kill. There were 3,598 unique-winner observations representing 3,308 distinct kills. Killers survived in 3,154 observations and 436 were traded.

- Explicitly matching a helper’s projected aim to the opponent threatening the shooter failed the main first-pair test, .508804 vs .508108 blank at 1,777 first decisions. Cycling that target was also competitive. Adding prior shots, damage by pair, ammo and movement changes did not transfer reliably.
- Freezing motion projections cost .014046 [.007633, .020333] on the 51-class score. Ignoring smoke cost .011042 and removing weapon readiness and flash information cost .003694. Predicting the timing and trade sequence improved exact untraded pairs at 1–3 seconds, .349556 → .337871 vs the direct head and .347158 for separate direct training.
- In the friendly view, each side predicts its own killer or victim or neither from shared telemetry and estimated reports. Keeping step cues with the correct listener improved average eleven-way Brier from .576590 to .573648 [.001094, .004941 gain]. All refits agreed. Removing anonymous audio cost .014663, older reports .006350, counts alone .003830 and removing estimated sight .017685. The observer scored .481076 with access to hidden information.
- Among 381 first turns into a possible new step direction, 99 had a qualifying exchange 1–5 seconds later. The pair dealt damage first in 60 vs 49.2% expected. Only 46 exchanges involved an original emitter. Turns gave no reliable overall win improvement.
- On 15,383 quiet pauses, modeling the initial silence separately improved named killer Brier .222933 → .219984. Integrating first damage and conversion improved .220005 → .219538 with weapon history, yet named only 69/344 correctly at 20%.

Development only. Intervals condition on fixed predictions and omit search. Both reserves stayed closed. Run apatitebank, net, ear and burst before score, audit, compare, calls, deck, price and review using the apatite prefix and 16.py suffix. Value, cue and view are independent.

## Lazulite | Does the opening side keep a manpower gain?

Count all deaths from the pause through five seconds or round end. A team gains if it loses fewer players during that interval, even when it still has fewer alive. A retained kill requires the side with the next opposing gun kill to gain. A trade requires a different teammate to kill that shooter by gun within 96 ticks and survive the return tick. This clock can extend past five seconds.

Across 7,997 distinct preplant decisions, 4,544 had a unique first gun kill, representing 4,171 distinct kills. Five first-tick ties counted as unresolved. The opening side gained in 3,648 cases. **A trade and a team gain can coexist.** The opening side gained on 128 of 518 traded kills. On 498 of the 4,017 kills where the shooter survived the reply window, their side failed to gain.

### Forecasting the exchange

First decisions across 1,777 preplant rounds. Pair Brier sums over 50 ordered edges plus neither.

- For an exact retained pair at +1 to +5 seconds, forecasting engagement time and conversion scored .451359 vs .463904 direct, gain .012545 [.008585, .016344]. All three transfer refits agreed. Freezing movement projections cost .005214. Rotating shooter or victim cost about .0227 each. Removing the separate survival branch slightly improved the result. Extra summaries of teammate pressure did not help.
- For a retained pair with at least one full second before any gun discharge, opposing damage or death, predicting the quiet second first scored .205506 vs .214985 direct and .214740 separately trained direct. The gain against the original sequence model at .207416 was uncertain. Freezing movement cost .001250 [.000237, .002278].
- With shared friendly telemetry, anonymous sound estimates improved imminent action Brier .185190 → .175178. Removing the estimated screen flag cost .010186. Assigning steps to the right listener helped identify participants on delayed gains by .001000. No clear step assignment gain remained under the quiet-second requirement. Reports cannot establish perception.
- After fresh injuries, adding helper turns toward estimated gunfire improved five-second exchange Brier by .000916 [.000522, .001330]. Of 498 first quiet realignments, 189 helpers exchanged damage with the original shooter vs 146 expected. Only 79 had a full second before their own action. No reliable win gain emerged.
- On 15,383 separate quiet pauses with a two-second warning target, navigation helped time a retained kill, .116267 → .115302. Reversed motion worked similarly. Route separation deserves a cleaner test.

### Round winner

Pooling all edges and integrating possible first kills improved three-way gain Brier from .516559 to .509409. Simply integrating win odds over these gains worsened preplant win Brier from .192373 to .194822. Instead, adjust Arrival using only the shift in which side gains at fixed encounter probability, then average with Apatite.

| Strict development | Apatite | New blend | Gain over Apatite with 95% series interval |
| --- | ---: | ---: | ---: |
| Later decisions, primary | .105689 | .105626 | .000063 [−.000094, .000228] |
| First decision | .179802 | .179585 | .000217 [−.000134, .000563] |
| All decisions | .120493 | .120395 | .000097 [−.000055, .000262] |

Each round gets equal weight. All-decision gains against Arrival were .000342 [.000092, .000588], .000340 on teams, .000318 on maps and .000407 on player-clean refits. Improvement over Apatite remains uncertain. The separate survivor HP test helped HP forecasts but barely changed win scores.

Fixed forecasts, intervals omit search, development only. Both reserves stayed closed. Run lazulitebank after Apatite, then net, pool, ear and gate before score, check, audit, compare, calls, deck and price using the lazulite prefix and 16.py suffix. Value, cue and view run independently.

## Cerussite · Which fight can each player reach?

At the same forecast of when a fight starts, route barriers improved the ranking of which two opponents meet. Across 15,383 previously quiet development pauses, 1,163 had two further quiet seconds and a unique first opposing gun kill by five seconds. The top unordered pair was correct 510 times vs 467 with height, movement, aim and projected visibility alone. Summed Brier across 25 pairs and none fell from .140549 to .140195, gain .000355 [.000238, .000481]. Team and map refits each gained .000368. Removing Nuke still gained .000268. Frozen and reversed projections nearly matched forward motion.

### Does the first hit predict who keeps a gain?

The separate ten-player GPU experiment covers 7,997 preplant pauses. Each player's directed route to every other live player is estimated at three past or present ticks. Fall back to straight range when either nav center is over 180 units away or no path exists. Forecast the first shot, opposing damage or death in ticks 1–31, 32–63, 64–127, 128–320 or later. For each interval, predict the first opposing gun damage pair, then a kill in the same direction, in reverse, or through another sequence. Sum across possibilities. No future pair enters the inputs.

A correct retained pair names the first opposing gun killer and victim by five seconds and requires fewer deaths on the killer's side by then. The two-second task also requires no action through tick 127. Of 1,271 pauses with first action at 128–320, 799 had a unique first gun damage pair. The first kill repeated it 483 times and reversed it 107 times. In total 599 had a retained pair.

| Strict first decision in 1,777 rounds | Brier across 50 pairs and none |
| --- | ---: |
| Direct forecast trained alone | .108541 |
| Direct forecast trained alongside the sequence | .108961 |
| Action timing and kill conversion without explicit hit reversal | .104575 |
| Full sequence | .104541 |

Gain against standalone direct was .004000 [.002929, .005079], with .004077 on team, .003854 on map and .003466 on player-clean refits. Explicit hit conversion added an uncertain .000034 [−.000339, .000394]. For the one-second target, the simpler Gate scored .204269 vs .205045 for straight distance. Rotating route features to another live opponent cost .001561 [.000129, .002909]. Holding routes fixed scored .204228. Freezing projected lines cost .001644.

### Team cues, trades and round outcome

- With shared friendly telemetry, adding anonymous shot and step flags using the mean of straight and route distance improved first-second action Brier from .174749 with straight flags to .173114, gain .001635 [.000498, .002790]. Team and map gains were .001709 and .001640. Removing the estimated screen flag cost .009531. Reassigning the extra flags among living teammates cost an uncertain .000453. These proxies cannot establish what anyone heard.
- Across 13,685 injuries and 40,073 candidate helpers, adding distance to a reachable clear line to the injury improved summed first-responder Brier from .201804 to .201268. Gain .000535 [.000244, .000810]. Static rays omit smoke and moving doors. Short access also predicts exposure.
- Given the actual kill pair and an observed trade, route distance identified the responder in 77.0% of 385 cases vs 74.3% for straight distance. The difference was uncertain. Forecasting the entire trio in advance hit 118 of 8,545, only 90 with a second of lead.
- Keep Lazulite for round wins. Across preplant pauses the pooled three-way manpower forecast worsened from .510483 to .513847 with routes. On later decisions weighted equally by round, route blend scored .105677 vs .105651 with straight distance and .105626 for Lazulite. Route gain over straight was −.000026 [−.000085, .000032]. A separate helper support adjustment also failed to improve wins.

Paired 95% series intervals condition on fixed development predictions and omit search. Both reserves stayed closed. After Lazulite, run cerussitebank and flow, then net, pool, phase and ear before score, check, compare, audit, price, calls and deck. Use the cerussite prefix and 16.py suffix. Cue, view and value run separately.

## Cassiterite · Who fights after the first kill?

Modeling the first gun kill before predicting the next one cut second-pair Brier by 4.1% against a separate direct model. This is a spectator forecast from the same pause, before either kill. Among 7,997 preplant decisions, 4,544 had a unique first opposing gun kill within five seconds. Of these, 1,969 had a unique second kill in time. Keep all pauses in scoring, with a null category for no qualifying sequence.

| Second killer and victim, first decision in 1,777 rounds | Direct | Sequence | Gain with 95% series interval |
| --- | ---: | ---: | ---: |
| Strict | .445578 | .427298 | .018279 [.013139, .023547] |
| Teams | .443800 | .423512 | .020288 [.014682, .025914] |
| Maps | .440172 | .424456 | .015716 [.010447, .020970] |
| Player clean | .445437 | .426002 | .019435 [.014013, .024834] |

The model integrates over 50 first pairs and three kill times, excludes the first victim, and sums over possible second pairs. It estimates trade completion, initial shooter survival and which side loses fewer players. The direct head on the shared encoder scored .449474. Predicting whether a second event occurs improved binary Brier .154602 → .141867. Reassigning second shooters or victims cost .022938 and .021927. Freezing projected rays cost .002211. Explicit repeat and counterfire terms added an uncertain .000447. The exact trade gain over direct was uncertain too. Some of the sequence benefit may simply come from learning when two kills are possible.

With only the five teammates' shared telemetry and anonymous cue estimates, second-role Brier was .451552 vs .451352 direct. Removing sound and screen estimates together cost .018516 [.012409, .024701]. Reassigning the extra route-based sound flags cost an uncertain .000887. Giving the observer both sides' positions improved the equivalent role score to .409860. Advice based on a player's view cannot assume that information.

### What line access changes

- At 188,480 directed live matchups, 5,454 had a direct torso ray and 181,724 more had a reachable candidate among 30 sampled nav centers. First-pair Brier improved from .616919 to .612470 against a blank block with gain .004449 [.001130, .007848]. With a full quiet second and a required player gain, the primary comparison worsened from .204207 to .204893. Extra summaries of backup and exposure gave no clear lift.
- On 15,383 separate pauses after a quiet second, include smoke and sample reachable eye rays in eight directions. With identical timing predictions, the top unordered pair was right 542 vs 513 times among 1,163 qualifying kills after two further quiet seconds. Summed Brier including none improved .139134 → .138868, gain .000265 [.000134, .000389]. Team and map gains were .000283 and .000273. Direction given the pair barely changed. Joint timing and pair Brier improved .139236 → .137428.
- Over 7,997 pauses, projected cover improved three-second trade Brier .043144 → .042652 against proximity. Discounting exposed positions added little. Across 2,100 injuries with several nearby responders, ranking helpers by clean reply probability minus unanswered damage risk selected 173 unanswered hits vs 266 for predicted engagement. Clean replies were 204 vs 208. No durable gain was established. These are associations among observed plays.
- Keep Lazulite for round wins. Pricing line access via the pooled five-second gain model scored .105630 on later decisions weighted equally by round vs .105685 with blank features and .105626 for Lazulite. Gain over blank was .000055 [−.000015, .000125] and reversed on maps. The new two-kill forecast still needs a separate win test.

Fixed development predictions across 61 series. Intervals omit model selection. Both reserves stayed closed. After Cerussite, run cassiteritebank and flow, then net, pool, next and ear before score, check, price, compare, audit, calls and deck. Use the cassiterite prefix and 16.py suffix. Cue, value and view run separately.

## Chrysoberyl · Does the model know who fights second?

Give both models the same predicted probability of two kills, then let each distribute it over the 50 possible second pairs. Across the first preplant decisions in 1,777 development rounds, Cassiterite Chain beat direct prediction .427298 to .431265 in summed Brier, gain .003966 [.002261, .005716]. Gains transferred to teams (.005136), maps (.004792) and player-clean refits (.004562). Among 539 actual sequences, Chain named the second pair 101 times vs 85 direct. The hit-rate difference was uncertain even though the probability scores improved.

- Most of the original .018279 gain came from estimating whether two kills would happen. Learning two successive event probabilities improved on one by .001682 [.000129, .003249]. At a common rate their pair scores differed by only .000067.
- A direct model that discounts both players by their predicted chance of being the first victim scored .430254. Using another teammate's risk scored .432613. The sequence model still gained .002955 [.001684, .004266] over the discount.
- With an explicit quiet-second branch, allowing the dead player back into the second fight worsened ordinary second-pair Brier by .011457. Freezing projected lines cost .003360 and ignoring smoke cost .003025. The learned interaction between two fights gave little extra benefit. For a second pair after a quiet second, sequence scored .088848 vs .089979 direct, gain .001131 [.000560, .001689]. Only .000117 remained at a common event probability.
- With friendly telemetry, the second role after quiet scored .090146 vs .090563 direct. Removing screen and anonymous report estimates cost .025533 for immediate action, with little effect on this quiet role. The estimates cannot prove perception.
- On 15,383 separate quiet pauses, modeling damage first gave no clear improvement. Given the observed pair and first hitter, equipment improved conversion Brier from .12668 to .12238. Reassigning gear to teammates cost .00366. This diagnostic depends on facts unavailable before the hit.

### From two kills to a round win

Condition five-second player gains on whether the first killer's side scored again, suffered a reply or had no unique follow-up. A sustained gain requires the opponent to have lost more players at every tick from seconds three through five. At first decisions net Brier improved .514135 → .512385 versus pooling continuations, with uncertainty spanning zero. Across all 7,997 preplant reads, sustained-gain Brier improved from .417229 direct to .411362 with gain .005867 [.002606, .009208].

| Strict round-weighted win Brier | Lazulite | Two-kill blend | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| Later, primary | .105626 | .105590 | .000036 [−.000093, .000165] |
| First | .179585 | .179678 | −.000093 [−.000393, .000227] |
| All | .120395 | .120376 | .000020 [−.000110, .000157] |

Later gains were positive across the three transfer refits with intervals crossing zero. A separate six-way continuation model scored .105588 on later rounds. Keep Lazulite as the reference. Splitting out who replied helped tactical prediction much more than round prediction.

After Cassiterite run chrysoberylsplit, pool, track and ear, then score, check, price, mask, compare, audit, calls and deck using the chrysoberyl prefix and 16.py suffix. Cue, view and value run separately. Series intervals condition on fixed development forecasts and omit search. Both reserves stayed closed.

## Diaspore — who converts the first hit?

At 7,997 preplant pauses in 83 development demos, read the active weapon, scope, helmet, recoil, ammo, reload and timing fields for all ten slots at the preceding kill, +16 ticks and the pause at +32. Living HP and ammo matched the separate pose cache. Across pauses 4,925 live slots changed active item between the kill and pause. Attack timers are proxies. The next gun may be different.

**Timing.** Add 8, 32 and 96 tick histories of personal shots, HP lost and damage directed at each opponent. Across 1,777 first pauses the strict Brier for action before a full second improved from .151033 to .128665. The 95% series interval for the gain was [.016430, .028120]. Delaying the history gave .150427, removing shots .150608, removing damage .128687 and moving the history to teammates .131549. Much of this detects a burst already underway. The next killer and victim score hardly moved (.614038 to .613903). Predicting an exact kill pair with a quiet second and retained advantage improved from .204385 to .201920.

**Conversion.** Integrate over the timing branch and 50 possible first damaging pairs. Predict an immediate kill, later kill in the same direction, reversal or another outcome. Resolve other kills separately and forecast survival, trade and casualty balance. The first kill must occur within five seconds. Survival and trade use 1.5 seconds following that kill, which can extend beyond the five-second margin. A same-tick kill need not be a single bullet. Lower summed Brier is better, including the residual class.

| Strict first pause | Blank equipment | Equipped | Gain and 95% series interval |
| --- | ---: | ---: | ---: |
| First gun HP pair | .653432 | .649037 | .004395 [.000920, .008102] |
| Same-tick lethal pair | .263070 | .260438 | .002631 [.001147, .004210] |
| Later conversion | .356571 | .351735 | .004835 [.003039, .006695] |
| Reversal | .166085 | .166145 | −.000060 [−.000712, .000580] |
| Kill pair and survival | .603843 | .601643 | .002200 [.000269, .004224] |
| Kill pair and trade | .151161 | .151278 | −.000116 [−.000553, .000309] |

Same-tick gain was .002502 on team refits and .001484 on map refits, where the interval just included zero. Swapping equipment among teammates gave .262706, omitting gun family .262416 and using the half-second-old kit .260580. For the unrestricted kill pair, a direct model beat the sequence .612202 to .616506. Removing movement or visibility worsened the sequence to .621697 or .622101. Removing sound and recent shots gave .615914.

**Why the weapon matters.** In a retrospective diagnostic, condition each existing forecast on the actual first gun damage pair. Of 4,957 unique first pairs, 1,346 converted immediately, 1,693 later and 739 reversed. Among 280 where only the hitter held an AWP, 256 converted immediately and four reversed. Among 330 where only the target held one, 66 converted immediately and 65 reversed. Four-way Brier improved .693455 to .565440 on these 610 cases and .715417 to .688154 overall. Older gear scored .685421 overall. These numbers require knowing the pair. Separately, across 10,886 prospective AWP matchups, one-second fire Brier improved .026572 to .025531 and three-second kill .029912 to .029469. Only 48 reversals limited inference.

**Friendly information.** Each team predicts one of five friendly shooters, five victims or neither from its own data and estimated screen and sound cues. For the same-tick lethal role the equipped model reached .263953 vs .264827 with a blank block [−.000078, .001855]. Team and map gains were .001108 and .001137. Rotating gear worsened strict Brier to .265299. Removing both anonymous sound reports and screen estimates gave .264640, removing screen estimates alone .264269. Both differences were uncertain. The spectator model saw both teams and scored .258068 on the same target.

**Round value.** Add the same equipment to Chrysoberyl's two-kill forecast. A gain requires fewer deaths since the pause at every tick from three through five seconds. First-pause Brier improved .408395 to .405595 with an inconclusive interval [−.000514, .006030]. Across all pauses it improved .410761 to .408297 [.000901, .004057], beating direct .415250. The corresponding five-second margin score improved .509877 to .506820.

Keeping postplant fixed, the first round-win read improved .179650 to .179313 over blank equipment across 1,808 rounds [.000096, .000581]. The primary later round-balanced score across 1,797 rounds was .105515 vs .105560 [−.000063, .000150] and Chrysoberyl .105590 [−.000043, .000193]. Team and map gains were small and uncertain. Keep the reference. A separate older weapon-class model also gave a small uncertain later gain.

After Chrysoberyl run diasporebank, fire, pool, hit and ear, then score, check, price, compare, audit, calls and deck with the diaspore prefix and 16.py suffix. Cue, view and value are separate studies. The helper study uses cached injury equipment. Intervals resample 61 series with fixed predictions and omit model search. Both reserves stayed closed.

## Perovskite — who breaks the silence?

At 7,997 preplant reads half a second after a gun kill, predict which of ten players fires at the first action in the next five seconds. There must be exactly one shooter at that tick. A prior death or opposing HP loss without a shot, multiple shooters or no action goes to the residual class. A quiet start also requires no action before tick 64. A prior lull uses the opposite side of the pause, at least 16 ticks since any gunshot. All 2,372 such pauses count, including empty futures. There were 1,537 unique starters, 784 after a quiet second. Of those 784, 273 also took the next opposing gun kill.

**Spectator forecast.** Fit competing risks over ticks 1–7, 8–31, 32–63, 64–127 and 128–320. Given a starter and time bin, predict next killer, victim or neither. A kill branches into survival through the next 1.5 seconds, trade if killed and a five-second net gain. The direct model uses identical inputs and no timing loss. Lower summed Brier is better. Gain intervals resample 61 series at fixed predictions and exclude model search.

| Strict after a lull | Direct | Sequence | Gain and 95% interval |
| --- | ---: | ---: | ---: |
| Name the starter | .678418 | .681630 | −.003212 [−.007321, .000940] |
| Name a quiet starter | .523064 | .502460 | .020604 [.014810, .026262] |
| Quiet starter takes the kill | .210436 | .207282 | .003154 [.001469, .004869] |
| Starter kills and holds the gain | .322567 | .319933 | .002635 [−.000417, .005617] |
| Starter kills and gets traded | .043991 | .044301 | −.000310 [−.000755, .000153] |

The quiet-start gain was .020789 on team refits and .018594 on map refits. It held across all 7,997 decisions with 61/61 series improving. A single joint time and player classifier scored .505390 after a lull. Removing motion raised the score to .506383, removing visibility to .507558. Lagging shot history by half a second gave .502658 and rotating it among teammates .502747.

**How much is player identity?** Refit direct and sequence models, then assign the direct model the sequence's exact quiet-start probability on every read. Its score improved to .503760. Only .001300 [.000304, .002293] of the original gap remained. Matching each team's probability left .001124 [.000435, .001845]. This within-team gain persisted on team and map refits. Rotating the sequence's probabilities among live teammates raised the score to .531992. Among actual quiet starts the top name was correct 272/784 vs 261/784 direct. The difference in top choices remains uncertain.

**Friendly forecast.** Each team uses its own five slots plus the residual class. Estimated screen access accounts for smoke and flash. Step and gun signals use anonymous potential reports and friendly vetoes. The model sees shared friendly telemetry. Across first pauses quiet starter Brier improved from .194177 to .192935 [.000601, .001921]. On the spectator-defined lull subset the score was .291214 vs .292864 direct. Removing teammate interactions gave .293982, removing screen estimates .292050 and removing estimated sound while keeping the screen .292529. The sound gain weakened on team and map refits. Rotating the step history across listeners gave .291461 with an inconclusive gap. This gives little evidence for identifying who actually reacted to a sound.

**Round wins.** For each candidate first kill, forecast whether the killer started an early exchange, another or ambiguous initiator preceded it, or the first second stayed quiet. Integrate all three branches before scoring the second kill and casualty margin. Compare to conditioning on first-kill time instead. Sustained advantage requires fewer losses at every tick from three through five seconds. Across first reads the starter model lost to time .406418 vs .404061. After a lull it beat direct .373283 vs .380495 but only narrowly beat time .373735.

With postplant unchanged, later round-balanced win Brier was .105508 vs .105568 for time across 1,797 rounds [.000019, .000102]. Map refits reversed the sign. The competing-hazards control scored .105482, Diaspore .105515 and Lazulite .105626. The latter two differences remain uncertain. Keep the reference. A separate exposure model improved five-second casualty Brier from .56944 to .56604 with 89% of that gain available from side totals. Its later win score was essentially unchanged.

After Diaspore run perovskitebank, fire, pool, ear, identity, check, price, calls, watch and deck using the perovskite prefix and 16.py suffix. Fit handles in-memory scoring. Cue, value and view run separately. Development only. Both reserves stayed closed.

## Zunyite — who follows the first shooter?

For each of 7,997 preplant pauses keep Perovskite's first action. If one player fires at that tick, give the other nine up to 96 ticks to fire, stopping at five seconds from the pause. The earliest distinct shooter is the follower. Simultaneous followers, unresolved starters, expired clocks and inactive rounds stay in the denominator. Shots can be unrelated. Of 5,868 starts, 3,850 had a unique follower. Teammates followed 823 times, opponents 3,027 times. In 793 cases the follower took the first opposing gun kill on the starter.

**Timing and identity.** Fit a race among all ten players in four bins ending at ticks 15, 63, 127 and 320. For each starter and time bin, model the other shooters and a residual. Use directed opposing scores and overlap in candidate targets for allies. Integrate the probabilities of damage, kills, trade, survival and holding a casualty gain. Direct-only models use the same inputs. Scores sum squared errors over ten slots and a residual. Gain intervals resample 61 series at fixed forecasts.

| Strict first pause, 1,777 rounds | Direct | Sequence | Gain and 95% interval |
| --- | ---: | ---: | ---: |
| Follower after a quiet second | .232358 | .226722 | .005637 [.003621, .007636] |
| Follower at any time | .618745 | .614527 | .004218 [−.002339, .010919] |
| Teammate follows | .237810 | .228319 | .009491 [.004899, .014313] |
| Opponent follows | .514761 | .496389 | .018372 [.011967, .025112] |
| Follower kills starter first | .173383 | .169935 | .003447 [.001212, .005898] |

Team and map refits gained .010099 and .010452 for a named teammate. Giving the direct model the sequence's exact probability for each team reduced the strict gain to .002490 [.000998, .004010]. On quiet starts this control left only .000290 [−.000269, .000823]. Freezing projected motion cost .000960 and ignoring smoke .001180 on quiet starts. The additional interaction scores helped predict counters but made teammate forecasts worse than the simpler sequence (.226548). In the 2,372 pauses after at least a quarter second without gunfire, the direct model beat the sequence on teammate follow-up .124593 to .128965.

**Separate team probability from the choice of player.** In an exploratory refit, keep the direct model's team totals but use the sequence's player shares. This improved first-pause teammate Brier by .001543 [.000949, .002179]. Rotating those shares among live teammates worsened it by .002917. The gain persisted on team and map refits. After a lull the combined model reached .124319, a small improvement over both parents.

**Friendly information.** Each side models five named starters and an anonymous opposing possibility. Integrate over them before naming which friendly player fires next. No opposing locations or inventory enter. On first pauses teammate follow-up improved from .117780 to .115510 [.000656, .003874]. At equal team totals the gain was .000590 [.000139, .001083]. Team and map refits retained this smaller gain. Removing anonymous sounds cost .000109, removing estimated screen access .000146 and rotating step history .000115, all uncertain. Friendly-team scores average two six-state tasks.

**Damage against a common target.** In 10,376 nonlethal gun injuries, name the first teammate to damage the same opponent within three seconds, requiring a half second of prior gun silence from the candidate. Keep misses and other outcomes. Projecting rays through estimated smoke using recent movement improved Brier .185917 to .181926 [.002208, .005833]. Freezing the helper gave .186165, freezing the original attacker .181934. Team and map gains were .003817 and .004107. The wrong-helper gap was inconclusive. Trade gains remain uncertain.

**Casualties and round wins.** Learn four directed links between the two possible kill pairs. With links disabled all four refits reproduced the previous race within .0001 forecast probability. First-pause second-pair Brier moved from .427557 to .427802. Five-second net Brier across all reads worsened from .506644 to .508508. Later round-balanced win Brier was .105481 vs .105482 across 1,797 rounds [−.000036, .000041]. Keep the simpler model.

**C4 recovery.** In 2,188 pauses with no recorded carrier after a drop, adding geometry from the release position improved five-second recovery Brier .173019 to .131567 [.034741, .048587]. Static geometry scored .136553, a reflected position .171815. Eventual plant prediction improved only .002682 [−.000631, .006057]. Across 903 affected rounds, integrating casualty margin, recovery and plant probabilities gained .000055 [−.000299, .000404] in win Brier. Direct location adjustment gained .000739 [−.000178, .001633]. The release position estimates where the bomb fell. A pickup does not guarantee a plant.

After Perovskite run zunyitebank, fire, pool, ear, check, price, blend, calls, watch and deck with the zunyite prefix and 16.py suffix. Fit aggregates in memory. Cue, value and view are separate studies. All results are exploratory development evidence. Both reserves stayed closed.

## Titanite · Who retrieves the bomb and who contests the carrier?

**Named recovery.** In Zunyite's 2,188 loose C4 pauses, 587 had a reported pickup within five seconds. All 178 overlapping inventory-verified recoveries agreed on the player. Score five T slots plus no pickup at the first such pause of each of 903 rounds. The nearest live T to the release position made 188 of 252 actual pickups. Distance alone misses roughly a quarter of the recoveries even before predicting whether one will occur.

The spectator model predicts who arrives in three time windows. It also learns each player's approach, proximity, death, next gun kill, victim and trade. Integrate survival, casualty advantage, eventual plant and win forecasts over the possible recoveries. Price the no-pickup branch separately. Development refits use three seeds. Intervals resample whole series at fixed fits.

| Strict first read | Six-state Brier |
| --- | ---: |
| Distance-only conditional logit | .383456 |
| Route, aim, time and approach logit | .360999 |
| Friendly T model with shared reports | .350565 |
| Spectator direct heads only | .340529 |
| Spectator recovery sequence | .335468 |
| Sequence with reflected release | .421265 |
| Sequence with live teammates' release features swapped | .400166 |

The sequence gained .025531 [.007616, .043492] against the approach logit, .032575 on team refits and .031165 on maps. **Most of the gain was predicting whether anyone would recover.** Holding the logit's team probability fixed and substituting the sequence's player shares gained only .002018 [−.002807, .006917]. Against direct heads the primary gain was .005061 [−.000783, .010967] and reversed on map refits. Using half-second-old marker features cost .012806. Reversing the projections alone did no clear harm. Muting estimated sounds in the friendly model cost .001733 [−.006221, .009550]. First-read round Brier .153462 vs .155180 was inconclusive.

**Defending a carried bomb.** At 6,555 fresh damage ticks with an uninvolved carrier and an escort, predict the first additional CT exchanging gun damage with either before plant within five seconds. Projecting motion on both sides improved six-state Brier from .425159 to .417779 [.004728, .009863]. Gains were .006944 on teams and .007618 on maps. Moving only defenders scored .420047 and only attackers .422490. Multiple first links and absent encounters count as unresolved.

**Defender reports.** Across 15,835 pauses with an anchor at each site, locating potential steps by listener improved site Brier .074065 to .073338 [.000506, .000954] for the first anchor death or plant 1–15 seconds later. Shuffling listeners gained only .000046 over pooled reports. An anchor may die away from the site. Estimated audibility and shared telemetry cannot establish what the team knew.

**Round value.** Route checkpoint pressure worsened round-weighted Brier .110174 to .110327 on the loose rounds. A follow-up reducing plant odds to zero when both route budgets expired scored .110110, gain .000064 [.000008, .000150]. This reused the sample that suggested the rule. At 225 units/s none of 76 flagged reads in 59 rounds ended in a plant. At 220 a winning plant slipped through. Treat this as a sensitivity finding. The release marker, radar footprint and travel speed are approximate.

Run titaniteroster, bank, fire, ear, base, calls and deck with the titanite prefix and 16.py suffix after Zunyite. Cue, view and value are independent studies. Both reserves remain closed.

## Cobaltite · Can defenders anticipate the carrier group's next fight?

**Correction, December 22.** The earlier CT-only analysis assigned some possible views to the wrong teammate. Use [Rhodonite](#rhodonite) below for corrected CT forecasts. Treat older results relying on the Petalite ear screen as historical until rerun.

**Estimated steps helped identify the defender.** On first preplant reads from 1,777 development rounds the CT model's six-state Brier improved from .533590 to .516698 when adding estimated steps to gunfire, screen estimates and shared friendly telemetry. The paired series gain was .016892 [.009514, .024424]. Team and map refits gained .020322 and .017308. Cycling step reports among living listeners cost .007234, using earlier sounds .010215 and muting both sound families .026138. Removing possible sight cost .002589. This is evidence for localizing encounters with demo cues. CT round Brier barely changed, .204503 to .204522.

Sample inventory at the gun death, 16 ticks later and at the 32-tick pause. Carrier flags changed on 170/7,997 reads. Freeze the carrier and Ts within 800 units at the pause. Name the CT in the first unique directed gun HP exchange involving that group within five seconds before plant. Keep ties and loose clocks as no name. No carrier information enters the friendly model. A total of 2,832 exchanges qualified.

**Spectator sequence.** On the first supported carrier read of 1,570 rounds, predict the CT and the specified outcome jointly. Lower scores are better. The last column fixes direct event probability to the sequence's estimate, isolating player choice.

| Task | Direct | Sequence | Direct at equal event odds |
| --- | ---: | ---: | ---: |
| Contest | .418818 | .415017 | .420156 |
| Contest after ≥1 s | .421251 | .398442 | .399083 |
| CT hits first | .426376 | .403352 | .406595 |
| CT survives five seconds | .403293 | .391236 | .394300 |
| CT team wins | .407471 | .400641 | .405903 |

The primary contest gain .003801 [−.001556, .008955] was uncertain. Ignoring smoke cost .007723. Sequence gains on delayed exchanges mostly came from event probability. Survival and first-hit direction retained gains at matched odds. Trade scores were almost identical. The standalone round forecast worsened from .213981 to .225931. Transferring only the change in 16 contest, kill and trade probabilities to the stronger existing model gave .129930 vs .129994 per round [−.000055, .000188 gain].

**Other clocks.** Convoy improved plant Brier .17996 to .17769 across 1,674 rounds, with little clear win benefit. On 6,555 wound clocks a hindsight diagnostic gained .00288 in round Brier by revealing who hit first after revealing the pair, then .00802 more from revealing survival. Actual future survival is unavailable at inference. Prioritize forecasting it. In 11,430 quiet pauses, support movement was more common toward potential step activity, but a similar difference predated the cue. New reaction prediction was inconclusive.

Run cobaltiteroster, bank, fire, ear, price, calls and deck with the cobaltite prefix and 16.py suffix. Cue, value and view run separately. All intervals hold fits fixed across overlapping development comparisons. Both reserves stayed closed.

<a id="rhodonite"></a>

## Rhodonite · Who survives a wound?

**Best result at the wound.** On 10,981 preplant nonlethal gun hits after a second without opposing gun damage to the victim, adding support and cover to duel mechanics reduced four-state Brier from .56087 to .53330. The outcome is survival of both, either or neither participant at two seconds after impact, with round end terminal. The gain was .02757 [.02340, .03178]. These spectator snapshots can overlap.

**Quarter-second update.** Refit on 7,201 cases with both still alive and the round still active and preplant at tick +16. All forecasts below use the same cases and the original two-second endpoint. Updating only resources and shots scored .51921. Adding both players' aim, motion and sight lines scored .49495. Updating cover and teammate support too reached .48040, beating the event update in 57/61 series [.03439, .04292 gain]. Team and map refits scored .47882 and .47661. Reassigning support activity among teammates cost .00392. Reversing velocity in the cover probes cost .00309. These wall and smoke checks estimate exposure under hypothetical movements.

| Wounded side round forecast on those 7,201 cases | Brier |
| --- | ---: |
| Survival mixture at impact | .15303 |
| Updated direct model | .15243 |
| Updated direct model with the pricing features | .15121 |
| Updated prices with event-only survival estimates | .15059 |
| Updated prices with full survival estimates | .15034 |
| Updated prices with actual future survival, hindsight only | .14003 |

The [survival mixture](development/rhodonitecue.csv) weights four training estimates of win probability by forecast survival outcomes. Its gain over the updated direct model was .00209 [.00063, .00348]. At fixed prices, fresh geometry and support contributed just .00025 [−.00015, .00066] over fresh events. Treat the evidence for extra round value from movement alone as inconclusive. This selected wound population cannot establish an improvement across whole rounds.

**Before a wound.** Of 7,997 reads, 4,104 had a unique first pair dealing opposing gun damage within three seconds. Both survived in 543, only the hitter in 2,451, only the injured player in 670 and neither in 440 including 365 trades. [GPU forecasts](development/rhodonitefire.csv) combined 50 ordered pairs with four outcomes and a null class. On 1,777 first reads, adding a six-way prediction of the next damaging player or immediate kill scored .62035 vs .61995 direct and .61856 without that intermediate step. The [round update](development/rhodoniteprice.csv) scored .13009 vs .12999 before updating. Separately, [predicting five-second casualty balance jointly with killer side and survival](development/rhodonitevalue.csv) improved 15-state Brier from .60611 to .59185 [.00962, .01922 gain]. Later preplant round Brier barely changed from .115908 to .115902. Keep the existing round model.

**Screen correction.** Petalite ear pooled the second direction over observers, incorrectly attributing possible sight to another slot. Pool over targets first, map observers to team slots, then suppress flashed observers. [Audit](development/rhodoniteaudit.csv) passed 100 single-ray cases including smoke and flash checks and a separate edge-by-edge reconstruction on all reads. Flags changed on 319 T and 598 CT reads. Prior studies using the affected screen need refitting before reuse.

The [corrected CT-only refit](development/rhodoniteeye.csv) supersedes the Cobaltite friendly numbers. Adding anonymous step estimates to gun and sight cues improved the six-state carrier-group contest score from .52387 to .50839 [.00871, .02250 gain]. Gains held across teams, maps and the clean split. Moving sounds to another listener cost .00637, older sounds cost .00921 and dropping screen cues cost .01090. Standalone round Brier was .20487 vs .20402, an uncertain difference. In [2,023 separate injury cases](development/rhodoniteview.csv), estimated sound direction improved nearest quiet teammate fire prediction from .19562 to .19151 [.00144, .00683 gain]. Earlier facing performed similarly. A new response to a particular cue remains unproven.

Run rhodonitecover, bank, fire, eye, price, calls and deck with the rhodonite prefix and 16.py suffix. Audit, cue, value and view run separately. Development only. Intervals resample series with predictions held fixed. Both reserves remained closed.

## Scorodite · Who can answer before a teammate dies?

**Survival improved on the same 7,201 wounds.** At 250 ms, averaging the smaller GPU model with Rhodonite reduced four-way survival Brier from .480405 to .473041, improving 51/61 series [.00524, .00955 gain]. On 1,716 first eligible wounds, .46211 fell to .45200 [.00625, .01411 gain]. The endpoint remains two seconds from impact. Both players must still be alive at the update and the round active and preplant.

[Round estimates](development/scoroditescore.csv) separate tactics from the value of the resulting manpower, time, equipment and site access. Predict survival of each duelist and whether each side loses another player. Integrate 16 possible combinations, approximating the two outside losses as independent given the features and independent of the pair's fate. Across all 7,201 updates the wounded side's round Brier was .149738 with current assets alone, .148122 with Rhodonite survival and .147923 with the blend. Gain over assets was .001815 [.00045, .00312]. The extra .000198 from changing survival forecasts was uncertain. On first opportunities .18762 to .18624 was also uncertain. Keep the whole-round model unchanged.

The [primary outside-loss test](development/scoroditevalue.csv) changed .149065 to .149059 at full feature prices. Compact prices were exploratory. Swapping teammates' actions at compact prices cost .000414, but rewinding heading a quarter second cost only .000059 with an interval spanning zero. Additional predictive information from the eight other players does not establish a fresh reaction.

**Earlier forecasts.** On 9,021 pairs alive at 125 ms the primary model predicting killer, interval and the next death lost to direct survival, .51974 vs .51370. Dropping sound bearings helped. A smaller shared network summarized the four teammates on each side. Its survival tree scored .50540 vs .53004 updating resources and fire alone. Removing helper detail cost .02779, misassigning actions cost .00418, dropping motion cost .00397 and reversing projection cost .00359. Direct scored .50331 and doubling tree training reached .50233. The larger model's separate trade head is for replay diagnostics and does not enforce every constraint of the joint survival law.

At impact, [which teammate next damages the shooter and whether the victim has died](development/scoroditecue.csv) improved from .20863 to .20011 on 10,981 wounds [.00635, .01065 gain]. Separate direct fits scored .20098. Team and map refits scored .19942 and .19951. Given the same overall event risk, assignment and timing gained .00232 [.00169, .00299]. Round gains remained unclear.

Reproduce with scoroditebank, fire, lean, score and deck in order, each with the scorodite prefix and 16.py suffix. Cue, value and view run independently. Three seeds per GPU fit. Strict excludes both teams, event and map. Series intervals hold predictions fixed. Clocks overlap and exploratory comparisons reuse development data. Both reserves stayed closed.

## Hemimorphite · When the rest of the team joins the fight

**7,201 development wounds, 250 ms later.** Both players are still alive, the round active and preplant. [Combined forecasts](development/hemimorphiteroute.csv) track both duelists and whether either team loses at least one additional player by two seconds from impact. Add aim against all opponents to sight-limited pressure, average the direct GPU weights over the second half of training and combine survival estimates equally with Rhodonite. The win and plant models project surviving resources and travel distance to each site across 16 scenarios. Lower Brier is better.

| Forecast | Comparison | Combined | First eligible per round, comparison → combined |
| --- | ---: | ---: | ---: |
| Duel survival only | .473041 | .470597 | .451997 → .448659 |
| All 16 casualty patterns | .624426 | .612749 | .595114 → .585322 |
| Wounded side wins | .147923 | .147214 | .186237 → .185213 |
| Plant within 20 seconds | .141155 | .133682 | .124119 → .113550 |

The first three comparisons use Scorodite's blend. Plant compares compact and projected resource prices at the same new casualty probabilities. Casualty Brier improved in 54/61 series [.00943, .01393 gain] and on 1,716 first opportunities [.00612, .01318]. Round gain was small [.000004, .001439] and uncertain on first opportunities [−.00019, .00224]. Team and map refits improved round Brier by .00087 and .00076. First-opportunity plant gain was .01057 [.00811, .01292]. Keep the whole-round model unchanged.

**What contributed.** At identical training duration the [original survival tree](development/hemimorphitescore.csv) scored .47784 vs .47662 direct. Modeling extra losses conditional on the two duelists' fates improved 16-way Brier from .62251 to .62049 using the same pair estimates. Holding both outside death rates and the whole duel distribution fixed still improved on independence by .00191. The all-rival aim model gained .00432 against assigning aim to a different helper. Rewinding gaze 125 ms cost only .00058 with an interval crossing zero. Hidden opponents contribute spectator geometry. No reaction or knowledge of their location is established.

[Site access](development/hemimorphitevalue.csv) helped plant forecasts substantially. With the earlier logistic survival model, static positions scored .13421, forward projection .13365, reversed movement .13492 and exchanging CT site assignments .13690. For round prediction, surviving resources alone captured much of the gain. [Weapon cadence](development/hemimorphitecue.csv) lost the primary impact damage test, .52622 vs .52486 direct. At +125 ms it improved subsequent eight-tick shot order from .38342 to .35884, but median lead on successful wounded-first shot calls was only 31 ms.

Run hemimorphitebank, base, fire, other, angle, score, route and deck in order with the hemimorphite prefix and 16.py suffix. Cue, value and view run separately. Three GPU seeds. Strict refits exclude both teams, event and map. Series intervals hold fits fixed. The combined result is exploratory after inspecting development controls. Clocks overlap. Validation and confirmation stayed closed.

## Orpiment · Plant or close the round?

**Plant Brier fell from .133682 to .117577** over the same 7,201 development wounds, improving in 55/61 series [.01293, .01916 gain]. At the first eligible opportunity in each of 1,716 rounds the score fell from .113550 to .098630 [.01140, .01866]. Team and map refits scored .115124 and .115631. The [new forecast](development/orpimentscore.csv) averages two GPU forecasts and a logistic fit within each of Hemimorphite's 16 casualty scenarios. All three include carrier and escort activity. The extra round-win gain from integrating these probabilities was uncertain, .147214 to .147100 [−.000215, .000460 gain]. Retain the established round model.

At 250 ms after a wound, both duelists still alive and the round active and preplant, estimate the first event by 2, 5, 10 and 20 seconds. At 20 seconds there were 1,813 plants, 397 T elimination wins, 1,846 CT elimination wins, 80 other CT wins and 3,065 still open. The primary competing risks model barely changed plant Brier against direct prediction (.120947 vs .121003) and lost on five-way event Brier (.42203 vs .41791).

[Carrier information](development/orpimentvalue.csv) helped more. The logistic model scored .120365. The enhanced GPU race scored .117631, against .118777 for its direct counterpart. Reassigning the carrier geometry cost .00169. Reversing the carrier projection and refitting actually scored .11693, so the direction of intent is unresolved. Equipment and carrier reports can be 250 ms stale. A prior drop location approximates a recovery route.

[Blocked sight lines](development/orpimentcue.csv) still mattered for spectator forecasts. Angles to blocked opponents improved injury Brier for other players from .055332 to .053816 in 52/61 series. In matched corner cases opponents aiming within 6° dealt damage 23.4% of the time vs 14.1% at 6–20°. No evidence of actual knowledge follows from this comparison.

Run orpimentbank, cargo, fire, price, reach, score and deck in order with the orpiment prefix and 16.py suffix. Features supplies the scenario inputs. Cue, view and value run separately. Three GPU seeds. Strict omits both teams, event and map. Exploratory comparisons reuse overlapping development clocks. Intervals hold fits fixed. Both reserves stayed closed.

## Anglesite · Which player gets there?

**The clearest gains were tactical.** For 4,319 still-open CT injury readings, [refreshing the site estimate](development/anglesiteview.csv) two seconds after the wound improved three-way Brier for A, B or no plant by the original deadline. Public losses and counts scored .29458, adding CT replies and trades .28963, movement .28511 and refreshed step and gun sectors .28106. Gain over counts was .01352 [.00871, .01849] and .00770 [.00190, .01379] on first opportunities. Swapping listeners scored .28631 and using earlier sectors .28471. Estimated cues helped locate a threat. They hurt round prediction in this model, .15388 vs .15229 with public counts. Demo reports cannot verify hearing, communication or causality.

**Who dies outside the duel?** At the earlier +250 ms spectator clock, hold the forecast of 16 loss scenarios fixed and [distribute losses across specific teammates](development/anglesitevalue.csv). On 7,201 readings the five-way Brier per side fell from .185597 uniform to .172578, improving in 60/61 series. Reassigning aim and action scored .174354. The primary round comparison was flat at .147204 vs .147201 uniform. Applying the change to Orpiment improved 20 s plant Brier from .117577 to .117372 [.000075, .000322 gain], also improving first readings and both refits. Round Brier moved to .147089 from .147100, inconclusive.

**Who picks up C4?** Rejoined 83 demos, checking health for every slot and plant ticks. At the reading, 5,677 had a holder, 1,521 an unresolved release and three neither. Holder flags changed on 66 clocks since injury. Forecast the first pickup before planting within 20 s, including handoffs. The [GPU sequence](development/anglesitescore.csv) distinguishes pickups within five seconds and later ones, then whether that player, another T or nobody plants by the deadline. Each seed integrates hypothetical losses before scoring. Six-way Brier including no pickup was .329483 vs .328914 direct [−.00230, .00118 gain]. Direct also edged it on team and map refits.

On unresolved releases, dropping release information cost .06946 [.05451, .08532]. Using current survivors alone cost .01408. Holding pickup probability fixed, assigning it equally cost .05908, but a distance rule cost only .00214 [−.00424, .00848]. Release coordinates approximate the object location. Sound added no clear pickup gain. Blending actor and Orpiment plant estimates scored .116623 overall but .098921 vs .098630 on first readings. Keep the established round forecast.

[Forecasting numerical advantage at plant](development/anglesitecue.csv) benefited from carrier proximity and C4 selection, .317269 to .316161 for five balance classes plus no plant. Across 691 near plants T won 29% when down one, 65% tied and 89% up one. These retrospective differences did not translate into a reliable win gain from forecasting balance five seconds after plant.

Run anglesiteevent, fire, score and deck in order with the anglesite prefix and 16.py suffix. Bank constructs features. Cue, value and view run separately. Published value aggregates exclude example rows and columns after lead_hit. Development only, overlapping clocks, three GPU seeds and fixed-fit series intervals. Strict excludes both teams, event and map. Both reserves stayed closed.

Correction during Aragonite. Anglesite matched HE grenades as active C4 by substring. Matching exact item names cut 961 active flags to 310, changing 614 readings. Other fields were identical. The scores and cards above include the rerun.

## Aragonite · After the first replies

At wound +2 s, use all active preplant rounds with players on both sides, including fatal opening wounds. Forecast the next unique opposing gun kill within two seconds and whether a teammate trades it within 1.5 s. Ties join the residual class. Across 13,169 readings, [21-way victim and trade Brier](development/aragonitescore.csv) improved from .410885 with current resources, position and sight to .371020 with actions, improving in all 61 series. The direct model beat the timing model at .368974 [.00104, .00304 gain]. Rewinding pair aim and lines by 250 ms cost .01146. Swapping recent activity cost .00210. Wrong and stale listener reports hurt more than muting, whose interval crossed zero.

Integrating direct kill and trade probabilities improved T win Brier from .133781 to .132941 [.00031, .00135 gain]. Team and map gains were .00085 and .00102. First readings in 1,795 rounds improved .18413 to .18322 [−.00027, .00206 gain]. Different population and time from Anglesite. Compare against a stronger direct action baseline next.

At the older +250 ms clock, [backup sight](development/aragonitevalue.csv) improved anchor trade Brier from .026442 to .026218. [Elimination before plant](development/aragonitecue.csv) improved from .038653 to .035647. Neither established a win gain over Orpiment.

Run aragoniteitem, bank, fire, score and calls with aragonite prefix and 16.py suffix. Features supplies directed inputs. View, cue and value run separately. Three seeds, overlapping development clocks, fixed-fit series intervals, strict excludes both teams, event and map. Reserves closed.

## Phosgenite · Which teammate can answer?

**Round Brier improved from .132941 to .131016** on Aragonite's 13,169 readings two seconds after injury. [Pricing site access and pressure](development/phosgenitevalue.csv) with named casualties gained .001925 [.00074, .00316], with team and map gains .00110 and .00139. First readings improved from .183221 to .181772 with an interval crossing zero. This refinement is exploratory. With the same strong features, direct prediction scored .131707 and forecasting which side loses a player scored .131118. Specific trade and identity gains beyond that were uncertain. Immediate pressure mattered most when rivals had a clear lane. With lanes blocked and counts equal, swapping CT site assignments cost .00464.

The [GPU model](development/phosgenitescore.csv) considered all 300,998 viable pairings. After a first unique opposing gun kill in two seconds, allow 1.5 seconds for a teammate to trade and for the killer to take a second victim. Score every reading including no kill. Among 4,186 first kills, 476 were traded, 231 led to doubles and 13 had both. The three-interval model lost on 11-way trader Brier, .066107 vs .065797 direct. Reassigning helper aim cost .000831. At fixed trade mass, distance to the first victim nearly matched the timing model. [Adding doubles and helper identities](development/phosgenitebridge.csv) to strong win features reached .130985, an uncertain .000031 gain. Averaging helper prices scored .130987.

**Before anyone has a clear lane**, [wall-checked projections](development/phosgenitecue.csv) improved first damage recipient Brier from .373423 to .357632 across 10,171 readings, 52/61 series [.01306, .01848 gain]. Reversing motion cost .00491, assigning another player's movement .00511. First readings and both refits agreed. No reliable win improvement yet.

Run phosgenitebank, fire, price, score, bridge and deck with phosgenite prefix and 16.py suffix. Features supplies helper inputs. Value, cue and view run separately. Three seeds. Strict excludes both teams, event and map. Fixed-fit series intervals, overlapping development readings and closed reserves.

## Smithsonite · Who opens the next angle?

**Predicting who dies first improved across 54 of 61 series.** Two seconds after a preplant wound, 10,171 readings had no sampled opposing line now or 250 ms earlier. [First gun death within two seconds](development/smithsonitebridge.csv), including the no unique kill outcome, scored .274019 versus .293162 previously. Series gain .019143 [.015999, .022239]. First readings scored .292202 versus .315530 in 1,774 rounds. Gains were .01838 and .01833 on team and map refits. This is an exploratory spectator forecast.

**The primary test was first gun damage.** In the [GPU comparison](development/smithsonitescore.csv), projecting each possible matchup through static walls and current smoke improved summed Brier from .375345 to .360887 [.01169, .01712 gain]. Score all 50 ordered pairs and no unique recipient. Split simultaneous attackers on a single target. Reversing the motion cost .005075, borrowing movement .004554 and rewinding aim .007669. Muting sound proxies cost .000050 with an interval crossing zero. Path added shorter and longer projections and moved each player separately. It scored .357882, improving over raw in 51/61 series, and .371593 versus .394949 at the first reading. First recipient Brier reached .343073 versus Phosgenite's .357632. A separate [sideways clearance test](development/smithsonitecue.csv) reached .355003, with little benefit from adding closing speed to the clearance estimate.

Sharing contact odds across directions scored .359003 versus independent .360105. Removing the pools over competing opponents scored .358888. Staging damage, a kill in either direction and the return trade scored .290932 against .290666 for direct exchange prediction. The second network and the staged sequence have no clear advantage here.

**Round transfer remains small.** At fixed casualty and trade forecasts, [adding territory and defender access](development/smithsonitevalue.csv) improved first-reading T win Brier from .181772 to .180644 across 1,795 rounds [.000499, .001766 gain]. Team and map gains were .000818 and .001377. This Wide refinement was exploratory. The primary access model scored .130881 versus .131016 over all 13,169 overlapping readings, an uncertain change. Wide reached .130746. Replacing its casualty forecast with Path reached .130646 [.000170 loss to .000361 gain] and slipped to .181018 at the first reading. Keep both tests separate. A clearer gain was plant within 12 seconds, .080737 to .075665 overall and .091280 to .084383 at parity with lines blocked at the reading, 2,635 cases.

[Nearby CT reports](development/smithsoniteview.csv) improved prediction of that neighbor firing from .118398 to .115511 over 6,300 opportunities. Predicting neighbor fire, then the quiet CT's fire and survival, improved joint fire with quiet CT survival from .049722 direct to .048124 [.000797, .002486 gain]. No reliable round improvement. This ordering factors probabilities and does not establish who reacted to whom.

Run smithsonitebank, fire, cross, price, score, bridge and deck with the smithsonite prefix and 16.py suffix. Features supplies inputs. Cue, value and view run separately. Three GPU seeds. Strict excludes both teams, event and map. Series intervals resample fixed forecasts. Development only, both reserves closed. Next combine lateral clearance and the directed matchup model, separating approaches from retreats and measuring whether an opening changes the route to the bomb.

## Tantalite · Who gains from the next five seconds?

**Predicting which side loses fewer players improved across 53 of 61 series.** On 13,169 preplant readings two seconds after a wound, [modeling all 1,024 loss sets](development/tantalitebridge.csv) with opposing pair interactions beat independent player risks. Three-way Brier including equal losses fell from .488593 to .481724 [.005386, .008329 gain]. First per round fell from .453631 to .447588 across 1,795 rounds [.003063, .008971 gain]. The primary test scored the exact set of losses from any cause by five seconds or earlier round end. It improved from .608965 to .605054 [.002949, .004929 gain]. Team and map refits gained .003931 and .004081. First-only set gains were uncertain. Individual risk barely changed. Rewinding aim cost .001371 on sets. Removing audio cost .000721 with an interval crossing zero.

**Round transfer remains uncertain against Wide.** Integrating strength, exposure, site access and carrier losses over forecast sets gave .130259 T win Brier versus .131459 direct [.000239, .002162 gain]. Against Wide's first gun kill and trade branch at .130746 the gain was .000487 [−.000232, .001184]. First readings scored .180340 versus .180644. Exploratory refits at two, three, eight and twelve seconds scored .130560, .130457, .130620 and .131284. Longer horizons can lose useful information.

- [Sideways opening distances](development/tantalitescore.csv) plus aim and approach improved first damage pair Brier from .357981 to .355418 on 10,171 blocked readings [.001273, .003833 gain]. Distances alone reached .355775.
- [After losing a line](development/tantalitecue.csv), renewed contact within half a second improved from .191858 to .183357 over 5,769 pairs. Stale, reversed and borrowed motion all hurt. Staging contact improved death prediction by .00102 but barely changed round forecasts.
- [After both teammates were quiet](development/tantaliteview.csv), forecasting the starter then a reply within one second scored .023025 versus .023251 direct over 18,429 pairs. First readings were uncertain. Teammate sound estimates helped predict starter fire but added little for the reply.
- [Five-second C4 recovery](development/tantalitevalue.csv) improved .163573 to .116352 on 3,680 unresolved drops [.039430, .055981 gain], 57/61 series. First readings .189066 to .138590. Team and map gains .048300 and .048436. Straight distances reached .110917. The marker extrapolates the last carrier's movement and facing. Exact item coordinates were unavailable. Plant within twelve seconds improved .041454 to .037692. Round prediction slipped .102017 to .102273.

Run tantalitebank, fire, price, set, horizon, score, bridge and deck with tantalite prefix and 16.py suffix. Features supplies inputs. Cue, value and view run separately. Three seeds. Strict excludes both teams, event and map. Fixed-fit series intervals, overlapping development readings. Secondary tests exploratory. Both reserves closed.

## Columbite · Does the opening advantage last?

**Round Brier improved from .130259 to .128496** on 13,169 development readings at preplant wound +2 s. [Sum](development/columbiteblend.csv) adds two history corrections in log odds plus changes in equipment valuation and movement in the five-second forecast since an earlier reading. One history term measures [gun damage above freeze-gear expectation](development/columbiteform.csv) for current survivors in previous rounds on this side. The other tracks [how often T gained on losses above forecast](development/columbitevalue.csv), preserving T perspective across side changes. Require replay of earlier rounds. The weights were explored on development data.

Sum gained .001763 [.000035, .003759] but only 34/61 series improved. First readings .180340 to .178243 and both refits had intervals crossing zero. **Prefer Half for follow-up.** Halving both history corrections gave .128871 [.000475, .002435 gain] and .178895 at first readings [.000252, .002809 gain]. Team and map refit gains were .001170 and .001208 with positive intervals. No clear extra benefit over Run alone. Earlier gun damage computed across all teammates alone gave .129564. Without either history term the combined model scored .129857.

**Five-second exchange.** The [GPU survival model](development/columbitescore.csv) scored all 1,024 loss sets. Teammate interactions improved .604947 to .603960, but pooling over opponents matched it. Conditioning risks on which rival killed, died or was traded improved .603042 to .601222 [.001096, .002556 gain]. Integrate all 101 opening branches. Joint Brier for first gun kill side in two seconds, trade in 1.5 seconds and five-second net direction improved .576237 to .567648, or .572082 to .567648 matching first-event mass. Net direction alone scored .477693 versus .484786 direct. Longer training on the set model reached .474939 at 696 steps versus .481724 previously, with little round benefit.

[After a sight line closes](development/columbitecue.csv), projected coverage improved two-player survival .517460 to .514765. Interruption alone remained uncertain. [After a nearby teammate fires](development/columbiteview.csv), test a quiet player's next second after a nearby ally shoots. Predict fire, death before firing or neither. Probing the ally's aim through walls and smoke improved .266941 to .260076 over 28,367 opportunities, 55/61 series. Muting anonymous sound estimates cost .002532, borrowing aim .006296 and reversing projected movement .002600. Staging event then outcome scored .258562 but worsened round prediction.

Run columbiteset, branch, compare, score, form, value, blend and deck with columbite prefix and 16.py suffix. Cue and view run separately. Three GPU seeds. Strict excludes teams, event and map. Intervals resample series with fixed forecasts. Readings overlap. Both reserves closed.

## Pyrolusite · Which player can join the next exchange?

Development only. Strict fits exclude the event, both teams and map. Paired 95% intervals resample 61 series with forecasts fixed. Clocks can overlap. First readings, separate team and map refits and controls test robustness on reused footage. Intervals omit tuning and refit uncertainty. Lower Brier is better.

**After a gun kill.** [Projecting rival openings](development/pyrolusitecue.csv) 125 and 375 ms ahead cut summed next-opponent Brier from .239970 to .231812 on 8,565 readings. Gain .008158 [.005407, .010935], .008845 first per round, .008388 on team refits and .009368 on map refits. Rival movement alone scored .231327 and killer movement alone .239585. Earlier, reversed and teammate motion hurt. With every current line blocked the gain was .008334. Forecasting the first damage direction before double kills and trades improved joint Brier from .222415 direct to .213600 and trade Brier from .075636 to .071890. The round gain against direct was .000577 [−.000297, .001484]. Movement alone added little to round prediction.

**Friendly response.** [Compare quiet teammates](development/pyrolusiteview.csv) beside the same shooter at the same time, with no estimated opponent on screen now or 250 ms earlier. Project 500 ms of movement toward eight points along the shooter's view. In 1,426 comparisons across 740 rounds, those projected to share a new line fired within a second 28.6% versus 16.0% of the time. After motion, equipment and position controls the difference was 6.85 percentage points [3.90, 9.82], 5.44 on first readings. Damage rose 4.38 points and trades 1.98, with uncertain first trade effects. Survival differed by −1.95 points [−3.94, .24]. Both teammates share the round outcome. This comparison cannot value a decision to peek.

Friendly firing Brier improved from .119238 to .117643. That gain did not carry to [five-second loss sets](development/pyrolusitescore.csv). On 2,797 eligible wound +2 s readings the three-seed GPU model with shared angles scored .711951 versus .711256 with empty channels over 1,024 outcomes. Run pyrolusitecover16 before pyrolusitescore16 with the same PYROLUSITE_CACHE directory.

**Round forecast.** [Focus](development/pyrolusitevalue.csv) credits living players near the likely target site who have not fired for three seconds and lack incoming clear rival lines now and 250 ms earlier. T strength and bomb proximity weight sites. Ambiguous approaches shrink the adjustment. Across 13,169 preplant wound +2 s readings Focus improved Half from .128871 to .128406, gain .000466 [.000094, .000836]. First per round .178895 to .178193 across 1,795 rounds. Gains were .000498 on team refits, .000467 on map refits and .000685 with equal round weight. At parity without an open line the gain was .001642 [.000354, .002973]. Reversing sites cost .000989 but shuffling quiet flags among allies cost an uncertain .000075. Site geometry has stronger evidence than identifying a particular reserve. The advantage over Sum at .128496 is unresolved. Focus was chosen after exploring windows.

[Learning history weights](development/pyrolusitelearn.csv) from three inner groups of series in each of 152 outer folds scored .130136, losing .001264 [.000464, .002176] against Half. Score and buy controls scored .130357. [Updating previous casualty probabilities](development/pyrolusiteflow.csv) with uniform loss timing scored .113540 versus Half .112829 on 6,638 readings with a previous forecast 1–5 seconds earlier. Keep Half as a control. Next measure how often quiet nearby players actually gain a trade line before the next casualty and whether forecasting that sequence adds to site geometry alone.

## Braunite · Who sees the same opponent and who recovers after a loss?

Development only. Strict excludes both teams, event and map. Repeated clocks overlap. Intervals are paired 95% series bootstrap intervals over 61 series with forecasts fixed. They exclude training and search uncertainty. Lower Brier is better. The wound +2 s tests cover 13,169 preplant readings across 1,795 rounds.

**Seeing the same opponent.** [Quiet teammates](development/brauniteview.csv) with no estimated opponent on screen now or 250 ms earlier were matched by shooter and clock. The friendly shooter had one estimated rival on screen, a spectator selection rule. Among 538 matched groups, projecting movement toward a new shared line separated 13.6% versus 3.3% rates of gaining sight of that rival within one second before the shooter died. Adjusted difference +8.39 percentage points [4.03, 12.73], +7.77 at first clocks, +8.04 before any casualty and only +0.23 for a different opponent. Surviving replies after gaining sight rose 4.68 points but survival overall fell 4.47 points. This cannot establish the effect of choosing to peek.

Friendly prediction improved from .045405 to .043862 across 8,755 opportunities. The staged forecast scored .043655. Team and map gains were .001537 and .001613. Reversing movement and borrowing another shooter's aim hurt. Borrowed movement was inconclusive. Anonymous sound added little. Ignoring smoke in future sight labels raised positives from 446 to 596. Only 38 of 333 trades had sampled sight before the ally fell. Another 174 showed it later and 121 lacked a sample with sight. In 114 trades the ally died by the first sample. Sampling every 125–500 ms misses fast exchanges.

**Competing fights.** [After a kill](development/braunitecue.csv), projecting the killer's allies improved three-way Brier for each rival's first damage exchange from .184504 to .179365 across 8,565 clocks and 24,655 rivals. Gain .005139 [.003249, .007074], first per round .004456, team .005159 and map .004944. The gain came from predicting exchanges with other enemies. Forecasts of challenging the killer worsened slightly. Reversed movement hurt, older movement matched and sound added little. Of 994 traders, 867 survived another 1.5 s or round end, 126 were countertraded and one died another way. Staging improved countertrade Brier from .013817 to .013589. Round gains were uncertain.

**Order of losses.** [First victim then remaining losses](development/braunitescore.csv) scored .597039 on the full five-second set against Deep .596886 and random member .598789. The first-victim Brier was .519154 versus .527177 when assigning first place uniformly within each predicted set. Stale gaze cost .002638 and wrong-player actions cost .001298. The auxiliary first-victim head scored .519220. Constraining each branch to include the first victim did not improve the complete set over Deep.

[Predicting recovery](development/brauniteturn.csv) used an explicit choice of the first casualty within each of the 1,024 predicted sets. Score the first side to lose a player crossed with net advantage at five seconds, plus no casualties. This improved seven-class Brier from .528779 direct to .524410, gain .004369 [.001939, .006931]. Team and map refits gained .003607 and .003760. First readings gained an uncertain .002295. Forecasting the first casualty before completing the set scored .524181. Recovery to parity or better improved from .079383 direct to .077443, or .077157 with the victim first. Uniform order matched recovery alone at .077453 but hurt identity prediction. The win gain over the direct sequence head was .000233 [−.000156, .000599].

**Site support.** [Adding quiet presence to Columbite Sum](development/braunitebridge.csv) improved round Brier from .128496 to .128000, gain .000497 [.000127, .000869]. First per round .178243 to .177507. Equal round gain .000724, team .000529 and map .000493. Improvement over Pyrolusite Focus .128406 remains uncertain, as does the advantage over rotating the quiet flags. [Keeping only the projected survivors](development/brauniteprice.csv) inside each set scored .128078 versus .128052 with all current reserves. Doubling survivor weight reached .127899 after exploration.

[Two allies covering the same approach](development/braunitevalue.csv) improved Focus to .128104, gain .000301 [−.000209, .000827]. Reversing sites scored .128395, rotating yaw .128251 and restricting to quiet allies .128346. Next test shared coverage with full prior history and resample more densely around first deaths.

Use a single BRAUNITE_CACHE directory for temporary data. Run braunitestage16 and braunitereply16 sequentially on CUDA. Run braunitebridge16 before brauniteprice16 and braunitedeck16. Score via braunitescore16 and brauniteturn16. Cue, view and value are independent. Three seeds, 696 steps for the set experiment and 522 for the recovery comparison. Both reserves stayed closed.

## Goethite · When does the trading player get a line?

Development only. Strict fits exclude the event, both teams and map. Repeated clocks overlap. Intervals resample whole series with fixed forecasts and omit exploration and fitting uncertainty. The wound +2 s studies cover 13,169 readings across 1,795 rounds in 61 series.

**Timing.** [Denser samples at impact](development/goethiteview.csv) covered 6,565 readings across 1,471 rounds. Of 244 same-opponent trade readings, 43 first showed the opponent before the friendly shooter fell, 9 had ambiguous timing, 143 showed the opponent afterward and 49 had no sampled sight. Additional poses moved four ambiguous cases earlier. On first clocks 56 of 82 came after death. Median first shot followed sampled sight by 203 ms among trades with sight. Friendly projections improved Brier for sight before the shooter fell from .049091 to .046853, gain .002238 [.001227, .003324]. Staging scored .046621. Sound and round gains were unclear. Sighting is estimated from poses, smoke and framing.

**A second enemy.** [Matched quiet teammates](development/goethitecue.csv) at 100 first readings in 47 series had earlier contact with another rival 53% versus 11% of the time when motion projected a new opening. Interception before a duel with the killer rose from 4% to 26%, difference interval 11.8 to 32.7 points. Trades rose from 1% to 14%, but tighter movement matching cut the gap to two points. Other-contact Brier gained .002923 and interception .000958, mainly on repeats for interception. Both teammates share the round outcome.

**Named replies.** [The 551-way forecast](development/goethitescore.csv) includes no unique first gun kill in two seconds, or a kill followed by no trade or a named trade within 1.5 s with survival status another 1.5 s later. The staged model scored .364529 against direct .364503. Older gaze cost .003044 and wrong-player actions .001103. Explicitly pooling other opposing lanes improved trader identity by .000212 [.000030, .000406] but first, team and map estimates were uncertain. Muting reports had little effect.

The trader was also the first ally to damage the killer after the loss in 454 of 476 trade readings and the first to fire in 400. Forecasting that damage first scored .064319 for trader identity against .064230 direct and .065670 with uniform identity at fixed trade probability. [Round forecasts](development/goethitewin.csv) barely changed after adding trader identity and survival to the same event law, .130482 to .130478. [Multiplying surviving trade odds by 1.3](development/goethitecal.csv) after inspecting alerts moved the 12% group's mean forecast from 16.3% to 19.7% against 21.6% observed. Overall gain .000079 [−.000279, .000451]. Keep the original forecast.

**Contested approaches.** [Rival movement through smoke-filtered sightlines](development/goethitevalue.csv) improved Brier for at least one ally exchanging gun damage with that rival within three seconds from .160842 to .158515, gain .002328 [.001616, .003081]. First, team and map gains .002275, .001935 and .002292. Reversed motion scored .159983 and ignoring smoke .160188. Individual lines scored .158450. Both allies exchanged damage in only 1,298 of 27,817 readings. Staging improved joint Brier .039708 to .039495 but first readings were flat.

[Adding shared coverage to Braunite Full](development/goethiteprice.csv) improved round Brier .128000 to .127709, gain .000291 [−.000210, .000805]. The combined gain over Columbite Sum was .000787 [.000122, .001485], team .000829 and map .000809. First per round .178243 to .177285 against Sum, interval touching zero. Retaining only pairs and threats still alive in each predicted casualty set scored .127890. The geometry is frozen. Next update it at the first casualty and test new lines before the next shot.

Run goethitechain16 and goethitehit16 sequentially on CUDA with three seeds using one BRAUNITE_CACHE directory. Run field, score, price, win, cal and deck with the goethite prefix and 16.py suffix. Cue, view and value are separate. Validation and confirmation stayed closed.

## Hausmannite · What changes in the first half second after a kill?

Development only. Strict fits omit both teams, the event and map. Fixed-fit 95% intervals resample series without accounting for model search or training uncertainty. Repeated readings overlap. Lower Brier is better. The post-kill, friendly and wound forecasts use different populations.

**Updating a live race.** From 8,565 preplant gun kills observed zero to seven ticks later, take additional looks after 125, 250 and 500 ms where the original anchor still has exact poses, the round remains preplant and the killer and at least one rival are alive. This leaves 8,220, 7,891 and 7,017 readings. Each look predicts only events still to come by the original kill +96 ticks. Do not interpret differences across these populations as improvement. Compare the models on identical readings at each look.

[Staging the first damage exchange](development/hausmannitescore.csv) before a double kill, named trade and trader survival cut named trader Brier at 250 ms from .144265 with frozen information to .130121 with fresh state. The gain was .014144 [.010716, .017552], first per round .013591, team refit .013713 and map .012959. At 500 ms the gain was .025581 [.021042, .030384]. Frozen also knows elapsed time and which candidates remain alive. The direct head scored .129644 at 250 ms. Staging had no clear advantage. Older motion cost .001461 and borrowing teammate movement .002555. Muting reports cost an uncertain .000334.

[Refresh one block at a time](development/hausmanniteparts.csv) using the direct head. At 250 ms frozen scored .144439, updating the killer .140273, the responding rival .137315, projected duel lines .134541, the rival and lines .132183 and everything .129644. These features overlap. Across 6,478 readings without a new opposing gun damage exchange involving the killer or any new shots by surviving rivals, full updates still improved .112904 to .101799, gain .011106 [.007896, .014427]. This signal precedes a recorded reply.

[Round forecasts](development/hausmanniteprice.csv) use current resources to value all 22 outcomes. On the killer's side, updating response probabilities at 250 ms improved .136976 to .136694, gain .000281 [.000071, .000487]. Holding the original round probability scored .138491. The gain over frozen responses disappeared on first readings. At 500 ms the response gain was .000599 [.000330, .000873]. These are much smaller changes than the gains in predicting the exchange.

**Friendly view.** [Sight after a teammate dies](development/hausmanniteview.csv) used a spectator-selected cohort and friendly features. Among 1,494 responder and death pairs, 46 had earlier estimated sight, 13 crossed the death interval and 1,435 had no sampled sight by the checkpoint. Of those 1,435, 221 acquired a line within one second. Median onset was 30 ticks after death. Median first shot followed onset by 12 ticks among those firing. Friendly projections improved line Brier .114029 to .104456 and trade Brier by .002307 [.000501, .004280]. Win Brier worsened .002278. At 250 ms fresh friendly state gained .006791. Gunfire sectors added .001772 for sight and .001319 for ordered reply. Footsteps hurt. Next isolate the timing and bearing of gunfire.

**The killer's response.** A [separate half-second study](development/hausmannitecue.csv) used 7,646 observations with available alternative anchors and a two-second deadline from the original kill. Staging a second kill and the killer's death improved .141800 direct to .141309 for round winner, gain .000491 [.000226, .000752]. Updating just the killer's pose gained .000202 over frozen, uncertain on first readings. Across 216 matched comparisons, closing all lines cut both deaths and repeat kills by 19.4 points. The round effect was unclear. Stricter movement matching weakened the survival result.

**Wound +2 s.** [Guard](development/hausmannitevalue.csv) credits contested approaches and recent damage when numbers differ, and penalizes movement into unreturned angles. T-win Brier improved .127709 to .127325, gain .000384 [−.000001, .000767] across 13,169 readings. First .177285 to .176764, team .127293 to .126931, map .127463 to .127096. Borrowing direction alone slightly beat Guard. The importance of exact direction remains unresolved. Lane improved first-damage Brier .407465 to .405384, mainly by identifying whether any contact occurs.

Use a single BRAUNITE_CACHE directory. Run hausmannitebank16 then gate and mix sequentially on CUDA with three seeds, then score, price, parts and deck with the same prefix. Cue, view and value are independent. Validation and confirmation stayed closed.

## Ramsdellite · Who starts shooting after a teammate dies?

**Separating ongoing fire from a new response changes the conclusion.** Detailed shot history predicts another shot, especially when someone is already firing. For players who have been quiet, updating the whole scene matters much more than refining shot history. The estimated direction of gunfire also predicts the direction of a turn. Whether that turn brings the killer into view remains uncertain.

### Predict the next shooter and the time

Use the same 8,565 qualifying kills and 31,693 readings as Hausmannite. Start 0–7 ticks after the kill. Update 8, 16 and 32 ticks later if still eligible. The deadline stays fixed at kill +96 ticks. Compare only within a clock. From each reading, forecast separately the first living rival to shoot anywhere, damage the killer with a gun and trade the killer. Each race has five rival slots × six 250 ms bins and a no-event class. Shorten the tail at the deadline and split tied credit. Time models survival across intervals, Direct normalizes all classes together. The three marginal forecasts do not encode a joint sequence. Brier here sums squared errors over classes. Binary round scores below have a different scale.

At +250 ms (7,891 readings), Rhythm adds precise fire timing, damage, steps and changes in pose to the existing scene. Compared with the same width and these channels blank, shooter and time Brier fell from .404404 to .396810. Gain .007594 [.005302, .009898], positive on 50/61 series. Team and map refits gained .008034 and .008311. First opportunity per round gained .011983. Using stale history scored .406149, borrowing another rival's history .405995. The shot channels alone reached .396347. The more detailed set has no clear advantage over that.

| Living rivals at reading | Readings | Fire gain | Hit gain | Trade gain |
|---|---:|---:|---:|---:|
| Any gunshot in past 750 ms | 1,807 | .031007 | .003850 | .003100 |
| None in past 750 ms | 6,084 | .000640 | .000083 | −.000130 |

The quiet group's fire interval spans −.000306 to .001539. Calling ongoing bursts a response to the death would overstate this result.

### Restrict the race to guns quiet for 750 ms

Onset leaves everyone in the scene and allows only those quiet rivals to win each race. Other players can fire without ending it. Both Frozen and Onset know who qualifies now. On 7,669 readings, refreshing the scene lowered shooter and time Brier from .405429 to .372319, gain .033111 [.028666, .037476]. First per round .447995 to .409316. Team and map gains .033507 and .033807. Hit time and identity improved .175180 to .159495 and trade .114562 to .107848.

Removing support cost .021116 on fire, static lines .015891, wrong motion .009298, older motion .004440. Removing anonymous sound channels cost .000695 and the map interval includes zero. The ablations leave coarse activity information available. Direct beat Onset on fire by .000643 [.000233, .001043]. Where everyone qualifies, specializing the training pool did not clearly help over the general race. Keep the direct competitor.

### Which changes predict the round?

- In the same 7,891 readings, estimate two prices for each double kill, trader and survival outcome according to whether the trade comes within 500 ms. Combine predicted trader probabilities with the old conditional double and survival mix. This assumes timing independent of those outcomes given identity and inputs. Killer-side win Brier .136728 beat state alone .137136 but did not improve the old .136694. Gain against old −.000034 [−.000165, .000090]. Keeping timing and dropping double and survival scored .136936.
- A separate half-second shooter study on 1,379 possible open lines estimates a follow-up kill and gun death through original kill +128 ticks. Updating pose reduced staged round Brier .153904 to .152840, gain .001064 [.000094, .001992]. A direct win fit with current pose scored .154692. Updating aim for follow-up kills and position for survival scored .152770, similar to updating both. In 292 matched pairs, rising forecasts corresponded to 8.2 points more follow-up kills and 14.7 points fewer deaths. The 5.1-point win difference was uncertain.
- At 13,169 separate preplant wound +2 s readings, Split adds sustained movement and growing separation near the likely site from a living recent killer. T-win Brier .127325 to .126828, gain .000497 [.000135, .000835]. Team .126455, map .126625. First per round .176764 to .176088 with interval crossing zero. The killer's own motion almost sufficed (.126855). Some separation predates the kill. Five-second loss advantage worsened .474993 to .475440. Evidence for a deliberate team response is weak.

### Direction of a turn

For 1,327 selected responders without sampled sight of their teammate's killer at +250 ms, predict signed turns exceeding five degrees over the next 250 ms. Adding the most recent anonymous gunfire sector to motion and activity reduced mean binary Brier .139025 to .137646 [.000555, .002221 gain]. Another listener .139246, stale sector .138834, unsigned .139242. Among 758 off-axis reports, 234 turns went toward and 85 away. The primary same-rival sight test gained .000799 [−.000265, .001877] over occupancy and motion. No convincing downstream trade or win gain. Next integrate predicted turn probabilities before predicting sight and return fire.

Development only. Strict refits exclude both teams, event and map, Teams allows the map and Maps holds out the map alone. Intervals use 10,000 paired series resamples of fixed forecasts. Many overlapping tests, thresholds and prior screens share this data. Selection and refit uncertainty are excluded. Neither validation nor independent confirmation was opened. No inference of perception or causality.

Reproduce from the Hausmannite caches with ramsdellitetime16, ramsdellitepulse16 and ramsdelliteonset16 in sequence, then score, parts, price and deck with the same prefix. Cue, value and view are separate studies. All scripts use the development data. Small aggregate results live in development/ramsdellite*.csv.

## Maghemite · Who hits whom after a kill?

**The next fight often involves someone else.** At +250 ms there were 7,669 readings with at least one living rival who had not fired during the last 750 ms. That group dealt gun damage in 1,312 cases before kill +96 ticks. About 39% of the first damage went to a teammate of the killer, splitting credit for tied first contacts. A trade-only forecast omits that action.

### Follow all the available targets

Build the full grid of living rival and opponent pairs at four Hausmannite readings. For each direction include recent movement, gaze change, resources, damage, flashes, nearby shot and step proxies, four-point lines through estimated smoke and projected exposure. A shared network forecasts the first quiet shooter, the first directed gun damage by that group, and the 22 outcomes of another kill, trade by any rival and trader survival. Trade and survival use the Hausmannite deadlines. All names are slots within the demo.

Link conditions damage on the first predicted shooter and the final outcome on who dealt that damage and whether it hit the killer. Integrate all branches within each seed. Direct learns the same outcomes independently with a shared encoder. Brier sums over 25 possible pairs and no qualifying hit.

| First damage pair at +250 ms | Strict | Hold teams and event | Hold map |
|---|---:|---:|---:|
| Link | .218696 | .218264 | .217391 |
| Direct | .218441 | .217763 | .217149 |
| Pool each rival's targets together | .242198 | .241734 | .240938 |
| Rotate recipients except the killer after fitting | .241501 | .241285 | .240388 |

Link gained .023502 [.019950, .027106] over Pool and .022805 [.019558, .026271] over rotated recipients. Rotating preserves the damage source and the killer's risk. Most of the gain over pooling is about **which target** gets hurt. Whether anyone gets hurt improved by just .000575 [−.000083, .001251]. Link versus Direct was unresolved across all readings, −.000255 [−.000891, .000369]. First per round favored Link by .001524 [.000395, .002648]. Removing projections from the pair grid cost .002010. Wrong movement, older movement and missing sound had uncertain costs in this comparison. Existing summaries still contain coarse activity.

### What carries through to round victory?

- Adding comparisons with each player's other simultaneous fights improved the joint double, trade and survival score .191887 to .191499 against equal-width blank channels. Borrowing comparisons from another living rival scored .192117. No clear improvement on the first hit pair. On all 7,891 readings at +250 ms the joint forecast gave killer-side round Brier .136647 versus .137136 from state alone and .136694 from Hausmannite Stage. The gain over Stage was .000047 [−.000081, .000170]. Pricing the first quiet hit pair alone scored .137144.
- Separately, at 1,379 half-second opportunities with a possible open line, model kills and deaths of the shooter and other allies through kill +128 ticks. Integrating the 16 outcomes scored .152106 versus .155278 for direct round prediction with ally geometry. Gain .003172 [.000351, .005840]. The gain over the previous staged model was uncertain, and first readings did not improve. Ally geometry helped predict another ally's kill (.125796 to .111329), though old geometry worked about as well.
- At 13,169 separate preplant wound +2 s readings, Reset adds teammates moving away from surviving rivals' earlier locations and quiet opponents near the alternate site. T-win Brier .126828 to .126367, gain .000462 [−.000087, .001012]. First per round .176088 to .175443 [.000046, .001273 gain]. Equal round weights .120146 to .119345. Team and map refits reached .125991 and .126164. Matched pre-kill movement performed similarly, wrong-player controls remained close and five-second mortality worsened slightly. The trajectory may already have been underway.

### Where the sequence fails

Predicting the next turn from anonymous gunfire direction still helped with the turn itself. Routing that prediction into sight, shots, survival, trades and wins gave no clear gain. Only 60 of 1,327 selected responders acquired a later estimated line to the same killer and then fired within the specified window. A second experiment on quiet guns conditioned the first hit on the first shot and trade on the first hit, retaining player and quarter-second bin. Shooter and time improved .371000 to .370234, but hit and time worsened .159245 to .159887. Trade and time .108009 to .108203, gain −.000194 [−.000534, .000137].

Development only, 10,000 paired series draws with forecasts fixed. Strict excludes teams, event and map. Intervals omit selection across many overlapping tests and refit uncertainty. Validation and independent confirmation remain closed. Rebuild from the Hausmannite caches using maghemitebank16, then chain, pair and cross with the same prefix. Score, focus, price and deck consume these forecasts. Cue, view and value are separate checks. Recorded cues and positions cannot establish awareness or causation.

## Ferberite · Both sides of the next fight

**The original killer was absent from 42.7% of the next gun kills.** At +250 ms, 2,068 of 7,891 eligible readings had another opposing gun kill by the deadline. Of those, 883 involved two different players, sharing credit for simultaneous kills. The forecast needs the rest of the server even when the replay is centered on one kill.

Start at the first qualifying sample 0–7 ticks after the original kill and update after a further 8, 16 and 32 ticks while eligible. Keep both currently firing and quiet players. Use all 31,693 readings from the same 8,565 original kills for development. End the next-event races at original kill +96 ticks or round end. Every live pair competes in both directions. Inputs include alignment, changes of gaze, movement, previous shots and damage, range-limited gunfire and step reports, flash and smoke estimates, and straight-line projections clipped at obstacles.

### Which intermediate predictions help?

At +250 ms, compare the same targets within each row. Brier sums over classes. The 16 outcomes encode whether the original killer was traded, another ally died, the killer killed again and another ally got a kill. Multiple occurrences within a role still count once.

| Target | How the staged model works | Direct | Staged | Gain and paired 95% series interval |
|---|---|---:|---:|---|
| Next lethal pair or none | Integrate over first damage pair | .298327 | .298929 | −.000603 [−.001143, −.000061] |
| Four roles together | Integrate over the first casualty role | .307291 | .305438 | .001852 [.000686, .002994] |
| Next lethal pair and new killer survival or none | Predict survival given a pair | .311679 | .311613 | .000066 [−.000066, .000199] |

The four-role gain held on first readings per round (.002798), team refits (.002543) and map refits (.002877). Joint training without conditioning scored .307030. Conditioning on a random occupied role scored .305972. The extra gain for true ordering is small and uncertain under the map split. Trade alone scored .060985 versus Hausmannite Stage .061935.

Updating the scene was more useful than changing the sequence model. For the lethal pair, the staged forecast scored .338466 with the initial scene, .310138 without projection, .308857 borrowing movement and .304003 with older motion. Removing all pair detail outside the initial killer's fights scored .364804. Removing the anonymous cue block scored .298806 with other activity still available. Muting those reports did not clearly hurt.

### Does the round forecast improve?

The next killer survives if still alive 96 ticks later or at earlier round end. Of 2,068 credited next kills, 1,816 had a surviving killer and 252 did not. Estimate win probabilities conditional on the new killer, victim and survival on training data, then average over predictions on excluded games. Ties average training features. Fit one randomly chosen reading per original kill. The baseline uses the same resources, positions relative to sites and counts without future branches.

| Original killer's side at +250 ms | Strict | Team and event holdout | Map holdout |
|---|---:|---:|---:|
| Current state | .137136 | .135336 | .136316 |
| Hausmannite trade, double and survival | .136694 | .134922 | .135731 |
| Four roles | .136561 | .134864 | .135381 |
| Next lethal pair alone | .136338 | .134713 | .135269 |
| Next lethal pair and survival, staged | .136238 | .134594 | .135159 |

Gain over state .000897 [.000305, .001447], over Hausmannite .000456 [.000047, .000851]. The first-per-round gain over Hausmannite was uncertain (.000329 [−.000489, .001153]). The contribution of survival by itself was unclear. Using the same pair probabilities without survival scored .136229. Substituting another player's movement still scored .136178. The wider choice of fights matters more convincingly than attributing a win to a specific movement.

### Movement and assistance

- On the separate 13,169 wound +2 s readings, Course adjusts Reset for changes in effective speed, approach to surviving rivals near the likely site, and the killer's recorded flash flag. Strict T-win Brier .126367 to .125696, gain .000671 [.000157, .001175]. Team .125343, map .125484. Linear extrapolation scored .126083 and swapped post-kill motion .126186. First per round .175443 to .174518 was uncertain and swapped motion tied. Five-second loss balance worsened .474993 to .478850. Only 72 of 140 changes of favorite were correct. Heavy screening limits interpretation.
- For 1,327 selected responders, model gaining a line to a point along the fallen teammate's sampled gaze. Adding a wall-clipped path to endpoint features improved .063410 to .052961. Accounting for early contact or closure gave .050628. The point can be empty. No convincing same-rival sight, trade or victory gain followed.
- Across 2,516 readings, test whether a previously quiet teammate damages an exposed rival before the original shooter falls. Projected lines improved the staged round forecast .165767 to .165373, gain .000394 [.000105, .000723]. The comparison with direct and the first-per-round result were uncertain. In 38 matched screened pairs the projected opener helped six times versus zero, but borrowed movement gave six versus one.

All results use development games. Strict refits exclude both teams, event and map. Intervals resample series 10,000 times with predictions fixed. They omit model selection and refit uncertainty. No validation or independent confirmation. The results cannot establish perception or causal effects. From the Hausmannite and Maghemite caches, run ferberiteduel16, roles and life with the same prefix, then score, price, survive and deck. Cue, view and value are separate analyses.

## Akaganeite · Who takes damage and what does it cost?

**Teammate intervention and the original shooter's survival need separate forecasts.** On 2,516 readings with a quiet helper available, modeling who resolves the threat first improved round Brier .165373 to .161098. A version ignoring helper hits scored .160968. The strongest explanation so far is distinguishing whether the shooter clears the angle or gets killed.

### The race to resolve a threat

The original killer has a head or chest line to an opponent. At least one living ally has neither fired nor dealt or taken damage since 15 ticks before the kill. Read at the first sample 0–7 ticks after the kill, then +16 and +32 ticks if eligible. Predict which event happens first by original kill +128 ticks or earlier round end. The killer can clear a named opponent, a quiet helper can land gun damage on one, or the killer can fall to any opponent. Ties and no resolution share a fourth class. An intervening active ally kill does not terminate the clock.

Predict the original shooter's death and clearance from the duel, then add ally geometry to identify help. Score all four results together. Brier improved from .568245 to .555662 over using duel geometry throughout, gain .012583 [.006238, .018616]. Average conditional win odds over the forecast branches. Strict gain .004275 [.001695, .006806] versus Ferberite's earlier help model, .006027 [.003460, .008500] versus direct. Team and map refits gained .004388 and .002017 over Ferberite, with the map interval crossing zero. On 941 first readings .185651 to .182845 was uncertain. The .000131 difference from ignoring help was also uncertain.

### From individual encounters to team losses

A separate experiment uses all 31,693 Ferberite readings. For each living recipient, name the first opposing source of gun damage and classify cumulative opposing gun damage before original kill +96 ticks. Use light under 40 HP, heavy at least 40 HP, or opposing gun death, which overrides damage. Include no event. This recipient-specific task allows simultaneous fights and multiple players to be wounded by one opponent.

At +250 ms across 7,891 readings, direct prediction of source and severity scored .737311 versus .738208 for predicting the source then severity. These scores sum across classes and all ten slots. Adding shot intervals, recent damage, steps and changes in lines and alignment gave .735602 versus .737880 with equal-width blank channels, gain .002279 [.000981, .003615]. Stale history scored .738286 and another player's recent activity .738842. Adding just recent damage reached .735632. Detailed footstep reports alone scored .738010. The gain mostly tracks recent damage.

Each team can emerge clean, with only light wounds, with a heavy wound but no gun death, with one gun death alone, with one gun death and another player wounded, or with multiple gun deaths. Compare 36 joint outcomes. Team loss balance uses the difference in gun deaths capped at two per side.

| Model at +250 ms | Joint Brier | Loss balance Brier |
|---|---:|---:|
| Direct team prediction | .443777 | .301004 |
| Predict first side hurt, then team outcome | .438630 | .296293 |
| Combine individual Tempo forecasts independently | .431385 | .295195 |
| Adjust the most likely reciprocal fight | .429643 | .285988 |

For each opposing pair, multiply the probability that each is the other's first damage source and the recipient later suffers a gun death, including death on the same tick. Choose the largest product. Those two deaths may both occur, especially if others finish the fight. Reduce their joint probability by this product, limited by the probability of neither taking damage. Reduce the neither outcome by the same amount and add it to each single-death outcome. The procedure preserves each player's probabilities and each side's six-state distribution. Combine the remaining eight independently.

This adjustment gained .001742 [.000707, .002759] over independence on joint outcomes and .009207 [.006941, .011542] on loss balance. Joint gains held in team and map refits (.001861 and .001982). First per round had an uncertain joint result but improved balance by .005712 [.001281, .009827]. Selecting a pair from death risk alone scored .430123 on joint outcomes and essentially tied on balance. Applying a similar penalty to all reciprocal damage hurt (.434183). Return fire can wound both players.

Fit the original killer's round price using one random training reading per kill. With the same first-side forecasts, adding wounds beyond deaths improved .136574 to .136538. Pricing the adjusted individual forecasts gave .136262 versus .137136 for state alone. It did not clearly improve on Ferberite's .136238 for next killer, victim and survival. Keep those forecasts separate for now.

### What movement and gunfire can explain

- At 13,169 preplant wound +2 s readings, Brace credits slowing near the likely site without HP loss and turning by injured opponents of a recent killer. Strict T-win Brier .125696 to .125297, gain .000399 [.000156, .000652]. Team .124912, map .125064. First per round .174518 to .174122 remained uncertain. A half-distance projection using wall constraints lowered mean squared endpoint error from 25,340 to 23,925 game units squared. The win benefit of map constraints alone remains uncertain. Removing visibility tied, and isolating turns after damage hurt. More than a thousand correlated development variants were screened.
- Across 1,327 quiet responders, add angular support from anonymous gunshot reports estimated at living teammates' positions. Predict whether a point along the fallen ally's last gaze is within 128 units of the killer's eye at the reading. Per-probe Brier .107062 to .101564. Among 139 projected openings .18572 to .16033. Proximity does not establish sight. No clear same-rival sight, trade or victory gain followed.

Development only. Strict omits both teams, event and map. Team refits allow the map and map refits exclude the map alone. Intervals resample series 10,000 times with predictions held fixed. They omit refit and selection uncertainty. Repeated readings overlap. No perception or causality claims. From Ferberite caches run akaganeiteinjury16, burden and tempo with the same prefix, then score, price, link and deck. Cue, view and value are separate checks.

## Lepidocrocite · Which opponent falls, and when does help convert?

### Keeping individual risk fixed

At the Akaganeite quarter-second reading, a shared network scores all living opponents in the ten-player grid. Each pair gets a four-by-four distribution over no opposing gun damage, light or heavy damage, and gun death for each player. Learn nine log odds ratios with a joint loss and an auxiliary first-source loss. The network's own individual predictions lost to Tempo on summed Brier (.736847 versus .735602). Keep Tempo's individual forecasts and use iterative scaling to impose just the new associations. Greedily match opponents by reciprocal risk. Combine five disjoint tables into 36 team outcomes. This leaves both teams' marginal distributions unchanged.

| Team injury forecast | All 7,891 | First of 1,777 rounds |
|---|---:|---:|
| Independent players | .431385 | .458619 |
| Akaganeite single pair correction | .429643 | .458859 |
| Fixed association per training fold | .430180 | .457646 |
| Learned death interaction alone | .429137 | .457216 |
| Learned full table | .428970 | .456787 |
| Rotate the opposing slot | .430917 | .458366 |

Against the old correction, the first-reading gain was .002072 [.000580, .003622], team refit .002017 and map refit .001873. On all readings the gain .000673 [−.000152, .001492] was uncertain. Most of the improvement over independence came from the highest-risk pair. Removing the cue block and step history did not hurt the association forecast. Rotating player activity and using stale projections hurt slightly on all readings. Every arm retains Tempo marginals. These tests cannot isolate what anyone heard.

The old correction still had slightly better gun-loss balance (.285988 versus .286797). Original killer side win Brier was .136271 versus state .137136 and Ferberite .136238. A second network learned associations for teammates using predicted overlap in their first attackers. Reweighting the opponent model to those team totals worsened joint Brier to .428993. The approximation cannot represent all pairwise interactions simultaneously.

### A calibration clue from replay

On 1,947 high reciprocal readings the strongest pair had exactly one gun death 63.94% of the time against 56.87% forecast. After seeing underprediction, move probability from both and neither to each single death, preserving individual risk. Scale the maximum legal move by the product of the two probabilities that the counterpart is the first source conditional on a gun death. The resulting estimate was 64.80%. A first source need not be the killer.

- Exactly one death Brier fell from .215607 to .208144. Against the old correction (.213671), gain .005527 [.002853, .008050]. First per round, .214062 to .208575 on 1,122 rounds. On the other 5,944 readings the gain was uncertain.
- Four outcomes for those two players improved from .592366 to .586839 against the old correction. Improvements persisted in team and map refits. These scores and the single-death score share the same change algebraically at fixed marginals. They are one signal. The adjustment has yet to be tested inside the 36-state model.

### Reactions around damage

- For 2,076 nonlethal helper hits, will the helper finish the rival, the original killer finish, either friendly fall first, or something else happen? Adding both fights' geometry to activity improved four-way Brier from .551819 to .519878, gain .031942 [.023523, .040108]. Swapping friendly headings was competitive. Quiet helpers alone had 86 opportunities and uncertain improvement. No clear win gain.
- Among 1,327 responders, changing the occupancy forecast with time barely beat recalibrating static occupancy. Adding living teammates' proximity and facing changes improved mean probe Brier .085768 to .084874. The target measures a rival eye within 128 units, including behind cover. Neither sight nor trade nor win gains were established.
- On 13,169 preplant pauses two seconds after a wound, Relay adds pre-injury gunfire and turns, yaw alignment and the victim's movement away from the shooter near site. Strict T-win Brier .125297 to .124391, gain .000906 [.000303, .001503]. Team .124032, map .124247. First per round .174122 to .173016, interval crosses zero. The 2,444 fresh follow-up readings improved .116384 to .113458. Swapping victim movement hurt .000359. Matched pre versus post windows were inconclusive and five-second mortality worsened .002115. Hundreds of terms and weights were screened on development outcomes. This is exploratory.

Strict excludes both teams, event and map. Team refits allow the map. Map refits exclude only that map. Intervals resample series with forecasts fixed and omit selection and refit uncertainty. Repeated readings overlap. Development only. From Akaganeite caches run lepidocrociteopponent16 and lepidocrociteally16 on GPU, then score, combine, duel and deck with that prefix. Cue, view and value run separately. Use BRAUNITE_CACHE for local predictions and offline cards.

## Crocidolite · Follow the shooter who finishes the kill

### What was already happening before damage?

Of 657 distinct eligible injuries followed by motion away from the shooter above 22 units per second, 321 were already moving away at that speed. The share was 48.9% [45.0%, 52.8%], 50.3% on fresh hits and 29.7% using another teammate's movement. Changing the observation windows gave 32.9% to 62.3%. A post-hit retreat alone is poor evidence that the hit triggered movement.

On 13,169 preplant pauses two seconds after damage, Flank adds victim facing, directional change and a low-ammo indicator to Relay. T-win Brier .124391 to .123885, gain .000505 [.000208, .000806]. First per round .173016 to .171875, gain .001141 [.000234, .002152]. Team and map refits .123552 and .123782. Five-second mortality and loss balance worsened slightly. Ammo can change when players switch items. The score is highly exploratory after screening hundreds of choices on these development labels.

### First source, gun killer and survival

The second study uses the existing 7,891 post-kill readings, a quarter second after the initial checkpoint. In the ten-player grid, 2,366 victim gun deaths occurred before the original kill plus 1.5 seconds or round end. First source differed from the killer for 158 deaths after splitting ties. In 280 cases the finisher died by any cause within a further 1.5 seconds, including on the kill tick. These counts can repeat events across readings.

Stage learns the first source and severity, then who finishes given the first source, then finisher survival. Flat jointly normalizes all 61 paths. Direct predicts 21 outcomes without a first source for lethal wounds. All predictions integrate possible events using prefix features alone. Summed Brier across ten recipients follows.

| Target | Stage | Flat | Direct |
|---|---:|---:|---:|
| All 21 outcomes | .754996 | .754781 | .755255 |
| Finisher or no gun death | .414594 | .413600 | .414615 |
| Gun death with finisher falling | .034014 | .034027 | .034022 |
| Different finisher | .018697 | .019157 | Unavailable |

Flat improved finisher identity over Stage by .000994 [.000445, .001576]. Stage improved the switch forecast over treating the finisher as independent of the first source by .001656 [.000875, .002362]. Against multiplying predicted death risk by the training rate of switches, the gain was .000602 [.000402, .000822]. Stage still forecast only 125 switches in total. Its estimate of 282 fallen finishers was closer to the observed 280. The corresponding Brier gain over training rates was .000206 [.000067, .000361].

### From individual exchanges to round odds

Apply the prior single-death correction to all matched pairs. Draw proportionally from all nine combinations where neither dies. Every player's injury distribution stays fixed. Team injury Brier .428970 to .428054, gain .000916 [.000473, .001345]. The first reading per round was uncertain. Team and map gains .000894 and .000975. Using Flat to replace the individual risks as well lowered gun-loss balance Brier from .283890 to .282859 and from .299924 to .298702 on first readings.

Expand the team model from 36 to 81 outcomes by tracking whether any finisher against each side falls. Assign reply risk conditional on each victim's gun death. This approximation can miss links between kills. Original killer side round Brier .136228 versus .136214 without the extra flags, .136238 for Ferberite and .137136 for state alone. No clear gain over the earlier fight models. Fine crosshair offsets in game units, short extrapolations of aim and movement and interactions with estimated gunfire and steps also failed to beat a matched blank. Both arms already had the original projections and demo cues.

### Coordinating after a teammate's kill

- Among 1,172 first nonlethal helper hits per trio, weapon, damage, shot and movement features improved prediction of another helper shot within 125 ms from .114439 to .094042, gain .020397 [.016169, .024673]. First of 748 rounds .110196 to .092669. Team and map .090474 and .091360. Substituting the original killer's weapon hurt .01274. Swapping firing histories was inconclusive. Combining predicted shots, repeat hits and lethality improved ten-way timing .701456 to .690810. No clear round gain.
- For quiet responders, stronger regularization in follow-up tests improved signed movement Brier .19487 to .19302. Direction was right on 402 of 705 movers. In 84 cases still alive without sight at half a second, subsequent trades were 8/31 after a rival shift toward a projected opening versus 2/53 otherwise. These are unmatched spectator observations. Small lateral probes gave little directional signal.

Development only. Strict refits exclude both teams, event and map. Team refits allow the map. Map refits exclude only the map. Intervals resample series with predictions fixed, omitting model selection and refit uncertainty. Starting from Lepidocrocite caches, run crocidolitefinish16 and crocidoliteaim16 separately on GPU, then score, fold, price, check, rare and deck with that prefix. Cue, view and value are separate. Use BRAUNITE_CACHE for local artifacts.

## Riebeckite · Who can answer the shot?

Read all ten players' active items, ammunition, reload status, attack clocks and recoil at the post-kill readings and 16 ticks earlier across 83 development demos. Check live health and ammo against independently sampled poses. These are spectator observations. The timers approximate readiness and cannot establish that a particular shot was available. At the quarter-second clock there were 53,099 live player observations over 7,891 pauses.

### Next 125 ms

A shared ridge logistic model uses facing, lines, opposing pressure, movement, flash and recent gun, step and damage reports. Adding weapon and timer data lowered the summed Brier for who fires from .312098 to .264199. Gain .047899 [.044007, .051861] across all 61 series. First per round .344158 to .293983. Team and map refits scored .256186 and .254197. Giving each player a living teammate's extra fields where possible scored .321037. The full training sweep timed out. For this test only, train both arms on the same seeded one-sixteenth sample in each fold and score all held actors. A shot does not identify its intended target.

### Who hits, who finishes and what happens to the finisher?

The GPU models use all training readings. Add active items to the Crocidolite 61 paths. Compare with an equal-width blank, holding the estimated opposing associations and the 36 round prices fixed.

| Summed Brier except round win | Blank | Current | First reading blank | First reading current |
|---|---:|---:|---:|---:|
| Individual injury and finisher outcomes | .754400 | .748075 | .860657 | .853099 |
| Killer identity or no gun death | .413553 | .408967 | .451164 | .444462 |
| Gun loss balance | .283080 | .280059 | .298376 | .293603 |

The first row improved by .006326 [.004822, .007891]. Team and map gains .006868 and .006775. Earlier items with projected clock decay scored .749223 and teammate assignments .757045. Direct prediction without first-source attribution scored .749018. Conditioning explicitly on the first source scored .748506.

Original killer side round Brier .136221 to .136200, gain .000021 [−.000188, .000223]. Adding equipment totals directly to the prior price model worsened .136214 to .136690 on the earlier fight forecasts. The strongest evidence concerns the next action.

### Other tests

- In the separate preplant injury study, 428 of 495 distinct zero-ammo cases had a knife, utility or C4 active. Among 214 low-ammo firearm cases, 170 had recorded shots matching the magazine drop. Updated win heuristic .123773 versus .123885, uncertain and selected on development.
- Transferring reply forecasts from 24,571 wounds to 1,172 helper trios improved ten-way timing .690810 to .685530. Fresh-trigger interruption by 250 ms improved .09208 to .08373. Predicted interruption was high at 12.1% versus 10.0%. The direct reply model nearly tied the sequence.
- Observed rival displacement toward a wider opening preceded sight then trade in 8/79 cases versus 1/79 the other way. This weakened on first deaths. Predicted direction did not reliably improve contact or wins.

Development only. Strict excludes both teams, event and map. Team allows the map. Map excludes only the map. Intervals resample series holding forecasts fixed. Overlapping readings and model selection limit inference. Build Hausmannite and Maghemite banks, then run riebeckitekit16, base, ready, time, price, score and deck with the same prefix and BRAUNITE_CACHE. Cue, value and view run separately.

## Arfvedsonite · Fire timing is easier to improve than round conversion

At 7,891 development pauses across 61 series, predict the next eight ticks of gunfire for each of ten slots. Use the +250 ms update after the first post-kill reading. Score every held slot, setting dead players to zero. Strict refits exclude both teams, event and map. Numbers below sum squared errors over players and classes per pause. They can exceed one. Round win uses ordinary binary Brier. Paired 95% intervals resample series with fits fixed.

### What changed the forecast

- With the existing features, using all eligible training actors per fold in place of a seeded sixteenth brought shot error from .264199 to .231864. The full pool has 53,099 live actor rows before splitting. Both models used the same ridge precision, so the relative penalty also changed.
- Adding thresholds around the eight-tick boundary and interactions with recent fire reached **.224918**, a further gain of .006946 [.005381, .008666]. Earlier equipment scored .283142 and a live teammate's equipment .289153. Without weapon features the full fit scored .288577. Team and map refits reached .223261 and .222900. At the first pause of 1,777 rounds, .261080 fell to .254851.
- Players other than the original killer contributed .005985 of the .006946 improvement. Estimated line, isolated step and gun report subsets all improved, but overlap. These are tests of the clock features inside those groups. They cannot show what anyone perceived. The delay uses empirical counter scaling, with no guarantee of mechanical eligibility.

### From firing to a target and a reply

For each shooter, cross six discharge times with 16 first-target outcomes. Each opponent can take damage without the shooter finishing them, die to that shooter with the shooter surviving, or die with the shooter also falling within a further 96 ticks. Include no damage. Stop primary outcomes at 96 ticks from the initiating kill and all outcomes at round end. Split first-hit ties. A shot and damage need not concern the same bullet.

The independent heads scored 1.621765, conditional sequence 1.613178 and single joint distribution 1.610262. The sequence improved over borrowing another player's activity by .041792. Removing estimated cues cost .001573 [.000096, .003132] on the joint task but showed no clear shot-only effect.

Reweighting the joint distribution to match held eight-tick shot estimates reached **1.562917**, improving 60/61 series. Gain .047347 [.042102, .053196], first per round .035398, teams .047489, maps .048025. Rotating those estimates among living teammates scored 2.633184. Early fire plus a named first target improved from .127088 to .123674. Preserving the target and fate probabilities while matching the firing rate did even better on this task at .123228. Use this version for review. Unrestricted reweighting slightly worsened target and fate error from .761980 to .762939.

A shooter's first target omits later kills and multi-kills. Mixing those kill estimates equally with the existing victim forecasts worsened gun balance from .280059 to .281894 even after the clock correction. Holding the interaction and round prices fixed, round Brier moved from .136200 to .136179, gain .000022 [−.000092, .000136]. First per round worsened .185233 to .185352. Retain the previous round model.

### Three separate checks

- Across 1,172 support trios, modelling competing shooters improved four-way outcome Brier from .53028 to .52160. Direct kill predictions tied the staged forecasts. Finer timing and wins were inconclusive.
- Across 8,631 surviving wounded player readings, firing within 250 ms improved .06533 to .06262. Among 782 with a plausible unflashed line and facing within 45 degrees, .16565 fell to .14799. Earlier clocks and wrong-player clocks weakened the overall result. Survival and win gains remain uncertain.
- Across 1,112 responder readings at +48 ticks after an ally death, refreshing friendly information improved next-half-second screen contact .06429 to .06032. The earlier forecast is scored on the same later-selected population. The separately eligible +40 checkpoint gained .00532 [.00200, .00938]. Trade prediction worsened. Test deceleration and covering fire during weapon delays next.

Development only. Repeated pauses and exploratory comparisons limit inference. Keep confirmation closed. Reuse the Riebeckite banks, kit, ready, base, price and time outputs in BRAUNITE_CACHE. Run arfvedsonitechain16 and arfvedsonitelogit16 sequentially on CUDA, then score, link, fuse and deck under the same prefix. Cue, value and view are separate studies.

## Aegirine · Which teammate reaches the threat first?

**The clearest gain for the round model came one step before the win prediction.** Among 7,891 development pauses at +250 ms, the 960-update Plain model improved the distribution of the next gun-death balance in 52 of 61 series. The round result remains uncertain.

| Outcome | Riebeckite Kit | Plain 480 | Plain 960 | Gain over Kit, 95% series interval |
| --- | ---: | ---: | ---: | --- |
| Ten players' injury and finisher outcomes | .748075 | .740946 | .738984 | .009091 [.006735, .011428] |
| Original killer traded | .059822 | .058477 | .057877 | .001946 [.001310, .002622] |
| Exact finisher survives reply | .197383 | .195370 | .194690 | .002693 [.001587, .003795] |
| Gun-death balance | .280059 | .276273 | .274514 | .005545 [.003846, .007279] |
| Original killer's team wins | .136200 | .136102 | .136040 | .000160 [−.000038, .000367] |

The first 1,777 round readings also improved on the player outcomes by .009285. Team and map refit gains were .010004 and .010218. First-per-round win Brier .185233 to .184881, uncertain. Plain changes width, batch size and optimization from Kit. Holding those fixed, doubling updates from 480 to 960 improved balance .001759 [.000838, .002681]. Map-only win Brier got slightly worse with doubling. Retain the earlier comparison for future scale tests.

### Timing and assistance

Race assigns first damage to ticks 1–4, 5–8, 9–16, 17–32 or later, ending at the original kill plus 96 ticks or round end. It learns how strongly to discount a shooter whose weapon timer runs beyond each threshold. At 480 steps this helped source and timing error .467951 to .465563 versus removing the discount. Plain still did better on the terminal outcomes.

For each player pick one opponent from current angles, open probes, flash timers and readiness. Who takes damage first, and from whom? Predicting each victim's time and source separately then combining those forecasts gave helper error .260701 versus .262849 for explicit pair logits, gain .002148 [.000239, .004014]. Pair beat a simpler direct fit at .264012. Swapping projected movement scored .269492, borrowing teammate activity .265787 and dropping estimated cues .262704. These scores sum errors across slots per pause. The product assumes independent timing and splits equal bins evenly. Observations split equal ticks.

Appending explicit same-target readiness summaries worsened player error .748460 to .749785. Just 31 of 235 exposed, weapon-delayed or unavailable player readings had a second ready teammate facing the selected threat through an open probe. These yielded 17 helper hits by fractional credit. This selection cannot establish the effect of cover.

### Separate development cohorts

- On 3,807 wounded-player readings, predicting a teammate hitting the original attacker within a second improved .06716 to .05285, gain .01431 [.00996, .01876]. Earlier poses scored .06199, wrong attacker .06775 and sightlines alone .05606. Team and map refits reached .05120 and .05115. Survival and round improvements were inconclusive.
- On 1,148 trios, naming the first outside shooter and timing scored .31816. Uniform timing cost .04180 and swapped histories cost .07700. Group incidence with the same individual allocation tied.
- Retaining +40 gunfire and projected coverage at +48 improved same-opponent sight .06032 to .05811. The same idea hurt at +40. Deceleration alone did not explain the earlier peak.

Strict excludes both teams, event and map. Intervals resample series with predictions fixed. Overlapping clocks and development selection limit inference. No confirmation data. Reuse the Riebeckite cache. Run aegirinecover16, race, order and scale sequentially on CUDA, then score, price, help, gain and deck under the same prefix. Cue, value and view run separately.

## Augite · Connect a player's next fight to the round estimate

**A replay can now show two estimates before the exchange.** For each live player, compute the chance the original killer's team wins conditional on the player dying to opposing gunfire by the original deadline and conditional on avoiding that event. Restrict the matched injury tables to that player's death and integrate the same 36 branch prices. The estimates describe associations in the forecast. A different play could change the entire exchange.

### Can the model predict the connection?

Rank players by the predicted variance between their two branches. The probability gap for the selected player averaged 17.15 percentage points. Score four outcomes crossing death and round result. The comparison uses identical death and win probabilities with independence imposed.

| Development test | Independent | Linked | Gain with paired 95% interval |
| --- | ---: | ---: | ---: |
| Strict, 7,891 readings | .387892 | .384982 | .002910 [.001751, .004032] |
| Strict, first in each of 1,777 rounds | .476737 | .477162 | −.000425 [−.003348, .002569] |
| Team refit | .381941 | .378947 | .002993 [.001889, .004111] |
| Map refit | .383188 | .380173 | .003014 [.001875, .004161] |

The gain weakened on first readings. As an offline check, after observing which branch occurred, the round estimate scored .131432 versus .136031 before the exchange. That comparison requires future information. In the 1,095 selected deaths, mean conditional win probability was 69.0% against 69.2% observed. The two pre-exchange forecasts above retain identical marginal round odds by construction.

### Training and reply timing

- Followed one training trajectory through 480, 960, 1,440 and 1,920 steps. Averaged the second half of each prefix and reproduced the earlier 960-step output. Strict ten-player error .740545, .738984, .739380 and .740102. The longer run helped map-only error by .001154 but left strict round Brier almost unchanged at .136045 against .136040. Keep 960 as the reference.
- Trained through an approximation that adds each player's injury-related change in round probability. Winner supervision at weight four scored .136077, realized injury value .136058 and heavy winner supervision .136318. All were scored with the original full team calculation. None surpassed the reference under strict withholding.
- In 2,366 gun deaths across overlapping pauses, the finisher also died within 96 ticks on 280 occasions. In 168, that death came after the original deadline. Split the terminal logits into survival, early death and later death. Extend the team law from 36 to 81 outcomes by recording a later fall on each side. The flags assume conditional independence across victims even when they share a finisher. Collapsing them reproduces the original law.
- The learned split improved early fall error .013810 to .013749 versus allocating a fixed fraction of predicted falls. Late error tied at .020797. Repricing with the extra flags scored .136036 against .136031 using the original prices on the same forecasts. The original prices remain preferable for replay.

### Other evidence

- For 8,796 injuries, projecting movement at impact improved Brier for teammate retaliation 0.5 to 2 seconds later from .101282 to .099425, gain .001856 [.000900, .002860]. Wrong attacker .101493. The victim could die before help arrived.
- In the outside-shooter study, given that damage occurred, recipient Brier improved .11455 to .06576 versus aim alone across 119 events. Before damage the gain over normalized group roles was inconclusive. Forty-nine of 72 missed calls involved a shot without damage.
- For 1,112 responders, retaining gunfire direction from ticks 9–16 improved sight error at +48 from .060322 to .059453. About half the gain came from unchanged inputs in silent cases after refitting. The expiry-only test was inconclusive. Test frozen weights next.

Development only. Strict withholds teams, event and map. Fixed-prediction intervals resample 61 series. Repeated readings and selection limit inference. With the Aegirine cache, run augitescale16, reply and utility sequentially on CUDA. Run score, price, link, grad, swing and deck under the same prefix. Cue, view and value are separate CPU studies.

## Diopside · Did help arrive while the player was alive?

**Timing changed the interpretation of most delayed hits.** In a separate development study of 8,796 injuries, 1,115 first teammate hits on the attacker arrived 0.5–2 seconds after impact. Of those, 826 came after the injured player died, three on the same tick and 286 before death or with the player still alive. Only 256 survived through two seconds. Modeling eight timing intervals improved three-way Brier .260504 to .256113, gain .004391 [.003169, .005591]. The gain persisted on first injuries, teams and maps. Win Brier .169252 to .169134 remained inconclusive.

### All ten players after a kill

At 7,891 quarter-second updates choose one threat per living player using current weapon readiness, sight probes, flash timer and alignment. Count the first other teammate dealing gun damage to that threat. The player can have struck first. Stop at the original kill plus 96 ticks or round end.

Among 53,099 live slots, 4,036 had a helper hit. The player survived in 3,781 cases, died after the hit in 73, and died by the hit in 182 including two ties. The narrower exposed group had 400 hits across 2,568 slots, with 254 survivors. The same action can count for multiple players.

Score 17 outcomes per player, three per possible teammate and two for no help. Sum squared errors across classes and slots. These are spectator predictions of events. Survival alone cannot establish rescue or intent.

| Method | Strict error |
| --- | ---: |
| Joint clocks for damage and death | .961589 |
| Direct order prediction | .957119 |
| Earlier product with self hits redistributed | .946327 |
| First then second distinct damage source | .945438 |
| Joint distribution over both sources | .944546 |

Using two distinct sources lets us identify the helper if the player also damaged the threat. Stage beat Direct by .011681 [.007239, .016641]. Gains were .020296 on first readings, .010717 in team refits and .011492 in map refits. The source models use more training updates, Augite gun-death estimates as a proxy for any death, and Direct ordering when both events occur. Against the earlier product, Stage gained only .000889 [−.001777, .003771]. Swapped movement cost .011888. Removing estimated cues had no clear effect.

### Win connection

For the player most likely to receive help, linking the helper event to team injuries improved the four-way help and win distribution from .410884 to .410056, gain .000829 [.000245, .001451]. First readings were inconclusive. The original killer also improved .000487 [.000235, .000733]. The most exposed player showed no reliable gain. This calculation keeps the marginal round estimate fixed. It assumes the helper fraction given a hit is the same across severities.

Separately pricing the most exposed player's five survival and help outcomes gave .136453 round Brier against .136514 with death alone and .136438 with any help. The earlier all-player estimate remained stronger at .136031.

### Other checks

- The apparent advantage of one gun report interval over another disappeared when both bearings used the same facing. Holding weights fixed, substituting a teammate's sector cost .000875 [.000283, .001601] on sight. Removing only the restored bearing was inconclusive. Angles and reports are proxies for perception.
- Across 425 outside firing opportunities, swapped burst histories cost .01585 on four outcomes. Removing motion helped .00557. Test the first missed shot as a new prediction time next.

Development only. Strict excludes both teams, event and map. Intervals resample 61 series holding predictions fixed. Repeated labels and model selection limit inference. With the Augite cache run diopsiderelay16 and source sequentially on CUDA, then score, price, blend, link and deck under the same prefix. Cue, value and view run independently.
