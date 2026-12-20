# Chimera replay desk · December 19

This offline prototype separates spectator predictions, player timing prompts and private review questions. It uses the scored development demos. It has no connection to a live game. The predictions have not been tested with players or on the independent confirmation set.

## First run

| Audience | Example emitted at the replay timestamp | Evaluation |
| --- | --- | --- |
| Spectator | T3's HE could catch CT3. | [60 of 94](development/castalert.csv) named the thrower and a first opponent damaged within two seconds. |
| CT player | Check your route and reserve time for a full defuse. | [323 preparation prompts](development/coachclock.csv) across 175 scored rounds. |
| Post-round review | You are separated from the team. Check for support before your next peek. | [106 of 322](development/coachspace.csv) preceded a death without a quick trade. Keep this out of the player feed. |

### What the numbers mean

**Spectator.** The map-transfer model requires a score of at least 0.5 and at least 64 ticks remaining on the estimated HE flight clock. It issued 94 calls across 88 rounds. Counting ties fractionally reduces precision from 63.8% to 58.3%. Correct calls led damage by a median 1.27 seconds. On the same snapshots, the release-time model got 46 right, the current-position model 47 and the bounce model 58. The last comparison is close. The average forecast score was 0.77, so the prototype avoids reading probabilities aloud. A whole spoken sentence could outlast the available warning.

**Player.** The clock rule assumes a 40-second fuse and five seconds to defuse with a kit or ten without. It uses the plant timestamp and the player's own equipment, movement and status. It has no estimate of route length. The preparation band leaves five to ten seconds beyond the nominal defuse duration. Across 237 additional urgent player-round prompts with at most five seconds of margin, only two players started a defuse within five seconds. A tap need not be a commitment. These counts cannot establish that the advice helps. The two prompt bands can occur in the same round.

**Review.** The model uses own state, recent fire and teammate spacing without opponent positions. It flags the first snapshot per player per round with a map-transfer score of at least 0.20 and nearest living teammate at least 600 straight-line units away. The outcome is an enemy kill within three seconds without another teammate killing that enemy in the next two seconds. Of 322 alerts, 216 missed and just 45 hits gave at least one second of lead. The simpler baseline had 102 hits in 316 alerts under the same distance gate. The replay cannot tell us whether a different peek would have worked.

## Reproduce locally

With the existing development caches, run [coachspace16.py](coachspace16.py), [coachclock16.py](coachclock16.py), [castalert16.py](castalert16.py) and [replaydesk16.py](replaydesk16.py) from the repository root. The exporter writes three local CSV files in outputs/chimera16 named replaydesk-player-local.csv, replaydesk-spectator-local.csv and replaydesk-review-local.csv. Filter by series, demo, round and seconds. Slots T1–T5 and CT1–CT5 follow each side's round roster order. Keep spectator information separate from player prompts. All example lines are generated without consulting future outcomes.

## Earlier coordination tests

[Paired firing surprises](development/partnersync.csv) from nested series-separated action predictions reduced round Brier by 0.000021 on teams and 0.000014 on maps. Both intervals included zero. [Action calibration](development/partnercal.csv) and [shared firing targets](development/cofiretarget.csv) suggest caution. Close teammates often faced the same opponent and matching their distance left few comparisons. These results informed the emphasis on timing and specific events.

## Review prompt for nearby damage

> T5 just lost health nearby. Could you cover their next move?

[Support check](development/coachbackup.csv) selects the first eligible snapshot per player and round. The player has neither fired nor lost health during the previous second. The nearest living teammate is within 600 straight-line units and has lost health in that second. The rule assumes access to teammate locations and health. No opponent position, damage source or future event enters the prompt.

The player dealt or received enemy damage in the following five seconds in 192 of 445 scored cases (43.1%). Without requiring teammate health loss the rate was 12.3%. Extra development gave 41.9% and 9.7%. Each rule selects its own first opportunity, so these comparisons can differ in round timing. Among cases with two teammates available and only one of the closest two hurt, the rate was 43.8% for the nearest and 24.4% for the second nearest. The same comparison in extra data was 41.5% and 31.5%.

Only 130 of the 445 prompts preceded contact by at least one second. There were 253 misses. The prompt remains a review question because a wall can separate nearby players, health loss need not come from an opponent, and contact does not establish a missed support opportunity.

## Timing and alternatives

Urgent replay prompts now use a short label such as “10s defuse · under 1s to start”. The margin is an upper bound rounded to the next whole second. The rule uses the player's own status. Another teammate may already be defusing. Do not treat this as an instruction to start.

[Smoke interruption](development/smokepass.csv) left a teammate with continuous potential sight in only three strict cases across development subsets. Two first hits followed in under 0.2 seconds. [Off-bomb gunfire](development/diversion.csv) coincided with defenders approaching the shooter in 9 of 29 matched examples, the same count as quiet controls. Neither pattern supports a reliable advance call.

## Does the support prompt identify the same fight?

[Matching across rounds](development/backupmatch.csv) on map, side, development subset, clock, plant status, health, movement and spacing, the quiet player dealt or received opponent damage within five seconds in 241 of 613 cases when only the closest of two allies lost health versus 75 matched controls when neither did. Both players had damage contact with a common opponent in 146 versus 17 cases. Comparisons with an injured second-nearest ally were less distinctive, especially when requiring at least one second of warning.

[Tracing prior attackers](development/backuptarget.csv) changes the interpretation. Of 445 scored prompts, 115 involved damage contact in either direction with a common opponent over the next five seconds. Only 34 involved both teammates dealing damage to the same opponent. The quiet player exchanged damage with a prior attacker of the hurt teammate in 83 cases, and the teammate was already dead by that contact in 45. Utility damage counts. A nearby threat is plausible, but the prompt cannot establish a missed opportunity to save someone.

[Shared-opponent forecasts](development/backupforecast.csv) use the same 445 prompts. Adding full spectator geometry, potential sight and aim to the player-side model reduces Brier from 0.19257 to 0.17429 on teams and 0.19271 to 0.17543 on maps. The player-side model also trails the simpler baseline on both splits. At a spectator threshold of 0.40 the map model gave 44 calls with 24 hits, 20 misses and only 11 hits at least one second before the quiet player's first damage contact with a common opponent. This is a contact prediction, separate from winning the round. The spectator features stay out of the player feed.

## When nearby teammates are separated by the map

The review feed now asks a different question when the map obstructs the direct line to an injured teammate. For example, “T5 took damage. The direct route looks blocked. Where could you regroup?” This wording requires both a blocked static ray test and a trusted navigation path at least 250 units longer than straight-line distance. It uses no enemy location.

[Of 445 scored prompts](development/supportline.csv), 105 met both conditions. In 11 of those 105 cases the two teammates dealt or received damage involving a common opponent within five seconds. Where neither condition applied, the count was 75 of 245. Extra development gave 16 of 86 versus 115 of 391. Looking at static rays alone, the scored rates were 15% blocked versus 32% clear. Geometry cannot establish whether a player could safely peek, and a clear line between teammates does not guarantee that they can see the same enemy.

[Refitting with route distance, path reliability, static rays and height difference](development/backupangles.csv) reduced shared-opponent Brier from 0.19123 to 0.18769 on held teams and 0.19129 to 0.18754 on held maps. Adding overlap of nearby visible navigation nodes worsened both scores for injury prompts. The map route model at a 0.30 cutoff produced 76 calls with 22 hits, only seven with at least two seconds before the quiet player's contact. Keep this as replay review. Run backupangles16.py with embreex 4.4.0.post1 and scikit-learn. The mesh approximation fixes eye height and ignores smoke, flashes and view direction.

[Testing an earlier cue](development/backupshot.csv), the nearest teammate started firing after half a second of silence while neither player had lost health for one second. The other player had damage contact in 345 of 1,055 matched cases versus 160 quiet controls. Only 153 cases provided two to five seconds of lead. A replay discharge does not establish that a player could identify the shooter.

[Weapon-specific checks](development/backupweapon.csv) found a common opponent in firearm damage events in 98 of the original 115 shared contacts. In just 26 cases both teammates actually inflicted firearm damage on the same opponent. This distinction matters when grading a player's decision to help.

## Can a teammate help in time?

[Matching on distance within 50 units](development/supportmatch.csv), plus map, side, phase, time, motion and health, left 145 pairs across scored and extra development. Both teammates had damage contact with the same opponent within five seconds in 36 clear-line cases versus 20 blocked-line cases. Requiring at least two seconds before the quiet player's relevant contact reduced that difference to 11 versus 10. Static geometry helps describe a fight but offers little evidence for an early warning here.

[Ranking helpers by route distance to the attacker](development/supportpath.csv) correctly picked the first teammate to deal firearm damage in 69 of 734 scored opportunities over three seconds, compared with 63 by straight-line distance. Neither rule identified more than 35 with one second of lead. In 636 opportunities nobody else hit the attacker. This comparison requires the attacker's position and belongs in spectator analysis.

[Round-winner refits](development/supportround.csv) tested whether players who took damage, fired or stepped in the last second had a nearby teammate with a loaded gun, no reload and no estimated flash impairment. After controlling for straight-line support, the team-level route, static line and smoke-adjusted line features worsened full Brier by 0.000370 on teams and 0.000392 on maps. Pairing individual activity with the actual support scores performed similarly to rotating them among living teammates. Only preplant forecasts changed. The round model and player prompts remain unchanged.

## A longer spectator call

> T5 has the bomb. Watch the nearer site for a plant in the next 20 seconds.

The spectator feed now includes 245 of these calls. In held-map development, **175 named the correct region within 20 seconds and 158 gave at least five seconds of warning**. The other 70 missed the region or the deadline. Each round gets one chance. Suppress the call if the carrier is already in a bomb zone at the first qualifying snapshot. The forecast uses two [anonymous regions learned only from previous rounds](development/plantregion.csv) in the same demo. The region closer by navigation distance may differ from the closest by straight-line distance. No A/B labels are asserted. Only 518 of 774 scored rounds had enough history and an eligible carrier. Of 919 positive windows, 59 had less than 300 units of separation between the two distances from the final plant, and remained in scoring.

[Before suppressing zone calls](development/plantcalls.csv), the 0.60 threshold gave 216 correct calls in 291 rounds, three wrong regions and 72 rounds without a plant in time. Mean confidence was 78.5% against 74.2% correct. Median lead on correct calls was 8.58 seconds compared with 4.67 for the carrier-only model at similar precision. The full model gave 172 correct calls with at least five seconds of warning versus 108 for carrier-only. It always selected the nearer region at this threshold. The improvement is in **when to call**, with no evidence yet of predicting late switches. A [simple 900-unit distance rule](development/plantwatch.csv) caught 171 plants at least five seconds early but used 372 calls and counted either region as correct.

[Three-outcome Brier](development/plantcall.csv) sums squared probability errors for nearer plant, farther plant and no plant within 20 seconds. Including defender positions and movement versus attacker features alone reduced this score by 0.01664 on held teams and 0.01572 on held maps. Both improvements appeared across all 16 series. Sorting defensive features independently by strength instead of aligning to the carrier's regions cost 0.01386 and 0.01328. Consistently reversing region order preserved most of the accuracy because the refit can learn that reversal. This is an objective forecast, separate from round-win prediction. Thresholds are exploratory.

Run plantregion16.py and plantwatch16.py after forkpath16.py, then plantcall16.py and replaydesk16.py. The exporter uses only the saved predictions, current carrier and zone flag for these calls.

### What accounts for the longer warning?

[Refitting without defender proximity](development/plantmotion.csv) worsened the three-outcome Brier score outside the zone by 0.01481 on teams and 0.01441 on maps. Removing recent defender movement changed that score by less than 0.0005 in either direction. The strongest contribution comes from where defenders stand relative to the objectives. [Keeping positions and just the carrier's movement](development/plantmotioncalls.csv) yielded 163 correct held-map calls at least five seconds early with 67 misses, versus 158 and 70 for full movement.

[The timing audit](development/plantcalltime.csv) found two of 245 outside-zone calls on held maps had earlier sampled carrier occupancy. Outside at the call does not guarantee the carrier never entered. At equal retrospective volume of 291 calls before zone suppression, full had 172 early hits to the carrier model's 97. It also had fewer total hits, 216 versus 220. These retrospective cuts depend on the score distribution across rounds.

[Counting all 518 eligible rounds](development/plantutility.csv), award one point for a correct region at least five seconds ahead and subtract one for a false call. Abstentions and late hits earn zero. Held-map totals were 88 for full, 22 for carrier alone, 75 for the attacker model with team health and counts, and 96 for positions plus carrier movement. The paired interval comparing full with the attacker model includes zero. These points illustrate a tradeoff and have not been validated with viewers.

[Farther-region plants](development/plantfar.csv) appeared in 38 of 919 positive windows, including 31 on Nuke. Only 16 had well-separated endpoint labels. Only six had stable possession by the eventual planter and strong agreement between both distance measures that the other region was closer. A switch in tactical intent cannot be inferred from this label. Check floor assignment before interpreting Nuke calls.

### Stacked sites and recorded plant events

[Navigation and straight-line rankings](development/plantheight.csv) disagreed on 755 of 1,340 eligible Nuke snapshots. The earlier distance label also assigned some completed plants to the wrong floor. [The site ID audit](development/plantsite.csv) mapped each demo's two anonymous event IDs to the regions using only earlier plants. Both IDs had appeared before 43 of 47 assessable plant rounds. In those 43 rounds, closest 3D anchor agreed with the recorded site in 39. A floor-aware assignment agreed in all 43. Four rounds lacked both earlier IDs and remain unverified.

[The alternate scoring rule](development/plantfloor.csv) uses the two historical groups' median heights where they differ by at least 240 units and neither group spans more than 96 vertical units. If the final plant is within 64 vertical units of a median, use that floor for the label. This changed 15 windows across four rounds, all on Nuke and all previously flagged as ambiguous. No extra development windows covered Nuke. This rule was devised after inspecting development errors.

[Rescoring identical calls](development/plantfloorcalls.csv) changes held-map spectator accuracy from 175 to 178 correct out of 245. All three apparent region mistakes were label errors. The remaining 67 calls had no plant within 20 seconds. This corrects evaluation only. The model still always called the closer region at this threshold. Preserve the original labels for reproducing earlier experiments. Run plantfloor16.py before plantsite16.py.

### Does forecasting the plant improve the round forecast?

[Miss audit](development/plantmiss.csv) checks the first outside calls against the recorded plant clock. Of 67 held-map calls with no plant within 20 seconds, 10 had a later plant and 57 ended without one. Attackers still won 24 of those 57. Extending the horizon to 30 seconds would recover only seven plant events, five in the originally labeled region. This audit uses the original region labels throughout.

[Route comparison](development/plantrouteaudit.csv) uses the same 245 calls and floor-corrected scoring. When a living attacker other than the carrier had a shorter route to the called region than every defender, 163/210 planted there within 20 seconds and 159/210 won. Otherwise 15/35 planted and 16/35 won. The difference persisted after balancing coarse bins of carrier distance, approach and live player advantage, with just 34 rounds of matched weight per side. Selection already uses team positions. This is spectator context and cannot establish what a player knew or should have done.

[Nested winner refits](development/plantbridge.csv) test all 5,831 eligible development windows, including those without alerts. Run plantmiss16.py, plantrouteaudit16.py and plantbridge16.py after the plant call, motion, floor, event ownership and territory mix studies. Inside each outer training fold, three groups of series generate out-of-fold predictions for the winner model. A refit on all eligible outer training rows reproduces the original held-out plant probabilities. Only the training labels change in the floor sensitivity. The base uses the step ownership design. Direct adds the full plant inputs. Original further adds the two regional probabilities. Total combines those probabilities, compact adds their sum to base alone, and clock interacts their sum with elapsed time on top of direct.

Positive gain means lower Brier loss. Uncovered forecasts have zero paired difference. Eligible gain renormalizes the covered weight. Incumbent gain separately tests adding half the paired prediction change to the retained forecast. Versus direct, original gained 0.000107 across held teams and 0.000113 across held maps, improving 12 and 11 of 16 series respectively. Versus base, original gained 0.000004 and lost 0.000387. Compact also lost 0.000119 across maps. The near-region teammate distance flag lost 0.000273 across maps against a control for having another attacker alive. The strong association among alerts did not generalize to a useful standalone winner feature. Keep the retained model. Series bootstrap intervals describe repeated development exploration only.

### Will the round end before the plant?

[Competing outcomes](development/plantcompete.csv) separate 919 windows with a plant within 20 seconds, 747 with a round ending without a plant and 4,165 still in play without a plant. A plant takes priority if both events occur. The two round clocks agree on all 29,258 development rows. End ticks enter labels only. Run plantvision16.py and plantcompete16.py after the previous studies and pastview16.py, then competealert16.py and plantcontact16.py. Gains here use only the 5,831 eligible windows with weights recomputed within that subset.

Adding team sight estimates to route inputs reduced Brier loss for a round ending without a plant by 0.001043 across held teams and 0.001047 across held maps. The model underpredicted that event on held maps (11.2% mean against 16.8% weighted rate). Separately identifying the carrier and closest living teammate by straight-line distance did not improve these estimates. Only 466 windows changed sight features under teammate rotation. Sight estimates cover the last two seconds among current survivors and cannot establish attention.

With identical route and role sight inputs, forecasting all three outcomes improved plant Brier by 0.001074 and 0.001060 over binary logistic fits. Adding the two event probabilities to direct round refits improved winner Brier by 0.000300 and 0.000364, each positive in 13/16 series. The nested procedure follows plantbridge16.py. Against the simpler step ownership model, the compact two-probability extension gained 0.001190 and 0.000880, but both series bootstrap intervals include zero. No change to the retained forecast.

[First calls for either site](development/competealert.csv) at 60% suppress a first crossing inside a zone. On held maps the team sight model called 246 of 518 rounds. It caught 182 of 241 observable plant opportunities with 64 false alarms, 166 hits at least five seconds ahead and a median successful lead of 10 seconds. Average confidence was 75.8% against 74.0% accuracy. Summing the earlier regional predictions yielded the same 182 hits with 68 false alarms. The four fewer false alarms are an exploratory result.

[Recent combat](development/plantcontact.csv) uses the earlier 245 regional alerts. Here the teammate is the noncarrier with the shortest route to the called region. After matching on coarse carrier range, relative arrival distance, live balance and movement, plant frequency was 59% when this teammate fired in the last second versus 79% otherwise. Only 34 rounds of matched weight per group support this comparison. These spectator associations do not establish that shooting delayed a plant.

### How much should a short round count?

[Calibration audit](development/plantbias.csv) shows why the scoring population matters. On held maps, the team sight model underestimated the chance of a round ending without a plant within 20 seconds by 0.76 percentage points per sampled window. Giving every eligible round equal weight increased that gap to 4.95 points. Giving each series equal weight and then each round within it equal weight increased it to 5.56 points. Short rounds contribute fewer windows. Duration and final window counts are retrospective diagnostics only.

[Training weights](development/plantweight.csv) compare equal windows, inverse square root of eligible window count, equal rounds and equal series with equal rounds within each series. Weights are recomputed in each training fold and normalized to mean one. At inference the model never receives the final count. Run plantbias16.py and plantweight16.py after plantcompete16.py. The latter imports plantrole16.py.

For the default equal-series evaluation, equal-round training improved no-plant end Brier by 0.00429 across held teams and 0.00390 across held maps (14 and 13 of 16 series improved). Held-map forecasts rose from 11.2% to 14.2% against 16.8% observed. But when each window counts equally the held-map loss worsened by 0.00191. This change targets a different population. It does not demonstrate better winner prediction.

[At the 60% spectator threshold](development/plantweightcalls.csv), held-map plant hits fell from 182 to 181 and false alarms rose from 64 to 72 with equal-round training. Adding movement, team combat counts and the last second of firing and HP loss for the carrier and closest teammate and defender by route gave 184 hits with 69 false alarms. Of those hits 170 came at least five seconds early. Role attribution failed to reliably beat team totals, rotating events among living teammates or using the preceding second on Brier loss. Keep the existing alerts.

### Does reweighting help predict the winner?

[Paired alert changes](development/plantdisagree.csv) explain the extra false alarms. On held maps equal-round training added 11 calls, only three correct, and removed four incorrect calls. It advanced 15 warnings, moving four hits beyond the 20-second horizon. Six later calls stayed correct. The first crossing was identical for 221 issued calls.

[Winner calibration](development/plantwinbias.csv) compares the step ownership refit with the retained forecast. The retained forecast underestimates attacker wins more on eligible windows but has better Brier loss by 0.00571 on teams and 0.00489 on maps, especially from 60 seconds onward.

[Nested training comparisons](development/plantfactor.csv) use w for equal windows and r for equal rounds. For compact and full the first letter weights the competing event fit and the second weights the winner fit. Compact adds both probabilities to step ownership. Full also includes the route and team sight inputs used by the event model. Direct uses those inputs without event probabilities. Weights are recomputed inside each training split. Eligible scores reweight just the 5,831 windows. Full gains preserve original development weights with zero change elsewhere. Transfer adds half the paired probability difference to the retained model, clipped to the unit interval.

Equal-round weighting at the event stage changed full winner Brier gain by −0.000012 on teams and +0.000013 on maps with window-weighted winner fits. Neither difference was reliable. With equal windows throughout, adding both probabilities over direct improved the retained forecast via transfer by 0.000082 and 0.000083. The raw full fit still trailed the retained forecast. Compact transfer lost on both splits.

[Matched shuffle](development/plantshuffle.csv) averages the loss over every possible donor adjustment within the same series, 20-second elapsed band and sign of player advantage. The actual team sight adjustment beat this average by roughly 0.000070 on both splits. Matching further on predicted plant probability in 20-point bands reduced that margin to 0.000046 on each, with both series intervals spanning zero. The gain may largely reflect plant likelihood. Keep the retained forecast. These are development diagnostics, with repeated windows and exploratory choices. Run plantwinbias16.py, plantdisagree16.py and plantfactor16.py after plantweight16.py, then plantshuffle16.py.

### How far ahead should the spectator call a plant?

[First outside calls](development/horizonalert.csv) use the 60% threshold across 518 eligible rounds. On held maps the 10-second model gave 88 hits and 38 false alarms with a median successful lead of 6.2 seconds. The 20-second model gave 182 hits and 64 false alarms with 10.0 seconds of lead. Extending to 40 seconds gave 192 hits and 92 false alarms with 13.6 seconds of lead. Each horizon has its own success criterion. Only two five-second calls survived the zone filter. Keep the 20-second option. Its 182 hits cover 239 possible rounds under the stricter requirement of an outside window before the plant, versus 241 possible if inside windows count too.

[Winner refits](development/planthorizon.csv) reuse the nested window-weighted fits with team sight. Adding both 20-second event probabilities to the direct model produced the largest point gain of four horizons on both splits. The incremental gain from adding the end probability alongside the same fit's plant probability was only 0.000055 across teams and 0.000045 across maps. At 20 seconds both probabilities beat their log odds relative to the ongoing class. Two separate binary event models came close. [After matching](development/horizonshuffle.csv) on series, elapsed time, live balance and plant probability, the incremental half adjustment for end probability beat shuffled assignments by 0.000009 on both splits. Both intervals include zero.

[Clock audit](development/planthorizonbias.csv) found no still-unplanted live round at 115 seconds in the development sample. [Removing that possibility](development/horizonlimit.csv) whenever the horizon reaches 115 seconds and proportionally rescaling the other two probabilities improved held-map three-class Brier from 0.323525 to 0.320171 at 20 seconds. It affected 256 windows. Plant Brier alone worsened by 0.000225. This rule depends on the replay clock configuration and has not been applied to the alerts or winner model. Run planthorizonbias16.py and planthorizon16.py after plantfactor16.py, then horizonalert16.py, horizonshuffle16.py and horizonlimit16.py.

### Can five-second intervals improve the 20-second forecast?

[Four conditional forecasts](development/planthazard.csv) use the same original snapshot. For each interval, only training examples still live and unplanted at its start enter the fit. Every test snapshot receives all four forecasts. Each step adds plant and end probabilities scaled by the chance of reaching that step. At the 115-second deadline, the end rule assigns unspent probability to an ending without a plant. The ratio rule divides it proportionally between the two events. The direct model gets the same controls at 20 seconds. The clock variant adds four indicators for whether the deadline falls within 5, 10, 15 or 20 seconds.

Held-map three-class Brier was 0.323525 for direct, 0.319721 for direct with the end rule and 0.321158 for the four-step model with that rule. Clock indicators plus the end rule gave 0.319678, an uncertain difference from the simpler correction. The direct end rule preserves plant probabilities exactly. [Calibration](development/hazardcal.csv) for endings still needs work. The corrected direct forecast averaged 11.7% against 16.8% observed under series and round weighting.

[Outside alerts](development/hazardalert.csv) at 60% on held maps went from 182 hits and 64 false alarms with direct to 177 hits and 54 false alarms using four steps with the end rule. Median successful lead fell from 10.0 to 9.8 seconds. [Nested winner fits](development/hazardwinner.csv) showed no reliable incremental benefit from the deadline correction over the original event probabilities. Keep the existing alerts and winner model. Run planthazard16.py after plantweight16.py, then hazardalert16.py, hazardcal16.py and hazardwinner16.py. The latter also checks plantfactor16.py predictions.

### Can recent cues predict when the carrier speeds up?

[Carrier pace forecasts](development/leadpace.csv) compare average horizontal path length per second over the next one or two seconds with the preceding second, sampled twice per second. A surge or brake requires a change of at least 60 game units per second. The label follows the original player even after a handoff. Of 5,831 eligible windows, 160 lacked a linked five-second snapshot from which to recover the earlier motion. Requiring the carrier to survive to the label left 5,637 one-second and 5,593 two-second observations. Plant and winner fits retain all eligible windows.

The baseline includes route distances, recent movement of the carrier, nearest noncarrier attacker and defender by route to the nearer region, and four half-second carrier speeds and their squares. Adding carrier and team counts for firing, HP loss, possible sight in each direction and emitted steps improved one-second surge Brier by 0.00361 on held teams and 0.00337 on held maps. There were 566 surges. On maps the forecast averaged 11.5% against a weighted rate of 10.3%. Removing step features cost 0.00312 and 0.00283 respectively. Carrier steps plus availability and teammate presence flags already gained 0.00245 and 0.00256 over movement alone.

The route leader is the living noncarrier with the shortest route to the region, even if still behind the carrier. Adding that player's cues did not reliably beat team counts, the second attacker by route, the closest teammate in 3D or the prior second for one-second surges. Roles are assigned at forecast time. These are spectator associations. Steps can reveal movement missed between samples. They do not establish hearing or a response to a teammate. The cue additions showed no clear winner gain over the movement baseline. Run leadcue16.py and leadpace16.py after plantrole16.py and the sound and sight caches are available.

### What do footsteps add after measuring movement more often?

[All ten slots](development/paceall.csv) contribute 48,799 living player observations in the 5,831 preplant windows. The next second is observable for 47,607 linked survivors. There were 4,396 surges and 4,782 brakes by the same 60-unit criterion. The forecasts use ridge regression with training-fold scaling and predictions clipped to the unit interval. Within each series and round, observed player snapshots share weight equally. The coarse baseline includes speed bands, facing, turning, vertical motion, crouch, health, weapon state and team movement. Run pacekin16.py and pacehear16.py to check the inputs, then paceall16.py after building the finepose16.py cache.

Adding eight horizontal speeds from the last second, their squares and final speed bands improved surge and brake forecasts in all 16 development series on both splits. On held maps, surge Brier fell from 0.073405 to 0.069873. Gains were 0.00376 for carriers, 0.00353 for other attackers and 0.00330 for defenders. The finer model still forecast 10.5% against 9.6% observed. This gain measures movement prediction only.

The additional gain from a player's own recent steps shrank from 0.000597 at 2 Hz to 0.000205 with 8 Hz movement. Counting other players emitting steps added another 0.000090. Estimating which steps were in range did not reliably beat those counts or an alternate teammate listener. Each half-second uses the last emission per source and an interpolated listener position. A radius test cannot establish hearing. The alternate listener keeps the original set of sources and can therefore count its own steps. Treat these as replay diagnostics.

### Which player should the spectator watch?

> Watch T2 for a burst of speed in the next second.

[First alerts](development/pacealert.csv) pick the highest scoring living player at the first threshold crossing, before checking survival or missing outcomes. The example above comes from the local replay export. The slot number is local to the round. This is a one-second cue for a replay overlay. It does not predict whether the move is tactically sound.

At a 0.40 cutoff, the 8 Hz model issued 450 alerts across 518 eligible held-map rounds. Of these, 285 were confirmed, 153 were false and 12 could not be scored. That gives 65.1% precision among observed cases and 63.3% confirmed across all calls. Mean score among observed calls was 49.7%, so avoid displaying it as confidence. [At those same timestamps](development/pacecast.csv), the 2 Hz and 8 Hz choices differed on 70 of 438 jointly observed calls. Only the finer choice was correct 24 times and only the coarser choice eight times. Against selecting the largest difference between last eighth-second speed and prior one-second pace, the corresponding counts were 31 and 15. This comparison favors moments selected by the finer model. Adding step counts changed ten player choices and broke even on hits.

[Nested round forecasts](development/pacebridge.csv) fit pace models on linked survivors in three inner series groups and score all current living players. The direct baseline adds the most recent and mean 8 Hz speeds over the last second to the step ownership model. Pooling uses team sums, clock interactions, carrier values and contrasts weighted by territory and proximity to opponents. Adding predicted pace changes from movement and step counts worsened winner Brier by 0.000173 on teams and 0.000224 on maps over direct. Neither interval excludes zero. Assigning scores to the correct players did not beat cyclic reassignment. Keep the winner model unchanged. Run pacepool16.py, pacebridge16.py, pacealert16.py and pacecast16.py after paceall16.py and plantfactor16.py. Only aggregate scores are tracked.

### Does the next move expose a player to gunfire?

[Only 30 of 450 speed alerts](development/pacecastdanger.csv) on held maps involved firearm damage dealt or received by the named player within two seconds. The movement cue alone seldom identified an imminent fight.

[Projected paths](development/pacedanger.csv) gave a stronger signal. Among 48,153 living player observations outside estimated enemy sight, 488 took firearm damage within one second. The baseline included current and recent sight estimates, aim, enemy proximity, health, firing, 8 Hz movement and step counts. Adding static torso sightlines under possible movements by both sides reduced held-map Brier from 0.010431 to 0.009679. It beat the baseline and backward projections in every development series on both splits. Adding nested pace forecasts and their interactions with exposure did not reliably help. The separate sight label measures estimated visibility exactly one second later among linked survivors. Damage labels include all living players through round end or one second, whichever comes first.

> Watch T4 here. They could take fire in the next second.

[First spectator warnings](development/dangercast.csv) at a score of 0.30 identified 79 hits in 161 calls on held maps with 82 false alarms. The baseline picked 72 hits at those same moments. Mean score was 0.387 against 49.1% observed. Median lead on hits was only 0.31 seconds, with 19 at least half a second early. Use the local export to mark clips for replay review. It gives too little lead for spoken advice and relies on spectator information. The geometry branches omit dynamic smoke and attention. Current sight estimates include smoke, flashes and field of view. Run pacethreat16.py and pacecastdanger16.py after paceall16.py, sightpast16.py, pathgrid16.py and gunlabels16.py. Then run pacedanger16.py and dangercast16.py.

### Can we flag danger with at least half a second to spare?

[Timing labels](development/delaybaseline.csv) split the first incoming enemy firearm hit into ticks 1–31, ticks 32–128, or no hit within two seconds. We kept early hits and short rounds in the test. Among 48,153 player observations outside estimated enemy sight at forecast time, 188 had an early hit and 939 had a delayed hit. The latter players' sides won 39.8% of observations against a prior held-map forecast of 47.2%. This retrospective grouping repeats some rounds and cannot establish why a side lost.

[Three-way boosted trees](development/delayrisk.csv) use motion, emitted steps, proximity, aim, recent sight, shots and health. The short model adds static sightlines projected half a second ahead for both players. The long model adds projections at one and 1.5 seconds. Delayed-hit Brier improved over the movement baseline by 0.000820 across teams and 0.000963 across maps. Long beat both short and reversed movement on both splits. On maps, the short model alone gained just 0.000004 over baseline. The projections omit future smoke changes, flashes and attention.

> Keep an eye on CT5. They could take a hit in the next two seconds.

[First calls](development/delayalert.csv) at a delayed score of 0.20 covered 402 of 518 held-map rounds. There were 105 hits with the requested lead, 42 too early and 255 with no hit. Median lead among the 105 was 1.05 seconds. The model averaged 34.0% against 26.1% observed on these calls. [At the same timestamps](development/delaycast.csv), the movement baseline picked 83 delayed hits and the short model picked 99. The advantage over short reversed on held teams, 93 versus 100. Keep these as spectator replay candidates. False alarms remain frequent. Run delaypath16.py and delaybaseline16.py after pacedanger16.py, then delayrisk16.py, delayalert16.py and delaycast16.py.

### Does a higher chance of taking damage imply round disadvantage?

[Fixed adjustments](development/delayresid.csv) subtract expected attackers hit from expected defenders hit among players outside estimated enemy sight. Adding 0.10 times that difference for delayed hits to the retained attacker win probability worsened Brier by 0.000145 across teams and 0.000108 across maps. An incoming hit can be part of a favorable exchange. This test does not say which exchanges were favorable.

[Nested refits](development/delaybridge.csv) trained the damage models on three inner series groups within each outer training set. The outer test forecasts came from delayrisk16.py. All 5,831 eligible preplant windows remain, including two without a qualifying player. Inputs flag how many players qualified on each side, whether the carrier qualified and the territory represented. The direct model adds side summaries of motion, aim, firing and projected sightlines to the step ownership baseline with these flags.

Adding early and delayed damage probabilities by side, carrier and territory worsened full-development winner Brier by 0.000259 on teams and 0.000376 on maps compared with the direct refit. Team sums and maxima alone lost 0.000024 and 0.000074. Assigning the player scores to their actual owners did not reliably beat cyclic reassignment within eligible teammates. Keep the retained winner forecast. Run delayresid16.py, delaypool16.py and delayinner16.py after delayrisk16.py, then delaybridge16.py. The inner predictions stay local.

### Who returns damage to the shooter?

[Replaying all firearm hits](development/delayrepeat.csv) recovered 99 of 413 one-second returns that a first-hit-per-pair table would miss. The earlier hit on a given pair can precede the focal injury. The new labels keep subsequent hits strictly after the injury through the response deadline or round end. A return requires firearm HP damage, not just firing. First incoming ticks matched the earlier cache across development.

[Of 1,125 hidden-player injuries](development/delayreply.csv) with one initial shooter within two seconds, 632 saw no return damage to that shooter in the next two seconds. Two simultaneous multi-shooter cases were set aside. The injured side won 184 of those 632 observations (29.1%). Where only a teammate hit the shooter it won 70 of 158 (44.3%). Where only the injured player hit back it won 171 of 295 (58.0%). These are repeated, future-selected observations. Survival and fight difficulty affect who can respond. The differences cannot establish the value of a particular action.

[Projected teammate support](development/delayanswer.csv) aligns possible shots at the same enemy, time and movement option before any injury. It uses the strongest potential helper and does not receive the future shooter identity. Among actual injuries, matching the enemy improved two-second unanswered-hit Brier over rotating the support target by 0.000775 on teams and 0.001421 on maps, each positive in 13/16 series. The advantage over separate team summaries was uncertain. For a prospective warning we multiplied the conditional score by the forecast of any incoming firearm hit, including the small risk of simultaneous attackers. On all 48,153 eligible player observations this did not reliably beat a training-fold constant response rate times the same hit forecast. Keep this as a replay diagnostic. Run delayreply16.py, delayrepeat16.py, delaysupport16.py and delayanswer16.py after delayrisk16.py.

### At impact, which teammate might hit the shooter?

[Sampled injuries](development/impactaudit.csv) use the first enemy firearm injury per victim 33–96 ticks before a retained snapshot, excluding same-tick victim ties. This selection misses some round-ending exchanges. It differs from the earlier outside-sight cohort. At impact the shooter, victim and damage are known to the spectator. Movement and aim come from samples strictly before impact. No later survival is required. Only 102 of 1,594 injuries had another teammate damage that shooter within the next half second. Some were already exchanging fire.

[Ranking by player](development/impactrank.csv) leaves 1,328 injuries with at least two possible helpers. Of the 96 that had a return, the top-ranked player was correct 87 times on held maps and 88 times on held teams. Nearest teammate identified 70, aim alone 75 and estimated sight followed by aim 79. The 2 Hz model already identified 86 on maps. On the 49 returns with no prior teammate gunfire or hit on the shooter in the preceding half second and no simultaneous teammate shot or return, the full model picked 47 on maps. These counts measure identity conditional on a return occurring.

[Candidate scoring](development/impacthelper.csv) beat reassigning cues among teammates on both splits. The incremental benefit of finer movement over coarse movement was uncertain. [Calling only the highest score above or equal to 0.20](development/impactcalls.csv) on held maps gave 34 correct calls and 61 false alarms. Mean score was 42.6% against 35.8% observed. Median lead was just 0.10 seconds. This is useful for choosing a replay camera candidate, with limited evidence for predicting when to switch. Run impactaudit16.py and impactkin16.py after hitreply16.py, finepose16.py and sightpast16.py, then impacthelper16.py and impactrank16.py. In impactcalls the fresh column refers to the selected player's prior activity alone and excludes the impact tick from the lookback.

### Is a teammate likely to respond at all?

[One prediction per injury](development/impactoccur.csv) includes 45 cases without a live helper at the last fine sample. Their scores are zero. We compared the highest candidate score with combining all candidate scores under an independence assumption, recalibrating each rule inside training folds, and fitting a direct model of the group. The group model matches aim and sight with the same player's recent shots and hits. Reassigning action history among available teammates changes 255 of 1,594 observations. No pooled rule reliably improved on the highest candidate score.

In 1,290 quiet cases, teammates had no recorded shots or hits on the shooter in the prior half second or on the impact tick. Only 53 had a return. The highest 8 Hz candidate score improved occurrence Brier over the 2 Hz version by 0.00122 on both splits. On held maps it also improved by 0.00175 over a direct model using injury details, recent action, sight counts and peak aim alignment. These exploratory subgroup comparisons use series resampling.

[At a 0.20 cutoff](development/impactoccurcalls.csv), the strongest candidate triggered 95 held-map calls with 40 returns by any teammate and 55 false alarms. Only 34 came from the named player. Combining all scores triggered 117 calls with 47 returns, 70 false alarms and 0.14 seconds of median lead on hits. These are replay review cues.

[Round-end coverage](development/impactcoverage.csv) differs between the historical and forward samples. In the forward hidden-player cohort, requiring a full half second after injury changed the return rate from 56/1,125 to 55/1,083. The historical sample also differs in visibility, phase and how tied hits are handled. Run impactgroup16.py and impactoccur16.py after impacthelper16.py, then impactcoverage16.py with delayreply16.py labels.

### Was the teammate already covering the shooter?

In [96 matched returns](development/impactalign.csv), the player who hit the shooter within half a second was already facing closer to the shooter in 80 cases at the last sample before injury. Each comparison used the nonreturning teammate with the closest aim error 250 ms earlier. The median earlier errors were still 5.65° versus 18.51°. Requiring earlier errors within 5° left 20 of 29 closer, with uneven potential sight (13 versus 5). These are spectator observations conditional on a later hit. They cannot tell us whether players saw the shooter or reacted to damage.

[Forecasting each candidate](development/impactrotate.csv) from impact facts, prior actions, possible sight and current geometry and speeds, adding the last 125 ms of rotation worsened Brier by 0.000169 across teams and 0.000172 across maps. The intervals include zero. We moved both positions before measuring rotation at fixed positions. The result stayed negative when the target was a first return in ticks 7–32 or 17–32, counting early returns as negatives. Only 47 of 4,437 candidates returned in that last interval.

[Victim-side round winner](development/impactvalue.csv) refits used sampled pre-impact team state updated with the injury and three inner series groups for training the return feature. Adding the maximum predicted helper probability worsened Brier by 0.000141 across teams and 0.000735 across maps. Multiple injuries can represent the same exchange. Fitting and scoring the winner only at the earliest eligible injury per window (1,148 windows, lower slot breaks ties) still worsened Brier by 0.000169 and 0.000255. The helper model retained all training injuries. These retrospective windows require a later retained snapshot. No change to the round benchmark or player advice.

Run impactalign16.py and impactrotate16.py after impacthelper16.py, then impactvalue16.py after impactoccur16.py.
